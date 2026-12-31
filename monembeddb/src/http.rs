use crate::store::{
    Conflict, Entry, Key, Metadata, Model, READ_LIMIT, Search, SearchModel, SearchQuery,
    SearchResults, Store, Vectors, WRITE_LIMIT, Write, md5_key, sha_key,
};
use anyhow::{Context, Result, ensure};
use axum::{
    Json, Router,
    body::Bytes,
    extract::{DefaultBodyLimit, Path, Query, State},
    http::{HeaderMap, StatusCode, header},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use base64::{Engine, engine::general_purpose::STANDARD};
use futures_util::{StreamExt, stream};
use reqwest::Url;
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use std::{collections::HashMap, env, fs, sync::Arc, time::Duration};
use tokio::{
    sync::{Semaphore, SemaphorePermit},
    task::spawn_blocking,
};

const MAX_IMAGE: usize = 64 * 1024 * 1024;
const MAX_BODY: usize = 128 * 1024 * 1024;
const INFERENCE_CONCURRENCY: usize = 4;

#[derive(Clone)]
pub struct Runtime {
    client: reqwest::Client,
    endpoint: Url,
    token: Option<String>,
    permits: Arc<Semaphore>,
}

impl Runtime {
    pub fn from_env() -> Result<Self> {
        let base =
            env::var("MONEMBEDDB_RUNTIME_URL").unwrap_or_else(|_| "http://127.0.0.1:18457".into());
        let base = Url::parse(&format!("{}/", base.trim_end_matches('/')))?;
        ensure!(
            matches!(base.scheme(), "http" | "https")
                && base.username().is_empty()
                && base.password().is_none()
                && base.query().is_none()
                && base.fragment().is_none(),
            "invalid MONEMBEDDB_RUNTIME_URL"
        );
        let token = env::var_os("MONEMBEDDB_RUNTIME_TOKEN_FILE")
            .map(|path| fs::read_to_string(path).context("read runtime token"))
            .transpose()?;
        if let Some(token) = &token {
            ensure!(!token.trim().is_empty(), "runtime token is empty");
        }
        Ok(Self {
            endpoint: base.join("v1/embeddings")?,
            client: reqwest::Client::builder()
                .connect_timeout(Duration::from_secs(5))
                .timeout(Duration::from_secs(180))
                .redirect(reqwest::redirect::Policy::none())
                .no_proxy()
                .build()?,
            token,
            permits: Arc::new(Semaphore::new(INFERENCE_CONCURRENCY)),
        })
    }

    async fn encode(&self, image: Bytes) -> ApiResult<Vectors> {
        let token = self.token.as_ref().ok_or_else(|| {
            Failure::new(
                StatusCode::SERVICE_UNAVAILABLE,
                "runtime token is not configured",
            )
        })?;
        let _permit = inference_permit(&self.permits, Duration::from_secs(30)).await?;
        let response = self
            .client
            .post(self.endpoint.clone())
            .bearer_auth(token.trim())
            .header(header::CONTENT_TYPE, "application/octet-stream")
            .body(image)
            .send()
            .await
            .map_err(Failure::upstream)?;
        if response.status() == StatusCode::UNPROCESSABLE_ENTITY {
            return Err(Failure::new(
                StatusCode::UNPROCESSABLE_ENTITY,
                "runtime could not decode or encode the image",
            ));
        }
        let vectors: Vectors = response
            .error_for_status()
            .map_err(Failure::upstream)?
            .json()
            .await
            .map_err(Failure::upstream)?;
        vectors.validate().map_err(Failure::upstream)?;
        if vectors.dino.is_none() || vectors.siglip.is_none() {
            return Err(Failure::upstream(
                "runtime response is missing an embedding model",
            ));
        }
        Ok(vectors)
    }
}

async fn inference_permit(permits: &Semaphore, wait: Duration) -> ApiResult<SemaphorePermit<'_>> {
    tokio::time::timeout(wait, permits.acquire())
        .await
        .map_err(|_| Failure {
            status: StatusCode::SERVICE_UNAVAILABLE,
            message: "inference queue timed out".into(),
            retry_after: Some(5),
        })?
        .map_err(Failure::upstream)
}

#[derive(Clone)]
struct App {
    store: Store,
    runtime: Runtime,
    similar_enabled: bool,
}

#[allow(dead_code)]
pub fn app(store: Store, runtime: Runtime) -> Router {
    app_with_options(store, runtime, true)
}

pub fn app_with_options(store: Store, runtime: Runtime, similar_enabled: bool) -> Router {
    Router::new()
        .route(
            "/health",
            get(move || async move {
                Json(serde_json::json!({"status": "ok", "similar": similar_enabled}))
            }),
        )
        .route("/v1/embeddings/{hash}", get(embedding_hash))
        .route("/v1/metadata/{hash}", get(metadata_hash))
        .route("/v1/embeddings", post(embedding_image))
        .route("/v1/search/similar", post(search_similar))
        .route(
            "/v1/embeddings/batch",
            post(embedding_batch).put(write_embeddings),
        )
        .route(
            "/v1/metadata/batch",
            post(metadata_batch).put(write_metadata),
        )
        .layer(DefaultBodyLimit::max(MAX_BODY))
        .with_state(App {
            store,
            runtime,
            similar_enabled,
        })
}

type ApiResult<T> = Result<T, Failure>;

#[derive(Clone)]
struct Failure {
    status: StatusCode,
    message: String,
    retry_after: Option<u16>,
}

impl Failure {
    fn new(status: StatusCode, message: impl Into<String>) -> Self {
        Self {
            status,
            message: message.into(),
            retry_after: None,
        }
    }

    fn bad(error: impl std::fmt::Display) -> Self {
        Self::new(StatusCode::BAD_REQUEST, error.to_string())
    }

    fn missing() -> Self {
        Self::new(StatusCode::NOT_FOUND, "not found")
    }

    fn upstream(error: impl std::fmt::Display) -> Self {
        eprintln!("embedding runtime: {error}");
        Self::new(StatusCode::BAD_GATEWAY, "embedding runtime failed")
    }

    fn storage(error: anyhow::Error) -> Self {
        if let Some(conflict) = error.downcast_ref::<Conflict>() {
            return Self::new(StatusCode::CONFLICT, conflict.to_string());
        }
        eprintln!("embedding store: {error:#}");
        Self::new(StatusCode::INTERNAL_SERVER_ERROR, "embedding store failed")
    }
}

impl IntoResponse for Failure {
    fn into_response(self) -> Response {
        let mut response = (
            self.status,
            Json(serde_json::json!({"error": self.message})),
        )
            .into_response();
        if let Some(seconds) = self.retry_after {
            response
                .headers_mut()
                .insert(header::RETRY_AFTER, seconds.into());
        }
        response
    }
}

async fn blocking<T: Send + 'static>(
    task: impl FnOnce() -> ApiResult<T> + Send + 'static,
) -> ApiResult<T> {
    spawn_blocking(task)
        .await
        .map_err(|error| Failure::storage(error.into()))?
}

fn json_body<T: DeserializeOwned>(body: &[u8]) -> ApiResult<T> {
    serde_json::from_slice(body).map_err(Failure::bad)
}

#[derive(Default, Deserialize)]
struct Filter {
    #[serde(default)]
    model: Model,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SimilarRequest {
    md5: Option<String>,
    vector: Option<Vec<f32>>,
    #[serde(default)]
    model: SearchModel,
    top_k: Option<i64>,
    min_similarity: Option<f32>,
    candidate_md5s: Option<Vec<String>>,
    exclude_md5s: Option<Vec<String>>,
}

fn search_keys(values: Vec<String>) -> ApiResult<Vec<Key>> {
    values
        .into_iter()
        .map(|value| md5_key(&value).map_err(Failure::bad))
        .collect()
}

async fn search_similar(State(app): State<App>, body: Bytes) -> ApiResult<Json<SearchResults>> {
    if !app.similar_enabled {
        return Err(Failure::new(
            StatusCode::SERVICE_UNAVAILABLE,
            "similarity search is disabled",
        ));
    }
    blocking(move || {
        let request: SimilarRequest = json_body(&body)?;
        let query = match (request.md5, request.vector) {
            (Some(md5), None) => SearchQuery::Md5(md5_key(&md5).map_err(Failure::bad)?),
            (None, Some(vector)) => request.model.query_vector(vector).map_err(Failure::bad)?,
            _ => return Err(Failure::bad("provide exactly one of md5 or vector")),
        };
        let min_similarity = request.min_similarity.unwrap_or(-1.0);
        if !min_similarity.is_finite() {
            return Err(Failure::bad("min_similarity must be finite"));
        }
        let search = Search {
            model: request.model,
            query,
            top_k: request.top_k.unwrap_or(10).clamp(1, 200) as usize,
            min_similarity,
            candidates: request.candidate_md5s.map(search_keys).transpose()?,
            exclude: search_keys(request.exclude_md5s.unwrap_or_default())?,
        };
        app.store
            .search(&search)
            .map_err(Failure::storage)?
            .map(Json)
            .ok_or_else(Failure::missing)
    })
    .await
}

#[derive(Deserialize)]
struct Batch<T> {
    items: Vec<T>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Item {
    Hash(String),
    Object(ImageItem),
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ImageItem {
    md5: Option<String>,
    sha256: Option<String>,
    image: Option<String>,
}

struct Input {
    key: Key,
    image: Option<(Bytes, Metadata)>,
}

impl Input {
    fn from_image(image: Bytes, md5: Option<&str>, sha256: Option<&str>) -> ApiResult<Self> {
        if image.len() > MAX_IMAGE {
            return Err(Failure::new(
                StatusCode::PAYLOAD_TOO_LARGE,
                "image exceeds 64 MiB",
            ));
        }
        if image.is_empty() {
            return Err(Failure::bad("image is empty"));
        }
        let meta = Metadata::from_image(&image);
        let key = md5_key(&meta.md5).map_err(Failure::bad)?;
        if md5
            .map(md5_key)
            .transpose()
            .map_err(Failure::bad)?
            .is_some_and(|expected| expected != key)
            || sha256
                .map(sha_key)
                .transpose()
                .map_err(Failure::bad)?
                .is_some_and(|expected| !hex::encode(expected).eq(&meta.sha256))
        {
            return Err(Failure::new(
                StatusCode::CONFLICT,
                "image bytes do not match the supplied digest",
            ));
        }
        Ok(Self {
            key,
            image: Some((image, meta)),
        })
    }

    fn parse(item: Item) -> ApiResult<Self> {
        let key = match item {
            Item::Hash(hash) => md5_key(&hash).map_err(Failure::bad)?,
            Item::Object(ImageItem {
                image: Some(image),
                md5,
                sha256,
            }) => {
                let bytes = STANDARD.decode(image).map_err(Failure::bad)?;
                return Self::from_image(bytes.into(), md5.as_deref(), sha256.as_deref());
            }
            Item::Object(ImageItem {
                md5: Some(md5),
                sha256: None,
                ..
            }) => md5_key(&md5).map_err(Failure::bad)?,
            Item::Object(_) => return Err(Failure::bad("provide an image or MD5")),
        };
        Ok(Self { key, image: None })
    }
}

fn batch_size(size: usize, limit: usize) -> ApiResult<()> {
    if (1..=limit).contains(&size) {
        Ok(())
    } else {
        Err(Failure::bad(format!("provide 1–{limit} items")))
    }
}

async fn parse_batch(body: Bytes) -> ApiResult<Vec<ApiResult<Input>>> {
    blocking(move || {
        let batch: Batch<serde_json::Value> = json_body(&body)?;
        batch_size(batch.items.len(), READ_LIMIT)?;
        Ok(batch
            .items
            .into_iter()
            .map(|item| {
                serde_json::from_value(item)
                    .map_err(Failure::bad)
                    .and_then(Input::parse)
            })
            .collect())
    })
    .await
}

async fn entries(store: Store, keys: Vec<Key>, model: Model) -> ApiResult<Vec<Entry>> {
    blocking(move || store.get_many(&keys, model).map_err(Failure::storage)).await
}

async fn write(store: Store, rows: Vec<Write>) -> ApiResult<usize> {
    blocking(move || store.write(rows).map_err(Failure::storage)).await
}

async fn attach_metadata(store: Store, metadata: Vec<(Key, Metadata)>) -> ApiResult<()> {
    if metadata.is_empty() {
        return Ok(());
    }
    blocking(move || {
        let keys: Vec<_> = metadata.iter().map(|(key, _)| *key).collect();
        let existing = store.metadata_many(&keys).map_err(Failure::storage)?;
        let mut rows = Vec::new();
        for ((key, meta), existing) in metadata.into_iter().zip(existing) {
            if existing.is_some_and(|old| {
                old.sha256 == meta.sha256
                    && (meta.file_size.is_none() || old.file_size == meta.file_size)
            }) {
                continue;
            }
            rows.push(Write {
                key,
                metadata: Some(meta),
                vectors: Vectors::default(),
            });
            if rows.len() == WRITE_LIMIT {
                store
                    .write(std::mem::take(&mut rows))
                    .map_err(Failure::storage)?;
            }
        }
        if !rows.is_empty() {
            store.write(rows).map_err(Failure::storage)?;
        }
        Ok(())
    })
    .await
}

// Validate uploaded image metadata against stored entries without persisting
// metadata before encoding succeeds.
async fn validate_image_metadata(store: &Store, inputs: &mut [ApiResult<Input>]) -> ApiResult<()> {
    let mut metas = HashMap::<Key, Metadata>::new();
    let mut errors = HashMap::new();
    for input in inputs.iter().flatten() {
        if let Some((_, meta)) = &input.image {
            if metas
                .get(&input.key)
                .is_some_and(|old| old.sha256 != meta.sha256)
            {
                errors.insert(
                    input.key,
                    Failure::new(StatusCode::CONFLICT, "different images with the same MD5"),
                );
            } else {
                metas.insert(input.key, meta.clone());
            }
        }
    }
    let rows: Vec<_> = metas
        .into_iter()
        .filter(|(key, _)| !errors.contains_key(key))
        .collect();
    if !rows.is_empty() {
        let keys: Vec<_> = rows.iter().map(|(key, _)| *key).collect();
        let store = store.clone();
        let existing =
            blocking(move || store.metadata_many(&keys).map_err(Failure::storage)).await?;
        for ((key, meta), stored) in rows.into_iter().zip(existing) {
            if let Some(old) = stored
                && (old.sha256 != meta.sha256
                    || (old.file_size.is_some()
                        && meta.file_size.is_some()
                        && old.file_size != meta.file_size))
            {
                errors.insert(
                    key,
                    Failure::new(StatusCode::CONFLICT, "conflicting metadata for MD5"),
                );
            }
        }
    }
    for item in inputs {
        if let Ok(input) = item
            && input.image.is_some()
            && let Some(error) = errors.get(&input.key)
        {
            *item = Err(error.clone());
        }
    }
    Ok(())
}

// Preserve successful reads when one uploaded image conflicts with stored metadata.
async fn prepare_images(store: &Store, inputs: &mut [ApiResult<Input>]) -> ApiResult<()> {
    let mut metas = HashMap::<Key, Metadata>::new();
    let mut errors = HashMap::new();
    for input in inputs.iter().flatten() {
        if let Some((_, meta)) = &input.image {
            if metas
                .get(&input.key)
                .is_some_and(|old| old.sha256 != meta.sha256)
            {
                errors.insert(
                    input.key,
                    Failure::new(StatusCode::CONFLICT, "different images with the same MD5"),
                );
            } else {
                metas.insert(input.key, meta.clone());
            }
        }
    }
    let rows: Vec<_> = metas
        .into_iter()
        .filter(|(key, _)| !errors.contains_key(key))
        .collect();
    attach_per_item(store, &rows, &mut errors).await?;
    for item in inputs {
        if let Ok(input) = item
            && input.image.is_some()
            && let Some(error) = errors.get(&input.key)
        {
            *item = Err(error.clone());
        }
    }
    Ok(())
}

async fn attach_per_item(
    store: &Store,
    rows: &[(Key, Metadata)],
    errors: &mut HashMap<Key, Failure>,
) -> ApiResult<()> {
    let mut batches: Vec<_> = rows.chunks(WRITE_LIMIT).collect();
    while let Some(batch) = batches.pop() {
        if let Err(error) = attach_metadata(store.clone(), batch.to_vec()).await {
            if error.status != StatusCode::CONFLICT {
                return Err(error);
            }
            if batch.len() == 1 {
                errors.insert(batch[0].0, error);
            } else {
                let (a, b) = batch.split_at(batch.len() / 2);
                batches.extend([a, b]);
            }
        }
    }
    Ok(())
}

fn has_any(entry: &Entry) -> bool {
    entry.embeddings.dino.is_some() || entry.embeddings.siglip.is_some()
}

fn complete(entry: &Entry, model: Model) -> bool {
    match model {
        Model::All => entry.embeddings.dino.is_some() && entry.embeddings.siglip.is_some(),
        Model::Dino | Model::Siglip => has_any(entry),
    }
}

#[derive(Serialize)]
#[serde(untagged)]
enum ItemResult<T> {
    Found(T),
    Error {
        #[serde(skip_serializing_if = "Option::is_none")]
        hash: Option<String>,
        status: u16,
        error: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        retry_after: Option<u16>,
    },
}

impl<T> ItemResult<T> {
    fn from_result(result: ApiResult<T>, key: Option<Key>) -> Self {
        match result {
            Ok(value) => Self::Found(value),
            Err(error) => Self::Error {
                hash: key.map(hex::encode),
                status: error.status.as_u16(),
                error: error.message,
                retry_after: error.retry_after,
            },
        }
    }
}

async fn serialize_batch<T: Serialize + Send + 'static>(results: Vec<T>) -> ApiResult<Response> {
    #[derive(Serialize)]
    struct Results<T> {
        results: Vec<T>,
    }
    let bytes = blocking(move || {
        serde_json::to_vec(&Results { results }).map_err(|error| Failure::storage(error.into()))
    })
    .await?;
    Ok(([(header::CONTENT_TYPE, "application/json")], bytes).into_response())
}

async fn write_encoded(store: Store, rows: Vec<Write>) -> ApiResult<HashMap<Key, Failure>> {
    blocking(move || {
        let mut conflicts = HashMap::new();
        store
            .write_with_conflicts(rows, |key, conflict| {
                conflicts.insert(
                    key,
                    Failure::new(StatusCode::CONFLICT, conflict.to_string()),
                );
                Ok(())
            })
            .map_err(Failure::storage)?;
        Ok(conflicts)
    })
    .await
}

async fn lookup_images(
    app: App,
    model: Model,
    mut inputs: Vec<ApiResult<Input>>,
) -> ApiResult<Vec<(Option<Key>, ApiResult<Entry>)>> {
    validate_image_metadata(&app.store, &mut inputs).await?;
    let mut images = HashMap::new();
    let mut keys = Vec::new();
    // Deduplicate encoding by key, but remember which items requested it.
    let requests: Vec<_> = inputs
        .into_iter()
        .map(|item| {
            item.map(|input| {
                keys.push(input.key);
                let uploaded_sha = input.image.map(|(bytes, meta)| {
                    let (_, meta) = images.entry(input.key).or_insert((bytes, meta));
                    meta.sha256.clone()
                });
                (input.key, uploaded_sha)
            })
        })
        .collect();
    let mut cached = entries(app.store.clone(), keys.clone(), model).await?;
    let mut misses = Vec::new();
    let mut hit_metadata = Vec::new();
    for (key, entry) in keys.iter().zip(&cached) {
        if !complete(entry, model) {
            if let Some((bytes, meta)) = images.remove(key) {
                misses.push((*key, bytes, meta));
            }
        } else if let Some((_, meta)) = images.remove(key) {
            hit_metadata.push((*key, meta));
        }
    }
    let mut failed = HashMap::new();
    if !hit_metadata.is_empty() {
        attach_per_item(&app.store, &hit_metadata, &mut failed).await?;
        let attached: HashMap<_, _> = hit_metadata.into_iter().collect();
        for (key, entry) in keys.iter().zip(&mut cached) {
            if let Some(meta) = attached.get(key)
                && !failed.contains_key(key)
            {
                entry.sha256 = Some(meta.sha256.clone());
            }
        }
    }

    if !misses.is_empty() {
        let runtime = &app.runtime;
        let mut results = stream::iter(
            misses
                .into_iter()
                .map(|(key, bytes, meta)| async move { (key, meta, runtime.encode(bytes).await) }),
        )
        .buffer_unordered(INFERENCE_CONCURRENCY);
        let mut rows = Vec::new();
        while let Some((key, meta, result)) = results.next().await {
            match result {
                Ok(vectors) => rows.push(Write {
                    key,
                    metadata: Some(meta),
                    vectors,
                }),
                Err(error) => {
                    failed.insert(key, error);
                }
            }
            if rows.len() == WRITE_LIMIT {
                failed.extend(write_encoded(app.store.clone(), std::mem::take(&mut rows)).await?);
            }
        }
        if !rows.is_empty() {
            failed.extend(write_encoded(app.store.clone(), rows).await?);
        }
        let pending: Vec<_> = cached
            .iter()
            .enumerate()
            .filter_map(|(i, entry)| (!complete(entry, model)).then_some(i))
            .collect();
        let refresh = pending.iter().map(|&i| keys[i]).collect();
        for (i, entry) in pending
            .into_iter()
            .zip(entries(app.store, refresh, model).await?)
        {
            cached[i] = entry;
        }
    }
    let mut cached = cached.into_iter();
    Ok(requests
        .into_iter()
        .map(|input| match input {
            Ok((key, uploaded_sha)) => {
                let entry = cached.next().unwrap();
                // Another writer may have published this MD5 while inference was in flight.
                let result = if let Some(expected) = &uploaded_sha
                    && entry.sha256.as_ref().is_some_and(|sha| sha != expected)
                {
                    Err(Failure::new(
                        StatusCode::CONFLICT,
                        "conflicting metadata for MD5",
                    ))
                } else if uploaded_sha.is_some()
                    && let Some(error) = failed.get(&key)
                    && (error.status == StatusCode::CONFLICT
                        || !complete(&entry, model)
                        || entry.sha256.is_none())
                {
                    Err(error.clone())
                } else if has_any(&entry) {
                    Ok(entry)
                } else {
                    Err(Failure::missing())
                };
                (Some(key), result)
            }
            Err(error) => (None, Err(error)),
        })
        .collect())
}

async fn embedding_hash(
    State(app): State<App>,
    Path(hash): Path<String>,
    Query(filter): Query<Filter>,
) -> ApiResult<Json<Entry>> {
    let key = md5_key(&hash).map_err(Failure::bad)?;
    let entry = entries(app.store, vec![key], filter.model)
        .await?
        .pop()
        .unwrap();
    if !has_any(&entry) {
        return Err(Failure::missing());
    }
    Ok(Json(entry))
}

async fn embedding_image(
    State(app): State<App>,
    Query(filter): Query<Filter>,
    headers: HeaderMap,
    body: Bytes,
) -> ApiResult<Json<Entry>> {
    let is_json = headers
        .get(header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .is_some_and(|value| {
            value
                .split(';')
                .next()
                .is_some_and(|part| part.trim() == "application/json")
        });
    let input = blocking(move || {
        let input = if is_json {
            Input::parse(Item::Object(json_body(&body)?))?
        } else {
            Input::from_image(body, None, None)?
        };
        if input.image.is_none() {
            return Err(Failure::bad("image is required"));
        }
        Ok(input)
    })
    .await?;
    let (_, result) = lookup_images(app, filter.model, vec![Ok(input)])
        .await?
        .pop()
        .unwrap();
    result.map(Json)
}

// MD5-only lookup for fusion scorers. See README.md for the versioned wire layout.
const FUSION_F32: &str = "application/vnd.monembeddb.fusion-f32-v1";

fn fusion_lookup(store: &Store, body: &[u8]) -> ApiResult<Vec<u8>> {
    let batch: Batch<String> = json_body(body)?;
    batch_size(batch.items.len(), READ_LIMIT)?;
    let keys = batch
        .items
        .iter()
        .map(|s| md5_key(s))
        .collect::<Result<Vec<_>>>()
        .map_err(Failure::bad)?;
    store.fusion_binary(&keys).map_err(Failure::storage)
}

async fn embedding_batch(
    State(app): State<App>,
    Query(filter): Query<Filter>,
    headers: HeaderMap,
    body: Bytes,
) -> ApiResult<Response> {
    if headers.get(header::ACCEPT).is_some_and(|v| v == FUSION_F32) {
        if !matches!(filter.model, Model::All) {
            return Err(Failure::bad("fusion lookup requires both models"));
        }
        let bytes = blocking(move || fusion_lookup(&app.store, &body)).await?;
        return Ok(([(header::CONTENT_TYPE, FUSION_F32)], bytes).into_response());
    }
    let inputs = parse_batch(body).await?;
    let results = lookup_images(app, filter.model, inputs).await?;
    serialize_batch(
        results
            .into_iter()
            .map(|(key, result)| ItemResult::from_result(result, key))
            .collect(),
    )
    .await
}

async fn metadata_hash(
    State(app): State<App>,
    Path(hash): Path<String>,
) -> ApiResult<Json<Metadata>> {
    let key = md5_key(&hash).map_err(Failure::bad)?;
    let meta = blocking(move || app.store.metadata_many(&[key]).map_err(Failure::storage)).await?;
    meta.into_iter()
        .next()
        .flatten()
        .map(Json)
        .ok_or_else(Failure::missing)
}

async fn metadata_batch(State(app): State<App>, body: Bytes) -> ApiResult<Response> {
    let mut inputs = parse_batch(body).await?;
    prepare_images(&app.store, &mut inputs).await?;
    let keys: Vec<_> = inputs.iter().flatten().map(|input| input.key).collect();
    let results =
        blocking(move || app.store.metadata_many(&keys).map_err(Failure::storage)).await?;
    let mut results = results.into_iter();
    serialize_batch(
        inputs
            .into_iter()
            .map(|input| match input {
                Ok(input) => ItemResult::from_result(
                    results.next().unwrap().ok_or_else(Failure::missing),
                    Some(input.key),
                ),
                Err(error) => ItemResult::from_result(Err(error), None),
            })
            .collect(),
    )
    .await
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct EmbeddingWrite {
    md5: String,
    sha256: Option<String>,
    file_size: Option<u64>,
    embeddings: Vectors,
}

async fn write_embeddings(
    State(app): State<App>,
    body: Bytes,
) -> ApiResult<Json<serde_json::Value>> {
    let rows = blocking(move || {
        let batch: Batch<EmbeddingWrite> = json_body(&body)?;
        batch_size(batch.items.len(), WRITE_LIMIT)?;
        batch
            .items
            .into_iter()
            .map(|item| {
                let key = md5_key(&item.md5).map_err(Failure::bad)?;
                item.embeddings.validate().map_err(Failure::bad)?;
                let metadata = match item.sha256 {
                    Some(sha256) => {
                        let mut meta = Metadata {
                            md5: item.md5,
                            sha256,
                            file_size: item.file_size,
                        };
                        meta.normalize().map_err(Failure::bad)?;
                        Some(meta)
                    }
                    None if item.file_size.is_some() => {
                        return Err(Failure::bad("file_size requires sha256"));
                    }
                    None => None,
                };
                Ok(Write {
                    key,
                    metadata,
                    vectors: item.embeddings,
                })
            })
            .collect()
    })
    .await?;
    let inserted = write(app.store, rows).await?;
    Ok(Json(serde_json::json!({"inserted": inserted})))
}

async fn write_metadata(State(app): State<App>, body: Bytes) -> ApiResult<StatusCode> {
    let rows = blocking(move || {
        let batch: Batch<Metadata> = json_body(&body)?;
        batch_size(batch.items.len(), WRITE_LIMIT)?;
        batch
            .items
            .into_iter()
            .map(|mut meta| {
                meta.normalize().map_err(Failure::bad)?;
                let key = md5_key(&meta.md5).map_err(Failure::bad)?;
                Ok((key, meta))
            })
            .collect()
    })
    .await?;
    attach_metadata(app.store, rows).await?;
    Ok(StatusCode::NO_CONTENT)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn saturated_inference_queue_returns_retry_after() {
        let permits = Semaphore::new(0);
        let failure = inference_permit(&permits, Duration::ZERO)
            .await
            .unwrap_err();
        let item = ItemResult::<()>::from_result(Err(failure.clone()), None);
        let batch_error = serde_json::to_value(item).unwrap();
        assert_eq!(batch_error["status"], 503);
        assert_eq!(batch_error["retry_after"], 5);
        let response = failure.into_response();
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(response.headers()[header::RETRY_AFTER], "5");
    }

    #[tokio::test]
    async fn disabled_similar_returns_503_and_advertises_health() {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::open(dir.path(), 16 * 1024 * 1024).unwrap();
        let runtime = Runtime::from_env().unwrap();
        let router = app_with_options(store, runtime, false);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            axum::serve(listener, router).await.unwrap();
        });
        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let health: serde_json::Value = client
            .get(format!("http://{addr}/health"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(health["status"], "ok");
        assert_eq!(health["similar"], false);
        let similar = client
            .post(format!("http://{addr}/v1/search/similar"))
            .json(&serde_json::json!({"md5": "0".repeat(32)}))
            .send()
            .await
            .unwrap();
        assert_eq!(similar.status(), StatusCode::SERVICE_UNAVAILABLE);
        server.abort();
    }
}
