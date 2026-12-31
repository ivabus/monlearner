use crate::{
    batch::{self, Job, PendingBatch, ScoreRequest, Work},
    embedding_store, head,
    heatmap::{HeatmapHead, HeatmapRequest},
    image_input, vision,
};
use anyhow::{Context, Result, ensure};
use candle_core::Device;
use serde::de::DeserializeOwned;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::Read,
    net::SocketAddr,
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex, RwLock,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
        mpsc,
    },
    thread,
    time::{Duration, Instant},
};
use tiny_http::{Header, Method, Request, Response, Server, StatusCode};

const MAX_REQUEST: u64 = 128 * 1024;
const COMPUTE_TIMEOUT: Duration = Duration::from_secs(120);

pub(crate) struct ComputeWatchdog {
    origin: Instant,
    in_flight_since_ms: AtomicU64,
    worker_exited: AtomicBool,
}

impl ComputeWatchdog {
    fn new() -> Self {
        Self {
            origin: Instant::now(),
            in_flight_since_ms: AtomicU64::new(0),
            worker_exited: AtomicBool::new(false),
        }
    }

    fn now_ms(&self) -> u64 {
        // Reserve zero for idle, including during the first millisecond.
        self.origin.elapsed().as_millis() as u64 + 1
    }

    pub(crate) fn start_batch(&self) -> impl Drop + '_ {
        self.in_flight_since_ms
            .store(self.now_ms(), Ordering::Release);
        BatchGuard(self)
    }

    fn unhealthy(&self) -> bool {
        let since = self.in_flight_since_ms.load(Ordering::Acquire);
        self.worker_exited.load(Ordering::Acquire)
            || (since != 0
                && self.now_ms().saturating_sub(since) > COMPUTE_TIMEOUT.as_millis() as u64)
    }
}

struct BatchGuard<'a>(&'a ComputeWatchdog);

impl Drop for BatchGuard<'_> {
    fn drop(&mut self) {
        self.0.in_flight_since_ms.store(0, Ordering::Release);
    }
}

struct WorkerGuard<'a>(&'a ComputeWatchdog);

impl Drop for WorkerGuard<'_> {
    fn drop(&mut self) {
        self.0.worker_exited.store(true, Ordering::Release);
    }
}

pub struct HeadSnapshot {
    path: PathBuf,
    pub scoring: vision::ScoringHead,
    pub health: Value,
}

impl HeadSnapshot {
    pub fn new(path: &Path, data: &[u8], scoring: vision::ScoringHead) -> Result<Self> {
        let import = scoring.import.as_ref();
        let health = json!({
            "hot_reload": true,
            "architecture": scoring.version,
            "has_xy": scoring.has_xy(),
            "idle_scoring": scoring.has_xy() && import.is_some(),
            "revision": format!("{:x}", Sha256::digest(data)),
            "rating_revision": head::rating_revision(data)?,
            "python_checkpoint_sha256": head::python_checkpoint_sha256(data)?,
            "import_score_mode": import.map(|head| head.score_mode),
            "has_rank": import.is_some_and(vision::ImportHead::has_rank),
            "import_threshold": import.map(|head| head.threshold),
            "import_band": import.and_then(|head| head.band),
            "import_rating": import.is_some_and(|head| head.rating),
            "image_rating": import.is_some_and(vision::ImportHead::uses_image_rating),
            "stacked_moe": import.is_some_and(vision::ImportHead::uses_stacked_moe),
            "calibrated_moe": import.is_some_and(vision::ImportHead::uses_calibrated_moe),
            "kernel_ridge": import.is_some_and(vision::ImportHead::uses_kernel_ridge),
        });
        Ok(Self {
            path: path.into(),
            scoring,
            health,
        })
    }
}

type LiveHead = Arc<RwLock<Arc<HeadSnapshot>>>;

fn current(live: &LiveHead) -> Arc<HeadSnapshot> {
    Arc::clone(&live.read().unwrap_or_else(|err| err.into_inner()))
}

fn reload(
    live: &LiveHead,
    path: Option<PathBuf>,
    architecture: &head::Architecture,
    device: &Device,
) -> Result<Value> {
    let previous = current(live);
    let path = path.as_deref().unwrap_or(&previous.path);
    let (architecture, data, spec) = architecture.read_head(path)?;
    ensure!(
        previous.scoring.import.is_none() || spec.is_some(),
        "reload would disable import scoring"
    );
    let scoring = vision::ScoringHead::load(&data, &architecture, spec.as_ref(), device)?;
    scoring.warm_up(architecture.head_inputs, device)?;
    let candidate = Arc::new(HeadSnapshot::new(path, &data, scoring)?);
    let result = json!({
        "ok": true,
        "revision": candidate.health["revision"],
        "rating_revision": candidate.health["rating_revision"],
        "import_score_mode": candidate.health["import_score_mode"],
    });
    // The old head remains alive for all requests that have already pinned it.
    *live.write().unwrap_or_else(|err| err.into_inner()) = candidate;
    Ok(result)
}

fn reload_path(request: &mut Request) -> Result<Option<PathBuf>> {
    let body = input::<serde_json::Map<String, Value>>(request)?;
    if body.is_empty() {
        return Ok(None);
    }
    let path = body
        .get("head")
        .and_then(Value::as_str)
        .map(PathBuf::from)
        .context("expected an absolute head path")?;
    ensure!(
        body.len() == 1 && path.is_absolute(),
        "expected only an absolute head path"
    );
    Ok(Some(path))
}

fn input<T: DeserializeOwned>(request: &mut Request) -> Result<T> {
    let mut body = Vec::new();
    request
        .as_reader()
        .take(MAX_REQUEST + 1)
        .read_to_end(&mut body)?;
    ensure!(body.len() as u64 <= MAX_REQUEST, "request too large");
    Ok(serde_json::from_slice(&body)?)
}

struct ActiveRequest<'a>(&'a AtomicUsize);

impl Drop for ActiveRequest<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

type ScoreFailure = (u16, &'static str);

fn collect_replies(
    responses: Vec<mpsc::Receiver<Value>>,
    timeout: Duration,
) -> Result<Vec<Value>, ScoreFailure> {
    // All items in one HTTP request share a single wait budget.
    let deadline = Instant::now() + timeout;
    responses
        .into_iter()
        .map(|reply| {
            reply
                .recv_timeout(deadline.saturating_duration_since(Instant::now()))
                .map_err(|error| match error {
                    mpsc::RecvTimeoutError::Timeout => (504, "compute worker timed out"),
                    mpsc::RecvTimeoutError::Disconnected => (503, "scorer unavailable"),
                })
        })
        .collect()
}

fn score(
    queue: &mpsc::SyncSender<PendingBatch>,
    head: &Arc<HeadSnapshot>,
    requests: Vec<Job>,
    idle: bool,
) -> Result<Option<Vec<Value>>, ScoreFailure> {
    let (work, responses): (Vec<_>, Vec<_>) = requests.into_iter().map(Work::new).unzip();
    queue
        .try_send(PendingBatch {
            head: Arc::clone(head),
            work,
            idle,
        })
        .map_err(|error| match error {
            mpsc::TrySendError::Full(_) => (503, "scorer busy"),
            mpsc::TrySendError::Disconnected(_) => (503, "scorer unavailable"),
        })?;
    let results = collect_replies(responses, COMPUTE_TIMEOUT)?;
    Ok((!idle || results[0].get("busy").is_none()).then_some(results))
}

fn authorized(request: &Request, expected: &[u8; 32]) -> bool {
    let Some(token) = request
        .headers()
        .iter()
        .find(|header| header.field.equiv("Authorization"))
        .and_then(|header| header.value.as_str().strip_prefix("Bearer "))
    else {
        return false;
    };
    let found = Sha256::digest(token.as_bytes());
    found
        .iter()
        .zip(expected)
        .fold(0, |diff, (a, b)| diff | (a ^ b))
        == 0
}

fn reply(request: Request, status: u16, body: &Value) {
    let header = Header::from_bytes("Content-Type", "application/json").unwrap();
    let response = Response::from_string(body.to_string())
        .with_status_code(StatusCode(status))
        .with_header(header);
    let _ = request.respond(response);
}

fn parse_heatmap_query(url: &str) -> Result<(HeatmapHead, usize, Option<String>)> {
    let query = url.split_once('?').map(|(_, q)| q).unwrap_or("");
    let mut head_value: Option<&str> = None;
    let mut subpixel = 2usize;
    let mut rating: Option<String> = None;
    for pair in query.split('&').filter(|part| !part.is_empty()) {
        let (key, value) = pair
            .split_once('=')
            .with_context(|| format!("invalid query parameter: {pair}"))?;
        match key {
            "head" => head_value = Some(value),
            "subpixel" => {
                subpixel = value.parse().context("invalid subpixel parameter")?;
                ensure!(subpixel == 1 || subpixel == 2, "subpixel must be 1 or 2");
            }
            "rating" if !value.is_empty() => {
                ensure!(
                    matches!(
                        value,
                        "general" | "sensitive" | "questionable" | "explicit" | "unknown"
                    ),
                    "invalid rating parameter"
                );
                rating = Some(value.to_owned());
            }
            "rating" => {}
            _ => anyhow::bail!("unknown heatmap query parameter: {key}"),
        }
    }
    let head = HeatmapHead::parse(head_value.context("missing head parameter")?)?;
    Ok((head, subpixel, rating))
}

fn dispatch<'a>(
    request: Request,
    fixed_health: &Value,
    live: &LiveHead,
    reloads: &mpsc::SyncSender<Request>,
    compute: &mpsc::SyncSender<(Request, ActiveRequest<'a>)>,
    active: &'a AtomicUsize,
    watchdog: &ComputeWatchdog,
) {
    use mpsc::TrySendError::{Disconnected, Full};
    let path = request.url().split('?').next().unwrap_or(request.url());
    match (request.method(), path) {
        (&Method::Get, "/health") => {
            if watchdog.unhealthy() {
                reply(
                    request,
                    503,
                    &json!({"status":"degraded","error":"compute worker stalled"}),
                );
                return;
            }
            let mut health = fixed_health.clone();
            health
                .as_object_mut()
                .unwrap()
                .extend(current(live).health.as_object().unwrap().clone());
            reply(request, 200, &health);
        }
        (&Method::Post, "/admin/reload-head") => {
            if let Err(Full(request) | Disconnected(request)) = reloads.try_send(request) {
                reply(
                    request,
                    422,
                    &json!({"error":"head loader unavailable or busy"}),
                );
            }
        }
        (
            &Method::Post,
            "/score" | "/score-batch" | "/score-idle-batch" | "/v1/embeddings" | "/v1/heatmap",
        ) => {
            // Only this acceptor admits work. Count queued requests too so idle
            // batches never wait behind a foreground request, even with one worker.
            if path == "/score-idle-batch" && active.load(Ordering::Acquire) != 0 {
                reply(request, 429, &json!({"error":"scorer busy"}));
                return;
            }
            active.fetch_add(1, Ordering::AcqRel);
            match compute.try_send((request, ActiveRequest(active))) {
                Ok(()) => {}
                Err(Full((request, _))) => reply(request, 503, &json!({"error":"scorer busy"})),
                Err(Disconnected((request, _))) => {
                    reply(request, 503, &json!({"error":"scorer unavailable"}))
                }
            }
        }
        _ => reply(request, 404, &json!({"error":"unknown scorer endpoint"})),
    }
}

#[allow(clippy::too_many_arguments)]
pub fn serve(
    address: SocketAddr,
    jobs: usize,
    token_file: &Path,
    model: &vision::Model,
    architecture: &head::Architecture,
    snapshot: HeadSnapshot,
    store: Option<&embedding_store::Store>,
    device: &Device,
    encoder_batch: usize,
    allowed_dirs: &[PathBuf],
) -> Result<()> {
    ensure!(
        address.ip().is_loopback() && address.port() != 0,
        "HTTP scorer must bind a loopback address and port"
    );
    let token = fs::read_to_string(token_file).context("read HTTP token file")?;
    let token = token.trim();
    ensure!(
        token.len() >= 32 && token.bytes().all(|byte| byte.is_ascii_alphanumeric()),
        "HTTP token must contain at least 32 alphanumeric characters"
    );
    let expected = Sha256::digest(token.as_bytes()).into();
    let server =
        Server::http(address).map_err(|error| anyhow::anyhow!("bind HTTP scorer: {error}"))?;
    let live: LiveHead = Arc::new(RwLock::new(Arc::new(snapshot)));
    let fixed_health = json!({
        "status":"ok", "device": if device.is_metal() {"metal"} else {"cpu"},
        "dtype": model.dtype(),
        "jobs": jobs, "encoder_batch": encoder_batch, "batch_limit": batch::FILE_REQUEST_LIMIT,
        "cache_batch_limit": batch::CACHE_REQUEST_LIMIT,
        "embeddings": architecture.uses_fusion_v03(),
        "heatmap": architecture.uses_fusion_v03(),
        "embedded_encoders": false, "embedding_store": store.is_some(),
    });
    let (queue, receiver) = mpsc::sync_channel::<PendingBatch>(jobs);
    let watchdog = ComputeWatchdog::new();
    let active = AtomicUsize::new(0);
    let (compute, requests) = mpsc::sync_channel::<(Request, ActiveRequest<'_>)>(jobs);
    let requests = Mutex::new(requests);
    eprintln!(
        "MonLearner HTTP listening on {address}, {jobs} workers, encoder batch {encoder_batch}"
    );
    thread::scope(|scope| {
        // A single loader bounds candidate memory and keeps even a one-worker
        // server available for scoring while a new head is read and warmed.
        let (reload_queue, reloads) = mpsc::sync_channel::<Request>(1);
        let loader_head = Arc::clone(&live);
        scope.spawn(move || {
            for mut request in reloads {
                let path = match reload_path(&mut request) {
                    Ok(path) => path,
                    Err(error) => {
                        reply(request, 400, &json!({"error":format!("{error:#}")}));
                        continue;
                    }
                };
                match reload(&loader_head, path, architecture, device) {
                    Ok(result) => reply(request, 200, &result),
                    Err(error) => reply(request, 422, &json!({"error": format!("{error:#}")})),
                }
            }
        });
        let writer = store.map(|store| {
            let (sender, batches) = mpsc::sync_channel::<(batch::Writes, mpsc::Sender<()>)>(2);
            scope.spawn(move || {
                for (batch, done) in batches {
                    batch.flush(store);
                    drop(done);
                }
            });
            sender
        });
        let scorer = batch::Scorer {
            writer,
            pending_writes: Default::default(),
            model,
            jobs,
            store,
            device,
            encoder_batch,
            allowed_dirs,
        };
        let active = &active;
        let watchdog = &watchdog;
        scope.spawn(move || {
            let _worker = WorkerGuard(watchdog);
            scorer.run(receiver, active, watchdog);
        });
        let workers: Vec<_> = (0..jobs)
            .map(|_| {
                let queue = queue.clone();
                let requests = &requests;
                let live = Arc::clone(&live);
                scope.spawn(move || {
                    loop {
                        let next = requests.lock().unwrap().recv();
                        let Ok((mut request, _active)) = next else { break };
                        let head = current(&live);
                        let path = request.url().split('?').next().unwrap_or(request.url());
                        match (request.method(), path) {
                            (&Method::Post, "/v1/heatmap") if architecture.uses_fusion_v03() => {
                                let params = parse_heatmap_query(request.url());
                                match params {
                                    Err(error) => {
                                        reply(request, 400, &json!({"error":format!("{error:#}")}));
                                    }
                                    Ok((target_head, subpixel, rating)) => {
                                        let mut bytes = Vec::new();
                                        let read = request
                                            .as_reader()
                                            .take((image_input::MAX_FILE_BYTES + 1) as u64)
                                            .read_to_end(&mut bytes);
                                        if bytes.len() > image_input::MAX_FILE_BYTES {
                                            reply(
                                                request,
                                                413,
                                                &json!({"error":"image exceeds 64 MiB"}),
                                            );
                                        } else if read.is_err() || bytes.is_empty() {
                                            reply(
                                                request,
                                                400,
                                                &json!({"error":"expected image bytes"}),
                                            );
                                        } else {
                                            let job = Job::Heatmap(HeatmapRequest {
                                                bytes,
                                                head: target_head,
                                                subpixel,
                                                rating,
                                            });
                                            match score(&queue, &head, vec![job], false) {
                                                Ok(Some(result)) => {
                                                    let item = &result[0];
                                                    let status = if item.get("error").is_some() {
                                                        if item.get("code").and_then(Value::as_str)
                                                            == Some("invalid_image")
                                                        {
                                                            422
                                                        } else {
                                                            500
                                                        }
                                                    } else {
                                                        200
                                                    };
                                                    reply(request, status, item);
                                                }
                                                Ok(None) => unreachable!(
                                                    "foreground requests are always admitted"
                                                ),
                                                Err((status, error)) => {
                                                    reply(request, status, &json!({"error":error}))
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            (&Method::Post, "/v1/embeddings") if architecture.uses_fusion_v03() => {
                                let mut bytes = Vec::new();
                                let read = request
                                    .as_reader()
                                    .take((image_input::MAX_FILE_BYTES + 1) as u64)
                                    .read_to_end(&mut bytes);
                                if bytes.len() > image_input::MAX_FILE_BYTES {
                                    reply(request, 413, &json!({"error":"image exceeds 64 MiB"}));
                                } else if read.is_err() || bytes.is_empty() {
                                    reply(request, 400, &json!({"error":"expected image bytes"}));
                                } else {
                                    match score(&queue, &head, vec![Job::Embedding(bytes)], false)
                                    {
                                        Ok(Some(result)) => {
                                            let item = &result[0];
                                            let status = if item.get("error").is_some() {
                                                if item.get("code").and_then(Value::as_str)
                                                    == Some("invalid_image")
                                                {
                                                    422
                                                } else {
                                                    500
                                                }
                                            } else {
                                                200
                                            };
                                            reply(request, status, item);
                                        }
                                        Ok(None) => {
                                            unreachable!("foreground requests are always admitted")
                                        }
                                        Err((status, error)) => reply(request, status, &json!({"error":error})),
                                    }
                                }
                            }
                            (&Method::Post, "/score" | "/score-batch" | "/score-idle-batch")
                                if head.scoring.import.is_none() =>
                            {
                                reply(
                                    request,
                                    503,
                                    &json!({"error":"scoring requires an imported head"}),
                                );
                            }
                            (&Method::Post, "/score") => {
                                let input = (|| -> Result<ScoreRequest> {
                                    let input: ScoreRequest = input(&mut request)?;
                                    ensure!(
                                        input.file.is_some(),
                                        "expected an absolute image path"
                                    );
                                    input.validate_path()?;
                                    Ok(input)
                                })();
                                match input {
                                    Ok(input) => {
                                        match score(&queue, &head, vec![Job::Score(input)], false)
                                        {
                                            Ok(Some(result)) => {
                                                let item = &result[0];
                                                let status = if item.get("error").is_some() {
                                                    if item.get("code").and_then(Value::as_str)
                                                        == Some("invalid_image")
                                                    {
                                                        422
                                                    } else {
                                                        500
                                                    }
                                                } else {
                                                    200
                                                };
                                                reply(request, status, item);
                                            }
                                            Ok(None) => unreachable!(
                                                "foreground requests are always admitted"
                                            ),
                                            Err((status, error)) => reply(request, status, &json!({"error":error})),
                                        }
                                    }
                                    Err(error) => {
                                        reply(request, 400, &json!({"error":format!("{error:#}")}))
                                    }
                                }
                            }
                            (&Method::Post, "/score-batch" | "/score-idle-batch") => {
                                let idle = request.url() == "/score-idle-batch";
                                let file_limit = if idle {
                                    encoder_batch
                                } else {
                                    batch::FILE_REQUEST_LIMIT
                                };
                                match input::<Vec<ScoreRequest>>(&mut request) {
                                    Ok(items)
                                        if !items.is_empty()
                                            && items.len() <= batch::CACHE_REQUEST_LIMIT
                                            && (items.len() <= file_limit
                                                || items
                                                    .iter()
                                                    .all(|item| item.file.is_none())) =>
                                    {
                                        match score(
                                            &queue,
                                            &head,
                                            items.into_iter().map(Job::Score).collect(),
                                            idle,
                                        ) {
                                            Ok(Some(results)) => reply(
                                                request,
                                                200,
                                                &json!({"results":results,"revision":head.health["revision"]}),
                                            ),
                                            Ok(None) => {
                                                reply(request, 429, &json!({"error":"scorer busy"}))
                                            }
                                            Err((status, error)) => reply(request, status, &json!({"error":error})),
                                        }
                                    }
                                    Ok(_) => reply(
                                        request,
                                        400,
                                        &json!({"error":format!(
                                            "provide 1–{} requests with files or 1–{} MD5 lookups",
                                            file_limit, batch::CACHE_REQUEST_LIMIT,
                                        )}),
                                    ),
                                    Err(error) => {
                                        reply(request, 400, &json!({"error":format!("{error:#}")}))
                                    }
                                }
                            }
                            _ => reply(request, 404, &json!({"error":"unknown scorer endpoint"})),
                        }
                    }
                })
            })
            .collect();
        drop(queue);
        for request in server.incoming_requests() {
            if !authorized(&request, &expected) {
                reply(request, 401, &json!({"error":"invalid scorer token"}));
                continue;
            }
            dispatch(
                request,
                &fixed_health,
                &live,
                &reload_queue,
                &compute,
                active,
                watchdog,
            );
        }
        drop(compute);
        drop(reload_queue);
        for worker in workers {
            worker
                .join()
                .map_err(|_| anyhow::anyhow!("HTTP scorer worker panicked"))?;
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::head::tests::head_fixture;

    fn test_live_head(fingerprint: &str) -> Result<LiveHead> {
        let mut arch = head::Architecture::embedded("0.6")?;
        arch.head_hidden = 4;
        let data = head_fixture(&arch, &[("python_checkpoint_sha256", fingerprint)]);
        let scoring = vision::ScoringHead::load(&data, &arch, None, &Device::Cpu)?;
        let head = HeadSnapshot::new(Path::new("head.safetensors"), &data, scoring)?;
        Ok(Arc::new(RwLock::new(Arc::new(head))))
    }

    #[test]
    fn health_tracks_idle_active_stalled_and_exited_worker() -> Result<()> {
        let live = test_live_head(&"cd".repeat(32))?;
        let active = AtomicUsize::new(0);
        let (compute, _pending) = mpsc::sync_channel(1);
        let (reloads, _loader) = mpsc::sync_channel(1);
        let mut watchdog = ComputeWatchdog::new();
        // Simulate an old batch without sleeping for the production timeout.
        watchdog.origin -= COMPUTE_TIMEOUT + Duration::from_secs(1);
        let server = Server::http("127.0.0.1:0").unwrap();
        let check = |expected: u16| -> Result<()> {
            let url = format!("http://{}/health", server.server_addr());
            let timeout = Duration::from_secs(3);
            let client = thread::spawn(move || -> Result<_> {
                match ureq::get(&url).timeout(timeout).call() {
                    Ok(response) | Err(ureq::Error::Status(_, response)) => Ok(response),
                    Err(error) => Err(error.into()),
                }
            });
            dispatch(
                server
                    .recv_timeout(timeout)?
                    .context("missing health request")?,
                &json!({"status":"ok"}),
                &live,
                &reloads,
                &compute,
                &active,
                &watchdog,
            );
            let response = client.join().unwrap()?;
            assert_eq!(response.status(), expected);
            let body: Value = response.into_json()?;
            if expected == 200 {
                assert_eq!(body["status"], "ok");
            } else {
                assert_eq!(
                    body,
                    json!({"status":"degraded","error":"compute worker stalled"})
                );
            }
            Ok(())
        };
        let worker = WorkerGuard(&watchdog);
        check(200)?;
        let batch = watchdog.start_batch();
        assert_ne!(watchdog.in_flight_since_ms.load(Ordering::Acquire), 0);
        check(200)?;
        watchdog.in_flight_since_ms.store(1, Ordering::Release);
        check(503)?;
        drop(batch);
        check(200)?;
        drop(worker);
        check(503)
    }

    #[test]
    fn panic_clears_batch_and_marks_worker_exited() {
        let watchdog = ComputeWatchdog::new();
        let result = std::panic::catch_unwind(|| {
            let _worker = WorkerGuard(&watchdog);
            let _batch = watchdog.start_batch();
            panic!("simulated compute panic");
        });
        assert!(result.is_err());
        assert_eq!(watchdog.in_flight_since_ms.load(Ordering::Acquire), 0);
        assert!(watchdog.unhealthy());
    }

    #[test]
    fn missing_reply_returns_504_and_disconnection_returns_503() {
        let (ready, first) = mpsc::sync_channel(1);
        ready.send(json!({"ok":true})).unwrap();
        let (_stalled, second) = mpsc::sync_channel(1);
        assert_eq!(
            collect_replies(vec![first, second], Duration::from_millis(5)),
            Err((504, "compute worker timed out"))
        );
        let (sender, reply) = mpsc::sync_channel(1);
        drop(sender);
        assert_eq!(
            collect_replies(vec![reply], COMPUTE_TIMEOUT),
            Err((503, "scorer unavailable"))
        );
    }

    #[test]
    fn full_batch_channel_rejects_work_without_waiting() -> Result<()> {
        let head = current(&test_live_head(&"cd".repeat(32))?);
        let (queue, _receiver) = mpsc::sync_channel(0);
        assert_eq!(
            score(&queue, &head, vec![Job::Embedding(vec![1])], false),
            Err((503, "scorer busy"))
        );
        Ok(())
    }

    #[test]
    fn saturated_compute_queue_preserves_health_reload_and_idle_rejection() -> Result<()> {
        let fingerprint = "cd".repeat(32);
        let live = test_live_head(&fingerprint)?;
        let active = AtomicUsize::new(0);
        let watchdog = ComputeWatchdog::new();
        let (compute, pending) = mpsc::sync_channel(1);
        let (reloads, loader) = mpsc::sync_channel(1);
        let route = |request| {
            dispatch(
                request,
                &json!({"status":"ok"}),
                &live,
                &reloads,
                &compute,
                &active,
                &watchdog,
            )
        };
        for path in ["/score", "/admin/reload-head"] {
            route(
                tiny_http::TestRequest::new()
                    .with_method(Method::Post)
                    .with_path(path)
                    .into(),
            );
        }
        assert_eq!(loader.try_recv()?.url(), "/admin/reload-head");
        let server = Server::http("127.0.0.1:0").unwrap();
        let base = format!("http://{}", server.server_addr());
        let timeout = Duration::from_secs(3);
        let client = thread::spawn(move || -> Result<Value> {
            let health = ureq::get(&format!("{base}/health"))
                .timeout(timeout)
                .call()?
                .into_json()?;
            let idle = ureq::post(&format!("{base}/score-idle-batch"))
                .timeout(timeout)
                .send_string("[]");
            assert!(matches!(idle, Err(ureq::Error::Status(429, _))));
            Ok(health)
        });
        for _ in 0..2 {
            route(
                server
                    .recv_timeout(timeout)?
                    .context("missing HTTP request")?,
            );
        }
        let health = client.join().unwrap()?;
        assert_eq!(health["status"], "ok");
        assert_eq!(health["python_checkpoint_sha256"], fingerprint);
        assert_eq!(pending.try_recv()?.0.url(), "/score");
        assert_eq!(active.load(Ordering::Acquire), 0);
        Ok(())
    }

    #[test]
    fn parse_heatmap_query_validates_parameters() {
        assert_eq!(
            parse_heatmap_query("/v1/heatmap?head=import&subpixel=2").unwrap(),
            (HeatmapHead::Import, 2, None)
        );
        assert_eq!(
            parse_heatmap_query("/v1/heatmap?head=rank&subpixel=1&rating=general").unwrap(),
            (HeatmapHead::Rank, 1, Some("general".into()))
        );
        for bad in [
            "/v1/heatmap",
            "/v1/heatmap?head=bad",
            "/v1/heatmap?head=x&subpixel=3",
            "/v1/heatmap?head=x&rating=nsfw",
            "/v1/heatmap?head=x&extra=1",
        ] {
            assert!(parse_heatmap_query(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn reload_requires_an_object_and_an_optional_absolute_path() {
        let parse = |body| reload_path(&mut tiny_http::TestRequest::new().with_body(body).into());
        assert_eq!(parse("{}").unwrap(), None);
        assert_eq!(
            parse(r#"{"head":"/tmp/head.safetensors"}"#).unwrap(),
            Some(PathBuf::from("/tmp/head.safetensors"))
        );
        for body in [
            "[]",
            "null",
            r#"{"head":"relative"}"#,
            r#"{"head":null}"#,
            r#"{"typo":1}"#,
        ] {
            assert!(parse(body).is_err(), "{body}");
        }
    }

    #[test]
    fn health_follows_standalone_reload_and_xy_rollback() -> Result<()> {
        let mut engine = head::Architecture::embedded("0.6")?;
        engine.head_hidden = 4;
        let dir = crate::tests::unique_temp_dir("standalone-reload");
        let path = dir.join("head.safetensors");
        let live = test_live_head("initial")?;
        let active = AtomicUsize::new(0);
        let (compute, _pending) = mpsc::sync_channel(1);
        let (reloads, _loader) = mpsc::sync_channel(1);
        let watchdog = ComputeWatchdog::new();
        let server = Server::http("127.0.0.1:0").unwrap();
        for (version, data, has_xy) in [
            ("0.7", head::tests::standalone_fixture(&[], 1801, 6)?, false),
            ("0.6", head_fixture(&engine, &[]), true),
        ] {
            fs::write(&path, data)?;
            reload(&live, Some(path.clone()), &engine, &Device::Cpu)?;
            let url = format!("http://{}/health", server.server_addr());
            let timeout = Duration::from_secs(3);
            let client = thread::spawn(move || -> Result<Value> {
                Ok(ureq::get(&url).timeout(timeout).call()?.into_json()?)
            });
            dispatch(
                server
                    .recv_timeout(timeout)?
                    .context("missing health request")?,
                &json!({"status":"ok"}),
                &live,
                &reloads,
                &compute,
                &active,
                &watchdog,
            );
            let health = client.join().unwrap()?;
            assert_eq!(health["architecture"], version);
            assert_eq!(health["has_xy"], has_xy);
            assert_eq!(health["has_rank"], !has_xy);
            assert_eq!(health["idle_scoring"], has_xy);
        }
        fs::remove_dir_all(dir)?;
        Ok(())
    }

    #[test]
    fn reload_pins_previous_snapshot_and_only_publishes_valid_heads() -> Result<()> {
        let mut arch = head::Architecture::embedded("0.6")?;
        arch.head_hidden = 4;
        let dir = crate::tests::unique_temp_dir("reload");
        let initial_path = dir.join("initial.safetensors");
        let next_path = dir.join("next.safetensors");
        let cpu = &Device::Cpu;
        fs::write(&initial_path, head_fixture(&arch, &[]))?;
        let (arch, data, spec) = arch.read_head(&initial_path)?;
        let scoring = vision::ScoringHead::load(&data, &arch, spec.as_ref(), cpu)?;
        let initial = Arc::new(HeadSnapshot::new(&initial_path, &data, scoring)?);
        assert_eq!(
            initial.health.get("python_checkpoint_sha256"),
            Some(&Value::Null)
        );
        let live = Arc::new(RwLock::new(Arc::clone(&initial)));

        fs::write(
            &next_path,
            head_fixture(&arch, &[("import_threshold", "11")]),
        )?;
        assert!(reload(&live, Some(next_path.clone()), &arch, cpu).is_err());
        assert!(Arc::ptr_eq(&current(&live), &initial));

        let fingerprint = "ab".repeat(32);
        fs::write(
            &next_path,
            head_fixture(
                &arch,
                &[
                    ("import_threshold", "2"),
                    ("python_checkpoint_sha256", &fingerprint),
                ],
            ),
        )?;
        let reply = reload(&live, Some(next_path.clone()), &arch, cpu)?;
        let updated = current(&live);
        assert_eq!(reply["ok"], true);
        assert_eq!(reply["import_score_mode"], "regression");
        assert_eq!(reply["revision"], updated.health["revision"]);
        assert_ne!(reply["revision"], initial.health["revision"]);
        assert_eq!(reply["rating_revision"], initial.health["rating_revision"]);
        assert_eq!(updated.health["hot_reload"], true);
        assert_eq!(updated.health["import_threshold"], 2.);
        assert_eq!(updated.health["python_checkpoint_sha256"], fingerprint);
        assert_eq!(initial.scoring.import.as_ref().unwrap().threshold, -2.5);
        assert_eq!(updated.scoring.import.as_ref().unwrap().threshold, 2.);

        fs::write(&next_path, b"broken")?;
        assert!(reload(&live, None, &arch, cpu).is_err());
        assert!(Arc::ptr_eq(&current(&live), &updated));
        fs::write(&next_path, &data)?;
        let reply = reload(&live, None, &arch, cpu)?;
        assert_eq!(reply["revision"], initial.health["revision"]);
        assert_eq!(current(&live).path, next_path);
        assert_eq!(
            current(&live).health.get("python_checkpoint_sha256"),
            Some(&Value::Null)
        );
        fs::remove_dir_all(dir)?;
        Ok(())
    }
}
