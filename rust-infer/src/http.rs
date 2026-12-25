use crate::{
    batch::{self, Job, PendingBatch, ScoreRequest, Work},
    embedding_store, image_input, vision,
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
        atomic::{AtomicUsize, Ordering},
        mpsc,
    },
    thread,
};
use tiny_http::{Header, Method, Request, Response, Server, StatusCode};

const MAX_REQUEST: u64 = 128 * 1024;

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

fn score(
    queue: &mpsc::SyncSender<PendingBatch>,
    active: &AtomicUsize,
    requests: Vec<Job>,
    idle: bool,
) -> Result<Option<Vec<Value>>> {
    if idle {
        if active
            .compare_exchange(0, 1, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return Ok(None);
        }
    } else {
        active.fetch_add(1, Ordering::AcqRel);
    }
    let _request = ActiveRequest(active);
    let (work, responses): (Vec<_>, Vec<_>) = requests.into_iter().map(Work::new).unzip();
    queue
        .send(PendingBatch { work, idle })
        .context("scorer unavailable")?;
    let results = responses
        .into_iter()
        .map(|reply| reply.recv().context("scorer unavailable"))
        .collect::<Result<Vec<_>>>()?;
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

#[allow(clippy::too_many_arguments)]
pub fn serve(
    address: SocketAddr,
    jobs: usize,
    token_file: &Path,
    model: &vision::Model,
    import: Option<&vision::ImportHead>,
    store: Option<&embedding_store::Store>,
    device: &Device,
    encoder_batch: usize,
    allowed_dirs: &[PathBuf],
    health: Value,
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
    let revision = &health["revision"];
    let (queue, receiver) = mpsc::sync_channel::<PendingBatch>(jobs);
    let active = AtomicUsize::new(0);
    eprintln!(
        "MonLearner HTTP listening on {address}, {jobs} workers, encoder batch {encoder_batch}"
    );
    thread::scope(|scope| {
        let writer = store.map(|store| {
            let (sender, batches) = mpsc::sync_channel::<(
                Vec<crate::embedding_store::WriteItem>,
                mpsc::Sender<()>,
            )>(2);
            scope.spawn(move || {
                for (batch, done) in batches {
                    if let Err(error) = store.write(&batch) {
                        if batch.len() > 1 {
                            eprintln!("write monembeddb batch failed, retrying individually: {error:#}");
                            for item in batch {
                                if let Err(item_err) = store.write(&[item]) {
                                    eprintln!("write monembeddb item: {item_err:#}");
                                }
                            }
                        } else {
                            eprintln!("write monembeddb: {error:#}");
                        }
                    }
                    drop(done);
                }
            });
            sender
        });
        let scorer = batch::Scorer {
            writer,
            pending_writes: Default::default(),
            model,
            import,
            store,
            device,
            revision,
            encoder_batch,
            allowed_dirs,
        };
        let active = &active;
        scope.spawn(move || scorer.run(receiver, active));
        let workers: Vec<_> = (0..jobs)
            .map(|_| {
                let queue = queue.clone();
                let server = &server;
                let health = &health;
                scope.spawn(move || {
                    for mut request in server.incoming_requests() {
                        if !authorized(&request, &expected) {
                            reply(request, 401, &json!({"error":"invalid scorer token"}));
                            continue;
                        }
                        match (request.method(), request.url()) {
                            (&Method::Get, "/health") => reply(request, 200, health),
                            (&Method::Post, "/v1/embeddings") if health["embeddings"] == true => {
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
                                    match score(&queue, active, vec![Job::Embedding(bytes)], false)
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
                                        Err(error) => reply(
                                            request,
                                            503,
                                            &json!({"error":format!("{error:#}")}),
                                        ),
                                    }
                                }
                            }
                            (&Method::Post, "/score" | "/score-batch" | "/score-idle-batch")
                                if import.is_none() =>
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
                                        match score(&queue, active, vec![Job::Score(input)], false)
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
                                            Err(error) => reply(
                                                request,
                                                503,
                                                &json!({"error":format!("{error:#}")}),
                                            ),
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
                                            active,
                                            items.into_iter().map(Job::Score).collect(),
                                            idle,
                                        ) {
                                            Ok(Some(results)) => reply(
                                                request,
                                                200,
                                                &json!({"results":results,"revision":revision}),
                                            ),
                                            Ok(None) => {
                                                reply(request, 429, &json!({"error":"scorer busy"}))
                                            }
                                            Err(error) => reply(
                                                request,
                                                503,
                                                &json!({"error":format!("{error:#}")}),
                                            ),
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
        for worker in workers {
            worker
                .join()
                .map_err(|_| anyhow::anyhow!("HTTP scorer worker panicked"))?;
        }
        Ok(())
    })
}
