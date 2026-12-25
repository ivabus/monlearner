use crate::{
    ImageTooLarge,
    embedding_store::{Cached, ImageDigest, Store, Vectors, WriteItem},
    image_input, load_image, parse_digest, vision,
};
use anyhow::{Context, Result, ensure};
use candle_core::{Device, Tensor};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    collections::VecDeque,
    ffi::OsString,
    fs,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicUsize, Ordering},
        mpsc::{self, Receiver, SyncSender},
    },
    time::{Duration, Instant},
};

pub const FILE_REQUEST_LIMIT: usize = 8;
pub const CACHE_REQUEST_LIMIT: usize = 512;
const BATCH_WAIT: Duration = Duration::from_millis(3);

#[derive(Deserialize)]
pub struct ScoreRequest {
    pub file: Option<String>,
    pub md5: Option<String>,
    pub sha256: Option<String>,
    pub rating: Option<String>,
}

struct Checksums {
    md5: Option<[u8; 16]>,
    sha256: Option<[u8; 32]>,
}

impl ScoreRequest {
    pub fn validate_path(&self) -> Result<()> {
        if let Some(file) = &self.file {
            ensure!(Path::new(file).is_absolute(), "expected an absolute image path");
        } else {
            ensure!(
                self.md5.is_some() || self.sha256.is_some(),
                "embedding lookup requires md5"
            );
        }
        Ok(())
    }

    fn checksums(&self) -> Result<Checksums> {
        let md5 = self
            .md5
            .as_deref()
            .map(|value| -> Result<_> {
                let mut md5 = [0; 16];
                hex::decode_to_slice(value, &mut md5)?;
                Ok(md5)
            })
            .transpose()?;
        let sha256 = self.sha256.as_deref().map(parse_digest).transpose()?;
        Ok(Checksums { md5, sha256 })
    }
}

pub enum Job {
    Score(ScoreRequest),
    Embedding(Vec<u8>),
}

pub struct Work {
    job: Job,
    reply: SyncSender<Value>,
}

pub struct PendingBatch {
    pub work: Vec<Work>,
    pub idle: bool,
}

impl PendingBatch {
    fn busy(self) {
        for job in self.work {
            let _ = job.reply.send(json!({"busy":true}));
        }
    }
}

impl Work {
    pub fn new(job: Job) -> (Self, Receiver<Value>) {
        let (reply, result) = mpsc::sync_channel(1);
        (Self { job, reply }, result)
    }

    fn needs_input(&self) -> bool {
        match &self.job {
            Job::Score(request) => request.file.is_some(),
            Job::Embedding(_) => true,
        }
    }

    fn error(self, message: impl std::fmt::Display) {
        self.error_with_code("scorer_failure", message);
    }

    fn error_with_code(self, code: &str, message: impl std::fmt::Display) {
        let file = match &self.job {
            Job::Score(request) => request.file.as_deref(),
            Job::Embedding(_) => None,
        };
        let _ = self
            .reply
            .send(json!({"file":file,"error":message.to_string(),"code":code}));
    }
}

struct Scored {
    work: Work,
    sha256: Option<[u8; 32]>,
    embedding: Tensor,
}

struct Original {
    work: Work,
    digest: Option<ImageDigest>,
    data: Vec<u8>,
    lookup: bool,
}

impl Original {
    fn read(
        mut work: Work,
        md5: Option<[u8; 16]>,
        sha256: Option<[u8; 32]>,
        allowed_dirs: &[PathBuf],
    ) -> Option<Self> {
        let result = (|| -> Result<_> {
            match &mut work.job {
                Job::Embedding(bytes) => Ok((std::mem::take(bytes), None, false)),
                Job::Score(request) => {
                    let file = request.file.as_ref().unwrap();
                    let open_path = if allowed_dirs.is_empty() {
                        OsString::from(file)
                    } else {
                        let canonical = fs::canonicalize(file)
                            .with_context(|| format!("resolve image path {file}"))?;
                        ensure!(
                            allowed_dirs.iter().any(|dir| canonical.starts_with(dir)),
                            "image path is outside allowed directories"
                        );
                        canonical.into_os_string()
                    };
                    let data = load_image(&open_path)?;
                    let digest = ImageDigest::new(&data);
                    ensure!(
                        md5.is_none_or(|expected| expected == digest.md5)
                            && sha256.is_none_or(|expected| expected == digest.sha256),
                        "original contents differ from the gallery digest"
                    );
                    Ok((data, Some(digest), md5.is_none()))
                }
            }
        })();
        match result {
            Ok((data, digest, lookup)) => Some(Self {
                work,
                digest,
                data,
                lookup,
            }),
            Err(error) => {
                if error.downcast_ref::<ImageTooLarge>().is_some() {
                    work.error_with_code("invalid_image", error);
                } else {
                    work.error(error);
                }
                None
            }
        }
    }

    fn prepare(self, side: usize) -> Option<Input> {
        let image = match image_input::decode(&self.data) {
            Ok(image) => image,
            Err(error) => {
                self.work.error_with_code("invalid_image", error);
                return None;
            }
        };
        match image_input::inputs(&image, side, &Device::Cpu) {
            Ok((dino, siglip)) => Some(Input {
                work: self.work,
                digest: self.digest,
                dino,
                siglip,
            }),
            Err(error) => {
                self.work.error(error);
                None
            }
        }
    }
}

struct Input {
    work: Work,
    digest: Option<ImageDigest>,
    dino: Tensor,
    siglip: Tensor,
}

struct ScoreInput {
    work: Work,
    md5: Option<[u8; 16]>,
    sha256: Option<[u8; 32]>,
}

pub struct Scorer<'a> {
    pub model: &'a vision::Model,
    pub import: Option<&'a vision::ImportHead>,
    pub store: Option<&'a Store>,
    pub device: &'a Device,
    pub revision: &'a Value,
    pub encoder_batch: usize,
    pub allowed_dirs: &'a [PathBuf],
    pub writer: Option<SyncSender<(Vec<WriteItem>, mpsc::Sender<()>)>>,
    pub pending_writes: std::cell::RefCell<Vec<(Vec<[u8; 16]>, Receiver<()>)>>,
}

impl Scorer<'_> {
    fn preempt_cached(&self, pending: &mut VecDeque<PendingBatch>, receiver: &Receiver<PendingBatch>) {
        // At most one foreground cache batch per encoder step. HTTP workers
        // each have at most one outstanding batch, so pending stays bounded.
        pending.extend(receiver.try_iter());
        if let Some(i) = pending
            .iter()
            .position(|b| !b.idle && b.work.iter().all(|w| !w.needs_input()))
        {
            let batch = pending.remove(i).unwrap();
            let remaining = self.resolve_cached(batch.work);
            debug_assert!(remaining.is_empty());
        }
    }

    pub fn run(&self, receiver: Receiver<PendingBatch>, active: &AtomicUsize) {
        let mut pending = VecDeque::new();
        while let Some(batch) = pending.pop_front().or_else(|| receiver.recv().ok()) {
            if batch.idle {
                if active.load(Ordering::Acquire) > 1 {
                    batch.busy();
                } else {
                    self.process(batch.work, &mut || {
                        self.preempt_cached(&mut pending, &receiver);
                    });
                }
                continue;
            }
            let mut work = batch.work;
            let deadline = Instant::now() + BATCH_WAIT;
            let mut files = work.iter().filter(|job| job.needs_input()).count();
            while work.len() < CACHE_REQUEST_LIMIT {
                match pending.pop_front().or_else(|| {
                    receiver
                        .recv_timeout(deadline.saturating_duration_since(Instant::now()))
                        .ok()
                }) {
                    Some(batch) if batch.idle => batch.busy(),
                    Some(batch) => {
                        let additional = batch.work.iter().filter(|job| job.needs_input()).count();
                        if work.len() + batch.work.len() > CACHE_REQUEST_LIMIT
                            || files + additional > FILE_REQUEST_LIMIT
                        {
                            pending.push_front(batch);
                            break;
                        }
                        files += additional;
                        work.extend(batch.work);
                    }
                    None => break,
                }
            }
            self.process(work, &mut || {
                self.preempt_cached(&mut pending, &receiver);
            });
        }
    }

    fn lookup(&self, keys: &[[u8; 16]]) -> Result<Vec<Option<Cached>>> {
        // Reads of just-scored images must see the preceding successful write.
        self.pending_writes.borrow_mut().retain(|(writing, done)| {
            if writing.iter().any(|key| keys.contains(key)) {
                let _ = done.recv();
                false
            } else {
                matches!(done.try_recv(), Err(mpsc::TryRecvError::Empty))
            }
        });
        match self.store {
            Some(store) => store.lookup(keys),
            None => Ok((0..keys.len()).map(|_| None).collect()),
        }
    }

    fn resolve_cached(&self, work: Vec<Work>) -> Vec<ScoreInput> {
        let mut score_inputs = Vec::new();
        let mut encode_inputs = Vec::new();
        for work in work {
            match &work.job {
                Job::Embedding(_) => encode_inputs.push(ScoreInput {
                    work,
                    md5: None,
                    sha256: None,
                }),
                Job::Score(request) => {
                    match request.validate_path().and_then(|_| request.checksums()) {
                        Ok(Checksums { md5, sha256 }) => {
                            score_inputs.push(ScoreInput { work, md5, sha256 })
                        }
                        Err(error) => work.error(error),
                    }
                }
            }
        }
        let keys: Vec<_> = score_inputs.iter().filter_map(|input| input.md5).collect();
        let found = self.lookup(&keys);
        let mut hits = Vec::new();
        let (mut found, store_error) = match found {
            Ok(entries) => (entries.into_iter(), None),
            Err(error) => (Vec::new().into_iter(), Some(error)),
        };
        for ScoreInput { work, md5, sha256 } in score_inputs {
            let Job::Score(request) = &work.job else {
                unreachable!()
            };
            if md5.is_some()
                && let Some(Some(cached)) = found.next()
                && sha256.is_none_or(|sha| cached.sha256 == Some(sha))
            {
                hits.push(Scored {
                    work,
                    sha256: cached.sha256,
                    embedding: cached.embedding,
                });
            } else if request.file.is_some() {
                encode_inputs.push(ScoreInput { work, md5, sha256 });
            } else if md5.is_some()
                && let Some(error) = &store_error
            {
                work.error(error);
            } else {
                let _ = work.reply.send(json!({"cache_miss":true,"md5":request.md5,"sha256":request.sha256,"revision":self.revision}));
            }
        }
        self.score(hits);
        encode_inputs
    }

    fn process(&self, work: Vec<Work>, yield_to_cache: &mut dyn FnMut()) {
        let mut originals = Vec::new();
        let mut bytes = 0;
        for ScoreInput { work, md5, sha256 } in self.resolve_cached(work) {
            if let Some(item) = Original::read(work, md5, sha256, self.allowed_dirs) {
                bytes += item.data.len();
                originals.push(item);
                // Bound staging to one file budget plus the last file read.
                if bytes >= image_input::MAX_FILE_BYTES {
                    self.process_originals(std::mem::take(&mut originals), yield_to_cache);
                    bytes = 0;
                }
            }
        }
        if !originals.is_empty() {
            self.process_originals(originals, yield_to_cache);
        }
    }

    fn process_originals(&self, originals: Vec<Original>, yield_to_cache: &mut dyn FnMut()) {
        let keys: Vec<_> = originals
            .iter()
            .filter(|o| o.lookup)
            .map(|o| o.digest.as_ref().unwrap().md5)
            .collect();
        // On store failure fall back to the already verified original bytes.
        let mut cached = self.lookup(&keys).unwrap_or_default().into_iter();
        let mut hits = Vec::new();
        let mut misses = Vec::new();
        let mut backfill = Vec::new();
        let mut backfilling = Vec::new();
        for item in originals {
            if item.lookup
                && let Some(Some(hit)) = cached.next()
            {
                let digest = item.digest.as_ref().unwrap();
                let sha = digest.sha256;
                if hit.sha256.is_none_or(|stored| sha == stored) {
                    // Backfill missing sha256/file_size metadata into MonEmbedDB so
                    // subsequent hash-only MD5+SHA256 lookups succeed.
                    if hit.sha256.is_none()
                        && self.writer.is_some()
                        && let Ok(write_item) = WriteItem::new(digest.clone(), &hit.embedding)
                    {
                        backfilling.push(digest.md5);
                        backfill.push(write_item);
                    }
                    hits.push(Scored {
                        work: item.work,
                        sha256: Some(sha),
                        embedding: hit.embedding,
                    });
                    continue;
                }
            }
            misses.push(item);
        }
        if !backfill.is_empty()
            && let Some(writer) = &self.writer
        {
            let (done_tx, done_rx) = mpsc::channel();
            if writer.send((backfill, done_tx)).is_ok() {
                self.pending_writes.borrow_mut().push((backfilling, done_rx));
            }
        }
        self.score(hits);
        let side = self.model.image_size();
        if misses.is_empty() {
            return;
        }
        let single_batch = misses.len() <= self.encoder_batch;
        let prepared = misses
            .into_iter()
            .filter_map(move |item| item.prepare(side));
        if single_batch {
            self.encode(prepared.collect());
            yield_to_cache();
            return;
        }
        // Decode/resize on one CPU worker, overlapping the next originals with
        // encoding without accumulating unbounded pixel buffers or GPU jobs.
        std::thread::scope(|scope| {
            let (send, recv) = mpsc::sync_channel(self.encoder_batch);
            scope.spawn(move || {
                for input in prepared {
                    if send.send(input).is_err() {
                        break;
                    }
                }
            });
            let mut batches = recv.into_iter();
            loop {
                let inputs: Vec<_> = batches.by_ref().take(self.encoder_batch).collect();
                if inputs.is_empty() {
                    break;
                }
                self.encode(inputs);
                yield_to_cache();
            }
        });
    }

    fn encode(&self, inputs: Vec<Input>) {
        if inputs.is_empty() {
            return;
        }
        let encoded = (|| -> Result<Tensor> {
            let dino = Tensor::stack(&inputs.iter().map(|item| &item.dino).collect::<Vec<_>>(), 0)?;
            let siglip = Tensor::stack(
                &inputs.iter().map(|item| &item.siglip).collect::<Vec<_>>(),
                0,
            )?;
            Ok(self.model.embeddings(
                &dino.to_device(self.device)?,
                &siglip.to_device(self.device)?,
            )?)
        })();
        let encoded = match encoded {
            Ok(result) => result,
            Err(error) if inputs.len() > 1 => {
                eprintln!("embedding batch failed; retrying individually: {error:#}");
                for input in inputs {
                    self.encode(vec![input]);
                }
                return;
            }
            Err(error) => {
                for input in inputs {
                    input.work.error(&error);
                }
                return;
            }
        };
        let mut hits = Vec::new();
        let mut writes = Vec::new();
        let mut writing = Vec::new();
        for (index, input) in inputs.into_iter().enumerate() {
            let embedding = match encoded.narrow(0, index, 1) {
                Ok(embedding) => embedding,
                Err(error) => {
                    input.work.error(error);
                    continue;
                }
            };
            if let Some(digest) = input.digest {
                let sha256 = digest.sha256;
                if self.store.is_some() {
                    let key = digest.md5;
                    match WriteItem::new(digest, &embedding) {
                        Ok(item) => {
                            writes.push(item);
                            writing.push(key);
                        }
                        Err(error) => eprintln!("prepare monembeddb write: {error:#}"),
                    }
                }
                hits.push(Scored {
                    work: input.work,
                    sha256: Some(sha256),
                    embedding,
                });
            } else {
                match Vectors::from_tensor(&embedding)
                    .and_then(|vectors| Ok(serde_json::to_value(vectors)?))
                {
                    Ok(vectors) => {
                        let _ = input.work.reply.send(vectors);
                    }
                    Err(error) => input.work.error(error),
                }
            }
        }
        self.score(hits);
        if !writes.is_empty()
            && let Some(writer) = &self.writer
        {
            // Backpressure when the cache is slow; never grow the queue or drop writes.
            let (done, wait) = mpsc::channel();
            if writer.send((writes, done)).is_err() {
                eprintln!("monembeddb writer stopped");
            } else {
                self.pending_writes.borrow_mut().push((writing, wait));
            }
        }
    }

    fn score(&self, hits: Vec<Scored>) {
        if hits.is_empty() {
            return;
        }
        let result = (|| -> Result<_> {
            let import = self
                .import
                .ok_or_else(|| anyhow::anyhow!("import head is unavailable"))?;
            let features = Tensor::cat(
                &hits.iter().map(|hit| &hit.embedding).collect::<Vec<_>>(),
                0,
            )?
            .to_device(self.device)?;
            let xy = self.model.normalized_scores(&features)?;
            let ratings: Vec<_> = hits
                .iter()
                .map(|hit| match &hit.work.job {
                    Job::Score(request) => request.rating.as_deref(),
                    Job::Embedding(_) => unreachable!(),
                })
                .collect();
            let scores = import.scores(&features, &xy, &ratings)?;
            Ok((xy.to_vec2::<f32>()?, scores, import))
        })();
        let (xy, scores, import) = match result {
            Ok(result) => result,
            Err(error) => {
                for hit in hits {
                    hit.work.error(&error);
                }
                return;
            }
        };
        for ((hit, xy), score) in hits.into_iter().zip(xy).zip(scores) {
            if !import.score_mode.range().contains(&f64::from(score))
                || xy.iter().any(|value| !value.is_finite())
            {
                hit.work.error("invalid prediction");
                continue;
            }
            let Job::Score(request) = &hit.work.job else {
                unreachable!()
            };
            let _ = hit.work.reply.send(json!({
                "file":request.file, "x":f64::from(xy[0]*20.0-10.0), "y":f64::from(xy[1]*20.0-10.0),
                "import_score":score, "import_threshold":import.threshold, "import_band":import.band,
                "import_score_mode":import.score_mode,
                "sha256":hit.sha256.map(hex::encode), "revision":self.revision,
            }));
        }
    }
}
