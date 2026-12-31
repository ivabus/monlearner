use crate::{
    ImageTooLarge,
    embedding_store::{CACHE_TIMEOUT, Cached, ImageDigest, Store, Vectors, WriteItem},
    heatmap::{self, HeatmapRequest},
    http::{ComputeWatchdog, HeadSnapshot},
    image_input, load_image, parse_digest,
    vision::{self, CpuAttentionPool},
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
        Arc,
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
    #[serde(default)]
    pub no_cache: bool,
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
            ensure!(
                Path::new(file).is_absolute(),
                "expected an absolute image path"
            );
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
    Heatmap(HeatmapRequest),
}

pub struct Work {
    job: Job,
    reply: SyncSender<Value>,
}

pub struct PendingBatch {
    pub head: Arc<HeadSnapshot>,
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
            Job::Embedding(_) | Job::Heatmap(_) => true,
        }
    }

    fn cache_score(&self) -> bool {
        matches!(&self.job, Job::Score(request) if !request.no_cache)
    }

    fn error(self, message: impl std::fmt::Display) {
        self.error_with_code("scorer_failure", message);
    }

    fn error_with_code(self, code: &str, message: impl std::fmt::Display) {
        let file = match &self.job {
            Job::Score(request) => request.file.as_deref(),
            Job::Embedding(_) | Job::Heatmap(_) => None,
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

fn read_batch(tensor: &Tensor, rows: usize, width: usize) -> Result<Vec<f32>> {
    ensure!(tensor.dims2()? == (rows, width), "unexpected batch shape");
    Ok(tensor.flatten_all()?.to_vec1::<f32>()?)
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
                Job::Heatmap(_) => unreachable!("heatmaps bypass Original::read"),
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
                    Ok((data, Some(digest), !request.no_cache && md5.is_none()))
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

pub enum Writes {
    Embeddings(Vec<WriteItem>),
    Metadata(Vec<ImageDigest>),
}

impl Writes {
    pub fn flush(self, store: &Store) {
        let result = match self {
            Self::Embeddings(items) => store.write(&items),
            Self::Metadata(items) => store.write_metadata(&items),
        };
        if let Err(error) = result {
            eprintln!("write monembeddb: {error:#}");
        }
    }
}

type PendingWrite = (Vec<[u8; 16]>, Receiver<()>);

pub trait Encoder: Sync {
    fn image_size(&self) -> usize;
    fn is_fusion_v03(&self) -> bool;
    fn embeddings(&self, dino: &Tensor, siglip: &Tensor) -> candle_core::Result<Tensor>;
    fn patch_tokens(
        &self,
        dino: &Tensor,
        siglip: &Tensor,
    ) -> candle_core::Result<(Tensor, Tensor, CpuAttentionPool)>;
}

impl Encoder for vision::Model {
    fn image_size(&self) -> usize {
        self.image_size()
    }

    fn is_fusion_v03(&self) -> bool {
        self.is_fusion_v03()
    }

    fn embeddings(&self, dino: &Tensor, siglip: &Tensor) -> candle_core::Result<Tensor> {
        self.embeddings(dino, siglip)
    }

    fn patch_tokens(
        &self,
        dino: &Tensor,
        siglip: &Tensor,
    ) -> candle_core::Result<(Tensor, Tensor, CpuAttentionPool)> {
        self.patch_tokens(dino, siglip)
    }
}

pub struct Scorer<'a> {
    pub model: &'a dyn Encoder,
    pub store: Option<&'a Store>,
    pub device: &'a Device,
    pub jobs: usize,
    pub encoder_batch: usize,
    pub allowed_dirs: &'a [PathBuf],
    pub writer: Option<SyncSender<(Writes, mpsc::Sender<()>)>>,
    pub pending_writes: std::cell::RefCell<Vec<PendingWrite>>,
}

impl Scorer<'_> {
    fn preempt_cached(
        &self,
        pending: &mut VecDeque<PendingBatch>,
        receiver: &Receiver<PendingBatch>,
    ) {
        // Timed-out HTTP workers can submit more work while old batches remain.
        // Bound the local backlog as well as the channel.
        pending.extend(
            receiver
                .try_iter()
                .take(self.jobs.saturating_sub(pending.len())),
        );
        if let Some(i) = pending
            .iter()
            .position(|b| !b.idle && b.work.iter().all(|w| !w.needs_input()))
        {
            let batch = pending.remove(i).unwrap();
            let remaining = self.resolve_cached(&batch.head, batch.work);
            debug_assert!(remaining.is_empty());
        }
    }

    pub fn run(
        &self,
        receiver: Receiver<PendingBatch>,
        active: &AtomicUsize,
        watchdog: &ComputeWatchdog,
    ) {
        let mut pending = VecDeque::new();
        while let Some(batch) = pending.pop_front().or_else(|| receiver.recv().ok()) {
            let _batch = watchdog.start_batch();
            if batch.idle {
                if active.load(Ordering::Acquire) > 1 {
                    batch.busy();
                } else {
                    self.process(&batch.head, batch.work, &mut || {
                        self.preempt_cached(&mut pending, &receiver);
                    });
                }
                continue;
            }
            let head = batch.head;
            let mut work = batch.work;
            let deadline = Instant::now() + BATCH_WAIT;
            let mut files = work.iter().filter(|job| job.needs_input()).count();
            while self.jobs > 1 && work.len() < CACHE_REQUEST_LIMIT {
                match pending.pop_front().or_else(|| {
                    receiver
                        .recv_timeout(deadline.saturating_duration_since(Instant::now()))
                        .ok()
                }) {
                    Some(batch) if batch.idle => batch.busy(),
                    Some(batch) => {
                        let additional = batch.work.iter().filter(|job| job.needs_input()).count();
                        if !Arc::ptr_eq(&head, &batch.head)
                            || work.len() + batch.work.len() > CACHE_REQUEST_LIMIT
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
            self.process(&head, work, &mut || {
                self.preempt_cached(&mut pending, &receiver);
            });
        }
    }

    fn lookup(&self, keys: &[[u8; 16]]) -> Result<Vec<Option<Cached>>> {
        // Reads of just-scored images must see the preceding successful write.
        let deadline = Instant::now() + CACHE_TIMEOUT;
        let mut timed_out = false;
        self.pending_writes.borrow_mut().retain(|(writing, done)| {
            if writing.iter().any(|key| keys.contains(key)) {
                let remaining = deadline.saturating_duration_since(Instant::now());
                let pending = matches!(
                    done.recv_timeout(remaining),
                    Err(mpsc::RecvTimeoutError::Timeout)
                );
                timed_out |= pending;
                pending
            } else {
                matches!(done.try_recv(), Err(mpsc::TryRecvError::Empty))
            }
        });
        ensure!(!timed_out, "monembeddb pending write timed out");
        match self.store {
            Some(store) => store.lookup(keys),
            None => Ok((0..keys.len()).map(|_| None).collect()),
        }
    }

    fn resolve_cached(&self, head: &HeadSnapshot, work: Vec<Work>) -> Vec<ScoreInput> {
        let mut score_inputs = Vec::new();
        let mut encode_inputs = Vec::new();
        for work in work {
            match &work.job {
                Job::Heatmap(_) => unreachable!("heatmaps are handled before resolve_cached"),
                Job::Embedding(_) => encode_inputs.push(ScoreInput {
                    work,
                    md5: None,
                    sha256: None,
                }),
                Job::Score(request) => {
                    match request.validate_path().and_then(|_| request.checksums()) {
                        Ok(Checksums { md5, sha256 })
                            if request.no_cache && request.file.is_some() =>
                        {
                            // Keep both digests for verification, but never resolve a sample by hash.
                            encode_inputs.push(ScoreInput { work, md5, sha256 })
                        }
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
        let mut backfill = Vec::new();
        for ScoreInput { work, md5, sha256 } in score_inputs {
            let Job::Score(request) = &work.job else {
                unreachable!()
            };
            if let Some(cached) = md5.and_then(|_| found.next().flatten()) {
                if sha256.is_none_or(|sha| cached.sha256 == Some(sha)) {
                    hits.push(Scored {
                        work,
                        sha256: cached.sha256,
                        embedding: cached.embedding,
                    });
                    continue;
                }
                if cached.sha256.is_none() && request.file.is_some() {
                    // Verify both requested hashes before attaching a missing SHA-256.
                    // Never trust a caller-supplied digest alone for a backfill.
                    if let Some(original) = Original::read(work, md5, sha256, self.allowed_dirs) {
                        backfill.push(original.digest.unwrap());
                        hits.push(Scored {
                            work: original.work,
                            sha256,
                            embedding: cached.embedding,
                        });
                    }
                    continue;
                }
            }
            if request.file.is_some() {
                encode_inputs.push(ScoreInput { work, md5, sha256 });
            } else if md5.is_some()
                && let Some(error) = &store_error
            {
                work.error(error);
            } else {
                let _ = work.reply.send(json!({"cache_miss":true,"md5":request.md5,"sha256":request.sha256,"revision":head.health["revision"]}));
            }
        }
        self.enqueue(Writes::Metadata(backfill));
        self.score(head, hits);
        encode_inputs
    }

    fn process(&self, head: &HeadSnapshot, work: Vec<Work>, yield_to_cache: &mut dyn FnMut()) {
        let mut heatmaps = Vec::new();
        let mut rest = Vec::with_capacity(work.len());
        for item in work {
            if matches!(item.job, Job::Heatmap(_)) {
                heatmaps.push(item);
            } else {
                rest.push(item);
            }
        }
        let mut originals = Vec::new();
        let mut bytes = 0;
        for ScoreInput { work, md5, sha256 } in self.resolve_cached(head, rest) {
            if let Some(item) = Original::read(work, md5, sha256, self.allowed_dirs) {
                bytes += item.data.len();
                originals.push(item);
                // Bound staging to one file budget plus the last file read.
                if bytes >= image_input::MAX_FILE_BYTES {
                    self.process_originals(head, std::mem::take(&mut originals), yield_to_cache);
                    bytes = 0;
                }
            }
        }
        if !originals.is_empty() {
            self.process_originals(head, originals, yield_to_cache);
        }
        for item in heatmaps {
            let Work { job, reply } = item;
            let Job::Heatmap(request) = job else {
                unreachable!()
            };
            let result = heatmap::compute(self.model, head, &request, self.device, self.encoder_batch);
            let _ = reply.send(result);
            yield_to_cache();
        }
    }

    fn process_originals(
        &self,
        head: &HeadSnapshot,
        originals: Vec<Original>,
        yield_to_cache: &mut dyn FnMut(),
    ) {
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
        for item in originals {
            if item.lookup
                && let Some(Some(hit)) = cached.next()
            {
                let digest = item.digest.as_ref().unwrap();
                let sha = digest.sha256;
                if hit.sha256.is_none_or(|stored| sha == stored) {
                    // Backfill missing sha256/file_size metadata into MonEmbedDB so
                    // subsequent hash-only MD5+SHA256 lookups succeed.
                    if hit.sha256.is_none() {
                        backfill.push(digest.clone());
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
        self.enqueue(Writes::Metadata(backfill));
        self.score(head, hits);
        let side = self.model.image_size();
        if misses.is_empty() {
            return;
        }
        let single_batch = misses.len() <= self.encoder_batch;
        let prepared = misses
            .into_iter()
            .filter_map(move |item| item.prepare(side));
        if single_batch {
            self.encode(head, prepared.collect());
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
                self.encode(head, inputs);
                yield_to_cache();
            }
        });
    }

    fn encode(&self, head: &HeadSnapshot, inputs: Vec<Input>) {
        if inputs.is_empty() {
            return;
        }
        let encoded = (|| -> Result<_> {
            let dino = Tensor::stack(&inputs.iter().map(|item| &item.dino).collect::<Vec<_>>(), 0)?;
            let siglip = Tensor::stack(
                &inputs.iter().map(|item| &item.siglip).collect::<Vec<_>>(),
                0,
            )?;
            let encoded = self.model.embeddings(
                &dino.to_device(self.device)?,
                &siglip.to_device(self.device)?,
            )?;
            // Reading a narrowed Metal row copies its entire backing buffer.
            // Keep scoring on device and share one host copy for writes and replies.
            let width = encoded.dim(1)?;
            let host = if inputs.iter().any(|item| {
                item.digest.is_none() || (self.store.is_some() && item.work.cache_score())
            }) {
                read_batch(&encoded, inputs.len(), width)?
            } else {
                Vec::new()
            };
            Ok((encoded, host, width))
        })();
        let (encoded, host, width) = match encoded {
            Ok(result) => result,
            Err(error) if inputs.len() > 1 => {
                eprintln!("embedding batch failed; retrying individually: {error:#}");
                for input in inputs {
                    self.encode(head, vec![input]);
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
        for (index, input) in inputs.into_iter().enumerate() {
            let row = || &host[index * width..(index + 1) * width];
            if let Some(digest) = input.digest {
                let embedding = match encoded.narrow(0, index, 1) {
                    Ok(embedding) => embedding,
                    Err(error) => {
                        input.work.error(error);
                        continue;
                    }
                };
                let sha256 = digest.sha256;
                if self.store.is_some() && input.work.cache_score() {
                    match WriteItem::from_slice(digest, row()) {
                        Ok(item) => writes.push(item),
                        Err(error) => eprintln!("prepare monembeddb write: {error:#}"),
                    }
                }
                hits.push(Scored {
                    work: input.work,
                    sha256: Some(sha256),
                    embedding,
                });
            } else {
                match Vectors::from_slice(row())
                    .and_then(|vectors| Ok(serde_json::to_value(vectors)?))
                {
                    Ok(vectors) => {
                        let _ = input.work.reply.send(vectors);
                    }
                    Err(error) => input.work.error(error),
                }
            }
        }
        self.score(head, hits);
        self.enqueue(Writes::Embeddings(writes));
    }

    fn enqueue(&self, writes: Writes) {
        let Some(writer) = &self.writer else { return };
        let writing: Vec<_> = match &writes {
            Writes::Embeddings(items) => items.iter().map(|item| item.digest.md5).collect(),
            Writes::Metadata(items) => items.iter().map(|item| item.md5).collect(),
        };
        if writing.is_empty() {
            return;
        }
        // The cache is optional. A stalled writer must not block unrelated scores.
        let (done, wait) = mpsc::channel();
        match writer.try_send((writes, done)) {
            Ok(()) => self.pending_writes.borrow_mut().push((writing, wait)),
            Err(mpsc::TrySendError::Full(_)) => {
                eprintln!("monembeddb writer busy, skipping cache write")
            }
            Err(mpsc::TrySendError::Disconnected(_)) => eprintln!("monembeddb writer stopped"),
        }
    }

    fn score(&self, head: &HeadSnapshot, hits: Vec<Scored>) {
        if hits.is_empty() {
            return;
        }
        let result = (|| -> Result<_> {
            let import = head
                .scoring
                .import
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("import head is unavailable"))?;
            let features = Tensor::cat(
                &hits.iter().map(|hit| &hit.embedding).collect::<Vec<_>>(),
                0,
            )?
            .to_device(self.device)?;
            let ratings: Vec<_> = hits
                .iter()
                .map(|hit| match &hit.work.job {
                    Job::Score(request) => request.rating.as_deref(),
                    Job::Embedding(_) | Job::Heatmap(_) => unreachable!(),
                })
                .collect();
            Ok((head.scoring.scores(&features, &ratings)?, import))
        })();
        let (scores, import) = match result {
            Ok(result) => result,
            Err(error) => {
                for hit in hits {
                    hit.work.error(&error);
                }
                return;
            }
        };
        for (hit, scores) in hits.into_iter().zip(scores) {
            let Some(score) = scores.import.filter(|_| scores.is_valid(Some(import))) else {
                hit.work.error("invalid prediction");
                continue;
            };
            let Job::Score(request) = &hit.work.job else {
                unreachable!()
            };
            let mut result = json!({
                "file":request.file, "x":scores.x, "y":scores.y,
                "import_score":score.score, "import_threshold":import.threshold, "import_band":import.band,
                "import_score_mode":import.score_mode,
                "sha256":hit.sha256.map(hex::encode), "revision":head.health["revision"],
            });
            if let Some(std) = score.std {
                result["import_std"] = std.into();
            }
            if let Some(rank) = score.rank {
                result["rank"] = rank.into();
            }
            if let Some(rank_std) = score.rank_std {
                result["rank_std"] = rank_std.into();
            }
            let _ = hit.work.reply.send(result);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        assets::EncoderAssets,
        head::{Architecture, tests::head_fixture},
    };
    use tiny_http::{Response, Server};

    #[test]
    fn flat_xy_preserves_row_pairs_and_rejects_wrong_shapes() -> Result<()> {
        let xy = Tensor::new(&[[0.1f32, 0.3, 0.5], [0.2, 0.4, 0.6]], &Device::Cpu)?.t()?;
        let flat = read_batch(&xy, 3, 2)?;
        assert!(
            flat.as_chunks::<2>()
                .0
                .iter()
                .copied()
                .eq([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]])
        );
        assert!(read_batch(&xy.t()?, 3, 2).is_err());
        Ok(())
    }

    #[test]
    fn fused_readback_preserves_rows_and_encoder_boundaries() -> Result<()> {
        let check = |device: &Device| -> Result<()> {
            let fused = Tensor::arange(0f32, 3584., device)?.reshape((2, 1792))?;
            let flat = read_batch(&fused, 2, 1792)?;
            for (index, row) in flat.as_chunks::<1792>().0.iter().enumerate() {
                let vectors = serde_json::to_value(Vectors::from_slice(row)?)?;
                let offset = (index * 1792) as f32;
                let dino = &vectors["dinov3_b16_384_v1"];
                let siglip = &vectors["siglip2_large_384_v1"];
                assert_eq!(dino[0], offset);
                assert_eq!(dino[767], offset + 767.);
                assert_eq!(siglip[0], offset + 768.);
                assert_eq!(siglip[1023], offset + 1791.);
            }
            Ok(())
        };
        check(&Device::Cpu)?;
        #[cfg(feature = "metal")]
        if !objc2_metal::MTLCopyAllDevices().is_empty() {
            check(&Device::new_metal(0)?)?;
        }
        Ok(())
    }

    #[test]
    fn no_cache_scores_files_without_store_reads_or_writes() -> Result<()> {
        struct TestEncoder;
        impl Encoder for TestEncoder {
            fn image_size(&self) -> usize {
                16
            }

            fn is_fusion_v03(&self) -> bool {
                false
            }

            fn embeddings(&self, dino: &Tensor, siglip: &Tensor) -> candle_core::Result<Tensor> {
                let rows = dino.dim(0)?;
                assert_eq!(dino.dims(), &[rows, 3, 16, 16]);
                assert_eq!(siglip.dims(), dino.dims());
                Tensor::zeros((rows, 1792), candle_core::DType::F32, &Device::Cpu)
            }

            fn patch_tokens(
                &self,
                _dino: &Tensor,
                _siglip: &Tensor,
            ) -> candle_core::Result<(Tensor, Tensor, CpuAttentionPool)> {
                candle_core::bail!("unused in test")
            }
        }

        let cpu = &Device::Cpu;
        let dir = crate::tests::unique_temp_dir("no-cache");
        let path = dir.join("head.safetensors");
        fs::write(&path, crate::head::tests::standalone_fixture(&[], 1801, 6)?)?;
        let (arch, data, spec) = Architecture::embedded("0.7")?.read_head(&path)?;
        let scoring = vision::ScoringHead::load(&data, &arch, spec.as_ref(), cpu)?;
        let head = HeadSnapshot::new(&path, &data, scoring)?;
        let file = dir.join("sample.png");
        image::RgbImage::new(8, 8).save(&file)?;
        let digest = ImageDigest::new(&fs::read(&file)?);
        let server = Server::http("127.0.0.1:0").unwrap();
        let store = Store::new(&format!("http://{}", server.server_addr()))?;
        let (writer, writes) = mpsc::sync_channel(1);
        let scorer = Scorer {
            model: &TestEncoder,
            store: Some(&store),
            device: cpu,
            jobs: 1,
            encoder_batch: 1,
            allowed_dirs: &[],
            writer: Some(writer),
            pending_writes: Default::default(),
        };
        // Exercise both lookup paths, before and after reading the file.
        for verify_hashes in [false, true] {
            let (work, result) = Work::new(Job::Score(ScoreRequest {
                file: Some(file.to_string_lossy().into_owned()),
                no_cache: true,
                md5: verify_hashes.then(|| hex::encode(digest.md5)),
                sha256: verify_hashes.then(|| hex::encode(digest.sha256)),
                rating: None,
            }));
            scorer.process(&head, vec![work], &mut || {});
            let result = result.try_recv()?;
            for key in [
                "rank",
                "rank_std",
                "import_score",
                "import_std",
                "import_threshold",
            ] {
                assert!(result[key].as_f64().is_some_and(f64::is_finite), "{result}");
            }
            assert_eq!(result["revision"], head.health["revision"]);
            assert_eq!(result["sha256"], hex::encode(digest.sha256));
            assert!(server.try_recv()?.is_none());
            assert!(matches!(writes.try_recv(), Err(mpsc::TryRecvError::Empty)));
        }
        fs::remove_dir_all(dir)?;
        Ok(())
    }

    #[test]
    fn verified_cache_hit_returns_uncertainty_and_only_writes_metadata() -> Result<()> {
        let mut arch = Architecture::embedded("0.6")?;
        arch.head_hidden = 4;
        check_cache_hit(&arch, head_fixture(&arch, &[]))?;
        check_cache_hit(
            &Architecture::embedded("0.7")?,
            crate::head::tests::standalone_fixture(&[], 1801, 6)?,
        )
    }

    fn check_cache_hit(arch: &Architecture, fixture: Vec<u8>) -> Result<()> {
        let cpu = &Device::Cpu;
        let dir = crate::tests::unique_temp_dir("cache");
        let path = dir.join("head.safetensors");
        fs::write(&path, fixture)?;
        let (arch, data, spec) = arch.read_head(&path)?;
        let scoring = vision::ScoringHead::load(&data, &arch, spec.as_ref(), cpu)?;
        let head = HeadSnapshot::new(&path, &data, scoring)?;
        // Non-image bytes and absent encoders make any decode or re-encode fail.
        let digest = ImageDigest::new(&data);
        let assets = EncoderAssets {
            dino: dir.join("dino"),
            siglip: dir.join("siglip"),
            v03: true,
        };
        let model = vision::Model::new(&arch, assets, cpu);
        let server = Server::http("127.0.0.1:0").unwrap();
        let store = Store::new(&format!("http://{}", server.server_addr()))?;
        let response = json!({"results":[{
            "md5":hex::encode(digest.md5),
            "embeddings":{"dinov3_b16_384_v1":vec![0.;768],"siglip2_large_384_v1":vec![0.;1024]}
        }]});
        let worker = std::thread::spawn(move || {
            let request = server
                .recv_timeout(Duration::from_secs(5))
                .unwrap()
                .unwrap();
            request
                .respond(Response::from_string(response.to_string()))
                .unwrap();
        });
        let (writer, writes) = mpsc::sync_channel(1);
        let scorer = Scorer {
            model: &model,
            store: Some(&store),
            device: cpu,
            jobs: 1,
            encoder_batch: 1,
            allowed_dirs: &[],
            writer: Some(writer),
            pending_writes: Default::default(),
        };
        let (work, result) = Work::new(Job::Score(ScoreRequest {
            file: Some(path.to_string_lossy().into_owned()),
            no_cache: false,
            md5: Some(hex::encode(digest.md5)),
            sha256: Some(hex::encode(digest.sha256)),
            rating: None,
        }));
        scorer.process(&head, vec![work], &mut || {});
        let result = result.try_recv()?;
        if arch.version == "0.7" {
            assert_eq!(result.get("x"), Some(&Value::Null));
            assert_eq!(result.get("y"), Some(&Value::Null));
            for key in ["rank", "rank_std", "import_score", "import_std"] {
                assert!(result[key].as_f64().is_some_and(f64::is_finite), "{result}");
            }
        } else {
            assert_eq!(result["import_std"], 0.);
            assert_eq!(result["x"], 0.);
            assert_eq!(result["y"], 0.);
        }
        assert_eq!(result["revision"], head.health["revision"]);
        assert_eq!(result["sha256"], hex::encode(digest.sha256));
        let (Writes::Metadata(items), _) = writes.try_recv()? else {
            panic!("unexpected embedding write")
        };
        assert_eq!(items.len(), 1);
        assert_eq!(items[0].sha256, digest.sha256);
        worker.join().unwrap();
        fs::remove_dir_all(dir)?;
        Ok(())
    }
}
