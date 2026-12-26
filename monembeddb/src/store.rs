use anyhow::{Context, Result, ensure};
use heed::types::{Bytes, SerdeJson};
use heed::{CommitOrAbort, Database, Env, EnvOpenOptions, RoTxn, RwTxn, WithoutTls};
use md5::Md5;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::{HashMap, HashSet},
    path::Path,
    sync::{Arc, RwLock, RwLockWriteGuard},
};

pub const DINO: &str = "dinov3_b16_384_v1";
pub const SIGLIP: &str = "siglip2_large_384_v1";
pub const DINO_DIM: usize = 768;
pub const SIGLIP_DIM: usize = 1024;
const FUSION_DIM: usize = DINO_DIM + SIGLIP_DIM;
pub const READ_LIMIT: usize = 1024;
pub const WRITE_LIMIT: usize = 512;

pub type Key = [u8; 16];

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Metadata {
    pub md5: String,
    pub sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub file_size: Option<u64>,
}

impl Metadata {
    pub fn from_image(image: &[u8]) -> Self {
        Self {
            md5: hex::encode(Md5::digest(image)),
            sha256: hex::encode(Sha256::digest(image)),
            file_size: Some(image.len() as u64),
        }
    }

    pub fn normalize(&mut self) -> Result<()> {
        self.md5 = hex::encode(md5_key(&self.md5)?);
        self.sha256 = hex::encode(sha_key(&self.sha256)?);
        Ok(())
    }
}

pub fn md5_key(value: &str) -> Result<Key> {
    let mut key = [0; 16];
    hex::decode_to_slice(value, &mut key).context("expected a hexadecimal MD5")?;
    Ok(key)
}

pub fn sha_key(value: &str) -> Result<[u8; 32]> {
    let mut digest = [0; 32];
    hex::decode_to_slice(value, &mut digest).context("expected a hexadecimal SHA-256")?;
    Ok(digest)
}

#[derive(Clone, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Vectors {
    #[serde(rename = "dinov3_b16_384_v1", skip_serializing_if = "Option::is_none")]
    pub dino: Option<Vec<f32>>,
    #[serde(
        rename = "siglip2_large_384_v1",
        skip_serializing_if = "Option::is_none"
    )]
    pub siglip: Option<Vec<f32>>,
}

impl Vectors {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.dino.is_some() || self.siglip.is_some(),
            "embeddings are empty"
        );
        for (vector, dim, model) in [
            (&self.dino, DINO_DIM, DINO),
            (&self.siglip, SIGLIP_DIM, SIGLIP),
        ] {
            if let Some(vector) = vector {
                ensure!(
                    vector.len() == dim && vector.iter().all(|value| value.is_finite()),
                    "{model} requires {dim} finite FP32 values"
                );
            }
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Default, Deserialize)]
pub enum Model {
    #[default]
    #[serde(rename = "all")]
    All,
    #[serde(rename = "dinov3_b16_384_v1")]
    Dino,
    #[serde(rename = "siglip2_large_384_v1")]
    Siglip,
}

#[derive(Clone, Copy, Default, Deserialize, Serialize, Eq, Hash, PartialEq)]
pub enum SearchModel {
    #[default]
    #[serde(rename = "fusion")]
    Fusion,
    #[serde(rename = "dinov3_b16_384_v1")]
    Dino,
    #[serde(rename = "siglip2_large_384_v1")]
    Siglip,
}

impl SearchModel {
    fn dim(self) -> usize {
        match self {
            Self::Fusion => FUSION_DIM,
            Self::Dino => DINO_DIM,
            Self::Siglip => SIGLIP_DIM,
        }
    }

    fn required(self) -> u8 {
        match self {
            Self::Fusion => BOTH,
            Self::Dino => DINO_PRESENT,
            Self::Siglip => SIGLIP_PRESENT,
        }
    }

    pub fn query_vector(self, mut values: Vec<f32>) -> Result<SearchQuery> {
        ensure!(
            values.len() == self.dim() && normalize(&mut values),
            "expected {} finite FP32 values with nonzero norm",
            self.dim()
        );
        Ok(SearchQuery::Vector(values))
    }
}

pub enum SearchQuery {
    Md5(Key),
    Vector(Vec<f32>),
}

pub struct Search {
    pub model: SearchModel,
    pub query: SearchQuery,
    pub top_k: usize,
    pub min_similarity: f32,
    pub candidates: Option<HashSet<Key>>,
    pub exclude: HashSet<Key>,
}

#[derive(Serialize)]
pub struct SearchResults {
    model: SearchModel,
    indexed: usize,
    results: Vec<Neighbor>,
}

#[derive(Serialize)]
struct Neighbor {
    md5: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    sha256: Option<String>,
    similarity: f32,
}

fn normalize(values: &mut [f32]) -> bool {
    // Accumulate in f64 so even extreme finite FP32 inputs have a representable norm.
    let norm = values
        .iter()
        .map(|&x| f64::from(x).powi(2))
        .sum::<f64>()
        .sqrt();
    if norm == 0.0 || !norm.is_finite() {
        return false;
    }
    let scale = norm.recip();
    for x in values {
        *x = (f64::from(*x) * scale) as f32;
    }
    true
}

#[cfg(any(test, not(all(target_arch = "aarch64", target_feature = "neon"))))]
fn portable_dot(left: &[f32], right: &[f32]) -> f32 {
    // Independent accumulators let LLVM vectorize without reassociating sums.
    let mut sums = [0.0; 16];
    let (left, tail) = left.as_chunks::<16>();
    debug_assert!(tail.is_empty());
    for (a, b) in left.iter().zip(right.as_chunks::<16>().0) {
        for i in 0..16 {
            sums[i] += a[i] * b[i];
        }
    }
    sums.into_iter().sum()
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
fn neon_dot(left: &[f32], right: &[f32]) -> f32 {
    use std::arch::aarch64::{vaddq_f32, vaddvq_f32, vdupq_n_f32, vfmaq_f32, vld1q_f32};

    let (left, tail) = left.as_chunks::<32>();
    debug_assert!(tail.is_empty());
    // SAFETY: NEON is enabled and each chunk contains eight complete, unaligned-safe loads.
    unsafe {
        let mut sums = [vdupq_n_f32(0.0); 8];
        for (a, b) in left.iter().zip(right.as_chunks::<32>().0) {
            for (i, sum) in sums.iter_mut().enumerate() {
                let x = vld1q_f32(a.as_ptr().add(i * 4));
                let y = vld1q_f32(b.as_ptr().add(i * 4));
                *sum = vfmaq_f32(*sum, x, y);
            }
        }
        let [a, b, c, d, e, f, g, h] = sums;
        vaddvq_f32(vaddq_f32(
            vaddq_f32(vaddq_f32(a, b), vaddq_f32(c, d)),
            vaddq_f32(vaddq_f32(e, f), vaddq_f32(g, h)),
        ))
    }
}

fn cosine(left: &[f32], right: &[f32]) -> f32 {
    debug_assert_eq!(left.len(), right.len());
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    let dot = neon_dot(left, right);
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    let dot = portable_dot(left, right);
    let score = dot.clamp(-1.0, 1.0);
    // Match python/similar.py for near-identical normalized vectors.
    if score >= 1.0 - 1e-5 { 1.0 } else { score }
}

#[derive(Default)]
struct SimilarityIndex {
    keys: Vec<Key>,
    positions: HashMap<Key, usize>,
    sha256: HashMap<Key, String>,
    data: Vec<f32>,
}

impl SimilarityIndex {
    fn search(&self, search: &Search) -> Option<SearchResults> {
        const BLOCK: usize = 1024;
        let dim = search.model.dim();
        let row = |i: usize| &self.data[i * dim..(i + 1) * dim];
        let (query, source) = match &search.query {
            SearchQuery::Md5(key) => (row(*self.positions.get(key)?), Some(*key)),
            SearchQuery::Vector(values) => (values.as_slice(), None),
        };
        let order =
            |a: &(f32, Key), b: &(f32, Key)| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1));
        let truncate = |scores: &mut Vec<_>| {
            if scores.len() > search.top_k {
                scores.select_nth_unstable_by(search.top_k, order);
                scores.truncate(search.top_k);
            }
        };
        let mut scores = Vec::with_capacity(BLOCK + search.top_k);
        let mut block_len = 0;
        let mut visit = |i: usize| {
            let key = self.keys[i];
            if source != Some(key) && !search.exclude.contains(&key) {
                let score = cosine(query, row(i));
                if score >= search.min_similarity {
                    scores.push((score, key));
                }
            }
            block_len += 1;
            if block_len == BLOCK {
                truncate(&mut scores);
                block_len = 0;
            }
        };
        if let Some(keys) = &search.candidates {
            for key in keys {
                if let Some(&i) = self.positions.get(key) {
                    visit(i);
                }
            }
        } else {
            for i in 0..self.keys.len() {
                visit(i);
            }
        }
        truncate(&mut scores);
        scores.sort_unstable_by(order);
        let results = scores
            .into_iter()
            .map(|(similarity, key)| Neighbor {
                md5: hex::encode(key),
                sha256: self.sha256.get(&key).cloned(),
                similarity,
            })
            .collect();
        Some(SearchResults {
            model: search.model,
            indexed: self.keys.len(),
            results,
        })
    }
}

#[derive(Serialize)]
pub struct Entry {
    pub md5: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
    pub embeddings: Vectors,
}

pub struct Write {
    pub key: Key,
    pub metadata: Option<Metadata>,
    pub vectors: Vectors,
}

#[derive(Debug)]
pub struct Conflict(pub &'static str);

impl std::fmt::Display for Conflict {
    fn fmt(&self, out: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        out.write_str(self.0)
    }
}

impl std::error::Error for Conflict {}

type BinaryDb = Database<'static, Bytes, Bytes>;
const DINO_PRESENT: u8 = 1;
const SIGLIP_PRESENT: u8 = 2;
const BOTH: u8 = DINO_PRESENT | SIGLIP_PRESENT;

#[derive(Clone)]
struct VectorStore {
    env: Env<WithoutTls>,
    db: BinaryDb,
    dim: usize,
}

fn environment(path: &Path, map_size: usize, databases: u32) -> Result<Env<WithoutTls>> {
    std::fs::create_dir_all(path)?;
    // LMDB owns its mmap; all access to this directory uses LMDB transactions.
    unsafe {
        EnvOpenOptions::new()
            .read_txn_without_tls()
            .map_size(map_size)
            .max_dbs(databases)
            .max_readers(1024)
            .open(path)
    }
    .with_context(|| format!("open LMDB at {}", path.display()))
}

impl VectorStore {
    fn open(path: &Path, map_size: usize, dim: usize) -> Result<Self> {
        let env = environment(path, map_size, 0)?;
        let db = env
            .create_databases_and_commit(env.write_txn()?, |opener, txn| {
                opener
                    .create_database(txn, None)
                    .map(CommitOrAbort::<_, ()>::Commit)
            })?
            .unwrap_commit();
        Ok(Self { env, db, dim })
    }

    fn is_empty(&self) -> Result<bool> {
        let txn = self.env.read_txn()?;
        Ok(self.db.is_empty(&txn)?)
    }

    fn put(&self, txn: &mut RwTxn, key: Key, vector: Vec<f32>) -> Result<()> {
        let bytes: Vec<_> = vector.into_iter().flat_map(f32::to_le_bytes).collect();
        Ok(self.db.put(txn, &key, &bytes)?)
    }

    fn raw<'a>(&self, txn: &'a RoTxn, key: Key) -> Result<&'a [u8]> {
        let bytes = self
            .db
            .get(txn, &key)?
            .context("published embedding is missing")?;
        ensure!(bytes.len() == self.dim * 4, "invalid stored vector length");
        ensure!(
            floats(bytes).all(f32::is_finite),
            "non-finite stored vector"
        );
        Ok(bytes)
    }

    fn get(&self, txn: &RoTxn, key: Key) -> Result<Vec<f32>> {
        Ok(decode(self.raw(txn, key)?))
    }
}

#[derive(Clone)]
pub struct Store {
    meta_env: Env<WithoutTls>,
    dino: VectorStore,
    siglip: VectorStore,
    metadata: Database<'static, Bytes, SerdeJson<Metadata>>,
    published: Database<'static, Bytes, heed::types::U8>,
    indexes: Arc<RwLock<HashMap<SearchModel, SimilarityIndex>>>,
}

impl Store {
    pub fn open(path: &Path, map_size: usize) -> Result<Self> {
        ensure!(
            !path.join("data.mdb").try_exists()?,
            "expected separate LMDB directories under {}",
            path.display()
        );
        let mut existing = 0;
        for dir in ["metadata", DINO, SIGLIP] {
            if path.join(dir).join("data.mdb").try_exists()? {
                existing += 1;
            }
        }
        ensure!(
            existing == 0 || existing == 3,
            "incomplete LMDB layout under {}",
            path.display()
        );
        let page = 16 * 1024;
        let align = |size: usize| (size / page).max(64) * page;
        let meta_size = align((map_size / 4).max(16 * 1024 * 1024).min(map_size));
        let dino_size = align(map_size);
        let siglip_size = align(
            map_size
                .checked_mul(2)
                .context("SigLIP map size overflow")?,
        );
        let dino = VectorStore::open(&path.join(DINO), dino_size, DINO_DIM)?;
        let siglip = VectorStore::open(&path.join(SIGLIP), siglip_size, SIGLIP_DIM)?;
        let meta_env = environment(&path.join("metadata"), meta_size, 2)?;
        let (metadata, published) = meta_env
            .create_databases_and_commit(meta_env.write_txn()?, |opener, txn| {
                let catalog = opener.create_database::<Bytes, Bytes>(txn, None)?;
                ensure!(catalog.get(txn, b"legacy_pending")?.is_none(),
                    "legacy SHA-keyed table present; migrate metadata offline as described in README.md");
                let metadata = opener.create_database(txn, Some("metadata"))?;
                let published = opener.create_database(txn, Some("published"))?;
                // SHA-256 records are optional, but every published vector needs a model mask.
                ensure!(
                    !published.is_empty(txn)?
                        || (dino.is_empty()? && siglip.is_empty()?),
                    "empty or truncated metadata for existing vectors"
                );
                Ok::<_, anyhow::Error>(CommitOrAbort::<_, ()>::Commit((metadata, published)))
            })?
            .unwrap_commit();
        Ok(Self {
            meta_env,
            dino,
            siglip,
            metadata,
            published,
            indexes: Arc::default(),
        })
    }

    pub fn fusion_binary(&self, keys: &[Key]) -> Result<Vec<u8>> {
        let txn = self.meta_env.read_txn()?;
        let dino = self.dino.env.read_txn()?;
        let siglip = self.siglip.env.read_txn()?;
        let mut bytes = Vec::with_capacity(keys.len() * (16 + 1 + 32 + FUSION_DIM * 4));
        for &key in keys {
            bytes.extend_from_slice(&key);
            let models = self.published.get(&txn, &key)?.unwrap_or_default();
            if models & BOTH != BOTH {
                bytes.push(0);
                continue;
            }
            if let Some(meta) = self.metadata.get(&txn, &key)? {
                bytes.push(2);
                bytes.extend_from_slice(&sha_key(&meta.sha256)?);
            } else {
                bytes.push(1);
            }
            bytes.extend_from_slice(self.dino.raw(&dino, key)?);
            bytes.extend_from_slice(self.siglip.raw(&siglip, key)?);
        }
        Ok(bytes)
    }

    fn index_rows(
        &self,
        model: SearchModel,
        index: &mut SimilarityIndex,
        changed: Option<&HashMap<Key, u8>>,
    ) -> Result<()> {
        let txn = self.meta_env.read_txn()?;
        let required = model.required();
        let dino = (required & DINO_PRESENT != 0)
            .then(|| self.dino.env.read_txn())
            .transpose()?;
        let siglip = (required & SIGLIP_PRESENT != 0)
            .then(|| self.siglip.env.read_txn())
            .transpose()?;
        let mut add = |key: Key, models: u8| -> Result<()> {
            if models & required != required {
                return Ok(());
            }
            if let Some(meta) = self.metadata.get(&txn, &key)? {
                index.sha256.insert(key, meta.sha256);
            }
            // Published vectors are immutable. Later writes can still attach metadata.
            if index.positions.contains_key(&key) {
                return Ok(());
            }
            let start = index.data.len();
            if let Some(txn) = &dino {
                index.data.extend(floats(self.dino.raw(txn, key)?));
            }
            if let Some(txn) = &siglip {
                index.data.extend(floats(self.siglip.raw(txn, key)?));
            }
            // Fusion normalizes the entire concatenation, including the original model scales.
            if normalize(&mut index.data[start..]) {
                index.positions.insert(key, index.keys.len());
                index.keys.push(key);
            } else {
                index.data.truncate(start);
            }
            Ok(())
        };
        if let Some(changed) = changed {
            for (&key, &models) in changed {
                add(key, models)?;
            }
        } else {
            for row in self.published.iter(&txn)? {
                let (key, models) = row?;
                add(
                    key.try_into().context("invalid published MD5 length")?,
                    models,
                )?;
            }
        }
        Ok(())
    }

    pub fn search(&self, search: &Search) -> Result<Option<SearchResults>> {
        let mut guard = self
            .indexes
            .read()
            .map_err(|_| anyhow::anyhow!("index lock poisoned"))?;
        if !guard.contains_key(&search.model) {
            drop(guard);
            let mut writer = self
                .indexes
                .write()
                .map_err(|_| anyhow::anyhow!("index lock poisoned"))?;
            if let std::collections::hash_map::Entry::Vacant(slot) = writer.entry(search.model) {
                let mut index = SimilarityIndex::default();
                self.index_rows(search.model, &mut index, None)?;
                slot.insert(index);
            }
            guard = RwLockWriteGuard::downgrade(writer);
        }
        Ok(guard[&search.model].search(search))
    }

    pub fn get_many(&self, keys: &[Key], model: Model) -> Result<Vec<Entry>> {
        let txn = self.meta_env.read_txn()?;
        let dino = matches!(model, Model::All | Model::Dino)
            .then(|| self.dino.env.read_txn())
            .transpose()?;
        let siglip = matches!(model, Model::All | Model::Siglip)
            .then(|| self.siglip.env.read_txn())
            .transpose()?;
        keys.iter()
            .map(|&key| {
                let mut embeddings = Vectors::default();
                let sha256 = self.metadata.get(&txn, &key)?.map(|meta| meta.sha256);
                let models = self.published.get(&txn, &key)?.unwrap_or_default();
                if let Some(dino) = &dino
                    && models & DINO_PRESENT != 0
                {
                    embeddings.dino = Some(self.dino.get(dino, key)?);
                }
                if let Some(siglip) = &siglip
                    && models & SIGLIP_PRESENT != 0
                {
                    embeddings.siglip = Some(self.siglip.get(siglip, key)?);
                }
                Ok(Entry {
                    md5: hex::encode(key),
                    sha256,
                    embeddings,
                })
            })
            .collect()
    }

    pub fn metadata_many(&self, keys: &[Key]) -> Result<Vec<Option<Metadata>>> {
        let txn = self.meta_env.read_txn()?;
        keys.iter()
            .map(|key| Ok(self.metadata.get(&txn, key)?))
            .collect()
    }

    pub fn known_metadata(&self) -> Result<Vec<Metadata>> {
        let txn = self.meta_env.read_txn()?;
        Ok(self
            .metadata
            .iter(&txn)?
            .map(|row| row.map(|(_, meta)| meta))
            .collect::<heed::Result<_>>()?)
    }

    fn save_metadata(&self, txn: &mut RwTxn, key: Key, mut meta: Metadata) -> Result<()> {
        let existing = self.metadata.get(txn, &key)?;
        if let Some(existing) = &existing {
            if existing.sha256 != meta.sha256 {
                return Err(Conflict("MD5 already belongs to a different SHA-256").into());
            }
            if let Some(size) = existing.file_size {
                if meta.file_size.is_some_and(|new| new != size) {
                    return Err(Conflict("file_size differs from existing metadata").into());
                }
                meta.file_size = Some(size);
            }
        }
        if existing.is_none_or(|old| old.file_size != meta.file_size) {
            self.metadata.put(txn, &key, &meta)?;
        }
        Ok(())
    }

    pub fn write(&self, rows: Vec<Write>) -> Result<usize> {
        self.write_with_conflicts(rows, |_, conflict| Err(conflict.into()))
    }

    pub fn write_with_conflicts(
        &self,
        rows: Vec<Write>,
        mut on_conflict: impl FnMut(Key, Conflict) -> Result<()>,
    ) -> Result<usize> {
        ensure!(
            rows.len() <= WRITE_LIMIT,
            "write batch exceeds {WRITE_LIMIT} items"
        );
        if rows.is_empty() {
            return Ok(0);
        }
        let mut txn = self.meta_env.write_txn()?;
        let mut dino = None;
        let mut siglip = None;
        let mut inserted = HashSet::new();
        let mut changed = HashMap::new();
        for row in rows {
            let key = row.key;
            let has_metadata = row.metadata.is_some();
            if let Some(meta) = row.metadata {
                ensure!(
                    md5_key(&meta.md5)? == key,
                    "metadata key differs from the embedding key"
                );
                // Conflicts are detected before any part of this row is written.
                if let Err(error) = self.save_metadata(&mut txn, key, meta) {
                    on_conflict(key, error.downcast::<Conflict>()?)?;
                    continue;
                }
            }
            let published = self.published.get(&txn, &key)?.unwrap_or_default();
            let mut models = published;
            if let Some(vector) = row.vectors.dino
                && models & DINO_PRESENT == 0
            {
                let writer = match &mut dino {
                    Some(writer) => writer,
                    None => dino.insert(self.dino.env.write_txn()?),
                };
                self.dino.put(writer, key, vector)?;
                models |= DINO_PRESENT;
            }
            if let Some(vector) = row.vectors.siglip
                && models & SIGLIP_PRESENT == 0
            {
                let writer = match &mut siglip {
                    Some(writer) => writer,
                    None => siglip.insert(self.siglip.env.write_txn()?),
                };
                self.siglip.put(writer, key, vector)?;
                models |= SIGLIP_PRESENT;
            }
            if models != published {
                self.published.put(&mut txn, &key, &models)?;
                inserted.insert(key);
            }
            if models != 0 && (models != published || has_metadata) {
                changed.insert(key, models);
            }
        }
        // Readers use the metadata snapshot as the publication point for immutable vectors.
        // A retry can replace unpublished bytes left by a failed cross-environment write.
        if let Some(writer) = dino {
            writer.commit()?;
        }
        if let Some(writer) = siglip {
            writer.commit()?;
        }
        if changed.is_empty() {
            txn.commit()?;
        } else {
            // Serialize publication with both first-use snapshots and ongoing searches.
            let mut indexes = self
                .indexes
                .write()
                .map_err(|_| anyhow::anyhow!("index lock poisoned"))?;
            txn.commit()?;
            indexes.retain(|&model, active| {
                if let Err(error) = self.index_rows(model, active, Some(&changed)) {
                    // The write is durable. Rebuild on the next search instead of serving stale rows.
                    eprintln!("discarding similarity index after refresh failed: {error:#}");
                    return false;
                }
                true
            });
        }
        Ok(inserted.len())
    }
}

fn floats(bytes: &[u8]) -> impl Iterator<Item = f32> + '_ {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(f32::from_le_bytes)
}

// The legacy importer passes fixed-size slices and rejects invalid vectors via Vectors::validate.
pub fn decode(bytes: &[u8]) -> Vec<f32> {
    if bytes.len() != DINO_DIM * 4 && bytes.len() != SIGLIP_DIM * 4 {
        return Vec::new();
    }
    floats(bytes).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::thread;
    use tempfile::tempdir;

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    #[test]
    fn neon_matches_portable_dot() {
        for dim in [DINO_DIM, SIGLIP_DIM, FUSION_DIM] {
            let mut a: Vec<_> = (0..dim).map(|i| (i % 43) as f32 - 20.).collect();
            let mut b: Vec<_> = (0..dim).map(|i| (i % 31) as f32 - 17.).collect();
            assert!(normalize(&mut a) && normalize(&mut b));
            for other in [&a, &b] {
                assert!((neon_dot(&a, other) - portable_dot(&a, other)).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn without_tls_supports_more_than_126_reader_threads() {
        let dir = tempdir().unwrap();
        let store = Store::open(dir.path(), 32 * 1024 * 1024).unwrap();
        let key = [7u8; 16];
        let mut handles = Vec::new();
        for _ in 0..150 {
            let store = store.clone();
            handles.push(thread::spawn(move || {
                let rows = store.get_many(&[key], Model::All).unwrap();
                assert_eq!(rows.len(), 1);
            }));
        }
        for handle in handles {
            handle.join().unwrap();
        }
    }
}
