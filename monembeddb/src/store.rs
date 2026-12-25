use anyhow::{Context, Result, ensure};
use heed::types::{Bytes, SerdeJson};
use heed::{CommitOrAbort, Database, Env, EnvOpenOptions, RoTxn, RwTxn, WithoutTls};
use md5::Md5;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{collections::HashSet, path::Path};

pub const DINO: &str = "dinov3_b16_384_v1";
pub const SIGLIP: &str = "siglip2_large_384_v1";
pub const DINO_DIM: usize = 768;
pub const SIGLIP_DIM: usize = 1024;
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

#[derive(Clone)]
struct VectorStore {
    env: Env<WithoutTls>,
    db: BinaryDb,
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
    fn open(path: &Path, map_size: usize) -> Result<Self> {
        let env = environment(path, map_size, 0)?;
        let db = env
            .create_databases_and_commit(env.write_txn()?, |opener, txn| {
                opener
                    .create_database(txn, None)
                    .map(CommitOrAbort::<_, ()>::Commit)
            })?
            .unwrap_commit();
        Ok(Self { env, db })
    }

    fn put(&self, txn: &mut RwTxn, key: Key, vector: Vec<f32>) -> Result<()> {
        let bytes: Vec<_> = vector.into_iter().flat_map(f32::to_le_bytes).collect();
        Ok(self.db.put(txn, &key, &bytes)?)
    }

    fn get(&self, txn: &RoTxn, key: Key) -> Result<Vec<f32>> {
        let bytes = self
            .db
            .get(txn, &key)?
            .context("published embedding is missing")?;
        Ok(decode(bytes))
    }
}

#[derive(Clone)]
pub struct Store {
    meta_env: Env<WithoutTls>,
    dino: VectorStore,
    siglip: VectorStore,
    metadata: Database<'static, Bytes, SerdeJson<Metadata>>,
    published: Database<'static, Bytes, heed::types::U8>,
}

impl Store {
    pub fn open(path: &Path, map_size: usize) -> Result<Self> {
        ensure!(
            !path.join("data.mdb").exists(),
            "expected separate LMDB directories under {}",
            path.display()
        );
        let page = 16 * 1024;
        let align = |size: usize| (size / page).max(64) * page;
        let meta_size = align((map_size / 4).max(16 * 1024 * 1024).min(map_size));
        let dino_size = align(map_size);
        let siglip_size = align(map_size.checked_mul(2).unwrap_or(map_size));
        let meta_env = environment(&path.join("metadata"), meta_size, 2)?;
        let (metadata, published) = meta_env
            .create_databases_and_commit(meta_env.write_txn()?, |opener, txn| {
                let catalog = opener.create_database::<Bytes, Bytes>(txn, None)?;
                ensure!(catalog.get(txn, b"legacy_pending")?.is_none(),
                    "legacy SHA-keyed table present; migrate metadata offline as described in README.md");
                Ok::<_, anyhow::Error>(CommitOrAbort::<_, ()>::Commit((
                    opener.create_database(txn, Some("metadata"))?,
                    opener.create_database(txn, Some("published"))?,
                )))
            })?
            .unwrap_commit();
        Ok(Self {
            meta_env,
            dino: VectorStore::open(&path.join(DINO), dino_size)?,
            siglip: VectorStore::open(&path.join(SIGLIP), siglip_size)?,
            metadata,
            published,
        })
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
        for row in rows {
            let key = row.key;
            if let Some(meta) = row.metadata {
                ensure!(
                    md5_key(&meta.md5)? == key,
                    "metadata key differs from the embedding key"
                );
                self.save_metadata(&mut txn, key, meta)?;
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
        }
        // Readers use the metadata snapshot as the publication point for immutable vectors.
        // A retry can replace unpublished bytes left by a failed cross-environment write.
        if let Some(writer) = dino {
            writer.commit()?;
        }
        if let Some(writer) = siglip {
            writer.commit()?;
        }
        txn.commit()?;
        Ok(inserted.len())
    }
}

pub fn decode(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(f32::from_le_bytes)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::thread;
    use tempfile::tempdir;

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
