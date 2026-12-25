use anyhow::{Context, Result, ensure};
use candle_core::{Device, Tensor};
use md5::Md5;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    io::{BufReader, Read},
    time::Duration,
};

const FUSION_F32: &str = "application/vnd.monembeddb.fusion-f32-v1";
const FUSION_DIM: usize = 1792;

#[derive(Clone)]
pub struct ImageDigest {
    pub sha256: [u8; 32],
    pub md5: [u8; 16],
    file_size: usize,
}

impl ImageDigest {
    pub fn new(image: &[u8]) -> Self {
        Self {
            sha256: Sha256::digest(image).into(),
            md5: Md5::digest(image).into(),
            file_size: image.len(),
        }
    }
}

#[derive(Serialize, Deserialize)]
pub struct Vectors {
    #[serde(rename = "dinov3_b16_384_v1")]
    dino: Option<Vec<f32>>,
    #[serde(rename = "siglip2_large_384_v1")]
    siglip: Option<Vec<f32>>,
}

impl Vectors {
    pub fn from_tensor(tensor: &Tensor) -> Result<Self> {
        let mut dino = tensor.squeeze(0)?.to_vec1::<f32>()?;
        ensure!(
            dino.len() == 1792 && dino.iter().all(|value| value.is_finite()),
            "invalid fusion embedding"
        );
        let siglip = dino.split_off(768);
        Ok(Self {
            dino: Some(dino),
            siglip: Some(siglip),
        })
    }

    fn into_tensor(self) -> Result<Option<Tensor>> {
        let (Some(mut dino), Some(siglip)) = (self.dino, self.siglip) else {
            return Ok(None);
        };
        ensure!(
            dino.len() == 768
                && siglip.len() == 1024
                && dino.iter().chain(&siglip).all(|value| value.is_finite()),
            "invalid embedding from monembeddb"
        );
        dino.extend(siglip);
        Ok(Some(Tensor::from_vec(dino, (1, 1792), &Device::Cpu)?))
    }
}

pub struct Cached {
    pub sha256: Option<[u8; 32]>,
    pub embedding: Tensor,
}

fn read_fusion_batch(reader: impl Read, keys: &[[u8; 16]]) -> Result<Vec<Option<Cached>>> {
    let mut reader = BufReader::new(reader);
    let mut values = [0u8; FUSION_DIM * 4];
    let mut result = Vec::with_capacity(keys.len());
    for key in keys {
        let mut header = [0; 17];
        reader.read_exact(&mut header)?;
        ensure!(&header[..16] == key, "monembeddb returned a different MD5");
        let sha256 = match header[16] {
            0 => {
                result.push(None);
                continue;
            }
            1 => None,
            2 => {
                let mut sha = [0; 32];
                reader.read_exact(&mut sha)?;
                Some(sha)
            }
            tag => anyhow::bail!("invalid fusion record tag {tag}"),
        };
        reader.read_exact(&mut values)?;
        let vector: Vec<_> = values
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        ensure!(
            vector.iter().all(|v| v.is_finite()),
            "invalid embedding from monembeddb"
        );
        result.push(Some(Cached {
            sha256,
            embedding: Tensor::from_vec(vector, (1, FUSION_DIM), &Device::Cpu)?,
        }));
    }
    ensure!(
        reader.read(&mut [0])? == 0,
        "unexpected trailing fusion records"
    );
    Ok(result)
}

pub struct Store {
    endpoint: String,
    agent: ureq::Agent,
}

#[derive(Deserialize)]
struct Lookup {
    results: Vec<LookupItem>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum LookupItem {
    Hit {
        md5: String,
        sha256: Option<String>,
        embeddings: Vectors,
    },
    Error {
        status: u16,
        error: String,
    },
}

#[derive(Serialize)]
pub struct WriteItem {
    md5: String,
    sha256: String,
    file_size: usize,
    embeddings: Vectors,
}

impl WriteItem {
    pub fn new(digest: ImageDigest, tensor: &Tensor) -> Result<Self> {
        Ok(Self {
            md5: hex::encode(digest.md5),
            sha256: hex::encode(digest.sha256),
            file_size: digest.file_size,
            embeddings: Vectors::from_tensor(tensor)?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_invalid_compact_records() {
        let key = [3; 16];
        for (tag, payload) in [
            (9, vec![]),
            (1, vec![0; 4]),
            (2, vec![0; 31]),
            (0, vec![7]),
            (1, f32::NAN.to_le_bytes().repeat(FUSION_DIM)),
        ] {
            let mut body = key.to_vec();
            body.push(tag);
            body.extend(payload);
            assert!(read_fusion_batch(body.as_slice(), &[key]).is_err());
        }
        assert!(read_fusion_batch(&[0u8; 17][..], &[key]).is_err());
    }
}

impl Store {
    pub fn from_env() -> Result<Option<Self>> {
        let endpoint = match std::env::var("MONEMBEDDB_URL") {
            Ok(endpoint) => endpoint,
            Err(std::env::VarError::NotPresent) => return Ok(None),
            Err(error) => return Err(error.into()),
        };
        let endpoint = endpoint.trim_end_matches('/');
        ensure!(
            endpoint.starts_with("http://") && endpoint.len() > "http://".len(),
            "MONEMBEDDB_URL must be an HTTP base URL"
        );
        Ok(Some(Self {
            endpoint: format!("{endpoint}/v1/embeddings/batch"),
            agent: ureq::AgentBuilder::new()
                .redirects(0)
                .timeout_connect(Duration::from_secs(2))
                .timeout(Duration::from_secs(10))
                .build(),
        }))
    }

    pub fn lookup(&self, digests: &[[u8; 16]]) -> Result<Vec<Option<Cached>>> {
        if digests.is_empty() {
            return Ok(Vec::new());
        }
        let hashes: Vec<_> = digests.iter().map(hex::encode).collect();
        let response = self
            .agent
            .post(&self.endpoint)
            .set("Accept", FUSION_F32)
            .send_json(serde_json::json!({"items": &hashes}))?;
        if response.content_type() == FUSION_F32 {
            return read_fusion_batch(response.into_reader(), digests)
                .context("read monembeddb fusion batch");
        }
        // Older MonEmbedDB servers ignore Accept and reply with JSON.
        let reply: Lookup = response.into_json().context("read monembeddb response")?;
        ensure!(
            reply.results.len() == hashes.len(),
            "monembeddb response length mismatch"
        );
        reply
            .results
            .into_iter()
            .zip(hashes)
            .map(|(item, hash)| match item {
                LookupItem::Hit {
                    md5,
                    sha256,
                    embeddings,
                } => {
                    ensure!(md5 == hash, "monembeddb returned a different MD5");
                    let sha256 = sha256.as_deref().map(crate::parse_digest).transpose()?;
                    Ok(embeddings
                        .into_tensor()?
                        .map(|embedding| Cached { sha256, embedding }))
                }
                LookupItem::Error { status: 404, .. } => Ok(None),
                LookupItem::Error { status, error } => {
                    anyhow::bail!("monembeddb lookup HTTP {status}: {error}")
                }
            })
            .collect()
    }

    pub fn write(&self, items: &[WriteItem]) -> Result<()> {
        if !items.is_empty() {
            self.agent
                .put(&self.endpoint)
                .send_json(serde_json::json!({"items": items}))?;
        }
        Ok(())
    }
}
