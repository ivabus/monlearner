use anyhow::{Context, Result, ensure};
use candle_core::{Device, Tensor};
use md5::Md5;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    io::{BufReader, Read},
    sync::Mutex,
    time::{Duration, Instant},
};

const FUSION_F32: &str = "application/vnd.monembeddb.fusion-f32-v1";
const FUSION_DIM: usize = 1792;
pub const CACHE_TIMEOUT: Duration = Duration::from_secs(1);
const CACHE_COOLDOWN: Duration = Duration::from_secs(2);

fn hex_digest<S: serde::Serializer>(bytes: &[u8], serializer: S) -> Result<S::Ok, S::Error> {
    serializer.serialize_str(&hex::encode(bytes))
}

#[derive(Clone, Serialize)]
pub struct ImageDigest {
    #[serde(serialize_with = "hex_digest")]
    pub sha256: [u8; 32],
    #[serde(serialize_with = "hex_digest")]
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
    pub fn from_slice(row: &[f32]) -> Result<Self> {
        ensure!(
            row.len() == FUSION_DIM && row.iter().all(|value| value.is_finite()),
            "invalid fusion embedding"
        );
        let (dino, siglip) = row.split_at(768);
        Ok(Self {
            dino: Some(dino.to_vec()),
            siglip: Some(siglip.to_vec()),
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
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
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
    metadata_endpoint: String,
    agent: ureq::Agent,
    retry_after: Mutex<Option<Instant>>,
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
    #[serde(flatten)]
    pub digest: ImageDigest,
    embeddings: Vectors,
}

impl WriteItem {
    pub fn new(digest: ImageDigest, tensor: &Tensor) -> Result<Self> {
        Self::from_slice(digest, &tensor.squeeze(0)?.to_vec1::<f32>()?)
    }

    pub fn from_slice(digest: ImageDigest, row: &[f32]) -> Result<Self> {
        Ok(Self {
            digest,
            embeddings: Vectors::from_slice(row)?,
        })
    }
}

fn validate_write_response(reply: &serde_json::Value, count: usize) -> Result<()> {
    let inserted = reply
        .as_object()
        .and_then(|object| object.get("inserted"))
        .and_then(serde_json::Value::as_u64)
        .context("invalid monembeddb write response")?;
    ensure!(
        inserted <= count as u64,
        "invalid monembeddb insertion count"
    );
    Ok(())
}

impl Store {
    pub fn from_env() -> Result<Option<Self>> {
        let endpoint = match std::env::var("MONEMBEDDB_URL") {
            Ok(endpoint) => endpoint,
            Err(std::env::VarError::NotPresent) => return Ok(None),
            Err(error) => return Err(error.into()),
        };
        Self::new(&endpoint).map(Some)
    }

    pub fn new(endpoint: &str) -> Result<Self> {
        let endpoint = endpoint.trim_end_matches('/');
        ensure!(
            endpoint.starts_with("http://") && endpoint.len() > "http://".len(),
            "MONEMBEDDB_URL must be an HTTP base URL"
        );
        Ok(Self {
            endpoint: format!("{endpoint}/v1/embeddings/batch"),
            metadata_endpoint: format!("{endpoint}/v1/metadata/batch"),
            retry_after: Mutex::new(None),
            agent: ureq::AgentBuilder::new()
                .redirects(0)
                .timeout_connect(Duration::from_millis(250))
                .timeout(CACHE_TIMEOUT)
                .build(),
        })
    }

    fn with_cooldown<T>(&self, request: impl FnOnce() -> Result<T>) -> Result<T> {
        ensure!(
            !self
                .retry_after
                .lock()
                .unwrap()
                .is_some_and(|until| Instant::now() < until),
            "monembeddb temporarily unavailable"
        );
        let result = request();
        if let Err(error) = &result
            && (matches!(
                error.downcast_ref::<ureq::Error>(),
                Some(ureq::Error::Transport(_) | ureq::Error::Status(500..=599, _))
            ) || error.is::<std::io::Error>())
        {
            *self.retry_after.lock().unwrap() = Some(Instant::now() + CACHE_COOLDOWN);
        }
        result
    }

    pub fn lookup(&self, digests: &[[u8; 16]]) -> Result<Vec<Option<Cached>>> {
        if digests.is_empty() {
            return Ok(Vec::new());
        }
        self.with_cooldown(|| self.lookup_batch(digests))
    }

    fn lookup_batch(&self, digests: &[[u8; 16]]) -> Result<Vec<Option<Cached>>> {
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
        self.put(&self.endpoint, items, 200)
    }

    pub fn write_metadata(&self, items: &[ImageDigest]) -> Result<()> {
        self.put(&self.metadata_endpoint, items, 204)
    }

    fn put<T: Serialize>(&self, endpoint: &str, items: &[T], status: u16) -> Result<()> {
        if items.is_empty() {
            return Ok(());
        }
        let deadline = Instant::now() + CACHE_TIMEOUT;
        let send = |batch: &[T]| -> Result<()> {
            let body = serde_json::json!({"items": batch});
            let remaining = deadline
                .checked_duration_since(Instant::now())
                .context("monembeddb write deadline exceeded")?;
            let response = self
                .agent
                .put(endpoint)
                .timeout(remaining)
                .send_json(body)?;
            ensure!(
                response.status() == status,
                "monembeddb write HTTP {}",
                response.status()
            );
            if status == 204 {
                // Read to EOF so ureq can return the connection to its pool.
                std::io::copy(&mut response.into_reader(), &mut std::io::sink())?;
            } else {
                let reply = response
                    .into_json()
                    .context("read monembeddb write response")?;
                validate_write_response(&reply, batch.len())?;
            }
            Ok(())
        };
        let conflict = |error: &anyhow::Error| {
            matches!(
                error.downcast_ref::<ureq::Error>(),
                Some(ureq::Error::Status(409, _))
            )
        };
        self.with_cooldown(|| {
            if let Err(error) = send(items) {
                if items.len() == 1 || !conflict(&error) {
                    return Err(error);
                }
                // Isolate conflicting digests within the original time budget.
                for item in items {
                    if let Err(error) = send(std::slice::from_ref(item)) {
                        if !conflict(&error) {
                            return Err(error);
                        }
                        eprintln!("write monembeddb item: {error:#}");
                    }
                }
            }
            Ok(())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_conflicts_split_batches_and_server_failures_pause_reads_and_writes() -> Result<()> {
        use tiny_http::{Response, Server};
        let server = Server::http("127.0.0.1:0").unwrap();
        let store = Store::new(&format!("http://{}", server.server_addr()))?;
        let items = [ImageDigest::new(b"a"), ImageDigest::new(b"b")];
        let worker = std::thread::spawn(move || {
            for (count, status) in [(2, 409), (1, 409), (1, 204), (2, 503)] {
                let mut request = server
                    .recv_timeout(Duration::from_secs(3))
                    .unwrap()
                    .unwrap();
                let body: serde_json::Value = serde_json::from_reader(request.as_reader()).unwrap();
                assert_eq!(body["items"].as_array().unwrap().len(), count);
                request.respond(Response::empty(status)).unwrap();
            }
            server
        });
        store.write_metadata(&items)?;
        let error = store.write_metadata(&items).unwrap_err();
        assert!(matches!(
            error.downcast_ref::<ureq::Error>(),
            Some(ureq::Error::Status(503, _))
        ));
        let server = worker.join().unwrap();
        assert!(store.lookup(&[items[0].md5]).is_err());
        assert!(store.write_metadata(&items).is_err());
        assert!(server.try_recv()?.is_none());
        Ok(())
    }

    #[test]
    fn stalled_batch_uses_one_timeout_and_enters_cooldown() -> Result<()> {
        let server = tiny_http::Server::http("127.0.0.1:0").unwrap();
        let store = Store::new(&format!("http://{}", server.server_addr()))?;
        let items = [ImageDigest::new(b"a"), ImageDigest::new(b"b")];
        let start = Instant::now();
        assert!(store.write_metadata(&items).is_err());
        assert!(store.write_metadata(&items).is_err());
        assert!(start.elapsed() < CACHE_TIMEOUT * 2);
        assert!(server.try_recv()?.is_some());
        assert!(server.try_recv()?.is_none());
        Ok(())
    }

    #[test]
    fn write_response_requires_object_with_bounded_unsigned_count() {
        use serde_json::json;
        for reply in [
            json!([0]),
            json!(null),
            json!({}),
            json!({"inserted": "0"}),
            json!({"inserted": -1}),
            json!({"inserted": 0.5}),
            json!({"inserted": 2}),
        ] {
            assert!(validate_write_response(&reply, 1).is_err(), "{reply}");
        }
        for inserted in [0, 1] {
            validate_write_response(&json!({"inserted": inserted}), 1).unwrap();
        }
    }

    #[test]
    fn writes_check_status_and_body_and_backfill_only_metadata() -> Result<()> {
        use tiny_http::{Method, Response, Server};
        let server = Server::http("127.0.0.1:0").unwrap();
        let base = format!("http://{}", server.server_addr());
        let store = Store::new(&base)?;
        let digest = ImageDigest::new(b"abc");
        let metadata = serde_json::json!({"md5": hex::encode(digest.md5), "sha256": hex::encode(digest.sha256), "file_size": 3});
        let worker = std::thread::spawn(move || {
            for (status, body) in [
                (302, r#"{"inserted":1}"#),
                (200, "[0]"),
                (200, r#"{"inserted":0}"#),
                (204, ""),
            ] {
                let mut request = server
                    .recv_timeout(Duration::from_secs(5))
                    .unwrap()
                    .unwrap();
                assert_eq!(request.method(), &Method::Put);
                let payload: serde_json::Value =
                    serde_json::from_reader(request.as_reader()).unwrap();
                if status == 204 {
                    assert_eq!(request.url(), "/v1/metadata/batch");
                    assert_eq!(payload, serde_json::json!({"items":[metadata]}));
                } else {
                    assert_eq!(request.url(), "/v1/embeddings/batch");
                    assert_eq!(payload["items"][0]["md5"], metadata["md5"]);
                    assert!(payload["items"][0]["embeddings"].is_object());
                }
                request
                    .respond(Response::from_string(body).with_status_code(status))
                    .unwrap();
            }
        });
        let tensor = Tensor::zeros((1, FUSION_DIM), candle_core::DType::F32, &Device::Cpu)?;
        let items = [WriteItem::new(digest.clone(), &tensor)?];
        assert!(store.write(&items).is_err());
        assert!(store.write(&items).is_err());
        store.write(&items)?;
        store.write_metadata(&[digest])?;
        worker.join().unwrap();
        Ok(())
    }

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
