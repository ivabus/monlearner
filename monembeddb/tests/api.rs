use reqwest::{Client, Method, StatusCode};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::{BufRead, BufReader},
    path::Path,
    process::{Child, Command, Stdio},
};
use tempfile::tempdir;

const BIN: &str = env!("CARGO_BIN_EXE_monembeddb");
const DINO: &str = "dinov3_b16_384_v1";
const SIGLIP: &str = "siglip2_large_384_v1";
struct Service {
    child: Child,
    url: String,
    client: Client,
}
impl Drop for Service {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
impl Service {
    fn start(dir: &Path) -> Self {
        let mut child = Command::new(BIN)
            .env("MONEMBEDDB_DIR", dir)
            .env("MONEMBEDDB_BIND", "127.0.0.1:0")
            .env("MONEMBEDDB_MAP_MIB", "32")
            .env_remove("MONEMBEDDB_RUNTIME_TOKEN_FILE")
            .env_remove("MONEMBEDDB_RUNTIME_URL")
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let mut line = String::new();
        BufReader::new(child.stderr.as_mut().unwrap())
            .read_line(&mut line)
            .unwrap();
        let url = format!(
            "http://{}",
            line.trim()
                .strip_prefix("monembeddb listening on ")
                .unwrap()
        );
        Self {
            child,
            url,
            client: Client::builder().no_proxy().build().unwrap(),
        }
    }
    async fn batch(&self, method: Method, resource: &str, items: Value) -> Value {
        self.client
            .request(method, format!("{}/v1/{resource}/batch", self.url))
            .json(&json!({"items":items}))
            .send()
            .await
            .unwrap()
            .error_for_status()
            .unwrap()
            .json()
            .await
            .unwrap()
    }
}

#[tokio::test]
async fn split_write_and_mixed_read_conflict() {
    let tmp = tempdir().unwrap();
    let svc = Service::start(tmp.path());
    // MD5 of "test". Seed conflicting metadata to exercise per-item errors.
    let key = "098f6bcd4621d373cade4e832627b4f6";
    let rows = json!([{ "md5":key,"sha256":"0".repeat(64),"embeddings":{(DINO):vec![1;768]} },{"md5":key,"embeddings":{(SIGLIP):vec![2;1024]}}]);
    for expected in [1, 0] {
        assert_eq!(
            svc.batch(Method::PUT, "embeddings", rows.clone()).await["inserted"],
            expected
        );
    }
    for resource in ["metadata", "embeddings"] {
        let reply = svc
            .batch(
                Method::POST,
                resource,
                json!([key,{"image":"dGVzdA=="},"0".repeat(32)]),
            )
            .await;
        assert_eq!(reply["results"][0]["md5"], key);
        assert_eq!(reply["results"][1]["status"], 409);
        assert_eq!(reply["results"][2]["status"], 404);
    }
}

#[tokio::test]
async fn encoding_failure_is_local_to_uploads_in_a_mixed_batch() {
    let tmp = tempdir().unwrap();
    let svc = Service::start(tmp.path());
    let key = "098f6bcd4621d373cade4e832627b4f6"; // MD5 of "test"
    let upload = json!({"image":"dGVzdA=="});
    let items = json!([key, upload, {"md5":key}, upload]);
    let missing = svc.batch(Method::POST, "embeddings", items.clone()).await;
    for (i, status) in [404, 503, 404, 503].into_iter().enumerate() {
        assert_eq!(missing["results"][i]["status"], status);
    }
    svc.batch(
        Method::PUT,
        "embeddings",
        json!([{"md5":key,"embeddings":{(DINO):vec![1;768]}}]),
    )
    .await;
    let partial = svc.batch(Method::POST, "embeddings", items).await;
    for i in [0, 2] {
        assert_eq!(partial["results"][i]["md5"], key);
        assert_eq!(
            partial["results"][i]["embeddings"][DINO],
            json!(vec![1.0; 768])
        );
        assert_eq!(partial["results"][i + 1]["status"], 503);
    }
}

#[tokio::test]
async fn compact_lookup_distinguishes_complete_partial_and_missing_in_request_order() {
    let tmp = tempdir().unwrap();
    let svc = Service::start(tmp.path());
    let keys: Vec<_> = (0..4u8).map(|b| hex::encode([b; 16])).collect();
    let vectors = json!({(DINO):vec![1.25;768],(SIGLIP):vec![-2.5;1024]});
    svc.batch(
        Method::PUT,
        "embeddings",
        json!([
            {"md5":keys[0],"embeddings":vectors},
            {"md5":keys[1],"embeddings":vectors,"sha256":hex::encode([42;32])},
            {"md5":keys[2],"embeddings":{(DINO):vec![0;768]}}
        ]),
    )
    .await;
    let format = "application/vnd.monembeddb.fusion-f32-v1";
    let reply = svc
        .client
        .post(format!("{}/v1/embeddings/batch", svc.url))
        .header("Accept", format)
        .json(&json!({"items":[keys[2],keys[1],keys[3],keys[0],keys[0]]}))
        .send()
        .await
        .unwrap();
    assert_eq!(reply.status(), StatusCode::OK);
    assert_eq!(reply.headers()["Content-Type"], format);
    let mut expected = Vec::new();
    for (key, tag) in [(2, 0), (1, 2), (3, 0), (0, 1), (0, 1)] {
        expected.extend_from_slice(&[key; 16]);
        expected.push(tag);
        if tag == 2 {
            expected.extend_from_slice(&[42; 32]);
        }
        if tag != 0 {
            expected.extend(1.25f32.to_le_bytes().repeat(768));
            expected.extend((-2.5f32).to_le_bytes().repeat(1024));
        }
    }
    assert_eq!(reply.bytes().await.unwrap().as_ref(), expected.as_slice());
}

#[tokio::test]
async fn full_size_batches_preserve_order() {
    let tmp = tempdir().unwrap();
    let svc = Service::start(tmp.path());
    let keys: Vec<_> = (0..1024).rev().map(|i| format!("{i:032x}")).collect();
    for chunk in keys.chunks(512) {
        let rows: Vec<_> = chunk
            .iter()
            .map(|key| json!({"md5":key,"embeddings":{(DINO):vec![1;768],(SIGLIP):vec![2;1024]}}))
            .collect();
        assert_eq!(
            svc.batch(Method::PUT, "embeddings", json!(rows)).await["inserted"],
            512
        );
    }
    let response = svc.batch(Method::POST, "embeddings", json!(keys)).await;
    let results = response["results"].as_array().unwrap();
    assert_eq!(results.len(), keys.len());
    for (item, key) in results.iter().zip(&keys) {
        assert_eq!(item["md5"].as_str(), Some(key.as_str()));
        assert_eq!(item["embeddings"][DINO].as_array().unwrap().len(), 768);
        assert_eq!(item["embeddings"][SIGLIP].as_array().unwrap().len(), 1024);
    }
}

#[tokio::test]
async fn offline_migration_skips_until_md5_is_known() {
    let tmp = tempdir().unwrap();
    let root = tmp.path();
    let dir = root.join("db");
    let manifest = root.join("mappings");
    let cache = root.join("cache.bin");
    fs::write(&manifest, b"").unwrap();
    let mut bytes =
        hex::decode("68c0eae53260e4dbd49abc23e938cdf66e6898c867cf01bdf64695468057767b").unwrap();
    bytes.extend(Sha256::digest(b"test"));
    bytes.extend(1.25f32.to_le_bytes().repeat(768));
    bytes.extend((-0.25f32).to_le_bytes().repeat(1024));
    fs::write(&cache, bytes).unwrap();
    let import = || {
        Command::new(BIN)
            .env("MONEMBEDDB_DIR", &dir)
            .env("MONEMBEDDB_MAP_MIB", "32")
            .arg("import-offline")
            .arg(&manifest)
            .arg(&cache)
            .output()
            .unwrap()
    };
    let out = import();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(String::from_utf8_lossy(&out.stdout).contains("1 skipped without MD5"));
    let key = "098f6bcd4621d373cade4e832627b4f6";
    {
        let svc = Service::start(&dir);
        assert_eq!(
            svc.batch(Method::POST, "embeddings", json!([key])).await["results"][0]["status"],
            404
        );
        // Providing metadata alone must not resurrect vectors from a SHA-keyed queue.
        let sha = hex::encode(Sha256::digest(b"test"));
        let status = svc
            .client
            .put(format!("{}/v1/metadata/batch", svc.url))
            .json(&json!({"items":[{"md5":key,"sha256":sha}]}))
            .send()
            .await
            .unwrap()
            .status();
        assert_eq!(status, StatusCode::NO_CONTENT);
        let results = svc
            .batch(Method::POST, "embeddings", json!([key, sha]))
            .await;
        assert_eq!(results["results"][0]["status"], 404);
        assert_eq!(results["results"][1]["status"], 400);
    }
    let out = import();
    assert!(out.status.success());
    assert!(String::from_utf8_lossy(&out.stdout).contains("1 inserted"));
    let svc = Service::start(&dir);
    let result = svc.batch(Method::POST, "embeddings", json!([key])).await;
    assert_eq!(
        result["results"][0]["embeddings"][DINO],
        json!(vec![1.25; 768])
    );
    assert_eq!(
        result["results"][0]["embeddings"][SIGLIP],
        json!(vec![-0.25; 1024])
    );
}
