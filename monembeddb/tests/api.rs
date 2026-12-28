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
const FUSION_F32: &str = "application/vnd.monembeddb.fusion-f32-v1";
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
        Self::start_with_runtime(dir, None)
    }
    fn start_with_runtime(dir: &Path, runtime: Option<&str>) -> Self {
        let mut command = Command::new(BIN);
        command
            .env_remove("MONEMBEDDB_RUNTIME_TOKEN_FILE")
            .env_remove("MONEMBEDDB_RUNTIME_URL");
        if let Some(url) = runtime {
            let token = dir.join("runtime-token");
            fs::write(&token, "test-token").unwrap();
            command
                .env("MONEMBEDDB_RUNTIME_URL", url)
                .env("MONEMBEDDB_RUNTIME_TOKEN_FILE", token);
        }
        let mut child = command
            .env("MONEMBEDDB_DIR", dir)
            .env("MONEMBEDDB_BIND", "127.0.0.1:0")
            .env("MONEMBEDDB_MAP_MIB", "32")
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

    async fn search_response(&self, body: Value) -> reqwest::Response {
        self.client
            .post(format!("{}/v1/search/similar", self.url))
            .json(&body)
            .send()
            .await
            .unwrap()
    }

    async fn search(&self, body: Value) -> Value {
        self.search_response(body)
            .await
            .error_for_status()
            .unwrap()
            .json()
            .await
            .unwrap()
    }
}

fn axis(dim: usize, first: f32) -> Vec<f32> {
    let mut values = vec![0.0; dim];
    values[0] = first;
    values
}

fn pair(dino: f32, siglip: f32) -> Value {
    json!({(DINO):axis(768, dino), (SIGLIP):axis(1024, siglip)})
}

#[tokio::test]
async fn search_ranks_full_concatenation_and_filters_before_top_k() {
    let tmp = tempdir().unwrap();
    let svc = Service::start(tmp.path());
    let [q, a, b, c, d, zero] = [10, 11, 12, 13, 14, 15].map(|i| format!("{i:032x}"));
    let sha = "a".repeat(64);
    svc.batch(
        Method::PUT,
        "embeddings",
        json!([
            {"md5":q,"embeddings":pair(3.,4.)},
            {"md5":d,"embeddings":pair(-6.,8.)},
            {"md5":c,"embeddings":pair(-3.,4.),"sha256":sha},
            {"md5":b,"embeddings":pair(3.,-4.)},
            {"md5":a,"embeddings":pair(6.,8.)},
            {"md5":zero,"embeddings":pair(0.,0.)}
        ]),
    )
    .await;
    let reply = svc.search(json!({"md5":q.to_uppercase()})).await;
    assert_eq!(reply["model"], "fusion");
    assert_eq!(reply["indexed"], 5);
    let rows = reply["results"].as_array().unwrap();
    assert_eq!(rows.len(), 4);
    for (row, (key, score)) in rows
        .iter()
        .zip([(&a, 1.), (&c, 0.28), (&d, 0.28), (&b, -0.28)])
    {
        assert_eq!(row["md5"], *key);
        assert!((row["similarity"].as_f64().unwrap() - score).abs() < 1e-6);
    }
    assert!(rows[0]["sha256"].is_null());
    assert_eq!(rows[1]["sha256"], sha);
    let filtered = svc
        .search(json!({
            "md5":q, "candidate_md5s":[q,b,d,c,c,"f".repeat(32)],
            "exclude_md5s":[c.to_uppercase()], "top_k":0
        }))
        .await;
    assert_eq!(filtered["results"], json!([rows[2]]));
    assert_eq!(filtered["indexed"], 5);
    assert_eq!(
        svc.search(json!({"md5":q,"candidate_md5s":[]})).await["results"],
        json!([])
    );
    assert_eq!(
        svc.search(json!({"md5":q,"min_similarity":1.0})).await["results"],
        json!([rows[0]])
    );
    for (model, dim, expected) in [(DINO, 768, vec![&a, &b]), (SIGLIP, 1024, vec![&a, &c, &d])] {
        let reply = svc.search(json!({"model":model, "vector":axis(dim,42.),"exclude_md5s":[q],"min_similarity":1})).await;
        assert_eq!(reply["model"], model);
        let keys: Vec<_> = reply["results"]
            .as_array()
            .unwrap()
            .iter()
            .map(|row| row["md5"].as_str().unwrap())
            .collect();
        assert_eq!(keys, expected);
    }
    let query = [axis(768, 3.), axis(1024, 4.)].concat();
    let exact = svc
        .search(json!({"vector":query, "min_similarity":1}))
        .await;
    assert_eq!(
        exact["results"],
        json!([{"md5":q,"similarity":1.0},rows[0]])
    );
}

#[tokio::test]
async fn search_filters_sparse_and_dense_candidates_across_word_boundaries() {
    let tmp = tempdir().unwrap();
    let svc = Service::start(tmp.path());
    let key = |i: usize| format!("{i:032x}");
    let rows: Vec<_> = (0..385)
        .map(|i| json!({"md5":key(i),"embeddings":{(DINO):axis(768,1.)}}))
        .collect();
    svc.batch(Method::PUT, "embeddings", json!(rows)).await;
    // Five candidates fit the sparse path. Six or more use the bitmap.
    for (ids, expected) in [
        (vec![], vec![]),
        (vec![998, 999], vec![]),
        (vec![384, 63, 64, 63, 999], vec![63, 384]),
        (
            vec![384, 63, 64, 63, 999, 0, 65, 127, 128],
            vec![63, 65, 128, 384],
        ),
    ] {
        let reply = svc
            .search(json!({
                "model":DINO, "md5":key(0),
                "candidate_md5s":ids.into_iter().map(key).collect::<Vec<_>>(),
                "exclude_md5s":[key(64), key(127), key(999)]
            }))
            .await;
        assert_eq!(reply["indexed"], 385);
        let matches: Vec<_> = expected
            .into_iter()
            .map(|i| json!({"md5":key(i),"similarity":1.0}))
            .collect();
        assert_eq!(reply["results"], json!(matches));
    }
}

#[tokio::test]
async fn single_model_indexes_include_partial_rows_and_track_completion() {
    let tmp = tempdir().unwrap();
    let svc = Service::start(tmp.path());
    let [a, b, q] = [1, 2, 3].map(|i| format!("{i:032x}"));
    svc.batch(
        Method::PUT,
        "embeddings",
        json!([
            {"md5":a,"embeddings":{(DINO):axis(768,1.)}},
            {"md5":q,"embeddings":pair(1.,1.)}
        ]),
    )
    .await;
    for (model, count) in [(DINO, 2), (SIGLIP, 1), ("fusion", 1)] {
        assert_eq!(
            svc.search(json!({"model":model,"md5":q})).await["indexed"],
            count
        );
    }
    svc.batch(
        Method::PUT,
        "embeddings",
        json!([
            {"md5":b,"embeddings":{(SIGLIP):axis(1024,1.)}}
        ]),
    )
    .await;
    for (model, key) in [(DINO, &a), (SIGLIP, &b)] {
        let single = svc.search(json!({"model":model,"md5":key})).await;
        assert_eq!(single["indexed"], 2);
        assert_eq!(single["results"], json!([{"md5":q,"similarity":1.0}]));
        assert_eq!(
            svc.search_response(json!({"md5":key})).await.status(),
            StatusCode::NOT_FOUND
        );
    }
    svc.batch(
        Method::PUT,
        "embeddings",
        json!([
            {"md5":a,"sha256":"a".repeat(64),"embeddings":{(SIGLIP):axis(1024,1.)}}
        ]),
    )
    .await;
    for (model, count) in [(DINO, 2), (SIGLIP, 3), ("fusion", 2)] {
        let reply = svc.search(json!({"model":model,"md5":q})).await;
        assert_eq!(reply["indexed"], count);
        assert_eq!(reply["results"][0]["md5"], a);
        assert_eq!(reply["results"][0]["sha256"], "a".repeat(64));
    }
}

#[tokio::test]
async fn search_matches_portable_cosine_and_snaps_dense_identical_vectors() {
    let tmp = tempdir().unwrap();
    let svc = Service::start(tmp.path());
    let [q, same, other] = [1, 2, 3].map(|i| format!("{i:032x}"));
    let x: Vec<_> = (0..1792).map(|i| (i % 37) as f32 - 18.).collect();
    let y: Vec<_> = (0..1792)
        .map(|i| (i % 23) as f32 - 11. - x[i] * 0.5)
        .collect();
    let split = |v: &[f32]| json!({(DINO):&v[..768], (SIGLIP):&v[768..]});
    svc.batch(
        Method::PUT,
        "embeddings",
        json!([
            {"md5":q,"embeddings":split(&x)},
            {"md5":same,"embeddings":split(&x)},
            {"md5":other,"embeddings":split(&y)}
        ]),
    )
    .await;
    for (model, range) in [(DINO, 0..768), (SIGLIP, 768..1792), ("fusion", 0..1792)] {
        let exact = svc
            .search(json!({"model":model,"md5":q,"min_similarity":1.0}))
            .await;
        assert_eq!(exact["results"], json!([{"md5":same,"similarity":1.0}]));
        let a = &x[range.clone()];
        let b = &y[range];
        let dot = |a: &[f32], b: &[f32]| {
            a.iter()
                .zip(b)
                .map(|(&u, &v)| f64::from(u) * f64::from(v))
                .sum::<f64>()
        };
        let expected = dot(a, b) / (dot(a, a) * dot(b, b)).sqrt();
        let reply = svc
            .search(json!({"model":model,"vector":a,"candidate_md5s":[other]}))
            .await;
        let actual = reply["results"][0]["similarity"].as_f64().unwrap();
        assert!(
            (actual - expected).abs() < 1e-6,
            "{model}: {actual} vs {expected}"
        );
        // Cosines about 0.5e-6 and 2e-6 below 1.0 straddle the Python cutoff.
        for (offset, expected) in [
            (0.001, json!([{"md5":q,"similarity":1.0}])),
            (0.002, json!([])),
        ] {
            let mut near = a.to_vec();
            near[0] += (dot(a, a).sqrt() * offset) as f32;
            let reply = svc
                .search(
                    json!({"model":model,"vector":near,"min_similarity":1.0,"candidate_md5s":[q]}),
                )
                .await;
            assert_eq!(reply["results"], expected, "{model} offset {offset}");
        }
    }
}

#[tokio::test]
async fn search_tracks_new_pairs_and_cache_hit_metadata_without_replacing_vectors() {
    let tmp = tempdir().unwrap();
    let svc = Service::start(tmp.path());
    let q = "0".repeat(32);
    let test = "098f6bcd4621d373cade4e832627b4f6";
    let hello = "5d41402abc4b2a76b9719d911017c592";
    svc.batch(
        Method::PUT,
        "embeddings",
        json!([
            {"md5":q, "embeddings": pair(3.,4.)},
            {"md5":test,"embeddings":{(DINO):axis(768,3.)}}
        ]),
    )
    .await;
    let before = svc.search(json!({"md5":q})).await;
    assert_eq!(before, json!({"model":"fusion","indexed":1,"results":[]}));
    svc.batch(
        Method::PUT,
        "embeddings",
        json!([
            {"md5":test,"embeddings":pair(-3.,4.)},
            {"md5":hello,"sha256":"0".repeat(64),"embeddings":pair(4.,3.)}
        ]),
    )
    .await;
    let after = svc.search(json!({"md5":q})).await;
    assert_eq!(after["indexed"], 3);
    assert_eq!(after["results"][0], json!({"md5":test,"similarity":1.0}));
    let mixed = svc
        .batch(
            Method::POST,
            "embeddings",
            json!([
                test,{"image":"dGVzdA=="},{"image":"aGVsbG8="},hello
            ]),
        )
        .await;
    let sha = hex::encode(Sha256::digest(b"test"));
    assert_eq!(mixed["results"][0]["sha256"], sha);
    assert_eq!(mixed["results"][1]["sha256"], sha);
    assert_eq!(mixed["results"][2]["status"], 409);
    assert_eq!(mixed["results"][3]["md5"], hello);
    let updated = svc.search(json!({"md5":q})).await;
    assert_eq!(updated["indexed"], 3);
    assert_eq!(updated["results"][0]["sha256"], sha);
    drop(svc);
    assert_eq!(
        Service::start(tmp.path()).search(json!({"md5":q})).await,
        updated
    );
}

#[tokio::test]
async fn cached_indexes_follow_external_publications_even_across_a_local_write() {
    let tmp = tempdir().unwrap();
    let svc = Service::start(tmp.path());
    let external = Service::start(tmp.path());
    let [query, a, b] = [1, 2, 3].map(|i| format!("{i:032x}"));
    svc.batch(
        Method::PUT,
        "embeddings",
        json!([{"md5":query,"embeddings":pair(1.,1.)}]),
    )
    .await;
    for model in ["fusion", DINO, SIGLIP] {
        assert_eq!(
            svc.search(json!({"model":model,"md5":query})).await["indexed"],
            1
        );
    }
    external
        .batch(
            Method::PUT,
            "embeddings",
            json!([{"md5":a,"embeddings":pair(1.,1.)}]),
        )
        .await;
    assert_eq!(
        svc.search(json!({"md5":query})).await["results"][0]["md5"],
        a
    );
    // Both single-model indexes still predate the external write.
    svc.batch(
        Method::PUT,
        "embeddings",
        json!([{"md5":b,"embeddings":pair(1.,1.)}]),
    )
    .await;
    for model in ["fusion", DINO, SIGLIP] {
        let reply = svc.search(json!({"model":model,"md5":query})).await;
        assert_eq!(reply["indexed"], 3);
        assert_eq!(reply["results"][0]["md5"], a);
        assert_eq!(reply["results"][1]["md5"], b);
    }
}

#[tokio::test]
async fn first_search_and_publication_share_consistent_snapshots() {
    let tmp = tempdir().unwrap();
    let svc = Service::start(tmp.path());
    let [query, a, b] = [1, 2, 3].map(|i| format!("{i:032x}"));
    svc.batch(
        Method::PUT,
        "embeddings",
        json!([
            {"md5":query,"embeddings":pair(1.,1.)}
        ]),
    )
    .await;
    let rows = json!([
        {"md5":b,"embeddings":pair(1.,1.)},
        {"md5":a,"embeddings":pair(1.,1.)}
    ]);
    let search = || svc.search(json!({"md5":query}));
    let (left, inserted, right) = tokio::join!(
        search(),
        svc.batch(Method::PUT, "embeddings", rows),
        search()
    );
    assert_eq!(inserted["inserted"], 2);
    let after = search().await;
    assert_eq!(after["indexed"], 3);
    assert_eq!(after["results"][0]["md5"], a);
    assert_eq!(after["results"][1]["md5"], b);
    let before = json!({"model":"fusion","indexed":1,"results":[]});
    for snapshot in [left, right] {
        assert!(snapshot == before || snapshot == after);
    }
}

#[tokio::test]
async fn search_rejects_malformed_queries_and_distinguishes_unknown_md5() {
    let tmp = tempdir().unwrap();
    let svc = Service::start(tmp.path());
    let key = "0".repeat(32);
    for bad in [
        json!({}),
        json!({"md5":key,"vector":axis(1792,1.)}),
        json!({"md5":"xyz"}),
        json!({"md5":key,"model":"all"}),
        json!({"vector":axis(768,1.)}),
        json!({"model":SIGLIP,"vector":axis(1024,0.)}),
        json!({"md5":key,"candidate_md5s":["bad"]}),
        json!({"md5":key,"exclude_md5s":["bad"]}),
    ] {
        assert_eq!(
            svc.search_response(bad).await.status(),
            StatusCode::BAD_REQUEST
        );
    }
    assert_eq!(
        svc.search_response(json!({"md5":key})).await.status(),
        StatusCode::NOT_FOUND
    );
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
async fn concurrent_metadata_conflicts_only_fail_the_affected_uploads() {
    use axum::{Json, Router, body::Bytes, routing::post};
    use std::{sync::Arc, time::Duration};
    use tokio::sync::{Notify, Semaphore};

    let tmp = tempdir().unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let started = Arc::new(Notify::new());
    let gate = Arc::new(Semaphore::new(0));
    let encode = {
        let started = started.clone();
        let gate = gate.clone();
        move |body: Bytes| {
            let started = started.clone();
            let gate = gate.clone();
            async move {
                started.notify_one();
                let _permit = gate.acquire().await.unwrap();
                if body == "hello" {
                    return Err(StatusCode::UNPROCESSABLE_ENTITY);
                }
                Ok(Json(pair(1., 2.)))
            }
        }
    };
    let runtime = Router::new().route("/v1/embeddings", post(encode));
    let server = tokio::spawn(async move { axum::serve(listener, runtime).await.unwrap() });
    let svc = Service::start_with_runtime(tmp.path(), Some(&url));
    let test = "098f6bcd4621d373cade4e832627b4f6";
    let hello = "5d41402abc4b2a76b9719d911017c592";
    let world = "7d793037a0760186574b0282f2f435e7";
    let lookup = svc.batch(
        Method::POST,
        "embeddings",
        json!([
            {"image":"dGVzdA=="}, {"image":"aGVsbG8="}, {"image":"d29ybGQ="}, test, hello, world
        ]),
    );
    let publish = async {
        tokio::time::timeout(Duration::from_secs(10), started.notified())
            .await
            .unwrap();
        // Race a successful encode and a failed encode after the initial cache read.
        svc.batch(
            Method::PUT,
            "embeddings",
            json!([
                {"md5":test,"sha256":"0".repeat(64),"embeddings":{(DINO):axis(768,3.)}},
                {"md5":hello,"sha256":"1".repeat(64),"embeddings":pair(3.,4.)}
            ]),
        )
        .await;
        gate.add_permits(1);
    };
    let (reply, ()) = tokio::join!(lookup, publish);
    server.abort();
    let results = &reply["results"];
    assert_eq!(results[0]["status"], 409);
    assert_eq!(results[1]["status"], 409);
    assert_eq!(results[2]["md5"], world);
    assert_eq!(results[2]["sha256"], hex::encode(Sha256::digest(b"world")));
    assert_eq!(results[3]["md5"], test);
    assert!(results[3]["embeddings"][SIGLIP].is_null());
    assert_eq!(results[4]["md5"], hello);
    assert_eq!(results[5], results[2]);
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
        assert!(missing["results"][i].get("retry_after").is_none());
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
    let mut dino: Vec<_> = (0..768).map(|i| i as f32 * 0.125).collect();
    dino[0] = -0.0;
    let siglip: Vec<_> = (0..1024).map(|i| i as f32 * -0.25).collect();
    let vectors = json!({(DINO):dino,(SIGLIP):siglip});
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
    let reply = svc
        .client
        .post(format!("{}/v1/embeddings/batch", svc.url))
        .header("Accept", FUSION_F32)
        .json(&json!({"items":[keys[2],keys[1],keys[3],keys[0],keys[0]]}))
        .send()
        .await
        .unwrap();
    assert_eq!(reply.status(), StatusCode::OK);
    assert_eq!(reply.headers()["Content-Type"], FUSION_F32);
    let mut expected = Vec::new();
    for (key, tag) in [(2, 0), (1, 2), (3, 0), (0, 1), (0, 1)] {
        expected.extend_from_slice(&[key; 16]);
        expected.push(tag);
        if tag == 2 {
            expected.extend_from_slice(&[42; 32]);
        }
        if tag != 0 {
            expected.extend(dino.iter().chain(&siglip).flat_map(|x| x.to_le_bytes()));
        }
    }
    assert_eq!(reply.bytes().await.unwrap().as_ref(), expected.as_slice());
}

// Inject corruption through a separate LMDB writer.
fn replace_vectors(root: &Path, model: &str, records: Vec<(u8, Vec<u8>)>) {
    use heed::{CommitOrAbort, EnvOpenOptions, types::Bytes};
    let env = unsafe { EnvOpenOptions::new().open(root.join(model)) }.unwrap();
    env.create_databases_and_commit(env.write_txn().unwrap(), |opener, txn| {
        let db = opener.create_database::<Bytes, Bytes>(txn, None)?;
        for (id, bytes) in records {
            db.put(txn, &[id; 16], &bytes)?;
        }
        Ok::<_, heed::Error>(CommitOrAbort::<_, ()>::Commit(()))
    })
    .unwrap()
    .unwrap_commit();
}

#[tokio::test]
async fn index_rejects_nonfinite_final_components_in_either_model() {
    let tmp = tempdir().unwrap();
    let key = hex::encode([1; 16]);
    let svc = Service::start(tmp.path());
    svc.batch(
        Method::PUT,
        "embeddings",
        json!([{"md5":key,"embeddings":pair(1.,2.)}]),
    )
    .await;
    drop(svc);
    for (model, dim, invalid) in [(DINO, 768, f32::NAN), (SIGLIP, 1024, f32::NEG_INFINITY)] {
        let mut bytes = 1f32.to_le_bytes().repeat(dim - 1);
        bytes.extend(invalid.to_le_bytes());
        replace_vectors(tmp.path(), model, vec![(1, bytes)]);
    }
    let svc = Service::start(tmp.path());
    for model in [DINO, SIGLIP, "fusion"] {
        assert_eq!(
            svc.search_response(json!({"md5":key,"model":model}))
                .await
                .status(),
            StatusCode::INTERNAL_SERVER_ERROR
        );
    }
}

#[tokio::test]
async fn malformed_published_vectors_fail_json_binary_and_index_reads() {
    let tmp = tempdir().unwrap();
    let keys = [1u8, 2, 3, 4, 5].map(|i| hex::encode([i; 16]));
    let rows: Vec<_> = keys
        .iter()
        .map(|key| json!({"md5":key,"embeddings":pair(1.,2.)}))
        .collect();
    let svc = Service::start(tmp.path());
    svc.batch(Method::PUT, "embeddings", json!(rows)).await;
    // Bad lengths now prevent startup. Exercise read-time checks after startup.
    for (model, records) in [
        (
            DINO,
            vec![
                (1, vec![0; 3071]),
                (2, vec![0; 3073]),
                (3, f32::NAN.to_le_bytes().repeat(768)),
            ],
        ),
        (
            SIGLIP,
            vec![
                (4, vec![0; 4099]),
                (5, f32::INFINITY.to_le_bytes().repeat(1024)),
            ],
        ),
    ] {
        replace_vectors(tmp.path(), model, records);
    }
    for key in &keys {
        for accept in [FUSION_F32, "application/json"] {
            let response = svc
                .client
                .post(format!("{}/v1/embeddings/batch", svc.url))
                .header("Accept", accept)
                .json(&json!({"items":[key]}))
                .send()
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
        }
    }
    assert_eq!(
        svc.search_response(json!({"md5":keys[0]})).await.status(),
        StatusCode::INTERNAL_SERVER_ERROR
    );
}

fn open_error(root: &Path, mib: usize) -> String {
    // A missing manifest ensures this command exits even if Store::open unexpectedly succeeds.
    let output = Command::new(BIN)
        .env("MONEMBEDDB_DIR", root)
        .env("MONEMBEDDB_MAP_MIB", mib.to_string())
        .arg("import-offline")
        .arg(root.join("missing.jsonl"))
        .arg(root.join("missing.bin"))
        .output()
        .unwrap();
    assert!(!output.status.success());
    String::from_utf8(output.stderr).unwrap()
}

async fn leave_first_publication_pending(root: &Path) {
    let key = "a".repeat(32);
    let svc = Service::start(root);
    // Abort the batch after the durable intent, before any masks are published.
    let response = svc
        .client
        .put(format!("{}/v1/embeddings/batch", svc.url))
        .json(&json!({"items":[
            {"md5":key, "sha256":"0".repeat(64), "embeddings":pair(1.,2.)},
            {"md5":key, "sha256":"1".repeat(64), "embeddings":pair(1.,2.)}
        ]}))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::CONFLICT);
}

#[tokio::test]
async fn stale_pending_snapshot_cannot_hide_published_vectors() {
    for (model, dim) in [(DINO, 768), (SIGLIP, 1024)] {
        let tmp = tempdir().unwrap();
        let root = tmp.path();
        leave_first_publication_pending(root).await;
        let metadata = root.join("metadata/data.mdb");
        let pending = fs::read(&metadata).unwrap();
        let svc = Service::start(root);
        let rows = json!([{"md5":"a".repeat(32),"embeddings":{(model):axis(dim,1.)}}]);
        assert_eq!(
            svc.batch(Method::PUT, "embeddings", rows).await["inserted"],
            1
        );
        drop(svc);
        fs::write(metadata, pending).unwrap();
        assert!(open_error(root, 32).contains("vector store generation"));
    }
}

#[tokio::test]
async fn interrupted_first_publication_stays_hidden_until_retry() {
    let tmp = tempdir().unwrap();
    let root = tmp.path();
    let key = "a".repeat(32);
    leave_first_publication_pending(root).await;
    // Reproduce a stop after either vector commit, before the metadata commit.
    for (model, dim) in [(DINO, 768), (SIGLIP, 1024)] {
        replace_vectors(root, model, vec![(0xaa, 1f32.to_le_bytes().repeat(dim))]);
        let svc = Service::start(root);
        assert_eq!(
            svc.batch(Method::POST, "embeddings", json!([key])).await["results"][0]["status"],
            404
        );
    }
    // A second interruption must be recoverable from the refreshed intent.
    leave_first_publication_pending(root).await;
    replace_vectors(root, DINO, vec![(0xaa, 2f32.to_le_bytes().repeat(768))]);
    let svc = Service::start(root);
    assert_eq!(
        svc.search(json!({"vector":axis(1792,1.)})).await["indexed"],
        0
    );
    let rows = json!([{"md5":key,"sha256":"2".repeat(64),"embeddings":pair(3.,4.)}]);
    for inserted in [1, 0] {
        assert_eq!(
            svc.batch(Method::PUT, "embeddings", rows.clone()).await["inserted"],
            inserted
        );
    }
    assert_eq!(svc.search(json!({"md5":key})).await["indexed"], 1);
    drop(svc);
    let svc = Service::start(root);
    let reply = svc.batch(Method::POST, "embeddings", json!([key])).await;
    assert_eq!(reply["results"][0], rows[0]);
}

#[tokio::test]
async fn startup_rejects_missing_or_malformed_published_model_rows() {
    for (model, dim) in [(DINO, 768), (SIGLIP, 1024)] {
        let tmp = tempdir().unwrap();
        let root = tmp.path();
        let svc = Service::start(root);
        svc.batch(
            Method::PUT,
            "embeddings",
            json!([{"md5":hex::encode([1;16]),"embeddings":pair(1.,2.)}]),
        )
        .await;
        drop(svc);
        // A different model snapshot can have the correct count but the wrong key.
        fs::rename(root.join(model), root.join("original")).unwrap();
        fs::create_dir(root.join(model)).unwrap();
        replace_vectors(root, model, vec![(2, vec![0; dim * 4])]);
        let error = open_error(root, 32);
        assert!(
            error.contains(model) && error.contains("published embedding is missing"),
            "{error}"
        );
        for len in [dim * 4 - 1, dim * 4 + 1] {
            replace_vectors(root, model, vec![(1, vec![0; len])]);
            let error = open_error(root, 32);
            assert!(
                error.contains(model) && error.contains("invalid stored vector length"),
                "{error}"
            );
        }
    }
}

#[tokio::test]
async fn startup_rejects_truncated_metadata_with_either_vector_store_populated() {
    for (model, dim) in [(DINO, 768), (SIGLIP, 1024)] {
        let tmp = tempdir().unwrap();
        let root = tmp.path();
        let metadata = root.join("metadata/data.mdb");
        drop(Service::start(root));
        let empty = fs::read(&metadata).unwrap();
        let svc = Service::start(root);
        svc.batch(
            Method::PUT,
            "embeddings",
            json!([
                {"md5":"1".repeat(32),"embeddings":{(model):axis(dim,1.)}}
            ]),
        )
        .await;
        drop(svc);
        // Missing optional SHA-256 metadata is valid while the publication table survives.
        drop(Service::start(root));
        for bytes in [empty, Vec::new()] {
            fs::write(&metadata, bytes).unwrap();
            assert!(open_error(root, 32).contains("empty or truncated metadata"));
        }
    }
}

#[test]
fn startup_rejects_missing_environments_and_excessive_map_sizes_before_creation() {
    let tmp = tempdir().unwrap();
    let root = tmp.path();
    assert!(open_error(root, usize::MAX / (1024 * 1024)).contains("SigLIP map size overflow"));
    assert_eq!(fs::read_dir(root).unwrap().count(), 0);
    drop(Service::start(root));
    for model in ["metadata", DINO, SIGLIP] {
        let path = root.join(model);
        let backup = root.join("backup");
        fs::rename(&path, &backup).unwrap();
        assert!(open_error(root, 32).contains("incomplete LMDB layout"));
        assert!(!path.exists());
        fs::rename(backup, path).unwrap();
    }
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
    let defaults = svc.search(json!({"md5":keys[0]})).await;
    assert_eq!(defaults["results"].as_array().unwrap().len(), 10);
    let capped = svc.search(json!({"md5":keys[0], "top_k":999})).await;
    let results = capped["results"].as_array().unwrap();
    assert_eq!(results.len(), 200);
    for (i, row) in results.iter().enumerate() {
        assert_eq!(row["md5"], format!("{i:032x}"));
        assert_eq!(row["similarity"], 1.0);
    }
    // The best match arrives in the final, partial scan block.
    let last = "f".repeat(32);
    svc.batch(
        Method::PUT,
        "embeddings",
        json!([{"md5":last,"embeddings":pair(1.,0.)}]),
    )
    .await;
    let reply = svc.search(json!({"vector":axis(1792,1.),"top_k":2})).await;
    assert_eq!(reply["indexed"], 1025);
    assert_eq!(reply["results"].as_array().unwrap().len(), 2);
    assert_eq!(reply["results"][0]["md5"], last);
    assert_eq!(reply["results"][1]["md5"], "0".repeat(32));
}

fn write_metal_cache(path: &Path, images: &[&[u8]]) {
    let mut bytes =
        hex::decode("68c0eae53260e4dbd49abc23e938cdf66e6898c867cf01bdf64695468057767b").unwrap();
    for image in images {
        bytes.extend(Sha256::digest(image));
        bytes.extend(1.25f32.to_le_bytes().repeat(768));
        bytes.extend((-0.25f32).to_le_bytes().repeat(1024));
    }
    fs::write(path, bytes).unwrap();
}

#[tokio::test]
async fn legacy_migration_skips_empty_md5_and_ignores_unwanted_mappings() {
    use axum::{Json, Router, extract::Query, routing::get};
    use std::collections::HashMap;

    let tmp = tempdir().unwrap();
    let root = tmp.path();
    let cache = root.join("cache.bin");
    write_metal_cache(&cache, &[b"missing", b"test"]);
    let key = "098f6bcd4621d373cade4e832627b4f6";
    let sha = hex::encode(Sha256::digest(b"test"));
    let rows = json!([
        {"id":1,"md5":"","sha256":hex::encode(Sha256::digest(b"missing")),"is_missing":false},
        {"id":2,"md5":"invalid","sha256":"0".repeat(64),"is_missing":false},
        {"id":3,"md5":key.to_uppercase(),"sha256":sha.to_uppercase(),"is_missing":false}
    ]);
    let app = Router::new()
        .route(
            "/api/v1/galleries",
            get(|| async { Json(json!([{"name":"test"}])) }),
        )
        .route(
            "/api/v1/images/search",
            get(
                move |Query(params): Query<HashMap<String, String>>| async move {
                    let results = if params["q"].is_empty() {
                        rows
                    } else {
                        json!([])
                    };
                    Json(json!({"results":results}))
                },
            ),
        );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let config = root.join("config");
    fs::write(&config, json!({"url":url,"token":"unused"}).to_string()).unwrap();
    let mut command = Command::new(BIN);
    command
        .env("MONEMBEDDB_DIR", root)
        .env("MONEMBEDDB_MAP_MIB", "32")
        .env("NO_PROXY", "127.0.0.1")
        .arg("import-legacy")
        .arg(config)
        .arg(cache);
    let out = tokio::task::spawn_blocking(move || command.output().unwrap())
        .await
        .unwrap();
    server.abort();
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{stderr}");
    assert!(stderr.contains("1 skipped with empty MD5"), "{stderr}");
    assert!(String::from_utf8_lossy(&out.stdout).contains("1 skipped without MD5"));
    let svc = Service::start(root);
    let reply = svc.batch(Method::POST, "embeddings", json!([key])).await;
    assert_eq!(reply["results"][0]["sha256"], sha);
}

#[tokio::test]
async fn offline_migration_skips_until_md5_is_known() {
    let tmp = tempdir().unwrap();
    let root = tmp.path();
    let dir = root.join("db");
    let manifest = root.join("mappings");
    let cache = root.join("cache.bin");
    fs::write(&manifest, b"").unwrap();
    write_metal_cache(&cache, &[b"test"]);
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
