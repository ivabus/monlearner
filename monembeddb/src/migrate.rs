use crate::store::{
    DINO_DIM, Metadata, SIGLIP_DIM, Store, Vectors, WRITE_LIMIT, Write, decode, md5_key, sha_key,
};
use anyhow::{Context, Result, ensure};
use futures_util::future::try_join_all;
use reqwest::{Client, Url};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{
    collections::{HashMap, HashSet},
    fs::{self, File},
    io::{BufRead, BufReader, Read, Seek, SeekFrom},
    path::{Path, PathBuf},
    time::Duration,
};

const SIGNATURE: &str = "fusion-v1-v1-1.0.31-1f9ed8a2378d65e24bb710ba522ac9fa7be4e036d7aefb4384ce022833926332-size384-5aceb4e0c3cb7d93853cf2ebc58f6c8351ae5694901dd1e0c308b4409dedf42d";
const HASH_BYTES: usize = 32;
const RECORD_BYTES: usize = HASH_BYTES + (DINO_DIM + SIGLIP_DIM) * 4;

struct Cache {
    path: PathBuf,
    reader: BufReader<File>,
    count: u64,
    metal: bool,
}

impl Cache {
    fn open(path: PathBuf) -> Result<Self> {
        let file = File::open(&path).with_context(|| format!("open {}", path.display()))?;
        let length = file.metadata()?.len();
        let mut reader = BufReader::with_capacity(RECORD_BYTES * 128, file);
        let mut header = [0; HASH_BYTES];
        reader.read_exact(&mut header)?;
        let dimensions = DINO_DIM + SIGLIP_DIM;
        let metal = [true, false]
            .into_iter()
            .find(|metal| {
                let hash = Sha256::digest(format!(
                    "monlearner:normalized-fusion:1:{SIGNATURE}:{dimensions}:{metal}"
                ));
                hash[..] == header
            })
            .with_context(|| format!("incompatible runtime cache {}", path.display()))?;
        let bytes = length - HASH_BYTES as u64;
        let tail = bytes % RECORD_BYTES as u64;
        if tail != 0 {
            eprintln!(
                "{}: ignoring {tail} bytes of an incomplete final record",
                path.display()
            );
        }
        Ok(Self {
            path,
            reader,
            count: bytes / RECORD_BYTES as u64,
            metal,
        })
    }

    fn import(mut self, store: &Store, matches: &HashMap<[u8; 32], Metadata>) -> Result<()> {
        let mut record = [0; RECORD_BYTES];
        let mut pending = Vec::with_capacity(WRITE_LIMIT);
        let (mut absent, mut invalid, mut inserted) = (0, 0, 0);
        for _ in 0..self.count {
            self.reader.read_exact(&mut record)?;
            let digest: &[u8; 32] = record[..HASH_BYTES].try_into().unwrap();
            let Some(meta) = matches.get(digest) else {
                absent += 1;
                continue;
            };
            let vectors = Vectors {
                dino: Some(decode(&record[HASH_BYTES..HASH_BYTES + DINO_DIM * 4])),
                siglip: Some(decode(&record[HASH_BYTES + DINO_DIM * 4..])),
            };
            if vectors.validate().is_err() {
                invalid += 1;
                continue;
            }
            pending.push(Write {
                key: md5_key(&meta.md5)?,
                metadata: Some(meta.clone()),
                vectors,
            });
            if pending.len() == WRITE_LIMIT {
                inserted += store.write(std::mem::take(&mut pending))?;
            }
        }
        inserted += store.write(pending)?;
        let existing = self.count - absent - invalid - inserted as u64;
        println!(
            "{}: {} records, {inserted} inserted, {existing} already present, {absent} skipped without MD5, {invalid} invalid",
            self.path.display(),
            self.count
        );
        Ok(())
    }
}

// Offline recovery uses mappings of original bytes only (never a thumbnail's digest).
fn merge_mapping(map: &mut HashMap<[u8; 32], Metadata>, mut meta: Metadata) -> Result<()> {
    meta.normalize()?;
    let sha = sha_key(&meta.sha256)?;
    if let Some(old) = map.get(&sha) {
        ensure!(
            old.md5 == meta.md5,
            "conflicting MD5 for SHA-256 {}",
            meta.sha256
        );
        ensure!(
            old.file_size
                .zip(meta.file_size)
                .is_none_or(|(a, b)| a == b),
            "conflicting sizes for SHA-256 {}",
            meta.sha256
        );
        meta.file_size = meta.file_size.or(old.file_size);
    }
    map.insert(sha, meta);
    Ok(())
}

pub fn import_offline(store: Store, manifest: &Path, paths: Vec<PathBuf>) -> Result<()> {
    let mut mappings = HashMap::new();
    for meta in store.known_metadata()? {
        merge_mapping(&mut mappings, meta)?;
    }
    for (i, line) in BufReader::new(File::open(manifest)?).lines().enumerate() {
        let meta = serde_json::from_str(&line?)
            .with_context(|| format!("{}:{}", manifest.display(), i + 1))?;
        merge_mapping(&mut mappings, meta)?;
    }
    let mut md5s = HashSet::new();
    ensure!(
        mappings.values().all(|m| md5s.insert(&m.md5)),
        "two SHA-256 digests map to one MD5"
    );
    let caches = paths
        .into_iter()
        .map(Cache::open)
        .collect::<Result<Vec<_>>>()?;
    ensure!(
        caches.iter().all(|c| c.metal),
        "offline recovery requires a Metal cache"
    );
    for cache in caches {
        cache.import(&store, &mappings)?;
    }
    Ok(())
}

#[derive(Deserialize)]
struct Config {
    url: String,
    token: String,
}

struct Monbooru {
    client: Client,
    url: Url,
    token: String,
}

#[derive(Deserialize)]
struct Gallery {
    name: String,
}

#[derive(Deserialize)]
struct Image {
    id: u64,
    md5: Option<String>,
    sha256: Option<String>,
    file_size: Option<u64>,
    is_missing: bool,
}

#[derive(Deserialize)]
struct Page {
    results: Vec<Image>,
}

impl Monbooru {
    fn open(config: &Path) -> Result<Self> {
        let config: Config = serde_json::from_slice(&fs::read(config)?)?;
        let url = Url::parse(&format!("{}/", config.url.trim_end_matches('/')))?;
        ensure!(
            matches!(url.scheme(), "http" | "https")
                && url.username().is_empty()
                && url.password().is_none()
                && url.query().is_none()
                && url.fragment().is_none(),
            "invalid Monbooru URL"
        );
        let client = Client::builder()
            .timeout(Duration::from_secs(30))
            .redirect(reqwest::redirect::Policy::none())
            .build()?;
        ensure!(
            !config.token.trim().is_empty(),
            "Monbooru read token is empty"
        );
        Ok(Self {
            client,
            url,
            token: config.token,
        })
    }

    async fn get<T: serde::de::DeserializeOwned>(
        &self,
        path: &str,
        query: &[(&str, &str)],
    ) -> Result<T> {
        let response = self
            .client
            .get(self.url.join(path)?)
            .query(query)
            .bearer_auth(self.token.trim())
            .send()
            .await?;
        ensure!(
            response.status().is_success(),
            "Monbooru {path}: HTTP {}",
            response.status()
        );
        Ok(response.json().await?)
    }

    async fn scan(&self, gallery: &str, wanted: &HashSet<[u8; 32]>) -> Result<Vec<Metadata>> {
        let mut last_id = 0;
        let mut found = Vec::new();
        let mut empty_md5 = 0;
        loop {
            let query = if last_id == 0 {
                String::new()
            } else {
                format!("id:>{last_id}")
            };
            let page: Page = self
                .get(
                    "api/v1/images/search",
                    &[
                        ("gallery", gallery),
                        ("q", &query),
                        ("sort", "id"),
                        ("order", "asc"),
                        ("limit", "200"),
                        ("include_total", "false"),
                    ],
                )
                .await
                .with_context(|| format!("scan gallery {gallery} after ID {last_id}"))?;
            if page.results.is_empty() {
                break;
            }
            for row in page.results {
                ensure!(row.id > last_id, "Monbooru returned out-of-order IDs");
                last_id = row.id;
                if row.is_missing {
                    continue;
                }
                if let (Some(md5), Some(sha256)) = (row.md5, row.sha256) {
                    if md5.is_empty() {
                        empty_md5 += 1;
                        continue;
                    }
                    if !wanted.contains(&sha_key(&sha256)?) {
                        continue;
                    }
                    // merge_mapping normalizes only the selected records.
                    found.push(Metadata {
                        md5,
                        sha256,
                        file_size: row.file_size,
                    });
                }
            }
        }
        eprintln!(
            "Monbooru {gallery}: {} matching images, {empty_md5} skipped with empty MD5",
            found.len()
        );
        Ok(found)
    }
}

pub async fn import(store: Store, config: &Path, paths: Vec<PathBuf>) -> Result<()> {
    let source = Monbooru::open(config)?;
    let (caches, wanted) = tokio::task::spawn_blocking(move || -> Result<_> {
        let mut caches = Vec::new();
        let mut wanted = HashSet::new();
        for path in paths {
            let mut cache = Cache::open(path)?;
            let mut record = [0; RECORD_BYTES];
            for _ in 0..cache.count {
                cache.reader.read_exact(&mut record)?;
                let digest: [u8; 32] = record[..HASH_BYTES].try_into().unwrap();
                wanted.insert(digest);
            }
            cache.reader.seek(SeekFrom::Start(HASH_BYTES as u64))?;
            caches.push(cache);
        }
        caches.sort_by_key(|cache| !cache.metal);
        Ok((caches, wanted))
    })
    .await??;
    let galleries: Vec<Gallery> = source.get("api/v1/galleries", &[]).await?;
    ensure!(!galleries.is_empty(), "Monbooru returned no galleries");
    let matches = try_join_all(
        galleries
            .iter()
            .map(|gallery| source.scan(&gallery.name, &wanted)),
    )
    .await?;
    let mut by_sha = HashMap::new();
    for meta in matches.into_iter().flatten() {
        merge_mapping(&mut by_sha, meta)?;
    }
    println!(
        "{} / {} unique cached SHA-256 digests matched Monbooru",
        by_sha.len(),
        wanted.len()
    );
    tokio::task::spawn_blocking(move || {
        for cache in caches {
            cache.import(&store, &by_sha)?;
        }
        Ok(())
    })
    .await?
}
