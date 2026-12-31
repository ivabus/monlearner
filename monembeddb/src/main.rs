mod http;
mod migrate;
mod store;

use anyhow::{Context, Result, bail, ensure};
use std::{env, net::SocketAddr, path::PathBuf};
use store::Store;

const HELP: &str = "monembeddb [serve]
monembeddb import-legacy MONBOORU_CONFIG CACHE.bin [CACHE.bin ...]
monembeddb import-offline MAPPINGS.jsonl CACHE.bin [CACHE.bin ...]

MONEMBEDDB_DIR (default: ./data)
MONEMBEDDB_MAP_MIB (default: 16384)
MONEMBEDDB_BIND (default: 127.0.0.1:18458)
MONEMBEDDB_RUNTIME_URL (default: http://127.0.0.1:18457)
MONEMBEDDB_RUNTIME_TOKEN_FILE (required for inference)
MONEMBEDDB_DISABLE_SIMILAR (set 1/true to disable /v1/search/similar and in-memory index)";

#[tokio::main]
async fn main() -> Result<()> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    if args
        .first()
        .is_some_and(|arg| arg == "--help" || arg == "-h")
    {
        println!("{HELP}");
        return Ok(());
    }

    let dir = env::var_os("MONEMBEDDB_DIR").map_or_else(|| PathBuf::from("data"), PathBuf::from);
    let mib: usize = env::var("MONEMBEDDB_MAP_MIB")
        .unwrap_or_else(|_| "16384".into())
        .parse()
        .context("invalid MONEMBEDDB_MAP_MIB")?;
    let size = mib
        .checked_mul(1024 * 1024)
        .filter(|size| *size > 0)
        .context("invalid map size")?;
    match args.as_slice() {
        [cmd, manifest, caches @ ..] if cmd == "import-offline" && !caches.is_empty() => {
            migrate::import_offline(
                Store::open(&dir, size)?,
                &PathBuf::from(manifest),
                caches.iter().map(PathBuf::from).collect(),
            )
        }
        [cmd, config, caches @ ..] if cmd == "import-legacy" && !caches.is_empty() => {
            migrate::import(
                Store::open(&dir, size)?,
                &PathBuf::from(config),
                caches.iter().map(PathBuf::from).collect(),
            )
            .await
        }
        [] | [_] if args.first().is_none_or(|cmd| cmd == "serve") => {
            let bind: SocketAddr = env::var("MONEMBEDDB_BIND")
                .unwrap_or_else(|_| "127.0.0.1:18458".into())
                .parse()
                .context("invalid MONEMBEDDB_BIND")?;
            ensure!(
                bind.ip().is_loopback(),
                "bind to loopback or use a reverse proxy"
            );
            let disable_similar = env::var("MONEMBEDDB_DISABLE_SIMILAR")
                .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
                .unwrap_or(false);
            let app = http::app_with_options(
                Store::open(&dir, size)?,
                http::Runtime::from_env()?,
                !disable_similar,
            );
            let listener = tokio::net::TcpListener::bind(bind).await?;
            eprintln!("monembeddb listening on {}", listener.local_addr()?);
            axum::serve(listener, app)
                .with_graceful_shutdown(async {
                    let _ = tokio::signal::ctrl_c().await;
                })
                .await?;
            Ok(())
        }
        _ => bail!("{HELP}"),
    }
}
