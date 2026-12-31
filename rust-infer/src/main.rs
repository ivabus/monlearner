mod assets;
mod batch;
mod embedding_store;
mod head;
mod heatmap;
mod http;
mod image_input;
mod vision;

use anyhow::{Context, Result, bail, ensure};
use candle_core::Device;
use serde::{Deserialize, Serialize};
#[cfg(unix)]
use std::os::unix::fs::OpenOptionsExt;
use std::{
    ffi::OsString,
    fmt,
    fs::{self, OpenOptions},
    io::{self, BufRead, Read, Write},
    path::{Path, PathBuf},
    process::ExitCode,
    sync::{Mutex, mpsc},
    thread,
};
use vision::EncoderDtype;

#[cfg(target_os = "macos")]
const O_NONBLOCK: i32 = 0x0004;

#[derive(Debug)]
pub struct ImageTooLarge;

impl fmt::Display for ImageTooLarge {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        out.write_str("image file exceeds 64 MiB")
    }
}

impl std::error::Error for ImageTooLarge {}

const HELP: &str = "MonLearner inference engine
Usage: monlearner-infer [--architecture 0.1|0.2|0.3|0.5|0.6|0.7] [--device cpu|metal] [--dtype fp32|fp16] [--weights-dir DIR] --head HEAD.safetensors [--] IMAGE [IMAGE ...]
       monlearner-infer [--architecture 0.1|0.2|0.3|0.5|0.6|0.7] [--device cpu|metal] [--dtype fp32|fp16] [--weights-dir DIR] --head HEAD.safetensors --stream
       monlearner-infer [--architecture 0.1|0.2|0.3|0.5|0.6|0.7] [--device cpu|metal] [--dtype fp32|fp16] --model-info
       monlearner-infer --licenses

Encoder weights (dinov3.safetensors + siglip2-*.safetensors) are loaded via mmap from
--weights-dir, MONLEARNER_WEIGHTS_DIR, or auto-discovered in encoders/ or .monlearner/.
Encoder projections default to fp32. Use --device metal --dtype fp16 for mixed precision.
Metal requires a build with the metal feature.
Set MONEMBEDDB_URL to share v0.3 embeddings with monembeddb.
Pass --embedding-batch 1..4 before --http to set the encoder batch size.
Pass --allowed-dir DIR (repeatable) before --http to restrict readable image roots.
Heads exported with import weights also return import_score, import_score_mode and import_threshold.
Regression heads also return import_std in score units.
Use - for one image on stdin. Output is one JSON object per image.
With --stream, send one JSON string containing a file path per line on stdin.
Each line yields an unrounded prediction or an object with an error on stdout.
With --parallel-stream 1..4, send objects with id, file and sha256 instead.
Responses carry the same id and can arrive out of order.
With --http HOST:PORT JOBS TOKEN_FILE, run a loopback HTTP scorer.
x is «Нравится стиль», y is «Нравится картинка». Both range from -10 to 10 and are null for v0.7.";

#[derive(Serialize)]
struct Prediction<'a> {
    file: &'a str,
    x: Option<f64>,
    y: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    import_score: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    import_std: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    rank: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    rank_std: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    import_score_mode: Option<head::ScoreMode>,
    #[serde(skip_serializing_if = "Option::is_none")]
    import_threshold: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    import_band: Option<[f64; 2]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    sha256: Option<String>,
}

fn load_image(path: &OsString) -> Result<Vec<u8>> {
    let mut image = Vec::new();
    let limit = (image_input::MAX_FILE_BYTES + 1) as u64;
    if path == "-" {
        io::stdin().lock().take(limit).read_to_end(&mut image)?;
    } else {
        let mut options = OpenOptions::new();
        options.read(true);
        #[cfg(target_os = "macos")]
        options.custom_flags(O_NONBLOCK);
        let file = options.open(path)?;
        let meta = file.metadata()?;
        ensure!(meta.file_type().is_file(), "expected a regular image file");
        if meta.len() > image_input::MAX_FILE_BYTES as u64 {
            return Err(ImageTooLarge.into());
        }
        file.take(limit).read_to_end(&mut image)?;
    }
    if image.len() > image_input::MAX_FILE_BYTES {
        return Err(ImageTooLarge.into());
    }
    Ok(image)
}

fn embedding(
    model: &vision::Model,
    store: Option<&embedding_store::Store>,
    expected: Option<[u8; 32]>,
    need_digest: bool,
    path: &OsString,
    device: &Device,
) -> Result<(candle_core::Tensor, Option<[u8; 32]>)> {
    let data = load_image(path)?;
    let digest = need_digest.then(|| embedding_store::ImageDigest::new(&data));
    let sha = digest.as_ref().map(|value| value.sha256);
    ensure!(
        expected.is_none_or(|expected| sha == Some(expected)),
        "original contents differ from the gallery digest"
    );
    if let (Some(store), Some(digest)) = (store, &digest)
        && let Ok(Some(cached)) = store
            .lookup(&[digest.md5])
            .map(|mut items| items.pop().flatten())
        && cached.sha256.is_none_or(|sha| sha == digest.sha256)
    {
        if cached.sha256.is_none()
            && let Err(error) = store.write_metadata(std::slice::from_ref(digest))
        {
            eprintln!("write monembeddb metadata: {error:#}");
        }
        return Ok((cached.embedding.to_device(device)?, sha));
    }
    let image = image_input::decode(&data)?;
    let (dino, siglip) = image_input::inputs(&image, model.image_size(), device)?;
    let embedding = model.embedding(&dino, &siglip)?;
    if let (Some(store), Some(digest)) = (store, digest)
        && let Err(error) = embedding_store::WriteItem::new(digest, &embedding)
            .and_then(|item| store.write(&[item]))
    {
        eprintln!("write monembeddb: {error:#}");
    }
    Ok((embedding, sha))
}

#[allow(clippy::too_many_arguments)]
fn predict<'a>(
    model: &vision::Model,
    head: &vision::ScoringHead,
    store: Option<&embedding_store::Store>,
    expected: Option<[u8; 32]>,
    rating: Option<&str>,
    path: &OsString,
    file: &'a str,
    device: &Device,
) -> Result<Prediction<'a>> {
    let import = head.import.as_ref();
    let (embedding, digest) = embedding(
        model,
        store,
        expected,
        store.is_some() || import.is_some() || expected.is_some(),
        path,
        device,
    )?;
    let scores = head
        .scores(&embedding, &[rating])?
        .pop()
        .context("missing prediction")?;
    ensure!(scores.is_valid(import), "invalid prediction");
    let import_score = scores.import;
    Ok(Prediction {
        file,
        x: scores.x,
        y: scores.y,
        import_score: import_score.map(|s| s.score),
        import_std: import_score.and_then(|s| s.std),
        rank: import_score.and_then(|s| s.rank),
        rank_std: import_score.and_then(|s| s.rank_std),
        import_score_mode: import.map(|head| head.score_mode),
        import_threshold: import.map(|head| head.threshold),
        import_band: import.and_then(|head| head.band),
        sha256: import.and_then(|_| {
            digest.map(|digest| digest.iter().map(|byte| format!("{byte:02x}")).collect())
        }),
    })
}

#[derive(Deserialize)]
struct Request {
    id: u64,
    file: String,
    sha256: String,
    rating: Option<String>,
}

fn parse_digest(value: &str) -> Result<[u8; 32]> {
    ensure!(
        value.len() == 64 && value.bytes().all(|byte| byte.is_ascii_hexdigit()),
        "invalid SHA-256"
    );
    let mut digest = [0; 32];
    for (index, byte) in digest.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&value[index * 2..index * 2 + 2], 16)?;
    }
    Ok(digest)
}

fn parallel_stream(
    jobs: usize,
    model: &vision::Model,
    head: &vision::ScoringHead,
    store: Option<&embedding_store::Store>,
    device: &Device,
) -> Result<()> {
    let (sender, receiver) = mpsc::sync_channel::<Request>(jobs);
    let queue = Mutex::new(receiver);
    let output = Mutex::new(io::stdout());
    let write = |result: &serde_json::Value| -> Result<()> {
        let mut output = output
            .lock()
            .map_err(|_| anyhow::anyhow!("stdout lock failed"))?;
        writeln!(output, "{result}")?;
        output.flush()?;
        Ok(())
    };
    thread::scope(|scope| {
        let mut workers = Vec::new();
        for _ in 0..jobs {
            workers.push(scope.spawn(|| -> Result<()> {
                loop {
                    let request = queue
                        .lock()
                        .map_err(|_| anyhow::anyhow!("request queue lock failed"))?
                        .recv();
                    let Ok(request) = request else { return Ok(()) };
                    let response = (|| {
                        ensure!(request.file != "-", "stdin is reserved for stream requests");
                        predict(
                            model,
                            head,
                            store,
                            Some(parse_digest(&request.sha256)?),
                            request.rating.as_deref(),
                            &OsString::from(&request.file),
                            &request.file,
                            device,
                        )
                    })();
                    let mut response = match response {
                        Ok(prediction) => serde_json::to_value(prediction)?,
                        Err(error) => {
                            serde_json::json!({"file": request.file, "error": format!("{error:#}")})
                        }
                    };
                    response["id"] = request.id.into();
                    write(&response)?;
                }
            }));
        }
        let input = (|| -> Result<()> {
            for line in io::stdin().lock().lines() {
                match serde_json::from_str(&line?) {
                    Ok(request) => sender.send(request).context("dispatch prediction")?,
                    Err(_) => write(&serde_json::json!({"error":"expected id, file and sha256"}))?,
                }
            }
            Ok(())
        })();
        drop(sender);
        for worker in workers {
            worker
                .join()
                .map_err(|_| anyhow::anyhow!("prediction worker panicked"))??;
        }
        input
    })
}

#[derive(Debug, Default)]
struct EncoderOptions {
    metal: bool,
    dtype: EncoderDtype,
    weights_dir: Option<PathBuf>,
    model_info: bool,
}

impl EncoderOptions {
    fn parse(mut args: &[OsString]) -> Result<(Self, &[OsString])> {
        let mut options = Self::default();
        loop {
            match args {
                [flag, device, rest @ ..] if flag == "--device" => {
                    ensure!(
                        device == "cpu" || device == "metal",
                        "use --device cpu or metal"
                    );
                    options.metal = device == "metal";
                    args = rest;
                }
                [flag, rest @ ..] if flag == "--dtype" => {
                    options.dtype = match rest.first().and_then(|value| value.to_str()) {
                        Some("fp32") => EncoderDtype::Fp32,
                        Some("fp16") => EncoderDtype::Fp16,
                        _ => bail!("use --dtype fp32 or fp16"),
                    };
                    args = &rest[1..];
                }
                [flag, dir, rest @ ..] if flag == "--weights-dir" => {
                    options.weights_dir = Some(PathBuf::from(dir));
                    args = rest;
                }
                [flag, rest @ ..] if flag == "--model-info" => {
                    options.model_info = true;
                    args = rest;
                }
                _ => break,
            }
        }
        ensure!(
            options.dtype != EncoderDtype::Fp16 || options.metal,
            "--dtype fp16 requires --device metal. CPU inference supports only fp32"
        );
        ensure!(
            !options.metal || cfg!(feature = "metal"),
            "Metal requires a build with the metal feature"
        );
        ensure!(
            !options.model_info || args.is_empty(),
            "unexpected arguments with --model-info"
        );
        Ok((options, args))
    }
}

fn run() -> Result<bool> {
    let args: Vec<OsString> = std::env::args_os().skip(1).collect();
    let (version, args) = match args.as_slice() {
        [flag, version, args @ ..] if flag == "--architecture" => {
            (version.to_str().context("invalid architecture")?, args)
        }
        args => (
            if cfg!(feature = "v07") {
                "0.7"
            } else if cfg!(feature = "v06") {
                "0.6"
            } else if cfg!(feature = "v05") {
                "0.5"
            } else if cfg!(feature = "v02") {
                "0.2"
            } else if cfg!(feature = "legacy") {
                "0.1"
            } else {
                "0.3"
            },
            args,
        ),
    };
    let architecture = head::Architecture::embedded(version)?;
    let (options, args) = EncoderOptions::parse(args)?;
    match args {
        [] if !options.model_info => {
            eprintln!("{HELP}");
            return Ok(false);
        }
        [arg] if arg == "--help" || arg == "-h" => {
            println!("{HELP}");
            return Ok(true);
        }
        [arg] if arg == "--version" || arg == "-V" => {
            println!("monlearner-infer {}", env!("CARGO_PKG_VERSION"));
            return Ok(true);
        }
        [arg] if arg == "--licenses" => {
            println!(
                "{}\n\nSigLIP 2 — Apache License 2.0\n{}",
                include_str!("../licenses/DINOv3.md"),
                include_str!("../licenses/Apache-2.0.txt")
            );
            return Ok(true);
        }
        [] => {
            println!(
                "{}",
                serde_json::json!({
                    "architecture": architecture.version,
                    "input_size": [architecture.image_size, architecture.image_size],
                    "dino": "DINOv3 ViT-B/16 LVD-1689M, mean of last patch tokens",
                    "siglip": if architecture.uses_fusion_v03() {
                        "SigLIP 2 Large WebLI, attention pooling"
                    } else {
                        "SigLIP 2 Base WebLI, attention pooling"
                    },
                    "head_format": architecture.head_format,
                    "head_shape": [architecture.head_outputs, architecture.head_inputs],
                    "head_hidden": architecture.head_hidden,
                    "encoder_signature": architecture.encoder_signature,
                    "embedded_encoders": false,
                    "encoder_files": assets::EncoderAssets::expected_filenames(architecture.uses_fusion_v03()),
                    "head_source": "--head",
                    "metal_enabled": cfg!(feature = "metal"),
                    "dtype": options.dtype,
                    "has_xy": architecture.head_outputs != 0,
                    "axes": if architecture.head_outputs == 0 {
                        serde_json::json!({"rank": "Ранг", "import": "Импорт"})
                    } else {
                        serde_json::json!({"x": "Нравится стиль", "y": "Нравится картинка"})
                    },
                })
            );
            return Ok(true);
        }
        _ => {}
    }

    let [option, head_path, paths @ ..] = args else {
        bail!("provide --head HEAD.safetensors and at least one image, see --help");
    };
    ensure!(
        option == "--head",
        "provide --head HEAD.safetensors, see --help"
    );
    let mut weights_dir = options.weights_dir;
    let mut encoder_batch = 2usize;
    let mut allowed_dirs: Vec<PathBuf> = Vec::new();
    let mut paths = paths;
    loop {
        match paths {
            [arg, size, rest @ ..] if arg == "--embedding-batch" => {
                let size: usize = size
                    .to_str()
                    .context("invalid embedding batch size")?
                    .parse()
                    .context("invalid embedding batch size")?;
                ensure!(
                    (1..=4).contains(&size),
                    "embedding batch size must be between 1 and 4"
                );
                encoder_batch = size;
                paths = rest;
            }
            [arg, dir, rest @ ..] if arg == "--weights-dir" => {
                weights_dir = Some(PathBuf::from(dir));
                paths = rest;
            }
            [arg, dir, rest @ ..] if arg == "--allowed-dir" => {
                let canonical = fs::canonicalize(Path::new(dir)).with_context(|| {
                    format!("resolve --allowed-dir {}", Path::new(dir).display())
                })?;
                ensure!(
                    canonical.is_dir(),
                    "--allowed-dir must be an existing directory"
                );
                allowed_dirs.push(canonical);
                paths = rest;
            }
            _ => break,
        }
    }
    let delimited = paths.first().is_some_and(|arg| arg == "--");
    let paths = if delimited { &paths[1..] } else { paths };
    let stream = !delimited && paths.len() == 1 && paths[0] == "--stream";
    let parallel = match paths {
        [arg, jobs] if !delimited && arg == "--parallel-stream" => {
            let jobs: usize = jobs
                .to_str()
                .context("invalid job count")?
                .parse()
                .context("invalid job count")?;
            ensure!(
                (1..=4).contains(&jobs),
                "parallel job count must be between 1 and 4"
            );
            Some(jobs)
        }
        _ => None,
    };
    let http = match paths {
        [arg, address, jobs, token] if !delimited && arg == "--http" => {
            let address = address
                .to_str()
                .context("invalid HTTP address")?
                .parse()
                .context("invalid HTTP address")?;
            let jobs: usize = jobs
                .to_str()
                .context("invalid job count")?
                .parse()
                .context("invalid job count")?;
            ensure!(
                (1..=4).contains(&jobs),
                "HTTP job count must be between 1 and 4"
            );
            Some((address, jobs, Path::new(token)))
        }
        _ => None,
    };
    ensure!(!paths.is_empty(), "provide at least one image");
    ensure!(
        paths.iter().filter(|arg| *arg == "-").count() <= 1,
        "stdin can contain only one image"
    );
    if !delimited && !stream && parallel.is_none() && http.is_none() {
        ensure!(
            paths
                .iter()
                .all(|arg| arg == "-" || !arg.to_string_lossy().starts_with('-')),
            "unknown option, see --help"
        );
    }

    let (architecture, head, import_spec) = architecture.read_head(Path::new(head_path))?;
    let encoder_assets = assets::resolve(weights_dir.as_deref(), architecture.uses_fusion_v03())?;
    let device = if options.metal {
        #[cfg(feature = "metal")]
        ensure!(
            !objc2_metal::MTLCopyAllDevices().is_empty(),
            "Metal GPU is unavailable to this process"
        );
        Device::new_metal(0).context("initialize Metal device")?
    } else {
        Device::Cpu
    };
    let model =
        vision::Model::new(&architecture, encoder_assets, &device).with_dtype(options.dtype);
    let scoring = vision::ScoringHead::load(&head, &architecture, import_spec.as_ref(), &device)
        .with_context(|| format!("load v{} model head", architecture.version))?;
    let store = if architecture.uses_fusion_v03() {
        embedding_store::Store::from_env()?
    } else {
        None
    };
    if let Some((address, jobs, token)) = http {
        let mut snapshot = http::HeadSnapshot::new(Path::new(head_path), &head, scoring)?;
        snapshot.health["dtype"] = serde_json::json!(model.dtype());
        drop(head);
        http::serve(
            address,
            jobs,
            token,
            &model,
            &architecture,
            snapshot,
            store.as_ref(),
            &device,
            encoder_batch,
            &allowed_dirs,
        )?;
        return Ok(true);
    }
    drop(head);
    if let Some(jobs) = parallel {
        ensure!(
            scoring.import.is_some(),
            "parallel stream requires an imported scoring head"
        );
        parallel_stream(jobs, &model, &scoring, store.as_ref(), &device)?;
        return Ok(true);
    }
    let mut output = io::stdout().lock();
    if stream {
        for line in io::stdin().lock().lines() {
            let response = match serde_json::from_str::<String>(&line?) {
                Ok(file) if file != "-" => match predict(
                    &model,
                    &scoring,
                    store.as_ref(),
                    None,
                    None,
                    &OsString::from(&file),
                    &file,
                    &device,
                ) {
                    Ok(prediction) => serde_json::to_value(prediction)?,
                    Err(error) => serde_json::json!({"file": file, "error": format!("{error:#}")}),
                },
                _ => {
                    serde_json::json!({"error": "expected a JSON string containing an image path"})
                }
            };
            writeln!(output, "{response}")?;
            output.flush()?;
        }
        return Ok(true);
    }
    let mut success = true;
    for path in paths {
        let file = path.to_string_lossy();
        match predict(
            &model,
            &scoring,
            store.as_ref(),
            None,
            None,
            path,
            &file,
            &device,
        ) {
            Ok(mut prediction) => {
                let round = |value: f64| (value * 100.0).round_ties_even() / 100.0;
                prediction.x = prediction.x.map(round);
                prediction.y = prediction.y.map(round);
                serde_json::to_writer(&mut output, &prediction)?;
                writeln!(output)?;
            }
            Err(error) => {
                success = false;
                eprintln!("{file}: {error:#}");
            }
        }
    }
    Ok(success)
}

fn main() -> ExitCode {
    match run() {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(error) => {
            eprintln!("monlearner-infer: {error:#}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{EncoderDtype, EncoderOptions, ImageTooLarge, image_input, load_image};
    use std::{
        ffi::OsString,
        fs::{self, File},
        process::Command,
        time::{SystemTime, UNIX_EPOCH},
    };

    pub(super) fn unique_temp_dir(label: &str) -> std::path::PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "monlearner-infer-{label}-{}-{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn encoder_precision_options() {
        let parse = |values: &[&str]| {
            let args = values.iter().map(OsString::from).collect::<Vec<_>>();
            EncoderOptions::parse(&args).map(|(options, _)| options)
        };
        let default = parse(&["--model-info"]).unwrap();
        assert_eq!(default.dtype, EncoderDtype::Fp32);
        assert_eq!(serde_json::json!(default.dtype), "fp32");
        assert!(parse(&["--dtype", "fp32", "--device", "cpu"]).is_ok());
        for args in [&["--dtype"][..], &["--dtype", "bf16"]] {
            assert!(parse(args).unwrap_err().to_string().contains("--dtype"));
        }
        for args in [
            &["--dtype", "fp16"][..],
            &["--device", "cpu", "--dtype", "fp16"],
        ] {
            assert!(
                parse(args)
                    .unwrap_err()
                    .to_string()
                    .contains("--device metal")
            );
        }
        let mixed = parse(&["--model-info", "--dtype", "fp16", "--device", "metal"]);
        if cfg!(feature = "metal") {
            let options = mixed.unwrap();
            assert!(options.model_info && options.metal);
            assert_eq!(serde_json::json!(options.dtype), "fp16");
        } else {
            assert!(mixed.unwrap_err().to_string().contains("metal feature"));
        }
    }

    #[test]
    fn load_image_rejects_fifo_without_blocking() {
        let dir = unique_temp_dir("fifo");
        let fifo = dir.join("pipe");
        let status = Command::new("mkfifo").arg(&fifo).status().unwrap();
        assert!(status.success());
        let err = load_image(&OsString::from(&fifo)).unwrap_err();
        assert!(err.to_string().contains("regular image file"));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn load_image_rejects_oversized_file_before_hashing() {
        let dir = unique_temp_dir("oversized");
        let path = dir.join("huge.bin");
        let file = File::create(&path).unwrap();
        file.set_len((image_input::MAX_FILE_BYTES + 1) as u64)
            .unwrap();
        let err = load_image(&OsString::from(&path)).unwrap_err();
        assert!(err.downcast_ref::<ImageTooLarge>().is_some());
        let _ = fs::remove_dir_all(&dir);
    }
}
