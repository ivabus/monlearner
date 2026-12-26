use anyhow::{Context, Result, bail, ensure};
use sha2::{Digest, Sha256};
use std::{
    env,
    fs::File,
    io::Read,
    path::{Path, PathBuf},
    thread,
};

const ROPE_V01: &[u8] = include_bytes!("../model/dino-rope-v0.1.safetensors");
const ROPE_V03: &[u8] = include_bytes!("../model/dino-rope-v0.3.safetensors");

struct EncoderSpec {
    filename: &'static str,
    bytes: u64,
    sha256: &'static str,
}

const DINO: EncoderSpec = EncoderSpec {
    filename: "dinov3.safetensors",
    bytes: 342_579_728,
    sha256: "1f9ed8a2378d65e24bb710ba522ac9fa7be4e036d7aefb4384ce022833926332",
};

const SIGLIP_LARGE: EncoderSpec = EncoderSpec {
    filename: "siglip2-large-384.safetensors",
    bytes: 1_265_164_744,
    sha256: "5aceb4e0c3cb7d93853cf2ebc58f6c8351ae5694901dd1e0c308b4409dedf42d",
};

const SIGLIP_BASE: EncoderSpec = EncoderSpec {
    filename: "siglip2-base-224.safetensors",
    bytes: 371_551_936,
    sha256: "9106b0d8d9d02ea90fc3571fffd1557cf444736f695ee40b1e57c856bc3d9494",
};

#[derive(Clone, Debug)]
pub struct EncoderAssets {
    pub dino: PathBuf,
    pub siglip: PathBuf,
    pub v03: bool,
}

impl EncoderAssets {
    pub fn expected_filenames(v03: bool) -> [&'static str; 2] {
        [
            DINO.filename,
            if v03 {
                SIGLIP_LARGE.filename
            } else {
                SIGLIP_BASE.filename
            },
        ]
    }

    pub fn rope(&self) -> &'static [u8] {
        if self.v03 { ROPE_V03 } else { ROPE_V01 }
    }

    pub fn verify_checksums(&self) -> Result<()> {
        let siglip_spec = if self.v03 {
            &SIGLIP_LARGE
        } else {
            &SIGLIP_BASE
        };
        // Loading is lazy. Recheck both sizes before either hash reads any data,
        // even if the files changed after the initial directory lookup.
        check_file(&self.dino, &DINO)?;
        check_file(&self.siglip, siglip_spec)?;
        thread::scope(|scope| {
            let dino = scope.spawn(|| verify_sha256(&self.dino, DINO.sha256));
            let siglip = verify_sha256(&self.siglip, siglip_spec.sha256);
            dino.join()
                .map_err(|_| anyhow::anyhow!("encoder checksum thread panicked"))??;
            siglip
        })
    }
}

fn check_file(path: &Path, spec: &EncoderSpec) -> Result<()> {
    let meta = path
        .metadata()
        .with_context(|| format!("missing encoder weights {}", path.display()))?;
    ensure!(
        meta.file_type().is_file(),
        "encoder weights path is not a regular file: {}",
        path.display()
    );
    ensure!(
        meta.len() == spec.bytes,
        "encoder weights {} have unexpected size {} (expected {} bytes)",
        path.display(),
        meta.len(),
        spec.bytes
    );
    Ok(())
}

fn verify_sha256(path: &Path, expected: &str) -> Result<()> {
    let mut file =
        File::open(path).with_context(|| format!("open encoder weights {}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0u8; 1024 * 1024];
    loop {
        let read = file
            .read(&mut buffer)
            .with_context(|| format!("read encoder weights {}", path.display()))?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
    }
    let actual = format!("{:x}", hasher.finalize());
    ensure!(
        actual == expected,
        "encoder weights {} SHA-256 mismatch (got {actual}, expected {expected})",
        path.display()
    );
    Ok(())
}

fn from_dir(dir: PathBuf, v03: bool) -> Result<EncoderAssets> {
    let siglip_spec = if v03 { &SIGLIP_LARGE } else { &SIGLIP_BASE };
    let dino = dir.join(DINO.filename);
    let siglip = dir.join(siglip_spec.filename);
    check_file(&dino, &DINO)?;
    check_file(&siglip, siglip_spec)?;
    Ok(EncoderAssets { dino, siglip, v03 })
}

pub fn resolve(explicit_dir: Option<&Path>, v03: bool) -> Result<EncoderAssets> {
    if let Some(dir) = explicit_dir {
        return from_dir(dir.to_path_buf(), v03);
    }
    if let Some(dir) = env::var_os("MONLEARNER_WEIGHTS_DIR") {
        return from_dir(PathBuf::from(dir), v03);
    }
    if let Some(dir) = env::var_os("MONLEARNER_V01_ASSET_DIR") {
        return from_dir(PathBuf::from(dir), v03);
    }

    let siglip_spec = if v03 { &SIGLIP_LARGE } else { &SIGLIP_BASE };
    let mut candidates = Vec::new();
    if let Ok(exe) = env::current_exe()
        && let Some(exe_dir) = exe.parent()
    {
        candidates.push(exe_dir.join("encoders"));
        if let Some(release_root) = exe_dir.parent().and_then(Path::parent) {
            candidates.push(release_root.join("encoders"));
            candidates.push(release_root.join(".monlearner"));
        }
    }
    candidates.push(PathBuf::from(".monlearner"));

    for dir in &candidates {
        if dir.join(DINO.filename).is_file() && dir.join(siglip_spec.filename).is_file() {
            return from_dir(dir.clone(), v03);
        }
    }
    let searched = candidates
        .iter()
        .map(|path| path.display().to_string())
        .collect::<Vec<_>>()
        .join(", ");
    bail!(
        "could not locate encoder weights ({}, {}) in [{searched}]; pass --weights-dir DIR or set MONLEARNER_WEIGHTS_DIR",
        DINO.filename,
        siglip_spec.filename
    )
}

#[cfg(test)]
mod tests {
    use super::{DINO, SIGLIP_LARGE, resolve, verify_sha256};
    use std::{
        fs::{self, File},
        time::{SystemTime, UNIX_EPOCH},
    };

    fn unique_dir(label: &str) -> std::path::PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "monlearner-assets-{label}-{}-{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn resolve_explicit_dir_checks_presence_and_size() {
        let dir = unique_dir("size");
        let missing = resolve(Some(&dir), true).unwrap_err();
        assert!(missing.to_string().contains("dinov3.safetensors"));

        File::create(dir.join(DINO.filename))
            .unwrap()
            .set_len(10)
            .unwrap();
        File::create(dir.join(SIGLIP_LARGE.filename))
            .unwrap()
            .set_len(10)
            .unwrap();
        let wrong_size = resolve(Some(&dir), true).unwrap_err();
        assert!(wrong_size.to_string().contains("unexpected size"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn verification_rechecks_both_sizes_before_hashing() {
        let dir = unique_dir("resized");
        for spec in [&DINO, &SIGLIP_LARGE] {
            File::create(dir.join(spec.filename))
                .unwrap()
                .set_len(spec.bytes)
                .unwrap();
        }
        let assets = resolve(Some(&dir), true).unwrap();
        File::create(&assets.siglip).unwrap();
        let error = assets.verify_checksums().unwrap_err().to_string();
        assert!(error.contains(SIGLIP_LARGE.filename) && error.contains("unexpected size"));
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn verify_sha256_rejects_tampered_weights() {
        let dir = unique_dir("sha");
        let file = dir.join("test.safetensors");
        fs::write(&file, b"tampered").unwrap();
        let err = verify_sha256(&file, DINO.sha256).unwrap_err();
        assert!(err.to_string().contains("SHA-256 mismatch"));
        let _ = fs::remove_dir_all(&dir);
    }
}
