use anyhow::{Context, Result, ensure};
use safetensors::{Dtype, SafeTensors};
use serde::Deserialize;
use sha2::{Digest, Sha256};
#[cfg(target_os = "macos")]
use std::os::unix::fs::OpenOptionsExt;
use std::{fs::OpenOptions, io::Read, path::Path};

const MAX_LEGACY_HEAD_BYTES: usize = 24 * 1024 * 1024;
const MAX_LARGE_HEAD_BYTES: usize = 512 * 1024 * 1024;
const MAX_RBF_SUPPORTS: usize = 65_536;
pub const MOE_EXPERTS: usize = 4;
const LEGACY_MOE_STACK_WIDTHS: [usize; 2] = [32, 32];

#[derive(Clone, Deserialize)]
pub struct Architecture {
    pub version: String,
    pub head_format: String,
    pub encoder_signature: String,
    pub image_size: usize,
    pub head_inputs: usize,
    pub head_outputs: usize,
    #[serde(default)]
    pub head_hidden: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum ScoreMode {
    Classification,
    Regression,
}

impl ScoreMode {
    pub fn range(self) -> std::ops::RangeInclusive<f64> {
        match self {
            Self::Classification => 0.0..=1.0,
            Self::Regression => -10.0..=10.0,
        }
    }
}

pub struct RegressorSpec {
    pub xy_dim: usize,
    pub members: usize,
    pub meta_widths: Option<Vec<usize>>,
}

impl RegressorSpec {
    pub fn member(&self, index: usize) -> String {
        if self.xy_dim == 0 {
            format!("m{index}")
        } else {
            format!("members.{index}")
        }
    }

    pub fn meta(&self) -> &'static str {
        if self.xy_dim == 0 {
            "meta"
        } else {
            "meta_head"
        }
    }

    pub fn residual(&self) -> &'static str {
        if self.xy_dim == 0 {
            "residual"
        } else {
            "import_residual"
        }
    }
}

pub struct ImportSpec {
    pub score_mode: ScoreMode,
    pub regressor: Option<RegressorSpec>,
    pub widths: Vec<usize>,
    pub rating: bool,
    pub image_rating_widths: Option<Vec<usize>>,
    pub moe: Option<MoeSpec>,
    pub kernel: Option<KernelSpec>,
    pub threshold: f64,
    pub band: Option<[f64; 2]>,
}

#[derive(Clone, Copy, Deserialize)]
pub struct KernelSpec {
    pub supports: usize,
    pub dino_dim: usize,
    pub xy_scale: f64,
    pub rating_scale: f64,
    pub gamma: f64,
    pub prior: f64,
    pub slope: f64,
    pub bias: f64,
}

pub enum MoeSpec {
    Stacked {
        temperature: f64,
        stack_widths: Vec<usize>,
    },
    Calibrated {
        slope: f64,
        bias: f64,
    },
}

impl Architecture {
    pub fn embedded(version: &str) -> Result<Self> {
        let spec = match version {
            "0.1" => include_str!("../model/architecture-v0.1.json"),
            "0.2" => include_str!("../model/architecture-v0.2.json"),
            "0.3" => include_str!("../model/architecture-v0.3.json"),
            "0.5" => include_str!("../model/architecture-v0.5.json"),
            "0.6" => include_str!("../model/architecture-v0.6.json"),
            "0.7" => include_str!("../model/architecture-v0.7.json"),
            _ => anyhow::bail!("use --architecture 0.1, 0.2, 0.3, 0.5, 0.6, or 0.7"),
        };
        serde_json::from_str(spec).context("read embedded architecture")
    }

    pub fn uses_fusion_v03(&self) -> bool {
        matches!(self.version.as_str(), "0.3" | "0.5" | "0.6" | "0.7")
    }

    pub fn read_head(&self, path: &Path) -> Result<(Self, Vec<u8>, Option<ImportSpec>)> {
        let max_bytes = if matches!(self.version.as_str(), "0.5" | "0.6" | "0.7") {
            MAX_LARGE_HEAD_BYTES
        } else {
            MAX_LEGACY_HEAD_BYTES
        };
        let mut data = Vec::new();
        let mut options = OpenOptions::new();
        options.read(true);
        #[cfg(target_os = "macos")]
        options.custom_flags(crate::O_NONBLOCK);
        let file = options
            .open(path)
            .with_context(|| format!("open head {}", path.display()))?;
        ensure!(file.metadata()?.is_file(), "expected a regular head file");
        file.take((max_bytes + 1) as u64).read_to_end(&mut data)?;
        ensure!(
            data.len() <= max_bytes,
            "head file exceeds {} MiB",
            max_bytes >> 20
        );
        let (architecture, import) = self
            .validate_head(&data)
            .with_context(|| format!("invalid head {}", path.display()))?;
        Ok((architecture, data, import))
    }

    pub(crate) fn validate_head(&self, data: &[u8]) -> Result<(Self, Option<ImportSpec>)> {
        let (_, header) =
            SafeTensors::read_metadata(data).context("read safetensors head header")?;
        let metadata = header
            .metadata()
            .as_ref()
            .context("head has no architecture metadata")?;
        let version = metadata
            .get("architecture_version")
            .or_else(|| metadata.get("architecture"))
            .context("head has no architecture version")?;
        ensure!(
            metadata.get("architecture").is_none_or(|v| v == version),
            "conflicting head architecture versions"
        );
        // Resolve compatible heads from the same bytes we validate and load.
        let architecture = match (self.version.as_str(), version.as_str()) {
            ("0.6", "0.7") | ("0.7", "0.6") => {
                let other = Self::embedded(version)?;
                ensure!(
                    other.encoder_signature == self.encoder_signature,
                    "incompatible encoder"
                );
                other
            }
            (expected, actual) if expected == actual => self.clone(),
            (expected, actual) => anyhow::bail!(
                "head architecture mismatch: engine expects {expected}, head declares {actual}"
            ),
        };
        let import = architecture.validate_tensors(data, metadata)?;
        Ok((architecture, import))
    }

    fn validate_tensors(
        &self,
        data: &[u8],
        metadata: &std::collections::HashMap<String, String>,
    ) -> Result<Option<ImportSpec>> {
        ensure!(
            metadata.get("head_format") == Some(&self.head_format),
            "head format mismatch: expected {}",
            self.head_format,
        );
        ensure!(
            metadata.get("encoder_signature") == Some(&self.encoder_signature),
            "head encoder signature mismatch for architecture {}",
            self.version,
        );
        let tensors = SafeTensors::deserialize(data).context("read safetensors head")?;
        let standalone = self.version == "0.7";
        let field = |legacy, current| metadata.get(if standalone { current } else { legacy });
        let import_rating = field("import_rating", "import_architecture").map(String::as_str);
        let mode = metadata.get("import_score_mode").map(String::as_str);
        let score_mode = if standalone {
            let flag = |name| metadata.get(name).map(String::as_str);
            ensure!(
                flag("architecture_version") == Some("0.7")
                    && flag("has_xy") == Some("false")
                    && flag("xy_dim") == Some("0")
                    && flag("has_rank") == Some("true")
                    && import_rating == Some("two-head-import-regressor-v1")
                    && mode == Some("regression"),
                "v0.7 requires a standalone Rank/Import regressor with xy_dim=0"
            );
            ScoreMode::Regression
        } else if self.version == "0.6" {
            ensure!(
                matches!(
                    import_rating,
                    Some("xy-style-import-regressor-v1" | "two-head-import-regressor-v1")
                ) && mode == Some("regression"),
                "v0.6 requires an xy-style or two-head import regressor with regression score mode"
            );
            ScoreMode::Regression
        } else {
            ensure!(
                matches!(mode, None | Some("classification"))
                    && !metadata.contains_key("import_regressor_members"),
                "unexpected regression metadata"
            );
            ScoreMode::Classification
        };
        let mut extra_tensors = 0;
        let kernel: Option<KernelSpec> = metadata
            .get("import_kernel")
            .map(|value| serde_json::from_str(value))
            .transpose()
            .context("read import RBF parameters")?;
        let moe_temperature: Option<f64> = metadata
            .get("import_moe_temperature")
            .map(|value| value.parse())
            .transpose()
            .context("read import MoE temperature")?;
        let stack_widths: Option<Vec<usize>> = metadata
            .get("import_stack_widths")
            .map(|value| serde_json::from_str(value))
            .transpose()
            .context("read import MoE stack widths")?;
        let platt: Option<[f64; 2]> = metadata
            .get("import_moe_platt")
            .map(|value| serde_json::from_str(value))
            .transpose()
            .context("read import MoE Platt calibration")?;
        let mut linears = if standalone {
            Vec::new()
        } else if self.head_hidden == 0 {
            vec![("head".to_owned(), self.head_inputs, self.head_outputs)]
        } else {
            ["x", "y"]
                .into_iter()
                .flat_map(|axis| {
                    [
                        (format!("{axis}.1"), self.head_inputs, self.head_hidden),
                        (format!("{axis}.4"), self.head_hidden, self.head_hidden),
                        (format!("{axis}.7"), self.head_hidden, 1),
                    ]
                })
                .collect()
        };
        let import = match (
            field("import_widths", "hidden_widths"),
            metadata.get("import_threshold"),
        ) {
            (None, None) => {
                ensure!(self.version != "0.5", "v0.5 requires an RBF import head");
                ensure!(!standalone, "v0.7 requires an import head");
                ensure!(
                    !metadata.contains_key("import_band")
                        && !metadata.contains_key("import_rating")
                        && !metadata.contains_key("image_rating_widths")
                        && kernel.is_none()
                        && moe_temperature.is_none()
                        && stack_widths.is_none()
                        && platt.is_none(),
                    "import metadata without head"
                );
                None
            }
            (Some(widths), Some(threshold)) => {
                let widths: Vec<usize> =
                    serde_json::from_str(widths).context("read import widths")?;
                let threshold =
                    serde_json::from_str::<f64>(threshold).context("invalid import threshold")?;
                ensure!(
                    widths.iter().all(|width| *width > 0),
                    "invalid import widths"
                );
                let range = score_mode.range();
                ensure!(range.contains(&threshold), "invalid import threshold");
                let band: Option<[f64; 2]> = metadata
                    .get("import_band")
                    .filter(|value| !standalone || *value != "null")
                    .map(|band| serde_json::from_str(band))
                    .transpose()
                    .context("read import band")?;
                if let Some([low, high]) = band {
                    ensure!(
                        (*range.start()..=threshold).contains(&low)
                            && (threshold..=*range.end()).contains(&high),
                        "invalid import band"
                    );
                }
                let rbf = import_rating == Some("kernel-ridge-import-v1");
                ensure!(
                    rbf == kernel.is_some() && rbf == (self.version == "0.5"),
                    "import architecture does not match runtime version"
                );
                let (rating, stacked, calibrated) = match import_rating {
                    None => (false, false, false),
                    Some("rating-ensemble-v1" | "kernel-ridge-import-v1") => (true, false, false),
                    Some("xy-style-import-regressor-v1" | "two-head-import-regressor-v1")
                        if score_mode == ScoreMode::Regression =>
                    {
                        (true, false, false)
                    }
                    Some("stacked-visual-moe-v1") => (true, true, false),
                    Some("calibrated-visual-moe-v1") => (true, false, true),
                    _ => anyhow::bail!("unknown import rating architecture"),
                };
                ensure!(
                    stacked == moe_temperature.is_some()
                        && moe_temperature.is_none_or(|value| value.is_finite() && value > 0.),
                    "invalid import MoE temperature"
                );
                ensure!(
                    stack_widths.as_ref().is_none_or(|widths| stacked
                        && !widths.is_empty()
                        && widths.iter().all(|width| *width > 0)),
                    "invalid import MoE stack widths"
                );
                ensure!(
                    calibrated == platt.is_some()
                        && platt.is_none_or(|[slope, bias]| slope.is_finite()
                            && slope > 0.
                            && bias.is_finite()),
                    "invalid import MoE Platt calibration"
                );
                let moe = if let Some(temperature) = moe_temperature {
                    Some(MoeSpec::Stacked {
                        temperature,
                        stack_widths: stack_widths
                            .unwrap_or_else(|| LEGACY_MOE_STACK_WIDTHS.to_vec()),
                    })
                } else {
                    platt.map(|[slope, bias]| MoeSpec::Calibrated { slope, bias })
                };
                let image_rating_widths: Option<Vec<usize>> = metadata
                    .get("image_rating_widths")
                    .map(|widths| serde_json::from_str(widths))
                    .transpose()
                    .context("read visual rating widths")?;
                let regressor = if score_mode == ScoreMode::Regression {
                    let members = field("import_regressor_members", "ensemble_size")
                        .context("missing import regressor member count")?
                        .parse::<usize>()
                        .context("read import regressor member count")?;
                    ensure!(
                        (1..=16).contains(&members),
                        "invalid regressor member count"
                    );
                    ensure!(!widths.is_empty(), "missing import regressor hidden layers");
                    let meta_widths = if import_rating == Some("two-head-import-regressor-v1") {
                        let raw = field("import_meta_widths", "meta_widths")
                            .context("missing two-head import_meta_widths")?;
                        let parsed: Vec<usize> =
                            serde_json::from_str(raw).context("read import_meta_widths")?;
                        ensure!(
                            (standalone || !parsed.is_empty()) && parsed.iter().all(|w| *w > 0),
                            "invalid two-head import_meta_widths"
                        );
                        Some(parsed)
                    } else {
                        ensure!(
                            !metadata.contains_key("import_meta_widths"),
                            "unexpected import_meta_widths"
                        );
                        None
                    };
                    Some(RegressorSpec {
                        xy_dim: self.head_outputs,
                        members,
                        meta_widths,
                    })
                } else {
                    None
                };
                ensure!(
                    standalone
                        || (moe.is_none() && !rbf && regressor.is_none())
                        || image_rating_widths.is_some(),
                    "import head requires visual rating"
                );
                if let Some(widths) = &image_rating_widths {
                    ensure!(
                        rating && widths.iter().all(|w| *w > 0),
                        "invalid visual rating head"
                    );
                    let mut inputs = self.head_inputs;
                    for (index, outputs) in widths.iter().copied().chain([4]).enumerate() {
                        linears.push((format!("image_rating.{}", index * 3), inputs, outputs));
                        inputs = outputs;
                    }
                }
                if let Some(k) = &kernel {
                    ensure!(
                        widths.is_empty()
                            && k.dino_dim == 768
                            && k.dino_dim < self.head_inputs
                            && (1..=MAX_RBF_SUPPORTS).contains(&k.supports)
                            && [
                                k.gamma,
                                k.prior,
                                k.slope,
                                k.bias,
                                k.xy_scale,
                                k.rating_scale
                            ]
                            .iter()
                            .all(|v| (*v as f32).is_finite())
                            && k.gamma > 0.
                            && k.slope > 0.
                            && k.xy_scale >= 0.
                            && k.rating_scale >= 0.,
                        "invalid RBF kernel parameters"
                    );
                    validate_tensor(
                        &tensors,
                        "import.support",
                        &[k.supports, self.head_inputs + 7],
                    )?;
                    validate_tensor(&tensors, "import.alpha", &[k.supports])?;
                    extra_tensors += 2;
                } else if let Some(spec) = &regressor {
                    for member in 0..spec.members {
                        let prefix = format!("import.{}", spec.member(member));
                        validate_tensor(&tensors, &format!("{prefix}.rating.weight"), &[5, 4])?;
                        extra_tensors += 1;
                        let mut inputs = self.head_inputs + spec.xy_dim + 5 + 4;
                        if let Some(meta_widths) = &spec.meta_widths {
                            for (index, outputs) in widths.iter().copied().enumerate() {
                                linears.push((
                                    format!("{prefix}.trunk.{}", index * 3 + 1),
                                    inputs,
                                    outputs,
                                ));
                                inputs = outputs;
                            }
                            let trunk_out = *widths.last().unwrap();
                            linears.push((format!("{prefix}.rank_head"), trunk_out, 1));
                            let mut meta_in = spec.xy_dim + 1 + 5;
                            for (index, outputs) in
                                meta_widths.iter().copied().chain([1]).enumerate()
                            {
                                linears.push((
                                    format!("{prefix}.{}.{}", spec.meta(), index * 3 + 1),
                                    meta_in,
                                    outputs,
                                ));
                                meta_in = outputs;
                            }
                            linears.push((format!("{prefix}.{}", spec.residual()), trunk_out, 1));
                        } else {
                            for (index, outputs) in widths.iter().copied().chain([1]).enumerate() {
                                linears.push((
                                    format!("{prefix}.head.{}", index * 3 + 1),
                                    inputs,
                                    outputs,
                                ));
                                inputs = outputs;
                            }
                        }
                    }
                } else {
                    let mut inputs = self.head_inputs + 2 + if rating { 5 } else { 0 };
                    let output_width = if moe.is_some() { MOE_EXPERTS } else { 1 };
                    for (index, outputs) in widths.iter().copied().chain([output_width]).enumerate()
                    {
                        linears.push((format!("import.{}", index * 3), inputs, outputs));
                        inputs = outputs;
                    }
                }
                if moe.is_some() {
                    validate_tensor(&tensors, "import.center", &[self.head_inputs])?;
                    validate_tensor(
                        &tensors,
                        "import.centroids",
                        &[MOE_EXPERTS, self.head_inputs],
                    )?;
                    extra_tensors += 2;
                }
                if let Some(MoeSpec::Stacked { stack_widths, .. }) = &moe {
                    let mut inputs = 1 + self.head_inputs + 5;
                    for (index, outputs) in stack_widths.iter().copied().chain([1]).enumerate() {
                        linears.push((format!("import.stack.{}", index * 3), inputs, outputs));
                        inputs = outputs;
                    }
                }
                Some(ImportSpec {
                    score_mode,
                    regressor,
                    widths,
                    rating,
                    image_rating_widths,
                    moe,
                    kernel,
                    threshold,
                    band,
                })
            }
            _ => anyhow::bail!("incomplete import metadata"),
        };
        ensure!(
            tensors.len() == 2 * linears.len() + extra_tensors,
            "unexpected head tensor count"
        );
        for (layer, inputs, outputs) in linears {
            let weight_shape = [outputs, inputs];
            let bias_shape = [outputs];
            for (field, shape) in [("weight", &weight_shape[..]), ("bias", &bias_shape[..])] {
                let key = format!("{layer}.{field}");
                validate_tensor(&tensors, &key, shape)?;
            }
        }
        Ok(import)
    }
}

fn validate_tensor(tensors: &SafeTensors<'_>, key: &str, shape: &[usize]) -> Result<()> {
    let tensor = tensors.tensor(key).with_context(|| format!("read {key}"))?;
    ensure!(
        tensor.dtype() == Dtype::F32 && tensor.shape() == shape,
        "{key} must be F32 with shape {shape:?}",
    );
    ensure!(
        tensor
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .all(|bytes| f32::from_le_bytes(*bytes).is_finite()),
        "{key} contains non-finite values",
    );
    Ok(())
}

pub fn python_checkpoint_sha256(data: &[u8]) -> Result<Option<String>> {
    let (_, header) = SafeTensors::read_metadata(data)?;
    Ok(header
        .metadata()
        .as_ref()
        .and_then(|metadata| metadata.get("python_checkpoint_sha256"))
        .cloned())
}

pub fn rating_revision(data: &[u8]) -> Result<String> {
    let tensors = SafeTensors::deserialize(data)?;
    let mut names: Vec<_> = tensors
        .names()
        .into_iter()
        .filter(|name| {
            name.starts_with("x.") || name.starts_with("y.") || name.starts_with("head.")
        })
        .collect();
    if names.is_empty() {
        // Standalone heads have no independent X/Y revision.
        names = tensors
            .names()
            .into_iter()
            .filter(|name| name.starts_with("import.") || name.starts_with("image_rating."))
            .collect();
        ensure!(!names.is_empty(), "head contains no scoring tensors");
    }
    names.sort_unstable();
    let mut hash = Sha256::new();
    for name in names {
        hash.update(name.as_bytes());
        hash.update([0]);
        hash.update(tensors.tensor(name)?.data());
    }
    Ok(format!("{:x}", hash.finalize()))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::{Architecture, ScoreMode, rating_revision};
    use safetensors::{Dtype, tensor::TensorView};
    use sha2::{Digest, Sha256};
    use std::collections::HashMap;

    pub(crate) fn head_fixture(arch: &Architecture, overrides: &[(&str, &str)]) -> Vec<u8> {
        let mut metadata: HashMap<String, String> = HashMap::from([
            ("architecture".into(), arch.version.clone()),
            ("head_format".into(), arch.head_format.clone()),
            ("encoder_signature".into(), arch.encoder_signature.clone()),
            (
                "import_rating".into(),
                "xy-style-import-regressor-v1".into(),
            ),
            ("import_score_mode".into(), "regression".into()),
            ("import_regressor_members".into(), "1".into()),
            ("import_widths".into(), "[3]".into()),
            ("import_threshold".into(), "-2.5".into()),
            ("import_band".into(), "[-10, 10]".into()),
            ("image_rating_widths".into(), "[]".into()),
        ]);
        for &(key, value) in overrides {
            metadata.insert(key.to_owned(), value.to_owned());
        }
        let zeros = vec![0; 4 * arch.head_inputs * arch.head_hidden.max(4)];
        let view = |shape: Vec<usize>| {
            let bytes = 4 * shape.iter().product::<usize>();
            TensorView::new(Dtype::F32, shape, &zeros[..bytes]).unwrap()
        };
        let mut tensors = HashMap::new();
        let mut linear = |name: &str, inputs, outputs| {
            tensors.insert(format!("{name}.weight"), view(vec![outputs, inputs]));
            tensors.insert(format!("{name}.bias"), view(vec![outputs]));
        };
        for axis in ["x", "y"] {
            linear(&format!("{axis}.1"), arch.head_inputs, arch.head_hidden);
            linear(&format!("{axis}.4"), arch.head_hidden, arch.head_hidden);
            linear(&format!("{axis}.7"), arch.head_hidden, 1);
        }
        if arch.version != "0.6" {
            metadata.retain(|key, _| !key.starts_with("import_") && key != "image_rating_widths");
            return safetensors::serialize(tensors, Some(metadata)).unwrap();
        }
        linear("image_rating.0", arch.head_inputs, 4);
        linear("import.members.0.head.1", 1803, 3);
        linear("import.members.0.head.4", 3, 1);
        tensors.insert("import.members.0.rating.weight".into(), view(vec![5, 4]));
        safetensors::serialize(tensors, Some(metadata)).unwrap()
    }

    pub(crate) fn standalone_fixture(
        overrides: &[(&str, &str)],
        trunk_inputs: usize,
        meta_inputs: usize,
    ) -> anyhow::Result<Vec<u8>> {
        use candle_core::{Device, Tensor};
        let arch = Architecture::embedded("0.7")?;
        let metadata: HashMap<String, String> = [
            ("architecture_version", "0.7"),
            ("head_format", &arch.head_format),
            ("encoder_signature", &arch.encoder_signature),
            ("has_xy", "false"),
            ("has_rank", "true"),
            ("xy_dim", "0"),
            ("import_architecture", "two-head-import-regressor-v1"),
            ("import_score_mode", "regression"),
            ("hidden_widths", "[1]"),
            ("meta_widths", "[1]"),
            ("ensemble_size", "2"),
            ("import_threshold", "0.0"),
            ("import_band", "null"),
            ("import_calibration", r#"{"a":1,"b":0}"#),
            ("revision", "test"),
        ]
        .into_iter()
        .chain(overrides.iter().copied())
        .map(|(key, value)| (key.to_owned(), value.to_owned()))
        .collect();
        let cpu = &Device::Cpu;
        let mut tensors = HashMap::new();
        for index in 0..2 {
            let prefix = format!("import.m{index}");
            let mut rating = vec![0f32; 20];
            rating[0] = 0.5;
            rating[16] = -0.25;
            tensors.insert(
                format!("{prefix}.rating.weight"),
                Tensor::from_vec(rating, (5, 4), cpu)?,
            );
            let mut trunk = vec![0f32; trunk_inputs];
            trunk[0] = 0.02;
            trunk[1792] = -0.01;
            trunk[1797] = 0.015;
            let mut meta = vec![0f32; meta_inputs];
            meta[..2].copy_from_slice(&[0.4, -0.2]);
            let i = index as f32;
            for (name, weight, bias) in [
                ("trunk.1", trunk, 0.),
                ("rank_head", vec![0.3 + i * 0.2], -0.2 + i * 0.3),
                ("meta.1", meta, 0.),
                ("meta.4", vec![0.5], 0.),
                ("residual", vec![-0.3 + i * 0.2], 0.),
            ] {
                tensors.insert(
                    format!("{prefix}.{name}.weight"),
                    Tensor::from_slice(&weight, (1, weight.len()), cpu)?,
                );
                tensors.insert(format!("{prefix}.{name}.bias"), Tensor::new(&[bias], cpu)?);
            }
        }
        Ok(safetensors::serialize(tensors, Some(metadata))?)
    }

    #[test]
    fn standalone_requires_rank_without_xy_and_checks_both_input_shapes() -> anyhow::Result<()> {
        let arch = Architecture::embedded("0.7")?;
        assert!(arch.uses_fusion_v03());
        assert_eq!(
            arch.encoder_signature,
            Architecture::embedded("0.6")?.encoder_signature
        );
        assert_eq!((arch.head_inputs, arch.head_outputs), (1792, 0));
        let data = standalone_fixture(&[], 1801, 6)?;
        let spec = arch.validate_head(&data)?.1.unwrap();
        assert_eq!(spec.regressor.unwrap().xy_dim, 0);
        assert_eq!(spec.band, None);
        assert_eq!(rating_revision(&data)?.len(), 64);
        for (trunk, meta, layer) in [(1803, 6, "trunk.1"), (1801, 8, "meta.1")] {
            let bad = standalone_fixture(&[], trunk, meta)?;
            let err = arch.validate_head(&bad).err().unwrap();
            assert!(err.to_string().contains(layer), "{err}");
        }
        for field in [
            ("xy_dim", "2"),
            ("has_xy", "true"),
            ("has_rank", "false"),
            ("import_architecture", "xy-style-import-regressor-v1"),
            ("ensemble_size", "0"),
        ] {
            assert!(
                arch.validate_head(&standalone_fixture(&[field], 1801, 6)?)
                    .is_err()
            );
        }
        Ok(())
    }

    #[test]
    fn rejects_xy_only_v05_head() -> anyhow::Result<()> {
        for version in ["0.3", "0.5"] {
            let mut arch = Architecture::embedded(version)?;
            arch.head_hidden = 4;
            let data = head_fixture(&arch, &[]);
            if version == "0.5" {
                let error = arch.validate_head(&data).err().unwrap();
                assert!(error.to_string().contains("requires an RBF import head"));
            } else {
                assert!(arch.validate_head(&data)?.1.is_none());
            }
        }
        Ok(())
    }

    #[test]
    fn accepts_regressor_threshold_equal_to_lower_band_endpoint() -> anyhow::Result<()> {
        let mut arch = Architecture::embedded("0.6")?;
        arch.head_hidden = 4;
        let data = head_fixture(
            &arch,
            &[
                ("import_threshold", "-1.9999995231628418"),
                ("import_band", "[-1.9999995231628418, 0.5]"),
            ],
        );
        let spec = arch.validate_head(&data)?.1.unwrap();
        assert_eq!(spec.threshold, -1.9999995231628418);
        assert_eq!(spec.band, Some([spec.threshold, 0.5]));
        Ok(())
    }

    #[test]
    fn validates_regressor_head_and_signed_bounds() -> anyhow::Result<()> {
        let mut arch = Architecture::embedded("0.6")?;
        assert!(arch.uses_fusion_v03());
        assert_eq!(arch.head_inputs, 1792);
        assert_eq!(arch.head_hidden, 512);
        arch.head_hidden = 4; // Keep the synthetic X/Y layers small.
        let data = head_fixture(&arch, &[]);
        let spec = arch.validate_head(&data)?.1.unwrap();
        let head = crate::vision::ImportHead::load(
            &data,
            &spec,
            arch.head_inputs,
            &candle_core::Device::Cpu,
        )?;
        assert!(head.uses_image_rating());
        assert_eq!(head.score_mode, ScoreMode::Regression);
        assert_eq!(spec.score_mode, ScoreMode::Regression);
        assert_eq!(spec.regressor.unwrap().members, 1);
        assert_eq!(spec.threshold, -2.5);
        assert_eq!(spec.band, Some([-10., 10.]));
        for (key, value) in [
            ("import_threshold", "-10.01"),
            ("import_threshold", "10.01"),
            ("import_threshold", "NaN"),
            ("import_band", "[-11,0]"),
            ("import_band", "[-1,1]"),
            ("import_band", "[-5,11]"),
            ("import_score_mode", "classification"),
            ("import_regressor_members", "0"),
            ("import_regressor_members", "17"),
            ("import_regressor_members", "2"),
            ("import_widths", "[]"),
            ("import_widths", "[2]"),
            ("import_rating", "rating-ensemble-v1"),
        ] {
            let invalid = head_fixture(&arch, &[(key, value)]);
            let error = arch.validate_head(&invalid).err().expect("invalid fixture");
            if key == "import_threshold" {
                assert_eq!(error.to_string(), "invalid import threshold", "{value}");
            }
        }
        Ok(())
    }

    #[test]
    fn score_modes_preserve_classifier_bounds_and_json_names() {
        for (mode, name, low, high) in [
            (ScoreMode::Classification, "classification", 0., 1.),
            (ScoreMode::Regression, "regression", -10., 10.),
        ] {
            assert_eq!(serde_json::to_value(mode).unwrap(), name);
            let range = mode.range();
            assert!(range.contains(&low) && range.contains(&high));
            assert!(!range.contains(&(low - 0.01)) && !range.contains(&(high + 0.01)));
            assert!(!range.contains(&f64::NAN));
        }
    }

    fn minimal_safetensors(entries: &[(&str, &[u8])]) -> Vec<u8> {
        let mut header = serde_json::Map::new();
        let mut body = Vec::new();
        for (name, bytes) in entries {
            let start = body.len();
            body.extend_from_slice(bytes);
            let end = body.len();
            header.insert(
                (*name).to_string(),
                serde_json::json!({
                    "dtype": "F32",
                    "shape": [bytes.len() / 4],
                    "data_offsets": [start, end],
                }),
            );
        }
        let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
        let mut out = (header_bytes.len() as u64).to_le_bytes().to_vec();
        out.extend_from_slice(&header_bytes);
        out.extend_from_slice(&body);
        out
    }

    #[test]
    fn rating_revision_ignores_image_rating_and_import_tensors() {
        let x_bytes = 1.0f32.to_le_bytes();
        let y_bytes = 2.0f32.to_le_bytes();
        let r1 = minimal_safetensors(&[
            ("x.0.weight", &x_bytes),
            ("y.0.weight", &y_bytes),
            ("image_rating.0.weight", &3.0f32.to_le_bytes()),
            ("import.alpha", &4.0f32.to_le_bytes()),
        ]);
        let r2 = minimal_safetensors(&[
            ("x.0.weight", &x_bytes),
            ("y.0.weight", &y_bytes),
            ("image_rating.0.weight", &99.0f32.to_le_bytes()),
            ("import.alpha", &100.0f32.to_le_bytes()),
        ]);
        let rev1 = rating_revision(&r1).unwrap();
        let rev2 = rating_revision(&r2).unwrap();
        assert_eq!(rev1, rev2);

        let mut expected = Sha256::new();
        expected.update(b"x.0.weight\0");
        expected.update(x_bytes);
        expected.update(b"y.0.weight\0");
        expected.update(y_bytes);
        assert_eq!(rev1, format!("{:x}", expected.finalize()));
    }
}
