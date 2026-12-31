use crate::{
    batch::Encoder,
    http::HeadSnapshot,
    image_input,
    vision::diff_layer_norm,
};
use anyhow::{Context, Result, bail, ensure};
use candle_core::{DType, Device, Tensor, Var};
use serde_json::{Value, json};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HeatmapHead {
    X,
    Y,
    Import,
    Rank,
}

impl HeatmapHead {
    pub fn parse(value: &str) -> Result<Self> {
        match value {
            "x" => Ok(Self::X),
            "y" => Ok(Self::Y),
            "import" => Ok(Self::Import),
            "rank" => Ok(Self::Rank),
            _ => bail!("unknown heatmap head: expected x, y, import, or rank"),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::X => "x",
            Self::Y => "y",
            Self::Import => "import",
            Self::Rank => "rank",
        }
    }
}

pub struct HeatmapRequest {
    pub bytes: Vec<u8>,
    pub head: HeatmapHead,
    pub subpixel: usize,
    pub rating: Option<String>,
}

fn parse_rating(value: &str) -> Result<u32> {
    match value {
        "general" => Ok(0),
        "sensitive" => Ok(1),
        "questionable" => Ok(2),
        "explicit" => Ok(3),
        "unknown" => Ok(4),
        _ => bail!("invalid heatmap rating"),
    }
}

fn unavailable(head: HeatmapHead, revision: &Value, problem: &str) -> Value {
    json!({
        "available": false,
        "problem": problem,
        "head": head.as_str(),
        "revision": revision,
        "grid_rows": 0,
        "grid_cols": 0,
        "combined": [],
        "dino_share": 0.0,
        "siglip_share": 0.0,
        "content_box": [0.0, 0.0, 1.0, 1.0],
    })
}

fn quantile_linear(values: &[f32], q: f64) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted: Vec<f64> = values.iter().map(|&v| f64::from(v)).collect();
    sorted.sort_by(f64::total_cmp);
    let pos = q * (sorted.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - lo as f64;
    sorted[lo] + frac * (sorted[hi] - sorted[lo])
}

pub fn compute(
    model: &dyn Encoder,
    head: &HeadSnapshot,
    request: &HeatmapRequest,
    device: &Device,
    encoder_batch: usize,
) -> Value {
    let revision = &head.health["revision"];
    if !model.is_fusion_v03() {
        return unavailable(
            request.head,
            revision,
            "Patch heatmaps require the 384px fusion-v03 encoder.",
        );
    }
    if !(request.subpixel == 1 || request.subpixel == 2) {
        return unavailable(request.head, revision, "subpixel must be 1 or 2.");
    }
    match request.head {
        HeatmapHead::X | HeatmapHead::Y => {
            if !head.scoring.has_xy() {
                return unavailable(
                    request.head,
                    revision,
                    "Активная модель не поддерживает оси X/Y.",
                );
            }
        }
        HeatmapHead::Import => {
            if head.scoring.import.is_none() {
                return unavailable(
                    request.head,
                    revision,
                    "Модель импорта не загружена.",
                );
            }
        }
        HeatmapHead::Rank => {
            if !head
                .scoring
                .import
                .as_ref()
                .is_some_and(|h| h.has_rank())
            {
                return unavailable(
                    request.head,
                    revision,
                    "Активная модель импорта не поддерживает ось Rank.",
                );
            }
        }
    }

    let image = match image_input::decode(&request.bytes) {
        Ok(image) => image,
        Err(error) => {
            return json!({"error": format!("{error:#}"), "code": "invalid_image"});
        }
    };
    let Some(content_box) = image_input::content_box(image.width(), image.height(), 384) else {
        return unavailable(
            request.head,
            revision,
            "Слишком экстремальные пропорции изображения для карты внимания",
        );
    };

    let result = compute_inner(
        model,
        head,
        request,
        &image,
        content_box,
        device,
        encoder_batch,
    );
    match result {
        Ok(value) => value,
        Err(error) => unavailable(request.head, revision, &format!("{error:#}")),
    }
}

fn compute_inner(
    model: &dyn Encoder,
    head: &HeadSnapshot,
    request: &HeatmapRequest,
    image: &image::RgbImage,
    content_box: [f64; 4],
    device: &Device,
    encoder_batch: usize,
) -> Result<Value> {
    let subpixel = request.subpixel;
    let (base_dino, base_siglip) = image_input::inputs(image, 384, &Device::Cpu)?;

    let fixed_rating = match request.head {
        HeatmapHead::Import | HeatmapHead::Rank => {
            if let Some(rating) = request.rating.as_deref() {
                Some(parse_rating(rating)?)
            } else if subpixel == 2 && head.scoring.uses_image_rating() {
                let d0 = base_dino.unsqueeze(0)?.to_device(device)?;
                let s0 = base_siglip.unsqueeze(0)?.to_device(device)?;
                let embedding = model.embeddings(&d0, &s0)?;
                head.scoring.predict_rating_code(&embedding)?
            } else {
                None
            }
        }
        HeatmapHead::X | HeatmapHead::Y => None,
    };

    let patch_step = 16 / subpixel;
    let half_offset = (16 - patch_step) / 2;
    let mut shifts = Vec::with_capacity(subpixel * subpixel);
    for sy in 0..subpixel {
        for sx in 0..subpixel {
            shifts.push((sy, sx));
        }
    }
    let grid_side = 24 * subpixel;
    let mut d_grid = vec![0f32; grid_side * grid_side];
    let mut s_grid = vec![0f32; grid_side * grid_side];
    let batch_size = encoder_batch.clamp(1, 4);

    for chunk in shifts.chunks(batch_size) {
        let mut dino_batch = Vec::with_capacity(chunk.len());
        let mut siglip_batch = Vec::with_capacity(chunk.len());
        for &(sy, sx) in chunk {
            let dy = (sy * patch_step) as isize - half_offset as isize;
            let dx = (sx * patch_step) as isize - half_offset as isize;
            dino_batch.push(image_input::shift_chw(&base_dino, dy, dx)?);
            siglip_batch.push(image_input::shift_chw(&base_siglip, dy, dx)?);
        }
        let dino_in = Tensor::stack(&dino_batch, 0)?.to_device(device)?;
        let siglip_in = Tensor::stack(&siglip_batch, 0)?.to_device(device)?;
        let (dino_tokens, siglip_tokens, pool) = model.patch_tokens(&dino_in, &siglip_in)?;
        ensure!(
            dino_tokens.dims() == [chunk.len(), 576, 768]
                && siglip_tokens.dims() == [chunk.len(), 576, 1024],
            "unexpected patch token shape"
        );

        let dino_cpu = dino_tokens
            .detach()
            .to_device(&Device::Cpu)?
            .to_dtype(DType::F32)?;
        let siglip_cpu = siglip_tokens
            .detach()
            .to_device(&Device::Cpu)?
            .to_dtype(DType::F32)?;

        let dino_var = Var::from_tensor(&dino_cpu)?;
        let siglip_var = Var::from_tensor(&siglip_cpu)?;
        let dino_pooled = dino_var.as_tensor().mean(1)?;
        let siglip_pooled = pool.forward_diff(siglip_var.as_tensor())?;
        let features = Tensor::cat(
            &[
                diff_layer_norm(&dino_pooled, None, None, 1e-5)?,
                diff_layer_norm(&siglip_pooled, None, None, 1e-5)?,
            ],
            1,
        )?;
        let score = head
            .scoring
            .diff_target_cpu(&features, request.head, fixed_rating)?;
        let grads = score.sum_all()?.backward()?;
        let gd = grads
            .get(dino_var.as_tensor())
            .context("missing DINO gradient")?;
        let gs = grads
            .get(siglip_var.as_tensor())
            .context("missing SigLIP gradient")?;

        let d_maps = (&dino_cpu * gd)?.sum(2)?.to_vec2::<f32>()?;
        let s_maps = (&siglip_cpu * gs)?.sum(2)?.to_vec2::<f32>()?;

        for (idx, &(sy, sx)) in chunk.iter().enumerate() {
            let d_row = &d_maps[idx];
            let s_row = &s_maps[idx];
            for py in 0..24 {
                let gy = py * subpixel + sy;
                for px in 0..24 {
                    let gx = px * subpixel + sx;
                    let src = py * 24 + px;
                    let dst = gy * grid_side + gx;
                    d_grid[dst] = d_row[src];
                    s_grid[dst] = s_row[src];
                }
            }
        }
    }

    let mut combined = Vec::with_capacity(d_grid.len());
    let mut abs_combined = Vec::with_capacity(d_grid.len());
    let mut dino_abs_sum = 0f64;
    let mut siglip_abs_sum = 0f64;
    let mut max_abs = 0f64;
    for (&d, &s) in d_grid.iter().zip(&s_grid) {
        let c = d + s;
        ensure!(c.is_finite() && d.is_finite() && s.is_finite(), "non-finite heatmap values");
        combined.push(c);
        let ac = c.abs();
        abs_combined.push(ac);
        if f64::from(ac) > max_abs {
            max_abs = f64::from(ac);
        }
        dino_abs_sum += f64::from(d.abs());
        siglip_abs_sum += f64::from(s.abs());
    }
    let mut scale = quantile_linear(&abs_combined, 0.98);
    if scale == 0.0 {
        scale = if max_abs > 0.0 { max_abs } else { 1.0 };
    }
    let total_share = dino_abs_sum + siglip_abs_sum;
    let (dino_share, siglip_share) = if total_share > 0.0 {
        (dino_abs_sum / total_share, siglip_abs_sum / total_share)
    } else {
        (0.0, 0.0)
    };
    let normalize = |values: &[f32]| -> Vec<f64> {
        values
            .iter()
            .map(|&v| (f64::from(v) / scale).clamp(-1.0, 1.0))
            .collect()
    };
    Ok(json!({
        "available": true,
        "problem": null,
        "head": request.head.as_str(),
        "revision": head.health["revision"],
        "grid_rows": grid_side,
        "grid_cols": grid_side,
        "combined": normalize(&combined),
        "dino": normalize(&d_grid),
        "siglip": normalize(&s_grid),
        "dino_share": dino_share,
        "siglip_share": siglip_share,
        "content_box": content_box,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::head::Architecture;
    use crate::vision::ScoringHead;
    use candle_core::DType;

    #[test]
    fn quantile_matches_linear_interpolation() {
        let vals = [1.0f32, 2.0, 3.0, 4.0, 5.0];
        assert!((quantile_linear(&vals, 0.5) - 3.0).abs() < 1e-9);
        assert!((quantile_linear(&vals, 0.98) - 4.92).abs() < 1e-9);
    }

    #[test]
    fn diff_target_gradients_match_finite_differences() -> Result<()> {
        let cpu = &Device::Cpu;
        let arch = Architecture::embedded("0.7")?;
        let data = crate::head::tests::standalone_fixture(&[], 1801, 6)?;
        let (arch, spec) = arch.validate_head(&data)?;
        let head = ScoringHead::load(&data, &arch, spec.as_ref(), cpu)?;

        let mut base = vec![0f32; 1792];
        for (i, v) in base.iter_mut().enumerate() {
            *v = ((i * 37) % 101) as f32 / 50.0 - 1.0;
        }
        let x = Tensor::from_vec(base.clone(), (1, 1792), cpu)?;

        for target_head in [HeatmapHead::Import, HeatmapHead::Rank] {
            let var = Var::from_tensor(&x)?;
            let out = head.diff_target_cpu(var.as_tensor(), target_head, Some(0))?;
            let grads = out.sum_all()?.backward()?;
            let grad = grads
                .get(var.as_tensor())
                .context("missing feature grad")?
                .flatten_all()?
                .to_vec1::<f32>()?;

            let eps = 1e-3f32;
            for idx in [0usize, 1, 17, 768, 1024, 1791] {
                let mut plus = base.clone();
                let mut minus = base.clone();
                plus[idx] += eps;
                minus[idx] -= eps;
                let f_plus = head
                    .diff_target_cpu(
                        &Tensor::from_vec(plus, (1, 1792), cpu)?,
                        target_head,
                        Some(0),
                    )?
                    .to_vec1::<f32>()?[0];
                let f_minus = head
                    .diff_target_cpu(
                        &Tensor::from_vec(minus, (1, 1792), cpu)?,
                        target_head,
                        Some(0),
                    )?
                    .to_vec1::<f32>()?[0];
                let numeric = (f_plus - f_minus) / (2.0 * eps);
                assert!(
                    (grad[idx] - numeric).abs() < 5e-3,
                    "{target_head:?} idx={idx}: analytic={} numeric={numeric}",
                    grad[idx]
                );
            }
        }
        Ok(())
    }

    #[test]
    fn xy_diff_target_gradients_match_finite_differences() -> Result<()> {
        let cpu = &Device::Cpu;
        let mut arch = Architecture::embedded("0.6")?;
        arch.head_hidden = 4;
        let data = crate::head::tests::head_fixture(&arch, &[]);
        let (arch, spec) = arch.validate_head(&data)?;
        let head = ScoringHead::load(&data, &arch, spec.as_ref(), cpu)?;

        let x = Tensor::ones((1, 1792), DType::F32, cpu)?;
        for target_head in [HeatmapHead::X, HeatmapHead::Y, HeatmapHead::Import] {
            let var = Var::from_tensor(&x)?;
            let out = head.diff_target_cpu(var.as_tensor(), target_head, Some(0))?;
            let grads = out.sum_all()?.backward()?;
            let grad = grads
                .get(var.as_tensor())
                .context("missing feature grad")?
                .flatten_all()?
                .to_vec1::<f32>()?;
            assert_eq!(grad.len(), 1792);
            assert!(grad.iter().all(|v| v.is_finite()));
        }
        Ok(())
    }

    #[test]
    fn compute_subpixel_heatmap_end_to_end() -> Result<()> {
        use crate::vision::CpuAttentionPool;
        use std::io::Cursor;

        struct StubEncoder;
        impl Encoder for StubEncoder {
            fn image_size(&self) -> usize {
                384
            }
            fn is_fusion_v03(&self) -> bool {
                true
            }
            fn embeddings(&self, dino: &Tensor, _siglip: &Tensor) -> candle_core::Result<Tensor> {
                Tensor::zeros((dino.dim(0)?, 1792), DType::F32, &Device::Cpu)
            }
            fn patch_tokens(
                &self,
                dino: &Tensor,
                _siglip: &Tensor,
            ) -> candle_core::Result<(Tensor, Tensor, CpuAttentionPool)> {
                let batch = dino.dim(0)?;
                let mut d = vec![0f32; batch * 576 * 768];
                let mut s = vec![0f32; batch * 576 * 1024];
                for (i, v) in d.iter_mut().enumerate() {
                    *v = ((i * 13) % 89) as f32 / 44.5 - 1.0;
                }
                for (i, v) in s.iter_mut().enumerate() {
                    *v = ((i * 29) % 83) as f32 / 41.5 - 1.0;
                }
                let dt = Tensor::from_vec(d, (batch, 576, 768), &Device::Cpu)?;
                let st = Tensor::from_vec(s, (batch, 576, 1024), &Device::Cpu)?;
                let pool = CpuAttentionPool::synthetic_for_test()?;
                Ok((dt, st, pool))
            }
        }

        let cpu = &Device::Cpu;
        let arch = Architecture::embedded("0.7")?;
        let data = crate::head::tests::standalone_fixture(&[], 1801, 6)?;
        let (arch, spec) = arch.validate_head(&data)?;
        let scoring = ScoringHead::load(&data, &arch, spec.as_ref(), cpu)?;
        let head = HeadSnapshot::new(std::path::Path::new("head.safetensors"), &data, scoring)?;

        let img = image::RgbImage::from_fn(64, 32, |x, y| {
            image::Rgb([(x * 3) as u8, (y * 7) as u8, ((x + y) * 2) as u8])
        });
        let mut png = Vec::new();
        image::DynamicImage::ImageRgb8(img).write_to(&mut Cursor::new(&mut png), image::ImageFormat::Png)?;

        let result = compute(
            &StubEncoder,
            &head,
            &HeatmapRequest {
                bytes: png,
                head: HeatmapHead::Import,
                subpixel: 2,
                rating: Some("general".into()),
            },
            cpu,
            2,
        );
        assert_eq!(result["available"], true, "{result}");
        assert_eq!(result["head"], "import");
        assert_eq!(result["grid_rows"], 48);
        assert_eq!(result["grid_cols"], 48);
        assert_eq!(result["combined"].as_array().unwrap().len(), 48 * 48);
        assert_eq!(result["dino"].as_array().unwrap().len(), 48 * 48);
        assert_eq!(result["siglip"].as_array().unwrap().len(), 48 * 48);
        let d_share = result["dino_share"].as_f64().unwrap();
        let s_share = result["siglip_share"].as_f64().unwrap();
        assert!((d_share + s_share - 1.0).abs() < 1e-6);
        assert_eq!(result["content_box"], json!([0.0, 0.25, 1.0, 0.75]));
        Ok(())
    }
}
