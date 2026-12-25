use candle_core::{Context, DType, Device, Result, Tensor};
use candle_nn::{LayerNorm, Linear, Module, VarBuilder, layer_norm, linear, linear_no_bias, ops};
use std::sync::{Arc, Mutex};

use crate::head::{Architecture, MOE_EXPERTS, ScoreMode};

const PATCH: usize = 16;
const DINO_DIM: usize = 768;
const DINO_HEADS: usize = 12;
const DINO_HEAD_DIM: usize = DINO_DIM / DINO_HEADS;
const DINO_PREFIX: usize = 5;

#[derive(Clone, Copy)]
struct VitShape {
    side: usize,
    dim: usize,
    heads: usize,
    depth: usize,
}

impl VitShape {
    fn grid(self) -> usize {
        self.side / PATCH
    }

    fn patches(self) -> usize {
        self.grid().pow(2)
    }

    fn head_dim(self) -> usize {
        self.dim / self.heads
    }

    fn split_heads(self, tensor: &Tensor, tokens: usize) -> Result<Tensor> {
        tensor
            .reshape((tensor.dim(0)?, tokens, self.heads, self.head_dim()))?
            .transpose(1, 2)?
            .contiguous()
    }

    fn attend(self, q: &Tensor, k: &Tensor, v: &Tensor) -> Result<Tensor> {
        let batch = q.dim(0)?;
        let tokens = q.dim(2)?;
        let logits = q
            .affine(1.0 / (self.head_dim() as f64).sqrt(), 0.0)?
            .matmul(&k.transpose(2, 3)?)?;
        ops::softmax_last_dim(&logits)?
            .matmul(v)?
            .transpose(1, 2)?
            .reshape((batch, tokens, self.dim))
    }
}

struct Mlp {
    up: Linear,
    down: Linear,
}

impl Mlp {
    fn load(vb: VarBuilder<'_>, dim: usize) -> Result<Self> {
        Ok(Self {
            up: linear(dim, 4 * dim, vb.pp("fc1"))?,
            down: linear(4 * dim, dim, vb.pp("fc2"))?,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.down.forward(&self.up.forward(x)?.gelu_erf()?)
    }
}

struct Rotary {
    sin: Tensor,
    cos: Tensor,
}

impl Rotary {
    fn apply(&self, states: &Tensor) -> Result<Tensor> {
        let prefix = states.narrow(2, 0, DINO_PREFIX)?;
        let patches = states.narrow(2, DINO_PREFIX, self.sin.dim(0)?)?;
        let half = DINO_HEAD_DIM / 2;
        let left = patches.narrow(3, 0, half)?;
        let right = patches.narrow(3, half, half)?.neg()?;
        let rotated = Tensor::cat(&[right, left], 3)?;
        let patches = (patches.broadcast_mul(&self.cos)? + rotated.broadcast_mul(&self.sin)?)?;
        Tensor::cat(&[prefix, patches], 2)
    }
}

struct Block {
    shape: VitShape,
    attention_norm: LayerNorm,
    qkv: Linear,
    projection: Linear,
    mlp_norm: LayerNorm,
    mlp: Mlp,
    scale: Option<(Tensor, Tensor)>,
}

impl Block {
    fn load(vb: VarBuilder<'_>, shape: VitShape, eps: f64, dino: bool) -> Result<Self> {
        let dim = shape.dim;
        let qkv_path = vb.pp("attn.qkv");
        let (qkv, scale) = if dino {
            (
                linear_no_bias(dim, 3 * dim, qkv_path)?,
                Some((vb.get(dim, "gamma_1")?, vb.get(dim, "gamma_2")?)),
            )
        } else {
            (linear(dim, 3 * dim, qkv_path)?, None)
        };
        Ok(Self {
            shape,
            attention_norm: layer_norm(dim, eps, vb.pp("norm1"))?,
            qkv,
            projection: linear(dim, dim, vb.pp("attn.proj"))?,
            mlp_norm: layer_norm(dim, eps, vb.pp("norm2"))?,
            mlp: Mlp::load(vb.pp("mlp"), dim)?,
            scale,
        })
    }

    fn forward(&self, input: &Tensor, rope: Option<&Rotary>) -> Result<Tensor> {
        let tokens = input.dim(1)?;
        let dim = self.shape.dim;
        let qkv = self.qkv.forward(&self.attention_norm.forward(input)?)?;
        let mut q = self.shape.split_heads(&qkv.narrow(2, 0, dim)?, tokens)?;
        let mut k = self.shape.split_heads(&qkv.narrow(2, dim, dim)?, tokens)?;
        let v = self
            .shape
            .split_heads(&qkv.narrow(2, 2 * dim, dim)?, tokens)?;
        if let Some(rope) = rope {
            q = rope.apply(&q)?;
            k = rope.apply(&k)?;
        }
        let mut attention = self.projection.forward(&self.shape.attend(&q, &k, &v)?)?;
        if let Some((gamma, _)) = &self.scale {
            attention = attention.broadcast_mul(gamma)?;
        }
        let residual = (input + attention)?;
        let mut mlp = self.mlp.forward(&self.mlp_norm.forward(&residual)?)?;
        if let Some((_, gamma)) = &self.scale {
            mlp = mlp.broadcast_mul(gamma)?;
        }
        residual + mlp
    }
}

struct Vit {
    shape: VitShape,
    patch: Linear,
    blocks: Vec<Block>,
    norm: LayerNorm,
}

impl Vit {
    fn load(vb: VarBuilder<'_>, shape: VitShape, eps: f64, dino: bool) -> Result<Self> {
        let dim = shape.dim;
        let patch = vb.pp("patch_embed.proj");
        let weights = patch
            .get((dim, 3, PATCH, PATCH), "weight")?
            .reshape((dim, 3 * PATCH * PATCH))?;
        let patch = Linear::new(weights, Some(patch.get(dim, "bias")?));
        let blocks = (0..shape.depth)
            .map(|index| Block::load(vb.pp(format!("blocks.{index}")), shape, eps, dino))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            shape,
            patch,
            blocks,
            norm: layer_norm(dim, eps, vb.pp("norm"))?,
        })
    }

    fn patches(&self, input: &Tensor) -> Result<Tensor> {
        // Match flattening of the stride-16 patch projection in timm.
        let grid = self.shape.grid();
        let batch = input.dim(0)?;
        let pixels = input
            .reshape((batch, 3, grid, PATCH, grid, PATCH))?
            .permute((0, 2, 4, 1, 3, 5))?
            .reshape((batch, self.shape.patches(), 3 * PATCH * PATCH))?;
        self.patch.forward(&pixels)
    }

    fn features(&self, mut state: Tensor, rope: Option<&Rotary>) -> Result<Tensor> {
        for block in &self.blocks {
            state = block.forward(&state, rope)?;
        }
        self.norm.forward(&state)
    }
}

struct Dino {
    vit: Vit,
    prefix: Tensor,
    rope: Rotary,
}

impl Dino {
    fn load(vb: VarBuilder<'_>, rope: VarBuilder<'_>, side: usize) -> Result<Self> {
        let shape = VitShape {
            side,
            dim: DINO_DIM,
            heads: DINO_HEADS,
            depth: 12,
        };
        let rope = rope.get((shape.patches(), 2 * DINO_HEAD_DIM), "dino.rope")?;
        let cls = vb.get((1, 1, DINO_DIM), "cls_token")?;
        let registers = vb.get((1, DINO_PREFIX - 1, DINO_DIM), "reg_token")?;
        Ok(Self {
            vit: Vit::load(vb, shape, 1e-5, true)?,
            prefix: Tensor::cat(&[cls, registers], 1)?,
            rope: Rotary {
                sin: rope.narrow(1, 0, DINO_HEAD_DIM)?.contiguous()?,
                cos: rope.narrow(1, DINO_HEAD_DIM, DINO_HEAD_DIM)?.contiguous()?,
            },
        })
    }

    fn encode(&self, input: &Tensor) -> Result<Tensor> {
        let prefix = self
            .prefix
            .broadcast_as((input.dim(0)?, DINO_PREFIX, DINO_DIM))?;
        let tokens = Tensor::cat(&[&prefix, &self.vit.patches(input)?], 1)?;
        let output = self.vit.features(tokens, Some(&self.rope))?;
        output
            .narrow(1, DINO_PREFIX, self.vit.shape.patches())?
            .mean(1)
    }
}

struct AttentionPool {
    shape: VitShape,
    query: Tensor,
    kv: Linear,
    projection: Linear,
    norm: LayerNorm,
    mlp: Mlp,
}

impl AttentionPool {
    fn load(vb: VarBuilder<'_>, shape: VitShape) -> Result<Self> {
        let dim = shape.dim;
        let latent = vb.get((1, 1, dim), "latent")?;
        let query = shape.split_heads(&linear(dim, dim, vb.pp("q"))?.forward(&latent)?, 1)?;
        Ok(Self {
            shape,
            query,
            kv: linear(dim, 2 * dim, vb.pp("kv"))?,
            projection: linear(dim, dim, vb.pp("proj"))?,
            norm: layer_norm(dim, 1e-6, vb.pp("norm"))?,
            mlp: Mlp::load(vb.pp("mlp"), dim)?,
        })
    }

    fn forward(&self, features: &Tensor) -> Result<Tensor> {
        let dim = self.shape.dim;
        let patches = self.shape.patches();
        let kv = self.kv.forward(features)?;
        let k = self.shape.split_heads(&kv.narrow(2, 0, dim)?, patches)?;
        let v = self.shape.split_heads(&kv.narrow(2, dim, dim)?, patches)?;
        let query = self.query.broadcast_as((
            features.dim(0)?,
            self.shape.heads,
            1,
            self.shape.head_dim(),
        ))?;
        let pooled = self
            .projection
            .forward(&self.shape.attend(&query, &k, &v)?)?;
        (self.mlp.forward(&self.norm.forward(&pooled)?)? + pooled)?.squeeze(1)
    }
}

struct Siglip {
    vit: Vit,
    positions: Tensor,
    pool: AttentionPool,
}

impl Siglip {
    fn load(vb: VarBuilder<'_>, shape: VitShape) -> Result<Self> {
        Ok(Self {
            vit: Vit::load(vb.clone(), shape, 1e-6, false)?,
            positions: vb.get((1, shape.patches(), shape.dim), "pos_embed")?,
            pool: AttentionPool::load(vb.pp("attn_pool"), shape)?,
        })
    }

    fn encode(&self, input: &Tensor) -> Result<Tensor> {
        let tokens = self.vit.patches(input)?.broadcast_add(&self.positions)?;
        self.pool.forward(&self.vit.features(tokens, None)?)
    }
}

struct BareNorm {
    weight: Tensor,
    bias: Tensor,
}

impl BareNorm {
    fn new(dim: usize, device: &Device) -> Result<Self> {
        Ok(Self {
            weight: Tensor::ones(dim, DType::F32, device)?,
            bias: Tensor::zeros(dim, DType::F32, device)?,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        ops::layer_norm(xs, &self.weight, &self.bias, 1e-5)
    }
}

struct AxisHead {
    first: Linear,
    second: Linear,
    output: Linear,
}

impl AxisHead {
    fn load(vb: VarBuilder<'_>, inputs: usize, hidden: usize) -> Result<Self> {
        Ok(Self {
            first: linear(inputs, hidden, vb.pp("1"))?,
            second: linear(hidden, hidden, vb.pp("4"))?,
            output: linear(hidden, 1, vb.pp("7"))?,
        })
    }

    fn forward(&self, features: &Tensor) -> Result<Tensor> {
        let hidden = self.first.forward(features)?.gelu_erf()?;
        let hidden = self.second.forward(&hidden)?.gelu_erf()?;
        ops::sigmoid(&self.output.forward(&hidden)?)
    }
}

enum Head {
    Linear(Linear),
    Separate(Box<[AxisHead; 2]>),
}

impl Head {
    fn forward(&self, features: &Tensor) -> Result<Tensor> {
        match self {
            Self::Linear(linear) => linear.forward(features)?.clamp(0.0, 1.0),
            Self::Separate(axes) => {
                Tensor::cat(&[axes[0].forward(features)?, axes[1].forward(features)?], 1)
            }
        }
    }
}

struct Encoders {
    dino: Dino,
    siglip: Siglip,
    dino_norm: BareNorm,
    siglip_norm: BareNorm,
}

pub struct Model {
    encoders: Mutex<Option<Arc<Encoders>>>,
    encoder_assets: crate::assets::EncoderAssets,
    device: Device,
    side: usize,
    v03: bool,
    fusion_norm: BareNorm,
    head: Head,
}

impl Model {
    pub fn load(
        head: &[u8],
        architecture: &Architecture,
        encoder_assets: crate::assets::EncoderAssets,
        device: &Device,
    ) -> Result<Self> {
        let head_weights = VarBuilder::from_slice_safetensors(head, DType::F32, device)?;
        let inputs = architecture.head_inputs;
        let hidden = architecture.head_hidden;
        let head = if hidden == 0 {
            Head::Linear(linear(
                inputs,
                architecture.head_outputs,
                head_weights.pp("head"),
            )?)
        } else {
            Head::Separate(Box::new([
                AxisHead::load(head_weights.pp("x"), inputs, hidden)?,
                AxisHead::load(head_weights.pp("y"), inputs, hidden)?,
            ]))
        };
        Ok(Self {
            encoders: Mutex::new(None),
            encoder_assets,
            device: device.clone(),
            side: architecture.image_size,
            v03: architecture.uses_fusion_v03(),
            fusion_norm: BareNorm::new(inputs, device)?,
            head,
        })
    }

    fn load_encoders(&self) -> Result<Encoders> {
        self.encoder_assets
            .verify_checksums()
            .map_err(|error| candle_core::Error::Msg(format!("{error:#}")))?;
        // Safe: encoder files are read-only verified safetensors snapshots on disk.
        let dino = unsafe {
            VarBuilder::from_mmaped_safetensors(&[&self.encoder_assets.dino], DType::F32, &self.device)?
        };
        let siglip = unsafe {
            VarBuilder::from_mmaped_safetensors(&[&self.encoder_assets.siglip], DType::F32, &self.device)?
        };
        let rope =
            VarBuilder::from_slice_safetensors(self.encoder_assets.rope(), DType::F32, &self.device)?;
        let (dim, heads, depth) = if self.v03 {
            (1024, 16, 24)
        } else {
            (768, 12, 12)
        };
        Ok(Encoders {
            dino: Dino::load(dino, rope, self.side)?,
            siglip: Siglip::load(
                siglip,
                VitShape {
                    side: self.side,
                    dim,
                    heads,
                    depth,
                },
            )?,
            dino_norm: BareNorm::new(DINO_DIM, &self.device)?,
            siglip_norm: BareNorm::new(dim, &self.device)?,
        })
    }

    pub fn image_size(&self) -> usize {
        self.side
    }

    pub fn embedding(&self, dino: &Tensor, siglip: &Tensor) -> Result<Tensor> {
        self.embeddings(&dino.unsqueeze(0)?, &siglip.unsqueeze(0)?)
    }

    pub fn embeddings(&self, dino: &Tensor, siglip: &Tensor) -> Result<Tensor> {
        let encoders = {
            let mut guard = self
                .encoders
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if let Some(loaded) = guard.as_ref() {
                Arc::clone(loaded)
            } else {
                let loaded = Arc::new(self.load_encoders()?);
                *guard = Some(Arc::clone(&loaded));
                loaded
            }
        };
        let dino = encoders.dino_norm.forward(&encoders.dino.encode(dino)?)?;
        let siglip = encoders
            .siglip_norm
            .forward(&encoders.siglip.encode(siglip)?)?;
        Ok(Tensor::cat(&[dino, siglip], 1)?)
    }

    pub fn normalized_scores(&self, embedding: &Tensor) -> Result<Tensor> {
        self.head.forward(&self.fusion_norm.forward(embedding)?)
    }
}

pub struct ImportHead {
    pub score_mode: ScoreMode,
    pub rating: bool,
    image_rating: Option<Vec<Linear>>,
    layers: Vec<Linear>,
    moe: Option<ImportMoe>,
    kernel: Option<ImportKernel>,
    regressor: Option<ImportRegressor>,
    pub threshold: f64,
    pub band: Option<[f64; 2]>,
}

struct ImportRegressorMember {
    rating_embed: Tensor,
    layers: Vec<Linear>,
}

struct ImportRegressor {
    members: Vec<ImportRegressorMember>,
}

impl ImportRegressor {
    fn load(weights: VarBuilder<'_>, dim: usize, widths: &[usize], count: usize) -> Result<Self> {
        let mut members = Vec::with_capacity(count);
        for index in 0..count {
            let member = weights.pp(format!("members.{index}"));
            members.push(ImportRegressorMember {
                rating_embed: member.get((5, 4), "rating.weight")?,
                // mlp_axis starts with a parameter-free LayerNorm at index 0.
                layers: load_dense_head(member.pp("head"), dim + 2 + 5 + 4, widths, 1, 1)?,
            });
        }
        Ok(Self { members })
    }

    fn scores(
        &self,
        embedding: &Tensor,
        xy: &Tensor,
        codes: &Tensor,
        rating_indices: &Tensor,
    ) -> Result<Vec<f32>> {
        let mut scores = Vec::with_capacity(self.members.len());
        for member in &self.members {
            let rating = member.rating_embed.embedding(rating_indices)?;
            let z = Tensor::cat(&[embedding, xy, codes, &rating], 1)?;
            let centered = z.broadcast_sub(&z.mean_keepdim(1)?)?;
            let variance = centered.sqr()?.mean_keepdim(1)?;
            let normalized = centered.broadcast_div(&(variance + 1e-5)?.sqrt()?)?;
            scores.push(ops::sigmoid(&dense_logits(&member.layers, normalized)?)?);
        }
        Tensor::stack(&scores, 0)?
            .mean(0)?
            .affine(20.0, -10.0)?
            .squeeze(1)?
            .to_vec1::<f32>()
    }
}

struct ImportKernel {
    support_t: Tensor,
    support_norms: Tensor,
    alpha: Tensor,
    spec: crate::head::KernelSpec,
}

impl ImportKernel {
    fn logits(&self, embedding: &Tensor, xy: &Tensor, codes: &Tensor) -> Result<Tensor> {
        let k = &self.spec;
        let normalize = |part: Tensor| -> Result<Tensor> {
            let norm = part.sqr()?.sum_keepdim(1)?.sqrt()?.clamp(1e-12, f32::MAX)?;
            Ok(part.broadcast_div(&norm)?)
        };
        let dino = normalize(embedding.narrow(1, 0, k.dino_dim)?)?;
        let siglip = normalize(embedding.narrow(1, k.dino_dim, embedding.dim(1)? - k.dino_dim)?)?;
        let queries = Tensor::cat(
            &[
                dino,
                siglip,
                xy.affine(k.xy_scale, 0.)?,
                codes.affine(k.rating_scale, 0.)?,
            ],
            1,
        )?;
        let mut out = Vec::new();
        let rows = queries.dim(0)?;
        // Keep the distance matrix bounded (~64 MiB) even with up to 65,536 supports.
        let row_chunk = (16_777_216 / k.supports.max(1)).clamp(1, crate::batch::CACHE_REQUEST_LIMIT);
        for start in (0..rows).step_by(row_chunk) {
            let q = queries.narrow(0, start, (rows - start).min(row_chunk))?;
            let distance = q
                .matmul(&self.support_t)?
                .affine(-2., 0.)?
                .broadcast_add(&q.sqr()?.sum_keepdim(1)?)?
                .broadcast_add(&self.support_norms)?
                .clamp(0., f32::MAX)?;
            let raw = distance.affine(-k.gamma, 0.)?.exp()?.matmul(&self.alpha)?;
            out.push(raw.affine(k.slope, k.prior * k.slope + k.bias)?);
        }
        Ok(Tensor::cat(&out, 0)?)
    }
}

struct ImportMoe {
    center: Tensor,
    centroids: Tensor,
    output: ImportMoeOutput,
}

enum ImportMoeOutput {
    Stacked {
        temperature: f64,
        stack: Vec<Linear>,
    },
    Calibrated {
        slope: f64,
        bias: f64,
    },
}

fn load_dense_head(
    builder: VarBuilder<'_>,
    inputs: usize,
    widths: &[usize],
    outputs: usize,
    first_linear: usize,
) -> Result<Vec<Linear>> {
    std::iter::once(inputs)
        .chain(widths.iter().copied())
        .zip(widths.iter().copied().chain([outputs]))
        .enumerate()
        .map(|(index, (input, output))| {
            linear(
                input,
                output,
                builder.pp((index * 3 + first_linear).to_string()),
            )
        })
        .collect()
}

fn dense_logits(layers: &[Linear], mut values: Tensor) -> Result<Tensor> {
    let (output, hidden) = layers.split_last().context("empty dense head")?;
    for layer in hidden {
        values = layer.forward(&values)?.gelu_erf()?;
    }
    output.forward(&values)
}

impl ImportMoe {
    fn logits(&self, embedding: &Tensor, codes: &Tensor, expert_logits: &Tensor) -> Result<Tensor> {
        let centered = embedding.broadcast_sub(&self.center)?;
        let norm = centered
            .sqr()?
            .sum_keepdim(1)?
            .sqrt()?
            .clamp(1e-12, f32::MAX)?;
        let similarities = centered.broadcast_div(&norm)?.matmul(&self.centroids)?;
        let nearest = similarities
            .arg_sort_last_dim(false)?
            .narrow(1, 0, 2)?
            .contiguous()?;
        let selected = expert_logits.gather(&nearest, 1)?;
        match &self.output {
            ImportMoeOutput::Stacked { temperature, stack } => {
                let weights = ops::softmax_last_dim(
                    &similarities
                        .gather(&nearest, 1)?
                        .affine(1.0 / temperature, 0.0)?,
                )?;
                let logit = selected.mul(&weights)?.sum_keepdim(1)?;
                let mixture = ops::sigmoid(&logit)?.affine(2.0, -1.0)?;
                dense_logits(stack, Tensor::cat(&[&mixture, embedding, codes], 1)?)
            }
            ImportMoeOutput::Calibrated { slope, bias } => {
                selected.sum_keepdim(1)?.affine(slope / 2.0, *bias)
            }
        }
    }
}

impl ImportHead {
    pub fn load(
        data: &[u8],
        spec: &crate::head::ImportSpec,
        dim: usize,
        device: &Device,
    ) -> Result<Self> {
        let weights = VarBuilder::from_slice_safetensors(data, DType::F32, device)?;
        let image_rating = spec
            .image_rating_widths
            .as_ref()
            .map(|widths| load_dense_head(weights.pp("image_rating"), dim, widths, 4, 0))
            .transpose()?;
        let weights = weights.pp("import");
        let moe = spec
            .moe
            .as_ref()
            .map(|moe| -> Result<_> {
                use crate::head::MoeSpec;
                let output = match moe {
                    MoeSpec::Stacked {
                        temperature,
                        stack_widths,
                    } => ImportMoeOutput::Stacked {
                        temperature: *temperature,
                        stack: load_dense_head(
                            weights.pp("stack"),
                            1 + dim + 5,
                            stack_widths,
                            1,
                            0,
                        )?,
                    },
                    MoeSpec::Calibrated { slope, bias } => ImportMoeOutput::Calibrated {
                        slope: *slope,
                        bias: *bias,
                    },
                };
                Ok(ImportMoe {
                    center: weights.get(dim, "center")?,
                    centroids: weights
                        .get((MOE_EXPERTS, dim), "centroids")?
                        .t()?
                        .contiguous()?,
                    output,
                })
            })
            .transpose()?;
        let kernel = spec
            .kernel
            .map(|k| -> Result<_> {
                let support = weights.get((k.supports, dim + 7), "support")?;
                let support_norms = support.sqr()?.sum(1)?.unsqueeze(0)?;
                let support_t = support.t()?.contiguous()?;
                let alpha = weights.get(k.supports, "alpha")?.unsqueeze(1)?;
                Ok(ImportKernel {
                    support_t,
                    support_norms,
                    alpha,
                    spec: k,
                })
            })
            .transpose()?;
        let regressor = spec
            .regressor
            .as_ref()
            .map(|r| ImportRegressor::load(weights.clone(), dim, &spec.widths, r.members))
            .transpose()?;
        let layers = if kernel.is_some() || regressor.is_some() {
            Vec::new()
        } else {
            load_dense_head(
                weights,
                dim + 2 + if spec.rating { 5 } else { 0 },
                &spec.widths,
                if moe.is_some() { MOE_EXPERTS } else { 1 },
                0,
            )?
        };
        Ok(Self {
            score_mode: spec.score_mode,
            rating: spec.rating,
            image_rating,
            layers,
            moe,
            kernel,
            regressor,
            threshold: spec.threshold,
            band: spec.band,
        })
    }

    pub fn uses_image_rating(&self) -> bool {
        self.image_rating.is_some()
    }

    pub fn uses_kernel_ridge(&self) -> bool {
        self.kernel.is_some()
    }

    pub fn uses_stacked_moe(&self) -> bool {
        matches!(
            self.moe.as_ref().map(|moe| &moe.output),
            Some(ImportMoeOutput::Stacked { .. })
        )
    }

    pub fn uses_calibrated_moe(&self) -> bool {
        matches!(
            self.moe.as_ref().map(|moe| &moe.output),
            Some(ImportMoeOutput::Calibrated { .. })
        )
    }

    pub fn scores(
        &self,
        embedding: &Tensor,
        normalized_xy: &Tensor,
        ratings: &[Option<&str>],
    ) -> Result<Vec<f32>> {
        let xy = normalized_xy.affine(2.0, -1.0)?;
        let logits = if self.rating {
            if ratings.len() != embedding.dim(0)? {
                candle_core::bail!("rating batch size mismatch");
            }
            let mut codes = vec![0f32; ratings.len() * 5];
            let mut rating_indices = Vec::with_capacity(ratings.len());
            let predicted = if ratings.iter().any(Option::is_none)
                && let Some(classifier) = &self.image_rating
            {
                Some(
                    dense_logits(classifier, embedding.clone())?
                        .argmax(1)?
                        .to_vec1::<u32>()?,
                )
            } else {
                None
            };
            for (row, rating) in ratings.iter().enumerate() {
                let col = match rating {
                    Some("general") => 0,
                    Some("sensitive") => 1,
                    Some("questionable") => 2,
                    Some("explicit") => 3,
                    Some(_) => 4,
                    None => predicted.as_ref().map_or(4, |cols| cols[row] as usize),
                };
                codes[row * 5 + col] = 1.;
                rating_indices.push(col as u32);
            }
            let codes = Tensor::from_vec(codes, (ratings.len(), 5), embedding.device())?;
            if let Some(regressor) = &self.regressor {
                let indices = Tensor::from_vec(rating_indices, ratings.len(), embedding.device())?;
                return regressor.scores(embedding, &xy, &codes, &indices);
            }
            if let Some(kernel) = &self.kernel {
                kernel.logits(embedding, &xy, &codes)?
            } else {
                let logits =
                    dense_logits(&self.layers, Tensor::cat(&[embedding, &xy, &codes], 1)?)?;
                if let Some(moe) = &self.moe {
                    moe.logits(embedding, &codes, &logits)?
                } else {
                    logits
                }
            }
        } else {
            dense_logits(&self.layers, Tensor::cat(&[embedding, &xy], 1)?)?
        };
        ops::sigmoid(&logits)?.squeeze(1)?.to_vec1::<f32>()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn regressor_matches_pytorch_with_mixed_ratings() -> Result<()> {
        let cpu = &Device::Cpu;
        let mut members = Vec::new();
        for (scale, bias) in [(0.1f32, -2.0f32), (-0.2, 0.5)] {
            let table = (0..20).map(|i| (i - 8) as f32 * scale).collect();
            let weights = (0..26).map(|i| (i % 7 - 3) as f32 * 0.2).collect();
            members.push(ImportRegressorMember {
                rating_embed: Tensor::from_vec(table, (5, 4), cpu)?,
                layers: vec![
                    Linear::new(
                        Tensor::from_vec(weights, (2, 13), cpu)?,
                        Some(Tensor::new(&[0.1f32, -0.3], cpu)?),
                    ),
                    Linear::new(
                        Tensor::new(&[[1.2f32, -0.8]], cpu)?,
                        Some(Tensor::new(&[bias], cpu)?),
                    ),
                ],
            });
        }
        let head = ImportHead {
            score_mode: ScoreMode::Regression,
            rating: true,
            image_rating: Some(vec![Linear::new(
                Tensor::zeros((4, 2), DType::F32, cpu)?,
                Some(Tensor::new(&[0f32, 0., 1., 0.], cpu)?),
            )]),
            layers: vec![],
            moe: None,
            kernel: None,
            regressor: Some(ImportRegressor { members }),
            threshold: -1.,
            band: None,
        };
        let embedding = Tensor::new(
            &[[0.5f32, -0.2], [-0.3, 1.1], [0., 0.], [1., 1.], [-0.1, 0.6]],
            cpu,
        )?;
        let xy = Tensor::new(
            &[[0.1f32, 0.3], [0.5, 0.5], [0.9, 0.2], [1., 0.], [0., 1.]],
            cpu,
        )?;
        let ratings = [
            Some("general"),
            Some("sensitive"),
            None,
            Some("explicit"),
            Some("unknown"),
        ];
        let scores = head.scores(&embedding, &xy, &ratings)?;
        // ImportRegressorEnsemble.eval() with the same tensors and codes [0, 1, 2, 3, 4].
        let expected = [-1.436164, -0.26150513, 1.7547655, -3.3716564, -1.727129];
        assert_eq!(scores.len(), expected.len());
        for (actual, reference) in scores.iter().zip(expected) {
            assert!((actual - reference).abs() < 1e-4, "{actual} vs {reference}");
        }
        Ok(())
    }
}
