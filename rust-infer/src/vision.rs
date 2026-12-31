use candle_core::{Context, DType, Device, Result, Tensor};
use candle_nn::{LayerNorm, Linear, Module, VarBuilder, layer_norm, linear, linear_no_bias, ops};
use std::sync::{Arc, Mutex};

use crate::head::{Architecture, ImportSpec, MOE_EXPERTS, RegressorSpec, ScoreMode};

const PATCH: usize = 16;
const DINO_DIM: usize = 768;
const DINO_HEADS: usize = 12;
const DINO_HEAD_DIM: usize = DINO_DIM / DINO_HEADS;
const DINO_PREFIX: usize = 5;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum EncoderDtype {
    #[default]
    Fp32,
    Fp16,
}

impl EncoderDtype {
    fn projections(self) -> DType {
        match self {
            Self::Fp32 => DType::F32,
            Self::Fp16 => DType::F16,
        }
    }
}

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
        let scale = 1.0 / (self.head_dim() as f64).sqrt();
        // Keep the single-query SigLIP attention pool on the original path.
        let output = if q.device().is_metal()
            && tokens > 1
            && tokens == k.dim(2)?
            && self.head_dim() == 64
        {
            ops::sdpa(q, k, v, None, false, scale as f32, 1.0)?
        } else {
            let logits = q.affine(scale, 0.0)?.matmul(&k.transpose(2, 3)?)?;
            ops::softmax_last_dim(&logits)?.matmul(v)?
        };
        output.transpose(1, 2)?.reshape((batch, tokens, self.dim))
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
        let x = x.to_dtype(self.up.weight().dtype())?;
        self.down
            .forward(&self.up.forward(&x)?.gelu_erf()?)?
            .to_dtype(DType::F32)
    }
}

struct Rotary {
    sin: Tensor,
    cos: Tensor,
}

impl Rotary {
    fn apply(&self, states: &Tensor) -> Result<Tensor> {
        let dtype = states.dtype();
        let states = states.to_dtype(DType::F32)?;
        let prefix = states.narrow(2, 0, DINO_PREFIX)?;
        let patches = states.narrow(2, DINO_PREFIX, self.sin.dim(0)?)?;
        let half = DINO_HEAD_DIM / 2;
        let left = patches.narrow(3, 0, half)?;
        let right = patches.narrow(3, half, half)?.neg()?;
        let rotated = Tensor::cat(&[right, left], 3)?;
        let patches = (patches.broadcast_mul(&self.cos)? + rotated.broadcast_mul(&self.sin)?)?;
        Tensor::cat(&[prefix, patches], 2)?.to_dtype(dtype)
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
        // Only projections use the selected dtype. Keep normalization, layer
        // scales and the residual stream in FP32 across all transformer blocks.
        let fp32 = vb.to_dtype(DType::F32);
        let qkv_path = vb.pp("attn.qkv");
        let (qkv, scale) = if dino {
            (
                linear_no_bias(dim, 3 * dim, qkv_path)?,
                Some((fp32.get(dim, "gamma_1")?, fp32.get(dim, "gamma_2")?)),
            )
        } else {
            (linear(dim, 3 * dim, qkv_path)?, None)
        };
        Ok(Self {
            shape,
            attention_norm: layer_norm(dim, eps, fp32.pp("norm1"))?,
            qkv,
            projection: linear(dim, dim, vb.pp("attn.proj"))?,
            mlp_norm: layer_norm(dim, eps, fp32.pp("norm2"))?,
            mlp: Mlp::load(vb.pp("mlp"), dim)?,
            scale,
        })
    }

    fn forward(&self, input: &Tensor, rope: Option<&Rotary>) -> Result<Tensor> {
        let tokens = input.dim(1)?;
        let dim = self.shape.dim;
        let normalized = self.attention_norm.forward(input)?;
        let qkv = self
            .qkv
            .forward(&normalized.to_dtype(self.qkv.weight().dtype())?)?;
        let mut q = self.shape.split_heads(&qkv.narrow(2, 0, dim)?, tokens)?;
        let mut k = self.shape.split_heads(&qkv.narrow(2, dim, dim)?, tokens)?;
        let v = self
            .shape
            .split_heads(&qkv.narrow(2, 2 * dim, dim)?, tokens)?;
        if let Some(rope) = rope {
            q = rope.apply(&q)?;
            k = rope.apply(&k)?;
        }
        let mut attention = self
            .projection
            .forward(&self.shape.attend(&q, &k, &v)?)?
            .to_dtype(DType::F32)?;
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
            norm: layer_norm(dim, eps, vb.pp("norm").to_dtype(DType::F32))?,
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
        self.patch
            .forward(&pixels.to_dtype(self.patch.weight().dtype())?)?
            .to_dtype(DType::F32)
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
    fn load(vb: VarBuilder<'_>, rope: VarBuilder<'_>, shape: VitShape) -> Result<Self> {
        let rope = rope.get((shape.patches(), 2 * DINO_HEAD_DIM), "dino.rope")?;
        let fp32 = vb.to_dtype(DType::F32);
        let cls = fp32.get((1, 1, shape.dim), "cls_token")?;
        let registers = fp32.get((1, DINO_PREFIX - 1, shape.dim), "reg_token")?;
        Ok(Self {
            vit: Vit::load(vb, shape, 1e-5, true)?,
            prefix: Tensor::cat(&[cls, registers], 1)?,
            rope: Rotary {
                sin: rope.narrow(1, 0, DINO_HEAD_DIM)?.contiguous()?,
                cos: rope.narrow(1, DINO_HEAD_DIM, DINO_HEAD_DIM)?.contiguous()?,
            },
        })
    }

    fn patch_tokens(&self, input: &Tensor) -> Result<Tensor> {
        let prefix = self
            .prefix
            .broadcast_as((input.dim(0)?, DINO_PREFIX, self.vit.shape.dim))?;
        let tokens = Tensor::cat(&[&prefix, &self.vit.patches(input)?], 1)?;
        let output = self.vit.features(tokens, Some(&self.rope))?;
        output.narrow(1, DINO_PREFIX, self.vit.shape.patches())
    }

    fn encode(&self, input: &Tensor) -> Result<Tensor> {
        self.patch_tokens(input)?.mean(1)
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
            norm: layer_norm(dim, 1e-6, vb.pp("norm").to_dtype(DType::F32))?,
            mlp: Mlp::load(vb.pp("mlp"), dim)?,
        })
    }

    fn forward(&self, features: &Tensor) -> Result<Tensor> {
        let dim = self.shape.dim;
        let patches = self.shape.patches();
        let kv = self
            .kv
            .forward(&features.to_dtype(self.kv.weight().dtype())?)?;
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
            .forward(&self.shape.attend(&query, &k, &v)?)?
            .to_dtype(DType::F32)?;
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
            positions: vb
                .to_dtype(DType::F32)
                .get((1, shape.patches(), shape.dim), "pos_embed")?,
            pool: AttentionPool::load(vb.pp("attn_pool"), shape)?,
        })
    }

    fn patch_tokens(&self, input: &Tensor) -> Result<Tensor> {
        let tokens = self.vit.patches(input)?.broadcast_add(&self.positions)?;
        self.vit.features(tokens, None)
    }

    fn encode(&self, input: &Tensor) -> Result<Tensor> {
        self.pool.forward(&self.patch_tokens(input)?)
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
    dtype: EncoderDtype,
    side: usize,
    v03: bool,
}

struct XyHeads {
    fusion_norm: BareNorm,
    head: Head,
}

pub struct Scores {
    pub x: Option<f64>,
    pub y: Option<f64>,
    pub import: Option<ImportScore>,
}

impl Scores {
    pub fn is_valid(&self, import: Option<&ImportHead>) -> bool {
        self.x.is_none_or(f64::is_finite)
            && self.y.is_none_or(f64::is_finite)
            && match (self.import, import) {
                (Some(score), Some(head)) => score.is_valid(head.score_mode),
                (None, None) => true,
                _ => false,
            }
    }
}

pub struct ScoringHead {
    pub version: String,
    xy_heads: Option<XyHeads>,
    pub import: Option<ImportHead>,
}

impl ScoringHead {
    pub fn load(
        head: &[u8],
        architecture: &Architecture,
        import_spec: Option<&ImportSpec>,
        device: &Device,
    ) -> Result<Self> {
        let import = import_spec
            .map(|spec| ImportHead::load(head, spec, architecture.head_inputs, device))
            .transpose()?;
        let inputs = architecture.head_inputs;
        let hidden = architecture.head_hidden;
        let xy_heads = if architecture.head_outputs == 0 {
            None
        } else {
            let weights = VarBuilder::from_slice_safetensors(head, DType::F32, device)?;
            let head = if hidden == 0 {
                Head::Linear(linear(
                    inputs,
                    architecture.head_outputs,
                    weights.pp("head"),
                )?)
            } else {
                Head::Separate(Box::new([
                    AxisHead::load(weights.pp("x"), inputs, hidden)?,
                    AxisHead::load(weights.pp("y"), inputs, hidden)?,
                ]))
            };
            Some(XyHeads {
                fusion_norm: BareNorm::new(inputs, device)?,
                head,
            })
        };
        Ok(Self {
            version: architecture.version.clone(),
            xy_heads,
            import,
        })
    }

    pub fn has_xy(&self) -> bool {
        self.xy_heads.is_some()
    }

    pub fn scores(&self, embedding: &Tensor, ratings: &[Option<&str>]) -> Result<Vec<Scores>> {
        let rows = embedding.dim(0)?;
        let xy = self
            .xy_heads
            .as_ref()
            .map(|axes| axes.head.forward(&axes.fusion_norm.forward(embedding)?))
            .transpose()?;
        let imports = self
            .import
            .as_ref()
            .map(|head| head.scores(embedding, xy.as_ref(), ratings))
            .transpose()?;
        if imports.as_ref().is_some_and(|v| v.len() != rows) {
            candle_core::bail!("unexpected import batch size");
        }
        let pairs = xy
            .map(|xy| {
                if xy.dims2()? != (rows, 2) {
                    candle_core::bail!("unexpected X/Y batch shape");
                }
                xy.flatten_all()?.to_vec1::<f32>()
            })
            .transpose()?;
        Ok((0..rows)
            .map(|row| {
                let pair = pairs.as_ref().map(|values| values.as_chunks::<2>().0[row]);
                Scores {
                    x: pair.map(|[x, _]| f64::from(x * 20. - 10.)),
                    y: pair.map(|[_, y]| f64::from(y * 20. - 10.)),
                    import: imports.as_ref().map(|values| values[row]),
                }
            })
            .collect())
    }

    pub fn warm_up(&self, inputs: usize, device: &Device) -> Result<()> {
        let embedding = Tensor::zeros((1, inputs), DType::F32, device)?;
        if !self.scores(&embedding, &[None])?[0].is_valid(self.import.as_ref()) {
            candle_core::bail!("invalid prediction during warm-up");
        }
        Ok(())
    }
}

impl Model {
    pub fn new(
        architecture: &Architecture,
        encoder_assets: crate::assets::EncoderAssets,
        device: &Device,
    ) -> Self {
        Self {
            encoders: Mutex::new(None),
            encoder_assets,
            device: device.clone(),
            dtype: EncoderDtype::default(),
            side: architecture.image_size,
            v03: architecture.uses_fusion_v03(),
        }
    }

    pub fn with_dtype(mut self, dtype: EncoderDtype) -> Self {
        self.dtype = dtype;
        self
    }

    pub fn dtype(&self) -> EncoderDtype {
        self.dtype
    }

    fn load_encoders(&self) -> Result<Encoders> {
        self.encoder_assets
            .verify_checksums()
            .map_err(|error| candle_core::Error::Msg(format!("{error:#}")))?;
        // Safe: encoder files are read-only verified safetensors snapshots on disk.
        let dino = unsafe {
            VarBuilder::from_mmaped_safetensors(
                &[&self.encoder_assets.dino],
                self.dtype.projections(),
                &self.device,
            )?
        };
        let siglip = unsafe {
            VarBuilder::from_mmaped_safetensors(
                &[&self.encoder_assets.siglip],
                self.dtype.projections(),
                &self.device,
            )?
        };
        let rope = VarBuilder::from_slice_safetensors(
            self.encoder_assets.rope(),
            DType::F32,
            &self.device,
        )?;
        let (dim, heads, depth) = if self.v03 {
            (1024, 16, 24)
        } else {
            (768, 12, 12)
        };
        Ok(Encoders {
            dino: Dino::load(
                dino,
                rope,
                VitShape {
                    side: self.side,
                    dim: DINO_DIM,
                    heads: DINO_HEADS,
                    depth: 12,
                },
            )?,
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

    fn loaded_encoders(&self) -> Result<Arc<Encoders>> {
        let mut guard = self
            .encoders
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(loaded) = guard.as_ref() {
            Ok(Arc::clone(loaded))
        } else {
            let loaded = Arc::new(self.load_encoders()?);
            *guard = Some(Arc::clone(&loaded));
            Ok(loaded)
        }
    }

    pub fn embeddings(&self, dino: &Tensor, siglip: &Tensor) -> Result<Tensor> {
        let encoders = self.loaded_encoders()?;
        let dino = encoders.dino_norm.forward(&encoders.dino.encode(dino)?)?;
        let siglip = encoders
            .siglip_norm
            .forward(&encoders.siglip.encode(siglip)?)?;
        Tensor::cat(&[dino, siglip], 1)
    }

    pub(crate) fn is_fusion_v03(&self) -> bool {
        self.v03 && self.side == 384
    }

    pub(crate) fn patch_tokens(
        &self,
        dino: &Tensor,
        siglip: &Tensor,
    ) -> Result<(Tensor, Tensor, CpuAttentionPool)> {
        let encoders = self.loaded_encoders()?;
        let dino_tokens = encoders.dino.patch_tokens(dino)?;
        let siglip_tokens = encoders.siglip.patch_tokens(siglip)?;
        let pool = encoders.siglip.pool.to_cpu_f32()?;
        Ok((dino_tokens, siglip_tokens, pool))
    }
}

#[derive(Clone, Copy)]
pub struct ImportScore {
    pub score: f64,
    pub std: Option<f64>,
    pub rank: Option<f64>,
    pub rank_std: Option<f64>,
}

impl ImportScore {
    pub fn is_valid(self, mode: ScoreMode) -> bool {
        let range = mode.range();
        range.contains(&self.score)
            && self.std.is_none_or(|std| std.is_finite() && std >= 0.)
            && self.rank.is_none_or(|rank| range.contains(&rank))
            && self.rank_std.is_none_or(|std| std.is_finite() && std >= 0.)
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

struct TwoHeadRegressorMember {
    rating_embed: Tensor,
    trunk: Vec<Linear>,
    rank_head: Linear,
    meta_head: Vec<Linear>,
    import_residual: Linear,
}

enum RegressorKind {
    SingleHead(Vec<ImportRegressorMember>),
    TwoHead {
        meta_norm: BareNorm,
        members: Vec<TwoHeadRegressorMember>,
    },
}

struct ImportRegressor {
    input_norm: BareNorm,
    kind: RegressorKind,
}

impl ImportRegressor {
    fn load(
        weights: VarBuilder<'_>,
        dim: usize,
        widths: &[usize],
        spec: &RegressorSpec,
    ) -> Result<Self> {
        let count = spec.members;
        let inputs = dim + spec.xy_dim + 5 + 4;
        let kind = if let Some(meta_widths) = &spec.meta_widths {
            let meta_inputs = spec.xy_dim + 1 + 5;
            let trunk_out = *widths.last().context("empty trunk widths")?;
            let mut members = Vec::with_capacity(count);
            for index in 0..count {
                let member = weights.pp(spec.member(index));
                let mut trunk = Vec::with_capacity(widths.len());
                let mut prev = inputs;
                for (i, &w) in widths.iter().enumerate() {
                    trunk.push(candle_nn::linear(
                        prev,
                        w,
                        member.pp(format!("trunk.{}", i * 3 + 1)),
                    )?);
                    prev = w;
                }
                members.push(TwoHeadRegressorMember {
                    rating_embed: member.get((5, 4), "rating.weight")?,
                    trunk,
                    rank_head: candle_nn::linear(trunk_out, 1, member.pp("rank_head"))?,
                    meta_head: load_dense_head(
                        member.pp(spec.meta()),
                        meta_inputs,
                        meta_widths,
                        1,
                        1,
                    )?,
                    import_residual: candle_nn::linear(trunk_out, 1, member.pp(spec.residual()))?,
                });
            }
            RegressorKind::TwoHead {
                meta_norm: BareNorm::new(meta_inputs, weights.device())?,
                members,
            }
        } else {
            let mut members = Vec::with_capacity(count);
            for index in 0..count {
                let member = weights.pp(spec.member(index));
                members.push(ImportRegressorMember {
                    rating_embed: member.get((5, 4), "rating.weight")?,
                    // mlp_axis starts with a parameter-free LayerNorm at index 0.
                    layers: load_dense_head(member.pp("head"), inputs, widths, 1, 1)?,
                });
            }
            RegressorKind::SingleHead(members)
        };
        Ok(Self {
            input_norm: BareNorm::new(inputs, weights.device())?,
            kind,
        })
    }

    fn has_rank(&self) -> bool {
        matches!(self.kind, RegressorKind::TwoHead { .. })
    }

    fn scores(
        &self,
        embedding: &Tensor,
        xy: Option<&Tensor>,
        codes: &Tensor,
        rating_indices: &Tensor,
    ) -> Result<Vec<ImportScore>> {
        match &self.kind {
            RegressorKind::SingleHead(members) => {
                let xy = xy.context("single-head import requires X/Y")?;
                let mut scores = Vec::with_capacity(members.len());
                for member in members {
                    let rating = member.rating_embed.embedding(rating_indices)?;
                    let z = Tensor::cat(&[embedding, xy, codes, &rating], 1)?;
                    let normalized = self.input_norm.forward(&z)?;
                    scores.push(ops::sigmoid(&dense_logits(&member.layers, normalized)?)?);
                }
                Self::statistics(&Tensor::stack(&scores, 0)?)
            }
            RegressorKind::TwoHead { meta_norm, members } => {
                let mut imp_logits = Vec::with_capacity(members.len());
                let mut rank_logits = Vec::with_capacity(members.len());
                for member in members {
                    let rating = member.rating_embed.embedding(rating_indices)?;
                    let z = match xy {
                        Some(xy) => Tensor::cat(&[embedding, xy, codes, &rating], 1)?,
                        None => Tensor::cat(&[embedding, codes, &rating], 1)?,
                    };
                    let mut h = self.input_norm.forward(&z)?;
                    for layer in &member.trunk {
                        h = layer.forward(&h)?.gelu_erf()?;
                    }
                    let rank_logit = member.rank_head.forward(&h)?;
                    let meta_in = match xy {
                        Some(xy) => Tensor::cat(&[xy, &rank_logit, codes], 1)?,
                        None => Tensor::cat(&[&rank_logit, codes], 1)?,
                    };
                    let meta_normed = meta_norm.forward(&meta_in)?;
                    let imp_logit = (dense_logits(&member.meta_head, meta_normed)?
                        + member.import_residual.forward(&h)?)?;
                    imp_logits.push(imp_logit);
                    rank_logits.push(rank_logit);
                }
                if xy.is_none() && embedding.device().is_metal() {
                    // Read both small logit matrices once. CPU sigmoid and reductions
                    // avoid Metal fast-math rounding in the signed scores.
                    imp_logits.extend(rank_logits);
                    let logits = Tensor::stack(&imp_logits, 0)?.to_device(&Device::Cpu)?;
                    let probs = ops::sigmoid(&logits)?.reshape((2, members.len(), (), 1))?;
                    Self::statistics_two_head(&probs.get(0)?, &probs.get(1)?)
                } else {
                    Self::statistics_two_head(
                        &ops::sigmoid(&Tensor::stack(&imp_logits, 0)?)?,
                        &ops::sigmoid(&Tensor::stack(&rank_logits, 0)?)?,
                    )
                }
            }
        }
    }

    fn statistics(members: &Tensor) -> Result<Vec<ImportScore>> {
        // Python averages probabilities, but rounds each member to score units
        // in float32 before computing the population deviation.
        let mean = members.mean(0)?;
        let scores = members.affine(20., -10.)?;
        let std = scores
            .broadcast_sub(&scores.mean(0)?)?
            .sqr()?
            .mean(0)?
            .sqrt()?;
        let stats = Tensor::cat(&[mean.affine(20., -10.)?, std], 1)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        Ok(stats
            .as_chunks::<2>()
            .0
            .iter()
            .map(|row| ImportScore {
                score: row[0].into(),
                std: Some(row[1].into()),
                rank: None,
                rank_std: None,
            })
            .collect())
    }

    fn statistics_two_head(
        imp_members: &Tensor,
        rank_members: &Tensor,
    ) -> Result<Vec<ImportScore>> {
        let imp_mean = imp_members.mean(0)?.affine(20., -10.)?;
        let imp_s = imp_members.affine(20., -10.)?;
        let imp_std = imp_s
            .broadcast_sub(&imp_s.mean(0)?)?
            .sqr()?
            .mean(0)?
            .sqrt()?;
        let rank_mean = rank_members.mean(0)?.affine(20., -10.)?;
        let rank_s = rank_members.affine(20., -10.)?;
        let rank_std = rank_s
            .broadcast_sub(&rank_s.mean(0)?)?
            .sqr()?
            .mean(0)?
            .sqrt()?;
        let stats = Tensor::cat(&[imp_mean, imp_std, rank_mean, rank_std], 1)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        Ok(stats
            .as_chunks::<4>()
            .0
            .iter()
            .map(|row| ImportScore {
                score: row[0].into(),
                std: Some(row[1].into()),
                rank: Some(row[2].into()),
                rank_std: Some(row[3].into()),
            })
            .collect())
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
            part.broadcast_div(&norm)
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
        let row_chunk =
            (16_777_216 / k.supports.max(1)).clamp(1, crate::batch::CACHE_REQUEST_LIMIT);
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
        Tensor::cat(&out, 0)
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
            .map(|r| ImportRegressor::load(weights.clone(), dim, &spec.widths, r))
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

    pub fn has_rank(&self) -> bool {
        self.regressor
            .as_ref()
            .is_some_and(ImportRegressor::has_rank)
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

    fn rating_indices(&self, embedding: &Tensor, ratings: &[Option<&str>]) -> Result<Vec<u32>> {
        if ratings.len() != embedding.dim(0)? {
            candle_core::bail!("rating batch size mismatch");
        }
        let predict = |classifier: &[Linear], features| {
            dense_logits(classifier, features)?
                .argmax(1)?
                .to_vec1::<u32>()
        };
        if let Some(classifier) = &self.image_rating
            && !ratings.is_empty()
            && ratings.iter().all(Option::is_none)
        {
            return predict(classifier, embedding.clone());
        }
        let mut missing = Vec::new();
        let mut indices = Vec::with_capacity(ratings.len());
        for (row, rating) in ratings.iter().enumerate() {
            indices.push(match rating {
                Some("general") => 0,
                Some("sensitive") => 1,
                Some("questionable") => 2,
                Some("explicit") => 3,
                None if self.image_rating.is_some() => {
                    missing.push(row as u32);
                    4
                }
                _ => 4,
            });
        }
        if let Some(classifier) = &self.image_rating
            && !missing.is_empty()
        {
            let rows = Tensor::from_slice(&missing, missing.len(), embedding.device())?;
            let predicted = predict(classifier, embedding.index_select(&rows, 0)?)?;
            for (row, col) in missing.into_iter().zip(predicted) {
                indices[row as usize] = col;
            }
        }
        Ok(indices)
    }

    pub fn scores(
        &self,
        embedding: &Tensor,
        normalized_xy: Option<&Tensor>,
        ratings: &[Option<&str>],
    ) -> Result<Vec<ImportScore>> {
        let xy = normalized_xy.map(|v| v.affine(2.0, -1.0)).transpose()?;
        let logits = if self.rating {
            let rating_indices = self.rating_indices(embedding, ratings)?;
            let mut codes = vec![0f32; ratings.len() * 5];
            for (row, &col) in rating_indices.iter().enumerate() {
                codes[row * 5 + col as usize] = 1.;
            }
            let codes = Tensor::from_vec(codes, (ratings.len(), 5), embedding.device())?;
            if let Some(regressor) = &self.regressor {
                let indices = Tensor::from_vec(rating_indices, ratings.len(), embedding.device())?;
                return regressor.scores(embedding, xy.as_ref(), &codes, &indices);
            }
            let xy = xy.context("classifier requires X/Y")?;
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
            let xy = xy.context("classifier requires X/Y")?;
            dense_logits(&self.layers, Tensor::cat(&[embedding, &xy], 1)?)?
        };
        Ok(ops::sigmoid(&logits)?
            .squeeze(1)?
            .to_vec1::<f32>()?
            .into_iter()
            .map(|score| ImportScore {
                score: score.into(),
                std: None,
                rank: None,
                rank_std: None,
            })
            .collect())
    }
}

pub(crate) fn diff_layer_norm(
    x: &Tensor,
    weight: Option<&Tensor>,
    bias: Option<&Tensor>,
    eps: f64,
) -> Result<Tensor> {
    let mean = x.mean_keepdim(candle_core::D::Minus1)?;
    let centered = x.broadcast_sub(&mean)?;
    let var = centered.sqr()?.mean_keepdim(candle_core::D::Minus1)?;
    let denom = (var + eps)?.sqrt()?;
    let norm = centered.broadcast_div(&denom)?;
    match (weight, bias) {
        (Some(w), Some(b)) => norm.broadcast_mul(w)?.broadcast_add(b),
        (Some(w), None) => norm.broadcast_mul(w),
        (None, Some(b)) => norm.broadcast_add(b),
        (None, None) => Ok(norm),
    }
}

fn diff_softmax_last_dim(x: &Tensor) -> Result<Tensor> {
    let max = x.max_keepdim(candle_core::D::Minus1)?.detach();
    let shifted = x.broadcast_sub(&max)?;
    let exp = shifted.exp()?;
    let sum = exp.sum_keepdim(candle_core::D::Minus1)?;
    exp.broadcast_div(&sum)
}

fn diff_sigmoid(x: &Tensor) -> Result<Tensor> {
    (x.neg()?.exp()? + 1.0)?.recip()
}

fn cpu_f32(t: &Tensor) -> Result<Tensor> {
    t.to_device(&Device::Cpu)?.to_dtype(DType::F32)
}

fn cpu_linear(layer: &Linear) -> Result<Linear> {
    let weight = cpu_f32(layer.weight())?;
    let bias = layer.bias().map(cpu_f32).transpose()?;
    Ok(Linear::new(weight, bias))
}

fn cpu_linears(layers: &[Linear]) -> Result<Vec<Linear>> {
    layers.iter().map(cpu_linear).collect()
}

pub(crate) struct CpuAttentionPool {
    shape: VitShape,
    query: Tensor,
    kv: Linear,
    projection: Linear,
    norm_weight: Tensor,
    norm_bias: Option<Tensor>,
    mlp_up: Linear,
    mlp_down: Linear,
}

impl AttentionPool {
    fn to_cpu_f32(&self) -> Result<CpuAttentionPool> {
        Ok(CpuAttentionPool {
            shape: self.shape,
            query: cpu_f32(&self.query)?,
            kv: cpu_linear(&self.kv)?,
            projection: cpu_linear(&self.projection)?,
            norm_weight: cpu_f32(self.norm.weight())?,
            norm_bias: self.norm.bias().map(cpu_f32).transpose()?,
            mlp_up: cpu_linear(&self.mlp.up)?,
            mlp_down: cpu_linear(&self.mlp.down)?,
        })
    }
}

impl CpuAttentionPool {
    #[cfg(test)]
    pub(crate) fn synthetic_for_test() -> Result<Self> {
        let cpu = &Device::Cpu;
        let shape = VitShape {
            side: 384,
            dim: 1024,
            heads: 16,
            depth: 1,
        };
        let fill = |n: usize, seed: usize| -> Vec<f32> {
            (0..n)
                .map(|i| (((i * 17 + seed) % 97) as f32 / 48.5 - 1.0) * 0.05)
                .collect()
        };
        Ok(Self {
            shape,
            query: Tensor::from_vec(fill(16 * 64, 3), (1, 16, 1, 64), cpu)?,
            kv: Linear::new(
                Tensor::from_vec(fill(2048 * 1024, 7), (2048, 1024), cpu)?,
                Some(Tensor::zeros(2048, DType::F32, cpu)?),
            ),
            projection: Linear::new(
                Tensor::from_vec(fill(1024 * 1024, 11), (1024, 1024), cpu)?,
                Some(Tensor::zeros(1024, DType::F32, cpu)?),
            ),
            norm_weight: Tensor::ones(1024, DType::F32, cpu)?,
            norm_bias: Some(Tensor::zeros(1024, DType::F32, cpu)?),
            mlp_up: Linear::new(
                Tensor::from_vec(fill(4096 * 1024, 19), (4096, 1024), cpu)?,
                Some(Tensor::zeros(4096, DType::F32, cpu)?),
            ),
            mlp_down: Linear::new(
                Tensor::from_vec(fill(1024 * 4096, 23), (1024, 4096), cpu)?,
                Some(Tensor::zeros(1024, DType::F32, cpu)?),
            ),
        })
    }

    pub(crate) fn forward_diff(&self, features: &Tensor) -> Result<Tensor> {
        let batch = features.dim(0)?;
        let dim = self.shape.dim;
        let patches = self.shape.patches();
        let kv = self.kv.forward(features)?;
        let k = self.shape.split_heads(&kv.narrow(2, 0, dim)?, patches)?;
        let v = self.shape.split_heads(&kv.narrow(2, dim, dim)?, patches)?;
        let query = self.query.broadcast_as((
            batch,
            self.shape.heads,
            1,
            self.shape.head_dim(),
        ))?;
        let scale = 1.0 / (self.shape.head_dim() as f64).sqrt();
        let logits = query
            .affine(scale, 0.0)?
            .matmul(&k.transpose(2, 3)?.contiguous()?)?;
        let weights = diff_softmax_last_dim(&logits)?;
        let attended = weights
            .matmul(&v)?
            .transpose(1, 2)?
            .reshape((batch, 1, dim))?;
        let pooled = self.projection.forward(&attended)?;
        let normed = diff_layer_norm(
            &pooled,
            Some(&self.norm_weight),
            self.norm_bias.as_ref(),
            1e-6,
        )?;
        let hidden = self.mlp_up.forward(&normed)?.gelu_erf()?;
        let mlp_out = self.mlp_down.forward(&hidden)?;
        (mlp_out + pooled)?.squeeze(1)
    }
}

fn diff_axis_head(axis: &AxisHead, features: &Tensor) -> Result<Tensor> {
    let first = cpu_linear(&axis.first)?;
    let second = cpu_linear(&axis.second)?;
    let output = cpu_linear(&axis.output)?;
    let hidden = first.forward(features)?.gelu_erf()?;
    let hidden = second.forward(&hidden)?.gelu_erf()?;
    diff_sigmoid(&output.forward(&hidden)?)
}

fn diff_xy_normalized(xy: &XyHeads, features: &Tensor) -> Result<Tensor> {
    let normed = diff_layer_norm(features, None, None, 1e-5)?;
    match &xy.head {
        Head::Linear(linear) => cpu_linear(linear)?.forward(&normed)?.clamp(0.0, 1.0),
        Head::Separate(axes) => Tensor::cat(
            &[
                diff_axis_head(&axes[0], &normed)?,
                diff_axis_head(&axes[1], &normed)?,
            ],
            1,
        ),
    }
}

impl ScoringHead {
    pub(crate) fn uses_image_rating(&self) -> bool {
        self.import
            .as_ref()
            .is_some_and(ImportHead::uses_image_rating)
    }

    pub(crate) fn predict_rating_code(&self, embedding: &Tensor) -> Result<Option<u32>> {
        let Some(import) = self.import.as_ref() else {
            return Ok(None);
        };
        if !import.uses_image_rating() {
            return Ok(None);
        }
        let codes = import.rating_indices(embedding, &[None])?;
        Ok(codes.first().copied())
    }

    pub(crate) fn diff_target_cpu(
        &self,
        features: &Tensor,
        head: crate::heatmap::HeatmapHead,
        fixed_rating: Option<u32>,
    ) -> Result<Tensor> {
        use crate::heatmap::HeatmapHead;
        match head {
            HeatmapHead::X | HeatmapHead::Y => {
                let xy_heads = self.xy_heads.as_ref().context("X/Y head is unavailable")?;
                let outputs = diff_xy_normalized(xy_heads, features)?.affine(20.0, -10.0)?;
                let col = usize::from(matches!(head, HeatmapHead::Y));
                outputs.narrow(1, col, 1)?.squeeze(1)
            }
            HeatmapHead::Import | HeatmapHead::Rank => {
                let import = self.import.as_ref().context("import head is unavailable")?;
                let rows = features.dim(0)?;
                let xy_scaled = match &self.xy_heads {
                    Some(xy_heads) => Some(diff_xy_normalized(xy_heads, features)?.affine(2.0, -1.0)?),
                    None => None,
                };
                if !import.rating {
                    if matches!(head, HeatmapHead::Rank) {
                        candle_core::bail!("active import head does not support rank");
                    }
                    let xy = xy_scaled.context("classifier requires X/Y")?;
                    let layers = cpu_linears(&import.layers)?;
                    let logits = dense_logits(&layers, Tensor::cat(&[features, &xy], 1)?)?;
                    return diff_sigmoid(&logits)?.squeeze(1);
                }
                let rating_indices: Vec<u32> = if let Some(code) = fixed_rating {
                    vec![code; rows]
                } else if let Some(classifier) = &import.image_rating {
                    let layers = cpu_linears(classifier)?;
                    dense_logits(&layers, features.detach())?
                        .argmax(1)?
                        .to_vec1::<u32>()?
                } else {
                    vec![4; rows]
                };
                let mut codes = vec![0f32; rows * 5];
                for (row, &col) in rating_indices.iter().enumerate() {
                    codes[row * 5 + col as usize] = 1.0;
                }
                let codes = Tensor::from_vec(codes, (rows, 5), &Device::Cpu)?;
                if let Some(regressor) = &import.regressor {
                    let idx = Tensor::from_vec(rating_indices, rows, &Device::Cpu)?;
                    return match &regressor.kind {
                        RegressorKind::SingleHead(members) => {
                            if matches!(head, HeatmapHead::Rank) {
                                candle_core::bail!("active import head does not support rank");
                            }
                            let xy = xy_scaled.context("single-head import requires X/Y")?;
                            let mut scores = Vec::with_capacity(members.len());
                            for member in members {
                                let rating = cpu_f32(&member.rating_embed)?.embedding(&idx)?.detach();
                                let z = Tensor::cat(&[features, &xy, &codes, &rating], 1)?;
                                let norm = diff_layer_norm(&z, None, None, 1e-5)?;
                                let layers = cpu_linears(&member.layers)?;
                                scores.push(diff_sigmoid(&dense_logits(&layers, norm)?)?);
                            }
                            Tensor::stack(&scores, 0)?
                                .mean(0)?
                                .affine(20.0, -10.0)?
                                .squeeze(1)
                        }
                        RegressorKind::TwoHead { members, .. } => {
                            let mut scores = Vec::with_capacity(members.len());
                            for member in members {
                                let rating = cpu_f32(&member.rating_embed)?.embedding(&idx)?.detach();
                                let z = match &xy_scaled {
                                    Some(xy) => Tensor::cat(&[features, xy, &codes, &rating], 1)?,
                                    None => Tensor::cat(&[features, &codes, &rating], 1)?,
                                };
                                let mut h = diff_layer_norm(&z, None, None, 1e-5)?;
                                for layer in &member.trunk {
                                    h = cpu_linear(layer)?.forward(&h)?.gelu_erf()?;
                                }
                                let rank_logit = cpu_linear(&member.rank_head)?.forward(&h)?;
                                let logit = if matches!(head, HeatmapHead::Rank) {
                                    rank_logit
                                } else {
                                    let meta_in = match &xy_scaled {
                                        Some(xy) => Tensor::cat(&[xy, &rank_logit, &codes], 1)?,
                                        None => Tensor::cat(&[&rank_logit, &codes], 1)?,
                                    };
                                    let meta_normed = diff_layer_norm(&meta_in, None, None, 1e-5)?;
                                    let meta_head = cpu_linears(&member.meta_head)?;
                                    let residual = cpu_linear(&member.import_residual)?;
                                    (dense_logits(&meta_head, meta_normed)? + residual.forward(&h)?)?
                                };
                                scores.push(diff_sigmoid(&logit)?);
                            }
                            Tensor::stack(&scores, 0)?
                                .mean(0)?
                                .affine(20.0, -10.0)?
                                .squeeze(1)
                        }
                    };
                }
                if matches!(head, HeatmapHead::Rank) {
                    candle_core::bail!("active import head does not support rank");
                }
                let xy = xy_scaled.context("classifier requires X/Y")?;
                if let Some(kernel) = &import.kernel {
                    let k = &kernel.spec;
                    let normalize = |part: Tensor| -> Result<Tensor> {
                        let norm = (part.sqr()?.sum_keepdim(1)? + 1e-24)?.sqrt()?;
                        part.broadcast_div(&norm)
                    };
                    let dino = normalize(features.narrow(1, 0, k.dino_dim)?)?;
                    let siglip = normalize(
                        features.narrow(1, k.dino_dim, features.dim(1)? - k.dino_dim)?,
                    )?;
                    let queries = Tensor::cat(
                        &[
                            dino,
                            siglip,
                            xy.affine(k.xy_scale, 0.0)?,
                            codes.affine(k.rating_scale, 0.0)?,
                        ],
                        1,
                    )?;
                    let support_t = cpu_f32(&kernel.support_t)?;
                    let support_norms = cpu_f32(&kernel.support_norms)?;
                    let alpha = cpu_f32(&kernel.alpha)?;
                    let distance = queries
                        .matmul(&support_t)?
                        .affine(-2.0, 0.0)?
                        .broadcast_add(&queries.sqr()?.sum_keepdim(1)?)?
                        .broadcast_add(&support_norms)?
                        .clamp(0.0, f32::MAX)?;
                    let raw = distance.affine(-k.gamma, 0.0)?.exp()?.matmul(&alpha)?;
                    let logits = raw.affine(k.slope, k.prior * k.slope + k.bias)?;
                    return diff_sigmoid(&logits)?.squeeze(1);
                }
                let layers = cpu_linears(&import.layers)?;
                let logits = dense_logits(&layers, Tensor::cat(&[features, &xy, &codes], 1)?)?;
                let logits = if let Some(moe) = &import.moe {
                    let center = cpu_f32(&moe.center)?;
                    let centroids = cpu_f32(&moe.centroids)?;
                    let centered = features.broadcast_sub(&center)?;
                    let norm = (centered.sqr()?.sum_keepdim(1)? + 1e-24)?.sqrt()?;
                    let similarities = centered.broadcast_div(&norm)?.matmul(&centroids)?;
                    let nearest = similarities
                        .detach()
                        .arg_sort_last_dim(false)?
                        .narrow(1, 0, 2)?
                        .contiguous()?;
                    let selected = logits.gather(&nearest, 1)?;
                    match &moe.output {
                        ImportMoeOutput::Stacked { temperature, stack } => {
                            let weights = diff_softmax_last_dim(
                                &similarities
                                    .gather(&nearest, 1)?
                                    .affine(1.0 / temperature, 0.0)?,
                            )?;
                            let logit = selected.mul(&weights)?.sum_keepdim(1)?;
                            let mixture = diff_sigmoid(&logit)?.affine(2.0, -1.0)?;
                            let stack_layers = cpu_linears(stack)?;
                            dense_logits(
                                &stack_layers,
                                Tensor::cat(&[&mixture, features, &codes], 1)?,
                            )?
                        }
                        ImportMoeOutput::Calibrated { slope, bias } => {
                            selected.sum_keepdim(1)?.affine(slope / 2.0, *bias)?
                        }
                    }
                } else {
                    logits
                };
                diff_sigmoid(&logits)?.squeeze(1)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check_rating_gather(device: &Device) -> Result<()> {
        let weights = Tensor::new(&[[1f32, 0.], [0., 1.], [-1., 0.], [0., -1.]], device)?;
        let mut head = ImportHead {
            score_mode: ScoreMode::Classification,
            rating: true,
            image_rating: Some(vec![Linear::new(weights, None)]),
            layers: vec![],
            moe: None,
            kernel: None,
            regressor: None,
            threshold: 0.5,
            band: None,
        };
        let embedding = Tensor::new(
            &[[1f32, 0.], [0., -2.], [0., 2.], [-1., 0.], [0., 1.]],
            device,
        )?;
        let full = head.rating_indices(&embedding, &[None; 5])?;
        assert_eq!(full, [0, 3, 1, 2, 1]);
        let mixed = [
            Some("sensitive"),
            None,
            Some("unknown"),
            None,
            Some("general"),
        ];
        assert_eq!(
            head.rating_indices(&embedding, &mixed)?,
            [1, full[1], 4, full[3], 0]
        );

        // An empty classifier would fail if invoked for supplied ratings.
        head.image_rating = Some(vec![]);
        assert_eq!(
            head.rating_indices(&embedding, &[Some("explicit"); 5])?,
            [3; 5]
        );
        head.image_rating = None;
        assert_eq!(head.rating_indices(&embedding, &mixed)?, [1, 4, 4, 4, 0]);
        Ok(())
    }

    #[test]
    fn missing_rating_gather_matches_full_classifier() -> Result<()> {
        check_rating_gather(&Device::Cpu)?;
        #[cfg(feature = "metal")]
        if !objc2_metal::MTLCopyAllDevices().is_empty() {
            check_rating_gather(&Device::new_metal(0)?)?;
        }
        Ok(())
    }

    #[cfg(feature = "metal")]
    #[test]
    fn metal_fp16_encoders_match_fp32() -> Result<()> {
        if objc2_metal::MTLCopyAllDevices().is_empty() {
            eprintln!("no Metal device available");
            return Ok(());
        }
        let metal = Device::new_metal(0)?;
        let shape = VitShape {
            side: 128,
            dim: 128,
            heads: 2,
            depth: 1,
        };
        let load = |vb: VarBuilder<'_>| -> Result<_> {
            Ok((
                Dino::load(vb.pp("dino"), vb.to_dtype(DType::F32), shape)?,
                Siglip::load(vb.pp("siglip"), shape)?,
            ))
        };

        // Use the real loaders to discover shapes, then fill every parameter
        // deterministically so the two runs share identical source weights.
        let vars = candle_nn::VarMap::new();
        load(VarBuilder::from_varmap(&vars, DType::F32, &Device::Cpu))?;
        let mut weights = std::collections::HashMap::new();
        for (name, var) in vars.data().lock().unwrap().iter() {
            let tensor =
                if (name.contains("norm") && name.ends_with("weight")) || name.contains("gamma_") {
                    Tensor::ones(var.shape(), DType::F32, &metal)?
                } else if name == "dino.rope" {
                    let angles =
                        Tensor::arange(0u32, (shape.patches() * DINO_HEAD_DIM) as u32, &metal)?
                            .to_dtype(DType::F32)?
                            .reshape((shape.patches(), DINO_HEAD_DIM))?
                            .affine(0.01, 0.)?;
                    Tensor::cat(&[angles.sin()?, angles.cos()?], 1)?
                } else {
                    let mut seed = name
                        .bytes()
                        .fold(0u32, |s, b| s.wrapping_mul(31).wrapping_add(b.into()));
                    let data = (0..var.elem_count())
                        .map(|_| {
                            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                            (seed as f32 / u32::MAX as f32 - 0.5) * 0.1
                        })
                        .collect();
                    Tensor::from_vec(data, var.shape(), &metal)?
                };
            weights.insert(name.clone(), tensor);
        }
        let weights = VarBuilder::from_tensors(weights, DType::F32, &metal);
        let pixels = (0..2 * 3 * shape.side * shape.side)
            .map(|i| ((i * 13) % 97) as f32 / 48. - 1.)
            .collect();
        let input = Tensor::from_vec(pixels, (2, 3, shape.side, shape.side), &metal)?;
        let encode = |dtype: EncoderDtype| -> Result<_> {
            let (dino, siglip) = load(weights.to_dtype(dtype.projections()))?;
            for vit in [&dino.vit, &siglip.vit] {
                assert_eq!(vit.patch.weight().dtype(), dtype.projections());
                assert_eq!(vit.blocks[0].qkv.weight().dtype(), dtype.projections());
                assert_eq!(vit.blocks[0].mlp.up.weight().dtype(), dtype.projections());
                assert_eq!(vit.blocks[0].attention_norm.weight().dtype(), DType::F32);
            }
            assert_eq!(siglip.pool.query.dtype(), dtype.projections());
            Ok([dino.encode(&input)?, siglip.encode(&input)?])
        };
        let reference = encode(EncoderDtype::Fp32)?;
        let mixed = encode(EncoderDtype::Fp16)?;
        for (expected, actual) in reference.iter().zip(&mixed) {
            assert_eq!(actual.dtype(), DType::F32);
            assert_eq!(actual.dims(), &[2, shape.dim]);
            let expected = expected.flatten_all()?.to_vec1::<f32>()?;
            let actual = actual.flatten_all()?.to_vec1::<f32>()?;
            assert!(expected.iter().any(|v| v.abs() > 0.01));
            for (&a, &b) in actual.iter().zip(&expected) {
                assert!(a.is_finite() && b.is_finite());
                assert!((a - b).abs() < 0.01, "fp16 {a} vs fp32 {b}");
            }
        }
        Ok(())
    }

    #[cfg(feature = "metal")]
    #[test]
    fn metal_self_attention_matches_cpu() -> Result<()> {
        if objc2_metal::MTLCopyAllDevices().is_empty() {
            eprintln!("no Metal device available");
            return Ok(());
        }
        let metal = Device::new_metal(0)?;
        let shape = VitShape {
            side: 384,
            dim: 128,
            heads: 2,
            depth: 1,
        };
        for tokens in [shape.patches(), shape.patches() + DINO_PREFIX] {
            let dims = (1, shape.heads, tokens, shape.head_dim());
            let tensor = |offset: usize| {
                let data = (0..tokens * shape.dim)
                    .map(|i| ((i * 13 + offset) % 97) as f32 / 48. - 1.)
                    .collect();
                Tensor::from_vec(data, dims, &Device::Cpu)
            };
            let (q, k, v) = (tensor(1)?, tensor(11)?, tensor(31)?);
            let expected = shape.attend(&q, &k, &v)?;
            let actual = shape.attend(
                &q.to_device(&metal)?,
                &k.to_device(&metal)?,
                &v.to_device(&metal)?,
            )?;
            let error = (&actual.to_device(&Device::Cpu)? - expected)?
                .abs()?
                .max_all()?
                .to_scalar::<f32>()?;
            assert!(error < 1e-4, "{tokens} tokens: max error {error}");
        }
        Ok(())
    }

    #[test]
    fn standalone_scores_match_pytorch_without_xy() -> anyhow::Result<()> {
        check_standalone_scores(&Device::Cpu)?;
        #[cfg(feature = "metal")]
        if !objc2_metal::MTLCopyAllDevices().is_empty() {
            check_standalone_scores(&Device::new_metal(0)?)?;
        }
        Ok(())
    }

    fn check_standalone_scores(device: &Device) -> anyhow::Result<()> {
        let arch = Architecture::embedded("0.7")?;
        let data = crate::head::tests::standalone_fixture(&[], 1801, 6)?;
        let (arch, spec) = arch.validate_head(&data)?;
        let head = ScoringHead::load(&data, &arch, spec.as_ref(), device)?;
        head.warm_up(1792, device)?;
        assert!(!head.has_xy());
        let mut embeddings = vec![0f32; 2 * 1792];
        embeddings[0] = 1.;
        embeddings[1792] = -0.5;
        let features = Tensor::from_vec(embeddings, (2, 1792), device)?;
        let scores = head.scores(&features, &[Some("general"), None])?;
        // TwoHeadRegressorEnsemble.eval(), xy_dim=0, rating codes [0, 4].
        // For each output p: mean(p)*20-10 and std(p*20-10, unbiased=False).
        let expected = [
            [-0.7133712769, 0.2165985107, 0.4246997833, 0.9153871536],
            [-0.0309600830, 0.0285220146, -0.5570106506, 0.6693677902],
        ];
        assert_eq!(scores.len(), expected.len());
        for (row, reference) in scores.iter().zip(expected) {
            assert_eq!((row.x, row.y), (None, None));
            let score = row.import.unwrap();
            let actual = [
                score.score,
                score.std.unwrap(),
                score.rank.unwrap(),
                score.rank_std.unwrap(),
            ];
            for (value, target) in actual.into_iter().zip(reference) {
                assert!((value - target).abs() < 1e-6, "{actual:?} vs {reference:?}");
            }
        }
        Ok(())
    }

    #[test]
    fn regression_uses_population_std_in_score_units() -> Result<()> {
        let members = Tensor::new(&[[[0.25f32], [0.5]], [[0.75], [0.25]]], &Device::Cpu)?;
        let scores = ImportRegressor::statistics(&members)?;
        assert_eq!((scores[0].score, scores[0].std), (0., Some(5.)));
        assert_eq!((scores[1].score, scores[1].std), (-2.5, Some(2.5)));
        let single = ImportRegressor::statistics(&members.narrow(0, 0, 1)?)?;
        assert_eq!((single[0].score, single[0].std), (-5., Some(0.)));
        // Adjacent probabilities both round to -8.0 in PyTorch.
        let near = Tensor::new(&[[[0.1f32]], [[0.10000001]]], &Device::Cpu)?;
        assert_eq!(ImportRegressor::statistics(&near)?[0].std, Some(0.));
        Ok(())
    }

    #[test]
    fn regressor_matches_pytorch_with_mixed_ratings() -> Result<()> {
        check_regressor(&Device::Cpu)?;
        #[cfg(feature = "metal")]
        if !objc2_metal::MTLCopyAllDevices().is_empty() {
            check_regressor(&Device::new_metal(0)?)?;
        }
        Ok(())
    }

    fn check_regressor(device: &Device) -> Result<()> {
        let mut members = Vec::new();
        for (scale, bias) in [(0.1f32, -2.0f32), (-0.2, 0.5)] {
            let table = (0..20).map(|i| (i - 8) as f32 * scale).collect();
            let weights = (0..26).map(|i| (i % 7 - 3) as f32 * 0.2).collect();
            members.push(ImportRegressorMember {
                rating_embed: Tensor::from_vec(table, (5, 4), device)?,
                layers: vec![
                    Linear::new(
                        Tensor::from_vec(weights, (2, 13), device)?,
                        Some(Tensor::new(&[0.1f32, -0.3], device)?),
                    ),
                    Linear::new(
                        Tensor::new(&[[1.2f32, -0.8]], device)?,
                        Some(Tensor::new(&[bias], device)?),
                    ),
                ],
            });
        }
        let head = ImportHead {
            score_mode: ScoreMode::Regression,
            rating: true,
            image_rating: Some(vec![Linear::new(
                Tensor::zeros((4, 2), DType::F32, device)?,
                Some(Tensor::new(&[0f32, 0., 1., 0.], device)?),
            )]),
            layers: vec![],
            moe: None,
            kernel: None,
            regressor: Some(ImportRegressor {
                input_norm: BareNorm::new(13, device)?,
                kind: RegressorKind::SingleHead(members),
            }),
            threshold: -1.,
            band: None,
        };
        let embedding = Tensor::new(
            &[[0.5f32, -0.2], [-0.3, 1.1], [0., 0.], [1., 1.], [-0.1, 0.6]],
            device,
        )?;
        let xy = Tensor::new(
            &[[0.1f32, 0.3], [0.5, 0.5], [0.9, 0.2], [1., 0.], [0., 1.]],
            device,
        )?;
        let ratings = [
            Some("general"),
            Some("sensitive"),
            None,
            Some("explicit"),
            Some("unknown"),
        ];
        let scores = head.scores(&embedding, Some(&xy), &ratings)?;
        // ImportRegressorEnsemble.eval() with the same tensors and codes [0, 1, 2, 3, 4].
        let expected = [-1.436164, -0.26150513, 1.7547655, -3.3716564, -1.727129];
        assert_eq!(scores.len(), expected.len());
        for (actual, reference) in scores.iter().zip(expected) {
            assert!(
                (actual.score - reference).abs() < 1e-4,
                "{} vs {reference}",
                actual.score
            );
            assert!(actual.std.unwrap() > 0.);
        }
        Ok(())
    }

    #[test]
    fn two_head_regressor_matches_pytorch_with_mixed_ratings() -> Result<()> {
        check_two_head_regressor(&Device::Cpu)?;
        #[cfg(feature = "metal")]
        if !objc2_metal::MTLCopyAllDevices().is_empty() {
            check_two_head_regressor(&Device::new_metal(0)?)?;
        }
        Ok(())
    }

    fn check_two_head_regressor(device: &Device) -> Result<()> {
        let mut members = Vec::new();
        for (scale, bias) in [(0.1f32, -0.4f32), (-0.15, 0.3)] {
            let table: Vec<f32> = (0..20).map(|i| (i - 8) as f32 * scale).collect();
            let trunk_w: Vec<f32> = (0..26).map(|i| (i % 7 - 3) as f32 * 0.2).collect();
            let meta_w: Vec<f32> = (0..16).map(|i| (i % 5 - 2) as f32 * 0.25).collect();
            members.push(TwoHeadRegressorMember {
                rating_embed: Tensor::from_vec(table, (5, 4), device)?,
                trunk: vec![Linear::new(
                    Tensor::from_vec(trunk_w, (2, 13), device)?,
                    Some(Tensor::new(&[0.1f32, -0.3], device)?),
                )],
                rank_head: Linear::new(
                    Tensor::new(&[[1.1f32, -0.7]], device)?,
                    Some(Tensor::new(&[bias], device)?),
                ),
                meta_head: vec![
                    Linear::new(
                        Tensor::from_vec(meta_w, (2, 8), device)?,
                        Some(Tensor::new(&[0.05f32, -0.1], device)?),
                    ),
                    Linear::new(
                        Tensor::new(&[[0.9f32, -0.6]], device)?,
                        Some(Tensor::new(&[bias * 0.5], device)?),
                    ),
                ],
                import_residual: Linear::new(
                    Tensor::new(&[[-0.4f32, 0.8]], device)?,
                    Some(Tensor::new(&[0.15f32], device)?),
                ),
            });
        }
        let head = ImportHead {
            score_mode: ScoreMode::Regression,
            rating: true,
            image_rating: Some(vec![Linear::new(
                Tensor::zeros((4, 2), DType::F32, device)?,
                Some(Tensor::new(&[0f32, 0., 1., 0.], device)?),
            )]),
            layers: vec![],
            moe: None,
            kernel: None,
            regressor: Some(ImportRegressor {
                input_norm: BareNorm::new(13, device)?,
                kind: RegressorKind::TwoHead {
                    meta_norm: BareNorm::new(8, device)?,
                    members,
                },
            }),
            threshold: 0.,
            band: None,
        };
        assert!(head.has_rank());
        let embedding = Tensor::new(
            &[[0.5f32, -0.2], [-0.3, 1.1], [0., 0.], [1., 1.], [-0.1, 0.6]],
            device,
        )?;
        let xy = Tensor::new(
            &[[0.1f32, 0.3], [0.5, 0.5], [0.9, 0.2], [1., 0.], [0., 1.]],
            device,
        )?;
        let ratings = [
            Some("general"),
            Some("sensitive"),
            None,
            Some("explicit"),
            Some("unknown"),
        ];
        let scores = head.scores(&embedding, Some(&xy), &ratings)?;
        let exp_imp = [6.651192, 6.179018, -1.16115, 0.077719, 2.430164];
        let exp_imp_std = [0.765169, 0.080225, 1.701974, 1.518975, 1.222176];
        let exp_rank = [-1.019486, 2.555864, 4.838373, -1.391235, 1.176543];
        let exp_rank_std = [6.021497, 2.189893, 1.181488, 1.838343, 0.242291];
        for (i, actual) in scores.iter().enumerate() {
            assert!(actual.is_valid(ScoreMode::Regression));
            assert!(
                (actual.score - exp_imp[i]).abs() < 1e-4,
                "imp[{i}]: {}",
                actual.score
            );
            assert!(
                (actual.std.unwrap() - exp_imp_std[i]).abs() < 1e-4,
                "imp_std[{i}]"
            );
            assert!(
                (actual.rank.unwrap() - exp_rank[i]).abs() < 1e-4,
                "rank[{i}]: {}",
                actual.rank.unwrap()
            );
            assert!(
                (actual.rank_std.unwrap() - exp_rank_std[i]).abs() < 1e-4,
                "rank_std[{i}]"
            );
        }
        Ok(())
    }
}
