import hashlib
import os
import tempfile
from dataclasses import dataclass, replace
from functools import cached_property
from pathlib import Path

import timm
import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F
from torchvision import transforms

ARCHITECTURE = "vit_base_patch16_dinov3.lvd1689m"
REPOSITORY = f"timm/{ARCHITECTURE}"
REVISION = "c6a5fb7d12bbd3cf3b0079253141c3332aaed7da"
IMAGE_SIZE = 224
PATCH_SIZE = 16
BLOCK_COUNT = 12
TOKEN_DIM = 768
LEGACY_BLOCKS = (9, 10, 11, 12)
ALL_BLOCKS = tuple(range(1, BLOCK_COUNT + 1))
FEATURE_DIM = len(LEGACY_BLOCKS) * 2 * TOKEN_DIM
FEATURE_VERSION = "v1"
SCORE_MIN = -10
SCORE_MAX = 10


@dataclass(frozen=True)
class Backbone:
    label: str
    architecture: str
    revision: str
    weight_file: str
    block_count: int
    token_dim: int


@dataclass(frozen=True)
class FusionPreset:
    label: str
    version: str
    image_size: int
    dino_backbone: str
    siglip_architecture: str
    siglip_revision: str
    siglip_weights: str
    siglip_dim: int


DEFAULT_BACKBONE = "base"
FUSION_BACKBONE = "fusion"
FUSION_V03_BACKBONE = "fusion-v03"
FUSION_V03_LARGE_BACKBONE = "fusion-v03-large"
FUSION_BLOCKS = (BLOCK_COUNT,)
V02_ARCHITECTURE = "0.2"
V03_ARCHITECTURE = "0.3"
SEPARATE_MLP_HEAD_KIND = "separate-mlp"
V02_HEAD_KIND = SEPARATE_MLP_HEAD_KIND
DEFAULT_SEPARATE_MLP_WIDTH = 512
LEGACY_SEPARATE_MLP_WIDTH = 1024
DEFAULT_SEPARATE_MLP_DEPTH = 2
DEFAULT_SEPARATE_MLP_DROPOUT = 0.1
FUSION_PRESETS = {
    FUSION_BACKBONE: FusionPreset(
        "DINOv3 ViT-B/16 + SigLIP 2", V02_ARCHITECTURE, IMAGE_SIZE, "base",
        "vit_base_patch16_siglip_224.v2_webli",
        "4c3661e5ac879a276ddc5ddc6d3f0ecc78fd5d82", "siglip2-base-224.safetensors", 768,
    ),
    FUSION_V03_BACKBONE: FusionPreset(
        "DINOv3 ViT-B/16 + SigLIP 2 Large", V03_ARCHITECTURE, 384, "base",
        "vit_large_patch16_siglip_384.v2_webli",
        "62eadefe185d74bd40be43b62d17a135ac417404", "siglip2-large-384.safetensors", 1024,
    ),
}
FUSION_PRESETS[FUSION_V03_LARGE_BACKBONE] = replace(
    FUSION_PRESETS[FUSION_V03_BACKBONE],
    label="DINOv3 ViT-L/16 + SigLIP 2 Large",
    dino_backbone="large",
)
DINO_BACKBONES = {
    "base": Backbone("DINOv3 ViT-B/16", ARCHITECTURE, REVISION, "dinov3.safetensors", BLOCK_COUNT, TOKEN_DIM),
    "large": Backbone(
        "DINOv3 ViT-L/16", "vit_large_patch16_dinov3.lvd1689m",
        "30c1109559f65dea34316b0d4842d35c5771fe11", "dinov3-large.safetensors", 24, 1024,
    ),
}
BACKBONES = {
    **DINO_BACKBONES,
    **{
        name: replace(dino, label=preset.label, token_dim=dino.token_dim + preset.siglip_dim)
        for name, preset in FUSION_PRESETS.items()
        for dino in (DINO_BACKBONES[preset.dino_backbone],)
    },
}


def pick_device(name):
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA недоступна.")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS недоступен.")
    return device


def cached_weights_path(architecture, revision, weight_file, *, local_files_only=False):
    cached = Path(__file__).resolve().parent.parent / ".monlearner" / weight_file
    if cached.is_file():
        return cached
    return Path(hf_hub_download(
        f"timm/{architecture}", "model.safetensors", revision=revision, token=False, local_files_only=local_files_only,
    ))


def weights_path(local_path, backbone=DEFAULT_BACKBONE, *, local_files_only=False):
    if local_path is not None:
        return local_path
    spec = BACKBONES[backbone]
    return cached_weights_path(spec.architecture, spec.revision, spec.weight_file, local_files_only=local_files_only)


class EncoderWeights:
    """Verify cache identity eagerly, materialize timm weights only on a miss."""

    def __init__(self, path):
        self.path = path
        self.revision = checkpoint_file_revision(path)
        with path.open('rb') as stream:
            self.sha256 = hashlib.file_digest(stream, 'sha256').hexdigest()
        self.check_revision()

    def check_revision(self):
        if checkpoint_file_revision(self.path) != self.revision:
            raise OSError(f'Веса энкодера изменились при чтении: {self.path}')

    def load(self, architecture, device, **kwargs):
        self.check_revision()
        model = timm.create_model(architecture, pretrained=False, **kwargs)
        model.load_state_dict(load_file(self.path))
        self.check_revision()
        return model.requires_grad_(False).eval().to(device)


def image_transform(architecture):
    cfg = timm.get_pretrained_cfg(architecture)
    data_config = timm.data.resolve_data_config(pretrained_cfg=cfg.to_dict())
    padding = tuple(round(channel * 255) for channel in data_config["mean"])
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(data_config["mean"], data_config["std"]),
    ])
    return padding, transform


def validate_blocks(blocks, block_count=BLOCK_COUNT):
    if not blocks or any(type(block) is not int or not 1 <= block <= block_count for block in blocks):
        raise ValueError(f"Укажите номера блоков DINOv3 от 1 до {block_count}.")
    if len(set(blocks)) != len(blocks):
        raise ValueError("Каждый блок можно указать только один раз.")
    return tuple(sorted(blocks))


def validate_image_size(size):
    if type(size) is not int or size < PATCH_SIZE or size % PATCH_SIZE:
        raise ValueError(f"Сторона изображения должна быть положительным целым числом, кратным {PATCH_SIZE}.")
    return size


def padded_image(image, side, color):
    # Match Rust's ties-to-even resize and keep extreme aspect ratios visible.
    longest = max(image.size)
    width, height = (max(1, round(length / longest * side)) for length in image.size)
    resized = image.resize((width, height), Image.Resampling.BICUBIC)
    if width == height:
        return resized
    padded = Image.new(image.mode, (side, side), color)
    padded.paste(resized, (round((side - width) / 2), round((side - height) / 2)))
    return padded


class DinoEncoder:
    def __init__(self, weights, device, image_size=IMAGE_SIZE, backbone=DEFAULT_BACKBONE):
        self.device = device
        self.image_size = validate_image_size(image_size)
        self.backbone = backbone
        self.spec = BACKBONES[backbone]
        self.all_blocks = tuple(range(1, self.spec.block_count + 1))
        self.legacy_blocks = self.all_blocks[-len(LEGACY_BLOCKS):]
        self.legacy_dim = len(self.legacy_blocks) * 2 * self.spec.token_dim
        self.weights = EncoderWeights(weights)
        self.weights_sha256 = self.weights.sha256
        self.signature = f"{FEATURE_VERSION}-{timm.__version__}-{self.weights_sha256}"
        if backbone != DEFAULT_BACKBONE:
            self.signature += f"-{backbone}"
        if self.image_size != IMAGE_SIZE:
            self.signature += f"-size{self.image_size}"
        self.padding, self.transform = image_transform(self.spec.architecture)

    @cached_property
    def model(self):
        return self.weights.load(self.spec.architecture, self.device, img_size=self.image_size)

    def prepare(self, image):
        return self.transform(padded_image(image, self.image_size, self.padding))

    @torch.no_grad()
    def encode(self, pixels, blocks=None):
        indices = [block - 1 for block in (self.legacy_blocks if blocks is None else blocks)]
        layers = self.model.forward_intermediates(
            pixels.to(self.device),
            indices=indices,
            return_prefix_tokens=blocks is None,
            norm=True,
            stop_early=True,
            output_fmt="NLC",
            intermediates_only=True,
        )
        if blocks is not None:
            return torch.cat([patches.mean(1) for patches in layers], dim=1)
        # The original MLP expects the CLS and mean patch tokens from each block.
        pooled = [part for patches, prefix in layers for part in (prefix[:, 0], patches.mean(1))]
        return torch.cat(pooled, dim=1)


def fuse_features(dino, siglip):
    return torch.cat((F.layer_norm(dino, (dino.shape[-1],)), F.layer_norm(siglip, (siglip.shape[-1],))), dim=-1)


class FusionEncoder:
    def __init__(self, weights, device, image_size=None, *, backbone=FUSION_BACKBONE, local_files_only=False):
        preset = FUSION_PRESETS[backbone]
        if image_size is None:
            image_size = preset.image_size
        if image_size != preset.image_size:
            raise ValueError(f"Связка {backbone} работает с входом {preset.image_size}×{preset.image_size}.")
        self.device = device
        self.image_size = image_size
        self.backbone = backbone
        self.spec = BACKBONES[backbone]
        self.blocks = (self.spec.block_count,)
        self.siglip_dim = preset.siglip_dim
        self.dino = DinoEncoder(weights, device, image_size, backbone=preset.dino_backbone)
        siglip_weights = cached_weights_path(
            preset.siglip_architecture, preset.siglip_revision, preset.siglip_weights, local_files_only=local_files_only,
        )
        self.siglip_weights = EncoderWeights(siglip_weights)
        sha256 = self.siglip_weights.sha256
        self.siglip_signature = f"siglip2-attention-v1-{timm.__version__}-{sha256}"
        self.siglip_metadata = {
            "model": preset.siglip_architecture, "image_size": image_size,
            "weights_sha256": sha256, "timm_version": timm.__version__,
        }
        self.signature = f"fusion-v1-{self.dino.signature}-{sha256}"
        self.padding, self.transform = image_transform(preset.siglip_architecture)

    @cached_property
    def siglip(self):
        return self.siglip_weights.load(FUSION_PRESETS[self.backbone].siglip_architecture, self.device, num_classes=0)

    def prepare(self, image):
        siglip = padded_image(image, self.image_size, self.padding)
        return torch.stack((self.dino.prepare(image), self.transform(siglip)))

    @torch.no_grad()
    def encode_siglip(self, pixels):
        hidden = self.siglip.forward_features(pixels.to(self.device))
        return self.siglip.forward_head(hidden, pre_logits=True)

    @torch.no_grad()
    def encode(self, pixels, blocks=None):
        if blocks is not None and blocks != self.blocks:
            raise ValueError("Для связки используется последний блок DINOv3.")
        dino = self.dino.encode(pixels[:, 0], self.blocks)
        return fuse_features(dino, self.encode_siglip(pixels[:, 1]))


def checkpoint_settings(saved):
    backbone = saved.get("backbone", DEFAULT_BACKBONE)
    if backbone not in BACKBONES:
        raise ValueError("В чекпойнте указан неизвестный вариант DINOv3.")
    preset = FUSION_PRESETS.get(backbone)
    default_size = preset.image_size if preset is not None else IMAGE_SIZE
    return backbone, validate_image_size(saved.get("image_size", default_size))


def make_encoder(backbone, image_size, device, weights=None, *, local_files_only=False):
    weights = weights_path(weights, backbone, local_files_only=local_files_only)
    if backbone in FUSION_PRESETS:
        return FusionEncoder(weights, device, image_size, backbone=backbone, local_files_only=local_files_only)
    return DinoEncoder(weights, device, image_size, backbone)


def score_head(feature_dim=FEATURE_DIM):
    return nn.Sequential(
        nn.LayerNorm(feature_dim),
        nn.Linear(feature_dim, 512),
        nn.GELU(),
        nn.Dropout(0.1),
        nn.Linear(512, 2),
        nn.Sigmoid(),
    )


def linear_head(feature_dim):
    return nn.Sequential(
        nn.LayerNorm(feature_dim, elementwise_affine=False),
        nn.Linear(feature_dim, 2),
        nn.Hardtanh(0.0, 1.0),
    )


def mlp_axis(feature_dim, hidden_widths, dropout):
    layers = [nn.LayerNorm(feature_dim, elementwise_affine=False)]
    input_width = feature_dim
    for hidden_width in hidden_widths:
        layers.extend((nn.Linear(input_width, hidden_width), nn.GELU(), nn.Dropout(dropout)))
        input_width = hidden_width
    layers.extend((nn.Linear(input_width, 1), nn.Sigmoid()))
    return nn.Sequential(*layers)


class SeparateMLPHead(nn.Module):
    def __init__(
        self, feature_dim, *,
        hidden_width=DEFAULT_SEPARATE_MLP_WIDTH,
        hidden_depth=DEFAULT_SEPARATE_MLP_DEPTH,
        hidden_widths=None,
        dropout=DEFAULT_SEPARATE_MLP_DROPOUT,
    ):
        super().__init__()
        if hidden_widths is None:
            if type(hidden_depth) is not int or hidden_depth < 1:
                raise ValueError("Число скрытых слоёв должно быть положительным целым.")
            hidden_widths = (hidden_width,) * hidden_depth
        if not hidden_widths or any(type(width) is not int or width < 1 for width in hidden_widths):
            raise ValueError("Ширина каждого скрытого слоя должна быть положительным целым.")
        self.x = mlp_axis(feature_dim, hidden_widths, dropout)
        self.y = mlp_axis(feature_dim, hidden_widths, dropout)

    def forward(self, features):
        return torch.cat((self.x(features), self.y(features)), dim=-1)


class SharedTrunkMLPHead(nn.Module):
    """Train the first hidden layer jointly, then export two independent axes."""

    def __init__(self, feature_dim=1792, *, hidden_widths=(512, 512), dropout=DEFAULT_SEPARATE_MLP_DROPOUT):
        super().__init__()
        if len(hidden_widths) < 2:
            raise ValueError("Shared trunk requires a shared layer and at least one private layer.")
        self.hidden_widths = tuple(hidden_widths)
        self.dropout = dropout
        axes = SeparateMLPHead(feature_dim, hidden_widths=hidden_widths, dropout=dropout)
        # LayerNorm, Linear, GELU, Dropout. Sequential slices retain the export keys.
        self.trunk = axes.x[:4]
        self.x, self.y = axes.x[4:], axes.y[4:]

    def forward(self, features):
        shared = self.trunk(features)
        return torch.cat((self.x(shared), self.y(shared)), dim=-1)

    def to_separate_mlp_head(self):
        first = self.trunk[1]
        head = SeparateMLPHead(
            first.in_features, hidden_widths=self.hidden_widths, dropout=self.dropout,
        ).to(first.weight)
        for axis in ("x", "y"):
            getattr(head, axis).load_state_dict(self.trunk.state_dict() | getattr(self, axis).state_dict())
        return head.train(self.training)


def normalize(scores):
    return (scores - SCORE_MIN) / (SCORE_MAX - SCORE_MIN)


def denormalize(scores):
    return scores * (SCORE_MAX - SCORE_MIN) + SCORE_MIN


def checked_head_state(state):
    for name, value in state.items():
        if value.is_floating_point() and not torch.isfinite(value).all():
            raise ValueError(f"В параметрах модели есть NaN или Inf: {name}.")
    return state


def atomic_save(payload, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def checkpoint_file_revision(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_mtime_ns, stat.st_size


def build_score_head(saved, backbone, image_size):
    blocks = saved.get("blocks")
    preset = FUSION_PRESETS.get(backbone)
    spec = BACKBONES[backbone]
    fusion_blocks = (spec.block_count,)
    if preset is not None and (blocks is None or tuple(blocks) != fusion_blocks):
        raise ValueError("Чекпойнт связки должен использовать последний блок DINOv3.")
    version = saved.get("architecture_version")
    if saved.get("head_kind") == SEPARATE_MLP_HEAD_KIND or version in (V02_ARCHITECTURE, V03_ARCHITECTURE):
        if (
            saved.get("head_kind") != SEPARATE_MLP_HEAD_KIND or preset is None
            or version != preset.version or image_size != preset.image_size
        ):
            raise ValueError("Версия чекпойнта раздельной MLP должна соответствовать связке энкодеров.")
        blocks = fusion_blocks
        default_width = LEGACY_SEPARATE_MLP_WIDTH if version == V02_ARCHITECTURE else DEFAULT_SEPARATE_MLP_WIDTH
        head = SeparateMLPHead(
            spec.token_dim,
            hidden_width=saved.get("hidden_width", default_width),
            hidden_depth=saved.get("hidden_depth", DEFAULT_SEPARATE_MLP_DEPTH),
            hidden_widths=saved.get("hidden_widths"),
            dropout=saved.get("dropout", DEFAULT_SEPARATE_MLP_DROPOUT),
        )
    elif blocks is None:
        head = score_head(len(LEGACY_BLOCKS) * 2 * spec.token_dim)
    else:
        blocks = validate_blocks(blocks, spec.block_count)
        head = linear_head(len(blocks) * spec.token_dim)
    return head, blocks


def load_head(saved, encoder):
    if saved["encoder"] != encoder.signature:
        raise ValueError("Чекпойнт обучен с другими весами, разрешением или вариантом энкодера DINOv3.")
    head, blocks = build_score_head(saved, encoder.backbone, encoder.image_size)
    head.load_state_dict(saved["head"])
    checked_head_state(head.state_dict())
    return head.eval().to(encoder.device), saved["axes"], blocks
