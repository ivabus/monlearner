import csv
import hashlib
import math
import os
import re
import shutil
import struct
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import datetime
from itertools import chain, count, islice
from pathlib import Path

import torch
from torch import nn

from training_pool import tensor_loader

from images import IMAGE_QUERY, MAX_AXIS, MAX_BYTES, MAX_PIXELS, ImageError, MonbooruError, md5_bytes
from model import FUSION_BLOCKS, checked_head_state, denormalize, load_head, normalize
from train import (
    REPORT_TRAINING_LOSS,
    collect_fusion_embeddings,
    report_training_loss,
    split_groups,
    validate_distinct_paths,
)

KIND = "streaming-import-v1"
DEFAULT_HIDDEN_WIDTHS = (8, 8)
MIN_ADAPTIVE_EPOCHS = 40
VALIDATION_PATIENCE = 12
VALIDATION_MIN_DELTA = 1e-4
DEFAULT_LEARNING_RATE = 1.5e-4
IMPORT_BATCH_SIZE = 32
IMPORT_THRESHOLD = 0.5
IMPORT_MARGIN = 0.05
RATING_ENSEMBLE = "rating-ensemble-v1"
VISUAL_MOE = "visual-moe-v1"
STACKED_VISUAL_MOE = "stacked-visual-moe-v1"
CALIBRATED_VISUAL_MOE = "calibrated-visual-moe-v1"
EMBEDDING_RATING_MLP = "embedding-rating-mlp-v1"
KERNEL_RIDGE_IMPORT = "kernel-ridge-import-v1"
IMPORT_REGRESSOR_ARCH = "xy-style-import-regressor-v1"
TWO_HEAD_REGRESSOR_ARCH = "two-head-import-regressor-v1"
RATINGS = ("general", "sensitive", "questionable", "explicit", "unknown")
IMPORT_DATASET_FIELDS = {"gallery", "image_id", "md5", "sha256", "phash", "label", "rating"}
ENSEMBLE_SIZE = 3
LEGACY_HIDDEN_WIDTHS = (256, 32)
PAGE_SIZE = 100
UNCERTAINTY_PERCENTILE = 0.4
RUNTIME_EMBEDDING_INDEXES = {}


@dataclass(frozen=True)
class ImportImage:
    image_id: int
    gallery: str
    md5: str
    sha256: str
    phash: str
    label: int | None
    rating: int = 4
    coordinates: tuple[float, float] | None = None
    original_limit: str | None = None
    ingested_at: datetime | None = None
    has_train_tag: bool | None = None
    has_train_import_tag: bool | None = None
    has_validation_tag: bool = False


def tagged_coordinates(tags):
    values = {"style": set(), "quality": set()}
    for tag in tags:
        category = tag.get("category")
        if category not in values:
            continue
        try:
            score = float(tag.get("name"))
        except (TypeError, ValueError):
            continue
        if -10 <= score <= 10:
            values[category].add(score)
    style, quality = values.values()
    if len(style) == len(quality) == 1:
        return next(iter(style)), next(iter(quality))
    return None


def original_limit(item):
    size, width, height = (item.get(key) for key in ("file_size", "width", "height"))
    if isinstance(size, int) and size > MAX_BYTES:
        return "Файл изображения больше 64 МиБ."
    if any(isinstance(axis, int) and axis > MAX_AXIS for axis in (width, height)):
        return f"Ширина или высота изображения больше {MAX_AXIS} пикселей."
    if isinstance(width, int) and isinstance(height, int) and width * height > MAX_PIXELS:
        return "Изображение больше 50 мегапикселей."
    return None


def ingestion_time(value):
    if not value:
        return None
    time = datetime.fromisoformat(value)
    return time if time.tzinfo is not None else None


def gallery_images(source, gallery, tag="", label=None, *, order="asc", filter_query="", page_size=PAGE_SIZE,
                   image_filter=IMAGE_QUERY, read_coordinates=False, inbox_after=None):
    source = replace(source, gallery=gallery, galleries=())
    ascending = order == "asc"
    cursor = None
    criteria = f"{image_filter} {tag}" if tag else image_filter
    if filter_query:
        criteria += f" AND ( {filter_query} )"
    while True:
        query = criteria
        if cursor is not None:
            query += f" id:{'>' if ascending else '<'}{cursor}"
        page = source.search(query, sort="id", order=order, limit=page_size)
        if not page:
            return
        for item in page:
            image_id = item["id"]
            if cursor is not None and (image_id <= cursor if ascending else image_id >= cursor):
                raise MonbooruError("monbooru вернул изображения в неверном порядке ID.")
            cursor = image_id
            if item.get("is_missing"):
                continue
            if inbox_after is not None and not item.get("is_inbox"):
                continue
            ingested_at = ingestion_time(item.get("ingested_at")) if label is not None or inbox_after is not None else None
            if inbox_after is not None and (ingested_at is None or ingested_at <= inbox_after):
                continue
            md5 = (item.get("md5") or "").lower()
            sha256 = (item.get("sha256") or "").lower()
            phash = (item.get("phash") or "").lower()
            if not re.fullmatch(r"[0-9a-f]{32}", md5) or not re.fullmatch(r"[0-9a-f]{64}", sha256):
                raise MonbooruError(f"В ответе monbooru отсутствует хеш для {gallery}/{image_id}.")
            tags = item.get("tags", ())
            ratings = {tag.get("name") for tag in tags if tag.get("category") == "rating" and tag.get("name") in RATINGS[:-1]}
            rating = RATINGS.index(next(iter(ratings))) if len(ratings) == 1 else 4
            meta = {tag.get("name") for tag in tags if tag.get("category") == "meta"}
            coordinates = tagged_coordinates(tags) if read_coordinates else None
            limit = original_limit(item) if read_coordinates else None
            yield ImportImage(image_id, gallery, md5, sha256, phash if re.fullmatch(r"[0-9a-f]{16}", phash) else "",
                              label, rating, coordinates, limit, ingested_at,
                              has_train_tag="train" in meta, has_train_import_tag="train_import" in meta,
                              has_validation_tag="validation" in meta)


def training_images(source, *, query="", workers=1, page_size=200):
    selectors = (
        ("default", "meta:no_import", 0),
        ("default", "meta:import -meta:no_import", 1),
        ("streaming", "meta:no_import", 0),
        ("streaming", "meta:import -meta:no_import", 1),
    )

    def collect(selector):
        return list(gallery_images(source, *selector, filter_query=query, page_size=page_size))

    if workers == 1:
        groups = [collect(selector) for selector in selectors]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            groups = list(pool.map(collect, selectors))
    by_md5 = {}
    for row in chain.from_iterable(groups):
        existing = by_md5.setdefault(row.md5, row)
        # A labelled copy may omit a training tag, pHash, or rating present on the other gallery's copy.
        extra = {field: True for field in ("has_train_tag", "has_train_import_tag", "has_validation_tag")
                 if getattr(row, field) and not getattr(existing, field)}
        if not existing.phash and row.phash:
            extra["phash"] = row.phash
        if existing.rating == len(RATINGS) - 1 and row.rating != len(RATINGS) - 1:
            extra["rating"] = row.rating
        if extra:
            by_md5[row.md5] = replace(existing, **extra)
    return list(by_md5.values())


def tagged_validation_images(source):
    # Search independently of import decisions: the tag can be on an unlabelled copy.
    return [row for gallery in ("default", "streaming")
            for row in gallery_images(source, gallery, "meta:validation", page_size=200)]


def default_import_dataset(report, fallback, *, require_binary_labels=True):
    if fallback.is_file():
        with fallback.open(encoding="utf-8-sig", newline="") as stream:
            fallback_valid = IMPORT_DATASET_FIELDS.issubset(next(csv.reader(stream), ()))
        if fallback_valid and (not report.is_file() or fallback.stat().st_mtime_ns >= report.stat().st_mtime_ns):
            return fallback
    if report.is_file():
        with report.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if not IMPORT_DATASET_FIELDS.issubset(reader.fieldnames or ()):
                return fallback if fallback.is_file() else report
            if require_binary_labels and any(
                row.get("score_mode") == "regression" or row["label"] not in ("0", "1") for row in reader
            ):
                return fallback
    return report


def default_arena_dataset(directory):
    candidate = default_import_dataset(
        directory / "import-validation.csv", directory / "import-training.csv", require_binary_labels=False,
    )
    return candidate if candidate.is_file() else None


def read_import_dataset(path):
    if not path.is_file():
        raise ValueError(f"CSV для офлайн-обучения не найден: {path}. Укажите отчёт через --dataset или запустите онлайн-обучение.")
    rows = []
    seen = set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if missing := IMPORT_DATASET_FIELDS - set(reader.fieldnames or ()):
            raise ValueError(f"В отчёте {path} нет столбцов {', '.join(sorted(missing))}. Нужен свежий отчёт train-import.")
        for row in reader:
            gallery = row["gallery"]
            image_id = row["image_id"] or ""
            md5 = (row["md5"] or "").lower()
            sha256 = (row["sha256"] or "").lower()
            phash = (row["phash"] or "").lower()
            label, rating = row["label"], row["rating"]
            meta_train = row.get("meta_train", "")
            meta_train_import = row.get("meta_train_import", "")
            meta_validation = row.get("meta_validation", "")
            if (
                gallery not in ("default", "streaming") or not re.fullmatch(r"[1-9][0-9]{0,18}", image_id)
                or not re.fullmatch(r"[0-9a-f]{32}", md5) or md5 in seen
                or not re.fullmatch(r"[0-9a-f]{64}", sha256)
                or (phash and not re.fullmatch(r"[0-9a-f]{16}", phash))
                or None in row or None in row.values()
                or label not in ("0", "1") or rating not in RATINGS
                or any(value not in ("", "0", "1") for value in (meta_train, meta_train_import, meta_validation))
            ):
                raise ValueError(f"Некорректная строка {reader.line_num} в офлайн-датасете {path}.")
            try:
                ingested_at = ingestion_time(row.get("ingested_at"))
            except ValueError as error:
                raise ValueError(f"Некорректное время загрузки в строке {reader.line_num} датасета {path}.") from error
            seen.add(md5)
            rows.append(ImportImage(int(image_id), gallery, md5, sha256, phash, int(label), RATINGS.index(rating),
                                    ingested_at=ingested_at, has_train_tag=meta_train == "1" if meta_train else None,
                                    has_train_import_tag=meta_train_import == "1" if meta_train_import else None,
                                    has_validation_tag=meta_validation == "1"))
    # Reports are sorted by score. Restore the dataset order before constructing folds and batches.
    return sorted(rows, key=lambda row: (row.gallery, row.label, row.image_id))


def pending_images(source, limit):
    default = replace(source, gallery="default", galleries=())
    rows = []
    seen = set()
    candidates = gallery_images(source, "streaming", "-meta:train -meta:import -meta:no_import", order="desc")
    while batch := list(islice(candidates, 50)):
        query = " OR ".join(f"hash:{digest}" for digest in sorted({row.sha256 for row in batch}))
        in_default = {
            (item.get("sha256") or "").lower()
            for item in default.search(query, sort="id", limit=len(batch))
            if not item.get("is_missing") and item.get("sha256")
        }
        for row in batch:
            if row.sha256 not in in_default and row.md5 not in seen:
                rows.append(row)
                seen.add(row.md5)
                if len(rows) == limit:
                    return rows
    return rows


def import_logits_mlp(input_width, hidden_widths):
    layers = []
    for width in hidden_widths:
        layers.extend((nn.Linear(input_width, width), nn.GELU(), nn.Dropout(0.1)))
        input_width = width
    layers.append(nn.Linear(input_width, 1))
    return nn.Sequential(*layers)


def import_mlp(feature_dim, hidden_widths):
    return import_logits_mlp(feature_dim + 2, hidden_widths).append(nn.Sigmoid())


def build_image_rating(widths, feature_dim):
    layers = []
    for width in widths:
        layers.extend((nn.Linear(feature_dim, width), nn.GELU(), nn.Dropout(.15)))
        feature_dim = width
    layers.append(nn.Linear(feature_dim, len(RATINGS) - 1))
    return nn.Sequential(*layers)


def image_rating_model(saved, encoder_signature, feature_dim):
    if (saved.get("kind") != "monbooru-image-rating-v1"
        or saved.get("encoder_signature") != encoder_signature
        or saved.get("feature_dim") != feature_dim
        or tuple(saved.get("classes", ())) != RATINGS[:-1]):
        raise ValueError("Классификатор rating несовместим с энкодером модели импорта.")
    model = build_image_rating(saved["widths"], feature_dim)
    model.load_state_dict(saved["model"])
    checked_head_state(model.state_dict())
    return model.eval()


@torch.inference_mode()
def visual_ratings(head, inputs, device, *, has_xy=True):
    features = inputs[:, :-2] if has_xy else inputs
    logits = torch.cat([head(batch.to(device)) for batch in features.split(256)]).cpu()
    if not torch.isfinite(logits).all():
        raise ValueError("В логитах визуального классификатора rating есть NaN или Inf.")
    return logits.argmax(dim=1)


class RatingMember(nn.Module):
    def __init__(self, feature_dim, widths):
        super().__init__()
        self.rating = nn.Embedding(len(RATINGS), 4)
        self.head = import_logits_mlp(feature_dim + 2 + len(RATINGS) + 4, widths)

    def forward(self, inputs, ratings):
        codes = nn.functional.one_hot(ratings, len(RATINGS)).to(inputs.dtype)
        return self.head(torch.cat((inputs, codes, self.rating(ratings)), dim=1))


class RatingImportHead(nn.Module):
    xy_dim = 2
    has_rank = False

    def __init__(self):
        super().__init__()
        self.image_rating = None

    @property
    def has_xy(self):
        return self.xy_dim == 2

    def rating_codes(self, inputs, ratings):
        if ratings is None and self.image_rating is not None:
            ratings = self.image_rating(inputs[:, :-2] if self.has_xy else inputs).argmax(dim=1)
        elif ratings is None:
            ratings = torch.full((len(inputs),), len(RATINGS) - 1, dtype=torch.long, device=inputs.device)
        return ratings


class EmbeddingRatingImportHead(RatingImportHead):
    def __init__(self, feature_dim, widths):
        super().__init__()
        self.head = import_logits_mlp(feature_dim + len(RATINGS), widths)

    def forward(self, inputs, ratings=None):
        ratings = self.rating_codes(inputs, ratings)
        codes = nn.functional.one_hot(ratings, len(RATINGS)).to(inputs.dtype)
        return self.head(torch.cat((inputs[:, :-2], codes), dim=1)).sigmoid()


class RatingEnsemble(RatingImportHead):
    def __init__(self, feature_dim, widths, member_count=ENSEMBLE_SIZE, *, calibration=None):
        super().__init__()
        self.members = nn.ModuleList(RatingMember(feature_dim, widths) for _ in range(member_count))
        self.platt = platt_parameters(calibration) if calibration is not None else None

    def mean_logits(self, inputs, ratings=None):
        ratings = self.rating_codes(inputs, ratings)
        return torch.stack([member(inputs, ratings) for member in self.members]).mean(dim=0)

    def forward(self, inputs, ratings=None):
        logits = self.mean_logits(inputs, ratings)
        if self.platt is not None:
            slope, bias = self.platt
            logits = logits * slope + bias
        return logits.sigmoid()


def visual_routes(similarities, neighbors, temperature):
    scores, indices = similarities.topk(neighbors, dim=1)
    return indices, (scores / temperature).softmax(dim=1)


class VisualImportMoE(RatingEnsemble):
    def __init__(self, feature_dim, widths, cluster_count, neighbors, temperature):
        super().__init__(feature_dim, widths, cluster_count)
        self.neighbors = neighbors
        self.temperature = temperature
        self.register_buffer("center", torch.zeros(feature_dim))
        self.register_buffer("centroids", torch.zeros(cluster_count, feature_dim))

    def routing_similarities(self, inputs):
        features = nn.functional.normalize(inputs[:, :-2] - self.center, dim=1)
        return features @ self.centroids.T

    def routes(self, inputs):
        return visual_routes(self.routing_similarities(inputs), self.neighbors, self.temperature)

    def expert_logits(self, inputs, ratings):
        return torch.cat([member(inputs, ratings) for member in self.members], dim=1)

    def mixture_score(self, logits, indices, weights):
        return (logits.gather(1, indices) * weights).sum(dim=1, keepdim=True).sigmoid()

    def forward(self, inputs, ratings=None):
        ratings = self.rating_codes(inputs, ratings)
        indices, weights = self.routes(inputs)
        return self.mixture_score(self.expert_logits(inputs, ratings), indices, weights)

    def stack_signals(self, inputs, ratings):
        similarities = self.routing_similarities(inputs)
        indices, weights = visual_routes(similarities, self.neighbors, self.temperature)
        logits = self.expert_logits(inputs, ratings)
        order = similarities.argsort(dim=1, descending=True, stable=True)
        return torch.cat((self.mixture_score(logits, indices, weights), logits.gather(1, order).sigmoid()), dim=1)


class VisualImportStack(nn.Module):
    def __init__(self, feature_dim, cluster_count, signal_source, use_context, hidden_widths=(32, 32)):
        super().__init__()
        if signal_source not in ("mixture", "experts"):
            raise ValueError("Неизвестный вход итоговой MLP импорта.")
        self.signal_source = signal_source
        self.use_context = use_context
        input_width = 1 if signal_source == "mixture" else cluster_count
        if use_context:
            input_width += feature_dim + len(RATINGS)
        self.head = import_logits_mlp(input_width, hidden_widths)

    def features(self, signals, inputs, ratings):
        selected = signals[:, :1] if self.signal_source == "mixture" else signals[:, 1:]
        selected = selected * 2 - 1
        if not self.use_context:
            return selected
        codes = nn.functional.one_hot(ratings, len(RATINGS)).to(inputs.dtype)
        return torch.cat((selected, inputs[:, :-2], codes), dim=1)

    def forward(self, signals, inputs, ratings):
        return self.head(self.features(signals, inputs, ratings))


class StackedVisualImportMoE(VisualImportMoE):
    def __init__(
        self, feature_dim, widths, cluster_count, neighbors, temperature, signal_source, use_context,
        hidden_widths=(32, 32),
    ):
        super().__init__(feature_dim, widths, cluster_count, neighbors, temperature)
        self.stack = VisualImportStack(feature_dim, cluster_count, signal_source, use_context, hidden_widths)

    def forward(self, inputs, ratings=None):
        ratings = self.rating_codes(inputs, ratings)
        if self.stack.signal_source == "mixture":
            signals = super().forward(inputs, ratings)
        else:
            signals = self.stack_signals(inputs, ratings)
        return self.stack(signals, inputs, ratings).sigmoid()


def platt_parameters(calibration):
    if not isinstance(calibration, dict) or calibration.get("kind", "platt") != "platt":
        raise ValueError("Некорректный формат калибровки Platt.")
    slope = calibration.get("slope")
    bias = calibration.get("bias")
    if (type(slope) not in (int, float) or not math.isfinite(slope) or slope <= 0
            or type(bias) not in (int, float) or not math.isfinite(bias)):
        raise ValueError("Некорректные коэффициенты калибровки Platt.")
    return slope, bias


def platt_probabilities(logits, calibration):
    slope, bias = platt_parameters(calibration)
    return (logits * slope + bias).sigmoid()


def platt_cutoff(probability, calibration):
    logit = torch.tensor(probability, dtype=torch.float64).logit()
    return float(platt_probabilities(logit, calibration))


class CalibratedVisualImportMoE(VisualImportMoE):
    def __init__(self, feature_dim, widths, calibration, **routing):
        super().__init__(feature_dim, widths, **routing)
        self.slope, self.bias = platt_parameters(calibration)

    def forward(self, inputs, ratings=None):
        ratings = self.rating_codes(inputs, ratings)
        nearest = self.routing_similarities(inputs).topk(self.neighbors, dim=1).indices
        top_logits = self.expert_logits(inputs, ratings).gather(1, nearest)
        return (top_logits.mean(dim=1, keepdim=True) * self.slope + self.bias).sigmoid()


def import_kernel_features(inputs, ratings, *, dino_dim, xy_scale, rating_scale):
    return torch.cat((
        nn.functional.normalize(inputs[:, :dino_dim]),
        nn.functional.normalize(inputs[:, dino_dim:-2]),
        inputs[:, -2:] * xy_scale,
        nn.functional.one_hot(ratings, len(RATINGS)).to(inputs.dtype) * rating_scale,
    ), dim=1)


class KernelRidgeImportHead(RatingImportHead):
    def __init__(self, feature_dim, support_count, calibration, *, dino_dim, xy_scale, rating_scale, gamma, prior):
        super().__init__()
        self.feature_options = dict(dino_dim=dino_dim, xy_scale=xy_scale, rating_scale=rating_scale)
        self.gamma, self.prior = gamma, prior
        self.slope, self.bias = platt_parameters(calibration)
        self.register_buffer("support", torch.empty(support_count, feature_dim + 2 + len(RATINGS)))
        self.register_buffer("alpha", torch.empty(support_count))
        self.register_buffer("support_norms", None, persistent=False)
        self.register_load_state_dict_post_hook(self._refresh_after_load)

    def _refresh_after_load(self, module, incompatible_keys):
        self.refresh_support_norms()

    def refresh_support_norms(self):
        self.support_norms = self.support.square().sum(dim=1)

    def mean_logits(self, inputs, ratings=None):
        ratings = self.rating_codes(inputs, ratings)
        vectors = import_kernel_features(inputs, ratings, **self.feature_options)
        if self.support_norms is None:
            self.refresh_support_norms()
        support_norm = self.support_norms
        scores = []
        for batch in vectors.split(256):
            distance = (batch.square().sum(dim=1, keepdim=True) + support_norm - 2 * (batch @ self.support.T))
            scores.append((-self.gamma * distance.clamp_min_(0)).exp_() @ self.alpha + self.prior)
        return torch.cat(scores).unsqueeze(1)

    def forward(self, inputs, ratings=None):
        return (self.mean_logits(inputs, ratings) * self.slope + self.bias).sigmoid()


def is_regression_checkpoint(saved) -> bool:
    return (
        saved.get("score_mode") == "regression"
        or saved.get("import_architecture", saved.get("architecture")) in (IMPORT_REGRESSOR_ARCH, TWO_HEAD_REGRESSOR_ARCH)
    )


def resolve_import_threshold(saved, override=None):
    regression = is_regression_checkpoint(saved)
    threshold = saved.get("threshold") if override is None else override
    if threshold is None:
        return 0.0 if regression else IMPORT_THRESHOLD
    low, high = (-10, 10) if regression else (0, 1)
    if type(threshold) not in (int, float) or not low <= threshold <= high or not math.isfinite(threshold):
        raise ValueError(f"Требуется {low} <= --threshold <= {high}.")
    return float(threshold)


def build_import_regressor(saved, feature_dim):
    if saved.get("import_architecture", saved.get("architecture")) == TWO_HEAD_REGRESSOR_ARCH:
        from import_regressor import (
            DEFAULT_META_WIDTHS, DEFAULT_REGRESSOR_DROPOUT, DEFAULT_REGRESSOR_ENSEMBLE,
            DEFAULT_REGRESSOR_WIDTHS, TwoHeadRegressorEnsemble,
        )

        return TwoHeadRegressorEnsemble(
            feature_dim, saved.get("hidden_widths", DEFAULT_REGRESSOR_WIDTHS),
            saved.get("ensemble_size", DEFAULT_REGRESSOR_ENSEMBLE), saved.get("dropout", DEFAULT_REGRESSOR_DROPOUT),
            meta_widths=tuple(saved.get("meta_widths", DEFAULT_META_WIDTHS)),
            xy_dim=saved.get("xy_dim", 2),
        )
    if saved.get("import_architecture") == IMPORT_REGRESSOR_ARCH:
        from import_regressor import (
            DEFAULT_REGRESSOR_DROPOUT, DEFAULT_REGRESSOR_ENSEMBLE, DEFAULT_REGRESSOR_WIDTHS, ImportRegressorEnsemble,
        )

        return ImportRegressorEnsemble(
            feature_dim, saved.get("hidden_widths", DEFAULT_REGRESSOR_WIDTHS),
            saved.get("ensemble_size", DEFAULT_REGRESSOR_ENSEMBLE), saved.get("dropout", DEFAULT_REGRESSOR_DROPOUT),
        )
    widths = saved.get("hidden_widths", LEGACY_HIDDEN_WIDTHS)
    if saved.get("import_architecture") == RATING_ENSEMBLE:
        head = RatingEnsemble(feature_dim, widths, calibration=saved.get("calibration"))
    elif saved.get("import_architecture") == VISUAL_MOE:
        head = VisualImportMoE(feature_dim, widths, **saved["routing"])
    elif saved.get("import_architecture") == STACKED_VISUAL_MOE:
        head = StackedVisualImportMoE(feature_dim, widths, **saved["routing"], **saved["stack"])
    elif saved.get("import_architecture") == CALIBRATED_VISUAL_MOE:
        head = CalibratedVisualImportMoE(feature_dim, widths, saved["calibration"], **saved["routing"])
    elif saved.get("import_architecture") == EMBEDDING_RATING_MLP:
        head = EmbeddingRatingImportHead(feature_dim, widths)
    elif saved.get("import_architecture") == KERNEL_RIDGE_IMPORT:
        head = KernelRidgeImportHead(feature_dim, len(saved["model"]["alpha"]), saved["calibration"], **saved["kernel"])
    elif "import_architecture" not in saved:
        head = import_mlp(feature_dim, widths)
    else:
        raise ValueError("Неизвестная архитектура модели импорта.")
    return head


def standalone_encoder_signature(saved):
    signature = saved.get("encoder_signature") or saved.get("encoder")
    if not signature:
        raise ValueError("В чекпойнте импорта отсутствует сигнатура энкодера.")
    return signature


def load_import_regressor(saved, encoder):
    feature_dim = encoder.spec.token_dim
    if saved.get("xy_dim", 2) == 0:
        if saved.get("score_model") is not None or saved.get("has_xy", False):
            raise ValueError("Автономная модель импорта несовместима с головой X/Y.")
        if (standalone_encoder_signature(saved) != encoder.signature
                or saved.get("feature_dim", feature_dim) != feature_dim):
            raise ValueError("Чекпойнт импорта несовместим с энкодером.")
    head = build_import_regressor(saved, feature_dim)
    head.load_state_dict(saved["model"])
    if isinstance(head, RatingImportHead) and (classifier := saved.get("image_rating")) is not None:
        head.image_rating = image_rating_model(classifier, encoder.signature, feature_dim)
    return head.eval().to(encoder.device)


def import_features(embeddings, xy):
    if xy is None:
        return embeddings
    return torch.cat((embeddings, xy * 2 - 1), dim=1)


class ImportMapHead(nn.Module):
    def __init__(self, encoder, saved):
        super().__init__()
        self.regressor = load_import_regressor(saved, encoder)
        self.xy_dim = getattr(self.regressor, "xy_dim", 2)
        self.has_xy = self.xy_dim == 2
        self.has_rank = getattr(self.regressor, "has_rank", False)
        if self.has_xy:
            self.score_head, _, self.blocks = load_head(saved["score_model"], encoder)
        else:
            self.score_head = None
            self.blocks = tuple(saved.get("blocks", FUSION_BLOCKS))

    def features(self, embeddings):
        embeddings = embeddings.float()
        if self.score_head is None:
            return embeddings
        return import_features(embeddings, self.score_head(embeddings))

    def forward(self, embeddings, ratings=None, *, detach_rank=True):
        inputs = self.features(embeddings)
        if self.has_rank:
            return self.regressor(inputs, ratings, detach_rank=detach_rank).squeeze(-1)
        return self.regressor(inputs).squeeze(-1)

    def rank_scores(self, embeddings, ratings=None):
        return self.regressor.rank_scores(self.features(embeddings), ratings).squeeze(-1)


def load_import_model(saved, encoder):
    """Load the complete scoring pipeline for raw fusion embeddings."""
    return ImportMapHead(encoder, saved).eval()


def runtime_embeddings(cache, signature, dimensions, rows):
    md5_by_digest = {bytes.fromhex(row.sha256): row.md5 for row in rows}
    features = {}
    vector_format = struct.Struct(f"<{dimensions}f")
    record_size = 32 + vector_format.size
    for device, metal in (("metal", "true"), ("cpu", "false")):
        path = cache / f"runtime-{device}-embeddings.bin"
        if not path.is_file():
            continue
        header = hashlib.sha256(
            f"monlearner:normalized-fusion:1:{signature}:{dimensions}:{metal}".encode()
        ).digest()
        with path.open("rb") as stream:
            if stream.read(32) != header:
                print(f"Пропущен несовместимый кеш рантайма {path.name}.", flush=True)
                continue
            stat = os.fstat(stream.fileno())
            version = (stat.st_dev, stat.st_ino, stat.st_mtime_ns, stat.st_size)
            saved_version, offsets = RUNTIME_EMBEDDING_INDEXES.get(path, (None, None))
            if saved_version != version:
                offsets = {}
                end = 32 + (stat.st_size - 32) // record_size * record_size
                block_size = max(1, (1024 * 1024) // record_size) * record_size
                position = 32
                while position < end and (block := stream.read(min(block_size, end - position))):
                    for start in range(0, len(block) - record_size + 1, record_size):
                        digest = block[start:start + 32]
                        offsets.setdefault(digest, []).append(position + start + 32)
                    position += len(block)
                if path not in RUNTIME_EMBEDDING_INDEXES and len(RUNTIME_EMBEDDING_INDEXES) >= 2:
                    RUNTIME_EMBEDDING_INDEXES.pop(next(iter(RUNTIME_EMBEDDING_INDEXES)))
                RUNTIME_EMBEDDING_INDEXES[path] = (version, offsets)
            for digest, md5 in md5_by_digest.items():
                if md5 in features:
                    continue
                for offset in offsets.get(digest, ()):
                    stream.seek(offset)
                    record = stream.read(vector_format.size)
                    if len(record) != vector_format.size:
                        continue
                    values = torch.tensor(vector_format.unpack(record), dtype=torch.float32)
                    if torch.isfinite(values).all():
                        features[md5] = values
                        break
    return features


def import_inputs(args, rows, encoder, score_model, source, *, use_oof_xy=False):
    score_head = load_head(score_model, encoder)[0] if score_model is not None else None

    def original(row):
        data = source.original(row.image_id, row.gallery)
        if md5_bytes(data) != row.md5:
            raise ImageError("MD5 оригинала отличается от результатов поиска monbooru.")
        return data

    runtime = runtime_embeddings(args.cache, encoder.signature, encoder.spec.token_dim, rows)
    embeddings = collect_fusion_embeddings(
        rows, encoder, args.cache, None, None, args.embed_batch_size, args.workers,
        original=original if source is not None else None, runtime=runtime, cache_only=source is None,
        external=(getattr(args, "monembeddb_url", None), getattr(args, "monembeddb_ssh", None)),
    )
    rows = [row for row in rows if row.md5 in embeddings]
    if not rows:
        raise ValueError("Нет изображений с двумя эмбеддингами.")
    features = torch.stack([embeddings[row.md5] for row in rows]).float()
    if score_head is None:
        return rows, features, None
    with torch.no_grad():
        scores = torch.cat([score_head(batch.to(encoder.device)).cpu() for batch in features.split(256)])
    if not torch.isfinite(scores).all():
        raise ValueError("В прогнозах X/Y есть NaN или Inf.")
    print(f"X/Y пересчитаны для {len(rows)} изображений.", flush=True)
    if use_oof_xy:
        if oof := score_model.get("oof_predictions"):
            covered = [(i, oof[row.md5]) for i, row in enumerate(rows) if row.md5 in oof]
            if covered:
                indices, values = zip(*covered, strict=True)
                scores[list(indices)] = normalize(torch.tensor(values, dtype=scores.dtype))
                print(f"X/Y из обучения вне фолда оценочной модели · {len(covered)} из {len(rows)} изображений.", flush=True)
        elif score_model.get("head"):
            print("Предупреждение: в чекпойнте X/Y нет oof_predictions; используются итоговые прогнозы X/Y.", flush=True)
    coordinates = denormalize(scores)
    if not torch.isfinite(coordinates).all():
        raise ValueError("В координатах X/Y есть NaN или Inf.")
    return rows, import_features(features, scores), coordinates


def import_half_loss(scores, targets, threshold=IMPORT_THRESHOLD):
    signed_distance = (scores - threshold) * (2 * targets - 1)
    return (IMPORT_MARGIN - signed_distance).clamp_min(0).square().mean()


def fit_import_model(inputs, targets, feature_dim, hidden_widths, epochs, seed, device, *, lr=DEFAULT_LEARNING_RATE):
    torch.manual_seed(seed)
    model = import_mlp(feature_dim, hidden_widths).to(device)
    loader = tensor_loader(
        inputs, targets, batch_size=32, shuffle=True, generator=torch.Generator().manual_seed(seed),
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    for _ in range(epochs):
        for features, labels in loader:
            optimizer.zero_grad(set_to_none=True)
            scores = model(features.to(device)).squeeze(-1)
            import_half_loss(scores, labels.to(device)).backward()
            optimizer.step()
    return model.eval()


def import_validation_split(groups, targets, seed):
    if len(groups) < 2:
        return None
    for offset in range(8):
        train, valid = split_groups(groups, .2, seed + offset)
        if all(0 < targets[indices].sum().item() < len(indices) for indices in (train, valid)):
            return train, valid
    return None


def fit_rating_member(
    data, feature_dim, widths, epochs, seed, device, lr, series, validation=None, *,
    weights=None, batch_size=IMPORT_BATCH_SIZE,
):
    torch.manual_seed(seed)
    member = RatingMember(feature_dim, widths).to(device)
    dataset = (*data, weights) if weights is not None else data
    loader = tensor_loader(
        *dataset, batch_size=batch_size, shuffle=True, generator=torch.Generator().manual_seed(seed),
    )
    optimizer = torch.optim.AdamW(member.parameters(), lr=lr)
    if validation is not None:
        valid_features, valid_codes, valid_targets = (tensor.to(device) for tensor in validation)
    best_loss, last_significant_loss = math.inf, math.inf
    best_epoch = 0
    planned_epochs = epochs if epochs is not None else MIN_ADAPTIVE_EPOCHS + VALIDATION_PATIENCE
    for epoch in count(1) if epochs is None else range(1, epochs + 1):
        member.train()
        loss_sum = torch.zeros((), device=device) if REPORT_TRAINING_LOSS and series is not None else None
        for batch, codes, labels, *importance in loader:
            optimizer.zero_grad(set_to_none=True)
            logits = member(batch.to(device), codes.to(device)).squeeze(1)
            loss = nn.functional.binary_cross_entropy_with_logits(
                logits, labels.to(device), weight=importance[0].to(device) if importance else None,
            )
            loss.backward()
            optimizer.step()
            if loss_sum is not None:
                loss_sum.add_(loss.detach(), alpha=len(batch))
        if validation is not None and epoch >= MIN_ADAPTIVE_EPOCHS:
            member.eval()
            with torch.inference_mode():
                logits = member(valid_features, valid_codes).squeeze(1)
                valid_loss = nn.functional.binary_cross_entropy_with_logits(logits, valid_targets).item()
            if not math.isfinite(valid_loss):
                raise ValueError(f"{series}: не удалось получить конечную BCE на валидации.")
            if valid_loss < best_loss:
                best_loss, best_epoch = valid_loss, epoch
            if valid_loss <= last_significant_loss - VALIDATION_MIN_DELTA:
                last_significant_loss = valid_loss
                planned_epochs = epoch + VALIDATION_PATIENCE
        if loss_sum is not None:
            report_training_loss(series, "BCE", epoch, loss_sum.item() / len(loader.dataset), planned_epochs)
        if epoch >= planned_epochs:
            break
    return member, best_epoch if validation is not None else epochs


def fit_ensemble_member(
    data, feature_dim, widths, epochs, seed, device, lr, *, index, stage, tuning=None,
    weights=None, batch_size=IMPORT_BATCH_SIZE,
):
    member_seed = seed + index
    series = f"{stage} · MLP {index + 1}/{ENSEMBLE_SIZE}"
    if tuning is not None:
        train_data, validation = tuning
        _, member_epochs = fit_rating_member(
            train_data, feature_dim, widths, None, member_seed, device, lr,
            f"{series} · подбор эпох", validation, batch_size=batch_size,
        )
    elif isinstance(epochs, (list, tuple)):
        member_epochs = epochs[index]
    else:
        member_epochs = epochs if epochs is not None else MIN_ADAPTIVE_EPOCHS
    # A matrix stores one weight per image and ensemble member. A vector is shared by all members.
    if weights is not None and weights.ndim == 2:
        weights = weights[:, index]
    member, _ = fit_rating_member(
        data, feature_dim, widths, member_epochs, member_seed, device, lr, series, weights=weights, batch_size=batch_size,
    )
    # Missing or ambiguous ratings have no category embedding in serving.
    if not (data[1] == len(RATINGS) - 1).any():
        with torch.no_grad():
            member.rating.weight[-1].zero_()
            member.head[0].weight[:, feature_dim + 2 + len(RATINGS) - 1].zero_()
    return member.eval(), member_epochs


def fit_rating_ensemble(
    inputs, ratings, targets, feature_dim, widths, epochs, seed, device, lr, *, stage="Итоговая модель", tuning=None,
    weights=None, batch_size=IMPORT_BATCH_SIZE,
):
    model = RatingEnsemble(feature_dim, widths)
    data = (inputs, ratings, targets)
    epoch_counts = []
    for index in range(ENSEMBLE_SIZE):
        member, member_epochs = fit_ensemble_member(
            data, feature_dim, widths, epochs, seed, device, lr,
            index=index, stage=stage, tuning=tuning, weights=weights, batch_size=batch_size,
        )
        model.members[index] = member
        epoch_counts.append(member_epochs)
    return model.eval(), epoch_counts


@torch.inference_mode()
def import_scores(model, inputs, device, ratings=None):
    checked_head_state(model.state_dict())
    if isinstance(model, RatingImportHead) and ratings is None and model.image_rating is not None:
        ratings = visual_ratings(model.image_rating, inputs, device, has_xy=model.has_xy)
    if isinstance(model, RatingImportHead) and ratings is not None:
        scores = torch.cat([
            model(batch.to(device), codes.to(device)).squeeze(-1).cpu()
            for batch, codes in zip(inputs.split(256), ratings.split(256), strict=True)
        ])
    else:
        scores = torch.cat([model(batch.to(device)).squeeze(-1).cpu() for batch in inputs.split(256)])
    if not torch.isfinite(scores).all():
        raise ValueError("В прогнозах модели импорта есть NaN или Inf.")
    return scores


def uncertainty_band(scores, targets, threshold):
    scores = scores.double()
    false_negatives = scores[(targets == 1) & (scores < threshold)].sort(descending=True).values
    false_positives = scores[(targets == 0) & (scores >= threshold)].sort().values
    if not len(false_negatives) and not len(false_positives):
        return None
    lower = float(false_negatives[math.ceil(UNCERTAINTY_PERCENTILE * len(false_negatives)) - 1]) if len(false_negatives) else threshold
    upper = float(false_positives[math.ceil(UNCERTAINTY_PERCENTILE * len(false_positives)) - 1]) if len(false_positives) else threshold
    return [lower, upper]


def validation_metrics(scores, targets, threshold):
    positive = scores[targets == 1]
    negative = scores[targets == 0]
    tp = int((positive.double() >= threshold).sum())
    fp = int((negative.double() >= threshold).sum())
    tn = len(negative) - fp
    recall = tp / len(positive) if len(positive) else None
    auc = balanced_accuracy = average_precision = None
    if len(positive):
        order = scores.argsort(descending=True)
        ends = torch.unique_consecutive(scores[order], return_counts=True)[1].cumsum(0)
        true_positives = targets[order].double().cumsum(0)[ends - 1]
        average_precision = float((true_positives / ends * true_positives.diff(
            prepend=true_positives.new_zeros(1),
        )).sum() / len(positive))
    if len(positive) and len(negative):
        ordered = scores.argsort()
        _, counts = torch.unique_consecutive(scores[ordered], return_counts=True)
        average_ranks = (counts.cumsum(0) - (counts - 1) / 2).repeat_interleave(counts)
        rank_sum = float(average_ranks[targets[ordered] == 1].sum())
        auc = (rank_sum - len(positive) * (len(positive) + 1) / 2) / (len(positive) * len(negative))
        balanced_accuracy = (recall + tn / len(negative)) / 2
    return {
        "roc_auc": auc,
        "average_precision": average_precision,
        "bce": float(nn.functional.binary_cross_entropy(scores.double(), targets.double())),
        "mse": float((scores - targets).square().mean()),
        "half_loss": float(import_half_loss(scores, targets, threshold)),
        "accuracy": (tp + tn) / len(targets),
        "balanced_accuracy": balanced_accuracy,
        "precision": tp / (tp + fp) if tp + fp else 0,
        "recall": recall,
        "tp": tp, "fp": fp, "tn": tn, "fn": len(positive) - tp,
    }


def ranking_metrics(scores, targets, budgets=(50, 100)):
    order = scores.argsort(descending=True, stable=True)
    positives = int(targets.sum())
    return {
        str(k): {
            "reviewed": min(k, len(targets)),
            "precision": float(targets[order[:k]].mean()),
            "recall": float(targets[order[:k]].sum()) / positives if positives else None,
        }
        for k in budgets
    }


def print_validation_metrics(label, metrics, threshold):
    details = " · ".join(f"{key} {value:.4g}" if value is not None else f"{key} н/д" for key, value in metrics.items())
    print(f"{label} · порог {threshold:.10g} · {details}", flush=True)


def validate_report_values(*columns):
    for column in columns:
        if column is None:
            continue
        values = column if isinstance(column, torch.Tensor) else torch.as_tensor(column, dtype=torch.float64)
        if not torch.isfinite(values).all():
            raise ValueError("В данных отчёта есть NaN или Inf.")


def write_report(path, rows, scores, coordinates, threshold, *, train_scores=None, fold_numbers=None,
                 validation=None, tag_scores=None):
    validate_report_values(scores, coordinates, threshold, train_scores, tag_scores, (validation or {}).get("uncertainty"))
    fields = ["gallery", "image_id", "md5", "x", "y", "import_score", "recommend_import"]
    labelled = bool(rows) and rows[0].label is not None
    if labelled:
        fields.extend(("label", "label_source"))
    if train_scores is not None:
        fields.extend(("train_import_score", "oof_fold"))
    if validation is not None:
        fields.extend(("sha256", "phash", "rating", "threshold", "uncertain_low", "uncertain_high", "tag_import_score",
                       "ingested_at", "meta_train", "meta_train_import", "meta_validation"))
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            writer = csv.writer(stream)
            writer.writerow(fields)
            for index in scores.argsort(descending=True, stable=True).tolist():
                row = rows[index]
                score = float(scores[index])
                x, y = coordinates[index].tolist()
                record = [row.gallery, row.image_id, row.md5, f"{x:.4f}", f"{y:.4f}", score, int(score >= threshold)]
                if labelled:
                    record.extend((row.label, "tags"))
                if train_scores is not None:
                    record.extend((float(train_scores[index]), fold_numbers[index] if fold_numbers is not None else ""))
                if validation is not None:
                    band = validation.get("uncertainty") or ("", "")
                    ingested_at = row.ingested_at.isoformat() if row.ingested_at is not None else ""
                    meta_train = int(row.has_train_tag) if row.has_train_tag is not None else ""
                    meta_train_import = int(row.has_train_import_tag) if row.has_train_import_tag is not None else ""
                    record.extend((row.sha256, row.phash, RATINGS[row.rating], threshold, *band, float(tag_scores[index]),
                                   ingested_at, meta_train, meta_train_import, int(row.has_validation_tag)))
                writer.writerow(record)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    print(f"CSV · {len(rows)} изображений · {path}", flush=True)


@contextmanager
def validation_artifact(args, write, *data, **options):
    """Prepare the immutable revision, then publish --report only after the checkpoint."""
    directory = args.output.parent / ".import-reports"
    directory.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    if args.report.is_dir():
        raise ValueError(f"Для отчёта указан каталог: {args.report}.")
    with tempfile.TemporaryDirectory(dir=args.report.parent) as work:
        staged = Path(work) / "validation.csv"
        write(staged, *data, **options)
        with staged.open("rb") as stream:
            revision = hashlib.file_digest(stream, "sha256").hexdigest()
        artifact = directory.resolve() / f"{revision}.csv"
        validate_distinct_paths(args.output, artifact)
        if args.report.parent.resolve() / args.report.name != artifact:
            with tempfile.TemporaryDirectory(dir=directory) as destination:
                copy = Path(destination) / "validation.csv"
                shutil.copy(staged, copy)
                copy.replace(artifact)
        yield revision
        staged.replace(args.report)
    print(f"Отчёт ревизии · {revision} · {args.report}", flush=True)


def predict_import(args, encoder, saved, source):
    report = write_report
    if is_regression_checkpoint(saved):
        from import_regressor import write_regression_report

        report = write_regression_report
    threshold = resolve_import_threshold(saved, getattr(args, "threshold", None))
    rows = pending_images(source, args.limit)
    if not rows:
        report(args.report, rows, torch.empty(0), torch.empty(0, 2), threshold)
        print("В streaming нет подходящих кандидатов.", flush=True)
        return
    print(f"Кандидаты из streaming · {len(rows)}", flush=True)
    model = load_import_regressor(saved, encoder)
    rows, inputs, coordinates = import_inputs(args, rows, encoder, saved["score_model"], source)
    ratings = torch.tensor([row.rating for row in rows]) if isinstance(model, RatingImportHead) and model.image_rating is None else None
    if isinstance(model, RatingImportHead) and model.has_rank:
        from import_regressor import _two_head_predictions

        checked_head_state(model.state_dict())
        if ratings is None:
            ratings = visual_ratings(model.image_rating, inputs, encoder.device, has_xy=model.has_xy)
        (scores, _, std), (rank, _, rank_std) = _two_head_predictions(model, inputs, ratings, encoder.device)
        report(args.report, rows, scores, coordinates, threshold, import_std=std, rank_scores=rank, rank_std=rank_std)
    else:
        scores = import_scores(model, inputs, encoder.device, ratings)
        report(args.report, rows, scores, coordinates, threshold)
    recommended = int((scores.double() >= threshold).sum())
    print(f"Рекомендовано к импорту при пороге {threshold:.10g} · {recommended} из {len(rows)}", flush=True)
