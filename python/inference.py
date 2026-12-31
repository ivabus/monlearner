"""Local image processing and model inference over JSON lines on stdin and stdout."""

import argparse
import base64
import binascii
from collections import OrderedDict
from copy import copy
import csv
import hashlib
import heapq
import http.client
import io
import json
import math
import os
import random
import re
import signal
import sys
from contextlib import redirect_stdout
from datetime import UTC, datetime
from functools import cached_property
from itertools import chain, islice
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.nn import functional as F

import monembeddb
from arena_bootstrap import load_bootstrap_model, logits_to_init_elo
from arena_data import ARENA_BOOTSTRAP_FILENAME
from images import MAX_BYTES, ImageError, decode_image, md5_bytes
from import_model import (
    ENSEMBLE_SIZE, KIND, LEGACY_HIDDEN_WIDTHS, RATING_ENSEMBLE, RATINGS, TWO_HEAD_REGRESSOR_ARCH, ImportMapHead,
    KernelRidgeImportHead, import_features, is_regression_checkpoint, resolve_import_threshold, runtime_embeddings,
    standalone_encoder_signature,
)
from import_regressor import (
    DEFAULT_META_WIDTHS, DEFAULT_REGRESSOR_ENSEMBLE, DEFAULT_REGRESSOR_WIDTHS,
    ImportRegressorEnsemble, TwoHeadRegressorEnsemble,
)
from inference_graph import model_graphs
from inference_inspection import activation_view, capture_head, connection_matrix, weight_tensors, weight_views
from model import (
    ALL_BLOCKS, BACKBONES, FEATURE_DIM, FUSION_BLOCKS, FUSION_PRESETS, FUSION_V03_BACKBONE, IMAGE_SIZE, LEGACY_BLOCKS,
    checkpoint_file_revision, checkpoint_settings,
    denormalize, fuse_features, load_head, make_encoder, pick_device,
)
from monembeddb import MonEmbedDBClient
from similar import embedding_pair_page
from train import (
    cached_dino_features, cached_siglip_features, fusion_cache_dir, read_embedding, read_ratings, store_embeddings,
)


EMBEDDING_CACHE_LIMIT = 30_000
MAX_PREDICTION_CACHE = 25_000
MAX_CONCEPT_AXES = 64
MAX_CONCEPT_SAMPLES = 6144
MAX_BLIND_SPOT_SAMPLES = 8192
CONCEPT_SEARCH_BATCH = 1024
MD5 = re.compile(r"[a-f0-9]{32}")
SHA256 = re.compile(r"[a-fA-F0-9]{64}")


def has_runtime_cache(cache):
    return any((cache / f"runtime-{device}-embeddings.bin").is_file() for device in ("metal", "cpu"))


class EmbeddingCache:
    def __init__(self, limit=EMBEDDING_CACHE_LIMIT):
        self.limit = limit
        self._entries = OrderedDict()

    def get(self, signature, md5, sha256=None):
        key = (signature, md5)
        entry = self._entries.get(key)
        if entry is None:
            return None
        vector, stored_sha = entry
        if sha256 and stored_sha != sha256:
            return None
        self._entries.move_to_end(key)
        return vector

    def sha256(self, signature, md5):
        return self._entries.get((signature, md5), (None, None))[1]

    def keys(self, signature):
        return {md5 for key, md5 in self._entries if key == signature}

    def put(self, signature, md5, vector, sha256=None):
        key = (signature, md5)
        self._entries[key] = (vector, sha256)
        self._entries.move_to_end(key)
        while len(self._entries) > self.limit:
            self._entries.popitem(last=False)


class ModelRevisionChanged(RuntimeError):
    pass


def image_bytes(encoded):
    if not isinstance(encoded, str) or len(encoded) > (MAX_BYTES * 4 // 3) + 8:
        raise ImageError("Файл изображения больше 64 МиБ.")
    try:
        raw = base64.b64decode(encoded, validate=True)
    except (ValueError, binascii.Error) as error:
        raise ImageError("Некорректные данные изображения.") from error
    if not raw:
        raise ImageError("Пустой файл изображения.")
    if len(raw) > MAX_BYTES:
        raise ImageError("Файл изображения больше 64 МиБ.")
    return raw


def validate_rows(rows):
    if any(not MD5.fullmatch(row["md5"]) for row in rows):
        raise ValueError("Некорректный MD5.")


def _md5s(keys):
    if keys is None:
        return None
    if not isinstance(keys, list) or any(not isinstance(key, str) or not MD5.fullmatch(key) for key in keys):
        raise ValueError("Некорректный список MD5.")
    return set(keys)


def _cached_keys(directory):
    return {path.stem for path in directory.glob("*.pt") if MD5.fullmatch(path.stem)}


def _info_metrics(metrics):
    """Keep split summaries (including X/Y MAE) without duplicate tag reports or per-image data."""
    if not isinstance(metrics, dict):
        return None

    def summary(values):
        result = {}
        for key, value in values.items():
            if isinstance(value, dict):
                result[key] = summary(value)
            elif value is None or type(value) in (float, int, bool):
                result[key] = None if isinstance(value, float) and not math.isfinite(value) else value
        return result

    values = {key: value for key, value in metrics.items() if isinstance(key, str) and not key.startswith("tag_")}
    # Legacy XY checkpoints stored validation losses directly at the top level.
    if any(type(value) in (float, int, bool) for value in values.values()):
        return {"validation": summary(values)}
    return summary(values)


def _validation_report(model, path):
    digest = model.saved.get("validation_report_sha256")
    if model.kind == "import" and isinstance(digest, str) and SHA256.fullmatch(digest):
        report = path.parent / ".import-reports" / f"{digest}.csv"
        if report.is_file():
            raw = report.read_bytes()
            if hashlib.sha256(raw).hexdigest() != digest:
                raise ValueError("Отчёт не соответствует чекпойнту модели.")
            yield from csv.DictReader(io.StringIO(raw.decode("utf-8-sig")))


def _comparison_data(model, path):
    predictions = dict(model.saved.get("validation_predictions") or {})
    predictions.update(model.saved.get("oof_predictions") or {})
    details = {}
    validation = {key for key, _ in model.saved.get("validation_samples", [])}
    for row in _validation_report(model, path):
        key = row["md5"]
        if key not in predictions and not (row.get("oof_fold") or row.get("meta_validation") == "1"
                                           or key in validation or "oof_fold" not in row):
            continue
        predictions.setdefault(key, float(row["import_score"]))
        details[key] = {"image_id": row.get("image_id"), "gallery": row.get("gallery"),
                        "label": int(row["label"]) if row.get("label") in ("0", "1") else None}
    return predictions, details


def _comparison_metrics(model, scores):
    # Keep the original metric names and qualify nested checkpoint metrics by split.
    metrics = {}

    def flatten(values, prefix=""):
        for key, value in values.items():
            if isinstance(value, dict):
                flatten(value, f"{prefix}{key}_")
            elif value is None or (type(value) in (float, int) and math.isfinite(value)):
                metrics[prefix + key] = value

    flatten(model.saved.get("metrics") or {})
    if model.kind == "import":
        threshold = resolve_import_threshold(model.saved)
        metrics.update(mean_score=math.fsum(scores) / len(scores),
                       recommended_rate=sum(score >= threshold for score in scores) / len(scores))
    else:
        for i, axis in enumerate(("x", "y")):
            metrics[f"mean_{axis}"] = math.fsum(score[i] for score in scores) / len(scores)
    return metrics


def preview(data, size):
    image = decode_image(data)
    image.thumbnail((size, size))
    stream = io.BytesIO()
    image.save(stream, format="JPEG", quality=88)
    return base64.b64encode(stream.getvalue()).decode("ascii")


def _validate_head_tensors(head, kind):
    for tensor in chain(head.parameters(), head.buffers()):
        if tensor.is_floating_point() and not torch.isfinite(tensor).all():
            raise ValueError(f"Пробный прогноз модели {kind} невозможен: в параметрах или буферах есть NaN или Inf.")


def _validate_import_metadata(saved, low, high):
    def valid_score(value):
        return (isinstance(value, (int, float)) and not isinstance(value, bool)
                and low <= value <= high and math.isfinite(value))

    threshold = resolve_import_threshold(saved)
    band = saved.get("uncertainty_band")
    if band is not None:
        if (not isinstance(band, (list, tuple)) or len(band) != 2
                or not all(map(valid_score, band)) or band[0] > band[1]):
            raise ValueError(f"Для uncertainty_band нужны две упорядоченные границы от {low} до {high}.")
        if not band[0] <= threshold <= band[1]:
            raise ValueError("Порог threshold должен находиться внутри uncertainty_band.")


class LoadedModel:
    def __init__(self, path, kind, saved=None, revision=None):
        self.revision = checkpoint_file_revision(path) if revision is None else revision
        self.saved = torch.load(path, map_location="cpu", weights_only=True) if saved is None else saved
        if checkpoint_file_revision(path) != self.revision:
            raise OSError("Чекпойнт изменился при чтении.")
        self.kind = kind
        self.id = hashlib.sha256(":".join(map(str, self.revision)).encode()).hexdigest()[:24]
        if kind == "import":
            if self.saved.get("kind") != KIND:
                raise ValueError("Для рекомендаций нужен чекпойнт, созданный командой train-import.")
            low, high = (-10.0, 10.0) if is_regression_checkpoint(self.saved) else (0.0, 1.0)
            _validate_import_metadata(self.saved, low, high)
        self.score = self.saved if kind == "xy" else self.saved.get("score_model")
        self.has_xy = self.score is not None
        if not self.has_xy:
            architecture = self.saved.get("import_architecture", self.saved.get("architecture"))
            if kind != "import" or architecture != TWO_HEAD_REGRESSOR_ARCH or self.saved.get("xy_dim", 0) != 0:
                raise ValueError("В чекпойнте отсутствует модель X/Y.")
            # Only encoder metadata is shared with the XY path. Import OOF scores are scalars.
            self.score = {
                "encoder": standalone_encoder_signature(self.saved),
                "backbone": self.saved.get("backbone", FUSION_V03_BACKBONE),
                "image_size": self.saved.get("image_size", FUSION_PRESETS[FUSION_V03_BACKBONE].image_size),
                "blocks": tuple(self.saved.get("blocks") or FUSION_BLOCKS),
            }
            self.saved = {**self.saved, **self.score, "import_architecture": architecture, "xy_dim": 0}
        self.backbone, self.size = checkpoint_settings(self.score)
        self.axes = self.score.get("axes", {"x": "X", "y": "Y"}) if self.has_xy else None
        self.encoder = self.head = None
        self.blocks = None if self.has_xy else self.score["blocks"]
        self.predictions = OrderedDict()
        self.prediction_shas = {}
        self.activated_at = datetime.now(UTC).isoformat()

    @cached_property
    def weight_tensors(self):
        return weight_tensors(self.kind, self.saved)

    @cached_property
    def weights(self):
        return {
            "revision": self.id,
            "layers": weight_views(self.weight_tensors),
            "graphs": model_graphs(self.kind, self.saved, self.backbone, self.size),
        }

    def neuron_links(self, head, layer, side, index):
        value = self.weight_tensors.get(head, {}).get(layer)
        if value is None or value.ndim != 2:
            return None
        matrix = connection_matrix(layer, value)
        axis = 0 if side == "output" else 1
        if not 0 <= index < matrix.shape[axis]:
            return None
        return matrix.select(axis, index).tolist()

    def info(self):
        info = {
            "revision": self.id,
            "trained_at": self.saved.get("trained_at"),
            "activated_at": self.activated_at,
            "encoder_name": BACKBONES[self.backbone].label,
            "image_size": self.size,
            "backbone": self.backbone,
            "fusion": self.backbone in FUSION_PRESETS,
            "has_xy": self.has_xy,
            "axes": self.axes,
            "metrics": _info_metrics(self.saved.get("metrics")),
            "oof_available": bool(self.score.get("oof_predictions")),
            "threshold": self.saved.get("threshold"),
            "import_calibrated": bool(self.saved.get("calibration")),
            "import_architecture": self.saved.get("import_architecture"),
            "import_routing": self.saved.get("routing"),
            "import_stack": self.saved.get("stack"),
            "import_expert_widths": self.saved.get("hidden_widths") if self.saved.get("routing") else None,
            "import_ensemble": {
                "members": ENSEMBLE_SIZE, "hidden_widths": self.saved.get("hidden_widths", LEGACY_HIDDEN_WIDTHS),
                "platt": self.saved.get("calibration") is not None,
            } if self.saved.get("import_architecture") == RATING_ENSEMBLE else None,
            "uncertainty": self.saved.get("uncertainty_band"),
            "validation_report_sha256": self.saved.get("validation_report_sha256"),
        }
        if self.kind == "import":
            regression = is_regression_checkpoint(self.saved)
            has_rank = bool(
                self.saved.get("has_rank")
                or self.saved.get("import_architecture") == TWO_HEAD_REGRESSOR_ARCH
            )
            info.update({
                "import_mode": "regression" if regression else "classification",
                "has_rank": has_rank,
                "score_range": list(self.saved.get("score_range") or ([-10.0, 10.0] if regression else [0.0, 1.0])),
                "elo_scale": self.saved.get("elo_scale"),
                "import_regressor": {
                    "members": int(self.saved.get("ensemble_size", DEFAULT_REGRESSOR_ENSEMBLE)),
                    "hidden_widths": list(self.saved.get("hidden_widths", DEFAULT_REGRESSOR_WIDTHS)),
                    "pairwise_weight": self.saved.get("pairwise_weight"),
                    **({"meta_widths": list(self.saved.get("meta_widths", DEFAULT_META_WIDTHS))} if has_rank else {}),
                    **({"objective": self.saved["training_objective"]} if "training_objective" in self.saved else {}),
                } if regression else None,
            })
        return info

    def initialize(self, encoder):
        if self.kind == "xy":
            self.head, self.axes, self.blocks = load_head(self.saved, encoder)
        else:
            self.head = ImportMapHead(encoder, self.saved)
            self.blocks = self.head.blocks
        self.encoder = encoder

    @property
    def fusion(self):
        return self.encoder.backbone in FUSION_PRESETS

    def feature_dir(self, cache):
        return fusion_cache_dir(cache, self.encoder.signature)

    def compute(self, images):
        return self.encoder.encode(torch.stack([self.encoder.prepare(image) for image in images]), self.blocks)

    def evaluate(self, features):
        outputs = self.head(features.to(self.encoder.device))
        if self.kind == "import":
            return outputs.tolist()
        return [{"x": round(x, 2), "y": round(y, 2)} for x, y in denormalize(outputs).tolist()]

    def predict_batch(self, features):
        regressor = getattr(getattr(self, "head", None), "regressor", None)
        if isinstance(regressor, TwoHeadRegressorEnsemble):
            embeddings = features.to(self.encoder.device, dtype=torch.float32)
            if getattr(regressor, "xy_dim", 2) == 0:
                inputs = embeddings
                ratings = regressor.rating_codes(inputs, None)
            else:
                if self.head.score_head is None:
                    raise ValueError("Модель X/Y не загружена.")
                inputs = import_features(embeddings, self.head.score_head(embeddings))
                ratings = None
            imp_members, rank_members = regressor.member_both_scores(inputs, ratings)
            scores = denormalize(imp_members.mean(dim=0)).flatten().tolist()
            stds = denormalize(imp_members).std(dim=0, unbiased=False).flatten().tolist()
            ranks = denormalize(rank_members.mean(dim=0)).flatten().tolist()
            rank_stds = denormalize(rank_members).std(dim=0, unbiased=False).flatten().tolist()
            predictions = [
                {"score": score, "std": std, "rank": rank, "rank_std": rank_std}
                for score, std, rank, rank_std in zip(scores, stds, ranks, rank_stds, strict=True)
            ]
            if ratings is not None:
                threshold = resolve_import_threshold(self.saved)
                band = self.saved.get("uncertainty_band")
                for prediction, code in zip(predictions, ratings.tolist(), strict=True):
                    score = prediction["score"]
                    category = "recommended" if score >= threshold else "rejected"
                    if band is not None and band[0] <= score <= band[1]:
                        category = "uncertain"
                    prediction.update(
                        x=None, y=None, import_score=score, import_std=prediction["std"],
                        recommendation=category, threshold=threshold, uncertainty_band=band, rating=RATINGS[code],
                    )
            return predictions
        if not isinstance(regressor, ImportRegressorEnsemble):
            return self.evaluate(features)
        embeddings = features.to(self.encoder.device, dtype=torch.float32)
        inputs = import_features(embeddings, self.head.score_head(embeddings))
        members = regressor.member_scores(inputs)
        scores = denormalize(members.mean(dim=0)).flatten().tolist()
        stds = denormalize(members).std(dim=0, unbiased=False).flatten().tolist()
        return [{"score": score, "std": std} for score, std in zip(scores, stds, strict=True)]

    @torch.inference_mode()
    def smoke_test(self):
        if self.encoder is None or self.head is None:
            raise ValueError("Для проверки модели нужно инициализировать энкодер и голову.")
        _validate_head_tensors(self.head, self.kind)
        regressor = getattr(self.head, "regressor", None)
        if isinstance(regressor, KernelRidgeImportHead) and len(regressor.alpha) == 0:
            raise ValueError("Для модели RBF нужен непустой набор опорных векторов.")
        try:
            dim = self.encoder.spec.token_dim
            if self.kind == "xy":
                if self.blocks is None:
                    dim = self.encoder.legacy_dim
                elif not self.fusion:
                    dim *= len(self.blocks)
            features = torch.zeros((1, dim), dtype=torch.float32)
            output, = self.evaluate(features)
        except Exception as error:
            raise ValueError(f"Не удалось выполнить пробный прогноз модели {self.kind}: {error}") from error
        if self.kind == "xy":
            if not isinstance(output, dict) or output.keys() != {"x", "y"}:
                raise ValueError("Пробный прогноз X/Y должен содержать оценки x и y.")
            values = output.values()
            low, high = -10.0, 10.0
        else:
            values = (output,)
            low, high = (-10.0, 10.0) if is_regression_checkpoint(self.saved) else (0.0, 1.0)
            if self.kind == "import":
                _validate_import_metadata(self.saved, low, high)
        if not all(isinstance(v, float) and math.isfinite(v) and low <= v <= high for v in values):
            raise ValueError(f"Пробный прогноз модели {self.kind} должен содержать конечные числа от {low} до {high}.")
        return {"ok": True, "sample_output": output}

    def cached(self, rows, cache, *, monembeddb=None, memory=None):
        md5s = {row["md5"] for row in rows}
        # A conflicting digest must never fall through to an MD5-only disk entry.
        conflicts = {row["md5"] for row in rows if row.get("sha256") and row["md5"] in self.predictions
                     and self.prediction_shas.get(row["md5"]) != row["sha256"].lower()}
        if not self.fusion:
            return cached_dino_features(md5s - conflicts, self.encoder, cache, self.blocks)
        signature = self.encoder.signature
        dim = self.encoder.spec.token_dim
        sha_by_md5 = {}
        for row in rows:
            sha = row.get("sha256") or ""
            if SHA256.fullmatch(sha):
                sha_by_md5.setdefault(row["md5"], sha.lower())
        features = {}
        if memory is not None:
            for md5 in md5s:
                vector = memory.get(signature, md5, sha_by_md5.get(md5))
                if vector is not None:
                    features[md5] = vector
                elif md5 in sha_by_md5 and memory.sha256(signature, md5):
                    conflicts.add(md5)
        remaining = md5s - features.keys()
        if not remaining:
            return features
        directory = self.feature_dir(cache)
        for md5 in remaining - conflicts:
            vector = read_embedding(directory / f"{md5}.pt", dim)
            if vector is not None:
                features[md5] = vector
                if memory is not None:
                    memory.put(signature, md5, vector)
        remaining = md5s - features.keys() - conflicts
        if remaining:
            dino = cached_dino_features(remaining, self.encoder.dino, cache, self.blocks)
            if dino:
                for md5, vector in cached_siglip_features(dino, self.encoder, cache).items():
                    fused = fuse_features(dino[md5], vector)
                    features[md5] = fused
                    if memory is not None:
                        memory.put(signature, md5, fused)
        remaining = md5s - features.keys()
        if remaining and monembeddb is not None and monembeddb.enabled:
            remote_rows = [SimpleNamespace(md5=md5, sha256=sha_by_md5.get(md5)) for md5 in remaining]
            for md5, (vector, stored_sha) in monembeddb.fetch(remote_rows, signature, with_sha=True).items():
                features[md5] = vector
                if memory is not None:
                    memory.put(signature, md5, vector, stored_sha)
        remaining = md5s - features.keys()
        if remaining and has_runtime_cache(cache):
            runtime_rows = [
                SimpleNamespace(md5=md5, sha256=sha_by_md5[md5])
                for md5 in remaining if md5 in sha_by_md5
            ]
            if runtime_rows:
                for md5, vector in runtime_embeddings(cache, signature, dim, runtime_rows).items():
                    features[md5] = vector
                    if memory is not None:
                        memory.put(signature, md5, vector, sha_by_md5[md5])
        return features


class ArenaBootstrapModel(LoadedModel):
    def __init__(self, path, revision):
        super().__init__(path, "arena", revision=revision)
        self.path = path

    def initialize(self, encoder):
        for field in ("logit_mean", "logit_std", "elo_center", "elo_scale", "clip_z"):
            value = self.saved.get(field)
            if (type(value) not in (int, float) or not math.isfinite(value)
                    or (field == "logit_std" and value < 0)
                    or (field in ("elo_scale", "clip_z") and value <= 0)):
                raise ValueError(f"Некорректное значение {field} в начальной модели арены.")
        self.score_head, _, self.blocks = load_head(self.score, encoder)
        self.bootstrap_head, _ = load_bootstrap_model(self.saved, encoder)
        _validate_head_tensors(self.score_head, self.kind)
        _validate_head_tensors(self.bootstrap_head, self.kind)
        self.encoder = encoder

    def evaluate(self, features):
        embeddings = features.to(self.encoder.device, dtype=torch.float32)
        inputs = import_features(embeddings, self.score_head(embeddings))
        logits = self.bootstrap_head.mean_logits(inputs).squeeze(1).cpu().double()
        elos = logits_to_init_elo(
            logits, self.saved["logit_mean"], self.saved["logit_std"],
            center=self.saved["elo_center"], scale=self.saved["elo_scale"], clip_z=self.saved["clip_z"],
        )
        if not torch.isfinite(elos).all():
            raise ValueError("Начальная модель арены вернула неконечный рейтинг Elo.")
        return elos.tolist()


def _checkpoint_path(value):
    return Path(value) if value is not None else None


def _env_flag(name):
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes")


class Inference:
    def __init__(self, args):
        self.paths = {
            "xy": _checkpoint_path(getattr(args, "checkpoint", None)),
            "import": _checkpoint_path(getattr(args, "import_checkpoint", None)),
        }
        model_path = self.paths["import"] or self.paths["xy"]
        self.arena_bootstrap_path = (
            getattr(args, "arena_bootstrap", None)
            or (model_path.parent if model_path else args.cache) / ARENA_BOOTSTRAP_FILENAME
        )
        self.arena_bootstrap = None
        self.cache = args.cache
        self.no_cache = getattr(args, "no_cache", False)
        self.disable_text_search = bool(
            getattr(args, "disable_text_search", False) or _env_flag("MONLEARNER_DISABLE_TEXT_SEARCH")
        )
        self.disable_similarity = bool(
            getattr(args, "disable_similarity", False) or _env_flag("MONLEARNER_DISABLE_SIMILARITY")
        )
        self.weights = args.weights
        self.device = pick_device(args.device)
        self.monembeddb = MonEmbedDBClient(
            url=getattr(args, "monembeddb_url", None),
            ssh=getattr(args, "monembeddb_ssh", None),
        )
        self.embeddings = EmbeddingCache()
        self.concept_axes: OrderedDict[str, dict] = OrderedDict()
        self.models = {}
        self.validated_revisions: dict[str, str] = {}
        for kind, path in self.paths.items():
            self.models[kind] = None
            if path is not None and path.is_file():
                try:
                    model = LoadedModel(path, kind)
                    json.dumps(model.info(), allow_nan=False)
                    self.models[kind] = model
                except Exception as error:
                    print(f"Не удалось прочитать {path.name}: {error}", file=sys.stderr)

    def close(self):
        if getattr(self, "monembeddb", None) is not None:
            self.monembeddb.close()

    def info(self):
        xy, imp = self.models["xy"], self.models["import"]
        import_info = imp.info() if imp else None
        return {
            "xy": xy.info() if xy else None, "import": import_info,
            "has_xy": xy is not None, "axes": getattr(xy, "axes", None),
            "checkpoint": self.paths["xy"].name if xy else None, "import_model": import_info,
        }

    def initialize(self, model, *, local_files_only=False, smoke_test=False):
        if model.encoder is None:
            model.initialize(self._encoder_for(model, local_files_only))
        if smoke_test:
            return model.smoke_test()

    def _encoder_for(self, model, local_files_only):
        for loaded in (*self.models.values(), getattr(self, "arena_bootstrap", None)):
            if loaded and loaded.encoder is not None and loaded.encoder.signature == model.score.get("encoder"):
                return loaded.encoder
        other = self.models.get("import" if model.kind == "xy" else "xy")
        same_dino = (
            other is None
            or model.backbone == other.backbone
            or {model.backbone, other.backbone} <= {"base", "fusion", "fusion-v03"}
            or {model.backbone, other.backbone} <= {"large", "fusion-v03-large"}
        )
        weights = self.weights if model.kind == "xy" or same_dino else None
        return make_encoder(model.backbone, model.size, self.device, weights, local_files_only=local_files_only)

    def predict_arena_init(self, request):
        path = Path(request["bootstrap_path"]) if request.get("bootstrap_path") else self.arena_bootstrap_path
        if not path.is_file():
            return {"values": {}, "problem": None}
        rows = request["rows"]
        validate_rows(rows)
        current = getattr(self, "arena_bootstrap", None)
        try:
            revision = checkpoint_file_revision(path)
            if current is not None and current.path == path and current.revision == revision:
                model = current
            else:
                model = ArenaBootstrapModel(path, revision)
        except FileNotFoundError:
            return {"values": {}, "problem": None}
        if model is current:
            return self.predict(model, rows)
        self.initialize(model)
        result = self.predict(model, rows)
        if not result["values"]:
            # An empty request or cache miss still needs a finite Elo before activation.
            model.evaluate(torch.zeros(1, model.encoder.spec.token_dim))
        self.arena_bootstrap = model
        return result

    def predict(self, model, rows, *, use_predictions=True, no_cache=False):
        no_cache = no_cache or getattr(self, "no_cache", False)
        shas = {}
        temporary = set()
        for row in rows:
            if row.get("no_cache"):
                temporary.add(row["md5"])
            if sha := row.get("sha256"):
                if not isinstance(sha, str) or not SHA256.fullmatch(sha):
                    raise ValueError("Некорректный SHA-256.")
                if shas.setdefault(row["md5"], sha.lower()) != sha.lower():
                    raise ValueError("Для одного MD5 указаны разные SHA-256.")
        # Results are keyed by MD5. An opt-out applies to every copy of that image.
        if temporary and not no_cache:
            regular = [row for row in rows if row["md5"] not in temporary]
            samples = [row for row in rows if row["md5"] in temporary]
            result = self._predict_rows(model, regular, shas, use_predictions, no_cache=False)
            fresh = self._predict_rows(model, samples, shas, use_predictions, no_cache=True)
            result["values"].update(fresh["values"])
            result["problem"] = result["problem"] or fresh["problem"]
            return result
        return self._predict_rows(model, rows, shas, use_predictions, no_cache)

    def _predict_rows(self, model, rows, shas, use_predictions, no_cache):
        cache_predictions = use_predictions and not no_cache
        values = {md5: model.predictions[md5] for row in rows if cache_predictions
                  and (md5 := row["md5"]) in model.predictions
                  and (md5 not in shas or model.prediction_shas.get(md5) == shas[md5])}
        missing = [row for row in rows if row["md5"] not in values]
        if not missing:
            return {"values": values, "problem": None}
        self.initialize(model)
        evaluate = model.predict_batch if use_predictions else model.evaluate
        monembeddb = getattr(self, "monembeddb", None)
        memory = getattr(self, "embeddings", None)
        # A requested SHA is not proof of identity for an MD5-only disk hit.
        verified_shas = {}
        if not no_cache and (features := model.cached(missing, self.cache, monembeddb=monembeddb, memory=memory)):
            hashes = list(features)
            for start in range(0, len(hashes), 128):
                batch = hashes[start:start + 128]
                values.update(zip(batch, evaluate(torch.stack([features[md5] for md5 in batch]))))
            if model.fusion and memory is not None:
                for md5 in hashes:
                    if sha := memory.sha256(model.encoder.signature, md5):
                        verified_shas[md5] = sha
        problem = None
        pending = []
        for row in missing:
            if row["md5"] in values or "data" not in row:
                continue
            try:
                raw = image_bytes(row["data"])
                if md5_bytes(raw) != row["md5"]:
                    raise ImageError("MD5 изображения не совпадает с запросом.")
                sha = hashlib.sha256(raw).hexdigest()
                if shas.setdefault(row["md5"], sha) != sha:
                    raise ImageError("SHA-256 изображения не совпадает с запросом.")
                pending.append((row["md5"], sha, decode_image(raw)))
                verified_shas[row["md5"]] = sha
            except ImageError as error:
                problem = problem or str(error)
        batch_size = max(1, min(4, 4 * IMAGE_SIZE ** 2 // model.size ** 2))
        for start in range(0, len(pending), batch_size):
            batch = pending[start:start + batch_size]
            hashes = [md5 for md5, _, _ in batch]
            features = model.compute([image for _, _, image in batch])
            values.update(zip(hashes, evaluate(features)))
            if not no_cache and model.fusion:
                cpu_features = features.cpu()
                if memory is not None:
                    for (md5, sha, _), vector in zip(batch, cpu_features):
                        if torch.isfinite(vector).all():
                            memory.put(model.encoder.signature, md5, vector.clone(), sha)
                try:
                    store_embeddings(model.feature_dir(self.cache), hashes, cpu_features, model.encoder.spec.token_dim)
                except OSError as error:
                    print(f"Не удалось сохранить кеш эмбеддингов: {error}", file=sys.stderr)
        for prediction in values.values():
            if isinstance(prediction, dict) and "import_score" in prediction:
                fields = (prediction[key] for key in ("import_score", "import_std", "rank", "rank_std"))
            else:
                fields = prediction.values() if isinstance(prediction, dict) else (prediction,)
            if not all(map(math.isfinite, fields)):
                raise ValueError("Неконечная оценка модели.")
        if cache_predictions:
            model.predictions.update(values)
            model.prediction_shas.update(verified_shas)
            while len(model.predictions) > MAX_PREDICTION_CACHE:
                md5, _ = model.predictions.popitem(last=False)
                model.prediction_shas.pop(md5, None)
        return {"values": values, "problem": problem}

    def _local_sources(self, signature, *, siglip=False, dim=monembeddb.FUSION_DIM):
        fusion_sources = {signature: (fusion_cache_dir(self.cache, signature), dim)}
        sources = []
        active = None
        if signature == monembeddb.compatible_signature():
            weights = signature.rsplit("-", 1)[-1]
            sources = sorted(self.cache.glob(f"siglip2-attention-v1-*-{weights}"))
            if siglip:
                # The two v0.3 presets share a SigLIP tower but have different DINO widths.
                for model in self.models.values():
                    if model is None or model.backbone not in ("fusion-v03", "fusion-v03-large"):
                        continue
                    other = model.score.get("encoder")
                    if other and other.endswith(f"-{weights}") and other not in fusion_sources:
                        width = BACKBONES[model.backbone].token_dim
                        fusion_sources[other] = (fusion_cache_dir(self.cache, other), width)
        elif not siglip:
            for model in self.models.values():
                if not model or model.backbone != "fusion-v03" or model.score.get("encoder") != signature:
                    continue
                if hasattr(model.encoder, "siglip_signature") and hasattr(model.encoder, "dino"):
                    active = model
                    sources = [self.cache / model.encoder.siglip_signature]
                    break
                # Cold checkpoints identify both training caches without loading either tower.
                if match := re.fullmatch(r"fusion-v1-\w[\w.-]*-(\w+)", signature):
                    sources = sorted(self.cache.glob(f"siglip2-attention-v1-*-{match[1]}"))
        return fusion_sources, sources, active

    def _local_keys(self, fusion_sources, sources, *, siglip=False):
        candidates = set()
        for encoder, (directory, _) in fusion_sources.items():
            candidates.update(self.embeddings.keys(encoder))
            candidates.update(_cached_keys(directory))
        if siglip:
            candidates.update(self.embeddings.keys(monembeddb.SIGLIP_MODEL))
        for source in sources:
            candidates.update(_cached_keys(source))
        return candidates

    def _local_vectors(self, candidates, *, siglip=False, signature=None, dim=monembeddb.FUSION_DIM):
        """Read the embedding cache without loading either vision tower."""
        signature = signature or monembeddb.compatible_signature()
        fusion_sources, sources, active = self._local_sources(signature, siglip=siglip, dim=dim)
        if candidates is None:
            candidates = self._local_keys(fusion_sources, sources, siglip=siglip)
        if active:
            rows = [{"md5": key} for key in candidates]
            validate_rows(rows)
            return active.cached(rows, self.cache, memory=self.embeddings)
        vectors = {}
        for key in candidates:
            if not MD5.fullmatch(key):
                raise ValueError("Некорректный MD5.")
            if siglip:
                vector = self.embeddings.get(monembeddb.SIGLIP_MODEL, key)
                for source in sources:
                    if vector is not None:
                        break
                    vector = read_embedding(source / f"{key}.pt", monembeddb.SIGLIP_DIM)
                    if vector is not None:
                        # Standalone files contain raw attention outputs. Fusion and DB vectors are normalized.
                        vector = F.layer_norm(vector, (vector.shape[-1],))
                        self.embeddings.put(monembeddb.SIGLIP_MODEL, key, vector)
                if vector is not None:
                    vectors[key] = vector
                    continue
            for encoder, (directory, width) in fusion_sources.items():
                vector = self.embeddings.get(encoder, key)
                if vector is None:
                    vector = read_embedding(directory / f"{key}.pt", width)
                    if vector is not None:
                        self.embeddings.put(encoder, key, vector)
                if vector is not None:
                    vectors[key] = vector[-monembeddb.SIGLIP_DIM:] if siglip else vector
                    break
        # Training can leave the two towers in separate caches without a fused .pt file.
        if not siglip and sources and (remaining := candidates - vectors.keys()):
            dino = SimpleNamespace(signature=signature.removeprefix("fusion-v1-").rsplit("-", 1)[0],
                                   spec=BACKBONES["base"], all_blocks=ALL_BLOCKS,
                                   legacy_blocks=LEGACY_BLOCKS, legacy_dim=FEATURE_DIM)
            features = cached_dino_features(remaining, dino, self.cache, FUSION_BLOCKS)
            if signature == monembeddb.compatible_signature():
                for key, vector in self._local_vectors(features.keys(), siglip=True).items():
                    dino_vector = features[key]
                    vectors[key] = torch.cat((F.layer_norm(dino_vector, (dino_vector.shape[-1],)), vector))
                    self.embeddings.put(signature, key, vectors[key])
                return vectors
            for key, dino_vector in features.items():
                for source in sources:
                    vector = read_embedding(source / f"{key}.pt", monembeddb.SIGLIP_DIM)
                    if vector is not None:
                        vectors[key] = fuse_features(dino_vector, vector)
                        self.embeddings.put(signature, key, vectors[key])
                        break
        return vectors

    def neighbors(self, request):
        if getattr(self, "disable_similarity", False):
            return {"available": False, "problem": "Поиск похожих отключён на сервере.", "results": []}
        query = request["md5"]
        validate_rows([request])
        model = request.get("model", "fusion")
        if model not in ("fusion", monembeddb.SIGLIP_MODEL):
            raise ValueError("Неизвестная модель поиска.")
        candidates = _md5s(request.get("candidate_md5s"))
        excluded = _md5s(request.get("exclude_md5s")) or set()
        top_k = max(1, min(200, int(request.get("top_k", 8))))
        if self.monembeddb.ready:
            try:
                response = monembeddb.search_similar(
                    self.monembeddb, md5=query, model=model, top_k=top_k,
                    candidate_md5s=request.get("candidate_md5s"), exclude_md5s=request.get("exclude_md5s"),
                )
                results = [row for row in response["results"] if row["md5"] != query and row["md5"] not in excluded
                           and (candidates is None or row["md5"] in candidates)]
                return {"available": True, "problem": None, "results": results[:top_k]}
            except (OSError, ValueError, http.client.HTTPException) as error:
                print(f"MonEmbedDB · {error}", file=sys.stderr)
        keys = None if candidates is None else (candidates - excluded) | {query}
        signature = monembeddb.compatible_signature()
        vectors = self._local_vectors(keys, siglip=model == monembeddb.SIGLIP_MODEL)
        if query not in vectors and model == "fusion":
            for loaded in self.models.values():
                if loaded is None or loaded.backbone not in FUSION_PRESETS:
                    continue
                other = loaded.score.get("encoder")
                if not other or other == signature:
                    continue
                signature = other
                vectors = self._local_vectors(keys, signature=signature, dim=BACKBONES[loaded.backbone].token_dim)
                if query in vectors:
                    break
        target = vectors.pop(query, None)
        if target is None or not torch.isfinite(target).all() or not target.norm():
            return {"available": False, "problem": "Нет эмбеддинга исходного изображения.", "results": []}
        results = self._cosine_results(target, vectors, top_k, excluded)
        for row in results:
            row["sha256"] = self.embeddings.sha256(signature, row["md5"]) or None
        return {"available": True, "problem": None, "results": results}

    @staticmethod
    def _cosine_results(target, vectors, top_k, excluded=()):
        keys = sorted(vectors.keys() - excluded)
        scores = []
        for start in range(0, len(keys), 1024):
            batch = keys[start:start + 1024]
            features = torch.stack([vectors[key] for key in batch]).float()
            values = F.cosine_similarity(features, target.float()).clamp(-1, 1)
            values.masked_fill_(values >= 1 - 1e-6, 1)
            usable = (features.norm(dim=1) > 0) & torch.isfinite(values)
            scores.extend((score, key) for key, score, valid in zip(batch, values.tolist(), usable.tolist()) if valid)
        scores.sort(key=lambda item: (-item[0], item[1]))
        return [{"md5": key, "similarity": score} for score, key in scores[:top_k]]

    def _concept_vectors(self, model, ordered_keys, max_samples):
        """Read in sample order, continuing past cache misses only until the sample is full."""
        signature = model.score["encoder"]
        remaining = iter(ordered_keys)
        vectors = {}
        while len(vectors) < max_samples:
            batch = list(islice(remaining, min(max_samples, monembeddb.BATCH_SIZE)))
            if not batch:
                break
            requested = set(batch)
            found = self._local_vectors(requested, signature=signature)
            if self.monembeddb.ready and signature == monembeddb.compatible_signature():
                missing = requested - found.keys()
                rows = [SimpleNamespace(md5=key) for key in sorted(missing)]
                remote = self.monembeddb.fetch(rows, signature, with_sha=True) if rows else {}
                for key, (vector, sha) in remote.items():
                    if key in missing:
                        self.embeddings.put(signature, key, vector, sha)
                        found[key] = vector
            for key in batch:
                if key in found:
                    vectors[key] = found[key]
                    if len(vectors) == max_samples:
                        break
        return vectors

    def _cache_concept_axes(self, model, axis, axes, steering):
        for item in axes:
            vector = steering.get(item["axis_id"])
            vec_hash = item["axis_id"].rsplit("-", 1)[-1]
            axis_id = f"{model.id}:{axis}:{item['index']}:{vec_hash}"
            item["axis_id"] = axis_id
            self.concept_axes.pop(axis_id, None)
            item["steerable"] = (vector is not None and vector.shape == (monembeddb.FUSION_DIM,)
                                 and bool(torch.isfinite(vector).all()) and bool(vector.norm()))
            if item["steerable"]:
                self.concept_axes[axis_id] = {"w": vector.detach().cpu().float().clone(),
                                              "signature": model.score["encoder"]}
        while len(self.concept_axes) > MAX_CONCEPT_AXES:
            self.concept_axes.popitem(last=False)

    def _concept_blind_spots(self, model, axis, vectors, phashes, artists, ratings, ratings_path=None,
                             *, candidates=None, max_samples=MAX_BLIND_SPOT_SAMPLES):
        import concepts

        predictions = model.saved.get("oof_rank_predictions" if axis == "rank" else "oof_predictions") or {}
        eligible = predictions.keys() & (vectors.keys() if candidates is None else candidates)
        if len(eligible) < 2:
            return []
        targets = {}
        if model.kind == "import":
            # The report can also contain final-model training scores. Never treat those as OOF.
            field = "target_score" if is_regression_checkpoint(model.saved) else "label"
            for row in _validation_report(model, self.paths["import"]):
                key = row["md5"]
                if key in eligible and row.get(field):
                    targets[key] = float(row[field])
        else:
            def project(x, y):
                if axis == "x-y":
                    return x - y
                return x if axis == "x" else y

            predictions = {key: project(*predictions[key]) for key in eligible}
            root = self.paths["xy"].parent
            import_root = self.paths["import"].parent if self.paths["import"] else root
            directories = (root.parent / "monscorer", import_root, root / ".monlearner", root)
            paths = [Path(ratings_path)] if ratings_path else []
            paths.extend(directory / "ratings.csv" for directory in directories)
            for path in paths:
                if path.is_file():
                    rows = read_ratings(path)
                    targets = {row.md5: project(row.x, row.y) for row in rows if row.md5 in eligible}
                    phashes = {**phashes, **{row.md5: row.phash for row in rows if row.phash and row.md5 in eligible}}
                    break
            for key in predictions.keys() & ratings.keys():
                value = ratings[key]
                if isinstance(value, dict) and "x" in value and "y" in value:
                    targets[key] = project(value["x"], value["y"])
                elif isinstance(value, (tuple, list)) and len(value) == 2:
                    targets[key] = project(*value)
        keys = sorted(eligible & targets.keys())
        if len(keys) < 2:
            return []
        # A small OOF set can be absent from the gallery sample. Select aligned
        # rows independently before reading any additional embeddings.
        if len(keys) > max_samples:
            keys = random.Random(concepts.SEED).sample(keys, max_samples)
        missing = [key for key in keys if key not in vectors]
        if missing:
            vectors = {**vectors, **self._concept_vectors(model, missing, len(missing))}
            keys = [key for key in keys if key in vectors]
            if len(keys) < 2:
                return []
        return concepts.discover_blind_spots(
            torch.stack([vectors[key] for key in keys]), keys, [targets[key] for key in keys],
            [predictions[key] for key in keys], phashes=phashes, artists_by_md5=artists,
        )

    @torch.no_grad()
    def _concept_ratings(self, head, vectors, keys, ratings):
        codes = [ratings.get(key, "unknown") for key in keys]
        if any(r not in RATINGS and not (type(r) is int and 0 <= r < len(RATINGS)) for r in codes):
            raise ValueError("Некорректный рейтинг изображения.")
        if head.image_rating is not None:
            missing = [i for i, key in enumerate(keys) if key not in ratings]
            for start in range(0, len(missing), 256):
                batch = missing[start:start + 256]
                features = torch.stack([vectors[keys[i]] for i in batch]).to(self.device, dtype=torch.float32)
                predicted = head.image_rating(features).argmax(dim=1).tolist()
                for i, code in zip(batch, predicted, strict=True):
                    codes[i] = code
        return codes

    @torch.inference_mode(False)
    def discover_concepts(self, request):
        kind = request["head"]
        axis = request.get("axis", kind)
        if kind == "rank":
            kind = "import"
        model = self.models.get(kind)
        result = {"available": False, "problem": None, "head": kind, "axis": axis,
                  "revision": model.id if model else None, "analyzed": 0, "global_r2": None,
                  "mean_grad_cosine": None, "effective_rank": None, "encoder_share": {"dino": 0, "siglip": 0},
                  "axes": [], "blind_spots": []}
        try:
            import concepts

            if axis not in ("x", "y", "x-y", "import", "rank") or (kind == "import") != (axis in ("import", "rank")):
                raise ValueError("Ось не соответствует модели.")
            if model is None:
                raise ValueError("Чекпойнт модели отсутствует.")
            if model.backbone != "fusion-v03":
                raise ValueError("Для анализа концепций нужна модель fusion-v03.")
            candidates = _md5s(request.get("candidate_md5s"))
            limit = request.get("max_samples", max(MAX_CONCEPT_SAMPLES, MAX_BLIND_SPOT_SAMPLES))
            if type(limit) is not int or limit < 2:
                raise ValueError("Для анализа нужны как минимум два изображения.")
            max_samples = min(limit, MAX_CONCEPT_SAMPLES)
            n_axes = max(1, min(20, int(request.get("n_axes", 12))))
            tags = request.get("tags_by_md5") or {}
            artists = request.get("artists_by_md5") or {}
            ratings = request.get("ratings_by_md5") or {}
            if not all(isinstance(metadata, dict) for metadata in (tags, artists, ratings)):
                raise ValueError("Для метаданных изображений нужны словари по MD5.")
            samples = "training_samples" if kind == "import" else "xy_training_samples"
            phashes = dict(model.saved.get(samples) or [])
            phashes.update(model.saved.get("validation_samples") or [])
            if candidates is None:
                # Enumerate local keys without materializing their vectors. The
                # batch endpoint itself cannot enumerate the remote gallery.
                fusion_sources, sources, _ = self._local_sources(model.score["encoder"])
                candidates = self._local_keys(fusion_sources, sources)
                if self.monembeddb.ready and model.score["encoder"] == monembeddb.compatible_signature():
                    candidates.update(_md5s(request.get("gallery_md5s")) or ())
                    for metadata in (phashes, model.saved.get("oof_predictions") or {}, tags, artists, ratings):
                        candidates.update(key for key in metadata if MD5.fullmatch(key))
            # Content hashes give a stable order shared with maps.ts regardless
            # of gallery scan order. Keep explicit ratings within the allowlist.
            ordered = sorted(candidates, key=lambda key: (key not in ratings, key)) if ratings else sorted(candidates)
            vectors = self._concept_vectors(model, ordered, max_samples)
            if len(vectors) < 2:
                raise ValueError("Для анализа нужны эмбеддинги как минимум двух изображений.")
            keys = sorted(vectors)
            # Cached fusion features only need the prediction modules, even if tower weights are offline.
            if model.head is None:
                model = copy(model)
                model.initialize(self._feature_encoder(model))
            head = model.head
            options = {}
            if kind == "import":
                head = model.head.regressor
                if not hasattr(head, "members"):
                    raise ValueError("Для анализа импорта нужна ансамблевая модель.")
                options["xy_head"] = getattr(model.head, "score_head", None)
                if ratings:
                    options["ratings"] = self._concept_ratings(head, vectors, keys, ratings)
            report, steering = concepts.discover_concepts(
                head, vectors, keys, axis=axis, n_axes=n_axes, max_samples=max_samples,
                artists_by_md5=artists, tags_by_md5=tags, phashes=phashes, device=self.device, revision=model.id,
                **options,
            )
            try:
                report["blind_spots"] = self._concept_blind_spots(
                    model, axis, vectors, phashes, artists, ratings, request.get("ratings_path"),
                    candidates=candidates if len(vectors) == max_samples else None,
                    max_samples=min(limit, MAX_BLIND_SPOT_SAMPLES),
                )
            except (MemoryError, OSError, RuntimeError, ValueError, csv.Error) as error:
                # Optional OOF analysis must not discard the axes already computed.
                print(f"Не удалось проверить ошибки OOF: {error}", file=sys.stderr)
                report["blind_spots"] = []
            self._cache_concept_axes(model, axis, report["axes"], steering)
            return report
        except (ImportError, OSError, RuntimeError, ValueError) as error:
            return {**result, "problem": str(error)}

    @torch.inference_mode(False)
    def patch_heatmap(self, request):
        import concepts

        head = request["head"]
        if head not in ("x", "y", "import", "rank"):
            raise ValueError("Неизвестная ось тепловой карты.")
        subpixel = request.get("subpixel", 2)
        if type(subpixel) is not int or subpixel not in (1, 2):
            raise ValueError("Некорректное разрешение тепловой карты.")
        use_import = head in ("import", "rank")
        model = self.models["import" if use_import else "xy"]
        if not use_import and model is None:
            raise ValueError("Модель X/Y не загружена.")
        revision = model.id if model else None
        try:
            if "expected_revision" in request and request["expected_revision"] != revision:
                raise ValueError("Модель обновилась — пересчитайте оценку изображения")
            if model is None:
                raise ValueError("Чекпойнт модели отсутствует.")
            if model.backbone != "fusion-v03":
                raise ValueError("Для тепловой карты нужна модель fusion-v03.")
            raw = image_bytes(request["data"])
            self.initialize(model)
            if head == "rank" and not hasattr(model.head.regressor, "rank_scores"):
                raise ValueError("Активная модель импорта не поддерживает ось Rank.")
            # The heatmap helper runs decode_image on these bytes before preparing either tower.
            result = concepts.compute_patch_heatmap(
                model.encoder, model.head.regressor if use_import else model.head, raw,
                head_kind=head, xy_head=getattr(model.head, "score_head", None) if use_import else None,
                device=self.device, subpixel=subpixel, rating=request.get("rating"),
            )
            return {**result, "model_revision": revision}
        except ImageError:
            raise
        except (OSError, RuntimeError, ValueError) as error:
            return {"available": False, "problem": str(error), "head": head, "model_revision": revision,
                    "grid_rows": 0, "grid_cols": 0,
                    "combined": [], "dino_share": 0., "siglip_share": 0., "content_box": [0., 0., 1., 1.]}

    def _local_concept_hits(self, target, signature, candidates, top_k):
        if candidates is None:
            fusion_sources, sources, _ = self._local_sources(signature)
            candidates = self._local_keys(fusion_sources, sources)
        # Score memory-only hits before loading disk batches can evict them from the LRU.
        resident = candidates & self.embeddings.keys(signature)
        for keys in (resident, candidates - resident):
            remaining = iter(keys)
            while batch := set(islice(remaining, CONCEPT_SEARCH_BATCH)):
                vectors = self._local_vectors(batch, signature=signature)
                yield from self._cosine_results(target, vectors, top_k)

    def search_concept_axis(self, request):
        axis_id = request["axis_id"]
        direction = request.get("direction", 1)
        if type(direction) is not int or direction not in (-1, 1):
            raise ValueError("Направление поиска должно быть 1 или -1.")
        if getattr(self, "disable_similarity", False):
            return {"axis_id": axis_id, "direction": direction, "available": False,
                    "problem": "Поиск похожих отключён на сервере.", "results": []}
        candidates = _md5s(request.get("candidate_md5s"))
        top_k = max(1, min(100, int(request.get("top_k", 24))))
        result = {"axis_id": axis_id, "direction": direction, "available": True, "problem": None, "results": []}
        entry = self.concept_axes.get(axis_id)
        if entry is None:
            return {**result, "available": False, "unknown_axis": True,
                    "problem": "Ось концептов устарела или не найдена — выполните поиск осей заново"}
        self.concept_axes.move_to_end(axis_id)
        if candidates is not None and not candidates:
            return result
        target = entry["w"] * direction
        signature = entry["signature"]
        if self.monembeddb.ready and signature == monembeddb.compatible_signature():
            try:
                response = monembeddb.search_similar(
                    self.monembeddb, vector=target.tolist(), model="fusion", top_k=top_k,
                    candidate_md5s=request.get("candidate_md5s"),
                )
                result["results"] = [
                    {"md5": row["md5"], "similarity": row["similarity"]} for row in response["results"]
                    if candidates is None or row["md5"] in candidates
                ][:top_k]
                if result["results"]:
                    return result
            except (OSError, ValueError, http.client.HTTPException) as error:
                print(f"MonEmbedDB · {error}", file=sys.stderr)
        hits = self._local_concept_hits(target, signature, candidates, top_k)
        result["results"] = heapq.nsmallest(top_k, hits, key=lambda row: (-row["similarity"], row["md5"]))
        return result

    def _siglip_vectors(self, candidates):
        vectors = self._local_vectors(candidates, siglip=True)
        if self.monembeddb.ready:
            if candidates is None:
                # The batch endpoint needs explicit keys, even for an unrestricted search.
                candidates = set()
                for model in self.models.values():
                    if model:
                        candidates.update(model.saved.get("oof_predictions") or {})
                        candidates.update(key for key, _ in model.saved.get("validation_samples", []))
            missing = sorted(candidates - vectors.keys())
            if missing:
                remote = monembeddb.fetch_siglip_embeddings(missing, self.monembeddb)
                for key, vector in remote.items():
                    self.embeddings.put(monembeddb.SIGLIP_MODEL, key, vector)
                vectors.update(remote)
        keys = sorted(vectors)
        matrix = torch.stack([vectors[key] for key in keys]) if keys else torch.empty(0, monembeddb.SIGLIP_DIM)
        return keys, matrix

    def semantic(self, request):
        taste = request["op"] == "taste_vocabulary"
        query = request.get("query")
        negative = request.get("negative_query") or None
        result = {"concepts": []} if taste else {
            "query": query, "negative_query": negative, "scores": {}, "ranked": [], "coverage": 0,
        }
        if getattr(self, "disable_text_search", False):
            return {**result, "available": False, "problem": "Текстовый поиск отключён на сервере."}
        try:
            import semantic_search

            candidates = _md5s(request.get("candidate_md5s"))
            if taste:
                pairs = request.get("concepts", semantic_search.DEFAULT_TASTE_CONCEPTS)
                if any(not isinstance(pair, (list, tuple)) or len(pair) != 2 for pair in pairs):
                    raise ValueError("Для каждой концепции нужны два описания.")
                prompts = [text for pair in pairs for text in pair]
                model = self.models["import"]
                targets = model.saved.get("oof_predictions") if model else None
                if not targets:
                    raise ValueError("Для анализа предпочтений нужны OOF-прогнозы модели импорта.")
                candidates = set(targets) if candidates is None else candidates.intersection(targets)
            else:
                prompts = [query, negative] if negative else [query]
                if candidates is not None and not candidates:
                    return {**result, "available": True, "problem": None}
            keys, matrix = self._siglip_vectors(candidates)
            if not keys:
                if not taste and candidates is not None:
                    return {**result, "available": True, "problem": None}
                raise ValueError("Нет доступных эмбеддингов SigLIP 2.")
            encoded = semantic_search.encode_texts(prompts, local_files_only=True)
            if taste:
                concepts = {tuple(pair): encoded[2 * i:2 * i + 2] for i, pair in enumerate(pairs)}
                result["concepts"] = semantic_search.probe_taste_vocabulary(concepts, keys, matrix, targets)
            else:
                result.update(semantic_search.rank_vectors(
                    encoded[0], keys, matrix, top_k=int(request.get("top_k", 100)),
                    negative_vec=encoded[1] if negative else None, negative_weight=float(request.get("negative_weight", .5)),
                ))
        except (ImportError, OSError, RuntimeError, ValueError) as error:
            return {**result, "available": False, "problem": str(error)}
        return {**result, "available": True, "problem": None}

    def _feature_encoder(self, model):
        return SimpleNamespace(signature=model.score["encoder"], backbone=model.backbone, image_size=model.size,
                               spec=BACKBONES[model.backbone], device=self.device)

    def _compare_cached(self, active, candidate):
        signature = active.score.get("encoder")
        if not signature or signature != candidate.score.get("encoder") or active.backbone not in FUSION_PRESETS:
            return {}, {}
        spec = BACKBONES[active.backbone]
        vectors = self._local_vectors(None, signature=signature, dim=spec.token_dim)
        if not vectors:
            return {}, {}
        # Both heads can run directly on cached features, even without local encoder weights.
        encoder = self._feature_encoder(active)
        keys = sorted(vectors)

        def evaluate(model):
            model.initialize(encoder)
            predictions = {}
            for start in range(0, len(keys), 128):
                batch = keys[start:start + 128]
                outputs = model.head(torch.stack([vectors[key] for key in batch]).to(self.device))
                if model.kind == "xy":
                    outputs = denormalize(outputs)
                predictions.update(zip(batch, outputs.tolist(), strict=True))
            return predictions

        return evaluate(copy(active)), evaluate(candidate)

    def compare_models(self, request):
        kind = request["kind"]
        active = self.models[kind]
        result = {"kind": kind, "available": False, "problem": None, "active_revision": active.id if active else None,
                  "candidate_revision": None, "compared": 0, "active_metrics": {}, "candidate_metrics": {},
                  "delta_metrics": {}, "threshold_flips": None, "top_movers": [], "top_flips": []}
        try:
            if active is None or not request.get("candidate_path"):
                raise ValueError("Для сравнения нужны активная модель и кандидат.")
            path = Path(request["candidate_path"])
            candidate = LoadedModel(path, kind)
            result["candidate_revision"] = candidate.id
            if kind == "xy" and candidate.saved.get("kind") == KIND:
                raise ValueError("Для сравнения X/Y нужен чекпойнт X/Y.")
            if kind == "import" and is_regression_checkpoint(active.saved) != is_regression_checkpoint(candidate.saved):
                raise ValueError("Шкалы оценок моделей импорта не совпадают.")
            before, details = _comparison_data(active, self.paths[kind])
            after, extra = _comparison_data(candidate, path)
            if before.keys().isdisjoint(after):
                before, after = self._compare_cached(active, candidate)
            keys = sorted(before.keys() & after.keys())
            if not keys:
                raise ValueError("Нет общих прогнозов или кешированных эмбеддингов для сравнения.")
            flips = None
            if kind == "import":
                old_threshold, new_threshold = (resolve_import_threshold(m.saved) for m in (active, candidate))
                flips = {"total": 0, "to_recommended": 0, "to_rejected": 0}
            movers = []
            for key in keys:
                old, new = before[key], after[key]
                flip = 0
                if kind == "xy":
                    if not all(math.isfinite(value) for value in (*old, *new)):
                        raise ValueError("Неконечная оценка модели.")
                    # The mover contract has one signed score. Show the largest axis change.
                    axis = max((0, 1), key=lambda i: abs(new[i] - old[i]))
                    old, new = old[axis], new[axis]
                else:
                    flip = int(new >= new_threshold) - int(old >= old_threshold)
                    if flip:
                        flips["total"] += 1
                        flips["to_recommended" if flip > 0 else "to_rejected"] += 1
                if not math.isfinite(old) or not math.isfinite(new):
                    raise ValueError("Неконечная оценка модели.")
                movers.append({"md5": key, "active_score": old, "candidate_score": new, "delta": new - old,
                               "flip": flip, **details.get(key, extra.get(key, {}))})
            movers.sort(key=lambda row: -abs(row["delta"]))
            top_flips = [row for row in movers if row["flip"]][:20]
            left = _comparison_metrics(active, [before[key] for key in keys])
            right = _comparison_metrics(candidate, [after[key] for key in keys])
            old_scale, new_scale = ((m.saved.get("evaluation") or {}).get("oof_metrics_scale")
                                    for m in (active, candidate))
            delta = {}
            for key in left.keys() | right.keys():
                if (left.get(key) is None or right.get(key) is None
                        or (old_scale != new_scale and key in ("oof_bce", "oof_logloss"))):
                    delta[key] = None
                else:
                    delta[key] = right[key] - left[key]
            limit = max(0, int(request.get("limit", 20)))
            result.update(available=True, compared=len(keys), active_metrics=left, candidate_metrics=right,
                          delta_metrics=delta, threshold_flips=flips, top_movers=movers[:limit], top_flips=top_flips)
        except Exception as error:
            result["problem"] = str(error)
        return result

    @torch.inference_mode()
    def reload(self, kinds=None, candidate=None, offline=False, *, checkpoint=..., import_checkpoint=...):
        outcomes, smoke, staged, revisions = {}, {}, {}, {}
        replaced = set()
        paths = self.paths.copy()
        for kind, value in (("xy", checkpoint), ("import", import_checkpoint)):
            if value is not ...:
                if candidate:
                    raise ValueError("Для кандидата нельзя менять пути чекпойнтов.")
                paths[kind] = _checkpoint_path(value)
        # Share staged encoders without publishing the replacement heads.
        staging = copy(self)
        staging.models = self.models.copy()
        release_cache = False
        for kind in dict.fromkeys(paths if kinds is None else kinds):
            path = paths[kind]
            if path is None:
                outcomes[kind] = "missing"
                continue
            try:
                pending = path
                if candidate:
                    if not re.fullmatch(rf"\.{kind}-candidate-[a-zA-Z0-9]+", candidate):
                        raise ValueError("Некорректное имя кандидата.")
                    pending = path.with_name(candidate)
                if not pending.is_file():
                    outcomes[kind] = "missing"
                    continue
                revision = checkpoint_file_revision(pending)
                revisions[kind] = (pending, revision)
                current = self.models[kind]
                if current and current.revision == revision and self.validated_revisions.get(kind) == current.id:
                    outcomes[kind] = "current"
                    continue
                replacement = LoadedModel(pending, kind, revision=revision)
                if pending != path and kind == "import":
                    sha256 = replacement.saved.get("validation_report_sha256")
                    if not isinstance(sha256, str) or not re.fullmatch(r"[a-f0-9]{64}", sha256):
                        raise ValueError("У кандидата нет идентификатора отчёта об обучении.")
                    report = path.parent / ".import-reports" / f"{sha256}.csv"
                    with report.open("rb") as stream:
                        if hashlib.file_digest(stream, "sha256").hexdigest() != sha256:
                            raise ValueError("Отчёт не соответствует чекпойнту кандидата.")
                smoke_result = staging.initialize(replacement, local_files_only=offline, smoke_test=True)
                replacement.activated_at = datetime.now(UTC).isoformat()
                json.dumps({"info": replacement.info(), "smoke": smoke_result}, allow_nan=False)
                if current and current.encoder is not None and current.encoder is not replacement.encoder:
                    release_cache = self.device.type == "mps"
                staging.models[kind] = staged[kind] = replacement
                smoke[kind] = smoke_result
            except Exception as error:
                print(f"Не удалось загрузить {path.name}: {error}", file=sys.stderr)
                outcomes[kind] = "failed"
                smoke[kind] = {"ok": False, "error": str(error)}

        if staged and "failed" not in outcomes.values():
            try:
                # A later smoke test may have taken long enough for an earlier file to change.
                for kind, (pending, revision) in revisions.items():
                    if checkpoint_file_revision(pending) != revision:
                        raise OSError("Чекпойнт изменился во время проверки.")
                if candidate:
                    # Candidate names are kind-specific, so only one file can be published.
                    kind, = staged
                    revisions[kind][0].replace(self.paths[kind])
            except Exception as error:
                outcomes[kind] = "failed"
                smoke[kind] = {"ok": False, "error": str(error)}
            else:
                replaced = {old.id for kind, old in self.models.items()
                            if kind in staged and old is not None and old.id != staged[kind].id}
                self.models.update(staged)
                self.validated_revisions.update({k: model.id for k, model in staged.items()})
                outcomes.update(dict.fromkeys(staged, "loaded"))
                if release_cache:
                    del current
                    try:
                        torch.mps.empty_cache()
                    except Exception as error:
                        print(f"Не удалось очистить кеш MPS: {error}", file=sys.stderr)
        for kind in staged:
            if kind not in outcomes:
                outcomes[kind] = "failed"
                smoke[kind] = {"ok": False, "error": "Совместная загрузка моделей отменена."}
        for kind, outcome in outcomes.items():
            if outcome in ("loaded", "current"):
                self.paths[kind] = paths[kind]
        # Explicitly switching to an import-only checkpoint must not discard
        # the previous XY model if the replacement failed validation.
        if checkpoint is None and outcomes.get("import") in ("loaded", "current") and "failed" not in outcomes.values():
            old = self.models["xy"]
            self.paths["xy"] = self.models["xy"] = None
            self.validated_revisions.pop("xy", None)
            if old:
                replaced.add(old.id)
        for axis_id in list(self.concept_axes):
            if axis_id.partition(":")[0] in replaced:
                del self.concept_axes[axis_id]
        return {"outcomes": outcomes, "smoke": smoke, "info": self.info()}

    @torch.inference_mode()
    def execute(self, request):
        operation = request["op"]
        if operation == "preview":
            return preview(image_bytes(request["data"]), request["size"])
        if operation == "configure":
            if getattr(self, "monembeddb", None) is not None:
                self.monembeddb.configure(
                    url=request.get("monembeddb_url"),
                    ssh=request.get("monembeddb_ssh"),
                )
            return {"ok": True}
        if operation == "info":
            return self.info()
        if operation == "weights":
            return {kind: model.weights if model else None for kind, model in self.models.items()}
        if operation == "reload":
            return self.reload(
                request.get("kinds"), request.get("candidate"), request.get("offline", False),
                checkpoint=request.get("checkpoint", ...), import_checkpoint=request.get("import_checkpoint", ...),
            )
        if operation == "predict_arena_init":
            return self.predict_arena_init(request)
        if operation == "neighbors":
            return self.neighbors(request)
        if operation in ("discover_concepts", "concepts_discover"):
            return self.discover_concepts(request)
        if operation == "search_concept_axis":
            return self.search_concept_axis(request)
        if operation in ("patch_heatmap", "heatmap"):
            return self.patch_heatmap(request)
        if operation == "compare_models":
            return self.compare_models(request)
        if operation in ("semantic_search", "taste_vocabulary"):
            return self.semantic(request)
        if operation == "predict_import":
            operation = "predict"
            request = {**request, "kind": "import"}
        default_kind = "import" if operation == "predict" and self.models["xy"] is None else "xy"
        model = self.models[request.get("kind", default_kind)]
        if model is None:
            raise ValueError("Чекпойнт модели отсутствует.")
        if operation == "neuron_links":
            if model.id != request["revision"]:
                raise ModelRevisionChanged("Версия модели изменилась. Повторите запрос.")
            return model.neuron_links(request["head"], request["layer"], request["side"], request["index"])
        if operation == "oof":
            return {
                md5: {"x": round(x, 2), "y": round(y, 2)}
                for md5, (x, y) in (model.score.get("oof_predictions") or {}).items()
            }
        rows = request["rows"]
        validate_rows(rows)
        if operation in ("predict", "inspect"):
            if model.id != request["revision"]:
                raise ModelRevisionChanged("Версия модели изменилась. Повторите запрос.")
        if operation == "predict":
            return self.predict(model, rows, no_cache=request.get("no_cache", False))
        if operation == "inspect":
            if len(rows) != 1:
                raise ValueError("Для просмотра активаций требуется одно изображение.")
            self.initialize(model)
            with capture_head(model.kind, model.head) as recorded:
                result = self.predict(model, rows, use_predictions=False, no_cache=request.get("no_cache", False))
            return {**result, "activations": {
                axis: [activation_view(*layer) for layer in layers]
                for axis, layers in recorded.items()
            }}
        if operation == "similarity":
            if getattr(self, "disable_similarity", False):
                raise ValueError("Поиск похожих по эмбеддингам отключён на сервере.")
            self.initialize(model)
            monembeddb = getattr(self, "monembeddb", None)
            memory = getattr(self, "embeddings", None)
            features = model.cached(rows, self.cache, monembeddb=monembeddb, memory=memory) if model.fusion else {}
            axis = request["axis"]
            items = [
                (row if axis is not None else SimpleNamespace(**row), features[row["md5"]])
                for row in rows if row["md5"] in features
            ]
            covered, count, page, pages, pairs = embedding_pair_page(
                items, request["minimum"], request["page"], request.get("page_size", 12), axis=axis, min_gap=request["gap"],
            )
            result = {"covered": covered, "count": count, "page": page, "pages": pages, "pairs": [
                {"similarity": score, "gap": gap,
                 "left": left if axis is not None else vars(left), "right": right if axis is not None else vars(right)}
                for score, gap, left, right in pairs
            ]}
            if model.fusion and has_runtime_cache(self.cache):
                missing_md5s = [
                    row["md5"] for row in rows
                    if row["md5"] not in features and not SHA256.fullmatch(row.get("sha256") or "")
                ]
                if missing_md5s:
                    result["missing"] = missing_md5s
            return result
        raise ValueError("Неизвестная операция инференса.")


def main():
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", nargs="?", choices=("serve",), default="serve")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--import-checkpoint", type=Path)
    parser.add_argument("--arena-bootstrap", type=Path)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--no-cache", action="store_true", help="Bypass embedding and prediction caches when scoring.")
    parser.add_argument("--disable-text-search", action="store_true", help="Disable SigLIP 2 text search and taste vocabulary.")
    parser.add_argument("--disable-similarity", action="store_true", help="Disable vector similarity and neighbor search.")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--weights", type=Path)
    external = parser.add_mutually_exclusive_group()
    external.add_argument("--monembeddb-url")
    external.add_argument("--monembeddb-ssh")
    args = parser.parse_args()
    proto_fd = os.dup(1)
    os.dup2(2, 1)
    proto_out = os.fdopen(proto_fd, "w", encoding="utf-8", buffering=1)
    torch.set_num_threads(min(os.cpu_count() or 1, 4))
    worker = None
    try:
        for line in sys.stdin.buffer:
            try:
                with redirect_stdout(sys.stderr):
                    if worker is None:
                        worker = Inference(args)
                    result = {"result": worker.execute(json.loads(line))}
                reply = json.dumps(result, ensure_ascii=True, allow_nan=False)
            except ModelRevisionChanged as error:
                reply = json.dumps({"error": str(error), "status": 409}, ensure_ascii=True)
            except ImageError as error:
                reply = json.dumps({"error": str(error), "status": 422}, ensure_ascii=True)
            except Exception as error:
                print(f"Ошибка локального инференса: {error}", file=sys.stderr)
                reply = json.dumps({"error": str(error) or "Локальный инференс недоступен.", "status": 503}, ensure_ascii=True)
            proto_out.write(reply + "\n")
            proto_out.flush()
    finally:
        if worker is not None:
            worker.close()
        proto_out.close()


if __name__ == "__main__":
    main()
