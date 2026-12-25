"""Local image processing and model inference over JSON lines on stdin and stdout."""

import argparse
import base64
import binascii
from collections import OrderedDict
import hashlib
import io
import json
import math
import os
import re
import signal
import sys
from contextlib import redirect_stdout
from datetime import UTC, datetime
from functools import cached_property
from itertools import chain
from pathlib import Path
from types import SimpleNamespace

import torch

from arena_bootstrap import load_bootstrap_model, logits_to_init_elo
from arena_data import ARENA_BOOTSTRAP_FILENAME
from images import MAX_BYTES, ImageError, decode_image, md5_bytes
from import_model import (
    ENSEMBLE_SIZE, KIND, LEGACY_HIDDEN_WIDTHS, RATING_ENSEMBLE, ImportMapHead,
    KernelRidgeImportHead, import_features, is_regression_checkpoint, resolve_import_threshold, runtime_embeddings,
)
from import_regressor import DEFAULT_REGRESSOR_ENSEMBLE, DEFAULT_REGRESSOR_WIDTHS
from inference_graph import model_graphs
from inference_inspection import activation_view, capture_head, connection_matrix, weight_tensors, weight_views
from model import (
    BACKBONES, FUSION_PRESETS, IMAGE_SIZE, checkpoint_file_revision, checkpoint_settings,
    denormalize, fuse_features, load_head, make_encoder, pick_device,
)
from monembeddb import MonEmbedDBClient
from similar import embedding_pair_page
from train import cached_dino_features, cached_siglip_features, fusion_cache_dir, read_embedding, store_embeddings


EMBEDDING_CACHE_LIMIT = 30_000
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
        if sha256 and stored_sha is not None and stored_sha != sha256:
            return None
        self._entries.move_to_end(key)
        return vector

    def put(self, signature, md5, vector, sha256=None):
        key = (signature, md5)
        existing = self._entries.get(key)
        if existing is not None and sha256 is None:
            sha256 = existing[1]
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
    if any(not re.fullmatch(r"[0-9a-f]{32}", row["md5"]) for row in rows):
        raise ValueError("Некорректный MD5.")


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

    threshold = resolve_import_threshold(saved) if saved.get("threshold") is not None else None
    band = saved.get("uncertainty_band")
    if band is not None:
        if (not isinstance(band, (list, tuple)) or len(band) != 2
                or not all(map(valid_score, band)) or band[0] > band[1]):
            raise ValueError(f"Для uncertainty_band нужны две упорядоченные границы от {low} до {high}.")
        if threshold is not None and not band[0] <= threshold <= band[1]:
            raise ValueError("Порог threshold должен находиться внутри uncertainty_band.")


class LoadedModel:
    def __init__(self, path, kind, saved=None, revision=None):
        self.revision = checkpoint_file_revision(path) if revision is None else revision
        self.saved = torch.load(path, map_location="cpu", weights_only=True) if saved is None else saved
        if checkpoint_file_revision(path) != self.revision:
            raise OSError("Чекпойнт изменился при чтении.")
        self.kind = kind
        self.id = hashlib.sha256(":".join(map(str, self.revision)).encode()).hexdigest()[:24]
        if kind == "import" and self.saved.get("kind") != KIND:
            raise ValueError("Для рекомендаций нужен чекпойнт, созданный командой train-import.")
        self.score = self.saved if kind == "xy" else self.saved["score_model"]
        self.backbone, self.size = checkpoint_settings(self.score)
        self.axes = self.score.get("axes", {"x": "X", "y": "Y"})
        self.encoder = self.head = self.blocks = None
        self.predictions = {}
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
            "axes": self.axes,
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
            info.update({
                "import_mode": "regression" if regression else "classification",
                "score_range": list(self.saved.get("score_range") or ([-10.0, 10.0] if regression else [0.0, 1.0])),
                "elo_scale": self.saved.get("elo_scale"),
                "import_regressor": {
                    "members": int(self.saved.get("ensemble_size", DEFAULT_REGRESSOR_ENSEMBLE)),
                    "hidden_widths": list(self.saved.get("hidden_widths", DEFAULT_REGRESSOR_WIDTHS)),
                    "pairwise_weight": self.saved.get("pairwise_weight"),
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
        if not self.fusion:
            return cached_dino_features(md5s, self.encoder, cache, self.blocks)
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
        remaining = md5s - features.keys()
        if not remaining:
            return features
        directory = self.feature_dir(cache)
        for md5 in list(remaining):
            vector = read_embedding(directory / f"{md5}.pt", dim)
            if vector is not None:
                features[md5] = vector
                if memory is not None:
                    memory.put(signature, md5, vector)
        remaining = md5s - features.keys()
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


class Inference:
    def __init__(self, args):
        self.paths = {"xy": args.checkpoint, "import": args.import_checkpoint}
        self.arena_bootstrap_path = (
            getattr(args, "arena_bootstrap", None) or args.import_checkpoint.parent / ARENA_BOOTSTRAP_FILENAME
        )
        self.arena_bootstrap = None
        self.cache = args.cache
        self.weights = args.weights
        self.device = pick_device(args.device)
        self.monembeddb = MonEmbedDBClient(
            url=getattr(args, "monembeddb_url", None),
            ssh=getattr(args, "monembeddb_ssh", None),
        )
        self.embeddings = EmbeddingCache()
        self.models = {}
        self.validated_revisions: dict[str, str] = {}
        for kind, path in self.paths.items():
            self.models[kind] = None
            if path.is_file():
                try:
                    model = LoadedModel(path, kind)
                    json.dumps(model.info(), allow_nan=False)
                    self.models[kind] = model
                except Exception as error:
                    print(f"Не удалось прочитать {path.name}: {error}", file=sys.stderr)

    def close(self):
        if getattr(self, "monembeddb", None) is not None:
            self.monembeddb.close()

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

    def predict(self, model, rows, *, use_predictions=True):
        values = {row["md5"]: model.predictions[row["md5"]] for row in rows
                  if use_predictions and row["md5"] in model.predictions}
        missing = [row for row in rows if row["md5"] not in values]
        if not missing:
            return {"values": values, "problem": None}
        self.initialize(model)
        monembeddb = getattr(self, "monembeddb", None)
        memory = getattr(self, "embeddings", None)
        if features := model.cached(missing, self.cache, monembeddb=monembeddb, memory=memory):
            hashes = list(features)
            for start in range(0, len(hashes), 128):
                batch = hashes[start:start + 128]
                values.update(zip(batch, model.evaluate(torch.stack([features[md5] for md5 in batch]))))
        problem = None
        pending = []
        for row in missing:
            if row["md5"] in values or "data" not in row:
                continue
            try:
                raw = image_bytes(row["data"])
                if md5_bytes(raw) != row["md5"]:
                    raise ImageError("MD5 изображения не совпадает с запросом.")
                sha = row.get("sha256")
                pending.append((row["md5"], sha.lower() if isinstance(sha, str) and SHA256.fullmatch(sha) else None, decode_image(raw)))
            except ImageError as error:
                problem = problem or str(error)
        batch_size = max(1, min(4, 4 * IMAGE_SIZE ** 2 // model.size ** 2))
        for start in range(0, len(pending), batch_size):
            batch = pending[start:start + batch_size]
            hashes = [md5 for md5, _, _ in batch]
            features = model.compute([image for _, _, image in batch])
            values.update(zip(hashes, model.evaluate(features)))
            if model.fusion:
                cpu_features = features.cpu()
                if memory is not None:
                    for (md5, sha, _), vector in zip(batch, cpu_features):
                        if torch.isfinite(vector).all():
                            memory.put(model.encoder.signature, md5, vector.clone(), sha)
                try:
                    store_embeddings(model.feature_dir(self.cache), hashes, cpu_features, model.encoder.spec.token_dim)
                except OSError as error:
                    print(f"Не удалось сохранить кеш эмбеддингов: {error}", file=sys.stderr)
        model.predictions.update(values)
        overflow = len(model.predictions) - 25_000
        for md5 in list(model.predictions)[:max(0, overflow)]:
            del model.predictions[md5]
        return {"values": values, "problem": problem}

    @torch.inference_mode()
    def reload(self, kinds, candidate=None, offline=False):
        outcomes = {}
        smoke = {}
        for kind in kinds:
            path, current = self.paths[kind], self.models[kind]
            pending = path
            try:
                if candidate:
                    if not re.fullmatch(rf"\.{kind}-candidate-[a-zA-Z0-9]+", candidate):
                        raise ValueError("Некорректное имя кандидата.")
                    pending = path.with_name(candidate)
                if not pending.is_file():
                    outcomes[kind] = "missing"
                    continue
                revision = checkpoint_file_revision(pending)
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
                smoke_result = self.initialize(replacement, local_files_only=offline, smoke_test=True)
                replacement.activated_at = datetime.now(UTC).isoformat()
                json.dumps({"info": replacement.info(), "smoke": smoke_result}, allow_nan=False)
                if checkpoint_file_revision(pending) != revision:
                    raise OSError("Чекпойнт изменился во время проверки.")
                old_encoder = getattr(current, "encoder", None)
                release_cache = (old_encoder is not None and old_encoder is not replacement.encoder
                                 and self.device.type == "mps")
                if pending != path:
                    pending.replace(path)
                self.models[kind] = replacement
                self.validated_revisions[kind] = replacement.id
                smoke[kind] = smoke_result
                outcomes[kind] = "loaded"
                if release_cache:
                    del current, old_encoder
                    try:
                        torch.mps.empty_cache()
                    except Exception as error:
                        print(f"Не удалось очистить кеш MPS: {error}", file=sys.stderr)
            except Exception as error:
                print(f"Не удалось загрузить {path.name}: {error}", file=sys.stderr)
                outcomes[kind] = "failed"
                smoke[kind] = {"ok": False, "error": str(error)}
        return {"outcomes": outcomes, "smoke": smoke, "info": self.execute({"op": "info"})}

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
            return {kind: model.info() if model else None for kind, model in self.models.items()}
        if operation == "weights":
            return {kind: model.weights if model else None for kind, model in self.models.items()}
        if operation == "reload":
            return self.reload(request["kinds"], request.get("candidate"), request.get("offline", False))
        if operation == "predict_arena_init":
            return self.predict_arena_init(request)
        model = self.models[request.get("kind", "xy")]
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
            return self.predict(model, rows)
        if operation == "inspect":
            if len(rows) != 1:
                raise ValueError("Для просмотра активаций требуется одно изображение.")
            self.initialize(model)
            with capture_head(model.kind, model.head) as recorded:
                result = self.predict(model, rows, use_predictions=False)
            return {**result, "activations": {
                axis: [activation_view(*layer) for layer in layers]
                for axis, layers in recorded.items()
            }}
        if operation == "similarity":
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
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--import-checkpoint", type=Path, required=True)
    parser.add_argument("--arena-bootstrap", type=Path)
    parser.add_argument("--cache", type=Path, required=True)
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
                reply = json.dumps(result, ensure_ascii=False, allow_nan=False)
            except ModelRevisionChanged as error:
                reply = json.dumps({"error": str(error), "status": 409}, ensure_ascii=False)
            except ImageError as error:
                reply = json.dumps({"error": str(error), "status": 422}, ensure_ascii=False)
            except Exception as error:
                print(f"Ошибка локального инференса: {error}", file=sys.stderr)
                reply = json.dumps({"error": str(error) or "Локальный инференс недоступен.", "status": 503}, ensure_ascii=False)
            proto_out.write(reply + "\n")
            proto_out.flush()
    finally:
        if worker is not None:
            worker.close()
        proto_out.close()


if __name__ == "__main__":
    main()
