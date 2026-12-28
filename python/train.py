import csv
import hashlib
import json
import logging
import math
import os
import pickle
import random
import re
import struct
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from itertools import groupby, islice
from time import monotonic

import torch
import torch.nn.functional as F

from huber import huber_parameters, select_huber
from images import (
    ImageError,
    MonbooruError,
    decode_image,
    image_files,
    md5_bytes,
    read_bytes,
)
from model import (
    FUSION_BACKBONE,
    FUSION_PRESETS,
    SCORE_MAX,
    SCORE_MIN,
    SEPARATE_MLP_HEAD_KIND,
    TOKEN_DIM,
    SeparateMLPHead,
    SharedTrunkMLPHead,
    atomic_save,
    checked_head_state,
    denormalize,
    fuse_features,
    linear_head,
    normalize,
    score_head,
)
from monembeddb import fetch_embeddings
from ridge import ridge_parameters, select_ridge
from similar import close_phash_pairs
from training_pool import (
    parallel_training,
    tensor_loader,
    training_workers,
    xy_training_batches,
)

MIN_SEPARATE_MLP_EPOCHS = 75
FINAL_MLP_EXTRA_EPOCHS = 25
OOF_FOLD_COUNT = 10
TRAINING_PHASH_MAX_BITS = 9
REPORT_TRAINING_LOSS = os.environ.get("MONLEARNER_TRAINING_PROGRESS") == "1"


def report_training_loss(series, metric, epoch, loss, planned_epochs):
    if math.isfinite(loss):
        line = "MONLEARNER_LOSS\t" + json.dumps([series, metric, epoch, loss, planned_epochs])
        if sys.stdout is sys.__stdout__:
            os.write(1, (line + "\n").encode("utf-8"))
        else:
            print(line, flush=True)


@dataclass(frozen=True)
class Rating:
    image_id: int | None
    md5: str
    x: float
    y: float
    phash: str
    timestamp: str


def rating_time(value):
    """Compare ISO timestamps at the same millisecond precision as the web store."""
    try:
        stamp = datetime.fromisoformat(value.strip())
        if stamp.tzinfo is None:
            stamp = stamp.replace(tzinfo=UTC)
        return stamp.astimezone(UTC).replace(microsecond=stamp.microsecond // 1000 * 1000)
    except (ValueError, OverflowError):
        return datetime.min.replace(tzinfo=UTC)


def read_ratings(path):
    ratings = {}
    latest_phashes = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"image_id", "md5", "x", "y"}.issubset(reader.fieldnames or ()):
            raise ValueError("В CSV нужны столбцы image_id, md5, x и y.")
        for row in reader:
            try:
                image_id = int(row["image_id"])
                md5 = row["md5"].lower()
                x, y = float(row["x"]), float(row["y"])
                phash = (row.get("phash") or "").lower()
                if (
                    None in row or not 0 < image_id < 2**63 or not re.fullmatch(r"[0-9a-f]{32}", md5)
                    or not (SCORE_MIN <= x <= SCORE_MAX and SCORE_MIN <= y <= SCORE_MAX)
                    or (phash and not re.fullmatch(r"[0-9a-f]{16}", phash))
                ):
                    raise ValueError
            except (ValueError, TypeError, AttributeError) as error:
                raise ValueError(f"Некорректная строка {reader.line_num} в {path}.") from error
            rating = Rating(image_id, md5, x, y, phash, row.get("timestamp") or "")
            stamp = rating_time(rating.timestamp)
            previous = ratings.get(md5)
            if previous is None or stamp >= rating_time(previous.timestamp):
                ratings[md5] = rating
            # Keep the hash's own timestamp even when a newer rating lacks one.
            if phash and (md5 not in latest_phashes or (stamp, phash) > latest_phashes[md5]):
                latest_phashes[md5] = (stamp, phash)
    for md5, (_, phash) in latest_phashes.items():
        if ratings[md5].phash != phash:
            ratings[md5] = replace(ratings[md5], phash=phash)
    return list(ratings.values())


def find_local_images(root, hashes):
    if not root.is_dir():
        raise ValueError(f"Каталог изображений не найден: {root}")
    remaining = set(hashes)
    matches = {}
    for path in image_files(root):
        if not remaining:
            break
        try:
            with path.open("rb") as stream:
                md5 = hashlib.file_digest(
                    stream, lambda: hashlib.md5(usedforsecurity=False)
                ).hexdigest()
        except OSError as error:
            print(f"Пропуск {path}: {error}", flush=True)
            continue
        if md5 in remaining:
            matches[md5] = path
            remaining.remove(md5)
    return matches


def read_embedding(path, dim):
    try:
        if not path.is_file():
            return None
        feature = torch.load(path, map_location="cpu", weights_only=True)
        if isinstance(feature, torch.Tensor) and feature.shape == (dim,) and torch.isfinite(feature).all():
            return feature
    except (
        OSError, RuntimeError, EOFError, ValueError, pickle.UnpicklingError, struct.error, IndexError, KeyError,
    ) as error:
        logging.getLogger(__name__).warning("Пропуск повреждённого эмбеддинга %s: %s", path, error)
    return None


def dino_bank(cache, encoder):
    return cache / f"{encoder.signature}-patch-means"


def cached_dino_features(md5s, encoder, cache, blocks):
    legacy = cache / encoder.signature
    current = dino_bank(cache, encoder) if blocks is not None else legacy
    token_dim = encoder.spec.token_dim
    cache_dim = len(encoder.all_blocks) * token_dim if blocks is not None else encoder.legacy_dim
    indices = [block - 1 for block in blocks] if blocks is not None else None
    legacy_indices = (
        [encoder.legacy_blocks.index(block) for block in blocks]
        if blocks is not None and all(block in encoder.legacy_blocks for block in blocks)
        else None
    )

    features = {}
    for md5 in md5s:
        filename = f"{md5}.pt"
        feature = read_embedding(current / filename, cache_dim)
        if feature is not None:
            features[md5] = feature if indices is None else feature.view(-1, token_dim)[indices].flatten()
        elif legacy_indices is not None:
            old = read_embedding(legacy / filename, encoder.legacy_dim)
            if old is not None:
                features[md5] = old.view(-1, 2, token_dim)[legacy_indices, 1].flatten()
    return features


def embedding_batches(missing, images_dir, source, batch_size, workers, prepare, *, original=None):
    if not missing:
        return
    if images_dir is None and source is None and original is None:
        raise ValueError("Для недостающих изображений укажите --images-dir или --monbooru-config.")
    paths = find_local_images(images_dir, (row.md5 for row in missing)) if images_dir else {}

    def load_pixels(row):
        problems = []
        if path := paths.get(row.md5):
            try:
                with path.open("rb") as stream:
                    data = read_bytes(stream)
                if md5_bytes(data) != row.md5:
                    raise ImageError("Локальный файл изменился, MD5 больше не совпадает.")
                return prepare(decode_image(data)), None
            except (OSError, ImageError) as error:
                problems.append(str(error))
        if original is not None or (source is not None and row.image_id is not None):
            try:
                data = original(row) if original is not None else source.original_by_md5(row.md5)
                return prepare(decode_image(data)), None
            except MonbooruError as error:
                if error.status not in (404, 409):
                    raise
                problems.append(str(error))
            except ImageError as error:
                problems.append(str(error))
        return None, " ".join(problems) or "Нет локального файла с таким MD5."

    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = iter(missing)
        while batch := list(islice(pending, batch_size)):
            inputs, hashes = [], []
            for row, (pixels, problem) in zip(batch, pool.map(load_pixels, batch)):
                if problem:
                    print(f"Пропуск изображения {row.image_id or row.md5}: {problem}", flush=True)
                else:
                    inputs.append(pixels)
                    hashes.append(row.md5)
            yield inputs, hashes, len(batch)


def store_embeddings(cache, hashes, embeddings, dim):
    embeddings = embeddings.cpu()
    if embeddings.shape != (len(hashes), dim) or not torch.isfinite(embeddings).all():
        raise RuntimeError("Энкодер вернул некорректные эмбеддинги.")
    features = {}
    for md5, embedding in zip(hashes, embeddings):
        # A clone keeps torch.save from serializing the storage of the whole batch.
        features[md5] = embedding.clone()
        atomic_save(features[md5], cache / f"{md5}.pt")
    return features


def collect_embeddings(ratings, encoder, cache, images_dir, source, batch_size, workers, blocks=None):
    features = cached_dino_features((row.md5 for row in ratings), encoder, cache, blocks)
    missing = [row for row in ratings if row.md5 not in features]
    print(f"Эмбеддинги в кеше: {len(features)} из {len(ratings)}.", flush=True)
    extract_blocks = encoder.all_blocks if blocks is not None else None
    current = dino_bank(cache, encoder) if extract_blocks else cache / encoder.signature
    token_dim = encoder.spec.token_dim
    cache_dim = len(encoder.all_blocks) * token_dim if extract_blocks else encoder.legacy_dim
    indices = [block - 1 for block in blocks] if blocks is not None else None

    processed = 0
    inputs = embedding_batches(missing, images_dir, source, batch_size, workers, encoder.prepare)
    for pixels, hashes, count in inputs:
        if pixels:
            embeddings = encoder.encode(torch.stack(pixels), extract_blocks)
            for md5, embedding in store_embeddings(current, hashes, embeddings, cache_dim).items():
                features[md5] = embedding if indices is None else embedding.view(-1, token_dim)[indices].flatten()
        processed += count
        if processed % (8 * batch_size) == 0 or processed == len(missing):
            print(f"Обработано {processed}/{len(missing)}, эмбеддингов: {len(features)}.", flush=True)
    return features


def read_siglip_archive(cache, metadata):
    archive_path = cache / "siglip2-base-224.pt"
    if not archive_path.is_file():
        return {}
    archive = torch.load(archive_path, map_location="cpu", weights_only=True)
    # The original experiment saved its embeddings with timm 1.0.31.
    archive.setdefault("timm_version", "1.0.31")
    if any(archive.get(key) != value for key, value in metadata.items()):
        return {}
    hashes = archive["md5"]
    features = archive["features"]["attention"]
    if features.shape != (len(hashes), TOKEN_DIM):
        return {}
    return {md5: vector for md5, vector in zip(hashes, features) if torch.isfinite(vector).all()}


def cached_siglip_features(md5s, encoder, cache):
    archive = read_siglip_archive(cache, encoder.siglip_metadata) if encoder.backbone == FUSION_BACKBONE else {}
    siglip_cache = cache / encoder.siglip_signature
    siglip = {}
    for md5 in md5s:
        vector = read_embedding(siglip_cache / f"{md5}.pt", encoder.siglip_dim)
        if vector is None:
            vector = archive.get(md5)
        if vector is not None:
            siglip[md5] = vector
    return siglip


def fusion_cache_dir(cache, signature):
    return cache / "normalized-fusion" / hashlib.sha256(signature.encode()).hexdigest()


def fused_feature_items(dino, siglip):
    common = (md5 for md5 in dino if md5 in siglip)
    while hashes := list(islice(common, 1024)):
        fused = fuse_features(
            torch.stack([dino[md5] for md5 in hashes]),
            torch.stack([siglip[md5] for md5 in hashes]),
        )
        yield from zip(hashes, fused.unbind(), strict=True)


def collect_fusion_embeddings(
    ratings, encoder, cache, images_dir, source, batch_size, workers, *, original=None,
    runtime=None, cache_only=False, external=(None, None),
):
    dino = cached_dino_features((row.md5 for row in ratings), encoder.dino, cache, encoder.blocks)
    dino_dim = encoder.dino.spec.token_dim
    siglip = cached_siglip_features((row.md5 for row in ratings), encoder, cache)
    siglip_cache = cache / encoder.siglip_signature
    missing = [row for row in ratings if row.md5 not in dino or row.md5 not in siglip]
    print(f"Эмбеддинги в кеше: DINOv3 {len(dino)}, SigLIP 2 {len(siglip)} из {len(ratings)}.", flush=True)
    reused = {row.md5: runtime[row.md5] for row in missing if runtime and row.md5 in runtime}
    if reused:
        missing = [row for row in missing if row.md5 not in reused]
        print(f"Эмбеддинги из кеша рантайма: {len(reused)}. Осталось без эмбеддингов: {len(missing)}.", flush=True)
    directory = fusion_cache_dir(cache, encoder.signature)
    normalized = {
        row.md5: vector for row in missing
        if (vector := read_embedding(directory / f"{row.md5}.pt", encoder.spec.token_dim)) is not None
    }
    if normalized:
        reused.update(normalized)
        missing = [row for row in missing if row.md5 not in normalized]
        print(f"Готовые fusion-эмбеддинги: {len(normalized)}. Осталось: {len(missing)}.", flush=True)
    if cache_only:
        if missing:
            raise ValueError(
                f"В локальных кешах нет совместимых эмбеддингов для {len(missing)} из {len(ratings)} изображений. "
                "Синхронизируйте кеши или запустите онлайн-обучение."
            )
        print(f"Офлайн · эмбеддинги найдены для всех {len(ratings)} изображений.", flush=True)
        reused.update(fused_feature_items(dino, siglip))
        return reused
    remote = fetch_embeddings(missing, encoder, *external)
    reused.update(remote)
    missing = [row for row in missing if row.md5 not in remote]
    processed = 0
    inputs = embedding_batches(
        missing, images_dir, source, batch_size, workers, encoder.prepare, original=original,
    )
    for pixels, hashes, count in inputs:
        missing_dino = [i for i, md5 in enumerate(hashes) if md5 not in dino]
        missing_siglip = [i for i, md5 in enumerate(hashes) if md5 not in siglip]
        if missing_dino:
            tensors = torch.stack([pixels[i][0] for i in missing_dino])
            blocks = encoder.dino.all_blocks
            vectors = encoder.dino.encode(tensors, blocks)
            stored = store_embeddings(
                dino_bank(cache, encoder.dino), [hashes[i] for i in missing_dino], vectors, len(blocks) * dino_dim,
            )
            dino.update({md5: vector[-dino_dim:].clone() for md5, vector in stored.items()})
        if missing_siglip:
            tensors = torch.stack([pixels[i][1] for i in missing_siglip])
            vectors = encoder.encode_siglip(tensors)
            siglip.update(store_embeddings(
                siglip_cache, [hashes[i] for i in missing_siglip], vectors, encoder.siglip_dim,
            ))
        processed += count
        if processed % (8 * batch_size) == 0 or processed == len(missing):
            print(f"Обработано {processed}/{len(missing)}.", flush=True)
    reused.update(fused_feature_items(dino, siglip))
    return reused


def rating_groups(ratings, variant_groups=()):
    groups = {}
    hashes = {}
    parents = {}
    by_md5 = {}

    def root(key):
        while parents[key] != key:
            parents[key] = parents[parents[key]]
            key = parents[key]
        return key

    for index, row in enumerate(ratings):
        key = row.phash or row.md5
        groups.setdefault(key, []).append(index)
        if row.phash:
            hashes[key] = int(row.phash, 16)
        parents.setdefault(key, key)
        # Connect different or missing pHashes for copies of the same original.
        previous = by_md5.setdefault(row.md5, key)
        if previous != key:
            parents[root(key)] = root(previous)

    for _, left, right in close_phash_pairs(((value, key) for key, value in hashes.items()), TRAINING_PHASH_MAX_BITS):
        parents[root(right)] = root(left)

    for members in variant_groups:
        present = [by_md5[md5] for md5 in members if md5 in by_md5]
        for key in present[1:]:
            parents[root(key)] = root(present[0])

    components = {}
    for key, indices in groups.items():
        components.setdefault(root(key), []).extend(indices)
    return list(components.values())


def project_groups(rows, components):
    """Keep transitive links through rows removed after grouping."""
    groups = {}
    for index, row in enumerate(rows):
        groups.setdefault(components[row.md5], []).append(index)
    return list(groups.values())


def split_groups(groups, fraction, seed):
    if len(groups) < 2:
        raise ValueError("Для обучения и валидации нужны как минимум две разные картинки.")
    partitions = groups.copy()
    random.Random(seed).shuffle(partitions)
    valid = []
    target = max(1, round(sum(map(len, groups)) * fraction))
    while len(valid) < target and len(partitions) > 1:
        valid.extend(partitions.pop())
    return [index for group in partitions for index in group], valid


def grouped_folds(groups, seed, fold_count=OOF_FOLD_COUNT):
    if len(groups) < 2:
        return []
    shuffled = groups.copy()
    random.Random(seed).shuffle(shuffled)
    folds = [[] for _ in range(min(fold_count, len(groups)))]
    sizes = [0] * len(folds)
    for group in sorted(shuffled, key=len, reverse=True):
        fold = min(range(len(folds)), key=sizes.__getitem__)
        folds[fold].append(group)
        sizes[fold] += len(group)
    return folds


def validate_distinct_paths(*paths):
    seen = set()
    for path in paths:
        path = path.resolve()
        try:
            stat = path.stat()
            key = stat.st_dev, stat.st_ino
        except FileNotFoundError:
            key = path
        if key in seen:
            raise ValueError(f"Укажите разные пути для входных и выходных файлов: {path}.")
        seen.add(key)


def release_backbones(encoder):
    # Read only cached properties. A cache-only run must never load the weights.
    dino = getattr(encoder, "dino", encoder)
    loaded = getattr(dino, "__dict__", {}).pop("model", None) is not None
    loaded |= vars(encoder).pop("siglip", None) is not None
    if loaded and torch.device(encoder.device).type == "mps":
        torch.mps.empty_cache()


def _xy_training_rows(args):
    import arena_data

    ratings = read_ratings(args.csv)
    directory = getattr(args, "arena_dir", None)
    if directory is None:
        # An exported snapshot takes precedence over the local training data.
        sidecars = (arena_data.ARENA_VALIDATION_FILENAME, arena_data.ARENA_VARIANT_GROUPS_FILENAME)
        directory = next((root for root in (args.csv.parent, args.output.parent, args.cache.parent)
                          if any((root / name).is_file() for name in sidecars)), args.csv.parent)
    samples = arena_data.read_arena_validation(directory / arena_data.ARENA_VALIDATION_FILENAME)
    anchors = [arena_data.ArenaItem(md5.lower(), 0, "default", phash=phash.lower()) for md5, phash in samples]
    metadata = [*ratings, *anchors]
    items = directory / arena_data.ARENA_ITEMS_FILENAME
    if anchors and items.is_file():
        # A bridge or the pHash of an MD5-only anchor can exist only in the Arena.
        metadata.extend(arena_data.read_arena_items(items))
    components = arena_data.training_components(metadata, directory)
    if anchors:
        held_out = {components[row.md5] for row in anchors}
        total = len(ratings)
        ratings = [row for row in ratings if components[row.md5] not in held_out]
        print(f"X/Y · исключено строк из групп meta:validation · {total - len(ratings)}", flush=True)
    return ratings, components


def fit(args, encoder, source, axes):
    validate_distinct_paths(args.csv, args.output)
    ratings, components = _xy_training_rows(args)
    if len(ratings) < 2:
        raise ValueError("В наборе оценок нужны как минимум две разные картинки.")
    resources = (args.cache, args.images_dir, source, args.embed_batch_size, args.workers)
    if encoder.backbone in FUSION_PRESETS:
        features = collect_fusion_embeddings(
            ratings, encoder, *resources, external=(args.monembeddb_url, args.monembeddb_ssh),
        )
    else:
        features = collect_embeddings(ratings, encoder, *resources, args.layers)
    release_backbones(encoder)
    available = [row for row in ratings if row.md5 in features]
    evaluate_on_train = args.val_fraction == 0
    if len(available) < 2 or (evaluate_on_train and len(available) != len(ratings)):
        raise ValueError(f"Эмбеддинги есть для {len(available)} из {len(ratings)} изображений.")

    data = (
        torch.stack([features[row.md5] for row in available]),
        normalize(torch.tensor([(row.x, row.y) for row in available], dtype=torch.float32)),
    )
    del features
    print(f'▶ X/Y · {len(available):,}/{len(ratings):,} эмбеддингов · '
          f'{data[0].shape[1]:,} признаков · {encoder.device}', flush=True)
    groups = project_groups(available, components)
    print(f'✓ Группировка · {len(groups):,} групп · порог pHash ≤ {TRAINING_PHASH_MAX_BITS} бит', flush=True)
    if args.layers is not None:
        fit_evaluated_head(
            args, encoder, axes, data, groups, [row.md5 for row in available],
            phashes=[row.phash for row in available],
        )
        return

    if evaluate_on_train:
        train_data = valid_data = data
    else:
        train, valid = split_groups(groups, args.val_fraction, args.seed)
        train_data = tuple(tensor[train] for tensor in data)
        valid_data = tuple(tensor[valid] for tensor in data)
    evaluation = {
        "scope": "training_set" if evaluate_on_train else "holdout",
        "images": len(valid_data[0]),
    }
    evaluation_label = "на обучающих данных" if evaluate_on_train else "на отложенной выборке"
    print(
        f"Обучение на {len(train_data[0])} изображениях, "
        f"оценка {evaluation_label} ({evaluation['images']}).", flush=True
    )
    fit_mlp(args, encoder, axes, train_data, valid_data, evaluation)


def fit_linear_head(args, data, groups, val_fraction):
    indices = sorted(index for group in groups for index in group)
    inputs, targets = (tensor[indices] for tensor in data)
    train_data = valid_data = (inputs, targets)
    if val_fraction:
        train, valid = split_groups(groups, val_fraction, args.seed)
        train_data = tuple(tensor[train] for tensor in data)
        valid_data = tuple(tensor[valid] for tensor in data)

    if args.head == "huber":
        options, _ = select_huber(*train_data, *valid_data)
        weights, biases = huber_parameters(inputs, targets, options)
        alphas, deltas = zip(*options)
        settings = {"alphas": list(alphas), "huber_deltas": list(deltas)}
    else:
        alphas, _ = select_ridge(*train_data, *valid_data)
        weights, biases = ridge_parameters(inputs, targets, alphas)
        settings = {"alphas": list(alphas)}
    scales = torch.arange(targets.shape[1])
    head = linear_head(inputs.shape[1]).eval()
    head.load_state_dict({"1.weight": weights[scales, scales].float(), "1.bias": biases[scales, scales].float()})
    return head, settings


def axis_mae(predictions, targets):
    x, y = (denormalize(predictions) - denormalize(targets)).abs().mean(0).tolist()
    return {"x": x, "y": y}


def xy_loss(predictions, targets, gap_loss_weight=0.0):
    beta = 1.5 / (SCORE_MAX - SCORE_MIN)
    loss = F.smooth_l1_loss(predictions, targets, beta=beta)
    if gap_loss_weight:
        gaps = predictions[:, 0] - predictions[:, 1]
        target_gaps = targets[:, 0] - targets[:, 1]
        loss = loss + gap_loss_weight * F.smooth_l1_loss(gaps, target_gaps, beta=beta)
    return loss


def mlp_refit_epochs(best_epoch, train_size, full_size, batch_size):
    # Match optimizer steps, including the last partial batch in each split.
    steps = best_epoch * math.ceil(train_size / batch_size)
    matched = max(1, round(steps / math.ceil(full_size / batch_size)))
    cap = max(best_epoch + FINAL_MLP_EXTRA_EPOCHS, round(best_epoch * 1.5))
    return min(cap, matched)


def _epoch_lr(args, epoch, planned_epochs):
    if not getattr(args, "cosine_lr", False) or planned_epochs == 1:
        return args.lr
    phase = math.pi * (epoch - 1) / (planned_epochs - 1)
    return args.lr * (.05 + .475 * (1 + math.cos(phase)))


@torch.no_grad()
def _average_weights(args, parameters, average, epoch, planned_epochs):
    """Return evaluation weights without changing the optimizer's live parameters."""
    decay = getattr(args, "ema_decay", 0.0)
    window = getattr(args, "swa_epochs", 0)
    start = max(1, planned_epochs - window + 1)
    if not decay and epoch < start:
        return None
    if average is None:
        return [p.detach().clone() for p in parameters]
    fraction = 1 - decay if decay else 1 / (epoch - start + 1)
    for avg, p in zip(average, parameters, strict=True):
        avg.lerp_(p, fraction)
    return average


def train_mlp_axis(
    model, inputs, targets, args, device, seed, epochs, validation=None, *, series="Обучение X/Y", chart_epochs=None,
    fixed_epochs=False, restore_best=True,
):
    if not fixed_epochs:
        epochs = max(epochs, MIN_SEPARATE_MLP_EPOCHS)
    torch.manual_seed(seed)
    model.cpu()
    for layer in model.modules():
        if isinstance(layer, torch.nn.Linear):
            layer.reset_parameters()
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    gap_weight = getattr(args, "gap_loss_weight", 0.0)
    loader = xy_training_batches(inputs, targets, device, args.batch_size)
    if validation is not None:
        valid_inputs, valid_targets = (tensor.to(device) for tensor in validation)
    best_mae, best_epoch, best_state = float("inf"), 0, None
    names = tuple(name for name, _ in model.named_parameters())
    average = None
    for epoch in range(1, epochs + 1):
        optimizer.param_groups[0]["lr"] = _epoch_lr(args, epoch, epochs)
        model.train()
        loss_sum = torch.zeros((), device=device) if REPORT_TRAINING_LOSS else None
        for batch, labels in loader:
            optimizer.zero_grad(set_to_none=True)
            prediction = model(batch.to(device))
            loss = xy_loss(prediction, labels.to(device), gap_weight)
            loss.backward()
            optimizer.step()
            if loss_sum is not None:
                loss_sum.add_(loss.detach(), alpha=len(batch))
        if loss_sum is not None:
            report_training_loss(series, "Smooth L1", epoch, loss_sum.item() / len(inputs), chart_epochs or epochs)

        average = _average_weights(args, model.parameters(), average, epoch, epochs)
        if validation is not None:
            model.eval()
            with torch.no_grad():
                if average is None:
                    prediction = model(valid_inputs)
                else:
                    state = dict(zip(names, average, strict=True))
                    prediction = torch.func.functional_call(model, state, (valid_inputs,))
                mae = F.l1_loss(prediction, valid_targets).item()
            if mae < best_mae:
                best_mae, best_epoch = mae, epoch
                if restore_best:
                    weights = model.state_dict() if average is None else state
                    best_state = {key: value.detach().clone() for key, value in weights.items()}
            elif (epoch >= MIN_SEPARATE_MLP_EPOCHS and best_epoch > 0
                  and args.patience and epoch - best_epoch >= args.patience):
                break

    if validation is None:
        if average is not None:
            model.load_state_dict(dict(zip(names, average, strict=True)))
        return epochs
    if best_epoch == 0:
        raise RuntimeError("Не удалось получить конечную MAE для раздельной MLP.")
    if restore_best:
        model.load_state_dict(best_state)
    return best_epoch


def _mlp_settings(args, epochs):
    settings = {
        "architecture_version": FUSION_PRESETS[args.backbone].version,
        "learning_rate": args.lr, "epochs": epochs,
        "hidden_widths": args.hidden_widths, "dropout": args.dropout,
    }
    if len(set(args.hidden_widths)) == 1:
        settings.update(hidden_width=args.hidden_widths[0], hidden_depth=len(args.hidden_widths))
    for key in ("cosine_lr", "input_dropout", "swa_epochs", "ema_decay"):
        if value := getattr(args, key, None):
            settings[key] = value
    return settings


@dataclass
class _XYLane:
    model: torch.nn.Sequential
    axis: int
    series: str
    rows: torch.Tensor
    epochs: int
    validation: torch.Tensor | None = None
    refit_rows: torch.Tensor | None = None
    best_epoch: int = 0
    generator: torch.Generator | None = None


def _shuffled_rows(rows, generator):
    # Match the scalar DataLoader's base seed and RandomSampler seed without
    # constructing a loader (or a copy of the embeddings) for each fold.
    _, seed = torch.empty(2, dtype=torch.int64).random_(generator=generator).tolist()
    return rows[torch.randperm(len(rows), generator=torch.Generator().manual_seed(seed))]


def _padded_rows(rows, device):
    width = max(map(len, rows))
    indices = torch.empty((len(rows), width), dtype=torch.long)
    for dest, source in zip(indices, rows, strict=True):
        dest[:len(source)] = source
        dest[len(source):] = source[0]
    return indices.to(device)


def _lane_forward(bank, rows, parameters, dropout=0., input_dropout=0.):
    h = bank.index_select(0, rows.reshape(-1)).view(*rows.shape, -1)
    if input_dropout:
        h = F.dropout(h, p=input_dropout)
    for i in range(0, len(parameters), 2):
        h = torch.bmm(h, parameters[i].transpose(1, 2)) + parameters[i + 1].unsqueeze(1)
        if i + 2 < len(parameters):
            h = F.gelu(h)
            if dropout:
                h = F.dropout(h, p=dropout)
    return h.squeeze(-1).sigmoid()


@torch.no_grad()
def _lane_optimizer(args, lanes, device):
    # All layers share a lane dimension. Give AdamW disjoint views with their
    # own step counters so a missing tail batch cannot advance momentum/decay.
    # A constant LR lets unequal refit durations share the same optimizer group.
    horizon = max(lane.epochs for lane in lanes)
    per_lane = getattr(args, "cosine_lr", False) or getattr(args, "swa_epochs", 0)

    def schedule(lane):
        return math.ceil(len(lane.rows) / args.batch_size), lane.epochs if per_lane else horizon

    lanes.sort(key=schedule)
    parameters = [
        torch.nn.Parameter(torch.stack(tensors).to(device))
        for tensors in zip(*(lane.model.parameters() for lane in lanes), strict=True)
    ]
    groups = []
    start = 0
    for (steps, epochs), members in groupby(lanes, key=schedule):
        stop = start + len(list(members))
        span = slice(start, stop)
        groups.append(dict(params=[p[span].detach() for p in parameters], span=span, steps=steps,
                           epochs=epochs, average=None))
        start = stop
    return parameters, torch.optim.AdamW(groups, lr=args.lr)


@torch.no_grad()
def _lane_maes(bank, targets, axes, parameters, valid, mask):
    errors = torch.zeros(len(axes), device=bank.device)
    for rows, weights in zip(valid.split(256, dim=1), mask.split(256, dim=1)):
        diff = F.l1_loss(_lane_forward(bank, rows, parameters), targets[rows, axes], reduction="none")
        errors.add_((diff * weights).sum(1))
    return (errors / mask.sum(1)).tolist()


def _train_xy_lanes(args, bank, targets, lanes):
    """Run one tuning or fixed-length pass over independent fold/axis models."""
    device = bank.device
    tuning = lanes[0].validation is not None
    for lane in lanes:
        torch.manual_seed(args.seed + 1000 * lane.axis)
        for layer in lane.model:
            if isinstance(layer, torch.nn.Linear):
                layer.reset_parameters()
        lane.generator = torch.Generator().set_state(torch.get_rng_state())

    parameters, optimizer = _lane_optimizer(args, lanes, device)
    axes = torch.tensor([lane.axis for lane in lanes], device=device)[:, None]
    sizes = torch.tensor([len(lane.rows) for lane in lanes], device=device)[:, None]
    mask = torch.arange(max(len(lane.rows) for lane in lanes), device=device) < sizes
    if tuning:
        valid = _padded_rows([lane.validation for lane in lanes], device)
        counts = torch.tensor([len(lane.validation) for lane in lanes], device=device)
        valid_mask = torch.arange(valid.shape[1], device=device) < counts[:, None]
    best_mae = [math.inf] * len(lanes)
    snapshots = [None] * len(lanes)
    finished = [False] * len(lanes)
    input_dropout = getattr(args, "input_dropout", 0.)
    average = None
    for epoch in range(1, max(lane.epochs for lane in lanes) + 1):
        for group in optimizer.param_groups:
            group["lr"] = _epoch_lr(args, epoch, group["epochs"])
        order = _padded_rows([_shuffled_rows(lane.rows, lane.generator) for lane in lanes], device)
        totals = torch.zeros(len(lanes), device=device) if REPORT_TRAINING_LOSS else None
        batches = zip(order.split(args.batch_size, dim=1), mask.split(args.batch_size, dim=1))
        for step, (rows, weights) in enumerate(batches):
            for p in parameters:
                p.grad = None
            prediction = _lane_forward(bank, rows, parameters, args.dropout, input_dropout)
            errors = F.smooth_l1_loss(prediction, targets[rows, axes], reduction="none",
                                      beta=1.5 / (SCORE_MAX - SCORE_MIN))
            sums = (errors * weights).sum(1)
            (sums / weights.sum(1).clamp_min(1)).sum().backward()
            for group in optimizer.param_groups:
                span = group["span"]
                active = step < group["steps"] and not all(finished[span])
                for view, p in zip(group["params"], parameters):
                    view.grad = p.grad[span] if active else None
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            if totals is not None:
                totals.add_(sums.detach())

        if totals is not None:
            for i, loss in enumerate((totals / sizes.flatten()).tolist()):
                if not finished[i]:
                    lane = lanes[i]
                    series = lane.series + " · подбор эпох" if tuning and lane.refit_rows is not None else lane.series
                    report_training_loss(series, "Smooth L1", epoch, loss, lane.epochs)

        if tuning:
            # Every tuning lane has the same planned duration, even when
            # patience stops some lanes earlier than others.
            average = _average_weights(args, parameters, average, epoch, lanes[0].epochs)
            evaluation = average or parameters
            maes = _lane_maes(bank, targets, axes, evaluation, valid, valid_mask)
            for i, lane in enumerate(lanes):
                if finished[i]:
                    continue
                if maes[i] < best_mae[i]:
                    best_mae[i], lane.best_epoch = maes[i], epoch
                    if lane.refit_rows is None:
                        snapshots[i] = [p[i].detach().clone() for p in evaluation]
                elif (epoch >= MIN_SEPARATE_MLP_EPOCHS and lane.best_epoch and args.patience
                      and epoch - lane.best_epoch >= args.patience):
                    finished[i] = True
        else:
            for group in optimizer.param_groups:
                span = group["span"]
                if all(finished[span]):
                    continue
                group["average"] = _average_weights(args, group["params"], group["average"], epoch, group["epochs"])
                weights = group["average"] or group["params"]
                for i in range(span.start, span.stop):
                    if epoch == lanes[i].epochs:
                        snapshots[i] = [p[i - span.start].clone() for p in weights]
                        finished[i] = True
        if all(finished):
            break

    with torch.no_grad():
        for lane, snapshot in zip(lanes, snapshots):
            if tuning and not lane.best_epoch:
                raise RuntimeError("Не удалось получить конечную MAE для раздельной MLP.")
            if snapshot is not None:
                for p, value in zip(lane.model.parameters(), snapshot, strict=True):
                    p.copy_(value)


def _fit_separate_mlp_batched(args, bank, targets, partitions, *, refit=True):
    """Train two lanes per partition using a single, already normalized feature bank."""
    tuning, fixed, results = [], [], []
    for groups, fraction, stage in partitions:
        full = torch.tensor(sorted(index for group in groups for index in group))
        requested = (getattr(args, "epochs_x", None), getattr(args, "epochs_y", None))
        split = fraction > 0 and len(groups) > 1 and None in requested
        train, valid = map(torch.tensor, split_groups(groups, fraction, args.seed)) if split else (full, full)
        head = SeparateMLPHead(bank.shape[1], hidden_widths=args.hidden_widths, dropout=args.dropout)
        axes = {}
        for axis, name in enumerate(("x", "y")):
            series = f"{stage} · {name.upper()}"
            epochs = requested[axis] or max(args.epochs, MIN_SEPARATE_MLP_EPOCHS)
            lane = _XYLane(getattr(head, name), axis, series, full, epochs)
            axes[name] = lane
            if requested[axis] is not None:
                fixed.append(lane)
            else:
                lane.rows, lane.validation = train, valid
                if split and refit:
                    lane.refit_rows = full
                tuning.append(lane)
        results.append((head, axes))
    if tuning:
        _train_xy_lanes(args, bank, targets, tuning)
        for lane in tuning:
            lane.epochs = lane.best_epoch
            if lane.refit_rows is not None:
                lane.epochs = mlp_refit_epochs(lane.best_epoch, len(lane.rows), len(lane.refit_rows), args.batch_size)
                lane.rows, lane.validation = lane.refit_rows, None
                fixed.append(lane)
    if fixed:
        _train_xy_lanes(args, bank, targets, fixed)
    return [(head.eval(), _mlp_settings(args, {name: lane.epochs for name, lane in axes.items()}))
            for head, axes in results]


def _independent_axes(args):
    return not getattr(args, "shared_trunk", False) and getattr(args, "gap_loss_weight", 0.) == 0


def fit_separate_head(args, data, groups, val_fraction, device, *, refit=False, stage="Итоговая модель"):
    inputs, targets = data
    if _independent_axes(args):
        bank = F.layer_norm(inputs.to(device), (inputs.shape[1],))
        return _fit_separate_mlp_batched(
            args, bank, targets.to(device), [(groups, val_fraction, stage)], refit=refit,
        )[0]

    shared = getattr(args, "shared_trunk", False)
    gap_weight = getattr(args, "gap_loss_weight", 0.0)
    if not math.isfinite(gap_weight) or gap_weight < 0:
        raise ValueError("gap_loss_weight must be finite and non-negative.")
    requested = getattr(args, "epochs_x", None)
    if requested != getattr(args, "epochs_y", None):
        raise ValueError("Joint X/Y training requires matching epoch counts for both axes.")
    head_type = SharedTrunkMLPHead if shared else SeparateMLPHead
    head = head_type(inputs.shape[1], hidden_widths=args.hidden_widths, dropout=args.dropout)
    input_dropout = getattr(args, "input_dropout", 0.)
    if input_dropout:
        for layer in head.modules():
            if isinstance(layer, torch.nn.LayerNorm):
                layer.register_forward_hook(lambda module, _, output: F.dropout(output, input_dropout, module.training))
    indices = sorted(index for group in groups for index in group)
    series = f"{stage} · XY"
    if requested is None:
        train, valid = split_groups(groups, val_fraction, args.seed) if val_fraction else (indices, indices)
        refit = refit and val_fraction > 0
        epochs = train_mlp_axis(
            head, inputs[train], targets[train], args, device, args.seed, args.epochs,
            validation=(inputs[valid], targets[valid]),
            series=f"{series} · подбор эпох" if refit else series, restore_best=not refit,
        )
        if refit:
            requested = mlp_refit_epochs(epochs, len(train), len(indices), args.batch_size)
    if requested is not None:
        epochs = train_mlp_axis(
            head, inputs[indices], targets[indices], args, device, args.seed, requested,
            series=series, fixed_epochs=True,
        )
    if shared:
        head = head.cpu().to_separate_mlp_head()
    settings = _mlp_settings(args, {"x": epochs, "y": epochs})
    settings.update(shared_trunk=shared, gap_loss_weight=gap_weight)
    return head.cpu().eval(), settings


def fit_xy_head(args, data, groups, device, stage, *, refit=False):
    fraction = args.val_fraction if len(groups) > 1 else 0
    if args.head == SEPARATE_MLP_HEAD_KIND:
        return fit_separate_head(args, data, groups, fraction, device, refit=refit, stage=stage)
    return fit_linear_head(args, data, groups, fraction)


def _fold_partition(folds, number, args):
    groups = [group for partition in folds[:number] + folds[number + 1:] for group in partition]
    count = sum(map(len, folds[number]))
    stage = f"OOF, фолд {number + 1}/{len(folds)}"
    print(f"{stage} · проверка {count} изображений.", flush=True)
    return groups, args.val_fraction if len(groups) > 1 else 0, stage


@torch.inference_mode()
def _predict_normalized(head, inputs):
    return torch.cat((head.x[1:](inputs), head.y[1:](inputs)), dim=1)


@torch.inference_mode()
def _fold_predictions(head, data, fold, stage, *, normalized=False):
    inputs, targets = data
    valid = [index for group in fold for index in group]
    predictions = _predict_normalized(head, inputs[valid]) if normalized else head(inputs[valid])
    mae = axis_mae(predictions, targets[valid])
    print(f"{stage} · MAE X {mae['x']:.2f} · MAE Y {mae['y']:.2f}", flush=True)
    return predictions


def evaluate_xy_fold(data, folds, number, args, device):
    train_groups, _, stage = _fold_partition(folds, number, args)
    head, _ = fit_xy_head(args, data, train_groups, device, stage, refit=True)
    return number, _fold_predictions(head, data, folds[number], stage).tolist()


def fit_evaluated_head(args, encoder, axes, data, groups, md5s, *, phashes=None):
    inputs, targets = data
    device = encoder.device

    print(f"Обучение итоговой головы на {len(inputs)} изображениях.", flush=True)
    batched = args.head == SEPARATE_MLP_HEAD_KIND and _independent_axes(args)
    if batched:
        bank = F.layer_norm(inputs.to(device), (inputs.shape[1],))
        labels = targets.to(device)
        final = (groups, args.val_fraction, "Итоговая модель")
        head, settings = _fit_separate_mlp_batched(args, bank, labels, [final])[0]
    else:
        head, settings = fit_xy_head(args, data, groups, device, "Итоговая модель", refit=True)
    if args.head == SEPARATE_MLP_HEAD_KIND:
        hidden_layers = " → ".join(map(str, args.hidden_widths))
        print(
            f"Архитектура {settings['architecture_version']} · {hidden_layers} · dropout {args.dropout:g} · "
            f"lr {args.lr:g} · эпохи X {settings['epochs']['x']}, Y {settings['epochs']['y']}.",
            flush=True,
        )
    folds = grouped_folds(groups, args.seed)
    oof_predictions = torch.full_like(targets, torch.nan)
    started = monotonic()
    if batched:
        workers = int(bool(folds))
        partitions = [_fold_partition(folds, number, args) for number in range(len(folds))]
        models = _fit_separate_mlp_batched(args, bank, labels, partitions) if folds else []
        normalized = bank.cpu()
        results = (
            (number, _fold_predictions(model, (normalized, targets), folds[number], partitions[number][2], normalized=True))
            for number, (model, _) in enumerate(models)
        )
        del models, bank, labels
    else:
        workers = training_workers(device, len(folds))
        jobs = [(folds, number, args, device) for number in range(len(folds))]
        if workers > 1:
            print(f"OOF X/Y · Metal · {workers} фолдов одновременно", flush=True)
            results = parallel_training(data, evaluate_xy_fold, jobs, workers)
        else:
            results = (evaluate_xy_fold(data, *job) for job in jobs)
    for done, (number, predictions) in enumerate(results, 1):
        valid = [index for group in folds[number] for index in group]
        oof_predictions[valid] = torch.as_tensor(predictions, dtype=targets.dtype)
        print(f'✓ OOF X/Y {done}/{len(folds)} · фолд {number + 1} · {len(valid):,} прогнозов · '
              f'прошло {monotonic() - started:.1f} с', flush=True)

    if folds and not torch.isfinite(oof_predictions).all():
        raise RuntimeError("Missing or non-finite X/Y OOF predictions.")
    with torch.inference_mode():
        predictions = _predict_normalized(head, normalized) if batched else head(inputs)
        if not torch.isfinite(predictions).all():
            raise RuntimeError("Non-finite X/Y training predictions.")
        train_mae = axis_mae(predictions, targets)
        oof_mae = axis_mae(oof_predictions, targets) if folds else None
    atomic_save(
        {
            "head": checked_head_state(head.state_dict()),
            "trained_at": datetime.now(UTC).isoformat(),
            "encoder": encoder.signature,
            "backbone": encoder.backbone,
            "image_size": encoder.image_size,
            "axes": axes,
            "blocks": list(args.layers),
            "head_kind": args.head,
            **settings,
            "oof_predictions": dict(zip(md5s, denormalize(oof_predictions).tolist())) if folds else {},
            "xy_training_samples": list(zip(md5s, phashes if phashes is not None else [""] * len(md5s), strict=True)),
            "evaluation": {
                "train_mae": {"images": len(inputs)},
                "oof_mae": {
                    "images": len(inputs) if folds else 0, "folds": len(folds),
                    "workers": workers,
                    "phash_max_bits": TRAINING_PHASH_MAX_BITS,
                },
            },
            "metrics": {"train_mae": train_mae, "oof_mae": oof_mae},
        },
        args.output,
    )
    print(
        f"Сохранён {args.output} · {args.head.capitalize()}, блоки {', '.join(map(str, args.layers))}.",
        flush=True,
    )
    print(f"train_mae · X {train_mae['x']:.2f} · Y {train_mae['y']:.2f} · {len(inputs)} изображений.", flush=True)
    if oof_mae is not None:
        print(
            f"oof_mae · X {oof_mae['x']:.2f} · Y {oof_mae['y']:.2f} · "
            f"{len(inputs)} изображений, {len(folds)} фолдов.", flush=True
        )
    else:
        print("Для oof_mae нужны как минимум две группы изображений.", flush=True)


def fit_mlp(args, encoder, axes, train_data, valid_data, evaluation):
    torch.manual_seed(args.seed)
    loader = tensor_loader(*train_data, batch_size=args.batch_size, shuffle=True)
    valid_loader = tensor_loader(*valid_data, batch_size=args.batch_size)
    train_size, valid_size = len(loader.dataset), len(valid_loader.dataset)
    head = score_head(encoder.legacy_dim).to(encoder.device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr)
    best_loss, best_epoch = float("inf"), 0
    best = None

    for epoch in range(1, args.epochs + 1):
        optimizer.param_groups[0]["lr"] = _epoch_lr(args, epoch, args.epochs)
        head.train()
        train_loss = 0.0
        for inputs, targets in loader:
            prediction = head(inputs.to(encoder.device))
            loss = F.mse_loss(prediction, targets.to(encoder.device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(inputs)

        head.eval()
        valid_loss = 0.0
        errors = torch.zeros(2)
        with torch.no_grad():
            for inputs, targets in valid_loader:
                prediction = head(inputs.to(encoder.device)).cpu()
                valid_loss += F.mse_loss(prediction, targets).item() * len(inputs)
                errors += (denormalize(prediction) - denormalize(targets)).abs().sum(0)
        valid_loss /= valid_size
        mae_x, mae_y = (errors / valid_size).tolist()
        print(
            f"Эпоха {epoch:3d}: MSE {train_loss / train_size:.4f} / {valid_loss:.4f}, "
            f"MAE X {mae_x:.2f} · Y {mae_y:.2f}", flush=True
        )

        if valid_loss < best_loss:
            best_loss, best_epoch = valid_loss, epoch
            best = {
                "head": {name: value.detach().cpu().clone() for name, value in head.state_dict().items()},
                "encoder": encoder.signature,
                "backbone": encoder.backbone,
                "image_size": encoder.image_size,
                "axes": axes,
                "epoch": epoch,
                "evaluation": evaluation,
                "metrics": {"mse": valid_loss, "mae_x": mae_x, "mae_y": mae_y},
            }
        elif epoch - best_epoch >= args.patience:
            break

    if best is None:
        raise RuntimeError("Во время обучения не удалось получить конечную оценку на валидации.")
    checked_head_state(best["head"])
    best["trained_at"] = datetime.now(UTC).isoformat()
    atomic_save(best, args.output)
    metrics = best["metrics"]
    print(
        f"Сохранён {args.output}, эпоха {best_epoch}, "
        f"MAE X {metrics['mae_x']:.2f} · Y {metrics['mae_y']:.2f}.", flush=True
    )
