"""Build and persist embedding-based near-duplicate / variant pairs for Arena."""

import json
import math
import os
import re
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

import arena_data
import monembeddb
from model import FUSION_V03_BACKBONE, fuse_features, pick_device

ARENA_VARIANTS_FILENAME = "arena-variants.json"
VARIANT_MIN_SIMILARITY = 0.93
VARIANT_HARD_SIMILARITY = 0.96
VARIANT_PRIOR_STD_MIN = 60.0
VARIANT_PRIOR_STD_MAX = 110.0
VARIANT_TOP_K = 16
VARIANT_MAX_TOP_K = 200
_MD5_RE = re.compile(r"^[0-9a-f]{32}$")
_BLOCK_ROWS = 1024


def canonicalize_variant_pairs(
    pairs, *, min_similarity: float = VARIANT_MIN_SIMILARITY,
) -> list[tuple[str, str, float]]:
    best: dict[tuple[str, str], float] = {}
    for entry in pairs:
        a, b, sim = entry
        if not isinstance(a, str) or not isinstance(b, str):
            raise ValueError("Некорректные MD5 в паре вариантов.")
        a = a.lower()
        b = b.lower()
        if not _MD5_RE.fullmatch(a) or not _MD5_RE.fullmatch(b):
            raise ValueError("Некорректный формат MD5 в паре вариантов.")
        if isinstance(sim, bool) or not isinstance(sim, (int, float)):
            raise ValueError("Некорректное сходство в паре вариантов.")
        score = float(sim)
        if not math.isfinite(score) or score > 1.0 + 1e-5:
            raise ValueError("Некорректное сходство в паре вариантов.")
        if a == b:
            continue
        score = min(1.0, score)
        if score < min_similarity:
            continue
        key = (a, b) if a < b else (b, a)
        previous = best.get(key)
        if previous is None or score > previous:
            best[key] = score
    return [(a, b, score) for (a, b), score in sorted(best.items())]


def read_arena_variants(
    path: Path, *, min_similarity: float = VARIANT_MIN_SIMILARITY,
) -> list[tuple[str, str, float]]:
    if not path.is_file():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or type(data.get("version")) is not int or data.get("version") != 1:
            raise ValueError
        raw_pairs = data.get("pairs")
        if not isinstance(raw_pairs, list):
            raise ValueError
        parsed = []
        for entry in raw_pairs:
            if not isinstance(entry, list) or len(entry) != 3:
                raise ValueError
            a, b, sim = entry
            parsed.append((a, b, sim))
        return canonicalize_variant_pairs(parsed, min_similarity=min_similarity)
    except (OSError, ValueError, TypeError, RecursionError, json.JSONDecodeError) as error:
        raise ValueError(f"Некорректный файл вариантов Арены {path}.") from error


def write_arena_variants(
    path: Path,
    pairs,
    *,
    min_similarity: float = VARIANT_MIN_SIMILARITY,
    hard_similarity: float = VARIANT_HARD_SIMILARITY,
    top_k: int = VARIANT_TOP_K,
    embedding_count: int | None = None,
) -> list[tuple[str, str, float]]:
    normalized = canonicalize_variant_pairs(pairs, min_similarity=min_similarity)
    payload = {
        "version": 1,
        "min_similarity": float(min_similarity),
        "hard_similarity": float(hard_similarity),
        "top_k": int(top_k),
        "embedding_count": int(embedding_count) if embedding_count is not None else None,
        "updated_at": datetime.now(UTC).isoformat(),
        "pairs": [[a, b, sim] for a, b, sim in normalized],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    with arena_data.arena_lock(path.parent / "arena"), arena_data.arena_lock(path):
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=path.parent, delete=False,
            ) as stream:
                temporary = Path(stream.name)
                stream.write(raw)
                stream.flush()
                os.fsync(stream.fileno())
            temporary.replace(path)
            temporary = None
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    return normalized


@torch.inference_mode()
def compute_variant_pairs(
    md5s,
    embeddings: torch.Tensor,
    *,
    min_similarity: float = VARIANT_MIN_SIMILARITY,
    top_k: int = VARIANT_TOP_K,
    device: str | torch.device = "cpu",
    block_rows: int = _BLOCK_ROWS,
) -> list[tuple[str, str, float]]:
    if not math.isfinite(min_similarity) or not VARIANT_MIN_SIMILARITY <= min_similarity <= 1.0:
        raise ValueError(f"min_similarity должен быть в диапазоне [{VARIANT_MIN_SIMILARITY:.2f}, 1].")
    if not isinstance(top_k, int) or isinstance(top_k, bool) or not 1 <= top_k <= VARIANT_MAX_TOP_K:
        raise ValueError(f"top_k должен быть в диапазоне [1, {VARIANT_MAX_TOP_K}].")
    keys = [str(md5).lower() for md5 in md5s]
    if len(keys) != len(embeddings):
        raise ValueError("Число MD5 должно совпадать с числом эмбеддингов.")
    if len(set(keys)) != len(keys):
        raise ValueError("В списке MD5 для поиска вариантов есть дубликаты.")
    if len(keys) < 2:
        return []
    vectors = embeddings.detach().to(dtype=torch.float32, device="cpu")
    if vectors.ndim != 2 or vectors.shape[1] == 0:
        raise ValueError("Ожидается двумерная матрица эмбеддингов.")
    norms = vectors.norm(dim=1)
    valid_mask = torch.isfinite(vectors).all(dim=1) & (norms > 0)
    if not valid_mask.all():
        keep = valid_mask.nonzero(as_tuple=True)[0].tolist()
        keys = [keys[i] for i in keep]
        vectors = vectors[keep]
    if len(keys) < 2:
        return []

    target_device = torch.device(device)
    unit = F.normalize(vectors, dim=1).to(target_device)
    n = len(keys)
    k = min(int(top_k), n - 1)
    best: dict[tuple[str, str], float] = {}
    for start in range(0, n, block_rows):
        end = min(n, start + block_rows)
        sims = (unit[start:end] @ unit.T).clamp_(-1.0, 1.0)
        sims.masked_fill_(sims >= 1.0 - 1e-6, 1.0)
        row_idx = torch.arange(end - start, device=target_device)
        sims[row_idx, row_idx + start] = -2.0
        top_vals, top_idx = torch.topk(sims, k=k, dim=1)
        vals_cpu = top_vals.cpu().tolist()
        idx_cpu = top_idx.cpu().tolist()
        for offset, (row_vals, row_idx_list) in enumerate(zip(vals_cpu, idx_cpu, strict=True)):
            i = start + offset
            left_md5 = keys[i]
            for val, j in zip(row_vals, row_idx_list, strict=True):
                if val < min_similarity:
                    break
                right_md5 = keys[j]
                if left_md5 == right_md5:
                    continue
                pair = (left_md5, right_md5) if left_md5 < right_md5 else (right_md5, left_md5)
                score = min(1.0, float(val))
                prev = best.get(pair)
                if prev is None or score > prev:
                    best[pair] = score
    return [(a, b, score) for (a, b), score in sorted(best.items())]


def _load_local_cached_embeddings(items, cache_dir: Path | None) -> dict[str, torch.Tensor]:
    if cache_dir is None or not cache_dir.is_dir():
        return {}
    import bench_heads
    import import_model
    import train

    encoder = bench_heads.cache_encoder(FUSION_V03_BACKBONE, torch.device("cpu"))
    dim = monembeddb.FUSION_DIM
    rows = [SimpleNamespace(md5=item.md5, sha256=item.sha256) for item in items]
    features = import_model.runtime_embeddings(
        cache_dir, encoder.signature, dim, [row for row in rows if row.sha256],
    )
    fused_dir = train.fusion_cache_dir(cache_dir, encoder.signature)
    siglip_dir = cache_dir / encoder.siglip_signature
    for row in rows:
        md5 = row.md5
        if md5 in features:
            continue
        name = f"{md5}.pt"
        vector = bench_heads.cache_entry(train.read_embedding, fused_dir / name, dim)
        if vector is not None:
            features[md5] = vector.to(dtype=torch.float32)
            continue
        attention = bench_heads.cache_entry(train.read_embedding, siglip_dir / name, encoder.siglip_dim)
        if attention is not None:
            dino = bench_heads.cache_entry(train.cached_dino_features, [md5], encoder.dino, cache_dir, encoder.blocks)
            if dino and md5 in dino:
                fused = fuse_features(dino[md5].float(), attention.float())
                if fused.shape == (dim,) and torch.isfinite(fused).all():
                    features[md5] = fused
    return features


def sync_arena_variants(
    arena_dir: Path,
    *,
    monembeddb_url: str | None = None,
    monembeddb_ssh: str | None = None,
    cache_dir: Path | None = None,
    min_similarity: float = VARIANT_MIN_SIMILARITY,
    top_k: int = VARIANT_TOP_K,
    device: str = "auto",
    recompute: bool = True,
    mode: str | None = None,
    prior_std: float | None = None,
) -> tuple[list[tuple[str, str, float]], int]:
    from import_training import recompute_arena_files

    if not math.isfinite(min_similarity) or not VARIANT_MIN_SIMILARITY <= min_similarity <= 1.0:
        raise ValueError(f"min_similarity должен быть в диапазоне [{VARIANT_MIN_SIMILARITY:.2f}, 1].")
    if not isinstance(top_k, int) or isinstance(top_k, bool) or not 1 <= top_k <= VARIANT_MAX_TOP_K:
        raise ValueError(f"top_k должен быть в диапазоне [1, {VARIANT_MAX_TOP_K}].")
    if mode is not None and mode not in ("bt-map", "elo-replay"):
        raise ValueError(f"Неизвестный режим пересчёта Elo: {mode}.")
    if prior_std is not None:
        arena_data._bt_precision(prior_std)

    items_path = arena_dir / arena_data.ARENA_ITEMS_FILENAME
    items = arena_data.read_arena_items(items_path)
    if not items:
        raise ValueError(f"В {items_path} нет изображений Арены.")

    features: dict[str, torch.Tensor] = {}
    if monembeddb_url or monembeddb_ssh:
        rows = [SimpleNamespace(md5=item.md5, sha256=item.sha256) for item in items]
        print(f"MonEmbedDB · запрашиваю эмбеддинги для {len(rows)} изображений Арены…", flush=True)
        with monembeddb.session(monembeddb_url, monembeddb_ssh) as conn:
            for start in range(0, len(rows), monembeddb.BATCH_SIZE):
                features.update(monembeddb.read_batch(conn, rows[start:start + monembeddb.BATCH_SIZE]))
        print(f"MonEmbedDB · получено {len(features)} из {len(rows)}.", flush=True)

    missing_items = [item for item in items if item.md5 not in features]
    if missing_items and cache_dir is not None:
        local = _load_local_cached_embeddings(missing_items, cache_dir)
        if local:
            features.update(local)
            print(f"Локальный кеш · добавлено {len(local)} эмбеддингов.", flush=True)

    if len(features) < 2:
        raise ValueError(
            "Недостаточно эмбеддингов для построения пар вариантов. "
            "Укажите --monembeddb-url / --monembeddb-ssh или --cache."
        )

    ordered_md5s = sorted(features)
    matrix = torch.stack([features[md5] for md5 in ordered_md5s])
    del features
    resolved_device = pick_device(device)
    print(
        f"Поиск пар вариантов · {len(ordered_md5s)} эмбеддингов · cos >= {min_similarity:.2f} · "
        f"top_k={top_k} · {resolved_device}",
        flush=True,
    )
    pairs = compute_variant_pairs(
        ordered_md5s, matrix, min_similarity=min_similarity, top_k=top_k, device=resolved_device,
    )
    del matrix
    out_path = arena_dir / ARENA_VARIANTS_FILENAME
    with arena_data.arena_lock(arena_dir / "arena"):
        active_md5s = {item.md5 for item in arena_data.read_arena_items(items_path)}
        missing_md5s = active_md5s.difference(ordered_md5s)
        pairs = [(a, b, sim) for a, b, sim in pairs if a in active_md5s and b in active_md5s]
        if missing_md5s:
            pairs.extend(
                (a, b, sim) for a, b, sim in read_arena_variants(out_path, min_similarity=min_similarity)
                if a in active_md5s and b in active_md5s and (a in missing_md5s or b in missing_md5s)
            )
        written = write_arena_variants(
            out_path,
            pairs,
            min_similarity=min_similarity,
            hard_similarity=VARIANT_HARD_SIMILARITY,
            top_k=top_k,
            embedding_count=len(ordered_md5s),
        )
        hard_count = sum(1 for _, _, sim in written if sim >= VARIANT_HARD_SIMILARITY)
        print(
            f"Варианты Арены · {len(written)} пар (жёстких >= {VARIANT_HARD_SIMILARITY:.2f}: {hard_count}) · {out_path}",
            flush=True,
        )
        if recompute:
            meta = arena_data.read_arena_meta(arena_dir / arena_data.ARENA_META_FILENAME) or {}
            effective_mode = mode or meta.get("rating_mode", "bt-map")
            effective_prior = prior_std if prior_std is not None else meta.get("prior_std", arena_data.BT_PRIOR_STD)
            recompute_arena_files(arena_dir, effective_mode, effective_prior)
    return written, len(ordered_md5s)
