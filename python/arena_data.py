import csv
import fcntl
import json
import math
import os
import re
import sys
import tempfile
import threading
from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path

import numpy as np

from import_model import RATINGS
from similar import PhashIndex
from train import TRAINING_PHASH_MAX_BITS, rating_groups, rating_time

ELO_CENTER = 1500.0
ELO_BOOTSTRAP_SCALE = 150.0
ELO_LOGIT_SCALE = 400.0 / math.log(10.0)
_MAX_LOG_ODDS = math.log(sys.float_info.max)
BT_PRIOR_STD = 200.0
BT_GROUP_PRIOR_STD = 75.0
VARIANT_MIN_SIMILARITY = 0.93
VARIANT_HARD_SIMILARITY = 0.96
VARIANT_PRIOR_STD_MIN = 60.0
VARIANT_PRIOR_STD_MAX = 110.0
VARIANT_GROUP_PRIOR_STD = 20.0
PHASH_GROUP_MAX_BITS = TRAINING_PHASH_MAX_BITS
_PHASH = re.compile(r"[0-9a-fA-F]{16}")
BT_MAX_ITER = 1000
BT_TOL = 1e-7
MIN_ELO_STD = 1e-3
NORM_SIGMA_SPAN = 3.0
ARENA_ITEMS_FILENAME = "arena-items.csv"
ARENA_MATCHES_FILENAME = "arena-matches.csv"
ARENA_META_FILENAME = "arena-meta.json"
ARENA_VALIDATION_FILENAME = "arena-validation.json"
ARENA_VARIANTS_FILENAME = "arena-variants.json"
ARENA_VARIANT_GROUPS_FILENAME = "arena-variant-groups.json"
ARENA_BOOTSTRAP_FILENAME = "arena-bootstrap.pt"
GALLERIES = ("default", "streaming")
MATCH_MODES = (
    "mixed", "balanced", "random", "explore", "inbox", "smart", "bridge", "top", "variants", "challenger",
    "placement", "gauntlet", "cold_spots", "disputes", "redemption", "same_artist",
)
ITEM_FIELDS = (
    "md5", "image_id", "gallery", "sha256", "phash", "rating", "label", "source",
    "init_elo", "elo", "score", "matches", "wins", "losses", "draws", "updated_at",
)
MATCH_FIELDS = (
    "match_id", "timestamp", "left_md5", "right_md5", "left_image_id", "right_image_id",
    "left_gallery", "right_gallery", "outcome", "left_elo_before", "right_elo_before",
    "left_elo_after", "right_elo_after", "k_factor", "mode", "undone",
)


@dataclass(frozen=True)
class VariantGroup:
    id: str
    primary_md5: str
    members: tuple[str, ...]
    updated_at: str = ""


@dataclass(frozen=True)
class ArenaItem:
    md5: str
    image_id: int
    gallery: str
    sha256: str = ""
    phash: str = ""
    rating: str = "unknown"
    label: int | None = None
    source: str = "import_dataset"
    init_elo: float = ELO_CENTER
    elo: float = ELO_CENTER
    score: float = 0.0
    matches: int = 0
    wins: int = 0
    losses: int = 0
    draws: int = 0
    updated_at: str = ""


@dataclass(frozen=True)
class ArenaMatch:
    match_id: str
    timestamp: str
    left_md5: str
    right_md5: str
    left_image_id: int
    right_image_id: int
    left_gallery: str
    right_gallery: str
    outcome: str
    left_elo_before: float = ELO_CENTER
    right_elo_before: float = ELO_CENTER
    left_elo_after: float = ELO_CENTER
    right_elo_after: float = ELO_CENTER
    k_factor: float = 48.0
    mode: str = "mixed"
    undone: bool = False


_locks = threading.local()


def arena_lock_path(path):
    return path.with_name(path.name + ".lock")


@contextmanager
def arena_lock(path, *, shared=False):
    # The sidecar keeps its inode when the CSV is replaced. Closing releases the lock.
    path.parent.mkdir(parents=True, exist_ok=True)
    sidecar = arena_lock_path(path)
    key = (os.getpid(), sidecar.resolve())
    exclusive = getattr(_locks, "exclusive", ())
    # A recompute can already own arena.lock when reading or publishing a checkpoint.
    if key in exclusive:
        yield
        return
    with sidecar.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH if shared else fcntl.LOCK_EX)
        if shared:
            yield
        else:
            _locks.exclusive = (*exclusive, key)
            try:
                yield
            finally:
                _locks.exclusive = exclusive


def _identity(row, prefix=""):
    md5 = row[prefix + "md5"].lower()
    image_id = row[prefix + "image_id"]
    gallery = row[prefix + "gallery"]
    if (not re.fullmatch(r"[0-9a-f]{32}", md5) or not re.fullmatch(r"[0-9]{1,20}", image_id)
            or not 0 < int(image_id) < 2**63 or gallery not in GALLERIES):
        raise ValueError
    return md5, int(image_id), gallery


def arena_image_metadata(row):
    md5, image_id, gallery = _identity(row)
    sha256, phash = row["sha256"].lower(), row["phash"].lower()
    if ((sha256 and not re.fullmatch(r"[0-9a-f]{64}", sha256))
            or (phash and not _PHASH.fullmatch(phash))
            or row["label"] not in ("", "0", "1") or row["rating"] not in RATINGS):
        raise ValueError
    return dict(md5=md5, image_id=image_id, gallery=gallery, sha256=sha256, phash=phash,
                rating=row["rating"], label=int(row["label"]) if row["label"] else None)


def _item_from_row(row):
    counts = {name: int(row[name]) for name in ("matches", "wins", "losses", "draws")}
    if (row["source"] not in ("import_dataset", "inbox", "manual")
            or any(not 0 <= count < 2**53 for count in counts.values())):
        raise ValueError
    return ArenaItem(
        **arena_image_metadata(row), source=row["source"], init_elo=float(row["init_elo"]), elo=float(row["elo"]),
        score=float(row["score"]), **counts, updated_at=row["updated_at"],
    )


def _match_from_row(row):
    left_md5, left_id, left_gallery = _identity(row, "left_")
    right_md5, right_id, right_gallery = _identity(row, "right_")
    undone = row["undone"].lower()
    if (not row["match_id"].strip() or left_md5 == right_md5 or row["mode"] not in MATCH_MODES
            or undone not in ("0", "1", "false", "true", "")):
        raise ValueError
    outcome_value(row["outcome"])
    return ArenaMatch(
        row["match_id"], row["timestamp"], left_md5, right_md5, left_id, right_id, left_gallery, right_gallery,
        row["outcome"], float(row["left_elo_before"]), float(row["right_elo_before"]),
        float(row["left_elo_after"]), float(row["right_elo_after"]), float(row["k_factor"]),
        row["mode"], undone in ("1", "true"),
    )


def _read_csv(path, fields, parse):
    if not path.is_file():
        return []
    journal = fields == MATCH_FIELDS
    rows = []
    seen = set()
    with path.open(encoding="utf-8-sig", errors="surrogateescape", newline="") as stream:
        incomplete_line = None

        def lines():
            nonlocal incomplete_line
            for number, line in enumerate(stream, 1):
                if not line.endswith(("\r", "\n")):
                    incomplete_line = number
                # Validate UTF-8 here so a torn multibyte character only fails its own line.
                if not line.isascii():
                    line.encode("utf-8")
                yield line

        reader = csv.reader(lines(), strict=True)
        try:
            header = next(reader, None)
            if journal and header is None:
                return []
            if tuple(header or ()) != fields:
                raise ValueError
        except (csv.Error, ValueError) as error:
            raise ValueError(f"Некорректный заголовок CSV {path}.") from error
        while True:
            start = reader.line_num + 1
            try:
                cells = next(reader, None)
                if cells is None:
                    break
                if not cells:
                    continue
                record = parse(dict(zip(fields, cells, strict=True)))
                if isinstance(record, ArenaItem):
                    if record.md5 in seen:
                        raise ValueError
                    seen.add(record.md5)
                if any(isinstance(value, float) and not math.isfinite(value) for value in vars(record).values()):
                    raise ValueError
            except (csv.Error, TypeError, ValueError) as error:
                # Never discard a broken earlier record that consumed the tail via an open quote.
                if journal and start == incomplete_line:
                    break
                raise ValueError(f"Некорректная строка {start} в {path}.") from error
            rows.append(record)
    return rows


@contextmanager
def _atomic_writer(path):
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _write_csv(path, fields, rows):
    with _atomic_writer(path) as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            values = vars(row)
            if isinstance(row, ArenaMatch):
                values = dict(values, undone=int(row.undone))
            writer.writerow(values)


def _write_sidecar(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with _atomic_writer(path) as stream:
        data["updated_at"] = datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")
        json.dump(data, stream, allow_nan=False)


def _read_arena_meta(path) -> dict | None:
    try:
        meta = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(meta, dict):
            return None
        pending = meta.get("pending_bt_matches", 0)
        last_id = meta.get("last_recomputed_match_id")
        if (meta.get("rating_mode", "bt-map") not in ("bt-map", "elo-replay")
                or type(pending) is not int or not 0 <= pending < 2**53
                or (last_id is not None and (not isinstance(last_id, str) or not last_id.strip()))):
            return None
        _bt_precision(meta.get("prior_std", BT_PRIOR_STD))
        _bt_group_precision(meta.get("group_prior_std", BT_GROUP_PRIOR_STD))
        return meta
    except (OSError, ValueError, TypeError, OverflowError, RecursionError):
        return None


def read_arena_meta(path) -> dict | None:
    meta = _read_arena_meta(path)
    if not meta:
        return None
    meta.setdefault("group_prior_std", BT_GROUP_PRIOR_STD)
    return meta


def write_arena_meta(path, *, rating_mode, prior_std, pending_bt_matches, last_recomputed_match_id,
                     group_prior_std=BT_GROUP_PRIOR_STD):
    _bt_precision(prior_std)
    _bt_group_precision(group_prior_std)
    _write_sidecar(path, {
        "rating_mode": rating_mode,
        "prior_std": prior_std,
        "group_prior_std": group_prior_std,
        "pending_bt_matches": pending_bt_matches,
        "last_recomputed_match_id": last_recomputed_match_id,
    })


def read_arena_validation(path) -> list[tuple[str, str]]:
    if not path.is_file():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    samples = [(md5, phash) for md5, phash in data.get("validation_samples", [])]
    covered = {md5 for md5, _ in samples}
    samples.extend((md5, "") for md5 in data.get("validation_md5s", []) if md5 not in covered)
    return samples


def write_arena_validation(path, samples: list[tuple[str, str]]):
    _write_sidecar(path, {
        "validation_md5s": list(dict.fromkeys(md5 for md5, _ in samples)),
        "validation_samples": list(dict.fromkeys(samples)),
    })


def read_arena_variants(path: Path) -> list[tuple[str, str, float]]:
    if not path.is_file():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if (not isinstance(data, dict) or type(data.get("version")) is not int or data["version"] != 1
                or not isinstance(data.get("pairs"), list)):
            raise ValueError
        best: dict[tuple[str, str], float] = {}
        for pair in data["pairs"]:
            if not isinstance(pair, list) or len(pair) != 3:
                raise ValueError
            a, b, sim = pair
            if (not isinstance(a, str) or not isinstance(b, str)
                    or type(sim) not in (int, float) or not math.isfinite(sim) or sim > 1.0 + 1e-5):
                raise ValueError
            a, b = a.lower(), b.lower()
            if not re.fullmatch(r"[0-9a-f]{32}", a) or not re.fullmatch(r"[0-9a-f]{32}", b):
                raise ValueError
            if a == b or sim < VARIANT_MIN_SIMILARITY:
                continue
            key = (a, b) if a < b else (b, a)
            best[key] = max(best.get(key, 0.0), min(1.0, float(sim)))
        return [(a, b, sim) for (a, b), sim in sorted(best.items())]
    except (OSError, ValueError, RecursionError) as error:
        raise ValueError(f"Некорректный файл вариантов Арены {path}.") from error


def read_arena_variant_groups(path: Path) -> tuple[list[VariantGroup], list[tuple[str, str]]]:
    if not path.is_file():
        return [], []

    def md5(value):
        if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{32}", value.lower()):
            raise ValueError
        return value.lower()

    def reject_constant(value):
        raise ValueError(value)

    try:
        data = json.loads(path.read_text(encoding="utf-8"), parse_constant=reject_constant)
        if not isinstance(data, dict) or type(data.get("version")) is not int or data["version"] != 1:
            raise ValueError
        raw_groups, raw_dismissed = data.get("groups"), data.get("dismissed")
        if not isinstance(raw_groups, list) or not isinstance(raw_dismissed, list):
            raise ValueError
        groups = []
        seen_ids, seen_members = set(), set()
        for entry in raw_groups:
            if not isinstance(entry, dict) or not isinstance(entry.get("members"), list):
                raise ValueError
            group_id = entry.get("id")
            updated_at = entry.get("updated_at", "")
            if (not isinstance(group_id, str) or not group_id or group_id in seen_ids
                    or not isinstance(updated_at, str)):
                raise ValueError
            primary = md5(entry.get("primary_md5"))
            members = tuple(sorted({md5(value) for value in entry["members"]}))
            if len(members) < 2 or primary not in members or not seen_members.isdisjoint(members):
                raise ValueError
            seen_ids.add(group_id)
            seen_members.update(members)
            groups.append(VariantGroup(group_id, primary, members, updated_at))

        dismissed = set()
        for pair in raw_dismissed:
            if not isinstance(pair, list) or len(pair) != 2:
                raise ValueError
            a, b = map(md5, pair)
            if a != b:
                dismissed.add((min(a, b), max(a, b)))
        return groups, sorted(dismissed)
    except (OSError, ValueError, RecursionError) as error:
        raise ValueError(f"Некорректный файл групп вариантов Арены {path}.") from error


def training_components(rows, directory=None):
    """Map all metadata to components before filtering by labels or embedding coverage."""
    variants = []
    if directory is not None:
        variants, _ = read_arena_variant_groups(directory / ARENA_VARIANT_GROUPS_FILENAME)
    groups = rating_groups(rows, (group.members for group in variants))
    return {rows[i].md5: number for number, indices in enumerate(groups) for i in indices}


def read_arena_variant_inputs(directory: Path, mode, group_prior_std):
    if mode != "bt-map" or not group_prior_std:
        return {}
    pairs = read_arena_variants(directory / ARENA_VARIANTS_FILENAME)
    groups, dismissed = read_arena_variant_groups(directory / ARENA_VARIANT_GROUPS_FILENAME)
    return dict(variant_pairs=pairs, variant_groups=groups, dismissed_pairs=dismissed)


def read_arena_items(path) -> list[ArenaItem]:
    with arena_lock(path.parent / "arena", shared=True), arena_lock(path, shared=True):
        return _read_csv(path, ITEM_FIELDS, _item_from_row)


def write_arena_items(path, items):
    with arena_lock(path.parent / "arena"), arena_lock(path):
        _write_csv(path, ITEM_FIELDS, items)


def read_arena_matches(path) -> list[ArenaMatch]:
    with arena_lock(path.parent / "arena", shared=True), arena_lock(path, shared=True):
        return _read_csv(path, MATCH_FIELDS, _match_from_row)


def _last_active_id(matches):
    return next((match.match_id for match in reversed(matches) if not match.undone), None)


def _read_arena_records_locked(items_path, matches_path):
    items = _read_csv(items_path, ITEM_FIELDS, _item_from_row)
    matches = _read_csv(matches_path, MATCH_FIELDS, _match_from_row)
    # Preserve a missing group setting so we can identify pre-spring checkpoints.
    meta = _read_arena_meta(items_path.parent / ARENA_META_FILENAME)
    # Check before replay can reset played counters. Metadata may be ahead of the items CSV.
    recorded = meta and (meta.get("pending_bt_matches", 0) > 0 or meta.get("last_recomputed_match_id") is not None)
    if not matches and (recorded or any(item.matches for item in items)):
        raise ValueError(f"В Арене есть сыгранные матчи, но журнал {matches_path} отсутствует или пуст.")
    return items, matches, meta


@contextmanager
def _locked_arena_records(items_path, matches_path):
    with (arena_lock(items_path.parent / "arena", shared=True), arena_lock(items_path, shared=True),
          arena_lock(matches_path, shared=True)):
        yield _read_arena_records_locked(items_path, matches_path)


def read_arena_records(items_path, matches_path):
    with _locked_arena_records(items_path, matches_path) as records:
        return records


def read_arena_snapshot(items_path, matches_path) -> tuple[list[ArenaItem], list[ArenaMatch]]:
    with _locked_arena_records(items_path, matches_path) as (items, matches, meta):
        # A vote reaches the journal before the sidecar and can precede the next CSV flush.
        settings = meta or {}
        active_count = sum(not m.undone for m in matches)
        legacy = active_count > 0 and meta is not None and "group_prior_std" not in meta
        stale = (legacy or settings.get("pending_bt_matches", 0) > 0
                 or sum(item.matches for item in items) != 2 * active_count
                 or (meta is not None and meta.get("last_recomputed_match_id") != _last_active_id(matches)))
        if not stale:
            return items, matches
        rating_mode = settings.get("rating_mode", "bt-map")
        group_prior_std = settings.get("group_prior_std", BT_GROUP_PRIOR_STD)
        variants = read_arena_variant_inputs(items_path.parent, rating_mode, group_prior_std)
    # Match ArenaStore's restart point even if the CSV contains provisional Elo updates.
    if rating_mode == "bt-map":
        items = [replace(item, elo=item.init_elo) if item.elo != item.init_elo else item for item in items]
    items, _ = recompute_arena_ratings(
        items, matches, mode=rating_mode, prior_std=settings.get("prior_std", BT_PRIOR_STD),
        group_prior_std=group_prior_std, **variants,
    )
    return items, matches


def _write_checkpoint_locked(items_path, items, matches, mode, prior_std, group_prior_std):
    if mode not in ("bt-map", "elo-replay"):
        raise ValueError(f"Неизвестный режим пересчёта Elo: {mode}.")
    _bt_precision(prior_std)
    _bt_group_precision(group_prior_std)
    _write_csv(items_path, ITEM_FIELDS, items)
    write_arena_meta(items_path.parent / ARENA_META_FILENAME, rating_mode=mode, prior_std=prior_std,
                     group_prior_std=group_prior_std, pending_bt_matches=0,
                     last_recomputed_match_id=_last_active_id(matches))


def write_arena_checkpoint(items_path, matches_path, items, matches, *, mode="bt-map", prior_std=BT_PRIOR_STD,
                           group_prior_std=BT_GROUP_PRIOR_STD):
    with arena_lock(items_path.parent / "arena"), arena_lock(items_path), arena_lock(matches_path, shared=True):
        _write_checkpoint_locked(items_path, items, matches, mode, prior_std, group_prior_std)


def write_arena_matches(path, matches):
    with arena_lock(path.parent / "arena"), arena_lock(path):
        _write_csv(path, MATCH_FIELDS, matches)


def adaptive_k_factor(matches: int) -> float:
    return max(16.0, 48.0 / math.sqrt(1.0 + max(0, matches) / 4.0))


def elo_expected(left_elo: float, right_elo: float) -> float:
    d = (left_elo - right_elo) / ELO_LOGIT_SCALE
    # Preserve exact zero when the odds against the left side exceed float64 range.
    if d < -_MAX_LOG_ODDS:
        return 0.0
    e = math.exp(-abs(d))
    return (1.0 if d >= 0 else e) / (1.0 + e)


def outcome_value(outcome: str) -> float:
    if outcome == "left":
        return 1.0
    if outcome == "right":
        return 0.0
    if outcome == "draw":
        return 0.5
    raise ValueError(f"Неизвестный исход матча: {outcome}.")


def normalize_elo_scores(
    items: list[ArenaItem], *, sigma_span: float = NORM_SIGMA_SPAN,
    anchor_scale: dict[str, float] | None = None,
) -> tuple[list[ArenaItem], dict[str, float]]:
    scale_elos = None
    if anchor_scale is None and items:
        init_elos = [item.init_elo for item in items]
        if all(math.isfinite(elo) for elo in init_elos) and (max(init_elos) - min(init_elos)) < MIN_ELO_STD:
            played = [item.elo for item in items if item.matches > 0]
            if len(played) >= 2:
                scale_elos = played
    scores, scale = _normalized_elo_scores(
        [item.elo for item in items], sigma_span, anchor_scale, scale_elos=scale_elos,
    )
    return [replace(item, score=score) for item, score in zip(items, scores, strict=True)], scale


def _elo_distribution(elos):
    ordered = sorted(elos)
    n = len(ordered)
    center = ordered[(n - 1) // 2] / 2 + ordered[n // 2] / 2 if n else ELO_CENTER
    std = 0.0
    if n:
        magnitude = max(abs(ordered[0]), abs(ordered[-1]))
        # Bound both the sum and squared deviations, as in ArenaStore.
        scale = magnitude if magnitude > math.sqrt(sys.float_info.max / n) / 2 else 1.0
        mean = math.fsum(elo / scale for elo in ordered) / n
        deviation = math.sqrt(math.fsum((elo / scale - mean) ** 2 for elo in ordered) / n)
        std = min(magnitude, deviation * scale)
    return center, std


def _normalized_elo_scores(elos, sigma_span, anchor_scale, *, scale_elos=None):
    if any(not math.isfinite(elo) for elo in elos):
        raise ValueError("Некорректный рейтинг Elo.")
    if anchor_scale is not None:
        keys = ("center", "std", "sigma_span")
        if not isinstance(anchor_scale, dict) or any(
            type(anchor_scale.get(key)) not in (int, float) or not math.isfinite(anchor_scale[key]) for key in keys
        ):
            raise ValueError("Для опорной шкалы Elo нужны конечные center, std и sigma_span.")
        center, std, sigma_span = (anchor_scale[key] for key in keys)
        if std <= 0 or sigma_span <= 0:
            raise ValueError("Для опорной шкалы Elo нужны положительные std и sigma_span.")
    else:
        if not math.isfinite(sigma_span) or sigma_span <= 0:
            raise ValueError("Для нормализации Elo нужен положительный конечный диапазон.")
        center, std = _elo_distribution(scale_elos) if scale_elos is not None else (ELO_CENTER, 0.0)
        if scale_elos is None or std < MIN_ELO_STD:
            center, std = _elo_distribution(elos)
        if std < MIN_ELO_STD:
            return [0.0] * len(elos), {
                "center": center, "std": ELO_BOOTSTRAP_SCALE, "sigma_span": sigma_span,
            }
    half_span = sigma_span * std
    if half_span <= 0 or (anchor_scale is not None and not math.isfinite(half_span)):
        raise ValueError("Для нормализации Elo нужен положительный конечный диапазон.")
    scores = []
    for elo in elos:
        delta = elo - center
        if math.isfinite(delta) and math.isfinite(half_span):
            z = delta / half_span
        else:
            z = (elo / std - center / std) / sigma_span
        scores.append(10.0 * math.tanh(z))
    return scores, {"center": center, "std": std, "sigma_span": sigma_span}


def _phash_value(phash):
    if isinstance(phash, str) and _PHASH.fullmatch(phash):
        return int(phash, 16)
    return None


@lru_cache(maxsize=4)
def _phash_components(phashes, max_bits):
    """Resolve immutable components lazily, so sparse votes only scan reachable hashes."""
    values = tuple(map(_phash_value, phashes))
    by_hash: dict[int, list[int]] = {}
    for i, value in enumerate(values):
        if value is not None:
            by_hash.setdefault(value, []).append(i)

    hashes = np.fromiter(by_hash, dtype=np.uint64)
    index = PhashIndex(hashes, max_bits) if len(by_hash) >= 1024 and 0 <= max_bits <= 9 else None
    if index is not None:
        unseen = np.ones(len(hashes), dtype=bool)
    remaining = hashes
    resolved = {}
    lock = threading.Lock()

    def take_neighbours(h):
        nonlocal remaining
        if index is not None:
            candidates = index.candidates(h)
            candidates = candidates[unseen[candidates]]
            nearby = candidates[np.bitwise_count(hashes[candidates] ^ h) <= max_bits]
            unseen[nearby] = False
            return hashes[nearby].tolist()
        nearby = np.bitwise_count(remaining ^ h) <= max_bits
        if not nearby.any():
            return []
        neighbours = remaining[nearby].tolist()
        remaining = remaining[~nearby]
        return neighbours

    def resolve(seed):
        component = [seed]
        # Each distinct hash enters the BFS queue once, including unplayed bridges.
        for h in component:
            # The first scan also removes the seed itself.
            component.extend(value for value in take_neighbours(h) if value != h)
            if len(resolved) + len(component) == len(by_hash):
                break
        group = tuple(sorted(i for h in component for i in by_hash[h]))
        for h in component:
            resolved[h] = group
        return group

    def active(matched_indices):
        seeds = {values[i] for i in matched_indices}
        seeds.discard(None)
        groups = {}
        with lock:
            for seed in by_hash:
                if seed in seeds:
                    group = resolved.get(seed) or resolve(seed)
                    if len(group) > 1:
                        groups[group[0]] = group
        return [list(group) for group in groups.values()]

    return active


def active_phash_groups(items, matched_indices, max_bits=PHASH_GROUP_MAX_BITS):
    """Find non-singleton pHash components reachable from a played item."""
    return _phash_components(tuple(item.phash for item in items), max_bits)(matched_indices)


def _split_phash_group(items, group, matched_set, dismissed):
    # Revisit only affected components. A dismissed edge may still have an alternate path.
    hashes = {i: int(items[i].phash, 16) for i in group}
    remaining = set(group)
    for seed in group:
        if seed not in matched_set or seed not in remaining:
            continue
        remaining.remove(seed)
        component = [seed]
        for i in component:
            if not remaining:
                break
            neighbours = [j for j in remaining
                          if (hashes[i] ^ hashes[j]).bit_count() <= PHASH_GROUP_MAX_BITS
                          and (min(i, j), max(i, j)) not in dismissed]
            remaining.difference_update(neighbours)
            component.extend(neighbours)
        if len(component) >= 2:
            yield component


def _active_variant_edges(global_index, matched_set, groups, confirmed_group_of, dismissed, variant_pairs):
    phash_group_of = {i: g for g, group in enumerate(groups) for i in group}
    active = matched_set.union(phash_group_of, confirmed_group_of)
    best: dict[tuple[int, int], float] = {}
    for a, b, sim in variant_pairs:
        ia, ib = global_index.get(a), global_index.get(b)
        if (ia is None or ib is None or ia == ib or not math.isfinite(sim)
                or sim < VARIANT_HARD_SIMILARITY):
            continue
        edge = (ia, ib) if ia < ib else (ib, ia)
        if (edge in dismissed
                or (ia in confirmed_group_of and confirmed_group_of[ia] == confirmed_group_of.get(ib))
                or (ia in phash_group_of and phash_group_of[ia] == phash_group_of.get(ib))):
            continue
        best[edge] = max(best.get(edge, 0.0), min(1.0, float(sim)))

    # Only played nodes recruit neighbours. Keep all edges inside the resulting subgraph.
    for ia, ib in best:
        if ia in matched_set:
            active.add(ib)
        if ib in matched_set:
            active.add(ia)
    edges = [
        (ia, ib, sim) for (ia, ib), sim in best.items()
        if ia in active and ib in active
    ]
    return active, edges


def variant_spring_weight(sim: float, deg_a: int, deg_b: int) -> float:
    clamped = min(VARIANT_HARD_SIMILARITY, max(VARIANT_MIN_SIMILARITY, float(sim)))
    t = (clamped - VARIANT_MIN_SIMILARITY) / (VARIANT_HARD_SIMILARITY - VARIANT_MIN_SIMILARITY)
    std = VARIANT_PRIOR_STD_MAX - t * (VARIANT_PRIOR_STD_MAX - VARIANT_PRIOR_STD_MIN)
    base_prec = (ELO_LOGIT_SCALE / std) ** 2
    return base_prec / max(1.0, 0.5 * (deg_a + deg_b))


def _match_components(n, left, right, groups=(), variant_edges=()):
    parents = list(range(n))
    sizes = [1] * n

    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    def join(i, j):
        a, b = root(i), root(j)
        if a != b:
            if sizes[a] < sizes[b]:
                a, b = b, a
            parents[b] = a
            sizes[a] += sizes[b]

    for i, j in zip(left, right, strict=True):
        join(i, j)
    for group in groups:
        for i in group[1:]:
            join(group[0], i)
    for i, j in variant_edges:
        join(i, j)
    return np.array([root(i) for i in range(n)])


def _bt_precision(prior_std):
    if isinstance(prior_std, bool) or not math.isfinite(prior_std) or prior_std <= 0:
        raise ValueError("Для BT-MAP требуется конечное стандартное отклонение больше нуля.")
    ratio = ELO_LOGIT_SCALE / prior_std
    precision = ratio * ratio
    if precision == 0:
        raise ValueError("Слишком большое стандартное отклонение для BT-MAP.")
    if not math.isfinite(precision):
        raise ValueError("Слишком малое стандартное отклонение для BT-MAP.")
    return precision


def _bt_group_precision(group_prior_std):
    if group_prior_std is None or (not isinstance(group_prior_std, bool) and group_prior_std == 0):
        return 0.0
    try:
        return _bt_precision(group_prior_std)
    except (TypeError, OverflowError) as error:
        raise ValueError("Некорректное стандартное отклонение для группы pHash.") from error


def _bt_map(items, active_matches, *, prior_std=BT_PRIOR_STD, group_prior_std=BT_GROUP_PRIOR_STD,
            variant_pairs: Sequence[tuple[str, str, float]] | None = None,
            variant_groups: Sequence[VariantGroup | Sequence[str]] | None = None,
            dismissed_pairs: Sequence[tuple[str, str]] | None = None,
            max_iter=BT_MAX_ITER, tol=BT_TOL):
    precision = _bt_precision(prior_std)
    group_precision = _bt_group_precision(group_prior_std)
    if not active_matches:
        return {}
    global_index = {item.md5: i for i, item in enumerate(items)}
    matched_set = {global_index[md5] for m in active_matches for md5 in (m.left_md5, m.right_md5)}
    nodes = sorted(matched_set)
    dismissed_index_pairs = set()
    if group_prior_std and dismissed_pairs:
        for a, b in dismissed_pairs:
            ia, ib = global_index.get(a), global_index.get(b)
            if ia is not None and ib is not None and ia != ib:
                dismissed_index_pairs.add((min(ia, ib), max(ia, ib)))
    dismissed_nodes = {i for pair in dismissed_index_pairs for i in pair}

    confirmed_groups = []
    if group_prior_std and variant_groups:
        for group in variant_groups:
            members = group.members if isinstance(group, VariantGroup) else group
            indices = sorted({global_index[md5] for md5 in members if md5 in global_index})
            if len(indices) >= 2 and not matched_set.isdisjoint(indices):
                confirmed_groups.append(indices)
    confirmed_group_of = {i: c for c, group in enumerate(confirmed_groups) for i in group}
    confirmed_precision = (ELO_LOGIT_SCALE / VARIANT_GROUP_PRIOR_STD) ** 2

    raw_groups = active_phash_groups(items, nodes) if group_prior_std else []
    groups = []
    for group in raw_groups:
        if not dismissed_nodes.isdisjoint(group):
            groups.extend(_split_phash_group(items, group, matched_set, dismissed_index_pairs))
        else:
            groups.append(group)
    if confirmed_groups:
        groups = [g for g in groups if g[0] not in confirmed_group_of
                  or any(confirmed_group_of.get(i) != confirmed_group_of[g[0]] for i in g)]
    variant_edges = []
    if group_prior_std and variant_pairs:
        active_node_set, variant_edges = _active_variant_edges(
            global_index, matched_set, groups, confirmed_group_of, dismissed_index_pairs, variant_pairs,
        )
    elif groups or confirmed_groups:
        active_node_set = matched_set.union(confirmed_group_of, *groups)
    if groups or confirmed_groups or variant_edges:
        # Fix reduction order so item and journal permutations give identical ratings.
        nodes = sorted(active_node_set, key=lambda i: items[i].md5)
        local = {i: j for j, i in enumerate(nodes)}
        groups = sorted(sorted(local[i] for i in group) for group in groups)
        confirmed_groups = sorted(sorted(local[i] for i in group) for group in confirmed_groups)
        active_matches = sorted(active_matches, key=lambda m: (m.left_md5, m.right_md5, m.outcome))
        variant_edges = sorted(
            (min(local[i], local[j]), max(local[i], local[j]), sim) for i, j, sim in variant_edges
        )

    def group_arrays(components, prec):
        counts = np.array([len(group) for group in components])
        return np.concatenate(components), counts, np.repeat(np.arange(len(components)), counts), prec

    phash = group_arrays(groups, group_precision) if groups else None
    confirmed = group_arrays(confirmed_groups, confirmed_precision) if confirmed_groups else None

    active = [items[i] for i in nodes]
    index = {item.md5: i for i, item in enumerate(active)}
    left = np.array([index[m.left_md5] for m in active_matches])
    right = np.array([index[m.right_md5] for m in active_matches])
    targets = np.array([outcome_value(m.outcome) for m in active_matches])
    initial = np.array([item.init_elo for item in active]) / ELO_LOGIT_SCALE
    u = np.array([item.elo for item in active]) / ELO_LOGIT_SCALE
    var_left = np.fromiter((i for i, _, _ in variant_edges), dtype=np.intp)
    var_right = np.fromiter((j for _, j, _ in variant_edges), dtype=np.intp)
    if len(var_left):
        degree = np.bincount(var_left, minlength=len(u)) + np.bincount(var_right, minlength=len(u))
        var_weight = np.fromiter(
            (variant_spring_weight(sim, degree[i], degree[j]) for i, j, sim in variant_edges), dtype=np.float64,
        )
    component = _match_components(len(u), left, right, groups + confirmed_groups, zip(var_left, var_right, strict=True))
    sizes = np.bincount(component)[component]

    def recenter(values):
        # A component-wide shift leaves all pairwise differences unchanged.
        # Its prior penalty is minimal at zero mean displacement.
        offsets = np.bincount(component, weights=values - initial)
        values -= offsets[component] / sizes

    def base_derivatives(values):
        delta = values[left] - values[right]
        p = np.exp(-np.logaddexp(0.0, -delta))
        residual = p - targets
        # Twice the diagonal bounds each match's two-node Hessian.
        weight = 2.0 * p * (1.0 - p)
        gradient = precision * (values - initial)
        gradient += np.bincount(left, residual, len(u)) - np.bincount(right, residual, len(u))
        curvature = precision + np.bincount(left, weight, len(u)) + np.bincount(right, weight, len(u))
        if len(var_left):
            vdiff = values[var_left] - values[var_right]
            vforce = var_weight * vdiff
            vcurv = 2.0 * var_weight
            gradient += np.bincount(var_left, vforce, len(u)) - np.bincount(var_right, vforce, len(u))
            curvature += np.bincount(var_left, vcurv, len(u)) + np.bincount(var_right, vcurv, len(u))
        return gradient, curvature

    def add_group_derivatives(values, gradient, curvature, members, counts, group_ids, prec):
        grouped = values[members]
        means = np.bincount(group_ids, weights=grouped) / counts
        gradient[members] += prec * (grouped - means[group_ids])
        # The mean-subtraction projection has largest eigenvalue one.
        curvature[members] += prec

    def shift_groups(values, current, other):
        # Translating a group preserves its own spring energy, but can change the other prior.
        members, _, group_ids, _ = current
        gradient, curvature = base_derivatives(values)
        if other:
            add_group_derivatives(values, gradient, curvature, *other)
        g_sum = np.bincount(group_ids, weights=gradient[members])
        h_sum = np.bincount(group_ids, weights=curvature[members])
        shift = np.clip(g_sum / h_sum, -2.0, 2.0)
        values[members] -= shift[group_ids]
        recenter(values)
        return np.abs(shift).max()

    recenter(u)
    for _ in range(max_iter):
        gradient, curvature = base_derivatives(u)
        if phash:
            add_group_derivatives(u, gradient, curvature, *phash)
        if confirmed:
            add_group_derivatives(u, gradient, curvature, *confirmed)
        max_grad = np.abs(gradient).max()
        step = gradient / curvature
        np.clip(step, -2.0, 2.0, out=step)
        u -= step
        change = np.abs(step).max()
        recenter(u)
        if phash:
            change = max(change, shift_groups(u, phash, confirmed))
        if confirmed:
            change = max(change, shift_groups(u, confirmed, phash))
        if change < tol and max_grad < tol * 100:
            break
    # Count both endpoints in the solver's local order, including zero-vote neighbours.
    drawn = targets == .5
    left_won = targets == 1.
    wins = np.bincount(np.where(left_won, left, right)[~drawn], minlength=len(u))
    losses = np.bincount(np.where(left_won, right, left)[~drawn], minlength=len(u))
    draws = np.bincount(np.concatenate((left[drawn], right[drawn])), minlength=len(u))
    return {
        md5: (elo, won, lost, tied)
        for md5, elo, won, lost, tied in zip(
            index, (u * ELO_LOGIT_SCALE).tolist(), wins.tolist(), losses.tolist(), draws.tolist(), strict=True,
        )
    }


def recompute_arena_ratings(
    items: list[ArenaItem], matches: list[ArenaMatch], *, mode: str = "bt-map", prior_std: float = BT_PRIOR_STD,
    group_prior_std: float | None = BT_GROUP_PRIOR_STD, max_iter: int = BT_MAX_ITER, tol: float = BT_TOL,
    variant_pairs: Sequence[tuple[str, str, float]] | None = None,
    variant_groups: Sequence[VariantGroup | Sequence[str]] | None = None,
    dismissed_pairs: Sequence[tuple[str, str]] | None = None,
    anchor_scale: dict[str, float] | None = None,
) -> tuple[list[ArenaItem], dict[str, float]]:
    if mode not in ("bt-map", "elo-replay"):
        raise ValueError(f"Неизвестный режим пересчёта Elo: {mode}.")
    by_md5 = {item.md5: item for item in items}
    active = [m for m in matches if not m.undone and m.left_md5 in by_md5 and m.right_md5 in by_md5]
    for match in active:
        if match.left_md5 == match.right_md5:
            raise ValueError(f"В матче {match.match_id} изображение сравнивается с самим собой.")
    if mode == "bt-map":
        items = list(by_md5.values())
        ratings = _bt_map(items, active, prior_std=prior_std, group_prior_std=group_prior_std,
                          variant_pairs=variant_pairs, variant_groups=variant_groups, dismissed_pairs=dismissed_pairs,
                          max_iter=max_iter, tol=tol)
        stats = [ratings.get(item.md5, (item.init_elo, 0, 0, 0)) for item in items]
        scale_elos = None
        if anchor_scale is None and items:
            init_elos = [item.init_elo for item in items]
            if all(math.isfinite(elo) for elo in init_elos) and (max(init_elos) - min(init_elos)) < MIN_ELO_STD:
                played = [elo for elo, wins, losses, draws in stats if wins + losses + draws > 0]
                if len(played) >= 2:
                    scale_elos = played
        scores, scale = _normalized_elo_scores(
            [row[0] for row in stats], NORM_SIGMA_SPAN, anchor_scale, scale_elos=scale_elos,
        )
        return [
            replace(item, elo=elo, score=score, matches=wins + losses + draws, wins=wins, losses=losses, draws=draws)
            for item, (elo, wins, losses, draws), score in zip(items, stats, scores, strict=True)
        ], scale

    _bt_group_precision(group_prior_std)
    active.sort(key=lambda match: rating_time(match.timestamp))
    by_md5 = {
        md5: replace(item, matches=0, wins=0, losses=0, draws=0, elo=item.init_elo)
        for md5, item in by_md5.items()
    }
    for match in active:
        left, right = by_md5[match.left_md5], by_md5[match.right_md5]
        y = outcome_value(match.outcome)
        residual = y - elo_expected(left.elo, right.elo)
        left_elo = left.elo + adaptive_k_factor(left.matches) * residual
        right_elo = right.elo - adaptive_k_factor(right.matches) * residual
        for item, elo, value in ((left, left_elo, y), (right, right_elo, 1.0 - y)):
            by_md5[item.md5] = replace(
                item, elo=elo, matches=item.matches + 1, wins=item.wins + (value == 1),
                losses=item.losses + (value == 0), draws=item.draws + (value == 0.5),
            )

    return normalize_elo_scores(list(by_md5.values()), anchor_scale=anchor_scale)


def merge_bootstrap_items(existing_items, new_items, matches, *, mode="bt-map", prior_std=BT_PRIOR_STD,
                          group_prior_std=BT_GROUP_PRIOR_STD,
                          variant_pairs: Sequence[tuple[str, str, float]] | None = None,
                          variant_groups: Sequence[VariantGroup | Sequence[str]] | None = None,
                          dismissed_pairs: Sequence[tuple[str, str]] | None = None):
    merged = {item.md5: item for item in existing_items}
    for item in new_items:
        previous = merged.get(item.md5)
        merged[item.md5] = replace(item, elo=previous.elo) if previous is not None else item
    return recompute_arena_ratings(list(merged.values()), matches, mode=mode, prior_std=prior_std,
                                   group_prior_std=group_prior_std, variant_pairs=variant_pairs,
                                   variant_groups=variant_groups, dismissed_pairs=dismissed_pairs)


@contextmanager
def bootstrap_publication(items_path, matches_path, new_items, *, mode=None, prior_std=None):
    # The web store holds arena.lock across votes and undo. Take it before the CSV sidecars.
    with arena_lock(items_path.parent / "arena"), arena_lock(items_path), arena_lock(matches_path, shared=True):
        existing, matches, meta = _read_arena_records_locked(items_path, matches_path)
        meta = meta or {}
        if mode is None:
            mode = meta.get("rating_mode", "bt-map")
        if prior_std is None:
            prior_std = meta.get("prior_std", BT_PRIOR_STD)
        group_prior_std = meta.get("group_prior_std", BT_GROUP_PRIOR_STD)
        variants = read_arena_variant_inputs(items_path.parent, mode, group_prior_std)
        items, scale = merge_bootstrap_items(existing, new_items, matches, mode=mode, prior_std=prior_std,
                                             group_prior_std=group_prior_std, **variants)
        _write_checkpoint_locked(items_path, items, matches, mode, prior_std, group_prior_std)
        yield items, scale


def merge_bootstrap_files(items_path, matches_path, new_items, *, mode=None, prior_std=None):
    with bootstrap_publication(items_path, matches_path, new_items, mode=mode, prior_std=prior_std) as result:
        return result
