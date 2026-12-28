from itertools import combinations

import numpy as np
import torch
from torch.nn.functional import normalize


class PhashIndex:
    """Four 16-bit bucket tables over the original indices of uint64 hashes."""

    def __init__(self, hashes, max_bits):
        if not 0 <= max_bits <= 9:
            raise ValueError("pHash index supports distances from 0 to 9")
        # Missing every probe requires at least sum(radius + 1) flipped bits:
        # 4, 8 or 10 respectively. Always verify the full distance afterwards.
        if max_bits <= 3:
            radii = (0, 0, 0, 0)
        elif max_bits <= 7:
            radii = (1, 1, 1, 1)
        else:
            radii = (2, 2, 1, 1)
        rows, counts, shifts, masks = [], [], [], []
        for part, radius in enumerate(radii):
            shift = 16 * part
            chunks = (hashes >> shift).astype(np.uint16)
            rows.append(chunks.argsort())
            counts.append(np.bincount(chunks, minlength=65536))
            for distance in range(radius + 1):
                for bits in combinations(range(16), distance):
                    shifts.append(shift)
                    masks.append((part << 16) | sum(1 << bit for bit in bits))
        # Store each bucket as a slice instead of allocating a list per key.
        self.rows = np.concatenate(rows)
        self.offsets = np.concatenate(([0], np.cumsum(counts)))
        self.shifts = np.array(shifts, dtype=np.uint64)
        self.masks = np.array(masks, dtype=np.intp)

    def candidates(self, value):
        chunks = ((np.uint64(value) >> self.shifts) & 0xffff).astype(np.intp)
        keys = chunks ^ self.masks
        starts = self.offsets[keys]
        lengths = self.offsets[keys + 1] - starts
        # Expand all bucket slices in one gather. Shift each consecutive run
        # from its position in the output back to its start in the table.
        ends = lengths.cumsum()
        positions = np.arange(ends[-1]) + np.repeat(starts + lengths - ends, lengths)
        return np.unique(self.rows[positions])


def close_phash_pairs(hashed_items, max_bits):
    items = list(hashed_items)
    hashes = np.fromiter((value for value, _ in items), dtype=np.uint64, count=len(items))
    if len(hashes) >= 512 and 0 <= max_bits <= 9:
        index = PhashIndex(hashes, max_bits)
        for i, left in enumerate(hashes[:-1]):
            candidates = index.candidates(left)
            # np.unique sorts by original index, including distinct tied hashes.
            candidates = candidates[candidates > i]
            distances = np.bitwise_count(left ^ hashes[candidates])
            for k in np.flatnonzero(distances <= max_bits):
                yield int(distances[k]), items[i][1], items[candidates[k]][1]
        return
    # One upper-triangular row at a time: O(N) workspace, same order and
    # Hamming distances as combinations(items, 2), including tied hashes.
    for i, left in enumerate(hashes[:-1]):
        distances = np.bitwise_count(left ^ hashes[i + 1:])
        for j in np.flatnonzero(distances <= max_bits):
            yield int(distances[j]), items[i][1], items[i + 1 + j][1]


_TILE_ROWS = 256
_TILE_COLUMNS = 4096
_MAX_RETAINED_PAIRS = 250_000


def embedding_pair_order(similarity, gap, pair_ids=None):
    if pair_ids is None:
        order = similarity.argsort(descending=True, stable=True)
    else:
        # Column tiles interleave rows. Restore the global tie breaker before
        # sorting by similarity and then (when present) coordinate gap.
        order = pair_ids.argsort()
        order = order[similarity[order].argsort(descending=True, stable=True)]
    if gap is not None:
        order = order[gap[order].argsort(descending=True, stable=True)]
    return order


def _embedding_tile(left, right, start, right_start, min_similarity, coordinates, min_gap):
    rows = left[start:start + _TILE_ROWS]
    columns = right[right_start:right_start + _TILE_COLUMNS]
    similarity = (rows @ columns.T).clamp_(-1, 1)
    # Float32 dot products of identical normalized vectors can round down.
    similarity.masked_fill_(similarity >= 1 - 1e-6, 1)
    matches = similarity >= min_similarity
    if coordinates is not None and right_start < start + len(rows):
        matches.triu_(diagonal=1 + start - right_start)
    i, j = matches.nonzero(as_tuple=True)
    values = similarity[i, j]
    i, j = i + start, j + right_start
    gaps = None
    if coordinates is not None:
        gaps = (coordinates[i] - coordinates[j]).norm(dim=-1)
        valid = (gaps > 0) & (gaps >= min_gap)
        i, j, values, gaps = i[valid], j[valid], values[valid], gaps[valid]
    return i * len(right) + j, values, gaps


@torch.inference_mode()
def embedding_pair_page(items, min_similarity, page, page_size, *, axis=None, min_gap=0):
    if type(page) is not int or page < 1 or type(page_size) is not int or page_size < 1:
        raise ValueError("Номер и размер страницы должны быть положительными целыми числами.")
    if not items:
        return 0, 0, 1, 1, []
    entries, features = zip(*items)
    vectors = torch.stack(features).float()
    usable = torch.isfinite(vectors).all(dim=1) & (vectors.norm(dim=1) > 0)
    entries = [entries[index] for index in usable.nonzero(as_tuple=True)[0].tolist()]
    vectors = normalize(vectors[usable])
    coordinates = None
    if axis is None:
        positive = [index for index, row in enumerate(entries) if row.label == 1]
        negative = [index for index, row in enumerate(entries) if row.label == 0]
        left, right = [entries[index] for index in positive], [entries[index] for index in negative]
        left_vectors, right_vectors = vectors[positive], vectors[negative]
    else:
        left = right = entries
        left_vectors = right_vectors = vectors
        axes = ("x", "y") if axis == "both" else (axis,)
        coordinates = torch.tensor([[row[key] for key in axes] for row in entries], dtype=torch.float64)

    total = 0
    retained = None
    limit = min(page * page_size, _MAX_RETAINED_PAIRS)
    multiple_columns = len(right) > _TILE_COLUMNS
    for start in range(0, len(left), _TILE_ROWS):
        first_column = start if coordinates is not None else 0
        for right_start in range(first_column, len(right), _TILE_COLUMNS):
            ids, values, gaps = _embedding_tile(
                left_vectors, right_vectors, start, right_start, min_similarity, coordinates, min_gap,
            )
            total += len(ids)
            if not len(ids):
                continue
            if retained is not None:
                ids = torch.cat((retained[0], ids))
                values = torch.cat((retained[1], values))
                if gaps is not None:
                    gaps = torch.cat((retained[2], gaps))
            if len(ids) > limit:
                best = embedding_pair_order(values, gaps, ids if multiple_columns else None)[:limit]
                ids, values = ids[best], values[best]
                if gaps is not None:
                    gaps = gaps[best]
            retained = ids, values, gaps

    count = min(total, _MAX_RETAINED_PAIRS)
    pages = max(1, (count + page_size - 1) // page_size)
    page = min(page, pages)
    if retained is None:
        return len(entries), count, page, pages, []
    ids, values, gaps = retained
    offset = (page - 1) * page_size
    end = min(offset + page_size, len(ids))
    if total > limit:
        # Every nonempty block after the first trim also sorted and trimmed the retained pairs.
        indices = range(offset, end)
    else:
        order = embedding_pair_order(values, gaps, ids if multiple_columns else None)
        indices = order[offset:end].tolist()
    visible = []
    for k in indices:
        i, j = divmod(int(ids[k]), len(right))
        visible.append((float(values[k]), float(gaps[k]) if gaps is not None else None, left[i], right[j]))
    return len(entries), count, page, pages, visible
