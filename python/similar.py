import numpy as np

import torch
from torch.nn.functional import normalize


def close_phash_pairs(hashed_items, max_bits):
    items = list(hashed_items)
    hashes = np.fromiter((value for value, _ in items), dtype=np.uint64, count=len(items))
    # One upper-triangular row at a time: O(N) workspace, same order and
    # Hamming distances as combinations(items, 2), including tied hashes.
    for i, left in enumerate(hashes[:-1]):
        distances = np.bitwise_count(left ^ hashes[i + 1:])
        for j in np.flatnonzero(distances <= max_bits):
            yield int(distances[j]), items[i][1], items[i + 1 + j][1]


def embedding_pair_order(similarity, gap):
    order = similarity.argsort(descending=True, stable=True)
    if gap is not None:
        order = order[gap[order].argsort(descending=True, stable=True)]
    return order


@torch.inference_mode()
def embedding_pair_page(items, min_similarity, page, page_size, *, axis=None, min_gap=0):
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
    parts = []
    limit = page * page_size
    block_size = 256
    for start in range(0, len(left), block_size):
        similarity = (left_vectors[start:start + block_size] @ right_vectors.T).clamp_(-1, 1)
        # Float32 dot products of identical normalized vectors can round down.
        similarity.masked_fill_(similarity >= 1 - 1e-6, 1)
        matches = similarity >= min_similarity
        if coordinates is not None:
            offsets = torch.arange(start, start + len(similarity))
            matches &= offsets[:, None] < torch.arange(len(right))
        i, j = matches.nonzero(as_tuple=True)
        gaps = None
        if coordinates is not None:
            gaps = (coordinates[i + start] - coordinates[j]).norm(dim=-1)
            valid = (gaps > 0) & (gaps >= min_gap)
            i, j, gaps = i[valid], j[valid], gaps[valid]
        total += len(i)
        if not len(i):
            continue
        values = similarity[i, j]
        # Keep only pairs that can rank on or before the requested page.
        if len(i) > limit:
            best = embedding_pair_order(values, gaps)[:limit]
            i, j, values = i[best], j[best], values[best]
            if gaps is not None:
                gaps = gaps[best]
        parts.append((i + start, j, values, gaps))

    pages = max(1, (total + page_size - 1) // page_size)
    page = min(page, pages)
    if not parts:
        return len(entries), total, page, pages, []
    i, j, values = (torch.cat(column) for column in zip(*(part[:3] for part in parts)))
    gaps = torch.cat([part[3] for part in parts]) if coordinates is not None else None
    offset = (page - 1) * page_size
    indices = embedding_pair_order(values, gaps)[offset:offset + page_size].tolist()
    visible = [
        (float(values[k]), float(gaps[k]) if gaps is not None else None, left[int(i[k])], right[int(j[k])])
        for k in indices
    ]
    return len(entries), total, page, pages, visible
