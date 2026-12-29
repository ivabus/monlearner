"""Model-derived concepts, out-of-fold error clusters and signed patch attribution."""

import copy
import hashlib
import math
import random
from collections import Counter, defaultdict
from collections.abc import Mapping
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from images import decode_image
from import_model import RATINGS, import_features
from import_regressor import TwoHeadRegressorEnsemble, spearman_rank_correlation
from model import FUSION_V03_BACKBONE, denormalize, fuse_features
from train import TRAINING_PHASH_MAX_BITS, rating_groups, split_groups

DINO_DIM = 768
SIGLIP_DIM = 1024
DIM = DINO_DIM + SIGLIP_DIM
SEED = 503


def _matrix(Z, md5s):
    z = torch.as_tensor(Z).detach()
    if z.shape != (len(md5s), DIM):
        raise ValueError(f"Expected one {DIM}-dimensional fusion vector per image.")
    return z


def _finite(tensor):
    if not torch.isfinite(tensor).all():
        raise ValueError("Non-finite model inputs or outputs.")
    return tensor


def _stat(value):
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("Non-finite model statistic.")
    return value


def _column(values, size, *, dtype=torch.float32):
    column = torch.as_tensor(values, device="cpu", dtype=dtype).detach().flatten()
    if len(column) != size:
        raise ValueError("Expected one value per image.")
    return _finite(column)


def _artist_names(value):
    if value is None:
        return ()
    if isinstance(value, str):
        value = value.replace(",", " ").split()
    if not isinstance(value, (list, tuple)) or not all(isinstance(name, str) for name in value):
        raise ValueError("Expected an artist name or a list of artist names.")
    return tuple(dict.fromkeys(name.strip() for name in value if name.strip()))


def _metadata(md5s, phashes, artists_by_md5):
    artists_by_md5 = artists_by_md5 or {}
    artists = [_artist_names(artists_by_md5.get(key)) for key in md5s]
    if phashes is None:
        phashes = [None] * len(md5s)
    elif isinstance(phashes, Mapping):
        phashes = [phashes.get(key) for key in md5s]
    if len(phashes) != len(md5s):
        raise ValueError("Expected one pHash per image.")
    hashes = []
    for phash in phashes:
        if phash is None or phash == "":
            hashes.append(None)
            continue
        value = int(phash, 16) if isinstance(phash, str) else int(phash)
        if not 0 <= value < 2**64:
            raise ValueError("Expected a 64-bit pHash.")
        hashes.append(value)
    return artists, hashes


def _image_groups(md5s, hashes):
    return rating_groups([SimpleNamespace(md5=key, phash="" if h is None else f"{h:016x}")
                          for key, h in zip(md5s, hashes, strict=True)])


def _exemplars(order, values, scores, md5s, artists, hashes):
    chosen, seen, used, nearby = [], set(), set(), []
    for i in order:
        names, phash = artists[i], hashes[i]
        if md5s[i] in seen or not used.isdisjoint(names):
            continue
        if phash is not None:
            if any((phash ^ other).bit_count() <= TRAINING_PHASH_MAX_BITS for other in nearby):
                continue
            nearby.append(phash)
        seen.add(md5s[i])
        used.update(names)
        chosen.append({"md5": md5s[i], "artist": ", ".join(names) or None,
                       "projection": float(values[i]), "score": float(scores[i])})
        if len(chosen) == 6:
            break
    return chosen


def _frozen(module, device):
    # Reload may itself run under inference_mode. Such weights cannot be
    # saved by backward, even after enabling grad on the inputs.
    return copy.deepcopy(module).eval().to(device=device, dtype=torch.float32).requires_grad_(False)


def _target(model, z, axis, xy=None, ratings=None, xy_head=None):
    if axis in ("import", "rank"):
        inputs = z
        if getattr(model, "xy_dim", 2) != 0:
            if xy is None:
                xy = xy_head(z) if xy_head is not None else z.new_full((len(z), 2), .5)
            inputs = import_features(z, xy)
        if isinstance(model, TwoHeadRegressorEnsemble):
            imports, ranks = model.member_both_scores(inputs, ratings, detach_rank=False)
            return denormalize((ranks if axis == "rank" else imports).mean(dim=0)).flatten()
        if axis == "rank":
            if not hasattr(model, "rank_scores"):
                raise ValueError("Активная модель импорта не поддерживает ось Rank.")
            return (model.rank_scores(inputs) if ratings is None else model.rank_scores(inputs, ratings)).flatten()
        return (model(inputs) if ratings is None else model(inputs, ratings)).flatten()
    outputs = denormalize(model(z))
    if axis == "x-y":
        return outputs[:, 0] - outputs[:, 1]
    return outputs[:, 0 if axis == "x" else 1]


def _branches(model, axis):
    if axis in ("import", "rank"):
        if not hasattr(model, "members"):
            raise ValueError("Import concept discovery requires an ensemble.")
        return [member.trunk if hasattr(member, "trunk") else member.head for member in model.members]
    if hasattr(model, "x") and hasattr(model, "y"):
        return [model.x, model.y] if axis == "x-y" else [getattr(model, axis)]
    return [model]


@torch.inference_mode(False)
@torch.enable_grad()
def _responses(head_model, z, axis, xy, ratings, xy_head, device):
    """Differentiate independent rows in batches. Hooks live only on our private copy."""
    model = _frozen(head_model, device)
    if xy_head is not None and getattr(model, "xy_dim", 2) != 0:
        xy_head = _frozen(xy_head, device)
    captured = []
    for branch in _branches(model, axis):
        gelu = next((layer for layer in branch.modules() if isinstance(layer, nn.GELU)), None)
        if gelu is not None:
            gelu.register_forward_hook(lambda _, inputs, output: captured.append(output))

    predictions, gradients, hidden = [], [], []
    for start in range(0, len(z), 256):
        rows = slice(start, start + 256)
        batch = z[rows].to(device).detach().clone().requires_grad_()
        coords = None if xy is None else xy[rows].to(device).clone()
        codes = None if ratings is None else ratings[rows].to(device).clone()
        captured.clear()
        target = _target(model, batch, axis, coords, codes, xy_head)
        # For a contrast, project each branch onto the local signed derivative
        # of X-Y. Shared legacy trunks contribute only once.
        contrast = captured if axis == "x-y" else []
        grad, *local = torch.autograd.grad(target.sum(), [batch, *contrast])
        if local:
            h = torch.cat([a.detach() * g for a, g in zip(captured, local, strict=True)], 1)
        elif captured:
            h = torch.cat([a.detach() for a in captured], 1)
        else:
            # Legacy linear heads have no hidden layer.
            h = batch.detach() * grad
        predictions.append(target.detach().cpu())
        gradients.append(grad.cpu())
        hidden.append(h.cpu())
    return tuple(_finite(torch.cat(parts)) for parts in (predictions, gradients, hidden))


def _global_r2(z, gradients, scores):
    """Out-of-fold affine calibration of a single training-fold mean gradient."""
    if len(z) < 6:
        return None
    y = scores.double()
    total = (y - y.mean()).square().sum()
    if not total:
        return None
    order = torch.randperm(len(z), generator=torch.Generator().manual_seed(SEED))
    prediction = torch.empty_like(y)
    gradient_sum = gradients.sum(0)
    for test in order.tensor_split(6):
        train = torch.ones(len(z), dtype=torch.bool)
        train[test] = False
        direction = (gradient_sum - gradients[test].sum(0)) / (len(z) - len(test))
        projection = (z @ direction).double()
        center, mean = projection[train].mean(), y[train].mean()
        x = projection[train] - center
        slope = x.dot(y[train] - mean) / x.dot(x).clamp_min(1e-30)
        prediction[test] = mean + slope * (projection[test] - center)
    return _stat(1 - (y - prediction).square().sum() / total)


def _shares(dino, siglip):
    total = _stat(float(dino) + float(siglip))
    return (float(dino) / total, float(siglip) / total) if total else (0., 0.)


def _gradient_stats(z, gradients, scores):
    if not gradients.any():
        return {"global_r2": None, "mean_grad_cosine": None, "effective_rank": None,
                "encoder_share": {"dino": 0., "siglip": 0.}}
    mean = gradients.mean(0)
    cosine = F.cosine_similarity(gradients, mean, dim=1).mean() if mean.norm() else None
    # Eigenvalues of the smaller Gram matrix are the squared singular values.
    g = (gradients if len(gradients) <= DIM else gradients.T).double()
    energy = _finite(torch.linalg.eigvalsh(g @ g.T)).clamp_min_(0)
    p = energy[energy > 0] / energy.sum()
    rank = _stat((-p.dot(p.log())).exp()) if len(p) else None
    dino, siglip = _shares(gradients[:, :DINO_DIM].square().sum(), gradients[:, DINO_DIM:].square().sum())
    return {
        "global_r2": _global_r2(z, gradients, scores),
        "mean_grad_cosine": _stat(cosine) if cosine is not None else None,
        "effective_rank": rank, "encoder_share": {"dino": dino, "siglip": siglip},
    }


def _svd(matrix, count):
    # Oversample the range, without perturbing any caller's random stream.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(SEED)
        u, s, v = torch.svd_lowrank(matrix, q=min(count + 8, *matrix.shape), niter=4)
    keep = min(count, int((s > s[0] * 1e-6).sum()))
    return u[:, :keep], s[:keep], v[:, :keep]


def _ridge(z, projections):
    """All axes in one solve. The dual form saves work for small galleries."""
    x, y = z.double(), projections.double()
    x -= x.mean(0)
    y -= y.mean(0)
    dual = len(x) < x.shape[1]
    gram = x @ x.T if dual else x.T @ x
    gram.diagonal().add_(100.)
    solution = torch.linalg.solve(gram, y if dual else x.T @ y)
    weights = x.T @ solution if dual else solution
    return F.normalize(weights, dim=0).float()


def _tag_split(artists, indices=None, *, image_groups=()):
    """Keep collaborations and pHash variants together, including unsampled bridges."""
    parents = {}

    def root(name):
        while parents[name] != name:
            parents[name] = parents[parents[name]]
            name = parents[name]
        return name

    def join(left, right):
        left, right = root(left), root(right)
        parents[max(left, right)] = min(left, right)

    representatives = []
    for artist in artists:
        names = _artist_names(artist)
        representatives.append(names[0] if names else None)
        for name in names:
            parents.setdefault(name, name)
            join(names[0], name)

    for group in image_groups:
        names = [representatives[i] for i in group if representatives[i] is not None]
        for name in names[1:]:
            join(names[0], name)

    groups = sorted({root(name) for name in parents})
    random.Random(SEED).shuffle(groups)
    held = set(groups[:max(1, round(.3 * len(groups)))])
    discovery, evaluation = [], []
    for i, original in enumerate(range(len(artists)) if indices is None else indices):
        name = representatives[original]
        if name is not None:
            partition = evaluation if root(name) in held else discovery
            partition.append(i)
    return discovery, evaluation


def _tags(entries):
    tags = set()
    for entry in entries:
        name, category = entry.get("name"), entry.get("category")
        if (category in ("general", "character", "copyright") and isinstance(name, str) and name.strip()
                and not name.strip().lower().startswith(("meta:", "style:", "quality:", "rating:"))):
            tags.add((category, name.strip()))
    return tags


def _tag_evidence(values, artists, tags, split):
    """Compare equal-sized deciles separately, with completely disjoint artists."""
    if not tags or min(map(len, split)) < 2:
        return [], []
    counts = []
    for group in split:
        support = defaultdict(set)
        ordered = sorted(group, key=values.__getitem__)
        n = math.ceil(.1 * len(group))
        # A tie across either cutoff would assign evidence by input order.
        if values[ordered[n - 1]] == values[ordered[n]] or values[ordered[-n - 1]] == values[ordered[-n]]:
            return [], []
        top, bottom = Counter(), Counter()
        for tail, counter in ((ordered[-n:], top), (ordered[:n], bottom)):
            for i in tail:
                counter.update(tags[i])
                names = _artist_names(artists[i])
                for tag in tags[i]:
                    support[tag].update(names)
        counts.append((top, bottom, n, support))

    def odds(high, low, n):
        def logit(k):
            return math.log((k + .5) / (n - k + .5))
        return logit(high) - logit(low)

    evidence = []
    (top, bottom, n, support), (test_top, test_bottom, test_n, test_support) = counts
    for tag in top.keys() | bottom.keys():
        if top[tag] + bottom[tag] < 10 or len(support[tag]) < 3:
            continue
        if test_top[tag] + test_bottom[tag] < 1:
            continue
        discovery = odds(top[tag], bottom[tag], n)
        heldout = odds(test_top[tag], test_bottom[tag], test_n)
        if discovery * heldout > 0:
            evidence.append({
                "tag": tag[1], "category": tag[0], "log_odds": discovery,
                "top_count": top[tag] + test_top[tag], "bottom_count": bottom[tag] + test_bottom[tag],
                "artists": len(support[tag] | test_support[tag]), "heldout_consistent": True,
            })
    evidence.sort(key=lambda t: (-abs(t["log_odds"]), t["category"], t["tag"]))
    return [t for t in evidence if t["log_odds"] > 0][:6], [t for t in evidence if t["log_odds"] < 0][:6]


@torch.no_grad()
def discover_concepts(head_model, Z, md5s, *, axis="x", xy=None, ratings=None, scores=None, phashes=None,
                      artists_by_md5=None, tags_by_md5=None, n_axes=12, max_samples=6144, xy_head=None,
                      device="cpu", revision=None):
    """Return (JSON result, private axis_id -> unit CPU tensor).

    Z can be a dense matrix or a mapping of MD5s to unstacked vectors.
    xy contains normalized [0, 1] XY predictions as in import_features. Pass
    xy_head instead for end-to-end derivatives. Missing XY defaults to neutral
    for legacy models. Models with xy_dim=0 take the embeddings directly.
    scores, if provided, are scalar targets for orientation and correlation.
    """
    if axis not in ("x", "y", "x-y", "import", "rank"):
        raise ValueError("Unknown concept axis.")
    if n_axes < 1 or max_samples < 2 or len(md5s) < 2:
        raise ValueError("Concept discovery needs at least two images and one axis.")
    size = len(md5s)
    indices = random.Random(SEED).sample(range(size), max_samples) if size > max_samples else list(range(size))
    if isinstance(Z, Mapping):
        sampled = [md5s[i] for i in indices]
        z = _matrix(torch.stack([Z[key] for key in sampled]), sampled)
    else:
        z = _matrix(Z, md5s)[indices]
    z = _finite(z.cpu().float())
    artists, hashes = _metadata(md5s, phashes, artists_by_md5)
    split = _tag_split(artists, indices, image_groups=_image_groups(md5s, hashes)) if tags_by_md5 else None
    md5s, artists, hashes = ([items[i] for i in indices] for items in (md5s, artists, hashes))
    if xy is not None:
        xy = torch.as_tensor(xy).detach()
        if xy.shape != (size, 2):
            raise ValueError("Expected two XY coordinates per image.")
        xy = _finite(xy[indices].cpu().float())
    if ratings is not None:
        if not isinstance(ratings, torch.Tensor):
            ratings = [RATINGS.index(r) if isinstance(r, str) else r for r in ratings]
        ratings = torch.as_tensor(ratings).cpu().long().flatten()
        if len(ratings) != size or ((ratings < 0) | (ratings >= len(RATINGS))).any():
            raise ValueError("Expected a valid rating code per image.")
        ratings = ratings[indices]
    predictions, gradients, hidden = _responses(head_model, z, axis, xy, ratings, xy_head, device)
    scores = predictions if scores is None else _column(scores, size)[indices]
    report = {
        "available": True, "problem": None, "head": "import" if axis in ("import", "rank") else "xy", "axis": axis,
        "revision": revision, "analyzed": len(z), "axes": [], "blind_spots": [],
        **_gradient_stats(z, gradients, predictions),
    }
    # Identical branches can have varying hidden activations that cancel in X-Y.
    if report["effective_rank"] is None and predictions.min() == predictions.max():
        return report, {}
    # Accumulate the mean in double precision so a constant activation
    # cannot produce a spurious axis through float32 reduction error.
    centered = hidden - hidden.mean(0, dtype=torch.float64).float()
    u, s, _ = _svd(centered, min(n_axes, len(z) - 1))
    if not len(s):
        return report, {}
    ratios = _finite(s.square() / centered.square().sum()).clamp_max(1.)
    projections = _finite(u * s)
    weights = _finite(_ridge(z, projections))
    tags = [_tags(tags_by_md5.get(key, ())) for key in md5s] if tags_by_md5 else []
    steering = {}
    for index, (values, w) in enumerate(zip(projections.T, weights.T, strict=True)):
        corr = spearman_rank_correlation(values, scores)
        if corr is not None and corr < 0:
            values, w, corr = -values, -w, -corr
        w = w.contiguous()
        axis_id = f"{axis}-{index}-{hashlib.sha256(w.numpy().tobytes()).hexdigest()[:16]}"
        if w.norm():
            steering[axis_id] = w
        dino, siglip = _shares(w[:DINO_DIM].square().sum(), w[DINO_DIM:].square().sum())
        positive, negative = _tag_evidence(values.tolist(), artists, tags, split)
        order = values.argsort().tolist()
        report["axes"].append({
            "axis_id": axis_id, "index": index, "variance_ratio": float(ratios[index]), "score_corr": corr,
            "dino_share": dino, "siglip_share": siglip, "steerable": axis_id in steering,
            "label_status": "verified_tags" if positive or negative else "visual_only",
            "positive_tags": positive, "negative_tags": negative,
            "positive_exemplars": _exemplars((i for i in reversed(order) if values[i] > 0), values, scores,
                                            md5s, artists, hashes),
            "negative_exemplars": _exemplars((i for i in order if values[i] < 0), values, scores,
                                            md5s, artists, hashes),
        })
    return report, steering


def _kmeans(points, k):
    """Deterministic k-means++ in the error-weighted discovery subspace."""
    generator = torch.Generator().manual_seed(SEED)
    centers = [points[torch.randint(len(points), (), generator=generator)]]
    distance = torch.full((len(points),), torch.inf)
    for _ in range(k - 1):
        distance = torch.minimum(distance, (points - centers[-1]).square().sum(1))
        if distance.max().item() <= 1e-10:
            break
        centers.append(points[torch.multinomial(distance, 1, generator=generator).item()])
    centers = torch.stack(centers)
    previous = None
    for _ in range(50):
        labels = torch.cdist(points, centers).argmin(1)
        if previous is not None and torch.equal(previous, labels):
            break
        previous = labels
        for i in range(len(centers)):
            mask = labels == i
            if mask.any():
                centers[i] = points[mask].mean(0)
    return centers


@torch.no_grad()
def discover_blind_spots(Z, md5s, targets, oof_preds, *, phashes=None, artists_by_md5=None):
    """Return OOF error clusters. Evaluation errors never affect the learned regions."""
    z = _finite(_matrix(Z, md5s).cpu().float())
    preds = _column(oof_preds, len(z), dtype=torch.float64)
    errors = _finite(preds - _column(targets, len(z), dtype=torch.float64))
    artists, hashes = _metadata(md5s, phashes, artists_by_md5)
    groups = _image_groups(md5s, hashes)
    if len(groups) < 2:
        return []
    discovery, evaluation = split_groups(groups, .35, SEED)
    if len(discovery) < 8:
        return []
    group_by_index = {i: group_id for group_id, group in enumerate(groups) for i in group}
    weights = errors[discovery].abs().clamp_max(6.).float()
    centered = z - z[discovery].mean(0)
    _, s, basis = _svd(centered[discovery] * weights[:, None], 16)
    if not len(s):
        return []
    # Weight the fit, not the coordinates used to assign new images. Otherwise
    # a large held-out residual could itself select a high-error cluster.
    points = centered @ basis
    k = min(12, max(8, round(math.sqrt(len(discovery) / 4))))
    centers = _kmeans(points[discovery], k)
    labels = torch.cdist(points, centers).argmin(1).tolist()
    absolute = errors.abs()
    overall = _stat(absolute[discovery].mean())
    baseline = _stat(absolute[evaluation].mean())
    clusters = []
    for cluster in range(len(centers)):
        train = [i for i in discovery if labels[i] == cluster]
        test = [i for i in evaluation if labels[i] == cluster]
        if not train:
            continue
        bias = _stat(errors[train].mean())
        mae = _stat(absolute[train].mean())
        eval_mae = _stat(absolute[test].mean()) if test else None
        eval_bias = _stat(errors[test].mean()) if test else None
        order = sorted(train, key=lambda i: -float(absolute[i]))
        clusters.append({
            "cluster_id": cluster, "count": len(train), "mae": mae,
            "overall_mae": overall, "signed_bias": bias, "eval_mae": eval_mae, "eval_bias": eval_bias,
            "replicated": (mae >= overall + .15 and len({group_by_index[i] for i in test}) >= 5
                           and eval_mae >= baseline + .25 and abs(bias) > 1e-6 and abs(eval_bias) > 1e-6
                           and bias * eval_bias > 0),
            "exemplars": _exemplars(order, errors, preds, md5s, artists, hashes),
        })
    return sorted(clusters, key=lambda c: c["mae"] - overall, reverse=True)


def _content_box(image, side):
    # Pillow rounds both the contained size and the centered paste offset.
    if min(image.size) * side < max(image.size):
        return None
    width = round(image.width / max(image.size) * side)
    height = round(image.height / max(image.size) * side)
    left, top = round((side - width) / 2), round((side - height) / 2)
    return [left / side, top / side, (left + width) / side, (top + height) / side]


def _shift_fusion_pixels(pixels, dy, dx):
    if dy == 0 and dx == 0:
        return pixels
    # pixels: (1, 2, 3, H, W). Sample base[y + dy, x + dx] with replicate border padding.
    b, t, c, h, w = pixels.shape
    flat = pixels.reshape(b * t, c, h, w)
    pad_left = max(0, -dx)
    pad_right = max(0, dx)
    pad_top = max(0, -dy)
    pad_bottom = max(0, dy)
    padded = F.pad(flat, (pad_left, pad_right, pad_top, pad_bottom), mode="replicate")
    y0 = pad_top + dy
    x0 = pad_left + dx
    shifted = padded[:, :, y0:y0 + h, x0:x0 + w]
    return shifted.reshape(b, t, c, h, w)


def compute_patch_heatmap(
    encoder, head_model, image_bytes, *, head_kind="x", xy_head=None, rating=None, device="cpu", subpixel=1,
):
    """Differentiate the pooled head only. Positive values support the requested score."""
    if head_kind not in ("x", "y", "import", "rank"):
        raise ValueError("Unknown heatmap head.")
    if subpixel not in (1, 2):
        raise ValueError("subpixel must be 1 or 2.")
    unavailable = {
        "available": False, "problem": "Patch heatmaps require the 384px fusion-v03 encoder.",
        "head": head_kind, "grid_rows": 0, "grid_cols": 0, "combined": [], "dino_share": 0.,
        "siglip_share": 0., "content_box": [0., 0., 1., 1.],
    }
    if (getattr(encoder, "backbone", None) != FUSION_V03_BACKBONE or getattr(encoder, "image_size", None) != 384
            or not hasattr(encoder, "dino") or not hasattr(encoder, "prepare")):
        return unavailable
    image = decode_image(image_bytes)
    box = _content_box(image, encoder.image_size)
    if box is None or box[2] <= box[0] or box[3] <= box[1]:
        return {**unavailable, "problem": "Слишком экстремальные пропорции изображения для карты внимания"}

    siglip = encoder.siglip
    pool = getattr(siglip, "attn_pool", None)
    if pool is None or head_model is None:
        return unavailable

    with torch.inference_mode(False), torch.no_grad():
        base_pixels = encoder.prepare(image).unsqueeze(0).to(device)
        attention = _frozen(pool, device) if isinstance(pool, nn.Module) else pool
        model = _frozen(head_model, device)
        xy = fixed_rating = None
        if head_kind in ("import", "rank"):
            if xy_head is not None and getattr(model, "xy_dim", 2) != 0:
                xy = _frozen(xy_head, device)
            if rating is not None:
                code = RATINGS.index(rating) if isinstance(rating, str) else rating
                if code not in range(len(RATINGS)):
                    raise ValueError("Invalid heatmap rating.")
                fixed_rating = torch.tensor([code], dtype=torch.long, device=device)
            elif subpixel == 2 and getattr(model, "image_rating", None) is not None:
                # All four samples are offset by ±4 px. Classify the original image once.
                fixed_rating = model.image_rating(encoder.encode(base_pixels)).argmax(dim=1)
    patch_step = 16 // subpixel
    half_offset = (16 - patch_step) // 2
    shifts = [(sy, sx) for sy in range(subpixel) for sx in range(subpixel)]
    grid_side = 24 * subpixel
    d_grid = torch.zeros((grid_side, grid_side), dtype=torch.float32)
    s_grid = torch.zeros((grid_side, grid_side), dtype=torch.float32)

    batch_size = 4

    for start in range(0, len(shifts), batch_size):
        chunk = shifts[start:start + batch_size]
        batch_n = len(chunk)
        with torch.no_grad():
            batch_pixels = torch.cat([
                _shift_fusion_pixels(
                    base_pixels,
                    sy * patch_step - half_offset,
                    sx * patch_step - half_offset,
                )
                for sy, sx in chunk
            ], dim=0)
            dino_tokens, = encoder.dino.model.forward_intermediates(
                batch_pixels[:, 0], indices=[encoder.blocks[-1] - 1], return_prefix_tokens=False,
                norm=True, stop_early=True, output_fmt="NLC", intermediates_only=True,
            )
            siglip_tokens = siglip.forward_features(batch_pixels[:, 1])
            if dino_tokens.shape != (batch_n, 576, DINO_DIM) or siglip_tokens.shape != (batch_n, 576, SIGLIP_DIM):
                return unavailable

        with torch.inference_mode(False), torch.enable_grad():
            dino, sig = (tokens.detach().float().clone().requires_grad_() for tokens in (dino_tokens, siglip_tokens))
            features = fuse_features(dino.mean(1), attention(sig))
            codes = fixed_rating.expand(batch_n) if fixed_rating is not None else None
            score = _target(model, features, head_kind, ratings=codes, xy_head=xy)
            gd, gs = torch.autograd.grad(score.sum(), (dino, sig))
            d_maps, s_maps = (
                (tokens.detach() * grad).sum(-1).reshape(batch_n, 24, 24).cpu()
                for tokens, grad in ((dino, gd), (sig, gs))
            )
        for idx, (sy, sx) in enumerate(chunk):
            d_grid[sy::subpixel, sx::subpixel] = d_maps[idx]
            s_grid[sy::subpixel, sx::subpixel] = s_maps[idx]

    d = d_grid.flatten()
    s = s_grid.flatten()
    combined = _finite(d + s)
    scale = float(combined.abs().quantile(.98)) or float(combined.abs().max()) or 1.
    d_share, s_share = _shares(d.abs().sum(), s.abs().sum())

    def grid(values):
        return (values / scale).clamp(-1, 1).tolist()

    return {
        "available": True, "problem": None, "head": head_kind,
        "grid_rows": grid_side, "grid_cols": grid_side,
        "combined": grid(combined), "dino": grid(d), "siglip": grid(s),
        "dino_share": d_share, "siglip_share": s_share, "content_box": box,
    }
