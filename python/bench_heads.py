"""Benchmark fusion heads on cached embeddings without writing training artifacts."""

import argparse
import csv
import json
import os
import pickle
import struct
from dataclasses import dataclass, replace
from itertools import chain
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

import arena_data
import import_regressor as reg
import train
from import_model import (
    RATINGS,
    image_rating_model,
    import_features,
    import_scores,
    runtime_embeddings,
)
from import_training import split_import_datasets
from model import (
    BACKBONES,
    FUSION_BACKBONE,
    FUSION_PRESETS,
    FUSION_V03_BACKBONE,
    LEGACY_BLOCKS,
    SCORE_MAX,
    SCORE_MIN,
    SEPARATE_MLP_HEAD_KIND,
    checkpoint_settings,
    denormalize,
    fuse_features,
    load_head,
    make_encoder,
    normalize,
    pick_device,
)
from monembeddb import compatible_signature, fetch_embeddings
from ridge import DEFAULT_ALPHAS
from training_pool import DEFAULT_MPS_TRAINING_WORKERS, parallel_training, training_workers


@dataclass(frozen=True)
class MLP:
    widths: tuple[int, ...]
    dropout: float
    batch_size: int = 256
    shared_trunk: bool = False
    gap_loss_weight: float = 0.0


XY_CONFIGS = {
    "mlp-512x512-d0.1-b32": MLP((512, 512), .1, 32),
    "mlp-512x512-d0.1-b256": MLP((512, 512), .1),
    "shared-512x512-d0.1-b256": MLP((512, 512), .1, shared_trunk=True),
    "gap-512x512-d0.1-b256": MLP((512, 512), .1, gap_loss_weight=.5),
    "mlp-256x64-d0.3-b256": MLP((256, 64), .3),
    "mlp-256x64-d0.4-b256": MLP((256, 64), .4),
    "mlp-128-d0.3-b256": MLP((128,), .3),
    "ridge": None,
    "huber": None,
}
REGRESSOR_CONFIGS = {
    "reg-512x512-d0.1-b256": MLP((512, 512), .1),
    "reg-256x256-d0.1-b256": MLP((256, 256), .1),
    "reg-256x64-d0.3-b256": MLP((256, 64), .3),
    "reg-256x64-d0.4-b256": MLP((256, 64), .4),
    "reg-128-d0.3-b256": MLP((128,), .3),
    "reg-ridge": None,
}


def default_csv():
    for path in (Path("export/ratings.csv"), Path("../monscorer/ratings.csv")):
        if path.is_file():
            return path
    return Path(".monlearner/ratings.csv")


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def make_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--target", choices=("xy", "regressor", "both"), default="xy")
    parser.add_argument("--csv", type=Path, default=default_csv(), help="X/Y ratings")
    parser.add_argument("--arena-dir", type=Path, default=Path(".monlearner"), help="Arena CSV directory")
    parser.add_argument("--dataset", type=Path, help="optional CSV with additional meta:validation tags")
    parser.add_argument("--checkpoint", type=Path, default=Path("head.pt"), help="X/Y checkpoint for Arena inputs")
    parser.add_argument("--rating-checkpoint", type=Path, help="optional visual rating classifier for held-out rows")
    parser.add_argument("--cache", type=Path, default=Path(".monlearner/embeddings"), help="embedding cache")
    parser.add_argument("--backbone", choices=FUSION_PRESETS, default=FUSION_V03_BACKBONE, help="X/Y fusion preset")
    parser.add_argument("--device", choices=("auto", "mps", "cuda", "cpu"), default="auto")
    parser.add_argument("--mps-workers", type=positive_int, default=DEFAULT_MPS_TRAINING_WORKERS,
                        help="maximum concurrent Metal folds")
    parser.add_argument("--folds", type=positive_int, default=train.OOF_FOLD_COUNT, help="pHash-grouped folds")
    parser.add_argument("--seed", type=int, default=42, help="split and training seed")
    parser.add_argument("--epochs", type=positive_int, help="fixed epochs for fast runs, otherwise adaptive training")
    parser.add_argument("--configs", nargs="+", choices=(*XY_CONFIGS, *REGRESSOR_CONFIGS), help="run only these heads")
    parser.add_argument("--output-csv", type=Path)
    parser.add_argument("--output-json", type=Path)
    external = parser.add_mutually_exclusive_group()
    external.add_argument("--monembeddb-url", help="look up cache misses over HTTP(S)")
    external.add_argument("--monembeddb-ssh", help="look up cache misses via SSH")
    return parser


def benchmark_folds(rows, folds, seed):
    groups = train.rating_groups(rows)
    if folds < 2 or len(groups) < 2:
        raise ValueError("OOF requires at least two folds and two independent pHash groups.")
    print(f"{len(rows)} images, {len(groups)} groups (pHash ≤ {train.TRAINING_PHASH_MAX_BITS} bits), "
          f"{min(folds, len(groups))} folds", flush=True)
    return train.grouped_folds(groups, seed, folds)


def paired_group_bootstrap_ci(baseline, candidate, groups, *, samples=2000, seed=42):
    """95% percentile CI for the change in mean per-image loss (candidate minus baseline)."""
    baseline, candidate = (np.asarray(loss, dtype=np.float64) for loss in (baseline, candidate))
    if baseline.ndim != 1 or baseline.shape != candidate.shape or not len(baseline) or samples < 1:
        raise ValueError("Expected two aligned non-empty loss vectors and positive sample count.")
    delta = candidate - baseline
    groups = [list(group) for group in groups]
    if (not np.isfinite(delta).all() or not all(map(len, groups))
            or sorted(chain.from_iterable(groups)) != list(range(len(delta)))):
        raise ValueError("pHash groups must partition all finite paired losses.")
    sizes = np.array(list(map(len, groups)))
    sums = np.array([delta[group].sum() for group in groups])
    rng = np.random.default_rng(seed)
    estimates = np.empty(samples)
    # Resample whole groups together, retaining the per-image weighting of OOF MAE.
    for start in range(0, samples, 64):
        batch = estimates[start:start + 64]
        draw = rng.integers(len(groups), size=(len(batch), len(groups)))
        batch[:] = sums[draw].sum(axis=1) / sizes[draw].sum(axis=1)
    low, high = np.quantile(estimates, [.025, .975])
    return float(low), float(high)


def xy_diagnostics(predictions, targets):
    """Both tensors use the signed rating scale."""
    residuals = predictions - targets
    opposite = (targets[:, 0] * targets[:, 1]) < 0
    centered = residuals.double()
    centered = centered - centered.mean(0)
    x, y = centered.T
    scale = x.norm() * y.norm()
    return {
        "opposite_sign_count": int(opposite.sum()),
        "opposite_sign_mae": float(residuals[opposite].abs().mean()) if opposite.any() else None,
        "residual_correlation": float(x.dot(y) / scale) if scale else None,
    }


def worker_count(device, jobs, mps_workers):
    key = "MONLEARNER_MPS_WORKERS"
    previous = os.environ.get(key)
    try:
        os.environ[key] = str(mps_workers)
        return training_workers(device, jobs)
    finally:
        if previous is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = previous


def run_grid(target, grid, configs, folds, device, mps_workers, data, evaluate, job_args, metrics):
    selected = [name for name in grid if configs is None or name in configs]
    if not selected or (configs and set(configs) - grid.keys()):
        raise ValueError(f"Invalid {target} configuration selection: {configs}")
    workers = worker_count(device, len(folds), mps_workers)
    print(f"{target} · {device} · {workers} worker(s)", flush=True)
    key = "oof_mae_mean" if target == "xy" else "oof_mae"
    results = []
    for index, name in enumerate(selected, 1):
        print(f"[{index}/{len(selected)}] {name}", flush=True)
        start = monotonic()
        args = job_args(name)
        jobs = [(folds, number, args, device) for number in range(len(folds))]
        if workers > 1:
            completed = parallel_training(data, evaluate, jobs, workers)
        else:
            completed = (evaluate(data, *job) for job in jobs)
        shape = (len(data[0]), 2) if target == "xy" else (len(data[0]),)
        predictions = torch.full(shape, torch.nan)
        for number, values in completed:
            valid = list(chain.from_iterable(folds[number]))
            predictions[valid] = torch.as_tensor(values, dtype=predictions.dtype)
        if not torch.isfinite(predictions).all():
            raise ValueError(f"{name} produced missing or non-finite OOF predictions.")
        row = {"target": target, "config": name, **metrics(predictions), "elapsed_s": monotonic() - start}
        print(f"  {name} · OOF MAE {row[key]:.4f} · {row['elapsed_s']:.2f}s", flush=True)
        results.append(row)
    return sorted(results, key=lambda row: row[key])


def benchmark_xy(ratings, embeddings, *, configs=None, folds=train.OOF_FOLD_COUNT, seed=42,
                 epochs=None, device="cpu", mps_workers=DEFAULT_MPS_TRAINING_WORKERS,
                 backbone=FUSION_V03_BACKBONE):
    """Evaluate rows aligned with a CPU tensor of fusion embeddings."""
    partitions = benchmark_folds(ratings, folds, seed)
    targets = normalize(torch.tensor([(row.x, row.y) for row in ratings], dtype=torch.float32))
    if len(embeddings) != len(ratings):
        raise ValueError("Expected one embedding per X/Y rating.")

    def options(name):
        spec = XY_CONFIGS[name]
        if spec is None:
            return argparse.Namespace(head=name, seed=seed, val_fraction=0.0)
        return argparse.Namespace(
            head=SEPARATE_MLP_HEAD_KIND, backbone=backbone, seed=seed, hidden_widths=spec.widths,
            dropout=spec.dropout, lr=2e-4, batch_size=spec.batch_size, patience=12, val_fraction=.2,
            epochs=epochs or 100, epochs_x=epochs, epochs_y=epochs,
            shared_trunk=spec.shared_trunk, gap_loss_weight=spec.gap_loss_weight,
        )

    def metrics(predictions):
        mae = train.axis_mae(predictions, targets)
        signed_predictions, signed_targets = denormalize(predictions), denormalize(targets)
        x, y = signed_predictions.T
        tx, ty = signed_targets.T
        return {
            "oof_mae_x": mae["x"], "oof_mae_y": mae["y"], "oof_mae_mean": (mae["x"] + mae["y"]) / 2,
            "spearman_x": reg.spearman_rank_correlation(x, tx), "spearman_y": reg.spearman_rank_correlation(y, ty),
            "kendall_x": reg.kendall_tau_b(x, tx), "kendall_y": reg.kendall_tau_b(y, ty),
            **xy_diagnostics(signed_predictions, signed_targets),
        }

    return run_grid("xy", XY_CONFIGS, configs, partitions, torch.device(device), mps_workers,
                    (embeddings.float(), targets), train.evaluate_xy_fold, options, metrics)


def arena_reference(items, matches, *, group_prior_std=arena_data.BT_GROUP_PRIOR_STD):
    # BT-MAP warm-starts from elo. Only the pre-vote prior can enter a training split.
    priors = [replace(row, elo=row.init_elo) for row in items]
    keys = {row.md5 for row in priors}
    local = [m for m in matches if not m.undone and m.left_md5 in keys and m.right_md5 in keys]
    rated, scale = arena_data.recompute_arena_ratings(priors, local, group_prior_std=group_prior_std)
    return rated, local, scale


def arena_partition(items, matches, indices, groups=None, *, group_prior_std=arena_data.BT_GROUP_PRIOR_STD):
    rated, _, scale = arena_reference((items[i] for i in indices), matches, group_prior_std=group_prior_std)
    targets = torch.tensor([row.score for row in rated], dtype=torch.float32)
    counts = torch.tensor([row.matches for row in rated])
    if groups is None:
        groups = train.rating_groups(rated)
    weights = reg.suppress_unplayed_group_clones(reg.arena_sample_weights(counts), counts, groups)
    return targets, weights, scale


def arena_fold_data(items, matches, folds, number, seed, tune, group_of=None, *,
                    group_prior_std=arena_data.BT_GROUP_PRIOR_STD):
    groups = list(chain.from_iterable(folds[:number] + folds[number + 1:]))
    indices = list(chain.from_iterable(groups))
    if group_of is None:
        group_of = reg.phash_group_ids(groups, len(items))
    local_groups = reg.subset_phash_groups(group_of, indices)
    outer = arena_partition(items, matches, indices, local_groups, group_prior_std=group_prior_std)
    inner = None
    if tune and len(local_groups) > 1:
        train_ids, valid_ids = train.split_groups(local_groups, .2, seed)
        train_indices = [indices[i] for i in train_ids]
        train_groups = reg.subset_phash_groups(group_of, train_indices)
        inner = train_ids, valid_ids, arena_partition(
            items, matches, train_indices, train_groups, group_prior_std=group_prior_std,
        )
    return indices, local_groups, outer, inner


def _weighted_ridge_predictions(x, y, weights, validation, alphas):
    """Fit one scalar head per alpha on layer-normalized features, with an unpenalized intercept."""
    w = weights.double().clamp_min(0)
    keep = w > 0
    if not keep.any():
        return x.new_full((len(validation), len(alphas)), normalize(0.0))
    x, y, w = x[keep], y[keep], w[keep]
    w = w / w.mean()
    mean_x = w @ x / w.sum()
    mean_y = w @ y / w.sum()
    # Apply row weights after layer normalization and weighted centering.
    root = w.sqrt()
    x = (x - mean_x) * root[:, None]
    y = (y - mean_y) * root

    # Match ridge_parameters' dimension-scaled penalty and solve the smaller system.
    dim = x.shape[1]
    dual = len(x) < dim
    gram, rhs = (x @ x.T, y) if dual else (x.T @ x, x.T @ y)
    identity = torch.eye(len(gram), dtype=x.dtype, device=x.device)
    solutions = torch.stack([torch.linalg.solve(gram + alpha * dim * identity, rhs) for alpha in alphas], dim=1)
    coefficients = x.T @ solutions if dual else solutions
    return ((validation - mean_x) @ coefficients + mean_y).clamp(0, 1)


def ridge_scores(inputs, ratings, targets, validation, visual, inner, *, weights):
    def features(x, codes):
        rows = torch.cat((x, F.one_hot(codes, len(RATINGS)).to(x.dtype)), dim=1)
        return F.layer_norm(rows.double(), (rows.shape[1],))

    x = features(inputs, ratings)
    y = normalize(targets.double())
    if inner is None:
        fit = valid = slice(None)
        local_targets, local_weights = targets, weights
    else:
        fit, valid, (local_targets, local_weights, _) = inner
    valid_weights = weights[valid].double().clamp_min(0)
    keep = valid_weights > 0
    candidates = _weighted_ridge_predictions(
        x[fit], normalize(local_targets.double()), local_weights, x[valid][keep], DEFAULT_ALPHAS,
    )
    errors = (candidates - y[valid][keep, None]).abs()
    alpha = DEFAULT_ALPHAS[(valid_weights[keep] @ errors).argmin().item()]
    scores = _weighted_ridge_predictions(x, y, weights, features(validation, visual), (alpha,))
    return denormalize(scores[:, 0]).float()


def evaluate_regressor_fold(data, folds, number, args, device):
    inputs, ratings, visual, pairs, partitions = data
    indices, groups, (targets, weights, scale), inner = partitions[number]
    valid = list(chain.from_iterable(folds[number]))
    spec, epochs, seed = args

    def tuning_partition(train_ids):
        # Cached targets are positional. Fail if the trainer changes its inner split.
        if inner is None or train_ids != inner[0]:
            raise ValueError("Regressor tuning split does not match the cached Arena partition.")
        return inner[2]

    if spec is None:
        scores = ridge_scores(inputs[indices], ratings[indices], targets, inputs[valid], visual[valid], inner,
                              weights=weights)
    else:
        model, _ = reg.fit_regressor_ensemble(
            inputs[indices], ratings[indices], targets, inputs.shape[1] - 2, spec.widths, epochs, seed,
            device, stage=f"OOF {number + 1}/{len(folds)}", member_count=3, dropout=spec.dropout,
            weights=weights, batch_size=spec.batch_size, pair_indices=reg.subset_pairs(pairs, indices, len(inputs)),
            elo_half_span=reg.elo_half_span_from_scale(scale), groups=groups,
            tuning_partition=tuning_partition,
        )
        scores = import_scores(model, inputs[valid], device, visual[valid])
    return number, scores.tolist()


def benchmark_regressor(items, matches, inputs, *, visual_ratings=None, configs=None, folds=train.OOF_FOLD_COUNT,
                        seed=42, epochs=None, device="cpu", mps_workers=DEFAULT_MPS_TRAINING_WORKERS,
                        group_prior_std=arena_data.BT_GROUP_PRIOR_STD):
    """Evaluate Arena items aligned with import_features (embeddings plus signed X/Y)."""
    partitions = benchmark_folds(items, folds, seed)
    if len(inputs) != len(items) or len({item.md5 for item in items}) != len(items):
        raise ValueError("Expected one input per unique Arena item.")
    targets = torch.tensor([item.score for item in items], dtype=torch.float32)
    if not ((targets >= SCORE_MIN) & (targets <= SCORE_MAX)).all():
        raise ValueError("Arena scores must be in [-10, 10].")
    counts = torch.tensor([item.matches for item in items])
    ratings = torch.tensor([reg.arena_import_row(item).rating for item in items])
    visual = ratings if visual_ratings is None else visual_ratings
    # Share identical labels across candidates. Development targets and counts stay out of the worker snapshot.
    tune = epochs is None or configs is None or "reg-ridge" in configs
    group_of = reg.phash_group_ids(chain.from_iterable(partitions), len(items))
    splits = [
        arena_fold_data(items, matches, partitions, i, seed, tune, group_of, group_prior_std=group_prior_std)
        for i in range(len(partitions))
    ]
    data = inputs.float(), ratings, visual, reg.training_pairs(items, matches), splits

    def metrics(predictions):
        stats = reg.regression_metrics(predictions, targets, matches_counts=counts)
        lookup = dict(zip((item.md5 for item in items), predictions.tolist(), strict=True))
        return {
            "oof_mae": stats["mae"], "oof_rmse": stats["rmse"], "spearman": stats["spearman"],
            "kendall": stats["kendall"], "compared_mae": stats.get("compared_mae"),
            "pairwise_acc": reg.pairwise_match_accuracy(lookup, matches)["accuracy"],
        }

    return run_grid("regressor", REGRESSOR_CONFIGS, configs, partitions, torch.device(device), mps_workers,
                    data, evaluate_regressor_fold, lambda name: (REGRESSOR_CONFIGS[name], epochs, seed), metrics)


def cache_encoder(backbone, device, checkpoint=None):
    """Resolve cache identities without downloading or materializing the image encoders."""
    preset = FUSION_PRESETS[backbone]
    if checkpoint is not None:
        signature = checkpoint["encoder"]
    elif backbone == FUSION_V03_BACKBONE:
        signature = compatible_signature()
    else:
        return make_encoder(backbone, preset.image_size, device, local_files_only=True)

    # FusionEncoder stores both component identities in the fusion signature.
    dino_signature, siglip_sha = signature.removeprefix("fusion-v1-").rsplit("-", 1)
    _, version, _ = dino_signature.split("-", 2)
    spec = BACKBONES[preset.dino_backbone]
    blocks = tuple(range(1, spec.block_count + 1))
    dino = SimpleNamespace(
        signature=dino_signature, spec=spec, all_blocks=blocks, legacy_blocks=blocks[-len(LEGACY_BLOCKS):],
        legacy_dim=len(LEGACY_BLOCKS) * 2 * spec.token_dim,
    )
    return SimpleNamespace(
        device=device, backbone=backbone, image_size=preset.image_size, signature=signature,
        spec=BACKBONES[backbone], blocks=blocks[-1:], dino=dino, siglip_dim=preset.siglip_dim,
        siglip_signature=f"siglip2-attention-v1-{version}-{siglip_sha}",
        siglip_metadata={"model": preset.siglip_architecture, "image_size": preset.image_size,
                         "weights_sha256": siglip_sha, "timm_version": version},
    )


def cache_entry(read, *args):
    # A broken torch archive is a miss for this entry only.
    try:
        return read(*args)
    except (OSError, EOFError, pickle.UnpicklingError, struct.error, RuntimeError, ValueError, IndexError, KeyError,
            AttributeError, TypeError, OverflowError):
        return None


def load_embeddings(rows, encoder, args):
    cache = args.cache
    dim = encoder.spec.token_dim
    features = runtime_embeddings(cache, encoder.signature, dim, [row for row in rows if getattr(row, "sha256", "")])
    fused = train.fusion_cache_dir(cache, encoder.signature)
    siglip = cache / encoder.siglip_signature
    archive = {}
    if encoder.backbone == FUSION_BACKBONE:
        archive = cache_entry(train.read_siglip_archive, cache, encoder.siglip_metadata) or {}
    # Follow the training collector's order, allowing each cache to cover the others' misses.
    for row in rows:
        md5 = row.md5
        name = f"{md5}.pt"
        attention = cache_entry(train.read_embedding, siglip / name, encoder.siglip_dim)
        if attention is None:
            attention = archive.get(md5)
        if attention is not None:
            dino = cache_entry(train.cached_dino_features, [md5], encoder.dino, cache, encoder.blocks)
            if dino:
                vector = fuse_features(dino[md5].float(), attention.float())
                if vector.shape == (dim,) and torch.isfinite(vector).all():
                    features[md5] = vector
        if md5 not in features:
            vector = cache_entry(train.read_embedding, fused / name, dim)
            if vector is not None:
                features[md5] = vector
    if args.monembeddb_url or args.monembeddb_ssh:
        missing = [row for row in rows if row.md5 not in features]
        features.update(fetch_embeddings(missing, encoder, args.monembeddb_url, args.monembeddb_ssh))
    available = [row for row in rows if row.md5 in features]
    print(f"Embeddings found for {len(available)}/{len(rows)} images.", flush=True)
    if len(available) < 2:
        raise ValueError("Need at least two compatible embeddings. Check --cache and the encoder signature.")
    return available, torch.stack([features[row.md5] for row in available]).float()


@torch.no_grad()
def regressor_inputs(items, embeddings, encoder, checkpoint, rating_checkpoint):
    head, _, _ = load_head(checkpoint, encoder)
    xy = torch.cat([head(batch.to(encoder.device)).cpu() for batch in embeddings.split(256)])
    oof = checkpoint.get("oof_predictions") or {}
    covered = [i for i, item in enumerate(items) if item.md5 in oof]
    if covered:
        xy[covered] = normalize(torch.tensor([oof[items[i].md5] for i in covered], dtype=xy.dtype))
    print(f"Checkpoint OOF X/Y for {len(covered)}/{len(items)} images, final head for the rest.", flush=True)
    visual = None
    if rating_checkpoint:
        saved = torch.load(rating_checkpoint, map_location="cpu", weights_only=True)
        classifier = image_rating_model(saved, encoder.signature, encoder.spec.token_dim).to(encoder.device)
        visual = torch.cat([classifier(batch.to(encoder.device)).argmax(1).cpu() for batch in embeddings.split(256)])
    return import_features(embeddings, xy), visual


def read_arena(directory, dataset=None):
    items_path = directory / arena_data.ARENA_ITEMS_FILENAME
    matches_path = directory / arena_data.ARENA_MATCHES_FILENAME
    with arena_data.arena_lock(directory / "arena", shared=True):
        if not items_path.is_file():
            raise ValueError(f"Missing Arena input: {items_path}")
        items = arena_data.read_arena_items(items_path)
        matches = arena_data.read_arena_matches(matches_path)
        meta = arena_data.read_arena_meta(directory / arena_data.ARENA_META_FILENAME) or {}
        group_prior_std = meta.get("group_prior_std", arena_data.BT_GROUP_PRIOR_STD)
        samples = arena_data.read_arena_validation(directory / arena_data.ARENA_VALIDATION_FILENAME)
    tagged = reg.arena_validation_images(directory, dataset, samples=samples)
    training, _, _ = split_import_datasets([reg.arena_import_row(item) for item in items], [], tagged)
    keep = {row.md5 for row in training}
    rated, local, _ = arena_reference(
        (item for item in items if item.md5 in keep), matches, group_prior_std=group_prior_std,
    )
    return rated, local, group_prior_std


def format_markdown(rows):
    if not rows:
        return ""
    columns = list(rows[0])

    def display(value):
        if value is None:
            return "—"
        return f"{value:.4f}" if isinstance(value, float) else str(value)

    values = [[display(row[col]) for col in columns] for row in rows]
    widths = [max(4, len(name), *(len(row[i]) for row in values)) for i, name in enumerate(columns)]

    def line(cells):
        return "| " + " | ".join(
            cell.ljust(width) if name in ("target", "config") else cell.rjust(width)
            for name, cell, width in zip(columns, cells, widths, strict=True)
        ) + " |"

    rule = ["-" * width if name in ("target", "config") else "-" * (width - 1) + ":"
            for name, width in zip(columns, widths, strict=True)]
    return "\n".join([line(columns), line(rule), *(line(row) for row in values)])


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main(argv=None):
    parser = make_parser()
    args = parser.parse_args(argv)
    grids = {"xy": XY_CONFIGS, "regressor": REGRESSOR_CONFIGS}
    if args.target != "both":
        grids = {args.target: grids[args.target]}
    if args.configs and set(args.configs) - set(chain.from_iterable(grids.values())):
        parser.error("selected configs must belong to --target")
    if args.folds < 2:
        parser.error("--folds must be at least 2")
    inputs = [args.csv, args.checkpoint, args.rating_checkpoint, args.dataset,
              args.arena_dir / arena_data.ARENA_ITEMS_FILENAME, args.arena_dir / arena_data.ARENA_MATCHES_FILENAME,
              args.arena_dir / arena_data.ARENA_VALIDATION_FILENAME, args.arena_dir / arena_data.ARENA_META_FILENAME,
              args.arena_dir / "import-training.csv", args.arena_dir / "import-validation.csv"]
    outputs = [path.resolve() for path in (args.output_csv, args.output_json) if path]
    if len(set(outputs)) != len(outputs) or any(path and path.resolve() in outputs for path in inputs):
        parser.error("use distinct output paths separate from the benchmark inputs")
    try:
        device = pick_device(args.device)
        torch.set_num_threads(min(os.cpu_count() or 1, 4))
        options = dict(folds=args.folds, seed=args.seed, device=device, epochs=args.epochs, mps_workers=args.mps_workers)
        results = []
        for target, grid in grids.items():
            configs = [name for name in grid if args.configs is None or name in args.configs]
            if not configs:
                continue
            if target == "xy":
                encoder = cache_encoder(args.backbone, device)
                ratings, embeddings = load_embeddings(train.read_ratings(args.csv), encoder, args)
                rows = benchmark_xy(ratings, embeddings, backbone=args.backbone, configs=configs, **options)
            else:
                checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
                backbone, size = checkpoint_settings(checkpoint)
                if backbone not in FUSION_PRESETS or size != FUSION_PRESETS[backbone].image_size:
                    raise ValueError("Arena requires a fusion X/Y checkpoint.")
                encoder = cache_encoder(backbone, device, checkpoint)
                pool, matches, group_prior_std = read_arena(args.arena_dir, args.dataset)
                items, embeddings = load_embeddings(pool, encoder, args)
                if len(items) != len(pool):
                    items, matches, _ = arena_reference(items, matches, group_prior_std=group_prior_std)
                inputs, visual = regressor_inputs(items, embeddings, encoder, checkpoint, args.rating_checkpoint)
                rows = benchmark_regressor(items, matches, inputs, visual_ratings=visual, configs=configs,
                                           group_prior_std=group_prior_std, **options)
            print("\n" + format_markdown(rows) + "\n", flush=True)
            results.extend(rows)
        if args.output_csv:
            write_csv(args.output_csv, results)
        if args.output_json:
            write_json(args.output_json, results)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
