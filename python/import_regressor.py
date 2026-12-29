import csv
import math
import random
import tempfile
from collections import Counter
from datetime import UTC, datetime
from functools import cache
from itertools import chain, groupby
from operator import itemgetter
from pathlib import Path
from statistics import median

import torch
from torch import nn
from torch.nn import functional as F

import arena_data
import arena_variants
import monembeddb
from import_evaluation import (
    _signed_score_metrics,
    auto_metrics,
    continuous_ndcg_at_k,
    ranking_metrics,
    top_quantile_overlap,
)
from import_model import (
    KIND,
    RATINGS,
    ImportImage,
    RatingImportHead,
    default_arena_dataset,
    image_rating_model,
    import_inputs,
    tagged_validation_images,
    uncertainty_band,
    validate_report_values,
    validation_artifact,
    visual_ratings,
)
from model import (
    FUSION_BLOCKS, FUSION_PRESETS, FUSION_V03_BACKBONE, SCORE_MAX, SCORE_MIN,
    atomic_save, checked_head_state, denormalize, mlp_axis, normalize,
)
from train import (
    REPORT_TRAINING_LOSS,
    TRAINING_PHASH_MAX_BITS,
    grouped_folds,
    project_groups,
    release_backbones,
    report_training_loss,
    split_groups,
)

IMPORT_REGRESSOR_ARCH = "xy-style-import-regressor-v1"
TWO_HEAD_REGRESSOR_ARCH = "two-head-import-regressor-v1"
DEFAULT_REGRESSOR_WIDTHS = (256, 256)
DEFAULT_META_WIDTHS = (32, 32)
DEFAULT_META_DROPOUT = 0.10
DEFAULT_RESIDUAL_L2 = 0.02
DEFAULT_REGRESSOR_ENSEMBLE = 1
DEFAULT_REGRESSOR_DROPOUT = 0.30
DEFAULT_REGRESSOR_INPUT_DROPOUT = 0.25
DEFAULT_REGRESSOR_LR = 3e-4
DEFAULT_REGRESSOR_WEIGHT_DECAY = 1e-2
DEFAULT_REGRESSOR_BINARY_AUX_WEIGHT = 0.15
DEFAULT_REGRESSOR_LABEL_SMOOTHING = 0.05
DEFAULT_REGRESSOR_LOGIT_L2 = 0.005
DEFAULT_REGRESSOR_DIRECT_FALLBACK_EPOCHS = 35
DEFAULT_REGRESSOR_SWA_FRACTION = 0.2
DEFAULT_REGRESSOR_SWA_MIN_EPOCHS = 5
DEFAULT_REGRESSOR_BATCH_SIZE = 512
DEFAULT_REGRESSOR_EPOCHS = 100
DEFAULT_REGRESSOR_FOLDS = 5
MIN_REGRESSOR_EPOCHS = 10
REGRESSOR_PATIENCE = 12
DEFAULT_PAIRWISE_WEIGHT = 1.0
DEFAULT_PLAYED_WEIGHT = 4.0
DEFAULT_UNPLAYED_WEIGHT = 1.0
DEFAULT_MATCH_WEIGHT_ALPHA = 2.0
ELO_LOGIT_SCALE = 400.0 / math.log(10.0)


class ImportRegressorMember(nn.Module):
    def __init__(self, feature_dim, widths, dropout=DEFAULT_REGRESSOR_DROPOUT):
        super().__init__()
        self.rating = nn.Embedding(len(RATINGS), 4)
        self.head = mlp_axis(feature_dim + 2 + len(RATINGS) + 4, widths, dropout)

    def features(self, inputs, ratings):
        codes = F.one_hot(ratings, len(RATINGS)).to(inputs.dtype)
        return torch.cat((inputs, codes, self.rating(ratings)), dim=1)

    def forward(self, inputs, ratings):
        return self.head(self.features(inputs, ratings))


class ImportRegressorEnsemble(RatingImportHead):
    def __init__(self, feature_dim, widths=DEFAULT_REGRESSOR_WIDTHS, member_count=DEFAULT_REGRESSOR_ENSEMBLE,
                 dropout=DEFAULT_REGRESSOR_DROPOUT):
        super().__init__()
        self.members = nn.ModuleList(ImportRegressorMember(feature_dim, widths, dropout) for _ in range(member_count))

    def member_scores(self, inputs, ratings=None):
        ratings = self.rating_codes(inputs, ratings)
        return torch.stack([member(inputs, ratings) for member in self.members])

    def member_std(self, inputs, ratings=None):
        return denormalize(self.member_scores(inputs, ratings)).std(dim=0, unbiased=False)

    def normalized_scores(self, inputs, ratings=None):
        return self.member_scores(inputs, ratings).mean(dim=0)

    def forward(self, inputs, ratings=None):
        return denormalize(self.normalized_scores(inputs, ratings))


def _bare_mlp_layers(in_dim, widths, dropout, *, output_dim=None):
    layers = [nn.LayerNorm(in_dim, elementwise_affine=False)]
    prev = in_dim
    for width in widths:
        layers.extend((nn.Linear(prev, width), nn.GELU(), nn.Dropout(dropout)))
        prev = width
    if output_dim is not None:
        layers.append(nn.Linear(prev, output_dim))
        prev = output_dim
    return nn.Sequential(*layers), prev


class TwoHeadRegressorMember(nn.Module):
    """Shared trunk with isolated BT rank head and Meta+residual import head."""

    def __init__(self, feature_dim, widths=DEFAULT_REGRESSOR_WIDTHS, dropout=DEFAULT_REGRESSOR_DROPOUT,
                 meta_widths=DEFAULT_META_WIDTHS, meta_dropout=DEFAULT_META_DROPOUT, xy_dim: int = 2):
        super().__init__()
        if type(xy_dim) is not int or xy_dim not in (0, 2):
            raise ValueError("xy_dim должен быть равен 0 или 2.")
        self.xy_dim = xy_dim
        self.has_xy = xy_dim == 2
        self.rating = nn.Embedding(len(RATINGS), 4)
        in_dim = feature_dim + xy_dim + len(RATINGS) + self.rating.embedding_dim
        self.trunk, trunk_out = _bare_mlp_layers(in_dim, widths, dropout)
        self.rank_head = nn.Linear(trunk_out, 1)
        meta_in = xy_dim + 1 + len(RATINGS)
        self.meta_head, _ = _bare_mlp_layers(meta_in, meta_widths, meta_dropout, output_dim=1)
        self.import_residual = nn.Linear(trunk_out, 1)

    def encode(self, inputs, ratings):
        codes = F.one_hot(ratings, len(RATINGS)).to(inputs.dtype)
        features = torch.cat((inputs, codes, self.rating(ratings)), dim=1)
        return self.trunk(features), codes

    def forward_logits(self, inputs, ratings, *, detach_rank: bool = True):
        h, codes = self.encode(inputs, ratings)
        rank_logit = self.rank_head(h)
        # Isolate Rank from import BCE during training. Attribution needs the full derivative.
        meta_rank = rank_logit.detach() if detach_rank else rank_logit
        meta_in = torch.cat((inputs[:, -2:], meta_rank, codes) if self.has_xy else (meta_rank, codes), dim=1)
        import_logit = self.meta_head(meta_in) + self.import_residual(h)
        return import_logit, rank_logit

    def forward(self, inputs, ratings, *, detach_rank: bool = True):
        import_logit, _ = self.forward_logits(inputs, ratings, detach_rank=detach_rank)
        return import_logit.sigmoid()


class TwoHeadRegressorEnsemble(RatingImportHead):
    """Ensemble predicting both signed import score ([-10, 10]) and Arena rank score ([-10, 10])."""

    has_rank = True

    def __init__(self, feature_dim, widths=DEFAULT_REGRESSOR_WIDTHS, member_count=DEFAULT_REGRESSOR_ENSEMBLE,
                 dropout=DEFAULT_REGRESSOR_DROPOUT, meta_widths=DEFAULT_META_WIDTHS,
                 meta_dropout=DEFAULT_META_DROPOUT, xy_dim: int = 2):
        super().__init__()
        self.xy_dim = xy_dim
        self.meta_widths = tuple(meta_widths)
        self.members = nn.ModuleList(
            TwoHeadRegressorMember(feature_dim, widths, dropout, meta_widths, meta_dropout, xy_dim=xy_dim)
            for _ in range(member_count)
        )

    def member_both_scores(self, inputs, ratings=None, *, detach_rank: bool = True):
        ratings = self.rating_codes(inputs, ratings)
        imp_list, rank_list = [], []
        for member in self.members:
            imp_logit, rank_logit = member.forward_logits(inputs, ratings, detach_rank=detach_rank)
            imp_list.append(imp_logit.sigmoid())
            rank_list.append(rank_logit.sigmoid())
        return torch.stack(imp_list), torch.stack(rank_list)

    def member_scores(self, inputs, ratings=None, *, detach_rank: bool = True):
        imp_scores, _ = self.member_both_scores(inputs, ratings, detach_rank=detach_rank)
        return imp_scores

    def member_std(self, inputs, ratings=None):
        return denormalize(self.member_scores(inputs, ratings)).std(dim=0, unbiased=False)

    def rank_member_std(self, inputs, ratings=None):
        _, rank_scores = self.member_both_scores(inputs, ratings)
        return denormalize(rank_scores).std(dim=0, unbiased=False)

    def normalized_scores(self, inputs, ratings=None, *, detach_rank: bool = True):
        return self.member_scores(inputs, ratings, detach_rank=detach_rank).mean(dim=0)

    def forward(self, inputs, ratings=None, *, detach_rank: bool = True):
        return denormalize(self.normalized_scores(inputs, ratings, detach_rank=detach_rank))

    def rank_scores(self, inputs, ratings=None):
        _, rank_members = self.member_both_scores(inputs, ratings)
        return denormalize(rank_members.mean(dim=0))


@torch.inference_mode()
def _two_head_predictions(model: TwoHeadRegressorEnsemble, features, codes, device, tag_codes=None):
    imp_batches, rank_batches = [], []
    for start in range(0, len(features), 256):
        rows = slice(start, start + 256)
        batch = features[rows].to(device)
        imp_p, rank_p = model.member_both_scores(batch, codes[rows].to(device))
        imp_cols = [denormalize(imp_p.mean(dim=0)), denormalize(imp_p).std(dim=0, unbiased=False)]
        rank_cols = [denormalize(rank_p.mean(dim=0)), denormalize(rank_p).std(dim=0, unbiased=False)]
        if tag_codes is not None:
            t_imp, t_rank = model.member_both_scores(batch, tag_codes[rows].to(device))
            imp_cols.append(denormalize(t_imp.mean(dim=0)))
            rank_cols.append(denormalize(t_rank.mean(dim=0)))
        imp_batches.append(torch.cat(imp_cols, dim=1))
        rank_batches.append(torch.cat(rank_cols, dim=1))
    imp_pred = torch.cat(imp_batches).cpu()
    rank_pred = torch.cat(rank_batches).cpu()
    if not torch.isfinite(imp_pred).all() or not torch.isfinite(rank_pred).all():
        raise ValueError("Не удалось получить конечные прогнозы двухголового регрессора.")
    imp_s, imp_std, *imp_tag = imp_pred.unbind(dim=1)
    rank_s, rank_std, *rank_tag = rank_pred.unbind(dim=1)
    return (
        (imp_s, imp_tag[0] if imp_tag else imp_s, imp_std),
        (rank_s, rank_tag[0] if rank_tag else rank_s, rank_std),
    )


@torch.inference_mode()
def _regressor_predictions(model, features, codes, device, tag_codes=None):
    batches = []
    for start in range(0, len(features), 256):
        rows = slice(start, start + 256)
        batch = features[rows].to(device)
        p = model.member_scores(batch, codes[rows].to(device))
        columns = [denormalize(p.mean(dim=0)), denormalize(p).std(dim=0, unbiased=False)]
        if tag_codes is not None:
            columns.append(model(batch, tag_codes[rows].to(device)))
        batches.append(torch.cat(columns, dim=1))
    predictions = torch.cat(batches).cpu()
    if not torch.isfinite(predictions).all():
        raise ValueError("Не удалось получить конечные прогнозы регрессора импорта.")
    scores, std, *tag = predictions.unbind(dim=1)
    return scores, tag[0] if tag else scores, std


def average_ranks(values):
    ordered, indices = values.detach().flatten().cpu().sort()
    counts = torch.unique_consecutive(ordered, return_counts=True)[1]
    ranks = counts.cumsum(0) - (counts.double() - 1) / 2
    return ranks.new_empty(len(indices)).scatter_(0, indices, ranks.repeat_interleave(counts))


def spearman_rank_correlation(preds: torch.Tensor, targets: torch.Tensor) -> float | None:
    x, y = average_ranks(preds), average_ranks(targets)
    x, y = x - x.mean(), y - y.mean()
    scale = math.sqrt(float(x.dot(x)) * float(y.dot(y)))
    return float(x.dot(y)) / scale if scale else None


def kendall_tau_b(preds: torch.Tensor, targets: torch.Tensor) -> float | None:
    x, y = preds.flatten().tolist(), targets.flatten().tolist()
    counts = Counter(y)
    ranks = {value: i for i, value in enumerate(sorted(counts), 1)}
    pairs = len(x) * (len(x) - 1) // 2
    untied_x = pairs
    untied_y = pairs - sum(n * (n - 1) // 2 for n in counts.values())
    tree = [0] * (len(ranks) + 1)
    frequencies = [0] * len(tree)
    difference = seen = 0
    # Query the Fenwick tree before inserting a whole prediction tie group.
    for _, group in groupby(sorted(zip(x, y, strict=True)), key=itemgetter(0)):
        batch = [ranks[value] for _, value in group]
        untied_x -= len(batch) * (len(batch) - 1) // 2
        for rank in batch:
            smaller = 0
            i = rank - 1
            while i:
                smaller += tree[i]
                i -= i & -i
            larger = seen - smaller - frequencies[rank]
            difference += smaller - larger
        for rank in batch:
            frequencies[rank] += 1
            i = rank
            while i < len(tree):
                tree[i] += 1
                i += i & -i
        seen += len(batch)
    return difference / math.sqrt(untied_x * untied_y) if untied_x and untied_y else None


RELIABLE_MATCHES_MIN = 3
CONFIDENT_ELO_GAP = 100.0
SEVERE_INVERSION_RANK_GAP = 0.20


def _score_percentiles(scores_by_md5: dict[str, float]) -> dict[str, float]:
    """Map scores to tie-aware rank percentiles in [0, 1] for scale-invariant inversion checks."""
    n = len(scores_by_md5)
    if n < 2:
        return {md5: 0.5 for md5 in scores_by_md5}
    ordered = sorted(scores_by_md5.items(), key=lambda item: item[1])
    result: dict[str, float] = {}
    start = 0
    while start < n:
        end = start + 1
        val = ordered[start][1]
        while end < n and ordered[end][1] == val:
            end += 1
        avg_pct = (start + end - 1) / (2.0 * (n - 1))
        for i in range(start, end):
            result[ordered[i][0]] = avg_pct
        start = end
    return result


def matched_pairs(matches, lookup, *, include_draws=False):
    for match in matches:
        if match.undone or match.left_md5 not in lookup or match.right_md5 not in lookup:
            continue
        if match.outcome in ("left", "right"):
            yield lookup[match.left_md5], lookup[match.right_md5], match.outcome == "left"
        elif include_draws and match.outcome == "draw":
            yield lookup[match.left_md5], lookup[match.right_md5], .5


def pairwise_match_accuracy(
    scores_by_md5: dict[str, float],
    matches: list,
    *,
    allowed_md5s: set[str] | None = None,
    require_one_in: set[str] | None = None,
    same_group: dict[str, int] | None = None,
    elo_by_md5: dict[str, float] | None = None,
    min_elo_gap: float = 0.0,
    severe_rank_gap: float = SEVERE_INVERSION_RANK_GAP,
) -> dict:
    if not all(math.isfinite(score) for score in scores_by_md5.values()):
        raise ValueError("Для сравнения пар нужны конечные прогнозы импорта.")
    pct = _score_percentiles(scores_by_md5)
    count = correct = ties = severe = 0
    for match in matches:
        if match.undone or match.outcome not in ("left", "right"):
            continue
        left_md5, right_md5 = match.left_md5, match.right_md5
        if left_md5 not in scores_by_md5 or right_md5 not in scores_by_md5:
            continue
        if allowed_md5s is not None and (left_md5 not in allowed_md5s or right_md5 not in allowed_md5s):
            continue
        if require_one_in is not None and (left_md5 in require_one_in) == (right_md5 in require_one_in):
            continue
        if same_group is not None:
            left_group = same_group.get(left_md5)
            if left_group is None or left_group != same_group.get(right_md5):
                continue
        if min_elo_gap > 0 and elo_by_md5 is not None:
            left_elo = elo_by_md5.get(left_md5)
            right_elo = elo_by_md5.get(right_md5)
            if left_elo is None or right_elo is None or abs(left_elo - right_elo) < min_elo_gap:
                continue
        left, right = scores_by_md5[left_md5], scores_by_md5[right_md5]
        left_won = match.outcome == "left"
        count += 1
        if left == right:
            ties += 1
        elif (left > right) == left_won:
            correct += 1
        elif abs(pct[left_md5] - pct[right_md5]) >= severe_rank_gap:
            severe += 1
    return {
        "matches": count,
        "accuracy": correct / count if count else None,
        "correct": correct,
        "ties": ties,
        "severe_inversions": severe,
        "severe_inversion_rate": severe / count if count else None,
    }


def labelled_scores(scores, labels):
    labels = labels.flatten().cpu()
    known = labels >= 0
    return scores.flatten().cpu()[known].double(), labels[known].double()


def choose_regression_threshold(scores_10: torch.Tensor, binary_labels: torch.Tensor) -> tuple[float, list[float] | None]:
    from import_training import choose_import_threshold

    scores, targets = labelled_scores(scores_10, binary_labels)
    if not 0 < targets.sum() < len(targets):
        return 0.0, None
    threshold = choose_import_threshold(scores, targets, default_cutoff=0.0, fallback_bounds=(10.0, -10.0))
    return threshold, uncertainty_band(scores, targets, threshold)


def _classification_metrics(scores, labels, threshold, band):
    scores, labels = labelled_scores(scores, labels)
    if not len(labels):
        return {}
    # Use the same signed-score and tie-aware budget metrics as evaluate-import.
    stats = _signed_score_metrics(scores, labels, threshold if threshold is not None else 0.)
    ranks = ranking_metrics(scores, labels, budgets=(20, 50, 100))
    result = {
        "precision_at_k": {k: values["precision"] for k, values in ranks.items()},
        "recall_at_k": {k: values["recall"] for k, values in ranks.items()},
        "ndcg_at_k": {k: values["ndcg"] for k, values in ranks.items()},
    }
    if threshold is not None:
        tp, fp, tn, fn = (stats[key] for key in ("tp", "fp", "tn", "fn"))
        result.update(stats, f1=2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.,
                      specificity=tn / (tn + fp) if tn + fp else None, positive_rate=(tp + fp) / len(labels))
    else:
        result.update(roc_auc=stats["roc_auc"], average_precision=stats["average_precision"])
    # Preserve the absence of ROC-AUC for single-class samples.
    if stats["roc_auc"] is None:
        del result["roc_auc"]
    if band is not None:
        result.update(auto_metrics(scores, labels, band))
    return result


def _pearson_correlation(a: torch.Tensor, b: torch.Tensor) -> float | None:
    if len(a) < 2:
        return None
    da = a - a.mean()
    db = b - b.mean()
    denom = da.norm() * db.norm()
    return float(da.dot(db) / denom) if denom > 0 else None


def rank_import_correlation(rank_scores: torch.Tensor, import_scores: torch.Tensor, *,
                            binary_labels=None, matches_counts=None) -> dict:
    r = rank_scores.detach().flatten().cpu().double()
    imp = import_scores.detach().flatten().cpu().double()
    result = {
        "spearman": spearman_rank_correlation(r, imp) if len(r) >= 2 else None,
        "pearson": _pearson_correlation(r, imp),
    }
    if binary_labels is not None:
        bl = binary_labels.flatten().cpu()
        pos = bl == 1
        result["pos_spearman"] = spearman_rank_correlation(r[pos], imp[pos]) if int(pos.sum()) >= 2 else None
        result["pos_pearson"] = _pearson_correlation(r[pos], imp[pos]) if int(pos.sum()) >= 2 else None
    if matches_counts is not None:
        played = matches_counts.flatten().cpu() > 0
        result["played_spearman"] = spearman_rank_correlation(r[played], imp[played]) if int(played.sum()) >= 2 else None
        result["played_pearson"] = _pearson_correlation(r[played], imp[played]) if int(played.sum()) >= 2 else None
    return result


def regression_metrics(preds_10: torch.Tensor, targets_10: torch.Tensor, *, matches_counts=None,
                       binary_labels=None, threshold=None, member_stds=None, band=None, ratings=None, xy=None,
                       rank_preds_10: torch.Tensor | None = None) -> dict:
    scores, targets = (tensor.detach().flatten().cpu().double() for tensor in (preds_10, targets_10))
    rank_scores = scores if rank_preds_10 is None else rank_preds_10.detach().flatten().cpu().double()
    errors = rank_scores - targets
    absolute = errors.abs()
    total = float((targets - targets.mean()).square().sum()) if len(targets) else 0.
    # Even constant float64 targets can differ slightly from their rounded mean.
    variance_floor = 1e-12 * max(1., float(targets.square().sum()))
    median_ae, p90_ae = absolute.quantile(absolute.new_tensor([.5, .9])).tolist() if len(rank_scores) else (None, None)
    metrics = {
        "images": len(scores),
        "mae": float(absolute.mean()) if len(rank_scores) else None,
        "rmse": float(errors.square().mean().sqrt()) if len(rank_scores) else None,
        "median_ae": median_ae, "p90_ae": p90_ae,
        "r2": 1 - float(errors.square().sum()) / total if total > variance_floor else None,
        "bias": float(errors.mean()) if len(rank_scores) else None,
        "score_std": float(scores.std(unbiased=False)) if len(scores) else None,
        "target_std": float(targets.std(unbiased=False)) if len(scores) else None,
        "spearman": spearman_rank_correlation(rank_scores, targets),
        "kendall": kendall_tau_b(rank_scores, targets),
    }
    if rank_preds_10 is not None:
        metrics["rank_std"] = float(rank_scores.std(unbiased=False)) if len(rank_scores) else None
        metrics["rank_import_correlation"] = rank_import_correlation(
            rank_scores, scores, binary_labels=binary_labels, matches_counts=matches_counts,
        )
    if member_stds is not None:
        stds = member_stds.detach().flatten().cpu().double()
        metrics.update(mean_member_std=float(stds.mean()) if len(stds) else None,
                       error_uncertainty_corr=spearman_rank_correlation(absolute, stds))
    if matches_counts is not None:
        mcounts = matches_counts.flatten().cpu()
        compared = mcounts > 0
        count = int(compared.sum())
        reliable = mcounts >= RELIABLE_MATCHES_MIN
        reliable_count = int(reliable.sum())
        top_mask = reliable if reliable_count >= 10 else compared
        metrics.update(
            compared_images=count,
            compared_mae=float(absolute[compared].mean()) if count else None,
            compared_bias=float(errors[compared].mean()) if count else None,
            compared_spearman=spearman_rank_correlation(rank_scores[compared], targets[compared]) if count else None,
            compared_kendall=kendall_tau_b(rank_scores[compared], targets[compared]) if count else None,
            reliable_images=reliable_count,
            reliable_spearman=spearman_rank_correlation(rank_scores[reliable], targets[reliable]) if reliable_count else None,
            reliable_kendall=kendall_tau_b(rank_scores[reliable], targets[reliable]) if reliable_count else None,
            reliable_ndcg_at_k=continuous_ndcg_at_k(rank_scores[reliable], targets[reliable], budgets=(20, 50, 100))
            if reliable_count >= 2 else {},
            top10_overlap=top_quantile_overlap(rank_scores[top_mask], targets[top_mask], fraction=0.10)
            if int(top_mask.sum()) >= 10 else None,
        )
    if binary_labels is not None:
        binary_labels = binary_labels.flatten().cpu()
        metrics.update(_classification_metrics(scores, binary_labels, threshold, band))
        if matches_counts is not None:
            mcounts = matches_counts.flatten().cpu()
            pos_compared = (mcounts > 0) & (binary_labels == 1)
            pos_reliable = (mcounts >= RELIABLE_MATCHES_MIN) & (binary_labels == 1)
            pos_comp_count = int(pos_compared.sum())
            pos_rel_count = int(pos_reliable.sum())
            metrics.update(
                pos_compared_images=pos_comp_count,
                pos_compared_spearman=spearman_rank_correlation(rank_scores[pos_compared], targets[pos_compared])
                if pos_comp_count >= 2 else None,
                pos_compared_kendall=kendall_tau_b(rank_scores[pos_compared], targets[pos_compared])
                if pos_comp_count >= 2 else None,
                pos_reliable_images=pos_rel_count,
                pos_reliable_spearman=spearman_rank_correlation(rank_scores[pos_reliable], targets[pos_reliable])
                if pos_rel_count >= 2 else None,
            )

    def slice_metrics(mask):
        count = int(mask.sum())
        stats = {}
        if count and binary_labels is not None:
            values, labels = labelled_scores(scores[mask], binary_labels[mask])
            if len(labels):
                stats = _signed_score_metrics(values, labels, threshold if threshold is not None else 0.)
        return {
            "images": count, "mae": float(absolute[mask].mean()) if count else None,
            "roc_auc": stats.get("roc_auc"),
            **{key: stats.get(key) if threshold is not None else None
               for key in ("balanced_accuracy", "precision", "recall")},
        }

    if ratings is not None:
        if not isinstance(ratings, torch.Tensor):
            ratings = torch.tensor([RATINGS.index(r) if isinstance(r, str) else r for r in ratings])
        codes = ratings.flatten().cpu()
        metrics["by_rating"] = {name: slice_metrics(codes == i) for i, name in enumerate(RATINGS[:-1])
                                if (codes == i).any()}
    if xy is not None:
        coordinates = torch.as_tensor(xy).cpu()
        metrics["positive_xy"] = slice_metrics((coordinates[:, 0] > 0) & (coordinates[:, 1] > 0))
    return metrics


def arena_sample_weights(match_counts: torch.Tensor, alpha: float = DEFAULT_MATCH_WEIGHT_ALPHA, *,
                         played_weight: float = DEFAULT_PLAYED_WEIGHT,
                         unplayed_weight: float = DEFAULT_UNPLAYED_WEIGHT) -> torch.Tensor:
    played = played_weight + alpha * torch.log1p(match_counts.clamp_min(0).double())
    weights = torch.where(match_counts > 0, played, unplayed_weight)
    if not torch.isfinite(weights).all():
        raise ValueError("Веса обучающих примеров должны быть конечными.")
    return weights


def suppress_unplayed_group_clones(weights: torch.Tensor, match_counts: torch.Tensor, groups) -> torch.Tensor:
    """Keep unplayed priors only in pHash groups with no local matches."""
    result = weights.clone()
    counts = match_counts.flatten().cpu().tolist()
    for group in groups:
        if len(group) > 1 and any(counts[i] > 0 for i in group):
            for i in group:
                if counts[i] == 0:
                    result[i] = 0.0
    return result


def phash_group_ids(groups, size):
    group_of = [0] * size
    for group_id, group in enumerate(groups):
        for i in group:
            group_of[i] = group_id
    return group_of


def subset_phash_groups(group_of, indices):
    """Remap precomputed components to positions in a training partition."""
    local = {}
    for local_i, i in enumerate(indices):
        local.setdefault(group_of[i], []).append(local_i)
    return list(local.values())


def pairwise_bt_loss(pred_01: torch.Tensor, pair_left: torch.Tensor, pair_right: torch.Tensor,
                     pair_targets: torch.Tensor, *, elo_half_span: float) -> torch.Tensor:
    scores = pred_01.flatten()
    if len(pair_left) == 0:
        return scores.sum() * 0.0
    pair_left = pair_left.to(scores.device)
    pair_right = pair_right.to(scores.device)
    pair_targets = pair_targets.flatten().to(device=scores.device, dtype=scores.dtype)
    delta_elo = (scores[pair_left] - scores[pair_right]) * (2.0 * elo_half_span)
    return F.binary_cross_entropy_with_logits(delta_elo / ELO_LOGIT_SCALE, pair_targets)


def training_pairs(rows, matches):
    indices = {row.md5: i for i, row in enumerate(rows)}
    pairs = list(matched_pairs(matches, indices, include_draws=True))
    if not pairs:
        return None
    left, right, targets = zip(*pairs, strict=True)
    return torch.tensor(left), torch.tensor(right), torch.tensor(targets, dtype=torch.float32)


def subset_pairs(pair_indices, indices, size):
    if pair_indices is None:
        return None
    # Both endpoints must survive the split. Remap only after selecting the training rows.
    local = torch.full((size,), -1, dtype=torch.long)
    local[indices] = torch.arange(len(indices))
    left, right, targets = pair_indices
    left, right = local[left], local[right]
    keep = (left >= 0) & (right >= 0)
    return (left[keep], right[keep], targets[keep]) if keep.any() else None


def cross_subset_pairs(pair_indices, train_indices, valid_indices, size):
    """Return matches with one unseen validation endpoint and one training anchor.

    These matches are excluded from train_pairs (which require both endpoints in train),
    yet give ~8x more held-out ranking signal for early stopping on sparse Arena graphs.
    Returns (valid_local_idx, anchor_compact_idx, valid_won_target, anchor_train_indices).
    """
    if pair_indices is None:
        return None
    train_local = torch.full((size,), -1, dtype=torch.long)
    train_local[train_indices] = torch.arange(len(train_indices))
    valid_local = torch.full((size,), -1, dtype=torch.long)
    valid_local[valid_indices] = torch.arange(len(valid_indices))
    left, right, targets = pair_indices
    l_v, r_v = valid_local[left], valid_local[right]
    l_t, r_t = train_local[left], train_local[right]
    left_is_val = (l_v >= 0) & (r_t >= 0)
    right_is_val = (r_v >= 0) & (l_t >= 0)
    if not (left_is_val.any() or right_is_val.any()):
        return None
    val_idx = torch.cat((l_v[left_is_val], r_v[right_is_val]))
    anchor_in_train = torch.cat((r_t[left_is_val], l_t[right_is_val]))
    val_won = torch.cat((targets[left_is_val], 1.0 - targets[right_is_val]))
    unique_anchors, compact_anchor = torch.unique(anchor_in_train, return_inverse=True)
    return val_idx, compact_anchor, val_won, unique_anchors


def _pair_degree_weights(left: torch.Tensor, right: torch.Tensor, n: int) -> torch.Tensor:
    """Mild inverse-degree damping (mean=1.0) so high-degree hubs do not drown out 1-match items."""
    if len(left) == 0:
        return torch.empty(0, dtype=torch.float32, device=left.device)
    deg = torch.zeros(n, dtype=torch.float64, device="cpu")
    ones = torch.ones(len(left), dtype=torch.float64)
    deg.scatter_add_(0, left.detach().cpu().long(), ones)
    deg.scatter_add_(0, right.detach().cpu().long(), ones)
    l_deg = deg[left.detach().cpu().long()].clamp_min(1.0)
    r_deg = deg[right.detach().cpu().long()].clamp_min(1.0)
    weights = (l_deg * r_deg).pow(-0.25)
    mean = weights.mean()
    if mean > 0:
        weights = weights / mean
    return weights.to(device=left.device, dtype=torch.float32)


def _smooth_pair_targets(outcomes: torch.Tensor, label_smoothing: float) -> torch.Tensor:
    """Apply label smoothing to pairwise BT targets (preserves 0.5 draws exactly)."""
    if label_smoothing <= 0:
        return outcomes
    return outcomes * (1.0 - label_smoothing) + 0.5 * label_smoothing


def _active_batch_indices(n: int, labels, pair_indices, *, direct: bool) -> torch.Tensor | None:
    """Keep only rows with binary labels or Arena matches in direct-mode batches.

    Unlabelled, unplayed rows carry zero BCE signal and never appear in BT pairs;
    skipping them avoids wasting epoch compute and diluting logit_l2 when the full
    default gallery lives in arena-items.csv.
    """
    if not direct or n <= 0:
        return None
    mask = torch.zeros(n, dtype=torch.bool)
    if labels is not None:
        mask |= (labels.detach().cpu() >= 0)
    if pair_indices is not None and len(pair_indices[0]) > 0:
        mask[pair_indices[0].detach().cpu()] = True
        mask[pair_indices[1].detach().cpu()] = True
    if not mask.any() or mask.all():
        return None
    return torch.nonzero(mask, as_tuple=False).flatten()


def _seen_unknown_rating(ratings, active_indices):
    if active_indices is not None:
        ratings = ratings[active_indices.to(ratings.device)]
    return bool((ratings == len(RATINGS) - 1).any())


def _training_batches(n, batch_size, pair_total, generator, device, active_indices=None):
    if active_indices is not None:
        total = len(active_indices)
        perm = active_indices[torch.randperm(total, generator=generator)]
    else:
        total = n
        perm = torch.randperm(total, generator=generator)
    batches = perm.to(device, non_blocking=True).split(batch_size)
    pair_order = torch.randperm(pair_total, generator=generator).to(device, non_blocking=True) if pair_total else None
    # Cumulative boundaries give the short final batch its share without dropping any pairs.
    seen = start = 0
    for batch in batches:
        seen += len(batch)
        end = seen * pair_total // total
        yield batch, pair_order[start:end] if end > start else None
        start = end


@cache
def _mps_fused_adamw_supported():
    # Some PyTorch versions accept fused=True but reject the first step.
    try:
        probe = torch.zeros(1, device="mps")
        probe.grad = torch.zeros_like(probe)
        torch.optim.AdamW([probe], fused=True).step()
    except (TypeError, ValueError, RuntimeError):
        return False
    return True


def _regressor_optimizer(parameters, lr, device, weight_decay=DEFAULT_REGRESSOR_WEIGHT_DECAY):
    if torch.device(device).type == "mps" and _mps_fused_adamw_supported():
        return torch.optim.AdamW(parameters, lr=lr, weight_decay=weight_decay, fused=True)
    return torch.optim.AdamW(parameters, lr=lr, weight_decay=weight_decay)


def _swa_window(target_epochs: int) -> int:
    if target_epochs < DEFAULT_REGRESSOR_SWA_MIN_EPOCHS:
        return 0
    return max(1, round(target_epochs * DEFAULT_REGRESSOR_SWA_FRACTION))


def _validate_binary_weight(weight):
    if not math.isfinite(weight) or weight < 0:
        raise ValueError("Вес бинарной функции потерь должен быть конечным и неотрицательным.")


def _validate_label_smoothing(value):
    if not math.isfinite(value) or not 0 <= value < 0.5:
        raise ValueError("Параметр label smoothing должен быть в диапазоне [0, 0.5).")


def _validate_logit_l2(value):
    if not math.isfinite(value) or value < 0:
        raise ValueError("Вес L2-регуляризации логита должен быть конечным и неотрицательным.")


def _binary_targets(binary_labels, weight, n, device):
    _validate_binary_weight(weight)
    if not weight or binary_labels is None:
        return None
    labels = binary_labels.flatten()
    if len(labels) != n:
        raise ValueError("Число бинарных меток должно совпадать с числом изображений.")
    known = (labels == 0) | (labels == 1)
    if not known.any():
        return None
    return labels.to(device=device, dtype=torch.float32).masked_fill(~known.to(device), -1)


def _binary_aux_loss(logits, labels, label_smoothing: float = 0.0, pos_weight: float = 1.0):
    # Mask before BCE so missing labels cannot produce NaNs, even in an entirely unlabelled batch.
    known = labels >= 0
    targets = labels.clamp_min(0).expand_as(logits)
    if label_smoothing > 0:
        targets = targets * (1.0 - label_smoothing) + 0.5 * label_smoothing
    losses = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    if pos_weight != 1.0:
        sample_w = torch.where(labels > 0.5, torch.full_like(losses, pos_weight), torch.ones_like(losses)) * known
        denom = sample_w.sum(dim=-1)
        return (losses * sample_w).sum(dim=-1) / denom.masked_fill(denom == 0, 1.0)
    return (losses * known).sum(dim=-1) / known.sum().clamp_min(1)


def _auto_pos_weight(labels) -> float:
    if labels is None:
        return 1.0
    pos = float((labels == 1).sum().item())
    neg = float((labels == 0).sum().item())
    if pos <= 0 or neg <= 0:
        return 1.0
    return min(4.0, max(0.25, neg / pos))


def _drop_visual_features(xb, feature_dim: int, p: float):
    if p <= 0 or feature_dim <= 0:
        return xb
    return torch.cat((F.dropout(xb[:, :feature_dim], p=p, training=True), xb[:, feature_dim:]), dim=1)


def _direct_validation_metric(
    u_val, val_labels, val_pairs, pairwise_weight, scale_param, bias_param,
    *, cross_pairs=None, u_anchors=None,
):
    """Scale-invariant ranking error for direct BCE+BT early stopping (falls back to NLL on degenerate splits)."""
    u_cpu = u_val.detach().cpu().double()
    if not torch.isfinite(u_cpu).all():
        return math.nan
    bin_err = None
    if val_labels is not None:
        labels_cpu = val_labels.detach().cpu()
        known = labels_cpu >= 0
        if known.any():
            scores = u_cpu[known]
            targets = labels_cpu[known].long()
            pos = int((targets == 1).sum())
            neg = int((targets == 0).sum())
            if pos > 0 and neg > 0:
                order = scores.argsort()
                sorted_scores = scores[order]
                sorted_targets = targets[order]
                _, counts = torch.unique_consecutive(sorted_scores, return_counts=True)
                counts_f = counts.double()
                ends = counts_f.cumsum(0)
                avg_ranks = (ends - (counts_f - 1.0) / 2.0).repeat_interleave(counts)
                auc = float((avg_ranks[sorted_targets == 1].sum().item() - pos * (pos + 1) / 2.0) / (pos * neg))
                bin_err = 1.0 - auc
    pair_err = None
    weighted_correct = 0.0
    weighted_total = 0.0
    if val_pairs is not None:
        vl, vr, vo = val_pairs
        diff = (u_val[vl] - u_val[vr]).detach().cpu().double()
        out = vo.detach().cpu().double()
        decisive = out != 0.5
        if decisive.any():
            d = diff[decisive]
            y = out[decisive] > 0.5
            correct = ((d > 0) & y) | ((d < 0) & ~y)
            ties = d == 0
            weighted_correct += float((correct.double() + 0.5 * ties.double()).sum().item())
            weighted_total += float(int(decisive.sum()))
    if cross_pairs is not None and u_anchors is not None:
        cv, ca, co = cross_pairs
        diff = (u_val[cv] - u_anchors[ca]).detach().cpu().double()
        out = co.detach().cpu().double()
        decisive = out != 0.5
        if decisive.any():
            d = diff[decisive]
            y = out[decisive] > 0.5
            correct = ((d > 0) & y) | ((d < 0) & ~y)
            ties = d == 0
            # Cross-split pairs (one unseen vs one anchor) get half weight relative to both-unseen pairs.
            weighted_correct += 0.5 * float((correct.double() + 0.5 * ties.double()).sum().item())
            weighted_total += 0.5 * float(int(decisive.sum()))
    if weighted_total > 0:
        pair_err = 1.0 - weighted_correct / weighted_total
    if bin_err is not None and pair_err is not None:
        # Scale proportionally to pairwise_weight without capping >1.0, damped only when very few pairs exist.
        pw_ratio = pairwise_weight / (1.0 + pairwise_weight) if pairwise_weight > 0 else 0.0
        pair_share = pw_ratio * min(1.0, weighted_total / 400.0)
        return (1.0 - pair_share) * bin_err + pair_share * pair_err
    if bin_err is not None:
        return bin_err
    if pair_err is not None:
        if val_pairs is not None:
            vl, vr, vo = val_pairs
            u_std = u_cpu.std(unbiased=False)
            if u_std > 0:
                u_norm = (u_cpu - u_cpu.mean()) / u_std
                smooth_bt = float(F.binary_cross_entropy_with_logits(
                    u_norm[vl.cpu()] - u_norm[vr.cpu()], vo.detach().cpu().double(),
                ).item())
                return pair_err + 0.05 * smooth_bt
        return pair_err
    val_loss = u_val.new_zeros(())
    if val_labels is not None:
        k_scale = F.softplus(scale_param) + 0.2
        val_loss = val_loss + _binary_aux_loss(
            k_scale * (u_val - bias_param), val_labels, label_smoothing=0.0,
        )
    if val_pairs is not None:
        vl, vr, vo = val_pairs
        val_loss = val_loss + pairwise_weight * F.binary_cross_entropy_with_logits(
            u_val[vl] - u_val[vr], vo,
        )
    return float(val_loss.item())


def fit_regressor_member(
    data, feature_dim, widths, epochs, seed, device, lr, series, validation=None, *,
    dropout=DEFAULT_REGRESSOR_DROPOUT, weights=None, batch_size=DEFAULT_REGRESSOR_BATCH_SIZE,
    pair_indices=None, pairwise_weight=DEFAULT_PAIRWISE_WEIGHT, elo_half_span=400.0,
    binary_labels=None, binary_aux_weight: float = 0.0, weight_decay: float = DEFAULT_REGRESSOR_WEIGHT_DECAY,
    objective: str = "smooth_l1", label_smoothing: float = DEFAULT_REGRESSOR_LABEL_SMOOTHING,
    logit_l2: float = DEFAULT_REGRESSOR_LOGIT_L2, input_dropout: float = DEFAULT_REGRESSOR_INPUT_DROPOUT,
    valid_binary_labels=None, valid_pairs=None, valid_cross_pairs=None,
):
    """Fit on signed Arena scores or directly on binary labels + pairwise Arena matches."""
    if objective not in ("smooth_l1", "direct"):
        raise ValueError(f"Неизвестный режим функции потерь регрессора: {objective}.")
    _validate_label_smoothing(label_smoothing)
    _validate_logit_l2(logit_l2)
    if not math.isfinite(input_dropout) or not 0 <= input_dropout < 1:
        raise ValueError("Input dropout должен быть в диапазоне [0, 1).")
    inputs, ratings, targets = data
    direct = objective == "direct"
    labels = _binary_targets(binary_labels, 1.0 if direct else binary_aux_weight, len(inputs), device)
    use_pairs = pairwise_weight > 0 and pair_indices is not None and len(pair_indices[0]) > 0
    if direct and labels is None and not use_pairs:
        raise ValueError("Для прямого обучения BCE+BT нужны бинарные метки или парные матчи Арены.")
    # Normalize on CPU (MPS has no float64), scaling first to avoid overflow in the mean.
    weights = torch.ones(len(inputs), dtype=torch.float64) if weights is None else weights.flatten().cpu().double()
    if not torch.isfinite(weights).all():
        raise ValueError("Веса обучающих примеров должны быть конечными.")
    has_point_weights = bool(weights.sum() > 0)
    if not direct and not has_point_weights:
        if not use_pairs:
            raise ValueError("Суммарный вес обучающих примеров равен нулю при отсутствии парных матчей.")
    elif has_point_weights:
        weights = weights / weights.max()
        weights = weights / weights.mean()
    weights = weights.to(device=device, dtype=torch.float32)
    torch.manual_seed(seed)
    member = ImportRegressorMember(feature_dim, widths, dropout).to(device)
    parameters = list(member.parameters())
    if direct:
        logits_net = member.head[:-1]
        bias_param = nn.Parameter(torch.zeros(1, device=device))
        scale_param = nn.Parameter(torch.ones(1, device=device))
        parameters.extend((bias_param, scale_param))
    elif labels is not None:
        hidden, output = member.head[:-2], member.head[-2:]
        binary_head = nn.Linear(member.head[-2].in_features, 1).to(device)
        parameters.extend(binary_head.parameters())
    optimizer = _regressor_optimizer(parameters, lr, device, weight_decay=weight_decay)
    criterion = nn.SmoothL1Loss(beta=1.5 / (SCORE_MAX - SCORE_MIN), reduction="none")
    inputs, ratings = inputs.to(device), ratings.to(device)
    targets = normalize(targets.flatten().float()).to(device)
    generator = torch.Generator().manual_seed(seed)
    pair_total = 0
    pair_weights = None
    if use_pairs:
        left, right, outcomes = (tensor.to(device) for tensor in pair_indices)
        pair_total = len(left)
        if direct:
            pair_weights = _pair_degree_weights(left, right, len(inputs))
    pair_scale = min(1.0, pair_total / len(inputs)) if has_point_weights else 1.0
    adaptive = epochs is None and validation is not None
    val_labels_d = None
    val_pairs_d = None
    val_cross_d = None
    anchor_idx_d = None
    if adaptive:
        valid_inputs, valid_ratings, valid_targets = (tensor.to(device) for tensor in validation)
        if direct:
            val_labels_d = _binary_targets(valid_binary_labels, 1.0, len(valid_inputs), device)
            if pairwise_weight > 0 and valid_pairs is not None and len(valid_pairs[0]) > 0:
                val_pairs_d = tuple(tensor.to(device) for tensor in valid_pairs)
            if pairwise_weight > 0 and valid_cross_pairs is not None and len(valid_cross_pairs[0]) > 0:
                cv, ca, co, anchor_train = valid_cross_pairs
                val_cross_d = (cv.to(device), ca.to(device), co.to(device))
                anchor_idx_d = anchor_train.to(device)
            if val_labels_d is None and val_pairs_d is None and val_cross_d is None:
                # Never silently fall back to Tiny MLP / Arena target MAE in direct mode.
                adaptive = False
    fallback_epochs = (
        min(DEFAULT_REGRESSOR_EPOCHS, DEFAULT_REGRESSOR_DIRECT_FALLBACK_EPOCHS)
        if direct else DEFAULT_REGRESSOR_EPOCHS
    )
    planned_epochs = (
        (DEFAULT_REGRESSOR_EPOCHS if adaptive else fallback_epochs)
        if epochs is None else epochs
    )
    # Keep adaptive epoch selection on constant LR so early stopping is not distorted by a T_max=100 cosine curve.
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=planned_epochs, eta_min=lr * 0.05)
        if not adaptive and planned_epochs > 1 else None
    )
    swa_window = 0 if adaptive else _swa_window(planned_epochs)
    swa_sum, swa_count, swa_bias_sum = None, 0, 0.0
    best_metric, best_epoch, best_state, best_bias = math.inf, 0, None, None
    pos_weight = _auto_pos_weight(labels) if direct else 1.0
    loss_label = ("BCE + BT" if use_pairs else "BCE") if direct else "Smooth L1"
    active_indices = _active_batch_indices(len(inputs), labels, pair_indices if use_pairs else None, direct=direct)
    batch_total = len(active_indices) if active_indices is not None else len(inputs)
    for epoch in range(1, planned_epochs + 1):
        member.train()
        loss_sum = torch.zeros((), device=device) if REPORT_TRAINING_LOSS and series is not None else None
        for batch, selected in _training_batches(
            len(inputs), batch_size, pair_total, generator, device, active_indices=active_indices,
        ):
            if direct and labels is None and selected is None and logit_l2 == 0:
                continue
            if not direct and not has_point_weights and selected is None and labels is None:
                continue
            optimizer.zero_grad(set_to_none=True)
            indices = batch if selected is None else torch.cat((batch, left[selected], right[selected]))
            b_len = len(batch)
            if direct:
                xb = _drop_visual_features(inputs[indices], feature_dim, input_dropout)
                raw_u = logits_net(member.features(xb, ratings[indices])).squeeze(1)
                loss = raw_u.new_zeros(())
                if labels is not None:
                    k_scale = F.softplus(scale_param) + 0.2
                    loss = loss + _binary_aux_loss(
                        k_scale * (raw_u[:b_len] - bias_param), labels[batch],
                        label_smoothing=label_smoothing, pos_weight=pos_weight,
                    )
                if selected is not None:
                    count = len(selected)
                    bt_targets = _smooth_pair_targets(outcomes[selected], label_smoothing)
                    bt_per_pair = F.binary_cross_entropy_with_logits(
                        raw_u[b_len:b_len + count] - raw_u[b_len + count:], bt_targets, reduction="none",
                    )
                    if pair_weights is not None:
                        pw_batch = pair_weights[selected]
                        bt_loss = (bt_per_pair * pw_batch).sum() / pw_batch.sum().clamp_min(1e-8)
                    else:
                        bt_loss = bt_per_pair.mean()
                    loss = loss + pairwise_weight * bt_loss
                if logit_l2 > 0:
                    loss = loss + logit_l2 * raw_u[:b_len].square().mean()
            else:
                if labels is None:
                    predictions = member(inputs[indices], ratings[indices]).squeeze(1)
                else:
                    h = hidden(member.features(inputs[indices], ratings[indices]))
                    predictions = output(h).squeeze(1)
                loss = (criterion(predictions[:b_len], targets[batch]) * weights[batch]).mean()
                if labels is not None:
                    logits = binary_head(h[:b_len]).squeeze(1)
                    loss = loss + binary_aux_weight * _binary_aux_loss(logits, labels[batch])
                if selected is not None:
                    count = len(selected)
                    pair_left = torch.arange(count, device=device)
                    pair_right = pair_left + count
                    loss = loss + (pairwise_weight * pair_scale) * pairwise_bt_loss(
                        predictions[b_len:], pair_left, pair_right, outcomes[selected], elo_half_span=elo_half_span,
                    )
            loss.backward()
            optimizer.step()
            if loss_sum is not None:
                loss_sum.add_(loss.detach(), alpha=b_len)
        if scheduler is not None:
            scheduler.step()
        if loss_sum is not None:
            report_training_loss(series, loss_label, epoch, loss_sum.item() / batch_total, planned_epochs)
        if adaptive and epoch >= MIN_REGRESSOR_EPOCHS:
            member.eval()
            with torch.inference_mode():
                if direct and (val_labels_d is not None or val_pairs_d is not None or val_cross_d is not None):
                    u_val = logits_net(member.features(valid_inputs, valid_ratings)).squeeze(1)
                    u_anchors = (
                        logits_net(member.features(inputs[anchor_idx_d], ratings[anchor_idx_d])).squeeze(1)
                        if anchor_idx_d is not None else None
                    )
                    metric = _direct_validation_metric(
                        u_val, val_labels_d, val_pairs_d, pairwise_weight, scale_param, bias_param,
                        cross_pairs=val_cross_d, u_anchors=u_anchors,
                    )
                else:
                    scores = denormalize(member(valid_inputs, valid_ratings)).flatten()
                    metric = F.l1_loss(scores, valid_targets.flatten()).item()
            if not math.isfinite(metric):
                raise ValueError(f"{series}: не удалось получить конечную метрику на валидации.")
            if metric < best_metric:
                best_metric, best_epoch = metric, epoch
                best_state = {key: value.detach().clone() for key, value in member.state_dict().items()}
                best_bias = float(bias_param.detach().item()) if direct else None
            elif epoch - best_epoch >= REGRESSOR_PATIENCE:
                break
        elif swa_window > 0 and epoch > planned_epochs - swa_window:
            current = {key: value.detach().clone() for key, value in member.state_dict().items()}
            if swa_sum is None:
                swa_sum = current
            else:
                for key in swa_sum:
                    swa_sum[key].add_(current[key])
            if direct:
                swa_bias_sum += float(bias_param.detach().item())
            swa_count += 1
    if best_state is not None:
        member.load_state_dict(best_state)
        baked_bias = best_bias
    elif swa_sum is not None and swa_count > 0:
        member.load_state_dict({key: value / swa_count for key, value in swa_sum.items()})
        baked_bias = swa_bias_sum / swa_count if direct else None
    else:
        baked_bias = float(bias_param.detach().item()) if direct else None
    if direct and labels is not None and baked_bias is not None and math.isfinite(baked_bias):
        with torch.no_grad():
            member.head[-2].bias.sub_(baked_bias)
    if not _seen_unknown_rating(ratings, active_indices):
        with torch.no_grad():
            member.rating.weight[-1].zero_()
    return member.eval(), best_epoch if adaptive else planned_epochs


def elo_half_span_from_scale(scale):
    half_span = scale["std"] * scale["sigma_span"]
    if not math.isfinite(half_span) or half_span <= 0:
        raise ValueError("Для обучения нужен положительный конечный диапазон Elo.")
    return half_span


_DEFAULT_FIT_REGRESSOR_MEMBER = fit_regressor_member


def _fit_regressor_ensemble_batched(
    data, feature_dim, widths, epochs, seed, device, lr, series, validation=None, *,
    member_count=DEFAULT_REGRESSOR_ENSEMBLE, dropout=DEFAULT_REGRESSOR_DROPOUT,
    weights=None, batch_size=DEFAULT_REGRESSOR_BATCH_SIZE, pair_indices=None,
    pairwise_weight=DEFAULT_PAIRWISE_WEIGHT, elo_half_span=400.0,
    binary_labels=None, binary_aux_weight: float = 0.0, weight_decay: float = DEFAULT_REGRESSOR_WEIGHT_DECAY,
    objective: str = "smooth_l1", label_smoothing: float = DEFAULT_REGRESSOR_LABEL_SMOOTHING,
    logit_l2: float = DEFAULT_REGRESSOR_LOGIT_L2, input_dropout: float = DEFAULT_REGRESSOR_INPUT_DROPOUT,
    valid_binary_labels=None, valid_pairs=None, valid_cross_pairs=None,
):
    """Train all ensemble members simultaneously with batched matrix multiplications."""
    if objective not in ("smooth_l1", "direct"):
        raise ValueError(f"Неизвестный режим функции потерь регрессора: {objective}.")
    _validate_label_smoothing(label_smoothing)
    _validate_logit_l2(logit_l2)
    if not math.isfinite(input_dropout) or not 0 <= input_dropout < 1:
        raise ValueError("Input dropout должен быть в диапазоне [0, 1).")
    inputs, ratings, targets = data
    direct = objective == "direct"
    labels = _binary_targets(binary_labels, 1.0 if direct else binary_aux_weight, len(inputs), device)
    use_pairs = pairwise_weight > 0 and pair_indices is not None and len(pair_indices[0]) > 0
    if direct and labels is None and not use_pairs:
        raise ValueError("Для прямого обучения BCE+BT нужны бинарные метки или парные матчи Арены.")
    weights = torch.ones(len(inputs), dtype=torch.float64) if weights is None else weights.flatten().cpu().double()
    if not torch.isfinite(weights).all():
        raise ValueError("Веса обучающих примеров должны быть конечными.")
    has_point_weights = bool(weights.sum() > 0)
    if not direct and not has_point_weights:
        if not use_pairs:
            raise ValueError("Суммарный вес обучающих примеров равен нулю при отсутствии парных матчей.")
    elif has_point_weights:
        weights = weights / weights.max()
        weights = weights / weights.mean()
    weights = weights.to(device=device, dtype=torch.float32)

    members, binary_heads = [], []
    for index in range(member_count):
        torch.manual_seed(seed + index)
        members.append(ImportRegressorMember(feature_dim, widths, dropout).to(device))
        if not direct and labels is not None:
            binary_heads.append(nn.Linear(members[-1].head[-2].in_features, 1))
    linears = [[layer for layer in member.head if isinstance(layer, nn.Linear)] for member in members]
    num_layers = len(linears[0])
    rating_w = nn.Parameter(torch.stack([member.rating.weight.detach().clone() for member in members]))
    layer_ws = [
        nn.Parameter(torch.stack([linears[m][i].weight.detach().transpose(0, 1).clone() for m in range(member_count)]))
        for i in range(num_layers)
    ]
    layer_bs = [
        nn.Parameter(torch.stack([linears[m][i].bias.detach().unsqueeze(0).clone() for m in range(member_count)]))
        for i in range(num_layers)
    ]
    parameters = [rating_w, *layer_ws, *layer_bs]
    if direct:
        bias_p = nn.Parameter(torch.zeros((member_count, 1), device=device))
        scale_p = nn.Parameter(torch.ones((member_count, 1), device=device))
        parameters.extend((bias_p, scale_p))
    elif labels is not None:
        # Training-only parameters stay outside snapshots and exported member state.
        binary_w = nn.Parameter(torch.stack([head.weight.T for head in binary_heads]).to(device))
        binary_b = nn.Parameter(torch.stack([head.bias for head in binary_heads]).to(device))
        parameters.extend((binary_w, binary_b))
    optimizer = _regressor_optimizer(parameters, lr, device, weight_decay=weight_decay)
    criterion = nn.SmoothL1Loss(beta=1.5 / (SCORE_MAX - SCORE_MIN), reduction="none")

    def pack_features(features, codes):
        one_hot = F.one_hot(codes.to(features.device), len(RATINGS)).float()
        return torch.cat((features, one_hot), dim=1).to(device), codes.to(device)

    inputs, ratings = pack_features(inputs, ratings)
    targets = normalize(targets.flatten().float()).to(device)
    generator = torch.Generator().manual_seed(seed)
    pair_total = 0
    pair_weights = None
    if use_pairs:
        left, right, outcomes = (tensor.to(device) for tensor in pair_indices)
        pair_total = len(left)
        if direct:
            pair_weights = _pair_degree_weights(left, right, len(inputs))
    pair_scale = min(1.0, pair_total / len(inputs)) if has_point_weights else 1.0
    adaptive = epochs is None and validation is not None
    val_labels_d = None
    val_pairs_d = None
    val_cross_d = None
    anchor_idx_d = None
    if adaptive:
        valid_inputs, valid_ratings = pack_features(*validation[:2])
        valid_targets = validation[2].flatten().float().to(device)
        if direct:
            val_labels_d = _binary_targets(valid_binary_labels, 1.0, len(valid_inputs), device)
            if pairwise_weight > 0 and valid_pairs is not None and len(valid_pairs[0]) > 0:
                val_pairs_d = tuple(tensor.to(device) for tensor in valid_pairs)
            if pairwise_weight > 0 and valid_cross_pairs is not None and len(valid_cross_pairs[0]) > 0:
                cv, ca, co, anchor_train = valid_cross_pairs
                val_cross_d = (cv.to(device), ca.to(device), co.to(device))
                anchor_idx_d = anchor_train.to(device)
            if val_labels_d is None and val_pairs_d is None and val_cross_d is None:
                adaptive = False
    if isinstance(epochs, (list, tuple)):
        target_epochs = [int(value) for value in epochs]
        planned_epochs = max(target_epochs)
    else:
        fallback_epochs = (
            min(DEFAULT_REGRESSOR_EPOCHS, DEFAULT_REGRESSOR_DIRECT_FALLBACK_EPOCHS)
            if direct else DEFAULT_REGRESSOR_EPOCHS
        )
        planned = (
            (DEFAULT_REGRESSOR_EPOCHS if adaptive else fallback_epochs)
            if epochs is None else int(epochs)
        )
        target_epochs = [planned] * member_count
        planned_epochs = planned

    def forward_batch(xb, rb, *, training):
        base = xb.unsqueeze(0).expand(member_count, -1, -1)
        h = torch.cat((base, rating_w[:, rb, :]), dim=2)
        h = F.layer_norm(h, (h.shape[-1],))
        for i in range(num_layers - 1):
            h = F.gelu(torch.bmm(h, layer_ws[i]) + layer_bs[i])
            if dropout > 0:
                h = F.dropout(h, p=dropout, training=training)
        raw_u = (torch.bmm(h, layer_ws[-1]) + layer_bs[-1]).squeeze(-1)
        return torch.sigmoid(raw_u), raw_u, h

    def snapshot_member(m):
        return (
            rating_w.detach()[m].clone(),
            [w.detach()[m].clone() for w in layer_ws],
            [b.detach()[m].clone() for b in layer_bs],
        )

    best_metric = [math.inf] * member_count
    best_epoch = [0] * member_count
    best_states = [None] * member_count
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=planned_epochs, eta_min=lr * 0.05)
        if not adaptive and planned_epochs > 1 else None
    )
    swa_windows = [0 if adaptive else _swa_window(target) for target in target_epochs]
    swa_sums = [None] * member_count
    swa_counts = [0] * member_count
    swa_bias_sums = [0.0] * member_count
    best_biases = [None] * member_count
    pos_weight = _auto_pos_weight(labels) if direct else 1.0
    loss_label = ("BCE + BT" if use_pairs else "BCE") if direct else "Smooth L1"
    active_indices = _active_batch_indices(len(inputs), labels, pair_indices if use_pairs else None, direct=direct)
    batch_total = len(active_indices) if active_indices is not None else len(inputs)
    for epoch in range(1, planned_epochs + 1):
        loss_sum = torch.zeros((), device=device) if REPORT_TRAINING_LOSS and series is not None else None
        for batch, selected in _training_batches(
            len(inputs), batch_size, pair_total, generator, device, active_indices=active_indices,
        ):
            if direct and labels is None and selected is None and logit_l2 == 0:
                continue
            if not direct and not has_point_weights and selected is None and labels is None:
                continue
            optimizer.zero_grad(set_to_none=True)
            indices = batch if selected is None else torch.cat((batch, left[selected], right[selected]))
            xb = _drop_visual_features(inputs[indices], feature_dim, input_dropout) if direct else inputs[indices]
            predictions, raw_u, h = forward_batch(xb, ratings[indices], training=True)
            b_len = len(batch)
            if direct:
                member_losses = raw_u.new_zeros((member_count,))
                if labels is not None:
                    k_s = F.softplus(scale_p) + 0.2
                    member_losses = member_losses + _binary_aux_loss(
                        k_s * (raw_u[:, :b_len] - bias_p), labels[batch],
                        label_smoothing=label_smoothing, pos_weight=pos_weight,
                    )
                if selected is not None:
                    count = len(selected)
                    u_pairs = raw_u[:, b_len:]
                    bt_targets = _smooth_pair_targets(outcomes[selected], label_smoothing).unsqueeze(0).expand(
                        member_count, -1
                    ).to(u_pairs.dtype)
                    bt_per_pair = F.binary_cross_entropy_with_logits(
                        u_pairs[:, :count] - u_pairs[:, count:], bt_targets, reduction="none",
                    )
                    if pair_weights is not None:
                        pw_batch = pair_weights[selected].to(u_pairs.dtype).unsqueeze(0)
                        bt_losses = (bt_per_pair * pw_batch).sum(dim=1) / pw_batch.sum(dim=1).clamp_min(1e-8)
                    else:
                        bt_losses = bt_per_pair.mean(dim=1)
                    member_losses = member_losses + pairwise_weight * bt_losses
                if logit_l2 > 0:
                    member_losses = member_losses + logit_l2 * raw_u[:, :b_len].square().mean(dim=1)
            else:
                member_losses = (criterion(predictions[:, :b_len], targets[batch].unsqueeze(0).expand(member_count, -1))
                                 * weights[batch].unsqueeze(0)).mean(dim=1)
                if labels is not None:
                    logits = torch.bmm(h[:, :b_len], binary_w).squeeze(-1) + binary_b
                    member_losses = member_losses + binary_aux_weight * _binary_aux_loss(logits, labels[batch])
                if selected is not None:
                    count = len(selected)
                    pred_pairs = predictions[:, b_len:]
                    delta_elo = (pred_pairs[:, :count] - pred_pairs[:, count:]) * (2.0 * elo_half_span)
                    bt_targets = outcomes[selected].unsqueeze(0).expand(member_count, -1).to(delta_elo.dtype)
                    bt_losses = F.binary_cross_entropy_with_logits(
                        delta_elo / ELO_LOGIT_SCALE, bt_targets, reduction="none",
                    ).mean(dim=1)
                    member_losses = member_losses + (pairwise_weight * pair_scale) * bt_losses
            loss = member_losses.sum()
            loss.backward()
            optimizer.step()
            if loss_sum is not None:
                loss_sum.add_(member_losses.detach().mean(), alpha=b_len)
        if scheduler is not None:
            scheduler.step()
        if loss_sum is not None:
            report_training_loss(series, loss_label, epoch, loss_sum.item() / batch_total, planned_epochs)
        if adaptive:
            if epoch >= MIN_REGRESSOR_EPOCHS:
                with torch.inference_mode():
                    predictions, raw_u, _ = forward_batch(valid_inputs, valid_ratings, training=False)
                    if direct and (val_labels_d is not None or val_pairs_d is not None or val_cross_d is not None):
                        raw_u_anchors = (
                            forward_batch(inputs[anchor_idx_d], ratings[anchor_idx_d], training=False)[1]
                            if anchor_idx_d is not None else None
                        )
                        metrics = [
                            _direct_validation_metric(
                                raw_u[m], val_labels_d, val_pairs_d, pairwise_weight,
                                scale_p[m].squeeze(0), bias_p[m].squeeze(0),
                                cross_pairs=val_cross_d,
                                u_anchors=raw_u_anchors[m] if raw_u_anchors is not None else None,
                            )
                            for m in range(member_count)
                        ]
                    else:
                        scores = denormalize(predictions)
                        metrics = (scores - valid_targets.unsqueeze(0)).abs().mean(dim=1).tolist()
                for m, metric in enumerate(metrics):
                    if not math.isfinite(metric):
                        raise ValueError(f"{series}: не удалось получить конечную метрику на валидации.")
                    if metric < best_metric[m]:
                        best_metric[m], best_epoch[m] = metric, epoch
                        best_states[m] = snapshot_member(m)
                        best_biases[m] = float(bias_p.detach()[m, 0].item()) if direct else None
                if all(epoch - best_epoch[m] >= REGRESSOR_PATIENCE for m in range(member_count)):
                    break
        else:
            for m in range(member_count):
                if swa_windows[m] > 0 and target_epochs[m] - swa_windows[m] < epoch <= target_epochs[m]:
                    rw, ws, bs = snapshot_member(m)
                    if swa_sums[m] is None:
                        swa_sums[m] = (rw, ws, bs)
                    else:
                        acc_rw, acc_ws, acc_bs = swa_sums[m]
                        acc_rw.add_(rw)
                        for a_w, w in zip(acc_ws, ws, strict=True):
                            a_w.add_(w)
                        for a_b, b in zip(acc_bs, bs, strict=True):
                            a_b.add_(b)
                    if direct:
                        swa_bias_sums[m] += float(bias_p.detach()[m, 0].item())
                    swa_counts[m] += 1
                    if epoch == target_epochs[m]:
                        acc_rw, acc_ws, acc_bs = swa_sums[m]
                        c = swa_counts[m]
                        best_states[m] = (acc_rw / c, [w / c for w in acc_ws], [b / c for b in acc_bs])
                        best_biases[m] = swa_bias_sums[m] / c if direct else None
                elif epoch == target_epochs[m]:
                    best_states[m] = snapshot_member(m)
                    best_biases[m] = float(bias_p.detach()[m, 0].item()) if direct else None

    unknown_missing = not _seen_unknown_rating(ratings, active_indices)
    with torch.no_grad():
        for m, member in enumerate(members):
            state = best_states[m] if best_states[m] is not None else snapshot_member(m)
            rw, ws, bs = state
            member.rating.weight.copy_(rw)
            for i, linear in enumerate(linears[m]):
                linear.weight.copy_(ws[i].transpose(0, 1))
                linear.bias.copy_(bs[i].squeeze(0))
            if direct and labels is not None and best_biases[m] is not None and math.isfinite(best_biases[m]):
                member.head[-2].bias.sub_(best_biases[m])
            if unknown_missing:
                member.rating.weight[-1].zero_()
            member.eval()
    return members, best_epoch if adaptive else target_epochs


def _calibration_split(groups, labels, seed):
    """Hold out whole components while keeping both classes on each side."""
    if labels is None:
        return None
    labels = labels.flatten().tolist()
    candidates = [(group, {labels[i] for i in group} & {0, 1}) for group in groups]
    remaining = Counter(label for _, classes in candidates for label in classes)
    if min(remaining[0], remaining[1]) < 2:
        return None
    random.Random(seed).shuffle(candidates)
    train, valid, covered = [], [], set()
    target = .2 * sum(label in (0, 1) for label in labels)
    for group, classes in candidates:
        if (classes and (target > 0 or classes - covered)
                and all(remaining[label] > 1 for label in classes)):
            valid.extend(group)
            target -= sum(labels[i] in (0, 1) for i in group)
            covered.update(classes)
            remaining.subtract(classes)
        else:
            train.extend(group)
    return train, valid


def fit_regressor_ensemble(
    inputs, ratings, targets, feature_dim, widths=DEFAULT_REGRESSOR_WIDTHS, epochs=None,
    seed=42, device="cpu", lr=DEFAULT_REGRESSOR_LR, *, stage="Итоговая модель",
    member_count=DEFAULT_REGRESSOR_ENSEMBLE, dropout=DEFAULT_REGRESSOR_DROPOUT,
    weights=None, batch_size=DEFAULT_REGRESSOR_BATCH_SIZE, pair_indices=None, pairwise_weight=DEFAULT_PAIRWISE_WEIGHT,
    elo_half_span=400.0, groups=None, tuning_partition=None, on_holdout=None,
    binary_labels=None, binary_aux_weight: float = 0.0, objective: str = "smooth_l1",
    label_smoothing: float = DEFAULT_REGRESSOR_LABEL_SMOOTHING, logit_l2: float = DEFAULT_REGRESSOR_LOGIT_L2,
    input_dropout: float = DEFAULT_REGRESSOR_INPUT_DROPOUT,
):
    """Choose epochs on an inner pHash split, then refit each member on the complete outer training set."""
    model = ImportRegressorEnsemble(feature_dim, widths, member_count, dropout)
    data = (inputs, ratings, targets)

    def fit_members(rows, counts, series, **options):
        options.update(feature_dim=feature_dim, widths=widths, device=device, lr=lr, dropout=dropout,
                       batch_size=batch_size, pairwise_weight=pairwise_weight, binary_aux_weight=binary_aux_weight,
                       objective=objective, label_smoothing=label_smoothing, logit_l2=logit_l2,
                       input_dropout=input_dropout)
        if fit_regressor_member is _DEFAULT_FIT_REGRESSOR_MEMBER and member_count > 1:
            members, epochs_used = _fit_regressor_ensemble_batched(
                rows, epochs=counts, series=series, seed=seed, member_count=member_count, **options,
            )
            model.members = nn.ModuleList(members)
        else:
            epochs_used = []
            for index in range(member_count):
                count = counts[index] if isinstance(counts, (list, tuple)) else counts
                model.members[index], used = fit_regressor_member(
                    rows, epochs=count, series=f"{series} · MLP {index + 1}/{member_count}", seed=seed + index, **options,
                )
                epochs_used.append(used)
        return epochs_used

    split = None
    if groups is not None and len(groups) > 1:
        if epochs is None:
            split = split_groups(groups, .2, seed)
        elif on_holdout is not None:
            split = _calibration_split(groups, binary_labels, seed)
    if split is not None:
        train, valid = split
        validation = tuple(tensor[valid] for tensor in data)
        if tuning_partition is None:
            train_targets = targets[train]
            train_weights = weights[train] if weights is not None else None
            train_half_span = elo_half_span
        else:
            # The validation labels use the outer ratings. Refit only the inner training labels.
            train_targets, train_weights, train_scale = tuning_partition(train)
            train_half_span = elo_half_span_from_scale(train_scale)
        train_data = inputs[train], ratings[train], train_targets
        train_pairs = subset_pairs(pair_indices, train, len(inputs))
        valid_pairs = subset_pairs(pair_indices, valid, len(inputs))
        valid_cross_pairs = (
            cross_subset_pairs(pair_indices, train, valid, len(inputs))
            if objective == "direct" and epochs is None else None
        )
        train_labels = binary_labels[train] if binary_labels is not None else None
        valid_labels = binary_labels[valid] if binary_labels is not None else None
        has_train_direct = (
            (train_labels is not None and bool(((train_labels == 0) | (train_labels == 1)).any())) or
            (pairwise_weight > 0 and train_pairs is not None and len(train_pairs[0]) > 0)
        )
        has_valid_direct = (
            (valid_labels is not None and bool(((valid_labels == 0) | (valid_labels == 1)).any())) or
            (pairwise_weight > 0 and (
                (valid_pairs is not None and len(valid_pairs[0]) > 0) or
                (valid_cross_pairs is not None and len(valid_cross_pairs[0]) > 0)
            ))
        )
        if objective == "direct" and not has_train_direct:
            epochs = [min(DEFAULT_REGRESSOR_EPOCHS, DEFAULT_REGRESSOR_DIRECT_FALLBACK_EPOCHS)] * member_count
        else:
            purpose = "подбор эпох" if epochs is None else "калибровка порога"
            tuned_epochs = fit_members(
                train_data, epochs, f"{stage} · {purpose}", validation=validation, weights=train_weights,
                pair_indices=train_pairs, elo_half_span=train_half_span, binary_labels=train_labels,
                valid_binary_labels=valid_labels, valid_pairs=valid_pairs,
                valid_cross_pairs=valid_cross_pairs,
            )
            train_has_binary = train_labels is not None and bool(((train_labels == 0) | (train_labels == 1)).any())
            full_has_binary = binary_labels is not None and bool(((binary_labels == 0) | (binary_labels == 1)).any())
            if on_holdout is not None and not (objective == "direct" and full_has_binary and not train_has_binary):
                # Score the untouched groups before replacing the tuning members with the full refit.
                on_holdout(model.eval(), valid)
            # Final refit in direct mode uses CosineAnnealingLR (mean LR ~0.525x) + SWA; scale epochs modestly for step budget.
            if epochs is None:
                epochs = (
                    [min(DEFAULT_REGRESSOR_EPOCHS, max(1, round(count * 1.25))) for count in tuned_epochs]
                    if objective == "direct" and lr > 0 and has_valid_direct else tuned_epochs
                )
    member_epochs = fit_members(
        data, epochs, stage, weights=weights, pair_indices=pair_indices, elo_half_span=elo_half_span,
        binary_labels=binary_labels,
    )
    return model.eval(), member_epochs


def _two_head_validation_metric(
    imp_val: torch.Tensor, rank_val: torch.Tensor, val_labels, val_pairs, pairwise_weight: float,
    *, cross_pairs=None, rank_anchors=None,
) -> float:
    bin_err = None
    if val_labels is not None:
        known = val_labels >= 0
        if known.any():
            scores = imp_val[known].detach().cpu().double()
            targets = val_labels[known].detach().cpu()
            pos = int((targets == 1).sum())
            neg = int((targets == 0).sum())
            if pos > 0 and neg > 0:
                order = scores.argsort()
                sorted_scores = scores[order]
                sorted_targets = targets[order]
                _, counts = torch.unique_consecutive(sorted_scores, return_counts=True)
                counts_f = counts.double()
                ends = counts_f.cumsum(0)
                avg_ranks = (ends - (counts_f - 1.0) / 2.0).repeat_interleave(counts)
                auc = float((avg_ranks[sorted_targets == 1].sum().item() - pos * (pos + 1) / 2.0) / (pos * neg))
                bin_err = 1.0 - auc
    pair_err = None
    weighted_correct = 0.0
    weighted_total = 0.0
    if val_pairs is not None:
        vl, vr, vo = val_pairs
        diff = (rank_val[vl] - rank_val[vr]).detach().cpu().double()
        out = vo.detach().cpu().double()
        decisive = out != 0.5
        if decisive.any():
            d = diff[decisive]
            y = out[decisive] > 0.5
            correct = ((d > 0) & y) | ((d < 0) & ~y)
            ties = d == 0
            weighted_correct += float((correct.double() + 0.5 * ties.double()).sum().item())
            weighted_total += float(int(decisive.sum()))
    if cross_pairs is not None and rank_anchors is not None:
        cv, ca, co = cross_pairs
        diff = (rank_val[cv] - rank_anchors[ca]).detach().cpu().double()
        out = co.detach().cpu().double()
        decisive = out != 0.5
        if decisive.any():
            d = diff[decisive]
            y = out[decisive] > 0.5
            correct = ((d > 0) & y) | ((d < 0) & ~y)
            ties = d == 0
            weighted_correct += 0.5 * float((correct.double() + 0.5 * ties.double()).sum().item())
            weighted_total += 0.5 * float(int(decisive.sum()))
    if weighted_total > 0:
        pair_err = 1.0 - weighted_correct / weighted_total
    if bin_err is not None and pair_err is not None:
        pw_ratio = pairwise_weight / (1.0 + pairwise_weight) if pairwise_weight > 0 else 0.0
        pair_share = pw_ratio * min(1.0, weighted_total / 400.0)
        return (1.0 - pair_share) * bin_err + pair_share * pair_err
    if bin_err is not None:
        return bin_err
    if pair_err is not None:
        return pair_err
    val_loss = imp_val.new_zeros(())
    if val_labels is not None:
        val_loss = val_loss + _binary_aux_loss(imp_val, val_labels, label_smoothing=0.0)
    if val_pairs is not None:
        vl, vr, vo = val_pairs
        val_loss = val_loss + pairwise_weight * F.binary_cross_entropy_with_logits(
            rank_val[vl] - rank_val[vr], vo,
        )
    if cross_pairs is not None and rank_anchors is not None:
        # Draws have no ordering accuracy, but their BT loss favors equal logits.
        cv, ca, co = cross_pairs
        val_loss = val_loss + pairwise_weight * F.binary_cross_entropy_with_logits(
            rank_val[cv] - rank_anchors[ca], co,
        )
    return float(val_loss.item())


def fit_two_head_member(
    data, feature_dim, widths, epochs, seed, device, lr, series, validation=None, *,
    dropout=DEFAULT_REGRESSOR_DROPOUT, meta_widths=DEFAULT_META_WIDTHS, meta_dropout=DEFAULT_META_DROPOUT,
    batch_size=DEFAULT_REGRESSOR_BATCH_SIZE, pair_indices=None, pairwise_weight=DEFAULT_PAIRWISE_WEIGHT,
    binary_labels=None, weight_decay=DEFAULT_REGRESSOR_WEIGHT_DECAY,
    label_smoothing=DEFAULT_REGRESSOR_LABEL_SMOOTHING, logit_l2=DEFAULT_REGRESSOR_LOGIT_L2,
    residual_l2=DEFAULT_RESIDUAL_L2, input_dropout=DEFAULT_REGRESSOR_INPUT_DROPOUT,
    valid_binary_labels=None, valid_pairs=None, valid_cross_pairs=None, xy_dim: int = 2,
):
    _validate_label_smoothing(label_smoothing)
    _validate_logit_l2(logit_l2)
    inputs, ratings, _ = data
    labels = _binary_targets(binary_labels, 1.0, len(inputs), device)
    use_pairs = pairwise_weight > 0 and pair_indices is not None and len(pair_indices[0]) > 0
    if labels is None and not use_pairs:
        raise ValueError("Для двухголового обучения BCE+BT нужны бинарные метки и парные матчи Арены.")
    torch.manual_seed(seed)
    member = TwoHeadRegressorMember(feature_dim, widths, dropout, meta_widths, meta_dropout, xy_dim=xy_dim).to(device)
    optimizer = _regressor_optimizer(list(member.parameters()), lr, device, weight_decay=weight_decay)
    inputs, ratings = inputs.to(device), ratings.to(device)
    generator = torch.Generator().manual_seed(seed)
    pair_total = 0
    pair_weights = None
    if use_pairs:
        left, right, outcomes = (tensor.to(device) for tensor in pair_indices)
        pair_total = len(left)
        pair_weights = _pair_degree_weights(left, right, len(inputs))
    adaptive = epochs is None and validation is not None
    val_labels_d = val_pairs_d = val_cross_d = anchor_idx_d = None
    if adaptive:
        valid_inputs, valid_ratings = validation[0].to(device), validation[1].to(device)
        val_labels_d = _binary_targets(valid_binary_labels, 1.0, len(valid_inputs), device)
        if pairwise_weight > 0 and valid_pairs is not None and len(valid_pairs[0]) > 0:
            val_pairs_d = tuple(tensor.to(device) for tensor in valid_pairs)
        if pairwise_weight > 0 and valid_cross_pairs is not None and len(valid_cross_pairs[0]) > 0:
            cv, ca, co, anchor_train = valid_cross_pairs
            val_cross_d = (cv.to(device), ca.to(device), co.to(device))
            anchor_idx_d = anchor_train.to(device)
        if val_labels_d is None and val_pairs_d is None and val_cross_d is None:
            adaptive = False
    planned_epochs = (
        (DEFAULT_REGRESSOR_EPOCHS if adaptive else min(DEFAULT_REGRESSOR_EPOCHS, DEFAULT_REGRESSOR_DIRECT_FALLBACK_EPOCHS))
        if epochs is None else epochs
    )
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=planned_epochs, eta_min=lr * 0.05)
        if not adaptive and planned_epochs > 1 else None
    )
    swa_window = 0 if adaptive else _swa_window(planned_epochs)
    swa_sum, swa_count = None, 0
    best_metric, best_epoch, best_state = math.inf, 0, None
    pos_weight = _auto_pos_weight(labels)
    active_indices = _active_batch_indices(len(inputs), labels, pair_indices if use_pairs else None, direct=True)
    batch_total = len(active_indices) if active_indices is not None else len(inputs)
    for epoch in range(1, planned_epochs + 1):
        member.train()
        loss_sum = torch.zeros((), device=device) if REPORT_TRAINING_LOSS and series is not None else None
        for batch, selected in _training_batches(
            len(inputs), batch_size, pair_total, generator, device, active_indices=active_indices,
        ):
            if labels is None and selected is None and logit_l2 == 0:
                continue
            optimizer.zero_grad(set_to_none=True)
            indices = batch if selected is None else torch.cat((batch, left[selected], right[selected]))
            b_len = len(batch)
            xb = _drop_visual_features(inputs[indices], feature_dim, input_dropout)
            imp_logit, rank_logit = member.forward_logits(xb, ratings[indices])
            imp_logit = imp_logit.squeeze(1)
            rank_logit = rank_logit.squeeze(1)
            loss = imp_logit.new_zeros(())
            if labels is not None:
                loss = loss + _binary_aux_loss(
                    imp_logit[:b_len], labels[batch], label_smoothing=label_smoothing, pos_weight=pos_weight,
                )
            if selected is not None:
                count = len(selected)
                bt_targets = _smooth_pair_targets(outcomes[selected], label_smoothing)
                bt_per_pair = F.binary_cross_entropy_with_logits(
                    rank_logit[b_len:b_len + count] - rank_logit[b_len + count:], bt_targets, reduction="none",
                )
                pw_batch = pair_weights[selected]
                bt_loss = (bt_per_pair * pw_batch).sum() / pw_batch.sum().clamp_min(1e-8)
                loss = loss + pairwise_weight * bt_loss
            if logit_l2 > 0:
                loss = loss + logit_l2 * rank_logit[:b_len].square().mean()
            if residual_l2 > 0:
                loss = loss + residual_l2 * member.import_residual.weight.square().sum()
            loss.backward()
            optimizer.step()
            if loss_sum is not None:
                loss_sum.add_(loss.detach(), alpha=b_len)
        if scheduler is not None:
            scheduler.step()
        if loss_sum is not None:
            report_training_loss(series, "Two-Head BCE + BT", epoch, loss_sum.item() / batch_total, planned_epochs)
        if adaptive and epoch >= MIN_REGRESSOR_EPOCHS:
            member.eval()
            with torch.inference_mode():
                imp_v, rank_v = member.forward_logits(valid_inputs, valid_ratings)
                imp_v, rank_v = imp_v.squeeze(1), rank_v.squeeze(1)
                rank_anc = (
                    member.forward_logits(inputs[anchor_idx_d], ratings[anchor_idx_d])[1].squeeze(1)
                    if anchor_idx_d is not None else None
                )
                metric = _two_head_validation_metric(
                    imp_v, rank_v, val_labels_d, val_pairs_d, pairwise_weight,
                    cross_pairs=val_cross_d, rank_anchors=rank_anc,
                )
            if not math.isfinite(metric):
                raise ValueError(f"{series}: не удалось получить конечную метрику на валидации.")
            if metric < best_metric:
                best_metric, best_epoch = metric, epoch
                best_state = {key: value.detach().clone() for key, value in member.state_dict().items()}
            elif epoch - best_epoch >= REGRESSOR_PATIENCE:
                break
        elif swa_window > 0 and epoch > planned_epochs - swa_window:
            current = {key: value.detach().clone() for key, value in member.state_dict().items()}
            if swa_sum is None:
                swa_sum = current
            else:
                for key in swa_sum:
                    swa_sum[key].add_(current[key])
            swa_count += 1
    if best_state is not None:
        member.load_state_dict(best_state)
    elif swa_sum is not None and swa_count > 0:
        member.load_state_dict({key: value / swa_count for key, value in swa_sum.items()})
    if not _seen_unknown_rating(ratings, active_indices):
        with torch.no_grad():
            member.rating.weight[-1].zero_()
    return member.eval(), best_epoch if adaptive else planned_epochs


def fit_two_head_ensemble(
    inputs, ratings, targets, feature_dim, widths=DEFAULT_REGRESSOR_WIDTHS, epochs=None,
    seed=42, device="cpu", lr=DEFAULT_REGRESSOR_LR, *, stage="Итоговая модель",
    member_count=DEFAULT_REGRESSOR_ENSEMBLE, dropout=DEFAULT_REGRESSOR_DROPOUT,
    meta_widths=DEFAULT_META_WIDTHS, meta_dropout=DEFAULT_META_DROPOUT,
    batch_size=DEFAULT_REGRESSOR_BATCH_SIZE, pair_indices=None, pairwise_weight=DEFAULT_PAIRWISE_WEIGHT,
    groups=None, on_holdout=None, binary_labels=None,
    label_smoothing=DEFAULT_REGRESSOR_LABEL_SMOOTHING, logit_l2=DEFAULT_REGRESSOR_LOGIT_L2,
    residual_l2=DEFAULT_RESIDUAL_L2, input_dropout=DEFAULT_REGRESSOR_INPUT_DROPOUT, xy_dim: int = 2,
):
    model = TwoHeadRegressorEnsemble(feature_dim, widths, member_count, dropout, meta_widths, meta_dropout, xy_dim=xy_dim)
    data = (inputs, ratings, targets)

    def fit_members(rows, counts, series, **options):
        options.update(feature_dim=feature_dim, widths=widths, device=device, lr=lr, dropout=dropout,
                       meta_widths=meta_widths, meta_dropout=meta_dropout, batch_size=batch_size,
                       pairwise_weight=pairwise_weight, label_smoothing=label_smoothing, logit_l2=logit_l2,
                       residual_l2=residual_l2, input_dropout=input_dropout, xy_dim=xy_dim)
        epochs_used = []
        for index in range(member_count):
            count = counts[index] if isinstance(counts, (list, tuple)) else counts
            model.members[index], used = fit_two_head_member(
                rows, epochs=count, series=f"{series} · MLP {index + 1}/{member_count}", seed=seed + index, **options,
            )
            epochs_used.append(used)
        return epochs_used

    split = None
    if groups is not None and len(groups) > 1:
        if epochs is None:
            split = split_groups(groups, .2, seed)
        elif on_holdout is not None:
            split = _calibration_split(groups, binary_labels, seed)
    if split is not None:
        train, valid = split
        validation = tuple(tensor[valid] for tensor in data)
        train_data = inputs[train], ratings[train], targets[train]
        train_pairs = subset_pairs(pair_indices, train, len(inputs))
        valid_pairs = subset_pairs(pair_indices, valid, len(inputs))
        valid_cross_pairs = cross_subset_pairs(pair_indices, train, valid, len(inputs)) if epochs is None else None
        train_labels = binary_labels[train] if binary_labels is not None else None
        valid_labels = binary_labels[valid] if binary_labels is not None else None
        has_train = (
            (train_labels is not None and bool(((train_labels == 0) | (train_labels == 1)).any())) or
            (pairwise_weight > 0 and train_pairs is not None and len(train_pairs[0]) > 0)
        )
        has_valid = (
            (valid_labels is not None and bool(((valid_labels == 0) | (valid_labels == 1)).any())) or
            (pairwise_weight > 0 and (
                (valid_pairs is not None and len(valid_pairs[0]) > 0) or
                (valid_cross_pairs is not None and len(valid_cross_pairs[0]) > 0)
            ))
        )
        if not has_train:
            epochs = [min(DEFAULT_REGRESSOR_EPOCHS, DEFAULT_REGRESSOR_DIRECT_FALLBACK_EPOCHS)] * member_count
        else:
            purpose = "подбор эпох" if epochs is None else "калибровка порога"
            tuned_epochs = fit_members(
                train_data, epochs, f"{stage} · {purpose}", validation=validation,
                pair_indices=train_pairs, binary_labels=train_labels,
                valid_binary_labels=valid_labels, valid_pairs=valid_pairs,
                valid_cross_pairs=valid_cross_pairs,
            )
            train_has_binary = train_labels is not None and bool(((train_labels == 0) | (train_labels == 1)).any())
            full_has_binary = binary_labels is not None and bool(((binary_labels == 0) | (binary_labels == 1)).any())
            if on_holdout is not None and not (full_has_binary and not train_has_binary):
                on_holdout(model.eval(), valid)
            if epochs is None:
                epochs = (
                    [min(DEFAULT_REGRESSOR_EPOCHS, max(1, round(count * 1.25))) for count in tuned_epochs]
                    if lr > 0 and has_valid else tuned_epochs
                )
    member_epochs = fit_members(
        data, epochs, stage, pair_indices=pair_indices, binary_labels=binary_labels,
    )
    return model.eval(), member_epochs


def write_regression_report(path, rows, scores, coordinates, threshold, *, train_scores=None, fold_numbers=None,
                            band=None, tag_scores=None, target_scores=None, elos=None, match_counts=None,
                            import_std=None, train_import_std=None, rank_scores=None, train_rank_scores=None,
                            rank_std=None, train_rank_std=None, tag_rank_scores=None):
    validate_report_values(scores, coordinates, threshold, train_scores, band, tag_scores, target_scores, elos,
                           import_std, train_import_std, rank_scores, train_rank_scores, rank_std,
                           train_rank_std, tag_rank_scores)
    for field, column in (("score", target_scores), ("elo", elos)):
        if column is None:
            for row in rows:
                value = getattr(row, field, None)
                if value not in (None, "") and not math.isfinite(float(value)):
                    raise ValueError("В данных отчёта есть NaN или Inf.")
    fields = [
        "gallery", "image_id", "md5", "x", "y", "import_score", "recommend_import", "label", "label_source",
        "train_import_score", "oof_fold", "sha256", "phash", "rating", "threshold", "uncertain_low", "uncertain_high",
        "tag_import_score", "ingested_at", "meta_train", "meta_train_import", "meta_validation",
        "score_mode", "target_score", "elo", "matches", "import_std", "train_import_std",
        "rank", "train_rank", "rank_std", "train_rank_std", "tag_rank",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            writer = csv.writer(stream)
            writer.writerow(fields)
            for i in scores.flatten().argsort(descending=True, stable=True).tolist():
                row = rows[i]
                xy = ("", "") if coordinates is None else tuple(f"{v:.4f}" for v in coordinates[i].tolist())
                score = float(scores[i])
                rating = row.rating if isinstance(row.rating, str) else RATINGS[row.rating]
                ingested = getattr(row, "ingested_at", None)
                tags = [getattr(row, key, None) for key in ("has_train_tag", "has_train_import_tag")]
                label = row.label if row.label in (0, 1) else None
                writer.writerow([
                    row.gallery, row.image_id, row.md5, *xy, score, int(score >= threshold),
                    label, "tags" if label is not None else "",
                    float(train_scores[i]) if train_scores is not None else "",
                    fold_numbers[i] if fold_numbers is not None else "",
                    row.sha256, row.phash, rating, threshold, *(band or ("", "")),
                    float(tag_scores[i]) if tag_scores is not None else "", ingested.isoformat() if ingested else "",
                    *(int(tag) if tag is not None else "" for tag in tags), int(getattr(row, "has_validation_tag", False)),
                    "regression", float(target_scores[i]) if target_scores is not None else getattr(row, "score", ""),
                    float(elos[i]) if elos is not None else getattr(row, "elo", ""),
                    int(match_counts[i]) if match_counts is not None else getattr(row, "matches", ""),
                    float(import_std[i]) if import_std is not None else "",
                    float(train_import_std[i]) if train_import_std is not None else "",
                    float(rank_scores[i]) if rank_scores is not None else "",
                    float(train_rank_scores[i]) if train_rank_scores is not None else "",
                    float(rank_std[i]) if rank_std is not None else "",
                    float(train_rank_std[i]) if train_rank_std is not None else "",
                    float(tag_rank_scores[i]) if tag_rank_scores is not None else "",
                ])
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    print(f"CSV · {len(rows)} изображений · {path}", flush=True)


def arena_import_row(item):
    rating = RATINGS.index(item.rating) if isinstance(item.rating, str) else item.rating
    return ImportImage(
        item.image_id, item.gallery, item.md5, item.sha256, item.phash, item.label, rating,
        ingested_at=getattr(item, "ingested_at", None), has_train_tag=getattr(item, "has_train_tag", None),
        has_train_import_tag=getattr(item, "has_train_import_tag", None),
        has_validation_tag=getattr(item, "has_validation_tag", False),
    )


def arena_validation_images(directory, dataset=None, source=None, *, samples=None, discover_dataset=True, bridges=None):
    # An anchor need not be an Arena item. Its pHash can still exclude a whole component.
    if samples is None:
        samples = arena_data.read_arena_validation(directory / arena_data.ARENA_VALIDATION_FILENAME)
    tagged = [
        ImportImage(0, "default", md5.lower(), "", phash.lower(), None, has_validation_tag=True)
        for md5, phash in samples
    ]
    if source is not None:
        tagged.extend(tagged_validation_images(source))
    elif dataset is None and discover_dataset:
        dataset = default_arena_dataset(directory)
    if source is None and dataset is None and not tagged:
        print("Нет офлайн-разметки для проверки тега meta:validation.", flush=True)
    if dataset is not None:
        # Regression reports may contain unlabelled images.
        with dataset.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                validation = row.get("meta_validation") == "1" or "meta:validation" in (row.get("tags") or "").split()
                phash = (row.get("phash") or "").lower()
                if not validation and (bridges is None or not phash):
                    continue
                image = ImportImage(int(row.get("image_id") or 0), row.get("gallery") or "default",
                                    row["md5"].lower(), row.get("sha256") or "", phash, None,
                                    has_validation_tag=validation)
                if validation:
                    tagged.append(image)
                else:
                    bridges.append(image)
    return tagged


def _requires_oof(args):
    return getattr(args, "tune_threshold", False) or getattr(args, "full_validation", False)


def validate_oof_options(args):
    if getattr(args, "no_oof", False) and _requires_oof(args):
        raise ValueError("--no-oof нельзя совмещать с --tune-threshold или --full-validation.")


def _standalone_oof_problem(folds, binary_mask, pairs):
    if not folds:
        return "меньше двух независимых групп pHash"
    left, right, _ = pairs
    for number, fold in enumerate(folds, start=1):
        train = torch.ones_like(binary_mask)
        train[list(chain.from_iterable(fold))] = False
        if not (train & binary_mask).any() and not (train[left] & train[right]).any():
            return f"в обучающей части фолда {number}/{len(folds)} нет ни бинарных меток, ни матчей Арены"
    return None


def regressor_weights(args):
    arg_aux = getattr(args, "binary_aux_weight", DEFAULT_REGRESSOR_BINARY_AUX_WEIGHT)
    _validate_binary_weight(DEFAULT_REGRESSOR_BINARY_AUX_WEIGHT if arg_aux is None else arg_aux)
    arg_smooth = getattr(args, "label_smoothing", DEFAULT_REGRESSOR_LABEL_SMOOTHING)
    _validate_label_smoothing(DEFAULT_REGRESSOR_LABEL_SMOOTHING if arg_smooth is None else arg_smooth)
    pairwise_weight = getattr(args, "pairwise_weight", DEFAULT_PAIRWISE_WEIGHT)
    alpha = getattr(args, "match_weight_alpha", DEFAULT_MATCH_WEIGHT_ALPHA)
    played_weight = getattr(args, "played_weight", DEFAULT_PLAYED_WEIGHT)
    unplayed_weight = getattr(args, "unplayed_weight", DEFAULT_UNPLAYED_WEIGHT)
    if not all(math.isfinite(value) and value >= 0 for value in (pairwise_weight, alpha, played_weight)):
        raise ValueError("Веса матчей и парной функции потерь должны быть конечными и неотрицательными.")
    if not math.isfinite(unplayed_weight) or unplayed_weight <= 0:
        raise ValueError("Вес изображений без матчей должен быть конечным и положительным.")
    return pairwise_weight, alpha, played_weight, unplayed_weight


def _print_regression_metrics(name, metrics):
    def value(number):
        return "н/д" if number is None else f"{number:.4f}"

    def line(title, stats, fields):
        details = " · ".join(f"{label} {value(stats.get(key))}" for label, key in fields)
        print(f"  {title} · {details}")

    title = {"train": "Обучение", "validation": "Проверка meta:validation", "oof": "Вне фолда"}[name]
    print(f"\n{title} ({name}) · {metrics['images']} изображений")
    line("Ошибки", metrics, [("MAE", "mae"), ("RMSE", "rmse"), ("MedAE", "median_ae"),
                             ("P90", "p90_ae"), ("R²", "r2"), ("Bias", "bias")])
    line("Ранги и разброс", metrics, [("Spearman", "spearman"), ("Kendall", "kendall"),
                                      ("σ прогноза", "score_std"), ("σ цели", "target_std"),
                                      ("средняя σ ансамбля", "mean_member_std"),
                                      ("ρ ошибки и σ", "error_uncertainty_corr")])
    pairs = metrics["pairwise_accuracy"]
    line(f"Арена · {metrics['compared_images']} сыгравших · {metrics.get('reliable_images', 0)} с ≥{RELIABLE_MATCHES_MIN} боями · {pairs['matches']} матчей", metrics,
         [("Spearman ≥1", "compared_spearman"), ("Spearman ≥3", "reliable_spearman"),
          ("Kendall ≥3", "reliable_kendall"), ("Top-10%", "top10_overlap")])
    rel_ndcg = metrics.get("reliable_ndcg_at_k") or {}
    if rel_ndcg:
        print("  Ордеринг топа Арены (≥3 боёв) · " + " · ".join(
            f"NDCG@{k} {value(score)}" for k, score in rel_ndcg.items()
        ))
    if metrics.get("pos_compared_images"):
        pos_pairs = metrics.get("pos_pairwise_accuracy") or {}
        print(
            f"  Внутри импорта (label=1, {metrics['pos_compared_images']} сыгравших) · "
            f"Spearman {value(metrics.get('pos_compared_spearman'))} · "
            f"Kendall {value(metrics.get('pos_compared_kendall'))} · "
            f"Spearman ≥3 {value(metrics.get('pos_reliable_spearman'))} · "
            f"Парная {value(pos_pairs.get('accuracy'))} ({pos_pairs.get('matches', 0)} боёв)"
        )
    print(
        f"  Парные бои · точность {value(pairs['accuracy'])} ({pairs['correct']}/{pairs['matches']}, ничьих {pairs['ties']}) · "
        f"грубые инверсии ≥20% ранга {value(pairs.get('severe_inversion_rate'))}"
    )
    conf_pairs = metrics.get("confident_pairwise_accuracy") or {}
    if conf_pairs.get("matches"):
        print(
            f"  Уверенные бои (|ΔElo|≥{int(CONFIDENT_ELO_GAP)}) · "
            f"точность {value(conf_pairs.get('accuracy'))} ({conf_pairs.get('correct')}/{conf_pairs.get('matches')}) · "
            f"грубые инверсии {value(conf_pairs.get('severe_inversion_rate'))}"
        )
    within_pairs = metrics.get("within_fold_pairwise_accuracy") or {}
    if within_pairs.get("matches"):
        print(
            f"  Честные OOF-пары (внутри фолда) · "
            f"точность {value(within_pairs.get('accuracy'))} ({within_pairs.get('correct')}/{within_pairs.get('matches')}) · "
            f"грубые инверсии {value(within_pairs.get('severe_inversion_rate'))}"
        )
    anchor_pairs = metrics.get("anchor_pairwise_accuracy") or {}
    if anchor_pairs.get("matches"):
        print(
            f"  Бои против якорей (one-unseen) · "
            f"точность {value(anchor_pairs.get('accuracy'))} ({anchor_pairs.get('correct')}/{anchor_pairs.get('matches')}) · "
            f"грубые инверсии {value(anchor_pairs.get('severe_inversion_rate'))}"
        )
    corr = metrics.get("rank_import_correlation") or {}
    if corr:
        print(
            f"  Корреляция Rank ↔ Import · Spearman {value(corr.get('spearman'))} · "
            f"Pearson {value(corr.get('pearson'))} · "
            f"внутри import=1 {value(corr.get('pos_spearman'))} · "
            f"среди сыгравших {value(corr.get('played_spearman'))}"
        )
    classification = [("ROC-AUC", "roc_auc"), ("BalAcc", "balanced_accuracy"), ("Prec", "precision"), ("Rec", "recall")]
    if "tp" in metrics:
        line("Импорт", metrics, [*classification, ("AP", "average_precision"), ("F1", "f1"),
                                 ("Acc", "accuracy"), ("Специфичность", "specificity"), ("Доля «да»", "positive_rate")])
        print("  " + " · ".join(f"{key.upper()} {metrics[key]}" for key in ("tp", "fp", "tn", "fn")))
        ndcg_map = metrics.get("ndcg_at_k") or {}
        print("  Ранжирование · " + " · ".join(
            f"P@{k} {value(precision)} · R@{k} {value(metrics['recall_at_k'][k])} · NDCG@{k} {value(ndcg_map.get(k))}"
            for k, precision in metrics["precision_at_k"].items()
        ))
        line(f"Зона сомнения · {metrics.get('uncertain_count', 'н/д')} изображений", metrics,
             [("доля", "uncertain_share"), ("Auto-Prec", "auto_precision"), ("Auto-Rec", "auto_recall"),
              ("Auto-Rec от всех", "auto_recall_total"), ("автопокрытие", "auto_coverage"),
              ("доля автоошибок", "auto_error_rate")])
    else:
        print("  Нет бинарной разметки для оценки импорта.")
    slices = list(metrics["by_rating"].items())
    if "positive_xy" in metrics:
        slices.append(("X>0,Y>0", metrics["positive_xy"]))
    for label, stats in slices:
        line(f"{label} · {stats['images']} изображений", stats, [("MAE", "mae"), *classification])


def train_import_regressor(args, encoder, score_model, source, *, items=None, matches=None, elo_scale=None,
                           rating_mode=None, prior_std=arena_data.BT_PRIOR_STD,
                           group_prior_std=arena_data.BT_GROUP_PRIOR_STD, validation_samples=None,
                           binary_aux_weight: float | None = None, _paths=None):
    from import_training import import_progress, partition_import_datasets, validate_import_training_paths

    validate_oof_options(args)
    paths = _paths or validate_import_training_paths(args, regression=True, offline=source is None)
    if getattr(args, "no_xy", False):
        score_model = None
    has_xy = score_model is not None
    xy_dim = 2 if has_xy else 0
    embed_dim = encoder.spec.token_dim
    if not has_xy and getattr(encoder, "backbone", FUSION_V03_BACKBONE) != FUSION_V03_BACKBONE:
        raise ValueError("Для обучения Rank / Import без X/Y нужен энкодер fusion-v03.")
    rating_checkpoint = getattr(args, "rating_checkpoint", None)
    if rating_checkpoint is not None and not Path(rating_checkpoint).is_file():
        raise ValueError(f"Файл визуального классификатора rating не найден: {rating_checkpoint}")
    widths = getattr(args, "hidden_widths", None) or DEFAULT_REGRESSOR_WIDTHS
    member_count = getattr(args, "ensemble_size", DEFAULT_REGRESSOR_ENSEMBLE)
    dropout = getattr(args, "dropout", DEFAULT_REGRESSOR_DROPOUT)
    lr = getattr(args, "lr", None)
    if lr is None:
        lr = DEFAULT_REGRESSOR_LR
    batch_size = getattr(args, "batch_size", DEFAULT_REGRESSOR_BATCH_SIZE)
    if batch_size is None:
        batch_size = DEFAULT_REGRESSOR_BATCH_SIZE
    epochs = getattr(args, "epochs", None)
    no_oof = bool(getattr(args, "no_oof", False))
    pairwise_weight, alpha, played_weight, unplayed_weight = regressor_weights(args)
    if binary_aux_weight is None:
        arg_aux = getattr(args, "binary_aux_weight", None)
        binary_aux_weight = DEFAULT_REGRESSOR_BINARY_AUX_WEIGHT if arg_aux is None else arg_aux
    _validate_binary_weight(binary_aux_weight)
    arg_smooth = getattr(args, "label_smoothing", None)
    label_smoothing = DEFAULT_REGRESSOR_LABEL_SMOOTHING if arg_smooth is None else arg_smooth
    _validate_label_smoothing(label_smoothing)
    if not 0 <= dropout < 1:
        raise ValueError("Dropout должен быть в диапазоне [0, 1).")
    if member_count < 1 or batch_size < 1 or (epochs is not None and epochs < 1):
        raise ValueError("Размер ансамбля, размер батча и число эпох должны быть положительными.")
    recompute_mode = rating_mode or getattr(args, "recompute_arena", "bt-map")
    if recompute_mode == "none":
        # Skipping the on-disk refresh must not disable partition-local ratings.
        recompute_mode = "bt-map"

    import_progress("Чтение оценок и матчей Арены")
    if items is None or matches is None:
        snapshot_items, snapshot_matches = arena_data.read_arena_snapshot(paths.items, paths.matches)
        if items is None:
            items = snapshot_items
        if matches is None:
            matches = snapshot_matches
    by_md5 = {item.md5: item for item in items}
    if not by_md5 or len(by_md5) != len(items):
        raise ValueError("Для обучения нужны изображения Арены с уникальными MD5.")
    rows = [arena_import_row(item) for item in items]
    bridges = []
    tagged = arena_validation_images(paths.items.parent, paths.dataset, source, samples=validation_samples,
                                     discover_dataset=False, bridges=bridges)
    rows, _, validation_rows, components = partition_import_datasets(
        rows, [], tagged, directory=paths.items.parent, bridges=bridges,
    )
    del bridges
    if not rows:
        raise ValueError("Вне групп meta:validation не осталось изображений Арены.")
    import_progress(f"Арена · обучение {len(rows)} · отложенная выборка meta:validation {len(validation_rows)}")
    rows, inputs, coordinates = import_inputs(args, rows, encoder, score_model, source, use_oof_xy=False)
    if validation_rows:
        covered, validation_inputs, validation_xy = import_inputs(
            args, validation_rows, encoder, score_model, source, use_oof_xy=False,
        )
        if len(covered) != len(validation_rows):
            raise ValueError(f"Эмбеддинги для meta:validation доступны у {len(covered)} из {len(validation_rows)} картинок.")
        validation_rows = covered
        inputs = torch.cat((inputs, validation_inputs))
        if has_xy:
            coordinates = torch.cat((coordinates, validation_xy))
    release_backbones(encoder)
    if inputs.shape[1] != embed_dim + xy_dim:
        raise ValueError(f"Модель импорта ожидает {embed_dim + xy_dim} входных признаков.")
    all_rows = [*rows, *validation_rows]
    if (
        getattr(args, "recompute_arena", "none") != "none"
        and embed_dim == monembeddb.FUSION_DIM
        and len(all_rows) >= 2
        and len(all_rows) == len(by_md5)
        and paths.items.is_file()
    ):
        try:
            variant_pairs = arena_variants.compute_variant_pairs(
                [row.md5 for row in all_rows],
                inputs[:, :embed_dim],
                device=encoder.device,
            )
            arena_variants.write_arena_variants(
                paths.items.parent / arena_variants.ARENA_VARIANTS_FILENAME,
                variant_pairs,
                embedding_count=len(all_rows),
            )
        except OSError:
            pass
    available = [by_md5[row.md5] for row in all_rows]
    # Full-arena ratings are evaluation and report data only.
    targets = torch.tensor([item.score for item in available], dtype=torch.float32)
    if not ((targets >= SCORE_MIN) & (targets <= SCORE_MAX)).all():
        raise ValueError("Оценки Арены должны быть в диапазоне от −10 до +10.")
    counts = torch.tensor([item.matches for item in available])
    labels = torch.tensor([row.label if row.label is not None else -1 for row in all_rows])
    ratings = torch.tensor([row.rating for row in all_rows])
    device = encoder.device
    classifier = None
    visual = ratings
    if rating_checkpoint is not None:
        classifier = torch.load(rating_checkpoint, map_location="cpu", weights_only=True)
        head = image_rating_model(classifier, encoder.signature, encoder.spec.token_dim).to(device)
        visual = visual_ratings(head, inputs, device, has_xy=has_xy)
        del head

    n = len(rows)
    # BT-MAP warm-starts from elo. Even that initial value must be independent of held-out votes.
    priors = []
    for item in available[:n]:
        initial = getattr(item, "init_elo", arena_data.ELO_CENTER)
        priors.append(arena_data.ArenaItem(item.md5, item.image_id, item.gallery, phash=item.phash,
                                          init_elo=initial, elo=initial))

    groups = project_groups(rows, components)
    group_of = phash_group_ids(groups, n)

    def partition(indices):
        local_items = [priors[i] for i in indices]
        keys = {item.md5 for item in local_items}
        local_matches = [m for m in matches if not m.undone and m.left_md5 in keys and m.right_md5 in keys]
        rated, scale = arena_data.recompute_arena_ratings(
            local_items, local_matches, mode=recompute_mode, prior_std=prior_std, group_prior_std=group_prior_std,
        )
        local_targets = torch.tensor([item.score for item in rated], dtype=torch.float32)
        local_counts = torch.tensor([item.matches for item in rated])
        local_weights = arena_sample_weights(local_counts, alpha, played_weight=played_weight,
                                            unplayed_weight=unplayed_weight)
        local_groups = subset_phash_groups(group_of, indices)
        local_weights = suppress_unplayed_group_clones(local_weights, local_counts, local_groups)
        return local_groups, (local_targets, local_weights, scale)

    pairs = training_pairs(rows, matches) if pairwise_weight > 0 else None
    binary_mask = (labels[:n] == 0) | (labels[:n] == 1)
    has_binary = bool(binary_mask.any())
    objective = "direct" if (has_binary or pairs is not None) else "smooth_l1"
    use_two_head = objective == "direct" and has_binary and pairs is not None
    if not has_xy and not use_two_head:
        raise ValueError("Для обучения Rank / Import без X/Y нужны бинарные метки и парные матчи Арены с ненулевым весом.")
    folds = [] if no_oof else grouped_folds(groups, args.seed, fold_count=DEFAULT_REGRESSOR_FOLDS)
    oof_problem = _standalone_oof_problem(folds, binary_mask, pairs) if not has_xy and not no_oof else None
    if oof_problem:
        if _requires_oof(args):
            raise ValueError(f"OOF обязателен для --tune-threshold или --full-validation, но {oof_problem}.")
        import_progress(f"ВНИМАНИЕ! OOF-фолды пропущены · {oof_problem}")
        folds = []
    elif no_oof:
        import_progress("OOF-фолды пропущены · итоговое обучение на всей обучающей выборке")
    elif not folds:
        import_progress("OOF-фолды пропущены · меньше двух независимых групп pHash")
    fold_numbers = [None] * len(all_rows) if folds else None
    if folds:
        oof_scores, oof_tag, oof_std = torch.empty(n), torch.empty(n), torch.empty(n)
        oof_rank = torch.empty(n) if use_two_head else None
        oof_tag_rank = torch.empty(n) if use_two_head else None
        oof_rank_std = torch.empty(n) if use_two_head else None
    else:
        oof_rank = oof_tag_rank = oof_rank_std = None
    outer_epochs = []
    holdout = None

    def fit(groups, stage, *, target_epochs=None):
        indices = list(chain.from_iterable(groups))

        def capture_holdout(model, valid):
            nonlocal holdout
            # The inner split uses positions within the grouped (possibly reordered) training rows.
            held_out = [indices[i] for i in valid]
            if isinstance(model, TwoHeadRegressorEnsemble):
                (scores, _, _), _ = _two_head_predictions(model, inputs[held_out], visual[held_out], device)
            else:
                scores, _, _ = _regressor_predictions(model, inputs[held_out], visual[held_out], device)
            holdout = scores, labels[held_out]

        import_progress(f"{stage} · обучение {len(indices)} изображений · {member_count} MLP · {device}")
        local_groups, (local_targets, weights, scale) = partition(indices)
        fold_pairs = subset_pairs(pairs, indices, n)
        fold_has_binary = bool(binary_mask[indices].any())
        if not has_xy or (use_two_head and fold_has_binary and fold_pairs is not None):
            model, member_epochs = fit_two_head_ensemble(
                inputs[indices], ratings[indices], local_targets, embed_dim, widths, target_epochs, args.seed,
                device, lr, stage=stage, member_count=member_count, dropout=dropout, xy_dim=xy_dim,
                meta_widths=DEFAULT_META_WIDTHS, batch_size=batch_size, pair_indices=fold_pairs,
                pairwise_weight=pairwise_weight, binary_labels=labels[indices],
                label_smoothing=label_smoothing, logit_l2=DEFAULT_REGRESSOR_LOGIT_L2,
                residual_l2=DEFAULT_RESIDUAL_L2, groups=local_groups,
                on_holdout=capture_holdout if no_oof else None,
            )
            return model, member_epochs, scale
        fold_objective = "direct" if (objective == "direct" and (fold_has_binary or fold_pairs is not None)) else "smooth_l1"
        model, member_epochs = fit_regressor_ensemble(
            inputs[indices], ratings[indices], local_targets, embed_dim, widths, target_epochs, args.seed,
            device, lr, stage=stage, member_count=member_count, dropout=dropout, weights=weights,
            batch_size=batch_size, pair_indices=fold_pairs, pairwise_weight=pairwise_weight,
            binary_labels=labels[indices] if (fold_objective == "direct" or binary_aux_weight) else None,
            binary_aux_weight=binary_aux_weight, objective=fold_objective, label_smoothing=label_smoothing,
            logit_l2=DEFAULT_REGRESSOR_LOGIT_L2,
            elo_half_span=elo_half_span_from_scale(scale), groups=local_groups,
            tuning_partition=lambda train: partition([indices[i] for i in train])[1],
            on_holdout=capture_holdout if no_oof else None,
        )
        return model, member_epochs, scale

    def predict(model, indices):
        tag_codes = ratings[indices] if classifier is not None else None
        if isinstance(model, TwoHeadRegressorEnsemble):
            return _two_head_predictions(model, inputs[indices], visual[indices], device, tag_codes)
        imp = _regressor_predictions(model, inputs[indices], visual[indices], device, tag_codes)
        return imp, None

    for number, fold in enumerate(folds):
        train = list(chain.from_iterable(folds[:number] + folds[number + 1:]))
        valid = list(chain.from_iterable(fold))
        stage = f"OOF, фолд {number + 1}/{len(folds)}"
        model, fold_epochs, _ = fit(train, stage, target_epochs=epochs)
        outer_epochs.append(fold_epochs)
        (oof_scores[valid], oof_tag[valid], oof_std[valid]), fold_rank_tuple = predict(model, valid)
        if use_two_head:
            if fold_rank_tuple is not None:
                oof_rank[valid], oof_tag_rank[valid], oof_rank_std[valid] = fold_rank_tuple
            else:
                oof_rank[valid], oof_tag_rank[valid], oof_rank_std[valid] = oof_scores[valid], oof_tag[valid], oof_std[valid]
        del model
        for i in valid:
            fold_numbers[i] = number + 1
        rank_for_fold = oof_rank[valid] if oof_rank is not None else oof_scores[valid]
        fold_lookup = dict(zip((rows[i].md5 for i in valid), rank_for_fold.tolist(), strict=True))
        fold_pairs_stats = pairwise_match_accuracy(fold_lookup, matches)
        fold_compared = counts[valid] > 0
        fold_rho = spearman_rank_correlation(rank_for_fold[fold_compared], targets[valid][fold_compared]) if fold_compared.any() else None
        parts = []
        if fold_rho is not None:
            parts.append(f"Spearman ≥1 {fold_rho:.3f}")
        if fold_pairs_stats["accuracy"] is not None:
            parts.append(f"парная {fold_pairs_stats['accuracy']:.1%} ({fold_pairs_stats['matches']})")
        if objective != "direct" or not parts:
            parts.append(f"MAE {float((rank_for_fold - targets[valid]).abs().mean()):.3f}")
        import_progress(f"✓ {stage} · " + " · ".join(parts))
    # Only the final refit can use choices from other folds.
    final_epochs = epochs
    if epochs is None and outer_epochs:
        final_epochs = [round(median(counts)) for counts in zip(*outer_epochs, strict=True)]
    model, member_epochs, elo_scale = fit(groups, "Итоговая модель", target_epochs=final_epochs)
    (final_scores, final_tag, final_std), final_rank_tuple = predict(model, slice(None))
    final_rank, final_tag_rank, final_rank_std = final_rank_tuple if final_rank_tuple is not None else (None, None, None)
    is_two_head = isinstance(model, TwoHeadRegressorEnsemble)
    if holdout is not None:
        threshold_source = "holdout"
        tuning_scores, tuning_labels = holdout
    elif no_oof:
        threshold_source = "train"
        tuning_scores, tuning_labels = final_scores[:n], labels[:n]
    else:
        threshold_source = "oof" if folds else "default"
        tuning_scores, tuning_labels = oof_scores if folds else None, labels[:n]
    tuned = tuning_scores is not None and bool((tuning_labels == 0).any() and (tuning_labels == 1).any())
    if tuned and threshold_source == "train":
        import_progress("ВНИМАНИЕ! Нет независимой выборки для калибровки. Порог и зона сомнения "
                        "подобраны на обучающих данных, метрики могут быть завышены.")
    threshold, band = (choose_regression_threshold(tuning_scores, tuning_labels)
                       if tuning_scores is not None else (0., None))

    elo_lookup = {item.md5: float(item.elo) for item in available}
    pos_md5s_all = {row.md5 for row, lbl in zip(all_rows, labels.tolist(), strict=True) if lbl == 1}
    fold_map = (
        {row.md5: fold_id for row, fold_id in zip(rows, fold_numbers[:n], strict=True) if fold_id is not None}
        if fold_numbers is not None else None
    )
    rank_full_source = final_rank if final_rank is not None else final_scores
    rank_tag_full_source = final_tag_rank if final_tag_rank is not None else final_tag
    full_final_lookup = dict(zip((row.md5 for row in all_rows), rank_full_source.tolist(), strict=True))
    full_tag_lookup = None if classifier is None else dict(zip((row.md5 for row in all_rows), rank_tag_full_source.tolist(), strict=True))
    val_md5_set = {row.md5 for row in validation_rows}

    def evaluate(scores, partition, member_stds=None, *, rank_scores=None, full_lookup=None, split_fold_map=None, anchor_md5s=None):
        result = regression_metrics(scores, targets[partition], matches_counts=counts[partition],
                                    binary_labels=labels[partition], threshold=threshold, band=band,
                                    member_stds=member_stds, ratings=ratings[partition],
                                    xy=coordinates[partition] if coordinates is not None else None,
                                    rank_preds_10=rank_scores)
        rank_eval = rank_scores if rank_scores is not None else scores
        lookup = dict(zip((row.md5 for row in all_rows[partition]), rank_eval.tolist(), strict=True))
        result["pairwise_accuracy"] = pairwise_match_accuracy(lookup, matches)
        result["confident_pairwise_accuracy"] = pairwise_match_accuracy(
            lookup, matches, elo_by_md5=elo_lookup, min_elo_gap=CONFIDENT_ELO_GAP,
        )
        result["pos_pairwise_accuracy"] = pairwise_match_accuracy(
            lookup, matches, allowed_md5s=pos_md5s_all,
        )
        if split_fold_map is not None:
            result["within_fold_pairwise_accuracy"] = pairwise_match_accuracy(
                lookup, matches, same_group=split_fold_map,
            )
        if full_lookup is not None and anchor_md5s:
            result["anchor_pairwise_accuracy"] = pairwise_match_accuracy(
                full_lookup, matches, require_one_in=anchor_md5s,
            )
            result["confident_anchor_pairwise_accuracy"] = pairwise_match_accuracy(
                full_lookup, matches, require_one_in=anchor_md5s,
                elo_by_md5=elo_lookup, min_elo_gap=CONFIDENT_ELO_GAP,
            )
        return result

    metrics = {
        "train": evaluate(final_scores[:n], slice(n), final_std[:n],
                          rank_scores=final_rank[:n] if final_rank is not None else None),
        "oof": evaluate(oof_scores, slice(n), oof_std,
                        rank_scores=oof_rank if oof_rank is not None else None,
                        split_fold_map=fold_map) if folds else None,
    }
    metrics["tag_train"] = metrics["train"] if classifier is None else evaluate(
        final_tag[:n], slice(n), rank_scores=final_tag_rank[:n] if final_tag_rank is not None else None,
    )
    metrics["tag_oof"] = (
        metrics["oof"] if classifier is None or not folds
        else evaluate(oof_tag, slice(n),
                      rank_scores=oof_tag_rank if oof_tag_rank is not None else None,
                      split_fold_map=fold_map)
    )
    if validation_rows:
        metrics["validation"] = evaluate(
            final_scores[n:], slice(n, None), final_std[n:],
            rank_scores=final_rank[n:] if final_rank is not None else None,
            full_lookup=full_final_lookup, anchor_md5s=val_md5_set,
        )
        metrics["tag_validation"] = (
            metrics["validation"] if classifier is None else evaluate(
                final_tag[n:], slice(n, None),
                rank_scores=final_tag_rank[n:] if final_tag_rank is not None else None,
                full_lookup=full_tag_lookup, anchor_md5s=val_md5_set,
            )
        )
    import_progress("Запись чекпойнта и отчёта")
    state = checked_head_state(model.cpu().state_dict())
    model_fields = (
        "head", "encoder", "backbone", "image_size", "axes", "blocks", "head_kind", "architecture_version",
        "hidden_width", "hidden_depth", "hidden_widths", "dropout",
    )
    architecture = TWO_HEAD_REGRESSOR_ARCH if is_two_head else IMPORT_REGRESSOR_ARCH
    xy_md5s = list(score_model.get("oof_predictions") or {}) if has_xy else []
    checkpoint = {
        "kind": KIND,
        "import_architecture": architecture,
        "architecture": architecture,
        "architecture_version": "0.6" if has_xy else "0.7",
        "xy_dim": xy_dim,
        "has_xy": has_xy,
        "has_rank": is_two_head,
        "encoder": encoder.signature,
        "feature_dim": embed_dim,
        "score_mode": "regression",
        "score_range": [float(SCORE_MIN), float(SCORE_MAX)],
        "elo_scale": elo_scale,
        "model": state,
        "hidden_widths": list(widths),
        **({"meta_widths": list(DEFAULT_META_WIDTHS), "residual_l2": DEFAULT_RESIDUAL_L2} if is_two_head else {}),
        "ensemble_size": member_count,
        "epochs": epochs,
        "ensemble_epochs": member_epochs,
        "ensemble_seeds": list(range(args.seed, args.seed + member_count)),
        "dropout": dropout,
        "input_dropout": DEFAULT_REGRESSOR_INPUT_DROPOUT if objective == "direct" else 0.0,
        "learning_rate": lr,
        "weight_decay": DEFAULT_REGRESSOR_WEIGHT_DECAY,
        "binary_aux_weight": binary_aux_weight,
        "training_objective": (
            "two_head_bce_bt" if is_two_head else
            (("direct_bce_bt" if pairs is not None else "direct_bce") if objective == "direct" else "smooth_l1")
        ),
        "label_smoothing": label_smoothing,
        "logit_l2": DEFAULT_REGRESSOR_LOGIT_L2,
        "batch_size": batch_size,
        "pairwise_weight": pairwise_weight,
        "match_weight_alpha": alpha,
        "played_weight": played_weight,
        "unplayed_weight": unplayed_weight,
        "rating_mode": "visual" if classifier is not None else "gallery_only",
        "image_rating": classifier,
        "score_model": {key: score_model[key] for key in model_fields if key in score_model} if has_xy else None,
        "threshold": threshold,
        "oof_skipped": no_oof or oof_problem is not None,
        "threshold_source": threshold_source,
        "threshold_selection": {"kind": f"{threshold_source}_balanced_accuracy" if tuned else "fixed"},
        "uncertainty_band": band,
        "xy_checkpoint_sha256": args.xy_checkpoint_sha256 if has_xy else None,
        "trained_at": datetime.now(UTC).isoformat(),
        "training_samples": [(row.md5, row.phash) for row in rows],
        "validation_samples": [(row.md5, row.phash) for row in validation_rows],
        "xy_training_md5s": xy_md5s,
        "xy_training_samples": (score_model.get("xy_training_samples") or [(md5, "") for md5 in xy_md5s]) if has_xy else 0,
        "oof_predictions": dict(zip((row.md5 for row in rows), oof_scores.tolist(), strict=True)) if folds else {},
        **({"oof_rank_predictions": dict(zip((row.md5 for row in rows), oof_rank.tolist(), strict=True))} if (folds and oof_rank is not None) else {}),
        "metrics": metrics,
        "train_images": n,
        "validation_images": len(validation_rows),
        "evaluation": {
            "oof_images": n if folds else 0, "oof_folds": len(folds), "oof_workers": 1 if folds else 0,
            "training_workers": 1, "oof_epochs": epochs if folds else None, "oof_metrics_scale": "regression",
            "oof_threshold_tuned_on_same_predictions": bool(folds and tuned), "phash_max_bits": TRAINING_PHASH_MAX_BITS,
        },
    }
    if not has_xy:
        checkpoint.update(
            backbone=FUSION_V03_BACKBONE, image_size=FUSION_PRESETS[FUSION_V03_BACKBONE].image_size,
            blocks=list(FUSION_BLOCKS),
        )
    report_rank = (
        (torch.cat((oof_rank, final_rank[n:])) if (folds and oof_rank is not None) else final_rank)
        if final_rank is not None else None
    )
    report_rank_std = (
        (torch.cat((oof_rank_std, final_rank_std[n:])) if (folds and oof_rank_std is not None) else final_rank_std)
        if final_rank_std is not None else None
    )
    report_tag_rank = (
        (torch.cat((oof_tag_rank, final_tag_rank[n:])) if (folds and oof_tag_rank is not None) else final_tag_rank)
        if final_tag_rank is not None else None
    )
    with validation_artifact(
        args, write_regression_report, all_rows, torch.cat((oof_scores, final_scores[n:])) if folds else final_scores,
        coordinates, threshold, train_scores=final_scores, fold_numbers=fold_numbers, band=band,
        import_std=torch.cat((oof_std, final_std[n:])) if folds else final_std, train_import_std=final_std,
        tag_scores=torch.cat((oof_tag, final_tag[n:])) if folds else final_tag, target_scores=targets,
        elos=[item.elo for item in available], match_counts=counts,
        rank_scores=report_rank, train_rank_scores=final_rank,
        rank_std=report_rank_std, train_rank_std=final_rank_std, tag_rank_scores=report_tag_rank,
    ) as revision:
        checkpoint["validation_report_sha256"] = revision
        atomic_save(checkpoint, args.output)
    for name, result in metrics.items():
        if result is not None and not name.startswith("tag_"):
            _print_regression_metrics(name, result)
    if threshold_source == "default":
        selection = "по умолчанию, нет OOF-прогнозов"
    else:
        sources = {"holdout": "внутренняя выборка pHash", "train": "обучающая выборка", "oof": "OOF"}
        selection = sources[threshold_source]
        if not tuned:
            selection = f"по умолчанию, нет обоих классов · {selection}"
    interval = f"[{band[0]:.6g}, {band[1]:.6g}]" if band else "нет"
    print(f"\nПорог {threshold:.6g} ({selection}) · зона сомнения {interval}")
    print(f"Чекпойнт регрессора импорта · {args.output}", flush=True)
