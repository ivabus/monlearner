import csv
import hashlib
import io
import json
import os
import random
import re
import tempfile
from dataclasses import replace
from datetime import datetime, timezone
from itertools import islice
from pathlib import Path

import torch

from import_model import (
    RATINGS, RatingImportHead, gallery_images, import_inputs, import_scores,
    is_regression_checkpoint, load_import_regressor, validation_metrics,
)
from train import TRAINING_PHASH_MAX_BITS

SAMPLE_FIELDS = ("image_id", "md5", "sha256", "label", "preview", "source", "checkpoint", "sampled_at")


def sample_import(args, saved, source, revision):
    if args.report.exists():
        raise ValueError("Выборка уже зафиксирована. Укажите новый --report.")
    if args.limit > args.window:
        raise ValueError("--limit должен быть не больше --window.")
    stat = args.checkpoint.stat()
    cutoff = datetime.fromisoformat(saved["trained_at"]) if "trained_at" in saved else (
        datetime.fromtimestamp(stat.st_mtime, timezone.utc)
    )
    training = dict(saved.get("training_samples", ()))
    training.update(saved.get("calibration_samples", ()))
    training.update(saved.get("validation_samples", ()))
    for md5, phash in saved.get("xy_training_samples", ()):
        if phash or md5 not in training:
            training[md5] = phash
    images_seen = set(training) | set(saved.get("oof_predictions") or {}) | set(saved.get("xy_training_md5s", []))
    phashes_seen = [int(value, 16) for value in set(training.values()) if value]
    pages = gallery_images(source, "streaming", "inbox:true -meta:import -meta:no_import -meta:validation",
                           order="desc", inbox_after=cutoff, read_coordinates=True)

    def eligible():
        seen = images_seen.copy()
        for row in pages:
            if row.md5 in seen or row.original_limit:
                continue
            seen.add(row.md5)
            if row.phash:
                phash = int(row.phash, 16)
                if any((phash ^ other).bit_count() <= TRAINING_PHASH_MAX_BITS for other in phashes_seen):
                    continue
            yield row

    pool = list(islice(eligible(), args.window))
    if not pool:
        raise ValueError("После обучения этого чекпойнта нет новых подходящих входящих.")
    selected = random.Random(args.seed).sample(pool, min(args.limit, len(pool)))
    sampled_at = datetime.now(timezone.utc).isoformat()
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.report.parent) as work:
        staged = Path(work) / "sample.csv"
        with staged.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(SAMPLE_FIELDS)
            for row in selected:
                preview = f"/api/import-outliers/image/{row.image_id}/{row.md5}?gallery=streaming"
                writer.writerow((row.image_id, row.md5, row.sha256, "", preview, source.url, revision, sampled_at))
        os.link(staged, args.report)
    print(f"Зафиксировано {len(selected)} из {len(pool)} новых входящих · {args.report}", flush=True)


def _average_ranks_01(values: torch.Tensor) -> torch.Tensor:
    """Map values to tie-aware rank percentiles in [0, 1] (purely relative order)."""
    n = len(values)
    if n < 2:
        return values.new_full((n,), 0.5, dtype=torch.float64)
    vals = values.detach().flatten().cpu().double()
    order = vals.argsort(stable=True)
    sorted_vals = vals[order]
    _, counts = torch.unique_consecutive(sorted_vals, return_counts=True)
    counts_f = counts.double()
    ends = counts_f.cumsum(0)
    avg = (ends - (counts_f + 1.0) / 2.0).repeat_interleave(counts)
    ranks = torch.empty(n, dtype=torch.float64)
    ranks[order] = avg / (n - 1.0)
    return ranks


def _tie_aware_expected_dcg(scores: torch.Tensor, relevances: torch.Tensor, k: int) -> float:
    """Expected DCG@k averaging relevances across tied score groups."""
    n = len(scores)
    reviewed = min(k, n)
    if reviewed <= 0:
        return 0.0
    order = scores.argsort(descending=True, stable=True)
    sorted_scores = scores[order]
    sorted_rel = relevances[order]
    _, counts = torch.unique_consecutive(sorted_scores, return_counts=True)
    expected_rel = torch.empty(reviewed, dtype=torch.float64)
    pos = 0
    for count in counts.tolist():
        if pos >= reviewed:
            break
        mean_rel = float(sorted_rel[pos:pos + count].mean().item())
        end = min(reviewed, pos + count)
        expected_rel[pos:end] = mean_rel
        pos = end
    discounts = 1.0 / torch.log2(torch.arange(2, reviewed + 2, dtype=torch.float64))
    return float((expected_rel * discounts).sum().item())


def ranking_metrics(scores, targets, budgets=(50, 100)):
    """Expected hits and tie-aware NDCG when a review budget splits tied predictions."""
    scores_d = scores.detach().flatten().cpu().double()
    targets_d = targets.detach().flatten().cpu().double()
    ordered = scores_d.sort(descending=True).values
    positives = int(targets_d.sum())
    result = {}
    for k in budgets:
        reviewed = min(k, len(targets_d))
        if reviewed <= 0:
            raise ValueError("Для расчёта точности нужна положительная квота и непустая выборка.")
        boundary = ordered[reviewed - 1]
        above = scores_d > boundary
        tied = scores_d == boundary
        remaining = reviewed - int(above.sum())
        hits = float(targets_d[above].sum()) + remaining * float(targets_d[tied].mean())
        ideal_hits = min(positives, reviewed)
        if ideal_hits > 0:
            discounts = 1.0 / torch.log2(torch.arange(2, ideal_hits + 2, dtype=torch.float64))
            idcg = float(discounts.sum().item())
            dcg = _tie_aware_expected_dcg(scores_d, targets_d, reviewed)
            ndcg = dcg / idcg
        else:
            ndcg = None
        result[str(k)] = {
            "reviewed": reviewed, "precision": hits / reviewed,
            "recall": hits / positives if positives else None,
            "ndcg": ndcg,
        }
    return result


def continuous_ndcg_at_k(scores, targets, budgets=(20, 50, 100)) -> dict[str, float | None]:
    """Scale-invariant NDCG@k using rank-percentile exponential gains of targets."""
    scores_d = scores.detach().flatten().cpu().double()
    targets_d = targets.detach().flatten().cpu().double()
    if len(targets_d) < 2:
        return {}
    gains = torch.pow(2.0, _average_ranks_01(targets_d)) - 1.0
    ideal_gains = gains.sort(descending=True).values
    result: dict[str, float | None] = {}
    for k in budgets:
        reviewed = min(k, len(targets_d))
        discounts = 1.0 / torch.log2(torch.arange(2, reviewed + 2, dtype=torch.float64))
        idcg = float((ideal_gains[:reviewed] * discounts).sum().item())
        if idcg <= 0:
            result[str(k)] = None
            continue
        dcg = _tie_aware_expected_dcg(scores_d, gains, reviewed)
        result[str(k)] = dcg / idcg
    return result


def top_quantile_overlap(scores, targets, fraction: float = 0.10) -> float | None:
    """Scale-invariant overlap between predicted top-q and true top-q items (tie-aware)."""
    scores_d = scores.detach().flatten().cpu().double()
    targets_d = targets.detach().flatten().cpu().double()
    n = len(targets_d)
    if n < 5:
        return None
    k = max(1, round(n * fraction))
    if k >= n:
        return 1.0
    t_ordered = targets_d.sort(descending=True).values
    t_boundary = t_ordered[k - 1]
    t_above = targets_d > t_boundary
    t_tied = targets_d == t_boundary
    t_rem = k - int(t_above.sum())
    t_weight = t_above.double()
    tied_count = int(t_tied.sum())
    if tied_count > 0 and t_rem > 0:
        t_weight[t_tied] = t_rem / tied_count
    s_ordered = scores_d.sort(descending=True).values
    s_boundary = s_ordered[k - 1]
    s_above = scores_d > s_boundary
    s_tied = scores_d == s_boundary
    s_rem = k - int(s_above.sum())
    hits = float(t_weight[s_above].sum().item())
    if s_rem > 0 and s_tied.any():
        hits += s_rem * float(t_weight[s_tied].mean().item())
    return hits / k


def _signed_score_metrics(scores, targets, threshold):
    # The blind sample has binary labels, not continuous arena targets.
    predicted = scores.double() >= threshold
    positives = int(targets.sum())
    negatives = len(targets) - positives
    tp = int(targets[predicted].sum())
    fp = int(predicted.sum()) - tp
    tn = negatives - fp
    recall = tp / positives if positives else None
    auc = average_precision = balanced_accuracy = None
    if positives:
        # Include all tied scores at the same operating point.
        ordered, order = scores.sort(descending=True)
        ends = torch.unique_consecutive(ordered, return_counts=True)[1].cumsum(0)
        hits = targets[order].double().cumsum(0)[ends - 1]
        zero = hits.new_zeros(1)
        average_precision = float((hits / ends * hits.diff(prepend=zero)).sum() / positives)
        if negatives:
            area = torch.trapezoid(torch.cat((zero, hits)), torch.cat((zero, ends - hits)))
            auc = float(area / (positives * negatives))
            balanced_accuracy = (recall + tn / negatives) / 2
    return {
        "roc_auc": auc, "average_precision": average_precision,
        "accuracy": (tp + tn) / len(targets), "balanced_accuracy": balanced_accuracy,
        "precision": tp / (tp + fp) if tp + fp else 0, "recall": recall,
        "tp": tp, "fp": fp, "tn": tn, "fn": positives - tp,
    }


def auto_metrics(scores, labels, band):
    """The band includes both endpoints. Auto-recall alone excludes deferred positives."""
    low, high = band
    scores = scores.double()
    uncertain = (scores >= low) & (scores <= high)
    confident = labels[~uncertain]
    positive = scores[~uncertain] > high
    hits = int(confident[positive].sum())
    predicted_count, positive_count = int(positive.sum()), int(confident.sum())
    total_positives = int(labels.sum())
    return {
        "uncertain_count": int(uncertain.sum()), "uncertain_share": float(uncertain.double().mean()),
        "auto_precision": hits / predicted_count if predicted_count else None,
        "auto_recall": hits / positive_count if positive_count else None,
        "auto_recall_total": hits / total_positives if total_positives else None,
        "auto_coverage": len(confident) / len(labels),
        "auto_error_rate": float((positive != confident).double().mean()) if len(confident) else None,
    }


def evaluate_import(args, encoder, saved, source, revision):
    sample = args.sample.read_bytes()
    reader = csv.DictReader(io.StringIO(sample.decode("utf-8-sig"), newline=""))
    if not set(SAMPLE_FIELDS).issubset(reader.fieldnames or ()):
        raise ValueError("Нужен CSV, зафиксированный командой sample-import.")
    expected = {}
    sampled_at = set()
    for item in reader:
        if (
            item.get("source") != source.url or item.get("checkpoint") != revision
            or not re.fullmatch(r"[1-9][0-9]{0,18}", item.get("image_id") or "")
            or not re.fullmatch(r"[a-f0-9]{32}", item.get("md5") or "")
            or not re.fullmatch(r"[a-f0-9]{64}", item.get("sha256") or "")
            or item.get("label") not in {"0", "1"}
        ):
            raise ValueError(f"Строка {reader.line_num}: проверьте снимок, чекпойнт и слепую метку 0 или 1.")
        image_id = int(item["image_id"])
        if image_id in expected:
            raise ValueError(f"Повтор изображения в строке {reader.line_num}.")
        expected[image_id] = item
        sampled_at.add(item.get("sampled_at"))
    if not expected or len(sampled_at) != 1 or not next(iter(sampled_at)):
        raise ValueError("Нужна одна непустая контрольная выборка.")

    catalog = {}
    ids = list(expected)
    for start in range(0, len(ids), 40):
        query = " OR ".join(f"id:{image_id}" for image_id in ids[start:start + 40])
        catalog.update((row.image_id, row) for row in gallery_images(source, "streaming", filter_query=query))
    rows = []
    for image_id, metadata in expected.items():
        row = catalog.get(image_id)
        if row is None or (row.md5, row.sha256) != (metadata["md5"], metadata["sha256"]):
            raise ValueError(f"Оригинал {image_id} в контрольной выборке изменился или недоступен.")
        rows.append(replace(row, label=int(metadata["label"])))

    covered, inputs, _ = import_inputs(args, rows, encoder, saved["score_model"], source)
    if len(covered) != len(rows):
        raise ValueError(f"Пригодны только {len(covered)} из {len(rows)} изображений. Метрики не рассчитаны.")
    targets = torch.tensor([row.label for row in rows], dtype=torch.float32)
    ratings = torch.tensor([row.rating for row in rows])
    model = load_import_regressor(saved, encoder)
    if not isinstance(model, RatingImportHead) or model.image_rating is None:
        raise ValueError("Для сравнения нужна модель со встроенным визуальным классификатором rating.")
    scores = {
        "image_rating": import_scores(model, inputs, encoder.device),
        "gallery_rating": import_scores(model, inputs, encoder.device, ratings),
    }
    if "no_rating_model" in saved:
        no_rating = load_import_regressor({**saved, "model": saved["no_rating_model"], "image_rating": None}, encoder)
        scores["without_rating"] = import_scores(no_rating, inputs, encoder.device, torch.full_like(ratings, len(RATINGS) - 1))
    for mode, values in scores.items():
        if not torch.isfinite(values).all():
            raise ValueError(f"{mode}: прогнозы импорта должны быть конечными.")
    threshold = saved["threshold"]
    metrics = _signed_score_metrics if is_regression_checkpoint(saved) else validation_metrics
    band = saved.get("uncertainty_band")
    result = {
        "checkpoint": revision,
        "sample_sha256": hashlib.sha256(sample).hexdigest(),
        "sampled_at": next(iter(sampled_at)),
        "images": len(rows),
        "positives": int(targets.sum()),
        "threshold": threshold,
        "unavailable_variants": [] if "without_rating" in scores else ["without_rating"],
        "variants": {
            mode: {
                **metrics(values, targets, threshold),
                "at_budget": ranking_metrics(values, targets, tuple(args.budget or (50, 100))),
            }
            for mode, values in scores.items()
        },
    }
    if band is not None:
        result["uncertainty_band"] = band
        for mode, values in scores.items():
            variant = result["variants"][mode]
            variant.update(auto_metrics(values, targets, band))
            variant["by_rating"] = {}
            for code, name in enumerate(RATINGS):
                mask = ratings == code
                if mask.any():
                    variant["by_rating"][name] = {
                        "images": int(mask.sum()), **auto_metrics(values[mask], targets[mask], band),
                    }
    encoded = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.report.parent) as work:
        staged = Path(work) / "evaluation.json"
        staged.write_text(encoded, encoding="utf-8")
        staged.replace(args.report)
    print(encoded, end="", flush=True)
