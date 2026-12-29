import hashlib
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from io import BytesIO
from itertools import chain, combinations
from pathlib import Path
from time import monotonic

import torch
from torch.nn import functional as F

import arena_data
from import_model import (
    ENSEMBLE_SIZE,
    IMPORT_THRESHOLD,
    KERNEL_RIDGE_IMPORT,
    KIND,
    RATING_ENSEMBLE,
    RATINGS,
    RatingEnsemble,
    VisualImportMoE,
    VisualImportStack,
    default_arena_dataset,
    fit_ensemble_member,
    fit_rating_ensemble,
    fit_rating_member,
    image_rating_model,
    import_inputs,
    platt_cutoff,
    platt_probabilities,
    print_validation_metrics,
    read_import_dataset,
    tagged_validation_images,
    training_images,
    uncertainty_band,
    validation_artifact,
    validation_metrics,
    visual_ratings,
    visual_routes,
    write_report,
)
from import_rbf import KERNEL, RIDGE, fit_joint_rbf, prepare_joint_rbf
from model import atomic_save, checked_head_state
from train import (
    REPORT_TRAINING_LOSS,
    TRAINING_PHASH_MAX_BITS,
    grouped_folds,
    project_groups,
    release_backbones,
    report_training_loss,
    validate_distinct_paths,
)
from training_pool import parallel_training, training_workers

IMPORT_EPOCHS = 40
IMPORT_ENSEMBLE_WIDTHS = (32, 32)
IMPORT_LOSS_HALF_LIVES = (2000, 8000, 32000)
IMPORT_LOSS_MIN_WEIGHT = 0.0625
IMPORT_TRAIN_TAG_MULTIPLIER = 4
MAX_RBF_SUPPORTS = 65_536
def import_progress(text):
    print(f"MONLEARNER_PROGRESS\t{text}" if REPORT_TRAINING_LOSS else text, flush=True)


IMPORT_ROUTING = {"cluster_count": 4, "neighbors": 2, "temperature": 0.08}
IMPORT_STACK = {"signal_source": "mixture", "use_context": True}
IMPORT_STACK_WIDTHS = (4,)
CLUSTERS = IMPORT_ROUTING["cluster_count"]


def spherical_kmeans(features, seed):
    generator = torch.Generator().manual_seed(seed)
    best_quality = -float("inf")
    best_centers = None
    for _ in range(3):
        centers = [features[torch.randint(len(features), (), generator=generator)]]
        distance = (1 - features @ centers[0]).clamp_min(0)
        for _ in range(CLUSTERS - 1):
            probabilities = distance if distance.any() else torch.ones_like(distance)
            centers.append(features[torch.multinomial(probabilities, 1, generator=generator).item()])
            distance = torch.minimum(distance, (1 - features @ centers[-1]).clamp_min(0))
        centers = torch.stack(centers)
        previous = None
        for _ in range(60):
            labels = (features @ centers.T).argmax(dim=1)
            if previous is not None and torch.equal(previous, labels):
                break
            previous = labels
            sums = torch.zeros_like(centers).index_add_(0, labels, features)
            nonempty = sums.norm(dim=1) > 0
            centers[nonempty] = F.normalize(sums[nonempty], dim=1)
        quality = (features @ centers.T).max(dim=1).values.mean().item()
        if quality > best_quality:
            best_quality, best_centers = quality, centers
    return best_centers


def fit_experts(inputs, ratings, targets, args, device, stage, *, label_balance=0.0):
    features = inputs[:, :-2]
    dim = features.shape[1]
    center = features.mean(dim=0)
    normalized = F.normalize(features - center, dim=1)
    centroids = spherical_kmeans(normalized, args.seed)
    model = VisualImportMoE(dim, args.hidden_widths, **IMPORT_ROUTING)
    model.center.copy_(center)
    model.centroids.copy_(centroids)
    similarities = normalized @ centroids.T
    routes, weights = visual_routes(similarities, model.neighbors, model.temperature)
    for expert in range(CLUSTERS):
        indices, ranks = (routes == expert).nonzero(as_tuple=True)
        importance = weights[indices, ranks]
        if not len(indices):
            # Coincident centroids can leave an expert without assignments.
            indices = similarities[:, expert].topk(max(1, len(inputs) // CLUSTERS)).indices
            importance = torch.ones(len(indices))
        local_ratings = ratings[indices]
        local_targets = targets[indices]
        prior_shift = None
        if label_balance:
            class_mass = torch.bincount(local_targets.long(), weights=importance, minlength=2)
            if (class_mass > 0).all():
                factors = (class_mass / class_mass.sum()).pow(-label_balance)
                importance = importance * factors[local_targets.long()]
                prior_shift = (factors[1] / factors[0]).log()
        member, _ = fit_rating_member(
            (inputs[indices], local_ratings, local_targets), dim, args.hidden_widths, args.epochs,
            args.seed + expert, device, args.lr, f"{stage} · Эксперт {expert + 1}/{CLUSTERS}" if stage else None,
            weights=importance / importance.mean(),
        )
        if prior_shift is not None:
            with torch.no_grad():
                # Restore the original class prior after training with reweighted labels.
                member.head[-1].bias.sub_(prior_shift.to(device))
        if not (local_ratings == len(RATINGS) - 1).any():
            with torch.no_grad():
                member.rating.weight[-1].zero_()
                member.head[0].weight[:, dim + 2 + len(RATINGS) - 1].zero_()
        model.members[expert] = member
    return model.eval().to(device)


def fit_stack(inputs, ratings, targets, scores, args, device, stage, *, hidden_widths=IMPORT_STACK_WIDTHS):
    torch.manual_seed(args.seed)
    model = VisualImportStack(inputs.shape[1] - 2, CLUSTERS, **IMPORT_STACK, hidden_widths=hidden_widths).to(device)
    features = model.features(scores.unsqueeze(1), inputs, ratings)
    generator = torch.Generator().manual_seed(args.seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, fused=device.type == "cpu")
    for epoch in range(1, args.epochs + 1):
        loss_sum = torch.zeros((), device=device) if REPORT_TRAINING_LOSS else None
        for batch in torch.randperm(len(features), generator=generator).split(32):
            optimizer.zero_grad(set_to_none=True)
            logits = model.head(features[batch].to(device)).squeeze(1)
            loss = F.binary_cross_entropy_with_logits(logits, targets[batch].to(device))
            loss.backward()
            optimizer.step()
            if loss_sum is not None:
                loss_sum.add_(loss.detach(), alpha=len(batch))
        if loss_sum is not None:
            report_training_loss(f"{stage} · Итоговая MLP", "BCE", epoch, loss_sum.item() / len(features), args.epochs)
    if not (ratings == len(RATINGS) - 1).any():
        with torch.no_grad():
            model.head[0].weight[:, -1].zero_()
    return model.eval()


@torch.inference_mode()
def stack_scores(model, scores, inputs, ratings, device):
    return torch.cat([
        model(score.to(device).unsqueeze(1), batch.to(device), codes.to(device)).sigmoid().squeeze(1).cpu()
        for score, batch, codes in zip(scores.split(256), inputs.split(256), ratings.split(256), strict=True)
    ])


def nested_exclusions(folds, total):
    """Cover each outer/inner fold pair with an expert fit that sees neither fold."""
    pairs = set(combinations(range(len(folds)), 2))
    if any(total - len(folds[left]) - len(folds[right]) < CLUSTERS for left, right in pairs):
        return {}
    candidates = {
        triple: set(combinations(triple, 2))
        for triple in combinations(range(len(folds)), 3)
        if total - sum(len(folds[index]) for index in triple) >= CLUSTERS
    }
    used = [0] * len(folds)
    exclusions = {}
    while candidates and pairs:
        triple = min(candidates, key=lambda group: (
            -len(candidates[group] & pairs), sum(used[index] for index in group), group,
        ))
        overlap = candidates.pop(triple) & pairs
        if not overlap:
            break
        for pair in overlap:
            exclusions[pair] = triple
        pairs -= overlap
        for index in triple:
            used[index] += 1
    exclusions.update((pair, pair) for pair in pairs)
    return exclusions


def import_loss_weights(rows, *, age_decay=True, train_tag_multiplier=IMPORT_TRAIN_TAG_MULTIPLIER):
    weights = torch.ones((len(rows), len(IMPORT_LOSS_HALF_LIVES)), dtype=torch.float32)
    if age_decay:
        # Legacy snapshots only have gallery-local IDs, so rank each gallery separately as a fallback.
        by_gallery = any(row.ingested_at is None for row in rows)
        groups = {}
        for index, row in enumerate(rows):
            groups.setdefault(row.gallery if by_gallery else None, []).append(index)
        half_lives = torch.tensor(IMPORT_LOSS_HALF_LIVES, dtype=torch.float32)
        for indices in groups.values():
            indices.sort(key=lambda index: (
                None if by_gallery else rows[index].ingested_at, rows[index].image_id, rows[index].gallery,
            ), reverse=True)
            ages = torch.arange(len(indices), dtype=torch.float32)
            weights[indices] = torch.exp2(-ages[:, None] / half_lives).clamp_min(IMPORT_LOSS_MIN_WEIGHT)
    tagged = torch.tensor([row.has_train_tag is True or row.has_train_import_tag is True for row in rows], dtype=torch.bool)
    weights[tagged] *= train_tag_multiplier
    return weights


def fit_import_ensemble(inputs, ratings, targets, weights, args, device, stage):
    return fit_rating_ensemble(
        inputs, ratings, targets, inputs.shape[1] - 2,
        args.hidden_widths, args.epochs, args.seed, device, args.lr,
        stage=stage, weights=weights, batch_size=args.batch_size,
    )


def train_import_member(data, partition, indices, member, stage, args, device):
    inputs, ratings, targets, weights = (tensor[indices] for tensor in data)
    model, epochs = fit_ensemble_member(
        (inputs, ratings, targets), inputs.shape[1] - 2,
        args.hidden_widths, args.epochs, args.seed, device, args.lr,
        index=member, stage=stage, weights=weights, batch_size=args.batch_size,
    )
    # Serialize owned weights instead of sharing the worker's tensor storage.
    buffer = BytesIO()
    torch.save(model.cpu().state_dict(), buffer)
    return partition, member, epochs, buffer.getvalue()


def train_import_ensembles(data, folds, args, device, workers):
    partitions = [list(chain.from_iterable(folds[:index] + folds[index + 1:])) for index in range(len(folds))]
    stages = [f"OOF, фолд {index + 1}/{len(folds)}" for index in range(len(folds))]
    for stage, train, valid in zip(stages, partitions, folds, strict=True):
        print(f"{stage} · обучение {len(train)} · проверка {len(valid)}", flush=True)
    final = len(folds)
    partitions.append(slice(None))
    stages.append("Итоговая модель")
    if workers <= 1:
        for partition, (indices, stage) in enumerate(zip(partitions, stages, strict=True)):
            model, epochs = fit_import_ensemble(*(tensor[indices] for tensor in data), args, device, stage)
            yield partition, model, epochs
            del model
        return

    print(f"Metal · до {workers} MLP одновременно", flush=True)
    jobs = [
        (partition, partitions[partition], member, stages[partition], args, device)
        for partition in (final, *range(final))
        for member in range(ENSEMBLE_SIZE)
    ]
    results = {}
    for partition, member, epochs, state in parallel_training(data, train_import_member, jobs, workers):
        members = results.setdefault(partition, {})
        members[member] = epochs, state
        if len(members) == ENSEMBLE_SIZE:
            model = RatingEnsemble(data[0].shape[1] - 2, args.hidden_widths)
            epoch_counts = []
            for index, network in enumerate(model.members):
                member_epochs, weights = members[index]
                network.load_state_dict(torch.load(BytesIO(weights), weights_only=True, map_location="cpu"))
                epoch_counts.append(member_epochs)
            del results[partition]
            yield partition, model.eval(), epoch_counts
            del model, network


def split_import_datasets(rows, calibration_rows, tagged_rows=(), *, directory=None):
    return partition_import_datasets(rows, calibration_rows, tagged_rows, directory=directory)[:3]


def partition_import_datasets(rows, calibration_rows, tagged_rows, *, directory, bridges=()):
    combined = [*rows, *calibration_rows, *tagged_rows]
    tagged_start = len(rows) + len(calibration_rows)
    validation_md5s = {row.md5 for i, row in enumerate(combined) if i >= tagged_start or row.has_validation_tag}
    combined.extend(bridges)
    components = arena_data.training_components(combined, directory)
    held_out = {components[md5] for md5 in validation_md5s}
    excluded = held_out | {components[row.md5] for row in calibration_rows}
    train = [row for row in rows if components[row.md5] not in excluded]
    calibration = [row for row in calibration_rows if components[row.md5] not in held_out]
    validation = [replace(row, has_validation_tag=True) for row in rows if row.md5 in validation_md5s]
    return train, calibration, validation, components


@torch.inference_mode()
def ensemble_logits(model, inputs, ratings, device):
    logits = torch.cat([
        model.mean_logits(batch.to(device), codes.to(device)).squeeze(1).cpu().double()
        for batch, codes in zip(inputs.split(256), ratings.split(256), strict=True)
    ])
    if not torch.isfinite(logits).all():
        raise ValueError("В прогнозах модели импорта есть NaN или Inf.")
    return logits


def fit_import_platt(logits, targets):
    logits, targets = logits.double(), targets.double()
    if not torch.isfinite(logits).all() or not 0 < targets.sum() < len(targets):
        raise ValueError("Для Platt нужны конечные прогнозы и оба решения об импорте.")
    center = logits.mean()
    scale = logits.std(unbiased=False)
    prior = float(targets.mean())
    base = float(targets.mean().logit())
    if scale == 0:
        return {"kind": "platt", "slope": 1.0, "bias": base - float(center)}
    x = (logits - center) / scale

    def profile(slope):
        scaled = x * slope
        low, high = base - float(scaled.max()), base - float(scaled.min())
        for _ in range(45):
            bias = (low + high) / 2
            if float((scaled + bias).sigmoid().mean()) < prior:
                low = bias
            else:
                high = bias
        bias = (low + high) / 2
        # A small penalty keeps the fit finite even when the calibration examples separate perfectly.
        gradient = float((x * ((scaled + bias).sigmoid() - targets)).mean()) + 1e-6 * slope
        return gradient, bias

    lower, upper = 1e-4, 1.0
    if profile(lower)[0] < 0:
        while profile(upper)[0] < 0:
            upper *= 2
        for _ in range(45):
            middle = (lower + upper) / 2
            if profile(middle)[0] < 0:
                lower = middle
            else:
                upper = middle
    slope = float(lower / scale)
    return {"kind": "platt", "slope": slope, "bias": profile(lower)[1] - slope * float(center)}


def choose_import_threshold(scores, targets, *, default_cutoff=IMPORT_THRESHOLD, fallback_bounds=(1., 0.)):
    """Maximize balanced accuracy on held-out predictions, keeping score ties intact."""
    positives = targets.double().sum()
    negatives = len(targets) - positives
    if not (positives > 0 and negatives > 0) or not torch.isfinite(scores).all():
        raise ValueError("Для подбора порога нужны конечные прогнозы и оба класса.")
    order = scores.argsort(descending=True)
    ordered = scores[order].double()
    ends = (ordered[:-1] > ordered[1:]).nonzero().flatten()
    tp = targets[order].double().cumsum(0)[ends]
    fp = ends + 1 - tp
    quality = tp * negatives - fp * positives
    # Preserve the same classification anywhere between the two distinct scores.
    cutoffs = (ordered[ends] + ordered[ends + 1]) / 2
    cutoffs = torch.maximum(cutoffs, torch.nextafter(ordered[ends + 1], ordered[ends]))
    if not len(ends) or quality.max() <= 0:
        # A constant prediction scores 50%. The default cutoff may do worse
        # when the ranking is reversed. At the upper bound exact maxima remain positive.
        extra = ordered.new_tensor([default_cutoff, *fallback_bounds])
        predicted = scores.double()[:, None] >= extra
        extra_tp = predicted[targets == 1].sum(0)
        extra_fp = predicted[targets == 0].sum(0)
        quality = torch.cat((quality, extra_tp * negatives - extra_fp * positives))
        cutoffs = torch.cat((cutoffs, extra))
    best = cutoffs[quality == quality.max()]
    return float(best[(best - default_cutoff).abs().argmin()])


@dataclass(frozen=True)
class ImportTrainingPaths:
    items: Path
    matches: Path
    dataset: Path | None


def validate_import_training_paths(args, *, regression, bootstrap=False, offline=False):
    default_dir = Path(__file__).resolve().parent.parent / ".monlearner"
    directory = getattr(args, "arena_dir", None) or default_dir
    items = getattr(args, "arena_items", None) or directory / arena_data.ARENA_ITEMS_FILENAME
    matches = getattr(args, "arena_matches", None) or items.parent / arena_data.ARENA_MATCHES_FILENAME
    dataset = getattr(args, "dataset", None)
    if regression and offline and dataset is None:
        dataset = default_arena_dataset(items.parent)
    paths = [
        items, matches, items.parent / "arena.lock", items.parent / "sfw.json",
        arena_data.arena_lock_path(items), arena_data.arena_lock_path(matches),
        items.parent / arena_data.ARENA_META_FILENAME, items.parent / arena_data.ARENA_VALIDATION_FILENAME,
        items.parent / arena_data.ARENA_VARIANTS_FILENAME, items.parent / arena_data.ARENA_VARIANT_GROUPS_FILENAME,
        getattr(args, "checkpoint", None), getattr(args, "rating_checkpoint", None),
    ]
    if bootstrap:
        paths.extend((args.bootstrap_output or directory / arena_data.ARENA_BOOTSTRAP_FILENAME, dataset))
    else:
        report = getattr(args, "report", None)
        paths.extend((getattr(args, "output", None), report))
        if not regression:
            paths.append(args.calibration_dataset)
        # Offline training can refresh the standard report it just read.
        standard = (items.parent if regression else default_dir) / "import-validation.csv"
        if dataset and not (report and dataset.resolve() == report.resolve() == standard.resolve()):
            paths.append(dataset)
    validate_distinct_paths(*(path for path in paths if path is not None))
    return ImportTrainingPaths(items, matches, dataset)


def _arena_ratings_locked(items_path, matches_path, mode, prior_std=None):
    """The caller holds arena.lock from the first read through checkpoint publication."""
    if not items_path.is_file():
        raise ValueError(f"CSV изображений Арены не найден: {items_path}.")
    items, matches, meta = arena_data.read_arena_records(items_path, matches_path)
    meta = meta or {}
    persist = mode != "none"
    if not persist:
        mode = meta.get("rating_mode", "bt-map")
    if prior_std is None:
        prior_std = meta.get("prior_std", arena_data.BT_PRIOR_STD)
    group_prior_std = meta.get("group_prior_std", arena_data.BT_GROUP_PRIOR_STD)
    scale = None
    if items and (persist or matches):
        variants = arena_data.read_arena_variant_inputs(items_path.parent, mode, group_prior_std)
        items, scale = arena_data.recompute_arena_ratings(
            items, matches, mode=mode, prior_std=prior_std, group_prior_std=group_prior_std,
            **variants,
        )
        if persist:
            arena_data.write_arena_checkpoint(
                items_path, matches_path, items, matches, mode=mode, prior_std=prior_std, group_prior_std=group_prior_std,
            )
    return dict(items=items, matches=matches, elo_scale=scale, rating_mode=mode,
                prior_std=prior_std, group_prior_std=group_prior_std)


def recompute_arena_files(directory, mode, prior_std=arena_data.BT_PRIOR_STD):
    with arena_data.arena_lock(directory / "arena"):
        snapshot = _arena_ratings_locked(
            directory / arena_data.ARENA_ITEMS_FILENAME, directory / arena_data.ARENA_MATCHES_FILENAME, mode, prior_std,
        )
    items, scale = snapshot["items"], snapshot["elo_scale"]
    if not items:
        raise ValueError("Для пересчёта нужны изображения Арены.")
    active = sum(item.matches for item in items) // 2
    import_progress(f"Арена · {mode} · {len(items)} изображений · {active} активных матчей · медиана Elo {scale['center']:.1f}")
    return scale


def import_training_architecture(args, *, has_xy):
    if not getattr(args, "architecture_explicit", True):
        return "regressor"
    architecture = getattr(args, "architecture", "mlp" if has_xy else "regressor")
    if not has_xy and architecture != "regressor":
        raise ValueError("Для --architecture mlp или rbf укажите --checkpoint с головой X/Y.")
    return architecture


def train_import(args, encoder, score_model, source, *, rows=None, full_validation=False, _paths=None):
    if getattr(args, "no_xy", False):
        score_model = None
    architecture = import_training_architecture(args, has_xy=score_model is not None)
    paths = _paths or validate_import_training_paths(args, regression=architecture == "regressor", offline=source is None)
    if architecture == "regressor":
        from import_regressor import regressor_weights, train_import_regressor

        regressor_weights(args)
        directory = paths.items.parent
        mode = getattr(args, "recompute_arena", "none")
        with arena_data.arena_lock(directory / "arena", shared=mode == "none"):
            validation_samples = arena_data.read_arena_validation(directory / arena_data.ARENA_VALIDATION_FILENAME)
            snapshot = _arena_ratings_locked(paths.items, paths.matches, mode)
        return train_import_regressor(
            args, encoder, score_model, source, **snapshot, validation_samples=validation_samples, _paths=paths,
        )
    joint_rbf = architecture == "rbf"
    if joint_rbf and score_model.get('backbone') != 'fusion-v03':
        raise ValueError('Совместная RBF для v0.5 требует энкодер fusion-v03 (768 + 1024).')
    import_progress('Чтение разметки')
    calibration_sha256 = hashlib.sha256(args.calibration_dataset.read_bytes()).hexdigest()
    calibration_rows = read_import_dataset(args.calibration_dataset)
    if hashlib.sha256(args.calibration_dataset.read_bytes()).hexdigest() != calibration_sha256:
        raise ValueError("Датасет калибровки изменился при чтении.")
    tagged_rows = ()
    if rows is None:
        rows = training_images(source)
        tagged_rows = tagged_validation_images(source)
    rows, calibration_rows, validation_rows, components = partition_import_datasets(
        rows, calibration_rows, tagged_rows, directory=paths.items.parent,
    )
    if joint_rbf and len(rows) > MAX_RBF_SUPPORTS:
        raise ValueError(f"Совместная RBF поддерживает не более {MAX_RBF_SUPPORTS} опор (сейчас {len(rows)}).")
    if not 0 < sum(row.label for row in calibration_rows) < len(calibration_rows):
        raise ValueError("Для калибровки Platt нужны решения обоих классов вне meta:validation.")
    classifier = torch.load(args.rating_checkpoint, map_location="cpu", weights_only=True)
    device = encoder.device
    rating_head = image_rating_model(classifier, encoder.signature, encoder.spec.token_dim).to(device)
    print(f"Отложенная выборка meta:validation · {len(validation_rows)} размеченных изображений", flush=True)
    positive = sum(row.label for row in rows)
    print(f"Разметка для обучения · импорт {positive} · оставить {len(rows) - positive}", flush=True)
    if not 0 < positive < len(rows):
        raise ValueError("Для обучения нужны изображения обоих классов.")
    import_progress('Подготовка эмбеддингов и X/Y для обучения')
    rows, inputs, coordinates = import_inputs(args, rows, encoder, score_model, source, use_oof_xy=True)
    targets = torch.tensor([row.label for row in rows], dtype=torch.float32)
    if not 0 < targets.sum().item() < len(targets):
        raise ValueError("Для обучения нужны эмбеддинги изображений обоих классов.")
    age_decay = not getattr(args, "no_age_decay", False)
    train_tag_multiplier = args.train_tag_multiplier
    weights = None if joint_rbf else import_loss_weights(rows, age_decay=age_decay, train_tag_multiplier=train_tag_multiplier)
    import_progress('Подготовка выборки Platt')
    available_calibration, calibration_inputs, _ = import_inputs(
        args, calibration_rows, encoder, score_model, source, use_oof_xy=True,
    )
    if len(available_calibration) != len(calibration_rows):
        raise ValueError(f"Эмбеддинги для Platt доступны у {len(available_calibration)} из {len(calibration_rows)} картинок.")
    calibration_targets = torch.tensor([row.label for row in available_calibration], dtype=torch.float64)
    ratings = torch.tensor([row.rating for row in rows])

    if validation_rows:
        import_progress('Подготовка отложенной проверки')
        covered, validation_inputs, validation_xy = import_inputs(
            args, validation_rows, encoder, score_model, source, use_oof_xy=True,
        )
        if len(covered) != len(validation_rows):
            raise ValueError(f"Эмбеддинги для meta:validation доступны у {len(covered)} из {len(validation_rows)} картинок.")
    release_backbones(encoder)
    visual = visual_ratings(rating_head, inputs, device)
    calibration_visual = visual_ratings(rating_head, calibration_inputs, device)
    if validation_rows:
        validation_visual = visual_ratings(rating_head, validation_inputs, device)
    del rating_head

    if joint_rbf:
        print(f'Совместная полная RBF · γ={KERNEL["gamma"]} · λ={RIDGE} · {len(rows)} опор', flush=True)
    else:
        widths = " → ".join(map(str, args.hidden_widths))
        print(f"Ансамбль из {ENSEMBLE_SIZE} MLP {widths} · {args.epochs} эпох · BCE", flush=True)
    folds = []
    tune_threshold = joint_rbf or getattr(args, "tune_threshold", False)
    if full_validation or tune_threshold:
        folds = [list(chain.from_iterable(fold)) for fold in grouped_folds(project_groups(rows, components), args.seed)]
        if not folds:
            message = "Для OOF-проверки нужны как минимум две разные группы картинок."
            if tune_threshold:
                raise ValueError(message)
            print(message, flush=True)

    raw_logit_threshold = 0.0
    raw_threshold = IMPORT_THRESHOLD
    oof_logits = torch.empty_like(targets, dtype=torch.float64)
    oof_tag_logits = torch.empty_like(oof_logits)
    fold_numbers = [None] * len(rows)
    def rbf_models():
        prepared = prepare_joint_rbf(inputs, ratings, import_progress)
        for outer in range(len(folds) + 1):
            train = list(chain.from_iterable(fold for i, fold in enumerate(folds) if i != outer)) if outer < len(folds) else slice(None)
            stage = f'OOF {outer + 1}/{len(folds)}' if outer < len(folds) else 'Итоговая RBF'
            started = monotonic()
            count = len(inputs) if outer == len(folds) else len(train)
            import_progress(f'▶ {stage} · {count:,} примеров')
            fitted = fit_joint_rbf(inputs, ratings, targets, lambda text, stage=stage: import_progress(f'{stage} · {text}'),
                                   prepared=prepared, indices=None if outer == len(folds) else train)
            import_progress(f'✓ {stage} · {monotonic() - started:.1f} с')
            yield outer, fitted, None
            del fitted

    workers = 1 if joint_rbf else training_workers(device, (len(folds) + 1) * ENSEMBLE_SIZE)
    import_progress(f'Обучение · {len(rows):,} примеров · {len(folds)} OOF-фолдов · '
                    f'{workers} процессов · {"CPU (RBF)" if joint_rbf else device}')
    models = rbf_models() if joint_rbf else train_import_ensembles((inputs, ratings, targets, weights), folds, args, device, workers)
    started = monotonic()
    completed = 0
    for outer, model, epochs in models:
        if outer == len(folds):
            final_model, member_epochs = model, epochs
            continue
        valid = folds[outer]
        label = f"OOF, фолд {outer + 1}/{len(folds)}"
        model.to(device)
        oof_logits[valid] = ensemble_logits(model, inputs[valid], visual[valid], device)
        oof_tag_logits[valid] = ensemble_logits(model, inputs[valid], ratings[valid], device)
        del model
        if not tune_threshold:
            print_validation_metrics(
                label, validation_metrics(oof_logits[valid].sigmoid(), targets[valid], raw_threshold), raw_threshold,
            )
        for item in valid:
            fold_numbers[item] = outer + 1
        completed += 1
        import_progress(f'✓ OOF {completed}/{len(folds)} · фолд {outer + 1} · '
                        f'{len(valid):,} прогнозов · прошло {monotonic() - started:.1f} с')

    if tune_threshold:
        # Optimize in logit space to avoid float64 sigmoid saturation (>= 36.8 -> 1.0)
        # before transforming to the Platt probability scale.
        bounds = (float(oof_logits.max().item()) + 1.0, float(oof_logits.min().item()) - 1.0)
        raw_logit_threshold = choose_import_threshold(
            oof_logits, targets, default_cutoff=0.0, fallback_bounds=bounds,
        )
        raw_threshold = float(torch.tensor(raw_logit_threshold, dtype=torch.float64).sigmoid())
        print(f"Подбор порога по OOF · balanced accuracy · сырой порог {raw_threshold:.10g}", flush=True)

    import_progress('Калибровка Platt и оценка качества')
    model = final_model.to(device)
    calibration_logits = ensemble_logits(model, calibration_inputs, calibration_visual, device)
    calibration = fit_import_platt(calibration_logits, calibration_targets)
    calibration.update(images=len(calibration_rows), dataset_sha256=calibration_sha256)
    threshold = float(platt_probabilities(torch.tensor([raw_logit_threshold], dtype=torch.float64), calibration)[0])
    print(f"Калибровка Platt · {len(calibration_rows)} изображений · порог {threshold:.6f}", flush=True)
    train_scores = platt_probabilities(ensemble_logits(model, inputs, visual, device), calibration)
    train_tag = platt_probabilities(ensemble_logits(model, inputs, ratings, device), calibration)
    evaluated = bool(folds)
    raw_oof, raw_tag = (oof_logits.sigmoid(), oof_tag_logits.sigmoid()) if evaluated else (None, None)
    raw_logit_band = uncertainty_band(oof_logits, targets, raw_logit_threshold) if evaluated else None
    band = [
        float(platt_probabilities(torch.tensor([limit], dtype=torch.float64), calibration)[0])
        for limit in raw_logit_band
    ] if raw_logit_band is not None else None
    # For Kernel Ridge, raw outputs are regression scores rather than log-odds;
    # evaluate OOF probability metrics on calibrated Platt probabilities.
    oof_scores = platt_probabilities(oof_logits, calibration) if evaluated else train_scores
    oof_tag = platt_probabilities(oof_tag_logits, calibration) if evaluated else train_tag
    oof_metric_scores = (oof_scores, oof_tag, threshold) if joint_rbf else (raw_oof, raw_tag, raw_threshold)
    metrics = {
        "train": validation_metrics(train_scores, targets, threshold),
        "oof": validation_metrics(oof_metric_scores[0], targets, oof_metric_scores[2]) if evaluated else None,
        "tag_train": validation_metrics(train_tag, targets, threshold),
        "tag_oof": validation_metrics(oof_metric_scores[1], targets, oof_metric_scores[2]) if evaluated else None,
    }
    if validation_rows:
        validation_targets = torch.tensor([row.label for row in validation_rows], dtype=torch.float32)
        validation_ratings = torch.tensor([row.rating for row in validation_rows])
        valid_scores = platt_probabilities(ensemble_logits(model, validation_inputs, validation_visual, device), calibration)
        valid_tag = platt_probabilities(ensemble_logits(model, validation_inputs, validation_ratings, device), calibration)
        metrics["validation"] = validation_metrics(valid_scores, validation_targets, threshold)
        metrics["tag_validation"] = validation_metrics(valid_tag, validation_targets, threshold)
    else:
        valid_scores, valid_tag, validation_xy = oof_scores[:0], oof_tag[:0], coordinates[:0]
    import_progress('Запись чекпойнта и отчёта')
    state = checked_head_state(model.cpu().state_dict())
    model_fields = (
        "head", "encoder", "backbone", "image_size", "axes", "blocks", "head_kind", "architecture_version",
        "hidden_width", "hidden_depth", "hidden_widths", "dropout",
    )
    checkpoint = {
        "kind": KIND,
        "import_architecture": KERNEL_RIDGE_IMPORT if joint_rbf else RATING_ENSEMBLE,
        "model": state,
        **({"kernel": {**KERNEL, "prior": model.prior}, "regularization": RIDGE} if joint_rbf else {
        "hidden_widths": list(args.hidden_widths),
        "epochs": args.epochs,
        "ensemble_epochs": member_epochs,
        "ensemble_seeds": list(range(args.seed, args.seed + ENSEMBLE_SIZE)),
        "learning_rate": args.lr,
        "batch_size": args.batch_size,
        "loss": {
            "kind": "bce_with_logits",
            "image_age_weight": {
                "enabled": age_decay,
                "half_lives": list(IMPORT_LOSS_HALF_LIVES) if age_decay else [],
                "minimum": IMPORT_LOSS_MIN_WEIGHT if age_decay else 1.0,
            },
            "meta_train_multiplier": train_tag_multiplier,
            "meta_train_tags": ["meta:train", "meta:train_import"],
        },
        }),
        "image_rating": classifier,
        "score_model": {key: score_model[key] for key in model_fields if key in score_model},
        "threshold": threshold,
        "threshold_selection": {
            "kind": "oof_balanced_accuracy" if tune_threshold else "fixed",
            "raw_threshold": raw_threshold,
        },
        "calibration": calibration,
        "calibration_samples": [(row.md5, row.phash) for row in calibration_rows],
        "xy_checkpoint_sha256": args.xy_checkpoint_sha256,
        "trained_at": datetime.now(UTC).isoformat(),
        "training_samples": [(row.md5, row.phash) for row in rows],
        "xy_training_md5s": list(score_model.get("oof_predictions") or {}),
        "xy_training_samples": score_model.get("xy_training_samples") or [
            (md5, "") for md5 in (score_model.get("oof_predictions") or {})
        ],
        "uncertainty_band": band,
        "metrics": metrics,
        "oof_predictions": dict(zip((row.md5 for row in rows), oof_scores.tolist(), strict=True)) if evaluated else {},
        "train_images": len(rows),
        "validation_images": len(validation_rows),
        "validation_samples": [(row.md5, row.phash) for row in validation_rows],
        "evaluation": {
            "oof_images": len(rows) if evaluated else 0,
            "oof_folds": len(folds) if evaluated else 0,
            "oof_workers": workers if evaluated else 0,
            "training_workers": workers,
            "oof_epochs": args.epochs if evaluated and not joint_rbf else None,
            "oof_metrics_scale": ("calibrated" if joint_rbf else "before_platt") if evaluated else None,
            "oof_threshold_tuned_on_same_predictions": tune_threshold,
            "phash_max_bits": TRAINING_PHASH_MAX_BITS,
        },
    }
    with validation_artifact(
        args, write_report, [*rows, *validation_rows], torch.cat((oof_scores, valid_scores)),
        torch.cat((coordinates, validation_xy)), threshold,
        train_scores=torch.cat((train_scores, valid_scores)), fold_numbers=fold_numbers + [None] * len(validation_rows),
        validation={"uncertainty": band}, tag_scores=torch.cat((oof_tag, valid_tag)),
    ) as revision:
        checkpoint["validation_report_sha256"] = revision
        atomic_save(checkpoint, args.output)
    for name, result in metrics.items():
        if result is not None and not name.startswith('tag_'):
            if REPORT_TRAINING_LOSS:
                ap, balanced = result["average_precision"], result["balanced_accuracy"]
                ap_text = "н/д" if ap is None else f"{ap:.4f}"
                balanced_text = "н/д" if balanced is None else f"{balanced:.1%}"
                print(f"{name} · AP {ap_text} · balanced accuracy {balanced_text}", flush=True)
            else:
                print_validation_metrics(name, result, raw_threshold if (name.endswith("oof") and not joint_rbf) else threshold)
    if not REPORT_TRAINING_LOSS:
        print(f"Чекпойнт модели импорта · {args.output}", flush=True)
