import csv
import tempfile
from datetime import UTC, datetime
from itertools import chain
from pathlib import Path

import torch
from torch import nn

from arena_data import (
    ARENA_BOOTSTRAP_FILENAME,
    ARENA_ITEMS_FILENAME,
    ARENA_MATCHES_FILENAME,
    ARENA_META_FILENAME,
    ARENA_VALIDATION_FILENAME,
    ELO_BOOTSTRAP_SCALE,
    ELO_CENTER,
    ArenaItem,
    arena_image_metadata,
    bootstrap_publication,
    write_arena_validation,
)
from import_model import (
    IMPORT_BATCH_SIZE,
    IMPORT_DATASET_FIELDS,
    IMPORT_THRESHOLD,
    RATINGS,
    ImportImage,
    RatingImportHead,
    default_import_dataset,
    image_rating_model,
    import_features,
    import_inputs,
    ingestion_time,
    tagged_validation_images,
    training_images,
    validation_metrics,
)
from import_training import partition_import_datasets
from train import REPORT_TRAINING_LOSS, grouped_folds, project_groups, report_training_loss
from training_pool import tensor_loader

BOOTSTRAP_KIND = "arena-bootstrap-v1"
DEFAULT_BOOTSTRAP_WIDTHS = (8,)
DEFAULT_BOOTSTRAP_DROPOUT = 0.25
DEFAULT_BOOTSTRAP_WEIGHT_DECAY = 1e-2
DEFAULT_BOOTSTRAP_EPOCHS = 25
DEFAULT_BOOTSTRAP_LR = 3e-4
DEFAULT_BOOTSTRAP_CLIP_Z = 3.5
DEFAULT_DIRECTORY = Path(__file__).resolve().parent.parent / ".monlearner"


class TinyBootstrapHead(RatingImportHead):
    def __init__(self, feature_dim, hidden_widths=DEFAULT_BOOTSTRAP_WIDTHS, dropout=DEFAULT_BOOTSTRAP_DROPOUT):
        super().__init__()
        self.norm = nn.LayerNorm(feature_dim + 2, elementwise_affine=False)
        self.rating = nn.Embedding(len(RATINGS), 4)
        input_width = feature_dim + 2 + len(RATINGS) + 4
        layers = []
        for width in hidden_widths:
            layers.extend((nn.Linear(input_width, width), nn.GELU(), nn.Dropout(dropout)))
            input_width = width
        layers.append(nn.Linear(input_width, 1))
        self.head = nn.Sequential(*layers)

    def mean_logits(self, inputs, ratings=None):
        ratings = self.rating_codes(inputs, ratings)
        codes = nn.functional.one_hot(ratings, len(RATINGS)).to(inputs.dtype)
        return self.head(torch.cat((self.norm(inputs), codes, self.rating(ratings)), dim=1))

    def forward(self, inputs, ratings=None):
        return self.mean_logits(inputs, ratings).sigmoid()


def logits_to_init_elo(
    logits, mean, std, *, center=ELO_CENTER, scale=ELO_BOOTSTRAP_SCALE, clip_z=DEFAULT_BOOTSTRAP_CLIP_Z,
):
    if std < 1e-8:
        return torch.full_like(logits, center)
    return center + scale * ((logits - mean) / std).clamp(-clip_z, clip_z)


def load_bootstrap_model(saved, encoder):
    if saved.get("kind") != BOOTSTRAP_KIND:
        raise ValueError("Укажите чекпойнт начальной модели арены.")
    feature_dim = encoder.spec.token_dim
    head = TinyBootstrapHead(feature_dim, saved["hidden_widths"], saved["dropout"])
    head.load_state_dict(saved["model"])
    head.image_rating = image_rating_model(saved["image_rating"], encoder.signature, feature_dim)
    return head.eval().to(encoder.device), saved


@torch.inference_mode()
def _bootstrap_logits(head, inputs, device, ratings=None):
    logits = []
    for start in range(0, len(inputs), 256):
        batch = inputs[start:start + 256].to(device)
        codes = ratings[start:start + 256].to(device) if ratings is not None else None
        logits.append(head.mean_logits(batch, codes).squeeze(1).cpu().double())
    return torch.cat(logits)


@torch.inference_mode()
def predict_bootstrap_elo(saved, encoder, embeddings, xy_normalized, ratings=None) -> tuple[list[float], list[float]]:
    if not len(embeddings):
        return [], []
    head, saved = load_bootstrap_model(saved, encoder)
    inputs = import_features(embeddings.float(), xy_normalized.to(embeddings.device).float())
    if ratings is not None:
        ratings = torch.as_tensor(ratings, dtype=torch.long)
    logits = _bootstrap_logits(head, inputs, encoder.device, ratings)
    elos = logits_to_init_elo(logits, saved["logit_mean"], saved["logit_std"],
                              center=saved["elo_center"], scale=saved["elo_scale"], clip_z=saved["clip_z"])
    return logits.tolist(), elos.tolist()


def _fit_bootstrap(inputs, ratings, targets, device, stage, *, hidden_widths, dropout, epochs, lr, weight_decay,
                   batch_size, seed):
    torch.manual_seed(seed)
    head = TinyBootstrapHead(inputs.shape[1] - 2, hidden_widths, dropout).to(device)
    loader = tensor_loader(
        inputs, ratings, targets, batch_size=batch_size, shuffle=True, generator=torch.Generator().manual_seed(seed),
    )
    optimizer = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.BCEWithLogitsLoss()
    for epoch in range(1, epochs + 1):
        loss_sum = torch.zeros((), device=device) if REPORT_TRAINING_LOSS else None
        for batch, codes, labels in loader:
            optimizer.zero_grad(set_to_none=True)
            logits = head.mean_logits(batch.to(device), codes.to(device)).squeeze(1)
            loss = criterion(logits, labels.to(device))
            loss.backward()
            optimizer.step()
            if loss_sum is not None:
                loss_sum.add_(loss.detach(), alpha=len(batch))
        if loss_sum is not None:
            report_training_loss(stage, "BCE", epoch, loss_sum.item() / len(inputs), epochs)
    return head.eval()


def _read_bootstrap_dataset(path):
    """Keep unlabelled regression rows until pHash components have been split."""
    if not path.is_file():
        raise ValueError(f"CSV для офлайн-обучения не найден: {path}.")
    rows, seen = [], set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if missing := IMPORT_DATASET_FIELDS - set(reader.fieldnames or ()):
            raise ValueError(f"В отчёте {path} нет столбцов {', '.join(sorted(missing))}.")
        for row in reader:
            try:
                if None in row or None in row.values():
                    raise ValueError
                metadata = arena_image_metadata(row)
                metadata["rating"] = RATINGS.index(metadata["rating"])
                tags = [row.get(name, "") for name in ("meta_train", "meta_train_import", "meta_validation")]
                if metadata["md5"] in seen or any(tag not in ("", "0", "1") for tag in tags):
                    raise ValueError
                seen.add(metadata["md5"])
                rows.append(ImportImage(
                    **metadata, ingested_at=ingestion_time(row.get("ingested_at")),
                    has_train_tag=tags[0] == "1" if tags[0] else None,
                    has_train_import_tag=tags[1] == "1" if tags[1] else None,
                    has_validation_tag=tags[2] == "1",
                ))
            except ValueError as error:
                raise ValueError(f"Некорректная строка {reader.line_num} в офлайн-датасете {path}.") from error
    # Restore dataset order from reports sorted by score.
    return sorted(rows, key=lambda row: (row.gallery, -1 if row.label is None else row.label, row.image_id))


def merge_bootstrap_files(items_path, matches_path, new_items, *, prior_std=None, mode=None,
                          temp_checkpoint, output, validation_samples=None):
    # Recheck after training, before the first file is published.
    if output.is_dir():
        raise ValueError(f"Для чекпойнта арены указан каталог: {output}.")
    with bootstrap_publication(items_path, matches_path, new_items, mode=mode, prior_std=prior_std) as result:
        if validation_samples is not None:
            write_arena_validation(items_path.parent / ARENA_VALIDATION_FILENAME, validation_samples)
        temp_checkpoint.replace(output)
    return result


def train_arena_bootstrap(args, encoder, score_model, source, *, rows=None, progress=None):
    def report(text):
        if progress is not None:
            progress(text)
        if progress is None or REPORT_TRAINING_LOSS:
            print(f"MONLEARNER_PROGRESS\t{text}" if REPORT_TRAINING_LOSS else text, flush=True)

    checkpoint = getattr(args, "rating_checkpoint", None)
    if checkpoint is None or not Path(checkpoint).is_file():
        raise ValueError(f"Чекпойнт модели рейтинга не найден: {checkpoint}. Укажите --rating-checkpoint.")
    output = getattr(args, "bootstrap_output", None)
    directory = getattr(args, "arena_dir", None) or (output.parent if output else DEFAULT_DIRECTORY)
    output = output or directory / ARENA_BOOTSTRAP_FILENAME
    items_path = getattr(args, "arena_items", None) or directory / ARENA_ITEMS_FILENAME
    matches_path = getattr(args, "arena_matches", None) or items_path.parent / ARENA_MATCHES_FILENAME
    validation_path = items_path.parent / ARENA_VALIDATION_FILENAME
    paths = (output, items_path, matches_path, Path(checkpoint), validation_path, items_path.parent / ARENA_META_FILENAME)
    if output.is_dir():
        raise ValueError(f"Для чекпойнта арены указан каталог: {output}.")
    if len({path.resolve() for path in paths}) != len(paths):
        raise ValueError("Укажите разные пути для входных и выходных файлов.")

    report("Чтение разметки для арены")
    tagged = ()
    if rows is None:
        if getattr(args, "offline", False) or source is None:
            dataset = getattr(args, "dataset", None) or default_import_dataset(
                DEFAULT_DIRECTORY / "import-validation.csv", DEFAULT_DIRECTORY / "import-training.csv",
            )
            rows = _read_bootstrap_dataset(dataset)
        else:
            rows = training_images(source)
            tagged = tagged_validation_images(source)
    rows, _, validation_rows, components = partition_import_datasets(rows, [], tagged, directory=items_path.parent)
    validation_samples = [(row.md5, row.phash) for row in chain(validation_rows, tagged)]
    rows = [row for row in rows if row.label in (0, 1)]
    if {row.label for row in rows} != {0, 1}:
        raise ValueError("Для обучения нужны изображения обоих классов.")
    classifier = torch.load(checkpoint, map_location="cpu", weights_only=True)
    device = encoder.device
    rating_head = image_rating_model(classifier, encoder.signature, encoder.spec.token_dim).to(device)
    report("Подготовка эмбеддингов и X/Y для обучения")
    rows, inputs, _ = import_inputs(args, rows, encoder, score_model, source, use_oof_xy=True)
    targets = torch.tensor([row.label for row in rows], dtype=torch.float32)
    if not 0 < targets.sum().item() < len(rows):
        raise ValueError("Для обучения нужны эмбеддинги изображений обоих классов.")
    ratings = torch.tensor([row.rating for row in rows])

    @torch.inference_mode()
    def visual_ratings(values):
        return torch.cat([rating_head(batch[:, :-2].to(device)).argmax(dim=1).cpu() for batch in values.split(256)])

    visual = visual_ratings(inputs)
    if validation_rows:
        covered, validation_inputs, _ = import_inputs(
            args, validation_rows, encoder, score_model, source, use_oof_xy=True,
        )
        if len(covered) != len(validation_rows):
            raise ValueError(f"Эмбеддинги для meta:validation доступны у {len(covered)} из {len(validation_rows)} картинок.")
        validation_rows = covered
        validation_visual = visual_ratings(validation_inputs)
    del rating_head

    settings = {
        "hidden_widths": list(getattr(args, "hidden_widths", DEFAULT_BOOTSTRAP_WIDTHS)),
        "dropout": getattr(args, "dropout", DEFAULT_BOOTSTRAP_DROPOUT),
        "weight_decay": getattr(args, "weight_decay", DEFAULT_BOOTSTRAP_WEIGHT_DECAY),
        "epochs": getattr(args, "epochs", DEFAULT_BOOTSTRAP_EPOCHS),
        "lr": getattr(args, "lr", DEFAULT_BOOTSTRAP_LR),
        "batch_size": getattr(args, "batch_size", IMPORT_BATCH_SIZE),
    }
    clip_z = getattr(args, "clip_z", DEFAULT_BOOTSTRAP_CLIP_Z)
    folds = [list(chain.from_iterable(fold)) for fold in grouped_folds(project_groups(rows, components), args.seed)]
    report(f"Обучение начальной модели арены · {len(rows):,} примеров · {len(folds)} OOF-фолдов · {device}")
    oof_logits = torch.empty(len(rows), dtype=torch.float64)
    for number, valid in enumerate(folds):
        train = list(chain.from_iterable(folds[:number] + folds[number + 1:]))
        stage = f"OOF, фолд {number + 1}/{len(folds)}"
        report(f"{stage} · обучение {len(train)} · проверка {len(valid)}")
        model = _fit_bootstrap(inputs[train], ratings[train], targets[train], device, stage,
                               seed=args.seed, **settings)
        oof_logits[valid] = _bootstrap_logits(model, inputs[valid], device, visual[valid])

    stage = "Итоговая модель арены"
    report(stage)
    model = _fit_bootstrap(inputs, ratings, targets, device, stage, seed=args.seed, **settings)
    train_logits = _bootstrap_logits(model, inputs, device, visual)
    if not folds:
        report("Для OOF нужны как минимум две группы картинок. Используются прогнозы на обучающей выборке.")
        oof_logits = train_logits
    if not torch.isfinite(oof_logits).all() or not torch.isfinite(train_logits).all():
        raise ValueError("Не удалось получить конечные прогнозы начальной модели арены.")
    mean, std = float(oof_logits.mean()), float(oof_logits.std(unbiased=False))
    item_logits = oof_logits
    if validation_rows:
        validation_logits = _bootstrap_logits(model, validation_inputs, device, validation_visual)
        if not torch.isfinite(validation_logits).all():
            raise ValueError("Не удалось получить конечные прогнозы для meta:validation.")
        item_logits = torch.cat((oof_logits, validation_logits))
    elos = logits_to_init_elo(item_logits, mean, std, clip_z=clip_z)
    metrics = {
        "oof": validation_metrics(oof_logits.sigmoid(), targets, IMPORT_THRESHOLD) if folds else None,
        "train": validation_metrics(train_logits.sigmoid(), targets, IMPORT_THRESHOLD),
    }
    trained_at = datetime.now(UTC).isoformat()
    new_items = [
        ArenaItem(row.md5, row.image_id, row.gallery, row.sha256, row.phash, RATINGS[row.rating], row.label,
                  source="import_dataset", init_elo=elo, elo=elo, updated_at=trained_at)
        for row, elo in zip(chain(rows, validation_rows), elos.tolist(), strict=True)
    ]
    model_fields = (
        "head", "encoder", "backbone", "image_size", "axes", "blocks", "head_kind", "architecture_version",
        "hidden_width", "hidden_depth", "hidden_widths", "dropout",
    )
    report("Запись чекпойнта и пересчёт рейтингов арены")
    payload = {
        "kind": BOOTSTRAP_KIND,
        "model": model.cpu().state_dict(),
        **settings,
        "logit_mean": mean,
        "logit_std": std,
        "elo_center": ELO_CENTER,
        "elo_scale": ELO_BOOTSTRAP_SCALE,
        "clip_z": clip_z,
        "image_rating": classifier,
        "score_model": {key: score_model[key] for key in model_fields if key in score_model},
        "oof_logits": dict(zip((row.md5 for row in rows), oof_logits.tolist(), strict=True)) if folds else {},
        "metrics": metrics,
        "trained_at": trained_at,
        "train_images": len(rows),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temp_checkpoint = None
    try:
        with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as stream:
            temp_checkpoint = Path(stream.name)
            torch.save(payload, stream)
        items, scale = merge_bootstrap_files(
            items_path, matches_path, new_items, prior_std=getattr(args, "prior_std", None),
            temp_checkpoint=temp_checkpoint, output=output, validation_samples=validation_samples,
        )
    finally:
        if temp_checkpoint is not None:
            temp_checkpoint.unlink(missing_ok=True)
    report(f"Арена · {len(items):,} изображений · медиана Elo {scale['center']:.1f} · {items_path}")
    report(f"Чекпойнт начальной модели арены · {output}")
