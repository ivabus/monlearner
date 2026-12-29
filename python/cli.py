import argparse
import hashlib
import io
import json
import math
import os
import signal
import sqlite3
import sys
from pathlib import Path

import torch
from huggingface_hub.errors import HfHubHTTPError, LocalEntryNotFoundError

from arena_bootstrap import (
    DEFAULT_BOOTSTRAP_CLIP_Z, DEFAULT_BOOTSTRAP_DROPOUT, DEFAULT_BOOTSTRAP_EPOCHS, DEFAULT_BOOTSTRAP_LR,
    DEFAULT_BOOTSTRAP_WEIGHT_DECAY, DEFAULT_BOOTSTRAP_WIDTHS, train_arena_bootstrap,
)
from arena_data import BT_PRIOR_STD, read_arena_records
from arena_variants import VARIANT_MIN_SIMILARITY, VARIANT_TOP_K, sync_arena_variants
from images import DEFAULT_GALLERIES, LOCAL_MONBOORU, Monbooru, MonbooruError
from import_evaluation import evaluate_import, sample_import
from import_model import DEFAULT_LEARNING_RATE as DEFAULT_IMPORT_LR
from import_model import KIND as IMPORT_MODEL_KIND
from import_model import (
    IMPORT_BATCH_SIZE, default_import_dataset, predict_import, read_import_dataset, resolve_import_threshold,
)
from import_regressor import (
    DEFAULT_MATCH_WEIGHT_ALPHA, DEFAULT_PAIRWISE_WEIGHT, DEFAULT_PLAYED_WEIGHT, DEFAULT_REGRESSOR_BATCH_SIZE,
    DEFAULT_REGRESSOR_BINARY_AUX_WEIGHT, DEFAULT_REGRESSOR_DROPOUT, DEFAULT_REGRESSOR_ENSEMBLE,
    DEFAULT_REGRESSOR_LABEL_SMOOTHING, DEFAULT_REGRESSOR_LR, DEFAULT_REGRESSOR_WIDTHS, DEFAULT_UNPLAYED_WEIGHT,
    validate_oof_options,
)
from import_training import (
    IMPORT_ENSEMBLE_WIDTHS, IMPORT_EPOCHS, IMPORT_TRAIN_TAG_MULTIPLIER, import_training_architecture,
    recompute_arena_files, train_import, validate_import_training_paths,
)
from model import (
    BACKBONES,
    BLOCK_COUNT,
    DEFAULT_BACKBONE,
    DEFAULT_SEPARATE_MLP_DEPTH,
    DEFAULT_SEPARATE_MLP_DROPOUT,
    DEFAULT_SEPARATE_MLP_WIDTH,
    FUSION_PRESETS,
    FUSION_V03_BACKBONE,
    IMAGE_SIZE,
    LEGACY_SEPARATE_MLP_WIDTH,
    SEPARATE_MLP_HEAD_KIND,
    V02_ARCHITECTURE,
    checkpoint_settings,
    make_encoder,
    pick_device,
    validate_blocks,
    validate_image_size,
)
from train import FINAL_MLP_EXTRA_EPOCHS, MIN_SEPARATE_MLP_EPOCHS, fit, validate_distinct_paths

def _safe_is_dir(path):
    try:
        return path.is_dir()
    except OSError:
        return False


ROOT = Path(__file__).resolve().parent.parent
SCORER = ROOT.parent / "monscorer"
if not _safe_is_dir(SCORER):
    SCORER = ROOT / ".monlearner"
DEFAULT_CHECKPOINT = ROOT / "head.pt"
DEFAULT_RATING_CHECKPOINT = ROOT / ".monlearner" / "rating-model.pt"
DEFAULT_CACHE = ROOT / ".monlearner" / "embeddings"
DEFAULT_IMPORT_MODEL = ROOT / ".monlearner" / "import-model.pt"
DEFAULT_IMPORT_REPORT = ROOT / ".monlearner" / "import-validation.csv"
DEFAULT_IMPORT_DATASET = ROOT / ".monlearner" / "import-training.csv"
DEFAULT_IMPORT_CALIBRATION = ROOT / ".monlearner" / "import-calibration.csv"
DEFAULT_SEPARATE_MLP_LR = 2e-4


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Нужно целое число больше нуля.")
    return number


class ImportArchitecture(argparse.Action):
    """Keep the legacy parser default distinguishable from an explicit --architecture mlp."""

    def __call__(self, parser, namespace, values, option_string=None):
        namespace.architecture = values
        namespace.architecture_explicit = True


def make_parser():
    parser = argparse.ArgumentParser(description="Оценка изображений с DINOv3 и SigLIP 2.")
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="Извлечь эмбеддинги и обучить голову на CSV.")
    init_arena = commands.add_parser("init-arena", help="Обучить начальную модель Арены и обновить рейтинги.")
    recompute = commands.add_parser("recompute-arena", help="Пересчитать рейтинги Арены по матчам.")
    sync_variants = commands.add_parser(
        "sync-arena-variants",
        help="Построить файл близких вариантов Арены по эмбеддингам и пересчитать рейтинги.",
    )
    train_promotion = commands.add_parser("train-import", help="Обучить рекомендатель импорта из streaming в default.")
    predict_promotion = commands.add_parser("predict-import", help="Записать рекомендации для streaming в CSV.")
    sample_promotion = commands.add_parser("sample-import", help="Зафиксировать слепую контрольную выборку свежих входящих.")
    evaluate_promotion = commands.add_parser("evaluate-import", help="Сравнить источники rating по слепой контрольной выборке.")

    for command in (train, train_promotion, predict_promotion, init_arena):
        command.add_argument("--device", choices=("auto", "mps", "cuda", "cpu"), default="auto")
        command.add_argument("--weights", type=Path, help="Локальный model.safetensors из timm.")
        command.add_argument("--monbooru-config", type=Path, help="Путь к config.json из MonScorer.")
        command.add_argument("--monbooru-url", help="Адрес monbooru, токен берётся из MONBOORU_TOKEN.")
        command.add_argument("--cache", type=Path, default=DEFAULT_CACHE, help="Каталог кеша эмбеддингов.")
    for command in (sample_promotion, evaluate_promotion):
        command.add_argument("--checkpoint", type=Path, default=DEFAULT_IMPORT_MODEL)
        command.add_argument("--monbooru-config", type=Path)
        command.add_argument("--monbooru-url")
        command.add_argument("--report", type=Path, required=True)
    sample_promotion.add_argument("--limit", type=positive_int, default=200)
    sample_promotion.add_argument("--window", type=positive_int, default=1000,
                                  help="Число последних подходящих входящих для случайной выборки.")
    sample_promotion.add_argument("--seed", type=int, default=42)
    evaluate_promotion.add_argument("--sample", type=Path, required=True)
    evaluate_promotion.add_argument("--device", choices=("auto", "mps", "cuda", "cpu"), default="auto")
    evaluate_promotion.add_argument("--weights", type=Path)
    evaluate_promotion.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    evaluate_promotion.add_argument("--budget", type=positive_int, action="append", default=None)

    train.add_argument("--gallery", action="append",
                       help="Укажите галерею monbooru. По умолчанию default и streaming.")

    for command in (train_promotion, predict_promotion, evaluate_promotion, init_arena):
        command.add_argument("--embed-batch-size", type=positive_int, default=2)
        command.add_argument("--workers", type=positive_int, default=4)
    for command in (init_arena, recompute, sync_variants, train_promotion):
        command.add_argument("--arena-dir", type=Path, default=ROOT / ".monlearner")
    recompute.add_argument("--prior-std", type=float, default=BT_PRIOR_STD)
    for command in (init_arena, sync_variants):
        command.add_argument("--prior-std", type=float, default=None)
    init_arena.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT, help="Голова для расчёта X/Y.")
    init_arena.set_defaults(rating_checkpoint=DEFAULT_RATING_CHECKPOINT)
    train_promotion.add_argument("--checkpoint", type=Path, help="Голова X/Y для обучения v0.6. По умолчанию v0.7 без X/Y.")
    train_promotion.add_argument("--no-xy", action="store_true", help="Игнорировать --checkpoint и обучить Rank / Import без X/Y.")
    for command in (init_arena, train_promotion):
        command.add_argument("--rating-checkpoint", type=Path, help="Визуальный классификатор rating.")
        command.add_argument("--offline", action="store_true", help="Обучить по локальным данным и кешам.")
        command.add_argument("--dataset", type=Path, help="Входной CSV разметки для --offline.")
        command.add_argument("--seed", type=int, default=42)
    init_arena.add_argument("--batch-size", type=positive_int, default=IMPORT_BATCH_SIZE,
                            help="Размер мини-батча. По умолчанию %(default)s.")
    init_arena.add_argument("--bootstrap-output", type=Path)
    init_arena.add_argument("--hidden-widths", type=positive_int, nargs="+", default=DEFAULT_BOOTSTRAP_WIDTHS)
    init_arena.add_argument("--dropout", type=float, default=DEFAULT_BOOTSTRAP_DROPOUT)
    init_arena.add_argument("--weight-decay", type=float, default=DEFAULT_BOOTSTRAP_WEIGHT_DECAY)
    init_arena.add_argument("--epochs", type=positive_int, default=DEFAULT_BOOTSTRAP_EPOCHS)
    init_arena.add_argument("--lr", type=float, default=DEFAULT_BOOTSTRAP_LR)
    init_arena.add_argument("--clip-z", type=float, default=DEFAULT_BOOTSTRAP_CLIP_Z)
    recompute.add_argument("--mode", choices=("bt-map", "elo-replay"), default="bt-map")
    sync_variants.add_argument("--device", choices=("auto", "mps", "cuda", "cpu"), default="auto")
    sync_variants.add_argument("--cache", type=Path, default=DEFAULT_CACHE, help="Каталог кеша эмбеддингов.")
    sync_variants.add_argument("--min-similarity", type=float, default=VARIANT_MIN_SIMILARITY)
    sync_variants.add_argument("--top-k", type=positive_int, default=VARIANT_TOP_K)
    sync_variants.add_argument("--mode", choices=("bt-map", "elo-replay"), default=None)
    sync_variants.add_argument("--no-recompute", action="store_true",
                               help="Только обновить arena-variants.json без пересчёта рейтингов.")

    train_promotion.add_argument(
        "--hidden-widths", type=positive_int, nargs="+", default=None, metavar="N",
        help="Размеры скрытых слоёв MLP (32 32 для классификатора, 256 256 для регрессора).",
    )
    train_promotion.set_defaults(architecture_explicit=False)
    train_promotion.add_argument("--architecture", choices=("mlp", "rbf", "regressor"), default="mlp",
                                 action=ImportArchitecture,
                                 help="По умолчанию regressor (Rank / Import). Для mlp и rbf нужен --checkpoint.")
    train_promotion.add_argument(
        "--no-oof", action="store_true", default=False,
        help="Пропустить OOF-фолды и обучить итоговый регрессор сразу с полными метриками по train и validation",
    )
    train_promotion.add_argument(
        "--batch-size", type=positive_int, default=None,
        help=f"Размер мини-батча. По умолчанию {IMPORT_BATCH_SIZE}, для регрессора {DEFAULT_REGRESSOR_BATCH_SIZE}.",
    )
    train_promotion.add_argument("--played-weight", type=float, default=DEFAULT_PLAYED_WEIGHT,
                                 help="Вес картинок с боями Арены (matches > 0) для --architecture regressor.")
    train_promotion.add_argument("--unplayed-weight", type=float, default=DEFAULT_UNPLAYED_WEIGHT,
                                 help="Базовый вес несыгравших картинок (matches == 0) для --architecture regressor.")
    train_promotion.add_argument("--ensemble-size", type=positive_int, default=DEFAULT_REGRESSOR_ENSEMBLE)
    train_promotion.add_argument("--dropout", type=float, default=DEFAULT_REGRESSOR_DROPOUT)
    train_promotion.add_argument("--pairwise-weight", type=float, default=DEFAULT_PAIRWISE_WEIGHT)
    train_promotion.add_argument(
        "--binary-aux-weight", type=float, default=None,
        help=f"Вес дополнительной бинарной задачи для --architecture regressor (по умолчанию {DEFAULT_REGRESSOR_BINARY_AUX_WEIGHT}).",
    )
    train_promotion.add_argument(
        "--label-smoothing", type=float, default=None,
        help=f"Label smoothing для прямого BCE регрессора (по умолчанию {DEFAULT_REGRESSOR_LABEL_SMOOTHING}).",
    )
    train_promotion.add_argument("--match-weight-alpha", type=float, default=DEFAULT_MATCH_WEIGHT_ALPHA)
    train_promotion.add_argument("--recompute-arena", choices=("none", "bt-map", "elo-replay"), default="bt-map")
    train_promotion.add_argument("--output", type=Path, default=DEFAULT_IMPORT_MODEL)
    train_promotion.add_argument("--report", type=Path, default=DEFAULT_IMPORT_REPORT)
    train_promotion.add_argument(
        "--calibration-dataset", type=Path, default=DEFAULT_IMPORT_CALIBRATION,
        help="Отдельный CSV разметки для подбора Platt. По умолчанию %(default)s.",
    )
    train_promotion.add_argument(
        "--full-validation", action="store_true",
        help="Дополнительно оценить всю модель на внешних OOF-фолдах и рассчитать зону сомнения.",
    )
    train_promotion.add_argument(
        "--tune-threshold", action="store_true",
        help="Подобрать порог по balanced accuracy на pHash OOF; включает полную OOF-проверку.",
    )
    train_promotion.add_argument(
        "--no-age-decay", action="store_true",
        help="Не уменьшать вес по давности изображения. Множитель meta:train и meta:train_import сохраняется.",
    )
    train_promotion.add_argument("--epochs", type=positive_int, default=None,
                                 help=f"Число эпох для каждой MLP. По умолчанию {IMPORT_EPOCHS}, для регрессора подбор по MAE.")
    train_promotion.add_argument(
        "--train-tag-multiplier", type=float, default=IMPORT_TRAIN_TAG_MULTIPLIER,
        help="Множитель веса для meta:train и meta:train_import; 1 отключает усиление. По умолчанию %(default)s.",
    )
    train_promotion.add_argument("--lr", type=float, default=None,
                                 help=f"Шаг обучения ({DEFAULT_IMPORT_LR} для MLP, {DEFAULT_REGRESSOR_LR} для регрессора).")
    predict_promotion.add_argument("--checkpoint", type=Path, default=DEFAULT_IMPORT_MODEL)
    predict_promotion.add_argument("--threshold", type=float, help="Порог рекомендации (0…1 или −10…+10). По умолчанию из чекпойнта.")
    predict_promotion.add_argument("--report", type=Path, default=ROOT / ".monlearner" / "import-ranking.csv")
    predict_promotion.add_argument("--limit", type=positive_int, default=100, help="Сколько новых кандидатов оценить.")

    for command in (train, train_promotion, init_arena, sync_variants):
        external = command.add_mutually_exclusive_group()
        external.add_argument("--monembeddb-url", help="Базовый URL внешнего MonEmbedDB для v0.3.")
        external.add_argument("--monembeddb-ssh", help="SSH-хост, на котором MonEmbedDB слушает 127.0.0.1:18458.")

    train.add_argument("--csv", type=Path, help="CSV оценок (по умолчанию ../monscorer/ratings.csv).")
    train.add_argument("--arena-dir", type=Path, help="Каталог групп вариантов и отложенной выборки Арены.")
    train.add_argument(
        "--backbone", choices=tuple(BACKBONES), default=FUSION_V03_BACKBONE,
        help="DINOv3 отдельно или в связке с SigLIP 2. По умолчанию %(default)s.",
    )
    train.add_argument(
        "--image-size", type=positive_int, metavar="N",
        help=f"Сторона входа DINOv3, кратная 16. Для связки задаётся её версией, для DINOv3 отдельно — {IMAGE_SIZE}.",
    )
    train.add_argument("--head", choices=("ridge", "huber", "mlp", SEPARATE_MLP_HEAD_KIND),
                       help="По умолчанию separate-mlp для связки энкодеров и ridge для DINOv3 отдельно.")
    train.add_argument(
        "--layers", type=int, nargs="+", metavar="N",
        help="Блоки DINOv3 для линейной головы, например --layers 3 6 9 12. По умолчанию последний блок.",
    )
    train.add_argument("--images-dir", type=Path, help="Искать оригиналы локально по MD5.")
    train.add_argument("--output", type=Path, default=DEFAULT_CHECKPOINT)
    train.add_argument(
        "--epochs", type=positive_int,
        help=f"Предел эпох подбора для separate-mlp: по умолчанию 100, минимум {MIN_SEPARATE_MLP_EPOCHS}. "
             "При обучении на полной выборке число эпох масштабируется пропорционально доле train. "
             "Для прежней MLP по умолчанию 40.",
    )
    train.add_argument("--epochs-x", type=positive_int, help="Фиксированное число эпох для X (separate-mlp, без ранней остановки).")
    train.add_argument("--epochs-y", type=positive_int, help="Фиксированное число эпох для Y (separate-mlp, без ранней остановки).")
    train.add_argument("--patience", type=positive_int,
                       help="Ранняя остановка MLP (12 для separate-mlp, 8 для прежней MLP).")
    train.add_argument("--batch-size", type=positive_int, default=32, help="Размер батча при обучении MLP.")
    train.add_argument(
        "--embed-batch-size", type=positive_int,
        help="Размер батча DINOv3. По умолчанию уменьшается с ростом разрешения.",
    )
    train.add_argument("--workers", type=positive_int, default=4)
    train.add_argument("--lr", type=float, help="Шаг обучения MLP (0.0002 для separate-mlp, 0.00005 для прежней MLP).")
    train.add_argument("--shared-trunk", action="store_true", help="Общий первый скрытый слой для X и Y.")
    train.add_argument("--gap-loss-weight", type=float, default=0.0,
                       help="Вес ошибки разности X − Y при совместном обучении.")
    train.add_argument("--cosine-lr", action="store_true", help="Снижать шаг обучения по косинусу до 5%% от --lr.")
    train.add_argument("--input-dropout", type=float, default=0.0, help="Dropout входных признаков separate-mlp.")
    averaging = train.add_mutually_exclusive_group()
    averaging.add_argument("--swa-epochs", type=positive_int, default=0,
                           help="Усреднять веса за последние N запланированных эпох separate-mlp.")
    averaging.add_argument("--ema-decay", type=float, default=0.0,
                           help="Коэффициент экспоненциального усреднения весов separate-mlp после каждой эпохи.")
    widths = train.add_mutually_exclusive_group()
    widths.add_argument(
        "--hidden-width", type=positive_int, metavar="N",
        help=f"Ширина каждого скрытого слоя separate-mlp ({DEFAULT_SEPARATE_MLP_WIDTH} для v0.3, "
             f"{LEGACY_SEPARATE_MLP_WIDTH} для v0.2).",
    )
    widths.add_argument(
        "--hidden-widths", type=positive_int, nargs="+", metavar="N",
        help="Ширины скрытых слоёв separate-mlp по порядку, например --hidden-widths 32768 128.",
    )
    train.add_argument(
        "--hidden-depth", type=positive_int, metavar="N",
        help=f"Число скрытых слоёв в каждой separate-mlp (по умолчанию {DEFAULT_SEPARATE_MLP_DEPTH}).",
    )
    train.add_argument(
        "--dropout", type=float,
        help=f"Вероятность dropout после каждого скрытого слоя separate-mlp (по умолчанию {DEFAULT_SEPARATE_MLP_DROPOUT}).",
    )
    train.add_argument(
        "--val-fraction", type=float,
        help="Доля отложенных данных для подбора параметров. По умолчанию 0.2, "
             "для fusion с линейной головой 0 (подбор на обучающих данных).",
    )
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--axis-x", help="Название шкалы X.")
    train.add_argument("--axis-y", help="Название шкалы Y.")

    return parser


def read_config(path):
    config = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or any(
        not isinstance(config.get(key, ""), str) for key in ("url", "gallery", "query", "token")
    ):
        raise ValueError(f"Некорректные настройки monbooru в {path}.")
    axes = config.get("axes", {})
    if not isinstance(axes, dict) or any(not isinstance(axes.get(key, ""), str) for key in ("x", "y")):
        raise ValueError(f"Некорректные названия шкал в {path}.")
    return config


def run_import_command(args, config, token):
    training = args.command == "train-import"
    bootstrap = args.command == "init-arena"
    standalone = training and (args.checkpoint is None or getattr(args, "no_xy", False))
    if training:
        args.architecture = import_training_architecture(args, has_xy=not standalone)
    regression = training and args.architecture == "regressor"
    fitting = training or bootstrap
    offline = fitting and args.offline
    offline_classifier = offline and training and not regression
    if training:
        validate_oof_options(args)
        if args.rating_checkpoint is None and (not standalone or DEFAULT_RATING_CHECKPOINT.is_file()):
            args.rating_checkpoint = DEFAULT_RATING_CHECKPOINT
        if args.no_oof and not regression:
            raise ValueError("--no-oof применяется с --architecture regressor.")
        if args.binary_aux_weight is None:
            args.binary_aux_weight = DEFAULT_REGRESSOR_BINARY_AUX_WEIGHT if regression else 0.0
        if not math.isfinite(args.binary_aux_weight) or args.binary_aux_weight < 0:
            raise ValueError("Требуется конечный --binary-aux-weight >= 0.")
        if args.binary_aux_weight and not regression:
            raise ValueError("--binary-aux-weight применяется с --architecture regressor.")
        if args.label_smoothing is None:
            args.label_smoothing = DEFAULT_REGRESSOR_LABEL_SMOOTHING if regression else 0.0
        if not math.isfinite(args.label_smoothing) or not 0 <= args.label_smoothing < 0.5:
            raise ValueError("Требуется 0 <= --label-smoothing < 0.5.")
        if args.label_smoothing and not regression:
            raise ValueError("--label-smoothing применяется с --architecture regressor.")
        if args.batch_size is None:
            args.batch_size = DEFAULT_REGRESSOR_BATCH_SIZE if regression else IMPORT_BATCH_SIZE
        if args.epochs is None and not regression:
            args.epochs = IMPORT_EPOCHS
        if args.lr is None:
            args.lr = DEFAULT_REGRESSOR_LR if regression else DEFAULT_IMPORT_LR
        if args.hidden_widths is None:
            args.hidden_widths = DEFAULT_REGRESSOR_WIDTHS if regression else IMPORT_ENSEMBLE_WIDTHS
    if fitting and (not math.isfinite(args.lr) or args.lr <= 0):
        raise ValueError("Требуется конечный --lr > 0.")
    if (bootstrap or regression) and not 0 <= args.dropout < 1:
        raise ValueError("Требуется 0 <= --dropout < 1.")
    if regression:
        if not math.isfinite(args.played_weight) or args.played_weight < 0:
            raise ValueError("Требуется конечный --played-weight >= 0.")
        if not math.isfinite(args.unplayed_weight) or args.unplayed_weight <= 0:
            raise ValueError("Требуется конечный --unplayed-weight > 0.")
    if bootstrap:
        if not math.isfinite(args.weight_decay) or args.weight_decay < 0:
            raise ValueError("Требуется конечный --weight-decay >= 0.")
        if (not math.isfinite(args.clip_z) or args.clip_z <= 0
                or args.prior_std is not None and (not math.isfinite(args.prior_std) or args.prior_std <= 0)):
            raise ValueError("Требуются конечные положительные --clip-z и --prior-std.")
    if training and (not math.isfinite(args.train_tag_multiplier) or args.train_tag_multiplier <= 0):
        raise ValueError("Требуется конечный --train-tag-multiplier > 0.")
    if fitting and args.dataset and not offline:
        raise ValueError("--dataset применяется с --offline.")
    if offline and not regression and (args.dataset is None or (
        offline_classifier and args.dataset.resolve() == DEFAULT_IMPORT_REPORT.resolve()
    )):
        args.dataset = default_import_dataset(
            DEFAULT_IMPORT_REPORT, DEFAULT_IMPORT_DATASET, require_binary_labels=offline_classifier,
        )
    if fitting:
        training_paths = validate_import_training_paths(args, regression=regression, bootstrap=bootstrap, offline=offline)
        args.dataset = training_paths.dataset
        if bootstrap:
            # Fail before loading the encoder. Publication checks again under the write lock.
            args.arena_items, args.arena_matches = training_paths.items, training_paths.matches
            read_arena_records(args.arena_items, args.arena_matches)
    else:
        paths = [args.checkpoint, args.report]
        if args.command == "evaluate-import":
            paths.append(args.sample)
        validate_distinct_paths(*paths)
    saved = revision = None
    if not standalone:
        checkpoint = args.checkpoint.read_bytes()
        revision = hashlib.sha256(checkpoint).hexdigest()
        saved = torch.load(io.BytesIO(checkpoint), map_location="cpu", weights_only=True)
    if not fitting and saved.get("kind") != IMPORT_MODEL_KIND:
        raise ValueError("Укажите чекпойнт модели импорта, созданный командой train-import.")
    if args.command == "predict-import":
        args.threshold = resolve_import_threshold(saved, args.threshold)
    source = None if offline else Monbooru(
        args.monbooru_url or config.get("url") or LOCAL_MONBOORU,
        token or config.get("token") or "",
        training_fallback=True,
    )
    if args.command == "sample-import":
        # sample_import expects an iterable of X/Y training examples.
        if saved.get("xy_training_samples") == 0:
            saved["xy_training_samples"] = ()
        sample_import(args, saved, source, revision)
        return
    score_model = saved if fitting else saved["score_model"]
    if saved is None:
        backbone = FUSION_V03_BACKBONE
        image_size = FUSION_PRESETS[backbone].image_size
    else:
        backbone, image_size = checkpoint_settings(score_model if score_model is not None else saved)
    if backbone not in FUSION_PRESETS:
        raise ValueError("Для модели импорта нужна связка DINOv3 и SigLIP 2.")
    offline_rows = None
    if offline_classifier:
        offline_rows = read_import_dataset(args.dataset)
        print(f"Офлайн-датасет · {len(offline_rows)} изображений · {args.dataset}", flush=True)
    device = pick_device(args.device)
    torch.set_num_threads(min(os.cpu_count() or 1, 4))
    print(f"{FUSION_PRESETS[backbone].label} · {image_size}×{image_size} · {device}", flush=True)
    encoder = make_encoder(backbone, image_size, device, args.weights, local_files_only=offline)
    if bootstrap:
        train_arena_bootstrap(args, encoder, score_model, source)
    elif training:
        args.xy_checkpoint_sha256 = revision
        train_import(args, encoder, score_model, source, rows=offline_rows, full_validation=args.full_validation,
                     _paths=training_paths)
    elif args.command == "evaluate-import":
        evaluate_import(args, encoder, saved, source, revision)
    else:
        predict_import(args, encoder, saved, source)


def main():
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    parser = make_parser()
    args = parser.parse_args()
    try:
        if args.command == "recompute-arena":
            recompute_arena_files(args.arena_dir, args.mode, args.prior_std)
            return
        if args.command == "sync-arena-variants":
            sync_arena_variants(
                args.arena_dir,
                monembeddb_url=args.monembeddb_url,
                monembeddb_ssh=args.monembeddb_ssh,
                cache_dir=args.cache,
                min_similarity=args.min_similarity,
                top_k=args.top_k,
                device=args.device,
                recompute=not args.no_recompute,
                mode=args.mode,
                prior_std=args.prior_std,
            )
            return
        offline = args.command in ("train-import", "init-arena") and args.offline
        external = getattr(args, "monembeddb_url", None) or getattr(args, "monembeddb_ssh", None)
        if external and offline:
            raise ValueError("В офлайн-режиме внешние эмбеддинги недоступны.")
        if external and args.command == "train" and args.backbone != FUSION_V03_BACKBONE:
            raise ValueError("Внешние эмбеддинги требуют --backbone fusion-v03.")
        config = read_config(args.monbooru_config) if args.monbooru_config and not offline else {}
        token = os.environ.get("MONBOORU_TOKEN")
        if args.command in ("train-import", "predict-import", "sample-import", "evaluate-import", "init-arena"):
            run_import_command(args, config, token)
            return
        galleries = tuple(dict.fromkeys(name.strip() for name in (args.gallery or DEFAULT_GALLERIES)))
        if any(not name.strip() or len(name) > 256 for name in galleries):
            raise ValueError("Укажите непустое имя каждой галереи monbooru.")
        source = None
        if args.monbooru_config or args.monbooru_url or token:
            source = Monbooru(
                args.monbooru_url or config.get("url") or LOCAL_MONBOORU,
                token or config.get("token") or "",
                galleries=galleries,
                training_fallback=True,
            )
        args.csv = args.csv or SCORER / "ratings.csv"
        validate_distinct_paths(args.csv, args.output)
        if not args.csv.is_file():
            raise ValueError(f"CSV не найден: {args.csv}")
        backbone = args.backbone
        spec = BACKBONES[backbone]
        preset = FUSION_PRESETS.get(backbone)
        default_size = preset.image_size if preset is not None else IMAGE_SIZE
        image_size = validate_image_size(args.image_size or default_size)
        if preset is not None and image_size != preset.image_size:
            raise ValueError(f"--backbone {backbone} требует --image-size {preset.image_size}.")
        last_block = (spec.block_count,)
        if args.head is None:
            args.head = SEPARATE_MLP_HEAD_KIND if preset is not None else "ridge"
        is_separate_mlp = args.head == SEPARATE_MLP_HEAD_KIND
        if not is_separate_mlp and (args.epochs_x is not None or args.epochs_y is not None):
            raise ValueError("--epochs-x и --epochs-y доступны только для separate-mlp.")
        if not math.isfinite(args.gap_loss_weight) or args.gap_loss_weight < 0:
            raise ValueError("Требуется конечный --gap-loss-weight >= 0.")
        if not 0 <= args.input_dropout < 1 or not 0 <= args.ema_decay < 1:
            raise ValueError("--input-dropout и --ema-decay должны быть в диапазоне [0, 1).")
        if not is_separate_mlp and (
            args.shared_trunk or args.gap_loss_weight or args.input_dropout or args.swa_epochs or args.ema_decay
        ):
            raise ValueError("Совместное обучение, входной dropout и усреднение весов требуют --head separate-mlp.")
        if (args.shared_trunk or args.gap_loss_weight) and args.epochs_x != args.epochs_y:
            raise ValueError("Для совместного обучения укажите одинаковые --epochs-x и --epochs-y.")
        if args.cosine_lr and args.head in ("ridge", "huber"):
            raise ValueError("--cosine-lr применяется только с MLP.")
        if args.embed_batch_size is None:
            base_batch_size = 4 if spec.block_count > BLOCK_COUNT else 8
            args.embed_batch_size = max(1, min(base_batch_size, base_batch_size * IMAGE_SIZE**2 // image_size**2))
        if args.head in ("ridge", "huber"):
            args.layers = validate_blocks(args.layers or last_block, spec.block_count)
        elif args.layers is not None:
            raise ValueError("--layers применяется с --head ridge или --head huber.")
        if is_separate_mlp:
            if preset is None:
                raise ValueError("--head separate-mlp требует связку DINOv3 и SigLIP 2.")
            args.layers = last_block
            if args.hidden_widths is None:
                default_width = (
                    LEGACY_SEPARATE_MLP_WIDTH if preset.version == V02_ARCHITECTURE
                    else DEFAULT_SEPARATE_MLP_WIDTH
                )
                width = args.hidden_width or default_width
                depth = args.hidden_depth or DEFAULT_SEPARATE_MLP_DEPTH
                args.hidden_widths = [width] * depth
            elif args.hidden_depth is not None:
                raise ValueError("При --hidden-widths число слоёв определяется длиной списка.")
            if args.shared_trunk and len(args.hidden_widths) < 2:
                raise ValueError("--shared-trunk требует хотя бы два скрытых слоя.")
            if args.dropout is None:
                args.dropout = DEFAULT_SEPARATE_MLP_DROPOUT
            if not 0 <= args.dropout < 1:
                raise ValueError("Требуется 0 <= --dropout < 1.")
        elif any(
            value is not None for value in (args.hidden_width, args.hidden_widths, args.hidden_depth, args.dropout)
        ):
            raise ValueError("Параметры скрытых слоёв и --dropout применяются с --head separate-mlp.")
        if preset is not None and args.layers != last_block:
            raise ValueError("Для fusion выберите separate-mlp или линейную голову с последним блоком DINOv3.")
        if args.lr is None:
            args.lr = DEFAULT_SEPARATE_MLP_LR if is_separate_mlp else 5e-5
        args.epochs = args.epochs or (100 if is_separate_mlp else 40)
        args.patience = args.patience or (12 if is_separate_mlp else 8)
        if (is_separate_mlp or args.head == "mlp") and (not math.isfinite(args.lr) or args.lr <= 0):
            raise ValueError("Требуется конечный --lr > 0.")
        if args.val_fraction is None:
            args.val_fraction = 0.0 if (preset is not None and args.head in ("ridge", "huber")) else 0.2
        if not 0 <= args.val_fraction < 1:
            raise ValueError("Требуется 0 <= --val-fraction < 1.")
        csv_config = args.csv.with_name("config.json") if args.csv is not None else SCORER / "config.json"
        labels = config.get("axes", {})
        if csv_config.is_file() and csv_config != args.monbooru_config:
            labels = read_config(csv_config).get("axes", labels)
        axes = {"x": args.axis_x or labels.get("x") or "X", "y": args.axis_y or labels.get("y") or "Y"}
        torch.set_num_threads(min(os.cpu_count() or 1, 4))
        device = pick_device(args.device)
        print(f"{spec.label} · {image_size}×{image_size} · {device}", flush=True)
        encoder = make_encoder(backbone, image_size, device, args.weights)
        fit(args, encoder, source, axes)
    except (HfHubHTTPError, LocalEntryNotFoundError) as error:
        parser.exit(1, f"Не удалось загрузить веса энкодера: {error}\n")
    except (OSError, ValueError, MonbooruError, sqlite3.Error) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
