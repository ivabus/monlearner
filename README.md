# MonLearner

[![CI](https://github.com/ivabus/monlearner/actions/workflows/ci.yml/badge.svg)](https://github.com/ivabus/monlearner/actions/workflows/ci.yml)

> Проект целиком и полностью навайбкожен с помощью **GPT-6.2-Astra**, **GPT-6.3-Astra** и **Gemini Neon**.

Персональный ML-стек для оценки, ранжирования и отбора изображений поверх [Monbooru](https://github.com/monbooru/monbooru): обучение на Apple Silicon (PyTorch MPS), нативный Rust/Metal-инференс, LMDB-хранилище эмбеддингов, Deno API-сервер, веб-интерфейс, Telegram-бот и нативные клиенты под **macOS 27**, **iOS/iPadOS 27** (Swift 6 + Liquid Glass) и **Android** (Kotlin + Jetpack Compose + Material 3).

## Архитектура

```mermaid
flowchart LR
    DB["Danbooru API"] --> ST["monbooru-streaming (Python)"]
    ST --> MB["Monbooru (галереи default / streaming)"]
    MB <--> SRV["web/server (Deno HTTP API + SQLite)"]

    SRV <--> PY["python/ (PyTorch MPS/CPU: обучение и хитмапы)"]
    SRV <--> RI["rust-infer (Candle Metal/Accelerate v0.6)"]
    RI <--> ED["monembeddb (LMDB + ARM64 NEON)"]
    ST --> RI
    BOT["monbot (Telegram, Deno)"] <--> MB
    BOT --> RI

    SRV <--> MAC["MonLearner macOS 27 (Swift 6 / Liquid Glass)"]
    SRV <--> IOS["MonLearner iOS / iPadOS 27 (LAN / Tailscale)"]
    SRV <--> AND["MonLearner Android (Kotlin / Jetpack Compose)"]
    SRV <--> WEB["Web UI (React + Gravity UI)"]
```

## ML-пайплайн

```mermaid
flowchart LR
    IMG["Изображение 384x384"] --> DINO["DINOv3 ViT-B/16 (768d)"]
    IMG --> SIG["SigLIP 2 Large (1024d)"]
    DINO --> FUS["Fusion-вектор (1792d) + кеш MonEmbedDB"]
    SIG --> FUS

    FUS --> XY["Голова X/Y (Separate MLP 512 -> 512)"]
    FUS --> RAT["Визуальный классификатор rating"]
    XY --> SC["Координаты X (стиль) и Y (качество) в -10..+10"]

    AR["Арена: парные бои + кластеры вариантов"] --> BT["Bradley-Terry MAP + пружинные связи"]
    FUS --> REG["Регрессор импорта v0.6 (ансамбль MLP)"]
    SC --> REG
    RAT --> REG
    BT --> REG

    REG --> OUT["import_score +/- std в -10..+10"]
    REG --> EXP["Экспорт Safetensors v0.6 (rust-infer) / ONNX (Auto-Tagger)"]
```

- **Энкодеры (`fusion-v03`)**: DINOv3 ViT-B/16 (среднее по патчам последнего блока) + SigLIP 2 Large (attention pooling) на входе `384×384`. Веса скачиваются автоматически при первом запуске или подкладываются в `.monlearner/` (`dinov3.safetensors`, `siglip2-large-384.safetensors`).
- **Оценки X/Y**: две независимые MLP (`512 → 512`) с Smooth L1, pHash-групповой OOF-валидацией и поддержкой Metal (MPS).
- **Арена и регрессор импорта (`v0.6`)**: парные сравнения пересчитываются через Bradley–Terry MAP (с пружинным притяжением подтверждённых вариантов); ансамбль MLP обучается на комбинации Smooth L1, парного Bradley–Terry loss и Direct BCE с label smoothing.
- **Инференс и поиск**: `rust-infer` исполняет полный пайплайн на Metal (SDPA, FP32/FP16) или CPU/Accelerate с горячей заменой головы (`POST /admin/reload-head`); `monembeddb` хранит векторы в LMDB с zero-copy бинарным батч-протоколом и NEON-поиском похожих.

## Структура репозитория

| Каталог | Стек | Назначение | Подробнее |
| --- | --- | --- | --- |
| `macos/` | Swift 6, SwiftUI, AppKit, SceneKit | Нативное приложение macOS 27 (Liquid Glass) + общие модули `MonLearnerCore` и `MonLearnerUI` | — |
| `ios/` | Swift 6, SwiftUI, UIKit | Универсальное приложение для iPhone и iPad (iOS/iPadOS 27) | [ios/README.md](ios/README.md) |
| `android/` | Kotlin, Jetpack Compose, Material 3 | Нативное приложение для телефонов и планшетов Android (API 28+, Share-интенты, Keystore) | [android/README.md](android/README.md) |
| `web/` | Deno, TypeScript, React, Gravity UI | Локальный HTTP API-сервер, SQLite-журнал решений, браузерный UI | [web/bench/README.md](web/bench/README.md) |
| `python/` | Python 3.12, PyTorch, timm | Обучение X/Y и регрессора, Арена BT-MAP, 48×48 хитмапы, семантический поиск SigLIP 2, ONNX-экспорт | — |
| `rust-infer/` | Rust, Candle, Metal / Accelerate | Нативный CLI/HTTP-скорер для macOS Apple Silicon (`v0.3` / `v0.5` / `v0.6`) и экспорт голов | [rust-infer/README.md](rust-infer/README.md) |
| `monembeddb/` | Rust, Axum, LMDB (`heed`), NEON | Хранилище эмбеддингов по MD5 и быстрый косинусный поиск | [monembeddb/README.md](monembeddb/README.md) |
| `monbooru-streaming/` | Python, Shell, launchd | Потоковый импорт Danbooru → `streaming`, TTL-очистка, пересчёт и выкладка `./monctl` | [monbooru-streaming/README.md](monbooru-streaming/README.md) |
| `monbot/` | Deno, grammY | Telegram-бот для разбора входящих из `streaming` | [monbot/README.md](monbot/README.md) |
| `monbooru/` | Submodule (Go) | Форк [ivabus/monbooru](https://github.com/ivabus/monbooru) (ветка `numeric-model-tags`) | [monbooru/README.md](monbooru/README.md) |

## Разделы клиента (macOS / iOS / Android / Web)

| Раздел | Возможности |
| --- | --- |
| **Обзор (Dashboard)** | Сводные KPI, 14-дневный график активности, алерты Deep Health, SLA и диагностика сервисов |
| **Арена** | **Бой** (`mixed`, `smart`, `bridge`, `top`, `balanced`, `random`, `placement`, `gauntlet`, слепой `challenger` и расширенные фильтры), **Рейтинг**, **Цепи** (компоненты и циклы графа боёв), **Варианты** (разбор дубликатов/вариаций и кластеры) |
| **Лента рекомендаций и По URL** | Быстрый разбор входящих `streaming` и внешних ссылок (Danbooru / `gallery-dl`, в т.ч. через системное «Поделиться» на Android) свайпами, батч-прогнозы, безопасный перенос в `default`, фильтры по статусу и рейтингу |
| **Просмотр** | Лента и слайд-шоу с поиском по тегам Monbooru, автоподсказками и фильтрацией вариантов |
| **Разметка** | 2D-плоскость X/Y, очередь случайной разметки, слепой аудит и контрольные перепроверки |
| **Карта оценок и Вид оси** | Интерактивная 2D- и 3D-карта (SceneKit/Metal), семантический поиск текста через SigLIP 2, массовый сдвиг оценок вдоль оси |
| **Похожие и Выбросы** | Поиск дубликатов по pHash и эмбеддингам, разбор расхождений моделей X/Y и импорта |
| **Инференс** | Прогноз для файла, буфера обмена, фото или MD5/запроса, 48×48 субпиксельные хитмапы вклада областей, просмотр активаций и сравнение моделей |
| **Инспектор и SFW** | Сквозной инспектор изображения (превью, оценки X/Y/модели/Арены, статистика художника, теги, похожие соседи, переход в хитмап) и глобальный режим **Только SFW** (`rating:general`) |

## Быстрый старт (macOS Apple Silicon)

### 1. Зависимости и сервер

```sh
uv sync --python 3.12
npm --prefix web ci
deno task --config web/deno.json build

# Локальный запуск (http://127.0.0.1:8766)
deno task --config web/deno.json serve --monbooru-config ../monscorer/config.json
```

Для подключения iPhone/iPad/Android по Wi-Fi или Tailscale добавьте `--lan` (или `--host <ip>`) и `--api-token "$MONLEARNER_API_TOKEN"`.

### 2. Нативные приложения (macOS / iOS / Android)

```sh
# macOS release bundle
./macos/scripts/bundle-app.sh release
open macos/build/MonLearner.app

# Android (JDK 21 + Android SDK 36)
cd android
./gradlew :app:assembleDebug :app:testDebugUnitTest :app:lintDebug
adb install -r app/build/outputs/apk/debug/app-debug.apk
```

Для iPhone/iPad откройте `ios/MonLearnerIOS.xcodeproj` в Xcode, выберите свой Team в **Signing & Capabilities** и запустите схему `MonLearnerIOS` (подробнее в [ios/README.md](ios/README.md)). Подробности сборки и подписи Android — в [android/README.md](android/README.md).

### 3. Обучение моделей

```sh
# Голова X/Y (DINOv3 + SigLIP 2 Large, 384x384)
uv run --locked python python/cli.py train --device mps --monbooru-config ../monscorer/config.json

# Регрессор импорта по Арене (добавьте --no-oof для быстрого прогона)
uv run --locked python python/cli.py train-import --architecture regressor --monbooru-config ../monscorer/config.json
```

### 4. Rust Metal-скорер (`v0.6`) и MonEmbedDB

```sh
./rust-infer/build-macos.sh --v0.6 --metal
uv run --locked python rust-infer/export_head.py \
  --architecture 0.6 \
  --import-checkpoint .monlearner/import-model.pt \
  --output rust-infer/dist/monlearner-head-v0.6.safetensors
```

Подключение удалённого Monbooru через SSH-туннель:

```sh
ssh -NT -o ExitOnForwardFailure=yes -J bastion.example.com -L 127.0.0.1:18455:127.0.0.1:8455 user@monbooru-host.local
deno task --config web/deno.json serve --monbooru-url http://monbooru-host.local:8455 --monbooru-forward-port 18455
```

Выкладка и диагностика сервисов на сервере macOS описаны в [monbooru-streaming/RELEASES.md](monbooru-streaming/RELEASES.md) (`./monctl status`, `./monctl check`, `./monctl deploy`, `./monctl rollback`, `./monctl export`).

## Тесты и CI

Workflow [.github/workflows/ci.yml](.github/workflows/ci.yml) гоняет все 7 контуров на каждый push и PR:

- **`web`** (`ubuntu-latest`): `deno task check`, `deno lint`, `deno task test`, `npm run build`
- **`monbot`** (`ubuntu-latest`): `deno task check`, `deno test --frozen`
- **`python`** (`ubuntu-latest`): `compileall`, `python/` (включая Python ↔ TypeScript parity), `monbooru-streaming/`, `verify_regressor.py`
- **`monembeddb`** (`ubuntu-latest`): `cargo clippy -D warnings`, `cargo test`
- **`rust-infer`** (`macos-latest`): `cargo clippy --all-features -D warnings`, `cargo test --all-features`, release check `v06,metal`
- **`apple-apps`** (`macos-latest`): `swift test`, release-сборка `MonLearner.app`, сборка `MonLearnerIOS.xcodeproj`
- **`android-app`** (`ubuntu-latest`): `./gradlew :app:assembleDebug :app:assembleRelease :app:testDebugUnitTest :app:lintDebug`

Локальный прогон всего набора одной командой:

```sh
bash monbooru-streaming/check-local.sh
```

## Лицензия

Код MonLearner распространяется под лицензией [MIT](LICENSE). Сторонние веса энкодеров не входят в репозиторий и загружаются отдельно под собственными лицензиями (SigLIP 2 — [Apache-2.0](rust-infer/licenses/Apache-2.0.txt), DINOv3 — [DINOv3 License](rust-infer/licenses/DINOv3.md)).
