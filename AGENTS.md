# AGENTS.md

Руководство для ИИ-агентов, работающих с репозиторием **MonLearner** (`ivabus/monlearner`, публичный MIT-репозиторий).

## 1. Как общаться и работать с пользователем

- **Язык**: русский, кратко, прямо и по делу, без воды и лишних вступлений.
- **Стиль запросов**: пользователь часто даёт короткие директивы («делай», «коммить», «разгреби», «как щас дела?», «посворми»). Если намерение однозначно — выполняй сразу; если есть развилка с заметной ценой ошибки — задай короткий конкретный вопрос.
- **Параллелизм**: для крупных многофайловых изменений, аудитов (HIG, баги, перф, регрессии) и массовых правок используй параллельных воркеров/субагентов, когда это уместно.
- **Факты вместо предположений**: проверяй живое состояние (тесты, логи, метрики, сервер), не выдумывай цифры и не оставляй незапущенные проверки.
- **Публичный репозиторий**: `ivabus/monlearner` открыт на GitHub под MIT. **Никогда** не коммить:
  - токены и конфиги (`api.token`, `.monlearner/`, `monbooru.json`, `danbooru.json`),
  - Apple `DEVELOPMENT_TEAM` в `ios/MonLearnerIOS.xcodeproj/project.pbxproj` (Xcode добавляет его локально при сборке на устройство — всегда проверяй `git diff` перед `git add`),
  - личные Telegram ID, приватные пути/ключи.

## 2. Словарь проекта («с полуслова»)

| Термин | Значение в проекте |
| --- | --- |
| **X / Y** | Две оси оценки в `[-10, +10]`: `X` = стиль (`style`), `Y` = качество (`quality`). Модель — `head.pt` (две MLP `512 → 512` поверх `fusion-v03`). |
| **Z / Импорт / Рекомендатель** | Третья ось `import_score` в `[-10, +10]` (регрессор `v0.6`, ансамбль MLP в `.monlearner/import-model.pt`). |
| **Энкодеры (`fusion-v03`)** | `DINOv3 ViT-B/16` (768d) + `SigLIP 2 Large 384` (1024d) = 1792d вектор; кешируются в `MonEmbedDB`. |
| **Галереи Monbooru** | `default` (основная коллекция) и `streaming` (автопоток из Danbooru). Служебные теги: `meta:train`, `meta:train_import`, `meta:validation`, `meta:import`, `meta:no_import`, `meta:streaming`. |
| **Арена** | Парные сравнения (`arena-items.csv`, `arena-matches.csv`), пересчёт через Bradley–Terry MAP + пружинные связи для вариантов (`arena-variant-groups.json`, `arena-variants.json`). Подрежимы: **Бой** (`mixed`, `smart`, `bridge`, `top`, `balanced`, `random`, слепой `challenger`), **Рейтинг**, **Цепи** (компоненты/циклы графа боёв), **Варианты**. |
| **Лента / Рекомендации** | Очередь разбора входящих из `streaming` (перенос в `default` / отклонение / пропуск), хранится в `.monlearner/dataset.sqlite3`. |
| **Зона сомнения** | Интервал `uncertainty_band` вокруг порога импорта (`threshold`); метрики `Auto-Precision`, `Auto-Recall`, доля автоошибок. |
| **Дашик / Обзор** | Страница `/dashboard` (Web) и `DashboardView` (macOS/iOS) поверх `GET /api/dashboard`. |
| **Инспектор** | Сквозная панель свойств текущей картинки (превью, X/Y/Z, Арена, художник, теги, похожие, переход в хитмап). Обязан автоматически следовать за активной картинкой во всех разделах. |
| **SFW / Только SFW** | Глобальный режим (`.monlearner/sfw.json`), фильтрующий выборки до `rating:general`. |
| **Хитмапы** | Субпиксельные `48×48` карты вклада областей (`python/inference.py`), режим `24×24` намеренно убран. |
| **Просмотр** | Галерейный просмотрщик/слайдшоу с поиском по тегам Monbooru и фильтром вариантов (в стиле `monnote`). |

## 3. Структура репозитория

- `web/` — Deno TypeScript HTTP API-сервер (`web/server/`), SQLite-журнал (`dataset.sqlite3`), React + Gravity UI фронтенд (`web/pages/`, `web/client/`).
- `macos/` — нативное приложение **macOS 27** (Swift 6, SwiftUI, AppKit, SceneKit) и переиспользуемые пакеты `MonLearnerCore` + `MonLearnerUI`.
- `ios/` — универсальное приложение **iOS / iPadOS 27** (`MonLearnerIOS.xcodeproj`), переиспользует `MonLearnerCore` и `MonLearnerUI`.
- `python/` — PyTorch MPS/CPU обучение (`cli.py`, `train_import.py`, `import_regressor.py`), инференс и `48×48` хитмапы (`inference.py`), Арена BT-MAP, кластеризация (`concepts.py`), семантический поиск SigLIP 2, ONNX-экспорт.
- `rust-infer/` — нативный Candle Metal/Accelerate HTTP/CLI скорер (`v0.6`, hot-reload головы через `POST /admin/reload-head`) и экспорт голов `export_head.py`.
- `monembeddb/` — Rust + Axum + LMDB (`heed`) + ARM64 NEON хранилище эмбеддингов и косинусного поиска.
- `monbooru-streaming/` — потоковый импортёр `import_danbooru.py`, TTL-очистка, пересчёт `rescore_gallery.py`, дедупликация `dedup_galleries.py`, CLI управления и экспорта `./monctl` (`monctl.py`, `deploy_model.py`, `export_gallery.py`).
- `monbot/` — Telegram-бот на Deno + grammY для разбора `streaming`.
- `monbooru/` — git submodule (форк `ivabus/monbooru`, ветка `numeric-model-tags`).

## 4. Топология продакшна и `./monctl`

- **Сервер**: Apple Silicon Mac `effundam-x.local` (8 GB RAM, macOS / `nix-darwin`).
  - Живой MonLearner: `/Users/ivabus/mon/monlearner` (порт `127.0.0.1:8766`, снаружи через Caddy: `https://monlearner.ivabus.dev`, авторизация Bearer-токеном из `api.token` / cookie).
  - Сопутствующие сервисы на том же хосте: Monbooru (`:8455`, публично `https://mon.ivabus.dev`), общий Metal-скорер (`:18457`, релизы в `/Users/ivabus/mon/scorer-release/`), MonEmbedDB (`:18458`), `monstream` (launchd).
  - Описание сервисов: `/etc/nix-darwin/machines/effundam-x/services.nix` на сервере (применяется через `darwin-rebuild switch`).
- **Ноутбук**: используется для разработки, сборки macOS/iOS-клиентов, Rust-бинарников и запуска `./monctl`. Постоянный локальный Deno-сервер на ноуте не держится — актуальные чекпойнты, `ratings.csv`, Арена и `dataset.sqlite3` живут на `effundam-x.local`.
- **Поведение `./monctl`**:
  - С ноута команды `status`, `restart`, `rollback`, `check`, `deploy`, `deploy-head`, `doctor`, `export` (и `shadow-eval`, если кандидат не локальный) **по умолчанию работают с удалённым сервером `effundam-x.local`**.
  - Для локальной работы с файлами ноута передавай `--local` (или явные локальные `--checkpoint`, `--import-checkpoint`, `--data`, `--ratings`).
  - На самом `effundam-x.local` `deploy_model.py` автоматически определяет локальный хост (`is_local_host()`) и выполняет операции напрямую без SSH-на-себя.
  - `./monctl export` выгружает `default.csv`, `import.csv`, `ratings.csv`, файлы Арены (`arena-items.csv`, `arena-matches.csv`, `arena-meta.json`, `arena-variant-groups.json`, `arena-variants.json`, `arena-validation.json`) и консистентный SQLite-снапшот `dataset.sqlite3` в `export/`.

## 5. Дизайн и UX-принципы (macOS 27 / iOS 27 / Web)

- **Платформенный таргет**: строго **macOS 27** и **iOS / iPadOS 27** (совместимость ниже 27 не нужна). Используй нативный **Liquid Glass** и строгий **Apple HIG**.
- **Минимум визуального шума**: системные базовые цвета, правильная семантика (например, «Отклонить» — красный/destructive), деликатные микро-анимации, ровные сетки (`Grid` / `GridRow` в SwiftUI для карточек и KPI).
- **Отзывчивость прежде всего**:
  - В Арене никаких искусственных пауз при переходе, оптимистичный показ следующей пары + упорядоченная очередь отправки голосов; на iOS не вешать `doubleTap` поверх тапа выбора (иначе UIKit ждёт ~350 мс).
  - Без лишней пагинации — автоматическая подгрузка следующей порции; запоминать пользовательские настройки видов.
  - На компактном iPhone не перекрывать превью изображения плавающими панелями управления (как в `InferenceView` — контролы под изображением).
- **Инспектор**: должен синхронно следовать за текущей картинкой во всех экранах; неактивные вкладки iOS `TabView` не должны перезаписывать `inspectedImage`.
- **3D-карта**: `X` и `Y` лежат в горизонтальной плоскости, `Z` (`import_score`) — высота; плавное управление жестами.
- **SFW-безопасность**: Дашборд (`DashboardView` / `/dashboard`) и обзорные метрики не должны показывать NSFW-превью; глобальный тумблер SFW должен уважаться везде.

## 6. Инварианты и известные грабли

1. **Совместимость голов (`head.pt` ↔ `import-model.pt`)**: `import-model.pt` содержит замороженные веса X/Y. После переобучения X/Y обязательно переобучить рекомендатель перед `./monctl deploy` (иначе `deploy_model.py` заблокирует выкладку).
2. **8 GB RAM (ноут и `effundam-x.local`)**: не запускать одновременно тяжёлые `xcodebuild`, `cargo build --release` и обучение PyTorch. При запуске CLI `xcodebuild` всегда передавай отдельный `-derivedDataPath`, чтобы не конфликтовать с открытым Xcode.
3. **Swift 6.3 / Xcode 26.6 (GitHub Actions runner)**: не передавать bare method reference в `Binding(..., set: someMethod)` для enum-методов — вызывает краш `swift-frontend` IRGen; всегда оборачивай в замыкание `set: { someMethod($0) }`.
4. **Float32 на Linux x86_64 в CI**: в `python/concepts.py` (`_kmeans`) и аналогичных критериях остановки используй допуск (например, `<= 1e-10`), не строгое сравнение с нулём.
5. **Submodule `monbooru`**: тесты `monbooru-streaming/test_rescore_gallery.py` читают `monbooru/internal/db/schema.sql`, поэтому submodule должен быть инициализирован (и в CI `submodules: true`).
6. **Parity Python ↔ TypeScript**: при изменении формул BT-MAP, калибровки, скоринга или фильтров обязательно гоняй parity-тесты в `python/` и `web/`.

## 7. Команды проверки и CI

В [.github/workflows/ci.yml](.github/workflows/ci.yml) 6 обязательных контуров (`web`, `monbot`, `python`, `monembeddb`, `rust-infer`, `apple-apps`). Все должны оставаться зелёными.

```sh
# Весь локальный набор сразу
bash monbooru-streaming/check-local.sh

# Web (Deno + React)
deno task --config web/deno.json check
deno lint web/
deno task --config web/deno.json test
deno task --config web/deno.json build

# Python и streaming
uv run --locked python -m unittest discover -s python -p 'test_*.py'
uv run --locked python -m unittest discover -s monbooru-streaming -p 'test_*.py'

# Rust
cargo clippy --manifest-path monembeddb/Cargo.toml --all-targets -- -D warnings && cargo test --manifest-path monembeddb/Cargo.toml
cargo clippy --manifest-path rust-infer/Cargo.toml --all-targets --all-features -- -D warnings && cargo test --manifest-path rust-infer/Cargo.toml --all-features

# macOS / iOS (Swift 6)
swift test --package-path macos
```

Перед коммитом проверяй `git status -s` и `git diff` (особенно `ios/MonLearnerIOS.xcodeproj/project.pbxproj`).
