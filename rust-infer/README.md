# MonLearner Inference

Движок MonLearner — исполняемый файл для macOS на Apple Silicon (`arm64`) без встроенных весов энкодеров. Задайте каталог весов через `--weights-dir` или `MONLEARNER_WEIGHTS_DIR`. По умолчанию движок ищет веса в `encoders/` рядом с релизом или в `.monlearner/`. При первой загрузке энкодеров движок параллельно проверяет SHA-256 файлов DINOv3 и SigLIP 2, затем открывает их через `mmap`. Обученная голова поставляется отдельно в `dist/monlearner-head-*.safetensors`. По умолчанию движок работает локально на CPU через Candle и Apple Accelerate.

```sh
./rust-infer/build-macos.sh
uv run --locked python rust-infer/export_head.py --checkpoint head.pt
./rust-infer/dist/monlearner-v0.3 --head ./rust-infer/dist/monlearner-head-v0.3.safetensors ./image.jpg ./another.webp
./rust-infer/dist/monlearner-v0.3 --head ./rust-infer/dist/monlearner-head-v0.3.safetensors - < ./image.png
./rust-infer/dist/monlearner-v0.3 --model-info
uv run --locked python rust-infer/verify.py
```

Для каждого изображения выводится отдельная строка JSON с полями `file`, `x` и `y`. `x` — «Нравится стиль», `y` — «Нравится картинка». Баллы лежат от −10 до +10. Можно передать несколько путей за один запуск, чтобы загрузить веса один раз. Ошибки отдельных файлов выводятся в stderr, остальные файлы обрабатываются дальше, а общий код выхода показывает наличие ошибок.

Поддерживаются JPEG, PNG, WebP, GIF, BMP, TIFF, AVIF и JPEG XL. Для анимации используется первый кадр. Движок учитывает ориентацию изображения и накладывает прозрачность на белый фон.

Для `--stream` передавайте по одному пути в виде JSON-строки на строку stdin. Ответ содержит `file`, `x` и `y` с неокруглёнными оценками или `file` и `error` при ошибке изображения. Модель загружается один раз и обрабатывает следующие строки до закрытия stdin.

### v0.6: регрессор импорта Arena

v0.6 использует энкодеры, эмбеддинги MonEmbedDB и замороженную голову X/Y из v0.3. Для экспорта нужен чекпойнт `xy-style-import-regressor-v1` с визуальным классификатором rating. Укажите `--output`, чтобы сохранить голову v0.6 отдельно от стандартного файла `monlearner-head-import.safetensors`.

```sh
./rust-infer/build-macos.sh --v0.6 --metal
uv run --locked python rust-infer/export_head.py --architecture 0.6 --import-checkpoint .monlearner/import-model.pt \
  --output rust-infer/dist/monlearner-head-v0.6.safetensors
./rust-infer/dist/monlearner-v0.6-metal --model-info
./rust-infer/dist/monlearner-v0.6-metal --device metal \
  --head rust-infer/dist/monlearner-head-v0.6.safetensors ./image.jpg
```

Для CPU соберите `./rust-infer/build-macos.sh --v0.6` и запустите `./rust-infer/dist/monlearner-v0.6` без `--device metal`. Обе сборки (`monlearner-v0.6` и `monlearner-v0.6-metal`) по умолчанию выбирают архитектуру `0.6`, в том числе для `--model-info`. Флаг `--architecture 0.6` при запуске не нужен.

В ответах CLI и HTTP, а также в `/health` поле `import_score_mode: "regression"` указывает на шкалу Arena. Для каждого изображения JSON содержит средний балл ансамбля `import_score` от −10 до +10 и стандартное отклонение оценок его сетей `import_std` в тех же баллах. Если все сети дали одинаковую оценку, `import_std` равен 0. Порог `import_threshold` и границы зоны сомнения `import_band` (если заданы) используют ту же шкалу. Значения могут быть отрицательными.

`verify_regressor.py` проверяет метаданные и тензоры экспорта на синтетическом чекпойнте. С флагом `--binary` скрипт дополнительно сравнивает оценки CLI и HTTP на CPU с PyTorch и проверяет `/health`. Для этого нужен собранный MonEmbedDB (по умолчанию `monembeddb/target/debug/monembeddb`, другой путь задаётся через `--store`).

```sh
uv run --locked python rust-infer/verify_regressor.py
uv run --locked python rust-infer/verify_regressor.py --binary rust-infer/dist/monlearner-v0.6-metal
```

### v0.5: полная RBF-голова импорта

v0.5 использует те же DINOv3, SigLIP 2, разрешение, формат эмбеддингов MonEmbedDB и веса X/Y `1792 → 512 → 512 → 1`, что и v0.3. Меняется только импорт: полная RBF с 14 861 опорой из обученной модели, визуальный rating, отдельная L2-нормализация DINOv3/SigLIP, Platt и порог из чекпойнта. CPU и Metal поддерживаются. `/health` сообщает `architecture: "0.5"` и `kernel_ridge: true`; лимит `/score-batch` по MD5 остаётся 512.

```sh
RBF=.monlearner/import-sweep-dec08/kernel-ridge-refined.pt
./rust-infer/build-macos.sh --v0.5 --metal
uv run --locked python rust-infer/export_head.py --architecture 0.5 \
  --import-checkpoint "$RBF" --output rust-infer/dist/monlearner-head-v0.5.safetensors
uv run --locked python rust-infer/verify_rbf_batch.py --checkpoint "$RBF"
```

Для проверки используются отдельный временный MonEmbedDB и локальный скорер; `--features` позволяет передать `features.pt` из эксперимента вместо синтетических эмбеддингов. Чтобы измерить задержку попаданий при промахах, добавьте `--device metal --mixed-samples 20`: после прогрева каждый запрос на 8 MD5 отправляется через 50 мс после запроса на 8 новых JPEG. Скрипт печатает p50/p95 для попаданий и p50 для промахов. Для выкладки см. [RELEASES.md](../monbooru-streaming/RELEASES.md). v0.3 остаётся доступной отдельно.

### Оценка импорта в v0.3

Экспорт объединяет четыре эксперта, центроиды, итоговую MLP, визуальный классификатор rating и замороженную голову X/Y. Рантайм вычисляет балл top-2 и передаёт его в итоговую MLP вместе с эмбеддингом картинки и визуальным rating. Ширины итоговой MLP читаются из экспортированного файла. Для ранее экспортированных моделей действует `32 → 32`. Файл передаётся как обычный `--head`. Клиенту достаточно пути к картинке или MD5 для поиска в хранилище. `/health` возвращает `stacked_moe: true` для этой модели.

Для чекпойнта `calibrated-visual-moe-v1` скорер усредняет логиты двух ближайших экспертов и применяет коэффициенты Platt из файла головы. Порог и границы зоны сомнения хранятся на шкале калиброванных вероятностей. `/health` возвращает `calibrated_moe: true`.

Для обычного ансамбля `rating-ensemble-v1` с Platt экспорт сворачивает масштаб и сдвиг в последний линейный слой. Rust вычисляет калиброванную вероятность стандартным выходом, а из файла головы берёт порог и зону сомнения.

```sh
uv run python rust-infer/export_head.py --import-checkpoint .monlearner/import-model.pt
./rust-infer/dist/monlearner-v0.3 --head ./rust-infer/dist/monlearner-head-import.safetensors \
  ./image.jpg
```

В JSON дополнительно возвращаются `import_score`, `import_threshold`,
`import_band` (границы «Сомнительно», если они рассчитаны) и `sha256`
оригинала. При заданном `MONEMBEDDB_URL` рантайм v0.3 читает и сохраняет
FP32-векторы по MD5 через [MonEmbedDB](../monembeddb/README.md).

Режим `--parallel-stream N` принимает JSON-объекты с полями `id`, `file` и
`sha256`. Ответы могут приходить в другом порядке. Энкодеры загружаются
при первом промахе в хранилище и используются всеми потоками процесса.

## HTTP-скорер

HTTP-режим работает на loopback и требует bearer-токен из файла. Токен
содержит от 32 букв или цифр.

```sh
MONEMBEDDB_URL=http://127.0.0.1:18458 \
  ./rust-infer/dist/monlearner-v0.3-metal --device metal \
  --head ./rust-infer/dist/monlearner-head-import.safetensors \
  --embedding-batch 2 --http 127.0.0.1:18457 4 /path/to/scorer.token
```

- `GET /health` сообщает версию модели, лимиты и доступность хранилища и скоринга. Поле `hot_reload: true` означает, что голову можно заменить без остановки скорера.
- `POST /score` принимает JSON с абсолютным путём `file` и необязательными `md5` и `sha256` оригинала.
- `POST /score-batch` принимает до 512 объектов с `md5` для чтения эмбеддингов из MonEmbedDB. `sha256` можно передать для проверки соответствия. При промахе возвращается `cache_miss: true`. Если в массиве есть `file`, лимит составляет 8 объектов.
- `POST /score-idle-batch` возвращает HTTP 429 при занятом оценщике. Размер пакета с файлами ограничен `--embedding-batch`. Для MD5 действует `cache_batch_limit` из `/health`.
- `POST /v1/embeddings` принимает оригинал в теле, до 64 МиБ, и возвращает два нормализованных FP32-вектора для v0.3. Этот маршрут доступен и с обычной X/Y-головой. Запись ответа в MonEmbedDB выполняет сам вызывающий сервис.
- `POST /v1/heatmap?head=x|y|import|rank&subpixel=2` принимает оригинал в теле (до 64 МиБ) и опциональный `rating`, возвращает субпиксельную карту влияния `48×48` (`subpixel=2`) или `24×24` (`subpixel=1`), используя уже загруженные энкодеры процесса.

`--embedding-batch` задаёт размер батча энкодеров от 1 до 4, по умолчанию 2. Для файлов без MD5 скорер сам вычисляет дайджесты и ищет их пакетом; переданный MD5 всё ещё позволяет пропустить чтение файла при попадании. На промахах декодирование и resize следующих файлов перекрываются с расчётом эмбеддингов. Между мини-батчами обрабатывается до одного ожидающего foreground-запроса только по хешам (при нескольких HTTP-воркерах). Запросы к новому MonEmbedDB получают бинарные FP32-векторы, к прежней версии — JSON; внешний формат ответа скорера не меняется.

### Горячая замена головы

Отправьте `POST /admin/reload-head` с тем же bearer-токеном и JSON `{"head":"/absolute/path/head.safetensors"}`. Путь должен быть абсолютным на машине скорера. Пустой объект `{}` перечитывает текущий файл.

Скорер проверяет совместимость новой головы, прогревает её и атомарно переключает модель. Уже принятые запросы завершаются со старой головой, новые используют обновлённую. Энкодеры остаются в памяти. При успехе ответ содержит `ok: true`, `revision`, `rating_revision` и `import_score_mode`. При ошибке загрузки прежняя голова остаётся активной.

## Архитектура v0.2

В v0.2 используются DINOv3 ViT-B/16 и SigLIP 2 Base на 224×224. Каждая голова использует LayerNorm и слои `1536 → 1024 → 1024 → 1` с GELU и сигмоидой на выходе.

```sh
./rust-infer/build-macos.sh --v0.2
uv run --locked python rust-infer/export_head.py --architecture 0.2 --checkpoint head-v0.2.pt
./rust-infer/dist/monlearner-v0.2 --architecture 0.2 --head ./rust-infer/dist/monlearner-head-v0.2.safetensors ./image.jpg
uv run --locked python rust-infer/verify.py --architecture 0.2
```

## Архитектура v0.1

1. Изображение масштабируется бикбутически с сохранением пропорций и дополняется полями до 224×224. Для каждого энкодера используются его параметры нормализации.
2. DINOv3 ViT-B/16 LVD-1689M даёт среднее по патчам 12-го блока. SigLIP 2 Base WebLI даёт вектор из штатного attention pooling.
3. Два вектора по 768 элементов нормализуются отдельно и объединяются. После общей LayerNorm линейная голова преобразует 1536 признаков в две оценки, которые ограничиваются диапазоном −10…+10.

При запуске движок сверяет версию архитектуры, формат головы, точную сигнатуру энкодеров и размеры тензоров. Команда `--model-info` показывает ожидаемые значения. Голова обучается с Huber loss и равными весами всех оценок.

Полные условия использования встроенных весов доступны через `--licenses`. [DINOv3 ViT-B/16](https://huggingface.co/timm/vit_base_patch16_dinov3.lvd1689m) · [SigLIP 2 Base](https://huggingface.co/timm/vit_base_patch16_siglip_224.v2_webli) · [SigLIP 2 Large](https://huggingface.co/timm/vit_large_patch16_siglip_384.v2_webli)

## Сборка и проверка

Сборка требует macOS, Command Line Tools и Rust с целью `aarch64-apple-darwin` и не требует скачивания 1,5 ГБ весов энкодеров (для загрузки весов с проверкой SHA-256 в `.monlearner` передайте `--download-weights`). Каталог весов при запуске задаётся через `--weights-dir` или `MONLEARNER_WEIGHTS_DIR` (также поддерживается `MONLEARNER_V01_ASSET_DIR`). Таблицы RoPE (`model/dino-rope-v0.*.safetensors`, ~38 КБ) встроены в бинарник.

```sh
rustup target add aarch64-apple-darwin
./rust-infer/build-macos.sh --v0.1
uv run --locked python rust-infer/export_head.py --architecture 0.1 --checkpoint head-v0.1.pt
uv run --locked python rust-infer/verify.py --architecture 0.1
```

`verify.py` сравнивает баллы с Python на тестовых картинках, проверяет stdin, ошибочный ввод и отказ при несовместимой голове. Можно передать ему пути к своим изображениям. Сборка нацелена на macOS 11 и новее.

Для головы с визуальным классификатором `rating` передайте ей соответствующий `--import-checkpoint`. Проверка сравнивает `import_score`, порог, границы сомнения и итоговую категорию Python и Rust HTTP. Каждый файл проверяется после промаха и попадания в кеш. Передайте дополнительные изображения, чтобы включить примеры рядом с порогами текущей модели.

Флаг `--decoder-import-tolerance` задаёт отдельный допуск для JPEG, AVIF и JPEG XL. При его использовании категория исходного файла должна совпасть, а скор на одинаковых RGB-пикселях по-прежнему проверяется с основным допуском.

```sh
uv run --locked python rust-infer/verify.py --head rust-infer/dist/monlearner-head-import.safetensors \
  --import-checkpoint .monlearner/import-model.pt --device cpu
uv run --locked python rust-infer/verify.py --head rust-infer/dist/monlearner-head-import.safetensors \
  --import-checkpoint .monlearner/import-model.pt --binary rust-infer/dist/monlearner-v0.3-metal --device metal
```

Для GPU соберите вариант с Candle Metal. Он использует ту же голову и поддерживает macOS 14 и новее. Скрипт сборки отключает использование Metal residency sets на macOS 14 через патч Candle. `--device metal` включает GPU, `--device cpu` выбирает CPU.

```sh
./rust-infer/build-macos.sh --metal
./rust-infer/dist/monlearner-v0.3-metal --device metal --head ./rust-infer/dist/monlearner-head-v0.3.safetensors ./image.jpg
uv run --locked python rust-infer/verify.py --binary rust-infer/dist/monlearner-v0.3-metal --device metal
```

На Metal для self-attention энкодеров используется Candle SDPA. Для финального attention pooling SigLIP 2 с одним запросом сохраняется обычный расчёт через softmax.

По умолчанию используется `--dtype fp32`. Для смешанной точности укажите `--device metal --dtype fp16` перед `--head`. Проекции энкодеров вычисляются в FP16, нормализация, голова и эмбеддинги MonEmbedDB остаются в FP32. На CPU доступен только FP32.

При проверке первой сборки разница в округлённых оценках для шести оригиналов из monbooru доходила до 0,04 балла на JPEG. При подаче одинаковых RGB-пикселей оценки для этих изображений совпали до двух знаков.

После переобучения архитектуры v0.1 экспортируйте `head-v0.1.pt` и передайте новый файл через `--head`. Экспорт проверяет вариант модели, размер входа, блок, функцию потерь и идентификаторы весов.

```sh
uv run --locked python rust-infer/export_head.py --architecture 0.1 --checkpoint head-v0.1.pt
```
