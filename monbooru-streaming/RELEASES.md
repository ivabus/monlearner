# Выкладка MonLearner на macOS ARM

Общий Metal-скорер и его голову выкладываем как **один релиз**. MonEmbedDB, Monbooru и monstream — отдельные сервисы со своими конфигурациями и состоянием; их не нужно обновлять при каждом переобучении. Рабочая БД, токены и конфиги не входят в артефакты.

## Однократная миграция скорера

1. Запланируйте окно обслуживания. Приостановите запуск `monstream` и дождитесь завершения цикла. Сохраните текущие launchd/Nix-конфиги и локальные копии действующих артефактов. Перед миграцией данных делайте отдельные согласованные копии SQLite и всех трёх LMDB-окружений с остановленными писателями.
2. Как пользователь скорера подготовьте релизный каталог. В примере замените `/path/to/...` на действующие пути. Не удаляйте исходные файлы до проверки новой конфигурации.

   ```sh
   ROOT="$HOME/mon/scorer-release"
   install -d -m 700 "$ROOT" "$ROOT/releases" "$ROOT/releases/bootstrap"
   install -m 500 /path/to/monlearner-v0.3-metal "$ROOT/releases/bootstrap/scorer"
   install -m 400 /path/to/current-head.safetensors "$ROOT/releases/bootstrap/head.safetensors"
   install -m 500 /path/to/launch-scorer.sh "$ROOT/launch-scorer.sh"
   ln -s releases/bootstrap "$ROOT/current"
   ```

3. На `effundam-x` добавьте [описание скорера и MonEmbedDB](effundam-x-launchd.nix) в `launchd.daemons` в `machines/effundam-x/services.nix`. Это системные LaunchDaemons `org.nixos.monlearner-scorer` и `org.nixos.monembeddb`, работающие от `ivabus`; Monbooru (`org.nixos.mon`) и monstream (`org.nixos.monstream`) уже под nix-darwin. В `[recommendation]` Monbooru укажите абсолютный `$ROOT/current/head.safetensors`; URL, LMDB и токены остаются прежними. `launch-scorer.sh` разрешает `current` один раз и передаёт скореру пару из одного каталога.

   Перед активацией соберите и проверьте именно согласованное изменение Nix, не применяйте весь грязный рабочий каталог ради двух служб. Для переключения нужен администратор: остановите старые GUI-агенты `dev.ivabus.monlearner-scorer` и `dev.ivabus.monembeddb` через `launchctl bootout gui/<uid>/<label>` **перед** запуском системных демонов, иначе они будут конкурировать за порты и каталог LMDB. Сохраните старые plist и настройки Monbooru для обратного переключения. Проверьте через `./monctl status`, что живёт системный скорер с той же ревизией, и через `./monctl restart` — что Metal-скоринг и MonEmbedDB работают вне GUI-сессии. Только после проверок уберите старые GUI-агенты из автозапуска. Если проверка провалилась, остановите новые системные демоны, восстановите старую конфигурацию Monbooru и загрузите прежние агенты; не запускайте оба варианта одновременно.
4. Для TTL сначала обновите `monstream`, затем установите форк Monbooru с `protected_tag_names`, `retention_rejected_before` и `retention_recommended_before` в `DELETE /api/v1/images/{id}/guarded`. Новый импортёр со старым сервером пропускает очистку; не запускайте старый импортёр с обновлённым API. Очистка действует только в `streaming`: `recommended:false` — 48 часов, `recommended:true` и `recommended:maybe` — 120 часов с момента добавления. Нет сохранённой рекомендации — нет удаления. `meta:train`, `meta:import`, `meta:no_import`, `meta:train_import` и `meta:validation` защищены на сервере в транзакции удаления. Пересчёт X/Y обновляет теги и больше сам не удаляет карточки.

## Выкладка v0.5 с полной RBF

При переходе с v0.3 проверьте пару локально и выкладывайте бинарник и голову **вместе**: старый скорер не читает новый формат. Если v0.5 уже запущен, для обновления весов X/Y и импорта используйте `./monctl deploy --checkpoint head.pt --import-checkpoint .monlearner/import-model.pt` без `--scorer-binary`: выкладка проверит версию живого скорера и переиспользует бинарник без создания второй копии.

```sh
RBF=.monlearner/import-sweep-dec08/kernel-ridge-refined.pt
SCORER=rust-infer/dist/monlearner-v0.5-metal
./monctl check --local --import-checkpoint "$RBF" --scorer-binary "$SCORER"
./monctl deploy --import-checkpoint "$RBF" --scorer-binary "$SCORER"
./monctl status
```

В живом `/health` ожидаются `architecture: "0.5"`, `kernel_ridge: true` и прежний `cache_batch_limit: 512`. Для отката используется обычный `./monctl rollback`, который возвращает предыдущую согласованную пару.

## Выкладка v0.6 с регрессором импорта

Перед переходом обновите `monstream` и `$ROOT/launch-scorer.sh`. Лаунчеру нужен `python3` в `PATH` службы. Он читает версию из головы Safetensors и передаёт `--architecture` первым аргументом скорера. Выкладывайте голову v0.6 вместе с `rust-infer/dist/monlearner-v0.6-metal`. Перед выкладкой проверьте, что `--model-info` без указания версии сообщает `0.6`, как требует `monctl`.

В `/health` проверьте `architecture: "0.6"` и `import_score_mode: "regression"`. Диапазон `import_score` для v0.6 — `[-10, +10]`, для v0.3 и v0.5 — `[0, 1]`. Оценки X/Y сохраняют прежнюю шкалу. Для отката используйте `./monctl rollback`.

## Обычный релиз и откат

```sh
python3 -m unittest discover -s monbooru-streaming -p 'test_*.py'
./monctl status
./monctl check
./monctl deploy
# Только при обновлении бинарника (тот же флаг есть у check):
./monctl deploy --scorer-binary rust-infer/dist/monlearner-v0.3-metal
# Перезапуск без изменения релиза, затем при необходимости откат:
./monctl restart
./monctl rollback
```

`check --local` сверяет чекпойнты без SSH. Обычный `check` также сравнивает кандидата с активным релизом и показывает план перезапуска. `status --json` и `check --json` возвращают полные хеши и подходят для CI; в терминале хеши сокращены, цвет отключается через `NO_COLOR=1`. `status` отдельно проверяет флаг настройки MonEmbedDB у скорера и `/health` самого MonEmbedDB. Чтение векторов подтверждает smoke при выкладке, не `status`.

Смена головы, явный `restart` и `rollback` перезапускают скорер, Monbooru и monstream. Выкладка идентичных артефактов ничего не перезапускает; при нездоровом сервисе используйте явный `restart`. Если изменился только бинарник, перезапускается только скорер. Завершения импортного цикла не ждём: `kickstart -k` прерывает его и запускает заново с сохранённой SQLite-очередью. Если занята блокировка релиза, команда возвращает ошибку. MonEmbedDB и Telegram-бот не перезапускаются при смене головы.

После смены головы (в том числе только модели импорта) Monbooru при запуске сразу начинает пересчитывать `recommended:true/maybe/false` для всех поддерживаемых изображений Inbox в `streaming` и `default`. Открывать галереи, включать `warm_cache` или ждать цикла monstream не нужно. Сначала идут батчи по кешированным эмбеддингам обеих галерей, затем — доступные оригиналы для промахов. При перезапуске уже сохранённые оценки той же ревизии и SHA-256 пропускаются. Успешный `deploy` не означает, что весь Inbox уже обработан: в журнале Monbooru начало отмечено `refreshing Inbox recommendations`, итог прохода — `Inbox recommendation pass`. Для включения требуется один раз установить обновлённый бинарник **Monbooru**; `monctl deploy` сам его не обновляет.

Для нативного переноса одобренных карточек сначала обновите Monbooru с `POST /api/v1/images/{id}/transfer-copy` и `GET /api/v1/images/{id}/verify-file`, затем перезапустите веб-сервер MonLearner после завершения активных задач. Существующая очередь в SQLite продолжит обработку с записанных шагов. Этот релиз не требует смены модели, обновления скорера или миграции БД.

Для запуска системного задания monstream из SSH-сессии добавьте в `services.nix` узкое правило nix-darwin (не общий доступ к `launchctl`):

```nix
security.sudo.extraConfig = lib.mkAfter ''
  ivabus ALL=(root) NOPASSWD: /bin/launchctl kickstart -k system/org.nixos.monstream
'';
```

До активации правила `monctl status` покажет отсутствие права, а изменяющие команды завершатся до переключения релиза или остановки сервисов.

На сервере проверяются SHA-256, подпись обновлённого бинарника и совместимость пары. Деплой под `flock` релиза записывает `pending` на старый релиз, атомарно меняет `current`, перезапускает скорер и проверяет ревизию, устройство и import score синтетического PNG по MD5 через MonEmbedDB. После `/health` перезапущенного Monbooru запускается новый цикл monstream; завершения цикла не ждём. При обычной ошибке скрипт возвращает старый релиз; если сессия оборвалась или перезапуск при откате не удался, `pending` остаётся и новый релиз блокируется до `--rollback`. Не запускайте ручной `kickstart` параллельно с выкладкой. Не удаляйте каталоги, на которые указывают `current`, `previous` или `pending`; чистите старые каталоги только вне окна выкладки. `--runtime` — отдельный legacy-путь для локального скорера monstream, не часть этой процедуры.

## Независимая выкладка

Бинарник скорера отделён от весов энкодеров (~1,5 ГБ): DINOv3 и SigLIP 2 хранятся в общем каталоге `~/mon/scorer-release/encoders/` и загружаются один раз через `./monctl deploy-encoders` (или автоматически при первом `deploy` / `deploy-binary` нового компактного бинарника). `launch-scorer.sh` передаёт `MONLEARNER_WEIGHTS_DIR="$root/encoders"`, а сам бинарник также умеет находить `../../encoders` автоматически, поэтому откат на старый монолитный бинарник остаётся полностью совместимым.

```sh
# Однократная загрузка/проверка раздельных весов энкодеров:
./monctl deploy-encoders
# Не переэкспортирует и не меняет рабочую голову (передаёт ~10–15 МБ):
./monctl deploy-binary rust-infer/dist/monlearner-v0.5-metal
# Бот и импортёр — отдельные артефакты существующих launchd jobs.
uv run --locked python monbooru-streaming/deploy_component.py status
uv run --locked python monbooru-streaming/deploy_component.py deploy monbot ../monbot/monbot
uv run --locked python monbooru-streaming/deploy_component.py deploy monstream monbooru-streaming/import_danbooru.py
```

На хосте `~/mon/scorer-release/components.json` хранит подтверждённые SHA-256 и результат проверки запуска бота и импортёра. `status` дополнительно считает фактические хеши файлов и читает активную пару скорера из `current`. Отсутствие записи в манифесте не означает, что сервис не установлен: старые артефакты могли быть разложены вручную. Проверка бота ждёт запуска Telegram polling, проверка импортёра — открытия SQLite и получения ревизии скорера; это не подтверждение завершения всего цикла.

Выкладка использует общий lock, временный файл, сверку SHA-256 и атомарную замену. При обрыве SSH с `component-pending.json` выполните `uv run --locked python monbooru-streaming/deploy_component.py recover`. При подтверждённой выкладке предыдущий артефакт остаётся рядом как `.deploy-backup-<SHA-256>`; для отката используйте `uv run --locked python monbooru-streaming/deploy_component.py rollback monstream` или `rollback monbot`. Очищайте старые копии вне выкладки и не удаляйте копию, указанную в pending. Эта команда не меняет plist, Nix-конфигурацию, токены и базы данных. Monbooru и MonEmbedDB мигрируют отдельно.

## Рекомендуемая схема доставки

- Версионировать Nix/launchd вместе с совместимостью API сервисов: версия Monbooru для retention, версия энкодеров и схема MonEmbedDB, ожидаемые launchd labels и настройки readiness. На хосте держать только конфигурацию и ссылки на токены, без их содержимого.
- Локальную проверку всего набора запускайте через `bash monbooru-streaming/check-local.sh` (Monbot рядом либо `MONBOT_DIR`). В CI добавьте Metal smoke и сравнение Python/Rust на macOS ARM. Публиковать неизменяемые артефакты с manifest: SHA-256, ревизии исходников, версия схемы и совместимые версии соседних сервисов. Хранить хотя бы предыдущий подтверждённый релиз.
- Обновлять MonEmbedDB отдельно и сначала проверять миграцию/восстановление на копии БД. Не совмещать несовместимую смену схемы хранения с выкладкой головы. Если меняются эмбеддинги, использовать новый namespace или каталог, а не переиспользовать старые векторы.
- MonEmbedDB пока предполагает выделенный доверенный хост и loopback; не публиковать его через прокси без авторизации. Для общего хоста отдельно защитить путь записи и обновить всех клиентов в одном релизе.
