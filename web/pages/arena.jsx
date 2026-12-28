import {Text} from '@gravity-ui/uikit';
import {Action, Field, PageToolbar, Panel, SelectField} from '../components.jsx';

export const title = 'Арена · MonLearner';
export const script = 'arena';

function ArenaControls() {
  return (
    <div className="arena-controls">
      <div className="actions arena-filters">
        <div className="arena-tabs" role="group" aria-label="Раздел арены">
          <Action type="button" data-arena-tab="battle" selected aria-controls="arena-stage">Бой</Action>
          <Action type="button" data-arena-tab="leaderboard" selected={false} aria-controls="arena-leaderboard">Рейтинг</Action>
          <Action type="button" data-arena-tab="chains" selected={false} aria-controls="arena-chains">Цепи</Action>
          <Action type="button" data-arena-tab="variants" selected={false} aria-controls="arena-variants">Варианты</Action>
        </div>
        <SelectField aria-label="Источник" data-filter-source="">
          <option value="all">Весь пул</option>
          <option value="import_dataset">Датасет импортера</option>
          <option value="inbox">Из ленты</option>
        </SelectField>
        <SelectField aria-label="Галерея" data-filter-gallery="">
          <option value="all">Все галереи</option>
          <option value="default">default</option>
          <option value="streaming">streaming</option>
        </SelectField>
        <SelectField aria-label="Рейтинг изображения" data-filter-rating="">
          <option value="all">Все рейтинги</option>
          <option value="general">General</option>
          <option value="sensitive">Sensitive</option>
          <option value="questionable">Questionable</option>
          <option value="explicit">Explicit</option>
        </SelectField>
        <SelectField aria-label="Метка импорта" data-filter-label="">
          <option value="all">Все метки</option>
          <option value="1">meta:import</option>
          <option value="0">meta:no_import</option>
          <option value="unlabelled">Без метки</option>
        </SelectField>
      </div>
      <div className="actions arena-query-bar">
        <Field
          id="arena-monbooru-query"
          data-filter-query=""
          type="search"
          aria-label="Запрос Monbooru"
          placeholder="Запрос Monbooru (теги, artist:…, -meta:streaming)"
          autoComplete="off"
        />
        <label className="inline-checkbox" data-ingest-default-option="">
          <input type="checkbox" data-ingest-default="" autoComplete="off" /> Подтягивать из default по запросу
        </label>
        <label className="inline-checkbox" data-query-one-side-option="">
          <input type="checkbox" data-query-one-side="" autoComplete="off" /> Запрос только для одной картинки
        </label>
      </div>
      <div className="actions arena-modes" data-battle-controls="">
        <SelectField aria-label="Подбор пары" data-match-mode="">
          <option value="mixed">Смешанный (умные, равные и случайные пары)</option>
          <option value="balanced">Близкий Elo</option>
          <option value="random">Случайный</option>
          <option value="smart">Умный (мосты, порог и сомнения модели)</option>
          <option value="bridge">Сшивание цепей (связать оторванные)</option>
          <option value="top">Топы / Грандмастера (верхний эшелон)</option>
          <option value="challenger">Турнир моделей (Active vs .trained/)</option>
          <option value="placement">Калибровка новичка (4 боя по якорям)</option>
          <option value="gauntlet">Прокат · Царь горы (победитель остаётся)</option>
          <option value="cold_spots">Белые пятна (редкие визуальные области)</option>
          <option value="disputes">Спорные · Трибунал (апсеты, циклы, конфликт с Z)</option>
          <option value="redemption">Реабилитация (низкий Z/Elo против середнячков)</option>
          <option value="same_artist">Внутри художника (разные работы одного автора)</option>
        </SelectField>
        <SelectField aria-label="Расчёт рейтинга" data-rating-mode="">
          <option value="bt-map">Bradley-Terry онлайн</option>
          <option value="elo-replay">Elo онлайн</option>
        </SelectField>
        <label className="inline-checkbox" data-score-option="">
          <input type="checkbox" data-show-scores="" autoComplete="off" /> Показывать оценки до выбора
        </label>
      </div>
    </div>
  );
}

function BattleCard({side, label}) {
  return (
    <Panel className="arena-card" data-card={side}>
      <button type="button" className="arena-frame" aria-label={`${label} лучше`} disabled>
        <img alt="" hidden />
        <span data-preview-status="" role="status">Загружаю изображение…</span>
      </button>
      <div className="arena-caption">
        <strong className="arena-side">{label}</strong>
        <a data-original="" target="_blank" rel="noopener noreferrer" title="Открыть в Monbooru"></a>
        <span className="arena-badge" data-quality="" hidden></span>
        <span data-image-rating=""></span>
        <span className="arena-badge" data-source-badge=""></span>
        <strong className="arena-badge arena-score" data-score-badge="" hidden></strong>
      </div>
    </Panel>
  );
}

function BattleStage() {
  return (
    <section className="arena-stage" id="arena-stage" data-arena-stage="" aria-label="Бой">
      <div className="arena-challenger" data-challenger-banner="" role="status" hidden>
        <strong className="arena-badge">Слепой турнир</strong>
        <span data-challenger-status=""></span>
        <strong data-challenger-tally=""></strong>
        <span data-challenger-rate="" title="Среди боёв без ничьей"></span>
      </div>
      <span className="arena-badge" data-mode-context="" role="status" hidden></span>
      <div className="arena-placeholder" data-pair-placeholder="">
        <p role="status" data-pair-status="">Подбираю пару…</p>
        <Action type="button" data-retry-pairs="" hidden>Повторить подбор</Action>
      </div>
      <div className="arena-pair" data-pair="" hidden>
        <BattleCard side="left" label="A" />
        <BattleCard side="right" label="B" />
      </div>
      <div className="actions arena-actions">
        <Action type="button" size="l" data-vote="left" disabled>A лучше</Action>
        <Action type="button" size="l" data-vote="draw" disabled>Ничья</Action>
        <Action type="button" size="l" data-vote="right" disabled>B лучше</Action>
        <Action type="button" data-loupe="" selected={false} aria-keyshortcuts="L" disabled>Лупа 100% (L)</Action>
        <Action type="button" view="flat-secondary" data-skip="" disabled>Пропустить (Space)</Action>
        <Action type="button" view="flat-secondary" data-undo="" disabled>Отменить (Z)</Action>
      </div>
      <div className="actions arena-retry" data-pending-vote="" hidden>
        <span role="alert" data-pending-text=""></span>
        <Action type="button" data-retry-vote="">Повторить отправку</Action>
      </div>
      <div className="arena-last-result" data-last-result="" role="status" hidden>
        <span data-result-text=""></span>
        <strong data-result-elo="" title="ΔElo · A / B"></strong>
        <span data-result-score=""></span>
        <Action type="button" view="flat" data-quick-undo="" disabled>Отменить</Action>
      </div>
      <p className="plot-hint">← / A — за A · → / D — за B · ↓ / S — ничья · Space / N — пропустить · Z — отменить · L — лупа</p>
    </section>
  );
}

function Leaderboard() {
  return (
    <section id="arena-leaderboard" className="arena-leaderboard" data-arena-leaderboard="" aria-label="Рейтинг" hidden>
      <div className="actions arena-board-controls">
        <SelectField data-sort="" aria-label="Сортировка рейтинга">
          <option value="score_desc">Оценка по убыванию</option>
          <option value="score_asc">Оценка по возрастанию</option>
          <option value="conflict_desc">Конфликты модели и Арены</option>
          <option value="matches_desc">Сначала больше боёв</option>
          <option value="elo_desc">Elo по убыванию</option>
          <option value="elo_asc">Elo по возрастанию</option>
        </SelectField>
        <Field id="arena-query" data-query="" type="search" aria-label="Поиск по ID или MD5" placeholder="ID или MD5" autoComplete="off" />
        <label className="inline-checkbox">
          <input type="checkbox" data-played-only="" autoComplete="off" /> Только с боями
        </label>
        <label className="inline-checkbox">
          <input type="checkbox" data-collapse-variants="" defaultChecked autoComplete="off" /> Схлопывать варианты
        </label>
        <p className="status" role="status" data-board-status=""></p>
        <Action type="button" data-retry-board="" hidden>Повторить загрузку</Action>
      </div>
      <div className="arena-leaderboard-grid" data-board-items=""></div>
      <template id="arena-entry">
        <article className="arena-entry">
          <a target="_blank" rel="noopener noreferrer" title="Открыть в Monbooru">
            <img loading="lazy" alt="" />
            <span data-name=""></span>
          </a>
          <span className="arena-rank" data-rank=""></span>
          <div className="arena-metrics">
            <strong className="arena-badge arena-score" data-score=""></strong>
            <span className="arena-badge" data-elo=""></span>
            <button type="button" className="arena-badge arena-variant-pill" data-variant-count="" hidden></button>
          </div>
          <span data-matches=""></span>
          <span data-origin=""></span>
        </article>
      </template>
      <div className="actions arena-pages" data-pagination="" hidden>
        <Action type="button" data-prev="" disabled>Назад</Action>
        <span data-page="" aria-live="polite"></span>
        <Action type="button" data-next="" disabled>Вперёд</Action>
      </div>
    </section>
  );
}

function ChainsView() {
  return (
    <section id="arena-chains" className="arena-chains" data-arena-chains="" aria-label="Цепи боёв" hidden>
      <div className="arena-chains-summary" data-chains-summary="" aria-live="polite"></div>
      <div className="actions arena-board-controls">
        <SelectField data-chains-sort="" aria-label="Сортировка цепей">
          <option value="size_desc">Сначала большие</option>
          <option value="size_asc">Сначала маленькие</option>
          <option value="matches_desc">Больше боёв</option>
          <option value="top_elo_desc">Выше топ Elo</option>
          <option value="recent_desc">Недавно игравшие</option>
        </SelectField>
        <SelectField data-chains-min-size="" aria-label="Минимальный размер цепи">
          <option value="2">Все цепи (от 2)</option>
          <option value="3">Цепи от 3 картинок</option>
          <option value="5">Цепи от 5 картинок</option>
          <option value="10">Крупные (от 10)</option>
        </SelectField>
        <Field id="arena-chains-query" data-chains-query="" type="search" aria-label="Поиск картинки в цепях по ID или MD5" placeholder="ID или MD5" autoComplete="off" />
        <p className="status" role="status" data-chains-status=""></p>
        <Action type="button" data-retry-chains="" hidden>Повторить загрузку</Action>
      </div>
      <div className="arena-chains-list" data-chains-list=""></div>
      <div className="actions arena-pages" data-chains-pagination="" hidden>
        <Action type="button" data-chains-prev="" disabled>Назад</Action>
        <span data-chains-page="" aria-live="polite"></span>
        <Action type="button" data-chains-next="" disabled>Вперёд</Action>
      </div>
    </section>
  );
}

function VariantsView() {
  return (
    <section id="arena-variants" className="arena-variants" data-arena-variants="" aria-label="Группы вариантов" hidden>
      <div className="arena-variants-summary" data-variants-summary="" aria-live="polite"></div>
      <div className="actions arena-board-controls">
        <div className="arena-tabs" role="group" aria-label="Просмотр вариантов">
          <Action type="button" data-variants-view="candidates" selected>На разбор</Action>
          <Action type="button" data-variants-view="groups" selected={false}>Подтверждённые</Action>
        </div>
        <SelectField data-variants-min-sim="" aria-label="Минимальное сходство" defaultValue="0.96">
          <option value="0.98">От 98% (почти копии)</option>
          <option value="0.96">От 96% (рекомендуется)</option>
          <option value="0.95">От 95%</option>
          <option value="0.94">От 94%</option>
          <option value="0.93">От 93% (широко)</option>
        </SelectField>
        <SelectField data-variants-sort="" aria-label="Сортировка вариантов">
          <option value="sim_desc">Сначала похожие</option>
          <option value="drift_desc">Сначала разъезд Elo</option>
          <option value="size_desc">Сначала крупные</option>
        </SelectField>
        <Field id="arena-variants-query" data-variants-query="" type="search" aria-label="Поиск вариантов по ID или MD5" placeholder="ID или MD5" autoComplete="off" />
        <p className="status" role="status" data-variants-status=""></p>
        <Action type="button" data-retry-variants="" hidden>Повторить загрузку</Action>
      </div>
      <div className="arena-variants-list" data-variants-list=""></div>
      <div className="actions arena-pages" data-variants-pagination="" hidden>
        <Action type="button" data-variants-prev="" disabled>Назад</Action>
        <span data-variants-page="" aria-live="polite"></span>
        <Action type="button" data-variants-next="" disabled>Вперёд</Action>
      </div>
    </section>
  );
}

export default function Page() {
  return (
    <main className="shell arena-shell">
      <PageToolbar title="Арена" description={
        <p className="arena-summary" data-arena-summary="" aria-live="polite">
          <span data-counts="">Загружаю статистику…</span>
          <span className="arena-badge" data-mode-badge="" hidden></span>
          <span className="arena-badge" data-smart-pair="" hidden>Умная пара</span>
          <span className="arena-badge arena-daily" data-daily="" hidden></span>
        </p>
      }>
        <div className="actions toolbar-actions">
          <Action type="button" data-ingest-inbox="" disabled>Подтянуть из ленты</Action>
          <Action type="button" data-recompute="" disabled>Пересчитать BT</Action>
        </div>
      </PageToolbar>
      <ArenaControls />
      <div className="actions arena-feedback">
        <p className="status" role="status" data-arena-status=""></p>
        <Action type="button" data-reload-state="" hidden>Повторить загрузку</Action>
      </div>
      <Panel className="arena-bootstrap" data-bootstrap-panel="" hidden>
        <div className="actions">
          <Text as="h2" variant="subheader-2">Tiny MLP</Text>
        </div>
        <p className="status" role="status" data-bootstrap-status=""></p>
        <pre data-bootstrap-log="" hidden></pre>
      </Panel>
      <BattleStage />
      <Leaderboard />
      <ChainsView />
      <VariantsView />
    </main>
  );
}
