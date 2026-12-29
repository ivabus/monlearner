import {Link} from '@gravity-ui/icons';
import {Action, Field, PageToolbar, Panel, SelectField} from '../components.jsx';

export const title = 'Импорт по URL · MonLearner';
export const script = 'url-feed';

export default function Page() {
  return (
    <main className="shell url-feed">
      <style>{`
        .shell.url-feed { height: auto; grid-template: auto / minmax(0, 1fr); }
        .url-feed form { flex: 1 1 32rem; min-width: 0; }
        .url-feed .url-field { flex: 1 1 18rem; min-width: 0; }
        .url-feed > .panel { display: grid; gap: 12px; padding: 12px; }
        .url-feed .actions { gap: 8px 12px; }
        .url-feed label, .url-feed .status { margin: 0; }
        .url-feed .g-button { max-width: 100%; }
        .url-feed .g-button__text { white-space: normal; }
        .url-feed .query-progress { max-width: 24rem; }
        #url-cards { display: grid; grid-template-columns: repeat(auto-fill, minmax(min(100%, 240px), 1fr)); gap: 12px; }
        .url-card { display: grid; grid-template-columns: minmax(0, 1fr); align-content: start; gap: 6px; padding: 8px; overflow-wrap: anywhere; }
        .url-card:has(:checked) { border-color: var(--accent); background: var(--g-color-base-selection); }
        .url-card label { display: grid; grid-template-columns: minmax(0, 1fr); gap: 8px; cursor: pointer; color: var(--text); }
        .url-card label:has(:disabled) { cursor: default; }
        .url-card img { width: 100%; aspect-ratio: 1; object-fit: contain; background: var(--sunken); border-radius: 8px; }
        .url-card input { width: 18px; height: 18px; min-height: 0; margin: 0; accent-color: var(--accent); }
        .url-card strong { flex: 1; min-width: 0; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
        .url-card footer { display: flex; justify-content: space-between; gap: 8px; color: var(--muted); }
        .url-card [data-scores] { font-variant-numeric: tabular-nums; }
        #url-sentinel { height: 1px; }
        #url-more { justify-self: center; }
      `}</style>
      <PageToolbar title="Импорт по URL">
        <form id="url-scan" className="actions toolbar-actions">
          <div className="url-field">
            <Field id="url-input" name="url" type="url" list="url-history" required autoComplete="off"
                   icon={Link} aria-label="URL страницы" placeholder="Вставьте URL страницы" />
            <datalist id="url-history"></datalist>
          </div>
          <div className="actions">
            <label htmlFor="url-pages">Страниц</label>
            <SelectField id="url-pages">
              <option>1</option>
              <option>3</option>
              <option>5</option>
            </SelectField>
          </div>
          <Action id="url-submit" type="submit" className="primary" size="l">Сканировать</Action>
        </form>
      </PageToolbar>
      <Panel aria-label="Отбор и импорт" role="region">
        <div className="actions">
          <SelectField id="url-sort" aria-label="Сортировка">
            <option value="rank">По Rank</option>
            <option value="import_score">По Import</option>
            <option value="site">Как на сайте</option>
          </SelectField>
          <SelectField id="url-filter" aria-label="Прогноз">
            <option value="all">Все</option>
            <option value="recommended">Рекомендованные</option>
            <option value="uncertain">Реком. + сомнение</option>
          </SelectField>
          <label className="model-graph-activation">
            <input id="url-hide-existing" type="checkbox" role="switch" defaultChecked />
            <span aria-hidden="true"></span>
            Скрыть уже в выбранной галерее
          </label>
          <span id="url-count" className="status"></span>
        </div>
        <div className="actions">
          <div className="actions">
            <label htmlFor="url-gallery">Галерея</label>
            <SelectField id="url-gallery">
              <option>default</option>
              <option>streaming</option>
            </SelectField>
          </div>
          <Action type="button" id="url-select" disabled>Выбрать рекомендованные</Action>
          <Action type="button" id="url-clear" view="flat-secondary" disabled>Снять выбор</Action>
          <Action type="button" id="url-import" className="primary" disabled>Импортировать выбранные (0)</Action>
        </div>
        <div className="actions">
          <div id="url-progress-wrap" className="query-progress" hidden>
            <progress id="url-progress" aria-label="Ход сканирования"></progress>
          </div>
          <p id="url-status" className="status" role="status">Введите URL и нажмите «Сканировать».</p>
          <div id="url-import-progress-wrap" className="query-progress" hidden>
            <progress id="url-import-progress" aria-label="Ход импорта"></progress>
          </div>
          <p id="url-result" className="status" role="status"></p>
        </div>
      </Panel>
      <section id="url-cards" aria-label="Найденные изображения"></section>
      <div id="url-sentinel" aria-hidden="true"></div>
      <Action id="url-more" type="button" size="l" hidden>Загрузить ещё</Action>
      <template id="url-card">
        <article className="url-card panel">
          <label>
            <img loading="lazy" decoding="async" alt="Превью недоступно" />
            <span className="actions">
              <input type="checkbox" />
              <strong></strong>
            </span>
          </label>
          <span data-recommendation=""></span>
          <span data-scores=""></span>
          <footer>
            <span></span>
            <a target="_blank" rel="noopener noreferrer">Открыть пост ↗</a>
          </footer>
          <p className="status"></p>
        </article>
      </template>
    </main>
  );
}
