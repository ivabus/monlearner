import {Action, PageToolbar, SelectField} from '../components.jsx';
import {AnnotationControls, AnnotationImagePanel} from '../screens/AnnotationLayout.jsx';

export const title = 'Разметка рекомендаций · MonLearner';
export const script = 'import-review';

const imageIds = {
  stage: 'review-stage', placeholder: 'review-placeholder', prompt: 'review-placeholder-text',
  image: 'review-image', meta: 'review-meta', name: 'review-name', digest: 'review-md5', page: 'review-page',
};

export default function Page() {
  return (
    <main className="shell review-shell">
      <section className="screen-view" aria-labelledby="review-title">
        <PageToolbar title="Разметка рекомендаций" titleId="review-title">
          <form id="review-filter" className="actions toolbar-actions review-filters">
            <div>
              <label htmlFor="review-rating">Рейтинг</label>
              <SelectField id="review-rating" name="rating" defaultValue="general">
                <option value="all">Все рейтинги</option>
                <option value="general">General</option>
                <option value="sensitive">Sensitive</option>
                <option value="questionable">Questionable</option>
                <option value="explicit">Explicit</option>
                <option value="unrated">Без рейтинга</option>
              </SelectField>
            </div>
            <div>
              <label htmlFor="review-recommendation">Прогноз</label>
              <SelectField id="review-recommendation" name="recommendation">
                <option value="all">Все прогнозы</option>
                <option value="recommended">Рекомендовано</option>
                <option value="uncertain">Сомнительно</option>
                <option value="rejected">Не рекомендовано</option>
              </SelectField>
            </div>
            <div>
              <label htmlFor="review-sort">Сортировка</label>
              <SelectField id="review-sort" name="sort" defaultValue="id">
                <option value="id">Порядок добавления (ID)</option>
                <option value="filesize">Размер файла</option>
                <option value="random">Случайно (сид 42)</option>
                <option value="recommendation">По Import</option>
                <option value="rank">По Rank (Арена)</option>
              </SelectField>
            </div>
            <div>
              <label htmlFor="review-order">Направление</label>
              <SelectField id="review-order" name="order" defaultValue="desc">
                <option value="desc">По убыванию</option>
                <option value="asc">По возрастанию</option>
              </SelectField>
            </div>
            <label className="model-graph-activation">
              <input id="review-train-import-only" type="checkbox" role="switch" name="train_import_only" value="1" />
              <span aria-hidden="true"></span>
              Только train_import
            </label>
            <Action type="submit" id="review-reload" size="l">Обновить ленту</Action>
          </form>
        </PageToolbar>
        <div className="workspace review-workspace">
          <AnnotationImagePanel ids={imageIds} label="Изображение для разметки импорта" prompt="Загружаю ленту рекомендаций…" />
          <AnnotationControls title="Решение об импорте" titleId="review-heading">
            <table className="score-table review-summary" aria-live="polite">
              <tbody>
                <tr><th scope="row">Рекомендация</th><td id="review-prediction">—</td></tr>
                <tr id="review-probability-row" hidden><th id="review-probability-label" scope="row">Import</th><td id="review-probability"></td></tr>
                <tr id="review-rank-row" hidden><th scope="row">Rank (Арена)</th><td id="review-rank"></td></tr>
                <tr><th scope="row">X / Y из тегов</th><td id="review-point">—</td></tr>
                <tr><th scope="row">Разрешение</th><td id="review-resolution">—</td></tr>
              </tbody>
            </table>
            <details id="review-explain" className="review-explain" hidden>
              <summary>Почему такой скор <span id="review-std" title="Стандартное отклонение оценок моделей ансамбля"></span></summary>
              <p className="status" id="review-explain-status" role="status"></p>
              <div id="review-neighbors"></div>
            </details>
            <div className="rating-buttons import-decision-controls" id="review-controls">
              <div className="import-decisions" id="review-actions">
                <Action type="button" view="outlined-danger" data-review-action="reject" disabled>Отклонить импорт</Action>
                <Action type="button" view="outlined-success" data-review-action="import" disabled>Одобрить импорт</Action>
                <Action type="button" view="outlined-danger" data-review-action="reject_train" disabled>Отклонить + train</Action>
                <Action type="button" view="outlined-success" data-review-action="import_train" disabled>Одобрить + train</Action>
              </div>
              <div className="import-confirm" id="review-confirm" hidden>
                <p id="review-effects" role="status"></p>
                <Action type="button" id="review-cancel" view="flat-secondary">Отмена</Action>
              </div>
              <div className="actions review-navigation">
                <Action id="review-skip" type="button" disabled>Пропустить</Action>
                <Action id="review-to-arena" type="button" size="s" disabled>В Арену</Action>
                <Action id="review-delete" type="button" view="outlined-danger" data-review-action="delete" disabled>Удалить</Action>
                <Action id="review-retry" type="button" hidden>Повторить загрузку</Action>
              </div>
              <span id="review-arena-status" className="status" role="status" hidden></span>
              <div id="review-arena-failures" aria-live="polite"></div>
            </div>
            <p id="review-tags" className="plot-hint" hidden></p>
            <section id="review-tag-panel" className="review-tag-panel" aria-labelledby="review-tag-heading" hidden>
              <h3 id="review-tag-heading">Теги</h3>
              <ul id="review-tag-list"></ul>
            </section>
            <div className="decision-queue">
              <strong id="decision-count" role="status">Решения в очереди · 0</strong>
              <p id="decision-result" role="status"></p>
              <div id="decision-failures" aria-live="polite"></div>
            </div>
          </AnnotationControls>
        </div>
      </section>
      <footer className="session-footer">
        <p id="review-status" className="session-status" role="status"></p>
        <span id="review-queue" className="session-queue" role="status"></span>
      </footer>
      <div id="review-notices" className="decision-notices" aria-live="polite"></div>
    </main>
  );
}
