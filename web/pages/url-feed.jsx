import {Link} from '@gravity-ui/icons';
import {Action, Field, PageToolbar, SelectField} from '../components.jsx';
import {AnnotationControls, AnnotationImagePanel} from '../screens/AnnotationLayout.jsx';

export const title = 'Импорт по URL · MonLearner';
export const script = 'url-feed';

const imageIds = {
  stage: 'url-stage', placeholder: 'url-placeholder', prompt: 'url-prompt',
  image: 'url-image', meta: 'url-meta', name: 'url-name', digest: 'url-md5', page: 'url-page',
};

export default function Page() {
  return (
    <main className="shell review-shell url-feed-shell">
      <section className="screen-view" aria-labelledby="url-title">
        <PageToolbar title="Импорт по URL" titleId="url-title">
          <form id="url-scan" className="actions toolbar-actions url-feed-toolbar">
            <div className="url-feed-field">
              <Field id="url-input" name="url" type="url" list="url-history" required autoComplete="off"
                     icon={Link} aria-label="URL страницы" placeholder="URL Danbooru, Pixiv, Gelbooru…" />
              <datalist id="url-history"></datalist>
            </div>
            <SelectField id="url-preset" aria-label="Быстрые ссылки">
              <option value="">Быстрые ссылки</option>
              <option value="https://danbooru.donmai.us/posts">Danbooru · новые</option>
              <option value="https://danbooru.donmai.us/posts?tags=order%3Arank">Danbooru · топ</option>
              <option value="https://www.pixiv.net/ranking.php?mode=daily">Pixiv · топ дня</option>
              <option value="https://gelbooru.com/index.php?page=post&amp;s=list">Gelbooru · новые</option>
            </SelectField>
            <Action id="url-submit" type="submit" className="primary" size="l">Сканировать</Action>
            <SelectField id="url-sort" aria-label="Сортировка">
              <option value="import_score">По Import</option>
              <option value="rank">По Rank</option>
              <option value="source_index">Как на сайте</option>
            </SelectField>
            <SelectField id="url-filter" aria-label="Рекомендация">
              <option value="all">Все</option>
              <option value="recommended">Рекомендуемые</option>
              <option value="uncertain">Сомнение</option>
              <option value="rejected">Не рекомендовано</option>
            </SelectField>
            <label className="model-graph-activation">
              <input id="url-hide-decided" type="checkbox" role="switch" defaultChecked />
              <span aria-hidden="true"></span>
              Скрыть разобранные
            </label>
          </form>
        </PageToolbar>
        <div className="workspace review-workspace">
          <AnnotationImagePanel ids={imageIds} label="Предпросмотр публикации" prompt="Введите URL и нажмите «Сканировать»."
            preview={
              <span id="url-swipe" className="url-feed-stage">
                <span id="url-badge" className="url-feed-badge" hidden></span>
              </span>
            }
            progress={<span id="url-count" className="session-queue"></span>}
          />
          <AnnotationControls title="Решение об импорте" titleId="url-heading">
            <table className="score-table review-summary" aria-live="polite">
              <tbody>
                <tr><th scope="row">Рекомендация</th><td id="url-prediction">—</td></tr>
                <tr><th scope="row">Import</th><td id="url-score">—</td></tr>
                <tr><th scope="row">Rank</th><td id="url-rank">—</td></tr>
                <tr><th scope="row">Рейтинг</th><td id="url-rating">—</td></tr>
                <tr><th scope="row">Разрешение</th><td id="url-resolution">—</td></tr>
                <tr><th scope="row">Статус в Monbooru</th><td id="url-monbooru">—</td></tr>
              </tbody>
            </table>
            <div className="rating-buttons import-decision-controls">
              <p id="url-hint" className="plot-hint" role="status" hidden></p>
              <div className="import-decisions">
                <Action id="url-reject" type="button" view="outlined-danger" aria-keyshortcuts="ArrowLeft 2"
                        title="streaming · meta:no_import + meta:manual_search" disabled>Отклонить → streaming</Action>
                <Action id="url-accept" type="button" view="outlined-success" aria-keyshortcuts="ArrowRight 1"
                        title="default · meta:import + meta:manual_search" disabled>Импортировать → default</Action>
              </div>
              <Action id="url-skip" type="button" aria-keyshortcuts="Space ArrowDown" disabled>Пропустить</Action>
              <p className="plot-hint">← / 2 отклонить · → / 1 импортировать · ↓ / пробел пропустить</p>
            </div>
            <section id="url-tags" className="review-tag-panel" aria-labelledby="url-tag-heading" hidden>
              <h3 id="url-tag-heading">Теги</h3>
              <ul id="url-tag-list"></ul>
            </section>
            <div className="decision-queue">
              <strong id="url-queue" role="status">Решения в очереди · 0</strong>
              <p id="url-result" role="status"></p>
              <div id="url-failures" aria-live="polite"></div>
            </div>
          </AnnotationControls>
        </div>
      </section>
      <footer className="session-footer">
        <div className="url-feed-strip" id="url-strip" role="group" aria-label="Карточки ленты" hidden></div>
        <p id="url-status" className="session-status" role="status"></p>
        <div id="url-progress-wrap" className="query-progress" hidden>
          <progress id="url-progress" aria-label="Ход сканирования"></progress>
        </div>
        <Action id="url-more" type="button" hidden>Загрузить ещё</Action>
      </footer>
    </main>
  );
}
