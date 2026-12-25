import {Action, Field, PageToolbar, Panel, ScoreField, SelectField} from '../components.jsx';

export const title = 'Похожие изображения · MonLearner';
export const script = 'similar';

export default function Page() {
  return (
    <>
      <main className="shell similar-shell">
        <PageToolbar title="Похожие изображения" />

        <Panel className="similar-controls" role="region" aria-label="Поиск пар">
          <form id="similar-filter">
            <div>
              <label htmlFor="similar-mode">Датасет</label>
              <SelectField id="similar-mode" name="mode">
                <option value="xy">Ручные оценки X/Y</option>
                <option value="recommender">Рекомендатель</option>
              </SelectField>
            </div>
            <div>
              <label htmlFor="similar-metric">Метод сравнения</label>
              <SelectField id="similar-metric" name="metric">
                <option value="phash">pHash</option>
                <option value="embedding">Эмбеддинги</option>
              </SelectField>
            </div>
            <div id="similar-axis-field">
              <label htmlFor="similar-axis">Сравнивать оценки</label>
              <SelectField id="similar-axis" name="axis">
                <option value="both">По двум осям</option>
                <option value="x">По оси X</option>
                <option value="y">По оси Y</option>
              </SelectField>
            </div>
            <div id="similar-bits-field">
              <label htmlFor="similar-bits">Максимум отличий pHash, бит</label>
              <Field id="similar-bits" name="max_bits" type="number" min="0" max="64" step="1" defaultValue="6" required />
            </div>
            <div id="similar-similarity-field" hidden>
              <label htmlFor="similar-similarity">Мин. сходство, %</label>
              <Field id="similar-similarity" name="min_similarity" type="number" min="0" max="100" step="any" defaultValue="90" required disabled />
            </div>
            <div id="similar-gap-field">
              <label htmlFor="similar-gap">Минимальная разница оценок</label>
              <Field id="similar-gap" name="min_gap" type="number" min="0" max="29" step="any" defaultValue="3" required />
            </div>
            <Action id="similar-submit" className="primary" type="submit" size="l">Найти пары</Action>
          </form>
          <p className="status" id="similar-status" role="status">Ищу похожие изображения…</p>
          <p id="similar-hint" className="plot-hint">В пустых полях показаны текущие оценки. Заполните только те шкалы, которые хотите изменить.</p>
          <Action id="similar-discard" type="button" hidden>Сбросить черновики</Action>
          <div className="actions similar-feedback">
            <p className="status similar-saved" id="similar-saved" role="status" tabIndex={-1}></p>
            <Action id="similar-undo" type="button" hidden>Отменить последнее удаление</Action>
          </div>
          <p className="status" id="similar-warning" role="status" data-error="true"></p>
        </Panel>

        <ol id="similar-results" className="similar-results" role="list" aria-label="Пары изображений" aria-busy="true" tabIndex={-1}></ol>
        <nav id="similar-pagination" className="actions similar-pagination" aria-label="Страницы результатов" hidden>
          <Action id="similar-prev" type="button">Назад</Action>
          <span id="similar-page" aria-live="polite"></span>
          <Action id="similar-next" type="button">Дальше</Action>
        </nav>

        <template id="similar-pair">
          <li className="panel similar-pair">
            <div className="similar-metrics">
              <span>Разница оценок <strong data-gap=""></strong></span>
              <span data-phash-distance>Расстояние pHash <strong data-bits=""></strong> бит</span>
              <span data-embedding-distance hidden>Сходство <strong data-similarity=""></strong></span>
            </div>
            <div className="similar-images"></div>
            <div className="similar-pair-footer">
              <div className="actions">
                <Action className="similar-save-both" type="button">Сохранить правки пары</Action>
                <Action className="similar-remove" type="button">Убрать оценку меньшей</Action>
                <Action className="similar-save-remove" type="button">Сохранить большую и убрать оценку меньшей</Action>
              </div>
              <p className="similar-size-note" hidden></p>
              <p className="status" role="status" tabIndex={-1}></p>
            </div>
          </li>
        </template>
        <template id="similar-recommendation-actions">
          <div className="similar-pair-footer">
            <div className="similar-label-controls">
              <div className="import-decisions" role="group" aria-label="Метки пары">
                <Action view="outlined-danger" type="button" data-label-action="reject">Обе no_import</Action>
                <Action view="outlined-success" type="button" data-label-action="import">Обе import</Action>
                <Action type="button" data-label-action="keep-left">Оставить левую</Action>
                <Action type="button" data-label-action="keep-right">Оставить правую</Action>
              </div>
              <div className="import-confirm" data-pair-confirmation="" hidden>
                <p role="status" data-pair-effects=""></p>
                <Action view="flat-secondary" type="button" data-pair-cancel="">Отмена</Action>
              </div>
            </div>
            <p className="status" role="status" data-pair-status=""></p>
          </div>
        </template>
        <template id="similar-figure">
          <figure>
            <a className="similar-image" target="_blank" rel="noopener">
              <img alt="" loading="lazy" decoding="async" />
              <span hidden>Изображение недоступно</span>
            </a>
            <figcaption>
              <p className="similar-name"></p>
              <p className="similar-size"></p>
              <p className="similar-score"></p>
              <form className="similar-rating">
                <fieldset>
                  <div className="similar-scale">
                    <span data-axis="x">X</span>
                    <ScoreField name="x" placeholder="—" />
                  </div>
                  <div className="similar-scale">
                    <span data-axis="y">Y</span>
                    <ScoreField name="y" placeholder="—" />
                  </div>
                  <Action type="submit">Сохранить</Action>
                </fieldset>
              </form>
            </figcaption>
          </figure>
        </template>
      </main>
    </>
  );
}
