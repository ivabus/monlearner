import {Text} from '@gravity-ui/uikit';
import {Action, PageToolbar, Panel, ReloadModels, SelectField} from '../components.jsx';

export const title = 'Выбросы рекомендаций · MonLearner';
export const script = 'import-outliers';

export default function Page() {
  return (
    <>
      <main className="shell outliers-shell">
        <PageToolbar title="Выбросы рекомендаций">
          <div className="actions toolbar-actions">
            <Action id="reload" type="button">Обновить</Action>
            <ReloadModels />
            <a href="/training">Модели и обучение</a>
          </div>
        </PageToolbar>
        <div className="outliers-workspace import-outliers-workspace">
          <Panel role="region" className="outlier-list" aria-labelledby="errors-heading">
            <div className="outlier-list-heading">
              <Text as="h2" variant="subheader-2" id="errors-heading">Ошибки рекомендаций</Text>
              <div className="outlier-sort">
                <label htmlFor="prediction">Прогноз</label>
                <SelectField id="prediction" disabled>
                  <option value="oof">Вне фолда обучения (OOF)</option>
                  <option value="final">Итоговая модель</option>
                </SelectField>
              </div>
              <div className="outlier-sort">
                <label htmlFor="filter">Тип ошибки</label>
                <SelectField id="filter" disabled>
                  <option value="">Все</option>
                  <option value="1">Лишняя рекомендация</option>
                  <option value="0">Пропущенная рекомендация</option>
                  <option value="arena_conflict">Подтверждено Ареной (двойной конфликт)</option>
                </SelectField>
              </div>
              <p>Справа показано расстояние от порога. Сначала идут самые уверенные ошибки.</p>
              <p id="report-info"></p>
              <p id="status" className="status" role="status">Загружаю отчёт…</p>
              <p id="saved-status" className="status" role="status"></p>
            </div>
            <div id="results" className="map-results"></div>
            <div id="pagination" className="actions outlier-pagination" hidden>
              <Action id="prev" type="button">Назад</Action>
              <span id="page" aria-live="polite"></span>
              <Action id="next" type="button">Дальше</Action>
            </div>
          </Panel>
          <Panel role="region" className="outlier-detail" aria-label="Разбор рекомендации">
            <p id="placeholder" className="outlier-placeholder">Выберите изображение в списке.</p>
            <div id="detail" className="outlier-detail-body" hidden>
              <div className="outlier-image">
                <img id="preview" alt="" hidden />
                <p id="preview-status" role="status"></p>
                <Action id="import-retry-preview" type="button" hidden>Повторить загрузку</Action>
              </div>
              <div className="outlier-editor">
                <div className="outlier-image-name">
                  <Text as="h2" variant="subheader-2" id="image-name"></Text>
                  <a id="image-link" target="_blank" rel="noopener noreferrer" hidden>Открыть в monbooru</a>
                </div>
                <table className="score-table">
                  <tbody>
                    <tr><th scope="row">Метка для сравнения</th><td id="label"></td></tr>
                    <tr><th scope="row">Решение по порогу</th><td id="decision"></td></tr>
                    <tr><th scope="row">Прогноз / порог</th><td id="score"></td></tr>
                    <tr id="arena-row" hidden><th scope="row">Арена (Elo / бои)</th><td id="arena-info"></td></tr>
                    <tr id="fold-row" hidden><th scope="row">Фолд</th><td id="fold"></td></tr>
                  </tbody>
                </table>
                <p id="import-current" className="plot-hint"></p>
                <div className="import-decision-controls">
                  <div id="import-confirm" className="import-confirm" hidden>
                    <div role="status">
                      <strong id="import-confirm-title"></strong>
                      <p id="import-confirm-effects"></p>
                    </div>
                    <Action id="import-confirm-cancel" type="button" view="flat-secondary">Отмена</Action>
                  </div>
                  <div id="import-decisions" className="import-decisions" role="group" aria-label="Решение об импорте">
                    <Action type="button" view="outlined-danger" data-decision="reject" disabled>Отклонить импорт</Action>
                    <Action type="button" view="outlined-success" data-decision="import" disabled>Одобрить импорт</Action>
                    <Action type="button" view="outlined-danger" data-decision="reject_train" disabled>Отклонить + обучение X/Y</Action>
                    <Action type="button" view="outlined-success" data-decision="import_train" disabled>Одобрить + обучение X/Y</Action>
                  </div>
                </div>
                <p id="decision-status" className="status" role="status"></p>
              </div>
            </div>
          </Panel>
        </div>
      </main>
    </>
  );
}
