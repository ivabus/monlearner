import {Text} from '@gravity-ui/uikit';
import {Action, PageToolbar, Panel, Field, ReloadModels, ScoreField, SelectField} from '../components.jsx';
import {ScorePlane} from '../screens/ScorePlane.jsx';

export const title = 'Выбросы модели · MonLearner';
export const script = 'outliers';

export default function Page() {
  return (
    <>
      <main className="shell outliers-shell">
        <PageToolbar title="Выбросы модели" description={<p id="outlier-model" className="encoder-label"></p>}>
          <div className="actions toolbar-actions">
            <Action id="reload-outliers" type="button" disabled>Обновить</Action>
            <ReloadModels />
            <a href="/training">Модели и обучение</a>
          </div>
        </PageToolbar>

        <div className="outliers-workspace outlier-model-workspace">
          <Panel role="region" className="outlier-list" aria-labelledby="outlier-list-heading">
            <div className="outlier-list-heading">
              <Text as="h2" variant="subheader-2" id="outlier-list-heading">Расхождения</Text>
              <div className="outlier-sort">
                <label htmlFor="outlier-source">Прогноз</label>
                <SelectField id="outlier-source" aria-controls="outlier-results" aria-describedby="outlier-source-hint" disabled>
                  <option value="final">Итоговая голова</option>
                  <option value="oof">Вне фолда обучения (OOF)</option>
                </SelectField>
              </div>
              <label className="outlier-reviewed"><input id="outlier-include-reviewed" type="checkbox" /> Показать уже разобранные</label>
              <p id="outlier-source-hint" hidden></p>
              <div className="outlier-sort">
                <label htmlFor="outlier-axis">Сортировка</label>
                <SelectField id="outlier-axis" aria-controls="outlier-results" disabled>
                  <option value="both">По двум осям</option>
                  <option value="x">По оси X</option>
                  <option value="y">По оси Y</option>
                </SelectField>
              </div>
              <div className="outlier-sort">
                <label htmlFor="outlier-min-gap">Мин. расхождение</label>
                <Field id="outlier-min-gap" type="number" min="0" max="29" step="any" defaultValue="0.01" required />
              </div>
              <p id="outlier-coverage" aria-live="polite"></p>
              <p id="outlier-status" className="status" role="status">Сравниваю оценки с прогнозом модели…</p>
            </div>
            <div id="outlier-results" className="map-results" aria-busy="true"></div>
            <div id="outlier-pagination" className="actions outlier-pagination" hidden>
              <Action id="outlier-prev" type="button">Назад</Action>
              <span id="outlier-page" aria-live="polite"></span>
              <Action id="outlier-next" type="button">Дальше</Action>
            </div>
          </Panel>

          <Panel role="region" className="outlier-detail" aria-labelledby="outlier-name">
            <div id="outlier-detail" className="outlier-detail-body" hidden>
              <div className="outlier-review">
                <div className="outlier-image">
                  <img id="outlier-preview" alt="" hidden />
                  <p id="outlier-preview-status" role="status"></p>
                  <Action id="outlier-retry-preview" type="button" hidden>Повторить загрузку</Action>
                </div>
                <div className="outlier-rating-panel">
                  <div className="rating-plane">
                    <ScorePlane id="outlier-plot" hintId="outlier-plot-hint" />
                  </div>
                  <p className="plot-hint" id="outlier-plot-hint">
                    Клик, перетаскивание или стрелки меняют оценку. С Shift шаг 1.
                  </p>
                </div>
              </div>
              <div className="outlier-editor">
                <div className="outlier-image-name">
                  <Text as="h2" variant="subheader-2" id="outlier-name"></Text>
                  <a id="outlier-link" target="_blank" rel="noopener noreferrer" hidden>Открыть в monbooru</a>
                </div>
                <p className="outlier-distance"><span id="outlier-distance-label">Расхождение</span> <strong id="outlier-distance"></strong></p>
                <p id="outlier-model-axes" className="plot-hint"></p>
                <form id="outlier-form">
                  <table className="score-table score-editor">
                    <thead>
                      <tr><th scope="col">Шкала</th><th scope="col" className="human-text">Оценка</th><th id="outlier-prediction-label" scope="col" className="model-text">Итоговый прогноз</th></tr>
                    </thead>
                    <tbody>
                      <tr>
                        <th id="outlier-label-x" scope="row">X</th>
                        <td><ScoreField id="outlier-x" aria-labelledby="outlier-label-x" required /></td>
                        <td id="outlier-model-x" className="model-text"></td>
                      </tr>
                      <tr>
                        <th id="outlier-label-y" scope="row">Y</th>
                        <td><ScoreField id="outlier-y" aria-labelledby="outlier-label-y" required /></td>
                        <td id="outlier-model-y" className="model-text"></td>
                      </tr>
                    </tbody>
                  </table>
                  <div className="actions outlier-form-actions">
                    <Action id="outlier-use-model" type="button">Подставить прогноз</Action>
                    <Action id="outlier-discard" type="button" hidden>Сбросить правки</Action>
                    <Action id="outlier-save" className="primary" type="submit" disabled>Сохранить и дальше</Action>
                  </div>
                </form>
                <p id="outlier-save-status" className="status" role="status"></p>
              </div>
            </div>
            <p id="outlier-placeholder" className="outlier-placeholder">Выберите изображение в списке.</p>
          </Panel>
        </div>
      </main>
    </>
  );
}
