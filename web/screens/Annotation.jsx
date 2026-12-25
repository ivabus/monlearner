import {ArrowRotateRight, Gear, Magnifier} from '@gravity-ui/icons';
import {Action, Field, PageToolbar, ScoreField} from '../components.jsx';
import {AnnotationControls, AnnotationImagePanel} from './AnnotationLayout.jsx';
import {ScorePlane} from './ScorePlane.jsx';

export function Annotation() {
  return (
    <section id="annotation" className="screen-view" aria-labelledby="annotation-title">
      <PageToolbar title="Разметка" titleId="annotation-title">
        <form id="source" className="toolbar-search" hidden>
          <Field id="query" type="search" icon={Magnifier} maxLength={1024}
                 placeholder="Запрос monbooru или MD5" aria-label="Запрос monbooru"
                 autoComplete="off" spellCheck={false} />
          <label className="inline-checkbox"><input id="blind-review" type="checkbox" /> Слепая переоценка</label>
          <label className="inline-checkbox"><input id="blind-audit" type="checkbox" /> Контроль X/Y</label>
          <Action id="random" type="submit" size="l">Найти</Action>
        </form>
        <div className="actions toolbar-actions">
          <Action id="settings" type="button" size="l" icon={Gear} view="outlined" disabled>Подключение monbooru</Action>
        </div>
      </PageToolbar>
      <div className="workspace">
        <AnnotationImagePanel
          prompt="Подключите monbooru, чтобы начать разметку."
          preview={<img id="preview" alt="" />}
          reference={<p className="image-reference" id="image-reference"></p>}
          progress={
            <div id="query-progress" className="query-progress" hidden>
              <label htmlFor="query-progress-bar" id="query-progress-label">Размечено</label>
              <progress id="query-progress-bar" max="1" />
              <div className="query-progress-feedback">
                <span id="query-progress-count" role="status"></span>
                <Action id="query-progress-retry" type="button" size="s" view="flat-secondary" icon={ArrowRotateRight}
                        aria-label="Повторить подсчёт" title="Повторить подсчёт" hidden />
              </div>
            </div>
          }
        />

        <AnnotationControls title="Оценка" titleId="rating-heading"
                            toolbar={<Action id="axes-settings" type="button" view="flat-secondary" disabled>Названия шкал</Action>}>
          <div className="rating-summary">
            <table className="score-table score-editor" aria-live="polite">
              <thead>
                <tr><th scope="col">Шкала</th><th scope="col" className="human-text">Ваша</th><th scope="col" className="model-text">Модель</th></tr>
              </thead>
              <tbody>
                <tr><th id="label-x" scope="row">X</th><td className="human-text"><ScoreField id="human-x" placeholder="—" aria-labelledby="label-x" disabled /></td><td id="model-x" className="model-text">—</td></tr>
                <tr><th id="label-y" scope="row">Y</th><td className="human-text"><ScoreField id="human-y" placeholder="—" aria-labelledby="label-y" disabled /></td><td id="model-y" className="model-text">—</td></tr>
              </tbody>
            </table>
            <p id="model-axes" className="plot-hint" hidden></p>
          </div>
          <div className="rating-buttons">
            <div className="actions model-actions">
              <Action id="predict" type="button" disabled>Запросить прогноз</Action>
              <Action id="use-prediction" type="button" disabled>Выбрать точку модели</Action>
            </div>
            <div className="actions rating-actions">
              <Action id="back" type="button" disabled>Предыдущая</Action>
              <Action id="return-to-map" type="button" hidden>Вернуться к карте</Action>
              <Action id="skip" type="button" disabled>Пропустить</Action>
              <Action id="retry-next" type="button" hidden>Загрузить следующую</Action>
              <Action id="save" className="primary" type="button" disabled>Сохранить</Action>
            </div>
          </div>
          <div className="rating-plane">
            <ScorePlane id="plot" hintId="plot-hint" />
          </div>
          <p id="plot-hint" className="plot-hint">Клик, перетаскивание или стрелки. С Shift шаг 1.</p>
        </AnnotationControls>
      </div>
    </section>
  );
}
