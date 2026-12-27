import {Text} from '@gravity-ui/uikit';
import {Action, Field, PageToolbar, Panel, ReloadModels, SelectField} from '../components.jsx';

export const title = 'Модели и обучение · MonLearner';
export const script = 'training';

function TrainingJob({kind, title, action, href, review}) {
  const epochs = kind === 'xy' ? [['epochs_x', 'Эпохи X'], ['epochs_y', 'Эпохи Y']] : [['epochs', 'Эпохи']];
  const groups = kind === 'xy' ? ['X', 'Y'] : ['MLP 1/3', 'MLP 2/3', 'MLP 3/3', 'MLP 1/1'];
  return (
    <Panel className="model-job" data-training={kind}>
      <Text as="h2" variant="subheader-2">{title}</Text>
      <dl className="model-info"></dl>
      <details className="metrics-summary" hidden>
        <summary>Метрики активной модели</summary>
        <div data-metrics=""></div>
      </details>
      <div className="actions">
        <Action className="primary" data-start="" type="button" disabled>{action}</Action>
        <Action data-compare="" type="button" aria-controls={`${kind}-comparison`} aria-expanded="false" hidden>
          Сравнить с активной
        </Action>
        <Action data-activate="" type="button" hidden disabled>Активировать обученную модель</Action>
        <a href={href}>{review}</a>
      </div>
      <p className="status" role="status" data-activation-status=""></p>
      <section id={`${kind}-comparison`} data-comparison="" aria-label="Сравнение с активной моделью"
               style={{width: '100%', minWidth: 0, overflowX: 'auto', fontVariantNumeric: 'tabular-nums'}} hidden>
        <p data-comparison-status="" className="status" role="status"></p>
        <div data-comparison-results=""></div>
      </section>
      <details className="training-options">
        <summary>Настройки запуска</summary>
        <div className="actions">
        <label className="training-epochs" htmlFor={`${kind}-learning-rate`}>
          Learning rate
          <Field id={`${kind}-learning-rate`} type="number" inputMode="decimal" min="0" step="any"
            data-learning-rate="" placeholder="По умолчанию" disabled />
        </label>
        {epochs.map(([key, label]) => (
          <label key={key} className="training-epochs" htmlFor={`${kind}-${key}`}>
            {label}
            <Field id={`${kind}-${key}`} type="number" min="1" max={Number.MAX_SAFE_INTEGER} step="1"
              data-epochs={key} placeholder="По умолчанию" disabled />
          </label>
        ))}
        {kind === 'import' && <label className="training-epochs" htmlFor="import-pairwise-weight">
          Вес парного BT
          <Field id="import-pairwise-weight" type="number" inputMode="decimal" min="0" step="any"
            data-pairwise-weight="" placeholder="0.25" disabled />
        </label>}
        {kind === 'import' && <>
          <label className="training-epochs" htmlFor="import-dropout">
            Dropout
            <Field id="import-dropout" type="number" inputMode="decimal" min="0" step="any"
              data-dropout="" placeholder="0.25" disabled />
          </label>
          <label className="training-epochs" htmlFor="import-played-weight">
            Вес сыгравших (matches &gt; 0)
            <Field id="import-played-weight" type="number" inputMode="decimal" min="0" step="any"
              data-played-weight="" placeholder="4" disabled />
          </label>
          <label className="training-epochs" htmlFor="import-unplayed-weight">
            Вес несыгравших
            <Field id="import-unplayed-weight" type="number" inputMode="decimal" min="0" step="any"
              data-unplayed-weight="" placeholder="1" disabled />
          </label>
          <label className="training-epochs" htmlFor="import-batch-size">
            Размер батча
            <Field id="import-batch-size" type="number" min="1" max={Number.MAX_SAFE_INTEGER} step="1"
              data-batch-size="" placeholder="512" disabled />
          </label>
        </>}
        {kind === 'import' && <label className="inline-checkbox"><input type="checkbox" data-no-oof="" disabled /> Без OOF-фолдов (быстрое обучение)</label>}
        {kind === 'import' && <label className="inline-checkbox"><input type="checkbox" data-offline="" disabled /> Офлайн-режим</label>}
        <label className="inline-checkbox">
          <input type="checkbox" data-external-embeddings="" defaultChecked disabled aria-describedby={`${kind}-embeddings-help`} />
          Использовать MonEmbedDB
        </label>
        </div>
        <p id={`${kind}-embeddings-help`}>MonEmbedDB отдаёт готовые эмбеддинги; недостающие считаются локально.</p>
        {kind === 'import' && <p>Вес сыгравших задаёт вклад изображений с матчами, а вес несыгравших — изображений только с начальным рейтингом.</p>}
      </details>
      {kind === 'import' && <p>
        Следующее обучение соберёт регрессор Арены от −10 до +10. Вес BT задаёт вклад парных сравнений в обучение.{' '}
        <a href="/arena">Открыть Арену</a>
      </p>}
      <p className="status" role="status" data-status="">Получаю состояние модели…</p>
      <details data-journal="" hidden>
        <summary>Журнал обучения · последние 40 строк</summary>
        <pre data-log=""></pre>
      </details>
      <figure className="training-loss" data-loss="" hidden>
        <figcaption className="training-loss-heading">
          <Text as="h3" variant="subheader-1">Лосс обучения · лог. шкала</Text>
          <output id={`${kind}-loss-summary`} data-loss-summary="" aria-live="off" />
        </figcaption>
        <canvas role="img" aria-label="Лосс по эпохам, логарифмическая шкала" aria-describedby={`${kind}-loss-summary ${kind}-loss-legend`} hidden />
        <div className="training-loss-legend" id={`${kind}-loss-legend`} hidden>
          {groups.map(group => <span key={group} data-loss-group={group}>{group}</span>)}
          <span data-curve="final" hidden>Итоговая модель</span>
          <span data-curve="fold" hidden>OOF-разбиения · пунктир</span>
          <span data-curve="tuning" hidden>Подбор эпох</span>
        </div>
      </figure>
    </Panel>
  );
}

function ModelConcepts() {
  return (
    <Panel className="model-concepts" data-model-concepts="">
      <div className="actions">
        <Text as="h2" variant="subheader-2">Концепты из модели (без предустановок)</Text>
        <SelectField data-concept-axis="" aria-label="Оценка модели для анализа">
          <option value="import">Импорт (регрессор)</option>
          <option value="x">X · Стиль</option>
          <option value="y">Y · Картинка</option>
          <option value="x-y">X − Y · Стиль − Картинка</option>
        </SelectField>
        <Action type="button" className="primary" data-discover-concepts="" aria-controls="concept-results">
          Извлечь оси и слепые пятна
        </Action>
      </div>
      <p className="status" role="status" data-concept-status=""></p>
      <div id="concept-results" hidden></div>
    </Panel>
  );
}

function TasteVocabulary() {
  return (
    <Panel className="taste-vocabulary" data-taste-vocabulary="">
      <div className="actions">
        <Text as="h2" variant="subheader-2" id="taste-title">Словарь личного вкуса (SigLIP 2)</Text>
        <Action type="button" data-analyze-taste="" aria-controls="taste-results">Анализировать концепты</Action>
      </div>
      <p className="status" role="status" data-taste-status=""></p>
      <div id="taste-results" hidden>
        <p className="plot-hint" id="taste-hint">
          Плюс означает, что высокие оценки связаны с первым понятием, минус — со вторым.
          Шкала от −1 до +1. Прочерк означает, что данных недостаточно.
        </p>
        <table aria-labelledby="taste-title" aria-describedby="taste-hint">
          <thead>
            <tr>
              <th scope="col">Пара понятий</th>
              <th scope="col">X</th>
              <th scope="col">Y</th>
              <th scope="col">Import</th>
            </tr>
          </thead>
          <tbody></tbody>
        </table>
      </div>
    </Panel>
  );
}

export default function Page() {
  return (
    <main className="shell models-shell">
      <PageToolbar title="Модели и обучение">
        <div className="toolbar-actions"><ReloadModels /></div>
      </PageToolbar>
      <div className="model-jobs">
        <TrainingJob kind="xy" title="Оценки X/Y" action="Переобучить модель X/Y" href="/outliers" review="Проверить расхождения X/Y" />
        <TrainingJob kind="import" title="Рекомендации к импорту" action="Переобучить рекомендатель"
          href="/import-outliers" review="Отчёт" />
      </div>
      <ModelConcepts />
      <TasteVocabulary />
    </main>
  );
}
