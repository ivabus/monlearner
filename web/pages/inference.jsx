import {ArrowDown, FolderOpen, Magnifier} from '@gravity-ui/icons';
import {Icon} from '@gravity-ui/uikit';
import {Action, Field, PageToolbar, Panel} from '../components.jsx';
import {AnnotationControls, AnnotationImagePanel} from '../screens/AnnotationLayout.jsx';

export const title = 'Инференс · MonLearner';
export const script = 'inference';

function HeatmapControls() {
  return (
    <div className="heatmap-controls" role="group" aria-label="Карта влияния участков изображения">
      <label>
        Карта влияния
        <select id="heatmap-head" data-heatmap-head="" defaultValue="off" disabled>
          <option value="off">Выкл</option>
          <option value="x" hidden disabled>X</option>
          <option value="y" hidden disabled>Y</option>
          <option value="import">Import</option>
          <option value="rank">Rank</option>
        </select>
      </label>
      <label>
        Слой
        <select id="heatmap-layer" data-heatmap-layer="" defaultValue="combined" disabled>
          <option value="combined">Суммарно</option>
          <option value="dino">DINOv3</option>
          <option value="siglip">SigLIP 2</option>
        </select>
      </label>
      <label className="heatmap-opacity">
        Непрозрачность
        <input id="heatmap-opacity" data-heatmap-opacity="" type="range" min="0" max="1" step="0.01"
               defaultValue="0.55" disabled />
        <span id="heatmap-opacity-value" aria-hidden="true">55%</span>
      </label>
      <div className="heatmap-feedback" data-heatmap-status="" role="status">
        <span id="heatmap-status" className="status"></span>
        <span id="heatmap-legend" hidden>
          <span className="heatmap-positive">Зелёный повышает</span>
          <span className="heatmap-negative">Красный понижает</span>
        </span>
      </div>
    </div>
  );
}

function ModelInspector() {
  return (
    <section className="inference-inspector" id="inference-inspector" aria-labelledby="inspector-title">
      <Panel id="model-graph-frame" className="model-graph-frame">
        <header className="model-graph-toolbar">
          <h2 id="inspector-title">Граф модели</h2>
          <fieldset className="inspector-switch" id="inspector-heads" aria-label="Модель">
            {[['import', 'Import / Rank'], ['x', 'Ось X'], ['y', 'Ось Y']].map(([head, label]) => (
              <label key={head} hidden={head !== 'import'}><input type="radio" name="inspector-head" value={head} defaultChecked={head === 'x'} /><span>{label}</span></label>
            ))}
          </fieldset>
          <div className="model-graph-controls" hidden>
            <label className="model-graph-activation">
              <input id="model-graph-activations" type="checkbox" role="switch" />
              <span aria-hidden="true"></span>
              Активации
            </label>
            <div className="model-graph-zoom-controls" role="group" aria-label="Масштаб графа">
              <Action type="button" size="m" data-graph-action="out" aria-label="Отдалить">−</Action>
              <output className="model-graph-zoom" aria-label="Текущий масштаб" aria-live="off"></output>
              <Action type="button" size="m" data-graph-action="in" aria-label="Приблизить">+</Action>
            </div>
            <Action type="button" size="m" data-graph-action="fit">Вся модель</Action>
            <Action type="button" size="m" data-graph-action="expand">На весь экран</Action>
          </div>
        </header>
        <div className="inspector-feedback">
          <p id="inspector-status" className="status" role="status"></p>
          <Action id="inspector-retry" type="button" size="s" hidden>Повторить загрузку</Action>
        </div>
        <div className="model-graph-selection" id="model-graph-selection" hidden>
          <div className="model-graph-selection-copy">
            <output id="model-graph-neuron" className="model-graph-neuron-readout" aria-live="off"></output>
            <p id="model-graph-selection-status" role="status"></p>
          </div>
          <Action id="model-graph-clear" type="button" size="s" aria-label="Снять выделение" title="Снять выделение" hidden>
            <span className="model-graph-clear-text">Снять выделение</span>
            <span className="model-graph-clear-icon" aria-hidden="true">×</span>
          </Action>
        </div>
        <div className="model-graph-content">
          <div className="model-graph-viewport" tabIndex={0} role="region" aria-label="Вычислительный граф модели" aria-describedby="model-graph-help" hidden>
            <canvas className="model-graph-connections" aria-hidden="true"></canvas>
            <div className="model-graph-world"></div>
          </div>
          <aside className="model-graph-details" id="model-graph-details" aria-labelledby="inspector-layer-title" hidden>
            <header className="model-graph-details-heading">
              <div>
                <p id="inspector-layer-group"></p>
                <h3 id="inspector-layer-title" tabIndex={-1}></h3>
              </div>
              <Action id="inspector-close" type="button" size="s" aria-label="Закрыть сведения о слое">×</Action>
            </header>
            <fieldset className="inspector-switch" id="inspector-modes" aria-label="Данные слоя">
              <label><input type="radio" name="inspector-mode" value="weights" defaultChecked /><span>Веса</span></label>
              <label><input type="radio" name="inspector-mode" value="activations" /><span>Активации</span></label>
            </fieldset>
            <p id="inspector-empty" className="plot-hint" role="status"></p>
            <section id="neuron-network" className="neuron-network" aria-label="Связи нейронов" hidden>
              <p id="neuron-network-dimensions" className="neuron-network-dimensions"></p>
              <form id="neuron-network-form" className="neuron-network-form">
                <label>
                  Связи
                  <select id="neuron-network-side"><option value="output">Входящие</option><option value="input">Исходящие</option></select>
                </label>
                <label>
                  Нейрон №
                  <input id="neuron-network-index" type="number" min="1" step="1" defaultValue="1" required />
                </label>
                <Action type="submit" size="s">Показать связи</Action>
              </form>
              <figure className="neuron-network-figure">
                <div className="neuron-network-labels"><span>Входы</span><span>Выходы</span></div>
                <canvas id="neuron-network-canvas" aria-label="Нейроны и соединяющие их линии с весами"></canvas>
                <figcaption className="neuron-network-legend"><span>Отрицательный</span><span>Положительный</span></figcaption>
              </figure>
              <output id="neuron-network-readout" className="neuron-network-readout"></output>
              <p id="neuron-network-status" className="plot-hint" role="status"></p>
              <div id="neuron-network-pagination" className="neuron-network-pagination" hidden>
                <Action id="neuron-network-prev" type="button" size="s" aria-label="Предыдущие связи">‹</Action>
                <span id="neuron-network-page"></span>
                <Action id="neuron-network-next" type="button" size="s" aria-label="Следующие связи">›</Action>
              </div>
              <Action id="neuron-network-overview" type="button" size="s" hidden>Обзор слоя</Action>
            </section>
            <div className="inspector-data" id="inspector-data" hidden>
              <figure className="inspector-chart">
                <div className="inspector-plot">
                  <div className="inspector-matrix">
                    <canvas tabIndex={0}></canvas>
                    <span className="inspector-cursor" aria-hidden="true" hidden></span>
                  </div>
                </div>
                <figcaption className="inspector-dimensions"></figcaption>
              </figure>
              <div className="inspector-scale" aria-label="Цветовая шкала">
                <span data-scale="min"></span><span>0</span><span data-scale="max"></span>
              </div>
              <p className="inspector-range"></p>
              <output className="inspector-cell"></output>
            </div>
          </aside>
        </div>
        <div className="model-graph-footer" id="model-graph-help" hidden>
          <p>Два пальца перемещают граф. Щипок или Ctrl + колесо меняют масштаб.</p>
          <div className="model-graph-signs" aria-label="Цветовая шкала">
            <strong id="model-graph-edge-legend">Знак веса</strong>
            <span>Отрицательный</span><span>Положительный</span>
          </div>
          <p id="model-graph-activation-status" role="status" hidden></p>
        </div>
      </Panel>
    </section>
  );
}

export default function Inference() {
  return (
    <main className="shell inference-shell" aria-labelledby="inference-title">
      <PageToolbar title="Инференс" titleId="inference-title">
        <div className="inference-inputs">
          <form id="inference-search" className="toolbar-search">
            <Field id="inference-query" type="search" icon={Magnifier} maxLength={1024}
                   autoComplete="off" spellCheck={false} aria-label="ID, MD5 или запрос monbooru"
                   placeholder="ID, MD5 или запрос monbooru" aria-describedby="inference-query-hint" />
            <Action id="inference-submit" type="submit" className="primary" size="l">Рассчитать</Action>
            <Action id="inference-upload" type="button" size="l" icon={FolderOpen}>Выбрать файл</Action>
            <input id="inference-file" type="file" accept="image/*,.jxl" hidden />
          </form>
          <p id="inference-query-hint" className="plot-hint">Пустой запрос выберет случайное изображение из monbooru.</p>
        </div>
      </PageToolbar>
      <p id="inference-status" className="status" role="status"></p>
      <div className="inference-workspace">
        <AnnotationImagePanel
          prompt="Выберите файл, перетащите изображение или вставьте его из буфера (Ctrl / ⌘ + V)."
          preview={<>
            <img id="inference-preview" alt="" />
            <canvas id="inference-heatmap" className="inference-heatmap" aria-hidden="true" hidden />
          </>}
          reference={<HeatmapControls />} />
        <AnnotationControls title="Прогноз модели" titleId="inference-results-title">
          <dl className="inference-scores">
            <div id="inference-import-card">
              <dt>Import</dt><dd id="inference-import">—</dd>
              <span className="plot-hint" id="inference-import-std"></span>
            </div>
            <div id="inference-rank-card">
              <dt>Rank</dt><dd id="inference-rank">—</dd>
              <span className="plot-hint" id="inference-rank-std"></span>
            </div>
            <div className="inference-recommendation" id="inference-decision" hidden>
              <dt>Рекомендация к импорту</dt>
              <dd id="inference-category"></dd>
              <span className="plot-hint" id="inference-cutoff"></span>
            </div>
            <div id="inference-x-card" hidden><dt id="inference-label-x">X</dt><dd id="inference-x">—</dd></div>
            <div id="inference-y-card" hidden><dt id="inference-label-y">Y</dt><dd id="inference-y">—</dd></div>
          </dl>
          <p id="inference-model" className="plot-hint" hidden></p>
          <div id="inference-checkpoint" className="checkpoint-badge" data-active-checkpoint="details" role="status">
            Проверяю модель импорта…
          </div>
          <p id="inference-import-error" className="plot-hint" hidden></p>
          <details id="inference-explain" className="review-explain" hidden>
            <summary>Похожие в базе</summary>
            <p id="inference-explain-status" className="status" role="status"></p>
            <div id="inference-neighbors" style={{display: 'grid', gap: 8, maxHeight: 300, overflowY: 'auto'}}></div>
          </details>
          <a className="inference-inspector-link" href="#inference-inspector">
            Граф модели <Icon data={ArrowDown} size={14} />
          </a>
        </AnnotationControls>
      </div>
      <ModelInspector />
    </main>
  );
}
