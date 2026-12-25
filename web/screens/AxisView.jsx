import {Minus, Plus} from '@gravity-ui/icons';
import {Text} from '@gravity-ui/uikit';
import {Action, Field, PageToolbar, Panel, SelectField} from '../components.jsx';

export function AxisView() {
  return (
    <section id="axis-view" className="screen-view" aria-labelledby="axis-heading" hidden>
      <PageToolbar title="Вид оси" titleId="axis-heading">
        <div className="actions toolbar-actions">
          <Action id="axis-reload" type="button">Обновить оценки</Action>
          <Action id="axis-discard" type="button" view="outlined" disabled>Сбросить правки</Action>
          <Action id="axis-save" className="primary" type="button" disabled>Сохранить</Action>
        </div>
      </PageToolbar>
      <Panel className="axis-workspace">
        <div className="axis-toolbar">
          <form id="axis-filter" className="axis-filter">
            <div>
              <label htmlFor="axis-scale">Ось</label>
              <SelectField id="axis-scale">
                <option value="x">X</option>
                <option value="y">Y</option>
              </SelectField>
            </div>
            <div>
              <label htmlFor="axis-from">От</label>
              <Field id="axis-from" type="number" min="-10" max="10" step="any" defaultValue="-10" required />
            </div>
            <div>
              <label htmlFor="axis-to">До</label>
              <Field id="axis-to" type="number" min="-10" max="10" step="any" defaultValue="10" required />
            </div>
            <Action id="axis-apply" type="submit" size="l">Показать интервал</Action>
          </form>
          <div className="actions axis-zoom" aria-label="Масштаб оси">
            <Action id="axis-zoom-out" type="button" icon={Minus} aria-label="Уменьшить масштаб оси" />
            <Action id="axis-zoom-in" type="button" icon={Plus} aria-label="Увеличить масштаб оси" />
            <Action id="axis-reset-zoom" type="button">Сбросить масштаб</Action>
          </div>
        </div>
        <p className="status axis-status" id="axis-status" role="status"></p>
        <div className="axis-plot">
          <canvas id="axis-canvas" tabIndex={0} aria-label="Шкала оценок выбранной оси" aria-describedby="axis-hint">
            Оценки изображений по выбранной оси.
          </canvas>
          <div id="axis-thumbnails" className="axis-thumbnails" aria-hidden="true"></div>
          <div id="axis-marquee" className="axis-marquee" aria-hidden="true" hidden></div>
          <div id="axis-tooltip" className="axis-tooltip" aria-hidden="true" hidden>
            <img id="axis-tooltip-image" alt="" hidden />
            <div className="axis-tooltip-label">
              <span id="axis-tooltip-name"></span>
              <strong id="axis-tooltip-score"></strong>
            </div>
          </div>
        </div>
        <div className="axis-caption">
          <p id="axis-count" aria-live="polite"></p>
          <p id="axis-hint">Стрелки выбирают соседнюю точку. Ctrl или ⌘ с кликом добавляет точку к выделению. Потяните за пустое место для выделения диапазона. Колесо меняет масштаб.</p>
          <form id="axis-edit-form" className="actions">
            <label><input id="axis-drag-edit" type="checkbox" /> Сдвигать оценки перетаскиванием</label>
            <label htmlFor="axis-delta">Сдвиг выбранных точек</label>
            <Field id="axis-delta" type="number" min="-20" max="20" step="any" placeholder="Например, 0,5" required disabled />
            <Action id="axis-shift" type="submit" disabled>Применить сдвиг</Action>
          </form>
        </div>
        <div className="axis-inspector">
          <p id="axis-placeholder">Нажмите на точку, чтобы увидеть изображение.</p>
          <figure id="axis-selection" hidden>
            <div className="axis-preview">
              <img id="axis-preview" alt="" hidden />
              <p id="axis-preview-status" role="status"></p>
            </div>
            <figcaption className="axis-selection-label">
              <strong id="axis-name"></strong>
              <p id="axis-scores"></p>
            </figcaption>
          </figure>
          <section id="axis-nearby" aria-labelledby="axis-nearby-heading" hidden>
            <Text as="h3" variant="subheader-1" id="axis-nearby-heading">Точки рядом</Text>
            <div id="axis-nearby-list" className="axis-nearby-list"></div>
          </section>
        </div>
      </Panel>
    </section>
  );
}
