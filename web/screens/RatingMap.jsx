import {Magnifier, Minus, Plus} from '@gravity-ui/icons';
import {SegmentedRadioGroup, Text} from '@gravity-ui/uikit';
import {Action, Field, PageToolbar, Panel, ReloadModels, SelectField} from '../components.jsx';

export function RatingMap() {
  return (
    <section id="map" className="screen-view" aria-labelledby="map-title" hidden>
      <PageToolbar title="Карта оценок" titleId="map-title">
        <SegmentedRadioGroup name="map-dataset" defaultValue="manual" size="l" aria-label="Датасет карты">
          <SegmentedRadioGroup.Option value="manual">Ручные оценки</SegmentedRadioGroup.Option>
          <SegmentedRadioGroup.Option value="recommender">Датасет рекомендателя</SegmentedRadioGroup.Option>
          <SegmentedRadioGroup.Option value="default">Галерея default</SegmentedRadioGroup.Option>
        </SegmentedRadioGroup>
        <form id="map-query-form" className="toolbar-search">
          <Field id="map-query" type="search" icon={Magnifier} maxLength={1024}
                 placeholder="Фильтр галереи, например rating:general" aria-label="Фильтр галереи monbooru"
                 autoComplete="off" spellCheck={false} />
          <Action id="apply-map-query" type="submit" size="l">Фильтровать галерею</Action>
        </form>
        <div className="actions toolbar-actions">
          <div className="actions" aria-label="Масштаб карты" role="group">
            <Action id="zoom-out" type="button" icon={Minus} aria-label="Уменьшить масштаб" />
            <Action id="zoom-in" type="button" icon={Plus} aria-label="Увеличить масштаб" />
            <Action id="reset-view" type="button" view="outlined">Сбросить вид</Action>
          </div>
          <Action id="reload-map" type="button">Обновить</Action>
          <ReloadModels />
        </div>
      </PageToolbar>
      <div className="workspace map-workspace">
        <Panel>
          <div className="stage map-chart-frame">
            <div id="map-chart">
              <canvas id="map-canvas" aria-label="Точки ручных оценок от −10 до +10 по каждой оси">
                Выберите оценку в списке в боковой панели.
              </canvas>
              <div id="map-hover" className="map-hover" aria-hidden="true" hidden>
                <img id="map-thumbnail" alt="" />
                <span id="map-hover-label"></span>
                <span id="map-hover-import"></span>
              </div>
            </div>
          </div>
          <div className="map-caption">
            <span>Два пальца двигают карту, щипок или Ctrl + колесо меняют масштаб. Обводка отмечает ручные оценки.</span>
          </div>
        </Panel>
        <Panel className="map-sidebar" role="complementary" aria-label="Управление картой">
          <div className="panel-heading">
            <Text as="h2" variant="subheader-2">Оценки</Text>
            <span id="map-count" className="map-count" aria-live="polite"></span>
          </div>
          <div className="map-details">
            <form id="map-semantic-form" style={{marginBottom: 12}}>
              <label htmlFor="map-semantic">Семантический поиск (SigLIP 2)</label>
              <div className="toolbar-search">
                <Field id="map-semantic" type="search" maxLength={512} placeholder="Например, ночной город"
                       autoComplete="off" spellCheck={false} />
                <Action type="submit" icon={Magnifier} aria-label="Искать по смыслу" />
                <Action id="map-semantic-clear" type="button" size="s">Сбросить</Action>
              </div>
              <p id="map-semantic-status" className="status" role="status" hidden></p>
            </form>
            <div className="map-color-controls">
              <label><input id="map-color" type="checkbox" /> Показать Import / Rank цветом</label>
              <SelectField id="map-color-axis" aria-label="Ось раскраски карты" hidden>
                <option value="import">Ось: Import</option>
                <option value="rank">Ось: Rank</option>
              </SelectField>
              <SelectField id="map-category" aria-label="Категория прогноза импорта" hidden>
                <option value="">Все прогнозы</option>
                <option value="recommended">Рекомендовано</option>
                <option value="uncertain">Сомнительно</option>
                <option value="rejected">Не рекомендовано</option>
                <option value="unknown">Без прогноза</option>
              </SelectField>
              <div id="map-import-legend" className="map-import-legend" hidden>
                <div id="map-import-gradient" aria-hidden="true"></div>
                <span id="map-import-range"></span>
                <ul aria-label="Рекомендации к импорту">
                  <li data-import="rejected">Не рекомендовано</li>
                  <li id="map-import-uncertain" data-import="uncertain">Сомнительно</li>
                  <li data-import="recommended">Рекомендовано</li>
                  <li data-import="unknown">Без прогноза</li>
                </ul>
              </div>
              <p id="map-import-status" className="status" role="status" hidden></p>
            </div>
            <label htmlFor="map-search">Найти в текущей выборке</label>
            <Field id="map-search" type="search" icon={Magnifier} placeholder="Имя, ID или MD5" autoComplete="off" spellCheck={false} />
            <p id="map-status" className="status" role="status"></p>
            <figure id="map-selection" hidden>
              <div className="map-preview">
                <p id="map-preview-status" role="status"></p>
                <img id="map-preview" alt="" hidden />
              </div>
              <figcaption id="map-selected-label"></figcaption>
              <Action id="edit-selection" className="primary" type="button" disabled>Открыть в разметке</Action>
            </figure>
            <div id="map-results" className="map-results" aria-label="Список оценок"></div>
            <nav id="map-pages" className="actions map-pages" aria-label="Страницы списка" hidden>
              <Action id="map-prev" type="button">Назад</Action>
              <span id="map-page"></span>
              <Action id="map-next" type="button">Дальше</Action>
            </nav>
          </div>
        </Panel>
      </div>
    </section>
  );
}
