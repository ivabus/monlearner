import {Text} from '@gravity-ui/uikit';
import {Action, PageToolbar, Panel} from '../components.jsx';

export const title = 'Обзор системы · MonLearner';
export const script = 'dashboard';

export default function DashboardPage() {
  return (
    <main className="page-main dashboard-page">
      <PageToolbar
        title="Обзор системы"
        description={<p className="subtitle" data-dash-updated="">Загрузка состояния…</p>}
      >
        <div className="actions">
          <Action type="button" data-dash-refresh="">Обновить</Action>
        </div>
      </PageToolbar>

      <section className="dashboard-alerts" data-dash-alerts="" aria-label="Требует внимания"></section>

      <section className="dashboard-kpis" data-dash-kpis="" aria-label="Ключевые показатели"></section>

      <div className="dashboard-grid">
        <Panel className="dashboard-card dashboard-card--wide">
          <div className="dashboard-card-head">
            <Text as="h2" variant="subheader-2">Покрытие Арены и граф боёв</Text>
            <a href="/arena">Открыть Арену</a>
          </div>
          <div data-dash-arena=""></div>
        </Panel>

        <Panel className="dashboard-card">
          <div className="dashboard-card-head">
            <Text as="h2" variant="subheader-2">Активность за 14 дней</Text>
            <span className="dashboard-muted" data-dash-activity-total=""></span>
          </div>
          <div data-dash-activity=""></div>
        </Panel>

        <Panel className="dashboard-card">
          <div className="dashboard-card-head">
            <Text as="h2" variant="subheader-2">Покрытие по рейтингам и источникам</Text>
          </div>
          <div data-dash-breakdown=""></div>
        </Panel>

        <Panel className="dashboard-card">
          <div className="dashboard-card-head">
            <Text as="h2" variant="subheader-2">Модели и качество</Text>
            <a href="/training">Модели и обучение</a>
          </div>
          <div data-dash-models=""></div>
        </Panel>

        <Panel className="dashboard-card" data-dash-xy="" hidden>
          <div className="dashboard-card-head">
            <Text as="h2" variant="subheader-2">Разметка X/Y и калибровка</Text>
            <a href="/">Разметка</a>
          </div>
          <div data-dash-annotations=""></div>
        </Panel>

        <Panel className="dashboard-card">
          <div className="dashboard-card-head">
            <Text as="h2" variant="subheader-2">Сервисы и очередь Ленты</Text>
            <a href="/import-review">Лента</a>
          </div>
          <div data-dash-services=""></div>
        </Panel>

        <Panel className="dashboard-card dashboard-card--wide">
          <div className="dashboard-card-head" style={{flexWrap: 'wrap'}}>
            <Text as="h2" variant="subheader-2">Сервер, SLA и бэкапы</Text>
            <div className="actions">
              <Action type="button" data-dash-sla-refresh="">Обновить SLA</Action>
              <Action type="button" view="outlined-danger" data-dash-sla-reset="">Сбросить SLA</Action>
            </div>
          </div>
          <div className="dashboard-muted" role="status" data-dash-sla-message="" hidden></div>
          <div className="dashboard-coverage-wrap" data-dash-health="">
            <span className="dashboard-muted">Проверяем состояние сервера…</span>
          </div>
          <div className="dashboard-coverage-wrap" data-dash-sla="">
            <span className="dashboard-muted">Загружаем статистику SLA…</span>
          </div>
        </Panel>
      </div>
    </main>
  );
}
