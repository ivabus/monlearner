import { request } from "./api.js";
import type { DashboardAlert, DashboardResponse } from "./contracts.d.ts";
import { errorMessage } from "./dom.js";
import { checkpointDate, onSfwChange } from "./ui.js";

const updatedEl = document.querySelector<HTMLElement>("[data-dash-updated]");
const refreshBtn = document.querySelector<HTMLButtonElement>("[data-dash-refresh]");
const alertsEl = document.querySelector<HTMLElement>("[data-dash-alerts]");
const kpisEl = document.querySelector<HTMLElement>("[data-dash-kpis]");
const arenaEl = document.querySelector<HTMLElement>("[data-dash-arena]");
const activityEl = document.querySelector<HTMLElement>("[data-dash-activity]");
const activityTotalEl = document.querySelector<HTMLElement>("[data-dash-activity-total]");
const breakdownEl = document.querySelector<HTMLElement>("[data-dash-breakdown]");
const modelsEl = document.querySelector<HTMLElement>("[data-dash-models]");
const annotationsEl = document.querySelector<HTMLElement>("[data-dash-annotations]");
const servicesEl = document.querySelector<HTMLElement>("[data-dash-services]");

const intFmt = new Intl.NumberFormat("ru-RU");
const numFmt = (v: number | null | undefined, digits = 3) =>
  typeof v === "number" && Number.isFinite(v) ? v.toFixed(digits) : "—";
const pctFmt = (v: number | null | undefined, digits = 1) =>
  typeof v === "number" && Number.isFinite(v) ? `${(v * 100).toFixed(digits)}%` : "—";
const signedFmt = (v: number | null | undefined, digits = 2) =>
  typeof v === "number" && Number.isFinite(v) ? `${v >= 0 ? "+" : ""}${v.toFixed(digits)}` : "—";

function el<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  className?: string,
  text?: string,
): HTMLElementTagNameMap[K] {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function renderAlerts(alerts: DashboardAlert[]) {
  if (!alertsEl) return;
  alertsEl.replaceChildren();
  for (const alert of alerts) {
    const row = el("div", `dashboard-alert dashboard-alert--${alert.level}`);
    const body = el("div", "dashboard-alert-body");
    body.append(el("strong", undefined, alert.title), el("span", undefined, alert.detail));
    row.append(body);
    if (alert.action_label && alert.action_href) {
      const link = el("a", "dashboard-alert-link", alert.action_label);
      link.href = alert.action_href;
      row.append(link);
    }
    alertsEl.append(row);
  }
}

function renderKpis(data: DashboardResponse) {
  if (!kpisEl) return;
  kpisEl.replaceChildren();
  const { arena, models, annotations, review } = data;
  const imp = models.import_model;
  const goalPct = arena.daily_goal > 0 ? Math.min(100, Math.round((arena.today_matches / arena.daily_goal) * 100)) : 0;

  const tiles: Array<{ label: string; value: string; sub: string; tone?: string }> = [
    {
      label: "Покрытие Арены",
      value: `${arena.compared_pct.toFixed(1)}%`,
      sub: `${intFmt.format(arena.compared)} / ${intFmt.format(arena.pool)} сыграно · с пружинами ${arena.effective_pct.toFixed(1)}%`,
      tone: arena.compared_pct >= 50 ? "good" : "accent",
    },
    {
      label: "Бои сегодня",
      value: `${intFmt.format(arena.today_matches)} / ${intFmt.format(arena.daily_goal)}`,
      sub: `${goalPct}% цели · всего ${intFmt.format(arena.active_matches)} боёв`,
      tone: arena.today_matches >= arena.daily_goal ? "good" : undefined,
    },
    {
      label: "Качество регрессора",
      value: imp.validation_auc !== null ? `AUC ${numFmt(imp.validation_auc)}` : (imp.loaded ? "Загружен" : "Нет модели"),
      sub: imp.loaded
        ? `Val Spearman ${numFmt(imp.validation_spearman)} · Pairwise ${pctFmt(imp.train_pairwise_acc)}`
        : "Обучите модель в разделе «Модели и обучение»",
      tone: (imp.validation_auc ?? 0) >= 0.9 ? "good" : undefined,
    },
    {
      label: "Разметка X/Y и Лента",
      value: intFmt.format(annotations.total),
      sub: `pHash ${annotations.phash_pct.toFixed(0)}% · Лента за 24ч: ${intFmt.format(review.saved_24h)}`,
    },
  ];

  for (const tile of tiles) {
    const card = el("div", `dashboard-kpi${tile.tone ? ` dashboard-kpi--${tile.tone}` : ""}`);
    card.append(
      el("span", "dashboard-kpi-label", tile.label),
      el("strong", "dashboard-kpi-value", tile.value),
      el("span", "dashboard-kpi-sub", tile.sub),
    );
    kpisEl.append(card);
  }
}

function renderArena(data: DashboardResponse) {
  if (!arenaEl) return;
  arenaEl.replaceChildren();
  const { arena } = data;
  const pool = Math.max(1, arena.pool);
  const comparedPct = (arena.compared / pool) * 100;
  const springPct = (arena.spring_linked / pool) * 100;

  const barWrap = el("div", "dashboard-coverage-wrap");
  const bar = el("div", "dashboard-stacked-bar");
  const segPlayed = el("div", "dashboard-seg dashboard-seg--played");
  segPlayed.style.width = `${comparedPct.toFixed(2)}%`;
  segPlayed.title = `Сыграно: ${intFmt.format(arena.compared)}`;
  const segSpring = el("div", "dashboard-seg dashboard-seg--spring");
  segSpring.style.width = `${springPct.toFixed(2)}%`;
  segSpring.title = `Покрыто пружинами вариантов: ${intFmt.format(arena.spring_linked)}`;
  bar.append(segPlayed, segSpring);

  const legend = el("div", "dashboard-legend");
  legend.append(
    legendItem("played", `Сыграно: ${intFmt.format(arena.compared)} (${arena.compared_pct.toFixed(1)}%)`),
    legendItem("spring", `Пружиной: +${intFmt.format(arena.spring_linked)}`),
    legendItem("unplayed", `Без боёв: ${intFmt.format(arena.unplayed)}`),
  );
  barWrap.append(bar, legend);

  // Match depth histogram
  const depthHead = el("div", "dashboard-subhead", "Глубина покрытия (боёв на изображение)");
  const depthList = el("div", "dashboard-bars");
  const maxDepth = Math.max(1, ...arena.match_depth.map((d) => d.count));
  for (const row of arena.match_depth) {
    const item = el("div", "dashboard-bar-row");
    item.append(el("span", "dashboard-bar-label", row.bucket));
    const track = el("div", "dashboard-bar-track");
    const fill = el("div", `dashboard-bar-fill${row.bucket === "0" ? " dashboard-bar-fill--muted" : ""}`);
    fill.style.width = `${Math.max(row.count > 0 ? 1.5 : 0, (row.count / maxDepth) * 100).toFixed(1)}%`;
    track.append(fill);
    const countPct = arena.pool > 0 ? `${((row.count / arena.pool) * 100).toFixed(1)}%` : "0%";
    item.append(track, el("span", "dashboard-bar-val", `${intFmt.format(row.count)} · ${countPct}`));
    depthList.append(item);
  }

  // Graph & Variants mini-grid
  const stats = el("dl", "dashboard-dl");
  const pairs: Array<[string, string]> = [
    ["Гигантская компонента", `${intFmt.format(arena.graph.giant_size)} (${arena.graph.giant_pct.toFixed(1)}%)`],
    ["Компонент / пар", `${intFmt.format(arena.graph.components)} · изолированных пар: ${intFmt.format(arena.graph.isolated_pairs)}`],
    ["Циклы противоречий", `${intFmt.format(arena.graph.cycles)} (в ${intFmt.format(arena.graph.chains_with_cycles)} цепях)`],
    ["Группы вариантов", `${intFmt.format(arena.variants.confirmed_groups)} (${intFmt.format(arena.variants.grouped_items)} изобр.) · кандидатов: ${intFmt.format(arena.variants.pending_candidates)}`],
    ["Elo (мед. / σ / макс)", `${arena.elo_median !== null ? Math.round(arena.elo_median) : "—"} / ${arena.elo_std !== null ? Math.round(arena.elo_std) : "—"} / ${arena.elo_max ?? "—"}`],
    ["Режим / непересчитано BT", `${arena.rating_mode} · ожидают: ${intFmt.format(arena.pending_bt_matches)} · ничьих: ${intFmt.format(arena.draws)}`],
  ];
  for (const [k, v] of pairs) {
    stats.append(el("dt", undefined, k), el("dd", undefined, v));
  }

  arenaEl.append(barWrap, depthHead, depthList, stats);
}

function legendItem(kind: string, text: string) {
  const wrap = el("span", "dashboard-legend-item");
  wrap.append(el("i", `dashboard-dot dashboard-dot--${kind}`), el("span", undefined, text));
  return wrap;
}

function renderActivity(data: DashboardResponse) {
  if (!activityEl) return;
  activityEl.replaceChildren();
  const rows = data.activity_14d;
  const totalArena = rows.reduce((s, r) => s + r.arena_matches, 0);
  const totalRatings = rows.reduce((s, r) => s + r.ratings, 0);
  const totalReview = rows.reduce((s, r) => s + r.review_decisions, 0);
  if (activityTotalEl) {
    activityTotalEl.textContent = `Бои ${intFmt.format(totalArena)} · X/Y ${intFmt.format(totalRatings)} · Лента ${intFmt.format(totalReview)}`;
  }

  const maxTotal = Math.max(1, ...rows.map((r) => r.arena_matches + r.ratings + r.review_decisions));
  const chart = el("div", "dashboard-spark");
  for (const row of rows) {
    const sum = row.arena_matches + row.ratings + row.review_decisions;
    const col = el("div", "dashboard-spark-col");
    col.title = `${row.date}: бои ${row.arena_matches}, разметка ${row.ratings}, лента ${row.review_decisions}`;
    const stack = el("div", "dashboard-spark-stack");
    const h = (n: number) => `${((n / maxTotal) * 100).toFixed(1)}%`;
    if (row.review_decisions > 0) {
      const s = el("div", "dashboard-spark-seg dashboard-spark-seg--review");
      s.style.height = h(row.review_decisions);
      stack.append(s);
    }
    if (row.ratings > 0) {
      const s = el("div", "dashboard-spark-seg dashboard-spark-seg--rating");
      s.style.height = h(row.ratings);
      stack.append(s);
    }
    if (row.arena_matches > 0) {
      const s = el("div", "dashboard-spark-seg dashboard-spark-seg--arena");
      s.style.height = h(row.arena_matches);
      stack.append(s);
    }
    if (sum === 0) stack.append(el("div", "dashboard-spark-zero"));
    col.append(stack, el("span", "dashboard-spark-day", row.date.slice(8)));
    chart.append(col);
  }

  const legend = el("div", "dashboard-legend");
  legend.append(
    legendItem("arena", `Бои (${intFmt.format(totalArena)})`),
    legendItem("rating", `Разметка X/Y (${intFmt.format(totalRatings)})`),
    legendItem("review", `Лента (${intFmt.format(totalReview)})`),
  );
  activityEl.append(chart, legend);
}

function renderBreakdown(data: DashboardResponse) {
  if (!breakdownEl) return;
  breakdownEl.replaceChildren();
  const { arena } = data;
  const table = el("table", "dashboard-table");
  const thead = el("thead");
  const headRow = el("tr");
  for (const h of ["Рейтинг", "Всего", "Сыграно", "%", "Ср. Elo"]) headRow.append(el("th", undefined, h));
  thead.append(headRow);
  const tbody = el("tbody");
  for (const r of arena.by_rating) {
    const tr = el("tr");
    tr.append(
      el("td", `rating-tag rating-tag--${r.rating}`, r.rating),
      el("td", undefined, intFmt.format(r.total)),
      el("td", undefined, intFmt.format(r.compared)),
      el("td", undefined, `${r.pct.toFixed(1)}%`),
      el("td", undefined, r.avg_elo !== null ? String(r.avg_elo) : "—"),
    );
    tbody.append(tr);
  }
  table.append(thead, tbody);

  const sourceNames: Record<string, string> = {
    import_dataset: "Датасет",
    inbox: "Лента",
    manual: "Вручную",
  };
  const chips = el("div", "dashboard-chips");
  for (const s of arena.by_source) {
    chips.append(
      el("span", "dashboard-chip", `${sourceNames[s.source] ?? s.source}: ${intFmt.format(s.compared)} / ${intFmt.format(s.total)}`),
    );
  }
  chips.append(
    el("span", "dashboard-chip", `meta:import ${intFmt.format(arena.by_label.import)}`),
    el("span", "dashboard-chip", `meta:no_import ${intFmt.format(arena.by_label.no_import)}`),
    el("span", "dashboard-chip", `без метки ${intFmt.format(arena.by_label.unlabelled)}`),
  );

  breakdownEl.append(table, chips);
}

function renderModels(data: DashboardResponse) {
  if (!modelsEl) return;
  modelsEl.replaceChildren();
  const { import_model: imp, xy_model: xy } = data.models;

  const impBox = el("div", "dashboard-model-box");
  impBox.append(
    el(
      "div",
      "dashboard-subhead",
      `Импорт · ${imp.loaded ? (imp.mode === "regression" ? "Регрессор [−10…+10]" : "Классификатор") : "не загружен"}${imp.candidate_ready ? " · есть кандидат" : ""}`,
    ),
  );
  if (imp.loaded) {
    const dl = el("dl", "dashboard-dl");
    const rows: Array<[string, string]> = [
      ["Ревизия / обучен", `${(imp.revision ?? "—").slice(0, 10)} · ${checkpointDate(imp.trained_at, true)}`],
      ["Порог / зона сомнения", imp.threshold !== null
        ? `${imp.threshold.toFixed(3)}${imp.uncertainty ? ` · [${imp.uncertainty[0].toFixed(2)}, ${imp.uncertainty[1].toFixed(2)}]` : ""}`
        : "—"],
      ["Val ROC-AUC / BalAcc", `${numFmt(imp.validation_auc)} / ${numFmt(imp.validation_bal_acc)}`],
      ["Val Spearman / MAE", `${numFmt(imp.validation_spearman)} / ${numFmt(imp.validation_mae)}`],
      ["Val Auto-Prec / P@50", `${pctFmt(imp.validation_auto_prec)} / ${pctFmt(imp.validation_p50)}`],
      ["Train Pairwise / AUC", `${pctFmt(imp.train_pairwise_acc)} / ${numFmt(imp.train_auc)}`],
    ];
    for (const [k, v] of rows) dl.append(el("dt", undefined, k), el("dd", undefined, v));
    impBox.append(dl);
  }

  const xyBox = el("div", "dashboard-model-box");
  xyBox.append(
    el(
      "div",
      "dashboard-subhead",
      `Голова X/Y · ${xy.loaded ? `${xy.encoder_name ?? "fusion"} (${xy.image_size ?? "?"}px)` : "не загружена"}${xy.candidate_ready ? " · есть кандидат" : ""}`,
    ),
  );
  if (xy.loaded) {
    const dl = el("dl", "dashboard-dl");
    const rows: Array<[string, string]> = [
      ["Ревизия / обучен", `${(xy.revision ?? "—").slice(0, 10)} · ${checkpointDate(xy.trained_at, true)}`],
      [`OOF MAE (${data.axes.x} / ${data.axes.y})`, `${numFmt(xy.oof_mae_x)} / ${numFmt(xy.oof_mae_y)}`],
      [`Train MAE (${data.axes.x} / ${data.axes.y})`, `${numFmt(xy.train_mae_x)} / ${numFmt(xy.train_mae_y)}`],
    ];
    for (const [k, v] of rows) dl.append(el("dt", undefined, k), el("dd", undefined, v));
    xyBox.append(dl);
  }

  modelsEl.append(impBox, xyBox);
}

function renderAnnotations(data: DashboardResponse) {
  if (!annotationsEl) return;
  annotationsEl.replaceChildren();
  const { annotations: ann, axes } = data;
  const dl = el("dl", "dashboard-dl");
  const rows: Array<[string, string]> = [
    ["Всего размечено", `${intFmt.format(ann.total)} (pHash: ${intFmt.format(ann.with_phash)} · ${ann.phash_pct.toFixed(1)}%)`],
    [`Среднее (${axes.x} / ${axes.y})`, `${signedFmt(ann.mean_x)} / ${signedFmt(ann.mean_y)}`],
    ["Квадранты (+/+ · +/− · −/+ · −/−)", `${intFmt.format(ann.quadrants.pp)} · ${intFmt.format(ann.quadrants.pn)} · ${intFmt.format(ann.quadrants.np)} · ${intFmt.format(ann.quadrants.nn)}`],
    ["Контрольный аудит", ann.audit.sampled > 0
      ? `${intFmt.format(ann.audit.reviewed)} / ${intFmt.format(ann.audit.sampled)} пройдено`
      : "Не запускался"],
  ];
  if (ann.audit.reviewed > 0) {
    rows.push(
      ["Аудит MAE (X / Y)", `${numFmt(ann.audit.mae_x, 2)} / ${numFmt(ann.audit.mae_y, 2)}`],
      ["Дрейф оценок (X / Y)", `${signedFmt(ann.audit.drift_x, 2)} / ${signedFmt(ann.audit.drift_y, 2)}`],
    );
  }
  for (const [k, v] of rows) dl.append(el("dt", undefined, k), el("dd", undefined, v));
  annotationsEl.append(dl);
}

function renderServices(data: DashboardResponse) {
  if (!servicesEl) return;
  servicesEl.replaceChildren();
  const { services, review } = data;
  const dl = el("dl", "dashboard-dl");
  const mb = services.monbooru;
  const mbStatus = !mb.configured
    ? "Не подключён"
    : mb.reachable
    ? `Доступен (${mb.galleries.map((g) => `${g.name}: ${g.total !== null ? intFmt.format(g.total) : "?"}`).join(" · ")})`
    : `Нет ответа (${mb.url})`;
  const rows: Array<[string, string]> = [
    ["Monbooru", mbStatus],
    ["Python worker", `Устройство: ${services.worker.device} · очередь: ${services.worker.interactive_queued} инт. / ${services.worker.background_queued} фон`],
    ["Rust-скорер / MonEmbedDB", `${services.scorer.configured ? "подключён" : "локально"} · MonEmbedDB: ${services.monembeddb.mode === "off" ? "выкл" : `${services.monembeddb.mode} (${services.monembeddb.target})`}`],
    ["Очередь Ленты", `В работе: ${intFmt.format(review.pending_ops)} · Ошибок: ${intFmt.format(review.failed_ops)} · За 24ч: ${intFmt.format(review.saved_24h)}`],
    ["Всего решений Ленты", `${intFmt.format(review.saved_total)} (принято ${intFmt.format(review.accepted_total)} / отклонено ${intFmt.format(review.rejected_total)})`],
  ];
  for (const [k, v] of rows) dl.append(el("dt", undefined, k), el("dd", undefined, v));
  servicesEl.append(dl);
}

let dashboardRequest: AbortController | undefined;
let dashboardGeneration = 0;
async function loadDashboard() {
  const generation = ++dashboardGeneration;
  dashboardRequest?.abort();
  const controller = dashboardRequest = new AbortController();
  if (refreshBtn) refreshBtn.disabled = true;
  try {
    const response = await request("/api/dashboard", { signal: controller.signal, cache: "no-store" });
    const data: DashboardResponse = await response.json();
    if (generation !== dashboardGeneration) return;
    if (updatedEl) {
      updatedEl.textContent = `Обновлено ${checkpointDate(data.generated_at, true)}${data.sfw ? " · Только SFW" : ""}`;
    }
    renderAlerts(data.alerts);
    renderKpis(data);
    renderArena(data);
    renderActivity(data);
    renderBreakdown(data);
    renderModels(data);
    renderAnnotations(data);
    renderServices(data);
  } catch (error) {
    if (generation === dashboardGeneration && updatedEl) updatedEl.textContent = `Ошибка: ${errorMessage(error)}`;
  } finally {
    if (generation === dashboardGeneration) {
      dashboardRequest = undefined;
      if (refreshBtn) refreshBtn.disabled = false;
    }
  }
}

refreshBtn?.addEventListener("click", () => void loadDashboard());
onSfwChange(() => void loadDashboard());
void loadDashboard();
