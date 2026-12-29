import { HttpError, request } from "./api.js";
import type { DashboardAlert, DashboardResponse } from "./contracts.d.ts";
import { errorMessage } from "./dom.js";
import { setXYNavigation } from "./map.js";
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
const healthEl = document.querySelector<HTMLElement>("[data-dash-health]");
const slaEl = document.querySelector<HTMLElement>("[data-dash-sla]");
const slaMessageEl = document.querySelector<HTMLElement>("[data-dash-sla-message]");
const slaRefreshBtn = document.querySelector<HTMLButtonElement>("[data-dash-sla-refresh]");
const slaResetBtn = document.querySelector<HTMLButtonElement>("[data-dash-sla-reset]");

const serviceNames = {
  monlearner: "MonLearner",
  python_worker: "Python Worker",
  monbooru: "Monbooru",
  scorer: "Scorer",
  monembeddb: "MonEmbedDB",
};
const classNames = {
  interactive: "Интерактивные",
  media: "Медиа",
  ml: "Машинное обучение",
  heavy: "Тяжёлые",
};
type Severity = "ok" | "warn" | "critical";

interface ServerHealth {
  status: "ok" | "degraded" | "critical";
  uptime_seconds: number;
  services: Record<keyof typeof serviceNames, { ok: boolean; latency_ms: number; detail: string }>;
  memory: { rss_mb: number; system_free_mb: number | null; pressure: "normal" | "warn" | "critical" | "unknown" };
  backup: {
    ok: boolean;
    last_backup_at: string | null;
    age_hours: number | null;
    stale: boolean;
    verify_ok: boolean | null;
    error: string | null;
  };
  alerts: Array<{ severity: "warn" | "critical"; title: string; detail: string }>;
}

interface SlaSnapshot {
  generated_at: string;
  total_requests: number;
  breach_count: number;
  error_5xx_count: number;
  classes: Record<keyof typeof classNames, {
    target_p95_ms: number;
    alert_ms: number;
    count: number;
    p50_ms: number;
    p95_ms: number;
    p99_ms: number;
    breaches: number;
    errors_5xx: number;
    status: Severity;
  }>;
  routes: Array<{ route: string; count: number; p95_ms: number; breaches: number; errors_5xx: number }>;
  slow_requests: Array<{
    id: string;
    timestamp: string;
    route: string;
    status: number;
    duration_ms: number;
    alert_ms: number;
  }>;
}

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

function renderKpis(data: DashboardResponse, hasXY: boolean, hasRank: boolean) {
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
      label: hasRank ? "Качество Rank / Import" : "Качество регрессора",
      value: imp.validation_auc != null ? `AUC ${numFmt(imp.validation_auc)}` : (imp.loaded ? "Загружен" : "Нет модели"),
      sub: imp.loaded
        ? `Val Spearman ${numFmt(imp.validation_spearman)} · Pairwise ${pctFmt(imp.train_pairwise_acc)}`
        : "Обучите модель в разделе «Модели и обучение»",
      tone: (imp.validation_auc ?? 0) >= 0.9 ? "good" : undefined,
    },
    hasXY && annotations ? {
      label: "Разметка X/Y и Лента",
      value: intFmt.format(annotations.total),
      sub: `pHash ${annotations.phash_pct.toFixed(0)}% · Лента за 24ч: ${intFmt.format(review.saved_24h)}`,
    } : {
      label: "Решения в Ленте за сутки",
      value: intFmt.format(review.saved_24h),
      sub: `Всего решений ${intFmt.format(review.saved_total)} · В очереди ${intFmt.format(review.pending_ops)}`,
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

function renderActivity(data: DashboardResponse, hasXY: boolean) {
  if (!activityEl) return;
  activityEl.replaceChildren();
  const rows = data.activity_14d.map(row => ({ ...row, ratings: hasXY ? row.ratings ?? 0 : 0 }));
  const totalArena = rows.reduce((s, r) => s + r.arena_matches, 0);
  const totalRatings = rows.reduce((s, r) => s + r.ratings, 0);
  const totalReview = rows.reduce((s, r) => s + r.review_decisions, 0);
  if (activityTotalEl) {
    activityTotalEl.textContent = [
      `Бои ${intFmt.format(totalArena)}`,
      hasXY && `X/Y ${intFmt.format(totalRatings)}`,
      `Лента ${intFmt.format(totalReview)}`,
    ].filter(Boolean).join(" · ");
  }

  const maxTotal = Math.max(1, ...rows.map((r) => r.arena_matches + r.ratings + r.review_decisions));
  const chart = el("div", "dashboard-spark");
  for (const row of rows) {
    const sum = row.arena_matches + row.ratings + row.review_decisions;
    const col = el("div", "dashboard-spark-col");
    col.title = [`${row.date}: бои ${row.arena_matches}`, hasXY && `разметка ${row.ratings}`,
      `лента ${row.review_decisions}`].filter(Boolean).join(", ");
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
  legend.append(legendItem("arena", `Бои (${intFmt.format(totalArena)})`));
  if (hasXY) legend.append(legendItem("rating", `Разметка X/Y (${intFmt.format(totalRatings)})`));
  legend.append(legendItem("review", `Лента (${intFmt.format(totalReview)})`));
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

function renderModels(data: DashboardResponse, hasXY: boolean, hasRank: boolean) {
  if (!modelsEl) return;
  modelsEl.replaceChildren();
  const { import_model: imp, xy_model: xy } = data.models;

  const impBox = el("div", "dashboard-model-box");
  impBox.append(
    el(
      "div",
      "dashboard-subhead",
      `${hasRank ? "Rank / Import" : "Импорт"} · ${imp.loaded ? (imp.mode === "regression" ? "Регрессор [−10…+10]" : "Классификатор") : "не загружен"}${imp.candidate_ready ? " · есть кандидат" : ""}`,
    ),
  );
  if (imp.loaded) {
    const dl = el("dl", "dashboard-dl");
    const rows: Array<[string, string]> = [
      ["Ревизия / обучен", `${(imp.revision ?? "—").slice(0, 10)} · ${checkpointDate(imp.trained_at, true)}`],
      ["Порог / зона сомнения", imp.threshold != null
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

  modelsEl.append(impBox);
  if (!hasXY || !xy) return;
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

  modelsEl.append(xyBox);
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

const statusColors = {
  ok: "var(--import-recommended)",
  warn: "var(--import-uncertain)",
  critical: "var(--import-rejected)",
};

function statusPill(status: Severity) {
  const labels = { ok: "Норма", warn: "Внимание", critical: "Критично" };
  if (!Object.hasOwn(labels, status)) return el("span", "dashboard-chip", "Нет данных");
  const pill = el("span", "dashboard-chip", labels[status]);
  pill.style.color = statusColors[status];
  return pill;
}

function uptime(seconds: number) {
  const days = Math.floor(seconds / 86400);
  const hours = Math.floor(seconds / 3600) % 24;
  const minutes = Math.floor(seconds / 60) % 60;
  if (seconds < 60) return `${Math.floor(seconds)} с`;
  return `${days ? `${days} дн. ` : ""}${hours ? `${hours} ч ` : ""}${minutes} мин`;
}

function backupSummary(backup: ServerHealth["backup"]) {
  if (backup.error === "not configured") return "Резервное копирование не настроено";
  const parts = [backup.last_backup_at ? `Бэкап от ${checkpointDate(backup.last_backup_at)}` : "Нет данных о бэкапе"];
  if (backup.age_hours !== null) parts.push(`${intFmt.format(backup.age_hours)} ч назад`);
  if (backup.stale) parts.push("Нет свежей копии");
  if (backup.verify_ok === true) parts.push("Проверка пройдена");
  else if (backup.verify_ok === false) parts.push("Ошибка проверки");
  if (backup.error) parts.push(backup.error);
  else if (!backup.ok) parts.push("Ошибка резервного копирования");
  return parts.join(" · ");
}

function renderHealth(data: ServerHealth) {
  if (!healthEl) return;
  const { memory, backup, services, alerts } = data;
  const summary = el("div", "actions");
  const { pressure, system_free_mb } = memory;
  const ram = el("span", "dashboard-muted", `Память · RSS ${intFmt.format(memory.rss_mb)} МБ`);
  if (pressure === "normal" || pressure === "warn" || pressure === "critical") {
    const labels = { normal: "нормальная", warn: "повышенная", critical: "критическая" };
    const free = system_free_mb == null ? "нет данных" : `${intFmt.format(system_free_mb)} МБ`;
    ram.append(` · Свободно ${free} · Нагрузка ${labels[pressure]}`);
    if (pressure !== "normal") ram.style.color = statusColors[pressure];
  } else {
    ram.append(" · ", el("span", "dashboard-chip", "ОЗУ: нет доступа"));
  }
  summary.append(
    statusPill(data.status === "degraded" ? "warn" : data.status),
    el("strong", undefined, `В работе ${uptime(data.uptime_seconds)}`),
    ram,
  );
  const backupLine = el("div", "dashboard-muted", backupSummary(backup));
  backupLine.style.overflowWrap = "anywhere";
  if (backup.verify_ok === false) backupLine.style.color = statusColors.critical;
  else if (backup.stale) backupLine.style.color = statusColors.warn;
  if (backup.ok && backup.verify_ok === null) {
    backupLine.append(el("span", "dashboard-muted", " · не проверялся"));
  }

  const chips = el("div", "dashboard-chips");
  for (const key of Object.keys(serviceNames) as (keyof typeof serviceNames)[]) {
    const { ok, latency_ms, detail } = services[key] ?? {};
    const skipped = typeof ok !== "boolean" ? "нет данных"
      : detail === "not configured" ? "не настроен"
      : ok && /\bssh\b/i.test(detail) ? "SSH · не проверен"
      : ok && /not probed/i.test(detail) ? "не проверен"
      : null;
    const state = skipped ?? (ok ? "доступен" : "недоступен");
    const chip = el("span", "dashboard-chip dashboard-legend-item");
    const dot = el("i", "dashboard-dot");
    dot.style.backgroundColor = skipped ? "var(--muted)" : ok ? statusColors.ok : statusColors.critical;
    const latency = !skipped && Number.isFinite(latency_ms) ? `${intFmt.format(latency_ms)} мс` : null;
    chip.append(dot, `${serviceNames[key]} · ${latency ?? state}`);
    chip.title = ok === false && detail ? detail : state;
    chip.setAttribute("aria-label", `${serviceNames[key]}, ${state}${latency ? `, ${latency}` : ""}`);
    chips.append(chip);
  }
  healthEl.replaceChildren(summary, backupLine, chips);
  if (alerts.length) {
    const banner = el("div", "dashboard-alerts");
    banner.setAttribute("role", "status");
    for (const alert of alerts) {
      const row = el("div", "dashboard-alert");
      if (Object.hasOwn(statusColors, alert.severity)) row.style.borderColor = statusColors[alert.severity];
      row.style.overflowWrap = "anywhere";
      const body = el("div", "dashboard-alert-body");
      body.append(el("strong", undefined, alert.title || "Уведомление"), el("span", undefined, alert.detail || "—"));
      row.append(body, statusPill(alert.severity));
      banner.append(row);
    }
    healthEl.append(banner);
  }
}

function monitoringTable(label: string, columns: string[], rows: Array<Array<string | number | HTMLElement>>) {
  const wrap = el("div");
  wrap.style.overflowX = "auto";
  const table = el("table", "dashboard-table");
  table.setAttribute("aria-label", label);
  table.style.whiteSpace = "nowrap";
  const header = table.createTHead().insertRow();
  for (const column of columns) header.append(el("th", undefined, column));
  const body = table.createTBody();
  for (const values of rows) {
    const row = body.insertRow();
    for (const value of values) row.insertCell().append(typeof value === "number" ? intFmt.format(value) : value);
  }
  wrap.append(table);
  return wrap;
}

function renderSla(data: SlaSnapshot) {
  if (!slaEl) return;
  const heading = el("div", "dashboard-card-head");
  heading.style.flexWrap = "wrap";
  heading.append(
    el("h3", "dashboard-subhead", "Время ответа по классам SLA, мс"),
    el("span", "dashboard-muted", [
      checkpointDate(data.generated_at, true),
      `Запросов ${intFmt.format(data.total_requests)}`,
      `Превышений ${intFmt.format(data.breach_count)}`,
      `Ошибок 5xx ${intFmt.format(data.error_5xx_count)}`,
    ].join(" · ")),
  );
  const keys = Object.keys(classNames) as (keyof typeof classNames)[];
  const budgets = monitoringTable("Время ответа по классам SLA, мс",
    ["Класс", "Цель p95", "Порог тревоги", "Запросы", "p50", "p95", "p99", "Превышения", "5xx", "Статус"],
    keys.map((key) => {
      const c = data.classes[key];
      return [classNames[key], c.target_p95_ms, c.alert_ms, c.count, c.p50_ms, c.p95_ms, c.p99_ms,
        c.breaches, c.errors_5xx, statusPill(c.status)];
    }),
  );

  const routes = [...data.routes].sort((a, b) => b.p95_ms - a.p95_ms).slice(0, 6);
  const slow = [...data.slow_requests].sort((a, b) => Date.parse(b.timestamp) - Date.parse(a.timestamp)).slice(0, 10);
  const details = el("details");
  details.open = slaEl.querySelector("details")?.open ?? false;
  const summary = el("summary", "dashboard-subhead", `Последние медленные запросы (${slow.length})`);
  summary.style.cursor = "pointer";
  details.append(summary, monitoringTable("Последние медленные запросы",
    ["Маршрут", "Время", "HTTP", "Длительность, мс", "Порог, мс", "ID запроса"],
    slow.map((r) => [r.route, checkpointDate(r.timestamp, true), r.status, r.duration_ms, r.alert_ms, r.id]),
  ));

  slaEl.replaceChildren(heading, budgets,
    el("h3", "dashboard-subhead", "Самые медленные маршруты по p95"),
    routes.length ? monitoringTable("Самые медленные маршруты по p95",
      ["Маршрут", "Запросы", "p95, мс", "Превышения", "5xx"],
      routes.map((r) => [r.route, r.count, r.p95_ms, r.breaches, r.errors_5xx]),
    ) : el("span", "dashboard-muted", "Данных о маршрутах пока нет"),
    slow.length ? details : el("span", "dashboard-muted", "Медленных запросов нет"),
  );
}

function monitoringError(error: unknown) {
  if (error instanceof HttpError) return `HTTP ${error.status}`;
  if (error instanceof DOMException && error.name === "TimeoutError") return "Истекло время ожидания.";
  if (error instanceof SyntaxError) return "Некорректный ответ сервера.";
  return "Повторите попытку позже.";
}

let monitoringBusy = false;
async function loadMonitoring(reset = false) {
  if (monitoringBusy) return;
  monitoringBusy = true;
  if (slaRefreshBtn) slaRefreshBtn.disabled = true;
  if (slaResetBtn) slaResetBtn.disabled = true;
  if (slaMessageEl) slaMessageEl.hidden = true;
  try {
    if (reset) {
      await request("/api/observability/sla/reset", { method: "POST", signal: AbortSignal.timeout(10_000) });
    }
    const options: RequestInit = { cache: "no-store", signal: AbortSignal.timeout(10_000) };
    const [health, sla] = await Promise.allSettled([
      request("/api/health/deep", options).then((response) => response.json()).then(renderHealth),
      request("/api/observability/sla", options).then((response) => response.json()).then(renderSla),
    ]);
    if (health.status === "rejected") {
      healthEl?.replaceChildren(el("span", "dashboard-muted", `Состояние сервера недоступно. ${monitoringError(health.reason)}`));
    }
    if (sla.status === "rejected") {
      slaEl?.replaceChildren(el("span", "dashboard-muted", `Статистика SLA недоступна. ${monitoringError(sla.reason)}`));
    }
  } catch (error) {
    if (slaMessageEl) {
      slaMessageEl.hidden = false;
      slaMessageEl.textContent = `Сервер не подтвердил сброс SLA. ${monitoringError(error)}`;
    }
  } finally {
    monitoringBusy = false;
    if (slaRefreshBtn) slaRefreshBtn.disabled = false;
    if (slaResetBtn) slaResetBtn.disabled = false;
  }
}

let dashboardRequest: AbortController | undefined;
let dashboardGeneration = 0;
async function loadOverview() {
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
    const imp = data.models.import_model;
    const hasXY = (data.has_xy ?? data.models.has_xy ?? imp.has_xy) !== false;
    const hasRank = data.has_rank ?? data.models.has_rank ?? imp.has_rank ?? false;
    setXYNavigation(hasXY);
    const xyCard = document.querySelector<HTMLElement>("[data-dash-xy]");
    if (xyCard) xyCard.hidden = !hasXY || !data.annotations;
    renderAlerts(hasXY ? data.alerts : data.alerts.flatMap(alert => {
      // Connection warnings share the annotation link with legacy audit reminders.
      if (alert.action_section === "annotation" && alert.level === "warning") {
        return [{ ...alert, action_href: "/?view=map#map-settings" }];
      }
      if (alert.action_section === "annotation" || alert.action_href === "/" || alert.action_href === "/outliers") return [];
      if (alert.action_section === "training" && alert.title.includes("X/Y")) {
        return imp.candidate_ready ? [{ ...alert, title: "Готов кандидат Rank / Import" }] : [];
      }
      return [alert];
    }));
    renderKpis(data, hasXY, hasRank);
    renderArena(data);
    renderActivity(data, hasXY);
    renderBreakdown(data);
    renderModels(data, hasXY, hasRank);
    if (hasXY && data.annotations) renderAnnotations(data);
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

async function loadDashboard() {
  await Promise.allSettled([loadOverview(), loadMonitoring()]);
}

slaRefreshBtn?.addEventListener("click", () => void loadMonitoring());
slaResetBtn?.addEventListener("click", () => {
  if (globalThis.confirm("Сбросить счётчики SLA и очистить список медленных запросов?")) void loadMonitoring(true);
});
refreshBtn?.addEventListener("click", () => void loadDashboard());
onSfwChange(() => void loadDashboard());
void loadDashboard();
