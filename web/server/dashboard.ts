import type { DashboardAlert, DashboardResponse } from "../client/contracts.d.ts";
import { type ArenaStore, distribution, recomputeArenaRatings, VARIANT_HARD_SIMILARITY } from "./arena-storage.ts";
import { buildVariantCandidateClusters } from "./arena.ts";
import { json, type Router } from "./http.ts";
import { activeXY, type Inference } from "./inference.ts";
import type { Monbooru } from "./monbooru.ts";
import { exists, type ImportReviews, type Ratings, ratingTime, type SourceConfig } from "./storage.ts";

export interface DashboardDeps {
  arenaStore: ArenaStore;
  ratings: Ratings;
  reviews: ImportReviews;
  worker: Inference;
  getMonbooru: () => Monbooru;
  getSource: () => SourceConfig;
  galleries: string[];
  device: string;
  scorerConfigured: boolean;
  monembeddb: () => { url?: string; ssh?: string };
  candidates: { xy: string; import: string };
  isSfw: () => boolean;
}

const RATING_ORDER = ["general", "sensitive", "questionable", "explicit", "unknown"];
const SOURCE_ORDER = ["import_dataset", "inbox", "manual"];

function num(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

function rec(value: unknown): Record<string, unknown> | undefined {
  return value && typeof value === "object" && !Array.isArray(value)
    ? value as Record<string, unknown>
    : undefined;
}

function pct(part: number, total: number): number {
  return total > 0 ? Math.round((part / total) * 1000) / 10 : 0;
}

function pairKey(a: string, b: string): string {
  return a < b ? `${a}:${b}` : `${b}:${a}`;
}

function utcDay(date: Date): string {
  return date.toISOString().slice(0, 10);
}

function buildDayWindow(now: Date, days = 14): string[] {
  const out: string[] = [];
  const base = Date.UTC(now.getUTCFullYear(), now.getUTCMonth(), now.getUTCDate());
  for (let offset = days - 1; offset >= 0; offset--) {
    out.push(utcDay(new Date(base - offset * 86_400_000)));
  }
  return out;
}

function extractDay(timestamp: string | null | undefined): string | null {
  if (!timestamp) return null;
  const trimmed = timestamp.trim();
  if (/^\d{4}-\d{2}-\d{2}/.test(trimmed)) return trimmed.slice(0, 10);
  const parsed = Date.parse(trimmed);
  return Number.isFinite(parsed) ? utcDay(new Date(parsed)) : null;
}

export async function buildDashboard(
  deps: DashboardDeps,
  signal?: AbortSignal,
): Promise<DashboardResponse> {
  const now = new Date();
  const sfw = deps.isSfw();
  const days = buildDayWindow(now, 14);
  const daySet = new Set(days);
  const since14dIso = `${days[0]}T00:00:00.000Z`;
  const since24hIso = new Date(now.getTime() - 86_400_000).toISOString();

  // 1. Arena snapshot, coverage, depth histogram, graph health, variants
  const arenaStats = deps.arenaStore.stats(sfw);
  const snapshot = deps.arenaStore.readSnapshot();
  const visibleItems = sfw
    ? snapshot.items.filter((item) => item.rating === "general")
    : snapshot.items;
  const visibleMd5 = new Map(visibleItems.map((item) => [item.md5, item]));
  const isVisibleMatch = (m: typeof snapshot.matches[number]) =>
    !m.undone && visibleMd5.has(m.left_md5) && visibleMd5.has(m.right_md5);
  const activeMatches = snapshot.matches.filter(isVisibleMatch);
  const variantPairs = deps.arenaStore.readVariants();
  const variantGroups = deps.arenaStore.readVariantGroups();
  if (sfw && visibleItems.length !== snapshot.items.length) {
    // Replay only the visible graph on detached copies. Global Elo and spring
    // links can include opponents that are hidden even for a general image.
    for (const item of visibleItems) item.elo = item.init_elo;
    const result = recomputeArenaRatings(
      visibleItems, activeMatches, arenaStats.rating_mode, arenaStats.prior_std,
      arenaStats.group_prior_std, variantPairs, variantGroups.groups, variantGroups.dismissed,
    );
    arenaStats.spring_linked_items = result.springLinkedItems;
    arenaStats.elo_stats = distribution(visibleItems.map(item => item.elo));
    arenaStats.today_matches = activeMatches.filter(match =>
      new Date(ratingTime(match.timestamp)).toDateString() === now.toDateString()
    ).length;
    if (arenaStats.pending_bt_matches) {
      arenaStats.pending_bt_matches = snapshot.matches.slice(-arenaStats.pending_bt_matches).filter(isVisibleMatch).length;
    }
  }

  const depthBuckets = [
    { bucket: "0", count: 0 },
    { bucket: "1", count: 0 },
    { bucket: "2–3", count: 0 },
    { bucket: "4–7", count: 0 },
    { bucket: "8+", count: 0 },
  ];
  const ratingMap = new Map<string, { total: number; compared: number; eloSum: number; scoreSum: number }>();
  const sourceMap = new Map<string, { total: number; compared: number }>();
  const labelCounts = { import: 0, no_import: 0, unlabelled: 0 };
  let compared = 0;
  let maxElo: number | null = null;

  for (const item of visibleItems) {
    const m = item.matches;
    if (m === 0) depthBuckets[0].count++;
    else if (m === 1) depthBuckets[1].count++;
    else if (m <= 3) depthBuckets[2].count++;
    else if (m <= 7) depthBuckets[3].count++;
    else depthBuckets[4].count++;

    if (m > 0) compared++;
    if (maxElo === null || item.elo > maxElo) maxElo = item.elo;

    const r = ratingMap.get(item.rating) ?? { total: 0, compared: 0, eloSum: 0, scoreSum: 0 };
    r.total++;
    if (m > 0) r.compared++;
    r.eloSum += item.elo;
    r.scoreSum += item.score;
    ratingMap.set(item.rating, r);

    const s = sourceMap.get(item.source) ?? { total: 0, compared: 0 };
    s.total++;
    if (m > 0) s.compared++;
    sourceMap.set(item.source, s);

    if (item.label === 1) labelCounts.import++;
    else if (item.label === 0) labelCounts.no_import++;
    else labelCounts.unlabelled++;
  }

  const draws = activeMatches.reduce((n, m) => n + (m.outcome === "draw" ? 1 : 0), 0);
  const arenaByDay = new Map<string, number>();
  for (const match of activeMatches) {
    const day = extractDay(match.timestamp);
    if (day && daySet.has(day)) arenaByDay.set(day, (arenaByDay.get(day) ?? 0) + 1);
  }

  // Chains / graph connectivity & cycles
  const { summary } = deps.arenaStore.chains({ sfw, limit: 1 });

  // Variants coverage
  const visibleGroups = variantGroups.groups
    .map((group) => group.members.filter((md5) => visibleMd5.has(md5)))
    .filter((members) => members.length > 0);
  const groupedMd5s = new Set(visibleGroups.flat());
  const dismissedSet = new Set(variantGroups.dismissed
    .filter(([a, b]) => visibleMd5.has(a) && visibleMd5.has(b))
    .map(([a, b]) => pairKey(a, b)));
  const pendingCandidates = buildVariantCandidateClusters(
    visibleMd5, variantPairs, VARIANT_HARD_SIMILARITY, dismissedSet, groupedMd5s,
  ).length;

  const pool = visibleItems.length;
  const springLinked = arenaStats.spring_linked_items;
  const effectiveCovered = Math.min(pool, compared + springLinked);

  const byRating = [...ratingMap.entries()]
    .sort((a, b) => {
      const ia = RATING_ORDER.indexOf(a[0]);
      const ib = RATING_ORDER.indexOf(b[0]);
      return (ia < 0 ? 99 : ia) - (ib < 0 ? 99 : ib);
    })
    .map(([rating, row]) => ({
      rating,
      total: row.total,
      compared: row.compared,
      pct: pct(row.compared, row.total),
      avg_elo: row.total > 0 ? Math.round(row.eloSum / row.total) : null,
      avg_score: row.total > 0 ? Math.round((row.scoreSum / row.total) * 100) / 100 : null,
    }));

  const bySource = [...sourceMap.entries()]
    .sort((a, b) => {
      const ia = SOURCE_ORDER.indexOf(a[0]);
      const ib = SOURCE_ORDER.indexOf(b[0]);
      return (ia < 0 ? 99 : ia) - (ib < 0 ? 99 : ib);
    })
    .map(([source, row]) => ({ source, total: row.total, compared: row.compared }));

  // 2. X/Y Annotations & rating audit calibration
  const ratingsMap = deps.ratings.read();
  const ratingsByDay = new Map<string, number>();
  let withPhash = 0;
  let sumX = 0;
  let sumY = 0;
  const quadrants = { pp: 0, pn: 0, np: 0, nn: 0 };
  for (const row of ratingsMap.values()) {
    if (row.phash) withPhash++;
    sumX += row.x;
    sumY += row.y;
    if (row.x > 0 && row.y > 0) quadrants.pp++;
    else if (row.x > 0 && row.y <= 0) quadrants.pn++;
    else if (row.x <= 0 && row.y > 0) quadrants.np++;
    else quadrants.nn++;
    const day = extractDay(row.timestamp);
    if (day && daySet.has(day)) ratingsByDay.set(day, (ratingsByDay.get(day) ?? 0) + 1);
  }
  const ratingsTotal = ratingsMap.size;

  const sourceConfig = deps.getSource();
  const auditRow = deps.reviews.ratingAuditMetrics(sourceConfig.url) as Record<string, unknown> | undefined;
  const reviewSummary = deps.reviews.dashboardSummary(sourceConfig.url, since14dIso, since24hIso);

  // 3. Models & metrics (non-blocking if cached, or quick info())
  let modelInfo: Awaited<ReturnType<Inference["info"]>> = { xy: null, import: null };
  try {
    modelInfo = await deps.worker.info();
  } catch {
    modelInfo = deps.worker.cachedInfo() ?? { xy: null, import: null };
  }
  const imp = modelInfo.import;
  const xy = activeXY(modelInfo);
  const capabilities = { has_xy: Boolean(xy), has_rank: imp?.has_rank === true };
  const impVal = rec(imp?.metrics?.validation) ?? rec(imp?.metrics?.oof);
  const impTrain = rec(imp?.metrics?.train);
  const impPairwiseRaw = impTrain?.pairwise_accuracy;
  const impPairwise = num(rec(impPairwiseRaw)?.accuracy) ?? num(impPairwiseRaw);
  const impP50 = num(rec(impVal?.precision_at_k)?.["50"]);
  const xyOofMae = rec(xy?.metrics?.oof_mae) ?? rec(xy?.metrics?.oof);
  const xyTrainMae = rec(xy?.metrics?.train_mae) ?? rec(xy?.metrics?.train);
  const importCandidateReady = exists(deps.candidates.import);
  const xyCandidateReady = exists(deps.candidates.xy);

  // 4. Live Monbooru gallery totals (bounded by 1.5s timeout so dashboard stays instant)
  const monbooruConfigured = Boolean(sourceConfig.token);
  let monbooruReachable = false;
  const galleryStats: Array<{ name: string; total: number | null }> = [];
  if (monbooruConfigured) {
    const client = deps.getMonbooru();
    const timeout = AbortSignal.timeout(1500);
    const mergedSignal = signal ? AbortSignal.any([signal, timeout]) : timeout;
    const results = await Promise.allSettled(
      deps.galleries.map(async (name) => {
        const res = await client.search(name, "", { limit: 1 }, true, mergedSignal);
        return { name, total: typeof res.total === "number" ? res.total : null };
      }),
    );
    for (let i = 0; i < deps.galleries.length; i++) {
      const r = results[i];
      if (r.status === "fulfilled") {
        monbooruReachable = true;
        galleryStats.push(r.value);
      } else {
        galleryStats.push({ name: deps.galleries[i], total: null });
      }
    }
  }

  // 5. 14-day combined daily activity
  const activity14d = days.map((date) => ({
    date,
    arena_matches: arenaByDay.get(date) ?? 0,
    ratings: ratingsByDay.get(date) ?? 0,
    review_decisions: reviewSummary.daily_decisions[date] ?? 0,
  }));

  // 6. Actionable alerts (high-signal only, zero noise)
  const alerts: DashboardAlert[] = [];
  if (reviewSummary.failed_ops > 0) {
    alerts.push({
      level: "warning",
      title: `Ошибки в очереди импорта (${reviewSummary.failed_ops})`,
      detail: "Есть неподтверждённые операции переноса/разметки из Ленты рекомендаций.",
      action_label: "Открыть Ленту",
      action_href: "/import-review",
      action_section: "import-review",
    });
  }
  if (importCandidateReady || xyCandidateReady) {
    const names = [importCandidateReady ? "регрессор импорта" : null, xyCandidateReady ? "голова X/Y" : null]
      .filter(Boolean).join(" и ");
    alerts.push({
      level: "info",
      title: `Готов кандидат модели: ${names}`,
      detail: "Новый чекпойнт в .trained/ ждёт сравнения или активации.",
      action_label: "Открыть Модели",
      action_href: "/training",
      action_section: "training",
    });
  }
  if ((arenaStats.pending_bt_matches ?? 0) >= 20) {
    alerts.push({
      level: "info",
      title: `Накопилось ${arenaStats.pending_bt_matches} боёв без пересчёта BT`,
      detail: "Пересчёт Bradley–Terry уточнит рейтинги по всему графу сравнений.",
      action_label: "В Арену",
      action_href: "/arena",
      action_section: "arena",
    });
  }
  if (pendingCandidates >= 10) {
    alerts.push({
      level: "info",
      title: `Неразобранные варианты: ${pendingCandidates}`,
      detail: "Подтверждение групп вариантов свяжет их пружинами и уменьшит разброс Elo.",
      action_label: "Разобрать варианты",
      action_href: "/arena#variants",
      action_section: "arena-variants",
    });
  }
  const {
    total_chains: totalChains,
    total_nodes: totalChainNodes,
    largest_size: largestChainSize,
    isolated_pairs: isolatedPairs,
    cycles,
    chains_with_cycles: chainsWithCycles,
  } = summary;
  if (totalChains > 1 && totalChainNodes > 0) {
    const giantPct = pct(largestChainSize, totalChainNodes);
    if (giantPct < 90 || isolatedPairs >= 5) {
      alerts.push({
        level: "info",
        title: `В графе Арены ${totalChains} компонент (гигантская ${giantPct}%)`,
        detail: `Изолированных пар: ${isolatedPairs}. Режим «Связать цепи» объединит компоненты.`,
        action_label: "Открыть Цепи",
        action_href: "/arena#chains",
        action_section: "arena-chains",
      });
    }
  }
  if (monbooruConfigured && !monbooruReachable) {
    alerts.push({
      level: "warning",
      title: "Monbooru не отвечает",
      detail: `Не удалось получить ответ от ${sourceConfig.url} за 1,5 с.`,
      action_label: "Настройки",
      action_href: "/",
      action_section: "annotation",
    });
  }
  const auditSampled = Number(auditRow?.sampled ?? 0);
  const auditReviewed = Number(auditRow?.reviewed ?? 0);
  if (auditSampled > 0 && auditReviewed < auditSampled) {
    alerts.push({
      level: "info",
      title: `Контрольный аудит X/Y: ${auditReviewed} из ${auditSampled}`,
      detail: "Завершение повторной разметки уточнит дрейф ваших оценок.",
      action_label: "В Разметку",
      action_href: "/",
      action_section: "annotation",
    });
  }
  if (alerts.length === 0) {
    alerts.push({
      level: "ok",
      title: "Система в порядке",
      detail: "Очередь операций чистая, граф Арены и модели синхронизированы.",
    });
  }

  const workerMetrics = deps.worker.metrics();
  const embed = deps.monembeddb();
  const embedMode: "url" | "ssh" | "off" = embed.url ? "url" : embed.ssh ? "ssh" : "off";

  return {
    generated_at: now.toISOString(),
    ...capabilities,
    sfw,
    axes: xy?.axes ?? sourceConfig.axes ?? { x: "X", y: "Y" },
    alerts,
    arena: {
      pool,
      compared,
      compared_pct: pct(compared, pool),
      spring_linked: springLinked,
      effective_covered: effectiveCovered,
      effective_pct: pct(effectiveCovered, pool),
      unplayed: Math.max(0, pool - compared),
      active_matches: activeMatches.length,
      draws,
      today_matches: arenaStats.today_matches,
      daily_goal: arenaStats.daily_goal,
      rating_mode: arenaStats.rating_mode,
      pending_bt_matches: arenaStats.pending_bt_matches ?? 0,
      elo_median: arenaStats.elo_stats?.median ?? null,
      elo_std: arenaStats.elo_stats?.std ?? null,
      elo_max: maxElo !== null ? Math.round(maxElo) : null,
      match_depth: depthBuckets,
      graph: {
        components: totalChains,
        giant_size: largestChainSize,
        giant_pct: pct(largestChainSize, totalChainNodes),
        isolated_pairs: isolatedPairs,
        cycles,
        chains_with_cycles: chainsWithCycles,
      },
      variants: {
        confirmed_groups: visibleGroups.length,
        grouped_items: groupedMd5s.size,
        pending_candidates: pendingCandidates,
        dismissed: dismissedSet.size,
      },
      by_rating: byRating,
      by_source: bySource,
      by_label: labelCounts,
    },
    annotations: {
      total: ratingsTotal,
      with_phash: withPhash,
      phash_pct: pct(withPhash, ratingsTotal),
      mean_x: ratingsTotal > 0 ? Math.round((sumX / ratingsTotal) * 100) / 100 : null,
      mean_y: ratingsTotal > 0 ? Math.round((sumY / ratingsTotal) * 100) / 100 : null,
      quadrants,
      audit: {
        sampled: auditSampled,
        reviewed: auditReviewed,
        mae_x: num(auditRow?.mae_x),
        mae_y: num(auditRow?.mae_y),
        drift_x: num(auditRow?.drift_x),
        drift_y: num(auditRow?.drift_y),
      },
    },
    review: {
      pending_ops: reviewSummary.pending_ops,
      failed_ops: reviewSummary.failed_ops,
      saved_total: reviewSummary.saved_total,
      saved_24h: reviewSummary.saved_24h,
      accepted_total: reviewSummary.accepted_total,
      rejected_total: reviewSummary.rejected_total,
    },
    models: {
      ...capabilities,
      import_model: {
        ...capabilities,
        loaded: Boolean(imp),
        mode: imp?.import_mode ?? null,
        architecture: imp?.import_architecture ?? null,
        revision: imp?.revision ?? null,
        trained_at: imp?.trained_at ?? null,
        activated_at: imp?.activated_at ?? null,
        threshold: imp?.threshold ?? null,
        uncertainty: imp?.uncertainty ?? null,
        candidate_ready: importCandidateReady,
        validation_auc: num(impVal?.roc_auc),
        validation_bal_acc: num(impVal?.balanced_accuracy),
        validation_spearman: num(impVal?.spearman),
        validation_mae: num(impVal?.mae),
        validation_auto_prec: num(impVal?.auto_precision),
        validation_p50: impP50,
        train_pairwise_acc: impPairwise,
        train_spearman: num(impTrain?.spearman),
        train_auc: num(impTrain?.roc_auc),
      },
      xy_model: {
        loaded: Boolean(xy),
        encoder_name: xy?.encoder_name ?? null,
        image_size: xy?.image_size ?? null,
        revision: xy?.revision ?? null,
        trained_at: xy?.trained_at ?? null,
        activated_at: xy?.activated_at ?? null,
        candidate_ready: xyCandidateReady,
        oof_mae_x: num(xyOofMae?.x) ?? num(xyOofMae?.mae_x),
        oof_mae_y: num(xyOofMae?.y) ?? num(xyOofMae?.mae_y),
        train_mae_x: num(xyTrainMae?.x) ?? num(xyTrainMae?.mae_x),
        train_mae_y: num(xyTrainMae?.y) ?? num(xyTrainMae?.mae_y),
      },
    },
    activity_14d: activity14d,
    services: {
      monbooru: {
        configured: monbooruConfigured,
        reachable: monbooruReachable,
        url: sourceConfig.url,
        galleries: galleryStats,
      },
      worker: {
        interactive_queued: workerMetrics.queued.interactive,
        background_queued: workerMetrics.queued.background,
        device: deps.device,
      },
      scorer: { configured: deps.scorerConfigured },
      monembeddb: { mode: embedMode, target: embed.url ?? embed.ssh ?? null },
    },
  };
}

export function registerDashboard(router: Router, deps: DashboardDeps) {
  router.get("/api/dashboard", async ({ request }) => {
    return json(await buildDashboard(deps, request.signal));
  });
}
