import { HttpError, json, request } from "./api.js";
import type { ChallengerSummary, ImageKey } from "./contracts.js";
import { errorMessage, get } from "./dom.js";
import { isSfw, onSfwChange, setActionLabel } from "./ui.js";

type Side = "left" | "right";
type Outcome = Side | "draw";
type RatingMode = "bt-map" | "elo-replay";

interface Item extends ImageKey {
  gallery: "default" | "streaming";
  rating: string;
  source: "import_dataset" | "inbox" | "manual";
  label: 0 | 1 | null;
  preview_url: string;
  original_url: string;
  page: string;
  init_elo: number;
  elo: number;
  score: number;
  model_score?: number | null;
  matches: number;
  wins: number;
  losses: number;
  draws: number;
}

interface Pair {
  pair_id: string;
  mode: "mixed" | "balanced" | "random" | "explore" | "inbox" | "smart" | "bridge" | "top" | "variants" | "challenger"
    | "placement" | "gauntlet" | "cold_spots" | "disputes" | "redemption" | "same_artist";
  focus_md5?: string | null;
  reason?: string | null;
  artist?: string | null;
  cold_similarity?: number | null;
  similarity?: number | null;
  phash_bits?: number | null;
  left: Item;
  right: Item;
}
interface PreparedImage {
  item: Item;
  thumb: HTMLImageElement;
  original: HTMLImageElement;
  originalStarted: boolean;
  originalLoading: boolean;
  originalReady: boolean;
  originalFailed: boolean;
  thumbFailed: boolean;
  onUpdate?: () => void;
}
interface Prepared extends Pair {
  images: Record<Side, PreparedImage>;
}
interface PendingVote {
  match_id: string; left_md5: string; right_md5: string; outcome: Outcome;
  mode: Pair["mode"]; rating_mode: RatingMode;
}
interface Job {
  status: "idle" | "running" | "failed" | "succeeded";
  message: string;
  log: string[];
}
interface Stats {
  items_count: number;
  active_matches: number;
  compared_items: number;
  spring_linked_items?: number;
  rating_mode: RatingMode;
  can_undo: boolean;
  last_match: { match_id: string } | null;
  today_matches: number;
  daily_goal: number;
}
interface ArenaState extends Stats {
  sfw: boolean;
  bootstrap_job: Job;
}
interface Change {
  md5: string;
  elo_after: number;
  score_after: number;
  delta_elo: number;
  delta_score: number;
}
interface VoteResult {
  sfw?: boolean;
  match?: { match_id: string; outcome: Outcome; undone: boolean };
  left: Change;
  right: Change;
  state: Stats & { sfw: boolean };
  pool_added?: number;
  train_import_tagged?: string[];
  train_import_warning?: string;
}
type RankedItem = Item & { rank: number; variant_count?: number; variant_group_id?: string | null };
interface Leaderboard {
  items: RankedItem[];
  total: number;
}
interface VariantMetrics {
  members: Item[];
  min_elo: number;
  max_elo: number;
  span_elo: number;
  total_matches: number;
}
interface CandidateCluster extends VariantMetrics {
  suggested_primary_md5: string;
  min_sim: number;
  avg_sim: number;
  max_sim: number;
}
interface ConfirmedGroup extends VariantMetrics {
  id: string;
  primary_md5: string | null;
  updated_at: string;
}
type VariantsResponse = {
  total: number;
  summary: { groups_count: number; grouped_items: number; candidate_clusters: number; dismissed_pairs: number };
} & ({ view: "candidates"; candidates: CandidateCluster[] } | { view: "groups"; groups: ConfirmedGroup[] });
interface ChainsSummary {
  total_chains: number;
  total_nodes: number;
  total_matches: number;
  largest_size: number;
  isolated_pairs: number;
  chains_ge_3: number;
}
interface ChainPreview {
  id: string;
  rank: number;
  size: number;
  matches_count: number;
  cycles: number;
  min_elo: number;
  max_elo: number;
  span_elo: number;
  last_match_at: string;
  preview_items: Item[];
  has_more_items: boolean;
  matched_md5s: string[];
}
interface ChainsResponse {
  summary: ChainsSummary;
  total: number;
  limit: number;
  offset: number;
  chains: ChainPreview[];
}
type ChainNode = Item & { degree: number; rank: number };
interface ChainEdge {
  match_id: string;
  left_md5: string;
  right_md5: string;
  outcome: Outcome;
  left_elo_before?: number;
  right_elo_before?: number;
  timestamp: string;
  mode: Pair["mode"];
}
interface ChainDetail {
  id: string;
  size: number;
  matches_count: number;
  cycles: number;
  min_elo: number;
  max_elo: number;
  span_elo: number;
  last_match_at: string;
  nodes: ChainNode[];
  edges: ChainEdge[];
}

const endpoint = "/api/arena";
const sides = ["left", "right"] as const;
const outcomes = [...sides, "draw"] as const;
const root = document.querySelector<HTMLElement>(".arena-shell")!;
const find = <T extends HTMLElement = HTMLElement>(selector: string, parent: ParentNode = root) =>
  parent.querySelector<T>(selector)!;
const button = (name: string) => find<HTMLButtonElement>(`[data-${name}]`);
const select = (name: string) => find<HTMLSelectElement>(`[data-${name}]`);
const stage = get("arena-stage");
const board = get("arena-leaderboard");
const chainsSection = get("arena-chains");
const variantsSection = get("arena-variants");
const status = find("[data-arena-status]");
const reload = button("reload-state");
const filters = {
  source: select("filter-source"), gallery: select("filter-gallery"),
  rating: select("filter-rating"), label: select("filter-label"),
};
const filterQuery = get("arena-monbooru-query", "input");
const ingestDefault = find<HTMLInputElement>("[data-ingest-default]");
const queryOneSide = find<HTMLInputElement>("[data-query-one-side]");
const matchMode = select("match-mode");
const ratingMode = select("rating-mode");
const showScores = find<HTMLInputElement>("[data-show-scores]");
const scoreOption = find("[data-score-option]");
const challenger = find("[data-challenger-banner]");
const modeContext = find("[data-mode-context]");
const challengerStatus = find("[data-challenger-status]");
const challengerTally = find("[data-challenger-tally]");
const challengerRate = find("[data-challenger-rate]");
const challengerMode = () => matchMode.value === "challenger";
const scoresVisible = () => !challengerMode() && showScores.checked;
const offline = root.querySelector<HTMLInputElement>("[data-bootstrap-offline]");
const bootstrap = root.querySelector<HTMLButtonElement>("[data-bootstrap]");
const ingest = button("ingest-inbox");
const recompute = button("recompute");
const skip = button("skip");
const loupe = button("loupe");
const retryVote = button("retry-vote");
const undo = button("undo");
const quickUndo = button("quick-undo");
const result = find("[data-last-result]");
const cards = { left: find('[data-card="left"]'), right: find('[data-card="right"]') };
const frames = sides.map(side => find<HTMLButtonElement>(".arena-frame", cards[side]));
const outcomeText = { left: "Победа A", right: "Победа B", draw: "Ничья" };
const voteButtons = Array.from(stage.querySelectorAll<HTMLButtonElement>("[data-vote]"));
const numbers = new Intl.NumberFormat("ru");
const winRate = new Intl.NumberFormat("ru", { style: "percent", maximumFractionDigits: 1 });
const nameOf = (item: Item) => `${item.gallery} #${item.image_id}`;
const sources = { import_dataset: "Датасет", inbox: "Из ленты", manual: "Вручную" };
const signed = (value: number, digits = 2) => (value > 0 ? "+" : "") + value.toFixed(digits);

let stats: Stats | undefined;
let busy = false;
let zoomed = false;
let running = false;
let current: Prepared | undefined;
// Only one vote can be unconfirmed. Its match_id survives replacement of the displayed pair.
let pendingVote: { payload: PendingVote; pair?: Prepared } | undefined;
let filterPending = false;
let savingVote: Outcome | undefined;
const MAX_UNDO_HISTORY = 5;
const undoHistory: Array<{ matchId: string; pair: Prepared }> = [];
let lastMatchId: string | undefined;
let savedRatingFilter: string | null = null;
let sfwRevision = 0;
const failedMd5s = new Set<string>();
let queue: Prepared[] = [];
let pendingPairs: AbortController | undefined;
let pendingSummary: AbortController | undefined;
let pollTimer: number | undefined;
let seriesNoteTimer: number | undefined;

function parameters(withQuery = true) {
  const params = new URLSearchParams();
  for (const [name, field] of Object.entries(filters)) params.set(name, field.value);
  const monbooruQuery = filterQuery.value.trim();
  if (withQuery && monbooruQuery) {
    params.set("monbooru_query", monbooruQuery);
    if (ingestDefault.checked) params.set("ingest_default", "1");
    if (queryOneSide.checked) params.set("query_one_side", "1");
  }
  return params;
}

function message(text: string, error = false) {
  clearTimeout(seriesNoteTimer);
  status.textContent = text;
  status.dataset.error = String(error);
}

function loaded(image: HTMLImageElement) {
  return image.complete && image.naturalWidth > 0;
}

function slotReady(slot: PreparedImage) {
  return (slot.originalReady && loaded(slot.original)) || loaded(slot.thumb);
}

function activeElement(slot: PreparedImage) {
  if (slot.originalReady && loaded(slot.original)) return slot.original;
  if (loaded(slot.thumb)) return slot.thumb;
  return slot.originalStarted && !slot.originalFailed ? slot.original : slot.thumb;
}

function canVote() {
  const pair = current;
  return !busy && !running && !!pair && sides.every(side => slotReady(pair.images[side]));
}

function setZoom(next: boolean) {
  zoomed = next;
  stage.classList.toggle("arena-zoomed", next);
  stage.style.removeProperty("--loupe-position");
  loupe.setAttribute("aria-pressed", String(next));
  loupe.classList.toggle("g-button_selected", next);
  setActionLabel(loupe, next ? "Вписать (L)" : "Лупа 100% (L)");
  frames.forEach((frame, index) => {
    const label = index ? "B" : "A";
    frame.setAttribute("aria-label", next ? `Осмотреть ${label} при 100%` : `${label} лучше`);
  });
}

function controls() {
  const pending = pendingVote?.payload;
  const locked = busy || running || !stats || !!pending;
  const disabled = !canVote() || !!pending;
  for (const vote of voteButtons) vote.disabled = disabled || zoomed;
  for (const frame of frames) frame.disabled = disabled;
  loupe.disabled = disabled;
  find("[data-pending-vote]").hidden = !savingVote && (busy || !pending);
  retryVote.hidden = !!savingVote;
  if (savingVote) find("[data-pending-text]").textContent = `Сохраняю голос «${outcomeText[savingVote]}»…`;
  else if (pending) find("[data-pending-text]").textContent = pendingVote?.pair
    ? `Нет подтверждения голоса «${outcomeText[pending.outcome]}». Повторите отправку того же голоса.`
    : `Нет подтверждения голоса «${outcomeText[pending.outcome]}» за предыдущую пару. Повторите отправку.`;
  retryVote.disabled = busy || !pending;
  skip.disabled = locked || !current;
  scoreOption.hidden = challengerMode();
  showScores.disabled = challengerMode() || busy || !!pending;
  undo.disabled = quickUndo.disabled = locked || !stats?.can_undo;
  if (bootstrap) bootstrap.disabled = locked;
  if (offline) offline.disabled = locked;
  ingest.disabled = locked;
  recompute.disabled = locked || !stats?.items_count;
  for (const field of [filters.source, filters.gallery, filters.label, filterQuery, ingestDefault, queryOneSide, matchMode, ratingMode]) {
    field.disabled = busy || !!pending;
  }
  filters.rating.disabled = busy || !!pending || isSfw() || savedRatingFilter !== null;
  for (const tab of root.querySelectorAll<HTMLButtonElement>("[data-arena-tab]")) tab.disabled = busy;
  variantsSection.inert = busy || running;
}

function syncSfwFilter(sfw: boolean) {
  variantsRequest?.abort();
  variantsList.replaceChildren();
  variantsSummary.replaceChildren();
  find("[data-variants-pagination]").hidden = true;
  variantsStatus.textContent = "";
  if (sfw) {
    savedRatingFilter ??= filters.rating.value;
    filters.rating.value = "general";
    filters.rating.disabled = true;
    filters.rating.title = "Зафиксировано глобальным режимом SFW";
    undoHistory.length = 0;
    result.hidden = true;
    for (const img of root.querySelectorAll<HTMLImageElement>("[data-pair] img")) {
      img.removeAttribute("src");
      img.hidden = true;
    }
    entries.replaceChildren();
    chainsList.replaceChildren();
    chainsSummaryEl.replaceChildren();
    variantsList.replaceChildren();
    variantsSummary.replaceChildren();
  } else {
    if (savedRatingFilter !== null) {
      filters.rating.value = savedRatingFilter;
      savedRatingFilter = null;
    }
    filters.rating.title = "";
    controls();
  }
}

function changeSfw(sfw: boolean) {
  sfwRevision++;
  syncSfwFilter(sfw);
  void refreshChallenger(true);
  failedMd5s.clear();
  resetPairs();
  if (!board.hidden) void loadBoard(0);
  if (!chainsSection.hidden) void loadChains(0);
  if (!variantsSection.hidden) void loadVariants(0);
}

function enforceArenaSfw(sfw?: boolean) {
  if (sfw && (savedRatingFilter === null || filters.rating.value !== "general")) changeSfw(true);
}

function challengerNotice(text: string) {
  challengerStatus.textContent = text;
  challengerTally.textContent = challengerRate.textContent = "";
}

async function refreshChallenger(clear = false) {
  pendingSummary?.abort();
  challenger.hidden = !challengerMode();
  if (challenger.hidden) return challengerNotice("");
  if (clear || !challengerStatus.textContent) challengerNotice("Загружаю итоги…");
  const controller = pendingSummary = new AbortController();
  try {
    const response = await request(`${endpoint}/challenger-summary`, { signal: controller.signal, cache: "no-store" });
    const data: ChallengerSummary = await response.json();
    if (controller.signal.aborted) return;
    if (!data.available) {
      const hint = "Для турнира нужен обученный рекомендатель из папки .trained/";
      challengerNotice(data.problem ? `${hint} · ${data.problem}` : hint);
      return;
    }
    challengerStatus.textContent = `Расхождений · ${numbers.format(data.reversals)} · Голосов вслепую · ${numbers.format(data.votes)}`;
    challengerTally.textContent = `Кандидат ${numbers.format(data.candidate_wins)} — ${numbers.format(data.active_wins)} Активная (ничьих ${numbers.format(data.draws)})`;
    const rate = data.candidate_win_rate == null ? "—" : winRate.format(data.candidate_win_rate);
    challengerRate.textContent = `Доля побед кандидата · ${rate}`;
  } catch (error) {
    if (!controller.signal.aborted) challengerNotice(`Не удалось загрузить итоги турнира. ${errorMessage(error)}`);
  } finally {
    if (pendingSummary === controller) pendingSummary = undefined;
  }
}

function renderStats(data: Stats) {
  stats = data;
  void refreshChallenger();
  lastMatchId = data.last_match?.match_id;
  const daily = find("[data-daily]");
  const reached = data.today_matches >= data.daily_goal;
  daily.textContent = `Сегодня: ${numbers.format(data.today_matches)} / ${numbers.format(data.daily_goal)}`;
  daily.dataset.reached = String(reached);
  daily.title = reached ? "Дневная цель достигнута — можно сделать перерыв" : "Бои за сегодня";
  daily.hidden = false;
  const { items_count, active_matches, compared_items, spring_linked_items = 0, rating_mode } = data;
  const coverage = items_count ? Math.round(100 * compared_items / items_count) : 0;
  const parts = [
    `Пул · ${numbers.format(items_count)}`,
    `Бои · ${numbers.format(active_matches)}`,
    `Сравнено · ${numbers.format(compared_items)} (${coverage}%)`,
  ];
  if (spring_linked_items > 0) {
    const totalCoverage = items_count ? Math.round(100 * (compared_items + spring_linked_items) / items_count) : 0;
    parts.push(`Пружиной · +${numbers.format(spring_linked_items)} (всего ${totalCoverage}%)`);
  }
  find("[data-counts]").textContent = parts.join(" / ");
  const badge = find("[data-mode-badge]");
  badge.textContent = rating_mode === "elo-replay" ? "Elo" : "Bradley-Terry MAP";
  badge.hidden = false;
}

function renderJob(job: Job) {
  clearTimeout(pollTimer);
  running = job.status === "running";
  const failed = job.status === "failed";
  const panel = find("[data-bootstrap-panel]");
  panel.hidden = !!stats?.items_count && !running && !failed;
  const output = find("[data-bootstrap-status]");
  output.dataset.error = String(failed);
  output.textContent = running ? job.message || "Инициализирую Tiny MLP…"
    : failed ? job.message || "Не удалось инициализировать Tiny MLP."
    : "Пул пуст. Инициализируйте Tiny MLP или подтяните изображения из ленты.";
  const log = find("[data-bootstrap-log]");
  const text = job.log.join("\n");
  log.hidden = !text;
  if (log.textContent !== text) {
    const atEnd = log.scrollHeight - log.scrollTop <= log.clientHeight + 4;
    log.textContent = text;
    if (atEnd) log.scrollTop = log.scrollHeight;
  }
  if (running) pollTimer = globalThis.setTimeout(pollJob, 1500);
  controls();
}

async function pollJob() {
  try {
    const job = await json<Job>(`${endpoint}/bootstrap`);
    if (job.status === "running") renderJob(job);
    else await refresh();
  } catch (error) {
    find("[data-bootstrap-status]").textContent = errorMessage(error);
    pollTimer = globalThis.setTimeout(pollJob, 1500);
  }
}

const MAX_QUEUE_SIZE = 6;
const PLACEMENT_STEPS = 4;
const PLACEMENT_BATCH = 7;
const GAUNTLET_MAX_STREAK = 5;
const GAUNTLET_COOLDOWN = 200;
interface PlacementState {
  focusMd5: string;
  step: number;
  targetElo: number;
  stepSize: number;
  usedOpponents: Set<string>;
}
interface GauntletState {
  championMd5: string;
  champion: PreparedImage;
  streak: number;
  side: Side;
  faced: Set<string>;
}
let placementState: PlacementState | undefined;
let gauntletState: GauntletState | undefined;
let finishedNewcomers: string[] = [];
let recentDuels: string[] = [];

function pairKey(a: string, b: string) {
  return a < b ? `${a}:${b}` : `${b}:${a}`;
}

function oneSidedGauntlet() {
  return matchMode.value === "gauntlet" && queryOneSide.checked && !!filterQuery.value.trim();
}

function startPlacement(pair: Pair): PlacementState | undefined {
  const focusMd5 = pair.focus_md5;
  const focus = sides.find(side => pair[side].md5 === focusMd5);
  if (!focusMd5 || !focus) return;
  const opponent = focus === "left" ? pair.right : pair.left;
  const targetElo = pair[focus].matches === 0 ? opponent.elo : pair[focus].elo;
  return { focusMd5, step: 1, targetElo, stepSize: 180, usedOpponents: new Set() };
}

function prioritizeAnchor({ focusMd5, targetElo, usedOpponents }: PlacementState) {
  let best = -1;
  let distance = Infinity;
  for (const [index, pair] of queue.entries()) {
    if (pair.focus_md5 !== focusMd5) continue;
    const opponent = pair.left.md5 === focusMd5 ? pair.right : pair.left;
    const delta = Math.abs(opponent.elo - targetElo);
    if (!usedOpponents.has(opponent.md5) && delta < distance) {
      best = index;
      distance = delta;
    }
  }
  if (best > 0) queue.unshift(...queue.splice(best, 1));
  return best >= 0;
}

function advancePlacement(pair: Prepared, state: PlacementState, outcome?: Outcome) {
  const { focusMd5, step, stepSize } = state;
  const opponent = pair.left.md5 === focusMd5 ? pair.right : pair.left;
  const direction = !outcome || outcome === "draw" ? 0 : pair[outcome].md5 === focusMd5 ? 1 : -1;
  // A draw keeps the target, a skip replaces only the anchor.
  placementState = {
    focusMd5, step: outcome ? step + 1 : step, targetElo: state.targetElo + direction * stepSize,
    stepSize: outcome ? stepSize / 2 : stepSize,
    usedOpponents: new Set(state.usedOpponents).add(opponent.md5),
  };
  if (placementState.step <= PLACEMENT_STEPS && prioritizeAnchor(placementState)) return;
  queue = queue.filter(candidate => candidate.focus_md5 !== focusMd5);
  finishedNewcomers = [...finishedNewcomers, focusMd5].slice(-10);
  placementState = undefined;
  if (outcome) return `Калибровка завершена · ${step}/${PLACEMENT_STEPS}`;
}

function advanceGauntlet(pair: Prepared, outcome?: Outcome) {
  if (oneSidedGauntlet()) cancelPrefetch();
  recentDuels = [...recentDuels, pair.pair_id].slice(-GAUNTLET_COOLDOWN);
  if (outcome && outcome !== "draw") {
    const championMd5 = pair[outcome].md5;
    const previous = gauntletState?.championMd5 === championMd5 ? gauntletState : undefined;
    const opponent = outcome === "left" ? pair.right : pair.left;
    gauntletState = {
      championMd5, champion: pair.images[outcome], side: outcome, streak: (previous?.streak ?? 0) + 1,
      faced: new Set(previous?.faced).add(opponent.md5),
    };
    if (gauntletState.streak < GAUNTLET_MAX_STREAK) return;
  }
  gauntletState = undefined;
  cancelPrefetch();
  queue = queue.filter(candidate => sides.every(side =>
    candidate[side].md5 !== pair.left.md5 && candidate[side].md5 !== pair.right.md5));
  if (outcome && outcome !== "draw") return "Царь горы · 5 побед подряд!";
}

function takeChallenger({ championMd5, champion, side, faced }: GauntletState): Prepared | undefined {
  // The server alone knows which items match a one-sided tag query.
  const anchored = oneSidedGauntlet();
  while (queue.length) {
    const candidate = queue.shift()!;
    if (anchored && !sides.some(key => candidate[key].md5 === championMd5)) continue;
    for (const key of sides) {
      const opponent = candidate.images[key];
      const md5 = opponent.item.md5;
      const pair_id = pairKey(championMd5, md5);
      if (md5 === championMd5 || faced.has(md5) || recentDuels.includes(pair_id)) continue;
      const images = side === "left" ? { left: champion, right: opponent } : { left: opponent, right: champion };
      return { pair_id, mode: "gauntlet", reason: "gauntlet", left: images.left.item, right: images.right.item, images };
    }
  }
}

function takeNext() {
  if (gauntletState) return takeChallenger(gauntletState);
  if (queue[0]?.mode === "placement" && !placementState) {
    placementState = startPlacement(queue[0]);
    if (placementState) prioritizeAnchor(placementState);
  }
  return queue.shift();
}

const MAX_ORIGINAL_PRELOADS = 2;
let activeOriginalPreloads = 0;

function activePairs(): Prepared[] {
  return current ? [current, ...queue] : [...queue];
}

function pumpOriginalQueue() {
  if (activeOriginalPreloads >= MAX_ORIGINAL_PRELOADS) return;
  for (const pair of activePairs()) {
    for (const side of sides) {
      if (activeOriginalPreloads >= MAX_ORIGINAL_PRELOADS) return;
      const slot = pair.images[side];
      if (slot.originalStarted || slot.originalReady || slot.originalFailed) continue;
      slot.originalStarted = true;
      slot.originalLoading = true;
      activeOriginalPreloads += 1;
      const finish = () => {
        if (!slot.originalLoading) return;
        slot.originalLoading = false;
        activeOriginalPreloads = Math.max(0, activeOriginalPreloads - 1);
        pumpOriginalQueue();
      };
      slot.original.onload = () => {
        const markReady = () => {
          slot.originalReady = loaded(slot.original);
          if (!slot.originalReady) slot.originalFailed = true;
          slot.onUpdate?.();
          finish();
        };
        if (typeof slot.original.decode === "function") {
          void slot.original.decode().then(markReady, markReady);
        } else {
          markReady();
        }
      };
      slot.original.onerror = () => {
        slot.originalFailed = true;
        if (slot.thumbFailed) failedPreview(slot.item, slot);
        slot.onUpdate?.();
        finish();
      };
      slot.original.src = slot.item.original_url || slot.item.preview_url;
    }
  }
}

function cancelPrefetch() {
  pendingPairs?.abort();
  pendingPairs = undefined;
}

function failedPreview(item: Item, slot: PreparedImage) {
  const usesSlot = (pair: Prepared) => sides.some(side => pair.images[side] === slot);
  if (!(current && usesSlot(current)) && !queue.some(usesSlot)) return;
  failedMd5s.add(item.md5);
  queue = queue.filter(pair => !sides.some(side => failedMd5s.has(pair[side].md5)));
  cancelPrefetch();
  void fillQueue();
}

function prepare(pair: Pair): Prepared {
  function prepareSlot(item: Item): PreparedImage {
    const thumb = new Image();
    thumb.alt = nameOf(item);
    thumb.decoding = "async";
    const original = new Image();
    original.alt = nameOf(item);
    original.decoding = "async";
    const slot: PreparedImage = {
      item,
      thumb,
      original,
      originalStarted: false,
      originalLoading: false,
      originalReady: false,
      originalFailed: false,
      thumbFailed: false,
    };
    thumb.onload = () => {
      slot.onUpdate?.();
    };
    thumb.onerror = () => {
      slot.thumbFailed = true;
      if (slot.originalFailed) failedPreview(item, slot);
      slot.onUpdate?.();
    };
    thumb.src = item.preview_url;
    void thumb.decode?.().catch(() => {}); // The load/error handlers also cover decode failures.
    return slot;
  }
  return { ...pair, images: { left: prepareSlot(pair.left), right: prepareSlot(pair.right) } };
}

function renderScores() {
  for (const side of sides) {
    const pill = find("[data-score-badge]", cards[side]);
    pill.hidden = !scoresVisible() || !current;
    pill.textContent = current && !pill.hidden ? `${signed(current[side].score)} · ${Math.round(current[side].elo)} Elo` : "";
  }
}

function contextForPair(pair: Pair) {
  if (pair.mode === "placement" && placementState) return `Калибровка · ${placementState.step}/${PLACEMENT_STEPS}`;
  switch (pair.reason ?? pair.mode) {
    case "placement": return "Калибровка новичка";
    case "gauntlet": return "Прокат (Царь горы)";
    case "cold_spot":
    case "cold_spots": return pair.cold_similarity == null ? "Белые пятна" : `Похожесть ${pair.cold_similarity.toFixed(2)}`;
    case "disputes": return "Спорные (Трибунал)";
    case "upset": return "Апсет";
    case "cycle": return "Цикл графа";
    case "draw": return "Ничья";
    case "model_clash": return "Арена ≠ Z";
    case "redemption": return "Реабилитация";
    case "same_artist": return pair.artist ? `🎨 ${pair.artist}` : "Внутри художника";
    default: return "";
  }
}

function renderPairBadge() {
  find("[data-smart-pair]").hidden = stage.hidden || current?.mode !== "smart";
  modeContext.textContent = gauntletState ? `Царь горы · серия ${gauntletState.streak}/${GAUNTLET_MAX_STREAK}`
    : current ? contextForPair(current) : "";
  modeContext.hidden = stage.hidden || !modeContext.textContent;
}

function display(pair?: Prepared) {
  if (zoomed) setZoom(false);
  if (current) {
    for (const side of sides) current.images[side].onUpdate = undefined;
  }
  current = pair;
  if (pair?.mode === "placement" && !placementState) placementState = startPlacement(pair);
  renderPairBadge();
  // Even with an empty buffer the winner stays mounted while a challenger loads.
  const waitingSide = !pair ? gauntletState?.side : undefined;
  for (const side of sides) cards[side].style.visibility = waitingSide && waitingSide !== side ? "hidden" : "";
  find("[data-pair]").hidden = !pair && !waitingSide;
  find("[data-pair-placeholder]").hidden = !!pair || !!waitingSide;
  find("[data-pair-status]").textContent = "Подбираю пару…";
  button("retry-pairs").hidden = true;
  if (pair) {
    for (const side of sides) {
      const card = cards[side];
      const item = pair[side];
      const link = find<HTMLAnchorElement>("[data-original]", card);
      link.href = item.page;
      link.textContent = nameOf(item);
      find("[data-image-rating]", card).textContent = item.rating;
      find("[data-source-badge]", card).textContent = sources[item.source];
      const slot = pair.images[side];
      const prompt = find("[data-preview-status]", card);
      const showImage = () => {
        if (current !== pair) return;
        const element = activeElement(slot);
        const existing = find("img", card);
        if (existing !== element) existing.replaceWith(element);
        const visible = slotReady(slot);
        const quality = find("[data-quality]", card);
        quality.hidden = !visible;
        quality.textContent = element === slot.original && item.original_url && item.original_url !== item.preview_url
          ? "оригинал" : "thumb";
        element.hidden = !visible;
        prompt.hidden = visible;
        const failed = slot.originalFailed && slot.thumbFailed;
        prompt.textContent = failed ? "Изображение недоступно. Пропустите пару." : "Загружаю изображение…";
        controls();
      };
      slot.onUpdate = showImage;
      showImage();
    }
    pumpOriginalQueue();
  }
  renderScores();
  controls();
}

async function fillQueue(restoreFocus = false) {
  if (pendingPairs || !stats || running || stage.hidden) return;
  const placement = matchMode.value === "placement";
  const branch = oneSidedGauntlet() ? current : undefined;
  // Keep the entire next batch together, even if this newcomer still has anchors.
  if (placement && queue.some(pair => pair.focus_md5 !== placementState?.focusMd5)) return;
  if (!placement && !branch && queue.length >= 4) return;
  if (stats.items_count < 2 && !(filterQuery.value.trim() && ingestDefault.checked)) {
    find("[data-pair-status]").textContent = "Для боя нужны хотя бы два изображения.";
    return;
  }
  const controller = pendingPairs = new AbortController();
  const params = parameters();
  params.set("mode", matchMode.value);
  params.set("count", String(placement ? PLACEMENT_BATCH : MAX_QUEUE_SIZE));
  const reserved = activePairs().map(pair => pair.pair_id);
  params.set("exclude", reserved.join(","));
  const excluded = new Set(failedMd5s);
  if (placement) {
    for (const md5 of finishedNewcomers) excluded.add(md5);
    if (placementState) {
      if (restoreFocus) params.set("focus_md5", placementState.focusMd5);
      else excluded.add(placementState.focusMd5);
    }
  }
  if (gauntletState && !branch) {
    params.set("champion_md5", gauntletState.championMd5);
    for (const md5 of gauntletState.faced) excluded.add(md5);
  }
  if (excluded.size) params.set("exclude_md5", [...excluded].join(","));
  let refill = false;
  try {
    const fetchPairs = async (query: URLSearchParams) => {
      const response = await request(`${endpoint}/pairs?${query}`, { signal: controller.signal });
      const { pairs }: { pairs: Pair[] } = await response.json();
      return pairs;
    };
    // With a one-sided query, prefetch a server-approved opponent for either winner.
    const pairs = branch ? (await Promise.all(sides.map(side => {
      const query = new URLSearchParams(params);
      query.set("champion_md5", branch[side].md5);
      query.set("count", "1");
      return fetchPairs(query);
    }))).flat() : await fetchPairs(params);
    if (controller.signal.aborted) return;
    for (const pair of pairs) {
      if (sides.some(side => excluded.has(pair[side].md5))) continue;
      if (filters.rating.value === "general" && sides.some(side => pair[side].rating !== "general")) continue;
      if (pair.focus_md5 && finishedNewcomers.includes(pair.focus_md5)) continue;
      if (pair.mode === "gauntlet" && recentDuels.includes(pair.pair_id)) continue;
      if (branch) {
        queue.unshift(prepare(pair));
        if (queue.length > MAX_QUEUE_SIZE) queue.pop();
      } else {
        if (queue.length >= (placement ? 2 * PLACEMENT_BATCH : MAX_QUEUE_SIZE)) break;
        queue.push(prepare(pair));
      }
    }
    if (!current) {
      const next = takeNext();
      if (next) {
        display(next);
        refill = !!placementState || oneSidedGauntlet();
      } else if (gauntletState) {
        if (params.get("champion_md5") === gauntletState.championMd5) {
          gauntletState = undefined;
          display();
        }
        refill = true;
      } else if (!reserved.length) {
        const hasQuery = !!filterQuery.value.trim();
        find("[data-pair-status]").textContent = hasQuery && !ingestDefault.checked
          ? "Нет пары по запросу в Арене. Включите «Подтягивать из default по запросу»."
          : "Нет пары для выбранных фильтров.";
        button("retry-pairs").hidden = false;
      }
    } else {
      pumpOriginalQueue();
    }
  } catch (error) {
    if (!controller.signal.aborted && !current) {
      gauntletState = undefined;
      display();
      find("[data-pair-status]").textContent = errorMessage(error);
      button("retry-pairs").hidden = false;
    }
    return;
  } finally {
    if (pendingPairs === controller) pendingPairs = undefined;
  }
  // The last queued pair may have been used while the request was in flight.
  if ((!current && reserved.length) || refill) void fillQueue();
}

function resetPairs(pair?: Prepared) {
  if (pendingVote) pendingVote.pair = undefined;
  cancelPrefetch();
  queue = [];
  placementState = gauntletState = undefined;
  finishedNewcomers = [];
  recentDuels = [];
  display(pair);
  if (running) find("[data-pair-status]").textContent = "Ожидаю завершения инициализации…";
  else void fillQueue(pair?.mode === "placement");
}

function advanceSeries(pair: Prepared, outcome?: Outcome) {
  if (pair.mode === "placement" && placementState) return advancePlacement(pair, placementState, outcome);
  if (pair.mode === "gauntlet") return advanceGauntlet(pair, outcome);
}

function advance() {
  if (current) advanceSeries(current);
  display(takeNext());
  void fillQueue();
}

async function perform(task: () => Promise<void>) {
  if (busy) return;
  busy = true;
  controls();
  message("");
  try {
    await task();
  } catch (error) {
    message(errorMessage(error), true);
  } finally {
    busy = false;
    if (filterPending && !pendingVote) applyQueryFilter();
    controls();
  }
}

async function loadState() {
  reload.hidden = true;
  const revision = sfwRevision;
  try {
    const data = await json<ArenaState>(`${endpoint}/state`);
    if (data.sfw && revision === sfwRevision) syncSfwFilter(true);
    ratingMode.value = data.rating_mode;
    undoHistory.length = 0;
    result.hidden = true;
    renderStats(data);
    renderJob(data.bootstrap_job);
    resetPairs();
    if (!board.hidden) void loadBoard();
    if (!chainsSection.hidden) void loadChains();
    if (!variantsSection.hidden) void loadVariants();
  } catch (error) {
    reload.hidden = false;
    if (!stats) find("[data-pair-status]").textContent = "Арена недоступна.";
    throw error;
  }
}

function refresh() {
  return perform(loadState);
}

document.addEventListener("visibilitychange", async () => {
  if (document.visibilityState !== "visible" || busy || !stats) return;
  const previous = stats;
  const revision = sfwRevision;
  const data = await json<ArenaState>(`${endpoint}/state`).catch(() => null);
  // A vote or another refresh may have completed while the tab was resuming.
  if (!data || busy || stats !== previous || revision !== sfwRevision) return;
  if (lastMatchId !== data.last_match?.match_id) {
    undoHistory.length = 0;
    result.hidden = true;
  }
  if (ratingMode.value === previous.rating_mode) ratingMode.value = data.rating_mode;
  renderStats(data);
  enforceArenaSfw(data.sfw);
  controls();
});

function updateRatings(pair: Pair, data: VoteResult) {
  for (const item of [pair.left, pair.right]) {
    const change = item.md5 === data.left.md5 ? data.left : item.md5 === data.right.md5 ? data.right : null;
    if (!change) continue;
    item.elo = change.elo_after;
    item.score = change.score_after;
  }
}

function vote(outcome: Outcome) {
  const pair = current;
  if (!pair || !canVote() || zoomed || pendingVote) return;
  submitVote({
    match_id: crypto.randomUUID(), left_md5: pair.left.md5, right_md5: pair.right.md5,
    outcome, mode: pair.mode, rating_mode: ratingMode.value as RatingMode,
  }, pair);
}

function submitVote(payload: PendingVote, pair?: Prepared) {
  const { outcome } = payload;
  const revision = sfwRevision;
  void perform(async () => {
    pendingVote = { payload, pair };
    savingVote = outcome;
    // Series replace queued pairs optimistically. Keep the original batch for a retry.
    const series = pair?.mode === "placement" || pair?.mode === "gauntlet";
    const before = series ? { queue: [...queue], placementState, gauntletState, finishedNewcomers, recentDuels } : undefined;
    if (scoresVisible() && !series) cancelPrefetch();
    const note = series ? advanceSeries(pair, outcome) : undefined;
    const next = pair && (series || !scoresVisible()) ? takeNext() : undefined;
    if (next || series) {
      display(next);
      if (series) void fillQueue();
    } else {
      controls();
      if (pair) for (const side of sides) {
        if (outcome === side || outcome === "draw") cards[side].classList.add("arena-voted");
      }
    }
    let data: VoteResult;
    try {
      data = await json<VoteResult>(`${endpoint}/vote`, payload);
      if (!data?.state || !data.left || !data.right || (data.match && data.match.match_id !== payload.match_id)) {
        throw new Error("Сервер не подтвердил запись боя.");
      }
    } catch (error) {
      if (error instanceof HttpError && [400, 403, 404, 409, 422].includes(error.status)) {
        pendingVote = undefined;
        await loadState();
      } else if (pair && before && revision === sfwRevision) {
        cancelPrefetch();
        ({ placementState, gauntletState, finishedNewcomers, recentDuels } = before);
        queue = before.queue.filter(candidate => !sides.some(side => failedMd5s.has(candidate[side].md5)));
        display(pair);
      } else if (pair && next && revision === sfwRevision) {
        if (!sides.some(side => failedMd5s.has(next[side].md5))) {
          queue.unshift(next);
          if (queue.length > MAX_QUEUE_SIZE) queue.pop();
        }
        display(pair);
      }
      throw error;
    } finally {
      savingVote = undefined;
      for (const side of sides) cards[side].classList.remove("arena-voted");
    }
    pendingVote = undefined;
    if (revision !== sfwRevision) return;
    if (!pair) return await loadState();
    renderStats(data.state);
    enforceArenaSfw(data.sfw || data.state.sfw);
    if (revision !== sfwRevision) return;
    if (data.match?.undone) {
      await loadState();
      message("Этот бой уже отменён.", true);
      return;
    }
    if (data.train_import_warning) {
      message(data.train_import_warning, true);
    } else if (note || data.pool_added || data.train_import_tagged?.length) {
      const notes: string[] = [];
      if (data.pool_added) notes.push(`в пул Арены +${numbers.format(data.pool_added)}`);
      if (data.train_import_tagged?.length) notes.push(`meta:train_import · +${numbers.format(data.train_import_tagged.length)}`);
      const details = notes.join(" · ");
      message(note ? [note, ...notes].join(" · ") : details);
      if (note) seriesNoteTimer = globalThis.setTimeout(() => message(details), 2500);
    }
    const confirmedMatchId = data.match?.match_id ?? payload.match_id;
    lastMatchId = confirmedMatchId;
    undoHistory.push({ matchId: confirmedMatchId, pair });
    if (undoHistory.length > MAX_UNDO_HISTORY) undoHistory.shift();
    const deltas = (key: "delta_elo" | "delta_score", digits: number) =>
      sides.map(side => signed(data[side][key], digits).replace("-", "−")).join(" / ");
    find("[data-result-text]").textContent = outcomeText[data.match?.outcome ?? outcome];
    find("[data-result-elo]").textContent = `${deltas("delta_elo", 0)} Elo`;
    const scores = find("[data-result-score]");
    scores.textContent = `Δ оценки · ${deltas("delta_score", 2)}`;
    scores.title = `Оценки после боя [−10, +10] · ${signed(data.left.score_after)} / ${signed(data.right.score_after)}`;
    result.hidden = false;
    if (filterPending) return;
    if (series) {
      if (!current && gauntletState) updateRatings(pair, data);
      for (const active of activePairs()) updateRatings(active, data);
      renderScores();
    } else if (scoresVisible()) resetPairs();
    else if (next) void fillQueue();
    else advance();
  });
}

function undoVote() {
  if (undo.disabled || !lastMatchId) return;
  const targetMatchId = lastMatchId;
  const revision = sfwRevision;
  void perform(async () => {
    let data: VoteResult;
    try {
      data = await json<VoteResult>(`${endpoint}/undo`, {
        rating_mode: ratingMode.value, expected_match_id: targetMatchId,
      });
    } catch (error) {
      if (error instanceof HttpError && error.status === 409) await loadState();
      throw error;
    }
    if (revision !== sfwRevision) return;
    renderStats(data.state);
    enforceArenaSfw(data.sfw || data.state.sfw);
    let historyIndex = -1;
    for (let i = undoHistory.length - 1; i >= 0; i--) {
      if (undoHistory[i].matchId === targetMatchId) {
        historyIndex = i;
        break;
      }
    }
    const pair = historyIndex >= 0 ? undoHistory.splice(historyIndex, 1)[0].pair : undefined;
    result.hidden = true;
    const sfwAllowed = !isSfw() || (!!pair && pair.left.rating === "general" && pair.right.rating === "general");
    const samePair = !!pair && (
      (pair.left.md5 === data.left.md5 && pair.right.md5 === data.right.md5) ||
      (pair.left.md5 === data.right.md5 && pair.right.md5 === data.left.md5)
    );
    if (revision === sfwRevision && pair && sfwAllowed && samePair) {
      updateRatings(pair, data);
      resetPairs(pair);
    } else {
      resetPairs();
    }
    message("Последний бой отменён.");
  });
}

if (bootstrap) bootstrap.addEventListener("click", () => perform(async () => {
  let job: Job;
  try {
    job = await json<Job>(`${endpoint}/bootstrap`, { offline: offline?.checked ?? false, external_embeddings: true });
  } catch (error) {
    // A concurrent launch or a failed process start may have changed the job.
    const latest = await json<Job>(`${endpoint}/bootstrap`).catch(() => null);
    if (latest) renderJob(latest);
    if (running) resetPairs();
    throw error;
  }
  if (job.status === "running") {
    renderJob(job);
    resetPairs();
  } else await loadState();
}));

ingest.addEventListener("click", () => perform(async () => {
  message("Загружаю изображения из ленты…");
  const data = await json<{ added: number }>(`${endpoint}/ingest`, { from: "inbox", limit: 20, rating_mode: ratingMode.value });
  await loadState();
  message(`Добавлено изображений из ленты · ${data.added}`);
}));

recompute.addEventListener("click", () => perform(async () => {
  message("Пересчитываю рейтинг…");
  await json(`${endpoint}/recompute`, { mode: "bt-map" });
  ratingMode.value = "bt-map";
  await loadState();
  message("Рейтинг Bradley-Terry пересчитан.");
}));

const pageSize = 40;
const sort = select("sort");
const query = get("arena-query", "input");
const playedOnly = find<HTMLInputElement>("[data-played-only]");
const collapseVariants = find<HTMLInputElement>("[data-collapse-variants]");
const entries = find("[data-board-items]");
const template = get("arena-entry", "template");
const previous = button("prev");
const next = button("next");
let offset = 0;
let boardRequest: AbortController | undefined;
let searchTimer: number | undefined;

function appendModelScore(parent: HTMLElement, item: Item) {
  if (item.model_score == null) return;
  const badge = document.createElement("span");
  badge.className = "arena-badge";
  badge.title = "Прогноз модели (import_score)";
  badge.textContent = `М: ${signed(item.model_score, 1)}`;
  parent.append(badge);
}

function entry(item: RankedItem) {
  const card = template.content.cloneNode(true) as DocumentFragment;
  const link = find<HTMLAnchorElement>("a", card);
  link.href = item.page;
  link.title = `Открыть в Monbooru · ${item.md5}`;
  const image = find<HTMLImageElement>("img", card);
  image.src = item.preview_url;
  image.onerror = () => { image.alt = "Миниатюра недоступна"; };
  find("[data-name]", card).textContent = nameOf(item);
  find("[data-rank]", card).textContent = `№ ${item.rank}`;
  find("[data-score]", card).textContent = signed(item.score);
  find("[data-elo]", card).textContent = `${Math.round(item.init_elo)} → ${Math.round(item.elo)} Elo`;
  appendModelScore(find(".arena-metrics", card), item);
  if (item.variant_count && item.variant_count > 1) {
    const pill = find<HTMLButtonElement>("[data-variant-count]", card);
    pill.hidden = false;
    pill.textContent = `×${item.variant_count}`;
    pill.title = "Открыть группу вариантов";
    pill.addEventListener("click", () => {
      variantsQuery.value = item.md5;
      setVariantsView("groups");
      find<HTMLButtonElement>('[data-arena-tab="variants"]').click();
    });
  }
  find("[data-matches]", card).textContent = `Боёв · ${item.matches} (В ${item.wins} / П ${item.losses} / Н ${item.draws})`;
  const label = item.label === 1 ? "meta:import" : item.label === 0 ? "meta:no_import" : "Без метки";
  find("[data-origin]", card).textContent = `${label} · ${sources[item.source]}`;
  return card;
}

async function loadBoard(start = 0) {
  clearTimeout(searchTimer);
  boardRequest?.abort();
  if (board.hidden) return;
  const controller = boardRequest = new AbortController();
  offset = start;
  const params = parameters();
  params.set("sort", sort.value);
  params.set("q", query.value.trim());
  if (playedOnly.checked) params.set("played_only", "1");
  if (collapseVariants.checked) params.set("collapse_variants", "1");
  params.set("limit", String(pageSize));
  params.set("offset", String(start));
  const output = find("[data-board-status]");
  output.textContent = "Загружаю рейтинг…";
  output.dataset.error = "false";
  entries.setAttribute("aria-busy", "true");
  previous.disabled = next.disabled = true;
  button("retry-board").hidden = true;
  try {
    const response = await request(`${endpoint}/leaderboard?${params}`, { signal: controller.signal });
    const { items, total }: Leaderboard = await response.json();
    if (controller.signal.aborted) return;
    entries.replaceChildren(...items.map(entry));
    output.textContent = total ? `Изображений · ${numbers.format(total)}` : "Ничего не найдено.";
    find("[data-pagination]").hidden = total <= pageSize;
    find("[data-page]").textContent = `${start + 1}–${start + items.length} из ${numbers.format(total)}`;
    previous.disabled = !start;
    next.disabled = start + items.length >= total;
  } catch (error) {
    if (controller.signal.aborted) return;
    entries.replaceChildren();
    find("[data-pagination]").hidden = true;
    output.textContent = errorMessage(error);
    output.dataset.error = "true";
    button("retry-board").hidden = false;
  } finally {
    if (boardRequest === controller) entries.setAttribute("aria-busy", "false");
  }
}

const chainsPageSize = 20;
const chainsSummaryEl = find("[data-chains-summary]");
const chainsSort = select("chains-sort");
const chainsMinSize = select("chains-min-size");
const chainsQuery = get("arena-chains-query", "input");
const chainsList = find("[data-chains-list]");
const chainsPrev = button("chains-prev");
const chainsNext = button("chains-next");
let chainsOffset = 0;
let chainsRequest: AbortController | undefined;
let chainsSearchTimer: number | undefined;

function renderChainSvg(
  detail: ChainDetail,
  selectedMd5: string | null,
  onSelect: (md5: string | null) => void,
) {
  const ns = "http://www.w3.org/2000/svg";
  const el = <K extends keyof SVGElementTagNameMap>(tag: K, attrs: Record<string, string | number> = {}) => {
    const node = document.createElementNS(ns, tag);
    for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, String(v));
    return node;
  };
  const n = detail.nodes.length;
  const cols = Math.min(8, Math.max(2, Math.ceil(Math.sqrt(n * 1.6))));
  const rowsPerCol = Math.ceil(n / cols);
  const nodeW = 92, nodeH = 34, gapX = 44, gapY = 16, pad = 20;
  const width = pad * 2 + cols * nodeW + (cols - 1) * gapX;
  const height = pad * 2 + rowsPerCol * nodeH + Math.max(0, rowsPerCol - 1) * gapY;

  const svg = el("svg", {
    class: "arena-chain-graph",
    viewBox: `0 0 ${width} ${height}`,
    width,
    height,
    role: "img",
    "aria-label": `Граф цепи из ${n} картинок`,
  });

  const defs = el("defs");
  for (const [id, color] of [
    ["chain-arrow", "var(--model)"],
    ["chain-arrow-upset", "#f59e0b"],
    ["chain-arrow-active", "var(--accent)"],
  ]) {
    const marker = el("marker", {
      id: `${id}-${detail.id}`,
      viewBox: "0 0 10 10",
      refX: 8,
      refY: 5,
      markerWidth: 6,
      markerHeight: 6,
      orient: "auto-start-reverse",
    });
    marker.append(el("path", { d: "M 0 1.5 L 8.5 5 L 0 8.5 z", fill: color }));
    defs.append(marker);
  }
  svg.append(defs);

  const pos = new Map<string, { x: number; y: number; cx: number; cy: number; node: ChainNode }>();
  detail.nodes.forEach((node, index) => {
    const col = Math.min(cols - 1, Math.floor((index * cols) / n));
    const colStart = Math.ceil((col * n) / cols);
    const colEnd = Math.ceil(((col + 1) * n) / cols);
    const countInCol = Math.max(1, colEnd - colStart);
    const rowInCol = index - colStart;
    const x = pad + col * (nodeW + gapX);
    const totalColH = countInCol * nodeH + (countInCol - 1) * gapY;
    const startY = (height - totalColH) / 2;
    const y = startY + rowInCol * (nodeH + gapY);
    pos.set(node.md5, { x, y, cx: x + nodeW / 2, cy: y + nodeH / 2, node });
  });

  const neighbors = new Set<string>();
  if (selectedMd5) {
    neighbors.add(selectedMd5);
    for (const edge of detail.edges) {
      if (edge.left_md5 === selectedMd5) neighbors.add(edge.right_md5);
      else if (edge.right_md5 === selectedMd5) neighbors.add(edge.left_md5);
    }
  }

  const edgeLayer = el("g");
  for (const edge of detail.edges) {
    const a = pos.get(edge.left_md5), b = pos.get(edge.right_md5);
    if (!a || !b) continue;
    const isDraw = edge.outcome === "draw";
    const from = edge.outcome === "right" ? b : a;
    const to = edge.outcome === "right" ? a : b;
    const fromElo = edge.outcome === "right"
      ? (edge.right_elo_before ?? from.node.elo)
      : (edge.left_elo_before ?? from.node.elo);
    const toElo = edge.outcome === "right"
      ? (edge.left_elo_before ?? to.node.elo)
      : (edge.right_elo_before ?? to.node.elo);
    const isUpset = !isDraw && fromElo < toElo;
    const isActive = selectedMd5 !== null && (edge.left_md5 === selectedMd5 || edge.right_md5 === selectedMd5);
    const isDim = selectedMd5 !== null && !isActive;

    const dx = to.cx - from.cx, dy = to.cy - from.cy;
    const dist = Math.hypot(dx, dy) || 1;
    const x1 = from.cx + (dx / dist) * (nodeW * 0.48);
    const y1 = from.cy + (dy / dist) * (nodeH * 0.48);
    const x2 = to.cx - (dx / dist) * (nodeW * 0.52);
    const y2 = to.cy - (dy / dist) * (nodeH * 0.52);
    const bend = Math.abs(dx) < 5 ? 26 : Math.min(28, dist * 0.14) * (dy >= 0 ? 1 : -1);
    const mx = (x1 + x2) / 2 - (dy / dist) * bend;
    const my = (y1 + y2) / 2 + (dx / dist) * bend;

    const classes = ["arena-chain-edge"];
    if (isDraw) classes.push("is-draw");
    else if (isUpset) classes.push("is-upset");
    if (isActive) classes.push("is-active");
    if (isDim) classes.push("is-dim");

    const path = el("path", {
      d: `M ${x1.toFixed(1)} ${y1.toFixed(1)} Q ${mx.toFixed(1)} ${my.toFixed(1)} ${x2.toFixed(1)} ${y2.toFixed(1)}`,
      class: classes.join(" "),
    });
    if (!isDraw) {
      const markerId = isActive ? "chain-arrow-active" : isUpset ? "chain-arrow-upset" : "chain-arrow";
      path.setAttribute("marker-end", `url(#${markerId}-${detail.id})`);
    }
    edgeLayer.append(path);
  }
  svg.append(edgeLayer);

  const nodeLayer = el("g");
  for (const [md5, box] of pos) {
    const classes = ["arena-chain-node"];
    if (selectedMd5 === md5) classes.push("is-selected");
    else if (selectedMd5 && !neighbors.has(md5)) classes.push("is-dim");
    const g = el("g", { class: classes.join(" "), tabindex: 0 });
    g.append(el("rect", { x: box.x, y: box.y, width: nodeW, height: nodeH, rx: 6 }));
    const label = el("text", { x: box.x + 7, y: box.y + 14 });
    const rawId = box.node.image_id;
    label.textContent = rawId.length > 10 ? `#${rawId.slice(0, 9)}…` : `#${rawId}`;
    const sub = el("text", { x: box.x + 7, y: box.y + 27, class: "is-sub" });
    sub.textContent = `${Math.round(box.node.elo)} · ${signed(box.node.score, 1)}`;
    const title = el("title");
    title.textContent = `${nameOf(box.node)} · ${Math.round(box.node.elo)} Elo (${signed(box.node.score)}) · боёв ${box.node.degree}`;
    g.append(label, sub, title);
    const toggle = () => onSelect(selectedMd5 === md5 ? null : md5);
    g.addEventListener("click", toggle);
    g.addEventListener("keydown", (event) => {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        toggle();
      }
    });
    nodeLayer.append(g);
  }
  svg.append(nodeLayer);
  return svg;
}

function renderChainDetail(container: HTMLElement, detail: ChainDetail) {
  let selectedMd5: string | null = null;
  let matchLimit = 60;
  const byMd5 = new Map(detail.nodes.map((node) => [node.md5, node]));

  function draw() {
    container.replaceChildren();
    const graphWrap = document.createElement("div");
    graphWrap.className = "arena-chain-graph-wrap";
    if (detail.nodes.length <= 64) {
      graphWrap.append(renderChainSvg(detail, selectedMd5, (md5) => {
        selectedMd5 = md5;
        matchLimit = 60;
        draw();
      }));
      const legend = document.createElement("p");
      legend.className = "plot-hint";
      legend.textContent = "Стрелка ведёт от победителя к проигравшему · оранжевая — апсет (ниже Elo победил выше) · пунктир — ничья · клик по узлу фильтрует бои";
      container.append(graphWrap, legend);
    } else {
      const note = document.createElement("p");
      note.className = "status";
      note.textContent = `Большая цепь (${numbers.format(detail.size)} узлов) — кликните по картинке ниже, чтобы отфильтровать её прямые бои.`;
      container.append(note);
    }

    const bar = document.createElement("div");
    bar.className = "arena-chain-detail-bar";
    const selectedNode = selectedMd5 ? byMd5.get(selectedMd5) : undefined;
    const filteredEdges = selectedMd5
      ? detail.edges.filter((edge) => edge.left_md5 === selectedMd5 || edge.right_md5 === selectedMd5)
      : detail.edges;
    const info = document.createElement("span");
    info.textContent = selectedNode
      ? `Выбрана ${nameOf(selectedNode)} (${Math.round(selectedNode.elo)} Elo) · боёв в цепи: ${numbers.format(filteredEdges.length)}`
      : `Участники по убыванию Elo (${numbers.format(detail.nodes.length)}) · всего боёв: ${numbers.format(detail.edges.length)}`;
    bar.append(info);
    if (selectedNode) {
      const resetBtn = document.createElement("button");
      resetBtn.type = "button";
      resetBtn.className = "g-button g-button_view_flat-secondary g-button_size_s";
      resetBtn.textContent = "Показать все бои цепи";
      resetBtn.addEventListener("click", () => {
        selectedMd5 = null;
        matchLimit = 60;
        draw();
      });
      bar.append(resetBtn);
    }
    container.append(bar);

    const grid = document.createElement("div");
    grid.className = "arena-chain-nodes-grid";
    for (const node of detail.nodes) {
      const chip = document.createElement("button");
      chip.type = "button";
      chip.className = "arena-chain-chip";
      chip.setAttribute("aria-pressed", String(selectedMd5 === node.md5));
      const img = document.createElement("img");
      img.loading = "lazy";
      img.alt = "";
      img.src = node.preview_url;
      const text = document.createElement("span");
      text.textContent = `#${node.image_id} · ${Math.round(node.elo)} (${node.degree})`;
      chip.append(img, text);
      appendModelScore(chip, node);
      chip.addEventListener("click", () => {
        selectedMd5 = selectedMd5 === node.md5 ? null : node.md5;
        matchLimit = 60;
        draw();
      });
      grid.append(chip);
    }
    container.append(grid);

    const matchesEl = document.createElement("div");
    matchesEl.className = "arena-chain-matches";
    for (const edge of filteredEdges.slice(0, matchLimit)) {
      const left = byMd5.get(edge.left_md5), right = byMd5.get(edge.right_md5);
      if (!left || !right) continue;
      const row = document.createElement("div");
      row.className = "arena-chain-match";
      const makeSide = (item: ChainNode, winner: boolean, rightSide: boolean) => {
        const link = document.createElement("a");
        link.className = `arena-chain-match-side${winner ? " is-winner" : ""}${rightSide ? " is-right" : ""}`;
        link.href = item.page;
        link.target = "_blank";
        link.rel = "noopener noreferrer";
        const img = document.createElement("img");
        img.loading = "lazy";
        img.alt = "";
        img.src = item.preview_url;
        const label = document.createElement("span");
        label.textContent = `${nameOf(item)} · ${Math.round(item.elo)} Elo`;
        link.append(rightSide ? label : img);
        appendModelScore(link, item);
        link.append(rightSide ? img : label);
        return link;
      };
      const outcomeBadge = document.createElement("span");
      outcomeBadge.className = "arena-chain-outcome";
      outcomeBadge.textContent = edge.outcome === "left" ? ">" : edge.outcome === "right" ? "<" : "=";
      outcomeBadge.title = edge.outcome === "left" ? "Победа левой" : edge.outcome === "right" ? "Победа правой" : "Ничья";
      row.append(
        makeSide(left, edge.outcome === "left", false),
        outcomeBadge,
        makeSide(right, edge.outcome === "right", true),
      );
      matchesEl.append(row);
    }
    container.append(matchesEl);

    if (filteredEdges.length > matchLimit) {
      const moreBtn = document.createElement("button");
      moreBtn.type = "button";
      moreBtn.className = "g-button g-button_view_outlined g-button_size_s";
      moreBtn.textContent = `Показать ещё бои (${numbers.format(filteredEdges.length - matchLimit)})`;
      moreBtn.addEventListener("click", () => {
        matchLimit += 100;
        draw();
      });
      container.append(moreBtn);
    }
  }

  draw();
}

function chainCard(chain: ChainPreview, listSignal: AbortSignal, ratingFilter: string) {
  const card = document.createElement("article");
  card.className = "arena-chain-card";

  const head = document.createElement("div");
  head.className = "arena-chain-head";
  const rankBadge = document.createElement("strong");
  rankBadge.className = "arena-badge";
  rankBadge.textContent = `Цепь № ${chain.rank}`;
  const sizeBadge = document.createElement("span");
  sizeBadge.className = "arena-badge arena-score";
  sizeBadge.textContent = `${numbers.format(chain.size)} картинок`;
  const matchesBadge = document.createElement("span");
  matchesBadge.className = "arena-badge";
  matchesBadge.textContent = `${numbers.format(chain.matches_count)} боёв`;
  const topoBadge = document.createElement("span");
  topoBadge.className = "arena-badge";
  topoBadge.textContent = chain.cycles > 0 ? `перекрёстных · ${numbers.format(chain.cycles)}` : "дерево";
  const eloSpan = document.createElement("span");
  eloSpan.textContent = `${Math.round(chain.min_elo)}–${Math.round(chain.max_elo)} Elo (Δ ${Math.round(chain.span_elo)})`;

  const toggleBtn = document.createElement("button");
  toggleBtn.type = "button";
  toggleBtn.className = "g-button g-button_view_outlined g-button_size_s arena-chain-toggle";
  toggleBtn.textContent = "Граф и бои";
  head.append(rankBadge, sizeBadge, matchesBadge, topoBadge, eloSpan, toggleBtn);
  card.append(head);

  const matchedSet = new Set(chain.matched_md5s);
  const strip = document.createElement("div");
  strip.className = "arena-chain-strip";
  chain.preview_items.forEach((item, idx) => {
    if (idx > 0) {
      const arrow = document.createElement("span");
      arrow.className = "arena-chain-arrow";
      arrow.textContent = "›";
      strip.append(arrow);
    }
    const tile = document.createElement("a");
    tile.className = `arena-chain-thumb${matchedSet.has(item.md5) ? " arena-chain-hit" : ""}`;
    tile.href = item.page;
    tile.target = "_blank";
    tile.rel = "noopener noreferrer";
    tile.title = `${nameOf(item)} · ${Math.round(item.elo)} Elo · боёв ${item.matches}`;
    const img = document.createElement("img");
    img.loading = "lazy";
    img.alt = "";
    img.src = item.preview_url;
    const meta = document.createElement("div");
    meta.className = "arena-chain-thumb-meta";
    const sc = document.createElement("strong");
    sc.textContent = signed(item.score);
    const elText = document.createElement("span");
    elText.textContent = `${Math.round(item.elo)}`;
    meta.append(sc, elText);
    const idLine = document.createElement("span");
    idLine.textContent = `#${item.image_id} · ${item.wins}В/${item.losses}П`;
    tile.append(img, meta);
    appendModelScore(tile, item);
    tile.append(idLine);
    strip.append(tile);
  });
  if (chain.has_more_items) {
    const more = document.createElement("div");
    more.className = "arena-chain-more";
    more.textContent = `+${numbers.format(chain.size - chain.preview_items.length)}`;
    strip.append(more);
  }
  card.append(strip);

  const detailEl = document.createElement("div");
  detailEl.className = "arena-chain-detail";
  detailEl.hidden = true;
  card.append(detailEl);

  let loadedDetail: ChainDetail | null = null;
  let loadingDetail = false;
  toggleBtn.addEventListener("click", async () => {
    if (!detailEl.hidden) {
      detailEl.hidden = true;
      toggleBtn.textContent = "Граф и бои";
      return;
    }
    detailEl.hidden = false;
    toggleBtn.textContent = "Свернуть";
    if (loadedDetail || loadingDetail) return;
    loadingDetail = true;
    detailEl.textContent = "Загружаю граф цепи…";
    try {
      const q = new URLSearchParams({ id: chain.id });
      if (ratingFilter && ratingFilter !== "all") q.set("rating", ratingFilter);
      const response = await request(`${endpoint}/chain?${q}`, { signal: listSignal });
      const detail: ChainDetail = await response.json();
      if (listSignal.aborted) return;
      loadedDetail = detail;
      renderChainDetail(detailEl, loadedDetail);
    } catch (error) {
      if (listSignal.aborted) return;
      detailEl.textContent = errorMessage(error);
    } finally {
      loadingDetail = false;
    }
  });
  return card;
}

async function loadChains(start = 0) {
  clearTimeout(chainsSearchTimer);
  chainsRequest?.abort();
  if (chainsSection.hidden) return;
  const controller = chainsRequest = new AbortController();
  chainsOffset = start;
  const params = parameters();
  params.set("sort", chainsSort.value);
  params.set("min_size", chainsMinSize.value);
  const q = chainsQuery.value.trim();
  if (q) params.set("q", q);
  params.set("limit", String(chainsPageSize));
  params.set("offset", String(start));
  const output = find("[data-chains-status]");
  output.textContent = "Загружаю цепи…";
  output.dataset.error = "false";
  chainsList.setAttribute("aria-busy", "true");
  chainsPrev.disabled = chainsNext.disabled = true;
  button("retry-chains").hidden = true;
  try {
    const response = await request(`${endpoint}/chains?${params}`, { signal: controller.signal });
    const data: ChainsResponse = await response.json();
    if (controller.signal.aborted) return;
    const s = data.summary;
    chainsSummaryEl.replaceChildren();
    for (const [label, value] of [
      ["Цепей", numbers.format(s.total_chains)],
      ["Картинок", numbers.format(s.total_nodes)],
      ["Боёв", numbers.format(s.total_matches)],
      ["Главная цепь", numbers.format(s.largest_size)],
      ["Цепей ≥ 3", numbers.format(s.chains_ge_3)],
      ["Пар (2)", numbers.format(s.isolated_pairs)],
    ]) {
      const item = document.createElement("span");
      item.append(`${label} · `);
      const strong = document.createElement("strong");
      strong.textContent = value;
      item.append(strong);
      chainsSummaryEl.append(item);
    }
    chainsList.replaceChildren(...data.chains.map((chain) => chainCard(chain, controller.signal, filters.rating.value)));
    output.textContent = data.total ? `Показано цепей · ${numbers.format(data.total)}` : "Цепей по фильтру нет.";
    find("[data-chains-pagination]").hidden = data.total <= chainsPageSize;
    find("[data-chains-page]").textContent = `${start + 1}–${start + data.chains.length} из ${numbers.format(data.total)}`;
    chainsPrev.disabled = !start;
    chainsNext.disabled = start + data.chains.length >= data.total;
  } catch (error) {
    if (controller.signal.aborted) return;
    chainsList.replaceChildren();
    chainsSummaryEl.replaceChildren();
    find("[data-chains-pagination]").hidden = true;
    output.textContent = errorMessage(error);
    output.dataset.error = "true";
    button("retry-chains").hidden = false;
  } finally {
    if (chainsRequest === controller) chainsList.setAttribute("aria-busy", "false");
  }
}

const variantsPageSize = 12;
const variantsSummary = find("[data-variants-summary]");
const variantsList = find("[data-variants-list]");
const variantsStatus = find("[data-variants-status]");
const variantsMinSim = select("variants-min-sim");
const variantsSort = select("variants-sort");
const variantsQuery = get("arena-variants-query", "input");
const variantsPrev = button("variants-prev");
const variantsNext = button("variants-next");
const variantsViews = variantsSection.querySelectorAll<HTMLButtonElement>("[data-variants-view]");
let variantsView: VariantsResponse["view"] = "candidates";
let variantsOffset = 0;
let variantsRequest: AbortController | undefined;
let variantsSearchTimer: number | undefined;

function setVariantsView(view: VariantsResponse["view"]) {
  variantsView = view;
  for (const tab of variantsViews) {
    const selected = tab.dataset.variantsView === view;
    tab.setAttribute("aria-pressed", String(selected));
    tab.classList.toggle("g-button_selected", selected);
  }
  variantsMinSim.closest<HTMLElement>(".select-field")!.hidden = view === "groups";
  variantsSort.options[0].textContent = view === "groups" ? "Сначала новые" : "Сначала похожие";
}

function saveVariants(action: "confirm" | "dismiss" | "primary" | "ungroup", body: object) {
  return perform(async () => {
    if (pendingVote) {
      message("Сначала повторите отправку голоса в разделе «Бой».", true);
      return;
    }
    const revision = sfwRevision;
    const data = await json<{ state?: Stats & { sfw: boolean } }>(`${endpoint}/variants/${action}`, body);
    if (revision !== sfwRevision) return;
    if (data.state) {
      renderStats(data.state);
      enforceArenaSfw(data.state.sfw);
      if (revision !== sfwRevision) return;
    } else void refreshChallenger();
    undoHistory.length = 0;
    result.hidden = true;
    resetPairs();
    await loadVariants(variantsOffset);
  });
}

function variantButton(label: string, click: () => void) {
  const button = document.createElement("button");
  button.type = "button";
  button.textContent = label;
  button.addEventListener("click", click);
  return button;
}

function variantBadge(label: string) {
  const badge = document.createElement("span");
  badge.className = "arena-badge";
  badge.textContent = label;
  return badge;
}

function variantCard(cluster: CandidateCluster | ConfirmedGroup) {
  const card = document.createElement("article");
  card.className = "arena-variant-card";
  const head = document.createElement("div");
  head.className = "arena-variant-head";
  const grid = document.createElement("div");
  grid.className = "arena-variant-grid";
  const footer = document.createElement("div");
  footer.className = "arena-variant-footer";
  card.append(head, grid, footer);

  const { members, min_elo, max_elo, span_elo, total_matches } = cluster;
  const group = "id" in cluster ? cluster : undefined;
  if ("avg_sim" in cluster) {
    const similarity = variantBadge(`Сходство · ${winRate.format(cluster.avg_sim)}`);
    similarity.title = `От ${winRate.format(cluster.min_sim)} до ${winRate.format(cluster.max_sim)}`;
    head.append(similarity);
  } else {
    head.append(variantBadge("Подтверждена"));
    const updated = Date.parse(cluster.updated_at);
    if (Number.isFinite(updated)) head.append(new Date(updated).toLocaleDateString("ru"));
  }
  head.append(
    variantBadge(`Картинок · ${members.length}`), variantBadge(`Боёв · ${numbers.format(total_matches)}`),
    `${Math.round(min_elo)}–${Math.round(max_elo)} Elo (Δ ${Math.round(span_elo)})`,
  );

  const ids = members.map(item => item.md5);
  const included = new Set(ids);
  let primaryMd5 = "id" in cluster ? cluster.primary_md5 : cluster.suggested_primary_md5;
  const tiles = members.map(item => {
    const { md5 } = item;
    const tile = document.createElement("div");
    tile.className = "arena-variant-tile";
    const link = document.createElement("a");
    link.href = item.page;
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    link.title = `${nameOf(item)} · ${md5}`;
    const image = document.createElement("img");
    image.loading = "lazy";
    image.alt = "";
    image.src = item.preview_url;
    image.onerror = () => { image.alt = "Миниатюра недоступна"; };
    link.append(image, `#${item.image_id}`);
    const actions = document.createElement("div");
    actions.className = "arena-variant-tile-actions";
    const star = variantButton("★ Главный", () => {
      if (group) {
        if (primaryMd5 !== md5) void saveVariants("primary", { group_id: group.id, primary_md5: md5 });
      } else {
        included.add(md5);
        primaryMd5 = md5;
        update();
      }
    });
    star.title = "Сделать главным";
    star.setAttribute("aria-label", `Сделать #${item.image_id} главным`);
    const check = group ? null : document.createElement("input");
    if (check) {
      check.type = "checkbox";
      check.setAttribute("aria-label", `Включить #${item.image_id} в группу`);
      check.addEventListener("change", () => {
        if (check.checked) included.add(md5);
        else included.delete(md5);
        if (!primaryMd5 || !included.has(primaryMd5)) {
          primaryMd5 = members.find(m => m.matches && included.has(m.md5))?.md5 ??
            ids.find(id => included.has(id)) ?? null;
        }
        update();
      });
      actions.append(check, star);
    } else if (group) {
      const remove = variantButton("×", () => saveVariants("ungroup", { group_id: group.id, md5 }));
      remove.title = "Убрать из группы";
      remove.setAttribute("aria-label", `Убрать #${item.image_id} из группы`);
      actions.append(star, remove);
    }
    tile.append(link, `${Math.round(item.elo)} Elo · боёв ${item.matches}`, actions);
    grid.append(tile);
    return { md5, tile, star, check };
  });

  let confirm: HTMLButtonElement | undefined;
  if (group) {
    footer.append(variantButton("Распустить группу", () => saveVariants("ungroup", { group_id: group.id })));
  } else {
    confirm = variantButton("", () => saveVariants("confirm", {
      members: [...included], primary_md5: primaryMd5, excluded_md5s: ids.filter(id => !included.has(id)),
    }));
    confirm.className = "primary";
    footer.append(confirm, variantButton("Разные арты", () => saveVariants("dismiss", { md5s: ids })));
  }

  function update() {
    for (const { md5, tile, star, check } of tiles) {
      if (check) check.checked = included.has(md5);
      tile.classList.toggle("is-excluded", !included.has(md5));
      tile.classList.toggle("is-primary", primaryMd5 === md5);
      star.setAttribute("aria-pressed", String(primaryMd5 === md5));
    }
    if (confirm) {
      confirm.textContent = `Склеить группу (${included.size})`;
      confirm.disabled = included.size < 2;
    }
  }
  update();
  return card;
}

async function loadVariants(start = 0): Promise<void> {
  clearTimeout(variantsSearchTimer);
  variantsRequest?.abort();
  if (variantsSection.hidden) return;
  const controller = variantsRequest = new AbortController();
  variantsOffset = start;
  const params = parameters(false);
  params.set("view", variantsView);
  params.set("min_sim", variantsMinSim.value);
  params.set("sort", variantsSort.value);
  params.set("q", variantsQuery.value.trim());
  params.set("limit", String(variantsPageSize));
  params.set("offset", String(start));
  variantsStatus.textContent = "Загружаю варианты…";
  variantsStatus.dataset.error = "false";
  variantsList.inert = true;
  variantsList.setAttribute("aria-busy", "true");
  variantsPrev.disabled = variantsNext.disabled = true;
  button("retry-variants").hidden = true;
  try {
    const response = await request(`${endpoint}/variants?${params}`, { signal: controller.signal });
    const data: VariantsResponse = await response.json();
    if (controller.signal.aborted) return;
    const { summary, total } = data;
    if (start && start >= total) {
      return loadVariants(Math.max(0, Math.ceil(total / variantsPageSize) - 1) * variantsPageSize);
    }
    variantsSummary.replaceChildren(
      variantBadge(`Групп · ${numbers.format(summary.groups_count)}`),
      variantBadge(`В группах · ${numbers.format(summary.grouped_items)}`),
      variantBadge(`Кандидатов · ${numbers.format(summary.candidate_clusters)}`),
      variantBadge(`Отклонено пар · ${numbers.format(summary.dismissed_pairs)}`),
    );
    const rows = data.view === "groups" ? data.groups : data.candidates;
    variantsList.replaceChildren(...rows.map(variantCard));
    variantsStatus.textContent = total ? "" : "Для этих фильтров ничего не найдено.";
    find("[data-variants-pagination]").hidden = total <= variantsPageSize;
    find("[data-variants-page]").textContent = `${start + 1}–${start + rows.length} из ${numbers.format(total)}`;
    variantsPrev.disabled = !start;
    variantsNext.disabled = start + rows.length >= total;
  } catch (error) {
    if (controller.signal.aborted) return;
    variantsList.replaceChildren();
    variantsSummary.replaceChildren();
    find("[data-variants-pagination]").hidden = true;
    variantsStatus.textContent = errorMessage(error);
    variantsStatus.dataset.error = "true";
    button("retry-variants").hidden = false;
  } finally {
    if (variantsRequest === controller) {
      variantsList.inert = false;
      variantsList.setAttribute("aria-busy", "false");
    }
  }
}

for (const tab of variantsViews) {
  tab.addEventListener("click", () => {
    if (variantsView === tab.dataset.variantsView) return;
    setVariantsView(tab.dataset.variantsView === "groups" ? "groups" : "candidates");
    void loadVariants();
  });
}
variantsMinSim.addEventListener("change", () => loadVariants());
variantsSort.addEventListener("change", () => loadVariants());
variantsQuery.addEventListener("input", () => {
  variantsRequest?.abort();
  clearTimeout(variantsSearchTimer);
  variantsPrev.disabled = variantsNext.disabled = true;
  variantsSearchTimer = globalThis.setTimeout(() => loadVariants(), 250);
});
variantsPrev.addEventListener("click", () => loadVariants(Math.max(0, variantsOffset - variantsPageSize)));
variantsNext.addEventListener("click", () => loadVariants(variantsOffset + variantsPageSize));
button("retry-variants").addEventListener("click", () => loadVariants(variantsOffset));

const tabs = [...root.querySelectorAll<HTMLButtonElement>("[data-arena-tab]")];
const tabHash = (tab: HTMLButtonElement) => tab.dataset.arenaTab === "leaderboard" ? "#ratings" : "#" + tab.dataset.arenaTab;

function selectTab(tab: HTMLButtonElement) {
  if (tab.getAttribute("aria-pressed") === "true") return;
  for (const other of tabs) {
    other.setAttribute("aria-pressed", String(other === tab));
    other.classList.toggle("g-button_selected", other === tab);
  }
  const mode = tab.dataset.arenaTab;
  stage.hidden = find("[data-battle-controls]").hidden = mode !== "battle";
  board.hidden = mode !== "leaderboard";
  chainsSection.hidden = mode !== "chains";
  variantsSection.hidden = mode !== "variants";
  find(".arena-query-bar").hidden = !variantsSection.hidden;
  renderPairBadge();
  if (board.hidden) boardRequest?.abort();
  if (chainsSection.hidden) chainsRequest?.abort();
  if (variantsSection.hidden) variantsRequest?.abort();
  if (!stats) return;
  if (mode === "battle") void fillQueue();
  else if (mode === "leaderboard") void loadBoard();
  else if (mode === "chains") void loadChains();
  else if (mode === "variants") void loadVariants();
}

function selectHashTab() {
  const tab = tabs.find(item => tabHash(item) === (location.hash || "#battle"));
  if (tab) selectTab(tab);
}

for (const tab of tabs) {
  tab.addEventListener("click", () => {
    selectTab(tab);
    history.replaceState(history.state, "", tabHash(tab));
  });
}
globalThis.addEventListener("hashchange", selectHashTab);

function retryPairs() {
  failedMd5s.clear();
  resetPairs();
  void refreshChallenger(true);
}

let filterQueryTimer: number | undefined;
function applyQueryFilter() {
  clearTimeout(filterQueryTimer);
  filterPending = !!pendingVote;
  if (filterPending) return;
  failedMd5s.clear();
  undoHistory.length = 0;
  resetPairs();
  if (!board.hidden) void loadBoard(0);
  if (!chainsSection.hidden) void loadChains(0);
  if (!variantsSection.hidden) void loadVariants(0);
}

for (const filter of Object.values(filters)) {
  filter.addEventListener("change", applyQueryFilter);
}
filterQuery.addEventListener("input", () => {
  clearTimeout(filterQueryTimer);
  filterQueryTimer = globalThis.setTimeout(applyQueryFilter, 350);
});
filterQuery.addEventListener("search", applyQueryFilter);
filterQuery.addEventListener("keydown", (event) => {
  if (event.key === "Enter") {
    event.preventDefault();
    applyQueryFilter();
  }
});
ingestDefault.addEventListener("change", () => {
  if (filterQuery.value.trim()) applyQueryFilter();
});
queryOneSide.addEventListener("change", () => {
  if (filterQuery.value.trim()) applyQueryFilter();
});
matchMode.addEventListener("change", () => {
  undoHistory.length = 0;
  result.hidden = true;
  retryPairs();
});
showScores.addEventListener("change", () => {
  if (scoresVisible() && !pendingVote && !placementState && matchMode.value !== "gauntlet") resetPairs();
  else renderScores();
});
sort.addEventListener("change", () => loadBoard());
playedOnly.addEventListener("change", () => loadBoard());
collapseVariants.addEventListener("change", () => loadBoard());
query.addEventListener("input", () => {
  boardRequest?.abort();
  clearTimeout(searchTimer);
  offset = 0;
  button("retry-board").hidden = true;
  previous.disabled = next.disabled = true;
  searchTimer = globalThis.setTimeout(() => loadBoard(), 250);
});
previous.addEventListener("click", () => loadBoard(Math.max(0, offset - pageSize)));
next.addEventListener("click", () => loadBoard(offset + pageSize));
button("retry-board").addEventListener("click", () => loadBoard(offset));
chainsSort.addEventListener("change", () => loadChains(0));
chainsMinSize.addEventListener("change", () => loadChains(0));
chainsQuery.addEventListener("input", () => {
  chainsRequest?.abort();
  clearTimeout(chainsSearchTimer);
  chainsOffset = 0;
  button("retry-chains").hidden = true;
  chainsPrev.disabled = chainsNext.disabled = true;
  chainsSearchTimer = globalThis.setTimeout(() => loadChains(0), 250);
});
chainsPrev.addEventListener("click", () => loadChains(Math.max(0, chainsOffset - chainsPageSize)));
chainsNext.addEventListener("click", () => loadChains(chainsOffset + chainsPageSize));
button("retry-chains").addEventListener("click", () => loadChains(chainsOffset));
button("retry-pairs").addEventListener("click", retryPairs);
reload.addEventListener("click", refresh);
skip.addEventListener("click", advance);
undo.addEventListener("click", undoVote);
quickUndo.addEventListener("click", undoVote);
retryVote.addEventListener("click", () => {
  if (pendingVote) submitVote(pendingVote.payload, pendingVote.pair);
});
loupe.addEventListener("click", () => {
  setZoom(!zoomed);
  controls();
});
frames.forEach((frame, index) => {
  frame.addEventListener("click", () => {
    if (!zoomed) vote(sides[index]);
  });
  function inspect(event: PointerEvent) {
    if (!zoomed || !event.isPrimary) return;
    const rect = frame.getBoundingClientRect();
    const percent = (fraction: number) => `${100 * Math.max(0, Math.min(1, fraction))}%`;
    const x = percent((event.clientX - rect.left) / rect.width);
    const y = percent((event.clientY - rect.top) / rect.height);
    stage.style.setProperty("--loupe-position", `${x} ${y}`);
  }
  frame.addEventListener("pointerdown", event => {
    if (!zoomed || !event.isPrimary) return;
    frame.setPointerCapture(event.pointerId);
    inspect(event);
  });
  frame.addEventListener("pointermove", inspect);
});
for (const outcome of outcomes) {
  find(`[data-vote="${outcome}"]`).addEventListener("click", () => vote(outcome));
}

const shortcuts = new Map<string, () => void>([
  ["ArrowLeft", () => vote("left")], ["KeyA", () => vote("left")],
  ["ArrowRight", () => vote("right")], ["KeyD", () => vote("right")],
  ["ArrowDown", () => vote("draw")], ["KeyS", () => vote("draw")],
  ["Space", () => skip.click()], ["KeyN", () => skip.click()],
  ["KeyZ", undoVote], ["Backspace", undoVote],
]);
document.addEventListener("keydown", event => {
  if (event.defaultPrevented || document.querySelector("dialog[open]") ||
      stage.hidden || event.ctrlKey || event.metaKey || event.altKey || event.isComposing ||
      (event.target instanceof Element && event.target.closest('input, textarea, select, [contenteditable="true"]'))) return;
  if (event.code === "KeyL") {
    if (!event.repeat) loupe.click();
    return;
  }
  if (event.target instanceof Element && event.target.closest('button, a, [role="button"]')) return;
  const action = shortcuts.get(event.code);
  if (!action) return;
  event.preventDefault();
  if (!event.repeat && !busy) action();
});

syncSfwFilter(isSfw());
onSfwChange(changeSfw);
selectHashTab();
void refresh();
