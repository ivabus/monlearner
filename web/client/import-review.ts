import { json, readJsonLines, request } from "./api.js";
import type { ExplainNeighbor, ExplainResult, ImportCategory, ImportMode, ImportReviewCard, ImportReviewPage, ImportTags } from "./contracts.js";
import { errorMessage, get } from "./dom.js";
import { annotationQueueSize, guardDraft, isSfw, onSfwChange, renderQueueProgress, setActionLabel } from "./ui.js";

const filter = get("review-filter", "form");
const ratingFilter = get("review-rating", "select");
let savedRatingFilter: string | null = null;
const trainingOnly = get("review-train-import-only", "input");
const sort = get("review-sort", "select");
const order = get("review-order", "select");
const decisionControls = get("review-controls");
const status = get("review-status");
const queueStatus = get("review-queue");
const imageLink = get("review-image", "a");
const placeholder = get("review-placeholder");
const prompt = get("review-placeholder-text");
const stage = get("review-stage");
const pageLink = get("review-page", "a");
const tagsHint = get("review-tags");
const skip = get("review-skip", "button");
const toArena = get("review-to-arena", "button");
const arenaStatus = get("review-arena-status");
const arenaFailures = get("review-arena-failures");
const explain = get("review-explain", "details");
const neighbors = get("review-neighbors");
const explainStatus = get("review-explain-status");
let explainRequest: AbortController | undefined;
const arenaSubmissions = new Map<string, "pending" | "saved">();
const arenaErrors = new Map<string, HTMLElement>();
let arenaFeedbackTimer: number | undefined;
const retry = get("review-retry", "button");
const buttons = [...decisionControls.querySelectorAll<HTMLButtonElement>("[data-review-action]")];
const format = new Intl.NumberFormat("ru", { maximumFractionDigits: 2, signDisplay: "exceptZero" });
const predictions = {
  recommended: "Рекомендовано",
  uncertain: "Сомнительно",
  rejected: "Не рекомендовано",
};

type Preparation = [PromiseSettledResult<HTMLImageElement>, PromiseSettledResult<ImportTags>];

interface Card {
  row: ImportReviewCard;
  abort: AbortController;
  pendingPrediction: boolean;
  sortedByDecision: boolean;
  mode?: ImportMode;
  score?: number;
  rank?: number;
  threshold?: number | null;
  predictionRequested?: boolean;
  thumbnail?: Promise<HTMLImageElement>;
  media?: Promise<HTMLImageElement>;
  tags?: Promise<ImportTags>;
  preview?: HTMLImageElement;
  prepared?: Promise<Preparation>;
  preparation?: Preparation;
  shownIn?: string;
  shownRecommendation?: ImportCategory;
}

interface Feed {
  filters: URLSearchParams;
  abort: AbortController;
  queue: Card[];
  preparing: Set<Card>;
  previews: Set<string>;
  decided: Set<string>;
  seen: Set<string>;
  before: string | null;
  ended: boolean;
  error?: string;
  pending?: Promise<void>;
  wake?: () => void;
}

let feed: Feed;
let current: Card | null = null;
let currentTags: ImportTags | null = null;
let moving = false;
interface Operation {
  id: string;
  md5: string;
  image_id: string;
  decision: string;
  status: "pending" | "failed" | "saved";
  error: string | null;
  conflict: boolean;
  retryable?: boolean;
  saved_decision: string | null;
}

const operationsPath = "/api/import-review/operations";
const operationLabels = new Map(buttons.map(button => [button.dataset.reviewAction!, button.textContent?.trim()]));
let operations: Operation[] = [];
const pendingLabels = new Set<string>();
let submission: {
  scope: Feed; key: string; submitting: boolean;
  id: string; row: ImportReviewCard; decision: string; expected: ImportTags;
  visitId: string; recommendation?: ImportCategory;
} | undefined;
let operationPoll: number | undefined;
let operationRequest: Promise<void> | undefined;
const operationKey = (operation: Operation) => operation.md5;
const blocksCard = (operation: Operation) => !operation.conflict || !!operation.saved_decision;
const decisionKey = (row: ImportReviewCard) => row.md5;
const reviewable = (row: ImportReviewCard | undefined, tags: ImportTags | null) =>
  !!tags && !tags.importing && !tags.rejecting && !tags.default_importing && !tags.default_rejecting &&
    (!!row?.training_sample || tags.inbox);
let confirming: { button: HTMLButtonElement; label: string } | null = null;

const imageName = (row: ImportReviewCard) => `${row.gallery} #${row.image_id}`;
const asset = (kind: "image" | "decision", row: ImportReviewCard) =>
  `/api/import-outliers/${kind}/${row.image_id}/${row.md5}?gallery=${row.gallery}`;

let visit: { id: string; sequence: number } | undefined;

function activity(event: string, details: object = {}) {
  if (!visit) return;
  void request("/api/import-review/activity", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      visit_id: visit.id, sequence: ++visit.sequence, client_at: new Date().toISOString(), event, details,
    }),
    keepalive: true,
  }).catch(error => console.warn("Не удалось записать событие ленты", error));
}

function filterDetails(filters: URLSearchParams) {
  return { rating: filters.get("rating") ?? undefined, recommendation_filter: filters.get("recommendation") ?? undefined };
}

function openVisit(filters: URLSearchParams, reason: "open" | "restored") {
  visit = { id: crypto.randomUUID(), sequence: 0 };
  activity("visit_started", { ...filterDetails(filters), reason });
}

function cardDetails(row: ImportReviewCard) {
  return { image_id: row.image_id, md5: row.md5, gallery: row.gallery, recommendation: row.recommendation ?? undefined };
}

function recordVisibleCard() {
  if (!visit || !current?.preview || imageLink.hidden || document.hidden) return;
  const { row } = current;
  if (current.shownIn !== visit.id) {
    current.shownIn = visit.id;
    current.shownRecommendation = row.recommendation ?? undefined;
    activity("card_shown", cardDetails(row));
  } else if (row.recommendation && current.shownRecommendation !== row.recommendation) {
    current.shownRecommendation = row.recommendation;
    activity("recommendation_shown", cardDetails(row));
  }
}

function message(text: string, error = false) {
  status.dataset.error = String(error);
  status.textContent = text;
}

function controls() {
  const decided = current && feed.decided.has(decisionKey(current.row));
  for (const button of buttons) {
    button.disabled = moving || !!submission || !!decided || !reviewable(current?.row, currentTags) || !current?.preview;
  }
  skip.disabled = moving || !!submission || !current;
  const arena = current && arenaSubmissions.get(current.row.md5);
  toArena.disabled = skip.disabled || !current?.preview || !!arena;
  const label = arena === "saved" ? "В Арене" : arena === "pending" ? "Добавляю…" : "В Арену";
  if (toArena.textContent !== label) setActionLabel(toArena, label);
}

function releasePreview(scope: Feed, url: string) {
  if (scope.previews.delete(url)) URL.revokeObjectURL(url);
}

function discardPreview(card: Card, scope: Feed) {
  if (card.preview) releasePreview(scope, card.preview.src);
  card.preview = undefined;
}

function discardCard(card: Card, scope: Feed) {
  card.abort.abort();
  scope.preparing.delete(card);
  discardPreview(card, scope);
}

function cardSignal(card: Card, scope: Feed) {
  const signals = [scope.abort.signal, card.abort.signal];
  if (typeof AbortSignal.any === "function") return AbortSignal.any(signals);
  const combined = new AbortController();
  for (const signal of signals) {
    if (signal.aborted) {
      combined.abort(signal.reason);
      break;
    }
    signal.addEventListener("abort", () => combined.abort(signal.reason), { once: true, signal: combined.signal });
  }
  return combined.signal;
}

function keepPreview(card: Card, scope: Feed, image: HTMLImageElement, fullSize: boolean) {
  if (feed !== scope || (current !== card && !scope.queue.includes(card)) || (!fullSize && card.preview)) {
    if (card.preview !== image) releasePreview(scope, image.src);
    return;
  }
  if (card.preview !== image) discardPreview(card, scope);
  card.preview = image;
  if (current === card) showPreview(image);
}

async function decodePreview(path: string, card: Card, scope: Feed, background: boolean) {
  const signal = cardSignal(card, scope);
  const endpoint = background ? path + (path.includes("?") ? "&" : "?") + "background=1" : path;
  const response = await request(endpoint, { signal, priority: background ? "low" : "auto" });
  const blob = await response.blob();
  signal.throwIfAborted();
  const url = URL.createObjectURL(blob);
  scope.previews.add(url);
  try {
    const image = new Image();
    image.alt = imageName(card.row);
    image.src = url;
    await image.decode();
    signal.throwIfAborted();
    return image;
  } catch (error) {
    releasePreview(scope, url);
    throw error;
  }
}

function quickPreview(card: Card, scope: Feed) {
  const { row } = card;
  card.thumbnail ??= decodePreview(`/api/import-review/thumbnail/${row.image_id}/${row.md5}?gallery=${row.gallery}`, card, scope, false).then(image => {
    keepPreview(card, scope, image, false);
    return image;
  });
  return card.thumbnail;
}

async function loadPreview(card: Card, scope: Feed, background: boolean) {
  try {
    return await decodePreview(asset("image", card.row), card, scope, background);
  } catch {
    scope.abort.signal.throwIfAborted();
    card.abort.signal.throwIfAborted();
    return quickPreview(card, scope);
  }
}

async function loadTags(row: ImportReviewCard, signal: AbortSignal): Promise<ImportTags> {
  const response = await request(`${asset("decision", row)}&sha256=${encodeURIComponent(row.sha256)}`, { signal, cache: "no-store" });
  return response.json();
}

function prepare(card: Card, scope: Feed, background = false) {
  if (card.prepared) return card.prepared;
  scope.preparing.add(card);
  const tagsRequest = card.tags ??= loadTags(card.row, cardSignal(card, scope));
  card.media ??= loadPreview(card, scope, background).then(image => {
    keepPreview(card, scope, image, true);
    return image;
  });
  const prepared = Promise.allSettled([card.media, tagsRequest]).then(result => {
    if (card.prepared !== prepared || card.abort.signal.aborted) return result;
    card.preparation = result;
    scope.preparing.delete(card);
    const tags = result[1];
    if (tags.status === "fulfilled" && !reviewable(card.row, tags.value)) {
      const position = scope.queue.indexOf(card);
      if (position >= 0) {
        scope.queue.splice(position, 1);
        discardCard(card, scope);
      }
    }
    fillQueue(scope);
    return result;
  });
  return card.prepared = prepared;
}

const percent = new Intl.NumberFormat('ru', { style: 'percent', maximumFractionDigits: 2 });
const signedScore = new Intl.NumberFormat("ru", { minimumFractionDigits: 2, maximumFractionDigits: 2, signDisplay: "exceptZero" });
type SavedCard = ImportReviewCard & { mode?: ImportMode; threshold?: number | null };
type ReviewPrediction = {
  category: ImportCategory; mode?: ImportMode; score?: number; probability?: number;
  rank?: number; rank_std?: number;
  threshold?: number | null; std?: number; import_std?: number;
};

function renderNeighbors(title: string, rows: ExplainNeighbor[]) {
  if (!rows.length) return;
  const heading = document.createElement("strong");
  heading.textContent = title;
  const list = document.createElement("div");
  list.className = "review-neighbors";
  for (const row of [...rows].sort((a, b) => b.similarity - a.similarity).slice(0, 3)) {
    const item = document.createElement("figure");
    const image = new Image();
    image.alt = row.image_id ? `#${row.image_id}` : row.md5.slice(0, 8);
    const url = row.preview_url || (row.image_id && row.gallery
      ? `/api/import-outliers/thumbnail/${row.image_id}/${row.md5}?gallery=${encodeURIComponent(row.gallery)}` : null);
    if (url) {
      image.src = url;
      item.append(image);
    }
    const caption = document.createElement("figcaption");
    caption.textContent = [percent.format(row.similarity), row.import_score == null ? "" : signedScore.format(row.import_score)]
      .filter(Boolean).join(" · ");
    item.append(caption);
    list.append(item);
  }
  neighbors.append(heading, list);
}

explain.addEventListener("toggle", async () => {
  explainRequest?.abort();
  const card = current;
  if (!explain.open || !card || neighbors.childElementCount) return;
  const { md5, gallery, image_id } = card.row;
  const controller = explainRequest = new AbortController();
  explainStatus.dataset.error = "false";
  explainStatus.textContent = "Ищу похожие изображения…";
  try {
    const params = new URLSearchParams({ gallery, image_id });
    const response = await request(`/api/explain/${md5}?${params}`, { signal: controller.signal, cache: "no-store" });
    const data: ExplainResult = await response.json();
    if (controller.signal.aborted || current !== card || !explain.open) return;
    if (data.md5 !== md5) throw new Error("Сервер вернул объяснение для другой карточки.");
    if (data.import_std != null) {
      card.row.import_std ??= data.import_std;
      renderPrediction();
    }
    if (data.available) {
      renderNeighbors("default", data.default_neighbors ?? data.neighbors.filter(row =>
        row.label === 1 || (row.gallery === "default" && row.label !== 0)));
      renderNeighbors("no_import", data.rejected_neighbors ?? data.neighbors.filter(row => row.label === 0));
    }
    explainStatus.textContent = neighbors.childElementCount ? "Сходство в % · оценка импорта при наличии"
      : data.problem || "Нет похожих изображений.";
  } catch (error) {
    if (controller.signal.aborted || current !== card) return;
    explainStatus.dataset.error = "true";
    explainStatus.textContent = errorMessage(error);
  }
});

function renderPrediction() {
  const std = current?.row.import_std;
  get("review-std").textContent = std == null ? "" : `±${std.toLocaleString("ru", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
  const output = get("review-prediction");
  const prediction = current?.row.recommendation;
  output.dataset.recommendation = prediction ?? "";
  output.textContent = prediction ? predictions[prediction]
    : current?.sortedByDecision ? "Нет сохранённого решения"
    : current?.pendingPrediction ? "Проверяю прогноз…" : current ? "Прогноз недоступен" : "—";
  const score = current?.score;
  const threshold = current?.threshold;
  const regression = current?.mode != null ? current.mode === "regression"
    : (score !== undefined && (score < 0 || score > 1)) || (threshold != null && (threshold < 0 || threshold > 1));
  const value = (n: number) => regression ? signedScore.format(n).replace("-", "−") : percent.format(n).replace(/\s+%$/, "%");
  get("review-probability-label").textContent = current?.sortedByDecision ? "Import (сохранён)"
    : regression ? "Import" : "Вероятность импорта";
  get("review-probability-row").hidden = score === undefined;
  get("review-probability").textContent = score === undefined ? "" :
    `${value(score)}${threshold == null ? "" : ` · порог ${value(threshold)}`}`;
  const rank = current?.rank;
  const rankStd = current?.row.rank_std;
  get("review-rank-row").hidden = rank === undefined;
  get("review-rank").textContent = rank === undefined ? "" :
    signedScore.format(rank).replace("-", "−") +
      (rankStd != null && rankStd > 0 ? ` ±${rankStd.toLocaleString("ru", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}` : "");
  recordVisibleCard();
}

async function loadPredictions(scope: Feed, cards: Card[]) {
  await Promise.all((["default", "streaming"] as const).map(gallery =>
    loadGalleryPredictions(scope, cards.filter(card => card.row.gallery === gallery), gallery)));
}

async function loadGalleryPredictions(scope: Feed, cards: Card[], gallery: ImportReviewCard["gallery"]) {
  if (!cards.length) return;
  const params = new URLSearchParams(cards.map(({ row }) => ["id", row.image_id]));
  params.set("stream", "1");
  params.set("gallery", gallery);
  params.set("details", "1");
  function apply(matches: Record<string, ReviewPrediction>) {
    for (const card of cards) {
      const prediction = matches[card.row.image_id];
      if (prediction) {
        card.row.recommendation = prediction.category;
        card.mode = prediction.mode;
        card.score = prediction.score ?? prediction.probability;
        card.rank = prediction.rank ?? card.rank;
        card.row.import_std = prediction.import_std ?? prediction.std ?? card.row.import_std;
        card.row.rank_std = prediction.rank_std ?? card.row.rank_std;
        card.threshold = prediction.threshold;
        card.pendingPrediction = false;
      }
    }
    if (scope === feed) renderPrediction();
  }
  try {
    const response = await request(`/api/import-review/recommendations?${params}`, { signal: scope.abort.signal });
    if (response.headers.get("content-type")?.includes("application/x-ndjson")) {
      await readJsonLines(response, scope.abort.signal, apply);
    } else {
      apply(await response.json());
    }
  } catch {
    // The operator can label a card while its recommendation is unavailable.
  } finally {
    for (const card of cards) card.pendingPrediction = false;
    if (scope === feed) renderPrediction();
  }
}

function loadBatch(scope: Feed) {
  if (scope.pending) return scope.pending;
  if (scope.ended) return;
  scope.error = undefined;
  const params = new URLSearchParams(scope.filters);
  if (scope.before) params.set("before", scope.before);

  function wake() {
    scope.wake?.();
    scope.wake = undefined;
  }
  function append(rows: SavedCard[]) {
    if (feed !== scope || !rows.length) return;
    const available = rows.filter(row => {
      const md5 = decisionKey(row);
      if (scope.decided.has(md5) || scope.seen.has(md5)) return false;
      scope.seen.add(md5);
      return true;
    });
    const sortMode = params.get("sort");
    const sortedByDecision = sortMode === "recommendation" || sortMode === "rank";
    // Keep the exact saved value used for this page, even if the local model differs.
    scope.queue.push(...available.map(row => ({
      row, abort: new AbortController(), sortedByDecision, pendingPrediction: !sortedByDecision,
      score: sortedByDecision ? row.import_score ?? undefined : undefined,
      rank: sortedByDecision ? row.rank ?? undefined : undefined,
      mode: sortedByDecision ? row.import_score_mode ?? row.mode : undefined,
      threshold: sortedByDecision ? row.threshold : undefined,
    })));
    wake();
    if (!moving) fillQueue(scope);
  }
  function finish(before: string | null) {
    scope.before = before;
    scope.ended = before === null;
  }
  scope.pending = (async () => {
    try {
      const response = await request(`/api/import-review?${params}`, { signal: scope.abort.signal });
      const data: ImportReviewPage = await response.json();
      finish(data.before);
      append(data.cards);
    } catch (error) {
      if (!scope.abort.signal.aborted) scope.error = errorMessage(error);
    } finally {
      scope.pending = undefined;
      wake();
    }
  })();
  return scope.pending;
}

function cardReady({ preparation, row }: Card) {
  return preparation?.[0].status === "fulfilled" && preparation[1].status === "fulfilled" && reviewable(row, preparation[1].value);
}

function renderFeedQueue(scope: Feed) {
  const upcoming = scope.queue.slice(0, annotationQueueSize);
  const ready = upcoming.filter(cardReady).length;
  const error = scope.error || (upcoming.some(({ preparation }) => preparation?.some(item => item.status === "rejected"))
    ? "Не удалось подготовить одну из следующих карточек." : "");
  renderQueueProgress(queueStatus, ready, Boolean(scope.pending || scope.preparing.size || moving), scope.ended, error);
}

function fillQueue(scope: Feed) {
  if (scope !== feed) return;
  const upcoming = scope.queue.slice(0, annotationQueueSize);
  for (const card of upcoming) {
    if (scope.preparing.size >= 2) break;
    if (!card.prepared) void prepare(card, scope, true);
  }
  const unscored = (current ? [current, ...upcoming] : upcoming).filter(card => card.pendingPrediction && !card.predictionRequested);
  for (let start = 0; start < unscored.length; start += annotationQueueSize) {
    const batch = unscored.slice(start, start + annotationQueueSize);
    for (const card of batch) card.predictionRequested = true;
    void loadPredictions(scope, batch);
  }
  if (current && !scope.ended && !scope.pending && !scope.error && scope.queue.length < annotationQueueSize) {
    void loadBatch(scope)?.then(() => fillQueue(scope));
  }
  renderFeedQueue(scope);
}

function clearConfirmation(restoreFocus = false) {
  if (confirming) {
    const { button, label } = confirming;
    setActionLabel(button, label);
    delete button.dataset.confirming;
    button.removeAttribute("aria-describedby");
    if (restoreFocus) button.focus({ preventScroll: true });
  }
  confirming = null;
  get("review-confirm").hidden = true;
}

function display(card: Card | null) {
  if (submission) {
    submission = undefined;
    get("decision-result").replaceChildren();
  }
  if (current) discardCard(current, feed);
  current = card;
  explainRequest?.abort();
  explain.open = false;
  explain.hidden = !card;
  neighbors.replaceChildren();
  explainStatus.textContent = "";
  clearTimeout(arenaFeedbackTimer);
  arenaStatus.hidden = true;
  currentTags = null;
  clearConfirmation();
  imageLink.replaceChildren();
  imageLink.hidden = true;
  placeholder.hidden = false;
  stage.setAttribute("aria-busy", "true");
  retry.hidden = true;
  get("review-meta").hidden = !card;
  tagsHint.hidden = true;
  tagsHint.textContent = "";
  renderPrediction();
  const point = card?.row.point;
  get("review-point").textContent = point ? `${format.format(point.x)} / ${format.format(point.y)}` : "—";
  const { width, height, tags = [] } = card?.row ?? {};
  get("review-resolution").textContent = width && height ? `${width} × ${height} px` : "—";
  get("review-tag-panel").hidden = !tags.length;
  get("review-tag-list").replaceChildren(...tags.map(({ category, name }) => {
    const item = document.createElement("li");
    item.textContent = category ? `${category}:${name}` : name;
    return item;
  }));
  controls();
  if (!card) return;
  get("review-name").textContent = imageName(card.row);
  get("review-md5").textContent = card.row.md5;
  imageLink.href = pageLink.href = card.row.page;
  pageLink.hidden = false;
  prompt.textContent = "Загружаю изображение…";
}

function showPreview(image: HTMLImageElement) {
  if (imageLink.firstElementChild !== image) imageLink.replaceChildren(image);
  imageLink.hidden = false;
  placeholder.hidden = true;
  stage.setAttribute("aria-busy", "false");
  recordVisibleCard();
  controls();
}

async function displayPrepared(card: Card, scope: Feed) {
  if (card.preview) showPreview(card.preview);
  else if (!card.preparation) void quickPreview(card, scope).catch(() => {});
  if (card.prepared) {
    card.tags = undefined;
    card.prepared = undefined;
  }
  const prepared = prepare(card, scope);
  const isCurrent = () => feed === scope && current === card && card.prepared === prepared;
  void card.tags!.then(tags => {
    if (!isCurrent()) return;
    if (!reviewable(card.row, tags)) {
      activity("card_stale", cardDetails(card.row));
      void advance("Карточка уже разобрана.");
      return;
    }
    currentTags = tags;
    tagsHint.textContent = [card.row.training_sample ? "Пример для разметки импорта." : "",
      tags.training ? "Оригинал помечен для обучения X/Y." : ""].filter(Boolean).join(" ");
    tagsHint.hidden = !tagsHint.textContent;
    controls();
  }, () => {});
  const [image, tags] = await prepared;
  if (!isCurrent()) return;
  stage.setAttribute("aria-busy", "false");
  if (image.status === "rejected") {
    prompt.textContent = "Изображение недоступно.";
  }
  if (tags.status === "rejected") {
    message(errorMessage(tags.reason), true);
  }
  if (image.status === "rejected" || tags.status === "rejected") {
    const reason = image.status === "rejected" ? tags.status === "rejected" ? "preview_and_tags" : "preview" : "tags";
    activity("card_error", { ...cardDetails(card.row), reason });
  }
  retry.hidden = Boolean(card.preview && currentTags);
  controls();
}

async function advance(note = "") {
  const scope = feed;
  moving = true;
  display(null);
  message(note);
  prompt.textContent = scope.filters.get("recommendation") === "all"
    ? "Загружаю входящие streaming…" : "Ищу карточки по прогнозу…";
  while (scope === feed && !scope.queue.length && !scope.ended) {
    loadBatch(scope);
    renderFeedQueue(scope);
    await new Promise<void>(resolve => { scope.wake = resolve; });
    if (scope.error) break;
  }
  if (scope !== feed) return;
  moving = false;
  const card = scope.queue.shift();
  if (!card) {
    activity(scope.error ? "feed_error" : "feed_exhausted", filterDetails(scope.filters));
    stage.setAttribute("aria-busy", "false");
    prompt.textContent = scope.error ? "Лента недоступна." : "В этой выборке больше нет карточек.";
    if (scope.error) message(note ? `${note} ${scope.error}` : scope.error, true);
    retry.hidden = !scope.error;
    controls();
    renderFeedQueue(scope);
    return;
  }
  display(card);
  void displayPrepared(card, scope);
  fillQueue(scope);
}

function syncSfwFilter(sfw: boolean) {
  if (sfw) {
    savedRatingFilter ??= ratingFilter.value;
    ratingFilter.value = "general";
  } else if (savedRatingFilter !== null) {
    ratingFilter.value = savedRatingFilter;
    savedRatingFilter = null;
  }
  ratingFilter.disabled = sfw;
  ratingFilter.title = sfw ? "Зафиксировано глобальным режимом SFW" : "";
}

function start(reason: "open" | "reload" | "filter") {
  if (feed) {
    feed.abort.abort();
    for (const url of feed.previews) releasePreview(feed, url);
  }
  order.disabled = sort.value === "random";
  const filters = new URLSearchParams(Array.from(new FormData(filter), ([key, value]) => [key, String(value)]));
  // FormData omits the disabled rating select in SFW mode.
  filters.set("rating", ratingFilter.value);
  if (!visit) openVisit(filters, "open");
  else activity("feed_changed", { ...filterDetails(filters), reason });
  const decided = new Set([...pendingLabels, ...operations.filter(blocksCard).map(operationKey)]);
  feed = { filters, abort: new AbortController(), queue: [], preparing: new Set(), previews: new Set(), decided, seen: new Set(), before: null, ended: false };
  history.replaceState(null, "", `?${filters}`);
  void advance();
}

filter.addEventListener("submit", event => {
  event.preventDefault();
  start("reload");
});
filter.addEventListener("change", () => start("filter"));
toArena.addEventListener("click", async () => {
  const card = current;
  if (!card || toArena.disabled) return;
  const { md5, image_id, gallery, sha256, phash, tags } = card.row;
  if (arenaSubmissions.has(md5)) return;
  const rating = tags?.find(tag => tag.category === "rating")?.name ?? "unknown";
  arenaErrors.get(md5)?.remove();
  arenaErrors.delete(md5);
  arenaSubmissions.set(md5, "pending");
  controls();
  clearTimeout(arenaFeedbackTimer);
  arenaStatus.hidden = false;
  arenaStatus.dataset.error = "false";
  arenaStatus.textContent = "Добавляю в Арену…";
  try {
    const { added } = await json<{ added: number }>("/api/arena/ingest", {
      items: [{ md5, image_id, gallery, sha256, phash, rating, source: "inbox" }],
    });
    if (added !== 0 && added !== 1) throw new Error("Сервер не подтвердил добавление в Арену.");
    arenaSubmissions.set(md5, "saved");
    if (current?.row.md5 === md5) {
      arenaStatus.hidden = false;
      arenaStatus.textContent = added ? "Добавлено в Арену" : "Уже в Арене";
      arenaFeedbackTimer = globalThis.setTimeout(() => { arenaStatus.hidden = true; }, 2500);
    }
  } catch (error) {
    arenaSubmissions.delete(md5);
    if (current?.row.md5 === md5) arenaStatus.hidden = true;
    const notice = document.createElement("p");
    notice.className = "status";
    notice.dataset.error = "true";
    notice.textContent = `${imageName(card.row)} · Не удалось добавить в Арену. ${errorMessage(error)} `;
    const dismiss = document.createElement("button");
    dismiss.type = "button";
    dismiss.textContent = "Скрыть";
    dismiss.addEventListener("click", () => {
      notice.remove();
      arenaErrors.delete(md5);
    });
    notice.append(dismiss);
    arenaErrors.set(md5, notice);
    arenaFailures.append(notice);
  } finally {
    if (current?.row.md5 === md5) controls();
  }
});
skip.addEventListener("click", () => {
  if (current && !moving) {
    activity("card_skipped", cardDetails(current.row));
    void advance();
  }
});
retry.addEventListener("click", () => {
  activity("card_retry", current ? cardDetails(current.row) : filterDetails(feed.filters));
  retry.hidden = true;
  if (!current) {
    void advance();
  } else {
    if (!currentTags) current.tags = undefined;
    if (!current.preview) {
      current.media = undefined;
      current.thumbnail = undefined;
    }
    current.prepared = undefined;
    current.preparation = undefined;
    stage.setAttribute("aria-busy", String(!current.preview));
    message("");
    controls();
    void displayPrepared(current, feed);
  }
});
function cancelDecision() {
  if (confirming && current) {
    activity("decision_cancelled", { ...cardDetails(current.row), action: confirming.button.dataset.reviewAction });
  }
  clearConfirmation(true);
}

get("review-cancel").addEventListener("click", cancelDecision);
document.addEventListener("keydown", event => {
  if (event.key === "Escape" && confirming) {
    event.preventDefault();
    cancelDecision();
  }
});
decisionControls.addEventListener("keydown", event => {
  if (event.repeat && (event.key === "Enter" || event.key === " ")) event.preventDefault();
});

for (const link of [imageLink, pageLink]) {
  const logOpen = () => {
    if (current) activity("source_opened", cardDetails(current.row));
  };
  link.addEventListener("click", logOpen);
  link.addEventListener("auxclick", event => { if (event.button === 1) logOpen(); });
}

function renderOperations() {
  const waiting = operations.filter(item => item.status === "pending").length;
  const failed = operations.filter(item => item.status === "failed");
  get("decision-count").textContent = `Решения в очереди · ${waiting}${failed.length ? ` · Требуют внимания · ${failed.length}` : ""}`;
  const failures = get("decision-failures");
  const activeRetry = document.activeElement instanceof HTMLButtonElement
    ? document.activeElement.dataset.operation : undefined;
  const lines = failed.map(item => {
    const line = document.createElement("p");
    const savedLabel = item.saved_decision && (operationLabels.get(item.saved_decision) ?? item.saved_decision);
    const detail = savedLabel ? `Ранее сохранено решение «${savedLabel}».` : item.error;
    line.textContent = `streaming #${item.image_id} · ${operationLabels.get(item.decision) ?? item.decision}. ${detail} `;
    if (item.retryable === false) {
      line.append("Повтор недоступен. Проверьте оставшиеся файлы и завершите очистку вручную.");
      return line;
    }
    if (savedLabel) return line;
    const button = document.createElement("button");
    button.type = "button";
    button.dataset.operation = item.id;
    if (item.conflict) {
      button.textContent = "Обновить ленту";
      button.addEventListener("click", () => start("reload"));
      line.append(button);
      return line;
    }
    button.textContent = "Повторить";
    button.addEventListener("click", async () => {
      activity("decision_retry_requested", {
        operation_id: item.id, image_id: item.image_id, md5: item.md5, action: item.decision,
      });
      button.disabled = true;
      try {
        await json(`${operationsPath}/${item.id}/retry`, {});
        await refreshOperations();
      } catch (error) {
        get("decision-result").textContent = errorMessage(error);
      } finally {
        button.disabled = false;
      }
    });
    line.append(button);
    return line;
  });
  failures.replaceChildren(...lines);
  if (activeRetry) {
    for (const button of failures.querySelectorAll("button")) {
      if (button.dataset.operation === activeRetry) button.focus();
    }
  }
  const saved = operations.find(item => item.status === "saved");
  if (saved && !submission) get("decision-result").textContent = `streaming #${saved.image_id} · решение сохранено.`;
}

function refreshOperations() {
  if (operationRequest) return operationRequest;
  clearTimeout(operationPoll);
  operationRequest = readOperations().finally(() => {
    operationRequest = undefined;
    if (!document.hidden) operationPoll = globalThis.setTimeout(() => {
      if (!document.hidden) void refreshOperations().catch(() => {});
    }, 2000);
  });
  return operationRequest;
}

async function readOperations() {
  const rows = await json<Operation[]>(operationsPath);
  if (JSON.stringify(rows) === JSON.stringify(operations)) return;
  operations = rows;
  for (const item of operations.filter(blocksCard)) feed?.decided.add(operationKey(item));
  if (feed) {
    const before = feed.queue.length;
    feed.queue = feed.queue.filter(card => {
      if (!feed.decided.has(decisionKey(card.row))) return true;
      discardCard(card, feed);
      return false;
    });
    if (feed.queue.length !== before) fillQueue(feed);
  }
  renderOperations();
  const card = current;
  if (!submission && !moving && card && operations.some(item =>
    item.status === "saved" && operationKey(item) === decisionKey(card.row)
  )) {
    activity("card_stale", cardDetails(card.row));
    void advance("Карточка уже разобрана.");
  } else controls();
}

// There is no inverse decision for an unlabelled card or a newly added train tag.
// Keep each change local during its undo window, even if the feed advances again.
function deferLabel(card: Card, expected: ImportTags, decision: string) {
  const scope = feed;
  const { row } = card;
  const key = decisionKey(row);
  const details = { ...cardDetails(row), action: decision, operation_id: crypto.randomUUID() };
  const notice = document.createElement("div");
  const undo = document.createElement("button");
  undo.type = "button";
  undo.textContent = "Отменить";
  notice.append(`${imageName(row)} · ${operationLabels.get(decision)} · через 5 с`, undo);
  get("review-notices").prepend(notice);
  pendingLabels.add(key);
  scope.decided.add(key);
  void advance();

  function restore(showNow: boolean) {
    pendingLabels.delete(key);
    if (operations.some(item => blocksCard(item) && operationKey(item) === key)) return;
    feed.decided.delete(key);
    // Never reinsert a card from an earlier SFW state or a different filter.
    if (scope !== feed) return;
    const restored: Card = {
      row, abort: new AbortController(), sortedByDecision: card.sortedByDecision, pendingPrediction: !card.sortedByDecision,
      mode: card.mode, score: card.score, threshold: card.threshold,
    };
    if ((showNow || !current) && !moving && !submission && !confirming) {
      if (current) scope.queue.unshift(current);
      current = null;
      scope.queue.unshift(restored);
      void advance();
    } else {
      scope.queue.unshift(restored);
      scope.wake?.();
      fillQueue(scope);
    }
  }

  const timer = globalThis.setTimeout(async () => {
    notice.textContent = `${imageName(row)} · Сохраняю решение…`;
    activity("decision_confirmed", details);
    try {
      await json(`/api/import-review/decision/${row.image_id}/${row.md5}`, {
        gallery: row.gallery, decision, expected, training_sample: true,
      });
      pendingLabels.delete(key);
      notice.remove();
      if (!submission) get("decision-result").textContent = `${imageName(row)} · решение сохранено.`;
    } catch (error) {
      activity("decision_submission_failed", details);
      restore(false);
      notice.dataset.error = "true";
      const dismiss = document.createElement("button");
      dismiss.type = "button";
      dismiss.textContent = "Скрыть";
      dismiss.addEventListener("click", () => notice.remove());
      notice.replaceChildren(`${imageName(row)} · ${errorMessage(error)} Проверьте текущие теги.`, dismiss);
    }
  }, 5000);
  undo.addEventListener("click", () => {
    clearTimeout(timer);
    notice.remove();
    activity("decision_cancelled", details);
    restore(true);
  });
}

async function submitOperation(operation: NonNullable<typeof submission>) {
  const { scope, key, id, row, decision, expected, visitId, recommendation } = operation;
  const isCurrent = () => submission === operation && feed === scope && !!current && decisionKey(current.row) === key;
  if (operation.submitting || !isCurrent()) return;
  const output = get("decision-result");
  operation.submitting = true;
  controls();
  const deleting = decision === "delete";
  output.textContent = deleting ? "Удаляю изображение…" : "Записываю решение в очередь…";
  try {
    let keptChangedFiles = false;
    if (deleting) {
      const result = await json<{ kept_changed_files: boolean }>(`/api/import-review/delete/${row.image_id}/${row.md5}`, {
        gallery: row.gallery, sha256: row.sha256,
      });
      keptChangedFiles = result.kept_changed_files;
    } else {
      await json(operationsPath, {
        id, image_id: row.image_id, md5: row.md5, decision, expected, visit_id: visitId, recommendation,
        training_sample: row.training_sample,
      });
    }
    void refreshOperations().catch(() => {});
    if (!isCurrent()) return;
    submission = undefined;
    scope.decided.add(key);
    const outcome = keptChangedFiles ? "запись удалена, изменившийся файл оставлен на диске"
      : deleting ? "удалено из галереи" : "решение в очереди";
    output.textContent = `${imageName(row)} · ${outcome}.`;
    void advance();
  } catch (error) {
    if (!isCurrent()) return;
    const details = { ...cardDetails(row), operation_id: id, action: decision };
    activity("decision_submission_failed", details);
    output.textContent = errorMessage(error) + " ";
    const retry = document.createElement("button");
    retry.type = "button";
    retry.textContent = deleting ? "Повторить удаление" : "Повторить сохранение";
    retry.addEventListener("click", () => {
      if (!isCurrent()) return;
      activity("decision_retry_requested", details);
      void submitOperation(operation);
    });
    const cancel = document.createElement("button");
    cancel.type = "button";
    cancel.textContent = "Вернуться к карточке";
    cancel.addEventListener("click", () => {
      if (!isCurrent() || operation.submitting) return;
      activity("decision_cancelled", details);
      submission = undefined;
      output.textContent = "";
      controls();
      void refreshOperations().catch(() => {});
    });
    output.append(retry, cancel);
  } finally {
    operation.submitting = false;
    if (isCurrent()) controls();
  }
}

guardDraft(() => !!submission || pendingLabels.size > 0);

for (const button of buttons) {
  button.addEventListener("click", () => {
    if (submission || !current?.preview || !currentTags || !reviewable(current.row, currentTags) || moving) return;
    const decision = button.dataset.reviewAction!;
    const approving = decision.startsWith("import");
    const training = decision.endsWith("_train");
    if (confirming?.button !== button) {
      clearConfirmation();
      activity("decision_selected", { ...cardDetails(current.row), action: decision });
      if (current.row.gallery === "default" && decision !== "delete") {
        deferLabel(current, currentTags, decision);
        return;
      }
      confirming = { button, label: button.textContent ?? "" };
      setActionLabel(button, decision === "delete" ? "Удалить навсегда" : "Подтвердить");
      button.dataset.confirming = "";
      button.setAttribute("aria-describedby", "review-effects");
      get("review-effects").textContent = decision === "delete"
        ? `Оригинал ${imageName(current.row)} будет удалён из этой галереи. Это действие нельзя отменить.` : [
        approving ? (currentTags.default_exists
          ? "Копия в default получит метку импорта, а исходник в streaming будет удалён после проверки."
          : "В default будет создана копия, а исходник в streaming будет удалён после проверки.")
          : "Оригинал получит метку отклонения.",
        training ? "Оригинал будет добавлен в обучение X/Y." : "",
      ].filter(Boolean).join(" ");
      get("review-confirm").hidden = false;
      return;
    }
    clearConfirmation();
    submission = {
      scope: feed, key: decisionKey(current.row), submitting: false,
      id: crypto.randomUUID(), row: current.row, decision, expected: currentTags,
      visitId: visit!.id, recommendation: current.row.recommendation ?? undefined,
    };
    activity("decision_confirmed", { ...cardDetails(current.row), operation_id: submission.id, action: decision });
    void submitOperation(submission);
  });
}

const saved = new URLSearchParams(location.search);
trainingOnly.checked = saved.get("train_import_only") === "1";
for (const control of filter.querySelectorAll<HTMLSelectElement>("select")) {
  const value = saved.get(control.name);
  if (value && [...control.options].some(option => option.value === value)) control.value = value;
}
syncSfwFilter(isSfw());
onSfwChange(sfw => {
  syncSfwFilter(sfw);
  start("filter");
});
void refreshOperations().catch(() => {}).finally(() => {
  if (!feed) start("open");
});
document.addEventListener("visibilitychange", () => {
  recordVisibleCard();
  if (document.hidden) clearTimeout(operationPoll);
  else void refreshOperations().catch(() => {});
});
globalThis.addEventListener("pagehide", () => {
  activity("visit_finished", { reason: "leave" });
  visit = undefined;
});
globalThis.addEventListener("pageshow", event => {
  if (event.persisted && feed && !visit) {
    openVisit(feed.filters, "restored");
    recordVisibleCard();
  }
});
