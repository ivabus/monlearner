import { json, readJsonLines, request } from "./api.js";
import type { ImportCategory, ImportMode } from "./contracts.js";
import { errorMessage, get } from "./dom.js";
import { guardDraft, isEnablingSfw, isSfw, onSfwChange, setActionLabel } from "./ui.js";

type Gallery = "default" | "streaming";
type Decision = "accept" | "reject";

interface UrlFeedItem {
  id: string;
  source_index: number;
  source: string;
  source_url?: string;
  post_url?: string;
  title?: string;
  artist?: string | null;
  preview_url: string;
  token?: string;
  import_token?: string;
  width: number | null;
  height: number | null;
  rating: string | null;
  tags: string[];
  already_in_gallery: Gallery | null;
  already_decided?: "import" | "no_import" | null;
  existing_image_id: number | null;
  md5: string | null;
  can_import: boolean;
  import_score: number | null;
  import_std: number | null;
  rank: number | null;
  rank_std: number | null;
  recommendation: ImportCategory | null;
  score_mode?: ImportMode;
}

type ScanEvent =
  | { type: "meta"; score_mode: ImportMode; total_found?: number }
  | { type: "item"; item: UrlFeedItem }
  | { type: "progress"; scored: number; total: number }
  | { type: "warning" | "error"; error?: string; message?: string }
  | { type: "done"; next_cursor: string | null; has_more: boolean; total: number };

interface ImportResult {
  token: string;
  status: "imported" | "duplicate" | "error";
  gallery?: Gallery;
  image_id?: number;
  error?: string;
}

interface Operation {
  id: string;
  token: string;
  rating: string | null;
  decision: Decision;
  result?: ImportResult;
  error?: string;
}

interface Card {
  item: UrlFeedItem;
  position: number;
  thumb: HTMLButtonElement;
  visited: boolean;
}

const form = get("url-scan", "form");
const address = get("url-input", "input");
const historyList = get("url-history", "datalist");
const preset = get("url-preset", "select");
const submit = get("url-submit", "button");
const sort = get("url-sort", "select");
const filter = get("url-filter", "select");
const hideDecided = get("url-hide-decided", "input");
const more = get("url-more", "button");
const status = get("url-status");
const progress = get("url-progress", "progress");
const strip = get("url-strip");
const panel = get("url-stage");
const image = get("url-image", "a");
const stage = get("url-swipe");
const badge = get("url-badge");
const page = get("url-page", "a");
const accept = get("url-accept", "button");
const reject = get("url-reject", "button");
const skip = get("url-skip", "button");
const result = get("url-result");
const cards = new Map<string, Card>();
const previews = new Map<Card, { image: HTMLImageElement; loaded: boolean }>();
const operations = new Map<string, Operation>();
const queue: Operation[] = [];
const historyKey = "monlearner:url-feed:history";
const predictions = { recommended: "Рекомендовано", uncertain: "Сомнение", rejected: "Не рекомендовано" };
const score = new Intl.NumberFormat("ru", { maximumFractionDigits: 2, signDisplay: "exceptZero" });
const deviation = new Intl.NumberFormat("ru", { maximumFractionDigits: 2 });
const percent = new Intl.NumberFormat("ru", { style: "percent", maximumFractionDigits: 1 });
let running = 0;
let visible: Card[] = [];
let current: Card | undefined;
let scanning: AbortController | undefined;
let scannedUrl = "";
let nextCursor: string | null = null;
let autoLoadError = false;
let autoLoadedForCardId: string | null = null;
let loadedPreviewCardId: string | null = null;
let sourceOffset = 0;
let drag: { pointer: number; startX: number; startY: number } | undefined;

function webUrl(value: string) {
  const url = URL.parse(value);
  return url && (url.protocol === "https:" || url.protocol === "http:") && !url.username && !url.password;
}

function updateHistory(url?: string) {
  try {
    const stored: unknown = JSON.parse(localStorage.getItem(historyKey) ?? "[]");
    const recent = Array.isArray(stored) ? stored.filter(entry => typeof entry === "string" && webUrl(entry)) : [];
    const urls = [...new Set(url ? [url, ...recent] : recent)].slice(0, 10);
    historyList.replaceChildren(...urls.map(value => new Option(value, value)));
    if (url) localStorage.setItem(historyKey, JSON.stringify(urls));
  } catch {
    // Browsers may disable local storage.
  }
}

function scoreText(value?: number | null, std?: number | null, probability = false) {
  if (value == null) return "—";
  return (probability ? percent : score).format(value) +
    (std == null ? "" : ` ± ${(probability ? percent : deviation).format(std)}`);
}

function decided(item: UrlFeedItem) {
  return item.already_decided != null || operations.has(item.id);
}

function monbooruStatus(item: UrlFeedItem) {
  const operation = operations.get(item.id);
  const gallery = operation?.result?.gallery ?? item.already_in_gallery;
  const id = operation?.result?.image_id ?? item.existing_image_id;
  const label = operation?.error ? "Ошибка сохранения" : operation && !operation.result ? "В очереди"
    : operation ? (operation.decision === "accept" ? "import" : "no_import") : item.already_decided;
  return [gallery, id != null && `#${id}`, label].filter(Boolean).join(" · ") || "Нет в базе";
}

function createCard(item: UrlFeedItem, position: number): Card {
  const thumb = document.createElement("button");
  thumb.type = "button";
  thumb.className = "url-feed-thumb";
  thumb.dataset.recommendation = item.recommendation ?? "";
  thumb.title = `${item.title} · ${item.recommendation ? predictions[item.recommendation] : "Без прогноза"}`;
  const thumbnail = new Image();
  thumbnail.alt = item.title || item.id;
  thumbnail.loading = "lazy";
  thumbnail.decoding = "async";
  thumbnail.fetchPriority = "low";
  thumbnail.src = item.preview_url;
  thumb.append(thumbnail);
  const card = { item, position, thumb, visited: false };
  thumb.addEventListener("click", () => show(card));
  return card;
}

function preparePreviews(index: number) {
  // Keep the actual images ready even when the preview endpoint sends Cache-Control: no-store.
  const upcoming = index < 0 ? [] : visible.slice(index, index + 4);
  for (const [card, preview] of previews) {
    if (upcoming.includes(card)) continue;
    preview.image.removeAttribute("src");
    previews.delete(card);
  }
  for (const card of upcoming) {
    if (previews.has(card)) continue;
    const preview = { image: new Image(), loaded: false };
    preview.image.alt = card.item.title || card.item.id;
    preview.image.draggable = false;
    const setLoaded = (loaded: boolean) => {
      preview.loaded = loaded;
      if (current === card && previews.get(card) === preview) {
        showPreview(card);
        updateDecisionControls();
      }
    };
    preview.image.onload = () => setLoaded(true);
    preview.image.onerror = () => setLoaded(false);
    previews.set(card, preview);
    preview.image.src = card.item.preview_url;
  }
}

function showPreview(card?: Card) {
  const preview = card && previews.get(card);
  const loading = !!preview && !preview.image.complete;
  loadedPreviewCardId = card && preview?.loaded ? card.item.id : null;
  panel.setAttribute("aria-busy", String(loading));
  image.hidden = !preview?.loaded;
  get("url-placeholder").hidden = !image.hidden;
  if (preview && image.hidden) {
    get("url-prompt").textContent = loading ? "Загружаю изображение…" : "Превью недоступно. Откройте источник.";
  }
}

function updateDecisionControls() {
  const item = current?.item;
  accept.disabled = reject.disabled = !item || loadedPreviewCardId !== item.id ||
    item.can_import === false || !item.token || decided(item);
  skip.disabled = !item;
  stage.classList.toggle("url-feed-ready", !accept.disabled);
  if (accept.disabled) endDrag();
}

function show(card?: Card) {
  const index = card ? visible.indexOf(card) : -1;
  const changed = current !== card;
  if (changed) {
    endDrag();
    autoLoadedForCardId = null;
    loadedPreviewCardId = null;
    if (current) {
      current.thumb.removeAttribute("aria-current");
      previews.get(current)?.image.remove();
    }
    current = card;
    card?.thumb.setAttribute("aria-current", "true");
  }
  preparePreviews(index);
  const item = card?.item;
  get("url-meta").hidden = !item;
  if (!item) {
    get("url-prompt").textContent = scanning ? "Сканирую…" : !scannedUrl ? "Введите URL и нажмите «Сканировать»."
      : visible.length ? "Все карточки просмотрены. Выберите карточку внизу, чтобы вернуться."
      : "В этой выборке нет карточек.";
  }
  if (changed) {
    if (card) stage.prepend(previews.get(card)!.image);
    showPreview(card);
    get("url-name").textContent = item?.title || "";
    get("url-md5").textContent = item?.md5 || "";
    const url = item?.source_url;
    if (url && webUrl(url)) page.href = url;
    else page.removeAttribute("href");
    page.hidden = !page.hasAttribute("href");
    const prediction = get("url-prediction");
    prediction.textContent = item?.recommendation ? predictions[item.recommendation] : item ? "Без прогноза" : "—";
    prediction.dataset.recommendation = item?.recommendation ?? "";
    get("url-score").textContent = scoreText(item?.import_score, item?.import_std, item?.score_mode === "classification");
    get("url-rank").textContent = scoreText(item?.rank, item?.rank_std);
    get("url-rating").textContent = item?.rating || "—";
    get("url-resolution").textContent = item?.width && item.height ? `${item.width} × ${item.height} px` : "—";
    const tags = item?.tags ?? [];
    get("url-tags").hidden = !tags.length;
    get("url-tag-list").replaceChildren(...tags.map(tag => {
      const li = document.createElement("li");
      li.textContent = tag;
      return li;
    }));
  }
  get("url-count").textContent = card ? `${index + 1} / ${visible.length}` : "";
  get("url-monbooru").textContent = item ? monbooruStatus(item) : "—";
  const hint = get("url-hint");
  hint.textContent = item?.can_import === false ? "Оригинал недоступен" : item && !item.token ? "Импорт недоступен" : "";
  hint.hidden = !hint.textContent;
  updateDecisionControls();
  if (card) {
    const { thumb } = card;
    const left = thumb.offsetLeft - strip.scrollLeft;
    if (left < 0 || left + thumb.offsetWidth > strip.clientWidth) {
      strip.scrollLeft = thumb.offsetLeft - (strip.clientWidth - thumb.offsetWidth) / 2;
    }
  }
  pagination();
}

function render(reset = false) {
  visible = [...cards.values()].filter(({ item }) =>
    (filter.value === "all" || item.recommendation === filter.value) && (!hideDecided.checked || !decided(item)));
  const key = sort.value;
  visible.sort((a, b) => {
    const difference = key === "rank" || key === "import_score"
      ? (b.item[key] ?? -Infinity) - (a.item[key] ?? -Infinity) : 0;
    return difference || a.position - b.position;
  });
  // Move only changed nodes so streaming updates preserve focus and loaded thumbnails.
  let before = strip.firstElementChild;
  for (const { thumb } of visible) {
    if (before === thumb) before = before.nextElementSibling;
    else strip.insertBefore(thumb, before);
  }
  while (before) {
    const next = before.nextElementSibling;
    before.remove();
    before = next;
  }
  strip.hidden = !visible.length;
  if (reset) for (const card of visible) card.visited = false;
  show(!reset && current && visible.includes(current) ? current : visible.find(card => !card.visited));
}

function advance() {
  if (!current) return;
  current.visited = true;
  const next = visible.slice(visible.indexOf(current) + 1).find(card => !card.visited) ??
    visible.find(card => !card.visited);
  if (hideDecided.checked && decided(current.item)) {
    current.thumb.remove();
    visible.splice(visible.indexOf(current), 1);
    strip.hidden = !visible.length;
  }
  show(next);
}

function renderQueue() {
  get("url-queue").textContent = `Решения в очереди · ${queue.length + running}`;
  const failures = get("url-failures");
  failures.replaceChildren();
  for (const op of operations.values()) {
    if (!op.error) continue;
    const line = document.createElement("p");
    const retry = document.createElement("button");
    retry.type = "button";
    retry.textContent = "Повторить";
    retry.disabled = isSfw() && op.rating !== "general";
    retry.addEventListener("click", () => {
      if (!op.error || isEnablingSfw() || (isSfw() && op.rating !== "general")) return;
      op.error = undefined;
      op.token = cards.get(op.id)?.item.token ?? op.token;
      queue.push(op);
      pumpQueue();
    });
    const dismiss = document.createElement("button");
    dismiss.type = "button";
    dismiss.textContent = "Скрыть";
    dismiss.addEventListener("click", () => {
      if (!op.error || operations.get(op.id) !== op) return;
      operations.delete(op.id);
      if (result.dataset.failedId === op.id) {
        result.textContent = "";
        delete result.dataset.failedId;
      }
      renderQueue();
      render();
    });
    const target = op.decision === "accept" ? "default" : "streaming";
    line.append(`${op.id} → ${target} · ${op.error} `, retry, " ", dismiss);
    failures.append(line);
  }
  if (current) get("url-monbooru").textContent = monbooruStatus(current.item);
}

async function submitDecision(op: Operation) {
  const { token, decision } = op;
  try {
    if (isEnablingSfw() || (isSfw() && op.rating !== "general")) {
      throw new Error("Отправка остановлена из-за смены режима SFW.");
    }
    const { results } = await json<{ results: ImportResult[] }>("/api/url-feed/import", { tokens: [token], decision });
    const row = results.find(entry => entry.token === token);
    if (row?.status !== "imported" && row?.status !== "duplicate") {
      throw new Error(row?.error || "Сервер не подтвердил решение.");
    }
    op.result = row;
    const gallery = row.gallery ?? (decision === "accept" ? "default" : "streaming");
    delete result.dataset.failedId;
    result.textContent = `${op.id} · ${row.status === "duplicate" ? "Уже в базе" : "Сохранено"} · ${gallery}`;
  } catch (error) {
    op.error = errorMessage(error) || "Не удалось сохранить решение.";
    result.dataset.failedId = op.id;
    result.textContent = `${op.id} · Ошибка сохранения`;
  }
}

function pumpQueue() {
  while (running < 2 && queue.length) {
    running++;
    void submitDecision(queue.shift()!).finally(() => {
      running--;
      pumpQueue();
    });
  }
  renderQueue();
}

function decide(decision: Decision) {
  const item = current?.item;
  if (!item?.token || accept.disabled || isEnablingSfw() || decided(item)) return;
  const op = { id: item.id, token: item.token, rating: item.rating, decision };
  operations.set(item.id, op);
  queue.push(op);
  advance();
  pumpQueue();
}

guardDraft(() => running + queue.length > 0 || [...operations.values()].some(op => op.error));
accept.addEventListener("click", () => decide("accept"));
reject.addEventListener("click", () => decide("reject"));
skip.addEventListener("click", advance);
document.addEventListener("keydown", event => {
  if (!current || event.defaultPrevented || event.isComposing || event.ctrlKey || event.metaKey || event.altKey ||
      (event.target instanceof Element && event.target.closest("input, textarea, select, [contenteditable]")) ||
      document.querySelector("dialog[open]")) return;
  const space = event.code === "Space" || event.key === " ";
  if (space && event.target instanceof Element && event.target.closest('button, a, summary, [role="button"]')) return;
  const action = event.key === "ArrowRight" || event.key === "1" ? accept
    : event.key === "ArrowLeft" || event.key === "2" ? reject
    : event.key === "ArrowDown" || space ? skip : null;
  if (!action) return;
  event.preventDefault();
  if (!event.repeat) action.click();
});

const swipeThreshold = 80;
function horizontalOffset(event: PointerEvent, origin: NonNullable<typeof drag>) {
  const dx = event.clientX - origin.startX;
  const dy = event.clientY - origin.startY;
  return Math.abs(dx) > Math.abs(dy) * 1.25 ? dx : 0;
}

function endDrag() {
  if (!drag) return;
  const { pointer } = drag;
  drag = undefined;
  if (stage.hasPointerCapture(pointer)) stage.releasePointerCapture(pointer);
  stage.classList.remove("url-feed-dragging");
  stage.style.removeProperty("--url-drag");
  badge.hidden = true;
}

stage.addEventListener("pointerdown", event => {
  if (!event.isPrimary || event.button !== 0 || drag || accept.disabled || isEnablingSfw()) return;
  stage.setPointerCapture(event.pointerId);
  drag = { pointer: event.pointerId, startX: event.clientX, startY: event.clientY };
  stage.classList.add("url-feed-dragging");
});
stage.addEventListener("pointermove", event => {
  if (drag?.pointer !== event.pointerId) return;
  const dx = horizontalOffset(event, drag);
  stage.style.setProperty("--url-drag", `${dx}px`);
  badge.hidden = Math.abs(dx) < swipeThreshold;
  badge.dataset.recommendation = dx > 0 ? "recommended" : "rejected";
  badge.textContent = dx > 0 ? "В default · import" : "В streaming · no_import";
});
stage.addEventListener("pointerup", event => {
  if (drag?.pointer !== event.pointerId) return;
  const dx = horizontalOffset(event, drag);
  endDrag();
  if (Math.abs(dx) >= swipeThreshold) decide(dx > 0 ? "accept" : "reject");
});
for (const name of ["pointercancel", "lostpointercapture"] as const) {
  stage.addEventListener(name, event => {
    if (drag?.pointer === event.pointerId) endDrag();
  });
}

function pagination() {
  const matches = address.value.trim() === scannedUrl;
  more.hidden = !nextCursor || !matches;
  more.disabled = !!scanning;
  const ahead = current ? visible.length - visible.indexOf(current) - 1 : 0;
  // An empty selection also gets just one automatic page, even if the filter matches nothing.
  const currentCardKey = current?.item.id ?? "";
  if (!scanning && nextCursor && matches && !autoLoadError && ahead <= 5 && autoLoadedForCardId !== currentCardKey) {
    autoLoadedForCardId = currentCardKey;
    void scan(nextCursor);
  }
}

function scanControls() {
  address.readOnly = preset.disabled = !!scanning;
  get("url-progress-wrap").hidden = !scanning;
  setActionLabel(submit, scanning ? "Остановить" : "Сканировать");
}

async function scan(cursor: string | null) {
  if (scanning || isEnablingSfw()) return;
  const url = address.value.trim();
  if (cursor != null && url !== scannedUrl) return;
  if (!webUrl(url)) {
    address.setCustomValidity("Введите адрес HTTP или HTTPS без логина и пароля.");
    address.reportValidity();
    return;
  }
  const controller = scanning = new AbortController();
  const { signal } = controller;
  autoLoadError = false;
  if (cursor == null) {
    autoLoadedForCardId = null;
    scannedUrl = url;
    nextCursor = null;
    sourceOffset = 0;
    cards.clear();
    render();
  }
  const limit = 40;
  progress.max = limit;
  progress.value = 0;
  status.dataset.error = "false";
  status.textContent = "Сканирую…";
  scanControls();
  pagination();
  let mode: ImportMode | undefined;
  let received = 0;
  let pageSpan = 0;
  let completed = false;
  let frame = 0;
  let warning = "";
  try {
    const response = await request("/api/url-feed/scan", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ url, cursor, limit, pages: 1, sfw: isSfw() }),
      signal,
    });
    signal.throwIfAborted();
    updateHistory(url);
    await readJsonLines<ScanEvent>(response, signal, event => {
      if (event.type === "error") throw new Error(event.error || event.message || "Ошибка сканирования.");
      if (event.type === "warning") warning = event.message || event.error || "";
      if (event.type === "meta") {
        mode = event.score_mode;
        if (event.total_found) progress.max = event.total_found;
      }
      if (event.type === "progress") {
        if (event.total) progress.max = event.total;
        progress.value = Math.max(progress.value, event.scored);
      }
      if (event.type === "item") {
        const { item } = event;
        const index = item.source_index ?? received;
        pageSpan = Math.max(pageSpan, index + 1);
        progress.value = Math.max(progress.value, ++received);
        if ((!isSfw() || item.rating === "general") && !cards.has(item.id)) {
          // Older gallery-only endpoints ignore decision and default to accepting the post.
          if ("already_decided" in item) item.token ??= item.import_token;
          item.source_url ??= item.post_url;
          item.title ||= item.artist || item.id;
          item.score_mode ??= mode;
          cards.set(item.id, createCard(item, sourceOffset + index));
          if (!frame) frame = requestAnimationFrame(() => { frame = 0; render(); });
        }
      }
      if (event.type === "done") {
        completed = true;
        nextCursor = !event.has_more || event.next_cursor === cursor ? null : event.next_cursor;
      }
      status.textContent = warning || `Сканирую… Обработано ${progress.value} из ${progress.max}`;
    });
    signal.throwIfAborted();
    if (!completed) throw new Error("Поток прервался до конца сканирования.");
    sourceOffset += pageSpan;
    status.textContent = warning || (cards.size ? `Загружено · ${cards.size}` : "Изображений не найдено.");
  } catch (error) {
    if (!signal.aborted) {
      autoLoadError = true;
      status.dataset.error = "true";
      status.textContent = errorMessage(error);
    }
  } finally {
    cancelAnimationFrame(frame);
    if (scanning === controller) {
      scanning = undefined;
      scanControls();
      render();
    }
  }
}

function stopScan() {
  scanning?.abort();
  scanning = undefined;
  autoLoadError = true;
  scanControls();
}

form.addEventListener("submit", event => {
  event.preventDefault();
  if (scanning) {
    stopScan();
    status.textContent = "Сканирование остановлено.";
    render();
  } else void scan(null);
});
address.addEventListener("input", () => {
  address.setCustomValidity("");
  pagination();
});
preset.addEventListener("change", () => {
  if (!preset.value) return;
  address.value = preset.value;
  preset.value = "";
  address.dispatchEvent(new Event("input"));
  address.focus();
});
more.addEventListener("click", () => {
  autoLoadedForCardId = null;
  if (nextCursor) void scan(nextCursor);
});
for (const control of [sort, filter, hideDecided]) control.addEventListener("change", () => render(true));
onSfwChange(sfw => {
  if (!scannedUrl) return;
  stopScan();
  endDrag();
  nextCursor = null;
  if (sfw) {
    for (const [id, { thumb, item }] of cards) {
      if (item.rating === "general") continue;
      thumb.querySelector("img")?.removeAttribute("src");
      thumb.remove();
      cards.delete(id);
    }
  }
  status.dataset.error = "false";
  status.textContent = "Режим SFW изменился. Для обновления ленты повторите сканирование.";
  render();
  renderQueue();
});
page.textContent = "Открыть источник ↗";
updateHistory();
