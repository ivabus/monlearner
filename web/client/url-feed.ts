import { json, readJsonLines, request } from "./api.js";
import type { ImportCategory, ImportMode } from "./contracts.js";
import { errorMessage, get } from "./dom.js";
import { isEnablingSfw, isSfw, onSfwChange, setActionLabel } from "./ui.js";

type Gallery = "default" | "streaming";

interface UrlFeedItem {
  id: string;
  source_index?: number;
  source: string;
  source_id: string;
  post_url: string;
  width: number | null;
  height: number | null;
  rating: string | null;
  artist: string | null;
  tags: string[];
  already_in_gallery: Gallery | null;
  existing_id?: number | null;
  existing_image_id?: number | null;
  md5?: string | null;
  can_import?: boolean;
  import_score: number | null;
  import_std: number | null;
  rank: number | null;
  rank_std: number | null;
  recommendation: ImportCategory | null;
  score_mode: ImportMode | null;
  import_token: string;
}

interface ScanEvent {
  type: "meta" | "item" | "progress" | "done" | "error";
  item?: UrlFeedItem;
  total?: number;
  total_found?: number;
  scored?: number;
  next_cursor?: string | null;
  has_more?: boolean;
  error?: string;
  message?: string;
}

type ImportResult =
  | { token: string; status: "imported" | "duplicate"; gallery: Gallery; image_id: number; md5?: string }
  | { token: string; status: "error"; error: string };

interface Card {
  item: UrlFeedItem;
  position: number;
  node: HTMLElement;
  checkbox: HTMLInputElement;
  status: HTMLElement;
}

const form = get("url-scan", "form");
const address = get("url-input", "input");
const historyList = get("url-history", "datalist");
const pages = get("url-pages", "select");
const submit = get("url-submit", "button");
const sort = get("url-sort", "select");
const filter = get("url-filter", "select");
const hideExisting = get("url-hide-existing", "input");
const gallery = get("url-gallery", "select");
const select = get("url-select", "button");
const clear = get("url-clear", "button");
const importButton = get("url-import", "button");
const more = get("url-more", "button");
const sentinel = get("url-sentinel");
const status = get("url-status");
const result = get("url-result");
const count = get("url-count");
const progress = get("url-progress", "progress");
const progressWrap = get("url-progress-wrap");
const importProgress = get("url-import-progress", "progress");
const importProgressWrap = get("url-import-progress-wrap");
const grid = get("url-cards");
const template = get("url-card", "template");
const cards = new Map<string, Card>();
const historyKey = "monlearner:url-feed:history";
const predictions = { recommended: "Рекомендовано", uncertain: "Сомнительно", rejected: "Не рекомендовано" };
const score = new Intl.NumberFormat("ru", { maximumFractionDigits: 2, signDisplay: "exceptZero" });
const percent = new Intl.NumberFormat("ru", { style: "percent", maximumFractionDigits: 1 });
let scanning: AbortController | undefined;
let importing = false;
let scannedUrl = "";
let nextCursor: string | null = null;
let autoLoadError = false;
let sourceOffset = 0;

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

function createCard(item: UrlFeedItem, position: number): Card {
  const node = template.content.firstElementChild!.cloneNode(true) as HTMLElement;
  const checkbox = node.querySelector("input")!;
  const status = node.querySelector("p")!;
  const name = node.querySelector("strong")!;
  const image = node.querySelector("img")!;
  const link = node.querySelector("a")!;
  const prediction = node.querySelector<HTMLElement>("[data-recommendation]")!;
  name.textContent = item.artist || (item.source_id ? `${item.source} #${item.source_id}` : item.source);
  name.title = name.textContent;
  image.title = item.tags?.join(" ") ?? "";
  if (item.import_token) image.src = `/api/url-feed/preview?token=${encodeURIComponent(item.import_token)}`;
  if (webUrl(item.post_url)) link.href = item.post_url;
  else link.hidden = true;
  prediction.dataset.recommendation = item.recommendation ?? "";
  prediction.textContent = item.recommendation ? predictions[item.recommendation] : "Без прогноза";
  const format = item.score_mode === "classification" ? percent : score;
  const rank = item.rank == null ? "—" : score.format(item.rank);
  const value = item.import_score == null ? "—" : format.format(item.import_score);
  const scores = node.querySelector<HTMLElement>("[data-scores]")!;
  scores.textContent = `Rank ${rank} · Import ${value}`;
  scores.title = [item.rank_std != null && `Rank ±${item.rank_std.toFixed(2)}`,
    item.import_std != null && `Import ±${item.import_std.toFixed(2)}`].filter(Boolean).join(" · ");
  node.querySelector("footer span")!.textContent = [
    item.width && item.height && `${item.width} × ${item.height}`, item.rating,
  ].filter(Boolean).join(" · ");
  if (item.can_import === false) status.textContent = "Оригинал недоступен";
  else if (item.already_in_gallery) status.textContent = `Уже в базе · ${item.already_in_gallery}`;
  else if (!item.import_token) status.textContent = "Импорт недоступен";
  return { item, position, node, checkbox, status };
}

function controls() {
  let visible = 0, selected = 0, recommended = 0;
  for (const { item, node, checkbox } of cards.values()) {
    const matches = filter.value === "all" || item.recommendation === "recommended" ||
      (filter.value === "uncertain" && item.recommendation === "uncertain");
    const inTarget = item.already_in_gallery === gallery.value;
    node.hidden = !matches || (hideExisting.checked && inTarget);
    const unavailable = node.hidden || inTarget || item.can_import === false || !item.import_token;
    if (unavailable) checkbox.checked = false;
    checkbox.disabled = unavailable || importing;
    if (!node.hidden) visible++;
    if (checkbox.checked) selected++;
    else if (!unavailable && item.recommendation === "recommended") recommended++;
  }
  count.textContent = cards.size ? `Показано ${visible} из ${cards.size}` : "";
  select.disabled = importing || !recommended;
  clear.disabled = importing || !selected;
  importButton.disabled = importing || !selected;
  setActionLabel(importButton, importing ? "Импортирую…" : `Импортировать выбранные (${selected})`);
  gallery.disabled = filter.disabled = hideExisting.disabled = importing;
  address.readOnly = !!scanning || importing;
  pages.disabled = !!scanning || importing;
  submit.disabled = importing && !scanning;
  setActionLabel(submit, scanning ? "Стоп" : "Сканировать");
  more.hidden = !nextCursor || address.value.trim() !== scannedUrl;
  more.disabled = !!scanning || importing;
  if (more.hidden || more.disabled || autoLoadError) observer?.unobserve(sentinel);
  else observer?.observe(sentinel);
  progressWrap.hidden = !scanning;
  importProgressWrap.hidden = !importing;
}

function render() {
  const ordered = [...cards.values()];
  const key = sort.value;
  if (key === "rank" || key === "import_score") {
    ordered.sort((a, b) => (b.item[key] ?? -Infinity) - (a.item[key] ?? -Infinity));
  } else ordered.sort((a, b) => a.position - b.position);
  // Keep existing previews and keyboard focus in place as new cards arrive.
  let before = grid.firstElementChild;
  for (const { node } of ordered) {
    if (node !== before) grid.insertBefore(node, before);
    else before = before.nextElementSibling;
  }
  controls();
}

async function scan(cursor: string | null) {
  if (scanning || importing || isEnablingSfw()) return;
  const url = address.value.trim();
  if (cursor != null && url !== scannedUrl) return;
  if (!webUrl(url)) {
    address.setCustomValidity("Введите адрес HTTP или HTTPS без логина и пароля.");
    address.reportValidity();
    return;
  }
  if (cursor == null) {
    scannedUrl = url;
    nextCursor = null;
    sourceOffset = 0;
    cards.clear();
    grid.replaceChildren();
    result.textContent = "";
  }
  autoLoadError = false;
  const controller = scanning = new AbortController();
  const { signal } = controller;
  const limit = 40;
  const pageCount = Number(pages.value);
  progress.max = limit * pageCount;
  progress.value = 0;
  status.dataset.error = "false";
  status.textContent = "Сканирую…";
  controls();
  let received = 0;
  let pageSpan = 0;
  let completed = false;
  let frame = 0;
  try {
    const response = await request("/api/url-feed/scan", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ url, cursor, limit, pages: pageCount, sfw: isSfw() }),
      signal,
    });
    signal.throwIfAborted();
    updateHistory(url);
    await readJsonLines<ScanEvent>(response, signal, event => {
      const { type } = event;
      if (type === "error") throw new Error(event.error || event.message || "Ошибка сканирования.");
      const total = event.total ?? event.total_found;
      if (total && total > 0) progress.max = total;
      if (type === "item" && event.item) {
        const item = event.item;
        const index = item.source_index ?? received;
        pageSpan = Math.max(pageSpan, index + 1);
        received++;
        if ((!isSfw() || item.rating === "general") && !cards.has(item.id)) {
          cards.set(item.id, createCard(item, sourceOffset + index));
          if (!frame) frame = requestAnimationFrame(() => { frame = 0; render(); });
        }
      }
      if (type === "done") {
        completed = true;
        nextCursor = event.has_more === false || event.next_cursor === cursor ? null : event.next_cursor ?? null;
      }
      progress.value = Math.max(progress.value, received, event.scored ?? 0);
      status.textContent = `Сканирую… Обработано ${progress.value} из ${progress.max}`;
    });
    signal.throwIfAborted();
    if (!completed) throw new Error("Поток прервался до конца сканирования.");
    sourceOffset += pageSpan;
    status.textContent = cards.size ? "Сканирование завершено." : "Изображений не найдено.";
  } catch (error) {
    autoLoadError = true;
    if (!signal.aborted) {
      status.dataset.error = "true";
      status.textContent = errorMessage(error);
    }
  } finally {
    cancelAnimationFrame(frame);
    if (scanning === controller) {
      scanning = undefined;
      render();
    }
  }
}

async function importSelected() {
  if (importing || isEnablingSfw()) return;
  const selected = [...cards.values()].filter(card => card.checkbox.checked);
  if (!selected.length) return;
  importing = true;
  importProgress.max = selected.length;
  importProgress.value = 0;
  result.textContent = `Импортирую 0 из ${selected.length}…`;
  result.dataset.error = "false";
  controls();
  const target = gallery.value as Gallery;
  const batchSize = 5;
  let imported = 0, duplicates = 0, errors = 0;
  const summary = () => `Импортировано ${imported} · Уже в базе ${duplicates} · Ошибок ${errors}`;
  try {
    for (let i = 0; i < selected.length; i += batchSize) {
      if (isEnablingSfw()) throw new Error("Импорт приостановлен из-за смены режима SFW.");
      // SFW may have removed cards while the previous batch was in flight.
      const batch = selected.slice(i, i + batchSize).filter(card => cards.has(card.item.id));
      if (!batch.length) continue;
      const tokens = batch.map(card => card.item.import_token);
      const { results } = await json<{ results: ImportResult[] }>("/api/url-feed/import", { tokens, gallery: target });
      const byToken = new Map(results.map(row => [row.token, row]));
      for (const card of batch) {
        const row = byToken.get(card.item.import_token);
        const success = (row?.status === "imported" || row?.status === "duplicate") && row.image_id != null;
        card.status.dataset.error = String(!success);
        if (success) {
          card.item.already_in_gallery = row.gallery;
          card.item.existing_id = row.image_id;
          if ("existing_image_id" in card.item) card.item.existing_image_id = row.image_id;
          if (row.md5 != null) card.item.md5 = row.md5;
          if (row.status === "imported") imported++;
          else duplicates++;
          const label = row.status === "imported" ? "Импортировано" : "Уже в базе";
          card.status.textContent = `${label} · ${card.item.already_in_gallery}`;
        } else {
          errors++;
          card.status.textContent = row?.status === "error" ? row.error : "Не удалось импортировать.";
        }
      }
      result.dataset.error = String(errors > 0);
      importProgress.value = imported + duplicates + errors;
      result.textContent = `${importProgress.value} из ${selected.length} · ${summary()}`;
      controls();
    }
  } catch (error) {
    result.dataset.error = "true";
    result.textContent = `${summary()}. ${errorMessage(error)}`;
  } finally {
    importing = false;
    controls();
  }
}

form.addEventListener("submit", event => {
  event.preventDefault();
  if (scanning) {
    scanning.abort();
    status.textContent = "Сканирование остановлено.";
  } else void scan(null);
});
address.addEventListener("input", () => {
  address.setCustomValidity("");
  if (address.value.trim() !== scannedUrl) nextCursor = null;
  controls();
});
const observer = typeof IntersectionObserver === "undefined" ? null : new IntersectionObserver(entries => {
  if (entries.some(entry => entry.isIntersecting) && !autoLoadError && nextCursor) void scan(nextCursor);
}, { rootMargin: "0px 0px 240px" });
more.addEventListener("click", () => {
  if (nextCursor) void scan(nextCursor);
});
gallery.addEventListener("change", controls);
sort.addEventListener("change", render);
filter.addEventListener("change", controls);
hideExisting.addEventListener("change", controls);
grid.addEventListener("change", controls);
select.addEventListener("click", () => {
  for (const { item, checkbox } of cards.values()) {
    if (!checkbox.disabled && item.recommendation === "recommended") checkbox.checked = true;
  }
  controls();
});
clear.addEventListener("click", () => {
  for (const { checkbox } of cards.values()) checkbox.checked = false;
  controls();
});
importButton.addEventListener("click", () => void importSelected());
onSfwChange(sfw => {
  if (!scannedUrl) return;
  scanning?.abort();
  nextCursor = null;
  if (sfw) {
    for (const [id, { node, item }] of cards) {
      if (item.rating !== "general") {
        node.remove();
        cards.delete(id);
      }
    }
  }
  status.dataset.error = "false";
  status.textContent = "Режим SFW изменился. Для обновления ленты повторите сканирование.";
  render();
});
updateHistory();
controls();
