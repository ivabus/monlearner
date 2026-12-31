import type { Axes, Axis, ImageKey, ImageSize, ModelConfig, Point, Rating, RatingCount, ReviewAxis, SimilarData, SimilarDistance, SimilarPair, SimilarRating, SimilarRecommendation, SimilarRecommendationData } from "./contracts.js";
import { get, errorMessage } from "./dom.js";
import { HttpError, json, request } from "./api.js";
import { guardDraft, onSfwChange, setActionLabel } from "./ui.js";

const format = new Intl.NumberFormat("ru", { maximumFractionDigits: 2 });
const percent = new Intl.NumberFormat("ru", { style: "percent", maximumFractionDigits: 2 });
const filter = get("similar-filter", "form");
const results = get("similar-results");
const status = get("similar-status");
const saved = get("similar-saved");
const warning = get("similar-warning");
const submit = get("similar-submit", "button");
const pagination = get("similar-pagination");
const previous = get("similar-prev", "button");
const next = get("similar-next", "button");
const undo = get("similar-undo", "button");
const skipConflict = document.createElement("button");
skipConflict.type = "button";
skipConflict.textContent = "Пропустить конфликт";
skipConflict.hidden = true;
undo.after(skipConflict);
let conflict: UndoOperation | undefined;
const mode = get("similar-mode", "select");
const metric = get("similar-metric", "select");
const hint = get("similar-hint");
const xyHint = hint.textContent;
const undoStorageKey = "monlearner:similar-undo";
const removedRatings = readUndo();
const drafts = new Map<string, { x: string; y: string; previous: Point }>();
const imageKey = (entry: ImageKey) => `${entry.image_id}/${entry.md5}`;
const ratingName = (entry: Pick<Rating, "image_id" | "name">) => entry.name ?? `monbooru #${entry.image_id}`;
let writing = false;
let reloadAfterWrite = false;
let loadRequest: { controller: AbortController; requested: URLSearchParams } | null = null;
const discard = guardDraft(() => drafts.size > 0 || writing);
let applied = new URLSearchParams();
let page = 1;
let pages = 1;
let cards: PairCard[] = [];
let labelDisplays: { entry: SimilarRecommendation; output: HTMLElement }[] = [];
let labelConfirmation: { button: HTMLButtonElement; panel: HTMLElement; label: string } | null = null;
const labelEffects = {
  reject: "Обе картинки получат no_import.",
  import: "Обе картинки получат import.",
  "keep-left": "Левая картинка получит import, правая — no_import.",
  "keep-right": "Правая картинка получит import, левая — no_import.",
};
const labelKey = (entry: SimilarRecommendation) => `${entry.gallery}/${imageKey(entry)}`;
const previewTargets = new Map<Element, { thumbnail: HTMLImageElement; original: string }>();
const nearbyPreviews = new Set<Element>();
const loadingPreviews = new Set<HTMLImageElement>();
const originalObserver = new IntersectionObserver(entries => {
  for (const { target, isIntersecting } of entries) {
    if (isIntersecting) nearbyPreviews.add(target);
    else nearbyPreviews.delete(target);
  }
  loadNearbyOriginals();
}, { rootMargin: "80px" });

type ReviewRating = SimilarRating & { removed?: boolean };
type UpdatedRating = Rating & { removed?: boolean };

interface RatingForm {
  entry: ReviewRating;
  form: HTMLFormElement;
  inputs: Record<Axis, HTMLInputElement>;
  fields: HTMLFieldSetElement;
  score: HTMLElement;
}

interface RemovalInfo {
  affected_count?: number;
  affected_revision?: string;
}

interface PairCard extends RemovalInfo {
  row: HTMLElement;
  axes: Axes;
  smaller: SimilarPair["smaller"];
  gap: HTMLElement;
  message: HTMLElement;
  saveBoth: HTMLButtonElement;
  remove: HTMLButtonElement;
  saveRemove: HTMLButtonElement;
  images: RatingForm[];
}

interface UndoOperation {
  removed: Rating;
  aliases?: Rating[];
  kept?: ImageKey & { name?: string; previous: Point; current: Point };
}

function sizeLabel(size: ImageSize | null) {
  if (!size) return "";
  const { width, height, file_size: bytes } = size;
  const dimensions = `${format.format(width)} × ${format.format(height)}`;
  if (bytes === null) return dimensions;
  const [unit, factor] = bytes >= 1024 ** 2 ? (["МиБ", 1024 ** 2] as const) : (["КиБ", 1024] as const);
  return `${dimensions} · ${format.format(bytes / factor)} ${unit}`;
}

function renderImage(figure: HTMLElement, entry: SimilarRating | SimilarRecommendation, smaller = false) {
  const name = "gallery" in entry ? `${entry.gallery} #${entry.image_id}` : ratingName(entry);
  const link = figure.querySelector("a")!;
  const image = figure.querySelector("img")!;
  const key = `${entry.image_id}/${entry.md5}`;
  const gallery = "gallery" in entry ? `?gallery=${encodeURIComponent(entry.gallery)}` : "";
  const original = `/api/similar/original/${key}${gallery}`;
  link.href = "gallery" in entry ? entry.page : original;
  link.setAttribute("aria-label", `Открыть ${name} в новой вкладке`);
  image.onerror = () => {
    image.hidden = true;
    figure.querySelector<HTMLElement>(".similar-image span")!.hidden = false;
  };
  image.src = "gallery" in entry
    ? `/api/import-outliers/thumbnail/${key}${gallery}`
    : `/api/map/thumbnail/${key}`;
  if (!("gallery" in entry) || applied.get("metric") !== "embedding") {
    previewTargets.set(link, { thumbnail: image, original });
    originalObserver.observe(link);
  }
  figure.querySelector(".similar-name")!.textContent = name;
  const size = figure.querySelector(".similar-size")!;
  size.textContent = "size" in entry ? sizeLabel(entry.size) : "";
  if (smaller) {
    const mark = document.createElement("strong");
    mark.textContent = "Меньшая";
    size.append(" · ", mark);
  }
}

function loadNearbyOriginals() {
  for (const link of nearbyPreviews) {
    if (loadingPreviews.size >= 2) break;
    nearbyPreviews.delete(link);
    originalObserver.unobserve(link);
    const preview = previewTargets.get(link);
    previewTargets.delete(link);
    if (!preview || !link.isConnected) continue;
    const image = new Image();
    image.alt = preview.thumbnail.alt;
    image.decoding = "async";
    image.fetchPriority = "low";
    loadingPreviews.add(image);
    image.src = preview.original;
    void image.decode().then(() => {
      if (!loadingPreviews.has(image) || !link.isConnected) return;
      preview.thumbnail.replaceWith(image);
      link.querySelector<HTMLElement>("span")!.hidden = true;
    }).catch(() => {
      // The thumbnail remains visible when the browser cannot open the original.
    }).finally(() => {
      if (loadingPreviews.delete(image)) loadNearbyOriginals();
    });
  }
}

function resetOriginals() {
  originalObserver.disconnect();
  nearbyPreviews.clear();
  previewTargets.clear();
  for (const image of loadingPreviews) image.removeAttribute("src");
  loadingPreviews.clear();
}

function showLabel(entry: SimilarRecommendation, output: HTMLElement) {
  output.dataset.recommendation = entry.label ? "recommended" : "rejected";
  output.textContent = entry.label ? "Метка · одобрено к импорту" : "Метка · отклонено";
}

function clearLabelConfirmation(restoreFocus = false) {
  if (!labelConfirmation) return;
  const { button, panel, label } = labelConfirmation;
  panel.hidden = true;
  delete button.dataset.confirming;
  setActionLabel(button, label);
  if (restoreFocus) button.focus({ preventScroll: true });
  labelConfirmation = null;
}

function bindLabelActions(footer: HTMLElement, entries: readonly [SimilarRecommendation, SimilarRecommendation]) {
  const panel = footer.querySelector<HTMLElement>("[data-pair-confirmation]")!;
  const effects = footer.querySelector<HTMLElement>("[data-pair-effects]")!;
  const message = footer.querySelector<HTMLElement>("[data-pair-status]")!;
  footer.querySelector("[data-pair-cancel]")!.addEventListener("click", () => clearLabelConfirmation(true));
  footer.addEventListener("keydown", event => {
    if (event.repeat && (event.key === "Enter" || event.key === " ")) event.preventDefault();
  });
  for (const button of footer.querySelectorAll<HTMLButtonElement>("[data-label-action]")) {
    button.addEventListener("click", async () => {
      if (submit.disabled) return;
      const action = button.dataset.labelAction as keyof typeof labelEffects;
      if (labelConfirmation?.button !== button) {
        clearLabelConfirmation();
        labelConfirmation = { button, panel, label: button.textContent ?? "" };
        effects.textContent = labelEffects[action];
        button.dataset.confirming = "";
        setActionLabel(button, "Подтвердить");
        panel.hidden = false;
        return;
      }
      clearLabelConfirmation();
      const result = await changeRating<{ entries: SimilarRecommendation[] }>(
        message, "/api/similar/recommendation-labels", { entries, action }, "Сохраняю метки пары…",
      );
      if (!result) return;
      const labels = new Map(result.entries.map(entry => [labelKey(entry), entry.label]));
      for (const { entry, output } of labelDisplays) {
        const label = labels.get(labelKey(entry));
        if (label !== undefined) {
          entry.label = label;
          showLabel(entry, output);
        }
      }
      message.textContent = "Метки пары сохранены.";
    });
  }
}

function renderDistance(row: HTMLElement, pair: SimilarDistance) {
  const embedding = pair.similarity !== undefined;
  row.querySelector<HTMLElement>("[data-phash-distance]")!.hidden = embedding;
  row.querySelector<HTMLElement>("[data-embedding-distance]")!.hidden = !embedding;
  if (embedding) row.querySelector("[data-similarity]")!.textContent = percent.format(pair.similarity);
  else row.querySelector("[data-bits]")!.textContent = format.format(pair.bits);
}

function renderRecommendationPairs(pairs: SimilarRecommendationData["pairs"]) {
  const template = get("similar-pair", "template");
  const figureTemplate = get("similar-figure", "template");
  const actionsTemplate = get("similar-recommendation-actions", "template");
  cards = [];
  results.replaceChildren(...pairs.map(pair => {
    const row = template.content.firstElementChild!.cloneNode(true) as HTMLElement;
    row.querySelector("[data-gap]")!.parentElement!.remove();
    renderDistance(row, pair);
    row.querySelector(".similar-pair-footer")!.remove();
    const entries = [pair.left, pair.right] as const;
    for (const entry of entries) {
      const figure = figureTemplate.content.firstElementChild!.cloneNode(true) as HTMLElement;
      renderImage(figure, entry);
      figure.querySelector("form")!.remove();
      figure.querySelector(".similar-size")!.remove();
      const label = figure.querySelector<HTMLElement>(".similar-score")!;
      showLabel(entry, label);
      labelDisplays.push({ entry, output: label });
      row.querySelector(".similar-images")!.append(figure);
    }
    const footer = actionsTemplate.content.firstElementChild!.cloneNode(true) as HTMLElement;
    bindLabelActions(footer, entries);
    row.append(footer);
    return row;
  }));
}

function renderPairs(pairs: (SimilarPair & RemovalInfo)[], axes: Axes) {
  const template = get("similar-pair", "template");
  const figureTemplate = get("similar-figure", "template");
  cards = pairs.map(pair => {
    const row = template.content.firstElementChild!.cloneNode(true) as HTMLElement;
    const images = row.querySelector(".similar-images")!;
    const card: PairCard = {
      row, axes, smaller: pair.smaller,
      affected_count: pair.affected_count, affected_revision: pair.affected_revision,
      gap: row.querySelector<HTMLElement>("[data-gap]")!,
      message: row.querySelector<HTMLElement>("[role=status]")!,
      saveBoth: row.querySelector<HTMLButtonElement>(".similar-save-both")!,
      remove: row.querySelector<HTMLButtonElement>(".similar-remove")!,
      saveRemove: row.querySelector<HTMLButtonElement>(".similar-save-remove")!,
      images: [],
    };
    renderDistance(row, pair);
    card.images = [pair.left, pair.right].map((entry, index) => {
      const figure = figureTemplate.content.firstElementChild!.cloneNode(true) as HTMLElement;
      renderImage(figure, entry, index === card.smaller);
      const form = figure.querySelector("form")!;
      const inputs = {
        x: form.querySelector<HTMLInputElement>('input[name="x"]')!,
        y: form.querySelector<HTMLInputElement>('input[name="y"]')!,
      };
      const label = index === 0 ? "Сохранить слева" : "Сохранить справа";
      setActionLabel(form.querySelector<HTMLButtonElement>('button[type="submit"]')!, label);
      form.setAttribute("aria-label", label);
      for (const label of form.querySelectorAll<HTMLElement>("[data-axis]")) {
        const axis = label.dataset.axis as Axis;
        label.textContent = axes[axis];
        inputs[axis].setAttribute("aria-label", axes[axis]);
      }
      const item = { entry, form, inputs, fields: form.querySelector("fieldset")!, score: figure.querySelector<HTMLElement>(".similar-score")! };
      syncDraft(item);
      form.addEventListener("input", () => {
        const values = { x: inputs.x.value, y: inputs.y.value };
        const key = imageKey(entry);
        const previous = drafts.get(key)?.previous ?? { x: entry.x, y: entry.y };
        if (values.x || values.y) drafts.set(key, { ...values, previous });
        else drafts.delete(key);
        renderDraftCount();
        for (const other of cards.flatMap(pair => pair.images)) {
          if (other !== item && imageKey(other.entry) === key) syncDraft(other);
        }
      });
      form.addEventListener("submit", event => {
        event.preventDefault();
        saveRatings(card, [item]);
      });
      images.append(figure);
      return item;
    });
    card.saveBoth.addEventListener("click", () => saveRatings(card, card.images));
    card.remove.addEventListener("click", () => removeSmaller(card, false));
    card.saveRemove.addEventListener("click", () => removeSmaller(card, true));
    if (card.smaller === null) {
      const note = row.querySelector<HTMLElement>(".similar-size-note")!;
      const sameSize = pair.left.size?.file_size && pair.right.size?.file_size;
      note.textContent = sameSize ? "Одинаковое число пикселей и размер файла." : "Недостаточно данных о размерах.";
      note.hidden = false;
    }
    return card;
  });
  results.replaceChildren(...cards.map(card => card.row));
}

function syncDraft({ entry, inputs }: RatingForm) {
  const values = drafts.get(imageKey(entry));
  for (const axis of ["x", "y"] as const) {
    inputs[axis].value = values?.[axis] ?? "";
    inputs[axis].placeholder = format.format(entry[axis]);
  }
}

function renderDraftCount() {
  const discardButton = get("similar-discard", "button");
  discardButton.hidden = !drafts.size || applied.get("mode") === "recommender";
  setActionLabel(discardButton, `Сбросить черновики (${drafts.size})`);
}

function updateCard(card: PairCard) {
  const [left, right] = card.images.map(item => item.entry);
  const complete = !left.removed && !right.removed;
  const axis = applied.get("axis") as ReviewAxis;
  const difference = axis === "both" ? Math.hypot(left.x - right.x, left.y - right.y) : Math.abs(left[axis] - right[axis]);
  card.gap.textContent = complete ? format.format(difference) : "—";
  for (const { entry, fields, score } of card.images) {
    fields.disabled = submit.disabled || Boolean(entry.removed);
    score.dataset.removed = String(Boolean(entry.removed));
    score.textContent = entry.removed
      ? "Оценка убрана из датасета"
      : `${card.axes.x} ${format.format(entry.x)} · ${card.axes.y} ${format.format(entry.y)}`;
  }
  card.saveBoth.disabled = submit.disabled || !complete;
  card.remove.disabled = card.saveRemove.disabled = card.saveBoth.disabled || card.smaller === null;
}

function setBusy(busy: boolean) {
  submit.disabled = busy;
  mode.disabled = metric.disabled = busy;
  previous.disabled = busy || page <= 1;
  next.disabled = busy || page >= pages;
  undo.disabled = skipConflict.disabled = busy;
  for (const button of results.querySelectorAll<HTMLButtonElement>("[data-label-action]")) button.disabled = busy;
  for (const card of cards) updateCard(card);
  results.setAttribute("aria-busy", String(busy));
}

function ratingEntry({ entry }: RatingForm, fromDraft = false) {
  const { image_id, md5, x, y } = entry;
  const base = fromDraft ? drafts.get(imageKey(entry))?.previous : null;
  return { image_id, md5, ...(base ?? { x, y }) };
}

function applyRatings(...ratings: UpdatedRating[]) {
  for (const card of cards) {
    for (const item of card.images) {
      const { entry } = item;
      const rating = ratings.find(item => item.image_id === entry.image_id && item.md5 === entry.md5);
      if (rating) {
        Object.assign(entry, rating);
        syncDraft(item);
      }
    }
    updateCard(card);
  }
}

function readChanges({ form, inputs }: RatingForm): Partial<Point> | null {
  if (!form.reportValidity()) return null;
  const { x, y } = inputs;
  const changes: Partial<Point> = {};
  if (x.value !== "") changes.x = x.valueAsNumber;
  if (y.value !== "") changes.y = y.valueAsNumber;
  return changes;
}

async function changeRating<Result>(message: HTMLElement, path: string, body: object, progress: string,
    onConflict?: () => void) {
  if (submit.disabled) return null;
  saved.textContent = "";
  message.dataset.error = "false";
  message.textContent = progress;
  writing = true;
  setBusy(true);
  try {
    return await json<Result>(path, body);
  } catch (error) {
    message.dataset.error = "true";
    message.textContent = errorMessage(error);
    if (error instanceof HttpError && error.status === 409) onConflict?.();
    return null;
  } finally {
    writing = false;
    if (reloadAfterWrite) {
      reloadAfterWrite = false;
      load(1, false, applied, true);
    } else setBusy(false);
  }
}

async function saveRatings(card: PairCard, items: RatingForm[]) {
  const entries = [];
  let editedName = "";
  for (const item of items) {
    const changes = readChanges(item);
    if (!changes) return;
    if (Object.keys(changes).length) {
      entries.push({ ...ratingEntry(item, true), changes });
      editedName = ratingName(item.entry);
    }
  }
  if (!entries.length) {
    card.message.dataset.error = "true";
    card.message.textContent = "Введите новое значение X или Y у нужного изображения.";
    items[0].inputs.x.focus();
    return;
  }
  const both = entries.length === 2;
  const result = await changeRating<{ ratings: Rating[] }>(card.message, "/api/rating-edit",
    { entries }, both ? "Сохраняю обе оценки…" : "Сохраняю оценку…");
  if (!result) return;
  for (const entry of entries) drafts.delete(imageKey(entry));
  applyRatings(...result.ratings);
  await updateAfterEdit(both ? "Обе оценки сохранены." : `Оценка ${editedName} сохранена.`);
}

async function removeSmaller(card: PairCard, save: boolean) {
  if (card.smaller === null) return;
  const kept = card.images[1 - card.smaller];
  const smaller = card.images[card.smaller];
  const changes = save ? readChanges(kept) : null;
  if (save && !changes) return;
  if (changes && !Object.keys(changes).length) {
    card.message.dataset.error = "true";
    card.message.textContent = `Введите новую оценку для большего изображения ${ratingName(kept.entry)}.`;
    kept.inputs.x.focus();
    return;
  }
  const { affected_count, affected_revision } = card;
  const count = affected_count ? ` Оценок к удалению — ${affected_count}.` : "";
  if (!window.confirm(`Убрать из датасета оценку изображения ${ratingName(smaller.entry)}? Будут удалены все оценки и черновики с тем же MD5.${count}`)) return;
  const action = save ? "save-and-remove" : "remove-smaller";
  const progress = save ? "Сохраняю оценку и убираю меньшую…" : "Убираю оценку меньшего изображения…";
  const result = await changeRating<UndoOperation>(card.message, `/api/similar/${action}`,
    { entries: card.images.map(item => ratingEntry(item, save && item === kept)), smaller: card.smaller,
      affected_count, affected_revision, ...changes }, progress);
  if (!result) return;
  result.removed.name = ratingName(smaller.entry);
  if (result.kept) result.kept.name = ratingName(kept.entry);
  const removed = [result.removed, ...result.aliases ?? []];
  for (const entry of removed) drafts.delete(imageKey(entry));
  if (save) drafts.delete(imageKey(kept.entry));
  applyRatings(...removed.map(entry => ({ ...entry, removed: true })),
    ...(save ? [{ ...ratingEntry(kept), ...changes }] : []));
  removedRatings.push(result);
  if (removedRatings.length > 50) removedRatings.shift();
  renderUndo();
  const notice = removed.length > 1
    ? `${ratingName(smaller.entry)} · удалено оценок с одинаковым MD5 — ${removed.length}.`
    : `Оценка ${ratingName(smaller.entry)} убрана из датасета.`;
  await updateAfterEdit(save ? `${notice} Оценка ${ratingName(kept.entry)} сохранена.` : notice);
}

function readUndo(): UndoOperation[] {
  try {
    const operations = JSON.parse(sessionStorage.getItem(undoStorageKey) ?? "null");
    if (Array.isArray(operations)) return operations.filter(item => item?.removed?.image_id);
  } catch {
    // The correction page also works with session storage disabled.
  }
  return [];
}

function renderUndo() {
  try {
    sessionStorage.setItem(undoStorageKey, JSON.stringify(removedRatings));
  } catch {
    // The undo queue remains available in the open page.
  }
  const last = removedRatings.at(-1);
  if (last !== conflict) conflict = undefined;
  undo.hidden = !last || applied.get("mode") === "recommender";
  skipConflict.hidden = undo.hidden || !conflict;
  if (last) setActionLabel(undo, last.kept ? `Отменить обе правки для ${ratingName(last.removed)} и ${ratingName(last.kept)}`
    : `Вернуть оценку ${ratingName(last.removed)}`);
}

async function updateAfterEdit(message: string) {
  const scroller = document.scrollingElement;
  const scrollTop = scroller?.scrollTop ?? 0;
  renderDraftCount();
  if (!await load(page)) return;
  saved.dataset.error = "false";
  saved.textContent = message;
  if (scroller) scroller.scrollTop = scrollTop;
}

skipConflict.addEventListener("click", () => {
  if (!conflict || removedRatings.at(-1) !== conflict || submit.disabled) return;
  removedRatings.pop();
  renderUndo();
  saved.dataset.error = "false";
  saved.textContent = "Конфликт пропущен. Текущие оценки не изменены.";
});

undo.addEventListener("click", async () => {
  const operation = removedRatings.at(-1);
  if (!operation) return;
  const result = await changeRating<RatingCount>(saved, "/api/rating-restore",
    { ...operation.removed, aliases: operation.aliases ?? [], kept: operation.kept }, "Возвращаю оценку…", () => {
      conflict = operation;
      renderUndo();
      saved.append(" Можно пропустить эту отмену и перейти к предыдущей.");
    });
  if (!result) return;
  removedRatings.pop();
  const restored: UpdatedRating[] = [operation.removed, ...operation.aliases ?? []].map(entry => ({ ...entry, removed: false }));
  if (operation.kept) restored.push({ ...operation.kept, ...operation.kept.previous });
  applyRatings(...restored);
  renderUndo();
  await updateAfterEdit(operation.kept ? "Обе оценки пары восстановлены."
    : `Оценка ${ratingName(operation.removed)} восстановлена.`);
});

async function load(target: number, fromPagination = false, requested = applied, refresh = false) {
  if (writing || loadRequest) return;
  const controller = new AbortController();
  loadRequest = { controller, requested };
  clearLabelConfirmation();
  setBusy(true);
  saved.textContent = "";
  status.dataset.error = "false";
  status.textContent = "Ищу похожие изображения…";
  warning.textContent = "";
  const params = new URLSearchParams(requested);
  params.set("page", String(target));
  if (fromPagination) params.set("continuation", "1");
  if (refresh && params.get("mode") === "recommender") params.set("refresh", "1");
  try {
    const response = await request(`/api/similar?${params}`, { signal: controller.signal });
    const data: SimilarData | SimilarRecommendationData = await response.json();
    if (controller.signal.aborted) return;
    const method = data.metric ?? "phash";
    if (method !== (params.get("metric") ?? "phash")) {
      throw new Error("Запущенный сервер ещё не поддерживает этот метод сравнения.");
    }
    params.delete("refresh");
    params.delete("continuation");
    applied = params;
    page = data.page;
    pages = data.pages;
    resetOriginals();
    labelDisplays = [];
    const xy = "axes" in data;
    if (xy) renderPairs(data.pairs, data.axes);
    else renderRecommendationPairs(data.pairs);
    renderDraftCount();
    renderUndo();
    pagination.hidden = pages === 1;
    get("similar-page").textContent = `${page} из ${pages}`;
    const covered = data.covered ?? data.hashed;
    const feature = method === "embedding" ? "Эмбеддинги есть" : "pHash есть";
    const coverage = `${feature} у ${format.format(covered)} из ${format.format(data.rated)} изображений.`;
    const found = data.count ? `Найдено пар — ${format.format(data.count)}.` : "По заданным порогам пар нет.";
    const summary = covered < 2 ? `Для сравнения нужны два изображения ${method === "embedding" ? "с эмбеддингами" : "с pHash"}.` : found;
    status.textContent = `${summary} ${coverage}`;
    warning.textContent = xy ? data.warning ?? "" : "";
    if (fromPagination && data.count) {
      results.focus({ preventScroll: true });
      results.scrollIntoView({ block: "start" });
    }
  } catch (error) {
    if (controller.signal.aborted) return;
    status.dataset.error = "true";
    status.textContent = results.childElementCount ? `${errorMessage(error)} Показаны результаты предыдущего поиска.` : errorMessage(error);
    mode.value = applied.get("mode") ?? "xy";
    metric.value = applied.get("metric") ?? "phash";
    updateFilters();
  } finally {
    if (loadRequest?.controller === controller) {
      loadRequest = null;
      setBusy(false);
    }
  }
  return true;
}

function updateFilters() {
  const recommender = mode.value === "recommender";
  const embedding = metric.value === "embedding";
  get("similar-axis-field").hidden = get("similar-gap-field").hidden = recommender;
  get("similar-axis", "select").disabled = get("similar-gap", "input").disabled = recommender;
  get("similar-bits-field").hidden = get("similar-bits", "input").disabled = embedding;
  get("similar-similarity-field").hidden = get("similar-similarity", "input").disabled = !embedding;
  hint.textContent = recommender ? "Противоположные метки в текущей выборке train-import по тегам Monbooru." : xyHint;
}

function search(refresh = true) {
  load(1, false, new URLSearchParams(Array.from(new FormData(filter), ([key, value]) => [key, String(value)])), refresh);
}

onSfwChange(() => {
  const requested = loadRequest?.requested ?? applied;
  loadRequest?.controller.abort();
  loadRequest = null;
  resetOriginals();
  clearLabelConfirmation();
  cards = [];
  labelDisplays = [];
  results.replaceChildren();
  pagination.hidden = true;
  page = pages = 1;
  if (writing) reloadAfterWrite = true;
  else load(1, false, requested, true);
});

filter.addEventListener("submit", event => {
  event.preventDefault();
  if (!submit.disabled) search();
});
mode.addEventListener("change", () => {
  updateFilters();
  search();
});
metric.addEventListener("change", () => {
  updateFilters();
  search(false);
});
document.addEventListener("keydown", event => {
  if (event.key === "Escape" && labelConfirmation) {
    event.preventDefault();
    clearLabelConfirmation(true);
  }
});
previous.addEventListener("click", () => load(page - 1, true));
next.addEventListener("click", () => load(page + 1, true));
get("similar-discard", "button").addEventListener("click", () => {
  if (!discard()) return;
  drafts.clear();
  for (const { images } of cards) images.forEach(syncDraft);
  renderDraftCount();
});
renderUndo();
updateFilters();
void json<ModelConfig>("/api/config").then(model => {
  if (model.similarity_enabled !== false) return;
  const option = metric.querySelector<HTMLOptionElement>('option[value="embedding"]');
  if (option) option.hidden = option.disabled = true;
  if (metric.value === "embedding") {
    metric.value = "phash";
    updateFilters();
  }
}).catch(() => {});
search();
