import type { AuditIdentity, Axes, GalleryPrediction, ModelConfig, Point, RatingCount, ScorerSource, ScorerState } from "./contracts.js";

type ViewName = "annotation" | "map" | "axis-view";

interface GalleryImageKey {
  id: string;
  md5: string;
  gallery?: string;
  cursor?: string | null;
  queueScope?: { sfw_epoch: string; sfw_version: number };
}

interface AnnotationImage extends GalleryImageKey {
  name: string;
  preview: string;
  phash?: string | null;
  page?: string | null;
  review?: boolean;
  reviewTimestamp?: string | null;
  audit?: boolean;
  auditIdentity?: AuditIdentity;
  reference?: Point | null;
}

interface GalleryImageResult {
  image: AnnotationImage & { id: string };
  point: Point | null;
}

interface AnnotationRequest {
  controller: AbortController;
  promise?: Promise<void>;
}

import { get, errorMessage } from "./dom.js";
import { createMap, hasCoordinates, setXYNavigation } from "./map.js";
import { createAxisView } from "./axis.js";
import { createScorePlane } from "./score-plane.js";
import { HttpError, json, request } from "./api.js";
import { annotationQueueSize, guardDraft, isEnablingSfw, onHistoryShortcut, onSfwChange, renderQueueProgress, setActionLabel, setupModelReload } from "./ui.js";

const formatter = new Intl.NumberFormat("ru", {
  maximumFractionDigits: 2,
  signDisplay: "exceptZero",
});
const formatScore = (value: number) => formatter.format(value).replace("-", "−");
const formatCount = new Intl.NumberFormat("ru");

let state: ScorerState | null = null;
let config: ModelConfig | null = null;
const hasXY = () => (config?.has_xy ?? config?.active_import?.has_xy ?? state?.has_xy) !== false;
let current: AnnotationImage | null = null;
let manual: Point | null = null;
let savedPoint: Point | null = null;
let invalidManual = false;
let predicted: Point | null = null;
let predictionRequest: object | null = null;
let busy = false;
let galleryScope = new AbortController();
let blindReview = false;
let auditReview = false;
type ManualEdit = { point: Point | null; invalidFields?: string[] };
type SuspendedDraft = {
  source: string;
  image: Omit<GalleryImageKey, "cursor">;
  savedPoint: Point | null;
  edit: ManualEdit;
  undo: ManualEdit[];
  redo: ManualEdit[];
  fromMap: boolean;
  review: boolean;
  blind: boolean;
};
const suspended = new Map<string, SuspendedDraft>();
const undo: ManualEdit[] = [];
const redo: ManualEdit[] = [];
const plot = get("plot");
const scorePlane = createScorePlane(plot, {
  getPoint: () => invalidManual ? null : manual,
  change: editPoint,
  submit: save,
});
let draggingScore = false;
plot.addEventListener("pointerdown", event => {
  if (plot.hasPointerCapture(event.pointerId)) draggingScore = true;
});
plot.addEventListener("lostpointercapture", () => { draggingScore = false; });
let galleryCount: number | null = null;
let activeView: ViewName = "annotation";
let queryProgressRequest: AbortController | null = null;
const viewLinks = new Map(
  (["annotation", "map", "axis-view"] as const).map(view => [
    view, document.querySelector<HTMLAnchorElement>(`.app-section-link[aria-controls="${view}"]`)!,
  ]),
);
let axisSaving = false;
let initialLoad = false;
let nextPending = false;
let fromMap = false;
const previousImages: GalleryImageKey[] = [];
const annotationQueue: GalleryImageResult[] = [];
let annotationRequest: AnnotationRequest | null = null;
let annotationQueueError: unknown = null;
const humanFields = ["x", "y"].map(axis => get(`human-${axis}`, "input"));
const hasDraft = () => invalidManual || Boolean(current && (manual?.x !== savedPoint?.x || manual?.y !== savedPoint?.y));
const mayReplace = guardDraft(() => hasDraft() || busy);
globalThis.addEventListener("beforeunload", event => {
  if (suspended.size) event.preventDefault();
});

function draftKey(image: AnnotationImage) {
  return JSON.stringify(image.auditIdentity ?? [state?.url, image.id, image.md5, image.reviewTimestamp]);
}

function currentEdit(): ManualEdit {
  return { point: manual, invalidFields: invalidManual ? humanFields.map(field => field.value) : undefined };
}

function applyEdit({ point, invalidFields }: ManualEdit) {
  manual = point;
  invalidManual = Boolean(invalidFields);
  if (invalidFields) humanFields.forEach((field, index) => field.value = invalidFields[index]);
  renderScores({ updateFields: !invalidManual });
}

function editPoint(point: Point, continuingDrag = false) {
  if (!continuingDrag) undo.push(currentEdit());
  redo.length = 0;
  applyEdit({ point });
}

onHistoryShortcut(get("annotation"), forward => {
  if (busy || draggingScore || !current) return false;
  const edit = (forward ? redo : undo).pop();
  if (!edit) return false;
  (forward ? undo : redo).push(currentEdit());
  applyEdit(edit);
  return true;
});

const map = createMap({
  request,
  formatScore,
  count: setCount,
  edit(entry, blob, page, coordinateSource) {
    if (busy || !mayReplace()) return;
    blindReview = false;
    auditReview = false;
    const point = { x: entry.x, y: entry.y };
    showImage({
      id: entry.image_id, md5: entry.md5, name: entry.name ?? `monbooru #${entry.image_id}`,
      preview: URL.createObjectURL(blob), page, gallery: entry.gallery, review: true,
      reference: coordinateSource === "tags" ? point : null,
    }, coordinateSource === "manual" ? point : entry.manual_rating ?? null);
    fromMap = true;
    renderControls();
    status("");
    showView("annotation");
    get("plot").focus({ preventScroll: true });
  },
});

async function saveRating(image: AnnotationImage, point: Point) {
  if (image.audit) {
    const summary = await json<{
      reviewed: number; sampled: number; mae_x: number; mae_y: number; drift_x?: number; drift_y?: number;
    }>("/api/blind-audit", {
      image_id: image.id, md5: image.md5, ...point, review_timestamp: image.reviewTimestamp,
      audit_identity: image.auditIdentity,
    });
    const drift = summary.drift_x != null && summary.drift_y != null
      ? ` · Сдвиг X ${formatScore(summary.drift_x)} · Y ${formatScore(summary.drift_y)}` : "";
    return `Контроль X/Y · ${summary.reviewed} из ${summary.sampled} · MAE X ${formatScore(summary.mae_x)} · Y ${formatScore(summary.mae_y)}${drift}`;
  }
  if (image.reviewTimestamp != null && !savedPoint) {
    await json("/api/rating", {
      image_id: image.id, md5: image.md5, ...point, phash: image.phash,
      review_timestamp: image.reviewTimestamp,
    });
    return;
  }
  if (savedPoint) {
    await json("/api/map/ratings", {
      entries: [{ image_id: image.id, md5: image.md5, previous: savedPoint, ...point }],
    });
    return;
  }
  const result = await json<RatingCount>("/api/rating", {
    image_id: image.id, md5: image.md5, ...point, phash: image.phash, expected_unrated: true,
  }).catch(error => {
    if (error instanceof HttpError && error.status === 409 && !staleQueue(error) && current === image) {
      clearAnnotationQueue();
      refreshQueryProgress();
      throw new Error("Изображение уже размечено. Ваши правки не записаны. Загрузите изображение заново.");
    }
    throw error;
  });
  if (state && current === image) state.can_go_back = true;
  setCount(result.count);
}

const axisView = createAxisView({
  json,
  count: setCount,
  setNavigationBusy(saving) {
    axisSaving = saving;
    for (const [view, link] of viewLinks) {
      if (view !== "axis-view") link.setAttribute("aria-disabled", String(saving));
    }
  },
  ratingsSaved(entries) {
    const entry = entries.find(item => current?.id === item.image_id && current.md5 === item.md5);
    if (entry && savedPoint && !hasDraft()) {
      manual = savedPoint = { x: entry.x, y: entry.y };
      undo.length = redo.length = 0;
      renderScores();
    }
  },
});

function status(message: string, error = false, id = "status") {
  const output = get(id);
  if (id === "status" && suspended.size) {
    message = [message, `Скрытых черновиков — ${suspended.size}.`].filter(Boolean).join(" ");
  }
  output.textContent = message;
  output.dataset.error = String(error);
  if (id === "status") output.title = message;
}

function setCount(gallery: number | null = galleryCount) {
  galleryCount = gallery;
  get("saved-count").textContent = gallery === null ? "" : `monbooru — ${gallery}`;
  get("download", "a").hidden = gallery === null;
}

function renderAxes() {
  const axes = state?.axes || config?.axes || { x: "X", y: "Y" };
  get("label-x").textContent = axes.x;
  get("label-y").textContent = axes.y;
  const modelAxes = config?.axes;
  const different = modelAxes && (modelAxes.x !== axes.x || modelAxes.y !== axes.y);
  get("model-axes").hidden = !different;
  if (different) get("model-axes").textContent = `Шкалы модели · ${modelAxes.x} / ${modelAxes.y}`;
  map.setAxes(hasXY() ? axes : config?.axes ?? { x: "Import", y: "Rank" });
  axisView.setAxes(axes);
}

function renderSource() {
  get("settings", "button").disabled = !state;
  setActionLabel(get("settings", "button"), state?.configured ? "Настройки monbooru" : "Подключить monbooru");
  get("axes-settings", "button").disabled = !state;
  const integrated = Boolean(state?.configured);
  get("query-progress").hidden = !integrated;
  get("image-meta").hidden = !current && !integrated;
  get("source", "form").hidden = !integrated;
  get("query", "input").value = state?.configured ? state.query : config?.query || "";
  setActionLabel(get("random", "button"), integrated ? "Найти" : "Случайное");
  get("annotation-placeholder").textContent = integrated
    ? "Введите запрос monbooru или выберите локальный файл."
    : "Выберите локальный файл или подключите monbooru.";
  renderAxes();
  renderControls();
}

async function refreshQueryProgress({ keepCount = false } = {}) {
  if (!state?.configured || activeView !== "annotation") return;
  queryProgressRequest?.abort();
  const controller = new AbortController();
  queryProgressRequest = controller;
  const { query } = state;
  const label = get("query-progress-label");
  const bar = get("query-progress-bar", "progress");
  const retry = get("query-progress-retry", "button");
  get("query-progress-count").removeAttribute("title");
  label.textContent = query ? `Размечено · ${query}` : "Размечено в галереях";
  get("query-progress").title = label.textContent;
  if (!keepCount || bar.hidden || !bar.hasAttribute("value")) {
    bar.removeAttribute("value");
    bar.removeAttribute("aria-valuetext");
    status("Считаю…", false, "query-progress-count");
  }
  retry.hidden = true;
  bar.hidden = false;
  try {
    const response = await request(`/api/query-progress?${new URLSearchParams({ query })}`, { signal: controller.signal });
    const { rated, total }: { rated: number; total: number } = await response.json();
    if (controller.signal.aborted) return;
    if (!Number.isSafeInteger(rated) || !Number.isSafeInteger(total) || rated < 0 || rated > total) {
      throw new Error("Сервер вернул некорректный счётчик.");
    }
    const count = `${formatCount.format(rated)} из ${formatCount.format(total)}`;
    bar.max = total || 1;
    bar.value = rated;
    bar.setAttribute("aria-valuetext", count);
    status(count, false, "query-progress-count");
  } catch (error) {
    if (controller.signal.aborted) return;
    bar.removeAttribute("value");
    bar.removeAttribute("aria-valuetext");
    bar.hidden = true;
    retry.hidden = false;
    status("Не удалось посчитать", true, "query-progress-count");
    get("query-progress-count").title = errorMessage(error);
  }
}

function canRate() {
  return Boolean(current);
}

function renderControls() {
  const editable = canRate();
  get("blind-review", "input").checked = blindReview && !auditReview;
  get("blind-review", "input").disabled = busy || !state?.configured;
  get("blind-audit", "input").checked = auditReview;
  get("blind-audit", "input").disabled = busy || !state?.configured;
  const singleImage = Boolean(current?.review);
  get("random", "button").disabled = busy || auditReview;
  get("query", "input").disabled = busy || auditReview;
  for (const field of humanFields) field.disabled = busy || !editable;
  get("settings", "button").disabled = busy || !state;
  get("axes-settings", "button").disabled = busy || !state;
  const predicting = Boolean(predictionRequest);
  get("predict", "button").disabled = busy || predicting || !current || blindReview;
  setActionLabel(get("predict", "button"), predicting ? "Считаю прогноз…" : "Запросить прогноз");
  get("use-prediction", "button").disabled = busy || !editable || !predicted;
  get("return-to-map", "button").hidden = !fromMap;
  get("return-to-map", "button").disabled = busy;
  get("retry-next", "button").hidden = !nextPending;
  get("retry-next", "button").disabled = busy;
  get("skip", "button").hidden = Boolean(singleImage || nextPending);
  get("skip", "button").disabled = busy || !current?.id || !state?.configured;
  get("back", "button").hidden = fromMap || blindReview;
  get("back", "button").disabled = blindReview || busy || (!previousImages.length && !state?.can_go_back);
  get("save", "button").disabled = busy || !editable || !manual || invalidManual || !hasDraft();
  setActionLabel(get("save", "button"), singleImage || !current ? "Сохранить оценку" : "Сохранить и дальше");
  map.setEditorBusy(busy);
  axisView.setEditorBusy(busy);
  scorePlane.setDisabled(busy || !editable);
  renderAnnotationQueue();
}

function renderScores({ updateFields = true } = {}) {
  scorePlane.render(invalidManual ? null : manual, predicted);
  for (const axis of ["x", "y"] as const) {
    get(`model-${axis}`).textContent = predicted ? formatScore(predicted[axis]) : "—";
    if (updateFields) get(`human-${axis}`, "input").value = manual ? String(manual[axis]) : "";
  }
  renderControls();
}

function showImage(image: AnnotationImage | null, point: Point | null = null, { keepQueue = false } = {}) {
  if (!keepQueue) clearAnnotationQueue();
  if (current?.preview.startsWith("blob:")) URL.revokeObjectURL(current.preview);
  current = image;
  undo.length = redo.length = 0;
  manual = point;
  savedPoint = point;
  invalidManual = false;
  predicted = null;
  predictionRequest = null;
  fromMap = nextPending = false;
  const imageLink = get("image-link", "a");
  imageLink.hidden = !image;
  get("placeholder").hidden = Boolean(image);
  get("image-meta").hidden = !image && !state?.configured;
  get("page", "a").hidden = !image?.page;
  for (const [id, value] of [["filename", image?.name], ["md5", image?.md5]] as const) {
    const field = get(id);
    field.textContent = value ?? "";
    field.title = value ?? "";
  }
  if (image) {
    get("preview", "img").src = image.preview;
    get("preview", "img").alt = image.name;
  } else {
    get("preview", "img").removeAttribute("src");
    get("preview", "img").alt = "";
  }
  get("image-reference").textContent = image?.reference
    ? `X/Y из тегов monbooru · ${formatScore(image.reference.x)} / ${formatScore(image.reference.y)}` : "";
  for (const link of [imageLink, get("page", "a")]) {
    if (image?.page) link.href = image.page;
    else link.removeAttribute("href");
  }
  const draft = image && suspended.get(draftKey(image));
  if (draft && image) {
    suspended.delete(draftKey(image));
    // A concurrent first rating must not turn an unrated draft into an overwrite.
    savedPoint = draft.savedPoint;
    fromMap = draft.fromMap;
    for (const edit of draft.undo) undo.push(edit);
    for (const edit of draft.redo) redo.push(edit);
    applyEdit(draft.edit);
  } else renderScores();
}

function queueEnded(error: unknown): error is HttpError {
  return error instanceof HttpError && (error.code === "empty_query" || error.code === "exhausted");
}

function staleQueue(error: unknown) {
  return error instanceof HttpError && error.status === 409 && error.code === "queue_scope";
}

function finishQueue(message: string) {
  showImage(null);
  get("annotation-placeholder").textContent = message;
}

async function perform(message: string, operation: (signal: AbortSignal) => Promise<string | void>) {
  if (busy) return;
  const { signal } = galleryScope;
  busy = true;
  get("stage").setAttribute("aria-busy", "true");
  renderControls();
  status(message);
  try {
    const result = await operation(signal).catch(error => {
      if (signal.aborted || !staleQueue(error) || operation === refreshAnnotationScope) throw error;
      return refreshAnnotationScope(signal);
    });
    if (!signal.aborted) status(result || "");
  } catch (error) {
    if (signal.aborted) return;
    if (queueEnded(error)) {
      finishQueue(error.message);
      status(error.message);
    } else status(errorMessage(error), true);
  } finally {
    busy = false;
    get("stage").setAttribute("aria-busy", "false");
    renderControls();
    if (signal.aborted) openAnnotation();
    else fillAnnotationQueue();
  }
}

async function fetchGallery(path: string, signal = galleryScope.signal, priority: RequestPriority = "auto"): Promise<GalleryImageResult> {
  const response = await request(path, { signal, priority });
  const headers = response.headers;
  const id = headers.get("X-Image-Id");
  const md5 = headers.get("X-Image-MD5");
  if (!id || !md5) throw new Error("MonScorer не передал ID и MD5 изображения.");
  const x = headers.get("X-Rating-X");
  const y = headers.get("X-Rating-Y");
  const gallery = decodeURIComponent(headers.get("X-Image-Gallery") || "");
  const epoch = headers.get("X-SFW-Epoch");
  const version = headers.get("X-SFW-Version");
  const audit = headers.get("X-Audit-Identity");
  const auditIdentity: AuditIdentity | undefined = audit ? JSON.parse(audit) : undefined;
  const point = x?.trim() && y?.trim() && Number.isFinite(Number(x)) && Number.isFinite(Number(y))
    ? { x: Number(x), y: Number(y) } : null;
  const preview = URL.createObjectURL(await response.blob());
  const image = new Image();
  image.src = preview;
  try {
    await image.decode();
    signal.throwIfAborted();
  } catch (error) {
    URL.revokeObjectURL(preview);
    if (signal.aborted) throw error;
    throw new Error("Браузер не смог открыть изображение.");
  }
  return {
    image: {
      id, md5, preview, name: `${gallery || "monbooru"} #${id}`,
      phash: headers.get("X-Image-PHash"), page: headers.get("X-Image-Page"), gallery,
      cursor: headers.get("X-Image-Queue-Cursor"),
      queueScope: epoch !== null && version !== null ? { sfw_epoch: epoch, sfw_version: Number(version) } : undefined,
      reviewTimestamp: headers.get("X-Review-Timestamp"),
      audit: headers.get("X-Audit-Review") === "1",
      auditIdentity,
      review: headers.get("X-Image-MD5-Lookup") === "1",
    },
    point,
  };
}

async function loadGallery(path: string, cursor: string | null = null) {
  const { image, point } = await fetchGallery(path);
  image.cursor ??= cursor;
  showImage(image, point);
}

function clearAnnotationQueue() {
  annotationRequest?.controller.abort();
  annotationRequest = null;
  annotationQueueError = null;
  for (const { image } of annotationQueue) URL.revokeObjectURL(image.preview);
  annotationQueue.length = 0;
}

function annotationQueueEnabled() {
  return activeView === "annotation" && state?.configured && state.annotation_prefetch && current?.id
    && !current.review && !blindReview;
}

function renderAnnotationQueue() {
  const output = get("annotation-queue");
  output.hidden = !annotationQueueEnabled();
  if (output.hidden) return;
  const exhausted = queueEnded(annotationQueueError);
  renderQueueProgress(output, annotationQueue.length, Boolean(annotationRequest), exhausted,
    annotationQueueError && !exhausted ? errorMessage(annotationQueueError) : "");
  if (exhausted) output.title = errorMessage(annotationQueueError);
}

function nextImagePath(image: GalleryImageKey, scorer: ScorerState, queued: GalleryImageKey[] = []) {
  const params = new URLSearchParams({
    previous: image.id, previous_gallery: image.gallery || "", exclude_previous: "1",
  });
  const { cursor, queueScope } = queued.at(-1) ?? image;
  if (cursor) params.set("after", cursor);
  if (queueScope) {
    params.set("sfw_epoch", queueScope.sfw_epoch);
    params.set("sfw_version", String(queueScope.sfw_version));
  }
  if (scorer.annotation_prefetch) {
    params.set("query", scorer.query);
    for (const { id, md5 } of [image, ...queued]) {
      if (scorer.annotation_queue_by_image) params.append("exclude_image", `${id}:${md5}`);
      else params.append("exclude_md5", md5);
    }
  }
  return `/api/random?${params}`;
}

function fillAnnotationQueue() {
  if (busy || !state || !current?.id || !annotationQueueEnabled() || annotationRequest || annotationQueue.length >= annotationQueueSize) return;
  const controller = new AbortController();
  const pending: AnnotationRequest = { controller };
  annotationRequest = pending;
  annotationQueueError = null;
  renderAnnotationQueue();
  const queued = annotationQueue.map(entry => entry.image);
  pending.promise = fetchGallery(nextImagePath(current, state, queued), controller.signal, "low")
    .then(next => {
      if (controller.signal.aborted) {
        URL.revokeObjectURL(next.image.preview);
        return false;
      }
      annotationQueue.push(next);
      return true;
    }, error => {
      if (annotationRequest === pending) annotationQueueError = error;
      return false;
    })
    .then(added => {
      if (annotationRequest !== pending) return;
      annotationRequest = null;
      if (staleQueue(annotationQueueError) && !busy) {
        void perform("Обновляю очередь…", refreshAnnotationScope);
        return;
      }
      if (added) fillAnnotationQueue();
      renderAnnotationQueue();
    });
}

async function refreshAnnotationScope(signal: AbortSignal) {
  suspendDraft();
  showImage(null);
  previousImages.length = 0;
  queryProgressRequest?.abort();
  try {
    const response = await request("/api/state", { signal });
    const scorer: ScorerState = await response.json();
    signal.throwIfAborted();
    state = scorer;
    setCount(scorer.count);
    renderSource();
    refreshQueryProgress();
    if (scorer.configured) await loadInitialImage(signal);
  } catch (error) {
    if (!signal.aborted && !queueEnded(error)) nextPending = true;
    throw error;
  }
}

async function advance(image: AnnotationImage, point: Point | null) {
  const { signal } = galleryScope;
  const scorer = state;
  if (!image.id || !scorer) return;
  if (blindReview) return loadGallery(annotationImagePath(scorer.query, image.cursor));
  const { id, md5, gallery, cursor } = image;
  const originScope = image.queueScope ?? (
    scorer.sfw_epoch !== undefined && scorer.sfw_version !== undefined
      ? { sfw_epoch: scorer.sfw_epoch, sfw_version: scorer.sfw_version }
      : undefined
  );
  const previous = { image_id: id, md5, gallery, point, ...originScope };
  let next;
  while (true) {
    if (!annotationQueue.length) await annotationRequest?.promise;
    signal.throwIfAborted();
    if (staleQueue(annotationQueueError)) throw annotationQueueError;
    next = annotationQueue.shift();
    renderAnnotationQueue();
    if (!next) break;
    const queued = {
      image_id: next.image.id, md5: next.image.md5,
      query: scorer.query, url: scorer.url, source_gallery: scorer.gallery,
      ...next.image.queueScope,
    };
    try {
      await json("/api/previous", { ...previous, queued });
      signal.throwIfAborted();
      if (staleQueue(annotationQueueError)) throw annotationQueueError;
      break;
    } catch (error) {
      URL.revokeObjectURL(next.image.preview);
      if (!(error instanceof HttpError) || error.code !== "queue_stale") throw error;
    }
  }
  if (!next) {
    await json("/api/previous", previous);
    signal.throwIfAborted();
    scorer.can_go_back = true;
    next = await fetchGallery(nextImagePath(image, scorer), signal);
  }
  scorer.can_go_back = true;
  previousImages.push({ id, md5, gallery, cursor });
  if (previousImages.length > 30) previousImages.shift();
  showImage(next.image, next.point, { keepQueue: true });
}

function showView(view: ViewName, updateHistory = true) {
  if (!hasXY()) view = "map";
  if (view === activeView) return;
  if (activeView === "map" && updateHistory) map.remember();
  if (activeView === "annotation") clearAnnotationQueue();
  get(activeView).hidden = true;
  viewLinks.get(activeView)!.removeAttribute("aria-current");
  activeView = view;
  get("status").hidden = view !== "annotation";
  renderAnnotationQueue();
  get(view).hidden = false;
  const link = viewLinks.get(view)!;
  link.setAttribute("aria-current", "page");
  if (updateHistory) history.pushState(null, "", view === "map" ? map.url() : link.href);
  globalThis.scrollTo(0, 0);
  if (view === "map") map.open();
  if (view === "axis-view") axisView.open();
  if (view === "annotation") openAnnotation();
}

for (const [view, link] of viewLinks) {
  link.addEventListener("click", event => {
    if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    if (!axisSaving) showView(view);
  });
}

function syncView() {
  const view = new URLSearchParams(location.search).get("view");
  if (!hasXY() && view !== "map") history.replaceState(null, "", "/?view=map");
  showView(view === "map" ? "map" : view === "axis" ? "axis-view" : "annotation", false);
}

globalThis.addEventListener("popstate", syncView);
globalThis.addEventListener("pageshow", ({ persisted }) => {
  if (persisted && activeView === "map") map.open();
});

function applyModelConfig() {
  const enabled = hasXY();
  setXYNavigation(enabled);
  map.setHasXY(enabled);
  get("map-semantic-form", "form").hidden = config?.text_search_enabled === false;
  get("saved-count").hidden = get("download").hidden = !enabled || galleryCount === null;
  get("map-settings").hidden = enabled || !state;
  syncView();
}

function annotationImagePath(query = state?.query ?? "", after?: string | null) {
  const params = new URLSearchParams(auditReview ? {} : { query });
  if (after) params.set("after", after);
  return `/api/${auditReview ? "blind-audit" : blindReview ? "blind-review" : "random"}?${params}`;
}

function changeReviewMode(input: HTMLInputElement, audit: boolean) {
  if (busy || !mayReplace()) {
    renderControls();
    return;
  }
  blindReview = input.checked;
  auditReview = audit && input.checked;
  previousImages.length = 0;
  showImage(null);
  get("annotation-placeholder").textContent = "Выберите запрос для поиска изображений.";
  perform("Загружаю изображение…", () => loadGallery(annotationImagePath()));
}
const blindInput = get("blind-review", "input");
const auditInput = get("blind-audit", "input");
blindInput.addEventListener("change", () => changeReviewMode(blindInput, false));
auditInput.addEventListener("change", () => changeReviewMode(auditInput, true));

get("source", "form").addEventListener("submit", event => {
  event.preventDefault();
  if (busy || !mayReplace()) return;
  const query = get("query", "input").value;
  const scorer = state;
  if (scorer?.configured) {
    perform("Загружаю изображение…", async signal => {
      let next;
      let message = "";
      try {
        next = await fetchGallery(annotationImagePath(query), signal);
      } catch (error) {
        if (!queueEnded(error)) throw error;
        message = errorMessage(error);
      }
      try {
        signal.throwIfAborted();
        const updated = await json<Pick<ScorerState, "query" | "can_go_back">>("/api/query", { query });
        scorer.query = get("query", "input").value = updated.query;
        signal.throwIfAborted();
        scorer.can_go_back = updated.can_go_back;
      } catch (error) {
        if (next) URL.revokeObjectURL(next.image.preview);
        throw error;
      }
      previousImages.length = 0;
      if (next) showImage(next.image, next.point);
      else finishQueue(message);
      refreshQueryProgress();
      return message;
    });
  }
});

get("predict", "button").addEventListener("click", async () => {
  const image = current;
  if (!image || busy || predictionRequest) return;
  status("");
  const pending = {};
  predictionRequest = pending;
  renderControls();
  try {
    const forecast = await json<GalleryPrediction>("/api/predict/gallery", {
      image_id: image.id, md5: image.md5, gallery: image.gallery || undefined,
    });
    if (predictionRequest === pending && current === image) {
      if (config && forecast.model_revision !== config.model_revision) {
        config.model_revision = forecast.model_revision;
        config.axes = forecast.model_axes;
        renderAxes();
      }
      predicted = forecast.has_xy !== false && hasCoordinates(forecast) ? forecast : null;
      if (!predicted) {
        const scores = [
          forecast.import_score != null && `Import ${formatScore(forecast.import_score)}`,
          forecast.rank != null && `Rank ${formatScore(forecast.rank)}`,
        ].filter(Boolean);
        status(scores.join(" · ") || "Для этого изображения нет прогноза.");
      }
      renderScores({ updateFields: false });
    }
  } catch (error) {
    if (predictionRequest === pending && current === image && !busy) status(errorMessage(error), true);
  } finally {
    if (predictionRequest === pending) {
      predictionRequest = null;
      renderControls();
    }
  }
});

get("use-prediction", "button").addEventListener("click", () => {
  if (!busy && canRate() && predicted) {
    editPoint({ x: predicted.x, y: predicted.y });
  }
});

function save() {
  if (get("save", "button").disabled) return;
  perform("Сохраняю оценку…", async signal => {
    const image = current;
    const point = manual;
    if (!point || !image) return;
    const auditSummary = await saveRating(image, point);
    suspended.delete(draftKey(image));
    if (signal.aborted) return;
    savedPoint = point;
    undo.length = redo.length = 0;
    if (!image.audit) {
      refreshQueryProgress({ keepCount: true });
      if (!get("map").hidden) map.refresh();
    }
    if (!image.review) {
      try {
        await advance(image, point).catch(error => {
          if (signal.aborted || !staleQueue(error)) throw error;
          return refreshAnnotationScope(signal);
        });
      } catch (error) {
        if (signal.aborted) return;
        if (queueEnded(error)) {
          finishQueue(error.message);
          return auditSummary ?? `Оценка #${image.id} сохранена. ${error.message}`;
        }
        nextPending = true;
        throw new Error(`Оценка #${image.id} сохранена. ${errorMessage(error)}`);
      }
    }
    return auditSummary ?? `Оценка #${image.id} сохранена.`;
  });
}

get("save", "button").addEventListener("click", save);
get("query-progress-retry", "button").addEventListener("click", () => refreshQueryProgress());
get("skip", "button").addEventListener("click", () => {
  const image = current;
  if (image?.id && mayReplace()) perform("Загружаю изображение…", () => advance(image, savedPoint));
});
get("retry-next", "button").addEventListener("click", () => {
  const image = current;
  if (mayReplace()) perform("Загружаю изображение…", image ? () => advance(image, savedPoint) : refreshAnnotationScope);
});
get("return-to-map", "button").addEventListener("click", () => showView("map"));
get("back", "button").addEventListener("click", () => {
  if (!mayReplace()) return;
  perform("Загружаю предыдущую картинку…", async () => {
    try {
      const previous = previousImages.at(-1);
      if (previous) {
        const { id, md5, gallery, cursor } = previous;
        const params = new URLSearchParams({ gallery: gallery ?? "" });
        await loadGallery(`/api/previous/${id}/${md5}?${params}`, cursor);
        previousImages.pop();
      } else {
        await loadGallery("/api/previous");
      }
      if (state) state.can_go_back = false;
      get("plot").focus({ preventScroll: true });
    } catch (error) {
      if (error instanceof HttpError && error.status === 404) {
        previousImages.pop();
        if (state) state.can_go_back = false;
      }
      throw error;
    }
  });
});

for (const field of humanFields) {
  field.addEventListener("input", () => {
    if (!invalidManual) undo.push({ point: manual });
    redo.length = 0;
    invalidManual = humanFields.some(input => !input.validity.valid || input.value === "");
    manual = invalidManual ? null : { x: humanFields[0].valueAsNumber, y: humanFields[1].valueAsNumber };
    renderScores({ updateFields: false });
  });
}

get("map-settings", "button").addEventListener("click", () => get("settings", "button").click());
get("settings", "button").addEventListener("click", () => {
  if (!state) return;
  get("url", "input").value = state.url;
  get("gallery", "input").value = (state.galleries ?? [state.gallery]).join(", ");
  get("token", "input").value = "";
  status("", false, "source-error");
  get("source-dialog", "dialog").showModal();
});
get("axes-settings", "button").addEventListener("click", () => {
  if (!state) return;
  for (const axis of ["x", "y"] as const) get(`axis-${axis}`, "input").value = state.axes[axis];
  status("", false, "axes-error");
  get("axes-dialog", "dialog").showModal();
});
for (const name of ["source", "axes"]) {
  get(`close-${name}`).addEventListener("click", () => get(`${name}-dialog`, "dialog").close());
}

async function submitSettings(button: HTMLButtonElement, errorId: string, action: () => Promise<void>) {
  if (button.disabled) return;
  button.disabled = true;
  status("", false, errorId);
  try {
    await action();
  } catch (error) {
    status(errorMessage(error), true, errorId);
  } finally {
    button.disabled = false;
  }
}

get("source-form", "form").addEventListener("submit", event => {
  event.preventDefault();
  submitSettings(get("connect", "button"), "source-error", async () => {
    const scorer = state;
    if (!scorer || !mayReplace()) return;
    const previousUrl = scorer.url;
    const data = await json<ScorerSource>("/api/source", {
      url: get("url", "input").value, token: get("token", "input").value, gallery: scorer.gallery,
    });
    clearAnnotationQueue();
    Object.assign(scorer, data, { configured: true });
    renderSource();
    get("source-dialog", "dialog").close();
    if (!hasXY()) {
      map.reset();
      map.refresh();
      return;
    }
    showView("annotation");
    previousImages.length = 0;
    if (previousUrl !== scorer.url) showImage(null);
    refreshQueryProgress();
    await perform("Загружаю изображение…", () => loadGallery(annotationImagePath()));
  });
});

get("axes-form", "form").addEventListener("submit", event => {
  event.preventDefault();
  submitSettings(get("save-axes", "button"), "axes-error", async () => {
    if (!state) return;
    state.axes = await json<Axes>("/api/axes", { x: get("axis-x", "input").value, y: get("axis-y", "input").value });
    renderAxes();
    get("axes-dialog", "dialog").close();
  });
});

async function init() {
  const { signal } = galleryScope;
  const [model, scorer] = await Promise.allSettled([json<ModelConfig>("/api/config"), json<ScorerState>("/api/state")]);
  if (model.status === "fulfilled") config = model.value;
  if (scorer.status === "fulfilled") state = scorer.value;
  if (state && signal.aborted) state.can_go_back = false;
  setCount(state?.count ?? null);
  renderSource();
  applyModelConfig();
  if (scorer.status === "rejected") {
    status(errorMessage(scorer.reason), true);
  } else if (model.status === "rejected") {
    status(errorMessage(model.reason), true);
  }
  openAnnotation();
}

function openAnnotation() {
  if (activeView !== "annotation" || !state?.configured || isEnablingSfw()) return;
  refreshQueryProgress();
  fillAnnotationQueue();
  if (initialLoad || current || busy) return;
  initialLoad = true;
  perform("Загружаю изображение…", loadInitialImage);
}

async function loadInitialImage(signal: AbortSignal) {
  // Revalidate the preview through the server. Blind reviews must use their own queue.
  const draft = !blindReview && [...suspended.values()].reverse().find(item => !item.blind && item.source === state?.url);
  if (draft) {
    const { id, md5, gallery } = draft.image;
    try {
      const params = new URLSearchParams({ gallery: gallery ?? "" });
      const next = await fetchGallery(`/api/image/${id}/${md5}?${params}`, signal);
      if (next.image.id === id && next.image.md5 === md5) {
        showImage({ ...next.image, review: draft.review }, next.point);
        return "Черновик восстановлен.";
      }
      URL.revokeObjectURL(next.image.preview);
    } catch {
      signal.throwIfAborted();
    }
  }
  await loadGallery(annotationImagePath());
}

function suspendDraft() {
  if (current && state && hasDraft()) {
    // Revalidate the preview without carrying over the old SFW queue cursor.
    const { id, md5, gallery } = current;
    suspended.set(draftKey(current), {
      source: state.url, image: { id, md5, gallery }, savedPoint, edit: currentEdit(),
      fromMap, review: Boolean(current.review), blind: blindReview, undo: undo.slice(), redo: redo.slice(),
    });
  }
}

onSfwChange(() => {
  galleryScope.abort();
  galleryScope = new AbortController();
  queryProgressRequest?.abort();
  previousImages.length = 0;
  if (state) state.can_go_back = false;
  initialLoad = false;
  suspendDraft();
  showImage(null);
  status("");
  map.reset();
  axisView.reset();
  if (activeView === "map") map.refresh();
  if (activeView === "axis-view") axisView.open();
  if (activeView === "annotation" && !busy) openAnnotation();
});

setupModelReload(async () => {
  const previous = config;
  const wasMap = activeView === "map";
  config = await json<ModelConfig>("/api/config");
  if (config.model_revision !== previous?.model_revision || config.has_xy !== previous?.has_xy) {
    if (current) {
      predicted = null;
      predictionRequest = null;
      renderScores({ updateFields: false });
    }
    renderAxes();
    applyModelConfig();
  }
  if (wasMap && activeView === "map") map.open();
});

init();
