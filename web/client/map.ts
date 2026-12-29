import type { request } from "./api.js";
import { readJsonLines } from "./api.js";
import type {
  Axes, ImportBand, ImportMode, ImportPrediction, MapImport, MapRating as MapRow,
  MapResponse, MapUpdate, Point, PredictionPoint, SemanticSearchResult,
} from "./contracts.js";

type MapRating = MapRow & Point;

export function hasCoordinates(point: PredictionPoint): point is Point {
  return Number.isFinite(point.x) && Number.isFinite(point.y);
}

export function setXYNavigation(hasXY: boolean) {
  for (const link of document.querySelectorAll<HTMLAnchorElement>(".app-section-link")) {
    if (["/", "/?view=axis", "/outliers"].includes(link.getAttribute("href") ?? "")) link.hidden = !hasXY;
  }
}

type Dataset = "manual" | "recommender" | "default";
type View = Point & { zoom: number };
type MapPointer = Point & { id: number; origin: View; dragged: boolean };
type ColorStop = [number, string];
type ImportColors = Record<keyof typeof importLabels, string>;

interface WebKitGestureEvent extends MouseEvent {
  scale: number;
}

interface MapActions {
  request: typeof request;
  formatScore(value: number): string;
  count(gallery?: number | null): void;
  edit(entry: MapRating, blob: Blob, page: string | null, source: "manual" | "tags" | "model"): void;
}

import { get, errorMessage } from "./dom.js";
const key = (entry: MapRating) => `${entry.gallery ?? ""}/${entry.image_id}/${entry.md5}`;
const name = (entry: MapRating) => entry.name ?? `#${entry.image_id}`;

function assetPath(kind: "image" | "thumbnail", entry: MapRating) {
  const image = `${entry.image_id}/${entry.md5}`;
  return entry.gallery
    ? `/api/import-outliers/${kind}/${image}?${new URLSearchParams({ gallery: entry.gallery })}`
    : `/api/map/${kind}/${image}`;
}
const importLabels = {
  recommended: "Рекомендовано",
  uncertain: "Сомнительно",
  rejected: "Не рекомендовано",
  unknown: "Без прогноза",
};
const importNumber = new Intl.NumberFormat("ru", { maximumFractionDigits: 3 });
const MAX_TRANSITION_HALF_WIDTH = 0.02;
const pageSize = 60;
// Keep JSON below the server's 1 MiB request limit, including the query.
const semanticBatchSize = 25_000;
const semanticGradient: ColorStop[] = [[0, "#526582"], [0.6, "#3095bc"], [0.9, "#20d8ac"], [1, "#ffcb45"]];
const datasetAriaLabels = {
  manual: "Точки ручных оценок от −10 до +10 по каждой оси",
  recommender: "Прогнозы для датасета рекомендателя",
  default: "Прогнозы для всей галереи default",
};

function importGradient(colors: ImportColors, threshold: number, band: ImportBand | null, range: [number, number] = [0, 1]): ColorStop[] {
  const { rejected, uncertain, recommended } = colors;
  const [min, max] = range;
  const clamp = (value: number) => Math.max(min, Math.min(max, value));
  const maxHalfWidth = MAX_TRANSITION_HALF_WIDTH * (max - min);
  const transition = (boundary: number, limit: number, from: string, to: string): ColorStop[] => {
    const halfWidth = Math.min(maxHalfWidth, boundary - min, max - boundary, limit);
    return [[boundary - halfWidth, from], [boundary + halfWidth, to]];
  };
  if (!band) return [[min, rejected], ...transition(clamp(threshold), maxHalfWidth, rejected, recommended), [max, recommended]];
  const low = clamp(band[0]);
  const high = Math.max(low, clamp(band[1]));
  const limit = (high - low) / 4;
  // The upper edge of the uncertainty band is inclusive, even at the range maximum.
  if (high === max) return [[min, rejected], ...transition(low, limit, rejected, uncertain), [max, uncertain]];
  return [
    [min, rejected], ...transition(low, limit, rejected, uncertain),
    ...transition(high, limit, uncertain, recommended), [max, recommended],
  ];
}

function colorAt(score: number, stops: ColorStop[]) {
  score = Math.max(stops[0][0], Math.min(stops[stops.length - 1][0], score));
  // Equal offsets form a hard edge. A strictly greater right stop keeps the divisor positive.
  const index = stops.findIndex(([offset]) => offset > score);
  if (index < 0) return stops[stops.length - 1][1];
  if (index === 0) return stops[0][1];
  const [left, from] = stops[index - 1];
  const [right, to] = stops[index];
  if (from === to) return to;
  const fraction = (score - left) / (right - left);
  const channels = [1, 3, 5].map(offset => {
    const start = parseInt(from.slice(offset, offset + 2), 16);
    const end = parseInt(to.slice(offset, offset + 2), 16);
    return Math.round(start + (end - start) * fraction);
  });
  return `rgb(${channels.join(", ")})`;
}

export function createMap({ request, formatScore, count, edit }: MapActions) {
  const canvas = get("map-canvas", "canvas");
  const screen = canvas.getContext("2d")!;
  const layer = document.createElement("canvas");
  const ctx = layer.getContext("2d")!;
  const results = get("map-results");
  const search = get("map-search", "input");
  const semanticInput = get("map-semantic", "input");
  const semanticStatus = get("map-semantic-status");
  let semanticRequest: AbortController | null = null;
  let semanticQuery = "";
  const semanticCandidates = new Set<string>();
  const semantic = new Map<string, { score: number; color: string }>();
  const datasetInputs = [...document.querySelectorAll<HTMLInputElement>('input[name="map-dataset"]')];
  const queryInput = get("map-query", "input");
  const applyQueryButton = get("apply-map-query", "button");
  const color = get("map-color", "input");
  const colorAxis = get("map-color-axis", "select");
  const category = get("map-category", "select");
  const uncertainOption = category.querySelector<HTMLOptionElement>('option[value="uncertain"]')!;
  const preview = get("map-preview", "img");
  const hoverCard = get("map-hover");
  const hoverImage = get("map-thumbnail", "img");
  const styles = getComputedStyle(canvas);
  const colorToken = (name: string) => styles.getPropertyValue(name).trim();
  const palette = {
    background: colorToken("--background"),
    surface: colorToken("--g-color-base-float"),
    grid: colorToken("--border"),
    center: colorToken("--g-color-line-generic-active"),
    frame: colorToken("--g-color-line-generic-accent"),
    point: colorToken("--accent"),
    hover: colorToken("--text"),
    selected: colorToken("--model"),
    tick: colorToken("--muted"),
  };
  const colors = Object.fromEntries(Object.keys(importLabels).map(category => [
    category, colorToken(`--import-${category}`),
  ])) as ImportColors;
  let ratings: MapRating[] = [];
  let visible: MapRating[] = [];
  let listPage = 0;
  const cells = new Map<string, MapRating[]>();
  let selectionToRestore: string | null = null;
  let dataset: Dataset = "manual";
  let total = 0;
  let pointsPending = false;
  let galleryQuery = "";
  let importModel: {
    revision: string;
    mode: ImportMode;
    threshold: number;
    hasRank: boolean;
    range: [number, number];
    uncertainty: ImportBand | null;
  } | null = null;
  let importPending = false;
  let importPredictions: Record<string, ImportPrediction> = {};
  let scoredCount = 0;
  let nearby: MapRating[] | null = null;
  let selected: MapRating | null = null;
  let selectionBlob: Blob | null = null;
  let selectionPage: string | null = null;
  let selectionURL: string | null = null;
  let previewRequest: AbortController | null = null;
  let refreshRequest: AbortController | null = null;
  let axes = { x: "X", y: "Y" };
  let hasXY = true;
  let modelAxes: Axes | null = null;
  let capturedAxes: Axes | null = null;
  let view: View = { x: 0, y: 0, zoom: 1 };
  let frame = { left: 44, top: 18, width: 1, height: 1 };
  let pointer: MapPointer | null = null;
  let gesture: (Point & { scale: number }) | null = null;
  let hover: MapRating | null = null;
  let hoverRequest: AbortController | null = null;
  let hoverURL: string | null = null;
  let hoverEvent: PointerEvent | null = null;
  let drawPending = false;
  let overlayDirty = true;
  let layerDirty = true;
  let filterPending = false;
  let urlTimer: number | undefined;
  let editorBusy = false;
  const buttons = new Map<string, HTMLButtonElement>();

  function label(rating: MapRating) {
    const labels = rating.xy_source === "tags" ? capturedAxes ?? axes : modelAxes ?? capturedAxes ?? axes;
    return `${labels.x} ${formatScore(rating.x)} · ${labels.y} ${formatScore(rating.y)}`;
  }

  function formatImportScore(value: number) {
    return importModel?.mode === "regression" ? formatScore(value) : importNumber.format(value);
  }

  function activeColorAxis(): "import" | "rank" {
    return importModel?.hasRank && colorAxis.value === "rank" ? "rank" : "import";
  }

  function importLabel(rating: MapRating) {
    if (!color.checked || !importModel) return "";
    const prediction = importPredictions[rating.md5];
    if (!prediction) return importPending ? "Прогноз рассчитывается…" : importLabels.unknown;
    const score = `Import ${formatImportScore(prediction.score)} (${importLabels[prediction.category]})`;
    const rank = prediction.rank != null ? ` · Rank ${formatScore(prediction.rank)}` : "";
    return importModel.mode === "regression"
      ? `${score}${rank} · Порог ${formatScore(importModel.threshold)}`
      : `${score}${rank}`;
  }

  function url() {
    const params = new URLSearchParams({ view: "map" });
    if (dataset !== "manual") params.set("dataset", dataset);
    if (galleryQuery) params.set("filter", galleryQuery);
    if (search.value.trim()) params.set("find", search.value.trim());
    if (color.checked) params.set("color", colorAxis.value === "rank" ? "rank" : "import");
    if (category.value) params.set("category", category.value);
    if (view.zoom > 1) params.set("zoom", [view.x, view.y, view.zoom].map(value => value.toFixed(5)).join(","));
    const selectionKey = selected ? key(selected) : selectionToRestore;
    if (selectionKey) params.set("image", selectionKey);
    return `/?${params}`;
  }

  function updateUrl() {
    clearTimeout(urlTimer);
    const target = url();
    if (!get("map").hidden && new URLSearchParams(location.search).get("view") === "map"
      && target !== location.pathname + location.search) {
      history.replaceState(null, "", target);
    }
  }

  function cellKey(x: number, y: number) {
    return `${Math.floor(x)},${Math.floor(y)}`;
  }

  function forEachInBounds(left: number, right: number, bottom: number, top: number, visit: (entry: MapRating) => void) {
    for (let x = Math.floor(left); x <= Math.floor(right); x++) {
      for (let y = Math.floor(bottom); y <= Math.floor(top); y++) {
        const cell = cells.get(cellKey(x, y));
        if (cell) for (const point of cell) visit(point);
      }
    }
  }

  function project(x: number, y: number) {
    return {
      x: frame.left + frame.width * (0.5 + (x - view.x) * view.zoom / 20),
      y: frame.top + frame.height * (0.5 - (y - view.y) * view.zoom / 20),
    };
  }

  function unproject(x: number, y: number) {
    return {
      x: view.x + ((x - frame.left) / frame.width - 0.5) * 20 / view.zoom,
      y: view.y - ((y - frame.top) / frame.height - 0.5) * 20 / view.zoom,
    };
  }

  function drawLayer(width: number, height: number, ratio: number) {
    if (layer.width !== canvas.width) layer.width = canvas.width;
    if (layer.height !== canvas.height) layer.height = canvas.height;
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    ctx.clearRect(0, 0, width, height);

    const side = Math.min(width - 78, height - 70);
    const left = 60 + (width - 78 - side) / 2;
    const top = 18 + (height - 70 - side) / 2;
    const right = left + side;
    const bottom = top + side;
    frame = { left, top, width: side, height: side };
    const limits = project(-10, 10);
    ctx.fillStyle = palette.background;
    ctx.fillRect(left, top, frame.width, frame.height);
    ctx.save();
    ctx.beginPath();
    ctx.rect(left, top, frame.width, frame.height);
    ctx.clip();
    ctx.fillStyle = palette.surface;
    ctx.fillRect(limits.x, limits.y, frame.width * view.zoom, frame.height * view.zoom);

    const step = view.zoom >= 7 ? 0.5 : view.zoom >= 3 ? 1 : view.zoom > 1.4 ? 2 : 5;
    const xTicks = [];
    const yTicks = [];
    for (let tick = -10; tick <= 10; tick += step) {
      const { x, y } = project(tick, tick);
      ctx.strokeStyle = tick === 0 ? palette.center : palette.grid;
      ctx.beginPath();
      if (x >= left && x <= right) {
        ctx.moveTo(x, top);
        ctx.lineTo(x, bottom);
        xTicks.push([tick, x]);
      }
      if (y >= top && y <= bottom) {
        ctx.moveTo(left, y);
        ctx.lineTo(right, y);
        yTicks.push([tick, y]);
      }
      ctx.stroke();
    }

    const showColors = color.checked && importModel !== null;
    const useRankColor = showColors && activeColorAxis() === "rank";
    ctx.globalAlpha = semantic.size || showColors ? 0.9 : 0.65;
    ctx.fillStyle = palette.point;
    ctx.strokeStyle = palette.hover;
    ctx.lineWidth = 1;
    const low = unproject(left - 6, bottom + 6);
    const high = unproject(right + 6, top - 6);
    forEachInBounds(low.x, high.x, low.y, high.y, point => {
      const { x, y } = project(point.x, point.y);
      if (x < left - 6 || x > right + 6 || y < top - 6 || y > bottom + 6) return;
      if (semantic.size) ctx.fillStyle = semantic.get(point.md5)?.color ?? colors.unknown;
      else if (useRankColor) ctx.fillStyle = importPredictions[point.md5]?.rankColor ?? colors.unknown;
      else if (showColors) ctx.fillStyle = importPredictions[point.md5]?.color ?? colors.unknown;
      ctx.beginPath();
      ctx.arc(x, y, 3.3, 0, 2 * Math.PI);
      ctx.fill();
      if (point.manual_rating || dataset === "manual") {
        ctx.beginPath();
        ctx.arc(x, y, 4.8, 0, 2 * Math.PI);
        ctx.stroke();
      }
    });
    ctx.restore();

    ctx.font = `12px ${colorToken("--mono")}`;
    ctx.fillStyle = palette.tick;
    ctx.textAlign = "center";
    for (const [value, x] of xTicks) ctx.fillText(formatScore(value), x, bottom + 17);
    ctx.textAlign = "right";
    for (const [value, y] of yTicks) ctx.fillText(formatScore(value), left - 9, y + 4);
    ctx.font = `14px ${colorToken("--g-font-family-sans")}`;
    ctx.fillStyle = palette.hover;
    ctx.textAlign = "center";
    const labels = capturedAxes ?? axes;
    ctx.fillText(labels.x, left + frame.width / 2, bottom + 40, frame.width);
    ctx.translate(left - 43, top + frame.height / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText(labels.y, 0, 0, frame.height);
  }

  function draw() {
    const event = hoverEvent;
    if (filterPending) {
      applyFilter();
      restoreSelection();
    }
    const width = canvas.clientWidth;
    const height = canvas.clientHeight;
    if (width < 100 || height < 100) {
      drawPending = false;
      hoverEvent = null;
      return;
    }
    const ratio = Math.min(2, globalThis.devicePixelRatio || 1);
    const pixelWidth = Math.round(width * ratio);
    const pixelHeight = Math.round(height * ratio);
    if (canvas.width !== pixelWidth || canvas.height !== pixelHeight) {
      canvas.width = pixelWidth;
      canvas.height = pixelHeight;
      layerDirty = true;
    }
    if (layerDirty) {
      drawLayer(width, height, ratio);
      layerDirty = false;
      overlayDirty = true;
    }
    if (event) {
      const { x, y } = pointerLocation(event);
      setHover(inside(x, y) ? nearest(x, y) : null);
    }
    drawPending = false;
    if (!overlayDirty) return;
    overlayDirty = false;
    screen.resetTransform();
    screen.clearRect(0, 0, pixelWidth, pixelHeight);
    screen.drawImage(layer, 0, 0);
    screen.setTransform(ratio, 0, 0, ratio, 0, 0);
    screen.save();
    screen.beginPath();
    screen.rect(frame.left, frame.top, frame.width, frame.height);
    screen.clip();
    screen.lineWidth = 2;
    for (const [point, color] of [[hover, palette.hover], [selected, palette.selected]] as const) {
      if (!point) continue;
      const { x, y } = project(point.x, point.y);
      screen.strokeStyle = color;
      screen.beginPath();
      screen.arc(x, y, 7, 0, 2 * Math.PI);
      screen.stroke();
    }
    screen.restore();
    screen.strokeStyle = palette.frame;
    screen.strokeRect(frame.left, frame.top, frame.width, frame.height);
    if (!hoverCard.hidden) positionHoverCard();
  }

  function redraw() {
    layerDirty = true;
    redrawOverlay();
  }

  function redrawOverlay() {
    overlayDirty = true;
    scheduleDraw();
  }

  function scheduleDraw() {
    if (drawPending) return;
    drawPending = true;
    requestAnimationFrame(draw);
  }

  function setView(x: number, y: number, zoom: number, sync = true) {
    const limit = 10 - 10 / zoom;
    view = { x: Math.max(-limit, Math.min(limit, x)), y: Math.max(-limit, Math.min(limit, y)), zoom };
    get("zoom-out", "button").disabled = zoom === 1;
    get("zoom-in", "button").disabled = zoom === 16;
    setHover(null);
    redraw();
    if (sync) {
      clearTimeout(urlTimer);
      urlTimer = setTimeout(updateUrl, 180);
    }
  }

  function zoomBy(factor: number, x = frame.left + frame.width / 2, y = frame.top + frame.height / 2) {
    const anchor = unproject(x, y);
    const zoom = Math.max(1, Math.min(16, view.zoom * factor));
    setView(
      anchor.x - (anchor.x - view.x) * view.zoom / zoom,
      anchor.y - (anchor.y - view.y) * view.zoom / zoom,
      zoom,
    );
  }

  function positionHoverCard() {
    if (!hover) return;
    const { x, y } = project(hover.x, hover.y);
    const gutter = 12;
    const right = canvas.clientWidth - hoverCard.offsetWidth - 4;
    const bottom = canvas.clientHeight - hoverCard.offsetHeight - 4;
    const left = x + gutter <= right ? x + gutter : x - gutter - hoverCard.offsetWidth;
    hoverCard.style.left = `${Math.max(4, Math.min(right, left))}px`;
    hoverCard.style.top = `${Math.max(4, Math.min(bottom, y + gutter))}px`;
  }

  async function setHover(entry: MapRating | null) {
    hoverEvent = null;
    if (entry === hover) return;
    hover = entry;
    canvas.dataset.hover = String(Boolean(entry));
    hoverRequest?.abort();
    hoverRequest = null;
    hoverCard.hidden = true;
    hoverImage.removeAttribute("src");
    if (hoverURL) URL.revokeObjectURL(hoverURL);
    hoverURL = null;
    redrawOverlay();
    if (!entry) return;

    const controller = new AbortController();
    hoverRequest = controller;
    try {
      const response = await request(assetPath("thumbnail", entry), { signal: controller.signal });
      const image = await response.blob();
      if (controller.signal.aborted) return;
      hoverURL = URL.createObjectURL(image);
      hoverImage.src = hoverURL;
      get("map-hover-label").textContent = `${name(entry)} · ${label(entry)}`;
      get("map-hover-import").textContent = importLabel(entry);
      hoverCard.hidden = false;
      positionHoverCard();
    } catch {
      // The point stays selectable while its thumbnail is unavailable.
    } finally {
      if (hoverRequest === controller) hoverRequest = null;
    }
  }

  function renderResults() {
    const items = nearby ?? visible;
    const quantity = visible.length === ratings.length ? String(ratings.length) : `${visible.length} из ${ratings.length}`;
    const fromModel = dataset !== "manual";
    const coverage = fromModel && total > ratings.length ? ` · без координат — ${total - ratings.length}` : "";
    get("map-count").textContent = `${fromModel ? "Изображений" : "Оценок"} — ${quantity}${coverage}`;
    const fragment = document.createDocumentFragment();
    const lastPage = Math.max(0, Math.ceil(items.length / pageSize) - 1);
    listPage = Math.min(listPage, lastPage);
    get("map-pages").hidden = lastPage === 0;
    get("map-page").textContent = `${listPage + 1} из ${lastPage + 1}`;
    get("map-prev", "button").disabled = listPage === 0;
    get("map-next", "button").disabled = listPage === lastPage;
    if (nearby) {
      const all = document.createElement("button");
      all.type = "button";
      all.className = "show-all";
      all.textContent = `Показать весь список · рядом ${items.length}`;
      all.addEventListener("click", () => {
        nearby = null;
        renderResults();
        search.focus();
      });
      fragment.append(all);
    }
    if (!items.length) {
      const empty = document.createElement("p");
      empty.className = "empty-results";
      empty.textContent = importPending && color.checked && category.value ? "Результаты появятся по мере расчёта прогнозов."
        : ratings.length || galleryQuery || search.value.trim() ? "Совпадений нет."
        : fromModel ? "Нет изображений с обеими оценками." : "Сохранённых оценок пока нет.";
      fragment.append(empty);
    }
    buttons.clear();
    for (const entry of items.slice(listPage * pageSize, (listPage + 1) * pageSize)) {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "map-result";
      button.setAttribute("aria-pressed", String(selected !== null && key(selected) === key(entry)));
      const title = document.createElement("strong");
      title.textContent = name(entry);
      const scores = document.createElement("span");
      scores.textContent = `${formatScore(entry.x)} / ${formatScore(entry.y)}`;
      const digest = document.createElement("code");
      const match = semantic.get(entry.md5);
      digest.textContent = match ? `Сходство ${importNumber.format(match.score)} · ${entry.md5}` : entry.md5;
      button.append(title, scores, digest);
      button.addEventListener("click", () => {
        const { x, y } = project(entry.x, entry.y);
        if (!inside(x, y)) setView(entry.x, entry.y, view.zoom);
        selectionToRestore = null;
        select(entry);
        updateUrl();
      });
      fragment.append(button);
      buttons.set(key(entry), button);
    }
    results.replaceChildren(fragment);
  }

  function updateSelectionLabel() {
    if (!selected) return;
    const forecast = importLabel(selected);
    const datasetLabel = dataset === "recommender" ? `Метка: ${selected.label ? "импорт" : "оставить"}` : "";
    const source = dataset === "manual" ? "Ручная оценка" : selected.xy_source === "tags" ? "Из тегов monbooru" : "Прогноз";
    const match = semantic.get(selected.md5);
    get("map-selected-label").textContent = [name(selected), `${source} · ${label(selected)}`,
      match && `Сходство · ${importNumber.format(match.score)}`,
      forecast && `Прогноз импорта · ${forecast}`, datasetLabel].filter(Boolean).join("\n");
  }

  async function select(entry: MapRating | null) {
    if (selected && entry && key(selected) === key(entry) && (selectionBlob || previewRequest)) {
      selected = entry;
      updateSelectionLabel();
      redrawOverlay();
      return;
    }
    if (selected) buttons.get(key(selected))?.setAttribute("aria-pressed", "false");
    previewRequest?.abort();
    previewRequest = null;
    if (selectionURL) URL.revokeObjectURL(selectionURL);
    selectionURL = selectionBlob = selectionPage = null;
    selected = entry;
    get("map-selection").hidden = !entry;
    get("edit-selection", "button").disabled = true;
    preview.hidden = true;
    preview.removeAttribute("src");
    updateSelectionLabel();
    redrawOverlay();
    if (!entry) return;

    buttons.get(key(entry))?.setAttribute("aria-pressed", "true");
    const controller = new AbortController();
    previewRequest = controller;
    const status = get("map-preview-status");
    status.textContent = "Загружаю изображение…";
    try {
      const response = await request(assetPath("image", entry), { signal: controller.signal });
      const blob = await response.blob();
      if (controller.signal.aborted) return;
      selectionPage = response.headers.get("X-Image-Page");
      selectionURL = URL.createObjectURL(blob);
      preview.src = selectionURL;
      await preview.decode();
      if (controller.signal.aborted) return;
      selectionBlob = blob;
      preview.alt = name(entry);
      preview.hidden = false;
      get("edit-selection", "button").disabled = editorBusy;
      status.textContent = "";
    } catch (error) {
      if (!controller.signal.aborted) {
        selectionBlob = null;
        status.textContent = `${errorMessage(error)} Выберите строку повторно, чтобы снова загрузить изображение.`;
      }
    } finally {
      if (previewRequest === controller) previewRequest = null;
    }
  }

  function resetSemantic() {
    semanticRequest?.abort();
    semanticRequest = null;
    semanticQuery = "";
    semanticCandidates.clear();
    semantic.clear();
    semanticStatus.hidden = true;
    semanticStatus.textContent = "";
    semanticStatus.title = "";
    get("map-import-legend").hidden = !importModel || !color.checked;
  }

  function searchSemantic() {
    resetSemantic();
    semanticQuery = semanticInput.value.trim();
    nearby = null;
    listPage = results.scrollTop = 0;
    if (semanticQuery) {
      semanticStatus.hidden = false;
      semanticStatus.dataset.error = "false";
      semanticStatus.textContent = "Нет точек для поиска в текущей выборке.";
    }
    applyFilter();
  }

  async function scoreSemantic(query: string, candidates: string[]) {
    const controller = new AbortController();
    semanticRequest = controller;
    semanticStatus.textContent = "Сравниваю текст с изображениями…";
    try {
      const scores = new Map<string, number>();
      for (let start = 0; start < candidates.length; start += semanticBatchSize) {
        const batch = candidates.slice(start, start + semanticBatchSize);
        const response = await request("/api/search/semantic", {
          method: "POST", headers: { "Content-Type": "application/json" }, signal: controller.signal,
          body: JSON.stringify({ query, candidate_md5s: batch, top_k: 100 }),
        });
        const data: SemanticSearchResult = await response.json();
        if (controller.signal.aborted) return;
        if (!data.available) {
          semanticQuery = "";
          semanticStatus.title = data.problem ?? "";
          semanticStatus.textContent = "Поиск недоступен. Для работы офлайн нужны текстовые веса и токенизатор SigLIP 2.";
          return;
        }
        for (const [md5, score] of Object.entries(data.scores)) scores.set(md5, score);
        for (const hit of data.ranked) scores.set(hit.md5, hit.score);
      }
      for (const [md5, score] of scores) semantic.set(md5, { score, color: colors.unknown });
      // Match the server's average rank for ties across batches and beyond the top hits.
      const sorted = [...semantic.values()].sort((a, b) => a.score - b.score);
      for (let first = 0; first < sorted.length;) {
        const score = sorted[first].score;
        let end = first + 1;
        while (end < sorted.length && sorted[end].score === score) end++;
        const rank = sorted.length === 1 ? 1 : (first + end - 1) / (2 * (sorted.length - 1));
        const color = colorAt(rank, semanticGradient);
        for (let i = first; i < end; i++) sorted[i].color = color;
        first = end;
      }
      semanticStatus.textContent = semantic.size
        ? `Оценено ${semantic.size} из ${semanticCandidates.size}. Сходство растёт от синего к жёлтому.`
        : "Для этой выборки нет эмбеддингов.";
      if (semantic.size) get("map-import-legend").hidden = true;
      // The next filter pass also picks up points that arrived during this request.
      scheduleFilter();
    } catch (error) {
      if (controller.signal.aborted) return;
      semanticQuery = "";
      semanticStatus.dataset.error = "true";
      semanticStatus.textContent = `Поиск недоступен. ${errorMessage(error)}`;
    } finally {
      if (semanticRequest === controller) semanticRequest = null;
    }
  }

  function scheduleFilter() {
    filterPending = true;
    redraw();
  }

  function applyFilter() {
    filterPending = false;
    const query = search.value.trim().toLowerCase().replace(/^(?:md5:\s*|#)/, "");
    const filter = color.checked ? category.value : "";
    visible = ratings.filter(point => {
      const matchesSearch = point.image_id.includes(query) || point.md5.includes(query) || point.name?.toLowerCase().includes(query);
      if (!matchesSearch || !filter) return matchesSearch;
      const forecast = importPredictions[point.md5];
      return forecast ? forecast.category === filter : !importPending && filter === "unknown";
    });
    if (semantic.size) {
      const similarity = (point: MapRating) => semantic.get(point.md5)?.score ?? -Infinity;
      visible.sort((a, b) => similarity(b) - similarity(a));
    }
    if (nearby) {
      const shown = new Set(visible);
      nearby = nearby.filter(point => shown.has(point));
      if (!nearby.length) nearby = null;
    }
    cells.clear();
    const candidates: string[] | null = semanticQuery && !semanticRequest ? [] : null;
    for (const point of visible) {
      if (candidates && !semanticCandidates.has(point.md5)) {
        semanticCandidates.add(point.md5);
        candidates.push(point.md5);
      }
      const location = cellKey(point.x, point.y);
      const cell = cells.get(location);
      if (cell) cell.push(point);
      else cells.set(location, [point]);
    }
    if (candidates?.length) void scoreSemantic(semanticQuery, candidates);
    if (selected) {
      const selectedKey = key(selected);
      const updated = visible.find(point => key(point) === selectedKey);
      select(updated || null);
    }
    setHover(null);
    renderResults();
    redraw();
  }

  function restoreSelection() {
    if (!selectionToRestore) return;
    const index = visible.findIndex(point => key(point) === selectionToRestore);
    if (index >= 0) {
      selectionToRestore = null;
      listPage = Math.floor(index / pageSize);
      select(visible[index]);
      renderResults();
    } else if (!pointsPending && !importPending) {
      selectionToRestore = null;
    }
    updateUrl();
  }

  async function refresh(targetQuery = galleryQuery) {
    setHover(null);
    refreshRequest?.abort();
    const controller = new AbortController();
    refreshRequest = controller;
    const status = get("map-status");
    const fromModel = dataset !== "manual";
    status.textContent = fromModel ? "Загружаю изображения и рассчитываю прогнозы…"
      : targetQuery ? "Ищу оценки по запросу monbooru…" : "Загружаю оценки…";
    status.dataset.error = "false";
    applyQueryButton.disabled = true;
    get("reload-map", "button").disabled = true;
    let mapReady = false;
    let pointsFrame = 0;
    let pointsWarning: string | null = null;

    function renderPoints() {
      pointsFrame = 0;
      if (controller.signal.aborted) return;
      status.textContent = [
        galleryQuery && `Фильтр галереи: ${galleryQuery}.`,
        galleryQuery && !fromModel && "Локальные файлы исключены.",
        dataset === "default" && "GIF исключены.",
        fromModel && (pointsPending
          ? `На карте ${ratings.length} · загружаю прогнозы…`
          : `На карте ${ratings.length} из ${total}.`),
        pointsWarning,
      ].filter(Boolean).join(" ");
      applyFilter();
      restoreSelection();
    }

    function mapPoints(rows: MapRow[]): MapRating[] {
      const points: MapRating[] = [];
      for (const row of rows) {
        if (hasCoordinates(row)) points.push(row);
        else if (!hasXY && row.import_score != null && row.rank != null &&
            Number.isFinite(row.import_score) && Number.isFinite(row.rank)) {
          points.push({ ...row, x: row.import_score, y: row.rank });
        }
      }
      return points;
    }

    function renderMap(data: MapResponse, loading = false) {
      resetSemantic();
      nearby = null;
      mapReady = true;
      pointsPending = loading;
      pointsWarning = data.warning;
      galleryQuery = targetQuery;
      queryInput.value = galleryQuery;
      if (data.has_xy != null) setHasXY(data.has_xy);
      ratings = mapPoints(data.ratings);
      total = data.total ?? data.ratings.length;
      capturedAxes = data.axes ?? data.model_axes ?? null;
      modelAxes = fromModel && hasXY ? data.model_axes ?? null : null;
      const labels = capturedAxes ?? axes;
      canvas.setAttribute("aria-label", `${datasetAriaLabels[dataset]} · ${labels.x} / ${labels.y}`);
      if (!fromModel) count(data.gallery_count);
      resetImport(color.checked);
      applyQueryButton.disabled = false;
      get("reload-map", "button").disabled = false;
      if ((loading || (importPending && category.value)) && selected && !selectionToRestore) {
        selectionToRestore = key(selected);
      }
      renderPoints();
      updateUrl();
    }

    try {
      const path = fromModel ? `/api/map/${dataset}` : "/api/map";
      const params = new URLSearchParams({ colors: color.checked ? "1" : "0" });
      if (targetQuery) params.set("query", targetQuery);
      if (fromModel || color.checked) params.set("stream", "1");
      const response = await request(`${path}?${params}`, { signal: controller.signal });
      if (response.headers.get("content-type")?.includes("application/x-ndjson")) {
        await readJsonLines<MapUpdate>(response, controller.signal, data => {
          if (data.kind === "map") renderMap(data, data.loading);
          if (data.kind === "map-points") {
            ratings.push(...mapPoints(data.ratings));
            total = data.total;
            pointsPending = data.loading;
            pointsWarning = data.warning;
            if (!pointsPending && pointsFrame) {
              cancelAnimationFrame(pointsFrame);
              renderPoints();
            } else if (!pointsPending) renderPoints();
            else if (!pointsFrame) pointsFrame = requestAnimationFrame(renderPoints);
          }
          if (data.kind === "import") renderImport(data, true);
          if (data.kind === "import-error") importError(data.error);
        });
        if (!controller.signal.aborted && pointsPending) throw new Error("Подключение прервалось при загрузке точек.");
        if (!controller.signal.aborted && importPending) importError("Подключение прервалось. Обновите карту для продолжения.");
      } else {
        const data: MapResponse = await response.json();
        if (controller.signal.aborted) return;
        renderMap(data);
        if (color.checked && data.recommendations) renderImport(data.recommendations);
        else if (color.checked && !fromModel) await refreshImport(controller.signal);
        else if (importPending) resetImport(false);
      }
    } catch (error) {
      if (!controller.signal.aborted) {
        if (mapReady && pointsPending) {
          pointsPending = false;
          pointsWarning = errorMessage(error);
          renderPoints();
          resetImport(false);
          status.dataset.error = "true";
        } else if (mapReady) importError(errorMessage(error));
        else {
          queryInput.value = galleryQuery;
          status.textContent = ratings.length
            ? `${errorMessage(error)} Показана прежняя выборка${galleryQuery ? ` «${galleryQuery}»` : ""}.`
            : errorMessage(error);
          status.dataset.error = "true";
          if (!ratings.length) get("map-count").textContent = "Не удалось загрузить оценки.";
        }
      }
    } finally {
      if (pointsFrame) cancelAnimationFrame(pointsFrame);
      if (refreshRequest === controller) {
        refreshRequest = null;
        applyQueryButton.disabled = false;
        get("reload-map", "button").disabled = false;
      }
    }
  }

  async function refreshImport(signal: AbortSignal) {
    try {
      const response = await request(`/api/map/import?${new URLSearchParams({ query: galleryQuery })}`, { signal });
      const data: MapImport = await response.json();
      if (!signal.aborted) renderImport(data);
    } catch (error) {
      if (!signal.aborted) importError(errorMessage(error));
    }
  }

  function resetImport(pending: boolean) {
    importModel = null;
    importPending = pending;
    importPredictions = {};
    scoredCount = 0;
    colorAxis.closest<HTMLElement>(".select-field")!.hidden = true;
    get("map-import-legend").hidden = true;
    const status = get("map-import-status");
    status.dataset.error = "false";
    status.textContent = pending ? "Загружаю рекомендации к импорту…" : "";
    status.hidden = !pending;
  }

  function importError(message: string) {
    importPending = false;
    const status = get("map-import-status");
    status.dataset.error = "true";
    status.textContent = message;
    status.hidden = false;
    if (category.value) applyFilter();
    else updateSelectionLabel();
    restoreSelection();
  }

  function updateLegend() {
    if (!importModel) return;
    const rankMode = activeColorAxis() === "rank";
    const range: [number, number] = rankMode ? [-10, 10] : importModel.range;
    const [min, max] = range;
    const stops = rankMode
      ? importGradient(colors, 0, [-1.5, 1.5], range)
      : importGradient(colors, importModel.threshold, importModel.uncertainty, range);
    const gradient = stops.map(([offset, color]) => `${color} ${(offset - min) * 100 / (max - min)}%`).join(", ");
    get("map-import-gradient").style.background = `linear-gradient(to right, ${gradient})`;
    get("map-import-range").textContent = rankMode
      ? `Rank · ${formatScore(min)} · 0 · ${formatScore(max)}`
      : `${formatImportScore(min)} · Порог ${formatImportScore(importModel.threshold)} · ${formatImportScore(max)}`;
    const uncertain = get("map-import-uncertain");
    uncertain.hidden = !rankMode && !importModel.uncertainty;
    if (rankMode) {
      uncertain.textContent = "Средний · −1.5…+1.5";
    } else if (importModel.uncertainty) {
      const [low, high] = importModel.uncertainty.map(formatImportScore);
      uncertain.textContent = `Сомнительно · ${low}–${high}`;
    }
  }

  function renderImport(data: MapImport, append = false) {
    const mode = data.mode ?? "classification";
    importPending = data.available && (data.pending ?? 0) > 0;
    if (!append || !data.available || !importModel || importModel.revision !== data.model_revision || importModel.mode !== mode) {
      importPredictions = {};
      scoredCount = 0;
    }
    if (data.available) {
      let range = data.score_range;
      if (!range || !range.every(Number.isFinite) || range[0] >= range[1]) {
        range = mode === "regression" ? [-10, 10] : [0, 1];
      }
      const hasRank = Boolean(
        data.has_rank || importModel?.hasRank ||
          Object.values(data.predictions).some(item => typeof item.rank === "number" && Number.isFinite(item.rank)),
      );
      importModel = {
        revision: data.model_revision,
        mode,
        threshold: data.threshold,
        hasRank,
        range,
        uncertainty: data.uncertainty,
      };
      const stops = importGradient(colors, data.threshold, data.uncertainty, range);
      const rankStops = importGradient(colors, 0, [-1.5, 1.5], [-10, 10]);
      for (const [md5, forecast] of Object.entries(data.predictions)) {
        if (!Object.hasOwn(importPredictions, md5)) scoredCount++;
        forecast.color = colorAt(forecast.score, stops);
        if (typeof forecast.rank === "number" && Number.isFinite(forecast.rank)) {
          forecast.rankColor = colorAt(forecast.rank, rankStops);
        }
        importPredictions[md5] = forecast;
      }
      colorAxis.closest<HTMLElement>(".select-field")!.hidden = !color.checked || !hasRank;
      updateLegend();
    } else {
      importModel = null;
      colorAxis.closest<HTMLElement>(".select-field")!.hidden = true;
    }
    get("map-import-legend").hidden = Boolean(semantic.size) || !data.available || !color.checked;
    const hadFilter = Boolean(category.value);
    uncertainOption.disabled = !data.available || !data.uncertainty;
    if (category.value === "uncertain" && uncertainOption.disabled) {
      category.value = "";
      nearby = null;
      listPage = 0;
      updateUrl();
    }
    const status = get("map-import-status");
    status.dataset.error = "false";
    status.textContent = data.available
      ? importPending ? `Рекомендации к импорту · ${scoredCount} из ${data.total}. Расчёт продолжается…` : data.problem ?? ""
      : "Модель импорта не загружена.";
    status.hidden = !status.textContent;
    if (hover) get("map-hover-import").textContent = importLabel(hover);
    if (hadFilter || filterPending) scheduleFilter();
    else {
      updateSelectionLabel();
      if (!semantic.size) redraw();
      restoreSelection();
    }
  }

  function setHasXY(enabled: boolean) {
    hasXY = enabled;
    get("edit-selection").hidden = !enabled;
    for (const input of datasetInputs) {
      if (input.value === "manual") input.closest("label")!.hidden = input.disabled = !enabled;
    }
  }

  function setDataset(value: string | null) {
    const next = value === "recommender" || value === "default" ? value : hasXY ? "manual" : "recommender";
    for (const input of datasetInputs) {
      const checked = input.value === next;
      input.checked = checked;
      input.closest("label")!.classList.toggle("g-segmented-radio-group__option_checked", checked);
    }
    if (dataset === next) return;
    dataset = next;
    canvas.setAttribute("aria-label", datasetAriaLabels[dataset]);
    clearPoints();
  }

  function clearPoints() {
    filterPending = false;
    pointsPending = false;
    resetSemantic();
    refreshRequest?.abort();
    selectionToRestore = null;
    setHover(null);
    ratings = [];
    visible = [];
    cells.clear();
    listPage = 0;
    total = 0;
    nearby = null;
    modelAxes = null;
    capturedAxes = null;
    resetImport(false);
    get("map-count").textContent = "";
    get("map-pages").hidden = true;
    select(null);
    results.replaceChildren();
    buttons.clear();
    redraw();
  }

  function pointerLocation(event: Pick<MouseEvent, "clientX" | "clientY">) {
    const bounds = canvas.getBoundingClientRect();
    return { x: event.clientX - bounds.left, y: event.clientY - bounds.top };
  }

  function inside(x: number, y: number) {
    return x >= frame.left && x <= frame.left + frame.width && y >= frame.top && y <= frame.top + frame.height;
  }

  function forEachHit(x: number, y: number, visit: (entry: MapRating, distanceSquared: number) => void) {
    const low = unproject(x - 9, y + 9);
    const high = unproject(x + 9, y - 9);
    forEachInBounds(low.x, high.x, low.y, high.y, entry => {
      const point = project(entry.x, entry.y);
      const dx = point.x - x, dy = point.y - y;
      const distanceSquared = dx * dx + dy * dy;
      if (distanceSquared <= 81) visit(entry, distanceSquared);
    });
  }

  function nearest(x: number, y: number): MapRating | null {
    let best: MapRating | null = null;
    let distance = Infinity;
    forEachHit(x, y, (entry, squared) => {
      if (squared < distance) {
        best = entry;
        distance = squared;
      }
    });
    return best;
  }

  function matches(x: number, y: number) {
    const hits: { entry: MapRating; distance: number }[] = [];
    forEachHit(x, y, (entry, distance) => hits.push({ entry, distance }));
    return hits.sort((a, b) => a.distance - b.distance).map(hit => hit.entry);
  }

  canvas.addEventListener("wheel", event => {
    const { x, y } = pointerLocation(event);
    if (!inside(x, y) || gesture) return;
    const mode = event.deltaMode;
    const unit = mode === 1 ? 16 : mode === 2 ? frame.height : 1;
    if (event.ctrlKey || (mode !== 0 && !event.deltaX)) {
      event.preventDefault();
      zoomBy(Math.exp(-event.deltaY * unit / 180), x, y);
    } else if (view.zoom > 1) {
      event.preventDefault();
      const perPixel = 20 * unit / (frame.width * view.zoom);
      setView(view.x + event.deltaX * perPixel, view.y - event.deltaY * perPixel, view.zoom);
    }
  }, { passive: false });
  canvas.addEventListener("gesturestart", rawEvent => {
    const event = rawEvent as WebKitGestureEvent;
    const { x, y } = pointerLocation(event);
    if (!inside(x, y)) return;
    event.preventDefault();
    gesture = { x, y, scale: 1 };
    setHover(null);
  }, { passive: false });
  canvas.addEventListener("gesturechange", rawEvent => {
    const event = rawEvent as WebKitGestureEvent;
    if (!gesture || !Number.isFinite(event.scale) || event.scale <= 0) return;
    event.preventDefault();
    zoomBy(event.scale / gesture.scale, gesture.x, gesture.y);
    gesture.scale = event.scale;
  }, { passive: false });
  canvas.addEventListener("gestureend", event => {
    if (!gesture) return;
    event.preventDefault();
    gesture = null;
  }, { passive: false });
  canvas.addEventListener("pointerdown", event => {
    if (pointer || event.button !== 0) return;
    const { x, y } = pointerLocation(event);
    if (!inside(x, y)) return;
    pointer = { id: event.pointerId, x, y, origin: view, dragged: false };
    setHover(null);
    canvas.setPointerCapture(event.pointerId);
  });
  canvas.addEventListener("pointermove", event => {
    if (pointer?.id !== event.pointerId) {
      if (pointer || gesture || event.pointerType === "touch") return;
      hoverEvent = event;
      scheduleDraw();
      return;
    }
    if (pointer.dragged && pointer.origin.zoom === 1) return;
    const { x, y } = pointerLocation(event);
    const dx = x - pointer.x;
    const dy = y - pointer.y;
    if (!pointer.dragged && Math.hypot(dx, dy) < 4) return;
    pointer.dragged = true;
    const { origin } = pointer;
    if (origin.zoom === 1) return;
    canvas.dataset.dragging = "true";
    setView(
      origin.x - dx / frame.width * 20 / origin.zoom,
      origin.y + dy / frame.height * 20 / origin.zoom,
      origin.zoom,
    );
  });
  canvas.addEventListener("pointerup", event => {
    if (pointer?.id !== event.pointerId || pointer.dragged) return;
    const { x, y } = pointerLocation(event);
    if (!inside(x, y)) return;
    const hits = matches(x, y);
    if (!hits.length) return;
    nearby = hits.length > 1 ? hits : null;
    listPage = nearby ? 0 : Math.floor(visible.indexOf(hits[0]) / pageSize);
    selectionToRestore = null;
    select(hits[0]);
    renderResults();
    get("map-selection").scrollIntoView({ block: "nearest", behavior: "instant" });
    updateUrl();
  });
  canvas.addEventListener("lostpointercapture", () => {
    if (pointer?.dragged) updateUrl();
    pointer = null;
    canvas.dataset.dragging = "false";
  });
  canvas.addEventListener("pointerleave", () => setHover(null));
  get("map-semantic-form", "form").addEventListener("submit", event => {
    event.preventDefault();
    searchSemantic();
  });
  semanticInput.addEventListener("input", () => {
    if (semantic.size || semanticRequest || !semanticStatus.hidden) {
      resetSemantic();
      listPage = 0;
      applyFilter();
    }
  });
  get("map-semantic-clear", "button").addEventListener("click", () => {
    semanticInput.value = "";
    searchSemantic();
    semanticInput.focus();
  });
  search.addEventListener("input", () => {
    resetSemantic();
    nearby = null;
    listPage = 0;
    applyFilter();
    updateUrl();
  });
  for (const [id, delta] of [["map-prev", -1], ["map-next", 1]] as const) {
    get(id).addEventListener("click", () => {
      listPage += delta;
      renderResults();
      results.scrollTop = 0;
    });
  }
  for (const input of datasetInputs) {
    input.addEventListener("change", () => {
      setDataset(input.value);
      setView(0, 0, 1);
      refresh();
    });
  }
  get("map-query-form", "form").addEventListener("submit", event => {
    event.preventDefault();
    if (applyQueryButton.disabled) return;
    if (nearby) {
      nearby = null;
      renderResults();
    }
    listPage = 0;
    refresh(queryInput.value.trim());
  });
  color.addEventListener("change", () => {
    category.closest<HTMLElement>(".select-field")!.hidden = !color.checked;
    colorAxis.closest<HTMLElement>(".select-field")!.hidden = !color.checked || !importModel?.hasRank;
    if (!color.checked) {
      category.value = "";
      resetImport(false);
      updateSelectionLabel();
      applyFilter();
    }
    updateUrl();
    refresh();
  });
  colorAxis.addEventListener("change", () => {
    updateLegend();
    updateSelectionLabel();
    if (hover) get("map-hover-import").textContent = importLabel(hover);
    if (!semantic.size) redraw();
    updateUrl();
  });
  category.addEventListener("change", () => {
    resetSemantic();
    nearby = null;
    listPage = 0;
    scheduleFilter();
    updateUrl();
  });
  get("reload-map", "button").addEventListener("click", () => refresh());
  get("zoom-in", "button").addEventListener("click", () => { zoomBy(1.5); updateUrl(); });
  get("zoom-out", "button").addEventListener("click", () => { zoomBy(1 / 1.5); updateUrl(); });
  get("reset-view", "button").addEventListener("click", () => { setView(0, 0, 1); updateUrl(); });
  get("edit-selection", "button").addEventListener("click", () => {
    if (hasXY && selected && selectionBlob) {
      const source = dataset === "manual" ? "manual" : selected.xy_source === "tags" ? "tags" : "model";
      edit(selected, selectionBlob, selectionPage, source);
    }
  });
  new ResizeObserver(redraw).observe(canvas);
  setView(0, 0, 1, false);

  return {
    refresh,
    reset() {
      clearPoints();
      updateUrl();
    },
    url,
    remember: updateUrl,
    open() {
      const params = new URLSearchParams(location.search);
      setDataset(params.get("dataset"));
      galleryQuery = queryInput.value = params.get("filter") ?? "";
      search.value = params.get("find") ?? "";
      const colorParam = params.get("color");
      color.checked = colorParam === "import" || colorParam === "rank";
      colorAxis.value = colorParam === "rank" ? "rank" : "import";
      category.value = params.get("category") ?? "";
      category.closest<HTMLElement>(".select-field")!.hidden = !color.checked;
      colorAxis.closest<HTMLElement>(".select-field")!.hidden = true;
      if (!color.checked) get("map-import-legend").hidden = get("map-import-status").hidden = true;
      selectionToRestore = params.get("image");
      if (!selectionToRestore) select(null);
      const camera = params.get("zoom")?.split(",").map(Number);
      if (camera?.length === 3 && camera.every(Number.isFinite)) {
        setView(camera[0], camera[1], Math.min(16, Math.max(1, camera[2])), false);
      } else setView(0, 0, 1, false);
      refresh();
    },
    setEditorBusy(value: boolean) {
      editorBusy = value;
      get("edit-selection", "button").disabled = value || !selectionBlob;
    },
    setHasXY,
    setAxes(value: Axes) {
      axes = value;
      updateSelectionLabel();
      redraw();
    },
  };
}
