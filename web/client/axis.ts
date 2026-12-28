import { type json, request } from "./api.js";
import { onHistoryShortcut } from "./ui.js";
import type { Axes, Axis, ImageKey, MapData, Point, Rating, RatingEdit } from "./contracts.js";

type PlotPoint = { id: string; x: number };
type MoveValues = { values: Map<string, number>; shift: number };
type MoveEdit = { id: string; before?: RatingEdit; after?: RatingEdit };
type AxisPointer = { id: number; startX: number; moved: boolean } & (
  | { kind: "pan"; cameraMin: number }
  | { kind: "select"; extend: boolean; highlighted?: Set<string> }
  | { kind: "pick"; point: string }
  | { kind: "toggle"; point: string }
  | ({ kind: "move"; point: string; anchor: number; lower: number; upper: number } & MoveValues)
);

interface AxisActions {
  json: typeof json;
  count(gallery?: number | null): void;
  ratingsSaved(entries: RatingEdit[]): void;
  setNavigationBusy(saving: boolean): void;
}

import { get, errorMessage } from "./dom.js";
const key = (entry: ImageKey) => `${entry.image_id}/${entry.md5}`;
const title = (entry: Rating) => entry.name ?? `monbooru #${entry.image_id}`;
const clamp = (value: number, min: number, max: number) => Math.min(max, Math.max(min, value));
const extendSelection = (event: MouseEvent) => event.metaKey || event.ctrlKey;
const scales = ["x", "y"] as const;
const plotInset = 72;
const formatter = new Intl.NumberFormat("ru", { maximumFractionDigits: 17, signDisplay: "exceptZero" });
const format = (value: number) => formatter.format(value).replace("-", "−");

function fitPreview(image: HTMLImageElement, maxWidth: number, maxHeight: number) {
  const aspect = image.naturalHeight ? image.naturalWidth / image.naturalHeight : 1;
  const width = Math.min(maxWidth, maxHeight * aspect);
  return { width, height: width / aspect };
}

function availableWidth(points: PlotPoint[], index: number) {
  const { x } = points[index];
  const before = x - (points[index - 1]?.x ?? -Infinity);
  const after = (points[index + 1]?.x ?? Infinity) - x;
  return Math.min(before, after) - 8;
}

export function createAxisView({ json, count, ratingsSaved, setNavigationBusy }: AxisActions) {
  const view = get("axis-view");
  const canvas = get("axis-canvas", "canvas");
  const ctx = canvas.getContext("2d")!;
  const styles = getComputedStyle(canvas);
  const colorToken = (name: string) => styles.getPropertyValue(name).trim();
  const palette = {
    axis: colorToken("--g-color-line-generic-active"),
    tick: colorToken("--g-color-line-generic-accent"),
    label: colorToken("--muted"),
    point: colorToken("--g-color-text-complementary"),
    revised: colorToken("--accent"),
    selected: colorToken("--model"),
    background: colorToken("--background"),
  };
  const thumbnailLayer = get("axis-thumbnails");
  const marquee = get("axis-marquee");
  const tooltip = get("axis-tooltip");
  const tooltipImage = get("axis-tooltip-image", "img");
  const scale = get("axis-scale", "select");
  const from = get("axis-from", "input");
  const to = get("axis-to", "input");
  const saveButton = get("axis-save", "button");
  const reload = get("axis-reload", "button");
  const dragEdit = get("axis-drag-edit", "input");
  const deltaField = get("axis-delta", "input");
  const preview = get("axis-preview", "img");
  let axes = { x: "X", y: "Y" };
  let axis: Axis = "x";
  let min = -10;
  let max = 10;
  let camera = { min, span: max - min };
  let frame = { left: plotInset, width: 1, y: 1 };
  let ratings = new Map<string, Rating>();
  const draft = new Map<string, RatingEdit>();
  const undo: MoveEdit[][] = [];
  const redo: MoveEdit[][] = [];
  const availableEdits = () => [...draft].filter(([id]) => ratings.has(id)).map(([, edit]) => edit);
  const thumbnails = new Map<string, HTMLDivElement>();
  let visible: string[] = [];
  let selection = new Set<string>();
  let selected: string | null = null;
  let previewKey: string | null = null;
  let tooltipKey: string | null = null;
  let tooltipTimer: number | undefined;
  let tooltipInline = false;
  let nearbyRevision = "";
  let loadRequest: AbortController | null = null;
  let needsReload = false;
  let saving = false;
  let editorBusy = false;
  let pointer: AxisPointer | null = null;
  let drawPending = false;

  function status(message: string, error = false) {
    const output = get("axis-status");
    output.textContent = message;
    output.dataset.error = String(error);
  }

  function controls() {
    const loading = Boolean(loadRequest);
    for (const element of [scale, from, to, get("axis-apply", "button")]) element.disabled = loading || saving;
    saveButton.disabled = loading || saving || needsReload || editorBusy || !availableEdits().length;
    reload.disabled = loading || saving;
    dragEdit.disabled = deltaField.disabled = get("axis-shift", "button").disabled = loading || saving || !selection.size;
    get("axis-discard", "button").disabled = saving || !draft.size;
    const fullScale = camera.span >= max - min;
    get("axis-zoom-out", "button").disabled = fullScale;
    get("axis-reset-zoom", "button").disabled = fullScale;
    get("axis-zoom-in", "button").disabled = camera.span <= Math.min(0.0001, max - min) || min === max;
    canvas.setAttribute("aria-busy", String(loading || saving));
  }

  function shiftedScore(value: number, shift: number) {
    return shift === 0 ? value : Number((value + shift).toPrecision(15));
  }

  function score(id: string, name = axis) {
    if (name === axis && pointer?.kind === "move" && pointer.shift) {
      const initial = pointer.values.get(id);
      if (initial !== undefined) return shiftedScore(initial, pointer.shift);
    }
    return draft.get(id)?.[name] ?? ratings.get(id)![name];
  }

  function project(value: number) {
    return frame.left + (value - camera.min) / camera.span * frame.width;
  }

  function onCamera(value: number) {
    return value >= camera.min && value - camera.min <= camera.span + Number.EPSILON * 16;
  }

  function matches(x: number) {
    return visible.filter(id => onCamera(score(id)) && Math.abs(project(score(id)) - x) <= 8)
      .sort((a, b) => Math.abs(project(score(a)) - x) - Math.abs(project(score(b)) - x));
  }

  function positionTooltip(id: string) {
    if (!tooltipImage.hidden) {
      const { width, height } = fitPreview(tooltipImage, Math.min(364, canvas.clientWidth - 36), frame.y - 62);
      tooltipImage.style.width = `${width}px`;
      tooltipImage.style.height = `${height}px`;
    }
    tooltip.style.left = `${clamp(project(score(id)) - tooltip.offsetWidth / 2, 8, canvas.clientWidth - tooltip.offsetWidth - 8)}px`;
    const above = frame.y - tooltip.offsetHeight - 13;
    tooltip.style.top = `${!tooltipInline && above >= 8 ? above : frame.y + 38}px`;
  }

  function showTooltip(id: string | null) {
    const inline = id !== null && thumbnails.get(id)?.hidden === false;
    if (id !== tooltipKey || inline !== tooltipInline) {
      tooltipKey = id;
      tooltipInline = inline;
      clearTimeout(tooltipTimer);
      tooltipImage.hidden = true;
      tooltipImage.removeAttribute("src");
      if (id && !inline) tooltipTimer = setTimeout(() => { tooltipImage.src = `/api/map/thumbnail/${id}`; }, 120);
    }
    tooltip.hidden = !id;
    if (!id) return;
    get("axis-tooltip-name").textContent = title(ratings.get(id)!);
    get("axis-tooltip-score").textContent = format(score(id));
    positionTooltip(id);
  }

  function showThumbnails(points: PlotPoint[], plotWidth: number, highlighted: ReadonlySet<string>) {
    const shown = new Set<string>();
    const candidates = points.filter((_, index) => availableWidth(points, index) >= 56);
    for (const [index, { id, x }] of candidates.entries()) {
      shown.add(id);
      let item = thumbnails.get(id);
      if (!item) {
        const container = document.createElement("div");
        item = container;
        item.className = "axis-thumbnail";
        const image = document.createElement("img");
        image.alt = "";
        image.decoding = "async";
        image.addEventListener("load", redraw);
        image.addEventListener("error", () => {
          container.hidden = true;
          if (tooltipKey === id) showTooltip(id);
        });
        image.src = `/api/map/thumbnail/${id}`;
        item.append(image);
        thumbnails.set(id, item);
        thumbnailLayer.append(item);
      }
      // Only other previews and the plot edges limit the size of this preview.
      const edgeWidth = 2 * (Math.min(x, plotWidth - x) - 4);
      const maxWidth = Math.min(272, edgeWidth, availableWidth(candidates, index));
      const { width, height } = fitPreview(item.querySelector("img")!, maxWidth, frame.y - 22);
      item.dataset.selected = String(highlighted.has(id));
      item.style.left = `${x}px`;
      item.style.top = `${frame.y - 11}px`;
      item.style.width = `${width}px`;
      item.style.height = `${height}px`;
    }
    for (const [id, item] of thumbnails) {
      if (!shown.has(id)) {
        item.remove();
        thumbnails.delete(id);
      }
    }
  }

  function draw() {
    drawPending = false;
    const width = canvas.clientWidth;
    const height = canvas.clientHeight;
    if (width <= plotInset * 2 || height < 90) return;
    const ratio = globalThis.devicePixelRatio || 1;
    const pixelWidth = Math.round(width * ratio);
    const pixelHeight = Math.round(height * ratio);
    if (canvas.width !== pixelWidth) canvas.width = pixelWidth;
    if (canvas.height !== pixelHeight) canvas.height = pixelHeight;
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    ctx.clearRect(0, 0, width, height);

    const left = plotInset;
    const right = width - plotInset;
    const y = height - 70 + 0.5;
    frame = { left, width: right - left, y };
    ctx.strokeStyle = palette.axis;
    ctx.beginPath();
    ctx.moveTo(left, y);
    ctx.lineTo(right, y);
    ctx.stroke();

    const roughStep = camera.span / Math.max(1, frame.width / 94);
    const magnitude = 10 ** Math.floor(Math.log10(roughStep));
    const steps = [1, 2, 5, 10];
    const step = (steps.find(candidate => candidate * magnitude >= roughStep) ?? 10) * magnitude;
    if (step > 0) {
      ctx.font = `12px ${colorToken("--mono")}`;
      ctx.textAlign = "center";
      ctx.strokeStyle = palette.tick;
      ctx.fillStyle = palette.label;
      ctx.beginPath();
      const last = Math.floor((camera.min + camera.span) / step + 1e-8);
      // Bound the loop for intervals narrower than the precision of the tick index.
      for (let i = 0, first = Math.ceil(camera.min / step - 1e-8); i < 200 && first + i <= last; i++) {
        const value = Number(((first + i) * step).toPrecision(15));
        const x = project(value);
        if (x < left - 0.5 || x > right + 0.5) continue;
        ctx.moveTo(x, y + 1);
        ctx.lineTo(x, y + 10);
        ctx.fillText(format(value), x, y + 28);
      }
      ctx.stroke();
    }

    function point(x: number, color: string, radius: number) {
      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.arc(x, y, radius, 0, Math.PI * 2);
      ctx.fill();
    }

    const highlighted = pointer?.kind === "select" ? pointer.highlighted ?? selection : selection;
    const points = [];
    for (const id of visible) {
      const value = score(id);
      if (!onCamera(value)) continue;
      const x = project(value);
      points.push({ id, x });
      if (!highlighted.has(id)) point(x, value === ratings.get(id)![axis] ? palette.point : palette.revised, 3);
    }
    for (const { id, x } of points) {
      if (highlighted.has(id)) {
        const radius = id === selected ? 6 : 5;
        point(x, palette.background, radius + 2);
        point(x, palette.selected, radius);
      }
    }
    points.sort((a, b) => a.x - b.x);
    showThumbnails(points, width, highlighted);
    if (pointer?.kind === "move") showTooltip(pointer.point);
    if (!pointer) showNearby();
  }

  function redraw() {
    if (drawPending) return;
    drawPending = true;
    requestAnimationFrame(draw);
  }

  function setCamera(left: number, span: number) {
    const full = max - min;
    if (full === 0) {
      camera = { min: min - 0.5, span: 1 };
    } else {
      const spanInRange = clamp(span, Math.min(full, 0.0001), full);
      camera = { min: spanInRange === full ? min : clamp(left, min, max - spanInRange), span: spanInRange };
    }
    showTooltip(null);
    controls();
    redraw();
  }

  function zoomBy(factor: number, x = frame.left + frame.width / 2) {
    const fraction = clamp((x - frame.left) / frame.width, 0, 1);
    const span = clamp(camera.span / factor, Math.min(max - min, 0.0001), max - min);
    setCamera(camera.min + fraction * (camera.span - span), span);
  }

  function showSelectedScores() {
    const id = selected;
    if (!id) return;
    const entry = ratings.get(id);
    if (!entry) return;
    get("axis-scores").textContent = scales.map(name => {
      const value = score(id, name);
      const change = value === entry[name] ? "" : ` → ${format(value)}`;
      return `${axes[name]} ${format(entry[name])}${change}`;
    }).join(" · ");
  }

  function showSelection() {
    const entry = selected ? ratings.get(selected) : undefined;
    get("axis-selection").hidden = !entry;
    get("axis-placeholder").hidden = Boolean(entry);
    if (selected !== previewKey) {
      previewKey = selected;
      preview.hidden = true;
      preview.removeAttribute("src");
      if (entry) {
        get("axis-preview-status").textContent = "Загружаю изображение…";
        preview.alt = title(entry);
        preview.src = `/api/map/image/${selected}`;
      }
    }
    if (entry) {
      get("axis-name").textContent = title(entry);
      showSelectedScores();
    }
  }

  function showNearby() {
    const value = selected ? score(selected) : null;
    const candidates = value !== null && onCamera(value) ? matches(project(value)) : [];
    const panel = get("axis-nearby");
    panel.hidden = candidates.length < 2;
    if (panel.hidden) return;
    const revision = JSON.stringify([selected, candidates.map(id => [id, score(id), selection.has(id)])]);
    if (revision === nearbyRevision) return;
    nearbyRevision = revision;
    const items = candidates.map(id => {
      const entry = ratings.get(id)!;
      const button = document.createElement("button");
      button.type = "button";
      button.className = "axis-nearby-item";
      button.setAttribute("aria-pressed", String(selection.has(id)));
      const image = document.createElement("img");
      image.alt = "";
      image.loading = "lazy";
      image.src = `/api/map/thumbnail/${id}`;
      const label = document.createElement("span");
      label.textContent = `${title(entry)} · ${format(score(id))}`;
      button.title = label.textContent;
      button.append(image, label);
      button.addEventListener("click", event => selectPoint(id, extendSelection(event)));
      return button;
    });
    get("axis-nearby-list").replaceChildren(...items);
  }

  function setSelection(ids: Set<string>, active = selected) {
    selection = ids;
    selected = active && selection.has(active) ? active : selection.values().next().value ?? null;
    showSelection();
    showCount();
    controls();
    redraw();
  }

  function selectPoint(id: string, toggle = false) {
    if (!toggle) {
      setSelection(selection.has(id) ? selection : new Set([id]), id);
      return;
    }
    const ids = new Set(selection);
    if (ids.delete(id)) setSelection(ids);
    else {
      ids.add(id);
      setSelection(ids, id);
    }
  }

  function showCount() {
    const range = `[${format(min)}, ${format(max)}]`;
    const chosen = selection.size ? ` · Выбрано — ${selection.size}` : "";
    const available = availableEdits().length;
    const changes = (available ? ` · К сохранению — ${available}` : "") +
      (draft.size > available ? ` · Скрытых черновиков — ${draft.size - available}` : "");
    get("axis-count").textContent = `${axes[axis]} ${range} · Изображений — ${visible.length}${chosen}${changes}`;
  }

  function render() {
    visible = [...ratings.keys()].filter(id => {
      const value = score(id);
      return value >= min && value <= max;
    }).sort();
    const visibleIds = new Set(visible);
    setSelection(new Set([...selection].filter(id => visibleIds.has(id))));
    get("axis-placeholder").textContent = visible.length
      ? "Нажмите на точку, чтобы увидеть изображение."
      : "В этом интервале нет изображений.";
    showTooltip(null);
    controls();
  }

  function reset() {
    loadRequest?.abort();
    loadRequest = null;
    // Drop all previews immediately. Drafts contain only identities and coordinates.
    needsReload = true;
    pointer = null;
    marquee.hidden = true;
    ratings.clear();
    thumbnails.clear();
    thumbnailLayer.replaceChildren();
    nearbyRevision = "";
    get("axis-nearby").hidden = true;
    get("axis-nearby-list").replaceChildren();
    render();
  }

  // Carry only the axes the user changed onto the latest server rating, including on undo/redo.
  function restoreEdit(id: string, edit?: RatingEdit) {
    const rating = ratings.get(id);
    if (!rating) return;
    if (edit) {
      const { x, y } = rating;
      const changedX = edit.x !== edit.previous.x;
      const changedY = edit.y !== edit.previous.y;
      const nextX = changedX ? edit.x : x;
      const nextY = changedY ? edit.y : y;
      if (nextX !== x || nextY !== y) {
        const previous = { x: changedX ? edit.previous.x : x, y: changedY ? edit.previous.y : y };
        draft.set(id, { ...edit, previous, x: nextX, y: nextY });
        return;
      }
    }
    draft.delete(id);
  }

  async function open(rebase = false) {
    if ((!rebase && !needsReload && draft.size) || loadRequest || saving) return;
    const controller = new AbortController();
    loadRequest = controller;
    controls();
    status("Загружаю оценки…");
    try {
      const response = await request("/api/map", { signal: controller.signal });
      const { ratings: entries, gallery_count, warning }: MapData = await response.json();
      if (controller.signal.aborted) return;
      count(gallery_count);
      ratings = new Map(entries.map(entry => [key(entry), entry]));
      for (const [id, edit] of draft) restoreEdit(id, edit);
      needsReload = Boolean(warning);
      const hidden = draft.size - availableEdits().length;
      status([warning, hidden && `Скрытые черновики (${hidden}) сохранены до возвращения изображений.`]
        .filter(Boolean).join(" "), Boolean(warning));
    } catch (error) {
      if (!controller.signal.aborted) status(errorMessage(error), true);
    } finally {
      if (loadRequest === controller) {
        loadRequest = null;
        render();
      }
    }
  }

  async function save() {
    if (saveButton.disabled) return;
    saving = true;
    setNavigationBusy(true);
    controls();
    const entries = availableEdits();
    const total = entries.length;
    status(`Сохраняю изменения для ${total} изображений…`);
    try {
      await json("/api/map/ratings", { entries });
      for (const entry of entries) draft.delete(key(entry));
      undo.length = redo.length = 0;
      if (needsReload) return;
      for (const entry of entries) {
        const id = key(entry);
        const { x, y } = entry;
        ratings.set(id, { ...ratings.get(id)!, x, y });
      }
      ratingsSaved(entries);
      status(`Сохранено изображений — ${total}.`);
    } catch (error) {
      status(`${errorMessage(error)} Черновик сохранён.`, true);
    } finally {
      saving = false;
      setNavigationBusy(false);
      render();
      if (needsReload && !view.hidden) open();
    }
  }

  function location(event: MouseEvent) {
    const bounds = canvas.getBoundingClientRect();
    return { x: event.clientX - bounds.left, y: event.clientY - bounds.top };
  }

  function hit({ x, y }: Point) {
    if (Math.abs(y - frame.y) > 11) return null;
    const nearby = matches(x);
    const nearest = nearby[0];
    if (selected && nearby.includes(selected) && Math.abs(project(score(selected)) - x) <= Math.abs(project(score(nearest)) - x) + 0.5) {
      return selected;
    }
    return nearest ?? null;
  }

  function startMove(point: string): MoveValues & { point: string; anchor: number; lower: number; upper: number } {
    selectPoint(point);
    const anchor = score(point);
    const values = new Map<string, number>();
    let lower = -20;
    let upper = 20;
    for (const id of selection) {
      const value = score(id);
      values.set(id, value);
      lower = Math.max(lower, -10 - value);
      upper = Math.min(upper, 10 - value);
    }
    return { point, anchor, values, shift: 0, lower: Math.min(0, lower), upper: Math.max(0, upper) };
  }

  function markRange(x: number, range: Extract<AxisPointer, { kind: "select" }>) {
    const rightEdge = frame.left + frame.width;
    const begin = clamp(Math.min(range.startX, x), frame.left, rightEdge);
    const end = clamp(Math.max(range.startX, x), frame.left, rightEdge);
    const ids = range.extend ? new Set(selection) : new Set<string>();
    for (const id of visible) {
      const value = score(id);
      if (!onCamera(value)) continue;
      const position = project(value);
      if (position >= begin && position <= end) ids.add(id);
    }
    range.highlighted = ids;
    marquee.style.left = `${begin}px`;
    marquee.style.width = `${end - begin}px`;
    marquee.hidden = false;
    redraw();
  }

  function movePointer(x: number) {
    if (!pointer) return;
    if (!pointer.moved && Math.abs(x - pointer.startX) < 3) return;
    pointer.moved = true;
    if (pointer.kind === "toggle" || pointer.kind === "pick") return;
    if (pointer.kind === "select") {
      markRange(x, pointer);
      return;
    }
    const delta = (x - pointer.startX) / frame.width * camera.span;
    if (pointer.kind === "pan") {
      setCamera(pointer.cameraMin - delta, camera.span);
      return;
    }
    const { anchor, lower, upper } = pointer;
    const movement = clamp(delta, lower, upper);
    const decimals = clamp(Math.ceil(-Math.log10(camera.span / frame.width)), 2, 10);
    const rounded = Number((anchor + movement).toFixed(decimals));
    pointer.shift = movement === lower || movement === upper || x === pointer.startX
      ? movement : clamp(rounded - anchor, lower, upper);
    showSelectedScores();
    redraw();
  }

  function commitMove({ values, shift }: MoveValues) {
    const edits: MoveEdit[] = [];
    for (const [id, initial] of values) {
      const value = shiftedScore(initial, shift);
      if (value === initial) continue;
      const before = draft.get(id);
      const { image_id, md5, x, y } = ratings.get(id)!;
      const previous = before?.previous ?? { x, y };
      const edit = { image_id, md5, previous, x, y, ...before, [axis]: value };
      const after = edit.x === previous.x && edit.y === previous.y ? undefined : edit;
      edits.push({ id, before, after });
    }
    if (!edits.length) return;
    applyMove(edits, "after");
    undo.push(edits);
    redo.length = 0;
    status("");
  }

  function applyMove(edits: MoveEdit[], side: "before" | "after") {
    for (const change of edits) restoreEdit(change.id, change[side]);
  }

  onHistoryShortcut(view, forward => {
    if (pointer || saving || loadRequest || needsReload) return false;
    const stack = forward ? redo : undo;
    const edits = stack.at(-1);
    if (!edits) return false;
    if (edits.some(({ id }) => !ratings.has(id))) {
      status("Часть правки скрыта. Повторите после возвращения изображений.");
      return true;
    }
    stack.pop();
    applyMove(edits, forward ? "after" : "before");
    (forward ? undo : redo).push(edits);
    status(forward ? "Правка повторена." : "Правка отменена.");
    render();
    return true;
  });

  function endPointer(event: PointerEvent) {
    if (pointer?.id !== event.pointerId) return;
    if (event.type === "pointerup") movePointer(location(event).x);
    const completed = pointer;
    pointer = null;
    marquee.hidden = true;
    canvas.dataset.target = "";
    if (event.type === "pointerup") {
      if (completed.kind === "toggle" && !completed.moved) selectPoint(completed.point, true);
      if (completed.kind === "pick") selectPoint(completed.point);
      if (completed.kind === "select") {
        if (completed.highlighted) setSelection(completed.highlighted);
        else if (!completed.extend) setSelection(new Set());
      }
      if (completed.kind === "move" && completed.shift) commitMove(completed);
    }
    render();
  }

  canvas.addEventListener("pointerdown", event => {
    if (pointer || loadRequest || saving || event.button !== 0 || !event.isPrimary) return;
    const position = location(event);
    const gesture = { id: event.pointerId, startX: position.x, moved: false };
    const point = event.shiftKey ? null : hit(position);
    const extend = extendSelection(event);
    if (event.shiftKey) pointer = { ...gesture, kind: "pan", cameraMin: camera.min };
    else if (!point) pointer = { ...gesture, kind: "select", extend };
    else if (extend) pointer = { ...gesture, kind: "toggle", point };
    else pointer = dragEdit.checked ? { ...gesture, kind: "move", ...startMove(point) } : { ...gesture, kind: "pick", point };
    canvas.setPointerCapture(event.pointerId);
    canvas.dataset.target = pointer.kind === "move" || pointer.kind === "pan" ? "dragging" : "";
    showTooltip(pointer.kind === "move" ? point : null);
  });
  canvas.addEventListener("pointermove", event => {
    const position = location(event);
    if (pointer) {
      if (pointer.id === event.pointerId) movePointer(position.x);
      return;
    }
    const point = hit(position);
    canvas.dataset.target = point ? "point" : "";
    showTooltip(point);
  });
  for (const type of ["pointerup", "pointercancel", "lostpointercapture"] as const) {
    canvas.addEventListener(type, endPointer);
  }
  canvas.addEventListener("pointerleave", () => {
    if (!pointer) showTooltip(null);
  });
  canvas.addEventListener("keydown", event => {
    if (event.ctrlKey || event.metaKey || event.altKey || loadRequest || saving || !["ArrowLeft", "ArrowRight"].includes(event.key)) return;
    const points = [...visible].sort((a, b) => score(a) - score(b));
    if (!points.length) return;
    event.preventDefault();
    const index = selected === null ? -1 : points.indexOf(selected);
    const next = index < 0 ? 0 : clamp(index + (event.key === "ArrowRight" ? 1 : -1), 0, points.length - 1);
    const id = points[next];
    if (!onCamera(score(id))) setCamera(score(id) - camera.span / 2, camera.span);
    setSelection(event.shiftKey ? new Set([...selection, id]) : new Set([id]), id);
  });
  get("axis-edit-form", "form").addEventListener("submit", event => {
    event.preventDefault();
    if (!selected || deltaField.disabled) return;
    const move = startMove(selected);
    const shift = deltaField.valueAsNumber;
    // Compare the rounded result, since e.g. 10 - 9.9 is slightly less than 0.1.
    if (!Number.isFinite(shift) || [...move.values.values()].some(value => Math.abs(shiftedScore(value, shift)) > 10)) {
      status("Сдвиг выводит часть выбранных оценок за пределы −10…+10.", true);
      return;
    }
    commitMove({ values: move.values, shift });
    deltaField.value = "";
    render();
    canvas.focus({ preventScroll: true });
  });
  canvas.addEventListener("wheel", event => {
    if (pointer || min === max) return;
    event.preventDefault();
    const unit = event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? frame.width : 1;
    if (!event.ctrlKey && (event.shiftKey || Math.abs(event.deltaX) > Math.abs(event.deltaY))) {
      setCamera(camera.min + (event.deltaX || event.deltaY) * unit / frame.width * camera.span, camera.span);
    } else {
      zoomBy(Math.exp(clamp(-event.deltaY * unit / 205, -4, 4)), location(event).x);
    }
  }, { passive: false });

  tooltipImage.addEventListener("load", () => {
    if (!tooltipKey) return;
    tooltipImage.hidden = false;
    positionTooltip(tooltipKey);
  });
  preview.addEventListener("load", () => {
    if (!previewKey) return;
    preview.hidden = false;
    get("axis-preview-status").textContent = "";
  });
  preview.addEventListener("error", () => {
    preview.hidden = true;
    get("axis-preview-status").textContent = "Не удалось открыть изображение.";
  });
  from.addEventListener("input", () => to.setCustomValidity(""));
  to.addEventListener("input", () => to.setCustomValidity(""));
  get("axis-filter", "form").addEventListener("submit", event => {
    event.preventDefault();
    if (from.valueAsNumber > to.valueAsNumber) {
      to.setCustomValidity("Верхняя граница должна быть не меньше нижней.");
      to.reportValidity();
      return;
    }
    axis = scale.value as Axis;
    min = from.valueAsNumber;
    max = to.valueAsNumber;
    setCamera(min, max - min);
    render();
  });
  get("axis-zoom-out", "button").addEventListener("click", () => zoomBy(1 / 1.65));
  get("axis-zoom-in", "button").addEventListener("click", () => zoomBy(1.65));
  get("axis-reset-zoom", "button").addEventListener("click", () => setCamera(min, max - min));
  get("axis-discard", "button").addEventListener("click", () => {
    if (draft.size && !globalThis.confirm(`Сбросить правки для ${draft.size} изображений?`)) return;
    draft.clear();
    undo.length = redo.length = 0;
    status("");
    render();
  });
  saveButton.addEventListener("click", save);
  reload.addEventListener("click", () => {
    if (!draft.size || globalThis.confirm("Обновить сохранённые значения и оставить черновик для проверки?")) open(true);
  });
  globalThis.addEventListener("beforeunload", event => {
    if (draft.size) event.preventDefault();
  });
  new ResizeObserver(redraw).observe(canvas);

  return {
    open,
    reset,
    setEditorBusy(value: boolean) {
      editorBusy = value;
      controls();
    },
    setAxes(value: Axes) {
      axes = value;
      for (const option of scale.options) {
        const label = value[option.value as Axis];
        const letter = option.value.toUpperCase();
        option.textContent = label === letter ? label : `${letter} · ${label}`;
      }
      if (!view.hidden) render();
    },
  };
}
