import type { ModelGraphNode, NeuronSide, TensorView } from "./contracts.js";
import { errorMessage } from "./dom.js";
import { layoutDiagram, type Diagram, type Neuron, type Synapse } from "./inference-diagram.js";

type Point = { x: number; y: number };
type WebKitGestureEvent = MouseEvent & { scale: number };
type FocusedLink = { link: Synapse; contribution?: number; strength: number };
type Segment = { start: Point; end: Point };
const padding = 28;
const defaultMaxZoom = 5;
const zoomFormat = new Intl.NumberFormat("ru", { style: "percent", maximumFractionDigits: 0 });
const valueFormat = new Intl.NumberFormat("ru", { maximumSignificantDigits: 5, signDisplay: "exceptZero" });
const countFormat = new Intl.NumberFormat("ru");
const lineColors = { io: "#6c8095", encoder: "#57aaab", layer: "#8d7fba", merge: "#bb9560" };
const negative = "#62bafd";
const positive = "#ffc071";

export function setupModelGraph(
  frame: HTMLElement,
  openLayer: (node: ModelGraphNode, name: string) => void,
  loadLinks: (layer: string, side: NeuronSide, index: number, signal: AbortSignal) => Promise<number[]>,
) {
  const viewport = frame.querySelector<HTMLElement>(".model-graph-viewport")!;
  const world = frame.querySelector<HTMLElement>(".model-graph-world")!;
  const canvas = frame.querySelector("canvas")!;
  const neuronReadout = frame.querySelector<HTMLOutputElement>("#model-graph-neuron")!;
  const selectionPanel = frame.querySelector<HTMLElement>("#model-graph-selection")!;
  const selectionStatus = frame.querySelector<HTMLElement>("#model-graph-selection-status")!;
  const clearButton = frame.querySelector<HTMLButtonElement>("#model-graph-clear")!;
  const edgeLegend = frame.querySelector<HTMLElement>("#model-graph-edge-legend")!;
  const zoomLabel = frame.querySelector<HTMLOutputElement>(".model-graph-zoom")!;
  const controls = frame.querySelector<HTMLElement>(".model-graph-controls")!;
  const expand = controls.querySelector<HTMLButtonElement>("[data-graph-action=expand]")!;
  const expandLabel = expand.querySelector<HTMLElement>("[data-action-label]")!;
  const out = controls.querySelector<HTMLButtonElement>("[data-graph-action=out]")!;
  const inside = controls.querySelector<HTMLButtonElement>("[data-graph-action=in]")!;
  const pointers = new Map<number, Point>();
  let diagram: Diagram | undefined;
  let graph: ModelGraphNode[] | undefined;
  let weights: TensorView[] | undefined;
  let activations: TensorView[] | undefined;
  let traces = new Map<string, TensorView>();
  let showActivations = false;
  let hoveredNeuron: Neuron | undefined;
  let selectedNeuron: Neuron | undefined;
  let exactLinks: Synapse[] = [];
  let focusedLinks: FocusedLink[] = [];
  let focusedTotal = 0;
  let hasContributions = false;
  let loadingLinks: AbortController | undefined;
  let linksMessage = "";
  let width = 0, height = 0;
  let maxZoom = defaultMaxZoom;
  let size = { x: 0, y: 0 };
  let camera = { x: 0, y: 0, scale: 1 };
  let fitted = true;
  let moved = false;
  let origin: Point | undefined;
  let dragStart: Point | undefined;
  let drawing = 0;
  let gesture: (Point & { scale: number }) | undefined;

  function fitScale() {
    return Math.max(.02, Math.min(1.3, (size.x - 2 * padding) / width, (size.y - 2 * padding) / height));
  }

  function paint() {
    drawing = 0;
    const { x, y, scale } = camera;
    world.style.transform = `translate(${x}px, ${y}px) scale(${scale})`;
    zoomLabel.value = zoomFormat.format(scale);
    out.disabled = scale <= fitScale() / 2.5;
    inside.disabled = scale >= maxZoom;

    const ratio = window.devicePixelRatio || 1;
    const pixelWidth = Math.round(size.x * ratio), pixelHeight = Math.round(size.y * ratio);
    if (canvas.width !== pixelWidth) canvas.width = pixelWidth;
    if (canvas.height !== pixelHeight) canvas.height = pixelHeight;
    const context = canvas.getContext("2d");
    if (!context || !diagram) return;
    context.resetTransform();
    context.clearRect(0, 0, pixelWidth, pixelHeight);
    const zoomRatio = ratio * scale;
    const strokeScale = Math.min(scale, defaultMaxZoom);
    const strokeRatio = strokeScale / scale;
    context.setTransform(zoomRatio, 0, 0, zoomRatio, x * ratio, y * ratio);
    if (diagram.memberFrames.length) {
      context.fillStyle = "rgba(172, 148, 232, .06)";
      context.strokeStyle = "rgba(188, 167, 234, .18)";
      context.lineWidth = Math.max(.55, strokeScale) / scale;
      for (const { x, y, width, height } of diagram.memberFrames) {
        context.beginPath();
        context.roundRect(x, y, width, height, 9);
        context.fill();
        context.stroke();
      }
    }
    context.lineWidth = Math.max(.65, 1.45 * strokeScale) / scale;
    const arrow = Math.min(9, Math.max(4, 3 / scale)) * strokeRatio;
    for (const { start, end, via, branches, junctions, tone } of diagram.wires) {
      context.strokeStyle = context.fillStyle = lineColors[tone ?? "io"];
      context.beginPath();
      context.moveTo(start.x, start.y);
      if (!via.length) {
        const mid = (start.x + end.x) / 2;
        context.bezierCurveTo(mid, start.y, mid, end.y, end.x, end.y);
      } else {
        const path = [start, ...via, end];
        for (let i = 1; i < path.length - 1; i++) {
          const previous = path[i - 1], current = path[i], next = path[i + 1];
          const radius = Math.min(7, Math.hypot(current.x - previous.x, current.y - previous.y) / 2,
            Math.hypot(next.x - current.x, next.y - current.y) / 2);
          context.arcTo(current.x, current.y, next.x, next.y, radius);
        }
        context.lineTo(end.x, end.y);
      }
      for (const tail of branches) {
        const mid = (tail.start.x + tail.end.x) / 2;
        context.moveTo(tail.start.x, tail.start.y);
        context.bezierCurveTo(mid, tail.start.y, mid, tail.end.y, tail.end.x, tail.end.y);
      }
      context.stroke();
      context.beginPath();
      context.moveTo(end.x, end.y);
      context.lineTo(end.x - arrow, end.y - arrow * .48);
      context.lineTo(end.x - arrow, end.y + arrow * .48);
      context.closePath();
      context.fill();
      for (const junction of junctions) {
        context.beginPath();
        context.arc(junction.x, junction.y, 1.8 * strokeRatio, 0, Math.PI * 2);
        context.fill();
      }
    }
    const [left, right, top, bottom] = [-x / scale, (size.x - x) / scale, -y / scale, (size.y - y) / scale];
    const batches = new Map<string, { alpha: number; color: string; width: number; lines: Segment[] }>();
    const labels: { text: string; point: Point; color: string }[] = [];
    const focus = selectedNeuron ?? hoveredNeuron;
    function endpoint(neuron: Neuron, direction: number): Point {
      if (!neuron.boxWidth) return neuron;
      return { x: neuron.x + direction * neuron.boxWidth / 2, y: neuron.y };
    }
    function queue(link: Synapse, selected?: FocusedLink) {
      const { from, to, weight } = link;
      const incident = focus === from || focus === to;
      if (!selected && selectedNeuron && incident && weight !== undefined) return;
      const start = endpoint(from, 1);
      const end = endpoint(to, -1);
      if (end.x < left || start.x > right || Math.max(start.y, end.y) < top || Math.min(start.y, end.y) > bottom) return;
      const active = Boolean(selected) || incident;
      const value = selected?.contribution ?? weight;
      const color = (selectedNeuron && !selected) || value === undefined || value === 0
        ? "#7086a1" : value < 0 ? negative : positive;
      const band = Math.round((selected?.strength ?? link.strength) ** .65 * 4);
      const background = focus && !active;
      const compact = !active && (from.compact || to.compact);
      const key = `${color}:${weight === undefined}:${band}:${active}:${!!background}:${!!compact}`;
      if (!batches.has(key)) {
        const alpha = background ? .033 : weight === undefined ? active ? .95 : .68
          : active ? .46 + .12 * band : (showActivations ? .45 : 1) * (.11 + .095 * band);
        const width = weight === undefined ? active ? 1.2 : .9 : active ? .7 + band * .3 : .31 + band * .18;
        batches.set(key, { alpha: compact ? alpha * .45 : alpha, color, width, lines: [] });
      }
      batches.get(key)!.lines.push({ start, end });
      if (selected && scale >= 1.35 && value !== undefined && hoveredNeuron &&
          (hoveredNeuron === from || hoveredNeuron === to) && hoveredNeuron !== selectedNeuron) {
        const t = hoveredNeuron === from ? .30 : .70;
        labels.push({ text: valueFormat.format(value), point: {
          x: start.x + t * (end.x - start.x), y: start.y + t * (end.y - start.y),
        }, color });
      }
    }
    for (const link of diagram.synapses) queue(link);
    for (const link of focusedLinks) queue(link.link, link);
    for (const { alpha, color, width, lines } of batches.values()) {
      context.strokeStyle = color;
      context.lineWidth = Math.max(.35, width * strokeScale) / scale;
      context.globalAlpha = alpha;
      context.beginPath();
      for (const { start, end } of lines) {
        context.moveTo(start.x, start.y);
        context.lineTo(end.x, end.y);
      }
      context.stroke();
    }
    context.globalAlpha = 1;
    const dots = new Map<string, Neuron[]>();
    for (const neuron of diagram.neurons) {
      if (neuron.marker) continue;
      if (neuron.x < left - 6 || neuron.x > right + 6 || neuron.y < top - 6 || neuron.y > bottom + 6) continue;
      const color = neuron.color ?? (neuron.signal?.input ? "#a4c4e3" : "#c8b7ef");
      if (!dots.has(color)) dots.set(color, []);
      dots.get(color)!.push(neuron);
    }
    for (const [color, neurons] of dots) {
      context.fillStyle = color;
      context.beginPath();
      for (const { x, y, radius, compact } of neurons) {
        const r = radius < 1 ? radius : Math.max(.48 / scale, radius);
        const rx = compact ? Math.max(r, .65 / scale) : r;
        context.moveTo(x + rx, y);
        context.ellipse(x, y, rx, r, 0, 0, Math.PI * 2);
      }
      context.fill();
    }
    for (const neuron of [selectedNeuron, hoveredNeuron]) {
      if (!neuron || neuron.marker) continue;
      context.strokeStyle = "#fff4d8";
      context.lineWidth = 1.2 / scale;
      context.beginPath();
      context.arc(neuron.x, neuron.y, neuron.radius + 3 / scale, 0, Math.PI * 2);
      context.stroke();
    }
    context.font = "9px ui-monospace, monospace";
    context.textAlign = "center";
    context.textBaseline = "middle";
    for (const { text, point, color } of labels) {
      const width = context.measureText(text).width + 4;
      context.fillStyle = "#141a26";
      context.fillRect(point.x - width / 2, point.y - 5, width, 10);
      context.fillStyle = color;
      context.fillText(text, point.x, point.y);
    }
  }

  function invalidate() {
    if (!drawing) drawing = requestAnimationFrame(paint);
  }

  function fit() {
    if (!width || !height || !size.x || !size.y) return;
    fitted = true;
    const scale = fitScale();
    camera = { x: (size.x - scale * width) / 2, y: (size.y - scale * height) / 2, scale };
    invalidate();
  }

  function move(x: number, y: number) {
    fitted = false;
    camera.x = Math.min(size.x - padding, Math.max(padding - width * camera.scale, x));
    camera.y = Math.min(size.y - padding, Math.max(padding - height * camera.scale, y));
    if (hoveredNeuron) {
      hoveredNeuron = undefined;
      viewport.dataset.neuronHover = "false";
      updateNeuronReadout();
    }
    invalidate();
  }

  function zoom(factor: number, anchor = { x: size.x / 2, y: size.y / 2 }, previous = anchor) {
    const old = camera.scale;
    camera.scale = Math.min(maxZoom, Math.max(fitScale() / 2.5, old * factor));
    move(anchor.x - (previous.x - camera.x) * camera.scale / old, anchor.y - (previous.y - camera.y) * camera.scale / old);
  }

  function paintActivations() {
    if (!diagram) return;
    let active = 0;
    const colors = new Map<number, string>();
    for (const neuron of diagram.neurons) {
      const { index, signal } = neuron;
      const trace = signal && traces.get(signal.activationLayer ?? signal.layer);
      const vector = signal?.input ? trace?.input : trace;
      const value = vector?.values[index];
      neuron.activation = value;
      if (!showActivations || value === undefined) {
        neuron.color = undefined;
        neuron.marker?.style.removeProperty("--neuron-color");
        continue;
      }
      active++;
      const strength = Math.sign(value) * Math.round(16 * Math.min(1, Math.abs(value) / (vector?.limit || 1)) ** .65);
      if (!colors.has(strength)) {
        const base = strength < 0 ? [98, 186, 253] : [255, 192, 113];
        const rgb = [91, 98, 117].map((channel, i) => Math.round(channel + (base[i] - channel) * Math.abs(strength) / 16));
        colors.set(strength, `rgb(${rgb.join(",")})`);
      }
      neuron.color = colors.get(strength);
      if (neuron.color) neuron.marker?.style.setProperty("--neuron-color", neuron.color);
    }
    canvas.dataset.activated = String(active);
    updateNeuronReadout();
    invalidate();
  }

  function layout(nodes: ModelGraphNode[]) {
    const focused = world.contains(document.activeElement)
      ? (document.activeElement as HTMLElement).dataset.layer : undefined;
    diagram = layoutDiagram(nodes, weights ?? [], openLayer);
    hoveredNeuron = undefined;
    clearSelection();
    canvas.dataset.neurons = String(diagram.neurons.length);
    canvas.dataset.connections = String(diagram.synapses.length);
    world.replaceChildren(...diagram.elements);
    width = diagram.width;
    height = diagram.height;
    maxZoom = Math.max(defaultMaxZoom, 3 / diagram.minNeuronSpacing);
    paintActivations();
    fit();
    if (focused) diagram.buttons.get(focused)?.focus({ preventScroll: true });
  }

  function relative(point: Point) {
    const bounds = viewport.getBoundingClientRect();
    return { x: point.x - bounds.left, y: point.y - bounds.top };
  }

  function neuronAt(point: Point) {
    const position = relative(point);
    const x = (position.x - camera.x) / camera.scale, y = (position.y - camera.y) / camera.scale;
    let distance = Math.min(7, 5 / camera.scale);
    let closest: Neuron | undefined;
    for (const neuron of diagram?.neurons ?? []) {
      if (neuron.marker) continue;
      if (Math.abs(neuron.x - x) > distance || Math.abs(neuron.y - y) > distance) continue;
      const gap = Math.hypot(neuron.x - x, neuron.y - y);
      if (gap < distance) {
        distance = gap;
        closest = neuron;
      }
    }
    return closest;
  }

  function neuronMarker(target: EventTarget | null) {
    const marker = target instanceof Element ? target.closest(".model-graph-neuron-marker") : null;
    return marker instanceof HTMLButtonElement ? diagram?.markers.get(marker) : undefined;
  }

  function updateNeuronReadout() {
    const neuron = selectedNeuron ?? hoveredNeuron;
    const label = neuron
      ? `${neuron.stageLabel} · ${neuron.label} · нейрон ${countFormat.format(neuron.index + 1)}`
      : "Выберите нейрон";
    const activation = neuron?.activation === undefined ? "" : ` · активация ${valueFormat.format(neuron.activation)}`;
    neuronReadout.value = label + activation;
    clearButton.hidden = !selectedNeuron;
    edgeLegend.textContent = selectedNeuron && hasContributions ? "Знак вклада" : "Знак веса";
    let status = "Нажмите на точку, чтобы увидеть её связи.";
    if (selectedNeuron) {
      const count = countFormat.format(focusedLinks.length);
      const total = countFormat.format(focusedTotal);
      status = linksMessage || (hasContributions
        ? `Активные связи · ${count} из ${total}`
        : `Связи · ${count} из ${total}`);
      const inspected = hoveredNeuron !== selectedNeuron && focusedLinks.filter(({ link }) =>
        link.from === hoveredNeuron || link.to === hoveredNeuron);
      if (inspected && inspected.length === 1) {
        const { link, contribution } = inspected[0];
        if (link.weight !== undefined) status += contribution === undefined
          ? ` · вес ${valueFormat.format(link.weight)}`
          : ` · вклад ${valueFormat.format(contribution)} · вес ${valueFormat.format(link.weight)}`;
      }
    }
    if (selectionStatus.textContent !== status) selectionStatus.textContent = status;
  }

  function updateFocusedLinks() {
    if (!selectedNeuron || !diagram) return;
    const direct = diagram.synapses.filter(link => link.weight === undefined &&
      (link.from === selectedNeuron || link.to === selectedNeuron));
    const links = [...exactLinks, ...direct];
    focusedTotal = links.length;
    hasContributions = false;
    const active: { link: Synapse; contribution?: number; magnitude: number }[] = [];
    let limit = 0;
    for (const link of links) {
      const trace = link.to.signal && traces.get(link.to.signal.layer);
      const input = trace?.input?.values[link.from.index];
      const output = trace?.values[link.to.index];
      const contribution = link.weight !== undefined && input !== undefined ? Math.fround(input * link.weight) : undefined;
      const value = link.weight === undefined ? output : contribution ?? link.weight;
      if (contribution !== undefined || (link.weight === undefined && output !== undefined)) hasContributions = true;
      if (value === 0) continue;
      const magnitude = Math.abs(value ?? 0);
      if (link.weight !== undefined) limit = Math.max(limit, magnitude);
      active.push({ link, contribution, magnitude });
    }
    focusedLinks = active.map(({ link, contribution, magnitude }) => ({
      link, contribution, strength: link.weight === undefined ? 0 : magnitude / (limit || 1),
    }));
    canvas.dataset.activeLinks = String(focusedLinks.length);
    updateNeuronReadout();
    invalidate();
  }

  function clearSelection() {
    loadingLinks?.abort();
    loadingLinks = undefined;
    selectedNeuron?.marker?.setAttribute("aria-pressed", "false");
    selectedNeuron = undefined;
    exactLinks = [];
    focusedLinks = [];
    focusedTotal = 0;
    hasContributions = false;
    linksMessage = "";
    delete canvas.dataset.selectedLinks;
    delete canvas.dataset.activeLinks;
    updateNeuronReadout();
    invalidate();
  }

  async function selectNeuron(neuron: Neuron) {
    clearSelection();
    selectedNeuron = neuron;
    neuron.marker?.setAttribute("aria-pressed", "true");
    updateFocusedLinks();
    if (!neuron.connections.length) {
      updateNeuronReadout();
      return;
    }
    const controller = new AbortController();
    loadingLinks = controller;
    linksMessage = "Загружаю связи…";
    updateNeuronReadout();
    try {
      const sets = await Promise.all(neuron.connections.map(async connection => ({
        connection, values: await loadLinks(connection.layer, connection.side, neuron.index, controller.signal),
      })));
      if (controller.signal.aborted) return;
      exactLinks = sets.flatMap(({ connection, values }) => values.map((weight, i) => {
        const peer = connection.peers[i];
        const input = connection.side === "input";
        return { from: input ? neuron : peer, to: input ? peer : neuron, weight,
          strength: Math.min(1, Math.abs(weight) / (connection.limit || 1)) };
      }));
      canvas.dataset.selectedLinks = String(exactLinks.length);
      linksMessage = "";
      updateFocusedLinks();
    } catch (error) {
      if (!controller.signal.aborted) linksMessage = errorMessage(error);
    } finally {
      if (loadingLinks === controller) loadingLinks = undefined;
      if (!controller.signal.aborted) {
        updateNeuronReadout();
        invalidate();
      }
    }
  }

  clearButton.addEventListener("click", () => {
    clearSelection();
    viewport.focus({ preventScroll: true });
  });

  viewport.addEventListener("wheel", event => {
    if (!graph || gesture) return;
    const mode = event.deltaMode;
    const unit = mode === 1 ? 16 : mode === 2 ? size.y : 1;
    if (event.ctrlKey || (mode !== 0 && !event.deltaX)) {
      event.preventDefault();
      const pixels = event.deltaY * unit;
      zoom(Math.exp(-Math.max(-180, Math.min(180, pixels)) / 180), relative({ x: event.clientX, y: event.clientY }));
    } else if (camera.scale > fitScale() + 1e-6) {
      event.preventDefault();
      move(camera.x - event.deltaX * unit, camera.y - event.deltaY * unit);
    }
  }, { passive: false });

  viewport.addEventListener("gesturestart", rawEvent => {
    if (!graph) return;
    const event = rawEvent as WebKitGestureEvent;
    event.preventDefault();
    gesture = { ...relative({ x: event.clientX, y: event.clientY }), scale: 1 };
  }, { passive: false });
  viewport.addEventListener("gesturechange", rawEvent => {
    const event = rawEvent as WebKitGestureEvent;
    if (!gesture || !Number.isFinite(event.scale) || event.scale <= 0) return;
    event.preventDefault();
    zoom(event.scale / gesture.scale, gesture);
    gesture.scale = event.scale;
  }, { passive: false });
  viewport.addEventListener("gestureend", event => {
    if (!gesture) return;
    event.preventDefault();
    gesture = undefined;
  }, { passive: false });

  viewport.addEventListener("pointerdown", event => {
    if (!graph || event.button !== 0) return;
    const point = { x: event.clientX, y: event.clientY };
    if (!pointers.size) {
      moved = false;
      dragStart = point;
      origin = { x: camera.x, y: camera.y };
    }
    pointers.set(event.pointerId, point);
    (event.target as Element).setPointerCapture(event.pointerId);
  });

  viewport.addEventListener("pointermove", event => {
    const previous = pointers.get(event.pointerId);
    const point = { x: event.clientX, y: event.clientY };
    if (!previous || !dragStart || !origin) {
      const neuron = neuronMarker(event.target) ?? neuronAt(point);
      if (hoveredNeuron !== neuron) {
        hoveredNeuron = neuron;
        viewport.dataset.neuronHover = String(Boolean(neuron));
        updateNeuronReadout();
        invalidate();
      }
      return;
    }
    const other = [...pointers].find(([id]) => id !== event.pointerId)?.[1];
    pointers.set(event.pointerId, point);
    const dx = point.x - dragStart.x, dy = point.y - dragStart.y;
    if (!moved && !other && Math.hypot(dx, dy) < 4) return;
    moved = true;
    hoveredNeuron = undefined;
    updateNeuronReadout();
    viewport.dataset.dragging = "true";
    if (other) {
      const before = Math.hypot(previous.x - other.x, previous.y - other.y);
      const after = Math.hypot(point.x - other.x, point.y - other.y);
      const center = (a: Point, b: Point) => relative({ x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 });
      zoom(after / Math.max(1, before), center(point, other), center(previous, other));
    } else {
      move(origin.x + dx, origin.y + dy);
    }
  });

  viewport.addEventListener("pointerleave", () => {
    hoveredNeuron = undefined;
    viewport.dataset.neuronHover = "false";
    updateNeuronReadout();
    invalidate();
  });

  function endDrag(event: PointerEvent) {
    if (!pointers.delete(event.pointerId)) return;
    dragStart = pointers.values().next().value;
    origin = { x: camera.x, y: camera.y };
    if (!pointers.size) viewport.dataset.dragging = "false";
  }

  viewport.addEventListener("pointerup", endDrag);
  viewport.addEventListener("pointercancel", endDrag);
  viewport.addEventListener("lostpointercapture", endDrag);
  viewport.addEventListener("click", event => {
    if (!moved || event.detail === 0) return;
    event.stopPropagation();
    event.preventDefault();
  }, true);
  viewport.addEventListener("click", event => {
    const marker = neuronMarker(event.target);
    if (!marker && event.target instanceof Element && event.target.closest("button")) return;
    const neuron = marker ?? neuronAt({ x: event.clientX, y: event.clientY });
    if (neuron && neuron !== selectedNeuron) void selectNeuron(neuron);
    else clearSelection();
  });

  viewport.addEventListener("keydown", event => {
    if (!graph || event.ctrlKey || event.metaKey || event.altKey) return;
    switch (event.key) {
      case "ArrowLeft": move(camera.x + 45, camera.y); break;
      case "ArrowRight": move(camera.x - 45, camera.y); break;
      case "ArrowUp": move(camera.x, camera.y + 45); break;
      case "ArrowDown": move(camera.x, camera.y - 45); break;
      case "+": case "=": zoom(1.3); break;
      case "-": zoom(1 / 1.3); break;
      case "0": case "Home": fit(); break;
      case "Escape": clearSelection(); return;
      default: return;
    }
    event.preventDefault();
  });
  viewport.addEventListener("focusin", event => {
    if (!(event.target instanceof HTMLElement) || !event.target.matches("button:focus-visible")) return;
    const bounds = viewport.getBoundingClientRect(), button = event.target.getBoundingClientRect();
    if (button.left >= bounds.left && button.right <= bounds.right &&
        button.top >= bounds.top && button.bottom <= bounds.bottom) return;
    move(camera.x + bounds.left + (bounds.width - button.width) / 2 - button.left,
      camera.y + bounds.top + (bounds.height - button.height) / 2 - button.top);
  });

  out.addEventListener("click", () => zoom(1 / 1.3));
  inside.addEventListener("click", () => zoom(1.3));
  controls.querySelector("[data-graph-action=fit]")!.addEventListener("click", fit);
  expand.hidden = !document.fullscreenEnabled;
  expand.addEventListener("click", () => {
    const action = document.fullscreenElement === frame ? document.exitFullscreen() : frame.requestFullscreen();
    void action.catch(() => {});
  });
  document.addEventListener("fullscreenchange", () => {
    expandLabel.textContent = document.fullscreenElement === frame ? "Выйти из полноэкранного режима" : "На весь экран";
  });

  new ResizeObserver(() => {
    const next = { x: viewport.clientWidth, y: viewport.clientHeight };
    if (!next.x || !next.y) return;
    const delta = { x: next.x - size.x, y: next.y - size.y };
    size = next;
    if (fitted) fit();
    else move(camera.x + delta.x / 2, camera.y + delta.y / 2);
  }).observe(viewport);

  return {
    render(next: ModelGraphNode[] | undefined, nextWeights?: TensorView[], nextActivations?: TensorView[]) {
      const needsLayout = next !== graph || nextWeights !== weights;
      const newActivations = activations !== nextActivations;
      weights = nextWeights;
      activations = nextActivations;
      if (!needsLayout) {
        if (newActivations) {
          traces = new Map(activations?.map(layer => [layer.name, layer]));
          paintActivations();
          updateFocusedLinks();
        }
        return;
      }
      traces = new Map(activations?.map(layer => [layer.name, layer]));
      graph = next;
      controls.hidden = !graph;
      viewport.hidden = !graph;
      selectionPanel.hidden = !graph;
      if (graph) {
        size = { x: viewport.clientWidth, y: viewport.clientHeight };
        layout(graph);
      } else {
        world.replaceChildren();
        diagram = undefined;
        hoveredNeuron = undefined;
        clearSelection();
      }
    },
    select(name?: string) {
      for (const [id, button] of diagram?.buttons ?? []) button.setAttribute("aria-pressed", String(id === name));
    },
    setActivations(show: boolean) {
      if (show === showActivations) return;
      showActivations = show;
      paintActivations();
    },
    setResult(text: string) {
      const output = world.querySelector<HTMLOutputElement>(".model-graph-result");
      if (!output) return;
      output.value = text;
      output.hidden = !text;
    },
    focus(name: string) {
      diagram?.buttons.get(name)?.focus({ preventScroll: true });
    },
  };
}
