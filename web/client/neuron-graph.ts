import { request } from "./api.js";
import type { InferenceHead, NeuronSide, TensorView, WeightNetwork } from "./contracts.js";
import { errorMessage, get } from "./dom.js";

type Neuron = { x: number; y: number; index: number; side: NeuronSide };
type Edge = { from: Neuron; to: Neuron; value: number };
type FocusedNeuron = Pick<Neuron, "side" | "index">;
type Layer = {
  head: InferenceHead;
  name: string;
  revision: string;
  network: WeightNetwork;
  activation?: TensorView;
};

const number = new Intl.NumberFormat("ru", { maximumSignificantDigits: 6, signDisplay: "exceptZero" });
const nodeNumber = new Intl.NumberFormat("ru");
const negative = "#62bafd";
const positive = "#ffc071";
const pageSize = 10;

function weightLabel(value: number) {
  return value !== 0 && Math.abs(value) < .0001 ? value.toExponential(3).replace(".", ",") : number.format(value);
}

function coordinates(width: number, height: number, indices: number[], side: NeuronSide, labels: boolean): Neuron[] {
  const across = labels ? 46 : 7;
  const inset = labels ? 18 : 6;
  return indices.map((index, i) => ({
    index, side,
    x: side === "input" ? across : width - across,
    y: indices.length < 2 ? height / 2 : inset + i * (height - 2 * inset) / (indices.length - 1),
  }));
}

function weightEdges(network: WeightNetwork, width: number, height: number, labels: boolean) {
  const inputs = coordinates(width, height, network.inputs, "input", labels);
  const outputs = coordinates(width, height, network.outputs, "output", labels);
  return {
    neurons: [...inputs, ...outputs],
    edges: outputs.flatMap((to, row) => inputs.map((from, column): Edge => ({
      from, to, value: network.values[row * inputs.length + column],
    }))),
  };
}

function color(value: number) {
  return value < 0 ? negative : value > 0 ? positive : "#969cb2";
}

function drawNetwork(
  canvas: HTMLCanvasElement,
  width: number,
  height: number,
  network: WeightNetwork,
  activation?: TensorView,
  options?: { neuron?: FocusedNeuron; edge?: Edge },
) {
  const labels = options !== undefined;
  const ratio = Math.max(2, window.devicePixelRatio || 1);
  const pixelWidth = Math.round(width * ratio), pixelHeight = Math.round(height * ratio);
  if (canvas.width !== pixelWidth) canvas.width = pixelWidth;
  if (canvas.height !== pixelHeight) canvas.height = pixelHeight;
  const context = canvas.getContext("2d");
  const layout = weightEdges(network, width, height, labels);
  if (!context) return layout;
  context.setTransform(ratio, 0, 0, ratio, 0, 0);
  context.clearRect(0, 0, width, height);
  const radius = labels ? 5 : 2.45;
  const intensity = (value: number, limit: number) => Math.min(1, Math.abs(value) / (limit || 1)) ** .65;
  const edges = [...layout.edges].sort((a, b) => Math.abs(a.value) - Math.abs(b.value));
  const selectedEdge = options?.edge;
  for (const edge of selectedEdge ? [...edges, selectedEdge] : edges) {
    const strength = intensity(edge.value, network.limit);
    const focused = edge === selectedEdge;
    context.globalAlpha = focused ? 1 : (selectedEdge ? .29 : 1) * (.10 + .68 * strength);
    context.lineWidth = focused ? 2.6 : .43 + 1.16 * strength;
    context.strokeStyle = color(edge.value);
    context.beginPath();
    context.moveTo(edge.from.x, edge.from.y);
    context.lineTo(edge.to.x, edge.to.y);
    context.stroke();
  }
  context.globalAlpha = 1;
  context.font = "11px ui-monospace, monospace";
  context.textBaseline = "middle";
  if (labels && (network.inputs.length === 1 || network.outputs.length === 1)) {
    const fanOut = network.inputs.length === 1;
    context.textAlign = "left";
    for (const edge of layout.edges) {
      const peer = fanOut ? edge.to : edge.from;
      const label = weightLabel(edge.value);
      const labelWidth = context.measureText(label).width;
      const left = peer.x + (fanOut ? -labelWidth - 16 : 16);
      context.fillStyle = "#141a26";
      context.fillRect(left - 3, peer.y - 7, labelWidth + 6, 14);
      context.fillStyle = color(edge.value);
      context.fillText(label, left, peer.y);
    }
  }
  for (const neuron of layout.neurons) {
    const output = neuron.side === "output";
    const active = neuron.index === options?.neuron?.index && neuron.side === options.neuron.side;
    const incident = selectedEdge && (output ? neuron.index === selectedEdge.to.index : neuron.index === selectedEdge.from.index);
    const value = output ? activation?.values[neuron.index] : undefined;
    context.fillStyle = value === undefined ? output ? "#bdaaff" : "#c2cfef" : color(value);
    context.globalAlpha = value === undefined ? 1 : .45 + .55 * intensity(value, activation!.limit);
    context.beginPath();
    context.arc(neuron.x, neuron.y, radius, 0, 2 * Math.PI);
    context.fill();
    context.globalAlpha = 1;
    if (active || incident) {
      context.lineWidth = 1.5;
      context.strokeStyle = "#fff";
      context.beginPath();
      context.arc(neuron.x, neuron.y, radius + 2.5, 0, 2 * Math.PI);
      context.stroke();
    }
    if (labels) {
      context.fillStyle = active || incident ? "#fff" : "#c3cbe0";
      context.textAlign = output ? "left" : "right";
      context.fillText(String(neuron.index + 1), neuron.x + (output ? 11 : -11), neuron.y);
    }
  }
  return layout;
}

export async function loadNeuronWeights(
  { head, layer, side, index, revision }: {
    head: InferenceHead; layer: string; side: NeuronSide; index: number; revision: string;
  },
  signal: AbortSignal,
): Promise<number[]> {
  const params = new URLSearchParams({head, layer, side, index: String(index), revision});
  const response = await request(`/api/inference/weights/links?${params}`, { signal });
  return response.json();
}

function edgeDistance(edge: Edge, x: number, y: number) {
  const dx = edge.to.x - edge.from.x, dy = edge.to.y - edge.from.y;
  const t = Math.max(0, Math.min(1, ((x - edge.from.x) * dx + (y - edge.from.y) * dy) / (dx * dx + dy * dy)));
  return Math.hypot(x - edge.from.x - t * dx, y - edge.from.y - t * dy);
}

export function setupNeuronGraph() {
  const panel = get("neuron-network");
  const form = get("neuron-network-form", "form");
  const canvas = get("neuron-network-canvas", "canvas");
  const sideInput = get("neuron-network-side", "select");
  const indexInput = get("neuron-network-index", "input");
  const overview = get("neuron-network-overview", "button");
  const status = get("neuron-network-status");
  const dimensions = get("neuron-network-dimensions");
  const readout = get("neuron-network-readout", "output");
  const pagination = get("neuron-network-pagination");
  const pageLabel = get("neuron-network-page");
  const prev = get("neuron-network-prev", "button");
  const next = get("neuron-network-next", "button");
  let layer: Layer | undefined;
  let neuron: FocusedNeuron | undefined;
  let links: { index: number; value: number }[] | undefined;
  let limit = 0;
  let page = 0;
  let hovered: Edge | undefined;
  let layout: ReturnType<typeof weightEdges> | undefined;
  let pending: AbortController | undefined;

  function applyLimit() {
    if (!layer) return;
    indexInput.max = String(layer.network.shape[sideInput.value === "output" ? 0 : 1]);
    if (indexInput.valueAsNumber > Number(indexInput.max)) indexInput.value = indexInput.max;
  }

  function paint() {
    if (!layer || !canvas.clientWidth) return;
    let network = layer.network;
    if (neuron && links) {
      const visible = links.slice(page * pageSize, (page + 1) * pageSize);
      const indices = visible.map(link => link.index);
      network = {
        shape: network.shape,
        inputs: neuron.side === "input" ? [neuron.index] : indices,
        outputs: neuron.side === "output" ? [neuron.index] : indices,
        values: visible.map(link => link.value),
        limit,
      };
    }
    layout = drawNetwork(canvas, canvas.clientWidth, canvas.clientHeight, network, layer.activation, {
      neuron, edge: hovered,
    });
  }

  function showPage(index: number) {
    const pages = links ? Math.ceil(links.length / pageSize) : 0;
    page = Math.max(0, Math.min(pages - 1, index));
    prev.disabled = page === 0;
    next.disabled = page >= pages - 1;
    pagination.hidden = !links;
    pageLabel.textContent = links ? `${page * pageSize + 1}–${Math.min(links.length, (page + 1) * pageSize)} из ${links.length}` : "";
    overview.hidden = !neuron;
    hovered = undefined;
    readout.value = "Нажмите на нейрон или наведите на связь.";
    paint();
  }

  function reset() {
    pending?.abort();
    neuron = links = undefined;
    status.textContent = "";
    showPage(0);
  }

  async function loadNeuron(side: NeuronSide, index: number) {
    if (!layer) return;
    pending?.abort();
    const controller = new AbortController();
    pending = controller;
    neuron = {side, index};
    links = undefined;
    status.textContent = "Загружаю связи…";
    showPage(0);
    try {
      const values = await loadNeuronWeights({head: layer.head, layer: layer.name, revision: layer.revision, side, index}, controller.signal);
      if (controller.signal.aborted) return;
      links = values.map((value, index) => ({ index, value })).sort((a, b) => Math.abs(b.value) - Math.abs(a.value));
      limit = Math.abs(links[0]?.value ?? 0);
      status.textContent = "Связи упорядочены по модулю веса.";
      showPage(0);
    } catch (error) {
      if (!controller.signal.aborted) status.textContent = errorMessage(error);
    } finally {
      if (pending === controller) pending = undefined;
    }
  }

  function point(event: PointerEvent | MouseEvent) {
    const box = canvas.getBoundingClientRect();
    return { x: event.clientX - box.left, y: event.clientY - box.top };
  }

  function nearestNeuron(x: number, y: number) {
    return layout?.neurons.find(node => Math.hypot(x - node.x, y - node.y) < 11);
  }

  canvas.addEventListener("pointermove", event => {
    if (!layout) return;
    const {x, y} = point(event);
    const pointerNeuron = nearestNeuron(x, y);
    hovered = undefined;
    if (pointerNeuron) {
      const label = pointerNeuron.side === "input" ? "Вход" : "Выход";
      const value = pointerNeuron.side === "output" ? layer?.activation?.values[pointerNeuron.index] : undefined;
      readout.value = `${label} ${nodeNumber.format(pointerNeuron.index + 1)}${value === undefined ? "" : ` · активация ${weightLabel(value)}`}`;
    } else {
      let distance = 7;
      for (const edge of layout.edges) {
        const candidate = edgeDistance(edge, x, y);
        if (candidate < distance) {
          distance = candidate;
          hovered = edge;
        }
      }
      readout.value = hovered
        ? `${hovered.from.index + 1} → ${hovered.to.index + 1} · вес ${weightLabel(hovered.value)}`
        : "Нажмите на нейрон или наведите на связь.";
    }
    canvas.style.cursor = pointerNeuron ? "pointer" : "crosshair";
    paint();
  });
  canvas.addEventListener("pointerleave", () => {
    hovered = undefined;
    paint();
  });
  canvas.addEventListener("click", event => {
    const {x, y} = point(event);
    const selected = nearestNeuron(x, y);
    if (!selected) return;
    sideInput.value = selected.side;
    indexInput.value = String(selected.index + 1);
    applyLimit();
    void loadNeuron(selected.side, selected.index);
  });
  sideInput.addEventListener("change", applyLimit);
  form.addEventListener("submit", event => {
    event.preventDefault();
    void loadNeuron(sideInput.value === "input" ? "input" : "output", indexInput.valueAsNumber - 1);
  });
  overview.addEventListener("click", reset);
  prev.addEventListener("click", () => showPage(page - 1));
  next.addEventListener("click", () => showPage(page + 1));
  new ResizeObserver(paint).observe(canvas);

  return (selected: Layer | undefined) => {
    panel.hidden = !selected;
    if (!selected) {
      if (layer) {
        layer = undefined;
        reset();
      }
      return;
    }
    const changed = !layer || selected.head !== layer.head || selected.name !== layer.name || selected.revision !== layer.revision;
    layer = selected;
    if (changed) {
      const [outputs, inputs] = layer.network.shape;
      dimensions.textContent = `Входы ${nodeNumber.format(inputs)} · выходы ${nodeNumber.format(outputs)}`;
      sideInput.value = "output";
      indexInput.value = "1";
      applyLimit();
      reset();
    } else {
      paint();
    }
  };
}
