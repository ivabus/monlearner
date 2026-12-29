import { json } from "./api.js";
import type { InferenceHead, InferenceResult, ModelGraphNode, ModelWeights, TensorView } from "./contracts.js";
import { errorMessage, get } from "./dom.js";
import { followingGelu } from "./inference-diagram.js";
import { setupModelGraph } from "./inference-graph.js";
import { loadNeuronWeights, setupNeuronGraph } from "./neuron-graph.js";

type Mode = "weights" | "activations";

const numeric = new Intl.NumberFormat("ru", { maximumSignificantDigits: 4 });
const integers = new Intl.NumberFormat("ru");
const percent = new Intl.NumberFormat("ru", { style: "percent", maximumFractionDigits: 1 });
const neutral = [25, 30, 43];
const negative = [80, 178, 246];
const positive = [255, 184, 96];

function valueLabel(value: number) {
  if (value === 0) return "0";
  return Math.abs(value) < .0001
    ? value.toExponential(2).replace(".", ",")
    : numeric.format(value);
}

function setupTensor() {
  const data = get("inspector-data");
  const canvas = data.querySelector("canvas")!;
  const cursor = data.querySelector<HTMLElement>(".inspector-cursor")!;
  const dimensions = data.querySelector("figcaption")!;
  const range = data.querySelector<HTMLElement>(".inspector-range")!;
  const low = data.querySelector<HTMLElement>("[data-scale=min]")!;
  const high = data.querySelector<HTMLElement>("[data-scale=max]")!;
  const output = data.querySelector("output")!;
  let mode: Mode = "weights";
  let tensor: TensorView | undefined;
  let cell: { row: number; column: number } | undefined;

  function clearCell() {
    cell = undefined;
    cursor.hidden = true;
    output.value = "Наведите на ячейку, чтобы увидеть значение";
  }

  function showCell(row: number, column: number) {
    if (!tensor) return;
    const index = row * canvas.width + column;
    if (tensor.values[index] === undefined || (cell?.row === row && cell.column === column)) return;
    cell = { row, column };
    cursor.hidden = false;
    cursor.style.left = `${100 * column / canvas.width}%`;
    cursor.style.top = `${100 * row / canvas.height}%`;
    const value = valueLabel(tensor.values[index]);
    if (mode === "activations") {
      output.value = `Элемент ${integers.format(index + 1)} · ${value}`;
      return;
    }
    const indexes = (offset: number, total: number, cells: number) => {
      const start = Math.floor(offset * total / cells) + 1;
      const end = Math.ceil((offset + 1) * total / cells);
      return start === end ? integers.format(start) : `${integers.format(start)}–${integers.format(end)}`;
    };
    output.value = `Строка ${indexes(row, tensor.shape[0], canvas.height)} · столбец ${indexes(column, tensor.shape[1], canvas.width)} · ${value}`;
  }

  function draw(label: string) {
    if (!tensor) return;
    const { grid, shape, limit, range: [min, max], values } = tensor;
    const activation = mode === "activations";
    const columns = activation ? Math.min(64, values.length) : grid[1];
    const rows = activation ? Math.ceil(values.length / columns) : grid[0];
    canvas.width = columns;
    canvas.height = rows;
    canvas.setAttribute("aria-label", `${label}. Стрелки перемещают указатель по ячейкам.`);
    canvas.parentElement!.style.height = `${Math.min(132, Math.max(26, rows * 8))}px`;
    cursor.style.width = `${100 / columns}%`;
    cursor.style.height = `${100 / rows}%`;
    clearCell();

    const context = canvas.getContext("2d");
    if (context) {
      const pixels = context.createImageData(columns, rows);
      values.forEach((value, index) => {
        const color = value < 0 ? negative : positive;
        const intensity = Math.min(1, Math.abs(value) / (limit || 1));
        for (let channel = 0; channel < 3; channel++) {
          pixels.data[index * 4 + channel] = neutral[channel] + intensity * (color[channel] - neutral[channel]);
        }
        pixels.data[index * 4 + 3] = 255;
      });
      context.putImageData(pixels, 0, 0);
    }
    const reduced = grid[0] !== shape[0] || grid[1] !== shape[1];
    dimensions.textContent = activation
      ? `Элементов · ${integers.format(values.length)}`
      : `${shape.map(value => integers.format(value)).join(" × ")}${reduced ? ` · карта ${grid.join(" × ")}` : ""}`;
    low.textContent = valueLabel(-limit);
    high.textContent = valueLabel(limit);
    range.textContent = `Мин. ${valueLabel(min)} · макс. ${valueLabel(max)}`;
  }

  canvas.addEventListener("pointermove", event => {
    const bounds = canvas.getBoundingClientRect();
    const column = Math.min(canvas.width - 1, Math.floor((event.clientX - bounds.left) / bounds.width * canvas.width));
    const row = Math.min(canvas.height - 1, Math.floor((event.clientY - bounds.top) / bounds.height * canvas.height));
    showCell(row, column);
  });
  canvas.addEventListener("pointerleave", clearCell);
  canvas.addEventListener("blur", clearCell);
  canvas.addEventListener("keydown", event => {
    if (event.ctrlKey || event.metaKey || event.altKey) return;
    const moves: Record<string, [number, number]> = { ArrowLeft: [0, -1], ArrowRight: [0, 1], ArrowUp: [-1, 0], ArrowDown: [1, 0] };
    const move = moves[event.key];
    if (!move) return;
    event.preventDefault();
    if (!cell) {
      showCell(0, 0);
      return;
    }
    const row = Math.max(0, Math.min(canvas.height - 1, cell.row + move[0]));
    const column = Math.max(0, Math.min(canvas.width - 1, cell.column + move[1]));
    showCell(row, column);
  });

  return (nextMode: Mode, nextTensor: TensorView | undefined, label: string) => {
    if (nextMode === mode && nextTensor === tensor) return;
    mode = nextMode;
    tensor = nextTensor;
    data.hidden = !tensor;
    draw(label);
  };
}

export function setupInspector() {
  const status = get("inspector-status");
  const retry = get("inspector-retry", "button");
  const detail = get("model-graph-details");
  const title = get("inspector-layer-title");
  const group = get("inspector-layer-group");
  const blank = get("inspector-empty");
  const frame = get("model-graph-frame");
  const activationToggle = get("model-graph-activations", "input");
  const activationStatus = get("model-graph-activation-status");
  const viewport = frame.querySelector(".model-graph-viewport")!;
  const modes = get("inspector-modes", "fieldset");
  const weightsMode = modes.querySelector<HTMLInputElement>("[value=weights]")!;
  const activationsMode = modes.querySelector<HTMLInputElement>("[value=activations]")!;
  const tensor = setupTensor();
  const neuronGraph = setupNeuronGraph();
  let head: InferenceHead = "x";
  let mode: Mode = "weights";
  let selection: { node: ModelGraphNode; name: string } | undefined;
  let weights: ModelWeights | undefined;
  let result: InferenceResult | null = null;
  let requestedRevision = "";
  let loading = false;
  let pending = false;
  let problem = "";

  const graph = setupModelGraph(
    frame,
    (node, name) => {
      selection = { node, name };
      render();
      title.focus({ preventScroll: true });
      if (detail.getBoundingClientRect().top >= viewport.getBoundingClientRect().bottom) {
        detail.scrollIntoView({ block: "nearest" });
      }
    },
    (layer, side, index, signal) => {
      const snapshot = modelWeights(head === "import" ? "import" : "xy");
      if (!snapshot) return Promise.reject(new Error("Чекпойнт не загружен."));
      return loadNeuronWeights({ head, layer, side, index, revision: snapshot.revision }, signal);
    },
  );

  function modelWeights(kind: "xy" | "import") {
    const weightsForHead = weights?.[kind];
    const revision = kind === "import" ? result?.recommendation?.revision : result?.model_revision;
    return !revision || revision === weightsForHead?.revision ? weightsForHead : null;
  }

  function needsWeights() {
    if (!result) return false;
    const hasXY = result.has_xy ?? result.recommendation?.has_xy ?? weights?.has_xy;
    if (hasXY === false) return !modelWeights("import");
    return !modelWeights("xy") || (!!result.recommendation && !modelWeights("import"));
  }

  function render() {
    const snapshot = modelWeights(head === "import" ? "import" : "xy");
    const nodes = snapshot?.graphs?.[head];
    const trace = result?.activations?.[head];
    graph.render(nodes, snapshot?.layers[head], trace);
    graph.setActivations(activationToggle.checked);
    const prediction = !result ? undefined : head === "import" ? result.recommendation?.score : result[head];
    const formatter = head === "import" && result?.recommendation?.mode !== "regression" ? percent : numeric;
    graph.setResult(prediction === undefined ? "" : formatter.format(prediction));
    activationStatus.hidden = !activationToggle.checked;
    activationStatus.textContent = trace?.length ? "Цвет нейрона показывает знак активации, яркость — её величину в слое."
      : pending ? "Рассчитываю активации…" : !result ? "Рассчитайте прогноз, чтобы увидеть активации." : "Активации модели недоступны.";
    status.dataset.error = String(Boolean(problem));
    status.textContent = nodes ? "" : problem || (loading ? "Загрузка схемы модели…" : snapshot
      ? "Схема модели недоступна." : "Чекпойнт не загружен.");
    retry.hidden = !problem;
    get("model-graph-help").hidden = !nodes;
    graph.select(selection?.name);
    detail.hidden = !nodes || !selection;
    if (!selection || !nodes) {
      neuronGraph(undefined);
      return;
    }

    const selected = selection;
    const node = nodes.find(item => item.id === selected.node.id);
    const layerIndex = node?.layers.findIndex(item => item.name === selected.name) ?? -1;
    const layer = node?.layers[layerIndex];
    if (!node || !layer) {
      selection = undefined;
      detail.hidden = true;
      graph.select();
      neuronGraph(undefined);
      return;
    }
    const gelu = followingGelu(node.layers, layerIndex);
    const label = gelu ? `${layer.label} + GELU` : layer.label;
    title.textContent = label;
    group.textContent = node.label;
    const weight = snapshot?.layers[head]?.find(item => item.name === layer.name);
    const activation = trace?.find(item => item.name === (gelu ?? layer.name));
    const showing = weight ? mode : "activations";
    weightsMode.disabled = !weight;
    weightsMode.checked = showing === "weights";
    activationsMode.checked = showing === "activations";
    const view = showing === "weights" ? weight : activation;
    const network = showing === "weights" ? weight?.network : undefined;
    neuronGraph(network && snapshot ? { head, name: selected.name, revision: snapshot.revision, network, activation } : undefined);
    blank.textContent = view
      ? !network && showing === "weights" && view.shape.some((size, index) => size !== view.grid[index])
        ? "Цвет блока показывает вес с наибольшим модулем." : ""
      : pending ? "Рассчитываю активации…" : !result ? "Рассчитайте прогноз для изображения." : "Активации слоя недоступны.";
    tensor(showing, network ? undefined : view, label);
  }

  function closeDetails() {
    if (!selection) return;
    const { name } = selection;
    selection = undefined;
    render();
    graph.focus(name);
  }

  async function loadWeights() {
    if (loading) return;
    const revision = requestedRevision;
    loading = true;
    problem = "";
    render();
    try {
      weights = await json<ModelWeights>("/api/inference/weights");
    } catch (error) {
      problem = errorMessage(error);
    } finally {
      loading = false;
      if (requestedRevision !== revision && needsWeights()) void loadWeights();
      else render();
    }
  }

  modes.addEventListener("change", event => {
    const control = event.target as HTMLInputElement;
    mode = control.value === "activations" ? "activations" : "weights";
    render();
  });
  activationToggle.addEventListener("change", render);
  get("inspector-heads").addEventListener("change", event => {
    const { value } = event.target as HTMLInputElement;
    if (value !== "x" && value !== "y" && value !== "import") return;
    head = value;
    selection = undefined;
    render();
  });
  get("inspector-close", "button").addEventListener("click", closeDetails);
  detail.addEventListener("keydown", event => {
    if (event.ctrlKey || event.metaKey || event.altKey) return;
    if (event.key === "Escape" && document.fullscreenElement !== frame) closeDetails();
  });
  retry.addEventListener("click", () => void loadWeights());
  void loadWeights();
  return (prediction: InferenceResult | null, calculating = false) => {
    result = prediction;
    requestedRevision = prediction ? `${prediction.model_revision}:${prediction.recommendation?.revision ?? ""}` : "";
    pending = calculating;
    render();
    if (needsWeights()) void loadWeights();
  };
}
