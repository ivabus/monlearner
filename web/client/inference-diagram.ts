import type { ModelGraphLayer, ModelGraphNode, NeuronSide, TensorView, WeightNetwork } from "./contracts.js";

type Point = { x: number; y: number };
type Bounds = Point & { width: number; height: number };
type Signal = { layer: string; input: boolean; activationLayer?: string };
type Port = {
  label: string;
  detail: string;
  count?: number;
  span: number;
  signal?: Signal;
  width: number;
  x: number;
  y: number;
  rank: number;
  stageId: string;
  member?: Bounds;
  weightSource?: Port;
  hideCaption?: boolean;
  captionBelow?: boolean;
  captionX?: number;
  nodes: Neuron[];
};
type Stage = { model: ModelGraphNode; rank: number; ports: Port[] };
type Link = { from: Port; to: Port; network?: WeightNetwork; identity?: boolean; tone?: ModelGraphNode["tone"] };

type MatrixEnd = { layer: string; side: NeuronSide; peers: Neuron[]; limit: number };
export type Neuron = Point & {
  index: number;
  label: string;
  stageLabel: string;
  signal?: Signal;
  radius: number;
  compact?: boolean;
  boxWidth?: number;
  marker?: HTMLButtonElement;
  connections: MatrixEnd[];
  activation?: number;
  color?: string;
};
export type Synapse = { from: Neuron; to: Neuron; weight?: number; strength: number };
export type Wire = {
  start: Point;
  end: Point;
  via: Point[];
  branches: { start: Point; end: Point }[];
  junctions: Point[];
  tone?: ModelGraphNode["tone"];
};
export type Diagram = {
  elements: HTMLElement[];
  memberFrames: Bounds[];
  buttons: Map<string, HTMLButtonElement>;
  markers: Map<HTMLButtonElement, Neuron>;
  wires: Wire[];
  synapses: Synapse[];
  neurons: Neuron[];
  minNeuronSpacing: number;
  width: number;
  height: number;
};

const minimumPortWidth = 91;
const portGap = 9;
const rankGap = 45;
const stageGap = 21;
const memberSidePadding = 10;
const memberTopPadding = 8;
const memberBottomPadding = 5;
const edgeCaptionWidth = 76;
const importCaptionWidth = 70;
const compactVectorSize = 1500;
const countFormat = new Intl.NumberFormat("ru");

function neuronSpan(count: number) {
  if (count < 2) return 0;
  if (count <= 32) return Math.min(220, (count - 1) * 16);
  return Math.min(880, Math.max(220, (count - 1) * 3));
}

function canReuse(port: Port | undefined, count: number): port is Port {
  return port?.count === count;
}

function weightedSpan(source: Port, target: Port, sourceX = source.x, targetX = target.x) {
  const left = sourceX + (source.count === 1 ? source.width / 2 : 0);
  const right = targetX - (target.count === 1 ? target.width / 2 : 0);
  return { left, right, center: (left + right) / 2 };
}

function ratingOffset(ports: Port[], width: number) {
  const positions = new Map<Port, number>();
  const centers: number[] = [];
  let x = 0;
  for (const port of ports) {
    const center = x + port.width / 2;
    positions.set(port, center);
    const source = port.weightSource;
    const from = source && positions.get(source);
    if (source && from !== undefined) centers.push(weightedSpan(source, port, from, center).center);
    x += port.width + portGap;
  }
  return centers.length ? width / 2 - (centers[0] + centers.at(-1)!) / 2 : 0;
}

export function followingGelu(layers: ModelGraphLayer[], index: number) {
  const next = layers[index + 1];
  return layers[index]?.label === "Linear" && next?.label === "GELU" ? next.name : null;
}

export function layoutDiagram(
  model: ModelGraphNode[],
  weights: TensorView[],
  openLayer: (node: ModelGraphNode, name: string) => void,
): Diagram {
  const stages = new Map<string, Stage>();
  const weightsByName = new Map(weights.map(layer => [layer.name, layer.network]));
  const ranks: Stage[][] = [];
  const links: Link[] = [];

  for (const node of model) {
    const parents = node.inputs.map(id => stages.get(id)!);
    const rank = Math.max(0, ...parents.map(parent => parent.rank + 1));
    const stage = { model: node, rank, ports: [] } as Stage;
    const bound = new Set<string>();
    let previous: Port | undefined;
    if (parents.length === 1 && !node.layers.some(layer => layer.sources?.length)) {
      previous = parents[0].ports.at(-1);
      bound.add(parents[0].model.id);
    }

    function append(label: string, detail: string, count?: number, signal?: Signal) {
      const port: Port = {
        label, detail, count, signal, span: neuronSpan(count ?? 0), width: minimumPortWidth, x: 0, y: 0,
        rank, stageId: node.id, nodes: [],
      };
      stage.ports.push(port);
      return port;
    }

    function bind(sources: string[], to: Port) {
      for (const id of sources) {
        const source = stages.get(id);
        const from = source?.ports.at(-1);
        if (from && source) {
          links.push({ from, to, tone: source.model.tone });
          bound.add(id);
        }
      }
    }

    function entry(layer: ModelGraphLayer, count: number) {
      if (canReuse(previous, count)) return previous;
      const port = append(count >= compactVectorSize ? "Входной вектор" : "Вход", countFormat.format(count), count,
        { layer: layer.name!, input: true });
      if (previous) links.push({ from: previous, to: port });
      bind(layer.sources ?? [], port);
      return port;
    }

    for (let index = 0; index < node.layers.length; index++) {
      const layer = node.layers[index];
      const gelu = followingGelu(node.layers, index);
      const network = layer.name ? weightsByName.get(layer.name) : undefined;
      const width = network?.shape[0] ?? layer.width;
      const detail = network ? `${countFormat.format(network.shape[1])} → ${countFormat.format(network.shape[0])}`
        : layer.detail || (width ? countFormat.format(width) : "");
      const signal = layer.name ? {layer: layer.name, input: false, activationLayer: gelu ?? undefined} : undefined;
      let forward = previous;
      if (network) forward = entry(layer, network.shape[1]);
      else if (layer.name && layer.label === "LayerNorm" && width && width < compactVectorSize) {
        forward = entry(layer, width);
      }
      const port = append(gelu ? `${layer.label} + GELU` : layer.label, detail, width ?? undefined, signal);
      if (network && forward) {
        port.weightSource = forward;
        if (width && width > 1 && forward.count && forward.count > 1) {
          if (forward.signal?.input) forward.hideCaption = true;
          else if (!forward.weightSource) forward.captionBelow = true;
        }
      }
      if (forward) {
        links.push({
          from: forward, to: port, network,
          identity: !network && Boolean(width && canReuse(forward, width)),
        });
      }
      if (!network) bind(layer.sources ?? [], port);
      previous = port;
      if (gelu) index++;
    }
    if (!stage.ports.length) {
      const port = append(node.label, node.detail);
      if (previous) links.push({ from: previous, to: port, tone: parents[0]?.model.tone });
    }
    bind(node.inputs.filter(id => !bound.has(id)), stage.ports[0]);
    const compactSpan = Math.min(neuronSpan(512), Math.max(neuronSpan(32), ...stage.ports.map(port =>
      (port.count ?? 0) < compactVectorSize ? port.span : 0)));
    for (const port of stage.ports) {
      if (!port.count || port.count < compactVectorSize) continue;
      port.span = compactSpan;
    }
    stages.set(node.id, stage);
    (ranks[rank] ??= []).push(stage);
  }

  const portSpan = (stage: Stage) => stage.ports.reduce((total, port) => total + port.width + portGap, -portGap);
  const stageHeight = (stage: Stage) => Math.max(136, ...stage.ports.map(port => port.span + 78));
  const rankHeight = (rank: Stage[]) => rank.reduce((total, stage) => total + stageHeight(stage) + stageGap, -stageGap);
  const ranksHeight = Math.max(...ranks.map(rankHeight));
  const elements: HTMLElement[] = [];
  const memberFrames: Bounds[] = [];
  const buttons = new Map<string, HTMLButtonElement>();
  const markers = new Map<HTMLButtonElement, Neuron>();
  const neurons: Neuron[] = [];
  const axisBands: { group: HTMLElement; center: number; left: number; right: number }[] = [];
  const captionRows = new Map<string, { bottom: number; origins: Map<HTMLElement, number> }>();
  let minNeuronSpacing = Infinity;
  let across = 0;
  for (const rank of ranks) {
    const rankWidth = Math.max(...rank.map(portSpan));
    const next = rank[0];
    const outputWeights = rank.length === 1 && next.model.id.startsWith("axis.")
      ? next.ports.find(port => port.weightSource) : undefined;
    if (outputWeights?.count === 1 && outputWeights.weightSource && axisBands.length === 2) {
      const [first, second] = axisBands;
      const before = next.ports.slice(0, next.ports.indexOf(outputWeights));
      const x = across + before.reduce((sum, port) => sum + port.width + portGap, 0) + outputWeights.width / 2;
      const current = weightedSpan(outputWeights.weightSource, outputWeights, outputWeights.weightSource.x, x).center;
      const desired = 2 * second.center - first.center;
      across += Math.max(portGap - rankGap, Math.min(rankGap, 2 * (desired - current)));
    }
    let top = (ranksHeight - rankHeight(rank)) / 2;
    let rightPadding = 0;
    for (const stage of rank) {
      const stageWidth = portSpan(stage);
      const height = stageHeight(stage);
      const centerY = height / 2 + 13;
      const rating = stage.model.id === "rating";
      const offset = rating ? ratingOffset(stage.ports, stageWidth) : 0;
      const left = across + (rankWidth - stageWidth) / 2 + offset;
      rightPadding = Math.max(rightPadding, left + stageWidth - across - rankWidth - (rankGap - portGap));
      const group = document.createElement("section");
      group.className = "model-graph-stage";
      group.dataset.node = stage.model.id;
      group.dataset.tone = stage.model.tone;
      group.style.left = `${left}px`;
      group.style.top = `${top}px`;
      group.style.width = `${stageWidth}px`;
      group.style.height = `${height}px`;
      const axis = stage.model.id.startsWith("axis.");
      if (axis) group.dataset.axis = "true";
      const outputStage = stage.model.id === "output";
      const inlineScore = outputStage && stage.ports.length === 1 && !stage.ports[0].signal;
      const hasHeading = stage.model.layers.length > 0 && !inlineScore &&
        stage.model.id !== "features" && stage.model.id !== "context";
      const centered = hasHeading && stage.ports.every(port => !port.count || port.count === 1);
      const ports = centered ? document.createElement("div") : group;
      if (centered) {
        ports.className = "model-graph-centered-ports";
        ports.style.top = `${centerY}px`;
        ports.style.gap = `${portGap}px`;
        group.append(ports);
      }
      let member: Bounds | undefined;
      if (stage.model.id.startsWith("members.")) {
        group.dataset.member = "true";
        member = {
          x: left - memberSidePadding,
          y: top - memberTopPadding,
          width: stageWidth + 2 * memberSidePadding,
          height: height + memberTopPadding + memberBottomPadding,
        };
        memberFrames.push(member);
      }
      let columnLeft = 0;
      let scalarCaption: HTMLElement | undefined;
      stage.ports.forEach(port => {
        port.x = left + columnLeft + port.width / 2;
        port.y = top + centerY;
        port.member = member;
        const operation = document.createElement("div");
        const scalar = port.count === 1;
        operation.className = "model-graph-port";
        operation.classList.toggle("model-graph-port-neurons", !!port.count && !scalar);
        operation.classList.toggle("model-graph-port-caption-below", !!port.captionBelow);
        if (!centered) operation.style.left = `${columnLeft}px`;
        operation.style.width = `${port.width}px`;
        operation.style.setProperty("--port-center", `${centerY}px`);
        if (port.captionBelow && port.count) {
          operation.style.setProperty("--port-caption-top", `${centerY + port.span / 2 + 8}px`);
        }
        let edgeCaption: HTMLElement | undefined;
        const embedding = port.signal?.layer.endsWith(".rating");
        const rowKey = axis ? "axis" : rating ? "rating" : member && !embedding ? stage.model.id : undefined;
        if (port.weightSource) {
          const source = port.weightSource;
          const band = weightedSpan(source, port);
          port.captionX = band.center;
          const span = Math.max(1, band.right - band.left);
          const captionWidth = axis || !rowKey ? edgeCaptionWidth : importCaptionWidth;
          const sourceTop = source.y - source.span / 2;
          const targetTop = port.y - port.span / 2;
          const into = (1 - Math.min(1, captionWidth / span)) / 2;
          const captionBottom = Math.min(sourceTop, targetTop) + into * Math.abs(targetTop - sourceTop) - top - 7;
          if (axis) axisBands.push({ group, ...band });
          if (rowKey) {
            const row = captionRows.get(rowKey) ?? { bottom: Infinity, origins: new Map<HTMLElement, number>() };
            row.bottom = Math.min(row.bottom, top + captionBottom);
            row.origins.set(group, top);
            captionRows.set(rowKey, row);
          }
          const captionTop = rowKey ? "var(--caption-row-bottom)" : `${captionBottom}px`;
          if (scalar) {
            edgeCaption = document.createElement("div");
            edgeCaption.className = "model-graph-operation model-graph-edge-caption";
            edgeCaption.style.left = `${port.captionX - left}px`;
            edgeCaption.style.top = captionTop;
            edgeCaption.style.width = `${captionWidth}px`;
            group.append(edgeCaption);
            scalarCaption ??= edgeCaption;
          } else {
            operation.classList.add("model-graph-port-weighted");
            operation.style.setProperty("--port-caption-width", `${captionWidth}px`);
            operation.style.setProperty("--port-caption-shift", `${port.captionX - port.x + (port.width - captionWidth) / 2}px`);
            operation.style.setProperty("--port-caption-top", captionTop);
          }
        }
        const selectable = port.signal && !port.signal.input ? port.signal.layer : undefined;
        const label = selectable ? document.createElement("button") : document.createElement("div");
        label.className = "model-graph-operation";
        const title = document.createElement("span");
        title.textContent = inlineScore ? stage.model.label : port.label;
        const caption = edgeCaption ?? label;
        if (port.weightSource) {
          caption.classList.add("model-graph-matrix-caption");
          if (rowKey) caption.classList.add("model-graph-matrix-row-caption");
          if (axis) caption.classList.add("model-graph-axis-caption");
        }
        caption.append(title);
        if (port.detail) {
          const note = document.createElement("span");
          note.className = "model-graph-operation-detail";
          note.textContent = port.detail;
          caption.append(note);
        }
        if (edgeCaption) label.textContent = "Выход";
        if (label instanceof HTMLButtonElement && selectable) {
          label.type = "button";
          label.dataset.layer = selectable;
          label.setAttribute("aria-label", `${stage.model.label}, ${port.label}${port.detail ? `, ${port.detail}` : ""}`);
          label.addEventListener("click", () => openLayer(stage.model, selectable));
          buttons.set(selectable, label);
        }
        const wrapper = scalar ? document.createElement("div") : operation;
        if (scalar) {
          wrapper.className = "model-graph-scalar";
          operation.append(wrapper);
        }
        if (!port.hideCaption) wrapper.append(label);
        if (port.count) {
          const gap = port.span / Math.max(1, port.count - 1);
          if (!scalar) minNeuronSpacing = Math.min(minNeuronSpacing, gap);
          const radius = port.count === 1 ? 4.5 : Math.min(4.5, gap * .37);
          for (let index = 0; index < port.count; index++) {
            const y = port.y + (index - (port.count - 1) / 2) * gap;
            const neuron: Neuron = {
              x: port.x, y, index, label: port.label, stageLabel: stage.model.label, radius,
              compact: port.count >= compactVectorSize,
              boxWidth: scalar ? port.width : undefined,
              signal: port.signal, connections: [],
            };
            if (scalar) {
              const marker = document.createElement("button");
              marker.className = "model-graph-neuron-marker";
              marker.type = "button";
              marker.setAttribute("aria-label", `${stage.model.label}, ${port.label}, выбрать нейрон`);
              marker.setAttribute("aria-pressed", "false");
              wrapper.append(marker);
              neuron.marker = marker;
              markers.set(marker, neuron);
            }
            neurons.push(neuron);
            port.nodes.push(neuron);
          }
        }
        ports.append(operation);
        columnLeft += port.width + portGap;
      });
      if (hasHeading) {
        const heading = document.createElement("h3");
        heading.className = "model-graph-stage-label";
        heading.textContent = stage.model.label;
        const shown = stage.ports.filter(port => axis ? !!port.weightSource : port.signal && !port.signal.input);
        if (rating) {
          heading.style.setProperty("--stage-title-center", `${stageWidth / 2 - offset}px`);
        } else if (shown.length && (axis || !(centered && scalarCaption))) {
          const first = shown[0], last = shown.at(-1)!;
          const center = ((first.captionX ?? first.x) + (last.captionX ?? last.x)) / 2 - left;
          heading.style.setProperty("--stage-title-center", `${center}px`);
        }
        const anchor = axis ? group : centered && scalarCaption ? scalarCaption : ports;
        anchor.prepend(heading);
      }
      if (outputStage) {
        const output = document.createElement("output");
        output.className = "model-graph-result";
        output.hidden = true;
        group.append(output);
      }
      elements.push(group);
      top += height + stageGap;
    }
    across += rankWidth + rankGap + rightPadding;
  }
  for (const { bottom, origins } of captionRows.values()) {
    for (const [group, top] of origins) {
      group.style.setProperty("--caption-row-bottom", `${bottom - top}px`);
    }
  }
  if (axisBands.length > 2) {
    const first = axisBands[0].center;
    const step = (axisBands.at(-1)!.center - first) / (axisBands.length - 1);
    const positions = axisBands.map((_, index) => first + step * index);
    if (axisBands.every(({ left, right }, index) => positions[index] >= left && positions[index] <= right)) {
      axisBands.forEach(({ group, center }, index) => {
        group.style.setProperty("--axis-caption-shift", `${positions[index] - center}px`);
      });
    }
  }

  const wires: Wire[] = [];
  const synapses: Synapse[] = [];
  const structuralLinks: Link[] = [];
  let bottom = ranksHeight;
  for (const { from, to, network, identity, tone } of links) {
    if (network) {
      const overview = network.overview;
      const limit = overview?.limit ?? network.limit;
      if (overview) {
        overview.values.forEach((weight, i) => synapses.push({
          from: from.nodes[overview.inputs[i]], to: to.nodes[overview.outputs[i]], weight,
          strength: Math.min(1, Math.abs(weight) / (limit || 1)),
        }));
      } else {
        network.outputs.forEach((output, row) => network.inputs.forEach((input, column) => {
          const weight = network.values[row * network.inputs.length + column];
          synapses.push({ from: from.nodes[input], to: to.nodes[output], weight,
            strength: Math.min(1, Math.abs(weight) / (limit || 1)) });
        }));
      }
      const name = to.signal?.layer;
      if (name) {
        const incoming = { layer: name, side: "output", peers: from.nodes, limit } as const;
        const outgoing = { layer: name, side: "input", peers: to.nodes, limit } as const;
        to.nodes.forEach(neuron => neuron.connections.push(incoming));
        from.nodes.forEach(neuron => neuron.connections.push(outgoing));
      }
    } else if (identity) {
      from.nodes.forEach((source, index) => synapses.push({ from: source, to: to.nodes[index], strength: 0 }));
    } else {
      structuralLinks.push({ from, to, tone });
    }
  }
  const byTarget = new Map<Port, Link[]>();
  const sourceLanes = new Map<Port, number>();
  for (const link of structuralLinks) {
    if (!byTarget.has(link.to)) byTarget.set(link.to, []);
    byTarget.get(link.to)!.push(link);
  }
  for (const link of structuralLinks) {
    const ratingFeed = link.from.stageId === "rating" && link.from.rank > 0 && !!link.to.member;
    const distant = !ratingFeed && link.to.rank > link.from.rank + 1;
    // A broadcast shares its lane until each destination's gutter.
    if (distant && !sourceLanes.has(link.from)) sourceLanes.set(link.from, bottom += 12);
    const siblings = byTarget.get(link.to)!;
    const offset = siblings.length === 1 ? 0 : (siblings.indexOf(link) / (siblings.length - 1) - .5) * 18;
    wires.push(layoutWire(link, offset, distant ? sourceLanes.get(link.from) : undefined, ratingFeed));
  }
  synapses.sort((a, b) => a.strength - b.strength);
  return { elements, memberFrames, buttons, markers, wires, synapses, neurons, minNeuronSpacing,
    width: across - rankGap, height: bottom };
}

function layoutWire({from, to, tone}: Link, targetOffset: number, lane: number | undefined, ratingFeed: boolean): Wire {
  const branch = (port: Port, direction: number, offset = 0) => {
    const points = port.nodes;
    if (points.length >= compactVectorSize) {
      return { at: { x: port.x + direction * points[0].radius, y: port.y + offset }, tails: [] };
    }
    const distance = points.length > 1 ? 20 : port.width / 2;
    const at = { x: port.x + direction * distance, y: port.y + (points.length ? 0 : offset) };
    const tails = points.length > 1 ? points.map(neuron => ({ x: neuron.x + direction * neuron.radius, y: neuron.y })) : [];
    return { at, tails };
  };
  const origin = branch(from, 1);
  const destination = branch(to, -1, targetOffset);
  const start = origin.at;
  const end = destination.at;
  const via: Point[] = [];
  const entering = to.member !== from.member ? to.member : undefined;
  const leaving = from.member !== to.member ? from.member : undefined;
  const sourceX = leaving ? leaving.x + leaving.width + 11 : start.x + 19;
  let approachX = end.x - 19;
  let approachY = end.y;
  const outerRoute = ratingFeed || lane !== undefined;
  if (entering) {
    approachX = entering.x - (outerRoute ? 22 : 9);
    const first = to.x - to.width / 2 === entering.x + memberSidePadding;
    if (!first) approachY = entering.y + entering.height - (outerRoute ? 10 : 21);
  }
  if (lane !== undefined) {
    via.push({ x: sourceX, y: start.y }, { x: sourceX, y: lane }, { x: approachX, y: lane });
  } else if (entering) {
    via.push({ x: approachX, y: start.y });
  } else if (leaving) {
    via.push({ x: sourceX, y: start.y }, { x: sourceX, y: end.y });
  }
  if (entering || lane !== undefined) via.push({ x: approachX, y: approachY });
  if (approachY !== end.y) {
    const elbow = end.x - (outerRoute ? 3.5 : 6.5);
    via.push({ x: elbow, y: approachY }, { x: elbow, y: end.y });
  }
  return {
    start, end, via, tone,
    branches: [
      ...origin.tails.map(start => ({ start, end: origin.at })),
      ...destination.tails.map(end => ({ start: destination.at, end })),
    ],
    junctions: [
      ...(origin.tails.length ? [origin.at] : []),
      ...(destination.tails.length ? [destination.at] : []),
    ],
  };
}
