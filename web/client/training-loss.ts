import type { TrainingLossSeries, TrainingState } from "./contracts.js";

const lossFormat = new Intl.NumberFormat("ru", { maximumSignificantDigits: 5 });
const curveOrder = ["fold", "tuning", "auxiliary", "final"] as const;
type CurveKind = typeof curveOrder[number];
type Curve = TrainingLossSeries & { group: string; stage: string; kind: CurveKind };

function describeCurve(series: TrainingLossSeries): Curve {
  // The trainer labels each curve with its stage, axis or member, and optional tuning qualifier.
  const [stage, group, detail] = series.label.split(" · ");
  if (!group && stage.startsWith("MLP ")) {
    return { ...series, group: stage, stage: "Итоговая модель", kind: "final" };
  }
  if (detail) {
    const tuningStage = stage === "Итоговая модель" ? "Подбор эпох" : `${stage} · ${detail}`;
    return { ...series, group, stage: tuningStage, kind: "tuning" };
  }
  const kind = stage.startsWith("OOF, ") ? "fold" : stage === "Итоговая модель" ? "final" : "auxiliary";
  return { ...series, group: group || series.label, stage, kind };
}

function formatLoss(value: number) {
  return value > 0 && value < 0.0001 ? value.toExponential(2).replace(".", ",") : lossFormat.format(value);
}

function logTicks(minLog: number, maxLog: number) {
  const span = maxLog - minLog;
  const ticks: number[] = [];
  if (span >= 2) {
    const stride = Math.ceil(span / 6);
    for (let power = Math.ceil(minLog / stride) * stride; power <= maxLog; power += stride) {
      ticks.push(10 ** power);
    }
    return ticks;
  }

  const min = 10 ** minLog, max = 10 ** maxLog;
  for (let power = Math.floor(minLog); power <= maxLog; power++) {
    for (const factor of [1, 2, 5]) {
      const value = factor * 10 ** power;
      if (value >= min && value <= max) ticks.push(value);
    }
  }
  if (ticks.length >= 3) return ticks;

  const targetStep = (max - min) / 5;
  const unit = 10 ** Math.floor(Math.log10(targetStep));
  const step = ([1, 2, 5].find(factor => factor * unit >= targetStep) ?? 10) * unit;
  const first = Math.ceil(min / step), last = Math.floor(max / step);
  return Array.from({ length: last - first + 1 }, (_, index) => (first + index) * step);
}

function epochTicks(maxEpoch: number) {
  if (maxEpoch <= 6) return Array.from({ length: maxEpoch }, (_, index) => index + 1);
  const targetStep = (maxEpoch - 1) / 5;
  const unit = 10 ** Math.floor(Math.log10(targetStep));
  const step = ([1, 2, 5].find(factor => factor * unit >= targetStep) ?? 10) * unit;
  const ticks = [1];
  for (let epoch = step; epoch <= maxEpoch - step / 2; epoch += step) {
    ticks.push(epoch);
  }
  return [...ticks, maxEpoch];
}

export function setupLossChart(figure: HTMLElement) {
  const summary = figure.querySelector("output")!;
  const canvas = figure.querySelector("canvas")!;
  const legendList = figure.querySelector<HTMLElement>(".training-loss-legend")!;
  const groupKeys = legendList.querySelectorAll<HTMLElement>("[data-loss-group]");
  const legend = new Map(curveOrder.map(kind => [
    kind, legendList.querySelector<HTMLElement>(`[data-curve="${kind}"]`),
  ] as const));
  let runId: string | null = null;
  let plotted: Curve[] = [];
  let activeCurve: Curve | undefined;

  function draw() {
    const context = canvas.getContext("2d");
    const width = canvas.clientWidth, height = canvas.clientHeight;
    if (!plotted.length || !context || !width || !height) return;

    const ratio = window.devicePixelRatio || 1;
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(height * ratio);
    context.scale(ratio, ratio);

    const styles = getComputedStyle(canvas);
    const style = (name: string) => styles.getPropertyValue(name).trim();
    const muted = style("--muted");
    const border = style("--border");
    const groupColors = new Map(Array.from(groupKeys, key => [
      key.dataset.lossGroup, getComputedStyle(key).getPropertyValue("--loss-group-color").trim(),
    ]));
    let maxEpoch = 1, minLog = Infinity, maxLog = -Infinity, hasZero = false;
    for (const { points, planned_epochs } of plotted) {
      maxEpoch = Math.max(maxEpoch, planned_epochs ?? 1, points.at(-1)![0]);
      for (const [, loss] of points) {
        if (loss === 0) {
          hasZero = true;
          continue;
        }
        const log = Math.log10(loss);
        minLog = Math.min(minLog, log);
        maxLog = Math.max(maxLog, log);
      }
    }
    if (minLog === Infinity) {
      minLog = -1;
      maxLog = 0;
    }
    const padding = Math.max(0.05, (maxLog - minLog) * 0.08);
    const logMin = minLog - padding, logMax = maxLog + padding;
    const top = 10, bottom = height - 38, right = width - 18;
    const logBottom = bottom - (hasZero ? 14 : 0);
    const yAtLog = (log: number) => logBottom - (log - logMin) * (logBottom - top) / (logMax - logMin);
    const ticks = logTicks(logMin, logMax).map(value => ({
      label: Number(value.toPrecision(4)).toExponential().replace("e+", "e"),
      position: yAtLog(Math.log10(value)),
    }));
    if (hasZero) ticks.push({ label: "0", position: bottom });

    context.font = `11px ${styles.fontFamily}`;
    const left = Math.max(...ticks.map(({ label }) => context.measureText(label).width)) + 12;
    const x = (epoch: number) => left + (epoch - 1) * (right - left) / Math.max(1, maxEpoch - 1);
    const y = (loss: number) => loss === 0 ? bottom : yAtLog(Math.log10(loss));

    context.strokeStyle = border;
    context.fillStyle = muted;
    context.textAlign = "right";
    context.textBaseline = "middle";
    for (const { label, position } of ticks) {
      context.beginPath();
      context.moveTo(left, position);
      context.lineTo(right, position);
      context.stroke();
      context.fillText(label, left - 6, position);
    }
    context.textAlign = "center";
    for (const epoch of epochTicks(maxEpoch)) {
      context.fillText(String(epoch), x(epoch), bottom + 12);
    }
    context.fillText("Эпоха", (left + right) / 2, height - 9);

    context.lineJoin = "round";
    context.lineCap = "round";
    const curveStyles = {
      fold: { opacity: Number(style("--loss-fold-opacity")), width: 1.5, dash: [7, 6] },
      tuning: { opacity: 0.3, width: 1.5, dash: [2, 5] },
      auxiliary: { opacity: 0.45, width: 1.5, dash: [4, 4] },
      final: { opacity: Number(style("--loss-final-opacity")), width: 3.5, dash: [] },
    };
    const drawOrder = curveOrder.flatMap(kind => plotted.filter(curve => curve.kind === kind && curve !== activeCurve));
    if (activeCurve) drawOrder.push(activeCurve);
    const latest = plotted.at(-1);
    for (const curve of drawOrder) {
      const { opacity, width, dash } = curveStyles[curve.kind];
      const foreground = curve === activeCurve;
      context.globalAlpha = foreground ? 1 : opacity * (activeCurve ? 0.45 : 1);
      context.lineWidth = foreground ? Math.max(width, 3.5) : width;
      context.setLineDash(dash);
      context.strokeStyle = context.fillStyle = groupColors.get(curve.group) || muted;
      const { points } = curve;
      context.beginPath();
      const [firstEpoch, firstLoss] = points[0];
      context.moveTo(x(firstEpoch), y(firstLoss));
      for (let index = 1; index < points.length; index++) {
        const [epoch, loss] = points[index];
        context.lineTo(x(epoch), y(loss));
      }
      context.stroke();

      if (curve === latest || curve.kind === "final" || points.length === 1) {
        const [epoch, loss] = points.at(-1)!;
        context.beginPath();
        context.arc(x(epoch), y(loss), context.lineWidth / 2 + 1.5, 0, 2 * Math.PI);
        context.fill();
      }
    }
  }

  new ResizeObserver(draw).observe(canvas);

  return (data: TrainingState, pairwise?: boolean) => {
    const curves = data.loss.map(describeCurve);
    const latest = curves.at(-1);
    const running = data.status === "running";
    figure.hidden = !latest && !running;
    canvas.hidden = legendList.hidden = !latest;

    const nextActive = running ? latest : undefined;
    let status = "Ожидаю первую эпоху…";
    if (latest) {
      const [epoch, loss] = latest.points.at(-1)!;
      const prefix = running ? "Сейчас · " : "";
      const plan = latest.kind !== "tuning" && latest.planned_epochs ? ` из ${latest.planned_epochs}` : "";
      const bt = pairwise ?? data.info?.architecture?.includes("Smooth L1 + BT");
      const metric = bt && latest.metric === "Smooth L1" ? "Smooth L1 + BT" : latest.metric;
      status = `${prefix}${latest.group} · ${latest.stage} · ${metric} · эпоха ${epoch}${plan} · ${formatLoss(loss)}`;
    } else if (running) {
      const progress = [...data.log].reverse().find(line => line.startsWith("Внутренние OOF-прогнозы экспертов · "));
      if (progress) status = `${progress} · ожидаю точки лосса`;
    }
    if (summary.textContent !== status) summary.textContent = status;

    if (data.run_id === runId && nextActive?.label === activeCurve?.label &&
      curves.length === plotted.length && curves.every((curve, index) =>
      curve.label === plotted[index].label && curve.points.length === plotted[index].points.length &&
      curve.planned_epochs === plotted[index].planned_epochs
    )) return;
    runId = data.run_id;
    plotted = curves;
    activeCurve = nextActive;

    if (!latest) return;
    for (const key of groupKeys) key.hidden = !plotted.some(curve => curve.group === key.dataset.lossGroup);
    const foldCount = new Set(plotted.filter(curve => curve.kind === "fold").map(curve => curve.stage)).size;
    const foldLegend = legend.get("fold");
    if (foldLegend) foldLegend.textContent = `OOF-разбиения (${foldCount}) · пунктир`;
    for (const [kind, item] of legend) {
      if (item) item.hidden = !plotted.some(curve => curve.kind === kind);
    }
    draw();
  };
}
