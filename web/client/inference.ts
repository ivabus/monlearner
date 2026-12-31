import { HttpError, json, request } from "./api.js";
import type { ExplainResult, HeatmapHead, InferenceResponse, InferenceResult, ModelConfig, PatchHeatmapResult } from "./contracts.js";
import { errorMessage, get } from "./dom.js";
import { setXYNavigation } from "./map.js";
import { setupInspector } from "./inference-inspector.js";
import { checkpointChanged, onSfwChange, renderCheckpoint } from "./ui.js";

const score = new Intl.NumberFormat("ru", { maximumFractionDigits: 2, signDisplay: "exceptZero" });
const percent = new Intl.NumberFormat("ru", { style: "percent", maximumFractionDigits: 1 });
const labels = { recommended: "Рекомендуется", uncertain: "Сомнительно", rejected: "Не рекомендуется" };
const input = get("inference-query", "input");
const button = get("inference-submit", "button");
const upload = get("inference-upload", "button");
const fileInput = get("inference-file", "input");
const stage = get("stage");
const preview = get("inference-preview", "img");
const imageLink = get("image-link", "a");
const pageLink = get("page", "a");
const status = get("inference-status");
const model = get("inference-model");
const checkpoint = get("inference-checkpoint");
const importError = get("inference-import-error");
const explanation = get("inference-explain", "details");
const explanationStatus = get("inference-explain-status");
const neighbors = get("inference-neighbors");
const heatmapHead = get("heatmap-head", "select");
let explainMd5: string | null = null;
let explainRequest: AbortController | null = null;
const inspect = setupInspector();
let hasXY = true;
let similarityEnabled = true;
const config = json<ModelConfig>("/api/config").catch(() => null);

function selectGraph(hasX: boolean, hasY: boolean, hasRank: boolean) {
  const heads = get("inspector-heads");
  for (const control of heads.querySelectorAll("input")) {
    const label = control.closest("label")!;
    label.hidden = control.disabled = control.value === "x" ? !hasX : control.value === "y" && !hasY;
    if (control.value === "import") label.querySelector("span")!.textContent = hasRank ? "Import / Rank" : "Import";
  }
  // The import graph contains both outputs and their shared layers.
  if (!heads.querySelector("input:checked:enabled")) heads.querySelector<HTMLInputElement>('[value="import"]')!.click();
}

void config.then(model => {
  similarityEnabled = model?.similarity_enabled !== false;
  if (!similarityEnabled) explanation.hidden = true;
  if (preview.hasAttribute("src")) return;
  hasXY = (model?.has_xy ?? model?.active_import?.has_xy) !== false;
  setXYNavigation(hasXY);
  selectGraph(hasXY, hasXY, model?.has_rank ?? model?.active_import?.has_rank ?? !hasXY);
});
const resetHeatmap = setupHeatmap(heatmapHead);
let busy = false;
let predictionRequest: AbortController | null = null;
let predictionToken = 0;

type HeatmapSource = { result: InferenceResult; file?: File };

function fileData(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result).split(",", 2)[1]);
    reader.onerror = () => reject(reader.error);
    reader.readAsDataURL(file);
  });
}

// Sample patch centres inside the crop. Interpolating signed values before choosing
// a colour keeps zero crossings transparent even between strong opposite signs.
function patchSamples(start: number, end: number, count: number) {
  const first = Math.floor(start * count);
  const last = Math.ceil(end * count) - 1;
  // Rasterize once at 16 samples per patch, then scale the canvas with the preview.
  const length = Math.max(1, Math.round((end - start) * count * 16));
  return Array.from({ length }, (_, i) => {
    const position = (start + (i + .5) / length * (end - start)) * count - .5;
    const clamped = Math.min(last, Math.max(first, position));
    const low = Math.floor(clamped);
    return { low, high: Math.min(last, low + 1), weight: clamped - low };
  });
}

function paintHeatmap(canvas: HTMLCanvasElement, result: PatchHeatmapResult, values: number[]) {
  const { grid_cols: cols, grid_rows: rows, content_box: [x0, y0, x1, y1] } = result;
  const columns = patchSamples(x0, x1, cols);
  const lines = patchSamples(y0, y1, rows);
  canvas.width = columns.length;
  canvas.height = lines.length;
  const context = canvas.getContext("2d");
  if (!context) throw new Error("Не удалось отобразить карту влияния.");
  const pixels = context.createImageData(canvas.width, canvas.height);
  let offset = 0;
  for (const y of lines) {
    const top = y.low * cols, bottom = y.high * cols;
    for (const x of columns) {
      const a = values[top + x.low] * (1 - x.weight) + values[top + x.high] * x.weight;
      const b = values[bottom + x.low] * (1 - x.weight) + values[bottom + x.high] * x.weight;
      const value = a * (1 - y.weight) + b * y.weight;
      pixels.data[offset++] = value > 0 ? 16 : 255;
      pixels.data[offset++] = value > 0 ? 232 : 56;
      pixels.data[offset++] = value > 0 ? 120 : 72;
      pixels.data[offset++] = Math.abs(value) * 255;
    }
  }
  context.putImageData(pixels, 0, 0);
}

function setupHeatmap(head: HTMLSelectElement) {
  const canvas = get("inference-heatmap", "canvas");
  const layer = get("heatmap-layer", "select");
  const opacity = get("heatmap-opacity", "input");
  const feedback = get("heatmap-status");
  const legend = get("heatmap-legend");
  let source: HeatmapSource | null = null;
  let data: Promise<string> | null = null;
  let active: PatchHeatmapResult | null = null;
  let controller = new AbortController();
  // Scope completed and in-flight requests to the current image and SFW mode.
  const cache = new Map<string, Promise<PatchHeatmapResult>>();

  function align() {
    const { naturalWidth, naturalHeight } = preview;
    if (!active || !preview.complete || !naturalWidth || !naturalHeight) {
      canvas.hidden = true;
      return;
    }
    const { width, height } = preview.getBoundingClientRect();
    const scale = Math.min(width / naturalWidth, height / naturalHeight);
    canvas.style.width = `${naturalWidth * scale}px`;
    canvas.style.height = `${naturalHeight * scale}px`;
    canvas.hidden = !scale;
  }

  function draw() {
    if (!active) return;
    const key = layer.value === "dino" || layer.value === "siglip" ? layer.value : "combined";
    paintHeatmap(canvas, active, active[key] ?? active.combined);
    align();
  }

  function updateOpacity() {
    canvas.style.opacity = opacity.value;
    const value = percent.format(opacity.valueAsNumber);
    get("heatmap-opacity-value").textContent = value;
    opacity.setAttribute("aria-valuetext", value);
  }

  async function load({ result: prediction, file }: HeatmapSource, target: HeatmapHead, revision: string, signal: AbortSignal) {
    const { md5, gallery, image_id } = prediction;
    const payload = file ? { data: await (data ??= fileData(file)) } : { md5, gallery, image_id };
    signal.throwIfAborted();
    const response = await request("/api/inference/heatmap", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ...payload, head: target, subpixel: 2, expected_revision: revision }), signal,
    });
    const result: PatchHeatmapResult = await response.json();
    if (!result.available) throw new Error(result.problem || "Карта влияния недоступна.");
    if (result.model_revision != null && result.model_revision !== revision) {
      throw new Error(result.problem || "Версия модели изменилась. Рассчитайте прогноз заново.");
    }
    const { grid_rows: rows, grid_cols: cols, content_box: [x0, y0, x1, y1] } = result;
    if (result.head !== target || !Number.isInteger(rows) || !Number.isInteger(cols) ||
        rows < 1 || cols < 1 || result.combined.length !== rows * cols ||
        !(0 <= x0 && x0 < x1 && x1 <= 1 && 0 <= y0 && y0 < y1 && y1 <= 1)) {
      throw new Error("Сервер вернул некорректную карту влияния.");
    }
    return result;
  }

  async function selectHead() {
    active = null;
    canvas.hidden = legend.hidden = layer.disabled = opacity.disabled = true;
    feedback.dataset.error = "false";
    feedback.textContent = "";
    const target = head.value;
    if (!source || (target !== "x" && target !== "y" && target !== "import" && target !== "rank")) return;
    const revision = target === "import"
      ? source.result.recommendation?.revision
      : target === "rank"
      ? (source.result.recommendation?.rank != null ? source.result.recommendation.revision : undefined)
      : source.result.model_revision;
    if (!revision) {
      feedback.dataset.error = "true";
      feedback.textContent = "Нет прогноза для этой модели. Карта влияния недоступна.";
      return;
    }
    const cacheKey = `${target}:${revision}`;
    const { signal } = controller;
    feedback.textContent = "Рассчитываю карту влияния…";
    try {
      const pending = cache.get(cacheKey) ?? load(source, target, revision, signal);
      cache.set(cacheKey, pending);
      const result = await pending;
      if (signal.aborted || head.value !== target) return;
      for (const option of layer.options) {
        const key = option.value;
        if (key === "dino" || key === "siglip") option.disabled = result[key]?.length !== result.combined.length;
      }
      if (layer.selectedOptions[0].disabled) layer.value = "combined";
      active = result;
      draw();
      legend.hidden = layer.disabled = opacity.disabled = false;
      feedback.textContent = [
        `${result.grid_cols}×${result.grid_rows}`,
        `DINOv3 ${percent.format(result.dino_share)}`,
        `SigLIP 2 ${percent.format(result.siglip_share)}`,
      ].join(" · ");
    } catch (error) {
      if (signal.aborted || clearIfForbidden(error)) return;
      cache.delete(cacheKey);
      if (head.value !== target) return;
      active = null;
      feedback.dataset.error = "true";
      feedback.textContent = errorMessage(error);
    }
  }

  preview.addEventListener("load", align);
  new ResizeObserver(align).observe(preview);
  head.addEventListener("change", selectHead);
  head.setAttribute("aria-keyshortcuts", "H");
  head.title = "H — переключить карту влияния";
  document.addEventListener("keydown", event => {
    if (!source || event.defaultPrevented || event.repeat || event.isComposing || event.ctrlKey || event.metaKey ||
        event.altKey || (event.code !== "KeyH" && event.key.toLowerCase() !== "h") || document.querySelector("dialog[open]") ||
        (event.target instanceof HTMLElement && (event.target.isContentEditable || event.target.matches("input, textarea, select")))) return;
    event.preventDefault();
    const heads = [...head.options].filter(option => !option.disabled && !option.hidden).map(option => option.value);
    head.value = heads[(heads.indexOf(head.value) + 1) % heads.length];
    void selectHead();
  });
  layer.addEventListener("change", draw);
  opacity.addEventListener("input", updateOpacity);
  updateOpacity();

  return (next: HeatmapSource | null) => {
    controller.abort();
    controller = new AbortController();
    cache.clear();
    data = null;
    source = next;
    head.disabled = !source;
    const result = source?.result;
    const recommendation = result?.recommendation;
    const hasImport = Boolean(recommendation?.revision);
    for (const option of head.options) {
      const target = option.value;
      if (target === "x" || target === "y") {
        option.hidden = option.disabled = !result?.model_revision || result[target] == null;
      } else if (target === "import" || target === "rank") {
        option.disabled = !hasImport || (target === "rank" && recommendation?.rank == null);
      }
    }
    head.value = result && result.x == null && result.y == null && hasImport ? "import" : "off";
    canvas.width = 0;
    void selectHead();
  };
}

function renderRecommendation(recommendation: InferenceResult["recommendation"]) {
  const regression = recommendation?.mode === "regression" || (recommendation?.mode == null && recommendation?.rank != null);
  const format = (value: number) => regression ? score.format(value).replace("-", "−") : percent.format(value);
  const rank = recommendation?.rank;
  get("inference-import-card").style.gridColumn = rank == null ? "1 / -1" : "";
  get("inference-rank-card").hidden = rank == null;
  get("inference-import").textContent = recommendation ? format(recommendation.score) : "—";
  get("inference-rank").textContent = rank == null ? "—" : score.format(rank).replace("-", "−");
  for (const [head, std] of [["import", recommendation?.std], ["rank", recommendation?.rank_std]] as const) {
    get(`inference-${head}-std`).textContent = std != null && Number.isFinite(std)
      ? `± ${std.toLocaleString("ru", { maximumFractionDigits: 3 })}` : "";
  }
  const category = get("inference-category");
  get("inference-decision").hidden = !recommendation;
  if (!recommendation) {
    category.textContent = get("inference-cutoff").textContent = "";
    return;
  }
  category.dataset.recommendation = recommendation.category;
  category.textContent = labels[recommendation.category];
  const { threshold } = recommendation;
  const band = recommendation.uncertainty ?? recommendation.uncertainty_band;
  get("inference-cutoff").textContent = [
    threshold != null && Number.isFinite(threshold) && `Порог ${format(threshold)}`,
    band?.length === 2 && band.every(Number.isFinite) && `Зона сомнения ${format(band[0])}…${format(band[1])}`,
  ].filter(Boolean).join(" · ");
}

function resetExplanation(md5: string | null) {
  explainRequest?.abort();
  explainRequest = null;
  explainMd5 = md5;
  explanation.open = false;
  explanation.hidden = !md5 || !similarityEnabled;
  neighbors.replaceChildren();
  explanationStatus.textContent = "";
}

explanation.addEventListener("toggle", async () => {
  if (!explanation.open) {
    explainRequest?.abort();
    explainRequest = null;
    return;
  }
  if (!explainMd5 || explainRequest || neighbors.childElementCount) return;
  const controller = new AbortController();
  explainRequest = controller;
  explanationStatus.dataset.error = "false";
  explanationStatus.textContent = "Ищу похожие изображения…";
  try {
    const response = await request(`/api/explain/${encodeURIComponent(explainMd5)}`, { signal: controller.signal, cache: "no-store" });
    const data: ExplainResult = await response.json();
    if (controller.signal.aborted || !explanation.open) return;
    if (data.md5 !== explainMd5) throw new Error("Сервер вернул результаты для другого изображения.");
    if (!data.available || !data.neighbors.length) {
      explanationStatus.textContent = data.similarity_disabled
        ? "Поиск похожих отключён на сервере."
        : data.problem || "Похожих изображений в доступной базе нет.";
      return;
    }
    explanationStatus.textContent = data.problem ?? "";
    for (const item of data.neighbors) {
      const row = document.createElement("div");
      row.className = "actions";
      if (item.preview_url) {
        const thumb = document.createElement("img");
        thumb.alt = "";
        thumb.loading = "lazy";
        thumb.width = thumb.height = 56;
        thumb.style.objectFit = "contain";
        thumb.src = item.preview_url;
        row.append(thumb);
      }
      const info = document.createElement("div");
      info.style.flex = "1 1 120px";
      const name = document.createElement(item.page ? "a" : "span");
      if (item.page && name instanceof HTMLAnchorElement) {
        name.href = item.page;
        name.target = "_blank";
        name.rel = "noopener noreferrer";
      }
      name.title = item.md5;
      name.textContent = item.image_id ? `#${item.image_id}` : item.md5.slice(0, 10);
      info.append(name, ` · ${percent.format(item.similarity)}`);
      const details = [
        item.label == null ? "" : item.label ? "Импорт" : "Отклонено",
        hasXY && data.has_xy !== false && item.has_xy !== false && item.x != null && item.y != null ? `X/Y ${score.format(item.x)} / ${score.format(item.y)}` : "",
        item.import_score != null ? `Import ${score.format(item.import_score)}` : "",
        item.rank != null ? `Rank ${score.format(item.rank)}` : "",
      ].filter(Boolean);
      if (details.length) info.append(document.createElement("br"), details.join(" · "));
      row.append(info);
      neighbors.append(row);
    }
  } catch (error) {
    if (controller.signal.aborted || clearIfForbidden(error)) return;
    explanationStatus.dataset.error = "true";
    explanationStatus.textContent = errorMessage(error);
  } finally {
    if (explainRequest === controller) explainRequest = null;
  }
});

function render(result: InferenceResult | null, file?: File) {
  resetHeatmap(result ? { result, file } : null);
  resetExplanation(result?.md5 ?? null);
  if (result) preview.src = `data:image/jpeg;base64,${result.preview}`;
  else preview.removeAttribute("src");
  preview.alt = result?.name ?? "";
  for (const link of [imageLink, pageLink]) {
    if (result?.page) link.href = result.page;
    else link.removeAttribute("href");
  }
  imageLink.hidden = get("image-meta").hidden = !result;
  pageLink.hidden = !result?.page;
  get("placeholder").hidden = Boolean(result);
  for (const [id, value] of [["filename", result?.name], ["md5", result?.md5]] as const) {
    const output = get(id);
    output.textContent = output.title = value ?? "";
  }
  const axes = Array.isArray(result?.axes) ? { x: result.axes[0], y: result.axes[1] } : result?.axes;
  for (const axis of ["x", "y"] as const) {
    const name = axes?.[axis];
    if (name) heatmapHead.querySelector(`option[value="${axis}"]`)!.textContent = `${axis.toUpperCase()} · ${name}`;
    get(`inference-label-${axis}`).textContent = name ?? axis.toUpperCase();
    const value = result?.[axis];
    get(`inference-${axis}-card`).hidden = value == null;
    get(`inference-${axis}`).textContent = value == null ? "—" : score.format(value).replace("-", "−");
  }
  const recommendation = result?.recommendation;
  renderRecommendation(recommendation ?? null);
  if (result) {
    hasXY = result.x != null || result.y != null;
    setXYNavigation(hasXY);
    selectGraph(result.x != null, result.y != null, result.has_rank ?? (recommendation?.rank != null));
  }
  model.textContent = result ? [result.encoder_name, result.image_size > 0 && `${result.image_size}×${result.image_size}`].filter(Boolean).join(" · ") : "";
  model.title = (hasXY ? result?.model_revision : recommendation?.revision) ?? "";
  model.hidden = !model.textContent;
  // Keep the displayed prediction tied to the revision that produced it, even across reloads.
  if (result) {
    checkpoint.removeAttribute("data-active-checkpoint");
    renderCheckpoint(checkpoint, recommendation ? {
      mode: recommendation.mode ?? "classification",
      revision: recommendation.revision,
      trained_at: recommendation.import_trained_at,
      activated_at: recommendation.import_activated_at,
      architecture: recommendation.import_architecture,
    } : null, true);
  }
  checkpoint.hidden = !result || !!result.recommendation_error;
  importError.textContent = result?.recommendation_error ?? "";
  importError.hidden = !result?.recommendation_error;
}

function setBusy(value: boolean) {
  busy = button.disabled = upload.disabled = fileInput.disabled = value;
  stage.setAttribute("aria-busy", String(value));
}

async function predict(file?: File) {
  if (busy) return;
  const token = ++predictionToken;
  predictionRequest = new AbortController();
  const { signal } = predictionRequest;
  setBusy(true);
  status.textContent = file ? "Загружаю файл и рассчитываю прогноз…" : "Рассчитываю прогноз…";
  status.dataset.error = "false";
  // Keep the entire previous prediction (including its file and overlays) until replacement succeeds.
  const replacing = preview.hasAttribute("src");
  if (!replacing) inspect(null, true);
  try {
    const response = file
      ? await request(`/api/inference/file?${new URLSearchParams({ name: file.name })}`, {
        method: "POST", headers: { "Content-Type": "application/octet-stream" }, body: file, signal,
      })
      : await request("/api/inference", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query: input.value }), signal,
      });
    const raw: InferenceResponse = await response.json();
    const model = raw.has_xy == null ? await config : null;
    if (token !== predictionToken) return;
    const xy = raw.has_xy ?? raw.recommendation?.has_xy ?? model?.has_xy ?? model?.active_import?.has_xy;
    const hasRank = raw.has_rank ?? raw.recommendation?.has_rank ?? model?.has_rank ?? model?.active_import?.has_rank;
    const rank = raw.recommendation?.rank ?? raw.rank;
    const result: InferenceResult = {
      ...raw,
      x: xy !== false && raw.x != null && Number.isFinite(raw.x) ? raw.x : undefined,
      y: xy !== false && raw.y != null && Number.isFinite(raw.y) ? raw.y : undefined,
      has_rank: hasRank,
      recommendation: raw.recommendation && {
        ...raw.recommendation,
        threshold: raw.recommendation.threshold ?? raw.threshold ?? null,
        uncertainty_band: raw.recommendation.uncertainty_band ?? raw.uncertainty_band,
        std: raw.recommendation.std ?? raw.std,
        rank: hasRank !== false && Number.isFinite(rank) ? rank : null,
        rank_std: raw.recommendation.rank_std ?? raw.rank_std,
      },
    };
    render(result, file);
    inspect(result);
    status.dataset.error = String(!!result.recommendation_error);
    status.textContent = result.recommendation_error
      ? "Не удалось рассчитать рекомендацию к импорту."
      : result.recommendation || hasXY ? "Прогноз готов." : "Нет доступных прогнозов.";
  } catch (error) {
    if (token !== predictionToken || clearIfForbidden(error)) return;
    if (!replacing) inspect(null);
    const cancelled = error instanceof DOMException && error.name === "AbortError";
    status.dataset.error = String(!cancelled);
    status.textContent = (cancelled ? "Расчёт отменён." : errorMessage(error)) +
      (replacing ? " Показан предыдущий прогноз." : "");
  } finally {
    if (token === predictionToken) {
      predictionRequest = null;
      setBusy(false);
    }
  }
}

function clearPrediction() {
  predictionToken++;
  predictionRequest?.abort();
  predictionRequest = null;
  render(null);
  inspect(null);
  setBusy(false);
  status.dataset.error = "false";
  status.textContent = "";
}

function clearIfForbidden(error: unknown) {
  // An SFW change in another tab can reach the server before its broadcast arrives.
  if (!(error instanceof HttpError) || error.status !== 403) return false;
  clearPrediction();
  status.dataset.error = "true";
  status.textContent = error.message;
  void checkpointChanged();
  return true;
}

globalThis.addEventListener("pagehide", clearPrediction);
onSfwChange(sfw => {
  clearPrediction();
  status.textContent = sfw
    ? "Режим SFW включён — нажмите «Рассчитать», чтобы загрузить general-изображение."
    : "Режим SFW выключен.";
});

get("inference-search", "form").addEventListener("submit", event => {
  event.preventDefault();
  void predict();
});
upload.addEventListener("click", () => fileInput.click());
document.addEventListener("paste", event => {
  if (busy || event.defaultPrevented || !event.clipboardData || document.querySelector("dialog[open]")) return;
  const image = [...event.clipboardData.files].find(file => file.type.startsWith("image/")) ??
    [...event.clipboardData.items].find(item => item.kind === "file" && item.type.startsWith("image/"))?.getAsFile();
  if (!image) return;
  event.preventDefault();
  void predict(image);
});
fileInput.addEventListener("change", () => {
  const file = fileInput.files?.[0];
  fileInput.value = "";
  if (file) void predict(file);
});
stage.addEventListener("dragover", event => {
  if (!event.dataTransfer?.types.includes("Files")) return;
  event.preventDefault();
  event.dataTransfer.dropEffect = busy ? "none" : "copy";
  stage.classList.toggle("dragging", !busy);
});
stage.addEventListener("dragleave", event => {
  if (!(event.relatedTarget instanceof Node) || !stage.contains(event.relatedTarget)) stage.classList.remove("dragging");
});
stage.addEventListener("drop", event => {
  if (!event.dataTransfer?.types.includes("Files")) return;
  event.preventDefault();
  stage.classList.remove("dragging");
  if (busy) return;
  if (event.dataTransfer.files.length > 1) {
    status.dataset.error = "true";
    status.textContent = "Выберите одно изображение.";
    return;
  }
  if (event.dataTransfer.files.length) void predict(event.dataTransfer.files[0]);
});
