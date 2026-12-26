import { request } from "./api.js";
import type { ExplainResult, InferenceResult } from "./contracts.js";
import { errorMessage, get } from "./dom.js";
import { setupInspector } from "./inference-inspector.js";
import { onSfwChange, renderCheckpoint } from "./ui.js";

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
let explainMd5: string | null = null;
let explainRequest: AbortController | null = null;
const inspect = setupInspector();
let busy = false;
let galleryRequest: AbortController | null = null;

function recommendationText(recommendation: NonNullable<InferenceResult["recommendation"]>) {
  const { mode, category, calibrated, threshold } = recommendation;
  const regression = mode === "regression";
  const format = (value: number) => regression ? score.format(value).replace("-", "−") : percent.format(value);
  const label = !regression && calibrated ? "вероятность" : "оценка";
  const cutoff = threshold != null && (regression || calibrated) ? ` (порог ${format(threshold)})` : "";
  const std = recommendation.std;
  const uncertainty = std != null && Number.isFinite(std)
    ? ` ± ${std.toLocaleString("ru", { maximumFractionDigits: 3 })}` : "";
  return `${labels[category]} · ${label} ${format(recommendation.score)}${uncertainty}${cutoff}`;
}

function resetExplanation(md5: string | null) {
  explainRequest?.abort();
  explainRequest = null;
  explainMd5 = md5;
  explanation.open = false;
  explanation.hidden = !md5;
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
      explanationStatus.textContent = data.problem || "Похожих изображений в доступной базе нет.";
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
        item.x != null && item.y != null ? `X/Y ${score.format(item.x)} / ${score.format(item.y)}` : "",
        item.import_score != null ? `Прогноз ${score.format(item.import_score)}` : "",
      ].filter(Boolean);
      if (details.length) info.append(document.createElement("br"), details.join(" · "));
      row.append(info);
      neighbors.append(row);
    }
  } catch (error) {
    if (controller.signal.aborted) return;
    explanationStatus.dataset.error = "true";
    explanationStatus.textContent = errorMessage(error);
  } finally {
    if (explainRequest === controller) explainRequest = null;
  }
});

function render(result: InferenceResult | null) {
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
  for (const axis of ["x", "y"] as const) {
    get(`inference-label-${axis}`).textContent = result?.axes[axis] ?? axis.toUpperCase();
    get(`inference-${axis}`).textContent = result ? score.format(result[axis]).replace("-", "−") : "—";
  }
  const recommendation = result?.recommendation;
  const recommendationOutput = get("inference-import");
  recommendationOutput.textContent = recommendation
    ? recommendationText(recommendation)
    : result && !result.recommendation_error ? "Модель импорта не загружена" : "—";
  recommendationOutput.dataset.recommendation = recommendation?.category ?? "";
  model.textContent = result ? `${result.encoder_name} · ${result.image_size}×${result.image_size}` : "";
  model.title = result?.model_revision ?? "";
  model.hidden = !result;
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
  const controller = file ? null : new AbortController();
  galleryRequest = controller;
  setBusy(true);
  status.textContent = file ? "Загружаю файл и рассчитываю прогноз…" : "Рассчитываю прогноз…";
  status.dataset.error = "false";
  render(null);
  inspect(null, true);
  try {
    const response = file
      ? await request(`/api/inference/file?${new URLSearchParams({ name: file.name })}`, {
        method: "POST", headers: { "Content-Type": "application/octet-stream" }, body: file,
      })
      : await request("/api/inference", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query: input.value }), signal: controller?.signal,
      });
    const result: InferenceResult = await response.json();
    if (controller?.signal.aborted) return;
    render(result);
    inspect(result);
    status.textContent = "Прогноз готов.";
  } catch (error) {
    if (controller?.signal.aborted) return;
    galleryRequest = null;
    render(null);
    inspect(null);
    status.dataset.error = "true";
    status.textContent = errorMessage(error);
  } finally {
    if (!controller?.signal.aborted) setBusy(false);
  }
}

onSfwChange(sfw => {
  resetExplanation(explainMd5);
  if (!sfw || !galleryRequest) return;
  galleryRequest.abort();
  galleryRequest = null;
  setBusy(false);
  render(null);
  inspect(null);
  status.dataset.error = "false";
  status.textContent = "Режим SFW включён — нажмите «Рассчитать», чтобы загрузить general-изображение.";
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
