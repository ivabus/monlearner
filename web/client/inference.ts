import { json, request } from "./api.js";
import type { InferenceResult } from "./contracts.js";
import { errorMessage, get } from "./dom.js";
import { setupInspector } from "./inference-inspector.js";
import { renderCheckpoint } from "./ui.js";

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
const inspect = setupInspector();
let busy = false;

function recommendationText(recommendation: NonNullable<InferenceResult["recommendation"]>) {
  const { mode, category, calibrated, threshold } = recommendation;
  const regression = mode === "regression";
  const format = (value: number) => regression ? score.format(value).replace("-", "−") : percent.format(value);
  const label = !regression && calibrated ? "вероятность" : "оценка";
  const cutoff = threshold != null && (regression || calibrated) ? ` (порог ${format(threshold)})` : "";
  return `${labels[category]} · ${label} ${format(recommendation.score)}${cutoff}`;
}

function render(result: InferenceResult | null) {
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

async function predict(message: string, operation: () => Promise<InferenceResult>) {
  if (busy) return;
  busy = button.disabled = upload.disabled = fileInput.disabled = true;
  stage.setAttribute("aria-busy", "true");
  status.textContent = message;
  status.dataset.error = "false";
  render(null);
  inspect(null, true);
  try {
    const result = await operation();
    render(result);
    inspect(result);
    status.textContent = "Прогноз готов.";
  } catch (error) {
    inspect(null);
    status.dataset.error = "true";
    status.textContent = errorMessage(error);
  } finally {
    busy = button.disabled = upload.disabled = fileInput.disabled = false;
    stage.setAttribute("aria-busy", "false");
  }
}

function predictFile(file?: File) {
  if (!file) return;
  void predict("Загружаю файл и рассчитываю прогноз…", async () => {
    const params = new URLSearchParams({ name: file.name });
    const response = await request(`/api/inference/file?${params}`, {
      method: "POST",
      headers: { "Content-Type": "application/octet-stream" },
      body: file,
    });
    return response.json();
  });
}

get("inference-search", "form").addEventListener("submit", event => {
  event.preventDefault();
  void predict("Рассчитываю прогноз…", () => json<InferenceResult>("/api/inference", { query: input.value }));
});
upload.addEventListener("click", () => fileInput.click());
fileInput.addEventListener("change", () => {
  const file = fileInput.files?.[0];
  fileInput.value = "";
  predictFile(file);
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
  predictFile(event.dataTransfer.files[0]);
});
