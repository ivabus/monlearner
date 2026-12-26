import type { ImageKey, OutlierRating, OutliersData, Point, PredictionSource, Rating, ReviewAxis, TrainingState } from "./contracts.js";
import { get, errorMessage } from "./dom.js";
import { json, request } from "./api.js";
import { createScorePlane } from "./score-plane.js";
import { guardDraft, onSfwChange, setActionLabel, setupModelReload } from "./ui.js";

const number = new Intl.NumberFormat("ru", { maximumFractionDigits: 2 });
const pageSize = 24;
const key = (entry: ImageKey) => `${entry.image_id}/${entry.md5}`;
const name = (entry: Rating) => entry.name ?? `monbooru #${entry.image_id}`;
const fields = [get("outlier-x", "input"), get("outlier-y", "input")];
const axisSelect = get("outlier-axis", "select");
const sourceSelect = get("outlier-source", "select");
const minGap = get("outlier-min-gap", "input");
const results = get("outlier-results");
const preview = get("outlier-preview", "img");
let ratings: OutlierRating[] = [];
let selected: OutlierRating | null = null;
let page = 0;
let loadRequest: AbortController | null = null;
let saving = false;
let threshold = minGap.valueAsNumber;
let previewReady = false;
const drafts = new Map<string, { previous: Point; values: string[] }>();
const reviewed = new Set<string>();
guardDraft(() => drafts.size > 0 || saving);
let previewRequest: AbortController | null = null;
let previewUrl: string | null = null;
let modelRevision: string | null = null;
let pendingRevision: string | null = null;
let predictionSource: PredictionSource = "oof";
sourceSelect.value = predictionSource;
let trainingRequest = false;
const scorePlane = createScorePlane(get("outlier-plot"), {
  getPoint() {
    return fields.every(field => field.validity.valid) ? point() : selected;
  },
  change(values) {
    setPoint(values);
    updateDraft();
  },
  submit: () => get("outlier-form", "form").requestSubmit(),
});

function status(id: string, message: string, error = false) {
  const output = get(id);
  if (output.textContent !== message) output.textContent = message;
  output.dataset.error = String(error);
}

function point(): Point {
  return { x: fields[0].valueAsNumber, y: fields[1].valueAsNumber };
}

function setPoint({ x, y }: Point) {
  fields[0].value = String(x);
  fields[1].value = String(y);
}

function discrepancy(entry: OutlierRating) {
  const axis = axisSelect.value as ReviewAxis;
  return axis === "both" ? entry.distance : Math.abs(entry[axis] - entry.prediction[axis]);
}

function sortRatings() {
  ratings.sort((a, b) => discrepancy(b) - discrepancy(a) || b.distance - a.distance);
}

function renderDistance() {
  const axis = axisSelect.value as ReviewAxis;
  get("outlier-distance-label").textContent = axis === "both" ? "Расхождение" : `Расхождение по ${axis.toUpperCase()}`;
  get("outlier-distance").textContent = selected ? number.format(discrepancy(selected)) : "";
}

function renderControls() {
  const loading = Boolean(loadRequest);
  const busy = loading || saving;
  fields.forEach(field => { field.disabled = busy; });
  axisSelect.disabled = busy;
  minGap.disabled = busy;
  get("outlier-include-reviewed", "input").disabled = busy;
  sourceSelect.disabled = busy;
  const valid = fields.every(field => field.validity.valid);
  const values = point();
  scorePlane.setDisabled(busy || !selected);
  scorePlane.render(selected && valid ? values : null, selected?.prediction ?? null);
  get("reload-outliers", "button").disabled = busy;
  get("outlier-use-model", "button").disabled = busy || !previewReady;
  get("outlier-discard", "button").hidden = !selected || !drafts.has(key(selected));
  get("outlier-discard", "button").disabled = busy;
  const save = get("outlier-save", "button");
  save.disabled = busy || !selected || !previewReady || !valid;
  const unchanged = selected && values.x === selected.x && values.y === selected.y;
  setActionLabel(save, unchanged ? "Оставить и дальше" : "Сохранить и дальше");
  results.setAttribute("aria-busy", String(loading));
}

function filteredRatings() {
  return ratings.filter(entry => (get("outlier-include-reviewed", "input").checked || !reviewed.has(key(entry)))
    && discrepancy(entry) >= threshold);
}

function showPage(keep = false, nextKey?: string) {
  const filtered = filteredRatings();
  const index = nextKey ? filtered.findIndex(entry => key(entry) === nextKey) : -1;
  if (index >= 0) page = Math.floor(index / pageSize);
  page = Math.max(0, Math.min(page, Math.ceil(filtered.length / pageSize) - 1));
  const items = filtered.slice(page * pageSize, (page + 1) * pageSize);
  const selectedKey = selected && key(selected);
  const row = index >= 0 ? filtered[index] : keep && selectedKey ? items.find(entry => key(entry) === selectedKey) : null;
  select(row || items[0] || null);
  renderList(filtered);
  results.scrollTop = 0;
  get("outlier-placeholder").textContent = ratings.length
    ? "Нет расхождений для выбранного порога или все подходящие записи уже разобраны."
    : "В этой выборке нет изображений с прогнозом.";
}

function renderList(filtered = filteredRatings()) {
  const first = page * pageSize;
  const fragment = document.createDocumentFragment();
  for (const entry of filtered.slice(first, first + pageSize)) {
    const formattedDistance = number.format(discrepancy(entry));
    const item = document.createElement("button");
    item.type = "button";
    item.className = "outlier-result";
    item.setAttribute("aria-pressed", String(entry === selected));
    const image = new Image();
    image.alt = "";
    image.loading = "lazy";
    image.src = `/api/map/thumbnail/${key(entry)}`;
    image.addEventListener("error", () => { image.hidden = true; });
    const label = document.createElement("span");
    label.textContent = name(entry);
    const distance = document.createElement("strong");
    distance.textContent = formattedDistance;
    item.append(image, label, distance);
    item.addEventListener("click", () => {
      if (loadRequest || saving || entry === selected) return;
      results.querySelector('[aria-pressed="true"]')?.setAttribute("aria-pressed", "false");
      select(entry);
      item.setAttribute("aria-pressed", "true");
    });
    fragment.append(item);
  }
  results.replaceChildren(fragment);
  get("outlier-pagination").hidden = filtered.length <= pageSize;
  get("outlier-prev", "button").disabled = page === 0;
  get("outlier-next", "button").disabled = first + pageSize >= filtered.length;
  get("outlier-page").textContent = `${first + 1}–${Math.min(first + pageSize, filtered.length)} из ${filtered.length}`;
  get("outlier-coverage").textContent = `К разбору ${filtered.length} · С прогнозом ${ratings.length} из ${coverageTotal}`;
}

let coverageTotal = 0;

async function loadPreview(entry: OutlierRating | null) {
  previewRequest?.abort();
  preview.hidden = true;
  preview.removeAttribute("src");
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = null;
  previewReady = false;
  get("outlier-retry-preview", "button").hidden = true;
  get("outlier-link", "a").hidden = true;
  if (!entry) return;

  const controller = new AbortController();
  previewRequest = controller;
  status("outlier-preview-status", "Загружаю изображение…");
  try {
    const response = await request(`/api/map/image/${key(entry)}`, { signal: controller.signal });
    const blob = await response.blob();
    if (controller.signal.aborted) return;
    previewUrl = URL.createObjectURL(blob);
    preview.src = previewUrl;
    await preview.decode();
    if (controller.signal.aborted) return;
    preview.hidden = false;
    status("outlier-preview-status", "");
    const source = response.headers.get("X-Image-Page");
    if (source) {
      get("outlier-link", "a").href = source;
      get("outlier-link", "a").hidden = false;
    }
  } catch (error) {
    if (!controller.signal.aborted) {
      status("outlier-preview-status", errorMessage(error), true);
      get("outlier-retry-preview", "button").hidden = false;
    }
  } finally {
    if (!controller.signal.aborted) {
      previewReady = !preview.hidden;
      renderControls();
    }
  }
}

function select(entry: OutlierRating | null) {
  const sameImage = entry && selected && key(entry) === key(selected);
  selected = entry;
  get("outlier-detail").hidden = !entry;
  get("outlier-placeholder").hidden = Boolean(entry);
  status("outlier-save-status", "");
  if (entry) {
    get("outlier-name").textContent = preview.alt = name(entry);
    for (const axis of ["x", "y"] as const) get(`outlier-model-${axis}`).textContent = number.format(entry.prediction[axis]);
    setPoint(entry);
    const savedDraft = drafts.get(key(entry));
    if (savedDraft) {
      fields.forEach((field, i) => { field.value = savedDraft.values[i]; });
      if (savedDraft.previous.x !== entry.x || savedDraft.previous.y !== entry.y) {
        status("outlier-save-status", "Сохранённая оценка изменилась. Сбросьте черновик, чтобы взять новые значения.", true);
      }
    }
  }
  renderDistance();
  if (!sameImage || !previewReady) loadPreview(entry);
  renderControls();
}

function refreshTrainedModel() {
  if (loadRequest || saving || !pendingRevision) return;
  const changed = pendingRevision !== modelRevision;
  pendingRevision = null;
  if (changed) {
    reviewed.clear();
    reload();
  }
}

async function reload({ source = predictionSource }: { source?: PredictionSource } = {}) {
  if (loadRequest || saving) return;
  const controller = new AbortController();
  loadRequest = controller;
  renderControls();
  status("outlier-status", source === "oof" ? "Загружаю прогнозы вне фолда…" : "Сравниваю оценки с прогнозом модели…");
  try {
    const fetchSource = async (mode: PredictionSource): Promise<OutliersData> => {
      const response = await request(`/api/outliers?prediction=${mode}`, { signal: controller.signal });
      return response.json();
    };
    let data = await fetchSource(source);
    if (controller.signal.aborted) return;
    if (source === "oof" && !data.oof_available && data.prediction_source === "oof") {
      data = await fetchSource("final");
    }
    if (controller.signal.aborted) return;
    if (predictionSource !== data.prediction_source) reviewed.clear();
    modelRevision = data.model_revision;
    predictionSource = data.prediction_source ?? "final";
    sourceSelect.value = predictionSource;
    sourceSelect.options[1].disabled = !data.oof_available;
    const oof = predictionSource === "oof";
    const hint = get("outlier-source-hint");
    hint.hidden = data.oof_available && !oof;
    hint.textContent = data.oof_available
      ? "Сохранённые прогнозы для изображений вне фолда обучения сравниваются с текущими оценками."
      : "В этом чекпойнте нет OOF-прогнозов. Они появятся после переобучения.";
    if (!data.prediction_source) hint.textContent = "Для режима OOF перезапустите MonLearner.";
    get("outlier-prediction-label").textContent = oof ? "OOF-прогноз" : "Итоговый прогноз";
    get("outlier-placeholder").textContent = oof && !data.ratings.length
      ? "Нет изображений с OOF-прогнозом."
      : "Выберите изображение в списке.";
    get("outlier-model").textContent = `${data.encoder_name} · ${data.image_size}×${data.image_size}`;
    for (const axis of ["x", "y"] as const) get(`outlier-label-${axis}`).textContent = data.axes[axis];
    const differentAxes = data.model_axes && (["x", "y"] as const).some(axis => data.model_axes[axis] !== data.axes[axis]);
    get("outlier-model-axes").textContent = differentAxes ? `Шкалы прогноза · ${data.model_axes.x} / ${data.model_axes.y}` : "";
    coverageTotal = data.total;
    const warnings = [data.warning];
    if (!oof && data.skipped) warnings.push(`Без прогноза ${data.skipped}. ${data.problem ?? ""}`);
    if (!data.total && !data.warning) warnings.push("В датасете пока нет оценок.");
    status("outlier-status", warnings.filter(Boolean).join(" "), Boolean(data.warning || (!oof && data.skipped)));
    ratings = data.ratings;
    sortRatings();
    const selectedKey = selected && key(selected);
    const index = selectedKey ? filteredRatings().findIndex(entry => key(entry) === selectedKey) : -1;
    page = Math.floor(Math.max(0, index) / pageSize);
    showPage(true);
  } catch (error) {
    if (controller.signal.aborted) return;
    sourceSelect.value = predictionSource;
    status("outlier-status", errorMessage(error), true);
  } finally {
    if (loadRequest === controller) {
      loadRequest = null;
      renderControls();
      refreshTrainedModel();
    }
  }
}

async function checkTraining() {
  if (trainingRequest) return;
  trainingRequest = true;
  try {
    const data = await json<TrainingState>("/api/training");
    pendingRevision = data.model_revision;
    refreshTrainedModel();
    if (data.status === "running") setTimeout(checkTraining, 3000);
  } catch {
    // The discrepancy list can be used while training status is unavailable.
  } finally {
    trainingRequest = false;
  }
}

get("reload-outliers", "button").addEventListener("click", () => reload());
onSfwChange(() => {
  loadRequest?.abort();
  loadRequest = null;
  ratings = [];
  coverageTotal = page = 0;
  showPage();
  reload({ source: sourceSelect.value as PredictionSource });
});
setupModelReload(({ model_revision }) => {
  pendingRevision = model_revision;
  refreshTrainedModel();
});
sourceSelect.addEventListener("change", () => reload({ source: sourceSelect.value as PredictionSource }));
axisSelect.addEventListener("change", () => {
  sortRatings();
  page = 0;
  showPage();
});
get("outlier-include-reviewed", "input").addEventListener("change", () => showPage(true));
minGap.addEventListener("change", () => {
  if (!minGap.reportValidity()) return;
  threshold = minGap.valueAsNumber;
  page = 0;
  showPage();
});
function updateDraft() {
  if (!selected) return;
  const values = point();
  const id = key(selected);
  if (values.x === selected.x && values.y === selected.y) drafts.delete(id);
  else {
    const previous = drafts.get(id)?.previous ?? { x: selected.x, y: selected.y };
    drafts.set(id, { previous, values: fields.map(field => field.value) });
  }
  renderControls();
}
get("outlier-form", "form").addEventListener("input", updateDraft);
get("outlier-discard", "button").addEventListener("click", () => {
  if (!selected) return;
  setPoint(selected);
  status("outlier-save-status", "");
  updateDraft();
});
get("outlier-retry-preview", "button").addEventListener("click", () => {
  loadPreview(selected);
  renderControls();
});
get("outlier-use-model", "button").addEventListener("click", () => {
  if (!selected || loadRequest || saving) return;
  setPoint(selected.prediction);
  updateDraft();
});

for (const [id, delta] of [["outlier-prev", -1], ["outlier-next", 1]] as const) {
  get(id).addEventListener("click", () => {
    if (loadRequest || saving) return;
    page += delta;
    showPage();
  });
}

get("outlier-form", "form").addEventListener("submit", async event => {
  event.preventDefault();
  if (!selected || get("outlier-save", "button").disabled) return;
  const entry = selected;
  const savedRatings = ratings;
  const values = point();
  const filtered = filteredRatings();
  const next = filtered[filtered.indexOf(entry) + 1];
  if (values.x === entry.x && values.y === entry.y) {
    drafts.delete(key(entry));
    reviewed.add(key(entry));
    get("outlier-include-reviewed", "input").checked = false;
    showPage(false, next && key(next));
    status("outlier-status", `Оценка ${name(entry)} оставлена без изменений.`);
    return;
  }
  const previous = drafts.get(key(entry))?.previous ?? { x: entry.x, y: entry.y };
  saving = true;
  renderControls();
  status("outlier-save-status", "Сохраняю оценку…");
  try {
    await json("/api/map/ratings", {
      entries: [{ image_id: entry.image_id, md5: entry.md5, previous, ...values }],
    });
    drafts.delete(key(entry));
    reviewed.add(key(entry));
    if (ratings !== savedRatings) return;
    get("outlier-include-reviewed", "input").checked = false;
    Object.assign(entry, values, {
      distance: Math.hypot(values.x - entry.prediction.x, values.y - entry.prediction.y),
    });
    sortRatings();
    showPage(false, next && key(next));
    status("outlier-status", `Оценка ${name(entry)} сохранена.`);
  } catch (error) {
    status("outlier-save-status", errorMessage(error), true);
  } finally {
    saving = false;
    if (ratings !== savedRatings) reload();
    renderControls();
    refreshTrainedModel();
  }
});

window.addEventListener("pageshow", ({ persisted }) => { if (persisted) checkTraining(); });
reload();
checkTraining();
