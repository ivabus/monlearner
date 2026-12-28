import type { ImportDecisionResult, ImportOutlier, ImportReport, ImportTags, PredictionSource } from "./contracts.js";
import { get, errorMessage } from "./dom.js";
import { HttpError, json, request } from "./api.js";
import { guardDraft, onSfwChange, setActionLabel, setupModelReload } from "./ui.js";

const prediction = get("prediction", "select");
const filter = get("filter", "select");
const preview = get("preview", "img");
const decisions = get("import-decisions");
const decisionStatus = get("decision-status");
const confirmation = get("import-confirm");
const probability = new Intl.NumberFormat("ru", { minimumFractionDigits: 2, maximumFractionDigits: 4 });
const percentagePoints = new Intl.NumberFormat("ru", { maximumFractionDigits: 2 });
const scoreDistance = new Intl.NumberFormat("ru", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
const signedScore = new Intl.NumberFormat("ru", { minimumFractionDigits: 2, maximumFractionDigits: 2, signDisplay: "exceptZero" });
const pageSize = 24;
const name = (row: ImportOutlier) => `${row.gallery} #${row.image_id}`;
const label = (value: 0 | 1) => value ? "Рекомендовать" : "Отклонить";
let report: ImportReport | undefined;
let page = 0;
let selected: ImportOutlier | undefined;
let previewRequest: AbortController | undefined;
let previewUrl: string | null = null;
let saving = false;
const pendingLabels = new Set<string>();
const notices = document.createElement("div");
notices.className = "decision-notices";
notices.setAttribute("aria-live", "polite");
document.body.append(notices);
guardDraft(() => saving || pendingLabels.size > 0);
let writes = Promise.resolve();
let reportRequest = 0;
let currentTags: ImportTags | null = null;
let previewReady = false;
let pendingDecision: {
  button: HTMLButtonElement;
  row: ImportOutlier;
  tags: ImportTags;
  label: string;
} | null = null;
const decisionKey = (row: ImportOutlier) => `${row.gallery}/${row.image_id}/${row.md5}`;
const asset = (kind: "image" | "thumbnail" | "decision", row: ImportOutlier) => `/api/import-outliers/${kind}/${row.image_id}/${row.md5}?gallery=${encodeURIComponent(row.gallery)}`;

function renderDecision() {
  const allowed = selected && ["default", "streaming"].includes(selected.gallery);
  const ready = Boolean(allowed && !saving && !get("reload", "button").disabled && previewReady && currentTags);
  for (const button of decisions.querySelectorAll("button")) button.disabled = !ready;
  if (selected && !allowed) decisionStatus.textContent = "Изменение решения доступно для галерей default и streaming.";
}

async function select(row?: ImportOutlier) {
  clearConfirmation();
  selected = row;
  currentTags = null;
  previewReady = false;
  previewRequest?.abort();
  preview.hidden = true;
  preview.removeAttribute("src");
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = null;
  get("image-link", "a").hidden = true;
  get("import-retry-preview", "button").hidden = true;
  get("detail").hidden = !row;
  get("placeholder").hidden = Boolean(row);
  get("import-current").textContent = "";
  decisionStatus.textContent = "";
  decisionStatus.dataset.error = "false";
  renderDecision();
  if (!row || !report) return;

  get("image-name").textContent = preview.alt = name(row);
  get("label").textContent = label(row.label);
  get("decision").textContent = label(row.predicted) + (row.uncertain ? " · в зоне неопределённости" : "");
  const formatter = report.mode === "regression" ? signedScore : probability;
  get("score").textContent = [row.score, report.threshold].map(value => formatter.format(value).replace("-", "−")).join(" / ");
  get("arena-row").hidden = row.arena_elo == null;
  get("arena-info").textContent = row.arena_elo == null ? "" :
    `${Math.round(row.arena_elo)} Elo · боёв ${row.arena_matches ?? 0} ` +
    `(${row.arena_wins ?? 0}В/${row.arena_losses ?? 0}П/${row.arena_draws ?? 0}Н)` +
    (row.arena_conflict ? " · конфликт с меткой" : "");
  get("fold-row").hidden = prediction.value !== "oof";
  get("fold").textContent = row.fold;
  const controller = new AbortController();
  previewRequest = controller;
  const status = get("preview-status");
  status.textContent = "Загружаю изображение…";
  status.dataset.error = "false";
  if (["default", "streaming"].includes(row.gallery)) {
    loadTags(row, controller.signal);
  }
  try {
    const response = await request(asset("image", row), {
      signal: controller.signal,
    });
    const blob = await response.blob();
    if (controller.signal.aborted) return;
    previewUrl = URL.createObjectURL(blob);
    preview.src = previewUrl;
    await preview.decode();
    if (controller.signal.aborted) return;
    preview.hidden = false;
    previewReady = true;
    status.textContent = "";
    const link = response.headers.get("X-Image-Page");
    if (link) {
      get("image-link", "a").href = link;
      get("image-link", "a").hidden = false;
    }
  } catch (error) {
    if (controller.signal.aborted) return;
    status.textContent = errorMessage(error);
    status.dataset.error = "true";
    get("import-retry-preview", "button").hidden = false;
  } finally {
    if (!controller.signal.aborted) renderDecision();
  }
}

async function loadTags(row: ImportOutlier, signal: AbortSignal) {
  const caption = get("import-current");
  caption.textContent = "Загружаю текущие теги Monbooru…";
  try {
    const response = await request(asset("decision", row), { signal });
    const tags: ImportTags = await response.json();
    if (signal.aborted) return;
    currentTags = tags;
    const label = tags.importing && tags.rejecting ? "оба тега решения" : tags.importing ? "импорт одобрен"
      : tags.rejecting ? "импорт отклонён" : "тег решения отсутствует";
    caption.textContent = `Сейчас в Monbooru: ${label} · тег train для X/Y ${tags.training ? "установлен" : "отсутствует"}.`;
  } catch (error) {
    if (signal.aborted) return;
    caption.textContent = errorMessage(error);
    get("import-retry-preview", "button").hidden = false;
  } finally {
    if (!signal.aborted) renderDecision();
  }
}

function filteredErrors() {
  return (report?.sources[prediction.value as PredictionSource].errors ?? []).filter(row =>
    !pendingLabels.has(decisionKey(row)) && (filter.value === "arena_conflict"
      ? row.arena_conflict === true
      : !filter.value || String(row.predicted) === filter.value));
}

function render(following?: ReadonlySet<string>) {
  if (!report) return;
  for (const option of prediction.options) option.disabled = !report.sources[option.value as PredictionSource].scored;
  if (!report.sources[prediction.value as PredictionSource].scored) {
    const alternative = prediction.value === "final" ? "oof" : "final";
    if (report.sources[alternative].scored) prediction.value = alternative;
  }
  const { scored, errors } = report.sources[prediction.value as PredictionSource];
  const rows = filteredErrors();
  const followingIndex = following ? rows.findIndex(row => following.has(decisionKey(row))) : -1;
  if (followingIndex >= 0) page = Math.floor(followingIndex / pageSize);
  page = Math.min(page, Math.floor(Math.max(0, rows.length - 1) / pageSize));
  const first = page * pageSize;
  const visible = rows.slice(first, first + pageSize);
  const updatedSelection = selected && visible.find(row => decisionKey(row) === decisionKey(selected!));
  const next = followingIndex >= 0 ? rows[followingIndex] : (updatedSelection ?? visible[0]);
  if (next !== selected) select(next);
  const results = get("results");
  results.replaceChildren(...visible.map(row => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "outlier-result";
    button.setAttribute("aria-pressed", String(row === selected));
    const thumbnail = new Image();
    thumbnail.alt = "";
    thumbnail.loading = "lazy";
    thumbnail.decoding = "async";
    thumbnail.src = asset("thumbnail", row);
    thumbnail.addEventListener("error", () => { thumbnail.hidden = true; });
    const title = document.createElement("span");
    const errorType = row.uncertain ? "У порога" : row.predicted ? "Лишняя" : "Пропущенная";
    title.textContent = `${name(row)} · ${errorType}`;
    if (row.arena_conflict && row.arena_elo != null) {
      const marker = document.createElement("small");
      marker.textContent = `Арена ${Math.round(row.arena_elo)} Elo`;
      title.append(document.createElement("br"), marker);
    }
    const distance = document.createElement("strong");
    distance.textContent = report?.mode === "regression"
      ? scoreDistance.format(row.distance)
      : `${percentagePoints.format(row.distance * 100)} п. п.`;
    button.append(thumbnail, title, distance);
    button.addEventListener("click", () => {
      if (saving || row === selected) return;
      results.querySelector('[aria-pressed="true"]')?.setAttribute("aria-pressed", "false");
      button.setAttribute("aria-pressed", "true");
      select(row);
    });
    return button;
  }));
  results.scrollTop = 0;
  if (followingIndex >= 0) results.querySelector('[aria-pressed="true"]')?.scrollIntoView({ block: "nearest" });
  let message = `С прогнозом ${scored} из ${report.total} · Ошибок ${errors.length} · Показано по фильтру ${rows.length}`;
  if (report.skipped) message += ` · Некорректных строк ${report.skipped}`;
  if (!scored) message = `Для этого режима в отчёте нет прогнозов. ${message}`;
  get("status").textContent = message;
  get("placeholder").textContent = "Нет расхождений для выбранного режима и фильтра.";
  get("report-info").textContent = report.modified
    ? `Снимок ${report.filename} · ${new Date(report.modified).toLocaleString("ru")}. Текущие теги видны в карточке.`
    : "Прогнозы и метки из сохранённого отчёта. Текущие теги видны в карточке.";
  get("pagination").hidden = rows.length <= pageSize;
  get("prev", "button").disabled = page === 0;
  get("next", "button").disabled = first + pageSize >= rows.length;
  get("page").textContent = `${first + 1}–${Math.min(first + pageSize, rows.length)} из ${rows.length}`;
}

async function reload() {
  const requestId = ++reportRequest;
  clearConfirmation();
  const status = get("status");
  get("reload", "button").disabled = prediction.disabled = filter.disabled = true;
  renderDecision();
  status.dataset.error = "false";
  status.textContent = "Загружаю отчёт…";
  try {
    const updated = await json<ImportReport>("/api/import-outliers");
    if (requestId !== reportRequest) return;
    report = updated;
    page = 0;
    render();
  } catch (error) {
    if (requestId !== reportRequest) return;
    status.dataset.error = "true";
    status.textContent = errorMessage(error);
    if (!report) get("placeholder").textContent = "Отчёт недоступен.";
  } finally {
    if (requestId === reportRequest) {
      get("reload", "button").disabled = saving;
      prediction.disabled = filter.disabled = saving || !report;
      renderDecision();
    }
  }
}

for (const control of [prediction, filter]) {
  control.addEventListener("change", () => {
    clearConfirmation();
    page = 0;
    render();
  });
}
for (const [id, delta] of [["prev", -1], ["next", 1]] as const) {
  get(id).addEventListener("click", () => {
    if (saving) return;
    clearConfirmation();
    page += delta;
    render();
  });
}

function clearConfirmation(restoreFocus = false) {
  if (!pendingDecision) return;
  const { button, label } = pendingDecision;
  pendingDecision = null;
  confirmation.hidden = true;
  setActionLabel(button, label);
  button.removeAttribute("data-confirming");
  button.removeAttribute("aria-describedby");
  if (restoreFocus) button.focus({ preventScroll: true });
}

function showConfirmation(button: HTMLButtonElement, row: ImportOutlier, tags: ImportTags, action: string, effects: string[]) {
  clearConfirmation();
  pendingDecision = { button, row, tags, label: button.textContent ?? "" };
  get("import-confirm-title").textContent = `${action} для ${name(row)}?`;
  get("import-confirm-effects").textContent = effects.join("\n");
  confirmation.hidden = false;
  setActionLabel(button, "Подтвердить");
  button.dataset.confirming = "";
  button.setAttribute("aria-describedby", "import-confirm-title import-confirm-effects");
}

get("import-confirm-cancel", "button").addEventListener("click", () => clearConfirmation(true));
document.addEventListener("keydown", event => {
  if (event.key === "Escape" && pendingDecision) {
    event.preventDefault();
    clearConfirmation(true);
  }
});
decisions.addEventListener("keydown", event => {
  if (event.repeat && (event.key === "Enter" || event.key === " ")) event.preventDefault();
});
decisions.addEventListener("click", event => {
  const button = event.target instanceof Element ? event.target.closest<HTMLButtonElement>("button[data-decision]") : null;
  if (!button || button.disabled || !selected || saving || get("reload", "button").disabled) return;
  const row = selected;
  const tags = currentTags;
  const decision = button.dataset.decision;
  if (!tags || !decision) return;
  const training = decision.endsWith("_train");
  const importing = decision === "import" || decision === "import_train";
  if (row.gallery !== "default" &&
      (pendingDecision?.button !== button || pendingDecision.row !== row || pendingDecision.tags !== tags)) {
    const action = importing ? "Одобрить импорт" : "Отклонить импорт";
    const effects = [];
    if (training && !tags.training) effects.push("Оригинал получит тег train для обучения модели X/Y.");
    if (tags.training) effects.push("Тег train для обучения X/Y сохранится.");
    if (row.gallery === "streaming") {
      if (importing) effects.push(tags.default_exists
        ? "Существующая копия в default получит тег import, а исходник в streaming будет удалён после проверки."
        : "В default будет создана копия, а исходник в streaming будет удалён после проверки.");
      else if (tags.default_exists) effects.push("Существующая копия в default получит тег no_import.");
      if (tags.inbox && !importing) effects.push("Оригинал будет убран из входящих.");
    }
    showConfirmation(button, row, tags, action, effects);
    return;
  }
  clearConfirmation();
  const before = filteredErrors();
  const index = before.indexOf(row);
  const following = new Set(before.slice(index + 1).map(decisionKey));
  if (row.gallery === "default") {
    const key = decisionKey(row);
    pendingLabels.add(key);
    const notice = document.createElement("div");
    const undo = document.createElement("button");
    undo.type = "button";
    undo.textContent = "Отменить";
    notice.append(`${name(row)} · ${button.textContent} · через 5 с`, undo);
    notices.prepend(notice);
    render(following);
    // Delay the write so Undo also preserves the original training tag.
    const timer = globalThis.setTimeout(() => {
      notice.textContent = `${name(row)} · Сохраняю решение…`;
      writes = writes.then(() => saveDecision(row, tags, decision, undefined, notice));
    }, 5000);
    undo.addEventListener("click", () => {
      clearTimeout(timer);
      notice.remove();
      pendingLabels.delete(key);
      // Resolve the selection against the current, SFW-filtered report.
      render(new Set([key]));
    });
  } else {
    writes = writes.then(() => saveDecision(row, tags, decision, following));
  }
});

async function saveDecision(row: ImportOutlier, tags: ImportTags, decision: string,
    following?: ReadonlySet<string>, notice?: HTMLElement) {
  const training = decision.endsWith("_train");
  const importing = decision === "import" || decision === "import_train";
  // An older report fetch must not replace the report returned by this write.
  const requestId = ++reportRequest;
  saving = true;
  get("reload", "button").disabled = prediction.disabled = filter.disabled = true;
  renderDecision();
  if (!notice) decisionStatus.textContent = "Сохраняю решение…";
  let failure;
  try {
    const result = await json<ImportDecisionResult>(`/api/import-outliers/decision/${row.image_id}/${row.md5}`, {
      gallery: row.gallery,
      decision,
      expected: tags,
    });
    const outcome = importing ? "импорт одобрен" : "импорт отклонён";
    get("saved-status").textContent = `${name(row)} · ${outcome}${training ? " · тег train установлен" : ""}.`;
    if (requestId !== reportRequest) return;
    if (result.report) {
      pendingLabels.delete(decisionKey(row));
      report = result.report;
      render(following);
    } else {
      failure = result.warning ?? "Решение сохранено. Не удалось обновить список.";
    }
  } catch (error) {
    failure = error instanceof HttpError && (error.status === 401 || error.status === 403)
      ? "У токена недостаточно прав. Проверьте права на изменение тегов и запись в default в настройках monbooru."
      : `${errorMessage(error)} Проверьте текущие теги перед повтором.`;
  } finally {
    pendingLabels.delete(decisionKey(row));
    saving = false;
    if (notice) {
      if (failure) {
        notice.dataset.error = "true";
        const dismiss = document.createElement("button");
        dismiss.type = "button";
        dismiss.textContent = "Скрыть";
        dismiss.addEventListener("click", () => notice.remove());
        notice.replaceChildren(`${name(row)} · ${failure}`, dismiss);
      } else notice.remove();
    }
    if (requestId !== reportRequest || !report) {
      // The SFW reload may have finished before the decision was committed.
      if (failure) get("saved-status").textContent = failure;
      void reload();
    } else {
      get("reload", "button").disabled = prediction.disabled = filter.disabled = false;
      renderDecision();
      if (failure && notice) render();
      else if (failure) {
        select(selected);
        decisionStatus.dataset.error = "true";
        decisionStatus.textContent = failure;
      }
    }
  }
}
get("import-retry-preview", "button").addEventListener("click", () => select(selected));
get("reload", "button").addEventListener("click", reload);
setupModelReload(() => { if (!saving) return reload(); });
onSfwChange(() => {
  report = undefined;
  void select();
  get("results").replaceChildren();
  get("pagination").hidden = true;
  get("report-info").textContent = "";
  get("placeholder").textContent = "Загружаю отчёт…";
  void reload();
});
reload();
