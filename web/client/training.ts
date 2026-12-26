import type { ModelCompareResult, TasteConceptScore, TasteVocabularyResult, TrainingInfo, TrainingState } from "./contracts.js";
import { errorMessage } from "./dom.js";
import { json, request } from "./api.js";
import { setupLossChart } from "./training-loss.js";
import { checkpointChanged, checkpointDate, onSfwChange, setActionLabel, setupModelReload } from "./ui.js";

const paths = { xy: "/api/training", import: "/api/map/import/training" };
const pollInterval = 1000;
const number = new Intl.NumberFormat("ru", { maximumSignificantDigits: 5 });
const signed = new Intl.NumberFormat("ru", { maximumSignificantDigits: 5, signDisplay: "exceptZero" });
const correlation = new Intl.NumberFormat("ru", { minimumFractionDigits: 3, signDisplay: "exceptZero" });

function tasteRow(concept: TasteConceptScore) {
  const row = document.createElement("tr");
  const label = document.createElement("th");
  label.scope = "row";
  label.textContent = `${concept.positive} ↔ ${concept.negative}`;
  const support = document.createElement("small");
  support.textContent = `Изображений · ${concept.support.toLocaleString("ru")}`;
  label.append(support);
  row.append(label);
  for (const value of [concept.x_corr, concept.y_corr, concept.import_corr]) {
    const cell = row.insertCell();
    if (value == null || !Number.isFinite(value)) {
      cell.textContent = "—";
      continue;
    }
    const bar = document.createElement("span");
    bar.className = "taste-bar";
    bar.setAttribute("aria-hidden", "true");
    bar.dataset.negative = String(value < 0);
    bar.style.setProperty("--extent", `${Math.min(1, Math.abs(value)) * 50}%`);
    cell.append(bar, correlation.format(value));
  }
  return row;
}

function setupTasteVocabulary(panel: HTMLElement) {
  const analyze = panel.querySelector<HTMLButtonElement>("[data-analyze-taste]")!;
  const status = panel.querySelector<HTMLElement>("[data-taste-status]")!;
  const results = panel.querySelector<HTMLElement>("#taste-results")!;
  const body = results.querySelector("tbody")!;
  let pending: AbortController | undefined;

  function clear() {
    pending?.abort();
    pending = undefined;
    analyze.disabled = false;
    status.dataset.error = "false";
    status.textContent = "";
    results.hidden = true;
    body.replaceChildren();
  }

  onSfwChange(clear);
  analyze.addEventListener("click", async () => {
    clear();
    const controller = pending = new AbortController();
    analyze.disabled = true;
    status.textContent = "Сопоставляю понятия с оценками…";
    try {
      const response = await request("/api/search/taste-vocabulary", { signal: controller.signal, cache: "no-store" });
      const data: TasteVocabularyResult = await response.json();
      if (controller.signal.aborted) return;
      if (!data.available) {
        status.textContent = "Анализ недоступен. " + (data.problem || "Проверьте, что модель SigLIP 2 доступна локально.");
        return;
      }
      if (!data.concepts.length) {
        status.textContent = "Недостаточно данных для анализа понятий.";
        return;
      }
      body.replaceChildren(...data.concepts.map(tasteRow));
      status.textContent = `Изображений в анализе · ${data.coverage.toLocaleString("ru")}`;
      results.hidden = false;
    } catch (error) {
      if (controller.signal.aborted) return;
      status.dataset.error = "true";
      status.textContent = `Не удалось выполнить анализ. ${errorMessage(error)}`;
    } finally {
      if (pending === controller) {
        pending = undefined;
        analyze.disabled = false;
      }
    }
  });
  return clear;
}

function renderComparison(output: HTMLElement, data: ModelCompareResult) {
  function table(title: string, label: string) {
    const table = document.createElement("table");
    table.style.cssText = "width:100%;border-spacing:0 6px;text-align:right";
    table.createCaption().textContent = title;
    const row = table.createTHead().insertRow();
    for (const text of [label, "Активная", ".trained/", "Δ"]) {
      const th = document.createElement("th");
      th.scope = "col";
      th.textContent = text;
      row.append(th);
    }
    row.cells[0].style.textAlign = "left";
    const body = table.createTBody();
    output.append(table);
    return (name: string, active: number | null, candidate: number | null, delta: number | null) => {
      const row = body.insertRow();
      const key = row.insertCell();
      key.style.cssText = "text-align:left;overflow-wrap:anywhere";
      key.textContent = name;
      for (const score of [active, candidate]) row.insertCell().textContent = score == null ? "—" : number.format(score);
      row.insertCell().textContent = delta == null ? "—" : signed.format(delta);
      return key;
    };
  }
  const metrics = new Set([...Object.keys(data.active_metrics), ...Object.keys(data.candidate_metrics), ...Object.keys(data.delta_metrics)]);
  if (metrics.size) {
    const add = table("Метрики · Δ = кандидат − активная", "Метрика");
    for (const key of metrics) add(key, data.active_metrics[key], data.candidate_metrics[key], data.delta_metrics[key]);
  }
  const flips = data.threshold_flips;
  if (flips) {
    const summary = document.createElement("p");
    summary.textContent = `Порог пересекли ${flips.total} · в рекомендации ${flips.to_recommended} · из рекомендаций ${flips.to_rejected}`;
    output.append(summary);
  }
  if (data.top_movers.length) {
    const add = table(data.kind === "xy" ? "Наибольший сдвиг по одной из осей" : "Наибольшие изменения оценки", "Изображение");
    for (const item of data.top_movers) {
      const label = item.image_id ? `#${item.image_id}` : item.md5.slice(0, 10);
      add(label, item.active_score, item.candidate_score, item.delta).title = item.md5;
    }
  }
}

const idle: Partial<Record<TrainingState["status"], string>> = { idle: "Можно запустить обучение.", unavailable: "Обучение недоступно для текущего запуска сервера." };

function setupJob(card: HTMLElement, onActivate: () => Promise<unknown>) {
  const action = card.querySelector<HTMLButtonElement>("button[data-start]")!;
  const activate = card.querySelector<HTMLButtonElement>("button[data-activate]")!;
  const compare = card.querySelector<HTMLButtonElement>("button[data-compare]")!;
  const comparison = card.querySelector<HTMLElement>("[data-comparison]")!;
  const comparisonStatus = card.querySelector<HTMLElement>("[data-comparison-status]")!;
  const comparisonResults = card.querySelector<HTMLElement>("[data-comparison-results]")!;
  const epochs = Array.from(card.querySelectorAll<HTMLInputElement>("[data-epochs]"));
  const learningRate = card.querySelector<HTMLInputElement>("[data-learning-rate]");
  const importFields = (["pairwise_weight", "dropout", "played_weight", "unplayed_weight", "batch_size"] as const).map(key => ({
    key,
    input: card.querySelector<HTMLInputElement>(`[data-${key.replaceAll("_", "-")}]`),
  }));
  const offline = card.querySelector<HTMLInputElement>("input[data-offline]");
  const external = card.querySelector<HTMLInputElement>("input[data-external-embeddings]")!;
  const info = card.querySelector<HTMLElement>(".model-info")!;
  const status = card.querySelector<HTMLElement>("[data-status]")!;
  const log = card.querySelector<HTMLElement>("[data-log]")!;
  const details = card.querySelector<HTMLDetailsElement>("[data-journal]")!;
  const chart = card.querySelector<HTMLElement>("[data-loss]");
  const showLoss = chart ? setupLossChart(chart) : undefined;
  const kind = card.dataset.training === "import" ? "import" : "xy";
  const path = paths[kind];
  let busy = false;
  let running = false;
  let trainedAvailable = false;
  let capabilities: TrainingInfo = {};
  let timer: number | undefined;
  let infoText = "";
  let comparisonRequest: AbortController | null = null;
  let pairwiseRun: { id: string | null; enabled: boolean } | undefined;

  function hideComparison() {
    comparisonRequest?.abort();
    comparisonRequest = null;
    comparison.hidden = true;
    comparisonResults.replaceChildren();
    comparisonStatus.textContent = "";
    compare.setAttribute("aria-expanded", "false");
    setActionLabel(compare, "Сравнить с активной");
  }

  onSfwChange(hideComparison);
  compare.addEventListener("click", async () => {
    if (!comparison.hidden) return hideComparison();
    if (busy || running || !trainedAvailable) return;
    const controller = new AbortController();
    comparisonRequest = controller;
    compare.setAttribute("aria-expanded", "true");
    setActionLabel(compare, "Скрыть сравнение");
    comparison.hidden = false;
    comparisonStatus.dataset.error = "false";
    comparisonStatus.textContent = "Сравниваю прогнозы моделей…";
    try {
      const response = await request(`/api/models/compare?kind=${kind}`, { signal: controller.signal, cache: "no-store" });
      const data: ModelCompareResult = await response.json();
      if (controller.signal.aborted) return;
      if (!data.available) {
        comparisonStatus.textContent = data.problem || "Сравнение пока недоступно.";
        return;
      }
      const active = data.active_revision?.slice(0, 12) ?? "—";
      const candidate = data.candidate_revision?.slice(0, 12) ?? "—";
      comparisonStatus.textContent = `Сравнено изображений — ${data.compared} · ${active} → ${candidate}`;
      renderComparison(comparisonResults, data);
    } catch (error) {
      if (controller.signal.aborted) return;
      comparisonStatus.dataset.error = "true";
      comparisonStatus.textContent = errorMessage(error);
    } finally {
      if (comparisonRequest === controller) comparisonRequest = null;
    }
  });

  function showInfo(model: TrainingInfo, logPath?: string) {
    const fingerprint = JSON.stringify([model, logPath]);
    if (fingerprint === infoText) return;
    infoText = fingerprint;
    const fields: [string, string | null | undefined, (string | null)?][] = [
      ["Активная модель", [model.checkpoint, model.encoder].filter(Boolean).join(" · ") || "Не загружена"],
      ["Тип модели", model.model_type ?? "—"],
      ["ID ревизии", model.revision?.slice(0, 12) || "—", model.revision],
      ["Дата обучения", checkpointDate(model.trained_at)],
      ["Активирован", checkpointDate(model.activated_at)],
      ["Архитектура", model.architecture],
      ["Выход обучения", model.output],
      ["Полный журнал", logPath],
      [
        "Активация",
        model.trained_available
          ? (kind === "xy"
            ? "Обученный чекпойнт X/Y готов — сначала активируйте его и переобучите рекомендатель, затем нажмите «Загрузить модели»."
            : "Обученный чекпойнт готов — нажмите «Активировать обученную модель» или «Загрузить модели».")
          : "Кнопка «Загрузить модели» активирует обученные чекпойнты и раскатывает их на рантайм.",
      ],
    ];
    info.replaceChildren(...fields.filter(([, value]) => value).flatMap(([label, value, title]) => {
      const term = document.createElement("dt");
      const description = document.createElement("dd");
      term.textContent = label;
      description.textContent = value ?? null;
      if (title) description.title = title;
      return [term, description];
    }));
  }

  function disableControls(disabled: boolean, disableCompare = disabled) {
    action.disabled = disabled;
    activate.hidden = !trainedAvailable;
    activate.disabled = disabled || !trainedAvailable;
    compare.hidden = !trainedAvailable;
    compare.disabled = disableCompare || !trainedAvailable;
    for (const field of epochs) field.disabled = disabled || !capabilities.supports_epochs;
    if (learningRate) learningRate.disabled = disabled || !capabilities.supports_learning_rate;
    for (const { key, input } of importFields) {
      if (input) input.disabled = disabled || !capabilities[`supports_${key}`];
    }
    if (offline) offline.disabled = disabled;
    external.disabled = disabled || !capabilities.supports_external_embeddings || !!offline?.checked;
  }

  async function check(start = false) {
    if (busy) return;
    const hyperparameters: Record<string, number> = {};
    if (start) {
      if (capabilities.supports_epochs) {
        for (const field of epochs) {
          if (!field.reportValidity()) return;
          if (field.value) hyperparameters[field.dataset.epochs!] = field.valueAsNumber;
        }
      }
      if (learningRate && capabilities.supports_learning_rate) {
        learningRate.setCustomValidity(learningRate.value && learningRate.valueAsNumber <= 0
          ? "Learning rate должен быть больше нуля."
          : "");
        if (!learningRate.reportValidity()) return;
        if (learningRate.value) hyperparameters.learning_rate = learningRate.valueAsNumber;
      }
      for (const { key, input } of importFields) {
        if (!input || !capabilities[`supports_${key}`]) continue;
        if (key === "dropout") {
          const value = input.valueAsNumber;
          input.setCustomValidity(input.value && !(value >= 0 && value < 1)
            ? "Dropout должен быть не меньше нуля и меньше единицы."
            : "");
        }
        if (key === "unplayed_weight") {
          input.setCustomValidity(input.value && input.valueAsNumber <= 0 ? "Вес несыгравших должен быть больше нуля." : "");
        }
        if (!input.reportValidity()) return;
        if (input.value) hyperparameters[key] = input.valueAsNumber;
      }
    }
    clearTimeout(timer);
    hideComparison();
    busy = true;
    disableControls(true);
    try {
      const body = start
        ? {
          ...hyperparameters,
          ...(offline?.checked && { offline: true }),
          ...(capabilities.supports_external_embeddings && external.checked && !offline?.checked && { external_embeddings: true }),
        }
        : undefined;
      const data = await json<TrainingState>(path, body);
      capabilities = data.info ?? {};
      trainedAvailable = capabilities.trained_available === true;
      showInfo(capabilities, data.log_path);
      running = data.status === "running";
      disableControls(running || data.status === "unavailable", running);
      status.dataset.error = String(data.status === "failed");
      status.textContent = data.message || idle[data.status] || "Обучение завершено.";
      if (start && kind === "import") {
        pairwiseRun = { id: data.run_id, enabled: (hyperparameters.pairwise_weight ?? 0.25) > 0 };
      }
      showLoss?.(data, pairwiseRun?.id === data.run_id ? pairwiseRun.enabled : undefined);
      const text = data.log.join("\n");
      if (text !== log.textContent) {
        const atEnd = log.scrollTop + log.clientHeight >= log.scrollHeight - 4;
        log.textContent = text;
        if (atEnd) log.scrollTop = log.scrollHeight;
      }
      details.hidden = !data.log.length;
      if (data.status === "failed" && data.log.length) details.open = true;
    } catch (error) {
      status.dataset.error = "true";
      status.textContent = errorMessage(error);
      disableControls(running);
    } finally {
      busy = false;
      if (start || running) timer = setTimeout(check, pollInterval);
    }
  }

  action.addEventListener("click", () => check(true));
  activate.addEventListener("click", async () => {
    if (busy || running || !trainedAvailable) return;
    hideComparison();
    busy = true;
    disableControls(true);
    status.dataset.error = "false";
    status.textContent = "Активирую обученный чекпойнт…";
    let activated = false;
    try {
      await json("/api/models/activate", { kind });
      trainedAvailable = false;
      activated = true;
      status.textContent = "Обученная модель активирована локально.";
    } catch (error) {
      status.dataset.error = "true";
      status.textContent = errorMessage(error);
    } finally {
      busy = false;
      disableControls(running);
    }
    await Promise.all([checkpointChanged(), activated && onActivate()]);
  });
  learningRate?.addEventListener("input", () => learningRate.setCustomValidity(""));
  for (const { input } of importFields) input?.addEventListener("input", () => input.setCustomValidity(""));
  card.addEventListener("invalid", () => {
    card.querySelector<HTMLDetailsElement>(".training-options")!.open = true;
  }, true);
  offline?.addEventListener("change", () => {
    external.disabled = busy || running || !capabilities.supports_external_embeddings || offline.checked;
  });
  window.addEventListener("pageshow", () => check());
  check();
  return check;
}

const refreshJobs: Array<() => Promise<void>> = [];
const clearTaste = setupTasteVocabulary(document.querySelector<HTMLElement>("[data-taste-vocabulary]")!);
function refreshModels() {
  clearTaste();
  return Promise.all(refreshJobs.map(check => check()));
}
for (const card of document.querySelectorAll<HTMLElement>("[data-training]")) {
  refreshJobs.push(setupJob(card, refreshModels));
}
setupModelReload(refreshModels);
