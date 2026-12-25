import type { TrainingInfo, TrainingState } from "./contracts.js";
import { errorMessage } from "./dom.js";
import { json } from "./api.js";
import { setupLossChart } from "./training-loss.js";
import { checkpointChanged, checkpointDate, setupModelReload } from "./ui.js";

const paths = { xy: "/api/training", import: "/api/map/import/training" };
const pollInterval = 1000;
const idle: Partial<Record<TrainingState["status"], string>> = { idle: "Можно запустить обучение.", unavailable: "Обучение недоступно для текущего запуска сервера." };

function setupJob(card: HTMLElement, onActivate: () => Promise<unknown>) {
  const action = card.querySelector<HTMLButtonElement>("button[data-start]")!;
  const activate = card.querySelector<HTMLButtonElement>("button[data-activate]")!;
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

  function disableControls(disabled: boolean) {
    action.disabled = disabled;
    activate.hidden = !trainedAvailable;
    activate.disabled = disabled || !trainedAvailable;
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
        if (!input.reportValidity()) return;
        if (input.value) hyperparameters[key] = input.valueAsNumber;
      }
    }
    clearTimeout(timer);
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
      disableControls(running || data.status === "unavailable");
      status.dataset.error = String(data.status === "failed");
      status.textContent = data.message || idle[data.status] || "Обучение завершено.";
      showLoss?.(data);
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
  const dropout = importFields.find(field => field.key === "dropout")?.input;
  dropout?.addEventListener("input", () => dropout.setCustomValidity(""));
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
for (const card of document.querySelectorAll<HTMLElement>("[data-training]")) {
  refreshJobs.push(setupJob(card, () => Promise.all(refreshJobs.map(check => check()))));
}
setupModelReload(() => Promise.all(refreshJobs.map(check => check())));
