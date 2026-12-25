import { errorMessage } from "./dom.js";
import type { ActiveImport, DeployModelsResult, ModelConfig, ReloadResult } from "./contracts.js";
import { json } from "./api.js";

export const annotationQueueSize = 8;

const checkpointTime = new Intl.DateTimeFormat("ru", { dateStyle: "short", timeStyle: "short" });
const compactTime = new Intl.DateTimeFormat("ru", { day: "2-digit", month: "2-digit", hour: "2-digit", minute: "2-digit" });

export function checkpointDate(value?: string | null, compact = false) {
  const time = value ? Date.parse(value) : NaN;
  return Number.isFinite(time) ? (compact ? compactTime : checkpointTime).format(time) : "—";
}

export function renderCheckpoint(badge: HTMLElement, model: ActiveImport | null, detailed = false) {
  badge.dataset.mode = model?.mode ?? "";
  if (!model) {
    badge.textContent = "Модель импорта не загружена";
    badge.title = "";
    return;
  }
  const type = document.createElement("strong");
  type.textContent = model.mode === "regression" ? "Регрессор [−10…+10]" : "Классификатор [0…1]";
  const revision = document.createElement("code");
  revision.textContent = model.revision.slice(0, detailed ? 12 : 8);
  revision.title = model.revision;
  const trained = `Обучен ${checkpointDate(model.trained_at, !detailed)}`;
  const activated = `Активирован ${checkpointDate(model.activated_at)}`;
  badge.title = [model.architecture, model.revision, activated].filter(Boolean).join(" · ");
  badge.replaceChildren("Импорт · ", revision, type, trained);
  if (detailed) badge.append(document.createElement("br"), activated);
}

let configRequest = 0;
async function refreshCheckpoint() {
  const request = ++configRequest;
  const badges = () => document.querySelectorAll<HTMLElement>("[data-active-checkpoint]");
  try {
    const config = await json<ModelConfig>("/api/config");
    if (request !== configRequest) return;
    for (const badge of badges()) renderCheckpoint(badge, config.active_import, badge.dataset.activeCheckpoint === "details");
  } catch (error) {
    if (request !== configRequest) return;
    for (const badge of badges()) {
      badge.dataset.mode = "error";
      badge.textContent = "Не удалось проверить модель импорта";
      badge.title = errorMessage(error);
    }
  }
}

const checkpointChanges = typeof BroadcastChannel === "function" ? new BroadcastChannel("monlearner-checkpoint") : null;
checkpointChanges?.addEventListener("message", refreshCheckpoint);
window.addEventListener("pageshow", event => { if (event.persisted) void refreshCheckpoint(); });
void refreshCheckpoint();

export function checkpointChanged() {
  checkpointChanges?.postMessage("refresh");
  return refreshCheckpoint();
}

export function renderQueueProgress(output: HTMLElement, ready: number, loading: boolean, ended: boolean, error = "") {
  const stateLabel = loading ? " · загружается"
    : error ? " · сбой загрузки"
    : ended && ready < annotationQueueSize ? " · нет следующих" : "";
  const text = `Очередь · готово ${ready} из ${annotationQueueSize}${stateLabel}`;
  if (output.textContent !== text) output.textContent = text;
  output.title = error;
}

const checkpointNames = { xy: "модели X/Y", import: "рекомендателя" };
const reloadMessage = {
  loaded: (name: string) => `Загружен чекпойнт ${name}.`,
  current: (name: string) => `Чекпойнт ${name} уже актуален.`,
  missing: (name: string) => `Чекпойнт ${name} не найден.`,
  failed: (name: string) => `Не удалось загрузить чекпойнт ${name}.`,
  unavailable: (name: string) => `Загрузка ${name} недоступна.`,
};

export function setupModelReload(refresh: (result: ReloadResult) => void | Promise<unknown>) {
  const control = document.querySelector("[data-model-reload]");
  if (!control) return;
  const deploy = control.querySelector<HTMLButtonElement>("[data-runtime-deploy]")!;
  const restart = control.querySelector<HTMLButtonElement>("[data-runtime-restart]")!;
  const status = control.querySelector<HTMLElement>('[role="status"]')!;

  function bind(button: HTMLButtonElement, pending: string, action: () => Promise<void>) {
    button.addEventListener("click", async () => {
      deploy.disabled = restart.disabled = true;
      status.hidden = false;
      status.dataset.error = "false";
      status.textContent = pending;
      try {
        await action();
      } catch (error) {
        status.dataset.error = "true";
        status.textContent = errorMessage(error);
      } finally {
        deploy.disabled = restart.disabled = false;
      }
    });
  }

  bind(deploy, "Активирую и раскатываю модели на рантайм…", async () => {
    let promotedCount = 0;
    let deployFailed = false;
    try {
      const deployed = await json<DeployModelsResult>("/api/runtime/deploy-models", {});
      promotedCount = deployed.promoted?.length ?? 0;
      const parts = [deployed.message || "Модели загружены на рантайм."];
      if (deployed.warning) parts.push(deployed.warning);
      status.textContent = parts.join(" ");
    } catch (error) {
      deployFailed = true;
      status.dataset.error = "true";
      status.textContent = errorMessage(error);
    }
    if (deployFailed) {
      await checkpointChanged();
      return;
    }

    try {
      const data = await json<ReloadResult>("/api/models/reload", {});
      const outcomes = (["xy", "import"] as const).map(kind => [kind, data.models[kind]] as const);
      if (outcomes.some(([, outcome]) => !["loaded", "current"].includes(outcome))) status.dataset.error = "true";
      const allCurrent = outcomes.every(([, outcome]) => outcome === "current");
      if (!(allCurrent && promotedCount > 0)) {
        const details = allCurrent
          ? "Модели MonLearner уже актуальны."
          : outcomes.map(([kind, outcome]) => reloadMessage[outcome](checkpointNames[kind])).join(" ");
        status.textContent += ` ${details}`;
      }
      await refresh(data);
    } catch (error) {
      status.dataset.error = "true";
      status.textContent += ` MonLearner: ${errorMessage(error)}`;
    } finally {
      await checkpointChanged();
    }
  });

  bind(restart, "Перезапускаю сервисы рантайма…", async () => {
    await json("/api/runtime/restart", {});
    status.textContent = "Сервисы рантайма перезапущены.";
  });
}

export function setActionLabel(button: HTMLElement, text: string) {
  const label = button.querySelector('[data-action-label]') ?? button;
  label.textContent = text;
}

export function guardDraft(isDirty: () => boolean) {
  window.addEventListener("beforeunload", event => {
    if (isDirty()) event.preventDefault();
  });
  return () => !isDirty() || window.confirm("Сбросить несохранённые правки?");
}

function syncScoreSteps(input: HTMLInputElement) {
  const field = input.closest(".score-field");
  if (!field) return;
  const disabled = input.matches(":disabled") || input.readOnly;
  for (const button of field.querySelectorAll<HTMLButtonElement>("button[data-score-step]")) {
    if (button.disabled !== disabled) button.disabled = disabled;
  }
}

document.addEventListener("click", event => {
  const button = event.target instanceof Element ? event.target.closest<HTMLButtonElement>("button[data-score-step]") : null;
  if (!button || button.disabled) return;
  const input = button.closest(".score-field")?.querySelector("input");
  if (!input) return;
  if (input.matches(":disabled") || input.readOnly) return;
  const current = Number.isFinite(input.valueAsNumber) ? input.valueAsNumber : 0;
  const value = current + Number(button.dataset.scoreStep);
  input.valueAsNumber = Number(Math.max(Number(input.min), Math.min(Number(input.max), value)).toPrecision(15));
  input.focus({ preventScroll: true });
  input.dispatchEvent(new Event("input", { bubbles: true }));
});

// Gravity renders the initial state. The browser controllers update native properties after load.
function syncButtonDisabled(button: HTMLButtonElement) {
  button.classList.toggle('g-button_disabled', button.matches(':disabled'));
}

function syncInputDisabled(input: HTMLInputElement) {
  input.closest('.g-text-input')?.classList.toggle('g-text-input_disabled', input.matches(':disabled'));
  syncScoreSteps(input);
}

const observer = new MutationObserver(records => {
  for (const {target} of records) {
    if (target instanceof HTMLButtonElement && target.matches('button.g-button')) {
      syncButtonDisabled(target);
    }
    if (target instanceof HTMLInputElement && target.matches('input.g-text-input__control')) {
      syncInputDisabled(target);
    }
    if (target instanceof HTMLFieldSetElement) {
      target.querySelectorAll<HTMLButtonElement>('button.g-button').forEach(syncButtonDisabled);
      target.querySelectorAll<HTMLInputElement>('input.g-text-input__control').forEach(syncInputDisabled);
    }
  }
});
observer.observe(document.body, {subtree: true, attributes: true, attributeFilter: ['disabled']});
