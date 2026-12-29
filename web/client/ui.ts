import { errorMessage } from "./dom.js";
import type { ActiveImport, DeployModelsResult, ModelConfig, ReloadResult, SfwConfig } from "./contracts.js";
import { json, request } from "./api.js";
import { setXYNavigation } from "./map.js";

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

let sfwMode = false;
let sfwVersion = -1;
let sfwEpoch: string | undefined;
const retiredEpochs = new Set<string>();
let enablingSfw = false;
let sfwRevision = 0;
const sfwListeners = new Set<(sfw: boolean) => void>();
const sfwChanges = typeof BroadcastChannel === "function" ? new BroadcastChannel("monlearner-sfw") : null;
const sfwButton = document.querySelector<HTMLButtonElement>("[data-sfw-toggle]");
const sfwState = document.querySelector<HTMLElement>("[data-sfw-state]");
const sidebarCollapseButton = document.querySelector<HTMLButtonElement>("[data-sidebar-collapse-wrap] button");
const SIDEBAR_STORAGE_KEY = "monlearner-sidebar-compact";

function readSidebarCompact(): boolean {
  try {
    return localStorage.getItem(SIDEBAR_STORAGE_KEY) === "1";
  } catch {
    return false;
  }
}

function applySidebarCompact(compact: boolean, persist = false) {
  document.documentElement.dataset.sidebarCompact = compact ? "true" : "false";
  if (sidebarCollapseButton) {
    const label = compact ? "Развернуть меню" : "Свернуть меню";
    sidebarCollapseButton.setAttribute("aria-label", label);
    sidebarCollapseButton.setAttribute("aria-expanded", String(!compact));
    sidebarCollapseButton.title = label;
  }
  if (persist) {
    try {
      localStorage.setItem(SIDEBAR_STORAGE_KEY, compact ? "1" : "0");
    } catch { /* Ignore storage errors in restricted contexts. */ }
  }
}

applySidebarCompact(readSidebarCompact());
sidebarCollapseButton?.addEventListener("click", () => {
  applySidebarCompact(document.documentElement.dataset.sidebarCompact !== "true", true);
});
globalThis.addEventListener("storage", (event) => {
  if (event.key === SIDEBAR_STORAGE_KEY) applySidebarCompact(event.newValue === "1");
});
// Cover existing previews and any that finish loading before the server switches modes.
const sfwCover = document.createElement("style");
sfwCover.textContent = "img, video, canvas { visibility: hidden !important; }";
const visibilityCover = sfwCover.cloneNode(true) as HTMLStyleElement;

export function isSfw(): boolean {
  return sfwMode;
}

export function isEnablingSfw(): boolean {
  return enablingSfw;
}

export function onSfwChange(listener: (sfw: boolean) => void): () => void {
  sfwListeners.add(listener);
  return () => sfwListeners.delete(listener);
}

function applySfw(next: boolean, notify: boolean, version?: number, epoch?: string, broadcast = false) {
  const changed = next !== sfwMode || (sfwRevision > 0 &&
    ((!!epoch && epoch !== sfwEpoch) || (version !== undefined && version !== sfwVersion)));
  if (epoch && epoch !== sfwEpoch) {
    // A delayed response from the previous process must not roll the tab back.
    if (retiredEpochs.has(epoch)) return false;
    if (sfwEpoch) retiredEpochs.add(sfwEpoch);
    sfwEpoch = epoch;
    sfwVersion = -1;
  }
  if (typeof version === "number") {
    if (version < sfwVersion) return false;
    sfwVersion = version;
  }
  if (changed || !sfwRevision) sfwRevision++;
  sfwMode = next;
  document.documentElement.dataset.sfw = String(next);
  if (sfwButton) {
    sfwButton.setAttribute("aria-pressed", String(next));
    sfwButton.dataset.sfw = String(next);
  }
  if (sfwState) sfwState.textContent = next ? "вкл" : "выкл";
  if (broadcast) sfwChanges?.postMessage({ sfw: next, version, epoch });
  if (!enablingSfw && (changed || notify || sfwCover.isConnected)) {
    for (const listener of sfwListeners) {
      try {
        listener(next);
      } catch (error) {
        reportError(error);
      }
    }
    sfwCover.remove();
  }
  return true;
}

sfwChanges?.addEventListener("message", ({ data }) => {
  if (typeof data?.sfw === "boolean") applySfw(data.sfw, false, data.version, data.epoch);
});

let sfwRequest: AbortController | undefined;
async function syncSfw() {
  if (document.hidden) return;
  sfwRequest?.abort();
  const controller = sfwRequest = new AbortController();
  const revision = sfwRevision;
  try {
    const response = await request("/api/sfw", { cache: "no-store", signal: controller.signal });
    const { sfw, version, epoch }: SfwConfig = await response.json();
    if (controller.signal.aborted || typeof sfw !== "boolean") return;
    if (revision === sfwRevision || (epoch === sfwEpoch && typeof version === "number")) {
      applySfw(sfw, false, version, epoch);
    }
    visibilityCover.remove();
  } catch (error) {
    if (!controller.signal.aborted) console.warn("Не удалось проверить режим SFW", error);
  } finally {
    if (sfwRequest === controller) sfwRequest = undefined;
  }
}

document.addEventListener("visibilitychange", () => {
  if (document.hidden) {
    sfwRequest?.abort();
    if (!sfwMode) document.head.append(visibilityCover);
  } else void syncSfw();
});
globalThis.setInterval(syncSfw, 15_000);

sfwButton?.addEventListener("click", async () => {
  const target = !sfwMode;
  sfwButton.disabled = true;
  enablingSfw = target;
  try {
    if (target) document.head.append(sfwCover);
    const config = await json<SfwConfig>("/api/sfw", { sfw: target });
    enablingSfw = false;
    if (!applySfw(config.sfw, false, config.version, config.epoch, true) && target) await refreshCheckpoint(true);
  } catch (error) {
    enablingSfw = false;
    await refreshCheckpoint(true);
    globalThis.alert(`Не удалось сохранить режим SFW: ${errorMessage(error)}`);
  } finally {
    sfwButton.disabled = false;
  }
});

let configRequest = 0;
async function refreshCheckpoint(forceNotify = false) {
  const request = ++configRequest;
  const revision = sfwRevision;
  const badges = () => document.querySelectorAll<HTMLElement>("[data-active-checkpoint]");
  try {
    const config = await json<ModelConfig>("/api/config");
    // Older servers omit versions, so retain the local request ordering for them.
    if (!enablingSfw && typeof config.sfw === "boolean" &&
        ((typeof config.sfw_version === "number" && config.sfw_epoch === sfwEpoch) ||
          (request === configRequest && revision === sfwRevision))) {
      applySfw(config.sfw, forceNotify, config.sfw_version, config.sfw_epoch);
    }
    if (request !== configRequest) return;
    const hasXY = config.has_xy ?? config.active_import?.has_xy;
    setXYNavigation(hasXY !== false);
    for (const badge of badges()) renderCheckpoint(badge, config.active_import, badge.dataset.activeCheckpoint === "details");
    return hasXY;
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
checkpointChanges?.addEventListener("message", ({ data }) => {
  if (typeof data?.has_xy === "boolean") setXYNavigation(data.has_xy);
  void refreshCheckpoint();
});
globalThis.addEventListener("pageshow", event => {
  if (!event.persisted) return;
  document.head.append(sfwCover);
  void refreshCheckpoint(true);
});
void refreshCheckpoint();

export async function checkpointChanged(hasXY?: boolean) {
  if (hasXY !== undefined) setXYNavigation(hasXY);
  const updated = await refreshCheckpoint();
  checkpointChanges?.postMessage({ has_xy: updated ?? hasXY });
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

    let hasXY: boolean | undefined;
    try {
      const data = await json<ReloadResult>("/api/models/reload", {});
      hasXY = data.has_xy;
      const outcomes = (["xy", "import"] as const)
        .map(kind => [kind, data.models[kind]] as const)
        .filter(([kind, outcome]) => !(kind === "xy" && hasXY === false && outcome === "missing"));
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
      await checkpointChanged(hasXY);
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
  globalThis.addEventListener("beforeunload", event => {
    if (isDirty()) event.preventDefault();
  });
  return () => !isDirty() || globalThis.confirm("Сбросить несохранённые правки?");
}

function editingText(event: KeyboardEvent) {
  return event.target instanceof HTMLElement &&
    (event.target.isContentEditable || event.target.matches("input, textarea, select"));
}

export function onHistoryShortcut(view: HTMLElement, apply: (redo: boolean) => boolean) {
  document.addEventListener("keydown", event => {
    if (view.hidden || event.defaultPrevented || event.isComposing || event.altKey || !(event.ctrlKey || event.metaKey) ||
        (event.code !== "KeyZ" && event.key.toLowerCase() !== "z") || editingText(event) ||
        document.querySelector("dialog[open]")) return;
    if (apply(event.shiftKey)) event.preventDefault();
  });
}

function pageShortcuts() {
  const page = document.querySelector(".screen-view:not([hidden])")?.id || location.pathname.slice(1);
  const rows = [["Tab / Shift + Tab", "Перейти между элементами управления"]];
  if (page === "annotation" || page === "outliers") {
    rows.push(["Стрелки", "Сдвинуть точку на 0,1 на графике"], ["Shift + стрелки", "Сдвинуть на 1"],
      ["Enter", "Сохранить оценку на графике"]);
  }
  if (page === "axis-view") {
    rows.push(["← / →", "Выбрать соседнюю точку на оси"], ["Shift + ← / →", "Расширить выделение"],
      ["Ctrl / ⌘ + клик", "Изменить состав выделения"], ["Shift + перетаскивание", "Переместить шкалу"]);
  }
  if (page === "annotation" || page === "axis-view") {
    rows.push(["Ctrl / ⌘ + Z", "Отменить правку"], ["Ctrl / ⌘ + Shift + Z", "Повторить правку"]);
  }
  if (page === "map") rows.push(["Ctrl + колесо", "Изменить масштаб карты"], ["Enter", "Выполнить поиск в поле запроса"]);
  if (page === "inference") {
    rows.push(["Ctrl / ⌘ + V", "Вставить изображение"], ["Стрелки", "Переместить граф или указатель в матрице"],
      ["+ / −", "Изменить масштаб графа"], ["0 / Home", "Показать весь граф"], ["Esc", "Снять выделение или закрыть слой"]);
  }
  if (page === "arena") {
    rows.push(["← / A", "Выбрать слева"], ["→ / D", "Выбрать справа"], ["↓ / S", "Ничья"],
      ["Пробел / N", "Пропустить пару"], ["Z / Backspace", "Отменить голос"], ["L", "Переключить лупу"]);
  }
  if (["import-review", "similar", "import-outliers"].includes(page)) rows.push(["Esc", "Отменить подтверждение"]);
  rows.push(["? / Esc", "Закрыть подсказку"]);
  return rows;
}

const shortcuts = document.createElement("dialog");
shortcuts.setAttribute("aria-label", "Горячие клавиши");
const heading = document.createElement("div");
heading.className = "dialog-heading";
const headingText = document.createElement("h2");
headingText.textContent = "Горячие клавиши";
const close = document.createElement("button");
close.type = "button";
close.textContent = "Закрыть";
close.addEventListener("click", () => shortcuts.close());
heading.append(headingText, close);
const keys = document.createElement("dl");
keys.className = "model-info";
shortcuts.append(heading, keys);
document.body.append(shortcuts);
document.addEventListener("keydown", event => {
  if (event.defaultPrevented || event.isComposing || event.ctrlKey || event.altKey || event.metaKey) return;
  if (shortcuts.open && (event.key === "?" || event.key === "Escape")) {
    event.preventDefault();
    event.stopImmediatePropagation();
    if (!event.repeat) shortcuts.close();
  } else if (event.key === "?" && !event.repeat && !editingText(event) && !document.querySelector("dialog[open]")) {
    event.preventDefault();
    keys.replaceChildren(...pageShortcuts().flatMap(([key, description]) => {
      const term = document.createElement("dt");
      const binding = document.createElement("kbd");
      binding.textContent = key;
      term.append(binding);
      const action = document.createElement("dd");
      action.textContent = description;
      return [term, action];
    }));
    shortcuts.showModal();
  }
}, true);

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
