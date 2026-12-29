type AlertSeverity = "warn" | "critical";

interface HealthAlert {
  key: string;
  severity: AlertSeverity;
  title: string;
  detail: string;
}

export interface DeepHealth {
  status: "ok" | "degraded" | "critical";
  generated_at: string;
  uptime_seconds: number;
  services: Record<string, { ok: boolean; latency_ms: number; detail: string }>;
  memory: {
    rss_mb: number;
    heap_used_mb: number;
    system_free_mb: number | null;
    system_total_mb: number | null;
    pressure: "normal" | "unknown" | AlertSeverity;
  };
  sla: {
    status: "ok" | AlertSeverity;
    breaches: number;
    errors_5xx: number;
    worst_class: string | null;
    worst_p95_ms: number | null;
  };
  backup: {
    ok: boolean;
    last_backup_at: string | null;
    age_hours: number | null;
    stale: boolean;
    verify_ok: boolean | null;
    error: string | null;
  };
  alerts: HealthAlert[];
}

interface SlaClass {
  target_p95_ms: number;
  alert_ms: number;
  count: number;
  p50_ms: number | null;
  p95_ms: number | null;
  p99_ms: number | null;
  breaches: number;
  errors_5xx: number;
  status: "ok" | AlertSeverity;
}

interface RouteName {
  method?: string;
  route?: string;
  path?: string;
}

interface SlaRoute extends RouteName {
  p95_ms: number | null;
  count?: number;
  breaches?: number;
  errors_5xx?: number;
}

interface SlowRequest extends RouteName {
  duration_ms: number;
  status?: number;
}

export interface SlaStatus {
  generated_at: string;
  uptime_seconds: number;
  total_requests: number;
  error_5xx_count: number;
  breach_count: number;
  classes: Record<string, SlaClass>;
  routes: SlaRoute[];
  slow_requests: SlowRequest[];
}

const statusLabels = {
  ok: "В норме",
  normal: "В норме",
  degraded: "Есть проблемы",
  warn: "Внимание",
  critical: "Критично",
  unknown: "Нет данных",
};

function statusLabel(value: keyof typeof statusLabels) {
  return Object.hasOwn(statusLabels, value)
    ? statusLabels[value]
    : String(value ?? "неизвестно");
}

const severityIcons = { warn: "⚠️", critical: "🚨" };
const quantityFormat = new Intl.NumberFormat("ru-RU", {
  maximumFractionDigits: 1,
});

function measured(value: number | null | undefined, unit: string): string {
  return value == null || !Number.isFinite(value)
    ? "—"
    : `${quantityFormat.format(value)} ${unit}`;
}

export function formatHealth(
  health: DeepHealth,
  sla?: SlaStatus | null,
): string {
  const { memory, backup } = health;
  const services = Object.entries(health.services).map((
    [name, service],
  ) => {
    if (service.detail === "not configured") return `⚪ ${name} · не настроен`;
    if (service.ok && /not probed/i.test(service.detail)) {
      return `⚪ ${name} · Не проверен`;
    }
    const detail = !service.ok && service.detail ? ` · ${service.detail}` : "";
    return `${service.ok ? "✅" : "❌"} ${name} · ${
      measured(service.latency_ms, "мс")
    }${detail}`;
  });
  const classes = sla
    ? Object.entries(sla.classes).map(([name, row]) =>
      `${name} · p95 ${measured(row.p95_ms, "мс")}`
    )
    : health.sla.worst_class
    ? [
      `${health.sla.worst_class} · p95 ${
        measured(health.sla.worst_p95_ms, "мс")
      }`,
    ]
    : [];
  const backupStatus = !backup.ok || backup.verify_ok === false
    ? "ошибка"
    : backup.stale
    ? "устарела"
    : "в норме";
  const verification = backup.verify_ok === null
    ? "без проверки"
    : backup.verify_ok
    ? "проверена"
    : "проверка не пройдена";
  const backupLine = backup.error === "not configured" ? "не настроена" : [
    backupStatus,
    verification,
    `возраст ${measured(backup.age_hours, "ч")}`,
    backup.error,
  ].filter(Boolean).join(" · ");
  return [
    `MonLearner · ${statusLabel(health.status)}`,
    "",
    ...services,
    "",
    `Память · RSS ${measured(memory.rss_mb, "МБ")} · куча ${
      measured(memory.heap_used_mb, "МБ")
    }`,
    `Свободно ${measured(memory.system_free_mb, "МБ")} из ${
      measured(memory.system_total_mb, "МБ")
    } · нагрузка на память — ${statusLabel(memory.pressure).toLowerCase()}`,
    "",
    `SLA · ${
      statusLabel(health.sla.status)
    } · нарушений ${health.sla.breaches} · ошибок 5xx ${health.sla.errors_5xx}`,
    ...classes,
    "",
    `Резервная копия · ${backupLine}`,
  ].join("\n");
}

function routeName(entry: RouteName): string {
  return entry.route ??
    [entry.method, entry.path ?? "—"].filter(Boolean).join(" ");
}

export function formatSla(sla: SlaStatus): string {
  const classes = Object.entries(sla.classes).map(([name, row]) =>
    `${name} · ${statusLabel(row.status)}\n` +
    `p50 ${measured(row.p50_ms, "мс")} · p95 ${
      measured(row.p95_ms, "мс")
    } · p99 ${measured(row.p99_ms, "мс")}\n` +
    `Цель p95 ${measured(row.target_p95_ms, "мс")} · порог алерта ${
      measured(row.alert_ms, "мс")
    } · нарушений ${row.breaches}`
  );
  const routes = [...sla.routes].sort((a, b) =>
    (b.p95_ms ?? 0) - (a.p95_ms ?? 0)
  ).slice(0, 5).map((route) =>
    `${routeName(route)} · p95 ${measured(route.p95_ms, "мс")}` +
    (route.breaches == null ? "" : ` · нарушений ${route.breaches}`)
  );
  const requests = [...sla.slow_requests].sort((a, b) =>
    b.duration_ms - a.duration_ms
  ).slice(0, 3).map((request) =>
    `${routeName(request)} · ${measured(request.duration_ms, "мс")}`
  );
  return [
    `SLA MonLearner · запросов ${sla.total_requests} · нарушений ${sla.breach_count} · ошибок 5xx ${sla.error_5xx_count}`,
    ...classes,
    routes.length > 0
      ? ["Самые медленные маршруты по p95", ...routes].join("\n")
      : "Нет данных по задержкам маршрутов.",
    ...(requests.length > 0
      ? [["Самые медленные запросы", ...requests].join("\n")]
      : []),
  ].join("\n\n");
}

const defaultIntervalSeconds = 120;
const defaultCooldownSeconds = 30 * 60;
const unreachableKey = Symbol("unreachable");
const unreachableAlert: HealthAlert = {
  key: "monlearner_unreachable",
  severity: "critical",
  title: "MonLearner недоступен",
  detail: "Две проверки подряд завершились ошибкой.",
};

interface AlertDelivery {
  message: string;
  delivered: (sentAt?: number) => void;
}

export class AlertTracker {
  #active = new Map<string | symbol, { alert: HealthAlert; sentAt: number }>();
  #failedPolls = 0;

  constructor(private readonly cooldownMs = defaultCooldownSeconds * 1000) {}

  update(
    health: Pick<DeepHealth, "alerts"> | null,
    nowMs = Date.now(),
  ): AlertDelivery[] {
    const messages: AlertDelivery[] = [];
    if (!health) {
      this.#failedPolls++;
      if (this.#failedPolls >= 2) {
        this.#appendAlert(unreachableKey, unreachableAlert, nowMs, messages);
      }
      return messages;
    }

    this.#failedPolls = 0;
    const currentAlerts = new Map(
      health.alerts.map((alert) => [alert.key, alert]),
    );
    for (const [key, { alert }] of this.#active) {
      if (typeof key === "string" && currentAlerts.has(key)) continue;
      const recovered = key === unreachableKey
        ? "Доступ к MonLearner"
        : alert.title;
      messages.push({
        message: `✅ Восстановлено: ${recovered}`,
        delivered: () => this.#active.delete(key),
      });
    }
    for (const [key, alert] of currentAlerts) {
      this.#appendAlert(key, alert, nowMs, messages);
    }
    return messages;
  }

  #appendAlert(
    key: string | symbol,
    alert: HealthAlert,
    nowMs: number,
    messages: AlertDelivery[],
  ): void {
    const active = this.#active.get(key);
    if (active && nowMs - active.sentAt < this.cooldownMs) {
      const escalated = active.alert.severity === "warn" &&
        alert.severity === "critical";
      if (!escalated) {
        active.alert = alert;
        return;
      }
    }
    const detail = alert.detail ? `\n${alert.detail}` : "";
    messages.push({
      message: `${
        severityIcons[alert.severity] ?? "⚪"
      } ${alert.title}${detail}`,
      delivered: (sentAt = Date.now()) =>
        this.#active.set(key, { alert, sentAt }),
    });
  }
}

function isHealthAlert(value: unknown): value is HealthAlert {
  return typeof value === "object" && value !== null &&
    "key" in value && typeof value.key === "string" && value.key.length > 0 &&
    "severity" in value &&
    (value.severity === "warn" || value.severity === "critical") &&
    "title" in value && typeof value.title === "string" &&
    "detail" in value && typeof value.detail === "string";
}

interface AlertPollerOptions {
  client: { deepHealth(signal?: AbortSignal): Promise<DeepHealth> };
  userIds: number[];
  send: (
    userId: number,
    message: string,
    signal: AbortSignal,
  ) => Promise<unknown>;
  intervalSeconds?: number;
  cooldownSeconds?: number;
}

export function startAlertPoller({
  client,
  userIds,
  send,
  intervalSeconds = defaultIntervalSeconds,
  cooldownSeconds = defaultCooldownSeconds,
}: AlertPollerOptions): () => void {
  if (intervalSeconds === 0) return () => {};
  const recipients = [...new Set(userIds)].map((userId) => ({
    userId,
    tracker: new AlertTracker(cooldownSeconds * 1000),
  }));
  const controller = new AbortController();
  const { signal } = controller;
  let timer: ReturnType<typeof setTimeout> | undefined;

  async function poll() {
    let health: DeepHealth | null = null;
    try {
      const response = await client.deepHealth(signal);
      if (
        Array.isArray(response?.alerts) && response.alerts.every(isHealthAlert)
      ) {
        health = response;
      }
    } catch {
      // Неудачный опрос учитывается в AlertTracker.
    }
    if (signal.aborted) return;
    await Promise.all(recipients.map(async ({ userId, tracker }) => {
      for (const delivery of tracker.update(health)) {
        if (signal.aborted) return;
        try {
          await send(userId, delivery.message, signal);
          delivery.delivered();
        } catch {
          if (!signal.aborted) {
            console.warn("Не удалось отправить алерт MonLearner в Telegram");
          }
        }
      }
    }));
    if (!signal.aborted) {
      timer = setTimeout(poll, intervalSeconds * 1000);
    }
  }

  void poll();
  return () => {
    controller.abort();
    if (timer !== undefined) clearTimeout(timer);
  };
}
