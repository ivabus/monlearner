import { join } from "node:path";
import { json, readBytes, type Router } from "./http.ts";

const targets = {
  interactive: { target_p95_ms: 150, alert_ms: 500 },
  media: { target_p95_ms: 250, alert_ms: 1000 },
  ml: { target_p95_ms: 1500, alert_ms: 4000 },
  heavy: { target_p95_ms: 5000, alert_ms: 15000 },
};
export type SlaClass = keyof typeof targets;
const classes = Object.keys(targets) as SlaClass[];
const diagnosticRoutes = new Set([
  "/api/health",
  "/api/health/deep",
  "/api/observability/sla",
  "/api/observability/sla/reset",
]);
type Status = "ok" | "warn" | "critical";

function pathname(path: string) {
  const short = path.slice(0, 512);
  const end = short.search(/[?#]/);
  return end < 0 ? short : short.slice(0, end);
}

export function normalizeRoute(path: string): string {
  return pathname(path).split("/").map((part) => {
    if (/^[a-f\d]{32}$/i.test(part)) return ":md5";
    if (/^[a-f\d]{64}$/i.test(part)) return ":sha256";
    if (/^\d+$/.test(part) || /^[a-f\d]{8}-(?:[a-f\d]{4}-){3}[a-f\d]{12}$/i.test(part)) return ":id";
    return part;
  }).join("/");
}

export function classifyRoute(path: string): SlaClass {
  path = pathname(path);
  if (path === "/api/url-feed/scan") return "heavy";
  if (path === "/api/url-feed/import") return "ml";
  if (path === "/api/url-feed/preview") return "media";
  if (
    !path.startsWith("/api/") || /\/(thumbnail|image|original)(\/|$)/.test(path) ||
    /^\/api\/previous\/[^/]+\/[^/]+\/?$/.test(path)
  ) return "media";
  if (
    path.startsWith("/api/train") ||
    /^\/api\/(inference\/heatmap|arena\/recompute|concepts\/(discover|search-axis)|models|runtime|map\/(default|recommender|import\/training))(\/|$)/
      .test(path)
  ) return "heavy";
  if (
    /^\/api\/(inference|explain|predict\/gallery|search\/(semantic|taste-vocabulary)|import-review\/recommendations|map\/import|similar|outliers|import-outliers)(\/|$)/
      .test(path)
  ) return "ml";
  return "interactive";
}

const round = (value: number) => Math.round(value * 10) / 10;

class Samples {
  private readonly durations: Float64Array;
  private count = 0;
  private breaches = 0;
  private errors = 0;
  private lastBreach = 0;
  private lastError = 0;

  constructor(readonly slaClass: SlaClass, size: number) {
    this.durations = new Float64Array(size);
  }

  add(ms: number, breach: boolean, error: boolean) {
    this.durations[this.count++ % this.durations.length] = ms;
    if (breach) {
      this.breaches++;
      this.lastBreach = this.count;
    }
    if (error) {
      this.errors++;
      this.lastError = this.count;
    }
  }

  stats() {
    const sorted = this.durations.slice(0, this.count).sort();
    const percentile = (p: number) => sorted[Math.ceil(sorted.length * p) - 1] ?? 0;
    const p95 = percentile(0.95);
    const metrics = {
      count: this.count,
      p50_ms: round(percentile(0.5)),
      p95_ms: round(p95),
      p99_ms: round(percentile(0.99)),
      breaches: this.breaches,
      errors_5xx: this.errors,
    };
    return { metrics, p95, max_ms: round(percentile(1)) };
  }

  summary() {
    const { metrics, p95 } = this.stats();
    const limits = targets[this.slaClass];
    // Counters survive eviction, but alerts recover when the affected samples leave the window.
    const since = Math.max(0, this.count - this.durations.length);
    const status: Status = p95 > limits.alert_ms || this.lastError > since
      ? "critical"
      : p95 > limits.target_p95_ms || this.lastBreach > since
      ? "warn"
      : "ok";
    return { ...limits, ...metrics, status };
  }
}

interface RequestSample {
  id: string;
  method: string;
  path: string;
  status: number;
  duration_ms: number;
  handler_ms?: number;
  serverTiming?: string | null;
}

export interface SlowRequest
  extends Pick<RequestSample, "id" | "method" | "path" | "status" | "duration_ms"> {
  timestamp: string;
  route: string;
  sla_class: SlaClass;
  alert_ms: number;
  timings: Record<string, number>;
}

function timings(sample: RequestSample) {
  const result: Record<string, number> = { total: round(sample.duration_ms) };
  if (sample.handler_ms !== undefined) result.handler = round(sample.handler_ms);
  for (const phase of sample.serverTiming?.slice(0, 1024).split(",", 8) ?? []) {
    const name = phase.trim().split(";", 1)[0].trim();
    const duration = /;\s*dur\s*=\s*(\d+(?:\.\d+)?)\s*(?:;|$)/i.exec(phase);
    if (/^[a-z][\w.-]{0,31}$/i.test(name) && !(name in result) && duration) {
      const ms = round(Number(duration[1]));
      if (Number.isFinite(ms)) result[name] = ms;
    }
  }
  return result;
}

function classSamples() {
  return {
    interactive: new Samples("interactive", 512),
    media: new Samples("media", 512),
    ml: new Samples("ml", 512),
    heavy: new Samples("heavy", 512),
  };
}

export class SlaTracker {
  private readonly started = performance.now();
  private groups = classSamples();
  private generation = 0;
  private readonly routes = new Map<string, Samples>();
  private readonly slow: SlowRequest[] = [];
  private total = 0;
  private errors = 0;
  private breaches = 0;
  private logSince = 0;
  private logged = 0;

  get uptimeSeconds() {
    return Math.floor((performance.now() - this.started) / 1000);
  }

  reset() {
    this.generation++;
    this.groups = classSamples();
    this.routes.clear();
    this.slow.length = 0;
    this.total = this.errors = this.breaches = 0;
  }

  start(method: string, path: string) {
    const started = performance.now();
    const generation = this.generation;
    return (status: number, handlerStarted?: number, serverTiming?: string | null) => {
      const end = performance.now();
      const duration_ms = end - started;
      const id = crypto.randomUUID().replaceAll("-", "").slice(0, 16);
      // A reset starts a new window. Older requests (including the reset itself) still get headers.
      const group = generation === this.generation
        ? this.record({
          id,
          method,
          path,
          status,
          duration_ms,
          serverTiming,
          handler_ms: handlerStarted === undefined ? undefined : end - handlerStarted,
        })
        : classifyRoute(path);
      return { id, timing: `total;dur=${duration_ms.toFixed(1)}, sla;desc="${group}"` };
    };
  }

  record(sample: RequestSample): SlaClass {
    const { id, status, duration_ms } = sample;
    const method = sample.method.slice(0, 16);
    const path = pathname(sample.path);
    const sla_class = classifyRoute(path);
    // Keep the Server-Timing label without feeding diagnostic requests back into SLA alerts.
    if (diagnosticRoutes.has(path)) return sla_class;
    const { alert_ms } = targets[sla_class];
    const breach = duration_ms > alert_ms;
    const error = status >= 500;
    let route = `${method} ${normalizeRoute(path)}`;
    // Reserve one overflow slot per class so OTHER never mixes different budgets.
    if (!this.routes.has(route) && this.routes.size >= 128 - classes.length) route = "OTHER";
    const key = route === "OTHER" ? `OTHER:${sla_class}` : route;
    let samples = this.routes.get(key);
    if (!samples) this.routes.set(key, samples = new Samples(sla_class, 256));
    samples.add(duration_ms, breach, error);
    this.groups[sla_class].add(duration_ms, breach, error);
    this.total++;
    if (error) this.errors++;
    if (breach) {
      this.slow[this.breaches++ % 100] = {
        id,
        timestamp: new Date().toISOString(),
        method,
        path,
        route,
        sla_class,
        status,
        duration_ms: round(duration_ms),
        alert_ms,
        timings: timings(sample),
      };
    }
    if (breach || error) {
      const now = performance.now();
      if (now - this.logSince >= 1000) {
        this.logSince = now;
        this.logged = 0;
      }
      if (this.logged++ < 10) {
        console.warn(
          JSON.stringify({ request_id: id, route, duration_ms: round(duration_ms), status, sla_class }),
        );
      }
    }
    return sla_class;
  }

  private classStats() {
    return {
      interactive: this.groups.interactive.summary(),
      media: this.groups.media.summary(),
      ml: this.groups.ml.summary(),
      heavy: this.groups.heavy.summary(),
    };
  }

  summary() {
    const stats = this.classStats();
    const priority = { ok: 0, warn: 1, critical: 2 };
    const [worst] = classes.filter((c) => stats[c].count).sort((a, b) =>
      priority[stats[b].status] - priority[stats[a].status] || stats[b].p95_ms - stats[a].p95_ms
    );
    return {
      status: worst ? stats[worst].status : "ok",
      breaches: this.breaches,
      errors_5xx: this.errors,
      worst_class: worst ?? null,
      worst_p95_ms: worst ? stats[worst].p95_ms : 0,
    };
  }

  snapshot() {
    return {
      generated_at: new Date().toISOString(),
      uptime_seconds: this.uptimeSeconds,
      total_requests: this.total,
      error_5xx_count: this.errors,
      breach_count: this.breaches,
      classes: this.classStats(),
      routes: Array.from(this.routes, ([key, samples]) => {
        const { metrics, max_ms } = samples.stats();
        return {
          route: key.startsWith("OTHER:") ? "OTHER" : key,
          sla_class: samples.slaClass,
          ...metrics,
          max_ms,
        };
      }).sort((a, b) => b.p95_ms - a.p95_ms),
      slow_requests: this.slow.map((_, i) => this.slow[(this.breaches - 1 - i) % 100]),
    };
  }
}

interface WorkerInfo {
  xy: object | null;
  import: { has_xy?: boolean; has_rank?: boolean } | null;
}

export interface HealthOptions {
  worker: {
    hasExited?(): boolean;
    cachedInfo(): WorkerInfo | undefined;
    info(): Promise<WorkerInfo>;
  };
  arenaDir: string;
  defaultStateDir?: string;
  monbooruBase?: string;
  monbooruToken?: string;
  scorerUrl?: string;
  scorerTokenFile?: string;
  monembeddb?: { url?: string; ssh?: string };
  timeoutMs?: number;
}

interface Probe {
  ok: boolean;
  latency_ms: number;
  detail: string;
  xy?: boolean;
  has_xy?: boolean;
  import?: boolean;
  has_rank?: boolean;
  architecture?: string | null;
  device?: string | null;
}

const skipped: Probe = { ok: true, latency_ms: 0, detail: "not configured" };

// A worker.info() call cannot be aborted. Race the deadline as well as cancelling HTTP and file I/O.
async function deadline<T>(ms: number, run: (signal: AbortSignal) => Promise<T>): Promise<T> {
  const controller = new AbortController();
  let timer: ReturnType<typeof setTimeout> | undefined;
  const timeout = new Promise<never>((_, reject) => {
    timer = setTimeout(() => {
      controller.abort(new DOMException("Превышено время ожидания.", "TimeoutError"));
      reject(controller.signal.reason);
    }, ms);
  });
  try {
    return await Promise.race([run(controller.signal), timeout]);
  } finally {
    clearTimeout(timer);
  }
}

async function probe(
  ms: number,
  run: (signal: AbortSignal) => Promise<Omit<Probe, "latency_ms">>,
): Promise<Probe> {
  const start = performance.now();
  try {
    const result = await deadline(ms, run);
    return { ...result, latency_ms: round(performance.now() - start) };
  } catch (error) {
    return {
      ok: false,
      latency_ms: round(performance.now() - start),
      detail: error instanceof DOMException && error.name === "TimeoutError"
        ? "Превышено время ожидания."
        : "Не удалось проверить сервис.",
    };
  }
}

async function httpProbe(
  service: "monbooru" | "scorer" | "monembeddb",
  base: string,
  signal: AbortSignal,
  token?: string,
): Promise<Omit<Probe, "latency_ms">> {
  const request = (path: string) =>
    fetch(base.replace(/\/+$/, "") + path, {
      signal,
      redirect: "error",
      headers: token ? { Authorization: `Bearer ${token}` } : {},
    });
  const monbooru = service === "monbooru";
  let response = await request(monbooru ? "/api/v1/health" : "/health");
  // The bundled Monbooru also ships versions with only the unversioned liveness endpoint.
  if (monbooru && response.status === 404) {
    await response.body?.cancel();
    response = await request("/health");
  }
  if (monbooru || !response.ok) {
    await response.body?.cancel();
    const ok = response.status === 200;
    return { ok, detail: ok ? "ok" : `HTTP ${response.status}` };
  }
  const health = JSON.parse(new TextDecoder().decode(await readBytes(response, 64 * 1024)));
  if (health?.status !== "ok") return { ok: false, detail: "Сервис не подтвердил готовность." };
  if (service === "monembeddb") return { ok: true, detail: "ok" };
  return {
    ok: true,
    detail: "ok",
    architecture: typeof health.architecture === "string" ? health.architecture : null,
    device: typeof health.device === "string" ? health.device : null,
    has_xy: typeof health.has_xy === "boolean" ? health.has_xy : Boolean(health.rating_revision),
    has_rank: health.has_rank === true,
  };
}

const mb = (bytes: number) => bytes / (1024 * 1024);

export function memoryStatus(system: () => Deno.SystemMemoryInfo | null = () => Deno.systemMemoryInfo()) {
  const { rss, heapUsed } = Deno.memoryUsage();
  let free = null, total = null;
  try {
    const info = system();
    if (info && Number.isFinite(info.free) && Number.isFinite(info.total) && info.total > 0) {
      free = mb(info.free);
      total = mb(info.total);
    }
  } catch { /* --allow-sys may be unavailable. */ }
  const pressure = free === null ? "unknown" : free < 400 ? "critical" : free < 900 ? "warn" : "normal";
  return {
    rss_mb: round(mb(rss)),
    heap_used_mb: round(mb(heapUsed)),
    system_free_mb: free === null ? null : round(free),
    system_total_mb: total === null ? null : round(total),
    pressure,
  } as const;
}

async function readSmallFile(path: string, signal: AbortSignal) {
  const stat = await Deno.stat(path);
  if (!stat.isFile || stat.size > 64 * 1024) throw new Error("Некорректный файл состояния.");
  return await Deno.readTextFile(path, { signal });
}

async function backupStatus(dir: string, ms: number, defaultStateDir?: string) {
  try {
    const raw = await deadline(ms, async (signal) => {
      try {
        return await readSmallFile(join(dir, "backup-status.json"), signal);
      } catch (error) {
        if (!(error instanceof Deno.errors.NotFound) || !defaultStateDir || defaultStateDir === dir) {
          throw error;
        }
        return await readSmallFile(join(defaultStateDir, "backup-status.json"), signal);
      }
    });
    const data = JSON.parse(raw);
    const timestamp = typeof data.last_backup_at === "string" ? data.last_backup_at : "";
    const time = Date.parse(timestamp);
    const age = Number.isFinite(time) ? Math.max(0, Date.now() - time) / 3600000 : null;
    const ok = data.ok === true && age !== null;
    return {
      ok,
      last_backup_at: age === null ? null : timestamp,
      age_hours: age === null ? null : round(age),
      stale: age === null || age > 36 || !ok,
      verify_ok: typeof data.verify_ok === "boolean" ? data.verify_ok : null,
      error: typeof data.error === "string" ? data.error.slice(0, 256) : null,
    };
  } catch (error) {
    const missing = error instanceof Deno.errors.NotFound;
    return {
      ok: false,
      last_backup_at: null,
      age_hours: null,
      stale: !missing,
      verify_ok: null,
      error: missing ? "not configured" : "Не удалось прочитать статус резервной копии.",
    };
  }
}

interface Alert {
  key: string;
  severity: "warn" | "critical";
  title: string;
  detail: string;
}

export async function deepHealth(tracker: SlaTracker, options: HealthOptions) {
  const { worker, monbooruBase, monbooruToken, scorerUrl, scorerTokenFile } = options;
  const { url, ssh } = options.monembeddb ?? {};
  const ms = Math.min(2000, options.timeoutMs ?? 1800);
  const exited: Probe = { ok: false, latency_ms: 0, detail: "worker exited" };
  const [python, monbooru, scorer, monembeddb, backup] = await Promise.all([
    probe(ms, async () => {
      if (worker.hasExited?.()) return exited;
      const info = worker.cachedInfo() ?? await worker.info();
      return {
        ok: true,
        detail: "ok",
        xy: Boolean(info.xy) && info.import?.has_xy !== false,
        import: Boolean(info.import),
        has_rank: info.import?.has_rank === true,
      };
    }),
    !monbooruBase
      ? skipped
      : !monbooruToken?.trim()
      ? { ok: false, latency_ms: 0, detail: "missing token" }
      : probe(ms, (signal) => httpProbe("monbooru", monbooruBase, signal, monbooruToken)),
    scorerUrl
      ? probe(ms, async (signal) => {
        const token = scorerTokenFile ? (await readSmallFile(scorerTokenFile, signal)).trim() : undefined;
        return httpProbe("scorer", scorerUrl, signal, token);
      })
      : skipped,
    url
      ? probe(ms, (signal) => httpProbe("monembeddb", url, signal))
      : ssh
      ? { ok: true, latency_ms: 0, detail: "ssh (not probed)" }
      : skipped,
    backupStatus(options.arenaDir, ms, options.defaultStateDir),
  ]);
  const services = {
    monlearner: { ok: true, latency_ms: 0, detail: "ok" },
    // The worker can exit while the network probes are still running.
    python_worker: worker.hasExited?.() ? exited : python,
    monbooru,
    scorer,
    monembeddb,
  };
  const names = { python_worker: "Python", monbooru: "Monbooru", scorer: "Скорер", monembeddb: "MonEmbedDB" };
  const alerts: Alert[] = [];
  for (const key of Object.keys(names) as (keyof typeof names)[]) {
    const service = services[key];
    if (!service.ok) {
      alerts.push({
        key,
        severity: key === "python_worker" || key === "monbooru" ? "critical" : "warn",
        title: `${names[key]} недоступен`,
        detail: service.detail,
      });
    }
  }
  const memory = memoryStatus();
  if (memory.pressure === "warn" || memory.pressure === "critical") {
    alerts.push({
      key: "memory",
      severity: memory.pressure,
      title: "Мало свободной памяти",
      detail: `Свободно ${memory.system_free_mb} МБ из ${memory.system_total_mb} МБ.`,
    });
  }
  const sla = tracker.summary();
  if (sla.status !== "ok") {
    alerts.push({
      key: "sla",
      severity: sla.status,
      title: "Нарушение SLA",
      detail:
        `${sla.worst_class} · p95 ${sla.worst_p95_ms} мс · превышений ${sla.breaches} · ошибок 5xx ${sla.errors_5xx}`,
    });
  }
  if (backup.stale || backup.verify_ok === false) {
    alerts.push({
      key: "backup",
      severity: "warn",
      title: "Проверьте резервную копию",
      detail: backup.error ||
        (backup.verify_ok === false
          ? "Проверка резервной копии завершилась ошибкой."
          : backup.ok
          ? `Последняя копия создана ${backup.age_hours} ч назад.`
          : "Не удалось создать копию."),
    });
  }
  const status = alerts.some((a) => a.severity === "critical")
    ? "critical"
    : alerts.length
    ? "degraded"
    : "ok";
  return {
    generated_at: new Date().toISOString(),
    uptime_seconds: tracker.uptimeSeconds,
    status,
    services,
    memory,
    backup,
    sla,
    alerts,
  };
}

export function registerObservability(router: Router, tracker: SlaTracker, options: () => HealthOptions) {
  router.get("/api/health", () => json({ status: "ok", uptime_seconds: tracker.uptimeSeconds }));
  router.get("/api/health/deep", async () => json(await deepHealth(tracker, options())));
  router.get("/api/observability/sla", () => json(tracker.snapshot()));
  router.post("/api/observability/sla/reset", () => {
    tracker.reset();
    return json({ status: "ok" });
  });
}
