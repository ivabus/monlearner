import assert from "node:assert/strict";
import { join } from "node:path";
import { HttpError, ndjson, Router } from "./http.ts";
import { Inference } from "./inference.ts";
import { createApp } from "./main.ts";
import {
  classifyRoute,
  deepHealth,
  memoryStatus,
  normalizeRoute,
  registerObservability,
  SlaTracker,
} from "./observability.ts";
import { options } from "./options.ts";

const sample = { method: "GET", id: "request", path: "/api/arena/pair", status: 200, duration_ms: 10 };
const request = (path: string, init?: RequestInit) => new Request("http://localhost" + path, init);
const worker = {
  cachedInfo: () => ({ xy: {}, import: { has_rank: true } }),
  info: () => Promise.reject(new Error("Кеш должен иметь приоритет")),
};

Deno.test("SLA normalizes identifiers, drops query strings and classifies overlapping routes", () => {
  const uuid = "e278f6ae-9075-4a98-a150-57723479ce62";
  assert.equal(
    normalizeRoute(`/api/image/42/${"A".repeat(32)}/${"1".repeat(64)}/${uuid}?token=private`),
    "/api/image/:id/:md5/:sha256/:id",
  );
  for (
    const [group, paths] of Object.entries({
      interactive: [
        "arena/pair",
        "arena/vote",
        "arena/status",
        "arena/leaderboard",
        "arena/chains",
        "arena/variants",
        "import-review",
        "viewer/search",
        "dashboard",
        "config",
        "sfw",
        "observability/sla",
        "health/deep",
        "ratings/2",
        "queue",
        "previous",
        "other?type=/image",
      ],
      media: [
        `image/42/${"a".repeat(32)}`,
        `previous/42/${"a".repeat(32)}?gallery=default`,
        "thumbnail/1",
        "arena/image",
        "viewer/thumbnail/1",
        "import-outliers/image/2",
        "similar/original/3",
      ],
      ml: [
        "inference",
        "inference/predict",
        "explain/1",
        "search/semantic",
        "search/taste-vocabulary",
        "import-review/recommendations",
        "map/import",
        "similar",
        "outliers",
        "import-outliers",
      ],
      heavy: [
        "inference/heatmap",
        "arena/recompute",
        "concepts/discover",
        "concepts/search-axis",
        "train",
        "train-import",
        "training/activate",
        "training/import",
        "map/import/training",
        "models/reload",
        "runtime/restart",
        "map/default",
        "map/recommender",
      ],
    })
  ) {
    for (const path of paths) assert.equal(classifyRoute("/api/" + path), group, path);
  }
  for (const path of ["/", "/dashboard", "/static/app.js"]) assert.equal(classifyRoute(path), "media");
});

Deno.test("SLA reports nearest-rank percentiles, cumulative counts and recent class and route windows", () => {
  const tracker = new SlaTracker();
  assert.deepEqual(tracker.snapshot().classes.interactive, {
    target_p95_ms: 150,
    alert_ms: 500,
    count: 0,
    p50_ms: 0,
    p95_ms: 0,
    p99_ms: 0,
    breaches: 0,
    errors_5xx: 0,
    status: "ok",
  });
  for (let i = 1; i <= 100; i++) tracker.record({ ...sample, duration_ms: i });
  assert.deepEqual(tracker.snapshot().routes, [{
    route: "GET /api/arena/pair",
    sla_class: "interactive",
    count: 100,
    p50_ms: 50,
    p95_ms: 95,
    p99_ms: 99,
    max_ms: 100,
    breaches: 0,
    errors_5xx: 0,
  }]);
  for (let i = 0; i < 256; i++) tracker.record({ ...sample, duration_ms: 500 });
  assert.equal(tracker.snapshot().classes.interactive.status, "warn");
  assert.equal(tracker.snapshot().breach_count, 0);
  for (let i = 0; i < 256; i++) tracker.record(sample);
  const snapshot = tracker.snapshot();
  assert.equal(snapshot.total_requests, 612);
  assert.equal(snapshot.routes[0].count, 612);
  assert.equal(snapshot.routes[0].max_ms, 10);
  assert.equal(snapshot.classes.interactive.p95_ms, 500);
  assert.equal(snapshot.classes.interactive.p50_ms, 10);
  for (let i = 0; i < 256; i++) tracker.record(sample);
  assert.equal(tracker.snapshot().classes.interactive.p95_ms, 10);
  assert.equal(tracker.summary().status, "ok");
});

Deno.test("SLA bounds route cardinality, including overflow across classes", () => {
  const tracker = new SlaTracker();
  for (let i = 0; i < 500; i++) {
    for (const base of ["/api", "/static", "/api/inference", "/api/train"]) {
      tracker.record({ ...sample, path: `${base}/custom-${i}` });
    }
  }
  const { routes } = tracker.snapshot();
  assert.equal(routes.length, 128);
  assert.equal(routes.filter((route) => route.route === "OTHER").length, 4);
  assert.equal(routes.reduce((n, r) => n + r.count, 0), 2000);
});

Deno.test("SLA logs once per breach or 5xx, caps warnings and slow history, recovers and resets", () => {
  const tracker = new SlaTracker();
  const warnings: string[] = [];
  const original = console.warn;
  console.warn = (line: string) => warnings.push(line);
  try {
    for (let i = 0; i < 100; i++) tracker.record(sample);
    tracker.record({ ...sample, duration_ms: 501 });
    assert.equal(tracker.summary().status, "warn");
    tracker.record({ ...sample, status: 503 });
    assert.equal(tracker.summary().status, "critical");
    assert.equal(tracker.snapshot().slow_requests.length, 1);
    for (let i = 0; i < 110; i++) {
      tracker.record({
        ...sample,
        id: String(i),
        path: "/api/arena/chain/42?token=private",
        duration_ms: 610,
        status: 500,
        handler_ms: 600,
        serverTiming: 'db;dur=55.2, total;dur=1, cache;desc="hit"',
      });
    }
    assert.equal(warnings.length, 10);
    assert.deepEqual(JSON.parse(warnings[2]), {
      request_id: "0",
      route: "GET /api/arena/chain/:id",
      duration_ms: 610,
      status: 500,
      sla_class: "interactive",
    });
    const data = tracker.snapshot();
    assert.equal(data.slow_requests.length, 100);
    assert.equal(data.slow_requests[0].id, "109");
    assert.equal(data.slow_requests.at(-1)?.id, "10");
    assert.equal(data.slow_requests[0].path, "/api/arena/chain/42");
    assert.deepEqual(data.slow_requests[0].timings, { total: 610, handler: 600, db: 55.2 });
    assert.equal(data.breach_count, 111);
    assert.equal(data.error_5xx_count, 111);
    assert.equal(data.classes.interactive.errors_5xx, 111);
    assert.equal(data.classes.interactive.breaches, 111);
    for (let i = 0; i < 512; i++) tracker.record(sample);
    assert.equal(tracker.summary().status, "ok");
    assert.equal(tracker.summary().errors_5xx, 111);
    const finish = tracker.start("GET", "/api/arena/status");
    tracker.reset();
    assert.match(finish(500).timing, /sla;desc="interactive"/);
    const reset = tracker.snapshot();
    assert.equal(reset.total_requests + reset.error_5xx_count + reset.breach_count, 0);
    assert.deepEqual(reset.routes, []);
    assert.deepEqual(reset.slow_requests, []);
    assert.equal(reset.classes.interactive.count, 0);
  } finally {
    console.warn = original;
  }
});

Deno.test("Router preserves streaming bodies, timings, redirects, HEAD and thrown errors", async () => {
  const tracker = new SlaTracker();
  const router = new Router(tracker);
  const stream = ndjson((async function* () {
    yield { ok: true };
  })());
  stream.headers.set("Server-Timing", "db;dur=4.2");
  router.get("/api/inference/heatmap", () => stream);
  router.get("/redirect", () => Response.redirect("https://example.test/next", 303));
  router.get("/api/data", () => new Response("abc", { headers: { "Content-Length": "3" } }));
  const result = await router.respond(request("/api/inference/heatmap"));
  assert.equal(result.body, stream.body);
  assert.equal(result.bodyUsed, false);
  assert.match(result.headers.get("server-timing")!, /^db;dur=4\.2, total;dur=\d+\.\d, sla;desc="heavy"$/);
  assert.match(result.headers.get("x-request-id")!, /^[a-f\d]{16}$/);
  assert.equal(await result.text(), '{"ok":true}\n');
  const redirect = await router.respond(request("/redirect"));
  assert.equal(redirect.status, 303);
  assert.equal(redirect.headers.get("location"), "https://example.test/next");
  assert.notEqual(redirect.headers.get("x-request-id"), result.headers.get("x-request-id"));
  assert.match(redirect.headers.get("server-timing")!, /sla;desc="media"/);
  const head = await router.respond(request("/api/data", { method: "HEAD" }));
  assert.equal(head.body, null);
  assert.equal(head.headers.get("content-length"), "3");
  assert(head.headers.has("x-request-id"));
  await assert.rejects(router.respond(request("/api/missing")), HttpError);
  assert.equal(tracker.snapshot().total_requests, 4);
  const plain = new Router();
  plain.get("/", () => redirect);
  assert.equal(await plain.respond(request("/")), redirect);
});

Deno.test("Slow diagnostics keep request headers without affecting SLA latency, breaches or 5xx", async () => {
  const tracker = new SlaTracker();
  const router = new Router(tracker);
  let now = 0;
  performance.now = () => now;
  try {
    for (const [method, path, status] of [
      ["GET", "/api/health/deep", 200],
      ["GET", "/api/health", 503],
      ["GET", "/api/observability/sla", 503],
      ["POST", "/api/observability/sla/reset", 503],
    ] as const) {
      router.add(method, path, () => {
        now += 900;
        return new Response(null, { status });
      });
      const response = await router.respond(request(path, { method }));
      assert.equal(response.status, status);
      assert.match(response.headers.get("x-request-id")!, /^[a-f\d]{16}$/);
      assert.match(response.headers.get("server-timing")!, /^total;dur=900\.0\b/);
    }
    const snapshot = tracker.snapshot();
    assert.equal(snapshot.total_requests, 0);
    assert.equal(snapshot.breach_count, 0);
    assert.equal(snapshot.error_5xx_count, 0);
    assert.equal(snapshot.classes.interactive.count, 0);
    assert.equal(snapshot.classes.interactive.breaches, 0);
    assert.equal(tracker.summary().status, "ok");
    assert.deepEqual(snapshot.routes, []);
    assert.deepEqual(snapshot.slow_requests, []);
  } finally {
    Reflect.deleteProperty(performance, "now");
  }
});

Deno.test("Router correlates converted server failures with headers and logs exactly once", async () => {
  const tracker = new SlaTracker();
  const router = new Router(tracker);
  const original = console.warn;
  const lines: string[] = [];
  console.warn = (line: string) => lines.push(line);
  try {
    router.get("/api/inference", () => {
      throw new HttpError(503, "Модель недоступна.");
    });
    const result = await router.respond(request("/api/inference?token=private"), {
      before() {},
      onError(error) {
        assert(error instanceof HttpError);
        return new Response(error.message, { status: error.status });
      },
    });
    assert.equal(result.status, 503);
    assert.equal(lines.length, 1);
    assert.equal(JSON.parse(lines[0]).request_id, result.headers.get("x-request-id"));
    assert(!lines[0].includes("private"));
    const data = tracker.snapshot();
    assert.equal(data.total_requests, 1);
    assert.equal(data.error_5xx_count, 1);
    assert.equal(data.classes.ml.status, "critical");
    assert.equal(data.routes[0].errors_5xx, 1);
    tracker.record({ ...sample, duration_ms: 501 });
    assert.equal(tracker.snapshot().classes.interactive.status, "critical");
  } finally {
    console.warn = original;
  }
});

Deno.test(
  "App protects observability, measures auth and routing errors once, and permits authenticated reset",
  {
    permissions: { env: false, read: "inherit", write: "inherit" },
  },
  async () => {
    const dir = await Deno.makeTempDir();
    try {
      const app = createApp(options([
        "--ratings-dir",
        dir,
        "--arena-dir",
        dir,
        "--reviews-db",
        join(dir, "test.sqlite"),
        "--checkpoint",
        join(dir, "head.pt"),
        "--import-checkpoint",
        join(dir, "import.pt"),
        "--no-monembeddb",
        "--api-token",
        "test-token",
      ]));
      try {
        const sla = "/api/observability/sla";
        const headers = { authorization: "Bearer test-token" };
        for (const path of [sla, sla + "/reset", "/api/health", "/api/health/deep"]) {
          const res = await app.fetch(request(path, { method: path.endsWith("reset") ? "POST" : "GET" }));
          assert.equal(res.status, 401);
          assert.equal(res.headers.get("cache-control"), "no-store");
          assert(res.headers.has("x-request-id"));
          assert.match(res.headers.get("server-timing")!, /sla;desc="interactive"/);
        }
        const health = await app.fetch(
          request("/api/health", { headers: { cookie: "monlearner_token=test-token" } }),
        );
        assert.equal((await health.json()).status, "ok");
        assert.equal((await app.fetch(request("/api/dashboard"))).status, 401);
        const missing = await app.fetch(request("/api/missing", { headers }));
        assert.equal(missing.status, 404);
        assert(missing.headers.has("x-request-id"));
        const snapshot = await (await app.fetch(request(sla, { headers }))).json();
        assert.equal(snapshot.total_requests, 2);
        assert.equal(snapshot.error_5xx_count, 0);
        assert.equal((await app.fetch(request(sla + "/reset", { headers, method: "POST" }))).status, 200);
        const reset = await (await app.fetch(request(sla, { headers }))).json();
        assert.equal(reset.total_requests, 0);
        assert.deepEqual(reset.routes, []);
      } finally {
        await app.close();
      }
    } finally {
      await Deno.remove(dir, { recursive: true });
    }
  },
);

// Exercise the real queue and process lifecycle without --allow-run or model files.
function mockPython() {
  const spawn = Deno.Command.prototype.spawn;
  const exits: ReturnType<typeof Promise.withResolvers<Deno.CommandStatus>>[] = [];
  const sizes: number[] = [];
  Deno.Command.prototype.spawn = () => {
    const exit = Promise.withResolvers<Deno.CommandStatus>();
    exits.push(exit);
    const pipe = new TransformStream<Uint8Array, Uint8Array>({
      transform(chunk, controller) {
        const { op, size } = JSON.parse(new TextDecoder().decode(chunk));
        if (op === "preview") sizes.push(size);
        const result = op === "info" ? { xy: { revision: String(exits.length) }, import: null } : "";
        controller.enqueue(new TextEncoder().encode(JSON.stringify({ result }) + "\n"));
      },
    });
    return {
      stdin: pipe.writable,
      stdout: pipe.readable,
      status: exit.promise,
      kill: () => exit.resolve({ success: false, code: 143, signal: "SIGTERM" }),
    } as Deno.ChildProcess;
  };
  return {
    exits,
    sizes,
    [Symbol.dispose]() {
      Deno.Command.prototype.spawn = spawn;
    },
  };
}

Deno.test("Deep health detects idle Python exit, clears metadata and lets the next call restart", async () => {
  using python = mockPython();
  const inference = new Inference(".", []);
  const check = () => deepHealth(new SlaTracker(), { worker: inference, arenaDir: "absent-test-dir" });
  try {
    const cold = await check();
    assert.equal(cold.services.python_worker.ok, true);
    assert.equal(cold.services.monbooru.detail, "not configured");
    assert.equal(inference.cachedInfo()?.xy?.revision, "1");
    const inFlight = check();
    python.exits[0].resolve({ code: 137, signal: "SIGKILL", success: false });
    await python.exits[0].promise;
    assert.equal(inference.cachedInfo(), undefined);
    assert.equal((await inFlight).services.python_worker.detail, "worker exited");
    const down = await check();
    assert.equal(down.services.python_worker.ok, false);
    assert.equal(down.services.python_worker.detail, "worker exited");
    assert(down.alerts.some((alert) => alert.key === "python_worker" && alert.severity === "critical"));
    assert.equal(python.exits.length, 1);
    assert.equal((await inference.info()).xy?.revision, "2");
    assert.equal((await check()).services.python_worker.ok, true);
  } finally {
    inference.close();
  }
});

Deno.test("Python dispatches one background call per eight interactive calls in FIFO order", async () => {
  using python = mockPython();
  const inference = new Inference(".", []);
  const preview = (size: number, background = false) =>
    inference.previewBase64(new Uint8Array(), size, { background });
  try {
    const calls = Array.from({ length: 17 }, (_, i) => preview(i + 1));
    await Promise.all([...calls, preview(101, true), preview(102, true)]);
    assert.deepEqual(python.sizes, [1, 2, 3, 4, 5, 6, 7, 8, 101, 9, 10, 11, 12, 13, 14, 15, 16, 102, 17]);
  } finally {
    inference.close();
  }
});

Deno.test("App deep health reports SSH MonEmbedDB and a configured Monbooru URL without a token", {
  permissions: { env: false, sys: false, read: "inherit", write: "inherit" },
}, async () => {
  using _python = mockPython();
  const dir = await Deno.makeTempDir();
  try {
    const app = createApp(options([
      "--ratings-dir",
      dir,
      "--arena-dir",
      dir,
      "--reviews-db",
      join(dir, "test.sqlite"),
      "--checkpoint",
      join(dir, "head.pt"),
      "--import-checkpoint",
      join(dir, "import.pt"),
      "--monembeddb-ssh",
      "box.local",
      "--monbooru-url",
      "http://booru",
    ]));
    try {
      const data = await (await app.fetch(request("/api/health/deep"))).json();
      assert.equal(data.status, "critical");
      assert.deepEqual(data.services.monbooru, { ok: false, latency_ms: 0, detail: "missing token" });
      assert.deepEqual(data.services.monembeddb, { ok: true, latency_ms: 0, detail: "ssh (not probed)" });
      assert.equal(data.services.python_worker.ok, true);
    } finally {
      await app.close();
    }
  } finally {
    await Deno.remove(dir, { recursive: true });
  }
});

Deno.test("Deep health probes in parallel, sends scoped credentials and reports model readiness", {
  permissions: { sys: false, read: "inherit", write: "inherit" },
}, async () => {
  const arenaDir = await Deno.makeTempDir();
  const original = globalThis.fetch;
  try {
    const scorerTokenFile = join(arenaDir, "scorer.token");
    await Deno.writeTextFile(scorerTokenFile, "test-secret\n");
    const calls: Record<string, string | null> = {};
    const ready = Promise.withResolvers<void>();
    globalThis.fetch = async (input, init) => {
      const url = String(input);
      calls[url] = new Headers(init?.headers).get("authorization");
      if (Object.keys(calls).length === 3) ready.resolve();
      await ready.promise;
      if (url.startsWith("http://booru/")) return new Response(null, { status: 200 });
      return Response.json({ status: "ok", architecture: "v0.6", device: "metal", has_rank: true });
    };
    const tracker = new SlaTracker();
    const router = new Router(tracker);
    registerObservability(router, tracker, () => ({
      worker,
      arenaDir,
      scorerTokenFile,
      scorerUrl: "http://scorer/",
      monbooruBase: "http://booru",
      monbooruToken: "booru-secret",
      monembeddb: { url: "http://db" },
      timeoutMs: 500,
    }));
    const response = await router.respond(request("/api/health/deep"));
    const data = await response.json();
    assert.equal(response.status, 200);
    assert.deepEqual(calls, {
      "http://booru/api/v1/health": "Bearer booru-secret",
      "http://scorer/health": "Bearer test-secret",
      "http://db/health": null,
    });
    assert.equal(data.status, "ok");
    assert.deepEqual(data.alerts, []);
    assert.deepEqual(data.services.monlearner, { ok: true, latency_ms: 0, detail: "ok" });
    assert.equal(data.services.python_worker.xy, true);
    assert.equal(data.services.python_worker.import, true);
    assert.equal(data.services.python_worker.has_rank, true);
    assert.equal(data.services.scorer.device, "metal");
    assert.equal(data.services.scorer.architecture, "v0.6");
    assert.equal(data.services.scorer.has_rank, true);
    assert.equal(data.memory.system_free_mb, null);
    assert.equal(data.memory.system_total_mb, null);
    assert.equal(data.memory.pressure, "unknown");
    assert(data.memory.rss_mb > 0);
    assert.deepEqual(data.backup, {
      ok: false,
      last_backup_at: null,
      age_hours: null,
      stale: false,
      verify_ok: null,
      error: "not configured",
    });
    assert(!JSON.stringify(data).includes("test-secret"));
    assert(!JSON.stringify(data).includes("booru-secret"));
  } finally {
    globalThis.fetch = original;
    await Deno.remove(arenaDir, { recursive: true });
  }
});

Deno.test("Deep health supports Monbooru /health fallback, distinguishes optional and core failures", {
  permissions: { sys: false, read: "inherit" },
}, async () => {
  const original = globalThis.fetch;
  const tracker = new SlaTracker();
  const config = {
    worker,
    arenaDir: "absent-test-dir",
    monbooruBase: "http://booru",
    monbooruToken: "test",
    scorerUrl: "http://scorer",
    monembeddb: { url: "http://db" },
  };
  try {
    globalThis.fetch = (url, init) => {
      if (String(url).startsWith("http://booru/")) {
        assert.equal(new Headers(init?.headers).get("authorization"), "Bearer test");
        return Promise.resolve(new Response(null, { status: String(url).includes("/api/") ? 404 : 200 }));
      }
      if (String(url).includes("scorer")) return Promise.resolve(new Response(null, { status: 503 }));
      return Promise.resolve(Response.json({ status: "unavailable" }));
    };
    const degraded = await deepHealth(tracker, config);
    assert.equal(degraded.status, "degraded");
    assert(degraded.services.monbooru.ok);
    assert.equal(degraded.services.scorer.detail, "HTTP 503");
    assert.deepEqual(degraded.alerts.map((a) => a.key), ["scorer", "monembeddb"]);
    globalThis.fetch = () => Promise.resolve(new Response(null, { status: 401 }));
    const down = await deepHealth(tracker, config);
    assert.equal(down.status, "critical");
    assert.equal(down.services.monbooru.detail, "HTTP 401");
    assert(down.alerts.some((a) => a.key === "monbooru" && a.severity === "critical"));
  } finally {
    globalThis.fetch = original;
  }
});

Deno.test("Deep health bounds pending worker and network probes and cancels outstanding HTTP", async () => {
  const original = globalThis.fetch;
  let signal: AbortSignal | undefined;
  try {
    globalThis.fetch = (_url, init) => {
      signal = init?.signal ?? undefined;
      return new Promise<never>(() => {});
    };
    const start = performance.now();
    const data = await deepHealth(new SlaTracker(), {
      arenaDir: "absent-test-dir",
      monbooruBase: "http://booru",
      monbooruToken: "test",
      timeoutMs: 30,
      worker: { cachedInfo: () => undefined, info: () => new Promise<never>(() => {}) },
    });
    assert(performance.now() - start < 1000);
    assert(signal?.aborted);
    assert.equal(data.status, "critical");
    assert.equal(data.services.python_worker.ok, false);
    assert.equal(data.services.monbooru.ok, false);
    assert.match(data.services.python_worker.detail, /время ожидания/);
    assert.deepEqual(data.services.scorer, { ok: true, latency_ms: 0, detail: "not configured" });
    assert.deepEqual(data.services.monembeddb, data.services.scorer);
  } finally {
    globalThis.fetch = original;
  }
});

Deno.test("Backup status falls back to the default state directory only for a missing arena file", async () => {
  const dir = await Deno.makeTempDir();
  const arenaDir = join(dir, "arena");
  const defaultStateDir = join(dir, ".monlearner");
  const check = () => deepHealth(new SlaTracker(), { worker, arenaDir, defaultStateDir });
  try {
    await Deno.mkdir(arenaDir);
    await Deno.mkdir(defaultStateDir);
    const fresh = { ok: true, last_backup_at: new Date().toISOString() };
    await Deno.writeTextFile(join(defaultStateDir, "backup-status.json"), JSON.stringify(fresh));
    assert.equal((await check()).backup.last_backup_at, fresh.last_backup_at);
    const primary = join(arenaDir, "backup-status.json");
    await Deno.writeTextFile(primary, JSON.stringify({ ...fresh, ok: false, error: "failed" }));
    assert.equal((await check()).backup.error, "failed");
    await Deno.writeTextFile(primary, "{");
    assert.equal((await check()).backup.stale, true);
  } finally {
    await Deno.remove(dir, { recursive: true });
  }
});

Deno.test("Deep health evaluates backup freshness, failure, verification, malformed data and omits SLA alerts", {
  permissions: { sys: false, read: "inherit", write: "inherit" },
}, async () => {
  const arenaDir = await Deno.makeTempDir();
  try {
    const tracker = new SlaTracker();
    const file = join(arenaDir, "backup-status.json");
    const check = async (hours: number, ok = true, verify_ok = true) => {
      const last_backup_at = new Date(Date.now() - hours * 3600000).toISOString();
      await Deno.writeTextFile(file, JSON.stringify({ last_backup_at, ok, verify_ok }));
      return await deepHealth(tracker, { worker, arenaDir });
    };
    const fresh = await check(2);
    assert.equal(fresh.status, "ok");
    assert.equal(fresh.backup.age_hours, 2);
    assert.equal(fresh.backup.stale, false);
    const stale = await check(37);
    assert.equal(stale.status, "degraded");
    assert.equal(stale.backup.stale, true);
    assert.equal(stale.alerts[0].key, "backup");
    assert.equal((await check(1, false)).backup.stale, true);
    assert.equal((await check(1, true, false)).alerts[0].key, "backup");
    await Deno.writeTextFile(file, "{");
    assert.equal((await deepHealth(tracker, { worker, arenaDir })).status, "degraded");
    tracker.record({ ...sample, duration_ms: 151 });
    tracker.record({ ...sample, path: "/api/train", duration_ms: 1000 });
    const slow = await check(1);
    assert.equal(slow.sla.worst_class, "interactive");
    assert.equal(slow.sla.worst_p95_ms, 151);
    assert.equal(slow.alerts.some((a) => a.key === "sla"), false);
    assert.equal(slow.status, "ok");
    tracker.record({ ...sample, status: 500 });
    const critical = await check(1);
    assert.equal(critical.sla.errors_5xx, 1);
    assert.equal(critical.alerts.some((a) => a.key === "sla"), false);
    assert.equal(critical.status, "ok");
  } finally {
    await Deno.remove(arenaDir, { recursive: true });
  }
});

Deno.test("Memory pressure uses free memory and safely handles missing system permissions", async () => {
  const original = Deno.systemMemoryInfo;
  try {
    for (
      const [free, pressure] of [[399, "critical"], [400, "warn"], [899, "warn"], [900, "normal"]] as const
    ) {
      Deno.systemMemoryInfo = () => ({
        free: free * 1024 ** 2,
        total: 8192 * 1024 ** 2,
        available: 0,
        buffers: 0,
        cached: 0,
        swapFree: 0,
        swapTotal: 0,
      });
      const health = await deepHealth(new SlaTracker(), { worker, arenaDir: "absent-test-dir" });
      assert.equal(health.memory.pressure, pressure);
      assert.equal(health.memory.system_free_mb, free);
      assert.equal(
        health.alerts.find((a) => a.key === "memory")?.severity,
        pressure === "normal" ? undefined : pressure,
      );
      assert.equal(
        health.status,
        pressure === "normal" ? "ok" : pressure === "warn" ? "degraded" : "critical",
      );
    }
    const missing = memoryStatus(() => {
      throw new Error("Нет прав");
    });
    assert.equal(missing.system_total_mb, null);
    assert.equal(missing.system_free_mb, null);
    assert.equal(missing.pressure, "unknown");
    const unavailable = memoryStatus(() => null);
    assert.equal(unavailable.system_total_mb, null);
    assert.equal(unavailable.system_free_mb, null);
    assert.equal(unavailable.pressure, "unknown");
  } finally {
    Deno.systemMemoryInfo = original;
  }
});
