import { createHash, timingSafeEqual } from "node:crypto";
import { statSync } from "node:fs";
import { isIPv4 } from "node:net";
import { extname, join } from "node:path";
import { Annotation } from "./annotation.ts";
import { ArenaStore } from "./arena-storage.ts";
import { type ChallengerScores, registerArena } from "./arena.ts";
import { registerDashboard } from "./dashboard.ts";
import { HttpError, json, readJson, Router } from "./http.ts";
import { base64, hasPrediction, Inference } from "./inference.ts";
import { registerMaps } from "./maps.ts";
import { registerModels } from "./model-routes.ts";
import { Monbooru, monbooruEndpoint } from "./monbooru.ts";
import { registerObservability, SlaTracker } from "./observability.ts";
import { env, type Options, options, ROOT, STATIC } from "./options.ts";
import { Predictions } from "./predict.ts";
import { Recommendations } from "./recommendations.ts";
import { registerRuntime, RUNTIME_HOST, trainingOutput } from "./runtime.ts";
import { SfwState } from "./sfw.ts";
import { registerSimilar } from "./similar.ts";
import { DEFAULT_SOURCE, exists, ImportReviews, Ratings, readConfig } from "./storage.ts";
import { registerUrlFeed } from "./url-feed.ts";
import { registerViewer } from "./viewer.ts";

const PAGES = [
  "index",
  "dashboard",
  "similar",
  "outliers",
  "import-outliers",
  "import-review",
  "url-feed",
  "arena",
  "training",
  "inference",
];
const MIME: Record<string, string> = {
  ".html": "text/html; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".woff": "font/woff",
  ".woff2": "font/woff2",
};

async function staticFile(path: string) {
  try {
    const filename = join(STATIC, path);
    const stat = await Deno.stat(filename);
    const file = await Deno.open(filename, { read: true });
    return new Response(file.readable, {
      headers: {
        "Content-Type": MIME[extname(path)] ?? "application/octet-stream",
        "Content-Length": String(stat.size),
        "Cache-Control": "no-cache",
      },
    });
  } catch (error) {
    if (error instanceof Deno.errors.NotFound) {
      throw new HttpError(
        404,
        "Файл не найден. Соберите интерфейс командами npm --prefix web ci и deno task --config web/deno.json build.",
      );
    }
    throw error;
  }
}

export function resolveMonEmbedDB(
  settings: Pick<Options, "monembeddbUrl" | "monembeddbSsh" | "noMonembeddb">,
  sourceUrl: string,
  envUrl?: string,
): { url?: string; ssh?: string } {
  if (settings.noMonembeddb) return {};
  if (settings.monembeddbUrl) return { url: settings.monembeddbUrl };
  if (settings.monembeddbSsh) return { ssh: settings.monembeddbSsh };
  if (envUrl) return { url: envUrl };
  try {
    const parsed = new URL(sourceUrl);
    if (parsed.hostname === RUNTIME_HOST) return { ssh: RUNTIME_HOST };
    if (
      (parsed.hostname === "127.0.0.1" || parsed.hostname === "localhost") &&
      parsed.port === "8455"
    ) {
      return { url: "http://127.0.0.1:18458" };
    }
  } catch { /* Ignore an unparseable URL and leave MonEmbedDB disabled. */ }
  return {};
}

export function registerSfw(router: Router, sfw: SfwState) {
  const state = () => json({ sfw: sfw.enabled(), version: sfw.version(), epoch: sfw.epoch() });
  router.get("/api/sfw", state);
  router.post("/api/sfw", async ({ request }) => {
    const body = await readJson(request);
    if (typeof body.sfw !== "boolean") {
      throw new HttpError(400, "Поле sfw должно быть логическим значением.");
    }
    sfw.set(body.sfw);
    return state();
  });
}

export function challengerScorer(worker: Inference, path: string) {
  let cached: { key: string; scores: ChallengerScores } | undefined;
  return async (signal?: AbortSignal): Promise<ChallengerScores> => {
    const unavailable = (problem: string): ChallengerScores => ({
      available: false, problem, active_revision: worker.cachedInfo()?.import?.revision ?? null,
      candidate_revision: null, active: {}, candidate: {},
    });
    const file = statSync(path, { bigint: true, throwIfNoEntry: false });
    if (!file?.isFile()) return unavailable("Нет обученного чекпойнта для сравнения.");
    const model = (await worker.info()).import;
    if (model?.import_mode !== "regression") return unavailable("Нужна активная регрессионная модель импорта.");
    const key = `${model.revision}:${file.dev}:${file.ino}:${file.mtimeNs}:${file.ctimeNs}:${file.size}`;
    if (cached?.key === key) return cached.scores;
    // The usual top 20 movers can omit either side of the strongest reversal.
    const result = await worker.compareModels("import", path, Number.MAX_SAFE_INTEGER, { signal });
    const { available, problem, active_revision, candidate_revision } = result;
    const scores: ChallengerScores = {
      available, problem, active_revision, candidate_revision, active: {}, candidate: {},
    };
    if (available) {
      for (const { md5, active_score, candidate_score } of result.top_movers) {
        scores.active[md5] = active_score;
        scores.candidate[md5] = candidate_score;
      }
      if (active_revision === model.revision) cached = { key, scores };
    }
    return scores;
  };
}

export function isAllowedHost(
  host: string,
  lan: boolean,
  publicHosts: readonly string[] = [],
): boolean {
  const hostname = host.replace(/:\d+$/, "").toLowerCase();
  if (/^(?:127\.0\.0\.1|localhost|\[::1\])$/i.test(hostname)) return true;
  if (publicHosts.includes(hostname)) return true;
  if (!lan) return false;
  if (/^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.local$/i.test(hostname)) return true;
  if (!isIPv4(hostname)) return false;
  const [first, second] = hostname.split(".").map(Number);
  return first === 10 ||
    (first === 172 && second >= 16 && second <= 31) ||
    (first === 192 && second === 168) ||
    (first === 100 && second >= 64 && second <= 127);
}

// Compare fixed-size byte arrays even when the supplied token has a different length.
function authorizationDigest(value: string) {
  return createHash("sha256").update(value).digest();
}

function readCookie(header: string | null, name: string): string | undefined {
  if (!header) return undefined;
  for (const part of header.split(";")) {
    const eq = part.indexOf("=");
    if (eq < 0) continue;
    if (part.slice(0, eq).trim() === name) {
      try {
        return decodeURIComponent(part.slice(eq + 1).trim());
      } catch {
        return part.slice(eq + 1).trim();
      }
    }
  }
  return undefined;
}

function safeNextPath(raw: string | null | undefined): string {
  if (!raw || !raw.startsWith("/") || raw.startsWith("//")) return "/dashboard";
  return raw;
}

function loginPageHtml(nextPath: string, error?: string): string {
  const esc = (s: string) =>
    s.replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;").replaceAll('"', "&quot;");
  return `<!doctype html>
<html lang="ru">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Вход · MonLearner</title>
<style>
  body { margin: 0; min-height: 100vh; display: grid; place-items: center; background: #16141a; color: #eceaf2; font: 15px/1.45 -apple-system, BlinkMacSystemFont, system-ui, sans-serif; }
  form { width: min(360px, calc(100vw - 32px)); padding: 24px; border-radius: 14px; background: #211e27; border: 1px solid #353040; display: flex; flex-direction: column; gap: 12px; }
  h1 { margin: 0; font-size: 1.25rem; }
  p { margin: 0; color: #a7a1b5; font-size: .875rem; }
  input { padding: 10px 12px; border-radius: 8px; border: 1px solid #403a4d; background: #15131a; color: inherit; font: 14px ui-monospace, monospace; }
  button { padding: 10px 14px; border-radius: 8px; border: 0; background: #f9b38c; color: #19151c; font-weight: 600; cursor: pointer; }
  .err { color: #ff6b73; font-size: .85rem; }
</style>
</head>
<body>
  <form method="post" action="/auth/login">
    <h1>MonLearner</h1>
    <p>Введите API-токен для доступа к веб-интерфейсу.</p>
    <input type="hidden" name="next" value="${esc(nextPath)}">
    <input type="password" name="token" placeholder="API-токен" autocomplete="current-password" required autofocus>
    ${error ? `<div class="err">${esc(error)}</div>` : ""}
    <button type="submit">Войти</button>
  </form>
</body>
</html>`;
}

export function createApp(settings: Options) {
  const publicHosts = settings.publicHosts ?? [];
  const authorization = settings.apiToken ? authorizationDigest("Bearer " + settings.apiToken) : undefined;
  const isAuthorized = (request: Request): boolean => {
    if (!authorization) return true;
    const supplied = request.headers.get("authorization") ?? "";
    if (supplied && timingSafeEqual(authorization, authorizationDigest(supplied))) return true;
    const cookie = readCookie(request.headers.get("cookie"), "monlearner_token");
    if (cookie && timingSafeEqual(authorization, authorizationDigest("Bearer " + cookie))) return true;
    return false;
  };
  const store = new Ratings(settings.store);
  store.recoverLegacyEdit();
  const reviews = new ImportReviews(settings.reviews);
  const config = readConfig(settings.config);
  const monbooruToken = env("MONBOORU_TOKEN");
  const envMonEmbedDB = env("MONEMBEDDB_URL");
  const explicit = settings.config || settings.url || monbooruToken
    ? {
      ...DEFAULT_SOURCE,
      ...config,
      url: settings.url ?? config.url ?? DEFAULT_SOURCE.url,
      token: monbooruToken || config.token || "",
    }
    : undefined;
  const source = () =>
    (settings.url || settings.forward) && explicit?.token
      ? explicit
      : store.config.token
      ? store.config
      : explicit?.token
      ? explicit
      : store.config;
  const sfw = new SfwState(settings.arenaDir);
  const isSfw = () => sfw.enabled();
  const getMonbooru = () => new Monbooru(source(), settings.galleries, settings.forward, isSfw);
  const initialMonEmbedDB = resolveMonEmbedDB(settings, source().url, envMonEmbedDB);
  const worker = new Inference(ROOT, [
    ...(settings.checkpoint ? ["--checkpoint", settings.checkpoint] : []),
    "--import-checkpoint",
    settings.importCheckpoint,
    "--arena-bootstrap",
    settings.arenaBootstrap,
    "--cache",
    settings.cache,
    "--device",
    settings.device,
    ...(settings.weights ? ["--weights", settings.weights] : []),
    ...(settings.disableTextSearch ? ["--disable-text-search"] : []),
    ...(settings.disableSimilarity ? ["--disable-similarity"] : []),
    ...(initialMonEmbedDB.url ? ["--monembeddb-url", initialMonEmbedDB.url] : []),
    ...(initialMonEmbedDB.ssh ? ["--monembeddb-ssh", initialMonEmbedDB.ssh] : []),
  ], settings);
  const annotation = new Annotation(
    store,
    settings.galleries,
    async (md5, sha256, bytes) => {
      const { xy, import: recommender } = await worker.info();
      const model = xy ?? recommender;
      if (!model) return;
      const predict = xy ? worker.predictXY.bind(worker) : worker.predictImport.bind(worker);
      const cached = await predict([{ md5, sha256 }], model.revision, { background: true });
      if (!hasPrediction(cached, md5)) {
        await predict([{ md5, sha256, data: base64(bytes) }], model.revision, { background: true });
      }
    },
    reviews,
    source,
    settings.forward,
    (url) => {
      void worker.configureMonEmbedDB(resolveMonEmbedDB(settings, url, envMonEmbedDB));
    },
    isSfw,
  );
  const predictions = new Predictions(
    worker,
    getMonbooru,
    () => annotation.source(),
  );
  const arenaStore = new ArenaStore(settings.arenaDir);
  const recommendations = new Recommendations(
    getMonbooru,
    predictions,
    reviews,
    settings.report,
    settings.importCheckpoint,
    settings.importReportOverride,
    isSfw,
    store,
    arenaStore,
    { disableSimilarity: settings.disableSimilarity },
  );
  recommendations.startOperations();
  const tracker = new SlaTracker();
  const router = new Router(tracker);
  registerObservability(router, tracker, () => {
    const current = source();
    const base = current.token || current.url !== DEFAULT_SOURCE.url ? current.url : settings.url ?? config.url;
    return {
      worker,
      arenaDir: settings.arenaDir,
      defaultStateDir: join(ROOT, ".monlearner"),
      monbooruBase: base && monbooruEndpoint(base, settings.forward),
      monbooruToken: current.token,
      scorerUrl: settings.scorerUrl,
      scorerTokenFile: settings.scorerTokenFile,
      monembeddb: resolveMonEmbedDB(settings, current.url, envMonEmbedDB),
    };
  });
  registerSfw(router, sfw);
  annotation.register(router);
  recommendations.register(router);
  const importCandidate = trainingOutput(settings.importCheckpoint);
  const heavyJob = { busy: false };
  let xyRevision: string | undefined;
  const xyRatings = new Map<string, { x: number; y: number }>();
  const stopArena = registerArena(router, {
    heavyJob,
    store: arenaStore,
    arenaDir: settings.arenaDir,
    getMonbooru,
    getChallengerScores: challengerScorer(worker, importCandidate),
    getThresholdElo: () => recommendations.getThresholdElo(),
    getArenaSignals: () => recommendations.getArenaSignals(),
    getModelScores: () => recommendations.getRankScoreMap(),
    getXyRatings: () => {
      // Refresh the cached snapshot before comparing its revision.
      if (store.size === 0 || xyRevision !== store.snapshotRevision) {
        xyRatings.clear();
        for (const { md5, x, y } of store.read().values()) xyRatings.set(md5.toLowerCase(), { x, y });
        xyRevision = store.snapshotRevision;
      }
      return xyRatings;
    },
    bootstrapCheckpointPath: settings.arenaBootstrap,
    checkpointPath: settings.checkpoint,
    cacheDir: settings.cache,
    device: settings.device,
    weights: settings.weights,
    monembeddb: () => resolveMonEmbedDB(settings, source().url, envMonEmbedDB),
    monbooruForward: settings.forward,
    reportPath: settings.report,
    importDataset: settings.importDataset,
    isSfw,
  });
  registerMaps(router, annotation, recommendations, predictions, isSfw, undefined, {
    disableTextSearch: settings.disableTextSearch,
    disableSimilarity: settings.disableSimilarity,
  });
  registerSimilar(router, annotation, recommendations, worker, isSfw, undefined, {
    disableSimilarity: settings.disableSimilarity,
  });
  registerUrlFeed(router, {
    getMonbooru, sfw, worker, scorerUrl: settings.scorerUrl, scorerTokenFile: settings.scorerTokenFile,
  });
  registerViewer(router, getMonbooru, isSfw);
  registerDashboard(router, {
    arenaStore,
    ratings: store,
    reviews,
    worker,
    getMonbooru,
    getSource: () => annotation.source().config,
    galleries: settings.galleries,
    device: settings.device,
    scorerConfigured: Boolean(settings.scorerUrl && settings.scorerTokenFile),
    monembeddb: () => resolveMonEmbedDB(settings, source().url, envMonEmbedDB),
    candidates: { xy: trainingOutput(settings.checkpoint), import: importCandidate },
    isSfw,
  });
  registerModels(router, worker, getMonbooru, () => annotation.source(), sfw, {
    xy: trainingOutput(settings.checkpoint),
    import: importCandidate,
  }, {
    disableTextSearch: settings.disableTextSearch,
    disableSimilarity: settings.disableSimilarity,
  });
  const stopRuntime = registerRuntime(router, settings, store, worker, source, envMonEmbedDB, heavyJob);
  for (const page of PAGES) {
    router.get(
      page === "index" ? "/" : `/${page}`,
      ({ request, url }) => {
        if (authorization && !isAuthorized(request)) {
          return new Response(loginPageHtml(safeNextPath(url.pathname + url.search)), {
            status: 401,
            headers: { "Content-Type": "text/html; charset=utf-8", "Cache-Control": "no-store" },
          });
        }
        return staticFile(`${page}.html`);
      },
    );
  }
  if (authorization) {
    router.post("/auth/login", async ({ request, url }) => {
      let token = "";
      let nextPath = "/dashboard";
      const ct = request.headers.get("content-type") ?? "";
      if (ct.includes("application/json")) {
        const body = await readJson(request);
        token = typeof body.token === "string" ? body.token.trim() : "";
        nextPath = safeNextPath(typeof body.next === "string" ? body.next : "/dashboard");
      } else {
        const form = new URLSearchParams(await request.text());
        token = (form.get("token") ?? "").trim();
        nextPath = safeNextPath(form.get("next"));
      }
      if (!token || !timingSafeEqual(authorization, authorizationDigest("Bearer " + token))) {
        return new Response(loginPageHtml(nextPath, "Неверный токен."), {
          status: 401,
          headers: { "Content-Type": "text/html; charset=utf-8", "Cache-Control": "no-store" },
        });
      }
      const secure = url.protocol === "https:" || request.headers.get("x-forwarded-proto") === "https";
      const cookie = `monlearner_token=${encodeURIComponent(token)}; HttpOnly; SameSite=Lax; Path=/; Max-Age=2592000${secure ? "; Secure" : ""}`;
      return new Response(null, {
        status: 303,
        headers: { Location: nextPath, "Set-Cookie": cookie, "Cache-Control": "no-store" },
      });
    });
    router.post("/auth/logout", () =>
      new Response(null, {
        status: 303,
        headers: {
          Location: "/",
          "Set-Cookie": "monlearner_token=; HttpOnly; SameSite=Lax; Path=/; Max-Age=0",
          "Cache-Control": "no-store",
        },
      }));
  }
  router.get("/static/:file+", ({ params }) => {
    if (
      !/^(?:gravity\/(?:fonts\/)?)?[a-z0-9._-]+\.(?:css|js|woff2?)$/.test(
        params.file,
      )
    ) throw new HttpError(404, "Файл не найден.");
    return staticFile(params.file);
  });
  return {
    async fetch(request: Request) {
      const url = new URL(request.url);
      const protectedPath = url.pathname.startsWith("/api/") || url.pathname === "/ratings.csv";
      const before = () => {
        const host = request.headers.get("host") ?? url.host;
        if (!isAllowedHost(host, Boolean(settings.lan), publicHosts)) {
          throw new HttpError(400, "Недопустимый адрес сервера.");
        }
        if (authorization && protectedPath && !isAuthorized(request)) {
          throw new HttpError(401, "Требуется действительный токен API.");
        }
        const fetchSite = request.headers.get("sec-fetch-site");
        if (
          fetchSite && fetchSite !== "same-origin" && fetchSite !== "none" &&
          (protectedPath || (request.method !== "GET" && request.method !== "HEAD"))
        ) {
          throw new HttpError(403, "Запрос с другого сайта отклонён.");
        }
        const origin = request.headers.get("origin");
        const isPublic = publicHosts.includes(host.replace(/:\d+$/, "").toLowerCase());
        const httpsOrigin = (isPublic || request.headers.get("x-forwarded-proto") === "https")
          ? `https://${host}`
          : null;
        if (
          origin && request.method !== "GET" && request.method !== "HEAD" &&
          origin !== `http://${host}` && origin !== httpsOrigin
        ) {
          throw new HttpError(403, "Запрос с другого сайта отклонён.");
        }
      };
      const response = await router.respond(request, {
        before,
        onError(error) {
          if (request.signal.aborted) return new Response(null, { status: 499 });
          if (error instanceof HttpError) {
            return json({ error: error.message, code: error.code }, error.status);
          }
          console.error(error);
          return json({ error: "Не удалось выполнить запрос." }, 500);
        },
      });
      const headers = response.headers;
      headers.set("X-Content-Type-Options", "nosniff");
      headers.set("X-Frame-Options", "DENY");
      headers.set("Cross-Origin-Resource-Policy", "same-origin");
      if (protectedPath && !headers.has("Cache-Control")) {
        headers.set("Cache-Control", "no-store");
      }
      return response;
    },
    async close() {
      await stopArena();
      await stopRuntime();
      await recommendations.close();
      worker.close();
      reviews.close();
    },
  };
}

if (import.meta.main) {
  if (Deno.args.includes("--help")) {
    console.log(
      "deno task serve [--lan] [--host HOST] [--port 8766] [--api-token TOKEN] [--checkpoint PATH] [--device auto|cpu|mps|cuda] [--monbooru-config PATH] [--monbooru-url URL --monbooru-forward-port PORT] [--import-dataset PATH] [--arena-dir PATH] [--scorer-url URL] [--scorer-token-file PATH] [--disable-text-search] [--disable-similarity]",
    );
  } else {
    const settings = options(Deno.args);
    if (!exists(join(STATIC, "index.html"))) {
      console.error(
        "Соберите интерфейс из web/ командами npm --prefix web ci и deno task --config web/deno.json build.",
      );
      Deno.exit(1);
    }
    const app = createApp(settings);
    const server = Deno.serve(
      { hostname: settings.host ?? "127.0.0.1", port: settings.port },
      app.fetch,
    );
    if (settings.lan) {
      console.log(
        `LAN: ${settings.host}:${settings.port}. На устройстве откройте http://<имя-Mac>.local:${settings.port} ` +
          "или укажите IP-адрес Mac в Wi-Fi или Tailscale.",
      );
    }
    for (const signal of ["SIGINT", "SIGTERM"] as const) {
      Deno.addSignalListener(signal, () => {
        void server.shutdown();
      });
    }
    try {
      await server.finished;
    } finally {
      await app.close();
    }
  }
}
