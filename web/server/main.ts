import { createHash, timingSafeEqual } from "node:crypto";
import { statSync } from "node:fs";
import { isIPv4 } from "node:net";
import { extname, join } from "node:path";
import { Annotation } from "./annotation.ts";
import { ArenaStore } from "./arena-storage.ts";
import { type ChallengerScores, registerArena } from "./arena.ts";
import { registerDashboard } from "./dashboard.ts";
import { HttpError, json, readJson, Router } from "./http.ts";
import { base64, Inference } from "./inference.ts";
import { registerMaps } from "./maps.ts";
import { registerModels } from "./model-routes.ts";
import { Monbooru } from "./monbooru.ts";
import { env, type Options, options, ROOT, STATIC } from "./options.ts";
import { Predictions } from "./predict.ts";
import { Recommendations } from "./recommendations.ts";
import { registerRuntime, RUNTIME_HOST, trainingOutput } from "./runtime.ts";
import { SfwState } from "./sfw.ts";
import { registerSimilar } from "./similar.ts";
import { DEFAULT_SOURCE, exists, ImportReviews, Ratings, readConfig } from "./storage.ts";
import { registerViewer } from "./viewer.ts";

const PAGES = [
  "index",
  "dashboard",
  "similar",
  "outliers",
  "import-outliers",
  "import-review",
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

export function isAllowedHost(host: string, lan: boolean): boolean {
  const hostname = host.replace(/:\d+$/, "");
  if (/^(?:127\.0\.0\.1|localhost|\[::1\])$/i.test(hostname)) return true;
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

export function createApp(settings: Options) {
  const authorization = settings.apiToken ? authorizationDigest("Bearer " + settings.apiToken) : undefined;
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
    "--checkpoint",
    settings.checkpoint,
    "--import-checkpoint",
    settings.importCheckpoint,
    "--arena-bootstrap",
    settings.arenaBootstrap,
    "--cache",
    settings.cache,
    "--device",
    settings.device,
    ...(settings.weights ? ["--weights", settings.weights] : []),
    ...(initialMonEmbedDB.url ? ["--monembeddb-url", initialMonEmbedDB.url] : []),
    ...(initialMonEmbedDB.ssh ? ["--monembeddb-ssh", initialMonEmbedDB.ssh] : []),
  ], settings);
  const annotation = new Annotation(
    store,
    settings.galleries,
    async (md5, sha256, bytes) => {
      const { xy } = await worker.info();
      if (xy) {
        const cached = await worker.predictXY([{ md5, sha256 }], xy.revision, { background: true });
        if (!cached.values[md5]) {
          await worker.predictXY(
            [{ md5, sha256, data: base64(bytes) }],
            xy.revision,
            { background: true },
          );
        }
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
  );
  recommendations.startOperations();
  const router = new Router();
  registerSfw(router, sfw);
  annotation.register(router);
  recommendations.register(router);
  const importCandidate = trainingOutput(settings.importCheckpoint);
  const stopArena = registerArena(router, {
    store: arenaStore,
    arenaDir: settings.arenaDir,
    getMonbooru,
    getChallengerScores: challengerScorer(worker, importCandidate),
    get thresholdElo() {
      return recommendations.getThresholdElo();
    },
    getArenaSignals: () => recommendations.getArenaSignals(),
    getModelScores: () => recommendations.getModelScoreMap(),
    scoreBootstrap: async (items, signal) =>
      (await worker.predictArenaInit(items, settings.arenaBootstrap, { signal })).values,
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
  registerMaps(router, annotation, recommendations, predictions, isSfw);
  registerSimilar(router, annotation, recommendations, worker, isSfw);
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
  });
  const stopRuntime = registerRuntime(router, settings, store, worker, source, envMonEmbedDB);
  for (const page of PAGES) {
    router.get(
      page === "index" ? "/" : `/${page}`,
      () => staticFile(`${page}.html`),
    );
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
      let response: Response;
      const url = new URL(request.url);
      try {
        const host = request.headers.get("host") ?? url.host;
        if (!isAllowedHost(host, Boolean(settings.lan))) {
          throw new HttpError(400, "Недопустимый адрес сервера.");
        }
        if (authorization && url.pathname.startsWith("/api/")) {
          const supplied = request.headers.get("authorization") ?? "";
          if (!timingSafeEqual(authorization, authorizationDigest(supplied))) {
            throw new HttpError(401, "Требуется действительный токен API.");
          }
        }
        const fetchSite = request.headers.get("sec-fetch-site");
        if (
          fetchSite && fetchSite !== "same-origin" && fetchSite !== "none" &&
          (url.pathname.startsWith("/api/") ||
            (request.method !== "GET" && request.method !== "HEAD"))
        ) {
          throw new HttpError(403, "Запрос с другого сайта отклонён.");
        }
        const origin = request.headers.get("origin");
        if (
          origin && request.method !== "GET" && request.method !== "HEAD" &&
          origin !== `http://${host}`
        ) {
          throw new HttpError(403, "Запрос с другого сайта отклонён.");
        }
        response = await router.respond(request);
      } catch (error) {
        if (request.signal.aborted) {
          response = new Response(null, { status: 499 });
        } else if (error instanceof HttpError) {
          response = json(
            { error: error.message, code: error.code },
            error.status,
          );
        } else {
          console.error(error);
          response = json({ error: "Не удалось выполнить запрос." }, 500);
        }
      }
      const headers = response.headers;
      headers.set("X-Content-Type-Options", "nosniff");
      headers.set("X-Frame-Options", "DENY");
      headers.set("Cross-Origin-Resource-Policy", "same-origin");
      if (url.pathname.startsWith("/api/") && !headers.has("Cache-Control")) {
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
      "deno task serve [--lan] [--host HOST] [--port 8766] [--api-token TOKEN] [--checkpoint PATH] [--device auto|cpu|mps|cuda] [--monbooru-config PATH] [--monbooru-url URL --monbooru-forward-port PORT] [--import-dataset PATH] [--arena-dir PATH] [--scorer-url URL] [--scorer-token-file PATH]",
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
