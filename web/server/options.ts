import { basename, dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { DEFAULT_GALLERIES } from "./http.ts";
import { exists } from "./storage.ts";

export const ROOT = fileURLToPath(new URL("../../", import.meta.url));
export const STATIC = join(ROOT, "web/dist");
const DEFAULT_CHECKPOINT = join(ROOT, "head.pt");
const STATE = join(ROOT, ".monlearner");
const DEFAULT_IMPORT = join(STATE, "import-model.pt");
const DEFAULT_STORE = exists(join(ROOT, "../monscorer")) ? join(ROOT, "../monscorer") : STATE;

export function env(key: string) {
  try {
    return Deno.env.get(key);
  } catch { /* Optional under restricted --allow-env. */ }
}

export function options(args: string[]) {
  const values = new Map<string, string>();
  const flags = new Set<string>();
  const galleries: string[] = [];
  const publicHosts: string[] = [];
  const allowed = new Set([
    "--port",
    "--host",
    "--api-token",
    "--api-token-file",
    "--public-host",
    "--device",
    "--weights",
    "--monbooru-config",
    "--monbooru-url",
    "--monbooru-forward-port",
    "--scorer-url",
    "--scorer-token-file",
    "--monembeddb-url",
    "--monembeddb-ssh",
    "--gallery",
    "--cache",
    "--checkpoint",
    "--import-checkpoint",
    "--import-report",
    "--import-dataset",
    "--arena-dir",
    "--ratings-dir",
    "--reviews-db",
  ]);
  for (let i = 0; i < args.length;) {
    const name = args[i];
    if (
      name === "--no-monembeddb" ||
      name === "--lan" ||
      name === "--disable-text-search" ||
      name === "--disable-similarity"
    ) {
      if (flags.has(name)) throw new Error(`Аргумент ${name} указан несколько раз.`);
      flags.add(name);
      i += 1;
      continue;
    }
    const value = args[i + 1];
    if (!allowed.has(name) || !value || value.startsWith("--")) {
      throw new Error(`Проверьте аргумент ${name}.`);
    }
    if (name === "--gallery") galleries.push(value.trim());
    else if (name === "--public-host") publicHosts.push(value.trim().toLowerCase());
    else if (values.has(name)) {
      throw new Error(`Аргумент ${name} указан несколько раз.`);
    } else values.set(name, value);
    i += 2;
  }
  const noMonembeddb = flags.has("--no-monembeddb");
  const embedModes = [values.has("--monembeddb-url"), values.has("--monembeddb-ssh"), noMonembeddb].filter(Boolean).length;
  if (embedModes > 1) {
    throw new Error("Укажите не более одного флага: --monembeddb-url, --monembeddb-ssh или --no-monembeddb.");
  }
  const port = Number(values.get("--port") ?? 8766);
  if (!Number.isInteger(port) || port < 1 || port > 65535) {
    throw new Error("Укажите порт от 1 до 65535.");
  }
  const device = values.get("--device") ?? "auto";
  if (!["auto", "mps", "cuda", "cpu"].includes(device)) {
    throw new Error("Укажите --device auto, mps, cuda или cpu.");
  }
  if (galleries.some((gallery) => !gallery || gallery.length > 256)) {
    throw new Error("Укажите непустое имя каждой галереи.");
  }
  const lan = flags.has("--lan") || /^(?:1|true)$/i.test(env("MONLEARNER_LAN") ?? "");
  const disableTextSearch = flags.has("--disable-text-search") ||
    /^(?:1|true|yes)$/i.test(env("MONLEARNER_DISABLE_TEXT_SEARCH") ?? "");
  const disableSimilarity = flags.has("--disable-similarity") ||
    /^(?:1|true|yes)$/i.test(env("MONLEARNER_DISABLE_SIMILARITY") ?? "");
  const host = values.get("--host") ?? (lan ? "0.0.0.0" : "127.0.0.1");
  const cwd = env("INIT_CWD") ?? Deno.cwd();
  if (values.has("--api-token") && values.has("--api-token-file")) {
    throw new Error("Укажите только один из флагов: --api-token или --api-token-file.");
  }
  let apiToken = values.get("--api-token") ?? (env("MONLEARNER_API_TOKEN") || undefined);
  if (values.has("--api-token-file")) {
    const tokenPath = resolve(cwd, values.get("--api-token-file")!);
    const raw = Deno.readTextFileSync(tokenPath).trim();
    if (!raw) throw new Error(`Файл токена API пуст: ${tokenPath}`);
    apiToken = raw;
  }
  const normalizedPublicHosts = [...new Set(publicHosts)];
  for (const ph of normalizedPublicHosts) {
    if (!/^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?(?:\.[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?)+$/i.test(ph)) {
      throw new Error(`Некорректный --public-host: ${ph}`);
    }
  }
  if (normalizedPublicHosts.length > 0 && !apiToken) {
    throw new Error("Для --public-host обязательно укажите --api-token или --api-token-file.");
  }
  const scorerUrl = (values.get("--scorer-url") ?? env("MONLEARNER_SCORER_URL"))?.trim().replace(/\/+$/, "");
  const scorerToken = values.get("--scorer-token-file") ?? env("MONLEARNER_SCORER_TOKEN_FILE");
  if (scorerUrl) {
    const parsed = URL.parse(scorerUrl);
    if (!parsed || !["http:", "https:"].includes(parsed.protocol) || parsed.username || parsed.password ||
      parsed.search || parsed.hash) {
      throw new Error("Укажите HTTP(S)-адрес --scorer-url без параметров и учётных данных.");
    }
  }
  const path = (flag: string, fallback: string) => resolve(cwd, values.get(flag) ?? fallback);
  const optionalPath = (flag: string) => values.has(flag) ? resolve(cwd, values.get(flag)!) : undefined;
  const importCheckpoint = path("--import-checkpoint", DEFAULT_IMPORT);
  const arenaDir = path("--arena-dir", STATE);
  const url = values.get("--monbooru-url");
  const forwardPort = Number(values.get("--monbooru-forward-port"));
  if (values.has("--monbooru-forward-port") &&
    (!url || !Number.isInteger(forwardPort) || forwardPort < 1 || forwardPort > 65535 || forwardPort === port)) {
    throw new Error("Для туннеля укажите --monbooru-url и отдельный --monbooru-forward-port от 1 до 65535.");
  }
  return {
    port,
    lan,
    host,
    publicHosts: normalizedPublicHosts,
    apiToken,
    device,
    galleries: galleries.length ? [...new Set(galleries)] : DEFAULT_GALLERIES,
    checkpoint: path("--checkpoint", DEFAULT_CHECKPOINT),
    defaultCheckpoint: DEFAULT_CHECKPOINT,
    importCheckpoint,
    arenaDir,
    arenaBootstrap: join(arenaDir, "arena-bootstrap.pt"),
    importDataset: optionalPath("--import-dataset"),
    importReportOverride: values.has("--import-report"),
    report: path(
      "--import-report",
      importCheckpoint === DEFAULT_IMPORT ? join(STATE, "import-validation.csv") : join(
        dirname(importCheckpoint),
        basename(importCheckpoint).replace(/\.pt$/, "") + "-validation.csv",
      ),
    ),
    cache: path("--cache", join(STATE, "embeddings")),
    store: path("--ratings-dir", DEFAULT_STORE),
    reviews: path("--reviews-db", join(STATE, "dataset.sqlite3")),
    weights: optionalPath("--weights"),
    config: optionalPath("--monbooru-config"),
    url,
    forward: url && forwardPort ? { source: url.replace(/\/+$/, ""), port: forwardPort } : undefined,
    scorerUrl,
    scorerTokenFile: scorerToken ? resolve(cwd, scorerToken) : undefined,
    monembeddbUrl: values.get("--monembeddb-url"),
    monembeddbSsh: values.get("--monembeddb-ssh"),
    noMonembeddb,
    disableTextSearch,
    disableSimilarity,
  };
}
export type Options = ReturnType<typeof options>;
