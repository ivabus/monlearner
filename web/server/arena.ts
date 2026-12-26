import { join } from "node:path";
import {
  type ArenaFilters,
  type ArenaItem,
  type ArenaMatch,
  type ArenaMatchMode,
  arenaMetadata,
  type ArenaStore,
  choice,
  ELO_CENTER,
  filterItems,
  GALLERIES,
  MATCH_MODES,
  OUTCOMES,
  RATING_MODES,
  RATINGS,
  SORT_FIELDS,
  SOURCES,
  validatePrior,
} from "./arena-storage.ts";
import {
  checksum,
  HttpError,
  identity,
  IMAGE_MIMES,
  IMAGE_QUERY,
  json,
  object,
  PHASH,
  readJson,
  type Router,
} from "./http.ts";
import { base64 } from "./inference.ts";
import { type ImageRow, type Monbooru, monbooruEndpoint } from "./monbooru.ts";
import { ROOT } from "./options.ts";
import { exists } from "./storage.ts";

export interface ArenaDeps {
  store: ArenaStore;
  arenaDir: string;
  getMonbooru: () => Monbooru;
  scoreBootstrap?: (
    items: Array<{ md5: string; sha256?: string; data?: string }>,
    signal?: AbortSignal,
  ) => Promise<Record<string, number>>;
  bootstrapCheckpointPath: string;
  checkpointPath: string;
  cacheDir: string;
  device: string;
  weights?: string;
  monembeddb?: () => { url?: string; ssh?: string };
  monbooruForward?: { source: string; port: number };
  reportPath?: string;
  importDataset?: string;
}

interface PairOptions extends ArenaFilters {
  mode?: ArenaMatchMode;
  count?: number;
  exclude_md5?: Iterable<string> | string;
  exclude?: Iterable<string | readonly [string, string]> | string;
}

function parsePhash(hash: string) {
  return PHASH.test(hash) ? BigInt("0x" + hash) : null;
}

export function phashDistance(a: string, b: string): number | null {
  const left = parsePhash(a), right = parsePhash(b);
  return left === null || right === null ? null : bitCount(left ^ right);
}

// Count bits in parallel within each byte, then sum the four byte counts.
function popcount32(x: number) {
  x -= (x >>> 1) & 0x55555555;
  x = (x & 0x33333333) + ((x >>> 2) & 0x33333333);
  return Math.imul((x + (x >>> 4)) & 0x0f0f0f0f, 0x01010101) >>> 24;
}

function bitCount(bits: bigint) {
  return popcount32(Number(bits >> 32n)) + popcount32(Number(BigInt.asUintN(32, bits)));
}

function pairKey(a: string, b: string) {
  return a < b ? `${a}:${b}` : `${b}:${a}`;
}

function weighted(items: number[], weight: (item: number) => number) {
  let total = 0, selected: number | undefined;
  for (const item of items) {
    const w = weight(item);
    total += w;
    if (w > 0 && Math.random() * total < w) selected = item;
  }
  return selected;
}

function randomItem(items: number[]) {
  return items[Math.floor(Math.random() * items.length)];
}

export function selectPairs(items: ArenaItem[], matches: ArenaMatch[], opts: PairOptions = {}) {
  const omitted = new Set<string>();
  const failed = typeof opts.exclude_md5 === "string" ? [opts.exclude_md5] : opts.exclude_md5 ?? [];
  for (const entry of failed) {
    for (const md5 of entry.split(",").filter(Boolean)) omitted.add(checksum(md5));
  }
  const filtered = filterItems(items, opts);
  const pool = omitted.size ? filtered.filter((item) => !omitted.has(item.md5)) : filtered;
  const pairs: { pair_id: string; mode: ArenaMatchMode; left: ArenaItem; right: ArenaItem }[] = [];
  const blocked = new Map<string, Set<string>>();
  function block(a: string, b: string) {
    if (!blocked.has(a)) blocked.set(a, new Set());
    blocked.get(a)!.add(b);
  }
  function exclude(a: string, b: string) {
    block(a, b);
    block(b, a);
  }
  for (let i = matches.length - 1, seen = 0; i >= 0 && seen < 200; i--) {
    const match = matches[i];
    if (match.undone) continue;
    seen++;
    exclude(match.left_md5, match.right_md5);
  }
  const entries = typeof opts.exclude === "string" ? [opts.exclude] : opts.exclude ?? [];
  const hashes = Array.from(entries).filter(Boolean).flatMap((entry) =>
    typeof entry === "string" ? entry.split(/[:,;|-]/) : [...entry]
  );
  if (hashes.length % 2) throw new HttpError(400, "Проверьте список исключённых пар.");
  for (let i = 0; i < hashes.length; i += 2) exclude(checksum(hashes[i]), checksum(hashes[i + 1]));

  if (pool.length < 2) return pairs;
  // Cache small groups of repeated hashes without building a second index
  // for galleries where almost every image has a different hash.
  const groupLimit = 64;
  const groups = new Map<string, bigint | null>();
  const phashBits = pool.map(({ phash }) => {
    if (groups.size > groupLimit) return parsePhash(phash);
    const cached = groups.get(phash);
    if (cached !== undefined) return cached;
    const bits = parsePhash(phash);
    groups.set(phash, bits);
    return bits;
  });
  const samples = groups.size <= groupLimit ? [...groups.values()] : phashBits;
  const isolated = new Set<bigint | null>();
  if (samples.every((bits) => bits !== null)) {
    // By the triangle inequality every pair in this ball is at most 8 bits apart.
    const pivot = samples[0];
    if (samples.every((bits) => bitCount(bits ^ pivot) <= 4)) return pairs;
    // Don't spend the probe budget on a large group with no possible opponent.
    if (samples.length <= groupLimit) {
      for (const a of samples) {
        if (samples.every((b) => bitCount(a ^ b) < 10)) isolated.add(a);
      }
      if (isolated.size === samples.length) return pairs;
    }
  }
  const indices: number[] = [];
  for (let i = 0; i < pool.length; i++) {
    if (!isolated.size || !isolated.has(phashBits[i])) indices.push(i);
  }
  const opponents: number[] = [];
  let byElo: number[] | undefined;
  const weight = (i: number) => 1 / Math.sqrt(1 + pool[i].matches);
  function distinct(a: number, b: number) {
    const left = phashBits[a], right = phashBits[b];
    return left === null || right === null || bitCount(left ^ right) >= 10;
  }

  function choose(candidates: number[], mode: "balanced" | "random" | "explore" | "inbox") {
    if (!candidates.length) return;
    if (mode === "random") {
      for (let i = 0; i < 32; i++) {
        const a = randomItem(indices), b = randomItem(indices);
        const left = pool[a], right = pool[b];
        if (left.md5 !== right.md5 && !blocked.get(left.md5)?.has(right.md5) && distinct(a, b)) {
          return { left, right };
        }
      }
    }
    const ordered = mode === "explore" || mode === "inbox"
      ? (byElo ??= indices.toSorted((a, b) => pool[a].elo - pool[b].elo))
      : indices;
    const first = mode === "balanced" ? weighted(candidates, weight)! : randomItem(candidates);
    const start = candidates.indexOf(first);
    function draw(left: ArenaItem) {
      if (mode === "balanced") {
        return weighted(opponents, (j) => weight(j) / (1 + Math.abs(left.elo - pool[j].elo) / 50))!;
      }
      if (mode === "random") return randomItem(opponents);
      const quantile = (Math.floor(Math.random() * 5) + 0.5) / 5;
      return opponents[Math.floor(quantile * opponents.length)];
    }
    // Exhaust small pools. Bound both anchor probes and work per mode on large pools.
    const probes = Math.min(candidates.length, 128, Math.ceil(32768 / indices.length));
    for (let i = 0; i < probes; i++) {
      const a = candidates[(start + i) % candidates.length];
      const left = pool[a], denied = blocked.get(left.md5);
      let length = 0;
      for (const b of ordered) {
        const other = pool[b];
        if (other.md5 === left.md5 || denied?.has(other.md5)) continue;
        if (mode === "balanced" && Math.abs(other.elo - left.elo) > 220) continue;
        opponents[length++] = b;
      }
      if (!length) continue;
      opponents.length = length;
      // Usually a single hash comparison suffices. On a collision compact
      // the same buffer in place, preserving Elo order for quantile draws.
      const b = draw(left);
      if (distinct(a, b)) return { left, right: pool[b] };
      length = 0;
      for (const j of opponents) {
        if (distinct(a, j)) opponents[length++] = j;
      }
      opponents.length = length;
      if (length) return { left, right: pool[draw(left)] };
    }
  }
  const count = Math.min(12, Math.max(1, Math.trunc(opts.count ?? 6)));
  for (let i = 0; i < count; i++) {
    let mode = opts.mode ?? "mixed";
    if (mode === "mixed") {
      const draw = Math.random();
      mode = draw < 0.5 ? "balanced" : draw < 0.85 ? "random" : "explore";
    }
    let selected;
    if (mode === "explore" || mode === "inbox") {
      const fresh = indices.filter((j) =>
        pool[j].source === "inbox" || (mode === "explore" && !pool[j].matches)
      );
      selected = choose(fresh, mode);
      if (!selected) mode = "balanced";
      else if (selected.left.source === "inbox") mode = "inbox";
    }
    if (mode === "balanced") {
      selected = choose(indices, mode);
      if (!selected && opts.mode !== "balanced") mode = "random";
    }
    if (mode === "random") selected = choose(indices, mode);
    if (!selected) break;
    let { left, right } = selected;
    if (Math.random() < 0.5) [left, right] = [right, left];
    exclude(left.md5, right.md5);
    pairs.push({ pair_id: pairKey(left.md5, right.md5), mode, left, right });
  }
  return pairs;
}

function filters(params: URLSearchParams): ArenaFilters {
  return {
    source: choice(params.get("source") ?? "all", ["all", ...SOURCES], "source"),
    gallery: choice(params.get("gallery") ?? "all", ["all", ...GALLERIES], "gallery"),
    rating: choice(params.get("rating") ?? "all", ["all", ...RATINGS], "rating"),
    label: choice(params.get("label") ?? "all", ["all", "1", "0", "unlabelled"], "label"),
  };
}

function integer(value: unknown, fallback: number) {
  if (value == null) return fallback;
  if (typeof value === "string" && /^-?\d+$/.test(value)) value = Number(value);
  if (typeof value !== "number" || !Number.isSafeInteger(value)) {
    throw new HttpError(400, "Укажите целое число.");
  }
  return value;
}

function ratingOptions(body: Record<string, unknown>, vote = false) {
  const mode = body.rating_mode ?? (vote ? undefined : body.mode);
  const ratingMode = mode === undefined ? undefined : choice(mode, RATING_MODES, "rating_mode");
  const priorStd = body.prior_std;
  if (priorStd !== undefined) validatePrior(priorStd);
  const groupPriorStd = body.group_prior_std;
  if (groupPriorStd !== undefined && groupPriorStd !== null && groupPriorStd !== 0) {
    validatePrior(groupPriorStd);
  }
  return { ratingMode, priorStd, groupPriorStd };
}

function optionalId(value: unknown) {
  if (value === undefined) return undefined;
  if (typeof value !== "string" || !value.trim()) throw new HttpError(400, "Проверьте идентификатор боя.");
  return value;
}

function card(item: ArenaItem, source: Monbooru) {
  const { gallery, image_id, md5 } = item;
  const url = `/api/arena/image?${new URLSearchParams({ gallery, image_id, md5 })}`;
  const original = `${url}&kind=original`;
  const page = item.sha256 ? `${source.endpoint}/i/${item.sha256}` : original;
  return { ...item, preview_url: `${url}&kind=thumb`, original_url: original, monbooru_url: page, page };
}

async function imageResponse(source: Monbooru, params: URLSearchParams, signal: AbortSignal) {
  const { image_id, md5 } = identity(params.get("image_id"), params.get("md5"));
  const gallery = choice(params.get("gallery"), GALLERIES, "gallery");
  const kind = choice(params.get("kind") ?? "thumb", ["thumb", "original"], "kind");
  async function openImage(gallery: string, image_id: string) {
    const metadata = await source.open(`images/${image_id}`, gallery, {}, { signal });
    let actual;
    try {
      const row: ImageRow = await metadata.json();
      actual = { ...identity(row.id, row.md5), gallery: row.gallery };
    } catch {
      signal.throwIfAborted();
      throw new HttpError(502, "Monbooru вернул некорректные данные изображения.");
    }
    if (
      actual.image_id !== image_id || actual.md5 !== md5 || (actual.gallery && actual.gallery !== gallery)
    ) {
      throw new HttpError(409, "Файл в галерее изменился. Обновите страницу.");
    }
    return source.open(
      `images/${image_id}/${kind === "thumb" ? "thumbnail" : "file"}`,
      gallery,
      {},
      { signal },
    );
  }

  const file = await openImage(gallery, image_id).catch(async (error) => {
    if (!(error instanceof HttpError && error.status === 404)) throw error;
    // Approval can move the original from streaming and assign it a new ID.
    for (const row of await source.matches([md5], "md5", "", signal)) {
      if (row.is_missing || row.md5?.toLowerCase() !== md5) continue;
      const target = source.galleryFor(row);
      const id = identity(row.id, row.md5).image_id;
      if (target === gallery && id === image_id) continue;
      try {
        return await openImage(target, id);
      } catch (other) {
        if (!(other instanceof HttpError && other.status === 404)) throw other;
      }
    }
    throw error;
  });
  const mime = file.headers.get("content-type")?.split(";", 1)[0].trim().toLowerCase();
  if (!file.body || !mime || (!IMAGE_MIMES.has(mime) && mime !== "image/jxl")) {
    await file.body?.cancel();
    throw new HttpError(502, "Monbooru не вернул изображение.");
  }
  return new Response(file.body, {
    headers: { "Content-Type": mime, "Cache-Control": "private, max-age=300" },
  });
}

type Metadata = ReturnType<typeof arenaMetadata>;

function metadata(input: unknown) {
  const row = object(input);
  const rating = Array.isArray(row.tags)
    ? row.tags.find((tag) => tag?.category === "rating")?.name
    : undefined;
  return arenaMetadata({ ...row, image_id: row.image_id ?? row.id, rating: row.rating ?? rating });
}

async function inbox(deps: ArenaDeps, limit: number, signal: AbortSignal) {
  const seen = new Set(deps.store.readItems().map((item) => item.md5));
  const items: Metadata[] = [];
  const query = `${IMAGE_QUERY} inbox:true -meta:import -meta:no_import`;
  for await (const row of deps.getMonbooru().scan("streaming", query, "desc", undefined, 50, signal)) {
    if (row.is_missing) continue;
    try {
      if (seen.has(checksum(row.md5))) continue;
      const item = metadata({ ...row, gallery: "streaming", source: "inbox", label: null });
      items.push(item);
      seen.add(item.md5);
    } catch {
      throw new HttpError(502, "Monbooru вернул некорректные данные изображения.");
    }
    if (items.length >= limit) break;
  }
  return items;
}

async function initialRatings(deps: ArenaDeps, items: Metadata[], signal: AbortSignal) {
  const scores: Record<string, number> = {};
  const predict = deps.scoreBootstrap;
  if (predict && items.length) {
    try {
      Object.assign(scores, await predict(items.map(({ md5, sha256 }) => ({ md5, sha256 })), signal));
      const misses = items.filter((item) => !Number.isFinite(scores[item.md5]));
      if (misses.length && exists(deps.bootstrapCheckpointPath)) {
        const source = deps.getMonbooru();
        for (let start = 0; start < misses.length; start += 4) {
          const batch = await Promise.all(
            misses.slice(start, start + 4).map(async ({ md5, gallery, image_id, sha256 }) => {
              try {
                const file = await source.original(md5, gallery, image_id, signal);
                return { md5, sha256, data: base64(file.bytes) };
              } catch (error) {
                if (!(error instanceof HttpError)) throw error;
                return null;
              }
            }),
          );
          const inputs = batch.filter((input) => input !== null);
          if (inputs.length) Object.assign(scores, await predict(inputs, signal));
        }
      }
    } catch {
      signal.throwIfAborted();
      // Initial ratings are optional. Keep any completed predictions.
    }
  }
  signal.throwIfAborted();
  return items.map((item) => ({
    ...item,
    init_elo: Number.isFinite(scores[item.md5]) ? scores[item.md5] : ELO_CENTER,
  }));
}

interface JobState {
  status: "idle" | "running" | "failed" | "succeeded";
  message: string;
  log: string[];
  run_id: string | null;
}

function terminate(child: Deno.ChildProcess) {
  try {
    child.kill("SIGTERM");
  } catch { /* Already exited. */ }
  const timer = setTimeout(() => {
    try {
      child.kill("SIGKILL");
    } catch { /* Already exited. */ }
  }, 3_000);
  return child.status.finally(() => clearTimeout(timer));
}

class BootstrapJob {
  state: JobState = { status: "idle", message: "", log: [], run_id: null };
  private child?: Deno.ChildProcess;
  private finished = Promise.resolve();
  private closed = false;

  constructor(private onSuccess: () => void) {}

  private async log(stream: ReadableStream<Uint8Array<ArrayBuffer>>, token: string) {
    const line = (text: string) => {
      if (token) text = text.replaceAll(token, "***");
      text = text.trimEnd().slice(0, 2000);
      if (!text) return;
      if (text.startsWith("MONLEARNER_PROGRESS\t")) {
        this.state.message = text = text.slice("MONLEARNER_PROGRESS\t".length);
      }
      this.state.log.push(text);
      if (this.state.log.length > 40) this.state.log.shift();
    };
    let pending = "";
    for await (const chunk of stream.pipeThrough(new TextDecoderStream())) {
      const lines = (pending + chunk).split("\n");
      pending = lines.pop()!.slice(0, 4096);
      for (const text of lines) line(text);
    }
    if (pending) line(pending);
  }

  private async monitor(child: Deno.ChildProcess, token: string) {
    const streams = [child.status, this.log(child.stdout, token), this.log(child.stderr, token)] as const;
    try {
      const [exit] = await Promise.all(streams);
      if (exit.success) this.onSuccess();
      this.state.status = exit.success ? "succeeded" : "failed";
      this.state.message = exit.success
        ? "Арена инициализирована."
        : `Ошибка инициализации Арены. Код выхода ${exit.code}.`;
    } catch {
      await terminate(child);
      await Promise.allSettled(streams);
      this.state.status = "failed";
      this.state.message = "Не удалось прочитать журнал инициализации Арены.";
    } finally {
      this.child = undefined;
    }
  }

  start(deps: ArenaDeps, body: Record<string, unknown>) {
    if (this.closed || this.child) {
      throw new HttpError(409, "Инициализация Арены уже идёт или сервер остановлен.");
    }
    for (const key of ["offline", "external_embeddings"]) {
      if (body[key] !== undefined && typeof body[key] !== "boolean") {
        throw new HttpError(400, `Проверьте поле ${key}.`);
      }
    }
    const offline = body.offline === true;
    const source = offline ? undefined : deps.getMonbooru().config;
    if (source && !source.token) throw new HttpError(409, "Подключите Monbooru или выберите офлайн-режим.");
    const args = [
      "-u",
      "python/cli.py",
      "init-arena",
      "--arena-dir",
      deps.arenaDir,
      "--checkpoint",
      deps.checkpointPath,
      "--cache",
      deps.cacheDir,
      "--device",
      deps.device,
    ];
    if (deps.bootstrapCheckpointPath !== join(deps.arenaDir, "arena-bootstrap.pt")) {
      args.push("--bootstrap-output", deps.bootstrapCheckpointPath);
    }
    if (deps.weights) args.push("--weights", deps.weights);
    if (source) {
      args.push("--monbooru-url", monbooruEndpoint(source.url, deps.monbooruForward));
      const embed = body.external_embeddings === false ? undefined : deps.monembeddb?.();
      if (embed?.url) args.push("--monembeddb-url", embed.url);
      else if (embed?.ssh) args.push("--monembeddb-ssh", embed.ssh);
    } else {
      args.push("--offline");
      const dataset = deps.importDataset ??
        (deps.reportPath && exists(deps.reportPath) ? deps.reportPath : undefined);
      if (dataset) args.push("--dataset", dataset);
    }
    const python = join(ROOT, ".venv/bin/python"), local = exists(python);
    const token = source?.token ?? "";
    this.state = { status: "running", message: "Инициализирую Арену…", log: [], run_id: crypto.randomUUID() };
    try {
      this.child = new Deno.Command(local ? python : "uv", {
        args: local
          ? args
          : ["run", "--locked", ...(offline ? ["--offline"] : []), "--project", ROOT, "python", ...args],
        cwd: ROOT,
        stdin: "null",
        stdout: "piped",
        stderr: "piped",
        env: { MONLEARNER_TRAINING_PROGRESS: "1", MONBOORU_TOKEN: token },
      }).spawn();
    } catch {
      this.state.status = "failed";
      this.state.message = "Не удалось запустить инициализацию Арены.";
      throw new HttpError(502, this.state.message);
    }
    this.finished = this.monitor(this.child, token);
    return this.state;
  }

  async close() {
    this.closed = true;
    if (this.child) await terminate(this.child);
    await this.finished;
  }
}

export function registerArena(router: Router, deps: ArenaDeps): () => Promise<void> {
  const { store } = deps;
  const job = new BootstrapJob(() => store.flush());

  router.get("/api/arena/state", () =>
    json({
      ...store.stats(),
      bootstrap_job: job.state,
    }));
  router.get("/api/arena/pairs", ({ url }) => {
    const params = url.searchParams;
    const { items, matches } = store.readSnapshot();
    const pairs = selectPairs(items, matches, {
      ...filters(params),
      mode: choice(params.get("mode") ?? "mixed", MATCH_MODES, "mode"),
      count: integer(params.get("count"), 6),
      exclude: params.getAll("exclude").filter(Boolean),
      exclude_md5: params.getAll("exclude_md5"),
    });
    const source = deps.getMonbooru();
    return json({
      pairs: pairs.map((pair) => ({
        ...pair,
        left: card(pair.left, source),
        right: card(pair.right, source),
      })),
    });
  });
  router.get(
    "/api/arena/image",
    ({ url, request }) => imageResponse(deps.getMonbooru(), url.searchParams, request.signal),
  );
  router.post("/api/arena/vote", async ({ request }) => {
    const body = await readJson(request);
    const options = ratingOptions(body, true);
    const result = store.recordVote({
      matchId: optionalId(body.match_id),
      leftMd5: checksum(body.left_md5),
      rightMd5: checksum(body.right_md5),
      outcome: choice(body.outcome, OUTCOMES, "outcome"),
      mode: choice(body.mode ?? "mixed", MATCH_MODES, "mode"),
      ...options,
    });
    return json(result);
  });
  router.post("/api/arena/undo", async ({ request }) => {
    const body = await readJson(request);
    const { ratingMode, priorStd, groupPriorStd } = ratingOptions(body);
    return json(store.undoLastVote(ratingMode, priorStd, optionalId(body.expected_match_id), groupPriorStd));
  });
  router.post("/api/arena/recompute", async ({ request }) => {
    const { ratingMode, priorStd, groupPriorStd } = ratingOptions(await readJson(request));
    return json(store.recompute(ratingMode, priorStd, groupPriorStd));
  });
  router.get("/api/arena/leaderboard", ({ url }) => {
    const params = url.searchParams;
    const sort = params.get("sort") ?? "elo";
    const suffix = /_(asc|desc)$/.exec(sort);
    const board = store.leaderboard({
      ...filters(params),
      sort: choice(sort.replace(/_(asc|desc)$/, ""), SORT_FIELDS, "sort"),
      order: choice(params.get("order") ?? suffix?.[1] ?? "desc", ["asc", "desc"], "order"),
      q: params.get("query") ?? params.get("q") ?? "",
      limit: integer(params.get("limit"), 50),
      offset: params.has("offset") ? integer(params.get("offset"), 0) : undefined,
      page: integer(params.get("page"), 1),
    });
    const source = deps.getMonbooru();
    return json({
      ...board,
      items: board.items.map((item, i) => ({ ...card(item, source), rank: board.offset + i + 1 })),
    });
  });
  router.post("/api/arena/ingest", async ({ request }) => {
    const body = await readJson(request);
    const { ratingMode, priorStd, groupPriorStd } = ratingOptions(body);
    if (body.overwrite !== undefined && typeof body.overwrite !== "boolean") {
      throw new HttpError(400, "Проверьте поле overwrite.");
    }
    let rows: Metadata[];
    if (body.from === "inbox" && body.items === undefined) {
      rows = await inbox(deps, Math.min(50, Math.max(1, integer(body.limit, 20))), request.signal);
    } else if (body.from === undefined && Array.isArray(body.items)) {
      rows = body.items.map(metadata);
    } else throw new HttpError(400, "Укажите изображения или выберите загрузку из ленты.");
    const scored = await initialRatings(deps, rows, request.signal);
    return json(store.upsertItems(scored, ratingMode, {
      insertOnly: body.from === "inbox",
      overwrite: body.overwrite === true,
      priorStd,
      groupPriorStd,
    }));
  });
  router.get("/api/arena/bootstrap", () => json(job.state));
  router.post(
    "/api/arena/bootstrap",
    async ({ request }) => json(job.start(deps, await readJson(request)), 202),
  );
  return async () => {
    try {
      await job.close();
    } finally {
      store.flush();
    }
  };
}
