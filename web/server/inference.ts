import { Buffer } from "node:buffer";
import { join } from "node:path";
import type {
  ConceptAxisSearchResult, ConceptDiscoveryResult, PatchHeatmapResult, TrainingInfo,
  HeadLayers, ImportMode, InferenceHead, ModelCompareResult, ModelWeights, NeuronSide, SemanticSearchResult,
} from "../client/contracts.d.ts";
import { HttpError, type Point } from "./http.ts";
import type { Tag } from "./monbooru.ts";
import { exists } from "./storage.ts";

export type ModelKind = "xy" | "import";
export interface ModelInfo {
  revision: string;
  rating_revision?: string;
  checkpoint_sha256?: string;
  trained_at?: string | null;
  activated_at?: string | null;
  smoke_ok?: boolean;
  encoder_name: string;
  image_size: number;
  fusion: boolean;
  backbone: string;
  axes: { x: string; y: string };
  oof_available: boolean;
  threshold: number | null;
  import_mode?: ImportMode;
  has_rank?: boolean;
  score_range?: [number, number];
  elo_scale?: { center: number; std: number; sigma_span?: number } | null;
  import_regressor?: {
    members: number;
    hidden_widths: number[];
    meta_widths?: number[];
    pairwise_weight?: number | null;
    objective?: string | null;
  } | null;
  import_architecture?: string | null;
  import_calibrated?: boolean;
  import_routing?: { cluster_count: number; neighbors: number } | null;
  import_stack?: { signal_source: "mixture" | "experts"; use_context: boolean; hidden_widths?: number[] } | null;
  import_expert_widths?: number[] | null;
  import_ensemble?: { members: number; hidden_widths: number[]; platt?: boolean } | null;
  uncertainty: [number, number] | null;
  validation_report_sha256?: string | null;
  metrics?: TrainingInfo["metrics"];
}
type ModelSet = Record<ModelKind, ModelInfo | null>;
type Outcome = "loaded" | "current" | "missing" | "failed";
type SmokeResults = Partial<Record<ModelKind, { ok: boolean; error?: string; sample_output?: unknown }>>;
export interface ModelInput {
  md5: string;
  sha256?: string;
  data?: string;
}
export interface Prediction<T> {
  values: Record<string, T>;
  std?: Record<string, number>;
  rank?: Record<string, number>;
  rank_std?: Record<string, number>;
  problem: string | null;
}
interface ScorerSettings {
  scorerUrl?: string;
  scorerTokenFile?: string;
  checkpoint?: string;
  importCheckpoint?: string;
}
interface ScorerHealth {
  status: string;
  revision: string;
  rating_revision: string;
  python_checkpoint_sha256?: string;
  import_score_mode?: ImportMode;
  has_rank?: boolean;
  cache_batch_limit?: number;
  embedding_store?: boolean;
}
interface ScorerItem extends Point {
  error?: string;
  cache_miss?: boolean;
  revision: string;
  md5?: string;
  sha256?: string;
  import_score: number;
  import_score_mode?: ImportMode;
  import_std?: number;
  rank?: number;
  rank_std?: number;
}
interface SemanticQuery {
  query: string;
  negative_query?: string;
  negative_weight?: number;
  candidate_md5s?: string[];
  top_k?: number;
}
interface NeighborQuery {
  model?: "fusion" | "siglip2_large_384_v1";
  top_k?: number;
  candidate_md5s?: string[];
  exclude_md5s?: string[];
}
interface DiscoveryQuery {
  head: ConceptDiscoveryResult["head"];
  axis: ConceptDiscoveryResult["axis"];
  n_axes?: number;
  candidate_md5s?: string[];
  tags_by_md5?: Record<string, Tag[]>;
  artists_by_md5?: Record<string, string[]>;
  ratings_path?: string;
}
interface AxisQuery {
  axis_id: string;
  direction: 1 | -1;
  candidate_md5s?: string[];
  top_k?: number;
}
type Availability = { available: boolean; problem?: string | null };

// Python's public revision identifies an inode and nanosecond mtime, whereas
// Rust hashes the X/Y tensors and the entire exported safetensors file. For
// workers without digest metadata, derive those identities once per loaded
// checkpoint. The export header binds the combined head to its source .pt.
const CHECKPOINT_DIGESTS = String.raw`
import hashlib, json, os, sys
kind, path, revision, export = sys.argv[1:]
with open(path, "rb") as file:
    def current():
        s = os.fstat(file.fileno())
        stamp = f"{s.st_dev}:{s.st_ino}:{s.st_mtime_ns}:{s.st_size}"
        return hashlib.sha256(stamp.encode()).hexdigest()[:24] == revision
    if not current():
        sys.exit(1)
    if kind == "xy":
        import torch
        head = torch.load(file, map_location="cpu", weights_only=True)["head"]
        digest = hashlib.sha256()
        for key in sorted(head):
            if key.startswith(("x.", "y.", "head.")):
                digest.update(key.encode() + b"\0")
                digest.update(head[key].detach().contiguous().numpy().tobytes())
        result = {"rating_revision": digest.hexdigest()}
    else:
        sha = hashlib.file_digest(file, "sha256").hexdigest()
        result = {"checkpoint_sha256": sha}
        if os.path.isfile(export):
            with open(export, "rb") as asset:
                size = int.from_bytes(asset.read(8), "little")
                header = json.loads(asset.read(size)) if 0 < size <= 1024 * 1024 else {}
                if header.get("__metadata__", {}).get("python_checkpoint_sha256") == sha:
                    asset.seek(0)
                    result["revision"] = hashlib.file_digest(asset, "sha256").hexdigest()
    if current():
        print(json.dumps(result))
`;

// Keep scalar values for legacy consumers, including the activation inspector.
function normalizeImport<T extends Prediction<unknown>>(result: T): T {
  for (const [md5, value] of Object.entries(result.values)) {
    if (!value || typeof value !== "object" || !("score" in value)) continue;
    result.values[md5] = value.score;
    if ("std" in value && typeof value.std === "number" && Number.isFinite(value.std) && value.std >= 0) {
      (result.std ??= {})[md5] = value.std;
    }
    if ("rank" in value && typeof value.rank === "number" && Number.isFinite(value.rank)) {
      (result.rank ??= {})[md5] = value.rank;
    }
    if ("rank_std" in value && typeof value.rank_std === "number" && Number.isFinite(value.rank_std) && value.rank_std >= 0) {
      (result.rank_std ??= {})[md5] = value.rank_std;
    }
  }
  return result;
}
export interface WorkOptions {
  background?: boolean;
  signal?: AbortSignal;
}

interface QueuedCall {
  run: () => Promise<void>;
  cancel: () => void;
}

export class Inference {
  // undefined before the first lazy start, null after a worker exits.
  private process?: Deno.ChildProcess | null;
  private writer?: WritableStreamDefaultWriter<Uint8Array>;
  private reader?: ReadableStreamDefaultReader<string>;
  private buffered = "";
  private foreground: QueuedCall[] = [];
  private background: QueuedCall[] = [];
  private consecutiveInteractive = 0;
  private running = false;
  private closed = false;
  private timings = new Map<string, { wait: number; work: number }[]>();
  private metadata?: ModelSet;
  private pendingInfo?: Promise<ModelSet>;
  private readonly digests = new WeakMap<ModelInfo, Promise<Partial<ModelInfo>>>();
  private activatedAt: Record<ModelKind, string> = { xy: "", import: "" };

  constructor(private readonly cwd: string, private args: string[], private readonly scorer: ScorerSettings = {}) {}

  configureMonEmbedDB(target: { url?: string; ssh?: string }) {
    const filtered: string[] = [];
    for (let i = 0; i < this.args.length; i++) {
      if (this.args[i] === "--monembeddb-url" || this.args[i] === "--monembeddb-ssh") {
        i++;
        continue;
      }
      filtered.push(this.args[i]);
    }
    if (target.url) filtered.push("--monembeddb-url", target.url);
    else if (target.ssh) filtered.push("--monembeddb-ssh", target.ssh);
    this.args = filtered;
    if (this.process && !this.closed) {
      return this.call<{ ok: boolean }>({
        op: "configure",
        monembeddb_url: target.url ?? null,
        monembeddb_ssh: target.ssh ?? null,
      }).catch(() => {});
    }
    return Promise.resolve();
  }

  private start() {
    const venvPython = join(this.cwd, ".venv/bin/python");
    const [program, args] = exists(venvPython)
      ? [venvPython, ["-u", "python/inference.py", ...this.args]]
      : ["uv", ["run", "--locked", "--project", this.cwd, "python", "-u", "python/inference.py", ...this.args]];
    const child = new Deno.Command(program, {
      args,
      cwd: this.cwd,
      stdin: "piped",
      stdout: "piped",
      stderr: "inherit",
    }).spawn();
    this.process = child;
    const onExit = () => {
      if (this.process === child) this.clearProcess();
    };
    void child.status.then(onExit, onExit);
    this.writer = child.stdin.getWriter();
    this.reader = child.stdout.pipeThrough(new TextDecoderStream())
      .getReader();
  }

  hasExited() {
    return this.process === null;
  }

  close() {
    this.closed = true;
    for (const queued of [...this.foreground, ...this.background]) queued.cancel();
    this.stop();
  }

  private stop() {
    const child = this.process;
    if (child) {
      try {
        child.kill("SIGTERM");
      } catch { /* The child already exited. */ }
      const timer = setTimeout(() => {
        try {
          child.kill("SIGKILL");
        } catch { /* The child already exited. */ }
      }, 3_000);
      void child.status.finally(() => clearTimeout(timer)).catch(() => {});
    }
    this.clearProcess();
  }

  private clearProcess() {
    void this.writer?.abort().catch(() => {});
    void this.reader?.cancel().catch(() => {});
    this.process = null;
    this.writer = undefined;
    this.reader = undefined;
    this.metadata = undefined;
    this.activatedAt = { xy: "", import: "" };
    this.pendingInfo = undefined;
    this.buffered = "";
  }

  private pump() {
    if (this.running || this.closed) return;
    const interactive = this.foreground.length > 0 &&
      (this.background.length === 0 || this.consecutiveInteractive < 8);
    const queued = (interactive ? this.foreground : this.background).shift();
    this.consecutiveInteractive = interactive ? this.consecutiveInteractive + 1 : 0;
    if (!queued) return;
    this.running = true;
    void queued.run().finally(() => {
      this.running = false;
      this.pump();
    });
  }

  metrics() {
    const p95 = (values: number[]) =>
      Math.round(values.sort((a, b) => a - b)[Math.ceil(values.length * 0.95) - 1]);
    return {
      queued: { interactive: this.foreground.length, background: this.background.length },
      operations: Object.fromEntries([...this.timings].map(([operation, samples]) => [
        operation, { samples: samples.length, wait_p95_ms: p95(samples.map(s => s.wait)), work_p95_ms: p95(samples.map(s => s.work)) },
      ])),
    };
  }

  private call<T>(request: Record<string, unknown>, { background, signal }: WorkOptions = {}): Promise<T> {
    const execute = async () => {
      let reply: { result: T; error?: string; status?: number };
      try {
        if (!this.process) this.start();
        await this.writer!.write(
          new TextEncoder().encode(JSON.stringify(request) + "\n"),
        );
        let end: number;
        while ((end = this.buffered.indexOf("\n")) < 0) {
          const chunk = await this.reader!.read();
          if (chunk.done) throw new Error("Python завершился до ответа");
          this.buffered += chunk.value;
        }
        reply = JSON.parse(this.buffered.slice(0, end));
        this.buffered = this.buffered.slice(end + 1);
      } catch (error) {
        console.error("Сбой процесса инференса", error);
        this.stop();
        throw new HttpError(503, "Локальный инференс недоступен.");
      }
      if (reply.error) throw new HttpError(reply.status ?? 503, reply.error);
      return reply.result;
    };
    if (signal?.aborted) return Promise.reject(signal.reason);
    const queue = background ? this.background : this.foreground;
    if (this.closed || queue.length >= 32) {
      return Promise.reject(new HttpError(503, "Очередь локального инференса занята."));
    }
    const enqueued = performance.now();
    return new Promise<T>((resolve, reject) => {
      const cancel = () => {
        const index = queue.indexOf(job);
        if (index >= 0) queue.splice(index, 1);
        signal?.removeEventListener("abort", cancel);
        reject(signal?.aborted ? signal.reason : new HttpError(503, "Локальный инференс остановлен."));
      };
      const job = {
        cancel,
        run: async () => {
          const started = performance.now();
          const timer = setTimeout(() => {
            console.warn("Превышено время выполнения локального инференса", request.op);
            this.stop();
          }, 180_000);
          try {
            resolve(await execute());
          } catch (error) {
            reject(error);
          } finally {
            clearTimeout(timer);
            signal?.removeEventListener("abort", cancel);
            const key = `${background ? "background" : "interactive"}:${request.op}`;
            let samples = this.timings.get(key);
            if (!samples) this.timings.set(key, samples = []);
            samples.push({ wait: started - enqueued, work: performance.now() - started });
            if (samples.length > 200) samples.shift();
          }
        },
      };
      queue.push(job);
      signal?.addEventListener("abort", cancel, { once: true });
      this.pump();
    });
  }

  private remember(info: ModelSet, reloaded: ModelKind[] = []) {
    if (this.hasExited()) throw new HttpError(503, "Локальный инференс недоступен.");
    const now = new Date().toISOString();
    for (const kind of ["xy", "import"] as const) {
      const model = info[kind];
      if (!model) continue;
      const previous = this.metadata?.[kind];
      if (previous && previous.revision === model.revision) {
        model.trained_at ??= previous.trained_at;
        model.smoke_ok ??= previous.smoke_ok;
      }
      if (reloaded.includes(kind)) this.activatedAt[kind] = now;
      else this.activatedAt[kind] ||= model.activated_at || now;
      model.activated_at = this.activatedAt[kind];
    }
    this.metadata = info;
    return info;
  }

  info(): Promise<ModelSet> {
    if (this.metadata) return Promise.resolve(this.metadata);
    return this.pendingInfo ??= this.call<ModelSet>({ op: "info" }).then(
      (info) => this.remember(info),
    ).finally(() => {
      this.pendingInfo = undefined;
    });
  }
  cachedInfo() {
    return this.metadata;
  }
  async reload(kinds: ModelKind[], candidate?: string, offline = false) {
    const result = await this.call<
      { outcomes: Record<ModelKind, Outcome>; info: ModelSet; smoke?: SmokeResults }
    >({ op: "reload", kinds, candidate, offline });
    this.pendingInfo = undefined;
    const loaded: ModelKind[] = [];
    let failure: HttpError | undefined;
    for (const kind of kinds) {
      const outcome = result.outcomes[kind];
      const smoke = result.smoke?.[kind];
      // Failed or cancelled staging leaves the worker's previous head active.
      // Its info may be our first snapshot, even when the candidate failed smoke.
      if (outcome !== "loaded") result.info[kind] ??= this.metadata?.[kind] ?? null;
      const model = result.info[kind];
      if (smoke?.ok === false || (outcome === "loaded" && result.smoke !== undefined && smoke?.ok !== true)) {
        // Never publish a new revision that failed its smoke test.
        if (outcome === "loaded" && model?.revision !== this.metadata?.[kind]?.revision) result.info[kind] = null;
        failure ??= new HttpError(422, smoke?.error || "Активированный чекпойнт не прошёл проверку инференса.");
        continue;
      }
      if (model && smoke) model.smoke_ok = smoke.ok;
      const unchangedCandidate = candidate && model?.revision === this.metadata?.[kind]?.revision;
      if (outcome === "loaded" && !unchangedCandidate) loaded.push(kind);
    }
    this.remember(result.info, loaded);
    if (failure) throw failure;
    return result.outcomes;
  }
  previewBase64(data: Uint8Array, size: number, options?: WorkOptions) {
    return this.call<string>({ op: "preview", data: base64(data), size }, options);
  }
  async preview(data: Uint8Array, size: number, options?: WorkOptions) {
    return new Uint8Array(
      Buffer.from(await this.previewBase64(data, size, options), "base64"),
    );
  }
  oof() {
    return this.call<Record<string, Point>>({ op: "oof", kind: "xy" });
  }
  weights(options?: WorkOptions) {
    return this.call<ModelWeights>({ op: "weights" }, options);
  }
  neuronLinks(
    head: InferenceHead,
    layer: string,
    side: NeuronSide,
    index: number,
    revision: string,
    options?: WorkOptions,
  ) {
    return this.call<number[] | null>({
      op: "neuron_links",
      kind: head === "import" ? "import" : "xy",
      head,
      layer,
      side,
      index,
      revision,
    }, options);
  }
  async inspectImage<T>(kind: ModelKind, row: ModelInput, revision: string, options?: WorkOptions) {
    const result = await this.call<Prediction<T> & { activations: HeadLayers }>({
      op: "inspect",
      kind,
      rows: [row],
      revision,
    }, options);
    return kind === "import" ? normalizeImport(result) : result;
  }
  compareModels(kind: ModelKind, candidatePath: string, limit = 20, options?: WorkOptions) {
    return this.call<ModelCompareResult>({ op: "compare_models", kind, candidate_path: candidatePath, limit }, options);
  }
  neighbors(md5: string, query: NeighborQuery = {}, options?: WorkOptions) {
    return this.call<Availability & { results: { md5: string; sha256?: string | null; similarity: number }[] }>(
      { op: "neighbors", md5, model: "fusion", top_k: 8, ...query }, options,
    );
  }
  semanticSearch(query: SemanticQuery, options?: WorkOptions) {
    return this.call<SemanticSearchResult>({ op: "semantic_search", negative_weight: 0.5, top_k: 100, ...query }, options);
  }
  tasteVocabulary(concepts: [string, string][], options?: WorkOptions) {
    return this.call<Availability & { concepts: unknown[] }>({ op: "taste_vocabulary", concepts }, options);
  }
  discoverConcepts(params: DiscoveryQuery, options?: WorkOptions) {
    return this.call<ConceptDiscoveryResult>({ op: "discover_concepts", n_axes: 12, ...params }, options);
  }
  searchConceptAxis(params: AxisQuery, options?: WorkOptions) {
    return this.call<ConceptAxisSearchResult & { unknown_axis?: boolean }>(
      { op: "search_concept_axis", top_k: 24, ...params }, options,
    );
  }
  patchHeatmap(
    params: { head: PatchHeatmapResult["head"]; data: string; expected_revision?: string; subpixel?: 1 | 2 },
    options?: WorkOptions,
  ) {
    return this.call<PatchHeatmapResult>({ op: "patch_heatmap", ...params }, options);
  }
  predictXY(rows: ModelInput[], revision: string, options?: WorkOptions) {
    return this.predict("xy", rows, revision, options);
  }
  predictArenaInit(rows: ModelInput[], bootstrapPath?: string, options?: WorkOptions) {
    return this.call<Prediction<number>>({
      op: "predict_arena_init",
      rows,
      ...(bootstrapPath ? { bootstrap_path: bootstrapPath } : {}),
    }, options);
  }
  predictImport(rows: ModelInput[], revision: string, options?: WorkOptions) {
    return this.predict("import", rows, revision, options);
  }

  private async compatible(kind: ModelKind, model: ModelInfo, health: ScorerHealth) {
    const matches = (info: Partial<ModelInfo>) => kind === "xy"
      ? health.rating_revision === (info.rating_revision ?? model.revision)
      : health.revision === info.revision ||
        (!!info.checkpoint_sha256 && info.checkpoint_sha256 === health.python_checkpoint_sha256);
    if (kind === "import" && health.import_score_mode !== (model.import_mode ?? "classification")) return false;
    if (matches(model)) return true;
    const path = kind === "xy" ? this.scorer.checkpoint : this.scorer.importCheckpoint;
    if (!path || !/^[a-f0-9]{24}$/.test(model.revision)) return false;
    const asset = join(this.cwd, "rust-infer/dist/monlearner-head-import.safetensors");
    if (kind === "import" && !health.python_checkpoint_sha256 && !exists(asset)) return false;
    let pending = this.digests.get(model);
    if (!pending) {
      const python = join(this.cwd, ".venv/bin/python");
      const venv = exists(python);
      const args = ["-B", "-c", CHECKPOINT_DIGESTS, kind, path, model.revision, asset];
      const command = new Deno.Command(venv ? python : "uv", {
        cwd: this.cwd, args: venv ? args : ["run", "--locked", "--offline", "python", ...args],
        stdin: "null", stderr: "null", signal: AbortSignal.timeout(30_000),
      });
      pending = command.output().then(result =>
        result.success ? JSON.parse(new TextDecoder().decode(result.stdout)) : {}
      ).catch(() => ({}));
      this.digests.set(model, pending);
    }
    return matches(await pending);
  }

  private async scoreCached(kind: ModelKind, rows: ModelInput[], revision: string, signal?: AbortSignal) {
    const { scorerUrl, scorerTokenFile } = this.scorer;
    const lookups = rows.filter(row => !row.data);
    if (!scorerUrl || !lookups.length || this.closed) return;
    const model = (await this.info())[kind];
    if (!model || model.revision !== revision) return;
    const token = scorerTokenFile ? (await Deno.readTextFile(scorerTokenFile)).trim() : undefined;
    const headers = new Headers({ "Content-Type": "application/json" });
    if (token) headers.set("Authorization", `Bearer ${token}`);
    const send = async <T>(path: string, body?: string): Promise<T> => {
      const timeout = AbortSignal.timeout(body ? 10_000 : 2_000);
      const response = await fetch(scorerUrl + path, {
        method: body ? "POST" : "GET", headers, body, redirect: "error",
        signal: signal ? AbortSignal.any([signal, timeout]) : timeout,
      });
      if (!response.ok) {
        await response.body?.cancel();
        throw new Error("Scorer HTTP " + response.status);
      }
      return await response.json();
    };
    const health = await send<ScorerHealth>("/health");
    if (health.status !== "ok" || !health.revision || health.embedding_store === false) return;
    if (!await this.compatible(kind, model, health)) return;
    const limit = Math.min(health.cache_batch_limit ?? 512, 512);
    if (!Number.isInteger(limit) || limit < 1) return;
    const hits: Prediction<Point | number> = { values: {}, problem: null };
    for (let start = 0; start < lookups.length; start += limit) {
      const batch = lookups.slice(start, start + limit);
      const reply = await send<{ revision: string; results: ScorerItem[] }>(
        "/score-batch", JSON.stringify(batch.map(({ md5, sha256 }) => ({ md5, sha256 }))),
      );
      if (reply.revision !== health.revision || reply.results.length !== batch.length) return;
      for (const [i, item] of reply.results.entries()) {
        const { md5, sha256 } = batch[i];
        if (item.cache_miss || item.error || item.revision !== health.revision ||
          (item.md5 && item.md5 !== md5) || (sha256 && item.sha256 !== sha256)) continue;
        if (kind === "xy") {
          if (Math.abs(item.x) <= 10 && Math.abs(item.y) <= 10 && Number.isFinite(item.x) && Number.isFinite(item.y)) {
            hits.values[md5] = { x: Number(item.x.toFixed(2)), y: Number(item.y.toFixed(2)) };
          }
        } else if (item.import_score_mode === health.import_score_mode && Number.isFinite(item.import_score)) {
          const regression = item.import_score_mode === "regression";
          if (item.import_score < (regression ? -10 : 0) || item.import_score > (regression ? 10 : 1)) continue;
          hits.values[md5] = item.import_score;
          if (regression && item.import_std !== undefined && Number.isFinite(item.import_std) && item.import_std >= 0) {
            (hits.std ??= {})[md5] = item.import_std;
          }
          if (regression && item.rank !== undefined && Number.isFinite(item.rank) && Math.abs(item.rank) <= 10) {
            (hits.rank ??= {})[md5] = item.rank;
          }
          if (regression && item.rank_std !== undefined && Number.isFinite(item.rank_std) && item.rank_std >= 0) {
            (hits.rank_std ??= {})[md5] = item.rank_std;
          }
        }
      }
    }
    if (this.metadata?.[kind] === model && !this.closed) return hits;
  }

  private predict(kind: "xy", rows: ModelInput[], revision: string, options?: WorkOptions): Promise<Prediction<Point>>;
  private predict(kind: "import", rows: ModelInput[], revision: string, options?: WorkOptions): Promise<Prediction<number>>;
  private async predict(kind: ModelKind, rows: ModelInput[], revision: string, options?: WorkOptions) {
    options?.signal?.throwIfAborted();
    let hits: Prediction<Point | number> | undefined;
    if (this.scorer.scorerUrl) {
      try {
        hits = await this.scoreCached(kind, rows, revision, options?.signal);
      } catch {
        options?.signal?.throwIfAborted();
      }
    }
    const cached = hits?.values;
    const missing = cached ? rows.filter(row => !Object.hasOwn(cached, row.md5)) : rows;
    if (hits && !missing.length) return hits;
    const local = await this.call<Prediction<Point | number>>({ op: "predict", kind, rows: missing, revision }, options);
    if (kind === "import") normalizeImport(local);
    if (hits) {
      Object.assign(local.values, hits.values);
      if (hits.std) Object.assign(local.std ??= {}, hits.std);
      if (hits.rank) Object.assign(local.rank ??= {}, hits.rank);
      if (hits.rank_std) Object.assign(local.rank_std ??= {}, hits.rank_std);
    }
    return local;
  }
  similarity<T extends ModelInput>(
    kind: ModelKind,
    rows: T[],
    axis: "x" | "y" | "both" | null,
    minimum: number,
    page: number,
    gap: number,
    pageSize = 12,
  ) {
    return this.call<
      {
        covered: number;
        count: number;
        page: number;
        pages: number;
        pairs: {
          left: T;
          right: T;
          similarity?: number;
          bits?: number;
          gap?: number | null;
        }[];
        missing?: string[];
      }
    >({
      op: "similarity",
      kind,
      rows,
      axis,
      minimum,
      page_size: pageSize,
      page,
      gap,
    }, { background: true });
  }
}

export function base64(bytes: Uint8Array) {
  return Buffer.from(bytes).toString("base64");
}
