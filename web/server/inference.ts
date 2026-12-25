import { Buffer } from "node:buffer";
import { join } from "node:path";
import type { HeadLayers, ImportMode, InferenceHead, ModelWeights, NeuronSide } from "../client/contracts.d.ts";
import { HttpError, type Point } from "./http.ts";
import { exists } from "./storage.ts";

export type ModelKind = "xy" | "import";
export interface ModelInfo {
  revision: string;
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
  score_range?: [number, number];
  elo_scale?: { center: number; std: number; sigma_span?: number } | null;
  import_regressor?: { members: number; hidden_widths: number[]; pairwise_weight?: number | null } | null;
  import_architecture?: string | null;
  import_calibrated?: boolean;
  import_routing?: { cluster_count: number; neighbors: number } | null;
  import_stack?: { signal_source: "mixture" | "experts"; use_context: boolean; hidden_widths?: number[] } | null;
  import_expert_widths?: number[] | null;
  import_ensemble?: { members: number; hidden_widths: number[]; platt?: boolean } | null;
  uncertainty: [number, number] | null;
  validation_report_sha256?: string | null;
}
type ModelSet = Record<ModelKind, ModelInfo | null>;
type Outcome = "loaded" | "current" | "missing" | "failed";
type SmokeResults = Partial<Record<ModelKind, { ok: boolean; error?: string; sample_output?: unknown }>>;
export interface ModelInput {
  md5: string;
  sha256?: string;
  data?: string;
}
interface Prediction<T> {
  values: Record<string, T>;
  problem: string | null;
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
  private process?: Deno.ChildProcess;
  private writer?: WritableStreamDefaultWriter<Uint8Array>;
  private reader?: ReadableStreamDefaultReader<string>;
  private buffered = "";
  private foreground: QueuedCall[] = [];
  private background: QueuedCall[] = [];
  private running = false;
  private closed = false;
  private timings = new Map<string, { wait: number; work: number }[]>();
  private metadata?: ModelSet;
  private pendingInfo?: Promise<ModelSet>;
  private activatedAt: Record<ModelKind, string> = { xy: "", import: "" };

  constructor(private readonly cwd: string, private args: string[]) {}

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
    this.process = new Deno.Command(program, {
      args,
      cwd: this.cwd,
      stdin: "piped",
      stdout: "piped",
      stderr: "inherit",
    }).spawn();
    this.writer = this.process.stdin.getWriter();
    this.reader = this.process.stdout.pipeThrough(new TextDecoderStream())
      .getReader();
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
    void this.writer?.abort().catch(() => {});
    void this.reader?.cancel().catch(() => {});
    this.process = undefined;
    this.metadata = undefined;
    this.activatedAt = { xy: "", import: "" };
    this.pendingInfo = undefined;
    this.buffered = "";
  }

  private pump() {
    if (this.running || this.closed) return;
    const queued = this.foreground.shift() ?? this.background.shift();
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
      const model = result.info[kind];
      if (smoke?.ok === false || (outcome === "loaded" && result.smoke !== undefined && smoke?.ok !== true)) {
        // Never publish a new revision that failed its smoke test.
        if (model?.revision !== this.metadata?.[kind]?.revision) result.info[kind] = null;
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
  inspectImage<T>(kind: ModelKind, row: ModelInput, revision: string, options?: WorkOptions) {
    return this.call<Prediction<T> & { activations: HeadLayers }>({
      op: "inspect",
      kind,
      rows: [row],
      revision,
    }, options);
  }
  predictXY(rows: ModelInput[], revision: string, options?: WorkOptions) {
    return this.call<Prediction<Point>>({
      op: "predict",
      kind: "xy",
      rows,
      revision,
    }, options);
  }
  predictArenaInit(rows: ModelInput[], bootstrapPath?: string, options?: WorkOptions) {
    return this.call<Prediction<number>>({
      op: "predict_arena_init",
      rows,
      ...(bootstrapPath ? { bootstrap_path: bootstrapPath } : {}),
    }, options);
  }
  predictImport(rows: ModelInput[], revision: string, options?: WorkOptions) {
    return this.call<Prediction<number>>({
      op: "predict",
      kind: "import",
      rows,
      revision,
    }, options);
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
