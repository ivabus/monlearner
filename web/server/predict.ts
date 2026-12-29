import { type Context, HttpError, type Point, type Router } from "./http.ts";
import { base64, hasPrediction, type Inference, type ModelInfo, type ModelInput, type Prediction } from "./inference.ts";
import type { ImageRow, Monbooru } from "./monbooru.ts";
import type { SfwState } from "./sfw.ts";

// registerModels receives the global state. Resolve it at request time because
// the map routes can be registered first on the same router.
export const routerSfw = new WeakMap<Router, SfwState>();

type SfwHandler = (context: Context, sfw: boolean, checkSfw: () => void) => Promise<Response>;

export function captureSfw(isSfw: () => boolean, sfwVersion: () => number) {
  const sfw = isSfw(), version = sfwVersion();
  function checkSfw() {
    if (isSfw() !== sfw || sfwVersion() !== version) {
      throw new HttpError(403, "Режим SFW изменился во время запроса — повторите запрос");
    }
  }
  return { sfw, checkSfw };
}

export function guardSfwRoutes(isSfw: () => boolean, sfwVersion: () => number) {
  return (handler: SfwHandler) => async (context: Context) => {
    const { sfw, checkSfw } = captureSfw(isSfw, sfwVersion);
    try {
      return await handler(context, sfw, checkSfw);
    } finally {
      checkSfw();
    }
  };
}

// The route guard finishes when the Response is created. Check each lazy pull
// outside the generators' recoverable prediction and gallery error handlers.
export function guardedNdjson(
  frames: (signal: AbortSignal) => AsyncIterable<unknown>,
  requestSignal: AbortSignal,
  checkSfw: () => void,
) {
  const abort = new AbortController();
  const signal = AbortSignal.any([requestSignal, abort.signal]);
  const iterator = frames(signal)[Symbol.asyncIterator]();
  const encoder = new TextEncoder();
  let onAbort: () => void;
  async function stop() {
    if (abort.signal.aborted) return;
    requestSignal.removeEventListener("abort", onAbort);
    abort.abort();
    await iterator.return?.();
  }
  // Never queue a checked frame for a future read under a different SFW mode.
  const body = new ReadableStream<Uint8Array>({
    start(controller) {
      // Between pulls the generator is suspended at yield and cannot observe the signal.
      onAbort = () => {
        controller.close();
        void stop().catch(() => { /* The client disconnected. */ });
      };
      if (requestSignal.aborted) onAbort();
      else requestSignal.addEventListener("abort", onAbort, { once: true });
    },
    async pull(controller) {
      try {
        checkSfw();
        const { done, value } = await iterator.next();
        if (abort.signal.aborted) return;
        checkSfw();
        if (done) {
          requestSignal.removeEventListener("abort", onAbort);
          controller.close();
        } else controller.enqueue(encoder.encode(JSON.stringify(value) + "\n"));
      } catch (error) {
        if (!abort.signal.aborted) {
          controller.error(error);
          await stop();
        }
      }
    },
    cancel: stop,
  }, { highWaterMark: 0 });
  return new Response(body, { headers: { "content-type": "application/x-ndjson" } });
}

export interface Candidate {
  image_id: string;
  md5: string;
  gallery?: string;
  sha256?: string;
}
export function candidate(row: ImageRow, md5: string): Candidate {
  return {
    image_id: String(row.id),
    md5,
    gallery: row.gallery,
    sha256: row.sha256,
  };
}

type Batch<T> = Prediction<T> & { pending: number; total: number };

function mergePrediction<T>(target: Prediction<T>, batch: Prediction<T>) {
  Object.assign(target.values, batch.values);
  if (batch.std) Object.assign(target.std ??= {}, batch.std);
  if (batch.rank) Object.assign(target.rank ??= {}, batch.rank);
  if (batch.rank_std) Object.assign(target.rank_std ??= {}, batch.rank_std);
  target.problem ??= batch.problem;
}

export class Predictions {
  constructor(
    readonly worker: Inference,
    private source: () => Monbooru,
    private annotation: () => Monbooru,
  ) {}

  run(kind: "xy", rows: Candidate[], signal?: AbortSignal, model?: ModelInfo, checkSfw?: () => void): Promise<Prediction<Point>>;
  run(kind: "import", rows: Candidate[], signal?: AbortSignal, model?: ModelInfo, checkSfw?: () => void): Promise<Prediction<number>>;
  async run(
    kind: "xy" | "import",
    rows: Candidate[],
    signal?: AbortSignal,
    model?: ModelInfo,
    checkSfw?: () => void,
  ): Promise<Prediction<Point | number>> {
    const result: Prediction<Point | number> = { values: Object.create(null), problem: null };
    const run = kind === "xy"
      ? this.worker.predictXY.bind(this.worker)
      : this.worker.predictImport.bind(this.worker);
    const revision = (model ?? (await this.worker.info())[kind])?.revision;
    if (!revision) return { values: result.values, problem: "Чекпойнт модели отсутствует." };
    for await (
      const batch of this.batches<Point | number>(
        rows,
        (inputs) => run(inputs, revision, { background: true, signal }),
        4,
        signal,
        checkSfw,
      )
    ) {
      mergePrediction(result, batch);
    }
    return result;
  }

  async *batches<T>(
    rows: Candidate[],
    predict: (inputs: ModelInput[]) => Promise<Prediction<T>>,
    batchSize = 4,
    signal?: AbortSignal,
    checkSfw?: () => void,
  ): AsyncGenerator<Batch<T>> {
    signal?.throwIfAborted();
    if (!rows.length) return;
    const source = rows.some(({ gallery }) => gallery) ? this.source() : this.annotation();
    const groups = Map.groupBy(rows, ({ md5 }) => md5);
    const resolved = [...groups.values()].map((options) =>
      options.find(({ sha256 }) => sha256) ?? options[0]
    );
    const inputs = resolved.map(({ md5, sha256 }) => ({ md5, sha256 }));
    const total = inputs.length;
    const pending: ModelInput[] = [];
    let problem: string | null = null;
    for (let start = 0; start < inputs.length; start += 1024) {
      signal?.throwIfAborted();
      checkSfw?.();
      const group = inputs.slice(start, start + 1024);
      const cached = await predict(group);
      checkSfw?.();
      problem ??= cached.problem;
      const misses = group.filter(({ md5 }) => !hasPrediction(cached, md5));
      const unresolved = misses.filter(({ sha256 }) => !sha256);
      // Predictions and normalized features are keyed by MD5. Only the runtime
      // feature store needs SHA-256; don't query the gallery for a cache hit.
      if (source.config.token && unresolved.length) {
        let matches: ImageRow[] = [];
        try {
          matches = await source.matches(unresolved.map(({ md5 }) => md5), "md5", "", signal);
        } catch (error) {
          if (!(error instanceof HttpError)) throw error;
        }
        checkSfw?.();
        const hashes = new Map(matches.filter(row => !row.is_missing && row.sha256)
          .map(row => [row.md5?.toLowerCase(), row.sha256]));
        const retry: ModelInput[] = [];
        for (const input of unresolved) {
          const sha256 = hashes.get(input.md5);
          if (sha256) {
            input.sha256 = sha256;
            retry.push(input);
          }
        }
        if (retry.length) {
          const runtime = await predict(retry);
          checkSfw?.();
          mergePrediction(cached, runtime);
          problem ??= runtime.problem;
        }
      }
      pending.push(...misses.filter(({ md5 }) => !hasPrediction(cached, md5)));
      yield { ...cached, pending: pending.length + total - start - group.length, total, problem };
    }
    for (let start = 0; start < pending.length; start += batchSize) {
      signal?.throwIfAborted();
      checkSfw?.();
      const remaining = pending.slice(start, start + batchSize);
      const batch = await Promise.all(
        remaining.map(async (input): Promise<ModelInput | null> => {
          let failure: string | undefined;
          for (const row of groups.get(input.md5)!) {
            checkSfw?.();
            try {
              const file = await source.original(
                input.md5,
                row.gallery,
                row.gallery ? row.image_id : undefined,
                signal,
              );
              return { ...input, data: base64(file.bytes) };
            } catch (error) {
              if (!(error instanceof HttpError)) throw error;
              failure ??= error.message;
            }
          }
          problem ??= failure ?? null;
          return null;
        }),
      );
      checkSfw?.();
      const available = batch.filter((row): row is ModelInput => row !== null);
      const result = available.length ? await predict(available) : { values: {}, problem };
      checkSfw?.();
      problem ??= result.problem;
      yield {
        ...result,
        problem,
        pending: pending.length - start - remaining.length,
        total,
      };
    }
  }
}

function importThreshold(model: ModelInfo) {
  const defaultThreshold = model.import_mode === "regression" ? 0 : 0.5;
  return model.threshold ?? defaultThreshold;
}

export function importCategory(score: number, model: ModelInfo) {
  const band = model.uncertainty;
  return band && band[0] <= score && score <= band[1]
    ? "uncertain"
    : score >= importThreshold(model)
    ? "recommended"
    : "rejected";
}

export function importFrame(
  model: ModelInfo | null,
  scores: Record<string, number> = {},
  problem: string | null = null,
  std?: Record<string, number>,
  rank?: Record<string, number>,
  rankStd?: Record<string, number>,
): {
  available: boolean;
  model_revision: string;
  mode?: ModelInfo["import_mode"];
  has_xy?: boolean;
  has_rank?: boolean;
  score_range?: [number, number];
  predictions: Record<string, { score: number; std?: number; rank?: number; rank_std?: number; category: string }>;
  threshold?: number | null;
  uncertainty?: [number, number] | null;
  problem?: string | null;
} {
  if (!model) return { available: false, model_revision: "", predictions: {} };
  return {
    available: true,
    model_revision: model.revision,
    mode: model.import_mode ?? "classification",
    has_xy: model.has_xy,
    ...(model.has_rank ? { has_rank: true } : {}),
    score_range: model.score_range ?? (model.import_mode === "regression" ? [-10, 10] : [0, 1]),
    threshold: importThreshold(model),
    uncertainty: model.uncertainty,
    problem,
    predictions: Object.fromEntries(
      Object.entries(scores).map((
        [md5, score],
      ) => [md5, {
        score,
        category: importCategory(score, model),
        ...(std?.[md5] != null && { std: std[md5] }),
        ...(rank?.[md5] != null && { rank: rank[md5] }),
        ...(rankStd?.[md5] != null && { rank_std: rankStd[md5] }),
      }]),
    ),
  };
}

export async function* recommendationUpdates(
  predictions: Predictions,
  model: ModelInfo | null,
  rows: Candidate[],
  batchSize = 4,
  signal?: AbortSignal,
  checkSfw?: () => void,
) {
  checkSfw?.();
  if (!model) {
    yield importFrame(null);
    return;
  }
  const total = new Set(rows.map(({ md5 }) => md5)).size;
  yield { ...importFrame(model), pending: total, total };
  for await (
    const batch of predictions.batches(
      rows,
      (inputs) => predictions.worker.predictImport(inputs, model.revision, { background: true, signal }),
      batchSize,
      signal,
      checkSfw,
    )
  ) {
    checkSfw?.();
    yield {
      ...importFrame(model, batch.values, batch.problem, batch.std, batch.rank, batch.rank_std),
      pending: batch.pending,
      total,
    };
  }
}
