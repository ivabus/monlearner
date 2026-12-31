import type { TasteVocabularyResult } from "../client/contracts.d.ts";
import { type Annotation, newest } from "./annotation.ts";
import {
  boundedText,
  checksum,
  HttpError,
  identity,
  jpeg,
  json,
  parseChanges,
  type Point,
  type Rating,
  readJson,
  type Router,
} from "./http.ts";
import {
  activeXY, type DiscoveryResult, IMPORT_RANK_AXES, type Inference, type ModelInfo, type ModelInput,
  type Prediction, standaloneImport,
} from "./inference.ts";
import { type Monbooru, searchQuery, type Tag } from "./monbooru.ts";
import {
  type Candidate,
  candidate,
  guardedNdjson,
  guardSfwRoutes,
  importFrame,
  type Predictions,
  recommendationUpdates,
  routerSfw,
} from "./predict.ts";
import { coordinates, galleryName, type Recommendations } from "./recommendations.ts";
import { assertSfwAllowed, isGeneralRating, SFW_QUERY, withSfwQuery } from "./sfw.ts";

export { guardSfwRoutes, routerSfw } from "./predict.ts";

type MapPosition = Point & {
  xy_source?: "tags";
  import_score?: number;
  std?: number | null;
  rank?: number;
  rank_std?: number | null;
};

type MapRow = MapPosition & Candidate & {
  name?: string;
  label?: number | null;
  manual_rating?: Point;
};

export function snapshot(annotation: Annotation) {
  try {
    const ratings = newest(annotation.store.read()).filter((row) => row.image_id !== "local");
    return {
      ratings,
      gallery_count: ratings.length,
      warning: null as string | null,
    };
  } catch (error) {
    console.error("Не удалось прочитать ratings.csv", error);
    return {
      ratings: [] as Rating[],
      gallery_count: null,
      warning: "Не удалось прочитать ratings.csv.",
    };
  }
}

function publicRow<T extends Candidate>(row: T) {
  const { sha256: _, ...rest } = row;
  return rest;
}

export async function generalMatches(source: Monbooru, hashes: string[], signal: AbortSignal) {
  const rows = await source.matches(hashes, "md5", SFW_QUERY, signal);
  return rows.filter(row => !row.is_missing && isGeneralRating(row));
}

async function* galleryCandidates(
  source: Monbooru, signal: AbortSignal, sfw: boolean, selected?: string, onSkipped?: () => void,
) {
  const galleries = selected ? [selected] : source.galleries.length ? source.galleries : [source.gallery];
  const query = searchQuery(withSfwQuery("", sfw));
  for (const gallery of galleries) {
    try {
      for await (const row of source.scan(gallery, query, "asc", undefined, 200, signal)) {
        if (row.is_missing || !row.md5 || (sfw && !isGeneralRating(row))) continue;
        yield { row, md5: checksum(row.md5) };
      }
    } catch (error) {
      signal.throwIfAborted();
      if (!(error instanceof HttpError) || galleries.length === 1) throw error;
      if (error.code !== "invalid_gallery" && !(gallery === "streaming" && error.status === 404)) throw error;
      onSkipped?.();
    }
  }
}

async function generalCandidates(source: Monbooru, signal: AbortSignal) {
  const allowed = new Set<string>();
  for await (const { md5 } of galleryCandidates(source, signal, true)) allowed.add(md5);
  return [...allowed];
}

// Match the worker's MD5 order, with spare evidence for missing embeddings.
const CONCEPT_TAG_LIMIT = 2 * 6144;

// Keep the allowlist, naming evidence and links tied to the same gallery scan.
async function conceptCandidates(source: Monbooru, signal: AbortSignal, sfw: boolean, gallery?: string) {
  let complete = true;
  const rows = new Map<string, Candidate>();
  const evidence = new Map<string, Tag[]>();
  let cutoff: string | undefined;
  function trimEvidence() {
    if (evidence.size <= CONCEPT_TAG_LIMIT) return;
    const keys = [...evidence.keys()].sort();
    cutoff = keys[CONCEPT_TAG_LIMIT - 1];
    for (let i = CONCEPT_TAG_LIMIT; i < keys.length; i++) evidence.delete(keys[i]);
  }
  for await (const { row, md5 } of galleryCandidates(source, signal, sfw, gallery, () => { complete = false; })) {
    if (!rows.has(md5) || row.gallery === "default") rows.set(md5, candidate(row, md5));
    if (!gallery && row.tags?.length && (!cutoff || md5 <= cutoff)) {
      // Merge copies from both galleries. The cutoff can only decrease.
      const tags = evidence.get(md5) ?? [];
      for (const { category, name } of row.tags) tags.push({ category, name });
      evidence.set(md5, tags);
      if (evidence.size >= CONCEPT_TAG_LIMIT + 2048) trimEvidence();
    }
  }
  trimEvidence();
  const tags_by_md5 = Object.fromEntries(evidence);
  const artists_by_md5: Record<string, string[]> = {};
  for (const [md5, tags] of evidence) {
    for (const { category, name } of tags) {
      if (category !== "artist" || !name) continue;
      const artists = artists_by_md5[md5] ??= [];
      if (!artists.includes(name)) artists.push(name);
    }
  }
  function enrich<T extends { md5: string }>(hits: T[]) {
    return hits.flatMap(hit => {
      const md5 = hit.md5.toLowerCase();
      const row = rows.get(md5);
      if (!row) return sfw || gallery ? [] : [hit];
      const { image_id, gallery: name, sha256 } = row;
      return [{
        ...hit, md5, image_id, gallery: name,
        preview_url: name === "default" || name === "streaming"
          ? `/api/import-outliers/thumbnail/${image_id}/${md5}?gallery=${name}`
          : `/api/map/thumbnail/${image_id}/${md5}`,
        page: sha256 ? `${source.endpoint}/i/${sha256}` : null,
      }];
    });
  }
  return { rows, tags_by_md5, artists_by_md5, enrich, complete };
}

// Keep the prompt pairs aligned with semantic_search.DEFAULT_TASTE_CONCEPTS.
const TASTE_CONCEPTS: [string, string][] = [
  ["warm golden lighting", "cold blue lighting"],
  ["minimalist clean composition", "intricate dense detail"],
  ["soft painterly watercolor", "sharp digital cel shading"],
  ["muted pastel colors", "bold saturated colors"],
  ["dramatic high contrast", "soft even lighting"],
  ["close-up portrait", "wide panoramic scene"],
  ["symmetrical composition", "dynamic diagonal composition"],
  ["quiet still scene", "energetic motion"],
  ["natural landscape", "urban architecture"],
  ["realistic photograph", "stylized illustration"],
];

type TasteReply = Awaited<ReturnType<Inference["tasteVocabulary"]>> & { coverage?: number };

function tasteResult(result: TasteReply): TasteVocabularyResult {
  const { available, problem = null } = result;
  const count = (n: unknown) => typeof n === "number" && Number.isSafeInteger(n) && n >= 0 ? n : 0;
  const corr = (n: unknown) => typeof n === "number" && Number.isFinite(n) ? n : null;
  let coverage = 0;
  const concepts = available ? result.concepts.flatMap(value => {
    if (!value || typeof value !== "object") return [];
    const row = value as Record<string, unknown>;
    const { positive, negative } = row;
    if (typeof positive !== "string" || typeof negative !== "string") return [];
    // Older workers report only import Spearman and per-concept coverage.
    // Do not forward their top/bottom example hashes to the browser.
    const support = count(row.support ?? row.coverage);
    coverage = Math.max(coverage, support);
    return [{
      positive, negative, support, x_corr: corr(row.x_corr), y_corr: corr(row.y_corr),
      import_corr: corr(row.import_corr ?? row.spearman),
    }];
  }) : [];
  return { available, problem, coverage: available ? count(result.coverage ?? coverage) : 0, concepts };
}

export function registerMaps(
  router: Router,
  annotation: Annotation,
  recommendations: Recommendations,
  predictions: Predictions,
  isSfw: () => boolean = () => routerSfw.get(router)?.enabled() ?? false,
  sfwVersion: () => number = () => routerSfw.get(router)?.version() ?? 0,
  features: { disableTextSearch?: boolean; disableSimilarity?: boolean } = {},
) {
  const worker = predictions.worker;
  const guard = guardSfwRoutes(isSfw, sfwVersion);
  const filterCache = new Map<
    string,
    { at: number; rows: Map<string, Candidate> }
  >();

  // Keep only one completed scan. Monbooru wrappers are recreated per request.
  let discovery: { key: string; at: number; index: Awaited<ReturnType<typeof conceptCandidates>> } | undefined;
  let discoveryGeneration = 0;
  async function discoveryIndex(source: Monbooru, signal: AbortSignal, sfw: boolean, checkSfw: () => void) {
    signal.throwIfAborted();
    if (sfw) return await conceptCandidates(source, signal, true);
    if (!source.config.token) return;
    const key = JSON.stringify([
      source.url, source.endpoint, source.config.token, source.gallery, source.galleries, sfwVersion(),
    ]);
    if (discovery?.key === key && Date.now() - discovery.at < 30_000) return discovery.index;
    const generation = ++discoveryGeneration;
    const index = await conceptCandidates(source, signal, false);
    signal.throwIfAborted();
    checkSfw();
    if (index.complete && generation === discoveryGeneration) discovery = { key, at: Date.now(), index };
    return index;
  }

  router.post("/api/concepts/discover", guard(async ({ request }, sfw, checkSfw) => {
    const body = await readJson(request);
    checkSfw();
    const { n_axes = 12 } = body;
    if (typeof n_axes !== "number" || !Number.isSafeInteger(n_axes) || n_axes < 1) {
      throw new HttpError(400, "Проверьте модель, ось и число концептов.");
    }
    const defaultImport = body.axis === "import" || body.axis === "rank" ||
      (body.head === undefined && body.axis === undefined && !!standaloneImport(await worker.info()));
    checkSfw();
    const {
      head = defaultImport ? "import" : "xy",
      axis = head === "import" ? "import" : "x",
    } = body;
    if (
      (head !== "xy" && head !== "import") ||
      (axis !== "x" && axis !== "y" && axis !== "x-y" && axis !== "import" && axis !== "rank") ||
      (head === "import") !== (axis === "import" || axis === "rank")
    ) throw new HttpError(400, "Проверьте модель, ось и число концептов.");

    const { signal } = request;
    const source = recommendations.source();
    const index = await discoveryIndex(source, signal, sfw, checkSfw);
    checkSfw();
    const candidate_md5s = sfw && index ? [...index.rows.keys()] : undefined;
    if (candidate_md5s?.length === 0) {
      return json({
        available: false, problem: "Нет доступных изображений с рейтингом general.", head, axis,
        revision: null, analyzed: 0, global_r2: null, mean_grad_cosine: null, effective_rank: null,
        encoder_share: { dino: 0, siglip: 0 }, axes: [], blind_spots: [],
      } satisfies DiscoveryResult);
    }
    // On unrestricted requests extra gallery keys supplement local/checkpoint
    // keys. Only candidate_md5s is an allowlist.
    const params = {
      head, axis, n_axes, candidate_md5s, ratings_path: annotation.store?.csvPath,
      gallery_md5s: !sfw && index && index.rows.size > CONCEPT_TAG_LIMIT ? [...index.rows.keys()] : undefined,
      tags_by_md5: index?.tags_by_md5, artists_by_md5: index?.artists_by_md5,
    } as const;
    const result = await worker.discoverConcepts(params, { signal });
    if (!index) return json(result);
    return json({
      ...result,
      axes: result.axes.map(axis => ({
        ...axis,
        positive_exemplars: index.enrich(axis.positive_exemplars),
        negative_exemplars: index.enrich(axis.negative_exemplars),
      })),
      blind_spots: result.blind_spots.map(cluster => ({ ...cluster, exemplars: index.enrich(cluster.exemplars) })),
    });
  }));

  router.post("/api/concepts/search-axis", guard(async ({ request }, sfw, checkSfw) => {
    const { axis_id, direction = 1, gallery = "streaming", top_k = 24 } = await readJson(request);
    checkSfw();
    if (features.disableSimilarity) {
      return json({ error: "Поиск похожих отключён на сервере." }, 503);
    }
    const id = boundedText(axis_id, 256, "Идентификатор оси");
    if (!id || (direction !== 1 && direction !== -1) ||
      typeof top_k !== "number" || !Number.isSafeInteger(top_k) || top_k < 1) {
      throw new HttpError(400, "Проверьте ось, направление и число результатов.");
    }
    const { signal } = request;
    const index = await conceptCandidates(recommendations.source(), signal, sfw, galleryName(gallery));
    checkSfw();
    const result = await worker.searchConceptAxis({
      axis_id: id, direction, candidate_md5s: [...index.rows.keys()], top_k,
    }, { signal });
    if (result.unknown_axis || !result.available) {
      return json({ error: result.problem || "Ось концептов не найдена" }, 404);
    }
    return json({ ...result, results: index.enrich(result.results).slice(0, top_k) });
  }));

  router.get("/api/search/taste-vocabulary", guard(async ({ request }, sfw) => {
    if (features.disableTextSearch) {
      return json({ available: false, problem: "Текстовый поиск отключён на сервере.", coverage: 0, concepts: [] });
    }
    const { signal } = request;
    const candidates = sfw ? await generalCandidates(recommendations.source(), signal) : undefined;
    if (candidates?.length === 0) {
      return json({ available: true, problem: null, coverage: 0, concepts: [] });
    }
    let result: TasteReply;
    try {
      // The public tasteVocabulary wrapper only forwards concepts. Send the
      // allowlist through the same worker queue before aggregating in Python.
      result = candidates
        ? await worker["call"]<TasteReply>({
          op: "taste_vocabulary", concepts: TASTE_CONCEPTS, candidate_md5s: candidates,
        }, { signal })
        : await worker.tasteVocabulary(TASTE_CONCEPTS, { signal });
    } catch (error) {
      signal.throwIfAborted();
      if (!(error instanceof HttpError) || error.status === 403) throw error;
      result = { available: false, problem: error.message, concepts: [] };
    }
    return json(tasteResult(result));
  }));

  router.post("/api/search/semantic", guard(async ({ request }, sfw, checkSfw) => {
    const body = await readJson(request);
    checkSfw();
    const query = boundedText(body.query, 1024, "Поисковый запрос");
    const negative_query = boundedText(body.negative_query ?? "", 1024, "Исключающий запрос") || undefined;
    const negative_weight = body.negative_weight ?? 0.5;
    const top_k = body.top_k ?? 100;
    if (!query || typeof negative_weight !== "number" || !Number.isFinite(negative_weight) || negative_weight < 0 ||
      typeof top_k !== "number" || !Number.isSafeInteger(top_k) || top_k < 1 ||
      (body.candidate_md5s !== undefined && !Array.isArray(body.candidate_md5s))) {
      throw new HttpError(400, "Проверьте запрос, вес исключения и параметры поиска.");
    }
    if (features.disableTextSearch) {
      return json({
        available: false,
        problem: "Текстовый поиск отключён на сервере.",
        query,
        negative_query,
        scores: {},
        ranked: [],
        coverage: 0,
      });
    }
    const { signal } = request;
    let candidates = body.candidate_md5s?.map(checksum);
    if (sfw) {
      const source = recommendations.source();
      if (candidates) {
        const allowed = new Set<string>();
        for (const row of await generalMatches(source, candidates, signal)) {
          if (row.md5) allowed.add(row.md5.toLowerCase());
        }
        candidates = candidates.filter(md5 => allowed.has(md5));
      } else {
        candidates = await generalCandidates(source, signal);
      }
    }
    // An empty allowlist must never become an unrestricted cache search.
    const allowed = candidates && new Set<string>(candidates);
    if (allowed?.size === 0) {
      return json({ available: true, query, negative_query, scores: {}, ranked: [], coverage: 0 });
    }
    const result = await worker.semanticSearch({
      query, negative_query, negative_weight, top_k, candidate_md5s: allowed && [...allowed],
    }, { signal });
    if (!allowed) return json(result);
    const scores = Object.fromEntries(Object.entries(result.scores).filter(([md5]) => allowed.has(md5)));
    const ranked = result.ranked.filter(row => allowed.has(row.md5)).slice(0, top_k);
    return json({ ...result, scores, ranked, coverage: Object.keys(scores).length });
  }));

  async function manual(globalSfw: boolean, params = new URLSearchParams()) {
    const sfw = globalSfw || (!params.has("query") && params.get("sfw") === "1");
    const query = withSfwQuery(boundedText(
      params.get("query") ?? "",
      1024,
      "Запрос monbooru",
    ), sfw);
    const all = snapshot(annotation);
    if (!query || !all.ratings.length) return all;
    const source = annotation.source(),
      hashes = [...new Set(all.ratings.map(({ md5 }) => md5))].sort();
    const cacheKey = JSON.stringify([
      source.config.url,
      source.config.token,
      sfwVersion(),
      sfw,
      query,
      hashes,
    ]);
    let filtered = sfw ? undefined : filterCache.get(cacheKey);
    if (!filtered || Date.now() - filtered.at > 30_000) {
      const byMd5 = new Map<string, Candidate>();
      for (const row of await source.matches(hashes, "md5", query)) {
        if (row.is_missing || !row.md5 || (sfw && !isGeneralRating(row))) continue;
        const id = identity(row.id, row.md5);
        byMd5.set(id.md5, candidate(row, id.md5));
      }
      filtered = { at: Date.now(), rows: byMd5 };
      if (!sfw) {
        if (filterCache.size >= 6) filterCache.delete(filterCache.keys().next().value!);
        filterCache.set(cacheKey, filtered);
      }
    }
    const ratings = all.ratings.flatMap((row) => {
      const asset = filtered.rows.get(row.md5);
      return asset ? [{ ...row, sha256: asset.sha256 }] : [];
    });
    return { ...all, ratings, gallery_count: globalSfw ? ratings.length : all.gallery_count };
  }

  function stream<T extends { ratings: Candidate[] }>(
    data: T,
    model: ModelInfo | null,
    requestSignal: AbortSignal,
    checkSfw: () => void,
  ) {
    return guardedNdjson(async function* (signal) {
      yield { ...data, ratings: data.ratings.map(publicRow), kind: "map" };
      try {
        for await (
          const frame of recommendationUpdates(predictions, model, data.ratings, 4, signal, checkSfw)
        ) yield { ...frame, kind: "import" };
      } catch (error) {
        signal.throwIfAborted();
        checkSfw();
        console.error("Рекомендации для карты", error);
        yield {
          kind: "import-error",
          error: "Не удалось рассчитать рекомендации.",
        };
      }
    }, requestSignal, checkSfw);
  }

  router.get("/api/map", guard(async ({ url, request }, sfw, checkSfw) => {
    const data = await manual(sfw, url.searchParams);
    checkSfw();
    if (
      url.searchParams.get("stream") === "1" &&
      url.searchParams.get("colors") === "1"
    ) {
      return stream(data, (await worker.info()).import, request.signal, checkSfw);
    }
    return json({ ...data, ratings: data.ratings.map(publicRow) });
  }));

  router.post("/api/map/ratings", guard(async ({ request }, sfw, checkSfw) => {
    const changes = parseChanges((await readJson(request)).entries);
    if (sfw) await annotation.assertRatingTargetsVisible(changes, request.signal);
    checkSfw();
    annotation.store.update(ratings => annotation.store.change(ratings, changes));
    return json({ saved: changes.length });
  }));

  router.get("/api/map/import", guard(async ({ url, request }, sfw, checkSfw) => {
    const model = (await worker.info()).import;
    if (!model) return json(importFrame(null));
    checkSfw();
    const { ratings } = await manual(sfw, url.searchParams);
    const { values, problem, std, rank, rank_std } = await predictions.run("import", ratings, request.signal, model, checkSfw);
    return json(importFrame(model, values, problem, std, rank, rank_std));
  }));

  for (const collection of ["recommender", "default"]) {
    router.get(`/api/map/${collection}`, guard(async ({ url, request }, sfw, checkSfw) => {
      const query = boundedText(
        url.searchParams.get("query") ?? "",
        1024,
        "Запрос monbooru",
      );
      const source = recommendations.source();
      const models = await worker.info();
      const xy = activeXY(models), model = models.import, rankModel = standaloneImport(models);
      const colors = url.searchParams.get("colors") !== "0";
      checkSfw();
      type Row = Candidate & { label: number | null; tagged?: Point | null };
      async function* candidates(signal: AbortSignal): AsyncGenerator<Row> {
        if (collection === "default") {
          for await (const row of source.scan(
            "default", searchQuery(withSfwQuery(query, sfw), "type:image -mime:gif"), "asc", undefined, 200, signal,
          )) {
            checkSfw();
            if (row.is_missing || !row.md5 || (sfw && !isGeneralRating(row))) continue;
            const { md5 } = identity(row.id, row.md5);
            yield { ...candidate(row, md5), label: null, tagged: rankModel ? undefined : coordinates(row.tags) };
          }
        } else {
          // A cached training snapshot may contain rows that are no longer general.
          const training = await recommendations.trainingImages(query, sfw, false, sfw);
          for (const { image_id, md5, gallery, sha256, label } of training) {
            signal.throwIfAborted();
            checkSfw();
            yield { image_id, md5, gallery, sha256, label };
          }
        }
      }

      let stored = new Map<string, ReturnType<typeof annotation.store.read> extends Map<string, infer V> ? V : never>();
      try {
        stored = new Map([...annotation.store.read().values()].map(row => [row.md5, row]));
      } catch { /* Corrupt ratings.csv should not break non-manual map collections. */ }
      function project(rows: Row[], position: (row: Row) => MapPosition | undefined): MapRow[] {
        return rows.flatMap(row => {
          const point = position(row);
          if (!point) return [];
          const { tagged: _, ...candidate } = row;
          const manual = stored.get(candidate.md5);
          return [{
            ...candidate,
            ...point,
            name: `${candidate.gallery} #${candidate.image_id}`,
            ...(manual ? { manual_rating: { x: manual.x, y: manual.y } } : {}),
          }];
        });
      }
      function points(rows: Row[], scores: Record<string, Point> = {}) {
        return project(rows, ({ tagged, md5 }) => tagged ? { ...tagged, xy_source: "tags" } : scores[md5]);
      }
      function rankPoints(rows: Row[], result: Prediction<number>) {
        return project(rows, ({ md5 }) => {
          const score = result.values[md5], rank = result.rank?.[md5];
          if (score == null || rank == null) return;
          return {
            x: score, y: rank, import_score: score, rank,
            std: result.std?.[md5] ?? null, rank_std: result.rank_std?.[md5] ?? null,
          };
        });
      }
      async function* scoreBatches<T>(
        rows: Row[],
        predict: (inputs: ModelInput[]) => Promise<Prediction<T>>,
        signal: AbortSignal,
      ) {
        const order = new Map<Row, number>();
        const byMd5 = Map.groupBy(rows, (row, index) => {
          order.set(row, index);
          return row.md5;
        });
        for await (const result of predictions.batches(rows, predict, 4, signal, checkSfw)) {
          const scored = Object.keys(result.values).flatMap(md5 => byMd5.get(md5) ?? []);
          // A score can cover several non-adjacent rows. Keep the original page order.
          scored.sort((a, b) => order.get(a)! - order.get(b)!);
          yield { scored, result };
        }
      }
      function scoreFrame(result?: Prediction<number> | null) {
        return importFrame(model, result?.values, result?.problem, result?.std, result?.rank, result?.rank_std);
      }
      const meta = rankModel ? {
        axes: IMPORT_RANK_AXES,
        has_xy: false,
        has_rank: true,
      } : {
        axes: annotation.store.config.axes,
        model_axes: xy?.axes,
        has_xy: true,
      };
      const missingHead = "Чекпойнт модели X/Y отсутствует.";
      if (url.searchParams.get("stream") === "1") {
        return guardedNdjson(async function* (signal) {
          const ratings: MapRow[] | undefined = colors && !rankModel ? [] : undefined;
          let total = 0;
          let warning = xy || rankModel ? null : missingHead;
          const pageSize = collection === "recommender" ? 1024 : 200;
          const byPage = async function* () {
            let page: Row[] = [];
            for await (const row of candidates(signal)) {
              page.push(row);
              if (page.length < pageSize) continue;
              yield page;
              page = [];
            }
            if (page.length) yield page;
          };
          yield { kind: "map", ...meta, ratings: [], total, warning, loading: true };
          function frame(batch: MapRow[]) {
            ratings?.push(...batch);
            return { kind: "map-points", ratings: batch.map(publicRow), total, warning, loading: true };
          }
          try {
            for await (const page of byPage()) {
              total += page.length;
              if (rankModel) {
                for await (const { scored, result } of scoreBatches(
                  page, inputs => worker.predictImport(inputs, rankModel.revision, { background: true, signal }), signal,
                )) {
                  warning ??= result.problem;
                  const batch = rankPoints(scored, result);
                  if (batch.length) yield frame(batch);
                  if (colors && batch.length) {
                    yield { ...scoreFrame(result), kind: "import", pending: result.pending, total };
                  }
                }
                continue;
              }
              yield frame(points(page));
              if (!xy) continue;
              const missing = page.filter((row) => !row.tagged);
              for await (const { scored, result } of scoreBatches(
                missing, inputs => worker.predictXY(inputs, xy.revision, { background: true, signal }), signal,
              )) {
                warning ??= result.problem;
                const batch = points(scored, result.values);
                if (batch.length) yield frame(batch);
              }
            }
          } catch (error) {
            signal.throwIfAborted();
            checkSfw();
            if (error instanceof HttpError) warning = error.message;
            else {
              console.error("Загрузка карты", error);
              warning = "Не удалось загрузить все точки карты.";
            }
          }
          yield { kind: "map-points", ratings: [], total, warning, loading: false };
          if (colors && rankModel) yield { ...importFrame(rankModel, {}, warning), kind: "import", pending: 0, total };
          if (!ratings) return;
          try {
            for await (const result of recommendationUpdates(predictions, model, ratings, 4, signal, checkSfw)) {
              yield { ...result, kind: "import" };
            }
          } catch (error) {
            signal.throwIfAborted();
            checkSfw();
            console.error("Рекомендации для карты", error);
            yield { kind: "import-error", error: "Не удалось рассчитать рекомендации." };
          }
        }, request.signal, checkSfw);
      }
      const rows = await Array.fromAsync(candidates(request.signal));
      checkSfw();
      if (rankModel) {
        const scores = await predictions.run("import", rows, request.signal, rankModel, checkSfw);
        return json({
          ...meta,
          ratings: rankPoints(rows, scores).map(publicRow),
          total: rows.length,
          warning: scores.problem,
          recommendations: colors ? scoreFrame(scores) : null,
        });
      }
      const result = xy ? await predictions.run("xy", rows.filter((row) => !row.tagged), request.signal, xy, checkSfw) : {
        values: {},
        problem: missingHead,
      };
      const ratings = points(rows, result.values);
      const data = { ...meta, ratings, total: rows.length, warning: result.problem };
      if (!colors) {
        return json({
          ...data,
          ratings: ratings.map(publicRow),
          recommendations: null,
        });
      }
      const scores = model ? await predictions.run("import", ratings, request.signal, model, checkSfw) : null;
      return json({
        ...data,
        ratings: ratings.map(publicRow),
        recommendations: scoreFrame(scores),
      });
    }));
  }

  router.get("/api/outliers", guard(async ({ url, request }, sfw, checkSfw) => {
    const requested = url.searchParams.get("prediction_source") ?? url.searchParams.get("prediction") ?? "auto";
    if (requested !== "auto" && requested !== "final" && requested !== "oof") {
      throw new HttpError(400, "Выберите источник прогнозов: auto, final или oof.");
    }
    const model = (await worker.info()).xy;
    if (!model) throw new HttpError(409, "Чекпойнт модели X/Y отсутствует.");
    const mode = requested === "auto" ? (model.oof_available ? "oof" : "final") : requested;
    const revision = model.revision;
    checkSfw();
    const { ratings, ...data } = await manual(sfw);
    checkSfw();
    const result = mode === "oof"
      ? { values: await worker.oof(), problem: null }
      : await predictions.run("xy", ratings, request.signal, model, checkSfw);
    if ((await worker.info()).xy?.revision !== revision) {
      throw new HttpError(409, "Модель изменилась во время запроса — повторите запрос");
    }
    const ranked = ratings.flatMap((row) => {
      const prediction = result.values[row.md5];
      return prediction
        ? [{
          ...publicRow(row),
          prediction,
          distance: Math.hypot(row.x - prediction.x, row.y - prediction.y),
        }]
        : [];
    }).sort((a, b) => b.distance - a.distance);
    return json({
      ...data,
      ratings: ranked,
      axes: annotation.store.config.axes,
      model_axes: model.axes,
      encoder_name: model.encoder_name,
      image_size: model.image_size,
      model_revision: revision,
      total: ratings.length,
      skipped: ratings.length - ranked.length,
      problem: result.problem,
      prediction_source: mode,
      oof_available: model.oof_available,
    });
  }));

  router.get(
    "/api/map/:asset(thumbnail|image)/:image_id/:md5",
    async ({ params, request }) => {
      const { md5 } = identity(params.image_id, params.md5);
      const source = annotation.source();
      async function checkThumbnail() {
        const rows = await generalMatches(source, [md5], request.signal);
        assertSfwAllowed(rows.some(row => row.md5?.toLowerCase() === md5), true);
      }
      const checked = isSfw();
      if (checked) await checkThumbnail();
      const thumbnail = params.asset === "thumbnail";
      if (thumbnail) {
        const cached = await source.thumbnail(md5, request.signal);
        if (cached) {
          if (isSfw() && !checked) await checkThumbnail();
          return jpeg(cached, {
            "Cache-Control": "private, no-cache",
          });
        }
      }
      const file = await source.original(checksum(md5), undefined, undefined, request.signal);
      const preview = await worker.preview(file.bytes, thumbnail ? 240 : 1440, { signal: request.signal });
      assertSfwAllowed(isGeneralRating(file.row), isSfw());
      return jpeg(
        preview,
        thumbnail ? { "Cache-Control": "private, no-cache" } : { "X-Image-Page": file.page },
      );
    },
  );
}
