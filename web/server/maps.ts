import { type Annotation, newest } from "./annotation.ts";
import {
  boundedText,
  checksum,
  HttpError,
  identity,
  jpeg,
  json,
  ndjson,
  parseChanges,
  type Point,
  type Rating,
  readJson,
  type Router,
} from "./http.ts";
import type { ModelInfo } from "./inference.ts";
import { searchQuery } from "./monbooru.ts";
import {
  type Candidate,
  candidate,
  importFrame,
  type Predictions,
  recommendationUpdates,
} from "./predict.ts";
import { coordinates, type Recommendations } from "./recommendations.ts";

type MapRow = Point & Candidate & {
  name?: string;
  label?: number | null;
  xy_source?: "tags";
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

export function registerMaps(
  router: Router,
  annotation: Annotation,
  recommendations: Recommendations,
  predictions: Predictions,
) {
  const worker = predictions.worker;
  const filterCache = new Map<
    string,
    { at: number; rows: Map<string, Candidate> }
  >();

  async function manual(params: URLSearchParams) {
    const sfw = !params.has("query") && params.get("sfw") === "1";
    const query = boundedText(
      sfw ? "rating:general" : params.get("query") ?? "",
      1024,
      "Запрос monbooru",
    );
    const all = snapshot(annotation);
    if (!query || !all.ratings.length) return all;
    const source = annotation.source(),
      hashes = [...new Set(all.ratings.map(({ md5 }) => md5))].sort();
    const cacheKey = JSON.stringify([
      source.config.url,
      source.config.token,
      sfw,
      query,
      hashes,
    ]);
    let filtered = filterCache.get(cacheKey);
    if (!filtered || Date.now() - filtered.at > 30_000) {
      const byMd5 = new Map<string, Candidate>();
      for (const row of await source.matches(hashes, "md5", query)) {
        if (
          row.is_missing ||
          (sfw &&
            !row.tags?.some(({ category, name }) => category === "rating" && name === "general"))
        ) continue;
        const id = identity(row.id, row.md5);
        byMd5.set(id.md5, candidate(row, id.md5));
      }
      filtered = { at: Date.now(), rows: byMd5 };
      if (filterCache.size >= 6) {
        filterCache.delete(filterCache.keys().next().value!);
      }
      filterCache.set(cacheKey, filtered);
    }
    const ratings = all.ratings.flatMap((row) => {
      const asset = filtered.rows.get(row.md5);
      return asset ? [{ ...row, sha256: asset.sha256 }] : [];
    });
    return { ...all, ratings };
  }

  function stream<T extends { ratings: Candidate[] }>(
    data: T,
    model: ModelInfo | null,
    requestSignal: AbortSignal,
  ) {
    return ndjson(async function* (signal) {
      yield { ...data, ratings: data.ratings.map(publicRow), kind: "map" };
      try {
        for await (
          const frame of recommendationUpdates(predictions, model, data.ratings, 4, signal)
        ) yield { ...frame, kind: "import" };
      } catch (error) {
        signal.throwIfAborted();
        console.error("Рекомендации для карты", error);
        yield {
          kind: "import-error",
          error: "Не удалось рассчитать рекомендации.",
        };
      }
    }, requestSignal);
  }

  router.get("/api/map", async ({ url, request }) => {
    const data = await manual(url.searchParams);
    if (
      url.searchParams.get("stream") === "1" &&
      url.searchParams.get("colors") === "1"
    ) {
      return stream(data, (await worker.info()).import, request.signal);
    }
    return json({ ...data, ratings: data.ratings.map(publicRow) });
  });

  router.post("/api/map/ratings", async ({ request }) => {
    const changes = parseChanges((await readJson(request)).entries);
    annotation.store.update(ratings => annotation.store.change(ratings, changes));
    return json({ saved: changes.length });
  });

  router.get("/api/map/import", async ({ url, request }) => {
    const model = (await worker.info()).import;
    if (!model) return json(importFrame(null));
    const { ratings } = await manual(url.searchParams);
    const result = await predictions.run("import", ratings, request.signal, model);
    return json(importFrame(model, result.values, result.problem));
  });

  for (const collection of ["recommender", "default"]) {
    router.get(`/api/map/${collection}`, async ({ url, request }) => {
      const query = boundedText(
        url.searchParams.get("query") ?? "",
        1024,
        "Запрос monbooru",
      );
      const source = recommendations.source();
      const { xy, import: model } = await worker.info();
      type Row = Candidate & { label: number | null; tagged?: Point | null };
      async function* candidates(signal: AbortSignal): AsyncGenerator<Row> {
        if (collection === "default") {
          for await (const row of source.scan(
            "default", searchQuery(query, "type:image -mime:gif"), "asc", undefined, 200, signal,
          )) {
            if (row.is_missing) continue;
            const { md5 } = identity(row.id, row.md5);
            yield { ...candidate(row, md5), label: null, tagged: coordinates(row.tags) };
          }
        } else {
          for (const { image_id, md5, gallery, sha256, label } of await recommendations.trainingImages(query)) {
            signal.throwIfAborted();
            yield { image_id, md5, gallery, sha256, label };
          }
        }
      }

      let stored = new Map<string, ReturnType<typeof annotation.store.read> extends Map<string, infer V> ? V : never>();
      try {
        stored = new Map([...annotation.store.read().values()].map(row => [row.md5, row]));
      } catch { /* Corrupt ratings.csv should not break non-manual map collections. */ }
      function points(rows: Row[], scores: Record<string, Point> = {}): MapRow[] {
        return rows.flatMap(({ tagged, ...row }) => {
          const point = tagged ?? scores[row.md5];
          if (!point) return [];
          const manual = stored.get(row.md5);
          return [{
            ...row,
            ...point,
            name: `${row.gallery} #${row.image_id}`,
            ...(tagged ? { xy_source: "tags" } : {}),
            ...(manual ? { manual_rating: { x: manual.x, y: manual.y } } : {}),
          }];
        });
      }
      const meta = {
        axes: annotation.store.config.axes,
        model_axes: xy?.axes,
      };
      const missingHead = "Чекпойнт модели X/Y отсутствует.";
      if (url.searchParams.get("stream") === "1") {
        return ndjson(async function* (signal) {
          const ratings: MapRow[] = [];
          let total = 0;
          let warning = xy ? null : missingHead;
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
            ratings.push(...batch);
            return { kind: "map-points", ratings: batch.map(publicRow), total, warning, loading: true };
          }
          try {
            for await (const page of byPage()) {
              total += page.length;
              yield frame(points(page));
              if (!xy) continue;
              const missing = page.filter((row) => !row.tagged);
              for await (const result of predictions.batches(
                missing, (inputs) => worker.predictXY(inputs, xy.revision, { background: true, signal }), 4, signal,
              )) {
                warning ??= result.problem;
                const batch = points(missing, result.values);
                if (batch.length) yield frame(batch);
              }
            }
          } catch (error) {
            signal.throwIfAborted();
            if (error instanceof HttpError) warning = error.message;
            else {
              console.error("Загрузка карты", error);
              warning = "Не удалось загрузить все точки карты.";
            }
          }
          yield { kind: "map-points", ratings: [], total, warning, loading: false };
          if (url.searchParams.get("colors") === "0") return;
          try {
            for await (const result of recommendationUpdates(predictions, model, ratings, 4, signal)) {
              yield { ...result, kind: "import" };
            }
          } catch (error) {
            signal.throwIfAborted();
            console.error("Рекомендации для карты", error);
            yield { kind: "import-error", error: "Не удалось рассчитать рекомендации." };
          }
        }, request.signal);
      }
      const rows = await Array.fromAsync(candidates(request.signal));
      const result = xy ? await predictions.run("xy", rows.filter((row) => !row.tagged), request.signal, xy) : {
        values: {},
        problem: missingHead,
      };
      const ratings = points(rows, result.values);
      const data = { ...meta, ratings, total: rows.length, warning: result.problem };
      if (url.searchParams.get("colors") === "0") {
        return json({
          ...data,
          ratings: ratings.map(publicRow),
          recommendations: null,
        });
      }
      const scores = model ? await predictions.run("import", ratings, request.signal, model) : null;
      return json({
        ...data,
        ratings: ratings.map(publicRow),
        recommendations: importFrame(model, scores?.values, scores?.problem),
      });
    });
  }

  router.get("/api/outliers", async ({ url, request }) => {
    const mode = url.searchParams.get("prediction") ?? "final";
    if (mode !== "final" && mode !== "oof") {
      throw new HttpError(400, "Выберите источник прогнозов: final или oof.");
    }
    const model = (await worker.info()).xy;
    if (!model) throw new HttpError(409, "Чекпойнт модели X/Y отсутствует.");
    const { ratings, ...data } = snapshot(annotation);
    const result = mode === "oof"
      ? { values: await worker.oof(), problem: null }
      : await predictions.run("xy", ratings, request.signal, model);
    const ranked = ratings.flatMap((row) => {
      const prediction = result.values[row.md5];
      return prediction
        ? [{
          ...row,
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
      model_revision: model.revision,
      total: ratings.length,
      skipped: ratings.length - ranked.length,
      problem: result.problem,
      prediction_source: mode,
      oof_available: model.oof_available,
    });
  });

  router.get(
    "/api/map/:asset(thumbnail|image)/:image_id/:md5",
    async ({ params, request }) => {
      const { md5 } = identity(params.image_id, params.md5);
      const source = annotation.source();
      const thumbnail = params.asset === "thumbnail";
      if (thumbnail) {
        const cached = await source.thumbnail(md5, request.signal);
        if (cached) {
          return jpeg(cached, {
            "Cache-Control": "private, max-age=3600",
          });
        }
      }
      const file = await source.original(checksum(md5), undefined, undefined, request.signal);
      return jpeg(
        await worker.preview(file.bytes, thumbnail ? 240 : 1440, { signal: request.signal }),
        thumbnail ? { "Cache-Control": "private, max-age=3600" } : { "X-Image-Page": file.page },
      );
    },
  );
}
