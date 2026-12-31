import type { HeadLayers, HeatmapHead } from "../client/contracts.d.ts";
import {
  boundedText,
  checksum,
  digest,
  HttpError,
  identity,
  json,
  MAX_BYTES,
  readBytes,
  readJson,
  type Point,
  type Router,
} from "./http.ts";
import { activeXY, base64, IMPORT_RANK_AXES, type Inference, type ModelInput, type ModelKind, standaloneImport } from "./inference.ts";
import { generalMatches, guardSfwRoutes, routerSfw } from "./maps.ts";
import { type ImageRow, type Monbooru, searchQuery } from "./monbooru.ts";
import { importCategory } from "./predict.ts";
import { assertSfwAllowed, isGeneralRating, type SfwState } from "./sfw.ts";
import { exists } from "./storage.ts";

const MD5 = /^(?:(?:md5|hash):\s*)?("?)([a-f0-9]{32})\1$/i;
const IMAGE_ID = /^(?:id:\s*)?([1-9]\d{0,18})$/i;
const XY_AXES = { x: "X", y: "Y" };

function imageDigests(bytes: Uint8Array) {
  return { md5: digest(bytes), sha256: digest(bytes, "sha256") };
}

function verifyGalleryOriginal(bytes: Uint8Array, row: ImageRow, expectedMd5?: string) {
  const hashes = imageDigests(bytes);
  if (
    (expectedMd5 && hashes.md5 !== expectedMd5) ||
    (row.md5 && hashes.md5 !== row.md5.toLowerCase()) ||
    (row.sha256 && hashes.sha256 !== row.sha256.toLowerCase())
  ) {
    throw new HttpError(409, "Хеш оригинала отличается от записи в Monbooru.");
  }
  return hashes;
}

async function verifyGeneralUpload(
  source: Monbooru,
  { md5, sha256 }: ReturnType<typeof imageDigests>,
  signal: AbortSignal,
) {
  if (source.config.token) {
    try {
      const rows = await generalMatches(source, [md5], signal);
      if (rows.some(row => row.md5?.toLowerCase() === md5 &&
        (!row.sha256 || row.sha256.toLowerCase() === sha256))) return;
    } catch {
      signal.throwIfAborted();
      // An unavailable gallery cannot establish a general rating.
    }
  }
  throw new HttpError(403, "В режиме SFW локальная загрузка разрешена только для проверенных general-изображений");
}

// A local image can exceed the standard 1 MiB JSON limit. Allow the same
// decoded file size as /api/inference/file, plus base64 and JSON overhead.
const HEATMAP_BODY_LIMIT = 4 * Math.ceil(MAX_BYTES / 3) + 4096;

export function registerModels(
  router: Router,
  model: Inference,
  source: () => Monbooru,
  annotationSource: () => Monbooru,
  sfw?: SfwState,
  candidates?: Record<ModelKind, string>,
  features: { disableTextSearch?: boolean; disableSimilarity?: boolean } = {},
) {
  if (sfw) routerSfw.set(router, sfw);
  const guardFor = (getSource: () => Monbooru) =>
    guardSfwRoutes(() => sfw?.enabled() ?? getSource().sfw, () => sfw?.version() ?? 0);
  const guard = guardFor(source);
  const guardGallery = guardFor(annotationSource);

  async function predictionModels(checkSfw: () => void) {
    const models = await model.info();
    checkSfw();
    const xy = activeXY(models), recommender = models.import;
    const metadata = xy ?? standaloneImport(models);
    if (!metadata) throw new HttpError(409, "Чекпойнт модели X/Y отсутствует.");
    return { xy, recommender, metadata };
  }

  async function predictImage(
    bytes: Uint8Array,
    image: { md5: string; sha256: string; name: string; page: string | null; gallery?: string; image_id?: string },
    { xy, recommender, metadata }: Awaited<ReturnType<typeof predictionModels>>,
    signal: AbortSignal,
  ) {
    const { md5, sha256, name, page } = image;
    let encoded: string | undefined;
    const withData = (): ModelInput => ({ md5, sha256, data: encoded ??= base64(bytes) });
    let point: { x: number | null; y: number | null } = { x: null, y: null };
    let activations: HeadLayers = {};
    if (xy) {
      let result = await model.inspectImage<Point>("xy", { md5, sha256 }, xy.revision, { signal });
      if (!result.values[md5]) {
        result = await model.inspectImage<Point>("xy", withData(), xy.revision, { signal });
      }
      const prediction = result.values[md5];
      if (!prediction) throw new HttpError(422, result.problem ?? "Не удалось рассчитать прогноз.");
      point = prediction;
      activations = result.activations;
    }

    const preview = await model.previewBase64(bytes, 1440, { signal });
    let recommendation = null, recommendation_error: string | null = null;
    if (recommender) {
      try {
        let trace = await model.inspectImage<number>("import", { md5, sha256 }, recommender.revision, { signal });
        if (trace.values[md5] === undefined && !trace.problem) {
          trace = await model.inspectImage<number>("import", withData(), recommender.revision, { signal });
        }
        const { values, problem } = trace;
        const score = values[md5];
        if (score !== undefined) {
          // The activation trace can use a scalar-only forward pass. Ask the
          // regressor for member dispersion using the already cached features.
          let std = trace.std?.[md5];
          let rank = trace.rank?.[md5];
          let rank_std = trace.rank_std?.[md5];
          if (recommender.import_mode === "regression" &&
            (std == null || (recommender.has_rank && (rank == null || rank_std == null)))) {
            try {
              const prediction = await model.predictImport([{ md5, sha256 }], recommender.revision, { signal });
              std ??= prediction.std?.[md5];
              rank ??= prediction.rank?.[md5];
              rank_std ??= prediction.rank_std?.[md5];
            } catch (error) {
              signal.throwIfAborted();
              if (!(error instanceof HttpError) || error.status === 409) throw error;
            }
          }
          recommendation = {
            score,
            std,
            ...(rank !== undefined ? { rank } : {}),
            ...(rank_std !== undefined ? { rank_std } : {}),
            mode: recommender.import_mode ?? "classification",
            calibrated: recommender.import_calibrated === true,
            threshold: recommender.threshold,
            uncertainty_band: recommender.uncertainty,
            has_xy: !!xy,
            has_rank: recommender.has_rank === true,
            category: importCategory(score, recommender),
            revision: recommender.revision,
            import_trained_at: recommender.trained_at ?? null,
            import_activated_at: recommender.activated_at ?? null,
            import_architecture: recommender.import_architecture ?? null,
          };
          activations.import = trace.activations.import;
        } else recommendation_error = problem ?? "Не удалось рассчитать рекомендацию к импорту.";
      } catch (error) {
        signal.throwIfAborted();
        if (!(error instanceof HttpError)) throw error;
        if (!xy) throw error;
        recommendation_error = error.message;
      }
    }
    if (!xy && !recommendation) {
      throw new HttpError(422, recommendation_error ?? "Не удалось рассчитать рекомендацию к импорту.");
    }
    return json({
      ...point,
      md5,
      gallery: image.gallery,
      image_id: image.image_id,
      preview,
      name,
      page,
      axes: xy ? (xy.axes ?? XY_AXES) : IMPORT_RANK_AXES,
      encoder_name: metadata.encoder_name,
      image_size: metadata.image_size,
      model_revision: metadata.revision,
      has_xy: !!xy,
      has_rank: recommender?.has_rank === true,
      import_score: recommendation?.score ?? null,
      import_std: recommendation?.std ?? null,
      rank: recommendation?.rank ?? null,
      std: recommendation?.std ?? null,
      rank_std: recommendation?.rank_std ?? null,
      threshold: recommender?.threshold ?? null,
      uncertainty_band: recommender?.uncertainty ?? null,
      recommendation,
      recommendation_error,
      activations,
    });
  }

  router.get("/api/config", async () => {
    const models = await model.info(), monbooru = source();
    const xy = activeXY(models), recommender = models.import;
    const metadata = xy ?? standaloneImport(models);
    const has_xy = metadata ? !!xy : models.xy?.has_xy;
    return json({
      axes: xy?.axes ?? (has_xy === false ? IMPORT_RANK_AXES : XY_AXES),
      has_xy,
      has_rank: recommender?.has_rank === true,
      text_search_enabled: !features.disableTextSearch,
      similarity_enabled: !features.disableSimilarity,
      sfw: sfw?.enabled() ?? monbooru.sfw,
      sfw_version: sfw?.version() ?? 0,
      sfw_epoch: sfw?.epoch() ?? "",
      monbooru: !!monbooru.config.token,
      query: monbooru.config.query,
      image_size: metadata?.image_size ?? 0,
      encoder_name: metadata?.encoder_name ?? "",
      model_revision: metadata?.revision ?? "",
      active_import: recommender ? {
        mode: recommender.import_mode ?? "classification",
        revision: recommender.revision,
        trained_at: recommender.trained_at ?? null,
        activated_at: recommender.activated_at ?? null,
        architecture: recommender.import_architecture ?? null,
        has_xy: has_xy ?? recommender.has_xy,
        has_rank: recommender.has_rank === true,
      } : null,
      active_xy: xy ? {
        revision: xy.revision,
        trained_at: xy.trained_at ?? null,
        activated_at: xy.activated_at ?? null,
      } : null,
    });
  });
  router.get("/api/models/compare", async ({ url, request }) => {
    const kind = url.searchParams.get("kind");
    if (kind !== "xy" && kind !== "import") throw new HttpError(400, "Укажите kind: xy или import.");
    const path = candidates?.[kind];
    if (!path || !exists(path)) {
      return json({
        kind, available: false, problem: "Нет обученного чекпойнта для сравнения.",
        active_revision: model.cachedInfo()?.[kind]?.revision ?? null, candidate_revision: null,
        compared: 0, active_metrics: {}, candidate_metrics: {}, delta_metrics: {}, top_movers: [], top_flips: [],
      });
    }
    const startedSfw = { enabled: sfw?.enabled() ?? source().sfw, version: sfw?.version() ?? 0 };
    const result = await model.compareModels(kind, path, 20, { signal: request.signal });
    const monbooru = source();
    const flips = result.top_flips ?? [];
    if (!(sfw?.enabled() ?? monbooru.sfw)) {
      if (startedSfw.enabled || startedSfw.version !== (sfw?.version() ?? 0)) {
        throw new HttpError(403, "Режим SFW изменился во время запроса — повторите запрос");
      }
      return json({ ...result, top_flips: flips });
    }
    const hashes = [...new Set([...result.top_movers, ...flips].map(row => checksum(row.md5)))];
    const allowed = hashes.length && monbooru.config.token ? await generalMatches(monbooru, hashes, request.signal) : [];
    const visible = (mover: typeof result.top_movers[number]) => allowed.some(row =>
      row.md5?.toLowerCase() === mover.md5.toLowerCase() && (!mover.gallery || mover.gallery === row.gallery) &&
      (!mover.image_id || String(row.id) === String(mover.image_id))
    );
    return json({ ...result, top_movers: result.top_movers.filter(visible), top_flips: flips.filter(visible) });
  });
  router.post("/api/predict/gallery", guardGallery(async ({ request }, startedSfw, checkSfw) => {
    const body = await readJson(request);
    const id = identity(body.image_id, body.md5);
    const name = body.gallery === undefined ? undefined : boundedText(body.gallery, 256, "Галерея");
    if (name === "") throw new HttpError(400, "Укажите непустое имя галереи.");
    const { xy, metadata } = await predictionModels(checkSfw);
    const { signal } = request;
    const gallery = annotationSource();
    const rows = startedSfw ? await generalMatches(gallery, [id.md5], signal)
      : await gallery.matches([id.md5], "md5", "", signal);
    checkSfw();
    const matches = rows.filter(row => !row.is_missing && row.md5?.toLowerCase() === id.md5 &&
      String(row.id) === id.image_id && (!name || gallery.galleryFor(row) === name));
    if (!name && new Set(matches.map(row => gallery.galleryFor(row))).size > 1) {
      throw new HttpError(409, "Изображение найдено в нескольких галереях. Укажите галерею.");
    }
    const [row] = matches;
    assertSfwAllowed(!!row, startedSfw);
    if (!row) throw new HttpError(404, "Изображение не найдено в галерее.");
    const cached = { ...id, sha256: row.sha256 };
    const original = async (): Promise<ModelInput> => {
      checkSfw();
      const file = await gallery.file(row, false, signal);
      checkSfw();
      const { sha256 } = verifyGalleryOriginal(file.bytes, row, id.md5);
      return {
        ...id,
        sha256,
        data: base64(file.bytes),
      };
    };
    const model_axes = xy ? (xy.axes ?? XY_AXES) : IMPORT_RANK_AXES;
    if (!xy) {
      let scored = await model.predictImport([cached], metadata.revision, { signal });
      if (scored.values[id.md5] == null) {
        scored = await model.predictImport([await original()], metadata.revision, { signal });
      }
      const score = scored.values[id.md5];
      if (score == null) throw new HttpError(422, scored.problem ?? "Не удалось рассчитать рекомендацию к импорту.");
      return json({
        x: null,
        y: null,
        has_xy: false,
        has_rank: metadata.has_rank === true,
        import_score: score,
        import_std: scored.std?.[id.md5] ?? null,
        rank: scored.rank?.[id.md5] ?? null,
        std: scored.std?.[id.md5] ?? null,
        rank_std: scored.rank_std?.[id.md5] ?? null,
        recommendation: importCategory(score, metadata),
        threshold: metadata.threshold,
        uncertainty_band: metadata.uncertainty,
        md5: id.md5,
        model_axes,
        model_revision: metadata.revision,
      });
    }
    let { values, problem } = await model.predictXY([cached], metadata.revision, { signal });
    if (!values[id.md5]) {
      ({ values, problem } = await model.predictXY([await original()], metadata.revision, { signal }));
    }
    const point = values[id.md5];
    if (!point) {
      throw new HttpError(422, problem ?? "Не удалось рассчитать прогноз.");
    }
    return json({
      ...point,
      md5: id.md5,
      model_axes,
      model_revision: metadata.revision,
    });
  }));
  router.get("/api/inference/metrics", () => json(model.metrics()));
  router.post("/api/inference/heatmap", guard(async ({ request }, startedSfw, checkSfw) => {
    const { head, data, gallery, image_id, md5, expected_revision, subpixel = 2 } = await readJson(request, HEATMAP_BODY_LIMIT);
    checkSfw();
    if (head !== undefined && head !== "x" && head !== "y" && head !== "import" && head !== "rank") {
      throw new HttpError(400, "Выберите модель X, Y, Import или Rank.");
    }
    if (expected_revision !== undefined && typeof expected_revision !== "string") {
      throw new HttpError(400, "Некорректная версия модели.");
    }
    if (subpixel !== 2) {
      throw new HttpError(400, "Параметр subpixel должен быть равен 2.");
    }
    const { signal } = request;
    const monbooru = source();
    const heatmap = async (payload: { data?: string; bytes?: Uint8Array }) => {
      let selectedHead: HeatmapHead = head ?? "x";
      if (selectedHead === "x" || selectedHead === "y") {
        const models = await model.info();
        checkSfw();
        if (models.xy?.has_xy === false || standaloneImport(models)) {
          if (head !== undefined) throw new HttpError(409, "Активная модель не поддерживает оси X/Y.");
          selectedHead = "import";
        }
      }
      return json(await model.patchHeatmap({ head: selectedHead, ...payload, expected_revision, subpixel }, { signal }));
    };
    if (data !== undefined) {
      if (gallery !== undefined || image_id !== undefined || md5 !== undefined ||
        typeof data !== "string" || data.length % 4 !== 0 || !/^[A-Za-z0-9+/]+={0,2}$/.test(data)) {
        throw new HttpError(400, "Передайте изображение в формате base64 без идентификаторов галереи.");
      }
      const padding = data.endsWith("==") ? 2 : data.endsWith("=") ? 1 : 0;
      if (data.length / 4 * 3 - padding > MAX_BYTES) {
        throw new HttpError(413, "Файл изображения превышает допустимый размер.");
      }
      // Verify the actual upload, never a caller-provided rating or hash.
      let decoded: Uint8Array | undefined;
      if (startedSfw) {
        decoded = Uint8Array.fromBase64(data);
        await verifyGeneralUpload(monbooru, imageDigests(decoded), signal);
        checkSfw();
      }
      return heatmap(decoded ? { data, bytes: decoded } : { data });
    }

    const hash = checksum(md5);
    let name = gallery === undefined ? undefined : boundedText(gallery, 256, "Галерея");
    let id = image_id === undefined ? undefined : identity(image_id, hash).image_id;
    if (name === "") throw new HttpError(400, "Укажите непустое имя галереи.");
    // original() uses a direct lookup only when both selectors are present.
    if (!!name !== !!id) {
      const rows = startedSfw ? await generalMatches(monbooru, [hash], signal)
        : await monbooru.matches([hash], "md5", "", signal);
      checkSfw();
      const match = rows.find(row => !row.is_missing && row.md5?.toLowerCase() === hash &&
        (!name || monbooru.galleryFor(row) === name) && (!id || String(row.id) === id));
      if (!match) throw new HttpError(404, "Изображение не найдено в галерее.");
      assertSfwAllowed(isGeneralRating(match), startedSfw);
      name = monbooru.galleryFor(match);
      id = identity(match.id, hash).image_id;
    }
    const file = await monbooru.original(hash, name, id, signal);
    checkSfw();
    verifyGalleryOriginal(file.bytes, file.row, hash);
    const general = !file.row.is_missing && isGeneralRating(file.row) && !!(file.row.md5 || file.row.sha256);
    assertSfwAllowed(general, startedSfw);
    return heatmap({ bytes: file.bytes });
  }));
  router.get("/api/inference/weights", async ({ request }) => {
    const models = await model.info();
    const weights = await model.weights({ signal: request.signal });
    const current = model.cachedInfo() ?? models;
    const has_xy = !!activeXY(current);
    const has_rank = current.import?.has_rank === true;
    let importWeights = weights.import;
    if (importWeights && standaloneImport(current)) {
      const { x: _xLayers, y: _yLayers, ...layers } = importWeights.layers;
      const { x: _xGraph, y: _yGraph, ...graphs } = importWeights.graphs;
      importWeights = { ...importWeights, layers, graphs };
    }
    return json({ xy: has_xy ? weights.xy : null, import: importWeights, has_xy, has_rank });
  });
  router.get("/api/inference/weights/links", async ({ request, url }) => {
    const params = url.searchParams;
    const head = params.get("head"), side = params.get("side"), layer = params.get("layer");
    const revision = params.get("revision"), index = params.get("index");
    if (
      (head !== "x" && head !== "y" && head !== "import" && head !== "rank") || (side !== "input" && side !== "output") ||
      !layer || !/^[a-z0-9_.]{1,100}$/.test(layer) || !revision || !/^[a-f0-9]{24}$/.test(revision) ||
      !index || !/^\d{1,8}$/.test(index)
    ) {
      throw new HttpError(400, "Укажите модель, слой и номер нейрона.");
    }
    if ((head === "x" || head === "y") && !activeXY(await model.info())) {
      throw new HttpError(409, "Активная модель не поддерживает оси X/Y.");
    }
    const links = await model.neuronLinks(head, layer, side, Number(index), revision, { signal: request.signal });
    if (!links) throw new HttpError(404, "Такого нейрона в выбранном слое нет.");
    return json(links);
  });
  const predict = guard(async ({ request, url }, startedSfw, checkSfw) => {
    const body = await readJson(request);
    const { signal } = request;
    const query = boundedText(body.query, 1024, "Запрос monbooru");
    const selector = url.searchParams.get("gallery") ?? body.gallery;
    const gallery = selector === undefined ? undefined : boundedText(selector, 256, "Галерея");
    if (gallery === "") throw new HttpError(400, "Укажите непустое имя галереи.");
    const monbooru = source();
    if (!monbooru.config.token) {
      throw new HttpError(409, "Подключите monbooru во вкладке «Разметка».");
    }
    const configured = monbooru.galleries.length ? monbooru.galleries : [monbooru.gallery];
    if (gallery && configured.some(Boolean) && !configured.includes(gallery)) {
      throw new HttpError(400, "Галерея не подключена.");
    }
    const models = await predictionModels(checkSfw);
    const md5 = MD5.exec(query)?.[2]?.toLowerCase(),
      id = IMAGE_ID.exec(query)?.[1];
    let row: ImageRow | undefined;
    let bytes: Uint8Array;
    if (md5 && !gallery) {
      const file = await monbooru.original(checksum(md5), undefined, undefined, signal);
      row = file.row;
      bytes = file.bytes;
    } else {
      if (gallery && (id || md5)) {
        const { results } = await monbooru.search(gallery, id ? `id:${id}` : `md5:${md5}`,
          { sort: "id", limit: 1, include_total: "false" }, false, signal);
        row = results.find(item => !item.is_missing && monbooru.galleryFor(item) === gallery &&
          (id ? String(item.id) === id : item.md5?.toLowerCase() === md5));
      } else if (id) {
        row = (await monbooru.matches([id], "id", "", signal)).find((item) => !item.is_missing);
      } else {
        const galleries = gallery ? [gallery] : configured;
        const pages = await Promise.all(
          galleries.map((gallery) =>
            monbooru.search(gallery, searchQuery(query), {
              sort: "random",
              limit: 1,
            }, galleries.length > 1, signal)
          ),
        );
        const matches = pages.flatMap(({ results }) =>
          results.filter(item => !item.is_missing && (!gallery || monbooru.galleryFor(item) === gallery))
        );
        row = matches[Math.floor(Math.random() * matches.length)];
      }
      if (!row) throw new HttpError(404, "По этому запросу нет изображений.");
      checkSfw();
      assertSfwAllowed(isGeneralRating(row), startedSfw);
      bytes = (await monbooru.file(row, false, signal)).bytes;
    }
    checkSfw();
    const { md5: actual, sha256 } = verifyGalleryOriginal(bytes, row, md5);
    assertSfwAllowed(isGeneralRating(row), startedSfw);
    return predictImage(
      bytes,
      {
        md5: actual,
        sha256,
        gallery: monbooru.galleryFor(row) || undefined,
        image_id: String(row.id),
        name: `${monbooru.galleryFor(row) || "monbooru"} #${row.id}`,
        page: `${monbooru.endpoint}/i/${sha256}`,
      },
      models,
      signal,
    );
  });
  router.post("/api/inference/predict", predict);
  router.post("/api/inference", predict);
  const predictFile = guard(async ({ request, url }, startedSfw, checkSfw) => {
    if (request.headers.get("content-type") !== "application/octet-stream") {
      throw new HttpError(415, "Ожидается файл изображения.");
    }
    const bytes = await readBytes(request);
    checkSfw();
    if (!bytes.length) throw new HttpError(400, "Файл изображения пуст.");
    const hashes = imageDigests(bytes);
    if (startedSfw) {
      await verifyGeneralUpload(source(), hashes, request.signal);
      checkSfw();
    }
    const models = await predictionModels(checkSfw);
    const name = url.searchParams.get("name")?.split(/[/\\]/).at(-1)?.trim().slice(0, 255);
    return predictImage(
      bytes,
      {
        ...hashes,
        name: name || "Локальное изображение",
        page: null,
      },
      models,
      request.signal,
    );
  });
  router.post("/api/inference/file", predictFile);
  router.post("/api/inference/image", context =>
    context.request.headers.get("content-type") === "application/octet-stream" ? predictFile(context) : predict(context)
  );
}
