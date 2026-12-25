import {
  boundedText,
  checksum,
  digest,
  HttpError,
  identity,
  json,
  readBytes,
  readJson,
  type Point,
  type Router,
} from "./http.ts";
import { base64, type Inference, type ModelInfo, type ModelInput } from "./inference.ts";
import { type ImageRow, type Monbooru, searchQuery } from "./monbooru.ts";
import { importCategory } from "./predict.ts";

const MD5 = /^(?:(?:md5|hash):\s*)?("?)([a-f0-9]{32})\1$/i;
const IMAGE_ID = /^(?:id:\s*)?([1-9]\d{0,18})$/i;

export function registerModels(
  router: Router,
  model: Inference,
  source: () => Monbooru,
  annotationSource: () => Monbooru,
) {
  async function predictImage(
    bytes: Uint8Array,
    image: { md5: string; sha256: string; name: string; page: string | null },
    xy: ModelInfo,
    recommender: ModelInfo | null,
    signal: AbortSignal,
  ) {
    const { md5, sha256, name, page } = image;
    let encoded: string | undefined;
    const withData = (): ModelInput => ({ md5, sha256, data: encoded ??= base64(bytes) });
    let result = await model.inspectImage<Point>("xy", { md5, sha256 }, xy.revision, { signal });
    if (!result.values[md5]) {
      result = await model.inspectImage<Point>("xy", withData(), xy.revision, { signal });
    }
    const point = result.values[md5];
    if (!point) throw new HttpError(422, result.problem ?? "Не удалось рассчитать прогноз.");

    const preview = await model.previewBase64(bytes, 1440, { signal });
    const activations = result.activations;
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
          recommendation = {
            score,
            mode: recommender.import_mode ?? "classification",
            calibrated: recommender.import_calibrated === true,
            threshold: recommender.threshold,
            category: importCategory(score, recommender),
            revision: recommender.revision,
            import_trained_at: recommender.trained_at ?? null,
            import_activated_at: recommender.activated_at ?? null,
            import_architecture: recommender.import_architecture ?? null,
          };
          activations.import = trace.activations.import;
        } else recommendation_error = problem ?? "Не удалось рассчитать рекомендацию к импорту.";
      } catch (error) {
        if (!(error instanceof HttpError)) throw error;
        recommendation_error = error.message;
      }
    }
    return json({
      ...point,
      md5,
      preview,
      name,
      page,
      axes: xy.axes,
      encoder_name: xy.encoder_name,
      image_size: xy.image_size,
      model_revision: xy.revision,
      recommendation,
      recommendation_error,
      activations,
    });
  }

  router.get("/api/config", async () => {
    const { xy, import: recommender } = await model.info(), monbooru = source();
    return json({
      axes: xy?.axes ?? { x: "X", y: "Y" },
      monbooru: !!monbooru.config.token,
      query: monbooru.config.query,
      image_size: xy?.image_size ?? 0,
      encoder_name: xy?.encoder_name ?? "",
      model_revision: xy?.revision ?? "",
      active_import: recommender ? {
        mode: recommender.import_mode ?? "classification",
        revision: recommender.revision,
        trained_at: recommender.trained_at ?? null,
        activated_at: recommender.activated_at ?? null,
        architecture: recommender.import_architecture ?? null,
      } : null,
      active_xy: xy ? {
        revision: xy.revision,
        trained_at: xy.trained_at ?? null,
        activated_at: xy.activated_at ?? null,
      } : null,
    });
  });
  router.post("/api/predict/gallery", async ({ request }) => {
    const body = await readJson(request);
    const id = identity(body.image_id, body.md5);
    const metadata = (await model.info()).xy;
    if (!metadata) throw new HttpError(409, "Чекпойнт модели X/Y отсутствует.");
    const { signal } = request;
    let { values, problem } = await model.predictXY([id], metadata.revision, { signal });
    if (!values[id.md5]) {
      const file = await annotationSource().original(id.md5, undefined, undefined, signal);
      ({ values, problem } = await model.predictXY([{
        ...id,
        sha256: digest(file.bytes, "sha256"),
        data: base64(file.bytes),
      }], metadata.revision, { signal }));
    }
    const point = values[id.md5];
    if (!point) {
      throw new HttpError(422, problem ?? "Не удалось рассчитать прогноз.");
    }
    return json({
      ...point,
      md5: id.md5,
      model_axes: metadata.axes,
      model_revision: metadata.revision,
    });
  });
  router.get("/api/inference/metrics", () => json(model.metrics()));
  router.get("/api/inference/weights", async ({ request }) => {
    return json(await model.weights({ signal: request.signal }));
  });
  router.get("/api/inference/weights/links", async ({ request, url }) => {
    const params = url.searchParams;
    const head = params.get("head"), side = params.get("side"), layer = params.get("layer");
    const revision = params.get("revision"), index = params.get("index");
    if (
      (head !== "x" && head !== "y" && head !== "import") || (side !== "input" && side !== "output") ||
      !layer || !/^[a-z0-9_.]{1,100}$/.test(layer) || !revision || !/^[a-f0-9]{24}$/.test(revision) ||
      !index || !/^\d{1,8}$/.test(index)
    ) {
      throw new HttpError(400, "Укажите модель, слой и номер нейрона.");
    }
    const links = await model.neuronLinks(head, layer, side, Number(index), revision, { signal: request.signal });
    if (!links) throw new HttpError(404, "Такого нейрона в выбранном слое нет.");
    return json(links);
  });
  router.post("/api/inference", async ({ request }) => {
    const body = await readJson(request);
    const { signal } = request;
    const query = boundedText(body.query, 1024, "Запрос monbooru");
    const monbooru = source();
    if (!monbooru.config.token) {
      throw new HttpError(409, "Подключите monbooru во вкладке «Разметка».");
    }
    const { xy, import: recommender } = await model.info();
    if (!xy) throw new HttpError(409, "Чекпойнт модели X/Y отсутствует.");
    const md5 = MD5.exec(query)?.[2]?.toLowerCase(),
      id = IMAGE_ID.exec(query)?.[1];
    let row: ImageRow | undefined;
    let bytes: Uint8Array;
    if (md5) {
      const file = await monbooru.original(checksum(md5), undefined, undefined, signal);
      row = file.row;
      bytes = file.bytes;
    } else {
      if (id) {
        row = (await monbooru.matches([id], "id", "", signal)).find((item) => !item.is_missing);
      } else {
        const galleries = monbooru.galleries.length ? monbooru.galleries : [monbooru.gallery];
        const pages = await Promise.all(
          galleries.map((gallery) =>
            monbooru.search(gallery, searchQuery(query), {
              sort: "random",
              limit: 1,
            }, galleries.length > 1, signal)
          ),
        );
        const matches = pages.flatMap(({ results }) => results.filter((item) => !item.is_missing));
        row = matches[Math.floor(Math.random() * matches.length)];
      }
      if (!row) throw new HttpError(404, "По этому запросу нет изображений.");
      bytes = (await monbooru.file(row, false, signal)).bytes;
    }
    const actual = digest(bytes), sha256 = digest(bytes, "sha256");
    if (
      row.md5 && actual !== row.md5.toLowerCase() ||
      row.sha256 && sha256 !== row.sha256.toLowerCase()
    ) {
      throw new HttpError(
        409,
        "Хеш оригинала отличается от записи в Monbooru.",
      );
    }
    return predictImage(
      bytes,
      {
        md5: actual,
        sha256,
        name: `${monbooru.galleryFor(row) || "monbooru"} #${row.id}`,
        page: `${monbooru.endpoint}/i/${sha256}`,
      },
      xy,
      recommender,
      signal,
    );
  });
  router.post("/api/inference/file", async ({ request, url }) => {
    if (request.headers.get("content-type") !== "application/octet-stream") {
      throw new HttpError(415, "Ожидается файл изображения.");
    }
    const bytes = await readBytes(request);
    if (!bytes.length) throw new HttpError(400, "Файл изображения пуст.");
    const { xy, import: recommender } = await model.info();
    if (!xy) throw new HttpError(409, "Чекпойнт модели X/Y отсутствует.");
    const name = url.searchParams.get("name")?.split(/[/\\]/).at(-1)?.trim().slice(0, 255);
    return predictImage(
      bytes,
      {
        md5: digest(bytes),
        sha256: digest(bytes, "sha256"),
        name: name || "Локальное изображение",
        page: null,
      },
      xy,
      recommender,
      request.signal,
    );
  });
}
