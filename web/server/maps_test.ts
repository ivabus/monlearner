import assert from "node:assert/strict";
import { join } from "node:path";
import { Annotation } from "./annotation.ts";
import { digest, HttpError, Router } from "./http.ts";
import { Inference, type ModelInfo } from "./inference.ts";
import { registerMaps } from "./maps.ts";
import { registerModels } from "./model-routes.ts";
import { Monbooru } from "./monbooru.ts";
import { Predictions } from "./predict.ts";
import { Recommendations } from "./recommendations.ts";
import { DEFAULT_SOURCE, ImportReviews, Ratings } from "./storage.ts";

Deno.test("manual map streams the active import scale and categories across a classifier-to-regressor reload", async () => {
  const directory = await Deno.makeTempDir();
  const reviews = new ImportReviews(join(directory, "state.sqlite"));
  try {
    const store = new Ratings(directory);
    const hashes = ["1", "2", "3", "4", "5"].map(id => id.repeat(32));
    for (const md5 of hashes) {
      store.saveOne({ image_id: md5[0], md5, x: 1, y: 2, timestamp: "" });
    }
    const annotation = new Annotation(store, ["default"], () => Promise.resolve());
    const source = annotation.source();
    const worker = new Inference(directory, []);
    let model: ModelInfo = {
      revision: "legacy", encoder_name: "test", image_size: 384, fusion: true,
      backbone: "fusion-v03", axes: { x: "X", y: "Y" }, oof_available: false, threshold: null, uncertainty: null,
    };
    worker.info = () => Promise.resolve({ xy: null, import: model });
    let scores = [0, 0.42, 0.5, 0.75, 1];
    worker.predictImport = (inputs, revision) => {
      assert.equal(revision, model.revision);
      return Promise.resolve({
        values: Object.fromEntries(inputs.map(({ md5 }) => [md5, scores[hashes.indexOf(md5)]])),
        std: model.import_mode === "regression" ? { [hashes[0]]: 0.21 } : undefined,
        problem: null,
      });
    };
    const predictions = new Predictions(worker, () => source, () => source);
    const router = new Router();
    registerMaps(router, annotation, new Recommendations(() => source, predictions, reviews,
      join(directory, "report.csv"), join(directory, "import.pt"), false), predictions);

    const stream = async () => {
      const response = await router.respond(new Request("http://localhost/api/map?stream=1&colors=1"));
      assert.equal(response.status, 200);
      assert.match(response.headers.get("content-type")!, /application\/x-ndjson/);
      const [map, ...frames] = (await response.text()).trim().split("\n").map(line => JSON.parse(line));
      assert.equal(map.kind, "map");
      assert.equal(map.ratings.length, hashes.length);
      assert.deepEqual(frames.map(frame => frame.pending), [hashes.length, 0]);
      for (const frame of frames) {
        assert.equal(frame.kind, "import");
        assert.equal(frame.available, true);
        assert.equal(frame.model_revision, model.revision);
        assert.equal(frame.total, hashes.length);
        assert.equal(frame.mode, model.import_mode ?? "classification");
        assert.deepEqual(frame.score_range, model.score_range ?? [0, 1]);
        assert.equal(frame.threshold, model.threshold ?? 0.5);
        assert.deepEqual(frame.uncertainty, model.uncertainty);
      }
      assert.deepEqual(frames[0].predictions, {});
      return hashes.map(md5 => frames[1].predictions[md5]);
    };

    assert.deepEqual(await stream(), [
      { score: 0, category: "rejected" }, { score: 0.42, category: "rejected" },
      { score: 0.5, category: "recommended" }, { score: 0.75, category: "recommended" },
      { score: 1, category: "recommended" },
    ]);
    model = {
      ...model, revision: "regressor", import_mode: "regression", score_range: [-10, 10],
      threshold: -0.4, uncertainty: [-1.5, 2],
    };
    scores = [-10, -1.5, -0.4, 2, 10];
    assert.deepEqual(await stream(), [
      { score: -10, std: 0.21, category: "rejected" }, { score: -1.5, category: "uncertain" },
      { score: -0.4, category: "uncertain" }, { score: 2, category: "uncertain" },
      { score: 10, category: "recommended" },
    ]);
  } finally {
    reviews.close();
    await Deno.remove(directory, { recursive: true });
  }
});

Deno.test("JSON maps pin predictions to the captured models and propagate a mid-batch revision conflict", async () => {
  const directory = await Deno.makeTempDir();
  const reviews = new ImportReviews(join(directory, "state.sqlite"));
  try {
    const store = new Ratings(directory);
    const md5 = "1".repeat(32);
    store.saveOne({ image_id: "1", md5, x: 1, y: 2, timestamp: "" });
    const annotation = new Annotation(store, ["default"], () => Promise.resolve());
    const source = annotation.source();
    const row = { id: "1", md5, gallery: "default", sha256: "a".repeat(64) };
    source.scan = async function* () { yield await Promise.resolve(row); };
    source.original = () => Promise.resolve({ row, bytes: new Uint8Array([1]), mime: "image/jpeg", page: "" });
    const worker = new Inference(directory, []);
    const classifier: ModelInfo = {
      revision: "classifier", encoder_name: "test", image_size: 384, fusion: true,
      backbone: "fusion-v03", axes: { x: "X", y: "Y" }, oof_available: false, threshold: 0.6, uncertainty: null,
    };
    const xy = { ...classifier, revision: "xy" };
    let reads = 0;
    worker.info = () => Promise.resolve(++reads === 1 ? { xy, import: classifier } : {
      xy: { ...xy, revision: "other-xy" },
      import: { ...classifier, revision: "regressor", import_mode: "regression", threshold: 0 },
    });
    worker.predictXY = (_inputs, revision) => {
      assert.equal(revision, "xy");
      return Promise.resolve({ values: { [md5]: { x: 1, y: 2 } }, problem: null });
    };
    worker.predictImport = (_inputs, revision) => {
      assert.equal(revision, "classifier");
      return Promise.resolve({ values: { [md5]: 0.55 }, problem: null });
    };
    const predictions = new Predictions(worker, () => source, () => source);
    const router = new Router();
    registerMaps(router, annotation, new Recommendations(() => source, predictions, reviews,
      join(directory, "report.csv"), join(directory, "import.pt"), false), predictions);
    const get = (name: string) => router.respond(new Request(`http://localhost/api/map/${name}`));
    for (const name of ["import", "default", "recommender"]) {
      reads = 0;
      const result = await (await get(name)).json();
      const frame = name === "import" ? result : result.recommendations;
      assert.equal(reads, 1);
      assert.equal(frame.model_revision, "classifier");
      assert.equal(frame.mode, "classification");
      assert.deepEqual(frame.predictions[md5], { score: 0.55, category: "rejected" });
    }
    reads = 0;
    worker.predictImport = (inputs, revision) => {
      assert.equal(revision, "classifier");
      if (inputs[0].data) return Promise.reject(new HttpError(409, "revision changed"));
      return Promise.resolve({ values: {}, problem: null });
    };
    await assert.rejects(get("import"), { status: 409, message: "revision changed" });
  } finally {
    reviews.close();
    await Deno.remove(directory, { recursive: true });
  }
});

Deno.test("map streams tagged points before scoring originals and cancels queued scoring", async () => {
  const directory = await Deno.makeTempDir();
  const reviews = new ImportReviews(join(directory, "state.sqlite"));
  try {
    const worker = new Inference(directory, []);
    const xy: ModelInfo = {
      revision: "xy-1", encoder_name: "test", image_size: 384, fusion: true,
      backbone: "fusion-v03", axes: { x: "X", y: "Y" }, oof_available: false, threshold: null, uncertainty: null,
    };
    worker.info = () => Promise.resolve({ xy, import: null });
    const scoring = Promise.withResolvers<AbortSignal>();
    worker.predictXY = (_rows, revision, options) => {
      assert.equal(revision, xy.revision);
      assert.equal(options?.background, true);
      const signal = options.signal!;
      scoring.resolve(signal);
      return new Promise((_, reject) => {
        signal.addEventListener("abort", () => reject(signal.reason), { once: true });
      });
    };
    const source = new Monbooru({ ...DEFAULT_SOURCE, token: "test" }, ["default"]);
    source.scan = async function* () {
      await Promise.resolve();
      yield {
        id: "1", md5: "1".repeat(32), sha256: "1".repeat(64), gallery: "default",
        tags: [{ category: "style", name: "3" }, { category: "quality", name: "4" }],
      };
      yield { id: "2", md5: "2".repeat(32), sha256: "2".repeat(64), gallery: "default" };
    };
    source.original = () => Promise.reject(new Error("Cancelled map must not fetch originals"));
    const annotation = new Annotation(new Ratings(directory), ["default"], () => Promise.resolve());
    const predictions = new Predictions(worker, () => source, () => source);
    const recommendations = new Recommendations(
      () => source, predictions, reviews, join(directory, "report.csv"), join(directory, "import.pt"), false,
    );
    const router = new Router();
    registerMaps(router, annotation, recommendations, predictions);
    const response = await router.respond(new Request("http://localhost/api/map/default?stream=1&colors=0"));
    const reader = response.body!.getReader();
    const frame = async () => JSON.parse(new TextDecoder().decode((await reader.read()).value));
    assert.equal((await frame()).kind, "map");
    const points = await frame();
    assert.equal(points.kind, "map-points");
    assert.deepEqual(points.ratings.map(({ x, y }: { x: number; y: number }) => [x, y]), [[3, 4]]);
    const signal = await scoring.promise;
    await reader.cancel();
    assert.equal(signal.aborted, true);
  } finally {
    reviews.close();
    await Deno.remove(directory, { recursive: true });
  }
});

Deno.test("cold map batches probe only scored rows, keep duplicate MD5s and skip unrequested colors", async () => {
  const dir = await Deno.makeTempDir();
  const reviews = new ImportReviews(join(dir, "reviews.sqlite"));
  try {
    const source = new Monbooru(DEFAULT_SOURCE, ["default"]);
    const worker = new Inference(dir, []);
    const model: ModelInfo = {
      revision: "r", encoder_name: "test", image_size: 384, fusion: true, backbone: "test",
      axes: { x: "X", y: "Y" }, oof_available: false, threshold: null, uncertainty: null,
    };
    worker.info = () => Promise.resolve({ xy: model, import: model });
    const rows = Array.from({ length: 1024 }, (_, i) => ({
      image_id: String(i + 1), md5: String(i + 1).padStart(32, "0"), gallery: "default" as const, label: 1,
    }));
    rows[2].md5 = rows[0].md5;
    source.original = md5 => Promise.resolve({
      row: { id: 1, md5 }, bytes: new Uint8Array([1]), mime: "image/png", page: "",
    });
    let probes = 0, imports = 0;
    worker.predictXY = inputs => {
      const points = Object.fromEntries(inputs.filter(input => input.data).map(({ md5 }) => [md5, { x: 1, y: 2 }]));
      const values = new Proxy(points, {
        get(target, key, receiver) {
          if (typeof key === "string" && key.length === 32) probes++;
          return Reflect.get(target, key, receiver);
        },
      });
      return Promise.resolve({ values, problem: null });
    };
    worker.predictImport = inputs => {
      imports += inputs.length;
      return Promise.resolve({ values: Object.fromEntries(inputs.map(({ md5 }) => [md5, 0.9])), problem: null });
    };
    const predictions = new Predictions(worker, () => source, () => source);
    const recommendations = new Recommendations(() => source, predictions, reviews, "", "", false);
    recommendations.trainingImages = () => Promise.resolve(rows);
    const router = new Router();
    registerMaps(router, new Annotation(new Ratings(dir), [], async () => {}), recommendations, predictions);
    for (const colors of [0, 1]) {
      probes = 0;
      const response = await router.respond(new Request(`http://localhost/api/map/recommender?stream=1&colors=${colors}`));
      const frames = (await response.text()).trim().split("\n").map(line => JSON.parse(line));
      const batches = frames.filter(frame => frame.kind === "map-points" && frame.ratings.length);
      assert.equal(batches.length, 256);
      assert.equal(probes, rows.length);
      assert.deepEqual(batches.flatMap(frame => frame.ratings).map(row => row.image_id), rows.map(row => row.image_id));
      assert.equal(frames.some(frame => frame.kind === "import"), !!colors);
      assert.equal(imports, colors ? rows.length - 1 : 0);
    }
  } finally { reviews.close(); await Deno.remove(dir, { recursive: true }); }
});

Deno.test("a rating found via a new gallery ID stays editable by MD5 with a stale edit guard", async () => {
  const directory = Deno.makeTempDirSync();
  const reviews = new ImportReviews(join(directory, "state.sqlite"));
  try {
    const store = new Ratings(directory);
    store.configure({ token: "test" });
    const bytes = new Uint8Array([5, 4, 3]);
    const md5 = digest(bytes);
    store.saveOne({ image_id: "7", md5, x: 1, y: 2, timestamp: "", phash: "1".repeat(16) });
    const annotation = new Annotation(store, ["default"], async () => {});
    const source = annotation.source();
    source.search = () => Promise.resolve({ results: [{ id: 25, md5, gallery: "default" }], total: 1 });
    source.file = () => Promise.resolve({ bytes, mime: "image/png" });
    annotation.source = () => source;
    const predictions = new Predictions(new Inference(directory, []), () => source, () => source);
    const router = new Router();
    annotation.register(router);
    registerMaps(router, annotation, new Recommendations(() => source, predictions, reviews,
      join(directory, "report.csv"), join(directory, "import.pt"), false), predictions);
    const get = (path: string) => router.respond(new Request("http://localhost/api/" + path));
    const image = await get("random?query=" + md5);
    assert.equal(image.headers.get("X-Image-Id"), "25");
    assert.equal(image.headers.get("X-Rating-X"), "1");
    const edit = (x: number) => router.respond(new Request("http://localhost/api/map/ratings", {
      method: "POST", headers: { "content-type": "application/json" },
      body: JSON.stringify({ entries: [{ image_id: "25", md5, previous: { x: 1, y: 2 }, x, y: 2 }] }),
    }));
    assert.equal((await edit(3)).status, 200);
    await assert.rejects(edit(4), { status: 409 });
    const map = await (await get("map?query=meta:train")).json();
    assert.equal(map.ratings.length, 1);
    assert.equal(map.ratings[0].x, 3);
    assert.equal(store.read().size, 1);
    assert.equal(store.getByMd5(md5)?.phash, "1".repeat(16));
  } finally {
    reviews.close();
    Deno.removeSync(directory, { recursive: true });
  }
});

Deno.test("global SFW restricts manual and gallery maps, import scores, outliers and direct assets", async () => {
  const dir = await Deno.makeTempDir();
  const reviews = new ImportReviews(join(dir, "reviews.sqlite"));
  try {
    const store = new Ratings(dir);
    let sfw = false;
    const rows = ["general", "explicit", ""].map((rating, i) => ({
      id: String(i + 1), md5: String(i + 1).repeat(32), sha256: String(i + 1).repeat(64),
      gallery: "default", tags: [{ category: "rating", name: rating }],
    }));
    for (const { id, md5 } of rows) store.saveOne({ image_id: id, md5, x: 1, y: 2, timestamp: "" });
    const annotation = new Annotation(store, ["default"], async () => {});
    const source = annotation.source();
    annotation.source = () => source;
    source.matches = (hashes, field, query) => {
      assert.equal(field, "md5");
      if (sfw) assert.match(query!, /rating:general/);
      return Promise.resolve(rows.filter(row => hashes.includes(row.md5)));
    };
    source.scan = async function* (_gallery, query) {
      if (sfw) assert.match(query, /rating:general/);
      yield* rows;
    };
    const bytes = new Uint8Array([1]);
    source.thumbnail = () => Promise.resolve(bytes);
    source.original = () => Promise.resolve({ bytes, mime: "image/jpeg", row: rows[0], page: "" });
    const worker = new Inference(dir, []);
    worker.preview = () => Promise.resolve(bytes);
    const model: ModelInfo = {
      revision: "r1", encoder_name: "test", image_size: 384, fusion: true, backbone: "test",
      axes: { x: "X", y: "Y" }, oof_available: true, threshold: null, uncertainty: null,
    };
    worker.info = () => Promise.resolve({ xy: model, import: model });
    worker.predictXY = inputs => Promise.resolve({
      values: Object.fromEntries(inputs.map(({ md5 }) => [md5, { x: 3, y: 4 }])), problem: null,
    });
    worker.predictImport = inputs => Promise.resolve({
      values: Object.fromEntries(inputs.map(({ md5 }) => [md5, 0.9])), problem: null,
    });
    worker.oof = () => Promise.resolve(Object.fromEntries(rows.map(({ md5 }) => [md5, { x: 3, y: 4 }])));
    const predictions = new Predictions(worker, () => source, () => source);
    const router = new Router();
    registerMaps(router, annotation, new Recommendations(() => source, predictions, reviews,
      join(dir, "report.csv"), join(dir, "import.pt"), false), predictions, () => sfw);
    const get = (path: string) => router.respond(new Request("http://localhost/api/" + path));
    const data = async (path: string) => (await get(path)).json();
    assert.equal((await data("map?query=rating:general")).ratings.length, 3);
    assert.equal((await data("map/recommender")).ratings.length, 3);
    sfw = true;
    for (const path of ["map", "map?query=rating:explicit", "map/default", "map/recommender", "outliers", "outliers?prediction=oof"]) {
      const result = await data(path);
      assert.deepEqual(result.ratings.map((row: { md5: string }) => row.md5), [rows[0].md5], path);
      assert(!("sha256" in result.ratings[0]));
    }
    for (const suffix of ["", "?prediction=auto", "?prediction_source=auto"]) {
      assert.equal((await data("outliers" + suffix)).prediction_source, "oof");
    }
    assert.equal((await data("outliers?prediction=final")).prediction_source, "final");
    model.oof_available = false;
    assert.equal((await data("outliers")).prediction_source, "final");
    assert.deepEqual(Object.keys((await data("map/import")).predictions), [rows[0].md5]);
    for (const kind of ["thumbnail", "image"]) {
      const asset = (i: number) => get(`map/${kind}/${rows[i].id}/${rows[i].md5}`);
      assert.equal((await asset(0)).status, 200);
      for (const i of [1, 2]) await assert.rejects(asset(i), { status: 403 });
    }
    sfw = false;
    assert.equal((await data("outliers")).ratings.length, 3);
    const xy = worker.predictXY, oof = worker.oof, predictImport = worker.predictImport;
    worker.predictXY = (...args) => { sfw = true; return xy(...args); };
    worker.oof = () => { sfw = true; return oof(); };
    worker.predictImport = (...args) => { sfw = true; return predictImport(...args); };
    for (const mode of ["final", "oof"]) {
      sfw = false;
      const result = await data("outliers?prediction=" + mode);
      assert.deepEqual(result.ratings.map((row: { md5: string }) => row.md5), [rows[0].md5]);
      assert.deepEqual([result.total, result.gallery_count, result.skipped], [1, 1, 0]);
    }
    sfw = false;
    assert.deepEqual(Object.keys((await data("map/import")).predictions), [rows[0].md5]);
    sfw = false;
    source.original = () => Promise.resolve({ bytes, mime: "image/jpeg", row: rows[1], page: "" });
    worker.preview = () => {
      sfw = true;
      return Promise.resolve(bytes);
    };
    await assert.rejects(get(`map/image/2/${rows[1].md5}`), { status: 403 });
    sfw = false;
    source.thumbnail = () => {
      sfw = true;
      return Promise.resolve(bytes);
    };
    await assert.rejects(get(`map/thumbnail/2/${rows[1].md5}`), { status: 403 });
  } finally { reviews.close(); await Deno.remove(dir, { recursive: true }); }
});

Deno.test("cached gallery predictions check live SFW visibility without downloading originals", async () => {
  const router = new Router();
  const worker = new Inference(".", []);
  let sfw = false, enableDuringPrediction = false;
  const source = new Monbooru({ ...DEFAULT_SOURCE, token: "test" }, ["default"], undefined, () => sfw);
  const md5 = "a".repeat(32);
  const row = { id: 1, md5, rating: "explicit", is_missing: false };
  source.matches = (hashes, field, query) => {
    assert(sfw);
    assert.deepEqual(hashes, [md5]);
    assert.equal(field, "md5");
    assert.match(query!, /rating:general/);
    return Promise.resolve([row]);
  };
  source.original = () => Promise.reject(new Error("Cache hit must not fetch the original"));
  worker.info = () => Promise.resolve({ import: null, xy: {
    revision: "xy", encoder_name: "test", image_size: 384, fusion: true, backbone: "test",
    axes: { x: "X", y: "Y" }, oof_available: false, threshold: null, uncertainty: null,
  } });
  worker.predictXY = () => {
    if (enableDuringPrediction) sfw = true;
    return Promise.resolve({ values: { [md5]: { x: 1, y: 2 } }, problem: null });
  };
  registerModels(router, worker, () => source, () => source);
  const predict = () => router.respond(new Request("http://localhost/api/predict/gallery", {
    method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ image_id: 1, md5 }),
  }));
  assert.equal((await predict()).status, 200);
  enableDuringPrediction = true;
  await assert.rejects(predict(), { status: 403 });
  enableDuringPrediction = false;
  await assert.rejects(predict(), { status: 403 });
  row.rating = "general";
  row.is_missing = true;
  await assert.rejects(predict(), { status: 403 });
  row.is_missing = false;
  assert.equal((await (await predict()).json()).md5, md5);
});

Deno.test("taste vocabulary filters before aggregation, strips example hashes and handles offline weights", async () => {
  const dir = await Deno.makeTempDir();
  const reviews = new ImportReviews(join(dir, "reviews.sqlite"));
  try {
    let sfw = true;
    const source = new Monbooru({ ...DEFAULT_SOURCE, token: "test" }, ["default"]);
    const general = "1".repeat(32), hidden = "2".repeat(32);
    let empty = false;
    source.scan = async function* (gallery, query) {
      assert.match(query, /rating:general/);
      if (!empty) yield { gallery, id: 1, md5: general, rating: "general" };
      yield { gallery, id: 2, md5: hidden, rating: "explicit" };
      yield { gallery, id: 3, md5: "3".repeat(32) };
      yield { gallery, id: 4, md5: "4".repeat(32), rating: "general", is_missing: true };
      yield { gallery, id: 5, md5: "5".repeat(32), rating: "general", tags: [{ category: "rating", name: "explicit" }] };
    };
    const worker = new Inference(dir, []);
    const predictions = new Predictions(worker, () => source, () => source);
    const router = new Router();
    registerMaps(router, new Annotation(new Ratings(dir), [], async () => {}),
      new Recommendations(() => source, predictions, reviews, "", "", false), predictions, () => sfw);
    const get = () => router.respond(new Request("http://localhost/api/search/taste-vocabulary?sfw=0"));
    let calls = 0;
    // Capture the serialized worker request, including the SFW allowlist.
    Object.assign(worker, {
      call(payload: { op: string; concepts: string[][]; candidate_md5s?: string[] }, options: { signal: AbortSignal }) {
        calls++;
        assert(options.signal);
        assert.equal(payload.op, "taste_vocabulary");
        assert(payload.concepts.length > 0 && payload.concepts.every(pair => pair.length === 2));
        assert.deepEqual(payload.candidate_md5s, [general]);
        return Promise.resolve({
          available: true, concepts: [{
            positive: "day", negative: "night", spearman: 0.4, coverage: 1,
            top_md5s: [general], bottom_md5s: [hidden],
          }],
        });
      },
    });
    assert.deepEqual(await (await get()).json(), {
      available: true, problem: null, coverage: 1,
      concepts: [{ positive: "day", negative: "night", x_corr: null, y_corr: null, import_corr: 0.4, support: 1 }],
    });
    empty = true;
    assert.deepEqual(await (await get()).json(), { available: true, problem: null, coverage: 0, concepts: [] });
    assert.equal(calls, 1);
    sfw = false;
    const concept = { positive: "day", negative: "night", x_corr: 0, y_corr: -0.5, import_corr: 0.7, support: 3 };
    const result = { available: true, problem: null, coverage: 4, concepts: [concept] };
    worker.tasteVocabulary = () => Promise.resolve(result);
    assert.deepEqual(await (await get()).json(), result);
    worker.tasteVocabulary = () => Promise.resolve({ available: false, problem: "SigLIP offline", concepts: [] });
    assert.deepEqual(await (await get()).json(), {
      available: false, problem: "SigLIP offline", coverage: 0, concepts: [],
    });
    worker.tasteVocabulary = () => {
      sfw = true;
      return Promise.resolve(result);
    };
    await assert.rejects(get(), { status: 403 });
  } finally { reviews.close(); await Deno.remove(dir, { recursive: true }); }
});

Deno.test("semantic search restricts both the candidate list and the returned scores in SFW", async () => {
  const dir = await Deno.makeTempDir();
  const reviews = new ImportReviews(join(dir, "reviews.sqlite"));
  try {
    let sfw = true;
    const source = new Monbooru({ ...DEFAULT_SOURCE, token: "test" }, ["default", "streaming"]);
    const rows = ["general", "explicit", null].map((rating, i) => ({
      id: i + 1, md5: String(i + 1).repeat(32), rating, gallery: "default",
    }));
    source.matches = (hashes, _field, query) => {
      assert.match(query!, /rating:general/);
      return Promise.resolve(rows.filter(row => hashes.includes(row.md5)));
    };
    let streamingError = new HttpError(400, "unknown gallery", "invalid_gallery");
    source.scan = async function* (gallery, query) {
      assert.match(query, /rating:general/);
      if (gallery === "streaming") throw streamingError;
      yield* rows;
    };
    const worker = new Inference(dir, []);
    const predictions = new Predictions(worker, () => source, () => source);
    const router = new Router();
    registerMaps(router, new Annotation(new Ratings(dir), [], async () => {}),
      new Recommendations(() => source, predictions, reviews, "", "", false), predictions, () => sfw);
    const search = (body: object) => router.respond(new Request("http://localhost/api/search/semantic", {
      method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body),
    }));
    let calls = 0;
    worker.semanticSearch = query => {
      calls++;
      if (sfw) assert.deepEqual(query.candidate_md5s, [rows[0].md5]);
      assert.equal(query.negative_weight, 0.25);
      assert.equal(query.negative_query, "night");
      sfw = true;
      return Promise.resolve({
        available: true, query: query.query, coverage: rows.length,
        scores: Object.fromEntries(rows.map(({ md5 }) => [md5, 0.8])),
        ranked: rows.map(({ md5 }) => ({ md5, score: 0.8, percentile: 1 })),
      });
    };
    const query = { query: "day", negative_query: "night", negative_weight: 0.25 };
    for (const candidate_md5s of [undefined, rows.map(row => row.md5)]) {
      const result = await (await search({ ...query, candidate_md5s })).json();
      assert.deepEqual(result.scores, { [rows[0].md5]: 0.8 });
      assert.equal(result.coverage, 1);
      assert.deepEqual(result.ranked, [{ md5: rows[0].md5, score: 0.8, percentile: 1 }]);
    }
    for (const candidate_md5s of [[], [rows[1].md5]]) {
      assert.equal((await (await search({ ...query, candidate_md5s })).json()).coverage, 0);
    }
    assert.equal(calls, 2);
    streamingError = new HttpError(404, "missing streaming gallery");
    assert.equal((await (await search(query)).json()).coverage, 1);
    streamingError = new HttpError(403, "forbidden");
    await assert.rejects(search(query), { status: 403, message: "forbidden" });
    for (const invalid of [{ query: " " }, { negative_weight: -1 }, { top_k: 0 }, { candidate_md5s: ["bad"] }]) {
      await assert.rejects(search({ ...query, ...invalid }), { status: 400 });
    }
    sfw = false;
    await assert.rejects(search(query), { status: 403 });
  } finally { reviews.close(); await Deno.remove(dir, { recursive: true }); }
});
