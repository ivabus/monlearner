import assert from "node:assert/strict";
import { join } from "node:path";
import { Annotation } from "./annotation.ts";
import { digest, HttpError, Router } from "./http.ts";
import { Inference, type ModelInfo } from "./inference.ts";
import { registerMaps } from "./maps.ts";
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
      { score: -10, category: "rejected" }, { score: -1.5, category: "uncertain" },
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
