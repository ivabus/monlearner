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
import { SfwState } from "./sfw.ts";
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
      if (name !== "import") {
        assert.equal(result.has_xy, true);
        assert.deepEqual(result.axes, { x: "X", y: "Y" });
        assert.deepEqual(result.ratings.map(({ x, y }: { x: number; y: number }) => [x, y]), [[1, 2]]);
      }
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

Deno.test("standalone gallery and recommender maps use Import and Rank in JSON and streams", async () => {
  const dir = await Deno.makeTempDir();
  const reviews = new ImportReviews(join(dir, "reviews.sqlite"));
  try {
    const rows = ["1", "2", "3"].map(image_id => ({
      image_id, md5: image_id.repeat(32), sha256: image_id.repeat(64), gallery: "default" as const, label: 1,
    }));
    const [first, second, third] = rows;
    const source = new Monbooru(DEFAULT_SOURCE, ["default"]);
    source.scan = async function* () {
      await Promise.resolve();
      for (const row of rows) {
        yield {
          ...row, id: row.image_id,
          tags: [{ category: "style", name: "3" }, { category: "quality", name: "4" }],
        };
      }
    };
    source.original = md5 => Promise.resolve({
      row: { id: second.image_id, md5 }, bytes: new Uint8Array([1]), mime: "image/png", page: "",
    });
    const worker = new Inference(dir, []);
    const model: ModelInfo = {
      ...testXY, revision: "v0.7", import_mode: "regression", has_rank: true, has_xy: false,
    };
    const activeModels: { xy: ModelInfo | null; import: ModelInfo }[] = [
      { xy: testXY, import: model },
      { xy: null, import: { ...model, has_xy: undefined } },
    ];
    let advertised = activeModels[0];
    worker.info = () => Promise.resolve(advertised);
    worker.predictXY = () => assert.fail("Import/Rank maps cannot score X/Y");
    const scored: string[] = [];
    worker.predictImport = (inputs, revision) => {
      assert.equal(revision, model.revision);
      if (inputs[0].data) {
        assert.deepEqual(inputs.map(({ md5 }) => md5), [second.md5]);
        scored.push(second.md5);
        return Promise.resolve({
          values: { [second.md5]: -2 }, rank: { [second.md5]: -3 },
          std: { [second.md5]: 0.4 }, rank_std: { [second.md5]: 0 }, problem: null,
        });
      }
      assert.deepEqual(inputs.map(({ md5 }) => md5), rows.map(({ md5 }) => md5));
      scored.push(first.md5, third.md5);
      return Promise.resolve({
        values: { [first.md5]: 0, [third.md5]: 1 }, rank: { [first.md5]: 0, [third.md5]: 2 },
        std: { [first.md5]: 0 }, rank_std: { [first.md5]: 0.2 }, problem: null,
      });
    };
    const predictions = new Predictions(worker, () => source, () => source);
    const recommendations = new Recommendations(() => source, predictions, reviews, "", "", false);
    recommendations.trainingImages = () => Promise.resolve(rows);
    const router = new Router();
    registerMaps(router, new Annotation(new Ratings(dir), [], async () => {}), recommendations, predictions);
    Object.assign(worker, {
      discoverConcepts: ({ head, axis }: { head: string; axis: string }) => Promise.resolve({ head, axis }),
    });
    for (const axis of [undefined, "rank"]) {
      const concepts = await (await postJson(router, "concepts/discover", { axis })).json();
      assert.deepEqual(concepts, { head: "import", axis: axis ?? "import" });
    }
    const expected = [
      { x: 0, y: 0, import_score: 0, rank: 0, std: 0, rank_std: 0.2 },
      { x: -2, y: -3, import_score: -2, rank: -3, std: 0.4, rank_std: 0 },
      { x: 1, y: 2, import_score: 1, rank: 2, std: null, rank_std: null },
    ];
    for (const info of activeModels) {
      advertised = info;
      for (const collection of ["default", "recommender"]) {
        for (const stream of [false, true]) {
          for (const colors of [false, true]) {
            scored.length = 0;
            const response = await router.respond(new Request(
              `http://localhost/api/map/${collection}?stream=${Number(stream)}&colors=${Number(colors)}`,
            ));
            assert.equal(response.status, 200);
            const frames = stream
              ? (await response.text()).trim().split("\n").map(line => JSON.parse(line))
              : [await response.json()];
            const [meta] = frames;
            const points = stream ? frames.filter(frame => frame.kind === "map-points") : [meta];
            assert.deepEqual(meta.axes, { x: "Import", y: "Rank" });
            assert.equal(meta.has_xy, false);
            assert.equal(meta.has_rank, true);
            assert.equal(points.at(-1).total, rows.length);
            assert.equal(points.at(-1).warning, null);
            const ratings = points.flatMap(frame => frame.ratings).sort((a, b) => a.md5.localeCompare(b.md5));
            assert.deepEqual(ratings.map(row => row.md5), rows.map(({ md5 }) => md5));
            assert.deepEqual(ratings.map(({ x, y, import_score, rank, std, rank_std }) =>
              ({ x, y, import_score, rank, std, rank_std })), expected);
            assert(ratings.every(row => !("sha256" in row) && !("xy_source" in row)));
            const forecasts = stream ? frames.filter(frame => frame.kind === "import") : [meta.recommendations].filter(Boolean);
            assert.equal(forecasts.length > 0, colors);
            if (colors) {
              const scores = Object.assign({}, ...forecasts.map(frame => frame.predictions));
              assert.equal(scores[second.md5].rank_std, 0);
              assert.equal(scores[first.md5].std, 0);
              if (stream) assert.equal(forecasts.at(-1).pending, 0);
            }
            assert.deepEqual(scored, [first.md5, third.md5, second.md5]);
          }
        }
      }
    }
    advertised = { xy: null, import: testXY };
    const legacy = await router.respond(new Request("http://localhost/api/map/default?colors=0"));
    const { ratings } = await legacy.json();
    assert.deepEqual(ratings.map(({ x, y, xy_source }: { x: number; y: number; xy_source: string }) =>
      [x, y, xy_source]), rows.map(() => [3, 4, "tags"]));
  } finally { reviews.close(); await Deno.remove(dir, { recursive: true }); }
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
    const pending = reader.read();
    const signal = await scoring.promise;
    await reader.cancel();
    assert.equal((await pending).done, true);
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
    rows[0].tags[0].name = "explicit";
    for (const path of ["map", "map/recommender"]) assert.deepEqual((await data(path)).ratings, []);
    rows[0].tags[0].name = "general";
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
    const changes = rows.map(({ id, md5 }) => ({ image_id: id, md5, x: 8, y: 2, previous: { x: 1, y: 2 } }));
    const original = store.export();
    await assert.rejects(postJson(router, "map/ratings", { entries: changes }), { status: 403 });
    assert.equal(store.export(), original);
    assert.equal((await postJson(router, "map/ratings", { entries: changes.slice(0, 1) })).status, 200);
    assert.equal(store.getByMd5(rows[0].md5)?.x, 8);
    sfw = false;
    assert.equal((await data("outliers")).ratings.length, 3);
    const xy = worker.predictXY, oof = worker.oof, predictImport = worker.predictImport;
    worker.predictXY = (...args) => { sfw = true; return xy(...args); };
    worker.oof = () => { sfw = true; return oof(); };
    worker.predictImport = (...args) => { sfw = true; return predictImport(...args); };
    for (const mode of ["final", "oof"]) {
      sfw = false;
      await assert.rejects(get("outliers?prediction=" + mode), { status: 403 });
    }
    sfw = false;
    await assert.rejects(get("map/import"), { status: 403 });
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
    assert.deepEqual(hashes, [md5]);
    assert.equal(field, "md5");
    assert.equal(query, sfw ? "rating:general" : "");
    return Promise.resolve([row]);
  };
  const unexpectedDownload = () => Promise.reject(new Error("Cache hit must not fetch the original"));
  source.original = unexpectedDownload;
  source.file = unexpectedDownload;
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

function postJson(router: Router, path: string, body: object) {
  return router.respond(new Request("http://localhost/api/" + path, {
    method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body),
  }));
}

Deno.test("concept discovery and axis search restrict evidence, exemplars and hits to the SFW gallery scan", async () => {
  const dir = await Deno.makeTempDir();
  const reviews = new ImportReviews(join(dir, "reviews.sqlite"));
  try {
    let sfw = true, empty = false, enableDuringWork = false;
    const source = new Monbooru({ ...DEFAULT_SOURCE, token: "test" }, ["default", "streaming"]);
    const good = "1".repeat(32), streaming = "2".repeat(32), hidden = "3".repeat(32);
    const sha256 = "a".repeat(64);
    const tags = [
      { category: "artist", name: "artist1" }, { category: "general", name: "water" },
      { category: "artist", name: "artist2" },
    ];
    const copyTags = [{ category: "artist", name: "artist2" }, { category: "artist", name: "artist3" }];
    source.scan = async function* (gallery, query, _order, _cursor, _limit, signal) {
      assert(signal);
      assert.equal(query.includes("rating:general"), sfw);
      if (!empty) {
        if (gallery === "default") yield { gallery, id: 1, md5: good, sha256, rating: "general", tags };
        else {
          yield { gallery, id: 2, md5: streaming, sha256, tags: [{ category: "rating", name: "general" }] };
          yield { gallery, id: 7, md5: good, sha256, rating: "general", tags: copyTags };
        }
      }
      yield { gallery, id: 3, md5: hidden, rating: "explicit", tags: [{ category: "artist", name: "hidden" }] };
      yield { gallery, id: 4, md5: "4".repeat(32) };
      yield { gallery, id: 5, md5: "5".repeat(32), rating: "general", is_missing: true };
      yield { gallery, id: 6, md5: "6".repeat(32), rating: "general", tags: [{ category: "rating", name: "explicit" }] };
    };
    const worker = new Inference(dir, []);
    const predictions = new Predictions(worker, () => source, () => source);
    const router = new Router();
    registerMaps(router, new Annotation(new Ratings(dir), [], async () => {}),
      new Recommendations(() => source, predictions, reviews, "", "", false), predictions, () => sfw);
    const discover = (body: object = {}) => postJson(router, "concepts/discover", body);
    const search = (body: object = {}) => postJson(router, "concepts/search-axis", { axis_id: "axis", ...body });
    let calls = 0;
    Object.assign(worker, {
      call(payload: Record<string, unknown>, options: { signal: AbortSignal }) {
        calls++;
        assert(options.signal);
        if (payload.op === "discover_concepts") {
          assert.deepEqual([payload.head, payload.axis, payload.n_axes], ["xy", "x-y", 12]);
          assert.equal(payload.ratings_path, join(dir, "ratings.csv"));
          if (sfw) {
            assert.deepEqual(payload.candidate_md5s, [good, streaming]);
            assert.deepEqual(payload.tags_by_md5, {
              [good]: [...tags, ...copyTags], [streaming]: [{ category: "rating", name: "general" }],
            });
            assert.deepEqual(payload.artists_by_md5, { [good]: ["artist1", "artist2", "artist3"] });
          } else {
            assert.equal(payload.candidate_md5s, undefined);
            assert.deepEqual((payload.artists_by_md5 as Record<string, string[]>)[hidden], ["hidden"]);
          }
          if (enableDuringWork) sfw = true;
          const exemplars = [hidden, good].map(md5 => ({ md5, projection: 0.3 }));
          return Promise.resolve({
            available: true, axes: [{ positive_exemplars: exemplars, negative_exemplars: exemplars }],
            blind_spots: [{ exemplars }],
          });
        }
        assert.equal(payload.op, "search_concept_axis");
        if (empty) {
          assert.deepEqual(payload.candidate_md5s, []);
          if (payload.axis_id === "unknown") return Promise.resolve({ available: true, unknown_axis: true });
          if (payload.axis_id === "expired") return Promise.resolve({ available: false, problem: "Ось устарела" });
          return Promise.resolve({ available: true, results: [] });
        }
        assert.equal(payload.axis_id, "axis");
        if (sfw) {
          const reverse = payload.direction === -1;
          assert.deepEqual(payload.candidate_md5s, reverse ? [good] : [streaming, good]);
          assert.equal(payload.top_k, reverse ? 1 : 24);
        }
        if (enableDuringWork) sfw = true;
        return Promise.resolve({
          available: true, results: [hidden, good, streaming].map(md5 => ({ md5, similarity: 0.9 })),
        });
      },
    });
    const query = { axis: "x-y", candidate_md5s: [hidden], sfw: false, ratings_path: "/untrusted.csv" };
    const result = await (await discover(query)).json();
    const links = {
      md5: good, gallery: "default", image_id: "1", page: `${source.endpoint}/i/${sha256}`,
      preview_url: `/api/import-outliers/thumbnail/1/${good}?gallery=default`,
    };
    for (const list of [result.axes[0].positive_exemplars, result.axes[0].negative_exemplars, result.blind_spots[0].exemplars]) {
      assert.deepEqual(list, [{ ...links, projection: 0.3 }]);
    }
    assert.deepEqual((await (await search({ sfw: false, candidate_md5s: [hidden] })).json()).results, [{
      md5: good, gallery: "streaming", image_id: "7", page: links.page, similarity: 0.9,
      preview_url: `/api/import-outliers/thumbnail/7/${good}?gallery=streaming`,
    }, {
      md5: streaming, gallery: "streaming", image_id: "2", page: links.page, similarity: 0.9,
      preview_url: `/api/import-outliers/thumbnail/2/${streaming}?gallery=streaming`,
    }]);
    assert.deepEqual((await (await search({ gallery: "default", direction: -1, top_k: 1 })).json()).results,
      [{ ...links, similarity: 0.9 }]);
    empty = true;
    assert.equal((await (await discover(query)).json()).analyzed, 0);
    assert.deepEqual((await (await search()).json()).results, []);
    for (const [axis_id, error] of [["unknown", "Ось концептов не найдена"], ["expired", "Ось устарела"]]) {
      const response = await search({ axis_id });
      assert.equal(response.status, 404);
      assert.deepEqual(await response.json(), { error });
    }
    for (const body of [{ head: "import", axis: "x" }, { axis: "z" }, { n_axes: 0 }]) {
      await assert.rejects(discover(body), { status: 400 });
    }
    for (const body of [{ axis_id: "" }, { gallery: "other" }, { direction: 0 }, { top_k: 1.5 }]) {
      await assert.rejects(search(body), { status: 400 });
    }
    assert.equal(calls, 6);
    empty = false;
    enableDuringWork = true;
    sfw = false;
    await assert.rejects(discover(query), { status: 403 });
    sfw = false;
    await assert.rejects(search(), { status: 403 });
  } finally { reviews.close(); await Deno.remove(dir, { recursive: true }); }
});

Deno.test("heatmaps verify Monbooru originals and recheck global SFW after inference", async () => {
  let sfw = true, rating = "explicit", calls = 0, enableDuringWork = false;
  const source = new Monbooru({ ...DEFAULT_SOURCE, token: "test" }, ["default"], undefined, () => sfw);
  const bytes = new Uint8Array([1, 2, 3]);
  const md5 = digest(bytes);
  const target = { gallery: "default", image_id: "42", md5, head: "import", expected_revision: "import-rev" };
  const metadata = { md5, sha256: digest(bytes, "sha256") };
  source.open = (path, gallery) => {
    assert.equal(path, "images/42");
    assert.equal(gallery, "default");
    return Promise.resolve(Response.json({ ...metadata, rating }));
  };
  source.matches = (hashes, _field, query) => {
    if (query) {
      assert.match(query, /rating:general/);
      assert.deepEqual(hashes, [md5]);
    }
    return Promise.resolve([{ id: 42, gallery: "default", md5, rating, sha256: digest(bytes, "sha256") }]);
  };
  source.file = (_row, _thumb, signal) => {
    assert(signal);
    return Promise.resolve({ bytes, mime: "image/png" });
  };
  const worker = new Inference(".", []);
  worker.info = () => Promise.resolve({ xy: testXY, import: null });
  const router = new Router();
  registerModels(router, worker, () => source, () => source);
  const heatmap = (body: object) => postJson(router, "inference/heatmap", body);
  const grid = new Array(48 * 48).fill(0.25);
  Object.assign(worker, {
    call(payload: Record<string, unknown>, options: { signal: AbortSignal }) {
      assert(options.signal);
      calls++;
      assert.equal(payload.op, "patch_heatmap");
      assert.equal(payload.data, "AQID");
      assert.equal(payload.subpixel, 2);
      if (enableDuringWork) sfw = true;
      return Promise.resolve({
        available: true, head: payload.head, model_revision: payload.expected_revision ?? null,
        grid_rows: 48, grid_cols: 48, combined: grid, dino: grid, siglip: grid,
        dino_share: 0.5, siglip_share: 0.5, content_box: [0, 0.1, 1, 0.9],
      });
    },
  });
  await assert.rejects(heatmap({ ...target, sfw: false }), { status: 403 });
  await assert.rejects(heatmap({ data: "AQID", sfw: false, rating: "general" }), { status: 403 });
  rating = "";
  await assert.rejects(heatmap({ md5 }), { status: 403 });
  rating = "general";
  await assert.rejects(heatmap({ ...target, md5: "f".repeat(32) }), { status: 409 });
  // The downloaded bytes match the caller's MD5 but contradict the rated record.
  for (const field of ["md5", "sha256"] as const) {
    const correct = metadata[field];
    metadata[field] = "f".repeat(correct.length);
    await assert.rejects(heatmap(target), { status: 409, message: "Хеш оригинала отличается от записи в Monbooru." });
    metadata[field] = correct;
  }
  for (const body of [{}, { head: "xy", md5 }, { data: "!" }, { ...target, data: "AQID" }, { md5, expected_revision: 3 }]) {
    await assert.rejects(heatmap(body), { status: 400 });
  }
  for (const subpixel of [1, 3, null, "2"]) {
    await assert.rejects(heatmap({ ...target, subpixel }), { status: 400 });
  }
  assert.equal(calls, 0);
  const result = await (await heatmap(target)).json();
  assert.equal(result.head, "import");
  assert.equal(result.model_revision, target.expected_revision);
  assert.deepEqual(result.combined, grid);
  assert.deepEqual(result.content_box, [0, 0.1, 1, 0.9]);
  assert.equal((await (await heatmap({ md5 })).json()).head, "x");
  assert.equal((await heatmap({ md5, gallery: "default" })).status, 200);
  assert.equal((await heatmap({ md5, image_id: "42" })).status, 200);
  await assert.rejects(heatmap({ md5, gallery: "streaming" }), { status: 404 });
  const upload = await (await heatmap({ data: "AQID", head: "y", expected_revision: "xy-rev" })).json();
  assert.equal(upload.head, "y");
  assert.equal(upload.model_revision, "xy-rev");
  sfw = false;
  rating = "explicit";
  assert.equal((await (await heatmap({ data: "AQID", head: "y" })).json()).head, "y");
  enableDuringWork = true;
  await assert.rejects(heatmap({ md5 }), { status: 403 });
  sfw = false;
  await assert.rejects(heatmap({ data: "AQID" }), { status: 403 });
  assert.equal(calls, 8);
});

function postFile(router: Router, bytes: Uint8Array<ArrayBuffer>) {
  return router.respond(new Request("http://localhost/api/inference/file?sfw=0&rating=general", {
    method: "POST", headers: { "content-type": "application/octet-stream" }, body: bytes,
  }));
}

const testXY: ModelInfo = {
  revision: "xy", encoder_name: "test", image_size: 384, fusion: true, backbone: "test",
  axes: { x: "X", y: "Y" }, oof_available: false, threshold: null, uncertainty: null,
};

Deno.test("SFW local inference verifies uploaded bytes before scoring and fails closed offline", async () => {
  const router = new Router();
  const worker = new Inference(".", []);
  const source = new Monbooru({ ...DEFAULT_SOURCE, token: "test" }, ["default"], undefined, true);
  registerModels(router, worker, () => source, () => source);
  const bytes = new Uint8Array([1, 2, 3]);
  const md5 = digest(bytes), sha256 = digest(bytes, "sha256");
  const row = { id: 1, md5, sha256, rating: "general" };
  const denied = {
    status: 403, message: "В режиме SFW локальная загрузка разрешена только для проверенных general-изображений",
  };
  const calls: string[] = [];
  Object.assign(worker, {
    call({ op }: { op: string }) {
      calls.push(op);
      if (op === "info") return Promise.resolve({ xy: testXY, import: null });
      if (op === "preview") return Promise.resolve("preview");
      return Promise.resolve({ values: { [md5]: { x: 1, y: 2 } }, activations: {} });
    },
  });
  for (const change of [
    { rating: "explicit" }, { is_missing: true }, { md5: "a".repeat(32) }, { sha256: "b".repeat(64) },
  ]) {
    source.matches = () => Promise.resolve([{ ...row, ...change }]);
    await assert.rejects(postFile(router, bytes), denied);
  }
  source.matches = () => Promise.reject(new HttpError(502, "offline"));
  await assert.rejects(postFile(router, bytes), denied);
  source.config.token = "";
  source.matches = (hashes, field, query, signal) => {
    assert.deepEqual(hashes, [md5]);
    assert.equal(field, "md5");
    assert.equal(query, "rating:general");
    assert(signal);
    return Promise.resolve([row]);
  };
  await assert.rejects(postFile(router, bytes), denied);
  assert.deepEqual(calls, []);
  source.config.token = "test";
  const result = await (await postFile(router, bytes)).json();
  assert.deepEqual([result.md5, result.preview, result.x, result.y], [md5, "preview", 1, 2]);
  assert.deepEqual(calls, ["info", "inspect", "preview"]);
});

Deno.test("concepts, heatmaps and local inference reject SFW version changes during body reads and worker calls", async () => {
  const dir = await Deno.makeTempDir();
  const reviews = new ImportReviews(join(dir, "reviews.sqlite"));
  try {
    const sfw = new SfwState(dir);
    const isSfw = () => sfw.enabled();
    const source = new Monbooru({ ...DEFAULT_SOURCE, token: "test" }, ["default"], undefined, isSfw);
    const bytes = new Uint8Array([1, 2, 3]);
    const md5 = digest(bytes);
    const row = { id: 1, md5, rating: "general" };
    source.scan = async function* (gallery) { yield { ...row, gallery }; };
    source.matches = () => Promise.resolve([row]);
    const worker = new Inference(dir, []);
    const predictions = new Predictions(worker, () => source, () => source);
    const router = new Router();
    // Match main.ts registration order, including its boolean-only map callback.
    registerMaps(router, new Annotation(new Ratings(dir), [], async () => {}),
      new Recommendations(() => source, predictions, reviews, "", "", false), predictions, isSfw);
    registerModels(router, worker, () => source, () => source, sfw);
    const toggleTwice = () => {
      sfw.set(!isSfw());
      sfw.set(!isSfw());
    };
    const calls: string[] = [];
    worker.info = () => Promise.resolve({ xy: testXY, import: null });
    Object.assign(worker, {
      call({ op }: { op: string }) {
        if (op === "inspect") return Promise.resolve({ values: { [md5]: { x: 1, y: 2 } }, activations: {} });
        calls.push(op);
        toggleTwice();
        if (op === "preview") return Promise.resolve("preview");
        return Promise.resolve({ available: true, axes: [], blind_spots: [], results: [] });
      },
    });
    const requests = [
      () => postJson(router, "concepts/discover", {}),
      () => postJson(router, "concepts/search-axis", { axis_id: "axis" }),
      () => postJson(router, "inference/heatmap", { data: "AQID" }),
      () => postFile(router, bytes),
    ];
    const stale = { status: 403, message: "Режим SFW изменился во время запроса — повторите запрос" };
    for (const send of requests) {
      const pending = send();
      toggleTwice();
      await assert.rejects(pending, stale);
    }
    assert.deepEqual(calls, []);
    for (const enabled of [false, true]) {
      sfw.set(enabled);
      for (const send of requests) await assert.rejects(send(), stale);
      assert.deepEqual(calls.splice(0), ["discover_concepts", "search_concept_axis", "patch_heatmap", "preview"]);
    }
  } finally { reviews.close(); await Deno.remove(dir, { recursive: true }); }
});

Deno.test("map JSON and NDJSON skip empty hashes and reject stale gallery, scoring and import frames", async () => {
  const dir = await Deno.makeTempDir();
  const reviews = new ImportReviews(join(dir, "reviews.sqlite"));
  try {
    const store = new Ratings(dir), md5 = "1".repeat(32);
    store.saveOne({ image_id: "1", md5, x: 1, y: 2, timestamp: "" });
    const annotation = new Annotation(store, ["default"], async () => {});
    const source = annotation.source(), worker = new Inference(dir, []);
    const predictions = new Predictions(worker, () => source, () => source);
    const recs = new Recommendations(() => source, predictions, reviews, "", "", false);
    const router = new Router();
    let version = 0, flipAt = "";
    const flip = (stage: string) => { if (stage === flipAt) version += 2; };
    registerMaps(router, annotation, recs, predictions, () => false, () => version);
    worker.info = () => {
      flip("info");
      return Promise.resolve({ xy: testXY, import: testXY });
    };
    source.scan = async function* () {
      yield { id: 2, md5: "", gallery: "default" };
      flip("scan");
      yield { id: 1, md5, sha256: "1".repeat(64), gallery: "default" };
    };
    worker.predictXY = () => {
      flip("xy");
      return Promise.resolve({ values: { [md5]: { x: 1, y: 2 } }, problem: null });
    };
    worker.predictImport = () => {
      flip("import");
      return Promise.resolve({ values: { [md5]: 0.8 }, problem: null });
    };
    const get = (path: string) => router.respond(new Request("http://localhost/api/map" + path));
    const data = await (await get("/default")).json();
    assert.equal(data.total, 1);
    assert.equal(data.ratings[0].md5, md5);
    const training = await (await get("/recommender")).json();
    assert.equal(training.total, 1);
    assert.equal(training.ratings[0].md5, md5);
    const frames = (await (await get("/default?stream=1")).text()).trim().split("\n").map(line => JSON.parse(line));
    assert.deepEqual(frames.flatMap(frame => frame.ratings ?? []).map(row => row.md5), [md5]);
    assert.equal(frames.find(frame => frame.loading === false).total, 1);
    flipAt = "info";
    await assert.rejects(get("/import"), { status: 403 });
    for (const [path, stages] of [
      ["/default", ["scan", "xy", "import"]], ["/recommender", ["xy", "import"]], ["", ["import"]],
    ] as const) {
      for (flipAt of stages) {
        if (path) await assert.rejects(get(path), { status: 403 });
        const response = await get(path + "?stream=1&colors=1");
        await assert.rejects(response.text(), { status: 403 });
      }
    }
    flipAt = "";
    const pending = get("");
    version += 2;
    await assert.rejects(pending, { status: 403 });
  } finally { reviews.close(); await Deno.remove(dir, { recursive: true }); }
});

Deno.test("outliers reject a reload during OOF or final scoring", async () => {
  const dir = await Deno.makeTempDir();
  const reviews = new ImportReviews(join(dir, "reviews.sqlite"));
  try {
    const store = new Ratings(dir), md5 = "a".repeat(32);
    store.saveOne({ image_id: "1", md5, x: 1, y: 2, timestamp: "" });
    const annotation = new Annotation(store, [], async () => {});
    const source = () => annotation.source(), worker = new Inference(dir, []);
    const model = { ...testXY, oof_available: true };
    worker.info = () => Promise.resolve({ xy: model, import: null });
    const reload = () => {
      model.revision += "-new";
      return { [md5]: { x: 3, y: 4 } };
    };
    worker.oof = () => Promise.resolve(reload());
    worker.predictXY = () => Promise.resolve({ values: reload(), problem: null });
    const predictions = new Predictions(worker, source, source), router = new Router();
    registerMaps(router, annotation, new Recommendations(source, predictions, reviews, "", "", false), predictions);
    for (const mode of ["auto", "oof", "final"]) {
      await assert.rejects(router.respond(new Request("http://localhost/api/outliers?prediction=" + mode)), { status: 409 });
    }
  } finally { reviews.close(); await Deno.remove(dir, { recursive: true }); }
});

Deno.test("concept metadata reuses only complete non-SFW scans for 30 seconds in the same scope", async () => {
  const dir = await Deno.makeTempDir();
  const reviews = new ImportReviews(join(dir, "reviews.sqlite"));
  const now = Date.now;
  try {
    let time = now(), scans = 0, version = 0, sfw = false, fail = false;
    Date.now = () => time;
    const config = { ...DEFAULT_SOURCE, token: "test" }, galleries = ["default"];
    let abort: AbortController | undefined;
    const paused = Promise.withResolvers<void>(), resume = Promise.withResolvers<void>();
    let pauseNext = false;
    const source = () => {
      const current = new Monbooru(config, galleries);
      current.scan = async function* (gallery) {
        scans++;
        yield { gallery, id: 1, md5: "a".repeat(32), rating: "general", tags: [{ category: "artist", name: String(scans) }] };
        if (pauseNext) {
          pauseNext = false;
          paused.resolve();
          await resume.promise;
        }
        if (fail) throw new HttpError(502, "scan failed");
        abort?.abort();
      };
      return current;
    };
    const worker = new Inference(dir, []), router = new Router();
    worker.info = () => Promise.resolve({ xy: testXY, import: null });
    const predictions = new Predictions(worker, source, source);
    registerMaps(router, new Annotation(new Ratings(dir), [], async () => {}),
      new Recommendations(source, predictions, reviews, "", "", false), predictions, () => sfw, () => version);
    Object.assign(worker, {
      discoverConcepts({ artists_by_md5 }: { artists_by_md5: Record<string, string[]> }) {
        return Promise.resolve({ axes: [], blind_spots: [], artist: artists_by_md5["a".repeat(32)][0] });
      },
    });
    const discover = async () => (await (await router.respond(new Request("http://localhost/api/concepts/discover", {
      method: "POST", headers: { "content-type": "application/json" }, body: "{}", signal: abort?.signal,
    }))).json()).artist;
    assert.equal(await discover(), "1");
    time += 29_999;
    assert.equal(await discover(), "1");
    time++;
    assert.equal(await discover(), "2");
    config.token = "new";
    assert.equal(await discover(), "3");
    galleries[0] = "streaming";
    assert.equal(await discover(), "4");
    config.url += "/new";
    assert.equal(await discover(), "5");
    version += 2;
    assert.equal(await discover(), "6");
    sfw = true;
    assert.equal(await discover(), "7");
    assert.equal(await discover(), "8");
    sfw = false;
    version++;
    fail = true;
    await assert.rejects(discover(), { status: 502 });
    fail = false;
    abort = new AbortController();
    await assert.rejects(discover(), { name: "AbortError" });
    abort = undefined;
    assert.equal(await discover(), "11");
    assert.equal(await discover(), "11");
    time += 30_000;
    pauseNext = true;
    const older = discover();
    await paused.promise;
    assert.equal(await discover(), "13");
    resume.resolve();
    assert.equal(await older, "12");
    assert.equal(await discover(), "13");
    assert.equal(scans, 13);
  } finally { Date.now = now; reviews.close(); await Deno.remove(dir, { recursive: true }); }
});
