import assert from "node:assert/strict";
import { join } from "node:path";
import { Annotation } from "./annotation.ts";
import { key, Router } from "./http.ts";
import { Inference } from "./inference.ts";
import { Predictions } from "./predict.ts";
import { Recommendations } from "./recommendations.ts";
import { pairWindows, phashPairs, registerSimilar } from "./similar.ts";
import { Ratings, ImportReviews } from "./storage.ts";

Deno.test("similar removal checks every duplicate under lock and undoes legacy timestamps", async () => {
  const dir = Deno.makeTempDirSync();
  const reviews = new ImportReviews(join(dir, "reviews.sqlite"));
  try {
    const store = new Ratings(dir);
    const a = "a".repeat(32), b = "b".repeat(32), phash = "1".repeat(16);
    const csv = [
      "image_id,md5,x,y,timestamp,phash",
      `1,${a},1,2,2026-01-01 10:15:00.123456+0300,${phash}`,
      `2,${a},3,2,2026-01-02T10:15:00,${phash}`,
      `2,${a},5,2,2026-01-03T10:15:00.001,${phash}`,
      `3,${b},0,0,2026-01-01T10:15,${phash}`,
      `4,${b},-4,2,2026-01-02 10:15:00-03:00,${phash}`,
      "",
    ].join("\r\n");
    Deno.writeTextFileSync(store.csvPath, csv);
    const annotation = new Annotation(store, [], async () => {}, reviews);
    let beforeCommit = () => {};
    let version = 0, sfw = false;
    annotation.details = entries => {
      beforeCommit();
      return Promise.resolve(new Map(entries.map(row => [key(row), {
        name: row.md5, size: { width: row.md5 === a ? 100 : 200, height: 100, file_size: null },
      }])));
    };
    const worker = new Inference(dir, []);
    const source = () => annotation.source();
    const router = new Router();
    annotation.register(router);
    registerSimilar(router, annotation, new Recommendations(source, new Predictions(worker, source, source),
      reviews, join(dir, "report.csv"), join(dir, "import.pt"), false), worker, () => sfw, () => version);
    const base = "http://localhost/api/";
    const pair = async () => (await (await router.respond(new Request(base + "similar"))).json()).pairs[0];
    const post = (path: string, body: object) => router.respond(new Request(base + path, {
      method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body),
    }));
    const { left, right, smaller, affected_count, affected_revision } = await pair();
    assert.equal([left, right][smaller].md5, a);
    assert.equal(affected_count, 3);
    assert.ok(affected_revision);
    const request = { entries: [left, right], smaller, x: -7 };
    const confirmed = { ...request, affected_count, affected_revision };
    await assert.rejects(post("similar/remove-smaller", request), { status: 409 });
    await assert.rejects(post("similar/remove-smaller", { ...confirmed, affected_count: 2 }), { status: 409 });
    assert.equal(store.export(), csv);

    beforeCommit = () => { version += 2; };
    await assert.rejects(post("similar/save-and-remove", confirmed), { status: 403 });
    beforeCommit = () => { sfw = true; };
    await assert.rejects(post("similar/remove-smaller", confirmed), { status: 403 });
    assert.equal(store.export(), csv);
    sfw = false;

    // The visible point and number of rows stay unchanged while metadata loads.
    const edited = csv.replace(`1,${a},1,2,`, `1,${a},8,2,`);
    beforeCommit = () => Deno.writeTextFileSync(store.csvPath, edited);
    await assert.rejects(post("similar/save-and-remove", confirmed), { status: 409 });
    assert.equal(store.export(), edited);
    beforeCommit = () => {};
    const refreshed = await pair();
    assert.notEqual(refreshed.affected_revision, affected_revision);
    const result = await (await post("similar/save-and-remove", {
      ...confirmed, affected_revision: refreshed.affected_revision,
    })).json();
    assert.equal(result.affected_count, 3);
    assert.equal(result.aliases.length, 2);
    assert.equal(store.getByMd5(a), undefined);
    assert.equal(store.getByMd5(b)?.x, -7);
    assert.equal(store.export().trim().split(/\r?\n/).length, 3);
    const restore = { ...result.removed, aliases: result.aliases, kept: result.kept };
    await assert.rejects(post("rating-restore", { ...restore, timestamp: "invalid" }), { status: 400 });
    for (let i = 0; i < 2; i++) {
      assert.deepEqual(await (await post("rating-restore", restore)).json(), { count: 2 });
      assert.deepEqual(store.export().trim().split(/\r?\n/).sort(), edited.trim().split(/\r?\n/).sort());
    }

    // Single-row requests from older clients need no extra fields.
    store.update(() => {});
    assert.equal((await pair()).affected_count, 1);
    const single = await (await post("similar/remove-smaller", request)).json();
    assert.equal(single.affected_count, 1);
    assert.equal((await post("rating-restore", single.removed)).status, 200);
    assert.equal(store.getByMd5(a)?.timestamp, "2026-01-03T10:15:00.001");
  } finally {
    reviews.close();
    Deno.removeSync(dir, { recursive: true });
  }
});

Deno.test("X/Y embedding pages invalidate on rating, model, source or filter changes", async () => {
  const dir = await Deno.makeTempDir();
  const reviews = new ImportReviews(join(dir, "reviews.sqlite"));
  try {
    const store = new Ratings(dir);
    const row = (i: number) => ({ image_id: String(i), md5: String(i).repeat(32), x: i, y: 0, timestamp: "", phash: "" });
    store.saveOne(row(1)); store.saveOne(row(2));
    const annotation = new Annotation(store, [], async () => {});
    annotation.details = () => Promise.resolve(new Map());
    let revision = "one", scans = 0;
    const worker = new Inference(dir, []);
    worker.info = () => Promise.resolve({ xy: { revision, backbone: "test", encoder_name: "test", image_size: 384,
      axes: { x: "x", y: "y" }, fusion: true, oof_available: false, threshold: null, uncertainty: null }, import: null });
    worker.similarity = (_kind, rows) => {
      scans++;
      return Promise.resolve({ count: 1, page: 1, pages: 1, covered: rows.length, pairs: [{ left: rows[0], right: rows[1] }] });
    };
    const source = () => annotation.source();
    const router = new Router();
    registerSimilar(router, annotation, new Recommendations(source, new Predictions(worker, source, source), reviews,
      join(dir, "report.csv"), join(dir, "import.pt"), false), worker);
    const get = async (extra = "") => (await router.respond(new Request(`http://localhost/api/similar?metric=embedding${extra}`))).json();
    await get(); await get("&page=2"); assert.equal(scans, 1);
    store.saveOne(row(3)); assert.equal((await get()).rated, 3); assert.equal(scans, 2);
    revision = "two"; await get(); assert.equal(scans, 3);
    store.configure({ gallery: "other" }); await get(); assert.equal(scans, 4);
    await get("&min_gap=2"); assert.equal(scans, 5);
  } finally { reviews.close(); await Deno.remove(dir, { recursive: true }); }
});

Deno.test("X/Y embedding similarity skips gallery SHA lookup on MD5 hits and only resolves runtime misses", async () => {
  const dir = await Deno.makeTempDir();
  const reviews = new ImportReviews(join(dir, "reviews.sqlite"));
  try {
    const store = new Ratings(dir);
    store.configure({ token: "test" });
    const row = (i: number) => ({ image_id: String(i), md5: String(i).repeat(32), x: i * 4, y: 0, timestamp: "", phash: "" });
    store.saveOne(row(1)); store.saveOne(row(2));
    const annotation = new Annotation(store, [], async () => {});
    annotation.details = () => Promise.resolve(new Map());
    const matchCalls: string[][] = [];
    const baseSource = annotation.source();
    baseSource.matches = (ids) => {
      matchCalls.push([...ids]);
      return Promise.resolve([{ id: "2", md5: row(2).md5, sha256: "b".repeat(64) }]);
    };
    annotation.source = () => baseSource;
    const worker = new Inference(dir, []);
    worker.info = () => Promise.resolve({
      xy: {
        revision: "r1", backbone: "fusion-v03", encoder_name: "test", image_size: 384,
        axes: { x: "x", y: "y" }, fusion: true, oof_available: false, threshold: null, uncertainty: null,
      },
      import: null,
    });
    let reportMissing = false;
    worker.similarity = (_kind, rows) => {
      if (reportMissing && !rows.some((r) => r.sha256 === "b".repeat(64))) {
        return Promise.resolve({ count: 0, page: 1, pages: 1, covered: 1, pairs: [], missing: [row(2).md5] });
      }
      return Promise.resolve({ count: 1, page: 1, pages: 1, covered: rows.length, pairs: [{ left: rows[0], right: rows[1] }] });
    };
    const router = new Router();
    registerSimilar(router, annotation, new Recommendations(() => baseSource, new Predictions(worker, () => baseSource, () => baseSource),
      reviews, join(dir, "report.csv"), join(dir, "import.pt"), false), worker);
    const get = async (extra = "") => (await router.respond(new Request(`http://localhost/api/similar?metric=embedding${extra}`))).json();

    // Full MD5 hit: zero gallery SHA lookups.
    const hit = await get();
    assert.equal(hit.covered, 2);
    assert.deepEqual(matchCalls, []);

    // Partial runtime-cache miss: only missing MD5 is resolved via Monbooru.
    reportMissing = true;
    const retried = await get("&min_gap=2");
    assert.equal(retried.covered, 2);
    assert.deepEqual(matchCalls, [[row(2).md5]]);
    assert.equal("missing" in retried, false);
  } finally { reviews.close(); await Deno.remove(dir, { recursive: true }); }
});

Deno.test("cached pHash windows match direct pages through ties, partial windows and overflow", async () => {
  const rows = Array.from({ length: 65 }, (_, i) => ({ image_id: String(i + 1), md5: i.toString(16).padStart(32, "0"),
    gallery: "default" as const, label: i % 2, phash: (i % 7).toString(16).padStart(16, "0") }));
  const window = pairWindows<typeof rows[number]>();
  let scans = 0;
  for (const page of [1, 2, 32, 33, 34, 10000]) {
    const result = await window(rows, [64], page, rows.length, (w, size) => {
      scans++;
      return Promise.resolve(phashPairs(rows, "recommender", "both", 64, 0, w, size));
    });
    assert.deepEqual(result, phashPairs(rows, "recommender", "both", 64, 0, page));
  }
  assert.equal(scans, 3);
});

Deno.test("pair windows coalesce in-flight searches and discard stale keys and failures", async () => {
  const window = pairWindows<number>(), snapshot = {};
  const first = Promise.withResolvers<{ count: number; covered: number; pairs: [] }>();
  const a = window(snapshot, [1], 1, 1, () => first.promise);
  const b = window(snapshot, [1], 2, 1, () => { throw Error("duplicate"); });
  first.resolve({ count: 0, covered: 1, pairs: [] });
  assert.deepEqual(await a, await b);
  await assert.rejects(window(snapshot, [2], 1, 1, () => Promise.reject(Error("stale revision"))));
  assert.equal((await window(snapshot, [2], 1, 1, () => Promise.resolve({ count: 1, covered: 2, pairs: [{ left: 1, right: 2 }] }))).count, 1);
});

Deno.test("pHash worker pages agree with exhaustive stable ordering, including ties and last page", async () => {
  const rows = Array.from(
    { length: 121 },
    (_, i) => ({
      image_id: String(i + 1),
      md5: i.toString(16).padStart(32, "0"),
      phash: (i % 5).toString(16).padStart(16, "0"),
      x: i % 7,
      y: i % 3,
      timestamp: "",
    }),
  );
  const all = rows.flatMap((left, i) =>
    rows.slice(i + 1).map((right) => ({
      left,
      right,
      gap: Math.hypot(left.x - right.x, left.y - right.y),
      bits: (parseInt(left.phash, 16) ^ parseInt(right.phash, 16)).toString(2).replaceAll("0", "").length,
    }))
  ).filter((p) => p.gap > 0).sort((a, b) => b.gap - a.gap || a.bits - b.bits);
  const worker = new Worker(new URL("./phash-worker.ts", import.meta.url).href, { type: "module" });
  try {
    for (const page of [1, 3, 347, 10000]) {
      const result = await new Promise<ReturnType<typeof phashPairs>>((resolve, reject) => {
        worker.onmessage = (e) => resolve(e.data);
        worker.onerror = (e) => reject(e.message);
        worker.postMessage([rows, "xy", "both", 64, 0, page]);
      });
      assert.equal(result.count, all.length);
      const offset = (Math.min(page, Math.ceil(all.length / 12)) - 1) * 12;
      assert.deepEqual(result.pairs, all.slice(offset, offset + 12));
    }
  } finally {
    worker.terminate();
  }
});

Deno.test("global SFW verifies both sides of similar pairs and originals across mode changes", async () => {
  const dir = await Deno.makeTempDir();
  const reviews = new ImportReviews(join(dir, "reviews.sqlite"));
  try {
    let sfw = false;
    const store = new Ratings(dir);
    const training = [1, 2, 3, 4].map(i => ({
      image_id: String(i), md5: String(i).repeat(32), gallery: "default" as const,
      phash: "1".repeat(16), label: i % 2,
    }));
    for (const { image_id, md5, phash } of training) {
      store.saveOne({ image_id, md5, phash, x: Number(image_id) * 2, y: 1, timestamp: "" });
    }
    const annotation = new Annotation(store, ["default"], async () => {});
    annotation.details = () => Promise.resolve(new Map());
    const source = annotation.source();
    annotation.source = () => source;
    const ratings = ["general", "general", "explicit", ""];
    source.matches = (hashes, field, query) => {
      assert.equal(field, "md5");
      assert.equal(query, "rating:general");
      return Promise.resolve(training.map(({ image_id, md5, gallery }, i) => ({
        id: image_id, md5, gallery, rating: ratings[i],
      })).filter(row => hashes.includes(row.md5)));
    };
    source.original = md5 => Promise.resolve({
      bytes: new Uint8Array([1]), mime: "image/png", page: "", row: { id: 1, md5 },
    });
    const worker = new Inference(dir, []);
    worker.info = () => Promise.resolve({ xy: { revision: "r", backbone: "test", encoder_name: "test", image_size: 384,
      axes: { x: "x", y: "y" }, fusion: true, oof_available: false, threshold: null, uncertainty: null }, import: null });
    worker.similarity = (_kind, rows) => Promise.resolve({
      count: 1, page: 1, pages: 1, covered: rows.length, pairs: [{ left: rows[0], right: rows.at(-1)! }],
    });
    const recommendations = new Recommendations(() => source, new Predictions(worker, () => source, () => source),
      reviews, join(dir, "report.csv"), join(dir, "import.pt"), false);
    recommendations.trainingImages = () => Promise.resolve(training);
    const router = new Router();
    registerSimilar(router, annotation, recommendations, worker, () => sfw);
    const get = (path: string) => router.respond(new Request("http://localhost/api/similar" + path));
    for (const mode of ["xy", "recommender"]) {
      for (const metric of ["embedding", "phash"]) {
        const data = async () => (await get(`?mode=${mode}&metric=${metric}&min_gap=1`)).json();
        sfw = false;
        assert.equal((await data()).rated, 4);
        sfw = true;
        const result = await data();
        assert.equal(result.rated, 2);
        assert.equal(result.count, 1);
        assert.equal(result.pairs.length, 1);
        const [{ left, right }] = result.pairs;
        assert.deepEqual([left.image_id, right.image_id].sort(), ["1", "2"]);
      }
    }
    const matches = source.matches;
    source.matches = async (...args) => [
      ...await matches(...args),
      { id: 3, md5: training[2].md5, gallery: "streaming", rating: "general" },
      { id: 5, md5: training[3].md5, gallery: "default", rating: "general" },
    ];
    for (const metric of ["embedding", "phash"]) {
      const result = await (await get(`?mode=recommender&metric=${metric}`)).json();
      assert.equal(result.rated, 2);
      assert.deepEqual(result.pairs.map((pair: { right: { image_id: string } }) => pair.right.image_id), ["2"]);
    }
    source.matches = matches;
    const similarity = worker.similarity;
    worker.similarity = (...args) => {
      sfw = true;
      return similarity(...args);
    };
    for (const mode of ["xy", "recommender"]) {
      sfw = false;
      const result = await (await get(`?mode=${mode}&metric=embedding&min_similarity=80`)).json();
      assert.equal(sfw, true);
      assert.deepEqual(result.pairs, []);
      assert.equal(result.count, 0);
      assert.equal(result.rated, 0);
    }
    for (const query of ["", "?gallery=default"]) {
      const asset = (i: number) => get(`/original/${training[i].image_id}/${training[i].md5}${query}`);
      assert.equal((await asset(0)).status, 200);
      for (const i of [2, 3]) await assert.rejects(asset(i), { status: 403 });
    }
    source.original = md5 => {
      sfw = true;
      return Promise.resolve({
        bytes: new Uint8Array([1]), mime: "image/png", page: "", row: { id: 3, md5, rating: "explicit" },
      });
    };
    for (const query of ["", "?gallery=default"]) {
      sfw = false;
      await assert.rejects(get(`/image/3/${training[2].md5}${query}`), { status: 403 });
    }
  } finally { reviews.close(); await Deno.remove(dir, { recursive: true }); }
});

Deno.test("embedding reloads reject stale windows before caching and after details", async () => {
  const dir = await Deno.makeTempDir();
  const reviews = new ImportReviews(join(dir, "reviews.sqlite"));
  try {
    const store = new Ratings(dir);
    const training = [1, 2].map(i => ({
      image_id: String(i), md5: String(i).repeat(32), gallery: "default" as const, label: i % 2,
    }));
    for (const { image_id, md5 } of training) store.saveOne({ image_id, md5, x: 1, y: 2, timestamp: "" });
    const annotation = new Annotation(store, [], async () => {});
    annotation.details = () => Promise.resolve(new Map());
    const source = () => annotation.source(), worker = new Inference(dir, []);
    const recs = new Recommendations(source, new Predictions(worker, source, source), reviews, "", "", false);
    recs.trainingImages = () => Promise.resolve(training);
    const router = new Router();
    registerSimilar(router, annotation, recs, worker);
    const model = { revision: "a", backbone: "test", encoder_name: "test", image_size: 384,
      axes: { x: "x", y: "y" }, fusion: true, oof_available: false, threshold: null, uncertainty: null };
    worker.info = () => Promise.resolve({ xy: model, import: model });
    let calls = 0, reload = false;
    worker.similarity = (_kind, rows) => {
      calls++;
      if (reload) model.revision = "b";
      return Promise.resolve({ count: 1, page: 1, pages: 1, covered: rows.length, pairs: [{ left: rows[0], right: rows[1] }] });
    };
    const get = (mode: string) => router.respond(new Request(`http://localhost/api/similar?metric=embedding&mode=${mode}`));
    for (const mode of ["xy", "recommender"]) {
      calls = 0;
      reload = true;
      await assert.rejects(get(mode), { status: 409 });
      reload = false;
      model.revision = "a";
      assert.equal((await (await get(mode)).json()).count, 1);
      assert.equal((await (await get(mode)).json()).count, 1);
      assert.equal(calls, 2);
    }
    annotation.details = () => {
      model.revision = "b";
      return Promise.resolve(new Map());
    };
    await assert.rejects(get("xy"), { status: 409 });
  } finally { reviews.close(); await Deno.remove(dir, { recursive: true }); }
});
