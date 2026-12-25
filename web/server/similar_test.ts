import assert from "node:assert/strict";
import { join } from "node:path";
import { Annotation } from "./annotation.ts";
import { Router } from "./http.ts";
import { Inference } from "./inference.ts";
import { Predictions } from "./predict.ts";
import { Recommendations } from "./recommendations.ts";
import { pairWindows, phashPairs, registerSimilar } from "./similar.ts";
import { Ratings, ImportReviews } from "./storage.ts";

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
