import assert from "node:assert/strict";
import { HttpError } from "./http.ts";
import { Inference, type ModelInfo } from "./inference.ts";
import { Monbooru } from "./monbooru.ts";
import { guardedNdjson, importCategory, importFrame, Predictions } from "./predict.ts";
import { DEFAULT_SOURCE } from "./storage.ts";

Deno.test("import frames use model-specific defaults and preserve custom bounds and uncertainty", () => {
  const model: ModelInfo = {
    revision: "r", encoder_name: "test", image_size: 384, fusion: true, backbone: "fusion-v03",
    axes: { x: "X", y: "Y" }, oof_available: false, threshold: null, uncertainty: null,
  };
  const legacy = importFrame(model, { a: 0.25 });
  assert.equal(legacy.mode, "classification");
  assert.deepEqual(legacy.score_range, [0, 1]);
  assert.equal(legacy.threshold, 0.5);
  assert.equal(legacy.predictions.a.category, "rejected");
  model.import_mode = "regression";
  const arena = importFrame(model, { a: 0.25, b: -10, c: 0 });
  assert.equal(arena.mode, "regression");
  assert.deepEqual(arena.score_range, [-10, 10]);
  assert.equal(arena.threshold, 0);
  assert.deepEqual(arena.predictions, {
    a: { score: 0.25, category: "recommended" },
    b: { score: -10, category: "rejected" },
    c: { score: 0, category: "recommended" },
  });
  model.threshold = -2;
  model.score_range = [-5, 5];
  model.uncertainty = [-3, -1];
  assert.deepEqual(importFrame(model).score_range, [-5, 5]);
  assert.equal(importFrame(model).threshold, -2);
  assert.equal(importCategory(-3, model), "uncertain");
  assert.equal(importCategory(-0.5, model), "recommended");
});

Deno.test("MD5 hits skip the gallery; runtime SHA hits precede verified originals", async () => {
  const source = new Monbooru({ ...DEFAULT_SOURCE, token: "test" }, []);
  const predictions = new Predictions(new Inference(".", []), () => source, () => source);
  const input = (id: number) => ({ md5: String(id).repeat(32), image_id: String(id) });
  const [cached, runtime, absent, known] = [1, 2, 3, 4].map(input);
  const sha256 = "a".repeat(64);
  let matches = 0, files = 0;
  source.matches = (ids) => {
    matches++;
    assert.deepEqual(ids, [runtime.md5, absent.md5]);
    return Promise.resolve([{ id: "2", md5: runtime.md5, sha256 }]);
  };
  source.original = md5 => {
    files++;
    assert.equal(md5, absent.md5);
    return Promise.resolve({ bytes: new Uint8Array([1]), mime: "test", row: { id: 3 }, page: "p" });
  };
  const rows = [cached, runtime, absent, known, { ...known, sha256 }];
  const frames = await Array.fromAsync(predictions.batches(rows, inputs => Promise.resolve({
    values: Object.fromEntries(inputs.filter(i => i.md5 === cached.md5 || i.sha256 === sha256 || i.data).map(i => [i.md5, 0])),
    problem: null,
  })));
  assert.equal(matches, 1);
  assert.equal(files, 1);
  assert.deepEqual(frames.map(f => [f.total, f.pending]), [[4, 1], [4, 0]]);
  assert.deepEqual(Object.keys(frames[0].values).sort(), [cached.md5, runtime.md5, known.md5]);
  assert.deepEqual(Object.keys(frames[1].values), [absent.md5]);
  source.matches = () => { return Promise.reject(new HttpError(502, "gallery search unavailable")); };
  const fallback = await Array.fromAsync(predictions.batches([absent], inputs => Promise.resolve({
    values: inputs[0].data ? { [absent.md5]: 1 } : {}, problem: null,
  })));
  assert.equal(fallback.at(-1)?.values[absent.md5], 1);
});

Deno.test("a working fallback gallery clears only that image's download error", async () => {
  const source = new Monbooru(DEFAULT_SOURCE, []);
  const predictions = new Predictions(new Inference(".", []), () => source, () => source);
  const md5 = "1".repeat(32);
  source.original = (_hash, gallery) => gallery === "default"
    ? Promise.reject(new HttpError(404, "missing"))
    : Promise.resolve({ bytes: new Uint8Array([1]), mime: "test", row: { id: 2 }, page: "" });
  const rows = ["default", "streaming"].map(gallery => ({ md5, image_id: "1", gallery }));
  const frames = await Array.fromAsync(predictions.batches(rows, inputs => Promise.resolve({
    values: inputs[0].data ? { [md5]: 0 } : {}, problem: null,
  })));
  assert.equal(frames.at(-1)?.problem, null);
  assert.equal(frames.at(-1)?.values[md5], 0);
});

Deno.test("scorer pins revisions, honors batch limits and falls back per MD5 with ensemble dispersion", async () => {
  const tokenFile = await Deno.makeTempFile();
  const originalFetch = globalThis.fetch;
  try {
    await Deno.writeTextFile(tokenFile, "token\n");
    const worker = new Inference(".", [], { scorerUrl: "http://scorer", scorerTokenFile: tokenFile });
    const [a, b, c] = ["a", "b", "c"].map(char => char.repeat(32));
    const health = {
      status: "ok", rating_revision: "rating", revision: "rust", python_checkpoint_sha256: "checkpoint",
      import_score_mode: "regression", cache_batch_limit: 1,
    };
    const calls: string[][] = [], local: string[][] = [];
    let reload = false, offline = false;
    globalThis.fetch = (url, init) => {
      assert.equal(new Headers(init?.headers).get("authorization"), "Bearer token");
      assert.equal(init?.redirect, "error");
      if (offline) return Promise.resolve(new Response(null, { status: 503 }));
      if (url === "http://scorer/health") return Promise.resolve(Response.json(health));
      assert.equal(url, "http://scorer/score-batch");
      assert.equal(init?.method, "POST");
      const batch = JSON.parse(String(init?.body));
      calls.push(batch.map((row: { md5: string }) => row.md5));
      const revision = reload ? "changed" : health.revision;
      return Promise.resolve(Response.json({ revision, results: batch.map(({ md5 }: { md5: string }) =>
        md5 === b ? { cache_miss: true } : {
          x: 1.234, y: -3, revision, import_score_mode: "regression", import_score: -2, import_std: 0,
        }) }));
    };
    Object.assign(worker, { call: ({ op, rows }: { op: string; rows: { md5: string }[] }) => {
      if (op === "info") return Promise.resolve({
        xy: { revision: "xy", rating_revision: "rating" },
        import: { revision: "import", checkpoint_sha256: "checkpoint", import_mode: "regression" },
      });
      local.push(rows.map(row => row.md5));
      return Promise.resolve({
        values: Object.fromEntries(rows.map(row => [row.md5, { score: 2, std: 0.3 }])), problem: null,
      });
    } });
    await worker.info();
    const result = await worker.predictImport([{ md5: a }, { md5: b }, { md5: c, data: "bytes" }], "import");
    assert.deepEqual(result.values, { [a]: -2, [b]: 2, [c]: 2 });
    assert.deepEqual(result.std, { [a]: 0, [b]: 0.3, [c]: 0.3 });
    assert.deepEqual(local, [[b, c]]);
    assert.deepEqual(calls, [[a], [b]]);
    assert.deepEqual((await worker.predictXY([{ md5: a }], "xy")).values[a], { x: 1.23, y: -3 });
    reload = true;
    const fallback = () => worker.predictImport([{ md5: a }], "import");
    assert.equal((await fallback()).values[a], 2);
    reload = false;
    health.python_checkpoint_sha256 = "stale";
    assert.equal((await fallback()).values[a], 2);
    offline = true;
    assert.equal((await fallback()).values[a], 2);
    assert.deepEqual(calls, [[a], [b], [a], [a]]);
    assert.deepEqual(local, [[b, c], [a], [a], [a]]);
  } finally {
    globalThis.fetch = originalFetch;
    await Deno.remove(tokenFile);
  }
});

Deno.test("guarded NDJSON never prefetches a restricted frame between reads", async () => {
  let stale = false, produced = 0, closed = false;
  const response = guardedNdjson(async function* () {
    try {
      yield { frame: ++produced };
      yield { frame: ++produced };
    } finally {
      closed = true;
    }
  }, new AbortController().signal, () => {
    if (stale) throw new HttpError(403, "SFW changed");
  });
  const reader = response.body!.getReader();
  assert.equal(new TextDecoder().decode((await reader.read()).value), '{"frame":1}\n');
  await new Promise(resolve => setTimeout(resolve, 0));
  stale = true;
  await assert.rejects(reader.read(), { status: 403 });
  assert.equal(produced, 1);
  assert(closed);
});

Deno.test("a stale SFW guard stops the prediction batch before fallback downloads or publication", async () => {
  const source = new Monbooru({ ...DEFAULT_SOURCE, token: "test" }, ["default"]);
  const predictions = new Predictions(new Inference(".", []), () => source, () => source);
  const md5 = "a".repeat(32), rows = [{ md5, image_id: "1", gallery: "default" }];
  let stale = false, originals = 0;
  const guard = () => { if (stale) throw new HttpError(403, "SFW changed"); };
  source.matches = () => {
    stale = true;
    return Promise.resolve([]);
  };
  source.original = () => {
    originals++;
    return Promise.reject(new HttpError(404, "missing"));
  };
  const miss = () => Promise.resolve({ values: {}, problem: null });
  await assert.rejects(predictions.batches(rows, miss, 1, undefined, guard).next(), { status: 403 });
  assert.equal(originals, 0);
  stale = false;
  const hit = () => {
    stale = true;
    return Promise.resolve({ values: { [md5]: 0.9 }, problem: null });
  };
  await assert.rejects(predictions.batches(rows, hit, 1, undefined, guard).next(), { status: 403 });
});
