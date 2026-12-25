import assert from "node:assert/strict";
import { HttpError } from "./http.ts";
import { Inference, type ModelInfo } from "./inference.ts";
import { Monbooru } from "./monbooru.ts";
import { importCategory, importFrame, Predictions } from "./predict.ts";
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
