import assert from "node:assert/strict";
import { join } from "node:path";
import { Annotation } from "./annotation.ts";
import { Router } from "./http.ts";
import { Inference } from "./inference.ts";
import { registerMaps } from "./maps.ts";
import { registerModels } from "./model-routes.ts";
import { options } from "./options.ts";
import { Predictions } from "./predict.ts";
import { Recommendations } from "./recommendations.ts";
import { registerSimilar } from "./similar.ts";
import { ImportReviews, Ratings } from "./storage.ts";

Deno.test("options parses --disable-text-search and --disable-similarity", () => {
  const defaults = options([]);
  assert.equal(defaults.disableTextSearch, false);
  assert.equal(defaults.disableSimilarity, false);
  const disabled = options(["--disable-text-search", "--disable-similarity"]);
  assert.equal(disabled.disableTextSearch, true);
  assert.equal(disabled.disableSimilarity, true);
});

Deno.test("disabled text search and similarity short-circuit without invoking python worker", async () => {
  const dir = Deno.makeTempDirSync();
  const reviews = new ImportReviews(join(dir, "reviews.sqlite"));
  try {
    const store = new Ratings(dir);
    const md5 = "a".repeat(32);
    store.saveOne({ image_id: "1", md5, x: 2, y: 3, timestamp: "", phash: "1".repeat(16) });
    const annotation = new Annotation(store, [], async () => {}, reviews);
    const worker = new Inference(dir, []);
    const info = {
      xy: null,
      import: {
        revision: "r".repeat(24),
        backbone: "fusion-v03",
        encoder_name: "test",
        image_size: 384,
        fusion: true,
        has_xy: false,
        has_rank: true,
        oof_available: false,
        threshold: 0,
        uncertainty: null,
        import_mode: "regression" as const,
      },
    };
    worker.info = () => Promise.resolve(info);
    worker.cachedInfo = () => info;
    worker.semanticSearch = () => {
      throw new Error("semanticSearch must not be called when disabled");
    };
    worker.tasteVocabulary = () => {
      throw new Error("tasteVocabulary must not be called when disabled");
    };
    worker.neighbors = () => {
      throw new Error("neighbors must not be called when disabled");
    };
    worker.similarity = () => {
      throw new Error("similarity must not be called when disabled");
    };
    worker.searchConceptAxis = () => {
      throw new Error("searchConceptAxis must not be called when disabled");
    };
    worker.predictImport = () => Promise.resolve({ values: { [md5]: 1.5 }, problem: null });

    const source = () => annotation.source();
    const predictions = new Predictions(worker, source, source);
    const recommendations = new Recommendations(
      source,
      predictions,
      reviews,
      join(dir, "report.csv"),
      join(dir, "import.pt"),
      false,
      () => false,
      store,
      undefined,
      { disableSimilarity: true },
    );
    const router = new Router();
    registerModels(router, worker, source, source, undefined, undefined, {
      disableTextSearch: true,
      disableSimilarity: true,
    });
    registerMaps(router, annotation, recommendations, predictions, () => false, () => 0, {
      disableTextSearch: true,
      disableSimilarity: true,
    });
    registerSimilar(router, annotation, recommendations, worker, () => false, () => 0, {
      disableSimilarity: true,
    });
    recommendations.register(router);

    const cfgRes = await router.respond(new Request("http://localhost/api/config"));
    assert.equal(cfgRes.status, 200);
    const cfg = await cfgRes.json();
    assert.equal(cfg.text_search_enabled, false);
    assert.equal(cfg.similarity_enabled, false);

    const semRes = await router.respond(new Request("http://localhost/api/search/semantic", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ query: "night sky" }),
    }));
    assert.equal(semRes.status, 200);
    const sem = await semRes.json();
    assert.equal(sem.available, false);
    assert.equal(sem.coverage, 0);

    const tasteRes = await router.respond(new Request("http://localhost/api/search/taste-vocabulary"));
    assert.equal(tasteRes.status, 200);
    const taste = await tasteRes.json();
    assert.equal(taste.available, false);
    assert.deepEqual(taste.concepts, []);

    const axisRes = await router.respond(new Request("http://localhost/api/concepts/search-axis", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ axis_id: "x:0:abc", direction: 1 }),
    }));
    assert.equal(axisRes.status, 503);

    const explainRes = await router.respond(new Request(`http://localhost/api/explain/${md5}`));
    assert.equal(explainRes.status, 200);
    const explain = await explainRes.json();
    assert.equal(explain.available, true);
    assert.equal(explain.similarity_disabled, true);
    assert.deepEqual(explain.neighbors, []);

    const phashRes = await router.respond(new Request("http://localhost/api/similar?metric=phash"));
    assert.equal(phashRes.status, 200);

    await assert.rejects(
      router.respond(new Request("http://localhost/api/similar?metric=embedding")),
      { status: 503 },
    );
  } finally {
    reviews.close();
    Deno.removeSync(dir, { recursive: true });
  }
});

Deno.test("Inference.patchHeatmap delegates to Rust scorer when supported", async () => {
  const dir = Deno.makeTempDirSync();
  const tokenFile = join(dir, "scorer.token");
  Deno.writeTextFileSync(tokenFile, "a".repeat(32));
  let receivedPath = "";
  let receivedAuth = "";
  let receivedBytes: Uint8Array | null = null;
  const originalFetch = globalThis.fetch;
  globalThis.fetch = (input: string | URL | Request, init?: RequestInit) => {
    const url = new URL(typeof input === "string" ? input : input instanceof URL ? input.href : input.url);
    const headers = new Headers(init?.headers);
    if (url.pathname === "/health") {
      return Promise.resolve(Response.json({
        status: "ok",
        revision: "scorer-rev-1",
        architecture: "0.7",
        has_xy: false,
        has_rank: true,
        import_score_mode: "regression",
        heatmap: true,
      }));
    }
    if (url.pathname === "/v1/heatmap") {
      receivedPath = url.pathname + url.search;
      receivedAuth = headers.get("authorization") ?? "";
      receivedBytes = init?.body instanceof Uint8Array ? new Uint8Array(init.body) : null;
      return Promise.resolve(Response.json({
        available: true,
        problem: null,
        head: "import",
        revision: "scorer-rev-1",
        grid_rows: 48,
        grid_cols: 48,
        combined: Array(48 * 48).fill(0.25),
        dino: Array(48 * 48).fill(0.1),
        siglip: Array(48 * 48).fill(0.15),
        dino_share: 0.4,
        siglip_share: 0.6,
        content_box: [0, 0, 1, 1],
      }));
    }
    return Promise.resolve(new Response("not found", { status: 404 }));
  };
  try {
    const worker = new Inference(dir, [], {
      scorerUrl: "http://127.0.0.1:18457",
      scorerTokenFile: tokenFile,
    });
    const info = {
      xy: null,
      import: {
        revision: "scorer-rev-1",
        backbone: "fusion-v03",
        encoder_name: "test",
        image_size: 384,
        fusion: true,
        has_xy: false,
        has_rank: true,
        oof_available: false,
        threshold: 0,
        uncertainty: null,
        import_mode: "regression" as const,
      },
    };
    worker.info = () => Promise.resolve(info);
    worker.cachedInfo = () => info;
    const bytes = new Uint8Array([1, 2, 3, 4]);
    const result = await worker.patchHeatmap({
      head: "import",
      bytes,
      subpixel: 2,
      expected_revision: "scorer-rev-1",
    });
    assert.equal(result.available, true);
    assert.equal(result.model_revision, "scorer-rev-1");
    assert.equal(result.grid_rows, 48);
    assert.equal(result.grid_cols, 48);
    assert.equal(receivedPath, "/v1/heatmap?head=import&subpixel=2");
    assert.equal(receivedAuth, "Bearer " + "a".repeat(32));
    assert.deepEqual(receivedBytes, bytes);
    // Python child process must never have been spawned.
    assert.equal(worker.hasExited(), false);
  } finally {
    globalThis.fetch = originalFetch;
    Deno.removeSync(dir, { recursive: true });
  }
});
