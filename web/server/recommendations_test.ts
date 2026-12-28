import assert from "node:assert/strict";
import { join } from "node:path";
import { DatabaseSync } from "node:sqlite";
import type { ImportReport } from "../client/contracts.d.ts";
import { ArenaStore } from "./arena-storage.ts";
import { digest, HttpError, Router } from "./http.ts";
import { Inference, type ModelInfo } from "./inference.ts";
import { registerModels } from "./model-routes.ts";
import { type ImageRow, Monbooru } from "./monbooru.ts";
import { Predictions } from "./predict.ts";
import { Recommendations } from "./recommendations.ts";
import { SfwState } from "./sfw.ts";
import { DEFAULT_SOURCE, ImportReviews } from "./storage.ts";

Deno.test("Arena's Elo threshold follows active import model reloads and rejects invalid scales", async () => {
  const dir = await Deno.makeTempDir();
  const reviews = new ImportReviews(join(dir, "reviews.sqlite"));
  try {
    const source = () => new Monbooru(DEFAULT_SOURCE, ["default"]);
    const worker = new Inference(dir, []);
    worker.info = () => Promise.reject(new Error("worker unavailable"));
    const recommendations = new Recommendations(source, new Predictions(worker, source, source), reviews, "", "", false);
    assert.equal(await recommendations.getThresholdElo(), undefined);
    const regression: ModelInfo = {
      revision: "reg1", encoder_name: "test", image_size: 384, fusion: true, backbone: "test",
      axes: { x: "X", y: "Y" }, oof_available: false, threshold: -2.5, uncertainty: null,
      import_mode: "regression", elo_scale: { center: 1600, std: 120, sigma_span: 4 },
    };
    let active: ModelInfo | null = regression;
    worker.info = () => Promise.resolve({ xy: null, import: active });
    assert.equal(await recommendations.getThresholdElo(), 1600 + 120 * 4 * Math.atanh(-0.25));
    worker.cachedInfo = () => ({ xy: null, import: active });
    worker.info = () => assert.fail("should reuse cached model info");
    assert.equal(await recommendations.getThresholdElo(), 1600 + 120 * 4 * Math.atanh(-0.25));
    active = { ...regression, revision: "reg2", threshold: 2, elo_scale: { center: 1500, std: 100 } };
    assert.equal(await recommendations.getThresholdElo(), 1500 + 100 * 3 * Math.atanh(0.2));
    active = { ...regression, threshold: null };
    assert.equal(await recommendations.getThresholdElo(), 1600);
    for (const change of [
      { import_mode: "classification" as const, threshold: 0.5 }, { elo_scale: null }, { threshold: NaN },
      { threshold: 10 }, { threshold: -10 },
      { elo_scale: { center: 1500, std: 0 } }, { elo_scale: { center: 1500, std: 100, sigma_span: -1 } },
    ]) {
      active = { ...regression, ...change };
      assert.equal(await recommendations.getThresholdElo(), undefined);
    }
    active = null;
    assert.equal(await recommendations.getThresholdElo(), undefined);
  } finally { reviews.close(); await Deno.remove(dir, { recursive: true }); }
});

Deno.test("Arena model scores reuse final regression predictions and follow SFW changes", async () => {
  const dir = await Deno.makeTempDir();
  const reviews = new ImportReviews(join(dir, "reviews.sqlite"));
  try {
    const source = () => new Monbooru(DEFAULT_SOURCE, ["default"]);
    const worker = new Inference(dir, []);
    worker.info = () => Promise.reject(new Error("worker unavailable"));
    const path = join(dir, "report.csv");
    let sfw = false;
    const recommendations = new Recommendations(source, new Predictions(worker, source, source),
      reviews, path, join(dir, "import.pt"), false, () => sfw);
    assert.equal((await recommendations.getModelScoreMap()).size, 0);
    const model: ModelInfo = {
      revision: "reg", encoder_name: "test", image_size: 384, fusion: true, backbone: "test",
      axes: { x: "X", y: "Y" }, oof_available: true, threshold: 0, uncertainty: null, import_mode: "regression",
    };
    worker.cachedInfo = () => ({ xy: null, import: model });
    assert.equal((await recommendations.getModelScoreMap()).size, 0);
    const a = "a".repeat(32), b = "b".repeat(32), c = "c".repeat(32);
    await Deno.writeTextFile(path, "gallery,image_id,md5,label,import_score,train_import_score,oof_fold,rating\n" +
      `default,1,${a},1,-3,2.5,0,general\n` +
      `default,2,${b},0,-4,,,explicit\n` +
      `default,3,${c},,1,0,1,general\n` +
      `default,4,${"d".repeat(32)},1,2,,1,general\n` +
      `default,5,${"e".repeat(32)},0,1,Infinity,2,general\n`);
    worker.cachedInfo = () => undefined;
    worker.info = () => Promise.resolve({ xy: null, import: model });
    const scores = await recommendations.getModelScoreMap();
    worker.cachedInfo = () => ({ xy: null, import: model });
    assert.deepEqual(scores, new Map([[a, 2.5], [b, -4], [c, 0]]));
    assert.equal(await recommendations.getModelScoreMap(), scores);
    sfw = true;
    assert.deepEqual(await recommendations.getModelScoreMap(), new Map([[a, 2.5], [c, 0]]));
    model.import_mode = "classification";
    assert.equal((await recommendations.getModelScoreMap()).size, 0);
  } finally { reviews.close(); await Deno.remove(dir, { recursive: true }); }
});

Deno.test("Arena signals use the active regressor and its local report", async (t) => {
  const dir = await Deno.makeTempDir();
  const reviews = new ImportReviews(join(dir, "reviews.sqlite"));
  try {
    const source = () => new Monbooru(DEFAULT_SOURCE, ["default"]);
    const worker = new Inference(dir, []);
    worker.info = () => Promise.reject(new Error("worker unavailable"));
    const predictions = new Predictions(worker, source, source);
    const path = join(dir, "report.csv"), checkpoint = join(dir, "import.pt");
    const recommendations = new Recommendations(source, predictions, reviews, path, checkpoint, false);
    const regression: ModelInfo = {
      revision: "reg", encoder_name: "test", image_size: 384, fusion: true, backbone: "test",
      axes: { x: "X", y: "Y" }, oof_available: false, threshold: null, uncertainty: null, import_mode: "regression",
    };
    const header = "md5,meta_validation,import_std,import_score,target_score\n";
    const a = "a".repeat(32), b = "b".repeat(32), c = "c".repeat(32);
    const report = header + `${a},0,0.5,-2,1\n`;
    assert.deepEqual(await recommendations.getArenaSignals(), {});
    await Deno.writeTextFile(path, report);
    worker.info = () => Promise.resolve({ xy: null, import: regression });
    assert.equal((await recommendations.getArenaSignals()).uncertaintyByMd5?.get(a), 0.5);
    await Deno.remove(path);
    let active = regression;
    worker.cachedInfo = () => ({ xy: null, import: active });

    await t.step("missing, empty and malformed reports supply no signals", async () => {
      assert.deepEqual(await recommendations.getArenaSignals(), {});
      for (const data of ["", "md5,import_std\n" + a + ",1\n", report + '"unclosed']) {
        await Deno.writeTextFile(path, data);
        assert.deepEqual(await recommendations.getArenaSignals(), {});
      }
    });

    await t.step("excludes validation, blank-flag and duplicate-conflict rows", async () => {
      const blank = "3".repeat(32), dupBefore = "4".repeat(32), dupAfter = "5".repeat(32);
      await Deno.writeTextFile(path, header + [
        `"${a.toUpperCase()}",0,0.5,-2,1`, `${b},false,0,2,0`, `${c},0,1.5,,-4`,
        `${"d".repeat(32)},1,2,1,3`, `${"e".repeat(32)},true,2,1,3`, `${"f".repeat(32)},True,2,1,3`,
        `${blank}, ,2,1,3`,
        `${dupBefore},0,2,1,3`, `${dupBefore},1,2,1,3`,
        `${dupAfter},1,2,1,3`, `${dupAfter},0,2,1,3`,
        `${"1".repeat(32)},0,-1,1,1`, `${"2".repeat(32)},0,Infinity,NaN,1`, "bad,0,1,2,3", ",0,2,1,3",
      ].join("\n"));
      const signals = await recommendations.getArenaSignals();
      assert.deepEqual(signals.uncertaintyByMd5, new Map([[a, 0.5], [c, 1.5]]));
      assert.deepEqual(signals.disagreementByMd5, new Map([[a, 3], [b, 2]]));
      assert.equal((await recommendations.getArenaSignals()).uncertaintyByMd5, signals.uncertaintyByMd5);
      active = { ...regression, import_mode: "classification" };
      assert.deepEqual(await recommendations.getArenaSignals(), {});
      active = regression;
    });

    await t.step("refreshes on mtime, size, inode or revision changes and drops missing reports", async () => {
      const write = async (data: string, seconds: number) => {
        await Deno.writeTextFile(path, data);
        await Deno.utime(path, seconds, seconds);
      };
      await write(report, 1000);
      assert.equal((await recommendations.getArenaSignals()).uncertaintyByMd5?.get(a), 0.5);
      await write(report.replace("0.5", "0.8"), 1001);
      assert.equal((await recommendations.getArenaSignals()).uncertaintyByMd5?.get(a), 0.8);
      // Equal-size atomic replacement with identical mtime still changes inode/ctime.
      const swap = join(dir, "report.swap.csv");
      await Deno.writeTextFile(swap, report.replace("0.5", "0.9"));
      await Deno.utime(swap, 1001, 1001);
      await Deno.rename(swap, path);
      assert.equal((await recommendations.getArenaSignals()).uncertaintyByMd5?.get(a), 0.9);
      await write(report + `${b},0,1,0,-4\n`, 1001);
      assert.equal((await recommendations.getArenaSignals()).disagreementByMd5?.get(b), 4);
      await Deno.remove(path);
      assert.deepEqual(await recommendations.getArenaSignals(), {});
    });

    await t.step("uses the checkpoint report unless explicitly overridden", async () => {
      const sha256 = digest(report, "sha256");
      active = { ...regression, validation_report_sha256: sha256 };
      await Deno.writeTextFile(path, report.replace(a, b));
      assert.deepEqual(await recommendations.getArenaSignals(), {});
      await Deno.mkdir(join(dir, ".import-reports"));
      const pinned = join(dir, ".import-reports", `${sha256}.csv`);
      await Deno.writeTextFile(pinned, report);
      assert.equal((await recommendations.getArenaSignals()).disagreementByMd5?.get(a), 3);
      const override = new Recommendations(source, predictions, reviews, path, checkpoint, true);
      assert.equal((await override.getArenaSignals()).disagreementByMd5?.get(b), 3);
      await Deno.writeTextFile(pinned, report + `${b},0,1,0,-4\n`);
      assert.deepEqual(await recommendations.getArenaSignals(), {});
    });
  } finally { reviews.close(); await Deno.remove(dir, { recursive: true }); }
});

Deno.test("review feed keeps tagged examples separate and paginates both tagged galleries independently", async () => {
  const dir = await Deno.makeTempDir();
  const reviews = new ImportReviews(join(dir, "reviews.sqlite"));
  const source = new Monbooru({ ...DEFAULT_SOURCE, token: "test" }, ["streaming", "default"]);
  const row = (id: string, sample: boolean) => ({
    id, md5: "a".repeat(32), sha256: "b".repeat(64), is_inbox: !sample, width: 1200, height: 800, file_size: 100,
    phash: sample ? "invalid" : "ABCDEF0123456789",
    tags: [
      { category: "general", name: "scenery" }, { category: "style", name: "1" },
      { category: "quality", name: "2" }, { category: "artist", name: "test" },
      ...(sample ? [{ category: "meta", name: "train_import" }] : []),
    ],
  });
  const queries: string[] = [];
  const randomRequests: { seed: string | number; page: string | number }[] = [];
  source.search = (gallery, query, options) => {
    if (query.includes("AND ( meta:import OR meta:no_import )")) return Promise.resolve({ results: [], total: 0 });
    queries.push(`${gallery}:${query}`);
    const sample = !query.includes("inbox:true");
    const firstId = gallery === "default" ? 50 : 30;
    if (options.sort === "random") randomRequests.push({ seed: options.seed, page: options.page });
    const results = sample && query.includes("rating:questionable")
      ? ["import", "no_import"].map((name, i) => {
        const reviewed = row(String(firstId - i), true);
        reviewed.tags.push({ category: "meta", name });
        return reviewed;
      })
      : options.sort === "random"
      ? [10, 2, 9, 5, 6, 7, 8, 1, 4, 3].map(id => row(String(id), false))
      : options.sort === "filesize"
      ? query.includes("size:>100") ? [] : Array.from({ length: 8 }, (_, i) => row(String(i + 1), false))
      : sample ? query.includes("id:<") ? [] : Array.from({ length: 8 }, (_, i) => row(String(firstId - i), true))
      : [{ ...row("81", false), md5: "" }, row("80", false)];
    return Promise.resolve({ results: results.map(item => ({ ...item, gallery })), total: results.length });
  };
  const worker = new Inference(dir, []);
  const recommendations = new Recommendations(() => source, new Predictions(worker, () => source, () => source),
    reviews, join(dir, "report.csv"), join(dir, "import.pt"), false);
  const router = new Router();
  recommendations.register(router);
  try {
    const call = async (query: string) => (await router.respond(new Request(`http://localhost/api/import-review${query}`))).json();
    const first = await call("");
    assert.deepEqual(first.cards.map(({ gallery, image_id, training_sample }: { gallery: string; image_id: string; training_sample: boolean }) =>
      [gallery, image_id, training_sample]), [["streaming", "80", false]]);
    assert.equal(first.before, null);
    assert.equal(first.cards[0].phash, "abcdef0123456789");
    assert.equal(queries.length, 1);
    assert(queries[0].includes("inbox:true -meta:train_import"));
    queries.length = 0;
    const only = await call("?train_import_only=1&rating=sensitive");
    assert.deepEqual(only.cards.map((card: { gallery: string; training_sample: boolean }) =>
      [card.gallery, card.training_sample]), Array.from({ length: 8 }, () => ["default", true]));
    assert.deepEqual(only.cards[0].tags.map(({ category }: { category: string }) => category), ["artist", "meta"]);
    assert.equal(only.cards[0].width, 1200);
    assert.equal(only.cards[0].height, 800);
    assert.equal(only.cards[0].phash, undefined);
    assert.equal(only.before, "-:43:*");
    assert.equal(queries.length, 2);
    assert(queries.every(query => query.includes("meta:train_import -meta:import -meta:no_import") &&
      query.includes("rating:sensitive") && !query.includes("inbox:true")));
    assert.deepEqual(await call("?train_import_only=1&rating=questionable"), { cards: [], before: null });
    const second = await call(`?train_import_only=1&before=${only.before}`);
    assert.deepEqual(second.cards.map((card: { image_id: string }) => card.image_id), ["30", "29", "28", "27", "26", "25", "24", "23"]);
    assert.equal(second.before, "-:-:23");
    assert(queries.some(query => query.startsWith("default:") && query.includes("id:<43")));
    assert.deepEqual(await call(`?train_import_only=1&before=${second.before}`), { cards: [], before: null });
    const bySize = await call("?sort=filesize&order=asc");
    assert.equal(bySize.cards[0].image_id, "1");
    assert.equal(bySize.before, "100~8:-:-");
    assert.deepEqual(await call(`?sort=filesize&order=asc&before=${bySize.before}`), { cards: [], before: null });
    assert(queries.some(query => query.includes("size:>100 OR ( size:100 AND id:>8 )")));
    const random = await call("?sort=random");
    assert.deepEqual(random.cards.map((card: { image_id: string }) => card.image_id), ["10", "2", "9", "5", "6", "7", "8", "1"]);
    assert.equal(random.before, "p1~1:-:-");
    const randomNext = await call(`?sort=random&before=${random.before}`);
    assert.deepEqual(randomNext.cards.map((card: { image_id: string }) => card.image_id), ["4", "3"]);
    assert.equal(randomNext.before, null);
    assert.deepEqual(randomRequests, [{ seed: 42, page: 1 }, { seed: 42, page: 1 }]);
    await assert.rejects(call("?train_import_only=invalid"), { status: 400 });
  } finally {
    await recommendations.close();
    reviews.close();
    await Deno.remove(dir, { recursive: true });
  }
});

Deno.test("inbox hides already reviewed MD5s even when the card has a different ID or gallery", async () => {
  const dir = await Deno.makeTempDir();
  const reviews = new ImportReviews(join(dir, "reviews.sqlite"));
  const source = new Monbooru({ ...DEFAULT_SOURCE, token: "test" }, ["streaming", "default"]);
  const row = (id: string, hash: string, decision?: string) => ({ gallery: "streaming", id, md5: hash.repeat(32),
    sha256: hash.repeat(64), is_inbox: true, tags: decision ? [{ category: "meta", name: decision }] : [] });
  const inbox = [row("44", "a", "no_import"), row("43", "b"), row("42", "c"), row("41", "d")];
  const id = crypto.randomUUID();
  assert(reviews.enqueue({ id, source: source.url, image_id: "1", md5: "c".repeat(32), decision: "import",
    expected: {}, report: null }));
  assert.equal(reviews.claim(source.url, "test")?.id, id);
  reviews.finishOperation(id, "test", null);
  source.search = (gallery, query) => {
    if (query.includes("AND ( meta:import OR meta:no_import )")) {
      assert(!query.includes(`md5:${"c".repeat(32)}`));
      const results = gallery === "default" ? [{ ...row("93", "b", "import"), gallery }] : [];
      return Promise.resolve({ results, total: results.length });
    }
    assert.equal(gallery, "streaming");
    assert.match(query, /inbox:true .* -meta:import -meta:no_import/);
    return Promise.resolve({ results: inbox, total: inbox.length });
  };
  const worker = new Inference(dir, []);
  const app = new Recommendations(() => source, new Predictions(worker, () => source, () => source),
    reviews, join(dir, "report.csv"), join(dir, "import.pt"), false);
  const router = new Router();
  app.register(router);
  try {
    const response = await router.respond(new Request("http://localhost/api/import-review?rating=all"));
    const { cards } = await response.json();
    assert.deepEqual(cards.map((card: { image_id: string }) => card.image_id), ["41"]);
  } finally {
    await app.close();
    reviews.close();
    await Deno.remove(dir, { recursive: true });
  }
});

Deno.test("explicit review deletion checks the original and uses a gallery-scoped guarded DELETE", async () => {
  const dir = await Deno.makeTempDir();
  const reviews = new ImportReviews(join(dir, "reviews.sqlite"));
  const source = new Monbooru({ ...DEFAULT_SOURCE, token: "test" }, ["streaming", "default"]);
  const md5 = "a".repeat(32), sha256 = "b".repeat(64);
  let deleted = 0, approvedMeanwhile = false, version = 0, flipAt = "";
  source.open = (path, gallery, _params, options) => {
    assert.equal(gallery, "default");
    if (path === "images/1" && !options?.method) {
      if (flipAt === "read") version += 2;
      return Promise.resolve(Response.json({ id: "1", md5, sha256, tags: [{ category: "meta", name: "train_import" }] }));
    }
    assert.equal(path, "images/1/guarded");
    assert.equal(options?.method, "DELETE");
    assert.deepEqual(JSON.parse(options?.body as string), { sha256, tag_category: "meta", tag_name: "import" });
    if (approvedMeanwhile) throw new HttpError(412, "image protected", "image_protected");
    deleted++;
    if (flipAt === "delete") {
      version += 2;
      return Promise.resolve(Response.json({ kept_changed_files: 1 }));
    }
    return Promise.resolve(new Response(null, { status: 204 }));
  };
  const worker = new Inference(dir, []);
  const recommendations = new Recommendations(() => source, new Predictions(worker, () => source, () => source),
    reviews, join(dir, "report.csv"), join(dir, "import.pt"), false);
  const router = new Router();
  recommendations.register(router, () => version);
  try {
    const call = (hash: string) => router.respond(new Request(`http://localhost/api/import-review/delete/1/${md5}`, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ gallery: "default", sha256: hash }),
    }));
    await assert.rejects(call("c".repeat(64)), { status: 409 });
    approvedMeanwhile = true;
    await assert.rejects(call(sha256), { status: 409, message: /одобрено к импорту/ });
    assert.equal(deleted, 0);
    approvedMeanwhile = false;
    flipAt = "read";
    await assert.rejects(call(sha256), { status: 403 });
    assert.equal(deleted, 0);
    flipAt = "delete";
    assert.deepEqual(await (await call(sha256)).json(), { deleted: true, kept_changed_files: true });
    flipAt = "";
    assert.deepEqual(await (await call(sha256)).json(), { deleted: true, kept_changed_files: false });
    assert.equal(deleted, 2);
  } finally {
    await recommendations.close();
    reviews.close();
    await Deno.remove(dir, { recursive: true });
  }
});

for (const native of [false, true]) for (const training of [false, true]) Deno.test(`import (${native ? "native" : "legacy"}, ${training ? "train_import + train" : "ordinary"}) resumes safely after failure`, async () => {
  const dir = await Deno.makeTempDir();
  const source = new Monbooru({ ...DEFAULT_SOURCE, token: "test" }, ["streaming", "default"]);
  const bytes = new Uint8Array([0, 1, 2]);
  const md5 = digest(bytes), sha256 = digest(bytes, "sha256");
  const sample = training ? [{ category: "meta", name: "train_import" }] : [];
  const original = { id: "1", md5, sha256, canonical_path: "/streaming/1.png", is_inbox: !training, tags: sample };
  let copy: (ImageRow & { canonical_path: string }) | undefined;
  let postedLabels = 0, copyAttempts = 0, closed = 0, deleted = 0, verified = false, brokenCopy = true;
  source.search = () => Promise.resolve({ results: copy ? [{ ...copy, gallery: "default" }] : [], total: copy ? 1 : 0 });
  source.original = (hash, gallery, id) => {
    assert(!native, "native transfer must not download original bytes");
    if (gallery === "default") {
      assert.equal(hash, md5);
      assert.equal(id, "9");
      if (brokenCopy) return Promise.resolve({ bytes: new Uint8Array([9]), mime: "image/png", row: copy!, page: "" });
      verified = true;
    }
    return Promise.resolve({ bytes, mime: "image/png", row: { ...(gallery === "default" ? copy! : original), gallery }, page: "" });
  };
  source.open = (endpoint, gallery, _params, options) => {
    if (endpoint === "openapi.json") return Promise.resolve(Response.json({paths: native ? {
      "/images/{id}/transfer-copy": {post: {operationId: "verifiedTransferCopy"}},
      "/images/{id}/verify-file": {get: {operationId: "verifyOriginalFile"}},
    } : {}}));
    if (endpoint === "images/1/transfer-copy") {
      assert(native); assert.equal(gallery, "streaming");
      assert.deepEqual(JSON.parse(String(options?.body)), { target:"default", sha256, md5 });
      if (++copyAttempts === 1) return Promise.reject(new HttpError(409, "Не удалось создать копию."));
      copy = {id: "9", md5, sha256, canonical_path:"/default/9.png", tags:[...original.tags]};
      return Promise.resolve(Response.json(copy));
    }
    if (endpoint === "images/9/tags" && gallery === "default" && native) {
      const {tags} = JSON.parse(String(options?.body));
      copy!.tags!.push(...tags.map((t: string) => ({category:"meta", name:t.split(":")[1]})));
      return Promise.resolve(Response.json(copy!.tags));
    }
    if (endpoint === "images/9/verify-file") {
      assert(native); assert.equal(gallery, "default"); assert.deepEqual(_params, {md5,sha256});
      verified = !brokenCopy;
      return Promise.resolve(Response.json({verified:true, gallery, id:"9", md5, sha256:verified ? sha256 : "0".repeat(64)}));
    }
    if (endpoint === "images/1" && !options?.method) {
      if (deleted) return Promise.reject(new HttpError(404, "not found"));
      return Promise.resolve(Response.json(original));
    }
    if (endpoint === "images/9" && gallery === "default") return Promise.resolve(Response.json(copy));
    if (endpoint === "images/1/guarded" && gallery === "streaming") {
      assert.equal(options?.method, "DELETE");
      assert.deepEqual(JSON.parse(String(options?.body)), { sha256, tag_category: "meta", tag_name: "no_import" });
      assert(verified);
      if (training) assert.deepEqual(copy?.tags?.map(t => t.name).sort(), ["import", "streaming", "train", "train_import"]);
      assert.equal(original.is_inbox, false);
      deleted++;
      return Promise.resolve(new Response(null, { status: 204 }));
    }
    if (endpoint === "images/1/tags" && gallery === "streaming") {
      postedLabels++;
      const { tags } = JSON.parse(String(options?.body));
      original.tags = [...sample, ...tags.map((tag: string) => ({ category: "meta", name: tag.split(":")[1] }))];
      return Promise.resolve(Response.json(original.tags));
    }
    if (endpoint === "images" && gallery === "default") {
      assert(!native);
      if (++copyAttempts === 1) return Promise.reject(new HttpError(502, "Не удалось создать копию."));
      const form = options?.body as FormData;
      const labels = JSON.parse(String(form.get("client_tags"))) as string[];
      copy = { id: "9", md5, sha256, canonical_path: "/default/9.png",
        tags: labels.map(tag => ({ category: "meta", name: tag.split(":")[1] })) };
      return Promise.resolve(Response.json(copy));
    }
    if (endpoint === "images/1" && options?.method === "PATCH") {
      closed++;
      original.is_inbox = false;
      return Promise.resolve(new Response(null));
    }
    return Promise.reject(new Error(`Unexpected Monbooru request ${endpoint}`));
  };
  const worker = new Inference(dir, []);
  const predictions = new Predictions(worker, () => source, () => source);
  const open = () => {
    const reviews = new ImportReviews(join(dir, "reviews.sqlite"));
    const router = new Router();
    const recommendations = new Recommendations(
      () => source, predictions, reviews, join(dir, "report.csv"), join(dir, "import.pt"), false,
    );
    recommendations.register(router);
    return {
      async close() {
        await recommendations.close();
        reviews.close();
      },
      async call(suffix = "", body?: object, route = "operations") {
        const request = new Request(`http://localhost/api/import-review/${route}` + suffix,
          body && { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body) });
        return await router.respond(request);
      },
    };
  };
  let app = open();
  const id = crypto.randomUUID();
  const visitId = crypto.randomUUID();
  const payload = {
    id, visit_id: visitId, recommendation: "recommended", image_id: "1", md5,
    decision: training ? "import_train" : "import", training_sample: training, expected: {
      training: false, importing: false, rejecting: false, inbox: !training,
      default_exists: false, default_importing: false, default_rejecting: false,
    },
  };
  const until = async (status: string) => {
    for (let attempt = 0; attempt < 100; attempt++) {
      const [operation] = await (await app.call()).json();
      if (operation?.status === status) return operation;
      await new Promise((resolve) => setTimeout(resolve, 10));
    }
    throw new Error(`Operation did not reach ${status}`);
  };
  try {
    const event = {
      visit_id: visitId, sequence: 1, client_at: new Date().toISOString(), event: "card_shown",
      details: { image_id: "1", md5, recommendation: "recommended" },
    };
    assert.equal((await app.call("", event, "activity")).status, 204);
    assert.equal((await app.call("", event, "activity")).status, 204);
    await assert.rejects(app.call("", { ...event, event: "decision_saved" }, "activity"), { status: 400 });
    assert.equal((await app.call("", payload)).status, 202);
    assert.equal((await until("failed")).id, id);
    assert.equal(original.is_inbox, !training);
    assert.equal(postedLabels, 1);
    await app.close();
    app = open();
    assert.equal((await until("failed")).id, id);
    assert.equal((await app.call(`/${id}/retry`, {})).status, 202);
    assert.match((await until("failed")).error, /проверку SHA-256/);
    assert.equal(deleted, 0);
    brokenCopy = false;
    assert.equal((await app.call(`/${id}/retry`, {})).status, 202);
    assert.equal((await until("saved")).id, id);
    assert.equal((await app.call("", payload)).status, 202);
    assert.equal(postedLabels, 1);
    assert.equal(copyAttempts, 2);
    assert.equal(closed, training ? 0 : 1);
    assert.equal(original.is_inbox, false);
    assert.equal(deleted, 1);
    using db = new DatabaseSync(join(dir, "reviews.sqlite"), { readOnly: true });
    const events = db.prepare("SELECT visit_id, event, details FROM import_review_events ORDER BY id").all();
    assert.deepEqual(events.map((row) => row.visit_id), Array(7).fill(visitId));
    assert.deepEqual(events.map((row) => row.event), [
      "card_shown", "decision_queued", "decision_failed", "decision_retried", "decision_failed", "decision_retried", "decision_saved",
    ]);
    assert.equal(JSON.parse(events[1].details as string).recommendation, "recommended");
    assert.equal(JSON.parse(events.at(-1)!.details as string).operation_id, id);
  } finally {
    await app.close();
    await Deno.remove(dir, { recursive: true });
  }
});

Deno.test("closing a removed streaming card requires its approved copy in default", async () => {
  const dir = await Deno.makeTempDir();
  const reviews = new ImportReviews(join(dir, "reviews.sqlite"));
  const source = new Monbooru({ ...DEFAULT_SOURCE, token: "test" }, ["streaming", "default"]);
  const bytes = new Uint8Array([1, 3, 5]);
  const md5 = digest(bytes), sha256 = digest(bytes, "sha256");
  const approved: ImageRow = {
    id: "9", md5, sha256, is_missing: false,
    tags: [{ category: "meta", name: "import" }, { category: "meta", name: "streaming" }],
  };
  let copy: ImageRow = { ...approved, tags: [] };
  source.supportsVerifiedTransfer = () => Promise.resolve(false);
  source.original = () => Promise.resolve({ bytes, mime: "image/png", row: copy, page: "" });
  source.open = (endpoint, gallery, _params, options) => {
    if (endpoint === "images/9" && gallery === "default") return Promise.resolve(Response.json(copy));
    assert.equal(endpoint, "images/1");
    assert.equal(gallery, "streaming");
    assert.equal(options?.method, undefined);
    return Promise.reject(new HttpError(404, "Файл не найден."));
  };
  source.search = (gallery, query, _options, _allowMissing, _signal, bypassSfw) => {
    assert.equal(bypassSfw, true);
    assert.equal(gallery, "default");
    assert.equal(query, `md5:${md5}`);
    return Promise.resolve({ results: [{ ...copy, gallery }], total: 1 });
  };
  const worker = new Inference(dir, []);
  const router = new Router();
  const recommendations = new Recommendations(
    () => source, new Predictions(worker, () => source, () => source), reviews,
    join(dir, "report.csv"), join(dir, "import.pt"), false,
  );
  recommendations.register(router);
  const id = crypto.randomUUID();
  const retry = () => router.respond(new Request(`http://localhost/api/import-review/operations/${id}/retry`, {
    method: "POST", headers: { "content-type": "application/json" }, body: "{}",
  }));
  const untilFinished = async () => {
    for (let attempt = 0; attempt < 100; attempt++) {
      const [operation] = reviews.operations(source.url);
      if (operation?.status !== "pending") return operation;
      await new Promise((resolve) => setTimeout(resolve, 10));
    }
    throw new Error("Operation did not finish");
  };
  try {
    const expected = {
      training: false, importing: false, rejecting: false, inbox: true,
      default_exists: false, default_importing: false, default_rejecting: false,
    };
    assert(reviews.enqueue({ id, source: source.url, image_id: "1", md5, decision: "import", expected, report: "r1" }));
    assert.equal(reviews.claim(source.url, "previous-worker")?.id, id);
    assert(reviews.advanceOperation(id, "previous-worker", 2));
    reviews.finishOperation(id, "previous-worker", "Interrupted");

    assert.equal((await retry()).status, 202);
    const failed = await untilFinished();
    assert.equal(failed.status, "failed");
    assert.equal(failed.step, 2);
    assert.match(failed.error ?? "", /Подтверждённая копия/);
    assert.equal(reviews.reviews("r1").size, 0);

    copy = approved;
    assert.equal((await retry()).status, 202);
    const saved = await untilFinished();
    assert.equal(saved.status, "saved");
    assert.equal(saved.step, 4);
    assert.equal(saved.error, null);
    assert.equal(reviews.reviews("r1").get(`default:${md5}`), 1);
  } finally {
    await recommendations.close();
    reviews.close();
    await Deno.remove(dir, { recursive: true });
  }
});

Deno.test("a stale decision already applied in another visit is saved without writing to Monbooru", async () => {
  const dir = await Deno.makeTempDir();
  const reviews = new ImportReviews(join(dir, "reviews.sqlite"));
  const source = new Monbooru({ ...DEFAULT_SOURCE, token: "test" }, ["streaming", "default"]);
  const md5 = "a".repeat(32), sha256 = "b".repeat(64);
  const imported = { category: "meta", name: "import" };
  const original = { id: "1", md5, sha256, is_inbox: false, tags: [imported] };
  const copy = { id: "9", md5, sha256, tags: [imported, { category: "meta", name: "streaming" }] };
  source.open = (endpoint, gallery, _params, options) => {
    assert.equal(endpoint, "images/1");
    assert.equal(gallery, "streaming");
    assert.equal(options?.method, undefined);
    return Promise.resolve(Response.json(original));
  };
  source.search = (gallery, query) => {
    assert.equal(gallery, "default");
    assert.equal(query, `hash:${sha256}`);
    return Promise.resolve({ results: [{ ...copy, gallery }], total: 1 });
  };
  const worker = new Inference(dir, []);
  const router = new Router();
  const recommendations = new Recommendations(
    () => source, new Predictions(worker, () => source, () => source), reviews,
    join(dir, "report.csv"), join(dir, "import.pt"), false,
  );
  recommendations.register(router);
  const url = "http://localhost/api/import-review/operations";
  const payload = {
    image_id: "1", md5, expected: {
      training: false, importing: false, rejecting: false, inbox: true,
      default_exists: false, default_importing: false, default_rejecting: false,
    },
  };
  const list = async () => (await router.respond(new Request(url))).json();
  const submit = async (decision: string) => {
    const id = crypto.randomUUID();
    const response = await router.respond(new Request(url, {
      method: "POST", headers: { "content-type": "application/json" },
      body: JSON.stringify({ ...payload, id, decision }),
    }));
    assert.equal(response.status, 202);
    for (let attempt = 0; attempt < 100; attempt++) {
      const operation = (await list()).find((row: { id: string }) => row.id === id);
      if (operation && operation.status !== "pending") return operation;
      await new Promise((resolve) => setTimeout(resolve, 10));
    }
    throw new Error("Operation did not finish");
  };
  const legacyFailure = (decision: string) => {
    const id = crypto.randomUUID();
    assert(reviews.enqueue({ ...payload, id, source: source.url, decision, report: null }));
    assert.equal(reviews.claim(source.url, "previous-worker")?.id, id);
    reviews.finishOperation(id, "previous-worker", "Теги или положение файла изменились. Проверьте карточку в Monbooru.");
    return id;
  };
  try {
    assert.equal((await submit("import")).status, "saved");
    const opposite = await submit("reject");
    assert.equal(opposite.status, "failed");
    assert.equal(opposite.conflict, true);
    assert.equal(opposite.saved_decision, "import");
    assert.match(opposite.error, /уже вышла из входящих/);
    const training = await submit("import_train");
    assert.equal(training.status, "failed");
    assert.equal(training.conflict, true);

    const repeated = legacyFailure("import");
    const conflicting = legacyFailure("reject");
    const operations = await list();
    assert(!operations.some((row: { id: string }) => row.id === repeated));
    const legacy = operations.find((row: { id: string }) => row.id === conflicting);
    assert.equal(legacy.conflict, true);
    assert.equal(legacy.saved_decision, "import");
  } finally {
    await recommendations.close();
    reviews.close();
    await Deno.remove(dir, { recursive: true });
  }
});

Deno.test("feed previews follow verified originals; a hinted SHA never substitutes for live decision state", async () => {
  const dir = await Deno.makeTempDir();
  const reviews = new ImportReviews(join(dir, "reviews.sqlite"));
  try {
    let source = new Monbooru({ ...DEFAULT_SOURCE, token: "test" }, []);
    const md5 = "a".repeat(32), sha256 = "b".repeat(64), worker = new Inference(dir, []);
    let renders = 0, files = 0;
    const attach = () => {
      source.original = () => { files++; return Promise.resolve({ bytes: new Uint8Array([1]), mime: "jpeg", row: { id: 1 }, page: "p" }); };
      source.open = () => Promise.resolve(Response.json({ id: 1, md5, sha256, is_inbox: true, tags: [] }));
      source.search = () => Promise.resolve({ results: [], total: 0 });
    };
    attach();
    worker.preview = () => { renders++; return Promise.resolve(new Uint8Array([1])); };
    const router = new Router();
    new Recommendations(() => source, new Predictions(worker, () => source, () => source), reviews,
      join(dir, "report.csv"), join(dir, "import.pt"), false).register(router);
    const get = (kind: string, extra = "") => router.respond(new Request(`http://localhost/api/import-outliers/${kind}/1/${md5}?gallery=streaming${extra}`));
    await (await get("image")).arrayBuffer(); await (await get("image")).arrayBuffer();
    assert.deepEqual([files, renders], [1, 1]);
    source = new Monbooru({ ...source.config, token: "changed" }, []); attach();
    await (await get("image")).arrayBuffer();
    assert.deepEqual([files, renders], [2, 2]);
    assert.deepEqual(await (await get("decision", `&sha256=${sha256}`)).json(), await (await get("decision")).json());
    source.open = () => Promise.resolve(Response.json({ id: 1, md5: "d".repeat(32), sha256 }));
    await assert.rejects(get("decision"), { status: 409 });
    attach();
    await (await get("image")).arrayBuffer();
    assert.deepEqual([files, renders], [3, 3]);
    await assert.rejects(get("decision", `&sha256=${"c".repeat(64)}`), { status: 409 });
    await (await get("image")).arrayBuffer();
    assert.deepEqual([files, renders], [4, 4]);
    await assert.rejects(get("decision", "&sha256=invalid"), { status: 400 });
    const read = source.open;
    source.open = (path, ...args) => path === "images/1/guarded"
      ? Promise.resolve(new Response(null, { status: 204 }))
      : read(path, ...args);
    await router.respond(new Request(`http://localhost/api/import-review/delete/1/${md5}`, {
      method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ gallery: "streaming", sha256 }),
    }));
    source.original = () => Promise.reject(new HttpError(404, "deleted"));
    await assert.rejects(get("image"), { status: 404 });
  } finally { reviews.close(); await Deno.remove(dir, { recursive: true }); }
});

Deno.test("filtered feed keeps unscored candidates, honors saved buckets and reuses scored-row metadata", async () => {
  const dir = await Deno.makeTempDir();
  const reviews = new ImportReviews(join(dir, "reviews.sqlite"));
  try {
    const source = new Monbooru({ ...DEFAULT_SOURCE, token: "test" }, []);
    const row = (id: string) => ({ id, gallery: "streaming", md5: id.repeat(32), sha256: id.repeat(64), is_inbox: true });
    const worker = new Inference(dir, []);
    worker.info = () => Promise.resolve({ xy: null, import: { revision: "r", encoder_name: "test", image_size: 384,
      fusion: true, backbone: "test", axes: { x: "x", y: "y" }, oof_available: false, threshold: 0.5,
      uncertainty: null, import_calibrated: true } });
    worker.predictImport = rows => Promise.resolve({ values: Object.fromEntries(rows.map(({ md5 }) => [md5, md5.startsWith("1") ? 0.8 : 0.1])), problem: null });
    let legacy = false, unknownQueries = 0, plain = 0;
    source.search = (_gallery, query) => {
      if (query.includes("inbox:true -meta:train_import")) {
        if (query.includes("-recommended:false")) {
          assert(query.includes("-recommended:maybe"));
          assert(!query.includes(" recommended:true")); // Must not exclude unscored rows.
          if (legacy) return Promise.reject(new HttpError(400, "unsupported filter"));
        } else { assert(legacy); plain++; }
        return Promise.resolve({ results: [row("2"), row("1")], total: 2 });
      }
      if (query.includes("AND ( meta:import OR meta:no_import )")) return Promise.resolve({ results: [], total: 0 });
      if (query.endsWith("AND recommended:true")) return Promise.resolve({ results: [row("2")], total: 1 });
      if (query.includes("AND recommended:")) return Promise.resolve({ results: [], total: 0 });
      assert(query.includes("( id:1 ) AND ( inbox:true OR meta:train_import )"), query);
      unknownQueries++;
      return Promise.resolve({ results: [row("1")], total: 1 });
    };
    const router = new Router();
    new Recommendations(() => source, new Predictions(worker, () => source, () => source), reviews,
      join(dir, "report.csv"), join(dir, "import.pt"), false).register(router);
    const call = async (path: string) => (await router.respond(new Request(`http://localhost/api/import-review${path}`))).json();
    for (legacy of [false, true]) {
      const result = await call("?recommendation=recommended");
      assert.deepEqual(result.cards.map((r: ImageRow) => r.md5), [row("2").md5, row("1").md5]);
    }
    assert.equal(plain, 1);
    const scores = await call("/recommendations?id=1&id=2&details=1");
    assert.deepEqual(scores, { 1: { mode: "classification", category: "recommended", probability: 0.8, threshold: 0.5 },
      2: { mode: "classification", category: "rejected", probability: 0.1, threshold: 0.5 } });
    assert.equal(unknownQueries, 1);
    const { import: classifier } = await worker.info();
    worker.info = () => Promise.resolve({ xy: null, import: {
      ...classifier!, import_mode: "regression", import_calibrated: false, threshold: null,
    } });
    worker.predictImport = () => Promise.resolve({
      values: { [row("2").md5]: -2.5 }, std: { [row("2").md5]: 0.7 }, problem: null,
    });
    const stream = await router.respond(new Request(
      "http://localhost/api/import-review/recommendations?id=2&details=1&stream=1",
    ));
    const frames = (await stream.text()).trim().split("\n").map(line => JSON.parse(line));
    assert.deepEqual(frames, [
      { 2: { category: "recommended" } },
      { 2: { mode: "regression", category: "rejected", score: -2.5, std: 0.7, threshold: 0 } },
    ]);
    worker.info = () => Promise.resolve({ xy: null, import: {
      ...classifier!, import_mode: "regression", import_calibrated: false, threshold: -1.5,
    } });
    worker.predictImport = () => Promise.resolve({ values: { [row("2").md5]: 0.25 }, problem: null });
    assert.deepEqual(await call("/recommendations?id=2&details=1"), {
      2: { mode: "regression", category: "recommended", score: 0.25, threshold: -1.5 },
    });
  } finally { reviews.close(); await Deno.remove(dir, { recursive: true }); }
});

Deno.test("outliers use the active checkpoint's immutable report and its own threshold", async () => {
  const dir = await Deno.makeTempDir();
  const reviews = new ImportReviews(join(dir, "reviews.sqlite"));
  try {
    const source = new Monbooru(DEFAULT_SOURCE, ["streaming", "default"]);
    const report = `gallery,image_id,md5,label,import_score,threshold,uncertain_low,uncertain_high,rating\n` +
      `streaming,1,${"a".repeat(32)},1,0.55,0.6,0.3,0.7,explicit\n`;
    const sha256 = digest(report, "sha256");
    const reportDir = join(dir, ".import-reports");
    await Deno.mkdir(reportDir);
    await Deno.writeTextFile(join(reportDir, `${sha256}.csv`), report);
    const alias = join(dir, "validation.csv");
    await Deno.writeTextFile(alias, report.replace("0.6", "0.5").replace("explicit", "general"));
    const worker = new Inference(dir, []);
    worker.info = () => Promise.resolve({
      xy: null,
      import: {
        revision: "active", encoder_name: "test", image_size: 384, fusion: true,
        backbone: "fusion-v03", axes: { x: "X", y: "Y" }, oof_available: false,
        threshold: 0.6, uncertainty: [0.3, 0.7], validation_report_sha256: sha256,
      },
    });
    const predictions = new Predictions(worker, () => source, () => source);
    const router = new Router();
    let sfw = true;
    await Deno.writeTextFile(join(dir, "import.pt"), "");
    new Recommendations(() => source, predictions, reviews, alias, join(dir, "import.pt"), false, () => sfw).register(router);
    await assert.rejects(router.respond(new Request(
      `http://localhost/api/import-outliers/image/1/${"a".repeat(32)}?gallery=streaming`,
    )), { status: 403 });
    sfw = false;
    const route = () => router.respond(new Request("http://localhost/api/import-outliers"));
    const result = await (await route()).json();
    assert.equal(result.mode, "classification");
    assert.equal(result.threshold, 0.6);
    assert.deepEqual(result.uncertainty, [0.3, 0.7]);
    assert.equal(result.sources.final.errors[0].image_id, "1");
    reviews.review(`${source.url}|${join(dir, "import.pt")}|${sha256}`, ["streaming"], "a".repeat(32), 0);
    assert.deepEqual((await (await route()).json()).sources.final.errors, []);
    await Deno.writeTextFile(join(reportDir, `${sha256}.csv`), report.replace("0.6", "0.5"));
    await assert.rejects(route, { status: 422 });
  } finally {
    reviews.close();
    await Deno.remove(dir, { recursive: true });
  }
});

Deno.test("outliers flag played Arena items only when Elo backs the prediction by at least 50", async () => {
  const dir = await Deno.makeTempDir();
  const reviews = new ImportReviews(join(dir, "reviews.sqlite"));
  try {
    const source = () => new Monbooru(DEFAULT_SOURCE, ["default"]);
    const worker = new Inference(dir, []);
    const model: ModelInfo = {
      revision: "reg", encoder_name: "test", image_size: 384, fusion: true, backbone: "test",
      axes: { x: "X", y: "Y" }, oof_available: true, threshold: 0, uncertainty: null,
      import_mode: "regression", elo_scale: { center: 1600, std: 100 },
    };
    worker.cachedInfo = () => ({ xy: null, import: model });
    worker.info = () => Promise.resolve({ xy: null, import: model });
    const arena = new ArenaStore(dir);
    const hash = (id: number) => String(id).repeat(32);
    arena.upsertItems([1650, 1650, 1550, 1550, 1600, 1600, 1800].map((init_elo, i) => ({
      image_id: String(i + 1), md5: hash(i + 1), gallery: "default", sha256: "", phash: "",
      rating: "general", source: "manual", label: null, init_elo,
    })), "elo-replay");
    // Equal-rated draws keep both inclusive margins exact.
    for (const id of [1, 3]) {
      arena.recordVote({ leftMd5: hash(id), rightMd5: hash(id + 1), outcome: "draw", mode: "mixed" });
    }
    arena.recordVote({ leftMd5: hash(5), rightMd5: hash(6), outcome: "left", mode: "mixed" });
    const path = join(dir, "report.csv");
    const rows = [0, 1, 1, 0, 0, 1, 0, 1].map((label, i) => {
      const score = label ? -2 : 2;
      return `default,${i + 1},${hash(i + 1)},${label},${score},${score},1`;
    });
    await Deno.writeTextFile(path, "gallery,image_id,md5,label,import_score,train_import_score,oof_fold\n" +
      rows.join("\n") + "\n");
    const router = new Router();
    new Recommendations(source, new Predictions(worker, source, source), reviews, path,
      join(dir, "import.pt"), false, undefined, undefined, arena).register(router);
    const read = async (): Promise<ImportReport> =>
      (await router.respond(new Request("http://localhost/api/import-outliers"))).json();
    const report = await read();
    for (const { errors } of Object.values(report.sources)) {
      assert.deepEqual(errors.map(row => row.arena_conflict), [true, false, true, false, false, false, false, undefined]);
      assert.equal(errors[0].arena_elo, 1650);
      assert.equal(errors[2].arena_elo, 1550);
      assert.equal(errors[0].arena_matches, 1);
      assert.equal(errors[0].arena_draws, 1);
      assert.equal(errors[4].arena_wins, 1);
      assert.equal(errors[5].arena_losses, 1);
      assert.equal(errors[6].arena_matches, 0);
      assert.equal(errors[7].arena_elo, undefined);
    }
    model.elo_scale = null;
    const fallback = (await read()).sources.final.errors;
    assert.equal(fallback[2].arena_conflict, false);
    assert.equal(fallback[3].arena_conflict, true);
  } finally { reviews.close(); await Deno.remove(dir, { recursive: true }); }
});

Deno.test("outliers detect Arena scores, enforce report bounds and measure distance from the cutoff", async (t) => {
  const dir = await Deno.makeTempDir();
  const reviews = new ImportReviews(join(dir, "reviews.sqlite"));
  try {
    const source = new Monbooru(DEFAULT_SOURCE, ["default"]);
    const worker = new Inference(dir, []);
    worker.info = () => Promise.resolve({ xy: null, import: null });
    const predictions = new Predictions(worker, () => source, () => source);
    const path = join(dir, "report.csv");
    const router = new Router();
    new Recommendations(() => source, predictions, reviews, path, join(dir, "import.pt"), false).register(router);
    const read = async (columns: string, ...rows: string[]) => {
      const header = "gallery,image_id,md5,label,import_score" + columns;
      const data = rows.map((row, i) => `default,${i + 1},${String(i + 1).repeat(32)},${row}`);
      await Deno.writeTextFile(path, [header, ...data, ""].join("\n"));
      return (await router.respond(new Request("http://localhost/api/import-outliers"))).json();
    };
    const signed = await read(",threshold,uncertain_low,uncertain_high,oof_fold,train_import_score",
      "1,-10,-2,-3,1,1,-2.5", "0,10,-2,-3,1,2,11", "0,NaN,-2,-3,1,3,Infinity");
    assert.equal(signed.mode, "regression");
    assert.equal(signed.threshold, -2);
    assert.deepEqual(signed.uncertainty, [-3, 1]);
    assert.equal(signed.sources.oof.scored, 2);
    assert.equal(signed.sources.oof.errors[0].distance, 12);
    assert.equal(signed.sources.oof.errors[1].score, -10);
    assert.equal(signed.sources.final.scored, 1);
    assert.equal(signed.sources.final.errors[0].uncertain, true);
    await t.step("unlabelled regression rows are neither binary errors nor corrupt rows", async () => {
      const report = await read(",train_import_score,oof_fold,threshold,uncertain_low,uncertain_high,score_mode",
        "1,-8.5,-0.25,0,-1.5,-2,2,regression",
        "0,-1.5,4.75,1,-1.5,-2,2,regression",
        ",10,-10,2,-1.5,-2,2,regression");
      assert.equal(report.mode, "regression");
      assert.equal(report.total, 3);
      assert.equal(report.skipped, 0);
      assert.equal(report.threshold, -1.5);
      assert.deepEqual(report.uncertainty, [-2, 2]);
      const { oof, final } = report.sources;
      assert.equal(oof.scored, 2);
      assert.deepEqual(oof.errors.map((row: { score: number; uncertain: boolean }) => [row.score, row.uncertain]),
        [[-8.5, false], [-1.5, true]]);
      assert.equal(final.scored, 2);
      assert.equal(final.errors.length, 1);
      assert.equal(final.errors[0].score, 4.75);
      const unlabelled = await read(",score_mode", ",-8.5,regression", "x,0,regression");
      assert.equal(unlabelled.skipped, 1);
      assert.deepEqual(unlabelled.sources.final, { scored: 0, errors: [] });
    });
    const band = await read(",threshold,uncertain_low,uncertain_high", "1,0.2,0,-10,10");
    assert.equal(band.mode, "regression");
    assert.deepEqual(band.uncertainty, [-10, 10]);
    await assert.rejects(read(",threshold,uncertain_low,uncertain_high", "1,-1,0,-10.1,10"), { status: 422 });
    const explicit = await read(",score_mode", "0,0.2,regression");
    assert.equal(explicit.mode, "regression");
    assert.equal(explicit.threshold, 0);
    assert.equal(explicit.sources.final.errors[0].score, 0.2);
    assert.equal((await read("", "1,-2.35")).threshold, 0);
    assert.equal((await read(",threshold", "1,0.9,1.5")).mode, "regression");
    const legacy = await read(",score_mode", "1,-2,classification", "1,0.2,classification");
    assert.equal(legacy.mode, "classification");
    assert.equal(legacy.threshold, 0.5);
    assert.equal(legacy.sources.final.scored, 1);
    await assert.rejects(read(",score_mode,threshold", "1,0,classification,-1"), { status: 422 });
    await assert.rejects(read(",score_mode,threshold", "1,0,regression,10.1"), { status: 422 });
    worker.info = () => Promise.resolve({ xy: null, import: {
      revision: "reg", encoder_name: "test", image_size: 384, fusion: true, backbone: "fusion-v03",
      axes: { x: "X", y: "Y" }, oof_available: false, threshold: null, uncertainty: null, import_mode: "regression",
    } });
    assert.equal((await read("", "1,0.4")).mode, "regression");
    await t.step("an explicit legacy classifier report ignores the active regressor", async () => {
      const override = new Router();
      new Recommendations(() => source, predictions, reviews, path, join(dir, "import.pt"), true).register(override);
      const report = await (await override.respond(new Request("http://localhost/api/import-outliers"))).json();
      assert.equal(report.mode, "classification");
      assert.equal(report.threshold, 0.5);
      assert.equal(report.sources.final.errors[0].score, 0.4);
    });
  } finally {
    reviews.close();
    await Deno.remove(dir, { recursive: true });
  }
});

Deno.test("random feed follows the last seeded key after reviews remove cards and the cursor itself", async () => {
  const dir = Deno.makeTempDirSync();
  const reviews = new ImportReviews(join(dir, "reviews.sqlite"));
  const source = new Monbooru({ ...DEFAULT_SOURCE, token: "test" }, ["streaming", "default"]);
  // Monbooru db.RandomSortKey(id, 42) order, including a full second window.
  const ids = [35, 10, 40, 2, 34, 39, 9, 32, 5, 27, 33, 19, 29, 38, 6, 18, 7, 13, 36, 8,
    1, 16, 24, 31, 11, 28, 15, 4, 14, 26, 3, 37, 20, 30, 25, 22, 21, 23, 17, 12];
  const remaining = [...ids];
  source.search = (gallery, q, options) => {
    if (!q.includes("inbox:true")) return Promise.resolve({ results: [], total: 0 });
    assert.equal(options.seed, 42);
    const start = (Number(options.page) - 1) * Number(options.limit);
    const results = remaining.slice(start, start + Number(options.limit)).map(id => ({
      gallery, id, is_inbox: true, md5: String(id).padStart(32, "0"), sha256: String(id).padStart(64, "0"),
    }));
    return Promise.resolve({ results, total: remaining.length });
  };
  const worker = new Inference(dir, []);
  const router = new Router();
  const app = new Recommendations(() => source, new Predictions(worker, () => source, () => source),
    reviews, join(dir, "report.csv"), join(dir, "import.pt"), false);
  app.register(router);
  try {
    let before: string | null = null;
    const seen: number[] = [];
    do {
      const url = new URL("http://localhost/api/import-review?sort=random");
      if (before) url.searchParams.set("before", before);
      const page = await (await router.respond(new Request(url))).json();
      seen.push(...page.cards.map((card: { image_id: string }) => Number(card.image_id)));
      before = page.before;
      if (seen.length === 16) remaining.splice(0, 5);
      if (seen.length === 29) remaining.splice(0, 24);
      assert(seen.length <= ids.length);
    } while (before);
    assert.equal(remaining.length, 11);
    assert.deepEqual(seen, ids);
  } finally {
    await app.close();
    reviews.close();
    Deno.removeSync(dir, { recursive: true });
  }
});

Deno.test("resuming an import never overwrites a rejection or removes its streaming original", async () => {
  const dir = Deno.makeTempDirSync();
  const reviews = new ImportReviews(join(dir, "reviews.sqlite"));
  const source = new Monbooru({ ...DEFAULT_SOURCE, token: "test" }, ["streaming", "default"]);
  const worker = new Inference(dir, []);
  const bytes = new Uint8Array([5, 4, 3]);
  const md5 = digest(bytes), sha256 = digest(bytes, "sha256");
  const meta = (name: string) => ({ category: "meta", name });
  const image = { id: 1, md5, sha256, canonical_path: "/streaming/1", is_inbox: false, tags: [meta("import")] };
  const copy = { id: 9, md5, sha256, canonical_path: "/default/9", tags: [meta("streaming"), meta("import")] };
  source.search = () => Promise.resolve({ results: [{ ...copy, gallery: "default" }], total: 1 });
  source.supportsVerifiedTransfer = () => Promise.resolve(false);
  source.original = () => Promise.resolve({ bytes, mime: "image/png", row: copy, page: "" });
  try {
    for (const rejectOnRead of [1, 2]) {
      let reads = 0;
      const writes: string[] = [];
      source.open = (endpoint, gallery, _params, options) => {
        if (options?.method) {
          writes.push(endpoint);
          return Promise.reject(new HttpError(409, "Unexpected mutation"));
        }
        if (gallery === "streaming") return Promise.resolve(Response.json(image));
        const fresh = ++reads >= rejectOnRead ? { ...copy, tags: [meta("no_import"), meta("streaming")] } : copy;
        return Promise.resolve(Response.json(fresh));
      };
      const id = crypto.randomUUID();
      const expected = { training: false, importing: false, rejecting: false, inbox: true,
        default_exists: false, default_importing: false, default_rejecting: false };
      reviews.enqueue({ id, source: source.url, image_id: "1", md5, decision: "import", expected, report: "r1" });
      reviews.claim(source.url, "previous");
      reviews.advanceOperation(id, "previous", 3);
      reviews.finishOperation(id, "previous", "Interrupted");
      const app = new Recommendations(() => source, new Predictions(worker, () => source, () => source),
        reviews, join(dir, "report.csv"), join(dir, "import.pt"), false);
      const router = new Router();
      app.register(router);
      await router.respond(new Request(`http://localhost/api/import-review/operations/${id}/retry`, {
        method: "POST", headers: { "content-type": "application/json" }, body: "{}",
      }));
      await app.close();
      assert.equal(reads, rejectOnRead);
      assert.deepEqual(writes, []);
      assert.equal(reviews.operations(source.url)[0].status, "failed");
      assert.equal(reviews.reviews("r1").size, 0);
    }
  } finally {
    reviews.close();
    Deno.removeSync(dir, { recursive: true });
  }
});

Deno.test("review uses saved numeric import scores across galleries, ties and pages, independent of style", async (t) => {
  const dir = Deno.makeTempDirSync();
  const reviews = new ImportReviews(join(dir, "reviews.sqlite"));
  const source = new Monbooru({ ...DEFAULT_SOURCE, token: "test" }, ["streaming", "default"]);
  const worker = new Inference(dir, []);
  worker.info = () => Promise.reject(new Error("saved order must not query a different local head"));
  const app = new Recommendations(() => source, new Predictions(worker, () => source, () => source),
    reviews, join(dir, "report.csv"), join(dir, "import.pt"), false);
  const router = new Router();
  app.register(router);
  const galleryRows = (gallery: string, scores: (number | null)[]) => scores.map((import_score, i) => {
    const id = i + 1;
    const hash = String(id + (gallery === "default" ? 100 : 0));
    const recommended = import_score === null ? null : import_score > .6 ? "true" : import_score < .4 ? "false" : "maybe";
    return {
      id, gallery, md5: hash.padStart(32, "0"), sha256: hash.padStart(64, "0"), is_inbox: true,
      import_score, recommended,
      tags: [{ category: "style", name: String(1 - (import_score ?? 0)) }, { category: "quality", name: "3" }],
    } as const;
  });
  const streaming = galleryRows("streaming", [.98, .91, .72, .95, .81, .94, .76, .89, .84, .78, .5, 0, 1e-8, null, null]);
  const defaults = galleryRows("default", [.91, .65, .99, .84, .84, .85, .91, .84, .9, null, null, .01]);
  const base = "http://localhost/api/import-review?sort=recommendation&rating=all";
  const call = async (params: string) => (await router.respond(new Request(base + params))).json();
  const compare = (a: typeof streaming[number], b: typeof streaming[number], dir: number) => {
    if (a.import_score === null && b.import_score !== null) return 1;
    if (b.import_score === null && a.import_score !== null) return -1;
    return dir * ((Number(a.import_score) - Number(b.import_score)) || a.id - b.id);
  };
  source.search = (gallery, q, options) => {
    if (q.includes("AND ( meta:import OR meta:no_import )")) return Promise.resolve({ results: [], total: 0 });
    assert.equal(options.sort, "import_score");
    const training = !q.includes("inbox:true");
    const dir = options.order === "asc" ? 1 : -1;
    const bucket = / recommended:(true|maybe|false)/.exec(q)?.[1];
    let rows = (gallery === "default" ? defaults : streaming)
      .filter(row => !bucket || row.recommended === bucket).sort((a, b) => compare(a, b, dir));
    if (options.after_import_score !== undefined) {
      const cursor = rows.findIndex(row => `${row.import_score ?? "none"}~${row.id}` === options.after_import_score);
      assert(cursor >= 0, String(options.after_import_score));
      rows = rows.slice(cursor + 1);
    }
    const results = rows.slice(0, Number(options.limit)).map(row => ({
      ...row, tags: [...row.tags, ...(training ? [{ category: "meta", name: "train_import" }] : [])],
    }));
    return Promise.resolve({ results, total: results.length });
  };
  try {
    for (const training of [false, true]) for (const order of ["asc", "desc"]) {
      const dir = order === "asc" ? 1 : -1;
      const expected = [...(training ? defaults : []), ...streaming].sort((a, b) => compare(a, b, dir));
      const actual = [];
      let cursor = "";
      do {
        const page = await call(`&order=${order}` + (training ? "&train_import_only=1" : "") + cursor);
        actual.push(...page.cards);
        assert(actual.length <= expected.length);
        cursor = page.before ? "&before=" + encodeURIComponent(page.before) : "";
      } while (cursor);
      assert.deepEqual(actual.map(card => [card.gallery, Number(card.image_id), card.import_score]),
        expected.map(row => [row.gallery, row.id, row.import_score]));
      assert.equal(actual.at(-1).recommendation, null);
      if (!training && order === "desc") {
        assert.equal(actual[0].import_score, .98);
        assert.equal(actual[0].recommendation, "recommended");
        assert(actual[0].point.x < actual[1].point.x);
      }
    }
    const only = await call("&recommendation=uncertain");
    assert.deepEqual(only.cards.map((c: ImageRow) => c.import_score), [.5]);
    assert.equal(only.cards[0].recommendation, "uncertain");
    await t.step("signed cursors resume in either order, with missing scores always last", async () => {
      const scores = [-10, -8.5, -0.25, -0.25, -1e-8, 0, 0.25, 4.75, 10, null, null];
      streaming.splice(0, streaming.length, ...galleryRows("streaming", scores));
      for (const order of ["asc", "desc"]) {
        const ids = order === "asc" ? [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11] : [9, 8, 7, 6, 5, 4, 3, 2, 1, 11, 10];
        const first = await call(`&order=${order}`);
        assert.equal(first.before, order === "asc" ? "4.75~8:-:-" : "-8.5~2:-:-");
        const last = await call(`&order=${order}&before=${encodeURIComponent(first.before)}`);
        assert.equal(last.before, null);
        assert.deepEqual([...first.cards, ...last.cards].map(card => card.import_score), ids.map(id => scores[id - 1]));
        for (const [index, id] of ids.entries()) {
          const cursor = `${scores[id - 1] ?? "none"}~${id}`;
          const page = await call(`&order=${order}&before=${encodeURIComponent(cursor)}`);
          assert.deepEqual(page.cards.map((card: { image_id: string }) => Number(card.image_id)),
            ids.slice(index + 1, index + 9));
        }
      }
    });
    await t.step("only finite scores in [-10, 10] can reach or come from Monbooru", async () => {
      for (const value of [NaN, Infinity, -Infinity, 10.1, -10.1]) {
        await assert.rejects(call(`&before=${value}~1:-:-`), { status: 400 });
        source.search = () => Promise.resolve({ results: [{ ...streaming[0], import_score: value, tags: [] }], total: 1 });
        await assert.rejects(call(""), { status: 502 });
      }
      await assert.rejects(call("&before=1e999~1:-:-"), { status: 400 });
      source.search = (_gallery, q, options) => {
        if (!q.includes("inbox:true")) return Promise.resolve({ results: [], total: 0 });
        assert.equal(options.after_import_score, "-1e+1~1");
        const row = galleryRows("streaming", [0.25])[0];
        return Promise.resolve({ results: [{ ...row, import_score_mode: "regression", import_threshold: -2, tags: [] }], total: 1 });
      };
      const { cards: [card] } = await call("&order=asc&before=-1e%2B1~1:-:-");
      assert.equal(card.mode, "regression");
      assert.equal(card.threshold, -2);
      assert.equal(card.import_score, 0.25);
    });
    await t.step("sort=rank uses Monbooru sort=rank and after_rank cursor while returning both import_score and rank", async () => {
      source.search = (_gallery, q, options) => {
        if (q.includes("AND ( meta:import OR meta:no_import )")) return Promise.resolve({ results: [], total: 0 });
        assert.equal(options.sort, "rank");
        assert.equal(options.after_import_score, undefined);
        const rows = [
          { ...galleryRows("streaming", [2.5])[0], id: 10, md5: "1".repeat(32), sha256: "a".repeat(64), import_score_mode: "regression" as const, rank: 7.25, tags: [] },
          { ...galleryRows("streaming", [8.0])[0], id: 11, md5: "2".repeat(32), sha256: "b".repeat(64), import_score_mode: "regression" as const, rank: -1.5, tags: [] },
          { ...galleryRows("streaming", [4.0])[0], id: 12, md5: "3".repeat(32), sha256: "c".repeat(64), import_score_mode: "regression" as const, rank: null, tags: [] },
        ];
        if (options.after_rank !== undefined) {
          assert.equal(options.after_rank, "7.25~10");
          return Promise.resolve({ results: rows.slice(1), total: 2 });
        }
        return Promise.resolve({ results: rows, total: 3 });
      };
      type RankCard = { image_id: string; rank: number | null; import_score: number | null };
      const first = await (await router.respond(new Request("http://localhost/api/import-review?sort=rank&order=desc&rating=all"))).json();
      assert.deepEqual(first.cards.map((c: RankCard) => [Number(c.image_id), c.rank, c.import_score]), [
        [10, 7.25, 2.5],
        [11, -1.5, 8.0],
        [12, null, 4.0],
      ]);
      const second = await (await router.respond(new Request("http://localhost/api/import-review?sort=rank&order=desc&rating=all&before=7.25~10:-:-"))).json();
      assert.deepEqual(second.cards.map((c: RankCard) => [Number(c.image_id), c.rank]), [[11, -1.5], [12, null]]);
    });
    await t.step("saved scores in [0, 1] retain their explicit mode without a threshold", async () => {
      for (const mode of ["regression", "classification", null] as const) {
        source.search = (gallery, query) => {
          if (!query.includes("inbox:true")) return Promise.resolve({ results: [], total: 0 });
          const row = galleryRows(gallery, [0.42])[0];
          return Promise.resolve({ results: [{ ...row, import_score_mode: mode, tags: [] }], total: 1 });
        };
        const { cards: [card] } = await call("");
        assert.equal(card.import_score, 0.42);
        assert.equal(card.import_score_mode, mode);
      }
    });
    await t.step("classification rejects saved scores outside [0, 1]", async () => {
      for (const score of [-0.5, 1.5]) {
        const row = galleryRows("streaming", [score])[0];
        source.search = () => Promise.resolve({
          results: [{ ...row, import_score_mode: "classification", tags: [] }], total: 1,
        });
        await assert.rejects(call(""), { status: 502, message: /некорректный сохранённый прогноз/ });
      }
    });
    await t.step("training galleries cannot merge classification and regression scores", async () => {
      source.search = (gallery, _query, options) => {
        if (options.sort !== "import_score") return Promise.resolve({ results: [], total: 0 });
        const row = galleryRows(gallery, [0.42])[0];
        return Promise.resolve({
          results: [{
            ...row, import_score_mode: gallery === "default" ? "classification" : "regression",
            tags: [{ category: "meta", name: "train_import" }],
          }], total: 1,
        });
      };
      await assert.rejects(call("&train_import_only=1"), {
        status: 409,
        message: "В галереях смешаны старые [0, 1] и новые [−10, +10] оценки импорта. Дождитесь пересчёта Monbooru.",
      });
    });
    source.search = () => Promise.resolve({ results: [{ ...streaming[0], import_score: undefined, tags: [] }], total: 1 });
    await assert.rejects(call(""), { status: 502, message: /обновите Monbooru/ });
  } finally {
    await app.close();
    reviews.close();
    Deno.removeSync(dir, { recursive: true });
  }
});

Deno.test("SFW changes stop the second tag write and legacy upload after reading the original", async () => {
  const dir = await Deno.makeTempDir();
  const reviews = new ImportReviews(join(dir, "reviews.sqlite"));
  try {
    const source = new Monbooru({ ...DEFAULT_SOURCE, token: "test" }, ["streaming", "default"]);
    const bytes = new Uint8Array([1, 2, 3]), md5 = digest(bytes), sha256 = digest(bytes, "sha256");
    const image = { id: 1, md5, sha256, tags: [{ category: "meta", name: "no_import" }] };
    const writes: string[] = [];
    let version = 0;
    source.open = (path, _gallery, _params, options) => {
      if (!options?.method) return Promise.resolve(Response.json(image));
      writes.push(options.method + " " + path);
      version += 2;
      return Promise.resolve(Response.json([{ category: "meta", name: "import" }]));
    };
    source.search = () => Promise.resolve({ results: [] });
    source.supportsVerifiedTransfer = () => Promise.resolve(false);
    source.original = () => {
      version += 2;
      return Promise.resolve({ bytes, row: image, page: "", mime: "image/png" });
    };
    const router = new Router(), predictions = new Predictions(new Inference(dir, []), () => source, () => source);
    new Recommendations(() => source, predictions, reviews, join(dir, "report.csv"), join(dir, "import.pt"), false)
      .register(router, () => version);
    const decide = () => router.respond(new Request(`http://localhost/api/import-outliers/decision/1/${md5}`, {
      method: "POST", headers: { "content-type": "application/json" },
      body: JSON.stringify({ gallery: "streaming", decision: "import" }),
    }));
    await assert.rejects(decide(), { status: 403 });
    assert.deepEqual(writes, ["POST images/1/tags"]);
    image.tags[0].name = "import";
    await assert.rejects(decide(), { status: 403 });
    assert.equal(version, 4);
    assert.deepEqual(writes, ["POST images/1/tags"]);
  } finally { reviews.close(); await Deno.remove(dir, { recursive: true }); }
});

Deno.test("import-outliers rechecks SFW at each write and verifies the copy before streaming DELETE", async () => {
  const dir = await Deno.makeTempDir();
  const reviews = new ImportReviews(join(dir, "reviews.sqlite"));
  const source = new Monbooru({ ...DEFAULT_SOURCE, token: "test" }, ["streaming", "default"]);
  const bytes = new Uint8Array([3, 4, 5]);
  const md5 = digest(bytes), sha256 = digest(bytes, "sha256");
  const original = {
    id: "1", md5, sha256, canonical_path: "/streaming/1.png", is_inbox: true,
    tags: [{ category: "meta", name: "streaming" }],
  };
  let copy: (ImageRow & { canonical_path: string }) | undefined;
  let verified = false, deleted = 0, version = 0, flipAt = "";
  const writes: string[] = [];
  source.search = () => Promise.resolve({ results: copy ? [{ ...copy, gallery: "default" }] : [], total: copy ? 1 : 0 });
  source.open = (endpoint, gallery, _params, options) => {
    if (options?.method) writes.push(endpoint);
    if (endpoint === flipAt) version += 2;
    if (endpoint === "openapi.json") {
      return Promise.resolve(Response.json({
        paths: {
          "/images/{id}/transfer-copy": { post: { operationId: "verifiedTransferCopy" } },
          "/images/{id}/verify-file": { get: { operationId: "verifyOriginalFile" } },
        },
      }));
    }
    if (endpoint === "images/1/transfer-copy") {
      copy = { id: "9", md5, sha256, canonical_path: "/default/9.png", tags: [] };
      return Promise.resolve(Response.json(copy));
    }
    if (endpoint === "images/9/tags" && gallery === "default") {
      const { tags } = JSON.parse(String(options?.body));
      copy!.tags!.push(...tags.map((t: string) => ({ category: "meta", name: t.split(":")[1] })));
      return Promise.resolve(Response.json(copy!.tags));
    }
    if (endpoint === "images/9/verify-file" && gallery === "default") {
      verified = true;
      return Promise.resolve(Response.json({ verified: true, gallery, id: "9", md5, sha256 }));
    }
    if (endpoint === "images/1" && !options?.method) {
      if (deleted) return Promise.reject(new HttpError(404, "not found"));
      return Promise.resolve(Response.json(original));
    }
    if (endpoint === "images/9" && gallery === "default") return Promise.resolve(Response.json(copy));
    if (endpoint === "images/1/tags" && gallery === "streaming") {
      const { tags } = JSON.parse(String(options?.body));
      original.tags = [...original.tags, ...tags.map((t: string) => ({ category: "meta", name: t.split(":")[1] }))];
      return Promise.resolve(Response.json(original.tags));
    }
    if (endpoint === "images/1" && options?.method === "PATCH") {
      original.is_inbox = false;
      return Promise.resolve(new Response(null));
    }
    if (endpoint === "images/1/guarded" && gallery === "streaming") {
      assert.equal(options?.method, "DELETE");
      assert(verified);
      deleted++;
      return Promise.resolve(new Response(null, { status: 204 }));
    }
    return Promise.reject(new Error(`Unexpected Monbooru request ${endpoint}`));
  };
  source.original = () => deleted ? Promise.reject(new HttpError(404, "deleted"))
    : Promise.resolve({ bytes, row: original, page: "", mime: "image/png" });
  const worker = new Inference(dir, []);
  worker.info = () => Promise.resolve({ xy: null, import: null });
  const predictions = new Predictions(worker, () => source, () => source);
  const app = new Recommendations(() => source, predictions, reviews, join(dir, "report.csv"), join(dir, "import.pt"), false);
  const router = new Router();
  app.register(router, () => version);
  try {
    await app.file(source, "streaming", "1", md5);
    const decide = () => router.respond(
      new Request(`http://localhost/api/import-outliers/decision/1/${md5}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ gallery: "streaming", decision: "import" }),
      }),
    );
    for (const [stage, expected] of [
      ["openapi.json", "images/1/tags"],
      ["images/1/transfer-copy", "images/1/transfer-copy"],
      ["images/9/tags", "images/9/tags"],
      ["images/9/verify-file", "images/1"],
    ]) {
      flipAt = stage;
      await assert.rejects(decide(), { status: 403 });
      assert.deepEqual(writes.splice(0), [expected]);
    }
    flipAt = "";
    const response = await decide();
    assert.deepEqual(writes, ["images/1/guarded"]);
    assert.equal(response.status, 200);
    assert.equal(verified, true);
    assert.equal(deleted, 1);
    await assert.rejects(app.file(source, "streaming", "1", md5), { status: 404 });
  } finally {
    await app.close();
    reviews.close();
    Deno.removeSync(dir, { recursive: true });
  }
});

Deno.test("global SFW filters review cards, recommendation buckets, report errors and cached previews", async () => {
  const dir = await Deno.makeTempDir();
  const reviews = new ImportReviews(join(dir, "reviews.sqlite"));
  try {
    let sfw = false;
    const source = new Monbooru({ ...DEFAULT_SOURCE, token: "test" }, ["streaming", "default"]);
    const worker = new Inference(dir, []);
    worker.info = () => Promise.resolve({ xy: null, import: null });
    const report = join(dir, "report.csv");
    const rows = ["general", "explicit", ""].map((rating, i) => ({
      id: String(i + 1), md5: String(i + 1).repeat(32), sha256: String(i + 1).repeat(64),
      gallery: "streaming", is_inbox: true, tags: [{ category: "rating", name: rating }],
    }));
    Deno.writeTextFileSync(report, "gallery,image_id,md5,label,import_score,train_import_score,oof_fold,rating\n" +
      rows.map(({ id, md5, tags }) => `streaming,${id},${md5},0,0.9,0.8,1,${tags[0].name}\n`).join(""));
    source.search = (_gallery, query) => {
      if (query.includes("meta:import OR meta:no_import")) return Promise.resolve({ results: [], total: 0 });
      assert.match(query, /rating:general/);
      assert.doesNotMatch(query, /rating:explicit/);
      const results = query.includes("recommended:") && !query.includes("recommended:true") ? [] : rows.toReversed();
      return Promise.resolve({ results, total: results.length });
    };
    source.open = path => Promise.resolve(Response.json(rows[Number(path.split("/")[1]) - 1]));
    const bytes = new Uint8Array([1, 2, 3]);
    source.file = () => Promise.resolve({ bytes, mime: "image/jpeg" });
    source.original = (_md5, _gallery, id) => Promise.resolve({ bytes, mime: "image/jpeg", page: "", row: rows[Number(id) - 1] });
    worker.preview = () => Promise.resolve(bytes);
    const router = new Router();
    new Recommendations(() => source, new Predictions(worker, () => source, () => source), reviews,
      report, join(dir, "import.pt"), false, () => sfw).register(router);
    const get = (path: string) => router.respond(new Request("http://localhost/api/import-" + path));
    const data = async (path: string) => (await get(path)).json();
    assert.equal((await data("outliers")).sources.final.errors.length, 3);
    const asset = (page: string, kind: string, i: number) =>
      get(`${page}/${kind}/${rows[i].id}/${rows[i].md5}?gallery=streaming`);
    assert.equal((await asset("outliers", "image", 1)).status, 200);
    sfw = true;
    for (const rating of ["explicit", "all"]) {
      const feed = await data("review?rating=" + rating);
      assert.deepEqual(feed.cards.map((row: { image_id: string }) => row.image_id), ["1"]);
      assert.deepEqual(await data("review/recommendations?id=1&id=2&id=3&rating=" + rating), { "1": "recommended" });
    }
    const result = await data("outliers");
    assert.equal(result.total, 1);
    for (const name of ["oof", "final"]) {
      assert.equal(result.sources[name].scored, 1);
      assert.deepEqual(result.sources[name].errors.map((row: { image_id: string }) => row.image_id), ["1"]);
    }
    rows[1].tags[0].name = "general"; // The stored report still disallows this file.
    const denied = { status: 403, message: "Изображение скрыто глобальным режимом SFW." };
    for (const page of ["review", "outliers"]) {
      for (const kind of ["image", "thumbnail"]) {
        await assert.rejects(asset(page, kind, 1), denied);
        await assert.rejects(asset(page, kind, 2), denied);
        assert.equal((await asset(page, kind, 0)).status, 200);
        rows[0].tags[0].name = "sensitive";
        await assert.rejects(asset(page, kind, 0), denied);
        rows[0].tags[0].name = "general";
      }
    }
    sfw = false;
    assert.equal((await data("outliers")).total, 3);
    worker.preview = () => {
      sfw = true;
      return Promise.resolve(bytes);
    };
    await assert.rejects(asset("review", "image", 2), denied);
    sfw = false;
    source.file = () => {
      sfw = true;
      return Promise.resolve({ bytes, mime: "image/jpeg" });
    };
    await assert.rejects(asset("review", "thumbnail", 1), denied);
  } finally { reviews.close(); await Deno.remove(dir, { recursive: true }); }
});

Deno.test("SFW never hides a default copy from transfer and shared-path deletion checks", async () => {
  const dir = await Deno.makeTempDir();
  const reviews = new ImportReviews(join(dir, "reviews.sqlite"));
  try {
    const source = new Monbooru({ ...DEFAULT_SOURCE, token: "test" }, ["streaming", "default"], undefined, true);
    const md5 = "1".repeat(32), sha256 = "a".repeat(64);
    const file = { id: 1, md5, sha256, canonical_path: "/shared/image.jpg" };
    source.open = (path, gallery, params) => {
      if (path === "images/1") return Promise.resolve(Response.json({ ...file, rating: "general" }));
      assert.equal(path, "images/search");
      assert.equal(gallery, "default");
      assert.equal(params?.q, `hash:${sha256}`);
      return Promise.resolve(Response.json({ results: [{ ...file, id: 2, rating: "explicit" }] }));
    };
    const worker = new Inference(dir, []);
    const router = new Router();
    new Recommendations(() => source, new Predictions(worker, () => source, () => source), reviews,
      join(dir, "report.csv"), join(dir, "import.pt"), false, () => true).register(router);
    const state = await router.respond(new Request(`http://localhost/api/import-outliers/decision/1/${md5}?gallery=streaming`));
    assert.equal((await state.json()).default_exists, true);
    await assert.rejects(router.respond(new Request(`http://localhost/api/import-review/delete/1/${md5}`, {
      method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ gallery: "streaming", sha256 }),
    })), { status: 409, message: /обеими галереями/ });
  } finally { reviews.close(); await Deno.remove(dir, { recursive: true }); }
});

Deno.test("outlier decisions reject hidden images before writes and verify the copy when SFW is off", async () => {
  const dir = await Deno.makeTempDir();
  const reviews = new ImportReviews(join(dir, "reviews.sqlite"));
  let sfw = true;
  const source = new Monbooru({ ...DEFAULT_SOURCE, token: "test" }, ["streaming", "default"], undefined, () => sfw);
  const bytes = new Uint8Array([3, 4, 5]);
  const md5 = digest(bytes), sha256 = digest(bytes, "sha256");
  const tags = ["import", "streaming"].map(name => ({ category: "meta", name }));
  const original = { id: "1", md5, sha256, rating: "explicit", tags, canonical_path: "/streaming/1.png" };
  const copy = { ...original, id: "9", canonical_path: "/default/9.png" };
  let verified = false, deleted = false;
  source.open = (endpoint, gallery, params, options) => {
    if (endpoint === "openapi.json") return Promise.resolve(Response.json({ paths: {} }));
    if (endpoint === "images/1") {
      if (deleted) return Promise.reject(new HttpError(404, "not found"));
      return Promise.resolve(Response.json(original));
    }
    if (endpoint === "images/1/guarded") {
      assert.equal(gallery, "streaming");
      assert.equal(options?.method, "DELETE");
      assert.equal(JSON.parse(String(options.body)).sha256, sha256);
      assert(verified);
      deleted = true;
      return Promise.resolve(new Response(null, { status: 204 }));
    }
    assert.equal(gallery, "default");
    if (endpoint === "images/search") {
      assert.doesNotMatch(String(params?.q), /rating:general/);
      return Promise.resolve(Response.json({ results: [copy] }));
    }
    if (endpoint === "images/9") return Promise.resolve(Response.json(copy));
    assert.equal(endpoint, "images/9/file");
    verified = true;
    return Promise.resolve(new Response(bytes, { headers: { "content-type": "image/png" } }));
  };
  const worker = new Inference(dir, []);
  worker.info = () => Promise.resolve({ xy: null, import: null });
  const predictions = new Predictions(worker, () => source, () => source);
  const app = new Recommendations(() => source, predictions, reviews,
    join(dir, "report.csv"), join(dir, "import.pt"), false, () => sfw);
  const router = new Router();
  app.register(router);
  try {
    const url = "http://localhost/api/import-outliers";
    const decision = url + "/decision/1/" + md5;
    const post = () => router.respond(new Request(decision, {
      method: "POST", headers: { "content-type": "application/json" },
      body: JSON.stringify({ gallery: "streaming", decision: "import" }),
    }));
    for (const rating of ["explicit", ""]) {
      original.rating = rating;
      await assert.rejects(router.respond(new Request(decision + "?gallery=streaming")), { status: 403 });
      await assert.rejects(post(), { status: 403 });
    }
    original.rating = "general";
    await assert.rejects(post(), { status: 403 }); // The default copy is still hidden.
    assert(!verified && !deleted);
    sfw = false;
    const response = await post();
    assert.equal(response.status, 200);
    assert(deleted);
    sfw = true;
    await assert.rejects(router.respond(new Request(url + "/image/9/" + md5 + "?gallery=default")), { status: 403 });
  } finally {
    await app.close();
    reviews.close();
    await Deno.remove(dir, { recursive: true });
  }
});

Deno.test("explanations check the target and enrich only visible neighbors", async () => {
  const dir = await Deno.makeTempDir();
  const reviews = new ImportReviews(join(dir, "reviews.sqlite"));
  try {
    let sfw = true;
    const source = new Monbooru({ ...DEFAULT_SOURCE, token: "test" }, ["streaming", "default"]);
    const rows = ["general", "general", "general", "explicit", null].map((rating, i) => ({
      id: i + 1, gallery: i === 1 ? "default" : "streaming", md5: String(i + 1).repeat(32), rating,
      tags: i === 2 ? [{ category: "meta", name: "no_import" }]
        : [{ category: "style", name: "1" }, { category: "quality", name: "2" }],
    }));
    source.matches = (hashes, _field, query) => {
      if (sfw) assert.match(query!, /rating:general/);
      return Promise.resolve(rows.filter(row => hashes.includes(row.md5)));
    };
    const worker = new Inference(dir, []);
    const model = {
      revision: "reg", encoder_name: "test", image_size: 384, fusion: true, backbone: "fusion-v03",
      axes: { x: "X", y: "Y" }, oof_available: false, threshold: 0, uncertainty: null,
    };
    worker.info = () => Promise.resolve({ xy: model, import: { ...model, import_mode: "regression" } });
    worker.neighbors = md5 => {
      assert.equal(md5, rows[0].md5);
      return Promise.resolve({ available: true, results: rows.map(row => ({ md5: row.md5, similarity: 0.85 })) });
    };
    worker.predictXY = () => Promise.resolve({ values: { [rows[2].md5]: { x: 4, y: 5 } }, problem: null });
    worker.predictImport = inputs => {
      if (sfw) assert.deepEqual(inputs.map(i => i.md5), rows.slice(0, 3).map(row => row.md5));
      sfw = true;
      return Promise.resolve({
        values: { [rows[0].md5]: 0, [rows[1].md5]: 3 }, std: { [rows[0].md5]: 0.8 }, problem: null,
      });
    };
    const router = new Router();
    new Recommendations(() => source, new Predictions(worker, () => source, () => source),
      reviews, join(dir, "report.csv"), join(dir, "import.pt"), false, () => sfw).register(router);
    const get = (index: number, id = rows[index].id) => router.respond(new Request(
      `http://localhost/api/explain/${rows[index].md5}?gallery=streaming&image_id=${id}`,
    ));
    for (const index of [3, 4]) await assert.rejects(get(index), { status: 403 });
    await assert.rejects(get(0, 5), { status: 403 });
    const data = await (await get(0)).json();
    assert.equal(data.import_score, 0);
    assert.equal(data.import_std, 0.8);
    assert.equal(data.neighbors.length, 2);
    assert.equal(data.default_neighbors[0].md5, rows[1].md5);
    assert.equal(data.default_neighbors[0].import_score, 3);
    assert.equal(data.default_neighbors[0].x, 1);
    assert.equal(data.rejected_neighbors[0].md5, rows[2].md5);
    assert.equal(data.rejected_neighbors[0].y, 5);
    sfw = false;
    await assert.rejects(get(0), { status: 403 });
  } finally { reviews.close(); await Deno.remove(dir, { recursive: true }); }
});

Deno.test("step 5 cleanup requires manual intervention and cannot be requeued", async () => {
  const dir = await Deno.makeTempDir();
  const reviews = new ImportReviews(join(dir, "reviews.sqlite"));
  try {
    const source = new Monbooru({ ...DEFAULT_SOURCE, token: "test" }, ["streaming"]);
    const id = crypto.randomUUID();
    reviews.enqueue({ id, source: source.url, image_id: "1", md5: "a".repeat(32),
      decision: "import", expected: {}, report: null });
    reviews.claim(source.url, "previous");
    reviews.advanceOperation(id, "previous", 5);
    reviews.finishOperation(id, "previous", "changed files");
    const router = new Router();
    const predictions = new Predictions(new Inference(dir, []), () => source, () => source);
    new Recommendations(() => source, predictions, reviews, "", "", false).register(router);
    const path = "http://localhost/api/import-review/operations";
    const [operation] = await (await router.respond(new Request(path))).json();
    assert.equal(operation.retryable, false);
    await assert.rejects(router.respond(new Request(`${path}/${id}/retry`, {
      method: "POST", headers: { "content-type": "application/json" }, body: "{}",
    })), { status: 409 });
    assert.equal(reviews.operations(source.url)[0].status, "failed");
  } finally { reviews.close(); await Deno.remove(dir, { recursive: true }); }
});

Deno.test("a successful journal write supersedes a temporary report override", async () => {
  const dir = await Deno.makeTempDir();
  const reviews = new ImportReviews(join(dir, "reviews.sqlite"));
  try {
    const source = new Monbooru({ ...DEFAULT_SOURCE, token: "test" }, ["default"]);
    const md5 = "1".repeat(32), path = join(dir, "report.csv");
    await Deno.writeTextFile(path, "gallery,image_id,md5,label,import_score\ndefault,1," + md5 + ",1,0.8\n");
    let label = "no_import";
    source.open = () => Promise.resolve(Response.json({ id: 1, md5, tags: [{ category: "meta", name: label }] }));
    const worker = new Inference(dir, []);
    worker.info = () => Promise.resolve({ xy: null, import: null });
    const predictions = new Predictions(worker, () => source, () => source);
    const router = new Router();
    new Recommendations(() => source, predictions, reviews, path, join(dir, "import.pt"), false).register(router);
    const decide = async (decision: string) => (await router.respond(new Request(
      `http://localhost/api/import-outliers/decision/1/${md5}`, {
        method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ gallery: "default", decision }),
      },
    ))).json();
    const write = reviews.review, log = console.error;
    try {
      reviews.review = () => { throw new Error("journal offline"); };
      console.error = (label, error) => {
        assert.equal(label, "Журнал разбора");
        assert.equal(error.message, "journal offline");
      };
      assert.ok((await decide("reject")).warning);
    } finally { reviews.review = write; console.error = log; }
    const report = await (await router.respond(new Request("http://localhost/api/import-outliers"))).json();
    assert.equal(report.sources.final.errors[0].label, 0);
    label = "import";
    assert.deepEqual((await decide("import")).report.sources.final.errors, []);
  } finally { reviews.close(); await Deno.remove(dir, { recursive: true }); }
});

Deno.test("review JSON and recommendation streams reject SFW changes during searches and scoring", async () => {
  const dir = await Deno.makeTempDir();
  const reviews = new ImportReviews(join(dir, "reviews.sqlite"));
  try {
    const sfw = new SfwState(dir), router = new Router();
    const source = new Monbooru({ ...DEFAULT_SOURCE, token: "test" }, ["streaming"]);
    const worker = new Inference(dir, []);
    const row = { id: 1, gallery: "streaming", is_inbox: true, md5: "a".repeat(32), sha256: "b".repeat(64) };
    const predictions = new Predictions(worker, () => source, () => source);
    new Recommendations(() => source, predictions, reviews, "", "", false, () => sfw.enabled()).register(router);
    registerModels(router, worker, () => source, () => source, sfw);
    let flipDuringSearch = true;
    const searchGate = Promise.withResolvers<void>();
    let delay = false;
    source.search = async (_gallery, query) => {
      if (delay) await searchGate.promise;
      if (flipDuringSearch && (query.includes("recommended:true") || query.includes("inbox:true"))) {
        sfw.set(true);
        sfw.set(false);
      }
      const results = query.includes("recommended:true") || query.includes("inbox:true") ? [row] : [];
      return Promise.resolve({ results, total: results.length });
    };
    worker.info = () => Promise.resolve({ xy: null, import: {
      revision: "r", encoder_name: "test", image_size: 384, fusion: true, backbone: "test",
      axes: { x: "x", y: "y" }, oof_available: false, threshold: null, uncertainty: null, import_calibrated: true,
    } });
    worker.predictImport = () => {
      sfw.set(true);
      return Promise.resolve({ values: { [row.md5]: 0.9 }, problem: null });
    };
    const get = (path: string) => router.respond(new Request("http://localhost/api/import-review" + path));
    const recs = "/recommendations?id=1&details=1";
    await assert.rejects(get("?rating=all"), { status: 403 });
    await assert.rejects(get(recs), { status: 403 });
    delay = true;
    const stream = await get(recs + "&stream=1");
    searchGate.resolve();
    await assert.rejects(stream.text(), { status: 403 });
    flipDuringSearch = false;
    await assert.rejects(get(recs), { status: 403 });
    sfw.set(false);
    const reader = (await get(recs + "&stream=1")).body!.getReader();
    assert.deepEqual(JSON.parse(new TextDecoder().decode((await reader.read()).value)), { 1: { category: "recommended" } });
    await assert.rejects(reader.read(), { status: 403 });
  } finally { reviews.close(); await Deno.remove(dir, { recursive: true }); }
});

Deno.test("recommender pair edits recheck SFW, rating and availability at the last image lookup", async () => {
  const dir = await Deno.makeTempDir();
  const reviews = new ImportReviews(join(dir, "reviews.sqlite"));
  try {
    let version = 0, reads = 0, writes = 0, change = "";
    const source = new Monbooru({ ...DEFAULT_SOURCE, token: "test" }, ["default"]);
    const worker = new Inference(dir, []), router = new Router();
    const entries = [1, 2].map(i => ({ image_id: String(i), md5: String(i).repeat(32), gallery: "default" as const, label: i % 2 }));
    const app = new Recommendations(() => source, new Predictions(worker, () => source, () => source),
      reviews, join(dir, "report.csv"), join(dir, "import.pt"), false, () => true);
    app.trainingImages = () => Promise.resolve(entries);
    app.register(router, () => version);
    source.open = (path, _gallery, _params, options) => {
      if (options?.method) writes++;
      const commit = ++reads === 3;
      if (commit && change === "version") version += 2;
      const row = entries[Number(path.split("/")[1]) - 1];
      return Promise.resolve(Response.json({
        ...row, id: row.image_id, tags: [], is_missing: commit && change === "missing",
        rating: commit && change === "rating" ? "explicit" : "general",
      }));
    };
    for (change of ["version", "rating", "missing"]) {
      reads = 0;
      await assert.rejects(router.respond(new Request("http://localhost/api/similar/recommendation-labels", {
        method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ entries, action: "reject" }),
      })), { status: 403 });
      assert.equal(reads, 3);
      assert.equal(writes, 0);
    }
  } finally { reviews.close(); await Deno.remove(dir, { recursive: true }); }
});
