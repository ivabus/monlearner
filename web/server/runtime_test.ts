import assert from "node:assert/strict";
import { join } from "node:path";
import { digest, HttpError, Router } from "./http.ts";
import { Inference, type ModelInfo } from "./inference.ts";
import { resolveMonEmbedDB } from "./main.ts";
import { registerModels } from "./model-routes.ts";
import { Monbooru } from "./monbooru.ts";
import { options, ROOT } from "./options.ts";
import { importTrainingArgs, registerRuntime, scorerBinary, trainingHyperparameters, TrainingJob, trainingOutput } from "./runtime.ts";
import { DEFAULT_SOURCE, Ratings } from "./storage.ts";

const xy: ModelInfo = {
  revision: "xy", encoder_name: "test", image_size: 384, fusion: true, backbone: "fusion-v03",
  axes: { x: "X", y: "Y" }, oof_available: false, threshold: null, uncertainty: null,
};

Deno.test("training archives every line live, keeps a bounded preview and preserves earlier runs", async () => {
  const dir = await Deno.makeTempDir();
  try {
    const state = join(dir, "state.json"), logs = join(dir, "training-logs", "xy");
    const gate = Promise.withResolvers<void>();
    const lines = ["CSV · подробности", 'MONLEARNER_LOSS\t["X","mse",1,0.25]',
      "MONLEARNER_PROGRESS\tRBF · Матрица ядра: 1/2", "", ...Array.from({ length: 50 }, (_, i) => `epoch ${i}`),
      "я".repeat(3100) + "  "];
    const job = new TrainingJob(state, logs, async line => {
      for (const text of lines) line(text);
      await gate.promise;
      return "готово";
    });
    const live = job.status(true);
    assert.equal(live.status, "running");
    assert.equal(job.status(true).run_id, live.run_id);
    assert.equal(live.log.length, 40);
    assert.equal(live.log.at(-1)?.length, 2000);
    assert.deepEqual(live.loss[0].points, [[1, 0.25]]);
    assert.equal(JSON.parse(Deno.readTextFileSync(state)).log_path, live.log_path);
    const partial = Deno.readTextFileSync(live.log_path!);
    assert.deepEqual(partial.split("\n").slice(1, -1), lines);
    gate.resolve();
    await job.finished;
    const complete = Deno.readTextFileSync(live.log_path!);
    assert(complete.startsWith(partial));
    assert.match(complete, /succeeded: готово\n$/);

    const restarted = new TrainingJob(state, logs, line => {
      line("ошибка тренера");
      return Promise.reject(new Error("код выхода 1"));
    });
    assert.equal(restarted.status(false).log_path, live.log_path);
    const second = restarted.status(true);
    await restarted.finished;
    assert.notEqual(second.log_path, live.log_path);
    assert.equal(restarted.status(false).status, "failed");
    assert.match(Deno.readTextFileSync(second.log_path!), /ошибка тренера\n.*failed: код выхода 1\n$/);
    assert.equal(Deno.readTextFileSync(live.log_path!), complete);
  } finally { await Deno.remove(dir, { recursive: true }); }
});

Deno.test("training does not start without a writable archive", async () => {
  const dir = await Deno.makeTempDir();
  try {
    const notDir = join(dir, "not-a-directory");
    Deno.writeTextFileSync(notDir, "");
    let called = false;
    const job = new TrainingJob(join(dir, "state.json"), notDir, () => { called = true; return Promise.resolve(""); });
    assert.throws(() => job.status(true), { status: 503 });
    assert.equal(job.status(false).status, "failed");
    assert.equal(called, false);
  } finally { await Deno.remove(dir, { recursive: true }); }
});

Deno.test("model deployment selects the Metal scorer for the resolved architecture", () => {
  for (const version of ["0.3", "0.5", "0.6"]) {
    assert.equal(scorerBinary(version), join(ROOT, `rust-infer/dist/monlearner-v${version}-metal`));
  }
  for (const version of [undefined, null, "0.4"]) assert.equal(scorerBinary(version), null);
});

Deno.test("training output is separate from the checkpoint loaded at startup", () => {
  const xy = "/tmp/models/head.pt";
  const importer = "/tmp/models/.monlearner/import-model.pt";
  if (trainingOutput(xy) !== "/tmp/models/.trained/head.pt" ||
    trainingOutput(importer) !== "/tmp/models/.monlearner/.trained/import-model.pt" ||
    trainingOutput(trainingOutput(xy)) === trainingOutput(xy)) {
    throw new Error("training can overwrite an active checkpoint");
  }
});

Deno.test("X/Y and Arena accept their own optimizer controls", () => {
  const xy = trainingHyperparameters({ epochs_x: 1, epochs_y: 30, learning_rate: 2e-4 }, "xy");
  if (xy.epochsX !== 1 || xy.epochsY !== 30 || xy.learningRate !== 2e-4) throw new Error("invalid X/Y options");
  const reg = trainingHyperparameters({ epochs: 42, learning_rate: 1e-4, pairwise_weight: 0.25 }, "import");
  assert.deepEqual([reg.epochs, reg.learningRate, reg.pairwiseWeight], [42, 1e-4, 0.25]);
  assert.equal(trainingHyperparameters({ pairwise_weight: 0 }, "import").pairwiseWeight, 0);
  for (const body of [
    { epochs_x: 1 }, { epochs_y: 1 }, { epochs: 0 }, { epochs: 2.5 }, { epochs: Number.MAX_SAFE_INTEGER + 1 },
    { learning_rate: 0 }, { learning_rate: NaN }, { no_age_decay: true },
    { pairwise_weight: -0.2 }, { pairwise_weight: Infinity }, { pairwise_weight: "0.5" },
  ]) {
    assert.throws(() => trainingHyperparameters(body, "import"), { status: 400 });
  }
});

Deno.test("Arena training uses the selected directory and optional offline validation tags", () => {
  const dir = Deno.makeTempDirSync();
  try {
    assert.equal(options([]).arenaDir, join(ROOT, ".monlearner"));
    const settings = options(["--arena-dir", dir]);
    assert.equal(settings.arenaBootstrap, join(dir, "arena-bootstrap.pt"));
    const dataset = join(dir, "tags.csv");
    const base = ["--architecture", "regressor", "--arena-dir", dir];
    const offline = { offline: true, epochs: 2, pairwiseWeight: 0, dataset };
    const args = [...base, "--epochs", "2", "--pairwise-weight", "0", "--offline"];
    assert.deepEqual(importTrainingArgs(settings.arenaDir, offline), args);
    Deno.writeTextFileSync(dataset, "");
    assert.deepEqual(importTrainingArgs(dir, offline), [...args, "--dataset", dataset]);
    assert.deepEqual(importTrainingArgs(dir, { dataset }), base);
  } finally { Deno.removeSync(dir, { recursive: true }); }
});

Deno.test("regressor tuning validates ranges and forwards explicit zeros to train-import", () => {
  const tuning = trainingHyperparameters({
    dropout: 0.15, played_weight: 4, unplayed_weight: 0.5, batch_size: 256,
  }, "import");
  assert.deepEqual(importTrainingArgs("arena", tuning), [
    "--architecture", "regressor", "--arena-dir", "arena", "--dropout", "0.15",
    "--played-weight", "4", "--unplayed-weight", "0.5", "--batch-size", "256",
  ]);
  const minimum = trainingHyperparameters({
    dropout: 0, played_weight: 0, unplayed_weight: 0, batch_size: 1,
  }, "import");
  assert.deepEqual(importTrainingArgs("arena", minimum).slice(4), [
    "--dropout", "0", "--played-weight", "0", "--unplayed-weight", "0", "--batch-size", "1",
  ]);
  assert.equal(trainingHyperparameters({ dropout: 0.99999 }, "import").dropout, 0.99999);
  for (const key of ["dropout", "played_weight", "unplayed_weight", "batch_size"]) {
    assert.throws(() => trainingHyperparameters({ [key]: key === "batch_size" ? 1 : 0.5 }, "xy"), { status: 400 });
    for (const value of [-1, NaN, Infinity, "1", null, false]) {
      assert.throws(() => trainingHyperparameters({ [key]: value }, "import"), { status: 400 });
    }
  }
  for (const body of [{ dropout: 1 }, { dropout: 2 }, { batch_size: 0 }, { batch_size: 1.5 }, { batch_size: 2 ** 53 }]) {
    assert.throws(() => trainingHyperparameters(body, "import"), { status: 400 });
  }
});

Deno.test("import training advertises Arena settings and the active regressor", async () => {
  const dir = Deno.makeTempDirSync();
  try {
    const settings = options(["--arena-dir", dir, "--reviews-db", join(dir, "state.sqlite")]);
    const worker = new Inference(dir, []);
    worker.info = () => Promise.resolve({ xy, import: {
      ...xy, revision: "import", import_mode: "regression", import_architecture: "xy-style-import-regressor-v1",
      trained_at: "2026-12-25T12:00:00Z", activated_at: "2026-12-25T13:00:00Z",
      import_regressor: { members: 3, hidden_widths: [128, 64], pairwise_weight: 0.25 },
    } });
    const router = new Router();
    const stop = registerRuntime(router, settings, new Ratings(dir), worker, () => DEFAULT_SOURCE);
    const { info } = await (await router.respond(new Request("http://localhost/api/map/import/training"))).json();
    assert.equal(info.supports_epochs, true);
    assert.equal(info.supports_learning_rate, true);
    assert.equal(info.supports_pairwise_weight, true);
    assert.equal(info.supports_dropout, true);
    assert.equal(info.supports_played_weight, true);
    assert.equal(info.supports_unplayed_weight, true);
    assert.equal(info.supports_batch_size, true);
    assert.equal(info.model_type, "Регрессор [−10…+10]");
    assert.equal(info.revision, "import");
    assert.equal(info.trained_at, "2026-12-25T12:00:00Z");
    assert.equal(info.activated_at, "2026-12-25T13:00:00Z");
    assert.deepEqual(info.data, [join(dir, "arena-items.csv"), "Галереи default и streaming"]);
    assert.equal(info.architecture, "Регрессор импорта (−10…+10) · ансамбль 3 × MLP 128 → 64 · Smooth L1 + BT");
    await stop();
  } finally { Deno.removeSync(dir, { recursive: true }); }
});

Deno.test("import activation stages the versioned report before reload and keeps both sources until verified", async () => {
  const dir = await Deno.makeTempDir();
  const output = Deno.Command.prototype.output;
  try {
    const settings = options(["--import-checkpoint", join(dir, "import.pt"), "--reviews-db", join(dir, "state.sqlite")]);
    const trained = trainingOutput(settings.importCheckpoint);
    const report = "gallery,image_id,md5,label,import_score\n";
    const sha256 = digest(report, "sha256");
    const source = join(dir, ".trained", ".import-reports", `${sha256}.csv`);
    const target = join(dir, ".import-reports", `${sha256}.csv`);
    await Deno.mkdir(join(dir, ".trained", ".import-reports"), { recursive: true });
    await Deno.writeTextFile(trained, "candidate");
    // Only the checkpoint metadata lookup needs an external command.
    Deno.Command.prototype.output = () => Promise.resolve({
      success: true, code: 0, signal: null,
      stdout: new TextEncoder().encode(JSON.stringify({ sha256 })), stderr: new Uint8Array(),
    });
    const worker = new Inference(dir, []);
    let model = { ...xy, revision: "old" };
    worker.info = () => Promise.resolve({ xy, import: model });
    let attempts = 0;
    worker.reload = (kinds, candidate) => {
      attempts++;
      assert.deepEqual(kinds, ["import"]);
      assert.equal(Deno.readTextFileSync(join(dir, candidate!)), "candidate");
      assert.equal(Deno.readTextFileSync(target), report);
      assert.equal(Deno.readTextFileSync(source), report);
      assert.equal(Deno.readTextFileSync(trained), "candidate");
      if (attempts === 1) return Promise.reject(new HttpError(422, "smoke failed"));
      if (attempts === 3) model = { ...xy, revision: "new", validation_report_sha256: sha256 };
      return Promise.resolve({ xy: "current", import: "loaded" });
    };
    const router = new Router();
    const stop = registerRuntime(router, settings, new Ratings(dir), worker, () => DEFAULT_SOURCE);
    const activate = () => router.respond(new Request("http://localhost/api/models/activate", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ kind: "import" }),
    }));
    await assert.rejects(activate(), { status: 422 });
    assert.equal(attempts, 0);
    await Deno.writeTextFile(source, report);
    await assert.rejects(activate(), { status: 422, message: "smoke failed" });
    await assert.rejects(activate(), { status: 422, message: /старой ревизии/ });
    assert.equal((await (await activate()).json()).import_revision, "new");
    assert.equal(await Deno.readTextFile(target), report);
    for (const path of [source, trained]) await assert.rejects(Deno.stat(path), Deno.errors.NotFound);
    await stop();
  } finally {
    Deno.Command.prototype.output = output;
    await Deno.remove(dir, { recursive: true });
  }
});

Deno.test("activation verifies the worker before consuming the trained checkpoint", async () => {
  const dir = Deno.makeTempDirSync();
  try {
    const settings = options(["--checkpoint", join(dir, "head.pt"), "--reviews-db", join(dir, "state.sqlite")]);
    const trained = trainingOutput(settings.checkpoint);
    Deno.mkdirSync(join(dir, ".trained"));
    Deno.writeTextFileSync(trained, "candidate");
    const trainedAt = Deno.statSync(trained).mtime!.toISOString();
    const worker = new Inference(dir, []);
    const initial = { ...xy, activated_at: "2026-01-01T00:00:00Z" };
    let reply: { outcomes: { xy: string }; info: { xy: ModelInfo | null; import: null }; smoke?: { xy: { ok: boolean; error?: string } } };
    // Stub only the Python transport so the real reload and metadata cache run.
    Object.assign(worker, { call: ({ op }: { op: string }) =>
      Promise.resolve(op === "info" ? { xy: initial, import: null } : reply) });
    const router = new Router();
    const stop = registerRuntime(router, settings, new Ratings(dir), worker, () => DEFAULT_SOURCE);
    const activate = () => router.respond(new Request("http://localhost/api/models/activate", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ kind: "xy" }),
    }));
    for (const [smoke, message] of [
      [{ ok: false, error: "smoke failed" }, "smoke failed"],
      [{ ok: false }, "Активированный чекпойнт не прошёл проверку инференса."],
      [undefined, "Воркер инференса остался на старой ревизии чекпойнта — активация отменена."],
    ] as const) {
      reply = { outcomes: { xy: "loaded" }, info: { xy: { ...xy }, import: null }, smoke: smoke && { xy: smoke } };
      await assert.rejects(activate(), { status: 422, message });
      assert.equal((await worker.info()).xy?.activated_at, initial.activated_at);
      assert.equal(Deno.readTextFileSync(trained), "candidate");
    }
    reply = { outcomes: { xy: "loaded" }, info: { xy: null, import: null } };
    await assert.rejects(activate(), { status: 422, message: "После активации чекпойнт не загрузился в воркер инференса." });
    assert.equal(Deno.readTextFileSync(trained), "candidate");
    reply = { outcomes: { xy: "loaded" }, info: { xy: { ...xy, revision: "new" }, import: null }, smoke: { xy: { ok: true } } };
    const result = await (await activate()).json();
    assert.equal(result.model_revision, "new");
    assert.equal(result.trained_at, trainedAt);
    assert(Number.isFinite(Date.parse(result.activated_at)));
    assert.equal((await worker.info()).xy?.activated_at, result.activated_at);
    assert.equal((await worker.info()).xy?.smoke_ok, true);
    assert.throws(() => Deno.statSync(trained), Deno.errors.NotFound);
    Deno.writeTextFileSync(trained, "candidate");
    reply = { outcomes: { xy: "current" }, info: { xy: { ...xy, revision: "new" }, import: null } };
    const current = await (await activate()).json();
    assert.equal(current.ok, true);
    assert.equal(current.model_revision, "new");
    assert.equal(current.trained_at, trainedAt);
    assert.equal(current.activated_at, result.activated_at);
    assert.throws(() => Deno.statSync(trained), Deno.errors.NotFound);
    assert.deepEqual(Array.from(Deno.readDirSync(dir)).filter(file => file.name.startsWith(".xy-candidate-")), []);
    await stop();
  } finally { Deno.removeSync(dir, { recursive: true }); }
});

Deno.test("loaded revisions require a positive smoke result when provided and current rejects explicit failure", async () => {
  const worker = new Inference(".", []);
  const initial = { ...xy, activated_at: "2026-01-01T00:00:00Z" };
  let reply: object;
  Object.assign(worker, { call: () => Promise.resolve(reply) });
  reply = { xy: initial, import: null };
  await worker.info();
  reply = { outcomes: { xy: "current" }, info: { xy: { ...xy }, import: null },
    smoke: { xy: { ok: false, error: "current failed" } } };
  await assert.rejects(worker.reload(["xy"]), { status: 422, message: "current failed" });
  assert.equal((await worker.info()).xy?.activated_at, initial.activated_at);
  const info = () => ({ xy: { ...xy, revision: "new" }, import: null });
  for (const smoke of [{}, { xy: {} }, { xy: { ok: 1 } }, { import: { ok: true } }]) {
    reply = { outcomes: { xy: "loaded" }, info: info(), smoke };
    await assert.rejects(worker.reload(["xy"]), { status: 422, message: "Активированный чекпойнт не прошёл проверку инференса." });
    assert.equal((await worker.info()).xy, null);
  }
  reply = { outcomes: { xy: "loaded" }, info: info() };
  await worker.reload(["xy"]);
  assert.equal((await worker.info()).xy?.revision, "new");
});

Deno.test("config and predictions keep the activation time across a current reload without smoke data", async () => {
  const worker = new Inference(".", []);
  const source = () => new Monbooru(DEFAULT_SOURCE, []);
  const router = new Router();
  registerModels(router, worker, source, source);
  const recommender = {
    ...xy, revision: "import", trained_at: "2026-12-25T12:00:00Z", activated_at: "2026-12-25T13:00:00Z",
    import_architecture: "test-architecture",
  };
  Object.assign(worker, { call: ({ op, rows, kind }: { op: string; rows: { md5: string }[]; kind: string }) => {
    if (op === "info") return Promise.resolve({ xy: { ...xy }, import: { ...recommender } });
    if (op === "reload") return Promise.resolve({
      outcomes: { import: "current" }, info: { xy: { ...xy }, import: { ...recommender } },
    });
    if (op === "preview") return Promise.resolve("preview");
    return Promise.resolve({ values: { [rows[0].md5]: kind === "xy" ? { x: 1, y: 2 } : 0.8 }, activations: {} });
  } });
  const config = async () => (await router.respond(new Request("http://localhost/api/config"))).json();
  const before = await config();
  assert.equal(before.active_import.mode, "classification");
  assert.equal(before.active_import.activated_at, recommender.activated_at);
  assert(Number.isFinite(Date.parse(before.active_xy.activated_at)));
  await worker.reload(["import"]);
  const after = await config();
  assert.deepEqual(after.active_xy, before.active_xy);
  assert.equal(after.active_import.activated_at, before.active_import.activated_at);
  const { recommendation } = await (await router.respond(new Request("http://localhost/api/inference/file", {
    method: "POST", headers: { "Content-Type": "application/octet-stream" }, body: new Uint8Array([1]),
  }))).json();
  assert.equal(recommendation.revision, recommender.revision);
  assert.equal(recommendation.import_architecture, recommender.import_architecture);
  assert.equal(recommendation.import_trained_at, recommender.trained_at);
  assert.equal(recommendation.import_activated_at, after.active_import.activated_at);
});

Deno.test("rejects invalid values and epochs for the wrong model", () => {
  const invalid = [
    { learning_rate: 0 },
    { learning_rate: Infinity },
    { learning_rate: "0.001" },
    { epochs_x: -1 },
    { epochs_y: 1.5 },
    { epochs: 1 },
    { pairwise_weight: 0 },
  ];
  for (const body of invalid) {
    try {
      trainingHyperparameters(body, "xy");
    } catch (error) {
      if (error instanceof HttpError && error.status === 400) continue;
      throw error;
    }
    throw new Error(`accepted ${JSON.stringify(body)}`);
  }
});

Deno.test("MonEmbedDB resolution honors explicit flags, env and runtime host defaults", () => {
  assert.deepEqual(
    resolveMonEmbedDB({ monembeddbUrl: "http://127.0.0.1:19999", monembeddbSsh: undefined, noMonembeddb: false }, "http://effundam-x.local:8455"),
    { url: "http://127.0.0.1:19999" },
  );
  assert.deepEqual(
    resolveMonEmbedDB({ monembeddbUrl: undefined, monembeddbSsh: "box.local", noMonembeddb: false }, "http://127.0.0.1:8455"),
    { ssh: "box.local" },
  );
  assert.deepEqual(
    resolveMonEmbedDB({ monembeddbUrl: undefined, monembeddbSsh: undefined, noMonembeddb: true }, "http://effundam-x.local:8455", "http://127.0.0.1:18458"),
    {},
  );
  assert.deepEqual(
    resolveMonEmbedDB({ monembeddbUrl: undefined, monembeddbSsh: undefined, noMonembeddb: false }, "http://effundam-x.local:8455"),
    { ssh: "effundam-x.local" },
  );
  assert.deepEqual(
    resolveMonEmbedDB({ monembeddbUrl: undefined, monembeddbSsh: undefined, noMonembeddb: false }, "http://127.0.0.1:8455"),
    { url: "http://127.0.0.1:18458" },
  );
  assert.deepEqual(
    resolveMonEmbedDB({ monembeddbUrl: undefined, monembeddbSsh: undefined, noMonembeddb: false }, "http://127.0.0.1:54321"),
    {},
  );
  assert.deepEqual(
    resolveMonEmbedDB({ monembeddbUrl: undefined, monembeddbSsh: undefined, noMonembeddb: false }, "http://127.0.0.1:54321", "http://127.0.0.1:18458"),
    { url: "http://127.0.0.1:18458" },
  );
  assert.equal(options(["--no-monembeddb"]).noMonembeddb, true);
  assert.equal(options(["--monembeddb-ssh", "box.local"]).monembeddbSsh, "box.local");
  assert.throws(() => options(["--monembeddb-url", "http://127.0.0.1:18458", "--no-monembeddb"]));
  assert.throws(() => options(["--monembeddb-url", "http://127.0.0.1:18458", "--monembeddb-ssh", "box.local"]));
});
