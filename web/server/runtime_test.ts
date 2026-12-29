import assert from "node:assert/strict";
import { statSync } from "node:fs";
import { join } from "node:path";
import { digest, HttpError, readJson, Router } from "./http.ts";
import { Inference, type ModelInfo } from "./inference.ts";
import { createApp, isAllowedHost, resolveMonEmbedDB } from "./main.ts";
import { registerModels } from "./model-routes.ts";
import { Monbooru } from "./monbooru.ts";
import { options, ROOT } from "./options.ts";
import {
  importTrainingArgs, registerRuntime, scorerBinary, stageImportCandidate, trainingHyperparameters, TrainingJob, trainingOutput,
} from "./runtime.ts";
import { SfwState } from "./sfw.ts";
import { DEFAULT_SOURCE, Ratings } from "./storage.ts";

const xy: ModelInfo = {
  revision: "xy", encoder_name: "test", image_size: 384, fusion: true, backbone: "fusion-v03",
  axes: { x: "X", y: "Y" }, oof_available: false, threshold: null, uncertainty: null,
};

function postJson(path: string, body: unknown) {
  return new Request("http://localhost/api/" + path, {
    method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body),
  });
}

function stubCheckpointCommands() {
  const Command = Deno.Command;
  Deno.Command = class extends Command {
    constructor(command: string | URL, options?: Deno.CommandOptions) {
      super(command, options);
      const commandArgs = options?.args ?? [];
      const script = commandArgs.indexOf("-c");
      if (script < 0 || !commandArgs[script + 1]?.includes("def revision(s):")) return;
      const [path, operation, ...args] = commandArgs.slice(script + 2);
      Object.defineProperty(this, "output", { value: async (): Promise<Deno.CommandOutput> => {
        const info = statSync(path, { bigint: true, throwIfNoEntry: false });
        const revision = info && digest(`${info.dev}:${info.ino}:${info.mtimeNs}:${info.size}`, "sha256").slice(0, 24);
        let response = revision ?? "";
        if (operation === "copy") {
          const [target, expected] = args;
          if (info && revision && (!expected || revision === expected)) {
            await Deno.copyFile(path, target);
            await Deno.utime(target, info.atime, info.mtime);
          } else response = "";
        } else if (operation === "remove") {
          if (revision === args[0]) {
            for (const artifact of [path, ...args.slice(1)]) {
              await Deno.remove(artifact).catch(error => {
                if (!(error instanceof Deno.errors.NotFound)) throw error;
              });
            }
          }
          response = "";
        }
        return { success: true, code: 0, signal: null, stdout: new TextEncoder().encode(response), stderr: new Uint8Array() };
      } });
    }
  };
  return () => { Deno.Command = Command; };
}

Deno.test("server defaults to loopback and accepts explicit LAN options without env access", {
  permissions: { env: false },
}, () => {
  const local = options([]);
  assert.equal(local.lan, false);
  assert.equal(local.host, "127.0.0.1");
  assert.equal(local.apiToken, undefined);
  assert.equal(options(["--lan"]).host, "0.0.0.0");
  const remote = options(["--host", "100.64.1.2", "--lan", "--api-token", "secret"]);
  assert.equal(remote.lan, true);
  assert.equal(remote.host, "100.64.1.2");
  assert.equal(remote.apiToken, "secret");
  assert.throws(() => options(["--lan", "--lan"]));
  assert.throws(() => options(["--host", "--lan"]));
  assert.throws(() => options(["--api-token"]));
  assert.throws(() => options(["--api-token", "one", "--api-token", "two"]));
});

Deno.test("server reads LAN and token from the environment, with CLI overrides", {
  ignore: Deno.permissions.querySync({ name: "env" }).state !== "granted",
}, () => {
  const keys = ["MONLEARNER_LAN", "MONLEARNER_API_TOKEN"];
  const saved = keys.map((key) => Deno.env.get(key));
  try {
    Deno.env.set("MONLEARNER_API_TOKEN", "from-env");
    for (const value of ["true", "1"]) {
      Deno.env.set("MONLEARNER_LAN", value);
      const settings = options([]);
      assert.equal(settings.lan, true);
      assert.equal(settings.host, "0.0.0.0");
      assert.equal(settings.apiToken, "from-env");
    }
    Deno.env.set("MONLEARNER_LAN", "false");
    assert.equal(options([]).lan, false);
    const settings = options(["--lan", "--api-token", "from-cli"]);
    assert.equal(settings.lan, true);
    assert.equal(settings.apiToken, "from-cli");
  } finally {
    keys.forEach((key, index) => {
      const value = saved[index];
      if (value === undefined) Deno.env.delete(key);
      else Deno.env.set(key, value);
    });
  }
});

Deno.test("Host allows only loopback by default and private addresses or single-label mDNS on LAN", () => {
  for (const host of ["127.0.0.1", "localhost", "LOCALHOST", "[::1]"]) {
    for (const lan of [false, true]) {
      assert(isAllowedHost(host, lan), host);
      assert(isAllowedHost(host + ":8766", lan), host);
    }
  }
  for (const host of [
    "10.0.0.0", "10.255.255.255", "172.16.0.0", "172.31.255.255", "192.168.0.1", "192.168.255.255",
    "100.64.0.0", "100.100.10.11", "100.127.255.255", "a.local", "My-Mac.LOCAL", "x".repeat(63) + ".local",
  ]) {
    for (const value of [host, host + ":8766"]) {
      assert.equal(isAllowedHost(value, false), false, value);
      assert.equal(isAllowedHost(value, true), true, value);
    }
  }
  for (const host of [
    "", "0.0.0.0", "127.0.0.2", "8.8.8.8", "169.254.1.2", "172.15.255.255", "172.32.0.0",
    "192.169.0.1", "100.63.255.255", "100.128.0.0", "10.0.0.256", "192.168.01.1", "10.1", "10.0.0.-1",
    "::1", "[::]", "[::ffff:127.0.0.1]", "[::1]:bad", "localhost:", "localhost:80:90", "localhost.evil.org",
    "127.0.0.1@evil.org", "10.0.0.1.evil.org:8766", "evil.org", "https://mac.local", "mac.local.evil.org",
    "a.b.local", "mac.local.", "-mac.local", "mac-.local", "my_mac.local", "x".repeat(64) + ".local",
    "mac.local:foo", "mac.local/path", "mac.local,localhost", " localhost",
  ]) {
    for (const lan of [false, true]) assert.equal(isAllowedHost(host, lan), false, host);
  }
  assert.equal(isAllowedHost("monlearner.ivabus.dev", false, ["monlearner.ivabus.dev"]), true);
  assert.equal(isAllowedHost("MONLEARNER.IVABUS.DEV:443", false, ["monlearner.ivabus.dev"]), true);
  assert.equal(isAllowedHost("evil.ivabus.dev", false, ["monlearner.ivabus.dev"]), false);
});

Deno.test("Public host requires API token, supports --api-token-file, HTTPS Origin, and browser cookie auth", {
  permissions: { env: false, read: "inherit", write: "inherit" },
}, async () => {
  const dir = await Deno.makeTempDir();
  try {
    const tokenFile = join(dir, "api.token");
    await Deno.writeTextFile(tokenFile, "super-secret-token\n");
    const base = [
      "--ratings-dir", dir, "--arena-dir", dir, "--reviews-db", join(dir, "reviews.sqlite"),
      "--checkpoint", join(dir, "head.pt"), "--import-checkpoint", join(dir, "import.pt"), "--no-monembeddb",
    ];
    assert.throws(() => options([...base, "--public-host", "monlearner.ivabus.dev"]), /api-token/);
    const app = createApp(options([
      ...base, "--public-host", "monlearner.ivabus.dev", "--api-token-file", tokenFile,
    ]));
    try {
      assert.equal((await app.fetch(new Request("http://monlearner.ivabus.dev/api/sfw"))).status, 401);
      assert.equal((await app.fetch(new Request("http://monlearner.ivabus.dev/dashboard"))).status, 401);
      // Login via form -> sets HttpOnly cookie and unlocks both HTML and API
      const loginRes = await app.fetch(new Request("http://monlearner.ivabus.dev/auth/login", {
        method: "POST",
        headers: {
          "Content-Type": "application/x-www-form-urlencoded",
          "Origin": "https://monlearner.ivabus.dev",
          "X-Forwarded-Proto": "https",
        },
        body: "token=super-secret-token&next=/dashboard",
      }));
      assert.equal(loginRes.status, 303);
      assert.equal(loginRes.headers.get("location"), "/dashboard");
      const setCookie = loginRes.headers.get("set-cookie") ?? "";
      assert(setCookie.includes("monlearner_token=super-secret-token"));
      assert(setCookie.includes("HttpOnly"));
      assert(setCookie.includes("Secure"));
      const cookiePair = setCookie.split(";")[0];
      const apiWithCookie = await app.fetch(new Request("http://monlearner.ivabus.dev/api/sfw", {
        headers: { Cookie: cookiePair },
      }));
      assert.equal(apiWithCookie.status, 200);
      const postHttps = await app.fetch(new Request("http://monlearner.ivabus.dev/api/sfw", {
        method: "POST",
        headers: {
          "Authorization": "Bearer super-secret-token",
          "Content-Type": "application/json",
          "Origin": "https://monlearner.ivabus.dev",
        },
        body: JSON.stringify({ sfw: false }),
      }));
      assert.equal(postHttps.status, 200);
    } finally { await app.close(); }
  } finally {
    await Deno.remove(dir, { recursive: true });
  }
});

Deno.test("API Bearer authentication covers local and LAN requests and preserves origin checks", {
  permissions: { env: false, read: "inherit", write: "inherit" },
}, async () => {
  const dir = await Deno.makeTempDir();
  try {
    const args = [
      "--ratings-dir", dir, "--arena-dir", dir, "--reviews-db", join(dir, "reviews.sqlite"),
      "--checkpoint", join(dir, "head.pt"), "--import-checkpoint", join(dir, "import.pt"), "--no-monembeddb",
    ];
    const local = createApp(options(args));
    try {
      assert.equal((await local.fetch(new Request("http://localhost/api/sfw"))).status, 200);
      assert.equal((await local.fetch(new Request("http://mac.local/api/sfw"))).status, 400);
    } finally { await local.close(); }

    const app = createApp(options([...args, "--lan", "--api-token", "test-token"]));
    try {
      const url = "http://mac.local:8766/api/sfw";
      const authorization = "Bearer test-token";
      for (const value of ["", "Basic test-token", "bearer test-token", "Bearer test-tokeN", "Bearer test-token2"]) {
        const headers = new Headers();
        if (value) headers.set("Authorization", value);
        const response = await app.fetch(new Request(url, { headers }));
        assert.equal(response.status, 401);
        assert.equal(response.headers.get("cache-control"), "no-store");
        assert.equal(typeof (await response.json()).error, "string");
      }
      assert.equal((await app.fetch(postJson("sfw", { sfw: true }))).status, 401);
      assert.equal((await app.fetch(new Request(url, { method: "HEAD" }))).status, 401);
      assert.equal((await app.fetch(new Request("http://localhost/api/unknown"))).status, 401);
      assert.equal((await app.fetch(new Request("http://localhost/unknown"))).status, 404);
      const csv = new URL("/ratings.csv", url);
      for (const method of ["GET", "HEAD"]) {
        const denied = await app.fetch(new Request(csv, { method }));
        assert.equal(denied.status, 401);
        await denied.body?.cancel();
        const credentials: HeadersInit[] = [{ authorization }, { cookie: "monlearner_token=test-token" }];
        for (const headers of credentials) {
          const allowed = await app.fetch(new Request(csv, { method, headers }));
          assert.equal(allowed.status, 200);
          assert.equal(allowed.headers.get("content-type"), "text/csv");
          if (method === "HEAD") assert.equal(await allowed.text(), "");
          else assert.match(await allowed.text(), /image_id,md5/);
        }
      }
      const ok = await app.fetch(new Request(url, { headers: { authorization } }));
      assert.equal(ok.status, 200);
      assert.equal((await ok.json()).sfw, false);
      const badHost = new Request(url, { headers: { host: "evil.org", authorization } });
      assert.equal((await app.fetch(badHost)).status, 400);
      const crossSite = new Request(url, { headers: { "sec-fetch-site": "cross-site", authorization } });
      assert.equal((await app.fetch(crossSite)).status, 403);
      const crossOrigin = new Request(url, { method: "POST", headers: { origin: "http://evil.org", authorization } });
      assert.equal((await app.fetch(crossOrigin)).status, 403);
    } finally { await app.close(); }
  } finally { await Deno.remove(dir, { recursive: true }); }
});

Deno.test("JSON ingress rejects unpaired surrogates in nested keys and values, including heatmaps", async () => {
  const router = new Router();
  const source = () => new Monbooru(DEFAULT_SOURCE, []);
  registerModels(router, new Inference(".", []), source, source);
  for (const bad of ["\ud800", "a\udfff", "\ud800\ud800\udc00", "\ud800\udc00\udfff"]) {
    await assert.rejects(readJson(postJson("test", { rows: [{ value: bad }] })), { status: 400 });
    await assert.rejects(readJson(postJson("test", { rows: [{ [bad]: 1 }] })), { status: 400 });
    await assert.rejects(router.respond(postJson("inference/heatmap", {
      expected_revision: bad, data: "YWJj",
    })), { status: 400 });
  }
  const valid = { "🎨": ["😀", "\\ud800"] };
  assert.deepEqual(await readJson(postJson("test", valid)), valid);
});

async function expectTrainingError(label: string, run: () => void | Promise<void>) {
  const log = console.error, errors: unknown[][] = [];
  try {
    console.error = (...args) => errors.push(args);
    await run();
  } finally {
    console.error = log;
  }
  assert.equal(errors.length, 1);
  assert.equal(errors[0][0], label);
  assert(errors[0][1] instanceof Error);
}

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
    await expectTrainingError("Обучение", async () => {
      restarted.status(true);
      await restarted.finished;
    });
    const second = restarted.status(false);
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
    await expectTrainingError("Начало журнала обучения", () => {
      assert.throws(() => job.status(true), { status: 503 });
    });
    assert.equal(job.status(false).status, "failed");
    assert.equal(called, false);
  } finally { await Deno.remove(dir, { recursive: true }); }
});

Deno.test("model deployment selects the Metal scorer for the resolved architecture", () => {
  for (const version of ["0.3", "0.5", "0.6", "0.7"]) {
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

Deno.test("failed CSV publication restores the previous import pair and leaves no first-time checkpoint", () => {
  const dir = Deno.makeTempDirSync();
  try {
    const target = join(dir, "import.pt"), report = join(dir, "import-validation.csv");
    const candidate = join(dir, ".candidate");
    const missingCsv = () => {
      Deno.writeTextFileSync(candidate, "new");
      assert.throws(() => stageImportCandidate(candidate, target), Deno.errors.NotFound);
    };
    missingCsv();
    assert.throws(() => Deno.statSync(target), Deno.errors.NotFound);
    Deno.writeTextFileSync(target, "old");
    Deno.writeTextFileSync(report, "old CSV");
    const inode = Deno.statSync(target).ino;
    missingCsv();
    assert.equal(Deno.statSync(target).ino, inode);
    assert.equal(Deno.readTextFileSync(target), "old");
    assert.equal(Deno.readTextFileSync(report), "old CSV");
    Deno.writeTextFileSync(candidate, "new");
    Deno.writeTextFileSync(candidate + ".csv", "new CSV");
    stageImportCandidate(candidate, target);
    assert.equal(Deno.readTextFileSync(target), "new");
    assert.equal(Deno.readTextFileSync(report), "new CSV");
    assert.equal(Array.from(Deno.readDirSync(dir)).length, 2);
  } finally { Deno.removeSync(dir, { recursive: true }); }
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
    "--ensemble-size", "5", "--tune-threshold",
  ]);
  const minimum = trainingHyperparameters({
    dropout: 0, played_weight: 0, unplayed_weight: 0.01, batch_size: 1,
  }, "import");
  assert.deepEqual(importTrainingArgs("arena", minimum).slice(4), [
    "--dropout", "0", "--played-weight", "0", "--unplayed-weight", "0.01", "--batch-size", "1",
    "--ensemble-size", "5", "--tune-threshold",
  ]);
  assert.equal(trainingHyperparameters({ dropout: 0.99999 }, "import").dropout, 0.99999);
  for (const key of ["dropout", "played_weight", "unplayed_weight", "batch_size"]) {
    assert.throws(() => trainingHyperparameters({ [key]: key === "batch_size" ? 1 : 0.5 }, "xy"), { status: 400 });
    for (const value of [-1, NaN, Infinity, "1", null, false]) {
      assert.throws(() => trainingHyperparameters({ [key]: value }, "import"), { status: 400 });
    }
  }
  for (const body of [{ unplayed_weight: 0 }, { dropout: 1 }, { dropout: 2 }, { batch_size: 0 }, { batch_size: 1.5 }, { batch_size: 2 ** 53 }]) {
    assert.throws(() => trainingHyperparameters(body, "import"), { status: 400 });
  }
});

Deno.test("only explicit no_oof on import training skips OOF in train-import", () => {
  for (const no_oof of [undefined, false, true]) {
    const tuning = trainingHyperparameters({ no_oof, epochs: 3 }, "import");
    assert.deepEqual(importTrainingArgs("arena", tuning), [
      "--architecture", "regressor", "--arena-dir", "arena", "--epochs", "3",
      "--batch-size", "256", "--ensemble-size", "5", no_oof ? "--no-oof" : "--tune-threshold",
    ]);
  }
  for (const no_oof of ["true", 1, null, []]) {
    assert.throws(() => trainingHyperparameters({ no_oof }, "import"), { status: 400 });
  }
  assert.throws(() => trainingHyperparameters({ no_oof: true }, "xy"), { status: 400 });
});

Deno.test("import ensemble and hidden widths respect inclusive limits and can disable tuning with OOF", () => {
  for (const ensemble_size of [1, 16]) {
    const tuning = trainingHyperparameters({
      ensemble_size, hidden_widths: [16, 512, 256, 2048], tune_threshold: false,
    }, "import");
    assert.deepEqual(importTrainingArgs("arena", tuning).slice(4), [
      "--batch-size", "256", "--ensemble-size", String(ensemble_size), "--hidden-widths", "16", "512", "256", "2048",
    ]);
  }
  for (const body of [{ ensemble_size: 5 }, { hidden_widths: [256] }, { tune_threshold: false }]) {
    assert.throws(() => trainingHyperparameters(body, "xy"), { status: 400 });
  }
});

Deno.test("import training reports Arena settings for Smooth L1, BCE + BT and BCE regressors", async () => {
  const dir = Deno.makeTempDirSync();
  try {
    const settings = options([
      "--arena-dir", dir, "--reviews-db", join(dir, "state.sqlite"),
      "--checkpoint", join(dir, "head.pt"), "--import-checkpoint", join(dir, "import.pt"),
    ]);
    const worker = new Inference(dir, []);
    const metrics = {
      train: { images: 250, mae: 0.8, precision_at_k: { "20": 0.95 } }, oof: null,
      validation: { images: 12, by_rating: { general: { images: 9, roc_auc: 0.75 } } },
    };
    const regressor = { members: 3, hidden_widths: [128, 64], pairwise_weight: 0.25 };
    const model: ModelInfo = {
      ...xy, revision: "import", import_mode: "regression", import_architecture: "xy-style-import-regressor-v1",
      metrics,
      trained_at: "2026-12-25T12:00:00Z", activated_at: "2026-12-25T13:00:00Z",
      import_regressor: regressor,
    };
    worker.info = () => Promise.resolve({ xy, import: model });
    const router = new Router();
    const stop = registerRuntime(router, settings, new Ratings(dir), worker, () => DEFAULT_SOURCE);
    const { info } = await (await router.respond(new Request("http://localhost/api/map/import/training"))).json();
    const url = "http://localhost/api/training/import";
    assert.deepEqual((await (await router.respond(new Request(url))).json()).info, info);
    assert.equal(info.supports_no_oof, true);
    assert.equal(info.supports_ensemble_size, true);
    assert.equal(info.default_ensemble_size, 5);
    assert.equal(info.supports_tune_threshold, true);
    assert.equal(info.default_tune_threshold, true);
    assert.equal(info.default_batch_size, 256);
    assert.deepEqual(info.metrics, metrics);
    const xyInfo = (await (await router.respond(new Request("http://localhost/api/training"))).json()).info;
    assert.equal(xyInfo.supports_no_oof, false);
    assert.equal(xyInfo.supports_ensemble_size, false);
    assert.equal(xyInfo.default_ensemble_size, null);
    assert.equal(xyInfo.supports_tune_threshold, false);
    assert.equal(xyInfo.default_tune_threshold, null);
    assert.equal(xyInfo.default_batch_size, null);
    assert.equal(xyInfo.metrics, null);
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
    for (const [objective, label] of [["direct_bce_bt", "BCE + BT"], ["direct_bce", "BCE"]]) {
      model.import_regressor = { ...regressor, objective };
      const { info: direct } = await (await router.respond(new Request(url))).json();
      assert.equal(direct.architecture, `Регрессор импорта (−10…+10) · ансамбль 3 × MLP 128 → 64 · ${label}`);
      assert.deepEqual(direct.data, [
        join(dir, "arena-items.csv"),
        ...(objective === "direct_bce_bt" ? [join(dir, "arena-matches.csv")] : []),
        "Галереи default и streaming",
      ]);
      assert.equal(direct.supports_played_weight, false);
      assert.equal(direct.supports_unplayed_weight, false);
      assert.equal(direct.supports_pairwise_weight, true);
      assert.deepEqual(direct.metrics, metrics);
    }
    for (const body of [
      { played_weight: -1 }, { unplayed_weight: 0 }, { pairwise_weight: -1 }, { dropout: 1 },
      { no_oof: "false" }, { tune_threshold: "true" }, { tune_threshold: null }, { use_xy: "true" },
      { ensemble_size: 0 }, { ensemble_size: 17 }, { ensemble_size: 1.5 }, { ensemble_size: "5" },
      { hidden_widths: 256 }, { hidden_widths: [] }, { hidden_widths: [16, 32, 64, 128, 256] },
      { hidden_widths: [15] }, { hidden_widths: [2049] }, { hidden_widths: [256, 16.5] }, { hidden_widths: ["256"] },
    ]) {
      await assert.rejects(router.respond(postJson("training/import", body)), { status: 400 });
    }
    await assert.rejects(router.respond(postJson("training/import", { no_oof: true, tune_threshold: true })), {
      status: 400, message: "Подбор порога по OOF несовместим с режимом без OOF.",
    });
    await stop();
  } finally { Deno.removeSync(dir, { recursive: true }); }
});

Deno.test("import POST passes v0.7 defaults, OOF overrides, rating and opt-in X/Y checkpoints to train-import", async () => {
  const dir = await Deno.makeTempDir();
  const Command = Deno.Command;
  const settings = options([
    "--checkpoint", join(dir, "head.pt"), "--import-checkpoint", join(dir, "import.pt"),
    "--reviews-db", join(dir, "state.sqlite"), "--no-monembeddb", "--arena-dir", dir, "--device", "cpu",
  ]);
  try {
    let started: PromiseWithResolvers<string[]>;
    Deno.Command = class extends Command {
      constructor(command: string | URL, options?: Deno.CommandOptions) {
        super(command, options);
        const args = options?.args ?? [];
        if (!args.includes("train-import")) return;
        Object.defineProperty(this, "spawn", { value: () => {
          const empty = () => new ReadableStream({ start(controller) { controller.close(); } });
          Deno.writeTextFileSync(args[args.indexOf("--report") + 1], "report");
          started.resolve(args);
          const status = Promise.resolve({ success: true, code: 0, signal: null });
          return { status, stdout: empty(), stderr: empty(), kill() {} };
        } });
      }
    };
    const train = async (body: Record<string, unknown>) => {
      const router = new Router(), worker = new Inference(dir, []);
      worker.info = () => Promise.resolve({ xy: null, import: null });
      const stop = registerRuntime(router, settings, new Ratings(dir), worker, () => DEFAULT_SOURCE);
      started = Promise.withResolvers<string[]>();
      try {
        const response = await router.respond(postJson("training/import", body));
        assert.equal(response.status, 202);
        return await started.promise;
      } finally {
        await stop();
        await Deno.remove(trainingOutput(settings.importCheckpoint));
      }
    };
    const rating = join(dir, "rating-model.pt");
    await Deno.writeTextFile(rating, "rating");
    const defaults = await train({});
    assert.equal(defaults[defaults.indexOf("--device") + 1], "cpu");
    assert.deepEqual(defaults.slice(defaults.indexOf("--architecture")), [
      "--architecture", "regressor", "--arena-dir", dir, "--batch-size", "256", "--ensemble-size", "5",
      "--tune-threshold", "--rating-checkpoint", rating,
    ]);
    await Deno.remove(rating);
    settings.device = "mps";
    const custom = await train({ ensemble_size: 3, no_oof: true, batch_size: 128, hidden_widths: [512, 256] });
    assert.equal(custom[custom.indexOf("--device") + 1], "mps");
    assert.deepEqual(custom.slice(custom.indexOf("--architecture")), [
      "--architecture", "regressor", "--arena-dir", dir, "--batch-size", "128", "--ensemble-size", "3",
      "--hidden-widths", "512", "256", "--no-oof",
    ]);
    for (const [checkpoint, useXY, expected] of [
      ["missing", undefined, false], ["missing", true, false], ["directory", true, false],
      ["file", undefined, false], ["file", false, false], ["file", true, true],
    ] as const) {
      if (checkpoint === "directory") await Deno.mkdir(settings.checkpoint);
      if (checkpoint === "file") await Deno.writeTextFile(settings.checkpoint, "X/Y");
      const args = await train({ use_xy: useXY });
      const flag = args.indexOf("--checkpoint");
      assert.equal(flag < 0 ? undefined : args[flag + 1], expected ? settings.checkpoint : undefined);
      if (checkpoint !== "missing") await Deno.remove(settings.checkpoint);
    }
  } finally {
    Deno.Command = Command;
    await Deno.remove(dir, { recursive: true });
  }
});

Deno.test("import activation stages the versioned report before reload and keeps both sources until verified", async () => {
  const dir = await Deno.makeTempDir();
  const output = Deno.Command.prototype.output, fetch = globalThis.fetch;
  const restore = stubCheckpointCommands();
  try {
    const token = join(dir, "scorer.token");
    const scorerUrl = "http://127.0.0.1:18457";
    await Deno.writeTextFile(token, "test token\n");
    const settings = options([
      "--checkpoint", join(dir, "head.pt"), "--import-checkpoint", join(dir, "import.pt"),
      "--reviews-db", join(dir, "state.sqlite"), "--scorer-url", scorerUrl, "--scorer-token-file", token,
    ]);
    const trained = trainingOutput(settings.importCheckpoint);
    const validation = join(dir, ".trained", "import-validation.csv");
    const report = "gallery,image_id,md5,label,import_score\n";
    const sha256 = digest(report, "sha256");
    const source = join(dir, ".trained", ".import-reports", `${sha256}.csv`);
    const target = join(dir, ".import-reports", `${sha256}.csv`);
    await Deno.mkdir(join(dir, ".trained", ".import-reports"), { recursive: true });
    await Deno.writeTextFile(trained, "candidate");
    await Deno.writeTextFile(settings.report, "old report");
    // Only the checkpoint metadata lookup needs an external command.
    Deno.Command.prototype.output = () => Promise.resolve({
      success: true, code: 0, signal: null,
      stdout: new TextEncoder().encode(JSON.stringify({ sha256 })), stderr: new Uint8Array(),
    });
    const Command = Deno.Command;
    const revision = "a".repeat(24);
    const exportedHead = join(dir, ".scorer", `import.pt-${revision}.safetensors`);
    const headContents = "exported Rank/Import head";
    const events: string[] = [];
    Deno.Command = class extends Command {
      constructor(command: string | URL, options?: Deno.CommandOptions) {
        super(command, options);
        const args = options?.args ?? [];
        const script = args.indexOf("rust-infer/export_head.py");
        if (script < 0) return;
        Object.defineProperty(this, "output", { value: async (): Promise<Deno.CommandOutput> => {
          events.push("export");
          assert.deepEqual(args.slice(script + 1), [
            "--architecture", "0.7", "--import-checkpoint", settings.importCheckpoint, "--output", exportedHead,
          ]);
          assert.equal(await Deno.readTextFile(settings.importCheckpoint), "candidate");
          await Deno.mkdir(join(dir, ".scorer"));
          await Deno.writeTextFile(exportedHead, headContents);
          return { success: true, code: 0, signal: null, stdout: new Uint8Array(), stderr: new Uint8Array() };
        } });
      }
    };
    globalThis.fetch = (input, init) => {
      events.push("reload");
      assert.equal(input, scorerUrl + "/admin/reload-head");
      assert.equal(init?.method, "POST");
      assert.equal(new Headers(init?.headers).get("Authorization"), "Bearer test token");
      assert.deepEqual(JSON.parse(String(init?.body)), { head: exportedHead });
      return Promise.resolve(Response.json({ ok: true, revision: digest(headContents, "sha256") }));
    };
    const worker = new Inference(dir, []);
    let model = { ...xy, revision: "old", has_xy: false, has_rank: true };
    worker.info = () => Promise.resolve({ xy: null, import: model });
    let attempts = 0;
    worker.reload = (kinds, candidate) => {
      attempts++;
      assert.deepEqual(kinds, ["import"]);
      assert.equal(Deno.readTextFileSync(join(dir, candidate!)), "candidate");
      assert.equal(Deno.readTextFileSync(target), report);
      assert.equal(Deno.readTextFileSync(source), report);
      assert.equal(Deno.readTextFileSync(trained), "candidate");
      assert.equal(Deno.readTextFileSync(settings.report), "old report");
      if (attempts === 1) return Promise.reject(new HttpError(422, "smoke failed"));
      if (attempts >= 3) {
        Deno.renameSync(join(dir, candidate!), settings.importCheckpoint);
        model = { ...xy, revision, has_xy: false, has_rank: true, validation_report_sha256: sha256 };
      }
      return Promise.resolve({ xy: "missing", import: "loaded" });
    };
    const router = new Router();
    const stop = registerRuntime(router, settings, new Ratings(dir), worker, () => DEFAULT_SOURCE);
    const activate = () => router.respond(new Request("http://localhost/api/models/activate", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ kind: "import" }),
    }));
    await assert.rejects(activate(), { status: 422 });
    assert.equal(attempts, 0);
    await Deno.writeTextFile(source, "bad artifact");
    await assert.rejects(activate(), { status: 422 });
    await Deno.writeTextFile(source, report);
    await Deno.writeTextFile(validation, "stale report");
    await assert.rejects(activate(), { status: 422 });
    assert.equal(attempts, 0);
    assert.equal(await Deno.readTextFile(settings.report), "old report");
    await Deno.writeTextFile(validation, report);
    await assert.rejects(activate(), { status: 422, message: "smoke failed" });
    await assert.rejects(activate(), { status: 422, message: /старой ревизии/ });
    // Make the checkpoint rename fail after the versioned report was staged.
    await Deno.mkdir(settings.importCheckpoint);
    await assert.rejects(activate(), Deno.errors.IsADirectory);
    assert.equal(await Deno.readTextFile(settings.report), "old report");
    assert.equal(await Deno.readTextFile(validation), report);
    assert.deepEqual(events, []);
    await Deno.remove(settings.importCheckpoint);
    const activated = await (await activate()).json();
    assert.equal(activated.import_revision, revision);
    assert.equal(activated.has_xy, false);
    assert.equal(activated.has_rank, true);
    assert.equal(activated.warning, undefined);
    assert.deepEqual(events, ["export", "reload"]);
    const state = await (await router.respond(new Request("http://localhost/api/training/import"))).json();
    assert.equal(state.has_xy, false);
    assert.equal(state.has_rank, true);
    assert.equal(state.info.has_xy, false);
    assert.equal(state.info.has_rank, true);
    await assert.rejects(Deno.stat(settings.checkpoint), Deno.errors.NotFound);
    assert.equal(await Deno.readTextFile(target), report);
    assert.equal(await Deno.readTextFile(settings.report), report);
    for (const path of [source, trained, validation]) await assert.rejects(Deno.stat(path), Deno.errors.NotFound);
    await stop();
  } finally {
    restore();
    Deno.Command.prototype.output = output;
    globalThis.fetch = fetch;
    await Deno.remove(dir, { recursive: true });
  }
});

Deno.test("training exposes both candidate revisions without active models or a comparison", {
  ignore: Deno.permissions.querySync({ name: "run" }).state !== "granted",
}, async () => {
  const dir = await Deno.makeTempDir();
  try {
    const settings = options([
      "--checkpoint", join(dir, "head.pt"), "--import-checkpoint", join(dir, "import.pt"),
      "--reviews-db", join(dir, "state.sqlite"),
    ]);
    const router = new Router(), worker = new Inference(dir, []);
    let active = false;
    worker.info = () => Promise.resolve({ xy: active ? { ...xy } : null, import: null });
    worker.reload = (_kinds, candidate) => {
      assert.equal(Deno.readTextFileSync(join(dir, candidate!)), "first XY");
      active = true;
      return Promise.resolve({ xy: "loaded", import: "missing" });
    };
    const stop = registerRuntime(router, settings, new Ratings(dir), worker, () => DEFAULT_SOURCE);
    const info = async (suffix = "") =>
      (await (await router.respond(new Request("http://localhost/api/training" + suffix))).json()).info;
    assert.equal((await info()).candidate_revision, null);
    await Deno.mkdir(join(dir, ".trained"));
    await Deno.writeTextFile(trainingOutput(settings.checkpoint), "first XY");
    await Deno.writeTextFile(trainingOutput(settings.importCheckpoint), "first import");
    const rating = await info(), importer = await info("/import");
    for (const model of [rating, importer]) {
      assert.equal(model.revision, null);
      assert.equal(model.trained_available, true);
      assert.match(model.candidate_revision, /^[a-f0-9]{24}$/);
    }
    assert.notEqual(rating.candidate_revision, importer.candidate_revision);
    const result = await router.respond(postJson("training/activate", {
      kind: "xy", expected_revision: rating.candidate_revision,
    }));
    assert.equal((await result.json()).model_revision, xy.revision);
    assert.equal((await info()).candidate_revision, null);
    await stop();
  } finally { await Deno.remove(dir, { recursive: true }); }
});

Deno.test("training validates candidate revisions and holds the shared heavy-job lock until the trainer finishes", async () => {
  const dir = await Deno.makeTempDir();
  const spawn = Deno.Command.prototype.spawn;
  const restore = stubCheckpointCommands();
  const heavyJob = { busy: true };
  const started = Promise.withResolvers<void>();
  const exit = Promise.withResolvers<Deno.CommandStatus>();
  const router = new Router(), worker = new Inference(dir, []);
  const settings = options([
    "--checkpoint", join(dir, "head.pt"), "--import-checkpoint", join(dir, "import.pt"),
    "--reviews-db", join(dir, "reviews"),
  ]);
  const store = new Ratings(dir);
  let metadataReads = 0;
  const normalInfo = () => {
    metadataReads++;
    return Promise.resolve({ xy, import: null });
  };
  worker.info = normalInfo;
  const stop = registerRuntime(router, settings, store, worker, () => DEFAULT_SOURCE, undefined, heavyJob);
  try {
    Deno.Command.prototype.spawn = () => {
      started.resolve();
      const empty = () => new ReadableStream({ start(controller) { controller.close(); } });
      return { status: exit.promise, stdout: empty(), stderr: empty(), kill() {} } as Deno.ChildProcess;
    };
    const staged = trainingOutput(settings.checkpoint);
    await Deno.mkdir(join(dir, ".trained"));
    await Deno.writeTextFile(staged, "first");
    await Deno.writeTextFile(store.csvPath, "image_id,md5,x,y,timestamp,phash\n");
    const post = (body: unknown, path = "train") => router.respond(postJson(path, body));
    await assert.rejects(post({}), { status: 409 });
    assert.equal(metadataReads, 0);
    heavyJob.busy = false;
    await assert.rejects(post({ expected_candidate_revision: false }), { status: 400 });
    await assert.rejects(post({ expected_candidate_revision: null }), { status: 409 });
    await assert.rejects(post({ expected_candidate_revision: "stale" }, "train-import"), { status: 409 });
    assert.equal(heavyJob.busy, false);
    const entered = Promise.withResolvers<void>(), resume = Promise.withResolvers<void>();
    worker.info = async () => {
      entered.resolve();
      await resume.promise;
      return normalInfo();
    };
    const contested = assert.rejects(post({}), { status: 409 });
    await entered.promise;
    heavyJob.busy = true;
    resume.resolve();
    await contested;
    assert.equal(heavyJob.busy, true);
    heavyJob.busy = false;
    worker.info = normalInfo;
    const response = await router.respond(new Request("http://localhost/api/training"));
    const expected = (await response.json()).info.candidate_revision;
    assert.match(expected, /^[a-f0-9]{24}$/);
    assert.equal((await post({ expected_candidate_revision: expected })).status, 202);
    await started.promise;
    assert.equal(heavyJob.busy, true);
    await assert.rejects(post({}, "train-import"), { status: 409 });
    const running = await router.respond(new Request("http://localhost/api/training"));
    assert.equal((await running.json()).status, "running");
    exit.resolve({ success: true, code: 0, signal: null });
    await stop();
    assert.equal(heavyJob.busy, false);
  } finally {
    exit.resolve({ success: true, code: 0, signal: null });
    await stop();
    Deno.Command.prototype.spawn = spawn;
    restore();
    await Deno.remove(dir, { recursive: true });
  }
});

Deno.test("activation preserves a newer candidate published during reload", {
  ignore: Deno.permissions.querySync({ name: "run" }).state !== "granted",
}, async () => {
  const dir = await Deno.makeTempDir();
  try {
    const settings = options(["--checkpoint", join(dir, "head.pt"), "--reviews-db", join(dir, "reviews")]);
    const staged = trainingOutput(settings.checkpoint);
    await Deno.mkdir(join(dir, ".trained"));
    await Deno.writeTextFile(staged, "first");
    const router = new Router(), worker = new Inference(dir, []);
    let active = xy;
    worker.info = () => Promise.resolve({ xy: active, import: null });
    worker.reload = async (_kinds, candidate) => {
      assert.equal(await Deno.readTextFile(join(dir, candidate!)), "first");
      await Deno.rename(join(dir, candidate!), settings.checkpoint);
      await Deno.writeTextFile(join(dir, "next"), "second");
      await Deno.rename(join(dir, "next"), staged);
      active = { ...xy, revision: "first" };
      return { xy: "loaded", import: "missing" };
    };
    const stop = registerRuntime(router, settings, new Ratings(dir), worker, () => DEFAULT_SOURCE);
    const response = await router.respond(postJson("models/activate", { kind: "xy" }));
    assert.equal(response.status, 200);
    assert.equal(await Deno.readTextFile(settings.checkpoint), "first");
    assert.equal(await Deno.readTextFile(staged), "second");
    await stop();
  } finally { await Deno.remove(dir, { recursive: true }); }
});

Deno.test("activation binds both routes to the staged Python revision under the runtime lock", {
  ignore: Deno.permissions.querySync({ name: "run" }).state !== "granted",
}, async () => {
  const dir = await Deno.makeTempDir();
  try {
    const settings = options(["--checkpoint", join(dir, "head.pt"), "--reviews-db", join(dir, "state.sqlite")]);
    const trained = trainingOutput(settings.checkpoint);
    await Deno.mkdir(join(dir, ".trained"));
    await Deno.writeTextFile(trained, "first");
    const revision = async () => {
      const { success, stdout } = await new Deno.Command(join(ROOT, ".venv/bin/python"), {
        args: ["-B", "-c", "import os,sys; s=os.stat(sys.argv[1]); print(s.st_dev,s.st_ino,s.st_mtime_ns,s.st_size,sep=':')", trained],
      }).output();
      assert(success);
      return digest(new TextDecoder().decode(stdout).trim(), "sha256").slice(0, 24);
    };
    const seen = await revision();
    await Deno.writeTextFile(join(dir, "next"), "second");
    await Deno.rename(join(dir, "next"), trained);
    const worker = new Inference(dir, []);
    let loaded = false;
    worker.info = () => Promise.resolve({ xy: loaded ? { ...xy, revision: "active" } : xy, import: null });
    worker.reload = (_kinds, candidate) => {
      assert.equal(Deno.readTextFileSync(join(dir, candidate!)), "second");
      loaded = true;
      return Promise.resolve({ xy: "loaded", import: "missing" });
    };
    const router = new Router();
    const stop = registerRuntime(router, settings, new Ratings(dir), worker, () => DEFAULT_SOURCE);
    const activate = (expected_revision: unknown, path = "training/activate") =>
      router.respond(postJson(path, { kind: "xy", expected_revision }));
    await assert.rejects(activate(null), { status: 400 });
    for (const path of ["training/activate", "models/activate"]) {
      const conflict = await activate(seen, path);
      assert.equal(conflict.status, 409);
      assert.deepEqual(await conflict.json(), { error: "Кандидат обновился — обновите страницу перед активацией" });
      assert.equal(loaded, false);
      assert.equal(await Deno.readTextFile(trained), "second");
    }
    const current = await revision();
    const [first] = await Promise.all([activate(current), assert.rejects(activate(current), { status: 409 })]);
    assert.equal((await first.json()).model_revision, "active");
    assert.equal((await activate(current)).status, 409);
    await stop();
  } finally { await Deno.remove(dir, { recursive: true }); }
});

Deno.test("activation verifies the worker before consuming the trained checkpoint", async () => {
  const dir = Deno.makeTempDirSync();
  const restore = stubCheckpointCommands();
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
  } finally {
    restore();
    Deno.removeSync(dir, { recursive: true });
  }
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

Deno.test("joint reload failure retains surviving heads with a cold or populated metadata cache", async () => {
  const worker = new Inference(".", []);
  const previous = { ...xy, revision: "previous", activated_at: "2026-01-01T00:00:00Z" };
  let reply = {
    outcomes: { xy: "failed", import: "failed" },
    smoke: { xy: { ok: false, error: "cancelled" }, import: { ok: false, error: "failed" } },
    info: { xy: previous as ModelInfo | null, import: null as ModelInfo | null },
  };
  Object.assign(worker, { call: () => Promise.resolve(reply) });
  await assert.rejects(worker.reload(["xy", "import"]), { status: 422 });
  assert.equal((await worker.info()).xy?.revision, "previous");
  reply = {
    outcomes: { xy: "failed", import: "loaded" },
    smoke: { xy: { ok: false, error: "failed" }, import: { ok: true, error: "" } },
    info: { xy: null, import: { ...xy, revision: "new" } },
  };
  await assert.rejects(worker.reload(["xy", "import"]), { status: 422 });
  assert.equal(worker.cachedInfo()?.xy?.activated_at, previous.activated_at);
  assert.equal(worker.cachedInfo()?.import?.revision, "new");
  assert.equal(worker.cachedInfo()?.import?.smoke_ok, true);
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

Deno.test("scorer options accept HTTP endpoints and resolve token files", () => {
  const settings = options(["--scorer-url", "https://scorer.test/", "--scorer-token-file", "/tmp/scorer.token"]);
  assert.equal(settings.scorerUrl, "https://scorer.test");
  assert.equal(settings.scorerTokenFile, "/tmp/scorer.token");
  for (const url of ["file:///tmp", "https://u:p@scorer.test", "invalid"]) {
    assert.throws(() => options(["--scorer-url", url]));
  }
});

Deno.test("deployment verifies both reports and smoke-tests the pair before remote or live changes", async () => {
  const dir = await Deno.makeTempDir();
  const output = Deno.Command.prototype.output, reload = Inference.prototype.reload;
  const restore = stubCheckpointCommands();
  try {
    const settings = options([
      "--checkpoint", join(dir, "head.pt"), "--import-checkpoint", join(dir, "import.pt"),
      "--reviews-db", join(dir, "reviews"),
    ]);
    const report = "validation", sha = digest(report, "sha256");
    const validation = join(dir, ".trained", "import-validation.csv");
    const artifact = join(dir, ".trained", ".import-reports", sha + ".csv");
    await Deno.mkdir(join(dir, ".trained", ".import-reports"), { recursive: true });
    await Deno.writeTextFile(trainingOutput(settings.checkpoint), "new xy");
    await Deno.writeTextFile(trainingOutput(settings.importCheckpoint), "new import");
    const worker = new Inference(dir, []), router = new Router();
    const events: string[] = [];
    let smokeOk = false, local: "failed" | "missing" | "ready" = "failed", promote = ["xy", "import"];
    let architecture: string | null = null;
    Deno.Command.prototype.output = () => {
      const resolve = events.length === 0;
      events.push(resolve ? "resolve" : "deploy");
      const result = resolve ? JSON.stringify({ promote, architecture, import_report_sha256: sha }) : "deployed";
      return Promise.resolve({
        success: true, code: 0, signal: null, stdout: new TextEncoder().encode(result), stderr: new Uint8Array(),
      });
    };
    Inference.prototype.reload = function (kinds, candidate) {
      assert.notEqual(this, worker);
      if (architecture === "0.7") {
        assert.deepEqual(kinds, ["import"]);
        assert(!Reflect.get(this, "args").includes("--checkpoint"));
      } else {
        assert.deepEqual(kinds, ["xy", "import"]);
      }
      assert.equal(candidate, undefined);
      events.push("smoke");
      this.cachedInfo = () => ({
        xy: { ...xy, smoke_ok: true }, import: { ...xy, smoke_ok: smokeOk, validation_report_sha256: sha },
      });
      return Promise.resolve({ xy: "loaded", import: smokeOk ? "loaded" : "failed" });
    };
    const models = { xy: { ...xy }, import: { ...xy } };
    worker.info = () => Promise.resolve(models);
    worker.reload = (kinds, candidate) => {
      if (architecture === "0.7") {
        assert.deepEqual(kinds, ["import"]);
        assert(candidate);
        events.push("live import");
        Deno.renameSync(join(dir, candidate), settings.importCheckpoint);
        models.import = { ...xy, revision: "standalone import", has_xy: false, has_rank: true };
        return Promise.resolve({ xy: "current", import: "loaded" });
      }
      assert.equal(candidate, undefined);
      if (kinds.length === 1) {
        assert.deepEqual(kinds, ["xy"]);
        events.push("restore xy");
        assert.equal(Deno.readTextFileSync(settings.checkpoint), "old " + settings.checkpoint);
        models.xy = { ...xy };
        return Promise.resolve({ xy: "loaded", import: "current" });
      }
      events.push("live pair");
      assert.deepEqual(kinds, ["xy", "import"]);
      assert.equal(Deno.readTextFileSync(settings.checkpoint), "new xy");
      assert.equal(Deno.readTextFileSync(settings.importCheckpoint), "new import");
      if (local === "failed") return Promise.reject(new HttpError(422, "live import smoke failed"));
      models.xy = { ...xy, revision: "new xy" };
      if (local === "missing") return Promise.resolve({ xy: "loaded", import: "missing" });
      models.import = { ...xy, revision: "new import" };
      return Promise.resolve({ xy: "loaded", import: "current" });
    };
    const stop = registerRuntime(router, settings, new Ratings(dir), worker, () => DEFAULT_SOURCE);
    const deploy = () => {
      events.length = 0;
      return router.respond(postJson("runtime/deploy-models", {}));
    };
    await Deno.writeTextFile(artifact, "corrupt");
    await assert.rejects(deploy(), { status: 422 });
    assert.deepEqual(events, ["resolve"]);
    await Deno.writeTextFile(artifact, report);
    await Deno.writeTextFile(validation, "stale");
    await assert.rejects(deploy(), { status: 422 });
    assert.deepEqual(events, ["resolve"]);
    await Deno.writeTextFile(validation, report);
    for (const blocked of [settings.importCheckpoint, settings.report]) {
      await Deno.mkdir(blocked);
      await assert.rejects(deploy(), { status: 422 });
      assert.deepEqual(events, ["resolve"]);
      await Deno.remove(blocked);
    }
    await assert.rejects(deploy(), { status: 422 });
    assert.deepEqual(events, ["resolve", "smoke"]);
    assert.equal(Array.from(Deno.readDirSync(dir)).some(file => file.name.includes("-candidate-")), false);
    assert.equal(await Deno.readTextFile(trainingOutput(settings.checkpoint)), "new xy");
    assert.equal(await Deno.readTextFile(trainingOutput(settings.importCheckpoint)), "new import");
    smokeOk = true;
    const activePaths = [settings.checkpoint, settings.importCheckpoint, settings.report];
    for (const path of activePaths) await Deno.writeTextFile(path, "old " + path);
    const oldInodes = await Promise.all(activePaths.map(async path => (await Deno.stat(path)).ino));
    for (const [outcome, message, followup] of [
      ["failed", "live import smoke failed", []],
      ["missing", "Не удалось активировать обученный чекпойнт.", ["restore xy"]],
    ] as const) {
      local = outcome;
      await assert.rejects(deploy(), { status: 422, message });
      assert.deepEqual(events, ["resolve", "smoke", "deploy", "live pair", ...followup]);
      for (const [index, path] of activePaths.entries()) {
        assert.equal(await Deno.readTextFile(path), "old " + path);
        assert.equal((await Deno.stat(path)).ino, oldInodes[index]);
      }
      assert.equal(models.xy.revision, xy.revision);
      assert.equal(models.import.revision, xy.revision);
      assert.equal(await Deno.readTextFile(trainingOutput(settings.checkpoint)), "new xy");
      assert.equal(await Deno.readTextFile(trainingOutput(settings.importCheckpoint)), "new import");
      assert.equal(await Deno.readTextFile(validation), report);
      assert.equal(await Deno.readTextFile(artifact), report);
    }
    local = "ready";
    assert.deepEqual((await (await deploy()).json()).promoted, promote);
    assert.deepEqual(events, ["resolve", "smoke", "deploy", "live pair"]);
    assert.equal(await Deno.readTextFile(settings.report), report);
    for (const path of [trainingOutput(settings.checkpoint), trainingOutput(settings.importCheckpoint), validation, artifact]) {
      await assert.rejects(Deno.stat(path), Deno.errors.NotFound);
    }
    promote = [];
    await Deno.writeTextFile(join(dir, ".import-reports", sha + ".csv"), "corrupt");
    await assert.rejects(deploy(), { status: 422 });
    assert.deepEqual(events, ["resolve", "smoke"]);
    architecture = "0.7";
    promote = ["import"];
    await Deno.writeTextFile(artifact, report);
    await Deno.writeTextFile(trainingOutput(settings.importCheckpoint), "standalone");
    const activeXy = await Deno.stat(settings.checkpoint);
    assert.deepEqual((await (await deploy()).json()).promoted, ["import"]);
    assert.deepEqual(events, ["resolve", "smoke", "deploy", "live import"]);
    assert.equal(await Deno.readTextFile(settings.importCheckpoint), "standalone");
    assert.equal(await Deno.readTextFile(settings.checkpoint), "new xy");
    assert.equal((await Deno.stat(settings.checkpoint)).ino, activeXy.ino);
    await stop();
  } finally {
    Deno.Command.prototype.output = output;
    restore();
    Inference.prototype.reload = reload;
    await Deno.remove(dir, { recursive: true });
  }
});

Deno.test("deployment cannot start while a checkpoint reload is in flight", async () => {
  const dir = await Deno.makeTempDir();
  const worker = new Inference(dir, []);
  const gate = Promise.withResolvers<void>();
  worker.reload = async () => {
    await gate.promise;
    return { xy: "current", import: "missing" };
  };
  worker.info = () => Promise.resolve({ xy, import: null });
  const router = new Router();
  const stop = registerRuntime(router, options(["--reviews-db", join(dir, "reviews")]), new Ratings(dir), worker,
    () => DEFAULT_SOURCE);
  const post = (path: string) => router.respond(new Request("http://localhost/api/" + path, {
    method: "POST", headers: { "content-type": "application/json" }, body: "{}",
  }));
  const pending = post("models/reload");
  try {
    await assert.rejects(post("runtime/deploy-models"), { status: 409 });
  } finally {
    gate.resolve();
    await pending;
    await stop();
    await Deno.remove(dir, { recursive: true });
  }
});

Deno.test("gallery prediction checks live gallery, id and hash before cached or original inference", async () => {
  const bytes = new Uint8Array([1, 2, 3]), md5 = digest(bytes);
  const identity = { gallery: "default", image_id: "7", md5 };
  const row = { gallery: "default", id: 7, md5, rating: "general" };
  let sfw = false, warm = false, downloads = 0, calls = 0;
  const source = new Monbooru({ ...DEFAULT_SOURCE, token: "test" }, ["default", "streaming"], undefined, () => sfw);
  source.matches = () => Promise.resolve([
    { ...row, gallery: "streaming", rating: "explicit" }, { ...row, id: 8, is_missing: true }, row,
  ]);
  source.file = selected => {
    downloads++;
    assert.equal(selected, row);
    return Promise.resolve({ bytes, mime: "image/png" });
  };
  const worker = new Inference(".", []);
  worker.info = () => Promise.resolve({ xy, import: null });
  worker.predictXY = ([input]) => {
    calls++;
    return Promise.resolve({ values: warm || input.data ? { [md5]: { x: 1, y: 2 } } : {}, problem: null });
  };
  const router = new Router();
  registerModels(router, worker, () => new Monbooru(DEFAULT_SOURCE, []), () => source);
  const predict = (changes = {}) => router.respond(postJson("predict/gallery", { ...identity, ...changes }));
  for (sfw of [false, true]) {
    for (warm of [false, true]) {
      calls = downloads = 0;
      for (const mismatch of [{ gallery: "other" }, { image_id: "8" }, { md5: "a".repeat(32) }]) {
        await assert.rejects(predict(mismatch), { status: sfw ? 403 : 404 });
      }
      if (sfw) await assert.rejects(predict({ gallery: "streaming" }), { status: 403 });
      else await assert.rejects(predict({ gallery: undefined }), { status: 409 });
      assert.equal(calls, 0);
      assert.equal((await (await predict()).json()).md5, md5);
      assert.equal(downloads, warm ? 0 : 1);
      assert.equal(calls, warm ? 1 : 2);
    }
  }
  warm = false;
  source.file = () => Promise.resolve({ bytes: new Uint8Array([4]), mime: "image/png" });
  await assert.rejects(predict(), { status: 409 });
});

Deno.test("model comparison verifies the union of movers and flips against live SFW", async () => {
  const dir = await Deno.makeTempDir();
  try {
    const sfw = new SfwState(dir);
    const worker = new Inference(dir, []);
    const source = new Monbooru({ ...DEFAULT_SOURCE, token: "test" }, ["default"]);
    const router = new Router();
    const paths = { xy: join(dir, "xy.pt"), import: join(dir, "import.pt") };
    registerModels(router, worker, () => source, () => source, sfw, paths);
    const compare = (kind: string) => router.respond(new Request("http://localhost/api/models/compare?kind=" + kind));
    await assert.rejects(compare("invalid"), { status: 400 });
    assert.equal((await (await compare("xy")).json()).available, false);
    await Deno.writeTextFile(paths.import, "staged");
    const rows = ["general", "explicit", null, "general"].map((rating, i) => ({
      rating, md5: String(i + 1).repeat(32), id: i + 1, gallery: "default",
    }));
    let lookups = 0;
    source.matches = (ids, _field, query) => {
      lookups++;
      assert.deepEqual(ids, rows.map(row => row.md5));
      assert.match(query!, /rating:general/);
      return Promise.resolve(rows);
    };
    const movers = rows.slice(0, 3).map(({ md5 }) => ({ md5, active_score: 1, candidate_score: 2, delta: 1, flip: 0 as const }));
    const flip = { ...movers[0], md5: rows[3].md5, gallery: "default", image_id: "4", flip: -1 as const };
    const flips = [{ ...movers[0], flip: 1 as const }, { ...movers[1], flip: 1 as const },
      { ...movers[2], flip: -1 as const }, flip, { ...flip, image_id: "5" }, { ...flip, gallery: "streaming" }];
    let changes = [true];
    worker.compareModels = (kind, path, limit) => {
      assert.equal(path, paths.import);
      assert.equal(limit, 20);
      for (const enabled of changes) sfw.set(enabled);
      return Promise.resolve({
        kind, available: true, active_revision: "a", candidate_revision: "b", compared: 4,
        active_metrics: {}, candidate_metrics: {}, delta_metrics: {},
        top_movers: movers, top_flips: flips,
      });
    };
    const result = await (await compare("import")).json();
    assert.equal(result.compared, 4);
    assert.deepEqual(result.top_movers, [movers[0]]);
    assert.deepEqual(result.top_flips, [flips[0], flip]);
    assert.equal(lookups, 1);
    movers.length = 0;
    assert.deepEqual((await (await compare("import")).json()).top_flips, [flips[0], flip]);
    source.config.token = "";
    assert.deepEqual((await (await compare("import")).json()).top_flips, []);
    assert.equal(lookups, 2);
    changes = [false];
    await assert.rejects(compare("import"), { status: 403 });
    changes = [true, false];
    await assert.rejects(compare("import"), { status: 403 });
    changes = [];
    assert.deepEqual((await (await compare("import")).json()).top_flips, flips);
  } finally { await Deno.remove(dir, { recursive: true }); }
});

Deno.test("inference obtains dispersion when the regressor activation trace only contains a scalar", async () => {
  const worker = new Inference(".", []);
  const source = () => new Monbooru(DEFAULT_SOURCE, []);
  const router = new Router();
  registerModels(router, worker, source, source);
  worker.info = () => Promise.resolve({ xy, import: { ...xy, revision: "reg", import_mode: "regression" } });
  Object.assign(worker, { call: ({ op, kind, rows }: { op: string; kind: string; rows: { md5: string }[] }) => {
    if (op === "preview") return Promise.resolve("preview");
    const value = kind === "xy" ? { x: 0, y: 1 } : op === "inspect" ? -2 : { score: -2, std: 0.4 };
    return Promise.resolve({ values: { [rows[0].md5]: value }, activations: {} });
  } });
  const response = await router.respond(new Request("http://localhost/api/inference/file", {
    method: "POST", headers: { "content-type": "application/octet-stream" }, body: new Uint8Array([0]),
  }));
  const { recommendation } = await response.json();
  assert.equal(recommendation.std, 0.4);
  assert.equal(recommendation.score, -2);
});
