import { basename, dirname, join } from "node:path";
import { type Context, digest, HttpError, json, readJson, requireJson, type Router } from "./http.ts";
import { Inference, type ModelKind } from "./inference.ts";
import { resolveMonEmbedDB } from "./main.ts";
import { monbooruEndpoint } from "./monbooru.ts";
import { type Options, ROOT } from "./options.ts";
import { exists, type Ratings, type SourceConfig } from "./storage.ts";

export const RUNTIME_HOST = "effundam-x.local";
const UTF8 = new TextDecoder();
const LOG_ENCODER = new TextEncoder();
const LOSS_PREFIX = "MONLEARNER_LOSS\t";
const PROGRESS_PREFIX = "MONLEARNER_PROGRESS\t";
type LossSeries = {
  label: string;
  metric: string;
  planned_epochs?: number;
  points: [epoch: number, loss: number][];
};
type JobState = {
  status: "idle" | "running" | "failed" | "succeeded";
  message: string;
  log: string[];
  run_id: string | null;
  log_path?: string;
  loss: LossSeries[];
};
type TrainingOptions = {
  offline?: boolean;
  dataset?: string;
  epochs?: number;
  epochsX?: number;
  epochsY?: number;
  learningRate?: number;
  pairwiseWeight?: number;
  dropout?: number;
  playedWeight?: number;
  unplayedWeight?: number;
  batchSize?: number;
  noOof?: boolean;
  externalEmbeddings?: boolean;
};

export function trainingOutput(active: string) {
  return join(dirname(active), ".trained", basename(active));
}

function validationPath(checkpoint: string) {
  return checkpoint.replace(/\.pt$/, "") + "-validation.csv";
}

export function stageImportCandidate(candidate: string, target: string) {
  // Keep the old inode (and revision) until both renames have succeeded.
  const backup = candidate + ".previous";
  const previous = exists(target);
  if (previous) Deno.linkSync(target, backup);
  try {
    Deno.renameSync(candidate, target);
  } catch (error) {
    if (previous) Deno.removeSync(backup);
    throw error;
  }
  try {
    Deno.renameSync(candidate + ".csv", validationPath(target));
  } catch (error) {
    if (previous) Deno.renameSync(backup, target);
    else Deno.removeSync(target);
    throw error;
  }
  if (previous) Deno.removeSync(backup);
}

export function scorerBinary(architecture?: string | null) {
  if (architecture !== "0.3" && architecture !== "0.5" && architecture !== "0.6") return null;
  return join(ROOT, `rust-infer/dist/monlearner-v${architecture}-metal`);
}

export function trainingHyperparameters(body: Record<string, unknown>, kind: ModelKind) {
  const readEpochs = (key: string, allowed: boolean) => {
    const value = body[key];
    if (value === undefined) return;
    if (!allowed) throw new HttpError(400, `Поле ${key} недоступно для этой модели.`);
    if (typeof value !== "number" || !Number.isSafeInteger(value) || value < 1) {
      throw new HttpError(400, `Число эпох (${key}) должно быть положительным целым числом.`);
    }
    return value;
  };
  const learningRate = body.learning_rate;
  if (learningRate !== undefined &&
    (typeof learningRate !== "number" || !Number.isFinite(learningRate) || learningRate <= 0)) {
    throw new HttpError(400, "Learning rate должен быть конечным положительным числом.");
  }
  const readImportNumber = (key: string, label: string) => {
    const value = body[key];
    if (value === undefined) return;
    if (kind !== "import") throw new HttpError(400, `Поле ${key} доступно только для импорта.`);
    if (typeof value !== "number" || !Number.isFinite(value) || value < 0) {
      throw new HttpError(400, `${label} должен быть конечным неотрицательным числом.`);
    }
    return value;
  };
  const unplayedWeight = readImportNumber("unplayed_weight", "Вес несыгравших");
  if (unplayedWeight === 0) throw new HttpError(400, "Вес несыгравших должен быть положительным.");
  const dropout = readImportNumber("dropout", "Dropout");
  if (dropout !== undefined && dropout >= 1) throw new HttpError(400, "Dropout должен быть меньше единицы.");
  const batchSize = readImportNumber("batch_size", "Размер батча");
  if (batchSize !== undefined && (!Number.isSafeInteger(batchSize) || batchSize < 1)) {
    throw new HttpError(400, "Размер батча должен быть положительным целым числом.");
  }
  if (body.no_age_decay !== undefined) throw new HttpError(400, "Параметр no_age_decay не поддерживается.");
  if (body.no_oof !== undefined && (kind !== "import" || typeof body.no_oof !== "boolean")) {
    throw new HttpError(400, "Поле no_oof доступно только для импорта и должно быть логическим значением.");
  }
  return {
    learningRate,
    noOof: body.no_oof,
    pairwiseWeight: readImportNumber("pairwise_weight", "Вес парного BT"),
    dropout,
    playedWeight: readImportNumber("played_weight", "Вес сыгравших"),
    unplayedWeight,
    batchSize,
    epochs: readEpochs("epochs", kind === "import"),
    epochsX: readEpochs("epochs_x", kind === "xy"),
    epochsY: readEpochs("epochs_y", kind === "xy"),
  };
}

export function importTrainingArgs(arenaDir: string, options: TrainingOptions) {
  const { epochs, pairwiseWeight, dropout, playedWeight, unplayedWeight, batchSize, offline, dataset } = options;
  const args = ["--architecture", "regressor", "--arena-dir", arenaDir];
  if (epochs !== undefined) args.push("--epochs", String(epochs));
  if (pairwiseWeight !== undefined) args.push("--pairwise-weight", String(pairwiseWeight));
  if (dropout !== undefined) args.push("--dropout", String(dropout));
  if (playedWeight !== undefined) args.push("--played-weight", String(playedWeight));
  if (unplayedWeight !== undefined) args.push("--unplayed-weight", String(unplayedWeight));
  if (batchSize !== undefined) args.push("--batch-size", String(batchSize));
  if (options.noOof) args.push("--no-oof");
  if (offline) {
    args.push("--offline");
    if (dataset && exists(dataset)) args.push("--dataset", dataset);
  }
  return args;
}

function appendLogLine(file: Deno.FsFile, line: string) {
  const bytes = LOG_ENCODER.encode(line + "\n");
  for (let pos = 0; pos < bytes.length;) pos += file.writeSync(bytes.subarray(pos));
}

export class TrainingJob {
  finished = Promise.resolve();
  private state: JobState = { status: "idle", message: "", log: [], run_id: null, loss: [] };
  constructor(
    private readonly statePath: string,
    private readonly logDir: string,
    private run: (line: (text: string) => void, options: TrainingOptions) => Promise<string>,
  ) {
    try {
      const state = JSON.parse(Deno.readTextFileSync(statePath)) as JobState;
      if (["running", "failed", "succeeded"].includes(state.status) &&
        typeof state.run_id === "string" && Array.isArray(state.log) && Array.isArray(state.loss)) {
        this.state = state.status === "running"
          ? { ...state, status: "failed", message: "Сервер остановился до завершения обучения." }
          : state;
      }
    } catch (error) {
      if (!(error instanceof Deno.errors.NotFound)) console.warn("Чтение состояния обучения", error);
    }
  }

  private save() {
    const dir = dirname(this.statePath);
    Deno.mkdirSync(dir, { recursive: true });
    const temp = Deno.makeTempFileSync({ dir, prefix: ".training-state-" });
    try {
      Deno.writeTextFileSync(temp, JSON.stringify(this.state));
      Deno.renameSync(temp, this.statePath);
    } finally {
      try { Deno.removeSync(temp); } catch (error) {
        if (!(error instanceof Deno.errors.NotFound)) console.warn("Удаление состояния обучения", error);
      }
    }
  }

  running() {
    return this.state.status === "running";
  }

  private recordLoss(line: string) {
    let point: unknown;
    try {
      point = JSON.parse(line.slice(LOSS_PREFIX.length));
    } catch {
      return;
    }
    if (!Array.isArray(point)) return;
    const [label, metric, epoch, loss, plannedEpochs] = point;
    if (
      typeof label !== "string" || !label || typeof metric !== "string" || !metric ||
      !Number.isSafeInteger(epoch) || epoch < 1 || !Number.isFinite(loss) || loss < 0
    ) return;

    let series = this.state.loss.find((item) => item.label === label);
    if (!series) {
      series = { label, metric, points: [] };
      this.state.loss.push(series);
    }
    if (series.metric === metric && epoch > (series.points.at(-1)?.[0] ?? 0)) {
      if (Number.isSafeInteger(plannedEpochs) && plannedEpochs >= epoch) {
        series.planned_epochs = plannedEpochs;
      }
      series.points.push([epoch, loss]);
      const total = series.planned_epochs;
      if (epoch === 1 || epoch % 5 === 0 || epoch === total) {
        this.state.message = `${label} · эпоха ${epoch}${total ? ` / ${total}` : ""} · loss ${loss.toFixed(4)}`;
      }
    }
  }

  private preview(line: string) {
    if (line.startsWith(LOSS_PREFIX)) {
      this.recordLoss(line);
      return;
    }
    if (line.startsWith(PROGRESS_PREFIX)) {
      this.state.message = line.slice(PROGRESS_PREFIX.length, 2000);
      if (/ · (Матрица ядра|Решение ridge):/.test(this.state.message)) return;
      line = this.state.message;
    }
    if (/^(CSV ·|Отчёт ревизии ·|X\/Y пересчитаны|X\/Y из обучения вне фолда)/.test(line)) return;
    this.state.log.push(line.slice(0, 2000));
    if (this.state.log.length > 40) this.state.log.shift();
  }

  private async execute(file: Deno.FsFile, options: TrainingOptions) {
    try {
      const message = await this.run(line => {
        appendLogLine(file, line); // Archive before the UI filters or truncates anything.
        this.preview(line.trimEnd());
      }, options);
      appendLogLine(file, `[${new Date().toISOString()}] succeeded: ${message}`);
      this.state = { ...this.state, status: "succeeded", message };
    } catch (error) {
      console.error("Обучение", error);
      const message = error instanceof Error ? error.message : "Обучение завершилось с ошибкой.";
      this.state = { ...this.state, status: "failed", message };
      try { appendLogLine(file, `[${new Date().toISOString()}] failed: ${message}`); }
      catch (logError) { console.error("Запись журнала обучения", logError); }
    } finally {
      file.close();
      try { this.save(); } catch (error) { console.error("Запись итога обучения", error); }
    }
  }

  status(start: boolean, options: TrainingOptions = {}) {
    if (start && !this.running()) {
      const id = crypto.randomUUID(), at = new Date().toISOString();
      const path = join(this.logDir, `${at.replaceAll(":", "-")}_${id}.log`);
      let file: Deno.FsFile | undefined;
      try {
        Deno.mkdirSync(this.logDir, { recursive: true, mode: 0o700 });
        file = Deno.openSync(path, { write: true, createNew: true, mode: 0o600 });
        appendLogLine(file, `[${at}] run_id=${id} ${JSON.stringify(options)}`);
        this.state = {
          status: "running", message: options.offline ? "Модель обучается офлайн…" : "Модель обучается…",
          log: [], run_id: id, log_path: path, loss: [],
        };
        this.save();
      } catch (error) {
        file?.close();
        console.error("Начало журнала обучения", error);
        this.state = { status: "failed", message: "Не удалось создать журнал или сохранить состояние обучения.",
          log: [], run_id: id, ...(file && { log_path: path }), loss: [] };
        throw new HttpError(503, this.state.message);
      }
      this.finished = this.execute(file, options);
    }
    return this.state;
  }
}

async function logLines(
  stream: ReadableStream<Uint8Array<ArrayBuffer>>,
  line: (text: string) => void,
) {
  let pending = "";
  for await (const chunk of stream.pipeThrough(new TextDecoderStream())) {
    const lines = (pending + chunk).split("\n");
    pending = lines.pop()!;
    for (const text of lines) line(text);
  }
  if (pending) line(pending);
}

function pythonCommand(scriptArgs: string[]): [string, string[]] {
  const venvPython = join(ROOT, ".venv/bin/python");
  return exists(venvPython)
    ? [venvPython, scriptArgs]
    : ["uv", ["run", "--locked", "--project", ROOT, "python", ...scriptArgs]];
}

async function verifiedReport(path: string, sha: string) {
  const bytes = await Deno.readFile(path);
  if (digest(bytes, "sha256") !== sha) {
    throw new HttpError(422, "Отчёт не соответствует чекпойнту кандидата.");
  }
  return bytes;
}

async function writeReportAtomic(bytes: Uint8Array, destination: string) {
  await Deno.mkdir(dirname(destination), { recursive: true });
  const temp = await Deno.makeTempFile({
    dir: dirname(destination),
    prefix: `.${basename(destination)}-`,
  });
  try {
    await Deno.writeFile(temp, bytes);
    await Deno.rename(temp, destination);
  } finally {
    await Deno.remove(temp).catch((error) => {
      if (!(error instanceof Deno.errors.NotFound)) console.warn("Удаление временного файла", error);
    });
  }
}

// Match LoadedModel.id exactly. Deno's stat rounds mtime to milliseconds.
// Check and copy the same open file so a replacement cannot slip into the copy.
const CHECKPOINT_REVISION = String.raw`
import hashlib, os, shutil, sys
source = sys.argv[1]
def revision(s):
    stamp = f"{s.st_dev}:{s.st_ino}:{s.st_mtime_ns}:{s.st_size}"
    return hashlib.sha256(stamp.encode()).hexdigest()[:24]
try:
    if len(sys.argv) == 2:
        print(revision(os.stat(source)))
    else:
        target, expected = sys.argv[2:]
        with open(source, "rb") as src:
            if revision(os.fstat(src.fileno())) == expected:
                with open(target, "xb") as dst:
                    shutil.copyfileobj(src, dst)
                print(revision(os.stat(source)))
except FileNotFoundError:
    pass
`;

async function candidateRevision(path: string, ...copy: [target: string, expected: string] | []) {
  const [prog, args] = pythonCommand(["-B", "-c", CHECKPOINT_REVISION, path, ...copy]);
  return await command(prog, args, "Не удалось проверить ревизию кандидата.", 60_000) || null;
}

async function command(
  program: string,
  args: string[],
  errorMessage: string,
  timeout?: number,
): Promise<string> {
  let output: Deno.CommandOutput;
  try {
    output = await new Deno.Command(program, {
      args,
      cwd: ROOT,
      stdin: "null",
      stdout: "piped",
      stderr: "piped",
      signal: timeout ? AbortSignal.timeout(timeout) : undefined,
    }).output();
  } catch (error) {
    console.error(errorMessage, error);
    throw new HttpError(502, errorMessage);
  }
  if (!output.success) {
    const detail = UTF8.decode(output.stderr).trim() ||
      UTF8.decode(output.stdout).trim();
    console.warn(errorMessage, output.code, detail.slice(-4000));
    throw new HttpError(
      502,
      detail ? `${errorMessage} ${detail.split("\n").at(-1)?.slice(0, 400)}` : errorMessage,
    );
  }
  return UTF8.decode(output.stdout).trim();
}

export function registerRuntime(
  router: Router,
  settings: Options,
  store: Ratings,
  inference: Inference,
  getSource: () => SourceConfig,
  envMonEmbedDB?: string,
) {
  let runtimeBusy = false, reloadBusy = false;
  let activeTraining: Deno.ChildProcess | undefined;
  let trainingBusy = false;
  let closed = false;

  async function reload(kinds: ModelKind[], candidate?: string) {
    if (reloadBusy) throw new HttpError(409, "Чекпойнты уже загружаются.");
    reloadBusy = true;
    try {
      return await inference.reload(kinds, candidate);
    } finally {
      reloadBusy = false;
    }
  }

  async function prepareTrained(
    cleanup: AsyncDisposableStack, kind: ModelKind, reportSha256?: string | null, expectedRevision?: string,
  ) {
    const active = kind === "xy" ? settings.checkpoint : settings.importCheckpoint;
    const trained = trainingOutput(active);
    if (expectedRevision === undefined && !exists(trained)) {
      throw new HttpError(404, "Нет нового обученного чекпойнта для активации.");
    }
    const candidateName = `.${kind}-candidate-${crypto.randomUUID().replaceAll("-", "").slice(0, 12)}`;
    const candidatePath = join(dirname(active), candidateName);
    cleanup.defer(() => Deno.remove(candidatePath).catch((error) => {
      if (!(error instanceof Deno.errors.NotFound)) console.warn("Удаление кандидата", error);
    }));
    if (expectedRevision !== undefined) {
      if (!/^[a-f0-9]{24}$/.test(expectedRevision) ||
        await candidateRevision(trained, candidatePath, expectedRevision) !== expectedRevision) {
        return null;
      }
    } else {
      await Deno.copyFile(trained, candidatePath);
    }
    const previousRevision = (await inference.info())[kind]?.revision ?? null;
    const trainedAt = (await Deno.stat(trained)).mtime?.toISOString() ?? null;
    const trainedValidation = validationPath(trained);
    let sha = reportSha256 ?? null;
    if (kind === "import" && !sha) {
      const [prog, args] = pythonCommand([
        "monbooru-streaming/deploy_model.py",
        "--checkpoint-report-sha256",
        candidatePath,
      ]);
      const parsed = JSON.parse(
        await command(prog, args, "Не удалось прочитать метаданные обученного рекомендателя.", 60_000),
      ) as { sha256?: string | null };
      sha = parsed.sha256 ?? null;
    }
    let sourceReport: string | undefined;
    let validation: Uint8Array | undefined;
    if (kind === "import") {
      if (!sha || !/^[a-f0-9]{64}$/.test(sha)) {
        throw new HttpError(422, "Некорректный SHA-256 отчёта обученного рекомендателя.");
      }
      if (!settings.importReportOverride && exists(trainedValidation)) {
        validation = await verifiedReport(trainedValidation, sha);
      }
      sourceReport = join(dirname(trained), ".import-reports", `${sha}.csv`);
      const targetReport = join(dirname(active), ".import-reports", `${sha}.csv`);
      // The worker can expose the new revision as soon as reload starts.
      if (exists(sourceReport)) await writeReportAtomic(await verifiedReport(sourceReport, sha), targetReport);
      else if (!exists(targetReport)) throw new HttpError(422, "Не найден отчёт обученного рекомендателя.");
      else await verifiedReport(targetReport, sha);
    }
    return { kind, active, candidatePath, previousRevision, trained, trainedAt, trainedValidation, sourceReport, validation, sha };
  }

  type Prepared = NonNullable<Awaited<ReturnType<typeof prepareTrained>>>;

  async function promoteTrained(prepared: Prepared) {
    const { kind, candidatePath, previousRevision, trained, trainedAt, trainedValidation, sourceReport, validation } = prepared;
    const outcomes = await reload([kind], basename(candidatePath));
    if (outcomes[kind] !== "loaded" && outcomes[kind] !== "current") {
      throw new HttpError(422, "Не удалось активировать обученный чекпойнт.");
    }
    const after = (await inference.info())[kind];
    if (!after?.revision) {
      throw new HttpError(422, "После активации чекпойнт не загрузился в воркер инференса.");
    }
    if (outcomes[kind] === "loaded" && previousRevision && after.revision === previousRevision) {
      throw new HttpError(422, "Воркер инференса остался на старой ревизии чекпойнта — активация отменена.");
    }
    after.trained_at ??= trainedAt;
    if (validation) await writeReportAtomic(validation, settings.report);
    if (sourceReport) await Deno.remove(sourceReport).catch(() => {});
    await Deno.remove(trained).catch(() => {});
    if (kind === "import") await Deno.remove(trainedValidation).catch(() => {});
    return after;
  }

  async function preflightDeployment(checkpoint: string, importer: string, preparedSha?: string | null) {
    // Smoke-test the selected pair together without publishing either head to the live worker.
    const probe = new Inference(ROOT, [
      "--checkpoint", checkpoint, "--import-checkpoint", importer,
      "--cache", settings.cache, "--device", settings.device,
      ...(settings.weights ? ["--weights", settings.weights] : []),
    ]);
    try {
      const outcomes = await probe.reload(["xy", "import"]);
      const info = probe.cachedInfo();
      for (const kind of ["xy", "import"] as const) {
        if (outcomes[kind] !== "loaded" || !info?.[kind]?.smoke_ok) {
          throw new HttpError(422, "Чекпойнт не прошёл проверку перед развёртыванием.");
        }
      }
      const sha = info?.import?.validation_report_sha256;
      if (preparedSha) {
        if (sha !== preparedSha) throw new HttpError(422, "Отчёт не соответствует чекпойнту кандидата.");
      } else if (sha) {
        const report = join(dirname(importer), ".import-reports", `${sha}.csv`);
        if (!/^[a-f0-9]{64}$/.test(sha) || !exists(report)) {
          throw new HttpError(422, "Не найден отчёт активного рекомендателя.");
        }
        await verifiedReport(report, sha);
      }
    } finally {
      probe.close();
    }
  }

  const jobs = Object.fromEntries(
    (["xy", "import"] as const).map((
      kind,
    ) => [
      kind,
      new TrainingJob(`${settings.reviews}.training-${kind}.json`, join(`${settings.reviews}.training-logs`, kind), async (line, options) => {
        const { offline, epochsX, epochsY, learningRate, externalEmbeddings } = options;
        if (closed || trainingBusy) throw new HttpError(409, "Обучение уже выполняется или сервер остановлен.");
        trainingBusy = true;
        using _releaseTraining = { [Symbol.dispose]() { trainingBusy = false; } };
        const rating = kind === "xy";
        const target = trainingOutput(rating ? settings.checkpoint : settings.importCheckpoint);
        const dir = dirname(target);
        await Deno.mkdir(dir, { recursive: true });
        const candidate = await Deno.makeTempFile({ dir, prefix: `.${kind}-candidate-` });
        await using _cleanup = {
          async [Symbol.asyncDispose]() {
            for (const path of [candidate, candidate + ".csv"]) {
              await Deno.remove(path).catch((error) => {
                if (!(error instanceof Deno.errors.NotFound)) console.warn("Удаление временного артефакта", error);
              });
            }
          },
        };
        const source = offline ? undefined : getSource();
        const args = [
          "run",
          "--locked",
          ...(offline ? ["--offline"] : []),
          "--project",
          ROOT,
          "python",
          "-u",
          "python/cli.py",
          rating ? "train" : "train-import",
          "--cache",
          settings.cache,
          "--device",
          settings.device,
        ];
        if (learningRate !== undefined) args.push("--lr", String(learningRate));
        if (rating) {
          if (epochsX !== undefined) args.push("--epochs-x", String(epochsX));
          if (epochsY !== undefined) args.push("--epochs-y", String(epochsY));
          if (!exists(store.csvPath)) {
            throw new HttpError(409, "Сначала сохраните оценки для обучения.");
          }
          args.push(
            "--csv",
            store.csvPath,
            "--output",
            candidate,
            "--axis-x",
            store.config.axes.x,
            "--axis-y",
            store.config.axes.y,
          );
          for (const gallery of settings.galleries) {
            args.push("--gallery", gallery);
          }
        } else {
          args.push(
            "--checkpoint",
            settings.checkpoint,
            "--output",
            candidate,
            "--report",
            candidate + ".csv",
          );
          args.push(...importTrainingArgs(settings.arenaDir, options));
        }
        if (externalEmbeddings && !settings.noMonembeddb) {
          const resolvedEmbed = resolveMonEmbedDB(settings, source?.url ?? "", envMonEmbedDB);
          if (resolvedEmbed.url) {
            args.push("--monembeddb-url", resolvedEmbed.url);
          } else {
            args.push("--monembeddb-ssh", resolvedEmbed.ssh ?? RUNTIME_HOST);
          }
        }
        if (source?.token) {
          args.push("--monbooru-url", monbooruEndpoint(source.url, settings.forward));
        }
        if (settings.weights) {
          args.push("--weights", settings.weights);
        }
        if (closed) throw new Error("Сервер остановлен.");
        const venvPython = join(ROOT, ".venv/bin/python");
        const [program, commandArgs] = exists(venvPython)
          ? [venvPython, args.slice(args.indexOf("-u"))]
          : ["uv", args];
        const process = activeTraining = new Deno.Command(program, {
          args: commandArgs,
          cwd: ROOT,
          stdin: "null",
          stdout: "piped",
          stderr: "piped",
          env: {
            MONLEARNER_TRAINING_PROGRESS: "1",
            MONBOORU_TOKEN: source?.token ?? "",
          },
        }).spawn();
        const streams = [process.status, logLines(process.stdout, line), logLines(process.stderr, line)] as const;
        const [exit] = await Promise.all(streams).catch(async error => {
          // A failed archive write must not leave the trainer running or let it publish a candidate.
          try { process.kill("SIGTERM"); } catch { /* Already exited. */ }
          const timer = setTimeout(() => {
            try { process.kill("SIGKILL"); } catch { /* Already exited. */ }
          }, 3_000);
          try { await Promise.allSettled(streams); } finally { clearTimeout(timer); }
          throw error;
        }).finally(() => {
          if (activeTraining === process) activeTraining = undefined;
        });
        if (!exit.success) {
          throw new Error(
            `Обучение завершилось с ошибкой. Код выхода ${exit.code}.`,
          );
        }
        line(PROGRESS_PREFIX + "Сохранение обученного чекпойнта без активации");
        if (rating) await Deno.rename(candidate, target);
        else stageImportCandidate(candidate, target);
        return "Обученный чекпойнт сохранён отдельно. Активная модель не менялась.";
      }),
    ]),
  ) as Record<ModelKind, TrainingJob>;

  async function training(context: Context, kind: ModelKind) {
    const start = context.request.method === "POST";
    let offline = false;
    const body = start ? await readJson(context.request) : {};
    const hyperparameters = trainingHyperparameters(body, kind);
    if (body.external_embeddings !== undefined && typeof body.external_embeddings !== "boolean") {
      throw new HttpError(400, "Поле external_embeddings должно быть логическим значением.");
    }
    const externalEmbeddings = body.external_embeddings === true;
    if (start && kind === "import") {
      if (body.offline !== undefined && typeof body.offline !== "boolean") {
        throw new HttpError(400, "Поле offline должно быть логическим значением.");
      }
      offline = body.offline === true;
    }
    const metadata = await inference.info();
    const supportsExternal = !settings.noMonembeddb && (kind === "xy" || metadata.xy?.backbone === "fusion-v03");
    if (externalEmbeddings && (offline || !supportsExternal)) {
      throw new HttpError(400, "Внешние эмбеддинги доступны для онлайн-обучения с энкодером fusion-v03.");
    }
    const canTrain = kind === "xy" || metadata.xy?.backbone === "fusion-v03";
    if (start && !canTrain) {
      throw new HttpError(409, "Переобучение в этом процессе недоступно.");
    }
    const model = metadata[kind];
    let dataset = settings.importDataset ?? settings.report;
    if (kind === "import" && !settings.importDataset && !settings.importReportOverride) {
      const checksum = model?.validation_report_sha256;
      if (checksum && /^[a-f0-9]{64}$/.test(checksum)) {
        const artifact = join(dirname(settings.importCheckpoint), ".import-reports", `${checksum}.csv`);
        if (exists(artifact)) dataset = artifact;
      }
    }
    if (start && trainingBusy && !jobs[kind].running()) {
      throw new HttpError(409, "Сначала дождитесь завершения другого обучения.");
    }
    if (start && runtimeBusy) throw new HttpError(409, "Дождитесь завершения операции с рантаймом.");
    const state = canTrain
      ? jobs[kind].status(start, { offline, dataset: offline ? dataset : undefined, ...hyperparameters, externalEmbeddings })
      : { status: "unavailable", message: "", log: [], run_id: null, loss: [] };
    const source = getSource();
    const routing = model?.import_routing;
    const stack = model?.import_stack;
    const ensemble = model?.import_ensemble;
    const reg = model?.import_regressor;
    const directObjective = reg?.objective === "direct_bce_bt" ? "BCE + BT"
      : reg?.objective === "direct_bce" ? "BCE" : null;
    const supportsSampleWeights = kind === "import" && !directObjective;
    const output = trainingOutput(kind === "xy" ? settings.checkpoint : settings.importCheckpoint);
    const candidate = exists(output) ? await candidateRevision(output) : null;
    const info = {
      model_type: kind === "xy" ? "Регрессор X/Y [−10…+10]"
        : !model ? null : model.import_mode === "regression" ? "Регрессор [−10…+10]" : "Классификатор [0…1]",
      revision: model?.revision ?? null,
      trained_at: model?.trained_at ?? null,
      activated_at: model?.activated_at ?? null,
      checkpoint: kind === "xy"
        ? basename(settings.checkpoint)
        : model
        ? basename(settings.importCheckpoint)
        : null,
      encoder: model?.encoder_name ?? null,
      architecture: model?.import_architecture === "xy-style-import-regressor-v1"
        ? [
          "Регрессор импорта (−10…+10)",
          ...(reg
            ? [reg.members === 1
              ? `MLP ${reg.hidden_widths.join(" → ")}`
              : `ансамбль ${reg.members} × MLP ${reg.hidden_widths.join(" → ")}`]
            : []),
          directObjective ?? (reg?.pairwise_weight ? "Smooth L1 + BT" : "Smooth L1"),
        ].join(" · ")
        : model?.import_architecture === "kernel-ridge-import-v1"
        ? "Совместная полная RBF · DINOv3 + SigLIP 2 + rating + X/Y · Platt"
        : ensemble
        ? `Ансамбль из ${ensemble.members} MLP ${ensemble.hidden_widths.join(" → ")}${ensemble.platt ? " · Platt" : ""}`
        : routing
        ? [
          `MoE · кластеры ${routing.cluster_count}`,
          ...(model?.import_expert_widths?.length ? [`эксперты ${model.import_expert_widths.join(" → ")}`] : []),
          stack?.signal_source === "experts" ? "ответы всех экспертов" : `top-${routing.neighbors}`,
          ...(stack?.use_context ? ["эмбеддинг и rating"] : []),
          ...(stack ? [`MLP ${(stack.hidden_widths ?? [32, 32]).join(" → ")}`] : []),
          ...(model?.import_architecture === "calibrated-visual-moe-v1" ? ["среднее логитов", "Platt"] : []),
        ].join(" · ")
        : null,
      source: source.token ? source.url : null,
      supports_external_embeddings: supportsExternal,
      supports_epochs: true,
      supports_learning_rate: true,
      supports_pairwise_weight: kind === "import",
      supports_dropout: kind === "import",
      supports_played_weight: supportsSampleWeights,
      supports_unplayed_weight: supportsSampleWeights,
      supports_batch_size: kind === "import",
      supports_no_oof: kind === "import",
      metrics: model?.metrics ?? null,
      data: kind === "xy" ? [store.csvPath] : [
        join(settings.arenaDir, "arena-items.csv"),
        ...(reg?.objective === "direct_bce_bt" ? [join(settings.arenaDir, "arena-matches.csv")] : []),
        "Галереи default и streaming",
      ],
      output,
      trained_available: candidate !== null,
      candidate_revision: candidate,
      activates: false,
    };
    return json(
      { ...state, model_revision: model?.revision ?? "", info },
      start && state.status === "running" ? 202 : 200,
    );
  }

  for (
    const [path, kind] of [
      ["/api/training", "xy"],
      ["/api/training/import", "import"],
      ["/api/map/import/training", "import"],
    ] as const
  ) {
    router.get(path, (context) => training(context, kind));
    router.post(path, (context) => training(context, kind));
  }

  router.post("/api/models/reload", async ({ request }) => {
    requireJson(request);
    if (runtimeBusy) throw new HttpError(409, "Дождитесь завершения операции с рантаймом.");
    const models = await reload(["xy", "import"]);
    const metadata = await inference.info();
    return json({
      models,
      model_revision: metadata.xy?.revision ?? "",
      import_revision: metadata.import?.revision ?? "",
    });
  });

  async function activate({ request }: Context) {
    const { kind, expected_revision } = await readJson(request);
    if (kind !== "xy" && kind !== "import") {
      throw new HttpError(400, "Укажите kind: xy или import.");
    }
    if (expected_revision !== undefined && typeof expected_revision !== "string") {
      throw new HttpError(400, "Некорректная версия модели.");
    }
    if (runtimeBusy || trainingBusy || reloadBusy) {
      throw new HttpError(409, "Дождитесь завершения обучения или операции с рантаймом.");
    }
    runtimeBusy = true;
    try {
      await using cleanup = new AsyncDisposableStack();
      const prepared = await prepareTrained(cleanup, kind, undefined, expected_revision);
      if (!prepared) return json({ error: "Кандидат обновился — обновите страницу перед активацией" }, 409);
      const active = await promoteTrained(prepared);
      const metadata = await inference.info();
      return json({
        ok: true,
        kind,
        model_revision: metadata.xy?.revision ?? "",
        import_revision: metadata.import?.revision ?? "",
        activated_at: active.activated_at,
        import_mode: kind === "import" ? active.import_mode ?? "classification" : null,
        trained_at: active.trained_at,
      });
    } finally {
      runtimeBusy = false;
    }
  }
  router.post("/api/training/activate", activate);
  router.post("/api/models/activate", activate);

  router.post("/api/runtime/deploy-models", async ({ request }) => {
    requireJson(request);
    if (runtimeBusy || trainingBusy || reloadBusy) {
      throw new HttpError(
        409,
        "Другая операция с рантаймом или обучение ещё выполняется.",
      );
    }
    runtimeBusy = true;
    try {
      const [resolveProgram, resolveArgs] = pythonCommand([
        "monbooru-streaming/deploy_model.py",
        "--resolve-pair",
        settings.checkpoint,
        "--trained-checkpoint",
        trainingOutput(settings.checkpoint),
        "--import-checkpoint",
        settings.importCheckpoint,
        "--trained-import-checkpoint",
        trainingOutput(settings.importCheckpoint),
      ]);
      const resolved = JSON.parse(
        await command(
          resolveProgram,
          resolveArgs,
          "Не удалось проверить совместимость обученных чекпойнтов.",
          60_000,
        ),
      ) as {
        promote?: ModelKind[];
        architecture?: string | null;
        import_report_sha256?: string | null;
        warning?: string | null;
        error?: string;
      };
      if (resolved.error) {
        throw new HttpError(409, resolved.error);
      }
      await using cleanup = new AsyncDisposableStack();
      const prepared = new Map<ModelKind, Prepared>();
      for (const kind of resolved.promote ?? []) {
        const candidate = await prepareTrained(cleanup, kind, kind === "import" ? resolved.import_report_sha256 : null);
        if (!candidate) throw new HttpError(409, "Чекпойнт кандидата изменился.");
        const destinations = candidate.validation ? [candidate.active, settings.report] : [candidate.active];
        if (destinations.some(path => exists(path) && !Deno.statSync(path).isFile)) {
          throw new HttpError(422, "Не удалось подготовить путь для активации чекпойнта или отчёта.");
        }
        prepared.set(kind, candidate);
      }
      const deployXy = prepared.get("xy")?.candidatePath ?? settings.checkpoint;
      const deployImp = prepared.get("import")?.candidatePath ?? settings.importCheckpoint;
      await preflightDeployment(deployXy, deployImp, prepared.get("import")?.sha);
      const deployScriptArgs = [
        "monbooru-streaming/monctl.py",
        "deploy",
        "--checkpoint",
        deployXy,
        "--import-checkpoint",
        deployImp,
      ];
      const archBinary = scorerBinary(resolved.architecture);
      if (archBinary && exists(archBinary)) {
        deployScriptArgs.push("--scorer-binary", archBinary);
      }
      const [deployProgram, deployArgs] = pythonCommand(deployScriptArgs);
      const output = await command(
        deployProgram,
        deployArgs,
        "Не удалось загрузить модели на рантайм.",
        10 * 60_000,
      );
      const promoted: ModelKind[] = [];
      for (const [kind, candidate] of prepared) {
        await promoteTrained(candidate);
        promoted.push(kind);
      }
      const unchanged = output.includes("Release unchanged");
      const promotedLabels = promoted.map((kind) => kind === "xy" ? "X/Y" : "рекомендателя").join(" и ");
      const message = unchanged
        ? (promoted.length
          ? `Активированы чекпойнты (${promotedLabels}); на рантайме эта версия уже активна.`
          : "На рантайме уже активны актуальные модели.")
        : (promoted.length
          ? `Активированы и раскатаны модели (${promotedLabels}).`
          : "Модели раскатаны на рантайм.");
      return json({
        ok: true,
        promoted,
        unchanged,
        warning: resolved.warning ?? null,
        message,
      });
    } finally {
      runtimeBusy = false;
    }
  });

  router.post("/api/runtime/restart", async ({ request }) => {
    requireJson(request);
    if (runtimeBusy) {
      throw new HttpError(
        409,
        "Другая операция с рантаймом ещё выполняется.",
      );
    }
    runtimeBusy = true;
    try {
      const [program, args] = pythonCommand(["monbooru-streaming/monctl.py", "restart"]);
      await command(program, args, "Не удалось перезапустить рантайм.", 10 * 60_000);
      return json({ ok: true });
    } finally {
      runtimeBusy = false;
    }
  });
  return async () => {
    closed = true;
    const process = activeTraining;
    if (process) {
      try { process.kill("SIGTERM"); } catch { /* Already exited. */ }
      const timer = setTimeout(() => {
        try { process.kill("SIGKILL"); } catch { /* Already exited. */ }
      }, 3_000);
      try { await process.status; } finally { clearTimeout(timer); }
    }
    await Promise.all(Object.values(jobs).map(job => job.finished));
  };
}
