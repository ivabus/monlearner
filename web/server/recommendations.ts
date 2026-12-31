import { statSync } from "node:fs";
import { stat } from "node:fs/promises";
import { basename, dirname, extname, join } from "node:path";
import type { ExplainNeighbor, ExplainResult } from "../client/contracts.d.ts";
import { type ArenaStore, NORM_SIGMA_SPAN } from "./arena-storage.ts";
import {
  checksum,
  digest,
  HttpError,
  identity,
  IMAGE_QUERY,
  jpeg,
  json,
  object,
  readJson,
  type Router,
} from "./http.ts";
import { imagePhash, type ImageRow, type Monbooru, searchQuery, type Tag } from "./monbooru.ts";
import { activeXY, type ModelInfo, standaloneImport } from "./inference.ts";
import {
  type Candidate, candidate, captureSfw, guardedNdjson, guardSfwRoutes, importCategory, type Predictions, recommendationUpdates, routerSfw,
} from "./predict.ts";
import { registerReviewActivity, reviewRecommendation, reviewVisitId } from "./review-activity.ts";
import { assertSfwAllowed, isGeneralRating, SFW_QUERY, withSfwQuery } from "./sfw.ts";
import { csv, exists, type ImportOperation, type ImportReviews, type Ratings } from "./storage.ts";

const INBOX = {
  recommended: "true",
  uncertain: "maybe",
  rejected: "false",
} as const;
const DECISIONS = {
  reject: [false, false],
  import: [true, false],
  reject_train: [false, true],
  import_train: [true, true],
} as const;
const PAIRS = {
  reject: [0, 0],
  import: [1, 1],
  "keep-left": [1, 0],
  "keep-right": [0, 1],
} as const;
type Gallery = "default" | "streaming";
const TRAIN_IMPORT = "meta:train_import";
const IMPORT_METADATA = ["meta:train", TRAIN_IMPORT, "meta:validation"];
const NO_IMPORT_DECISION = "-meta:import -meta:no_import";
const UNREVIEWED_TRAIN_IMPORT = `${TRAIN_IMPORT} ${NO_IMPORT_DECISION}`;

function pendingTrainingSample(labels: Set<string>) {
  return labels.has(TRAIN_IMPORT) && !labels.has("meta:import") && !labels.has("meta:no_import");
}
const REVIEW_LANES = [
  { gallery: "streaming", sample: false },
  { gallery: "default", sample: true },
  { gallery: "streaming", sample: true },
] as const;

const REVIEW_PAGE_SIZE = 8;
type ReviewSort = "id" | "filesize" | "random" | "recommendation" | "rank";
const REVIEW_RANDOM_SEED = 42;

function validImportScore(value: unknown, mode?: ImageRow["import_score_mode"]): value is number {
  if (typeof value !== "number" || !Number.isFinite(value)) return false;
  if (mode === "classification") return value >= 0 && value <= 1;
  return (mode == null || mode === "regression") && value >= -10 && value <= 10;
}

function reviewCursors(before: string | null, sort: ReviewSort) {
  const values = before?.split(":") ?? ["*", "*", "*"];
  const valid = (value: string) => {
    if (sort === "recommendation" || sort === "rank") {
      const match = /^(none|-?\d+(?:\.\d{1,24})?(?:e[+-]?\d{1,3})?)~[1-9]\d{0,18}$/.exec(value);
      return match && (match[1] === "none" || validImportScore(Number(match[1])));
    }
    if (sort === "random") return /^p[1-9]\d{0,8}(?:~[1-9]\d{0,18})?$/.test(value);
    if (sort === "id") return /^[1-9]\d{0,18}$/.test(value);
    return /^(?:0|[1-9]\d{0,15})~[1-9]\d{0,18}$/.test(value);
  };
  if (values.length === 1 && valid(values[0])) return [values[0], "*", "*"];
  if (values.length !== REVIEW_LANES.length || values.some(value => value !== "*" && value !== "-" && !valid(value))) {
    throw new HttpError(400, "Проверьте позицию в ленте.");
  }
  return values;
}

function reviewKey(row: ImageRow, sort: ReviewSort) {
  // Rows without a hash still advance the search cursor, but cannot become cards.
  const id = row.md5 ? identity(row.id, row.md5).image_id : String(row.id);
  if (sort === "recommendation") {
    const score = row.import_score;
    if (score === null && row.recommended === null) return `none~${id}`;
    if (score === undefined) {
      throw new HttpError(502, "Для сортировки по баллу импорта обновите Monbooru до версии с sort=import_score.");
    }
    if (!validImportScore(score, row.import_score_mode) ||
      !Object.values(INBOX).some(value => value === row.recommended)) {
      throw new HttpError(502, "Monbooru вернул некорректный сохранённый прогноз импорта.");
    }
    return `${score}~${id}`;
  }
  if (sort === "rank") {
    const rank = row.rank;
    if (rank === null) return `none~${id}`;
    if (rank === undefined) {
      throw new HttpError(502, "Для сортировки по Rank обновите Monbooru до версии с sort=rank.");
    }
    if (!validImportScore(rank, "regression")) {
      throw new HttpError(502, "Monbooru вернул некорректный сохранённый Rank.");
    }
    return `${rank}~${id}`;
  }
  if (sort !== "filesize") return id;
  if (typeof row.file_size !== "number" || !Number.isSafeInteger(row.file_size) || row.file_size < 0) {
    throw new HttpError(502, "Monbooru не вернул размер файла для сортировки.");
  }
  return `${row.file_size}~${id}`;
}

function compareImportKeys(left: string, right: string, direction: number) {
  const [a, aId] = left.split("~"), [b, bId] = right.split("~");
  if ((a === "none") !== (b === "none")) return a === "none" ? 1 : -1;
  if (a !== "none" && Number(a) !== Number(b)) return direction * (Number(a) - Number(b));
  return compareReviewKeys(aId, bId, direction);
}

function compareReviewKeys(left: string, right: string, direction: number) {
  const lhs = left.split("~").map(value => BigInt(value));
  const rhs = right.split("~").map(value => BigInt(value));
  const index = lhs.findIndex((value, i) => value !== rhs[i]);
  return index === -1 ? 0 : direction * (lhs[index] < rhs[index] ? -1 : 1);
}

// Monbooru orders a seeded search by (db.RandomSortKey(id, seed), id).
// Reproduce its uint64 arithmetic even if the last card has since been deleted.
function randomKey(id: string) {
  const uint64 = (value: bigint) => BigInt.asUintN(64, value);
  let x = uint64(BigInt(id) * 0x9E3779B97F4A7C15n ^ BigInt(REVIEW_RANDOM_SEED) * 0xBF58476D1CE4E5B9n);
  x = uint64((x ^ (x >> 30n)) * 0xBF58476D1CE4E5B9n);
  x = uint64((x ^ (x >> 27n)) * 0x94D049BB133111EBn);
  return `${BigInt.asUintN(63, x ^ (x >> 31n))}~${id}`;
}

async function randomPage(
  cursor: string,
  limit: number,
  read: (page: number, size: number) => Promise<ImageRow[]>,
) {
  const [hint, last] = cursor.slice(1).split("~");
  const anchor = last && randomKey(last);
  // Only the ID is authoritative. The page hint usually puts us in the right
  // window, but reviews can shrink the inbox by several pages between calls.
  const size = 2 * limit;
  // Old pN cursors used a single batch per page.
  const legacyPage = !last && hint ? Number(hint) : 1;
  let page = last ? Number(hint) : Math.ceil(legacyPage / 2), low = 1, high = Infinity;
  let stride = 1;
  for (;;) {
    const rows = await read(page, size);
    const keys = rows.map(row => randomKey(reviewKey(row, "random")));
    if (keys.some((key, i) => i > 0 && compareReviewKeys(keys[i - 1], key, 1) >= 0)) {
      throw new HttpError(502, "Неожиданный порядок случайной ленты Monbooru.");
    }
    const start = anchor ? keys.findIndex(key => compareReviewKeys(key, anchor, 1) > 0)
      : (legacyPage - 1) % 2 * limit;
    if (anchor && page > low && (start === 0 || !rows.length)) {
      high = page;
      page = Math.max(low, page - stride);
      stride *= 2;
      continue;
    }
    if (start < 0 && rows.length === size) {
      if (page >= high || page >= 999_999_999) {
        throw new HttpError(409, "Состав случайной ленты изменился. Обновите ленту.");
      }
      low = page + 1;
      page = Number.isFinite(high) ? Math.floor((low + high) / 2) : Math.min(999_999_999, page + stride);
      stride *= 2;
      continue;
    }
    const results = start < 0 ? [] : rows.slice(start, start + limit);
    const more = results.length > 0 && (rows.length === size || start + results.length < rows.length);
    const next = more ? `p${page}~${reviewKey(results.at(-1)!, "random")}` : "-";
    return { results, next };
  }
}
type Decision = keyof typeof DECISIONS;
const STATE_FIELDS = [
  "training", "importing", "rejecting", "inbox", "default_exists", "default_importing", "default_rejecting",
] as const;
type ReviewState = Record<typeof STATE_FIELDS[number], boolean>;
const LEGACY_REVIEW_CONFLICT = "Теги или положение файла изменились. Проверьте карточку в Monbooru.";
const REVIEW_CHANGED = "Карточка изменилась. Проверьте её заново перед отправкой решения.";
const REVIEW_CLOSED = "Карточка уже вышла из входящих. Проверьте решение в Monbooru.";

function reviewState(input: unknown): ReviewState {
  const fields = object(input);
  if (Object.keys(fields).length !== STATE_FIELDS.length ||
    STATE_FIELDS.some((field) => typeof fields[field] !== "boolean")) {
    throw new HttpError(400, "Проверьте исходное состояние карточки.");
  }
  return Object.fromEntries(STATE_FIELDS.map((field) => [field, fields[field]])) as ReviewState;
}

function operationStates(initial: ReviewState, importing: boolean, train: boolean) {
  const copy = {
    default_exists: initial.default_exists || importing,
    default_importing: importing,
    default_rejecting: !importing && initial.default_exists,
  };
  const original = { importing, rejecting: !importing, training: train || initial.training };
  const first = { ...initial, ...(importing ? original : copy) };
  const second = { ...initial, ...original, ...copy };
  return [initial, first, second, { ...second, inbox: false }];
}

function reportMode(header: string[], rows: string[][], model: ModelInfo | null) {
  const modeIndex = header.indexOf("score_mode");
  if (modeIndex >= 0) {
    const modes = new Set(rows.map(row => row[modeIndex]).filter(Boolean));
    if (modes.size > 1) throw new Error("В отчёте смешаны разные шкалы оценок.");
    if (modes.has("regression")) return "regression";
    if (modes.has("classification")) return "classification";
  }
  const indexes = ["threshold", "uncertain_low", "uncertain_high", "import_score", "train_import_score"]
    .map(name => header.indexOf(name));
  const regression = model?.import_mode === "regression" || rows.some(row => indexes.some(index => {
    const value = Number(row[index]);
    return validImportScore(value) && (value < 0 || value > 1);
  }));
  return regression ? "regression" : "classification";
}

function reportThresholds(
  header: string[], rows: string[][], model: ModelInfo | null, regression: boolean,
) {
  const indexes = ["threshold", "uncertain_low", "uncertain_high"].map((name) => header.indexOf(name));
  if (indexes[0] < 0 || !rows.length) {
    return { threshold: model?.threshold ?? (regression ? 0 : 0.5), uncertainty: model?.uncertainty ?? null };
  }
  const [min, max] = regression ? [-10, 10] : [0, 1];
  const values = indexes.map((index) => rows[0][index] ?? "");
  const [cutoff, low, high] = values;
  const threshold = Number(cutoff);
  const uncertainty: [number, number] | null = low || high ? [Number(low), Number(high)] : null;
  if (!cutoff.trim() || !(threshold >= min && threshold <= max) ||
    (uncertainty && (!low.trim() || !high.trim() ||
      !(min <= uncertainty[0] && uncertainty[0] <= threshold && threshold <= uncertainty[1] && uncertainty[1] <= max))) ||
    rows.some((row) => indexes.some((index, i) => (row[index] ?? "") !== values[i]))) {
    throw new Error("Порог или границы в отчёте некорректны.");
  }
  return { threshold, uncertainty };
}

interface ArenaSignals {
  uncertaintyByMd5?: ReadonlyMap<string, number>;
  disagreementByMd5?: ReadonlyMap<string, number>;
}

function parseArenaSignals(contents: string): ArenaSignals {
  let rows: string[][];
  try {
    rows = csv(contents);
  } catch {
    // Cache an invalid CSV as empty until the report changes.
    return {};
  }
  const header = rows.shift();
  if (!header || new Set(header).size !== header.length) return {};
  const hash = header.indexOf("md5"), validation = header.indexOf("meta_validation");
  const std = header.indexOf("import_std"), mode = header.indexOf("score_mode");
  const score = header.indexOf("import_score"), target = header.indexOf("target_score");
  const rank = header.indexOf("rank"), rankStd = header.indexOf("rank_std");
  // Without a validation flag we cannot distinguish training examples from held-out rows.
  if (hash < 0 || validation < 0) return {};
  const uncertaintyByMd5 = new Map<string, number>(), disagreementByMd5 = new Map<string, number>();
  const excluded = new Set<string>();
  const numeric = (cell?: string) => cell?.trim() ? Number(cell) : NaN;
  for (const row of rows) {
    if (row.length !== header.length) continue;
    const md5 = row[hash].trim().toLowerCase();
    if (!/^[a-f0-9]{32}$/.test(md5)) continue;
    if (!/^(?:0|false)$/i.test(row[validation].trim())) {
      excluded.add(md5);
      uncertaintyByMd5.delete(md5);
      disagreementByMd5.delete(md5);
      continue;
    }
    if (excluded.has(md5)) continue;
    if (mode >= 0 && row[mode] !== "regression") continue;
    const rankValue = numeric(row[rank]);
    const hasRank = Number.isFinite(rankValue);
    const uncertainty = numeric(row[hasRank ? rankStd : std]);
    if (Number.isFinite(uncertainty) && uncertainty > 0) uncertaintyByMd5.set(md5, uncertainty);
    const disagreement = Math.abs((hasRank ? rankValue : numeric(row[score])) - numeric(row[target]));
    if (Number.isFinite(disagreement) && disagreement > 0) disagreementByMd5.set(md5, disagreement);
  }
  return uncertaintyByMd5.size || disagreementByMd5.size ? { uncertaintyByMd5, disagreementByMd5 } : {};
}

async function readReport(path: string, sha256: string | null, model: ModelInfo | null, override: boolean, sfw: boolean) {
  const contents = await Deno.readTextFile(path);
  if (sha256 && digest(contents, "sha256") !== sha256) throw new Error("Повреждён отчёт.");
  const [header, ...rows] = csv(contents);
  if (!["gallery", "image_id", "md5", "label", "import_score"].every(name => header?.includes(name))) throw new Error();
  const mode = reportMode(header, rows, override ? null : model);
  const matchingModel = !override && (model?.import_mode ?? "classification") === mode ? model : null;
  const limits = reportThresholds(header, rows, matchingModel, mode === "regression");
  const score = (value: string | undefined) => {
    const n = Number(value);
    return value?.trim() && validImportScore(n, mode) ? n : null;
  };
  const std = (value: string | undefined) => {
    const n = Number(value);
    return value?.trim() && Number.isFinite(n) && n >= 0 ? n : undefined;
  };
  const items = [];
  const modelScores = new Map<string, number>();
  const rankScores = new Map<string, number>();
  const hidden = new Set<string>();
  let total = 0, unlabelled = 0;
  for (const cells of rows) {
    const row = Object.fromEntries(header.map((name, i) => [name, cells[i] ?? ""]));
    if (sfw && !isGeneralRating({ rating: row.rating })) {
      if (row.rating !== undefined && row.md5) hidden.add(row.md5.toLowerCase());
      continue;
    }
    total++;
    if (!row.gallery || row.gallery.length > 256) continue;
    try {
      const id = identity(row.image_id, row.md5), fold = row.oof_fold || null;
      const unlabelledArena = row.label === "" && mode === "regression";
      if (!unlabelledArena && row.label !== "0" && row.label !== "1") continue;
      const final = score(row.train_import_score || (!fold ? row.import_score : ""));
      const finalRank = score(row.train_rank || (!fold ? row.rank : "")) ?? final;
      // Cache final scores even for Arena items without a binary label to review.
      if (mode === "regression" && final !== null && Number.isFinite(final)) modelScores.set(id.md5, final);
      if (mode === "regression" && finalRank !== null && Number.isFinite(finalRank)) rankScores.set(id.md5, finalRank);
      if (unlabelledArena) {
        unlabelled++;
        continue;
      }
      items.push({ ...id, gallery: row.gallery, fold, label: Number(row.label),
        oofStd: std(row.import_std), finalStd: std(row.train_import_std || (!fold ? row.import_std : "")),
        oof: fold ? score(row.import_score) : null, final });
    } catch { /* Skip a malformed identity, as for other invalid rows. */ }
  }
  return { mode, ...limits, total, skipped: total - items.length - unlabelled, items, hidden, modelScores, rankScores };
}

export function galleryName(value: unknown): Gallery {
  if (value !== "default" && value !== "streaming") {
    throw new HttpError(400, "Решения доступны для default и streaming.");
  }
  return value;
}

function tags(row: ImageRow) {
  return new Set(
    (row.tags ?? []).map(({ category, name }) => category ? `${category}:${name}` : name),
  );
}

function approvedCopy(row: ImageRow) {
  const labels = tags(row);
  return !row.is_missing && labels.has("meta:import") && labels.has("meta:streaming") && !labels.has("meta:no_import");
}

export function coordinates(tags: Tag[] = []) {
  const values = (category: string) =>
    new Set(
      tags.filter((tag) => tag.category === category)
        .map((tag) => tag.name.trim()).filter(Boolean).map(Number).filter((
          value,
        ) => Number.isFinite(value) && Math.abs(value) <= 10),
    );
  const x = values("style"), y = values("quality");
  return x.size === 1 && y.size === 1 ? { x: [...x][0], y: [...y][0] } : null;
}

type ReviewImage = ImageRow & {
  is_inbox?: boolean;
  import_threshold?: number | null;
  import_std?: number | null;
  rank_std?: number | null;
  canonical_path?: string;
  aliases?: string[];
  source?: string;
  url?: string;
  original_source?: string;
  sources?: { url?: string; site?: string; post_id?: string | number; original?: string }[];
};
export interface Labelled extends Candidate {
  label: number;
  gallery: Gallery;
  phash?: string;
}

const SELECTORS: [Gallery, string, number][] = [
  ["default", "meta:no_import", 0],
  ["default", "meta:import -meta:no_import", 1],
  ["streaming", "meta:no_import", 0],
  ["streaming", "meta:import -meta:no_import", 1],
];

export class Recommendations {
  private original = new WeakMap<
    object,
    Map<string, Promise<Awaited<ReturnType<Monbooru["original"]>>>>
  >();
  // Follow the existing small verified-original cache, not a second ID cache.
  // A new source or re-fetched original cannot hit a stale preview. Keep only
  // completed conversions so cancelling a prefetch cannot poison a visible card.
  private previews = new WeakMap<Awaited<ReturnType<Monbooru["original"]>>, Uint8Array<ArrayBuffer>>();
  private edits: Promise<unknown> = Promise.resolve();
  private parsedReport?: { key: string; data: ReturnType<typeof readReport> };
  private arenaReport?: { key: string; data: Promise<ArenaSignals> };
  private reportOverrides = new Map<string, Map<string, number>>();
  private labels?: { at: number; config: object; sfw: boolean; rows: Promise<Labelled[]> };

  constructor(
    readonly source: () => Monbooru,
    readonly models: Predictions,
    private reviews: ImportReviews,
    private reportPath: string,
    private importCheckpoint: string,
    private reportOverride: boolean,
    private readonly isSfw: () => boolean = () => false,
    private readonly ratings?: Ratings,
    private readonly arena?: ArenaStore,
    private readonly features: { disableSimilarity?: boolean } = {},
  ) {}

  private async arenaModel() {
    const { worker } = this.models;
    try {
      return (worker.cachedInfo() ?? await worker.info()).import;
    } catch {
      return null;
    }
  }

  async getThresholdElo() {
    return this.thresholdElo(await this.arenaModel());
  }

  private thresholdElo(model: ModelInfo | null) {
    if (model?.import_mode !== "regression" || !model.elo_scale) return undefined;
    const { center, std, sigma_span = NORM_SIGMA_SPAN } = model.elo_scale;
    const threshold = model.threshold ?? 0;
    if (!Number.isFinite(center) || !Number.isFinite(std) || std <= 0 ||
      !Number.isFinite(sigma_span) || sigma_span <= 0 || !validImportScore(threshold, "regression")) return undefined;
    const elo = center + std * sigma_span * Math.atanh(threshold / 10);
    return Number.isFinite(elo) ? elo : undefined;
  }

  async getModelScoreMap(): Promise<ReadonlyMap<string, number>> {
    const sfw = this.isSfw();
    const model = await this.arenaModel();
    if (model?.import_mode !== "regression") return new Map();
    try {
      const report = await this.reportData(model, this.scope(model), sfw);
      return this.isSfw() === sfw ? report.modelScores : new Map();
    } catch {
      return new Map();
    }
  }

  async getRankScoreMap(): Promise<ReadonlyMap<string, number>> {
    const sfw = this.isSfw();
    const model = await this.arenaModel();
    if (model?.import_mode !== "regression") return new Map();
    try {
      const report = await this.reportData(model, this.scope(model), sfw);
      if (this.isSfw() !== sfw) return new Map();
      return report.rankScores;
    } catch {
      return new Map();
    }
  }

  async getArenaSignals(): Promise<ArenaSignals> {
    const model = await this.arenaModel();
    if (model?.import_mode !== "regression") return {};
    try {
      const { path, sha256 } = this.resolveReport(model);
      const info = await stat(path, { bigint: true });
      if (!info.isFile() || !info.size) {
        this.arenaReport = undefined;
        return {};
      }
      const key = JSON.stringify([
        path,
        `${info.dev}:${info.ino}:${info.mtimeNs}:${info.ctimeNs}:${info.size}`,
        sha256,
        model.revision,
      ]);
      if (this.arenaReport?.key !== key) {
        const data = Deno.readTextFile(path).then((contents) =>
          sha256 && digest(contents, "sha256") !== sha256 ? {} : parseArenaSignals(contents)
        );
        this.arenaReport = { key, data };
        void data.catch(() => {
          if (this.arenaReport?.data === data) this.arenaReport = undefined;
        });
      }
      return await this.arenaReport.data;
    } catch {
      this.arenaReport = undefined;
      return {};
    }
  }

  async trainingImages(query = "", refresh = false, reuseSnapshot = false, sfw = this.isSfw()) {
    const source = this.source();
    if (
      !query && !refresh && this.labels?.config === source.config && this.labels.sfw === sfw &&
      (reuseSnapshot || Date.now() - this.labels.at < 60_000)
    ) return await this.labels.rows;
    const fetch = async () => {
      const groups = await Promise.all(
        SELECTORS.map(async ([gallery, filter, label]) => {
          const rows: Labelled[] = [];
          for await (
            const row of source.scan(
              gallery,
              searchQuery(withSfwQuery(query, sfw), `${IMAGE_QUERY} ${filter}`),
            )
          ) {
            if (row.is_missing || !row.md5 || (sfw && !isGeneralRating(row))) continue;
            const { md5 } = identity(row.id, row.md5);
            if (!/^[a-f0-9]{64}$/i.test(row.sha256 ?? "")) {
              throw new HttpError(
                502,
                "В ответе monbooru отсутствует SHA-256.",
              );
            }
            rows.push({
              ...candidate(row, md5),
              gallery,
              label,
              phash: imagePhash(row),
            });
          }
          return rows;
        }),
      );
      const byHash = new Map<string, Labelled>();
      for (const row of groups.flat()) {
        if (!byHash.has(row.md5)) byHash.set(row.md5, row);
      }
      return [...byHash.values()];
    };
    const rows = fetch();
    if (!query) {
      this.labels = { at: Date.now(), config: source.config, sfw, rows };
      void rows.catch(() => {
        if (this.labels?.rows === rows) this.labels = undefined;
      });
    }
    return await rows;
  }

  file(source: Monbooru, gallery: string, id: string, md5: string) {
    if (gallery !== "streaming") return source.original(md5, gallery, id);
    let cache = this.original.get(source.config);
    if (!cache) {
      cache = new Map();
      this.original.set(source.config, cache);
    }
    const key = `${id}:${md5}`;
    const saved = cache.get(key);
    if (saved) return saved;
    const pending = source.original(md5, gallery, id);
    if (cache.size >= 16) cache.delete(cache.keys().next().value!);
    cache.set(key, pending);
    void pending.then(({ bytes }) => {
      if (bytes.length > 4 * 1024 * 1024 && cache.get(key) === pending) {
        cache.delete(key);
      }
    })
      .catch(() => {
        if (cache.get(key) === pending) cache.delete(key);
      });
    return pending;
  }

  private evictStreaming(source: Monbooru, id: string, md5: string) {
    const cache = this.original.get(source.config);
    const key = `${id}:${md5}`;
    const pending = cache?.get(key);
    cache?.delete(key);
    void pending?.then(file => this.previews.delete(file), () => {});
  }

  private async reportModel() {
    const cached = this.models.worker.cachedInfo();
    if (cached || !exists(this.importCheckpoint)) return cached?.import ?? null;
    return (await this.models.worker.info().catch(() => null))?.import ?? null;
  }

  private resolveReport(model: ModelInfo | null) {
    const checksum = model?.validation_report_sha256;
    const sha256 = !this.reportOverride && checksum && /^[a-f0-9]{64}$/.test(checksum) ? checksum : null;
    const path = sha256 ? join(dirname(this.importCheckpoint), ".import-reports", `${sha256}.csv`) : this.reportPath;
    return { path, sha256 };
  }

  private scope(model: ModelInfo | null) {
    try {
      const { path, sha256 } = this.resolveReport(model);
      const stat = statSync(path, { bigint: true });
      return {
        id: sha256
          ? `${this.source().url}|${this.importCheckpoint}|${sha256}`
          : `${this.source().url}|${path}|${stat.mtimeNs}|${stat.size}`,
        version: `${stat.dev}:${stat.ino}:${stat.mtimeNs}:${stat.ctimeNs}:${stat.size}`,
        modified: stat.mtime.toISOString(),
        path,
        sha256,
      };
    } catch (error) {
      if ((error as { code?: string }).code === "ENOENT") {
        throw new HttpError(
          404,
          "Отчёт не найден. Запустите train-import или укажите CSV через --import-report.",
        );
      }
      throw error;
    }
  }

  private reportData(model: ModelInfo | null, scope: ReturnType<Recommendations["scope"]>, sfw: boolean) {
    const key = JSON.stringify([scope.path, scope.version, scope.sha256, model?.revision, sfw]);
    if (this.parsedReport?.key !== key) {
      const data = readReport(scope.path, scope.sha256, model, this.reportOverride, sfw);
      this.parsedReport = { key, data };
      void data.catch(() => { if (this.parsedReport?.data === data) this.parsedReport = undefined; });
    }
    return this.parsedReport.data;
  }

  private saveReview(scope: string, galleries: string[], md5: string, label: number) {
    this.reviews.review(scope, galleries, md5, label);
    const overrides = this.reportOverrides.get(scope);
    if (!overrides) return;
    for (const gallery of galleries) overrides.delete(`${gallery}:${md5}`);
    if (!overrides.size) this.reportOverrides.delete(scope);
  }

  private async report() {
    const model = (await this.models.worker.info()).import;
    const scope = this.scope(model);
    const labels = this.reviews.reviews(scope.id);
    for (const [key, label] of this.reportOverrides.get(scope.id) ?? []) {
      labels.set(key, label);
    }
    const sources = {
      oof: { scored: 0, errors: [] as ReportError[] },
      final: { scored: 0, errors: [] as ReportError[] },
    };
    const sfw = this.isSfw();
    const arenaItems = this.arena?.readItems();
    const arenaByMd5 = arenaItems && new Map(arenaItems.map(item => [item.md5, item]));
    const thresholdElo = this.thresholdElo(model) ?? 1500;
    try {
      const { mode, threshold, uncertainty, total, skipped, items } = await this.reportData(model, scope, sfw);
      for (const row of items) {
        const a = arenaByMd5?.get(row.md5);
        if (sfw && a && a.rating !== "general") continue;
        const label = labels.get(`${row.gallery}:${row.md5}`) ?? labels.get(`:${row.md5}`) ?? row.label;
        for (const name of ["oof", "final"] as const) {
          const score = row[name];
          if (score === null) continue;
          const bucket = sources[name], predicted = Number(score >= threshold);
          bucket.scored++;
          if (label !== predicted) {
            bucket.errors.push({
              image_id: row.image_id,
              md5: row.md5,
              gallery: row.gallery,
              label,
              predicted,
              fold: row.fold,
              score,
              std: name === "oof" ? row.oofStd : row.finalStd,
              distance: Math.abs(score - threshold),
              uncertain: !!uncertainty && uncertainty[0] <= score &&
                score <= uncertainty[1],
              ...(a && {
                arena_elo: a.elo,
                arena_matches: a.matches,
                arena_wins: a.wins,
                arena_losses: a.losses,
                arena_draws: a.draws,
                arena_conflict: a.matches > 0 && (
                  (label === 0 && predicted === 1 && a.elo >= thresholdElo + 50) ||
                  (label === 1 && predicted === 0 && a.elo <= thresholdElo - 50)
                ),
              }),
            });
          }
        }
      }
      for (const { errors } of Object.values(sources)) {
        errors.sort((a, b) =>
          b.distance - a.distance || a.gallery.localeCompare(b.gallery) ||
          (BigInt(a.image_id) > BigInt(b.image_id)
            ? 1
            : BigInt(a.image_id) < BigInt(b.image_id)
            ? -1
            : a.md5.localeCompare(b.md5))
        );
      }
      return {
        mode,
        threshold,
        uncertainty,
        sources,
        total,
        skipped,
        modified: scope.modified,
        filename: scope.sha256 ? basename(this.reportPath) : basename(scope.path),
      };
    } catch {
      throw new HttpError(
        422,
        "Не удалось прочитать отчёт train-import. Проверьте CSV.",
      );
    }
  }

  private async image(
    source: Monbooru,
    gallery: Gallery,
    id: string,
    md5: string,
  ) {
    const response = await source.open(`images/${id}`, gallery).catch(error => {
      if (gallery === "streaming" && error instanceof HttpError && error.status === 404) {
        this.evictStreaming(source, id, md5);
      }
      throw error;
    });
    const row = await response.json() as ReviewImage;
    const actual = identity(row.id, row.md5);
    if (actual.md5 !== md5 || actual.image_id !== id) {
      if (gallery === "streaming") this.evictStreaming(source, id, md5);
      throw new HttpError(409, "Файл в галерее изменился. Обновите страницу.");
    }
    return { ...row, gallery };
  }

  private async hiddenInReport() {
    // A review can exist before the first validation report is written.
    const model = await this.reportModel();
    try {
      const report = await this.reportData(model, this.scope(model), true);
      return report.hidden;
    } catch (error) {
      if (!(error instanceof HttpError && error.status === 404)) throw error;
      return new Set<string>();
    }
  }

  private async checkReport(md5: string) {
    assertSfwAllowed(!(await this.hiddenInReport()).has(md5), true);
  }

  private async visibleImage(source: Monbooru, gallery: Gallery, id: string, md5: string) {
    if (this.isSfw()) await this.checkReport(md5);
    const row = await this.image(source, gallery, id, md5);
    assertSfwAllowed(isGeneralRating(row), this.isSfw());
    return row;
  }

  private async images(
    source: Monbooru,
    gallery: Gallery,
    id: string,
    md5: string,
    expectedHash?: string,
    sfw = false,
  ) {
    const readImage = async () => {
      const image = await this.image(source, gallery, id, md5);
      assertSfwAllowed(!image.is_missing && isGeneralRating(image), sfw);
      return image;
    };
    // For a displayed feed card the SHA is already known. Read both live states
    // concurrently, but never use the speculative copy for a different original.
    if (gallery === "streaming" && expectedHash !== undefined) {
      if (!/^[a-f0-9]{64}$/.test(expectedHash)) throw new HttpError(400, "Проверьте SHA-256 карточки.");
      const [image, copy] = await Promise.all([
        readImage(), this.defaultCopy(source, expectedHash),
      ]);
      if (image.sha256?.toLowerCase() !== expectedHash) {
        this.evictStreaming(source, id, md5);
        throw new HttpError(409, "Оригинал изменился. Обновите карточку.");
      }
      return { image, copy };
    }
    const image = await readImage();
    const copy = gallery === "streaming" ? await this.defaultCopy(source, image.sha256) : undefined;
    return { image, copy };
  }

  private async defaultCopy(source: Monbooru, sha256: string | undefined) {
    if (!/^[a-f0-9]{64}$/i.test(sha256 ?? "")) {
      throw new HttpError(502, "Monbooru вернул некорректный SHA-256.");
    }
    // A hidden copy still counts for transfers and guarded deletion.
    const { results: [copy] } = await source.search(
      "default",
      `hash:${sha256}`,
      { limit: 1 },
      false, undefined, true,
    );
    if (copy && copy.sha256 !== sha256) {
      throw new HttpError(502, "Monbooru вернул другой файл в default.");
    }
    return copy;
  }

  private state(image: ReviewImage, copy?: ImageRow): ReviewState {
    const original = tags(image), copied = copy ? tags(copy) : new Set();
    return {
      training: original.has("meta:train"),
      importing: original.has("meta:import"),
      rejecting: original.has("meta:no_import"),
      inbox: !!image.is_inbox,
      default_exists: !!copy,
      default_importing: copied.has("meta:import"),
      default_rejecting: copied.has("meta:no_import"),
    };
  }

  private async setLabel(
    source: Monbooru,
    gallery: Gallery,
    image: ImageRow,
    importing: boolean,
    train: boolean,
    checkSfw: () => void,
    copied = false,
    carry: readonly string[] = [],
  ) {
    const { image_id } = identity(image.id, image.md5);
    const present = tags(image);
    const desired = importing ? "meta:import" : "meta:no_import",
      opposite = importing ? "meta:no_import" : "meta:import";
    const add = [...new Set([
      desired,
      ...(train ? ["meta:train"] : []),
      ...(copied ? ["meta:streaming"] : []),
      ...carry,
    ])].filter((tag) => !present.has(tag));
    for (
      const [method, changes] of [["POST", add], [
        "DELETE",
        present.has(opposite) ? [opposite] : [],
      ]] as const
    ) {
      if (!changes.length) continue;
      checkSfw();
      const response = await source.open(
        `images/${image_id}/tags`,
        gallery,
        {},
        {
          method,
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ tags: changes, via: "monlearner" }),
        },
      );
      const result = await response.json();
      const applied = tags({
        id: image_id,
        tags: Array.isArray(result) ? result : result.tags,
      });
      if (changes.some((tag) => applied.has(tag) !== (method === "POST"))) {
        throw new HttpError(502, "Monbooru не подтвердил изменение тегов.");
      }
    }
  }

  private async copy(
    source: Monbooru,
    image: ReviewImage,
    id: string,
    md5: string,
    train: boolean,
    checkSfw: () => void,
  ) {
    checkSfw();
    if (await source.supportsVerifiedTransfer()) {
      let saved: ReviewImage;
      const deadline = Date.now() + 15_000;
      for (;;) {
        checkSfw();
        try {
          saved = await (await source.open(`images/${id}/transfer-copy`, "streaming", {}, {
            method: "POST", headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ target: "default", sha256: image.sha256, md5 }),
          })).json();
          break;
        } catch (error) {
          if (!(error instanceof HttpError && error.code === "transfer_busy") || Date.now() >= deadline) throw error;
          await new Promise(resolve => setTimeout(resolve, 500));
        }
      }
      if (saved.md5 !== md5 || saved.sha256 !== image.sha256 || saved.is_missing || tags(saved).has("meta:no_import")) {
        throw new HttpError(409, "Monbooru не подтвердил копию в default.");
      }
      await this.setLabel(source, "default", saved, true, train, checkSfw, true,
        IMPORT_METADATA.filter(tag => tags(image).has(tag)));
      return;
    }
    checkSfw();
    const original = await this.file(source, "streaming", id, md5);
    if (digest(original.bytes, "sha256") !== image.sha256) {
      this.evictStreaming(source, id, md5);
      throw new HttpError(409, "Оригинал изменился. Обновите отчёт.");
    }
    const tagSet = tags(image);
    if (train) tagSet.add("meta:train");
    tagSet.delete("meta:no_import");
    tagSet.add("meta:streaming");
    tagSet.add("meta:import");
    const form = new FormData();
    form.set("client_tags", JSON.stringify([...tagSet].sort()));
    form.set("via", "monlearner");
    const main = image.sources?.find((row) => row.url === image.url) ??
      image.sources?.[0];
    for (
      const [key, value] of Object.entries({
        source: main?.site ?? image.source,
        url: main?.url ?? image.url,
        post_id: main?.post_id,
        original: main?.original ?? image.original_source,
      })
    ) {
      if (value) form.set(key, String(value));
    }
    const suffix = extname(image.canonical_path ?? "");
    form.set(
      "file",
      new Blob([original.bytes]),
      "image" + (/^\.[a-z0-9]{1,10}$/i.test(suffix) ? suffix : ""),
    );
    checkSfw();
    const result = await (await source.open("images", "default", {}, {
      method: "POST",
      body: form,
    })).json();
    const saved = result.image ?? result, applied = tags(saved);
    if (
      saved.sha256 !== image.sha256 || !applied.has("meta:streaming") ||
      !applied.has("meta:import") || IMPORT_METADATA.some(tag => tagSet.has(tag) && !applied.has(tag))
    ) {
      throw new HttpError(502, "Monbooru не подтвердил копию в default.");
    }
  }

  private serialized<T>(work: () => Promise<T>) {
    const promise = this.edits.then(work, work);
    this.edits = promise.catch(() => {});
    return promise;
  }

  private readonly operationOwner = crypto.randomUUID();
  private operationSfwVersion = () => 0;
  private operationTimer?: ReturnType<typeof setInterval>;
  private operationDrain?: Promise<void>;
  private closing = false;

  startOperations() {
    this.operationTimer = setInterval(() => this.wakeOperations(), 3000);
    this.wakeOperations();
  }

  async close() {
    this.closing = true;
    clearInterval(this.operationTimer);
    await this.operationDrain;
  }

  private wakeOperations() {
    if (this.closing || this.operationDrain) return;
    this.operationDrain = this.processOperations().catch((error) => {
      console.error("Очередь решений об импорте", error);
    }).finally(() => {
      this.operationDrain = undefined;
    });
  }

  private async processOperations() {
    while (!this.closing) {
      const source = this.source();
      if (!source.config.token) return;
      const job = this.reviews.claim(source.url, this.operationOwner);
      if (!job) return;
      const heartbeat = setInterval(() => {
        try {
          this.reviews.renew(job.id, this.operationOwner);
        } catch (error) {
          console.error("Продление операции импорта", error);
        }
      }, 5000);
      try {
        await this.serialized(() => this.applyOperation(source, job));
        this.reviews.finishOperation(job.id, this.operationOwner, null);
      } catch (error) {
        if (!(error instanceof HttpError)) console.error("Операция импорта", error);
        this.reviews.finishOperation(
          job.id,
          this.operationOwner,
          error instanceof HttpError ? error.message : "Не удалось применить решение.",
        );
      } finally {
        clearInterval(heartbeat);
        this.labels = undefined;
      }
    }
  }

  private async applyOperation(source: Monbooru, job: ImportOperation) {
    const { checkSfw } = captureSfw(this.isSfw, this.operationSfwVersion);
    const { image_id: id, md5 } = job;
    const [importing, train] = DECISIONS[job.decision as Decision];
    const initial = reviewState(job.expected);
    const states = operationStates(initial, importing, train);
    const progress = (step: number) => {
      if (!this.reviews.advanceOperation(job.id, this.operationOwner, step)) {
        throw new HttpError(409, "Операция уже обрабатывается другим процессом.");
      }
    };
    const verify = (observed: ReviewState, before: ReviewState, after: ReviewState) => {
      if (STATE_FIELDS.some((field) => observed[field] !== before[field] && observed[field] !== after[field])) {
        throw new HttpError(409, REVIEW_CHANGED);
      }
    };
    const keptFiles = "Копия в default проверена, но Monbooru оставил изменившиеся файлы в streaming. Нужна ручная проверка.";
    if (importing && job.step === 5) throw new HttpError(409, keptFiles);
    let firstStep = Math.max(0, job.step);
    if (job.step < 0) {
      const { image, copy } = await this.images(source, "streaming", id, md5);
      const observed = this.state(image, copy);
      if (observed.inbox || (!initial.inbox && pendingTrainingSample(tags(image)))) {
        verify(observed, initial, initial);
      } else {
        if (
          STATE_FIELDS.some((field) => observed[field] !== states[3][field]) ||
          (importing && (!copy || copy.is_missing || !tags(copy).has("meta:streaming")))
        ) {
          throw new HttpError(409, REVIEW_CLOSED);
        }
        // A stale request for an already closed card is a no-op, not a new deletion.
        firstStep = importing ? 4 : 3;
      }
      progress(firstStep);
    }
    for (let step = firstStep; step < 3; step++) {
      const image = await this.image(source, "streaming", id, md5).catch(async (error) => {
        if (step !== 2 || !importing || !(error instanceof HttpError) || error.status !== 404) throw error;
        // Streaming cleanup can remove a successfully copied image before the inbox is closed.
        await this.verifyImportedCopy(source, md5);
        return null;
      });
      if (!image) {
        progress(step + 1);
        break;
      }
      const copy = await this.defaultCopy(source, image.sha256);
      verify(this.state(image, copy), states[step], states[step + 1]);
      progress(step);
      if (step === 2) {
        await this.closeInbox(source, image, id, importing, checkSfw);
      } else if (step === (importing ? 0 : 1)) {
        await this.setLabel(source, "streaming", image, importing, train, checkSfw);
      } else if (copy) {
        await this.setLabel(source, "default", copy, importing, importing && train, checkSfw, importing,
          importing ? IMPORT_METADATA.filter(tag => tags(image).has(tag)) : []);
      } else if (importing) {
        await this.copy(source, image, id, md5, train, checkSfw);
      }
      progress(step + 1);
    }
    if (importing && firstStep < 4) {
      await this.finalizeStreamingImport(source, id, md5, {
        checkSfw,
        training: states[3].training,
        requireTrainImport: !initial.inbox,
        verifyState: (observed) => verify(observed, states[3], states[3]),
        onProgress: progress,
      });
    }
    if (job.report) {
      const galleries = states[3].default_exists ? ["streaming", "default"] : ["streaming"];
      this.saveReview(job.report, galleries, md5, Number(importing));
    }
  }

  private async finalizeStreamingImport(
    source: Monbooru,
    id: string,
    md5: string,
    options: {
      checkSfw: () => void;
      training: boolean;
      requireTrainImport: boolean;
      verifyState?: (observed: ReviewState) => void;
      onProgress?: (step: number) => void;
    },
  ) {
    const keptFiles =
      "Копия в default проверена, но Monbooru оставил изменившиеся файлы в streaming. Нужна ручная проверка.";
    const image = await this.image(source, "streaming", id, md5).catch((error) => {
      if (error instanceof HttpError && error.status === 404) return null;
      throw error;
    });
    const copy = await this.verifyImportedCopy(source, md5);
    if (image) {
      options.verifyState?.(this.state(image, copy));
      if (image.sha256 !== copy.sha256) throw new HttpError(409, "SHA-256 копии в default не совпадает.");
    }
    const copyID = identity(copy.id, copy.md5).image_id;
    const destination = await this.image(source, "default", copyID, md5);
    // The detail response can already contain a newer decision than the search hit.
    if (!approvedCopy(destination)) throw new HttpError(409, REVIEW_CHANGED);
    if (!destination.sha256 || destination.sha256 !== copy.sha256 || !/^[a-f0-9]{64}$/.test(destination.sha256)) {
      throw new HttpError(409, "Не удалось подтвердить оригинал в default.");
    }
    const originalTags = image ? tags(image) : new Set<string>();
    const carry = IMPORT_METADATA.filter(tag => originalTags.has(tag));
    if (image) {
      // A retry can resume after the copy step of an older version which omitted these labels.
      await this.setLabel(source, "default", destination, true, options.training, options.checkSfw, true, carry);
    } else if ((options.training && !tags(destination).has("meta:train")) ||
      (options.requireTrainImport && !tags(destination).has(TRAIN_IMPORT))) {
      throw new HttpError(409, "В default отсутствуют обучающие метки; перенос не подтверждён.");
    }
    if (image) {
      const paths = new Set([image.canonical_path, ...image.aliases ?? []].filter(Boolean));
      if (!image.canonical_path || !destination.canonical_path ||
        [destination.canonical_path, ...destination.aliases ?? []].some(path => paths.has(path))) {
        throw new HttpError(409, "Не удалось подтвердить, что у галерей разные файлы.");
      }
    }
    let verified: boolean;
    if (await source.supportsVerifiedTransfer()) {
      const proof = await (await source.open(`images/${copyID}/verify-file`, "default", {
        md5, sha256: destination.sha256,
      }, { cache: "no-store" })).json();
      verified = proof.verified === true && proof.gallery === "default" && proof.id === copyID &&
        proof.md5 === md5 && proof.sha256 === destination.sha256;
    } else {
      // Only verify the approved destination. Never put these bytes in the display cache.
      const original = await source.original(md5, "default", copyID, undefined, true);
      verified = digest(original.bytes, "sha256") === destination.sha256;
    }
    if (!verified) {
      throw new HttpError(409, "Оригинал в default не прошёл проверку SHA-256.");
    }
    if (image) {
      // Verification can take seconds. Never repair a changed decision during cleanup.
      const latest = await this.image(source, "default", copyID, md5);
      const labels = tags(latest);
      if (!approvedCopy(latest) || latest.sha256 !== destination.sha256 ||
        latest.canonical_path !== destination.canonical_path || carry.some(tag => !labels.has(tag)) ||
        (options.training && !labels.has("meta:train"))) {
        throw new HttpError(409, REVIEW_CHANGED);
      }
      options.onProgress?.(3);
      options.checkSfw();
      try {
        const response = await source.open(`images/${id}/guarded`, "streaming", {}, {
          method: "DELETE",
          headers: { "Content-Type": "application/json" },
          // This API treats tag_name as a protected tag, not a required tag.
          body: JSON.stringify({ sha256: destination.sha256, tag_category: "meta", tag_name: "no_import" }),
        });
        if (response.status === 200) {
          if (Number((await response.json()).kept_changed_files) > 0) {
            options.onProgress?.(5);
            throw new HttpError(409, keptFiles);
          }
        } else if (response.status !== 204) {
          await response.body?.cancel();
          throw new HttpError(502, "Неожиданный ответ на защищённое удаление из streaming.");
        }
      } catch (error) {
        if (!(error instanceof HttpError && error.status === 404)) throw error;
      } finally {
        this.evictStreaming(source, id, md5);
      }
      // A concurrent cleanup may have completed it, but an unsupported DELETE is not success.
      const stillThere = await this.image(source, "streaming", id, md5).catch(problem => {
        if (problem instanceof HttpError && problem.status === 404) return null;
        throw problem;
      });
      if (stillThere) throw new HttpError(409, "Monbooru не подтвердил защищённое удаление из streaming.");
    }
    options.onProgress?.(4);
  }

  private async verifyImportedCopy(source: Monbooru, md5: string) {
    const { results } = await source.search("default", `md5:${md5}`, { limit: 2 }, false, undefined, true);
    const [copy] = results;
    if (results.length === 1 && copy.md5?.toLowerCase() === md5 && approvedCopy(copy)) return copy;
    throw new HttpError(409, "Файл исчез из streaming. Подтверждённая копия в default недоступна.");
  }

  private async closeInbox(source: Monbooru, image: ReviewImage, id: string, importing: boolean, checkSfw: () => void) {
    if (!image.is_inbox) return;
    checkSfw();
    try {
      const response = await source.open(`images/${id}`, "streaming", {}, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: '{"is_inbox":false}',
      });
      await response.body?.cancel();
    } catch (error) {
      if (!(importing && error instanceof HttpError && error.status === 404)) throw error;
    }
  }

  private async decide(
    gallery: Gallery,
    id: string,
    md5: string,
    decision: Decision,
    expected: unknown,
    trainingSample: boolean,
    checkSfw: () => void,
    sfw: boolean,
  ) {
    const [importing, train] = DECISIONS[decision];
    const source = this.source();
    const { image, copy } = await this.images(source, gallery, id, md5, undefined, sfw);
    checkSfw();
    if (copy) assertSfwAllowed(!copy.is_missing && isGeneralRating(copy), sfw);
    if (trainingSample && !pendingTrainingSample(tags(image))) {
      throw new HttpError(409, "Карточка уже разобрана или у неё больше нет метки meta:train_import.");
    }
    const state = this.state(image, copy);
    if (expected != null) {
      const fields = object(expected);
      if (
        Object.keys(fields).length !== Object.keys(state).length ||
        Object.entries(state).some(([key, value]) => value !== fields[key])
      ) {
        throw new HttpError(
          409,
          "Теги или положение файла изменились. Проверьте обновлённую карточку.",
        );
      }
    }
    if (gallery === "default") {
      await this.setLabel(source, gallery, image, importing, train, checkSfw);
      return [gallery];
    }
    if (importing) {
      await this.setLabel(source, gallery, image, true, train, checkSfw);
      if (copy) await this.setLabel(source, "default", copy, true, train, checkSfw, true,
        IMPORT_METADATA.filter(tag => tags(image).has(tag)));
      else await this.copy(source, image, id, md5, train, checkSfw);
    } else {
      if (copy) await this.setLabel(source, "default", copy, false, false, checkSfw);
      await this.setLabel(source, gallery, image, false, train, checkSfw);
    }
    await this.closeInbox(source, image, id, importing, checkSfw);
    if (importing) {
      await this.finalizeStreamingImport(source, id, md5, {
        checkSfw,
        training: state.training || train,
        requireTrainImport: !state.inbox && trainingSample,
      });
    }
    return importing || copy ? [gallery, "default"] : [gallery];
  }

  private async *inboxUpdates(
    sfw: boolean,
    checkSfw: () => void,
    ids: string[],
    rows?: ReviewImage[],
    batchSize = 1,
    signal?: AbortSignal,
    gallery: Gallery = "streaming",
    detailed = false,
  ) {
    const source = this.source(), selected = new Set(ids);
    checkSfw();
    const query = `( ${ids.map((id) => `id:${id}`).join(" OR ")} )`;
    const buckets = await Promise.all(Object.entries(INBOX).map(async ([category, value]) => {
      try {
        const { results } = await source.search(gallery, withSfwQuery(`${query} AND recommended:${value}`, sfw),
          { sort: "id", limit: ids.length, include_total: "false" }, false, signal);
        return results.filter(row => selected.has(String(row.id)) && (!sfw || isGeneralRating(row)))
          .map(row => ({ row, category }));
      } catch (error) {
        if (error instanceof HttpError) return [];
        throw error;
      }
    }));
    checkSfw();
    const saved = new Map(buckets.flat().map(({ row, category }) => [String(row.id), { row, category }]));
    const matches = Object.fromEntries([...saved].map(([id, item]) => [id, item.category]));
    if (Object.keys(matches).length) {
      yield detailed ? Object.fromEntries(Object.entries(matches).map(([id, category]) => [id, { category }])) : matches;
    }
    checkSfw();
    if (!detailed && ids.every(id => saved.has(id))) return;
    const model = (await this.models.worker.info()).import;
    checkSfw();
    const regression = model?.import_mode === "regression";
    const localScores = detailed && (regression || model?.import_calibrated);
    const missing = ids.filter((id) => localScores || !(id in matches));
    if (!model || !missing.length) return;
    const eligibleRow = (row: ReviewImage) => (gallery === "streaming" && row.is_inbox) || tags(row).has(TRAIN_IMPORT);
    if (!rows) {
      // The three live category searches already returned image metadata. Do not
      // re-fetch those rows just to compute local scores.
      const unknown: string[] = [];
      const byId = new Map<string, ReviewImage>();
      for (const id of missing) {
        const row = saved.get(id)?.row;
        if (row?.md5 && eligibleRow(row)) byId.set(id, row);
        else unknown.push(id);
      }
      if (unknown.length) {
        const terms = unknown.map(id => `id:${id}`).join(" OR ");
        const eligible = gallery === "streaming" ? `( inbox:true OR ${TRAIN_IMPORT} )` : TRAIN_IMPORT;
        const { results } = await source.search(gallery, withSfwQuery(`( ${terms} ) AND ${eligible}`, sfw), {
          sort: "id", limit: unknown.length, include_total: "false",
        }, false, signal);
        for (const row of results) byId.set(String(row.id), row);
      }
      // The client lists the displayed card first. Stream its cache miss before the queue.
      rows = missing.flatMap(id => byId.get(id) ?? []);
    }
    const candidates = rows.filter((row) =>
      row.md5 && eligibleRow(row) && !row.is_missing && (!sfw || isGeneralRating(row)) && missing.includes(String(row.id))
    )
      .map((row) => candidate({ ...row, gallery }, identity(row.id, row.md5).md5));
    for await (
      const frame of recommendationUpdates(
        this.models,
        model,
        candidates,
        batchSize,
        signal,
        checkSfw,
      )
    ) {
      checkSfw();
      const scores = frame.predictions;
      const update = Object.fromEntries(
        candidates.filter(({ md5 }) => md5 in scores)
          .map(({ md5, image_id }) => {
            const { category, score, std, rank, rank_std } = scores[md5];
            if (!detailed) return [image_id, category];
            const mode = model.import_mode ?? "classification";
            if (regression) {
              return [image_id, {
                category, mode, score, std,
                ...(rank != null ? { rank } : {}),
                ...(rank_std != null ? { rank_std } : {}),
                threshold: frame.threshold,
              }];
            }
            return [image_id, {
              category: model.import_calibrated ? category : (matches[image_id] ?? category),
              mode,
              ...(model.import_calibrated ? { probability: score, threshold: frame.threshold } : {}),
            }];
          }),
      );
      if (Object.keys(update).length) yield update;
    }
  }

  private async explain(md5: string, params: URLSearchParams, signal: AbortSignal): Promise<ExplainResult> {
    const source = this.source(), worker = this.models.worker;
    const sfw = this.isSfw();
    const gallery = params.has("gallery") ? galleryName(params.get("gallery")) : undefined;
    const id = params.has("image_id") ? identity(params.get("image_id"), md5).image_id : undefined;
    const hidden = sfw ? await this.hiddenInReport() : undefined;
    assertSfwAllowed(!hidden?.has(md5), sfw);
    const lookup = async (hashes: string[]) => {
      if (!hashes.length || !source.config.token) return [];
      const rows = await source.matches(hashes, "md5", sfw ? SFW_QUERY : "", signal);
      return rows.filter(row => !row.is_missing && (!sfw || isGeneralRating(row)));
    };
    const target = (await lookup([md5])).find(row => row.md5?.toLowerCase() === md5 &&
      (!gallery || row.gallery === gallery) && (!id || String(row.id) === id));
    assertSfwAllowed(!!target, sfw);
    if (!target && (id || gallery)) throw new HttpError(404, "Изображение не найдено в галерее.");
    const similarityDisabled = this.features.disableSimilarity === true;
    const result = similarityDisabled
      ? { available: true, problem: null, results: [] as { md5: string; sha256?: string | null; similarity: number }[] }
      : await worker.neighbors(md5, { top_k: sfw ? 32 : 8, exclude_md5s: [md5] }, { signal });
    const hits = result.results.filter(row => row.md5 !== md5 && !hidden?.has(row.md5));
    const rows = await lookup(hits.map(hit => checksum(hit.md5)));
    const byHash = new Map<string, ImageRow>();
    for (const row of rows) {
      if (!row.md5) continue;
      const hash = row.md5.toLowerCase(), previous = byHash.get(hash);
      if (!previous || (row.gallery === "default" && previous.gallery !== "default")) byHash.set(hash, row);
    }
    const visible = hits.filter(hit => {
      const row = byHash.get(hit.md5);
      if (!row) return !sfw;
      return !hit.sha256 || !row.sha256 || hit.sha256 === row.sha256.toLowerCase();
    }).slice(0, 8);
    const inputs = [
      { md5, sha256: target?.sha256 },
      ...visible.map(hit => ({ md5: hit.md5, sha256: byHash.get(hit.md5)?.sha256 ?? hit.sha256 ?? undefined })),
    ];
    const models = await worker.info();
    const xy = activeXY(models), model = models.import;
    const withoutXY = !!standaloneImport(models);
    const [points, scores] = await Promise.all([
      xy && worker.predictXY(inputs, xy.revision, { signal }),
      model && worker.predictImport(inputs, model.revision, { signal }),
    ]);
    const details = (hash: string, row?: ReviewImage) => {
      const point = withoutXY ? { x: null, y: null }
        : this.ratings?.getByMd5(hash) ?? coordinates(row?.tags) ?? points?.values[hash];
      const score = scores?.values[hash];
      const rank = scores?.rank?.[hash] ?? row?.rank;
      const rankStd = scores?.rank?.[hash] == null ? row?.rank_std : scores.rank_std?.[hash];
      return {
        x: point?.x, y: point?.y,
        import_score: score ?? row?.import_score,
        import_std: score === undefined ? row?.import_std : scores?.std?.[hash],
        ...(rank !== undefined ? { rank } : {}),
        ...(rankStd !== undefined ? { rank_std: rankStd } : {}),
      };
    };
    const neighbors: ExplainNeighbor[] = visible.map(hit => {
      const row = byHash.get(hit.md5);
      const labels = row && tags(row);
      const label = labels?.has("meta:no_import") ? 0
        : row?.gallery === "default" || labels?.has("meta:import") ? 1 : null;
      const image_id = row && identity(row.id, hit.md5).image_id;
      const sha256 = row?.sha256 ?? hit.sha256;
      const preview_url = image_id
        ? (row?.gallery === "default" || row?.gallery === "streaming")
          ? `/api/import-outliers/thumbnail/${image_id}/${hit.md5}?gallery=${row.gallery}`
          : row?.gallery
          ? `/api/viewer/thumbnail/${encodeURIComponent(image_id)}/${hit.md5}?gallery=${encodeURIComponent(row.gallery)}`
          : null
        : null;
      const page = sha256
        ? `${source.url}/i/${sha256}`
        : image_id && row?.gallery
        ? `${source.url}/images/${encodeURIComponent(image_id)}?gallery=${encodeURIComponent(row.gallery)}`
        : null;
      return {
        md5: hit.md5, similarity: hit.similarity, sha256, image_id, gallery: row?.gallery,
        rating: row?.rating ?? null, label,
        ...details(hit.md5, row),
        preview_url,
        page,
      };
    });

    const targetLabels = target && tags(target);
    const targetLabel: 0 | 1 | null = targetLabels?.has("meta:no_import")
      ? 0
      : target?.gallery === "default" || targetLabels?.has("meta:import")
      ? 1
      : null;
    const categoryOrder: Record<string, number> = {
      artist: 0, character: 1, copyright: 2, meta: 3, general: 4,
    };
    const sortedTags = Array.isArray(target?.tags)
      ? [...target.tags]
        .filter((t) => Boolean(t?.name))
        .sort((a, b) =>
          (categoryOrder[a.category] ?? 9) - (categoryOrder[b.category] ?? 9) ||
          a.name.localeCompare(b.name)
        )
        .slice(0, 48)
        .map((t) => ({ category: t.category || "general", name: t.name }))
      : [];

    const arenaItem = this.arena?.itemByMd5(md5);
    const arenaInfo = arenaItem && (!sfw || arenaItem.rating === "general")
      ? {
        elo: arenaItem.elo,
        score: arenaItem.score,
        matches: arenaItem.matches,
        wins: arenaItem.wins,
        losses: arenaItem.losses,
        draws: arenaItem.draws,
      }
      : null;

    // Compute real artist import/reject statistics for up to 3 artist tags when Monbooru is connected.
    const artistNames = sortedTags.filter((t) => t.category === "artist").map((t) => t.name).slice(0, 3);
    const artist_stats: { artist: string; imported: number; rejected: number; rate: number }[] = [];
    if (artistNames.length && source.config.token) {
      const countQuery = async (g: string, q: string) => {
        try {
          const fullQ = sfw ? `${SFW_QUERY} ${q}` : q;
          const res = await source.open("images/search", g, { q: fullQ, limit: 1, page: 1 }, { signal });
          const body = await res.json() as { total?: number };
          return Number(body.total) || 0;
        } catch {
          return 0;
        }
      };
      await Promise.all(artistNames.map(async (artist) => {
        const safeTag = `artist:${artist.replace(/\s+/g, "_")}`;
        const [defCount, strImp, strRej] = await Promise.all([
          countQuery("default", `${safeTag} -meta:no_import`),
          countQuery("streaming", `${safeTag} meta:import -meta:no_import`),
          countQuery("streaming", `${safeTag} meta:no_import`),
        ]);
        const imported = defCount + strImp;
        const rejected = strRej;
        const total = imported + rejected;
        if (total > 0) {
          artist_stats.push({ artist, imported, rejected, rate: imported / total });
        }
      }));
      artist_stats.sort((a, b) => (b.imported + b.rejected) - (a.imported + a.rejected));
    }

    const targetId = target ? identity(target.id, md5).image_id : undefined;
    const targetPage = target?.sha256
      ? `${source.url}/i/${target.sha256}`
      : targetId && target?.gallery
      ? `${source.url}/images/${encodeURIComponent(targetId)}?gallery=${encodeURIComponent(target.gallery)}`
      : null;
    const axes = withoutXY ? null : this.ratings?.config.axes ?? xy?.axes ?? null;
    const targetScore = scores?.values[md5] ?? target?.import_score;
    const recommendation = model && targetScore != null ? importCategory(targetScore, model)
      : target?.recommended === "true" ? "recommended"
      : target?.recommended === "maybe" ? "uncertain"
      : target?.recommended === "false" ? "rejected"
      : null;

    assertSfwAllowed(sfw, this.isSfw());
    const explanation = {
      md5,
      available: result.available,
      problem: result.problem,
      image_id: targetId ?? null,
      gallery: target?.gallery ?? null,
      rating: target?.rating ?? null,
      width: typeof target?.width === "number" ? target.width : null,
      height: typeof target?.height === "number" ? target.height : null,
      file_size: typeof target?.file_size === "number" ? target.file_size : null,
      label: targetLabel,
      page: targetPage,
      threshold: typeof model?.threshold === "number" ? model.threshold : null,
      uncertainty_band: model?.uncertainty ?? null,
      recommendation,
      has_xy: !!xy,
      has_rank: model?.has_rank === true,
      axes,
      tags: sortedTags,
      artist: artistNames[0] ?? null,
      arena: arenaInfo,
      ...details(md5, target),
      neighbors,
      default_neighbors: neighbors.filter(row => row.label === 1),
      rejected_neighbors: neighbors.filter(row => row.label === 0),
      ...(similarityDisabled ? { similarity_disabled: true } : {}),
      artist_stats,
    };
    return explanation;
  }

  register(router: Router, sfwVersion = () => routerSfw.get(router)?.version() ?? 0) {
    this.operationSfwVersion = sfwVersion;
    const guard = guardSfwRoutes(this.isSfw, sfwVersion);
    router.get("/api/explain/:md5", guard(async ({ params, url, request }) =>
      json(await this.explain(checksum(params.md5), url.searchParams, request.signal))
    ));
    registerReviewActivity(router, this.reviews);
    const operationsPath = "/api/import-review/operations";
    router.get(operationsPath, () => {
      const source = this.source();
      const rows = source.config.token ? this.reviews.operations(source.url) : [];
      return json(rows.flatMap(({ id, image_id, md5, decision, status, error, step, previous_decision }) => {
        const conflict = status === "failed" && step < 0 &&
          (error === LEGACY_REVIEW_CONFLICT || error === REVIEW_CHANGED || error === REVIEW_CLOSED);
        if (conflict && error === LEGACY_REVIEW_CONFLICT && previous_decision === decision) return [];
        const saved_decision = conflict && error !== REVIEW_CHANGED && previous_decision !== decision
          ? previous_decision ?? null : null;
        return [{ id, image_id, md5, decision, status, error, conflict, saved_decision, retryable: step !== 5 }];
      }));
    });
    router.post(operationsPath, guard(async ({ request }, _sfw, checkSfw) => {
      const body = await readJson(request);
      const source = this.source();
      if (!source.config.token) throw new HttpError(409, "Подключите monbooru.");
      const image = identity(body.image_id, body.md5);
      const expected = reviewState(body.expected);
      if (!expected.inbox && body.training_sample !== true) throw new HttpError(409, "Карточка уже вышла из входящих.");
      if (typeof body.id !== "string" ||
        !/^[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}$/.test(body.id) ||
        typeof body.decision !== "string" || !Object.hasOwn(DECISIONS, body.decision)) {
        throw new HttpError(400, "Проверьте решение.");
      }
      let report = null;
      try {
        const modelInfo = await this.reportModel();
        report = this.scope(modelInfo).id;
      } catch (error) {
        if (!(error instanceof HttpError && error.status === 404)) throw error;
      }
      const operation = {
        ...image, id: body.id, decision: body.decision, expected, report, source: source.url,
      };
      const visitId = reviewVisitId(body.visit_id);
      const recommendation = reviewRecommendation(body.recommendation);
      checkSfw();
      if (!this.reviews.enqueue(operation, visitId, recommendation)) {
        throw new HttpError(409, "Для этой карточки уже есть другое решение в очереди.");
      }
      this.wakeOperations();
      return json({ id: body.id }, 202);
    }));
    router.post(`${operationsPath}/:id/retry`, guard(async ({ request, params }, _sfw, checkSfw) => {
      await readJson(request);
      checkSfw();
      const source = this.source();
      if (!source.config.token || this.reviews.operations(source.url).some(row => row.id === params.id && row.step === 5) ||
        !this.reviews.retry(source.url, params.id)) {
        throw new HttpError(409, "Решение уже обрабатывается или недоступно.");
      }
      this.wakeOperations();
      return json({ id: params.id }, 202);
    }));
    router.get("/api/import-outliers", guard(async () => json(await this.report())));
    for (const page of ["import-review", "import-outliers"]) {
      router.get(
        `/api/${page}/thumbnail/:image_id/:md5`,
        async ({ url, params, request }) => {
          const { image_id, md5 } = identity(params.image_id, params.md5);
          const gallery = galleryName(url.searchParams.get("gallery") ?? (page === "import-review" ? "streaming" : null));
          const source = this.source();
          const checkedReport = this.isSfw();
          const row = await this.visibleImage(source, gallery, image_id, md5);
          const { bytes, mime } = await source.file({
            id: String(row.id),
            gallery,
          }, true, request.signal);
          const preview = mime === "image/jpeg" ? bytes : await this.models.worker.preview(
            bytes,
            page === "import-review" ? 300 : 96,
            { background: url.searchParams.get("background") === "1", signal: request.signal },
          );
          if (this.isSfw() && !checkedReport) await this.checkReport(md5);
          assertSfwAllowed(isGeneralRating(row), this.isSfw());
          return jpeg(preview, { "Cache-Control": "private, no-cache" });
        },
      );
      router.post(
        `/api/${page}/decision/:image_id/:md5`,
        guard(async ({ request, params }, sfw, checkSfw) => {
          const id = identity(params.image_id, params.md5),
            body = await readJson(request);
          const gallery = galleryName(body.gallery);
          if (
            typeof body.decision !== "string" ||
            !Object.hasOwn(DECISIONS, body.decision)
          ) throw new HttpError(400, "Проверьте решение.");
          const decision = body.decision as Decision;
          const inbox = page === "import-review";
          const trainingSample = inbox && body.training_sample === true;
          if (inbox && (!body.expected || (!trainingSample &&
            (gallery !== "streaming" || object(body.expected).inbox !== true)))) {
            throw new HttpError(
              409,
              "Карточка уже вышла из входящих. Откройте следующую.",
            );
          }
          let failure = false;
          await this.serialized(async () => {
            let scope: string | undefined;
            try {
              const modelInfo = await this.reportModel();
              scope = this.scope(modelInfo).id;
            } catch (error) {
              if (
                !(error instanceof HttpError && error.status === 404)
              ) throw error;
            }
            let affected: string[];
            try {
              affected = await this.decide(
                gallery,
                id.image_id,
                id.md5,
                decision,
                body.expected,
                trainingSample,
                checkSfw,
                sfw,
              );
            } finally {
              this.labels = undefined;
            }
            if (scope) {
              const label = Number(DECISIONS[decision][0]);
              try {
                this.saveReview(scope, affected, id.md5, label);
              } catch (error) {
                console.error("Журнал разбора", error);
                const override = this.reportOverrides.get(scope) ??
                  new Map<string, number>();
                for (const name of affected) {
                  override.set(`${name}:${id.md5}`, label);
                }
                this.reportOverrides.set(scope, override);
                failure = true;
              }
            }
          });
          if (failure) {
            return json({
              decision,
              warning: "Решение записано в Monbooru. Журнал разбора недоступен.",
              report: null,
            });
          }
          if (inbox) return json({ decision });
          try {
            return json({ decision, report: await this.report() });
          } catch {
            return json({ decision, report: null });
          }
        }),
      );
    }
    router.get(
      "/api/:page(import-review|import-outliers)/image/:image_id/:md5",
      async ({ url, params, request }) => {
        const id = identity(params.image_id, params.md5);
        const source = this.source();
        const gallery = galleryName(url.searchParams.get("gallery") ?? (params.page === "import-review" ? "streaming" : null));
        let row = this.isSfw() ? await this.visibleImage(source, gallery, id.image_id, id.md5) : undefined;
        const file = await this.file(source, gallery, id.image_id, id.md5);
        let preview = this.previews.get(file);
        if (!preview) {
          preview = await this.models.worker.preview(file.bytes, 1440, {
            background: url.searchParams.get("background") === "1", signal: request.signal,
          });
          if (preview.byteLength <= 1024 * 1024) this.previews.set(file, preview);
        }
        if (this.isSfw()) {
          row ??= await this.visibleImage(source, gallery, id.image_id, id.md5);
          assertSfwAllowed(isGeneralRating(row), true);
        }
        return jpeg(preview, {
          "X-Image-Page": file.page,
        });
      },
    );
    router.get(
      "/api/import-outliers/decision/:image_id/:md5",
      guard(async ({ url, params }, sfw) => {
        const id = identity(params.image_id, params.md5);
        const { image, copy } = await this.images(
          this.source(),
          galleryName(url.searchParams.get("gallery")),
          id.image_id,
          id.md5,
          url.searchParams.get("sha256") ?? undefined,
          sfw,
        );
        return json(this.state(image, copy));
      }),
    );
    router.post("/api/import-review/delete/:image_id/:md5", async ({ params, request }) => {
      const { checkSfw } = captureSfw(this.isSfw, sfwVersion);
      const { image_id: id, md5 } = identity(params.image_id, params.md5);
      const body = await readJson(request);
      const gallery = galleryName(body.gallery);
      if (typeof body.sha256 !== "string" || !/^[a-f0-9]{64}$/.test(body.sha256)) {
        throw new HttpError(400, "Для удаления подтвердите SHA-256 изображения.");
      }
      const keptChangedFiles = await this.serialized(async () => {
        const source = this.source();
        const image = await this.image(source, gallery, id, md5);
        if (image.sha256?.toLowerCase() !== body.sha256) {
          if (gallery === "streaming") this.evictStreaming(source, id, md5);
          throw new HttpError(409, "Оригинал изменился. Обновите карточку перед удалением.");
        }
        const paths = new Set([image.canonical_path, ...image.aliases ?? []].filter(Boolean));
        if (paths.size) {
          const other = gallery === "default" ? "streaming" : "default";
          const { results } = await source.search(other, `hash:${body.sha256}`, { limit: 8 }, false, undefined, true);
          if ((results as ReviewImage[]).some(row =>
            [row.canonical_path, ...row.aliases ?? []].some(path => paths.has(path)))) {
            throw new HttpError(409, "Этот файл используется обеими галереями. Удалите ссылку в Monbooru вручную.");
          }
        }
        checkSfw();
        try {
          const response = await source.open(`images/${id}/guarded`, gallery, {}, {
            method: "DELETE",
            headers: { "Content-Type": "application/json" },
            // Compatible with the deployed guarded DELETE. If the card was
            // approved in another tab after confirmation, Monbooru refuses it.
            body: JSON.stringify({ sha256: body.sha256, tag_category: "meta", tag_name: "import" }),
          });
          if (response.status === 200) {
            const result = await response.json();
            return Number(result.kept_changed_files) > 0;
          }
          await response.body?.cancel();
          if (response.status !== 204) throw new HttpError(502, "Monbooru не подтвердил удаление.");
          return false;
        } catch (error) {
          if (error instanceof HttpError && error.status === 400) {
            throw new HttpError(409, "Monbooru не поддерживает защищённое удаление с проверкой SHA-256.");
          }
          if (error instanceof HttpError && error.status === 412) {
            throw new HttpError(409, error.code === "image_protected"
              ? "Изображение уже одобрено к импорту. Обновите карточку."
              : "Оригинал изменился. Обновите карточку перед удалением.");
          }
          throw error;
        } finally {
          if (gallery === "streaming") this.evictStreaming(source, id, md5);
          this.labels = undefined;
        }
      });
      // A committed DELETE must still acknowledge any retained files after an SFW change.
      return json({ deleted: true, kept_changed_files: keptChangedFiles });
    });
    router.get("/api/import-review/recommendations", guard(async ({ url, request }, sfw, checkSfw) => {
      const ids = [...new Set(url.searchParams.getAll("id"))];
      if (
        !ids.length || ids.length > 8 ||
        ids.some((id) => !/^[1-9]\d{0,18}$/.test(id))
      ) throw new HttpError(400, "Проверьте список карточек.");
      const gallery = galleryName(url.searchParams.get("gallery") ?? "streaming");
      const detailed = url.searchParams.get("details") === "1";
      const updates = (signal: AbortSignal) =>
        this.inboxUpdates(sfw, checkSfw, ids, undefined, 1, signal, gallery, detailed);
      if (url.searchParams.get("stream") === "1") {
        return guardedNdjson(updates, request.signal, checkSfw);
      }
      const result = {};
      for await (const update of updates(request.signal)) Object.assign(result, update);
      return json(result);
    }));
    router.get("/api/import-review", guard(async ({ url, request }, sfw, checkSfw) => {
      const rating = sfw ? "general" : url.searchParams.get("rating") ?? "general";
      const recommendation = url.searchParams.get("recommendation") ?? "all";
      const before = url.searchParams.get("before");
      const trainImportFilter = url.searchParams.get("train_import_only");
      const trainImportOnly = trainImportFilter === "1";
      const sort = url.searchParams.get("sort") ?? "id";
      const order = url.searchParams.get("order") ?? "desc";
      if (
        (sort !== "id" && sort !== "filesize" && sort !== "random" && sort !== "recommendation" && sort !== "rank") ||
        (order !== "asc" && order !== "desc") ||
        (trainImportFilter !== null && !trainImportOnly) ||
        !["general", "sensitive", "questionable", "explicit", "unrated", "all"]
          .includes(rating) ||
        (recommendation !== "all" && !Object.hasOwn(INBOX, recommendation))
      ) throw new HttpError(400, "Проверьте фильтры ленты.");
      const byRecommendation = sort === "recommendation";
      const byRank = sort === "rank";
      const byScore = byRecommendation || byRank;
      const searchSort = byRecommendation ? "import_score" : sort;
      const random = sort === "random";
      const searchOrder = random ? "asc" : order;
      const cursors = reviewCursors(before, sort);
      const direction = searchOrder === "asc" ? 1 : -1;
      const op = searchOrder === "asc" ? ">" : "<";
      const compareKeys = byScore ? compareImportKeys : compareReviewKeys;
      const compare = (left: string, right: string) => compareKeys(left, right, direction);
      const modelFilter = !byScore && recommendation !== "all" && !!(await this.models.worker.info()).import;
      checkSfw();
      const terms = [IMAGE_QUERY];
      if (rating !== "all") terms.push(rating === "unrated" ? "-cat:rating" : `rating:${rating}`);
      if (recommendation !== "all" && !modelFilter) {
        terms.push(`recommended:${INBOX[recommendation as keyof typeof INBOX]}`);
      }
      const source = this.source();
      const limit = random && trainImportOnly ? REVIEW_PAGE_SIZE / 2 : REVIEW_PAGE_SIZE;
      const randomCursors = REVIEW_LANES.map(() => "-");
      const lanes = await Promise.all(REVIEW_LANES.map(async ({ gallery, sample }, index) => {
        const cursor = cursors[index];
        if (cursor === "-" || sample !== trainImportOnly) return [];
        const query = [...terms, sample ? UNREVIEWED_TRAIN_IMPORT : `inbox:true -${TRAIN_IMPORT} ${NO_IMPORT_DECISION}`];
        if (!random && !byScore && cursor !== "*") {
          if (searchSort === "id") query.push(`id:${op}${cursor}`);
          else {
            const [size, id] = cursor.split("~");
            query.push(`( size:${op}${size} OR ( size:${size} AND id:${op}${id} ) )`);
          }
        }
        if (random) {
          const batch = await randomPage(cursor, limit, async (page, size) => {
            const { results } = await source.search(gallery, query.join(" "), {
              sort: "random", order: "asc", seed: REVIEW_RANDOM_SEED, page, limit: size, include_total: "false",
            }, false, request.signal);
            return results;
          });
          randomCursors[index] = batch.next;
          return (batch.results as ReviewImage[]).map(item => ({
            item, gallery, sample, key: reviewKey(item, "random"), index,
          }));
        }
        const search = (terms: string[]) => source.search(gallery, terms.join(" "), {
          sort: searchSort, order: searchOrder, limit, include_total: "false",
          ...(byRecommendation && cursor !== "*" ? { after_import_score: cursor } : {}),
          ...(byRank && cursor !== "*" ? { after_rank: cursor } : {}),
        }, false, request.signal);
        // A saved category takes precedence over local inference. Skip known
        // mismatches before LIMIT, but keep unscored rows for the model.
        const exclude = modelFilter ? Object.entries(INBOX)
          .filter(([name]) => name !== recommendation).map(([, value]) => `-recommended:${value}`) : [];
        const { results } = exclude.length ? await search([...query, ...exclude]).catch(error => {
          if (!(error instanceof HttpError && error.status === 400)) throw error;
          return search(query);
        }) : await search(query);
        let previous = cursor === "*" ? undefined : cursor;
        return (results as ReviewImage[]).map(item => {
          const key = reviewKey(item, sort);
          if (previous && compare(previous, key) >= 0) {
            throw new HttpError(502, "Monbooru вернул карточки ленты в неверном порядке.");
          }
          previous = key;
          return { item, gallery, sample, key, index };
        });
      }));
      checkSfw();
      const candidates = lanes.flat();
      if (byScore) {
        const modes = new Set(candidates.map(({ item }) => item.import_score_mode));
        if (modes.has("classification") && modes.has("regression")) {
          throw new HttpError(409, "В галереях смешаны старые [0, 1] и новые [−10, +10] оценки импорта. Дождитесь пересчёта Monbooru.");
        }
      }
      const page = random
        ? Array.from({ length: limit }, (_, i) => lanes.flatMap(lane => lane.slice(i, i + 1))).flat()
        : candidates.sort((a, b) => compare(a.key, b.key) || a.index - b.index).slice(0, REVIEW_PAGE_SIZE);
      const positions = lanes.map((lane, index) => {
        if (random) return randomCursors[index];
        const used = page.filter(entry => entry.index === index);
        if (used.length === lane.length && lane.length < limit) return "-";
        return used.at(-1)?.key ?? cursors[index];
      });
      const next = positions.every(cursor => cursor === "-") ? null : positions.join(":");
      const pending = page.filter(({ item, sample }) => {
        if (!item.md5 || (sfw && !isGeneralRating(item))) return false;
        const labels = tags(item);
        return !item.is_missing && (sample ? pendingTrainingSample(labels) : item.is_inbox &&
          !labels.has(TRAIN_IMPORT) && !labels.has("meta:import") && !labels.has("meta:no_import"));
      });
      const hashes = [...new Set(pending.map(({ item }) => identity(item.id, item.md5).md5))];
      const decided = this.reviews.decidedImportHashes(source.url, hashes);
      const unchecked = hashes.filter(md5 => !decided.has(md5));
      if (unchecked.length) {
        const query = `( ${unchecked.map(md5 => `md5:${md5}`).join(" OR ")} ) AND ( meta:import OR meta:no_import )`;
        const wanted = new Set(unchecked);
        await Promise.all((["default", "streaming"] as const).map(async gallery => {
          const { results } = await source.search(gallery, query, {
            sort: "id", limit: unchecked.length, include_total: "false",
          }, false, request.signal);
          for (const item of results) {
            const md5 = item.md5?.toLowerCase() ?? "";
            if (wanted.has(md5)) decided.add(md5);
          }
        }));
      }
      checkSfw();
      const eligible = pending.filter(({ item }) => !decided.has(identity(item.id, item.md5).md5));
      const found = modelFilter ? await Promise.all(REVIEW_LANES.map(async ({ gallery }, index) => {
        const rows = eligible.filter(entry => entry.index === index).map(entry => entry.item);
        const results: Record<string, string> = {};
        if (rows.length) {
          for await (const update of this.inboxUpdates(sfw, checkSfw, rows.map(row => String(row.id)), rows, 4, request.signal, gallery)) {
            Object.assign(results, update);
          }
        }
        return results;
      })) : null;
      const cards = eligible.filter(({ item, index }) => !found || found[index][String(item.id)] === recommendation)
        .map(({ item, gallery, sample }) => {
          if (!/^[a-f0-9]{64}$/i.test(item.sha256 ?? "")) {
            throw new HttpError(502, "Monbooru не вернул SHA-256 изображения.");
          }
          return {
            ...identity(item.id, item.md5), gallery, training_sample: sample,
            phash: imagePhash(item),
            sha256: item.sha256!.toLowerCase(), page: `${source.endpoint}/i/${item.sha256}`,
            point: coordinates(item.tags),
            width: item.width, height: item.height,
            tags: (item.tags ?? []).filter(({ category }) => !["general", "style", "quality"].includes(category)),
            recommendation: byScore
              ? Object.entries(INBOX).find(([, value]) => value === item.recommended)?.[0] ?? null
              : recommendation === "all" ? null : recommendation,
            ...(byScore ? {
              import_score: item.import_score,
              import_std: item.import_std,
              import_score_mode: item.import_score_mode,
              rank: item.rank,
              mode: item.import_score_mode,
              threshold: validImportScore(item.import_threshold, item.import_score_mode) ? item.import_threshold : undefined,
            } : {}),
          };
        });
      return json({ cards, before: next });
    }));
    router.post("/api/similar/recommendation-labels", guard(async ({ request }, sfw, checkSfw) => {
      const body = await readJson(request);
      if (
        !Array.isArray(body.entries) || body.entries.length !== 2 ||
        typeof body.action !== "string" || !Object.hasOwn(PAIRS, body.action)
      ) {
        throw new HttpError(400, "Укажите пару изображений и метки для неё.");
      }
      const target = PAIRS[body.action as keyof typeof PAIRS];
      const edits = body.entries.map(object).map((row, i) => {
        if (row.label !== 0 && row.label !== 1) {
          throw new HttpError(400, "Проверьте метки изображений.");
        }
        return {
          ...identity(row.image_id, row.md5),
          gallery: galleryName(row.gallery),
          previous: row.label,
          label: target[i],
        };
      });
      if (edits[0].md5 === edits[1].md5) {
        throw new HttpError(400, "Выберите два разных изображения.");
      }
      return await this.serialized(async () => {
        const source = this.source();
        checkSfw();
        const current = new Map(
          (await this.trainingImages(
            edits.map(({ md5 }) => `md5:${md5}`).join(" OR "), false, false, sfw,
          )).map((row) => [row.md5, row]),
        );
        checkSfw();
        await Promise.all(edits.map(async (edit) => {
          const row = current.get(edit.md5);
          if (
            !row || row.image_id !== edit.image_id ||
            row.gallery !== edit.gallery ||
            ![edit.previous, edit.label].includes(row.label)
          ) {
            throw new HttpError(
              409,
              "Метки пары изменились. Обновите результаты поиска.",
            );
          }
          const image = await this.image(source, edit.gallery, edit.image_id, edit.md5);
          assertSfwAllowed(!image.is_missing && isGeneralRating(image), sfw);
        }));
        let scope: string | undefined;
        try {
          const modelInfo = await this.reportModel();
          scope = this.scope(modelInfo).id;
        } catch (error) {
          if (!(error instanceof HttpError && error.status === 404)) throw error;
        }
        try {
          for (const edit of edits) {
            checkSfw();
            const decision: Decision = edit.label ? "import" : "reject";
            const affected = await this.decide(
              edit.gallery,
              edit.image_id,
              edit.md5,
              decision,
              undefined,
              false,
              checkSfw,
              sfw,
            );
            if (scope) {
              try {
                this.saveReview(scope, affected, edit.md5, edit.label ? 1 : 0);
              } catch (error) {
                console.error("Журнал разбора", error);
              }
            }
          }
        } finally {
          this.labels = undefined;
        }
        return json({ entries: edits.map(({ previous: _, ...row }) => row) });
      });
    }));
  }
}

interface ReportError {
  image_id: string;
  md5: string;
  gallery: string;
  label: number;
  predicted: number;
  fold: string | null;
  score: number;
  std?: number;
  distance: number;
  uncertain: boolean;
  arena_elo?: number | null;
  arena_matches?: number;
  arena_wins?: number;
  arena_losses?: number;
  arena_draws?: number;
  arena_conflict?: boolean;
}
