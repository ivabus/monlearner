import { constants, copyFileSync, statSync } from "node:fs";
import { DatabaseSync } from "node:sqlite";
import { basename, dirname, join } from "node:path";
import {
  type Change,
  equalPoint,
  HttpError,
  identity,
  key,
  PHASH,
  type Point,
  point,
  type Rating,
} from "./http.ts";

export function exists(path: string): boolean {
  try {
    Deno.statSync(path);
    return true;
  } catch (error) {
    if (
      error instanceof Deno.errors.NotFound ||
      error instanceof Deno.errors.PermissionDenied
    ) return false;
    throw error;
  }
}

export function overwrite(path: string, value: string) {
  const tmp = Deno.makeTempFileSync({
    dir: dirname(path),
    prefix: `.${basename(path)}-`,
  });
  try {
    using file = Deno.openSync(tmp, { write: true, truncate: true });
    const data = new TextEncoder().encode(value);
    for (let offset = 0; offset < data.length;) {
      offset += file.writeSync(data.subarray(offset));
    }
    file.syncSync();
    Deno.renameSync(tmp, path);
  } finally {
    if (exists(tmp)) Deno.removeSync(tmp);
  }
}

export function csv(text: string): string[][] {
  const rows: string[][] = [];
  let row: string[] = [], field = "", quoted = false;
  for (let i = 0; i < text.length; i++) {
    const char = text[i];
    if (quoted) {
      if (char !== '"') field += char;
      else if (text[i + 1] === '"') {
        field += '"';
        i++;
      } else quoted = false;
    } else if (char === '"' && !field) quoted = true;
    else if (char === ",") {
      row.push(field);
      field = "";
    } else if (char === "\r" || char === "\n") {
      if (char === "\r" && text[i + 1] === "\n") i++;
      if (row.length || field) rows.push([...row, field]);
      row = [];
      field = "";
    } else field += char;
  }
  if (quoted) throw new Error("Незакрытая кавычка в CSV.");
  if (row.length || field) rows.push([...row, field]);
  return rows;
}

function csvRow(values: unknown[]) {
  return values.map((value) => {
    const field = String(value ?? "");
    return /[",\r\n]/.test(field) ? `"${field.replaceAll('"', '""')}"` : field;
  }).join(",");
}

export interface SourceConfig {
  url: string;
  gallery: string;
  token: string;
  query: string;
  axes: { x: string; y: string };
}
export const DEFAULT_SOURCE: SourceConfig = {
  url: "http://127.0.0.1:8455",
  gallery: "",
  token: "",
  query: "",
  axes: { x: "X", y: "Y" },
};
export interface Step {
  scope: string[];
  image_id: number | string;
  md5: string;
  gallery: string;
  point: Point | [number, number] | null;
}
type StoredRating = Omit<Rating, "image_id" | "md5">;
type Journal = {
  operation: string;
  dataset: string;
  changes: [[string, string], StoredRating, StoredRating][];
};
const COLUMNS = "image_id,md5,x,y,timestamp,phash";

export function ratingTime(value: string) {
  const iso = value.trim();
  // Match train.rating_time even on machines in different local time zones.
  const naive = /^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(:\d{2}(\.\d+)?)?$/.test(iso);
  const stamp = Date.parse(naive ? iso + "Z" : iso);
  return Number.isFinite(stamp) ? stamp : -Infinity;
}

function latestByMD5(ratings: Rating[], aliases = new Map<string, Rating[]>()) {
  const newest = new Map<string, Rating>();
  for (const row of ratings) {
    const previous = newest.get(row.md5);
    if (!previous || ratingTime(row.timestamp) >= ratingTime(previous.timestamp)) newest.set(row.md5, row);
  }
  if (newest.size !== ratings.length) {
    for (const row of ratings) {
      if (newest.get(row.md5) === row) continue;
      const group = aliases.get(row.md5) ?? [];
      group.push(row);
      aliases.set(row.md5, group);
    }
    for (const [md5, group] of aliases) {
      const latest = newest.get(md5)!;
      // Match train.read_ratings: points use CSV order on ties, hashes use
      // their own timestamp and the lexicographically greatest nonempty hash.
      let best = latest;
      for (const row of group) {
        if (!row.phash) continue;
        const time = ratingTime(row.timestamp), bestTime = ratingTime(best.timestamp);
        if (!best.phash || time > bestTime || (time === bestTime && row.phash > best.phash)) best = row;
      }
      if (best !== latest) newest.set(md5, { ...latest, phash: best.phash });
    }
  }
  return new Map([...newest.values()].map((row) => [key(row), row]));
}

function sameRow(a: Rating | undefined, b: Rating) {
  return a && a.image_id === b.image_id && a.md5 === b.md5 && equalPoint(a, b) &&
    a.timestamp === b.timestamp && a.phash === b.phash;
}

export class Ratings {
  readonly configPath: string;
  readonly csvPath: string;
  private readonly previousPath: string;
  private readonly journalPath: string;
  config: SourceConfig;
  private currentFormat = false;
  private cached?: {
    version: string;
    rows: Map<string, Rating>;
    byMd5: Map<string, Rating>;
    aliases: Map<string, Rating[]>;
    originals: Map<string, string[]>;
  };

  private version(path: string) {
    const s = statSync(path, { bigint: true, throwIfNoEntry: false });
    return s ? `${s.dev}:${s.ino}:${s.size}:${s.mtimeNs}:${s.ctimeNs}` : "";
  }

  constructor(directory: string) {
    Deno.mkdirSync(directory, { recursive: true });
    this.configPath = join(directory, "config.json");
    this.csvPath = join(directory, "ratings.csv");
    this.previousPath = join(directory, "previous.json");
    this.journalPath = join(directory, "pending-rating-batch.json");
    this.config = {
      ...DEFAULT_SOURCE,
      ...(exists(this.configPath) ? readConfig(this.configPath) : {}),
    };
    using _lock = this.lock();
    if (
      exists(this.csvPath) &&
      Deno.readTextFileSync(this.csvPath).split(/\r?\n/, 1)[0] ===
        "image_id,md5,x,y"
    ) {
      const ratings = this.read();
      const legacy = join(directory, "rating-phashes.csv");
      if (exists(legacy)) {
        const [header, ...rows] = csv(Deno.readTextFileSync(legacy));
        for (const cells of rows) {
          const row = Object.fromEntries(
            header.map((name, i) => [name, cells[i]]),
          );
          const saved = ratings.get(
            `${row.image_id}:${row.md5?.toLowerCase()}`,
          );
          if (saved && PHASH.test(row.phash)) {
            saved.phash = row.phash.toLowerCase();
          }
        }
      }
      this.write(ratings);
    }
  }

  configure(changes: Partial<SourceConfig>) {
    const updated = { ...this.config, ...changes };
    overwrite(this.configPath, JSON.stringify(updated));
    this.config = updated;
  }

  private scope(source: SourceConfig) {
    return [source.url, source.gallery, this.config.query];
  }

  previous(source = this.config) {
    if (!exists(this.previousPath)) return null;
    const step: Step = JSON.parse(Deno.readTextFileSync(this.previousPath));
    return JSON.stringify(step.scope) === JSON.stringify(this.scope(source)) ? step : null;
  }

  remember(step: Omit<Step, "scope">, source = this.config) {
    overwrite(
      this.previousPath,
      JSON.stringify({ ...step, scope: this.scope(source) }),
    );
  }

  // Version of the rows returned by the last read (not a second stat of a file
  // that an external editor may already have replaced).
  get snapshotRevision() {
    return this.cached?.version;
  }

  // Keep the discarded CSV rows from the same read as the visible ratings.
  get snapshotAliases() {
    return this.cached ? structuredClone(this.cached.aliases) : new Map<string, Rating[]>();
  }

  private snapshot() {
    const version = this.version(this.csvPath);
    if (this.cached?.version === version) return this.cached;
    const aliases = new Map<string, Rating[]>();
    const originals = new Map<string, string[]>();
    const rows = this.parse(aliases, originals);
    const byMd5 = new Map([...rows.values()].map((row) => [row.md5, row]));
    return this.cached = { version, rows, aliases, byMd5, originals };
  }

  read(): Map<string, Rating> {
    return new Map([...this.snapshot().rows].map(([id, row]) => [id, { ...row }]));
  }

  get size() {
    return this.snapshot().rows.size;
  }

  md5s() {
    return this.snapshot().byMd5.keys();
  }

  getByMd5(md5: string) {
    const row = this.snapshot().byMd5.get(md5);
    return row && { ...row };
  }

  // Renaming ratings.csv replaces its inode. All writers lock the same sidecar
  // from the first snapshot read through the final rename. Closing releases it.
  private lock() {
    const file = Deno.openSync(this.csvPath + ".lock", { create: true, write: true, mode: 0o600 });
    try {
      file.lockSync(true);
      return file;
    } catch (error) {
      file.close();
      throw error;
    }
  }

  update<T>(edit: (ratings: Map<string, Rating>) => T) {
    using _lock = this.lock();
    const ratings = this.read();
    const result = edit(ratings);
    if (result instanceof Promise) throw new TypeError("Ratings.update requires a synchronous edit");
    if (result !== false) this.write(ratings, result === undefined);
    return result;
  }

  // Similar-pair edits and undo must account for every physical row, including
  // repeated IDs, without compacting unrelated groups in an imported CSV.
  updateWithAliases<T>(edit: (ratings: Map<string, Rating>, aliases: Map<string, Rating[]>) => T) {
    using _lock = this.lock();
    const ratings = this.read();
    const aliases = this.snapshotAliases;
    const result = edit(ratings, aliases);
    if (result instanceof Promise) throw new TypeError("Ratings.updateWithAliases requires a synchronous edit");
    if (result !== false) this.writeRows(ratings.values(), aliases);
    return result;
  }

  saveOne(row: Rating, expectedTimestamp?: string, expectedUnrated = false) {
    using _lock = this.lock();
    const snap = this.snapshot();
    const previous = snap.byMd5.get(row.md5);
    if (expectedUnrated && previous) {
      throw new HttpError(409, "Изображение уже размечено. Загрузите картинку заново.");
    }
    if (expectedTimestamp !== undefined && previous?.timestamp.trim() !== expectedTimestamp.trim()) {
      throw new HttpError(409, "Оценка уже изменилась. Загрузите картинку заново.");
    }
    if (!row.phash && previous?.phash) row = { ...row, phash: previous.phash };
    if (this.currentFormat && snap.version && !previous) {
      // Keep ratings.csv immediately usable by external trainers. On clone-capable
      // filesystems adding a new rating needs only new blocks and an atomic rename.
      const tmp = Deno.makeTempFileSync({ dir: dirname(this.csvPath) });
      try {
        let cloned = false;
        try {
          copyFileSync(this.csvPath, tmp, constants.COPYFILE_FICLONE_FORCE);
          cloned = true;
        } catch { /* Fall back to the portable atomic rewrite. */ }
        if (cloned) {
          using file = Deno.openSync(tmp, { read: true, write: true });
          const tail = new Uint8Array(1);
          file.seekSync(-1, Deno.SeekMode.End);
          file.readSync(tail);
          const line = csvRow([row.image_id, row.md5, row.x, row.y, row.timestamp, row.phash]);
          const bytes = new TextEncoder().encode(
            (tail[0] === 10 || tail[0] === 13 ? "" : "\r\n") + line + "\r\n",
          );
          for (let i = 0; i < bytes.length;) i += file.writeSync(bytes.subarray(i));
          file.syncSync();
          Deno.renameSync(tmp, this.csvPath);
          snap.rows.set(key(row), { ...row });
          snap.byMd5.set(row.md5, { ...row });
          snap.version = this.version(this.csvPath);
          return snap.rows.size;
        }
      } finally {
        if (exists(tmp)) Deno.removeSync(tmp);
      }
    }
    const rows = new Map(snap.rows);
    rows.set(key(row), row);
    this.write(rows);
    return rows.size;
  }

  private parse(aliases: Map<string, Rating[]>, originals: Map<string, string[]>): Map<string, Rating> {
    const ratings: Rating[] = [];
    if (!exists(this.csvPath)) return new Map();
    const text = Deno.readTextFileSync(this.csvPath).replace(/^\uFEFF/, "");
    const [header, ...rows] = csv(text);
    const format = header?.join(",");
    this.currentFormat = format === COLUMNS;
    if (format !== COLUMNS && format !== "image_id,md5,x,y") {
      throw new HttpError(500, "Не удалось прочитать заголовок ratings.csv.");
    }
    for (const [i, row] of rows.entries()) {
      try {
        const [imageId, md5, x, y, timestamp = "", phash = ""] = row;
        if (
          row.length !== header.length || !x?.trim() || !y?.trim() ||
          (phash && !PHASH.test(phash))
        ) throw new Error();
        const rating = {
          ...identity(imageId, md5),
          ...point({ x: Number(x), y: Number(y) }),
          timestamp,
          phash: phash.toLowerCase(),
        };
        ratings.push(rating);
      } catch {
        throw new HttpError(500, `Некорректная строка ${i + 2} в ratings.csv.`);
      }
    }
    const latest = latestByMD5(ratings, aliases);
    if (this.currentFormat && aliases.size) {
      for (const md5 of aliases.keys()) originals.set(md5, []);
      for (const [i, row] of ratings.entries()) originals.get(row.md5)?.push(csvRow(rows[i]));
    }
    this.currentFormat &&= latest.size === ratings.length;
    return latest;
  }

  private writeRows(rows: Iterable<Rating>, aliases?: Map<string, Rating[]>) {
    const line = ({ image_id, md5, x, y, timestamp, phash }: Rating) =>
      csvRow([image_id, md5, x, y, timestamp, phash]);
    const lines = [];
    for (const row of rows) {
      const group = aliases?.get(row.md5);
      const original = group && this.cached?.originals.get(row.md5);
      const old = this.cached?.aliases.get(row.md5);
      // The visible row can borrow a pHash from a different timestamp.
      // Replay untouched groups in their original order, including repeated IDs.
      if (original && old && sameRow(this.cached?.byMd5.get(row.md5), row) &&
        group.length === old.length && group.every((alias, i) => sameRow(old[i], alias))) {
        for (const saved of original) lines.push(saved);
        continue;
      }
      // The visible rating wins timestamp ties by appearing last.
      for (const alias of group ?? []) lines.push(line(alias));
      lines.push(line(row));
    }
    overwrite(this.csvPath, [COLUMNS, ...lines, ""].join("\r\n"));
  }

  private write(ratings: Map<string, Rating>, compactIfUnchanged = false) {
    const latest = latestByMD5([...ratings.values()]);
    const snapshot = this.cached;
    let aliases: Map<string, Rating[]> | undefined;
    if (snapshot?.aliases.size) {
      // A no-op update explicitly compacts the CSV. Ordinary edits compact
      // only the edited MD5s, leaving unrelated duplicate groups intact.
      const unchanged = new Map(snapshot.aliases);
      let changed = latest.size !== snapshot.rows.size;
      for (const [id, row] of latest) {
        const old = snapshot.rows.get(id);
        if (sameRow(old, row)) continue;
        unchanged.delete(row.md5);
        changed = true;
      }
      if (changed || !compactIfUnchanged) aliases = unchanged;
    }
    this.writeRows(latest.values(), aliases);
    ratings.clear();
    for (const [id, rating] of latest) ratings.set(id, rating);
  }

  export() {
    return exists(this.csvPath) ? Deno.readTextFileSync(this.csvPath) : COLUMNS + "\r\n";
  }

  change(ratings: Map<string, Rating>, changes: Change[]) {
    const byMd5 = new Map([...ratings.values()].map(row => [row.md5, row]));
    const seen = new Set<string>();
    let changed = false;
    for (const change of changes) {
      if (seen.has(change.md5)) throw new HttpError(400, "В группе повторяется изображение.");
      seen.add(change.md5);
      const saved = byMd5.get(change.md5);
      if (equalPoint(saved, change)) continue;
      if (!saved || !equalPoint(saved, change.previous)) {
        throw new HttpError(
          409,
          `Изменилась оценка monbooru #${change.image_id}. Обновите список.`,
        );
      }
      ratings.set(key(saved), {
        ...saved,
        x: change.x,
        y: change.y,
        timestamp: new Date().toISOString(),
      });
      changed = true;
    }
    return changed;
  }

  recoverLegacyEdit() {
    using _lock = this.lock();
    if (!exists(this.journalPath)) return;
    const journal: Journal = JSON.parse(
      Deno.readTextFileSync(this.journalPath),
    );
    const db = new DatabaseSync(journal.dataset, { readOnly: true });
    try {
      if (
        !db.prepare("SELECT 1 FROM rating_commits WHERE operation=?").get(
          journal.operation,
        )
      ) {
        const ratings = this.read();
        let changed = false;
        for (const [[image_id, md5], previous, written] of journal.changes) {
          const id = key({ image_id, md5 });
          const saved = ratings.get(id);
          if (
            saved && equalPoint(saved, written) &&
            saved.timestamp === written.timestamp &&
            saved.phash === written.phash
          ) {
            ratings.set(id, { image_id, md5, ...previous });
            changed = true;
          }
        }
        if (changed) this.write(ratings);
      }
      Deno.removeSync(this.journalPath);
    } finally {
      db.close();
    }
  }
}

export function readConfig(path?: string): Partial<SourceConfig> {
  if (!path) return {};
  if (!exists(path)) throw new Error(`Конфиг не найден: ${path}`);
  const config = JSON.parse(Deno.readTextFileSync(path));
  if (!config || typeof config !== "object" || Array.isArray(config)) {
    throw new Error("Некорректный конфиг Monbooru.");
  }
  for (const field of ["url", "gallery", "query", "token"]) {
    if (field in config && typeof config[field] !== "string") {
      throw new Error(`Некорректное поле конфига ${field}.`);
    }
  }
  if (
    "axes" in config &&
    (!config.axes || typeof config.axes.x !== "string" ||
      typeof config.axes.y !== "string")
  ) {
    throw new Error("Некорректные названия шкал в конфиге.");
  }
  return config;
}

export interface ImportOperation {
  id: string;
  source: string;
  image_id: string;
  md5: string;
  decision: string;
  expected: Record<string, boolean>;
  report: string | null;
  step: number;
  status: "pending" | "failed" | "saved";
  error: string | null;
  previous_decision?: string | null;
}

interface AuditItem extends Rating {
  position: number;
}

export interface AuditIdentity {
  source: string;
  position: number;
  md5: string;
  original_timestamp: string;
}

export class ImportReviews {
  private db: DatabaseSync;
  private readonly statements = new Map<string, ReturnType<DatabaseSync["prepare"]>>();

  // Only cache fixed SQL. Variable-length IN lists must not grow this map.
  private statement(sql: string) {
    let statement = this.statements.get(sql);
    if (!statement) {
      statement = this.db.prepare(sql);
      this.statements.set(sql, statement);
    }
    return statement;
  }

  constructor(path: string) {
    Deno.mkdirSync(dirname(path), { recursive: true });
    this.db = new DatabaseSync(path);
    this.db.exec("PRAGMA busy_timeout = 5000");
    this.db.exec("PRAGMA journal_mode = WAL");
    this.db.exec("PRAGMA synchronous = NORMAL");
    this.transaction(() => {
      const columns = this.db.prepare("PRAGMA table_info(import_reviews)")
        .all();
      const legacy = columns.length &&
        !columns.some(({ name }) => name === "gallery");
      if (legacy) {
        this.db.exec(
          "ALTER TABLE import_reviews RENAME TO import_reviews_legacy",
        );
      }
      this.db.exec(`
        CREATE TABLE IF NOT EXISTS import_reviews (
          report TEXT NOT NULL, gallery TEXT NOT NULL, md5 TEXT NOT NULL, label INTEGER NOT NULL,
          PRIMARY KEY (report, gallery, md5)
        );
        CREATE TABLE IF NOT EXISTS import_operations (
          id TEXT PRIMARY KEY, source TEXT NOT NULL, image_id TEXT NOT NULL,
          md5 TEXT NOT NULL, decision TEXT NOT NULL, expected TEXT NOT NULL, report TEXT,
          step INTEGER NOT NULL DEFAULT -1, status TEXT NOT NULL DEFAULT 'pending', error TEXT,
          owner TEXT, lease_until INTEGER NOT NULL DEFAULT 0
        );
        CREATE UNIQUE INDEX IF NOT EXISTS active_import_operations
          ON import_operations(source, md5) WHERE status = 'pending';
        CREATE INDEX IF NOT EXISTS saved_import_hashes
          ON import_operations(source, md5) WHERE status = 'saved';
        CREATE INDEX IF NOT EXISTS saved_by_source
          ON import_operations(source) WHERE status = 'saved';
        CREATE INDEX IF NOT EXISTS unsaved_by_source
          ON import_operations(source) WHERE status != 'saved';
        CREATE TABLE IF NOT EXISTS import_review_events (
          id INTEGER PRIMARY KEY, at TEXT NOT NULL, visit_id TEXT, event TEXT NOT NULL, details TEXT NOT NULL,
          client_sequence INTEGER, client_at TEXT, UNIQUE(visit_id, client_sequence)
        );
        CREATE TABLE IF NOT EXISTS rating_audit (
          source TEXT NOT NULL, position INTEGER NOT NULL, image_id TEXT NOT NULL, md5 TEXT NOT NULL,
          x REAL NOT NULL, y REAL NOT NULL, timestamp TEXT NOT NULL, phash TEXT,
          repeat_x REAL, repeat_y REAL, reviewed_at TEXT,
          PRIMARY KEY(source,position), UNIQUE(source,image_id,md5)
        );
      `);
      if (
        !this.db.prepare("PRAGMA table_info(import_operations)").all().some(({ name }) => name === "visit_id")
      ) {
        this.db.exec("ALTER TABLE import_operations ADD COLUMN visit_id TEXT");
      }
      const indexCols = this.db.prepare("PRAGMA index_info(active_import_operations)").all();
      if (
        indexCols.length > 2 &&
        !this.db.prepare(
          "SELECT 1 FROM import_operations WHERE status = 'pending' GROUP BY source, md5 HAVING COUNT(*) > 1 LIMIT 1",
        ).get()
      ) {
        this.db.exec(`
          DROP INDEX active_import_operations;
          CREATE UNIQUE INDEX active_import_operations
            ON import_operations(source, md5) WHERE status = 'pending';
        `);
      }
      if (legacy) {
        this.db.exec(`
        INSERT INTO import_reviews(report, gallery, md5, label) SELECT report, '', md5, label FROM import_reviews_legacy;
        DROP TABLE import_reviews_legacy;
      `);
      }
    });
  }

  transaction<T>(callback: () => T): T {
    this.db.exec("BEGIN IMMEDIATE");
    try {
      const result = callback();
      this.db.exec("COMMIT");
      return result;
    } catch (error) {
      this.db.exec("ROLLBACK");
      throw error;
    }
  }

  close() {
    this.statements.clear();
    this.db.close();
  }
  reviews(report: string) {
    return new Map(
      this.db.prepare(
        "SELECT gallery, md5, label FROM import_reviews WHERE report=?",
      ).all(report)
        .map((row) => [`${row.gallery}:${row.md5}`, Number(row.label)]),
    );
  }
  review(report: string, galleries: string[], md5: string, label: number) {
    this.transaction(() => {
      const statement = this.db.prepare(`
        INSERT INTO import_reviews(report,gallery,md5,label) VALUES (?,?,?,?)
        ON CONFLICT(report,gallery,md5) DO UPDATE SET label=excluded.label
      `);
      for (const gallery of galleries) {
        statement.run(report, gallery, md5, label);
      }
    });
  }

  decidedImportHashes(source: string, hashes: string[]) {
    if (!hashes.length) return new Set<string>();
    const rows = this.db.prepare(`SELECT DISTINCT md5 FROM import_operations
      WHERE source=? AND status='saved' AND md5 IN (${hashes.map(() => "?").join(",")})`).all(
      source,
      ...hashes,
    );
    return new Set(rows.map((row) => String(row.md5)));
  }

  operations(source: string): ImportOperation[] {
    return this.statement(`
      SELECT id, source, image_id, md5, decision, expected, report, step, status, error,
        CASE WHEN status='failed' AND step=-1 THEN (
          SELECT saved.decision FROM import_operations AS saved
          WHERE saved.source=operation.source AND saved.image_id=operation.image_id
            AND saved.md5=operation.md5 AND saved.expected=operation.expected
            AND saved.status='saved' AND saved.rowid<operation.rowid
          ORDER BY saved.rowid DESC LIMIT 1
        ) END AS previous_decision
      FROM import_operations AS operation WHERE rowid IN (
        SELECT rowid FROM import_operations WHERE source=? AND status!='saved'
        UNION ALL
        SELECT saved_id FROM (
          SELECT rowid AS saved_id FROM import_operations WHERE source=? AND status='saved'
          ORDER BY rowid DESC LIMIT 10
        )
      ) ORDER BY rowid DESC
    `).all(source, source).map((row) =>
      ({
        ...row,
        expected: JSON.parse(row.expected as string),
      }) as ImportOperation
    );
  }

  recordReviewEvent(
    visitId: string | null,
    event: string,
    details: object,
    client?: { sequence: number; at: string },
  ) {
    this.statement(`
      INSERT INTO import_review_events(at,visit_id,event,details,client_sequence,client_at)
      VALUES(?,?,?,?,?,?) ON CONFLICT(visit_id,client_sequence) DO NOTHING
    `).run(
      new Date().toISOString(),
      visitId,
      event,
      JSON.stringify(details),
      client?.sequence ?? null,
      client?.at ?? null,
    );
  }

  enqueue(
    operation: Pick<
      ImportOperation,
      "id" | "source" | "image_id" | "md5" | "decision" | "expected" | "report"
    >,
    visitId: string | null = null,
    recommendation?: string,
  ) {
    return this.transaction(() => {
      const { id, source, image_id, md5, decision, report } = operation;
      const expected = JSON.stringify(operation.expected);
      const inserted = this.statement(`
        INSERT INTO import_operations(id,source,image_id,md5,decision,expected,report,visit_id)
        VALUES(?,?,?,?,?,?,?,?) ON CONFLICT DO NOTHING
      `).run(id, source, image_id, md5, decision, expected, report, visitId);
      if (inserted.changes === 1) {
        this.recordReviewEvent(visitId, "decision_queued", {
          operation_id: id,
          gallery: "streaming",
          image_id,
          md5,
          action: decision,
          recommendation,
        });
        return true;
      }
      const saved = this.statement(
        "SELECT source,image_id,md5,decision,expected FROM import_operations WHERE id=?",
      ).get(id);
      return saved?.source === source && saved.image_id === image_id &&
        saved.md5 === md5 && saved.decision === decision && saved.expected === expected;
    });
  }

  retry(source: string, id: string) {
    return this.transaction(() => {
      const row = this.statement(`
        UPDATE OR IGNORE import_operations SET status='pending',error=NULL
        WHERE source=? AND id=? AND status='failed' RETURNING visit_id,image_id,md5,decision
      `).get(source, id);
      if (!row) return false;
      const { visit_id, image_id, md5, decision } = row;
      this.recordReviewEvent(visit_id as string | null, "decision_retried", {
        operation_id: id,
        gallery: "streaming",
        image_id,
        md5,
        action: decision,
      });
      return true;
    });
  }

  claim(source: string, owner: string) {
    const now = Date.now();
    const row = this.statement(`
      UPDATE import_operations SET owner=?, lease_until=? WHERE rowid=(
        SELECT rowid FROM import_operations
        WHERE source=? AND status='pending' AND lease_until<=? ORDER BY rowid LIMIT 1
      ) RETURNING id, source, image_id, md5, decision, expected, report, step, status, error
    `).get(owner, now + 30_000, source, now);
    return row && { ...row, expected: JSON.parse(row.expected as string) } as ImportOperation | undefined;
  }

  renew(id: string, owner: string) {
    return this.statement(
      "UPDATE import_operations SET lease_until=? WHERE id=? AND owner=? AND status='pending'",
    ).run(Date.now() + 30_000, id, owner).changes === 1;
  }

  advanceOperation(id: string, owner: string, step: number) {
    return this.statement(
      "UPDATE import_operations SET step=? WHERE id=? AND owner=? AND status='pending'",
    ).run(step, id, owner).changes === 1;
  }

  finishOperation(id: string, owner: string, error: string | null) {
    this.transaction(() => {
      const row = this.statement(`
        UPDATE import_operations SET status=?,error=?,owner=NULL,lease_until=0
        WHERE id=? AND owner=? RETURNING visit_id,image_id,md5,decision
      `).get(error === null ? "saved" : "failed", error, id, owner);
      if (!row) return;
      const { visit_id, image_id, md5, decision } = row;
      this.recordReviewEvent(
        visit_id as string | null,
        error === null ? "decision_saved" : "decision_failed",
        {
          operation_id: id,
          gallery: "streaming",
          image_id,
          md5,
          action: decision,
          error,
        },
      );
    });
  }

  startRatingAudit(source: string, rows: Rating[]) {
    this.transaction(() => {
      if (this.db.prepare("SELECT 1 FROM rating_audit WHERE source=? LIMIT 1").get(source)) return;
      const add = this.db.prepare(`
        INSERT INTO rating_audit(source,position,image_id,md5,x,y,timestamp,phash) VALUES(?,?,?,?,?,?,?,?)
      `);
      for (const [index, row] of rows.entries()) {
        add.run(source, index + 1, row.image_id, row.md5, row.x, row.y, row.timestamp.trim(), row.phash ?? null);
      }
    });
  }

  ratingAuditItems(source: string, after: number) {
    const items = this.db.prepare(`
      SELECT position,image_id,md5,x,y,timestamp,phash FROM rating_audit
      WHERE source=? AND position>? AND reviewed_at IS NULL ORDER BY position
    `).all(source, after) as unknown as AuditItem[];
    return items.map(row => {
      const timestamp = row.timestamp.trim();
      return {
        ...row,
        timestamp,
        audit_identity: { source, position: row.position, md5: row.md5, original_timestamp: timestamp },
      };
    });
  }

  reviewRatingAudit(source: string, row: Rating, originalTimestamp: string, audit?: AuditIdentity) {
    originalTimestamp = originalTimestamp.trim();
    if (
      audit && (audit.source !== source || audit.md5 !== row.md5 || audit.original_timestamp.trim() !== originalTimestamp)
    ) return false;
    return this.transaction(() => {
      // Older samples may contain whitespace stripped by HTTP headers.
      const where = `source=? AND ${audit ? "position" : "image_id"}=? AND md5=?`;
      const keys = [source, audit ? audit.position : row.image_id, row.md5];
      const previous = this.db.prepare(`
        SELECT timestamp,reviewed_at,repeat_x,repeat_y FROM rating_audit WHERE ${where}
      `).get(...keys);
      if (!previous || String(previous.timestamp).trim() !== originalTimestamp) return false;
      if (previous.reviewed_at !== null) return previous.repeat_x === row.x && previous.repeat_y === row.y;
      return this.db.prepare(`
        UPDATE rating_audit SET repeat_x=?,repeat_y=?,reviewed_at=?
        WHERE ${where} AND reviewed_at IS NULL
      `).run(row.x, row.y, row.timestamp, ...keys).changes === 1;
    });
  }

  ratingAuditMetrics(source: string) {
    return this.db.prepare(`
      SELECT count(*) AS sampled, count(reviewed_at) AS reviewed,
        avg(abs(x-repeat_x)) AS mae_x, avg(abs(y-repeat_y)) AS mae_y,
        avg(repeat_x-x) AS drift_x, avg(repeat_y-y) AS drift_y
      FROM rating_audit WHERE source=?
    `).get(source);
  }

  dashboardSummary(source: string, since14dIso: string, since24hIso: string) {
    const ops = this.db.prepare(`
      SELECT
        sum(CASE WHEN status='pending' THEN 1 ELSE 0 END) AS pending_ops,
        sum(CASE WHEN status='failed' THEN 1 ELSE 0 END) AS failed_ops,
        sum(CASE WHEN status='saved' THEN 1 ELSE 0 END) AS saved_total,
        sum(CASE WHEN status='saved' AND decision IN ('import','import_train') THEN 1 ELSE 0 END) AS accepted_total,
        sum(CASE WHEN status='saved' AND decision IN ('reject','reject_train') THEN 1 ELSE 0 END) AS rejected_total
      FROM import_operations WHERE source=?
    `).get(source) as Record<string, unknown> | undefined;
    // Older events have no operation and cannot be attributed to a connection.
    const daily = this.db.prepare(`
      SELECT substr(e.at, 1, 10) AS day, count(*) AS n, sum(e.at >= ?) AS recent
      FROM import_review_events e
      LEFT JOIN import_operations o ON o.id = json_extract(e.details, '$.operation_id')
      WHERE e.event='decision_saved' AND e.at>=? AND (o.id IS NULL OR o.source=?)
      GROUP BY substr(e.at, 1, 10)
    `).all(since24hIso, since14dIso, source) as Array<{ day: string; n: number; recent: number }>;
    return {
      pending_ops: Number(ops?.pending_ops ?? 0),
      failed_ops: Number(ops?.failed_ops ?? 0),
      saved_total: Number(ops?.saved_total ?? 0),
      saved_24h: daily.reduce((sum, row) => sum + Number(row.recent), 0),
      accepted_total: Number(ops?.accepted_total ?? 0),
      rejected_total: Number(ops?.rejected_total ?? 0),
      daily_decisions: Object.fromEntries(daily.map((row) => [String(row.day), Number(row.n)])),
    };
  }
}
