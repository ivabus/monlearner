import assert from "node:assert/strict";
import { DatabaseSync } from "node:sqlite";
import { join } from "node:path";
import { ImportReviews, Ratings } from "./storage.ts";

const MD5 = "19cb9aafeb488168d2613d87480fb5f5";

Deno.test("operation polls retain all unsaved rows and only the ten newest saves in the same source", () => {
  const reviews = new ImportReviews(":memory:");
  try {
    const enqueue = (id: string, source = "one") => assert.ok(reviews.enqueue({
      id, source, md5: MD5, image_id: "1", decision: id, expected: { import: true }, report: null,
    }));
    for (const id of ["original", "failed", ...Array.from({ length: 12 }, (_, i) => String(i))]) {
      enqueue(id);
      assert.equal(reviews.claim("one", "worker")?.id, id);
      reviews.finishOperation(id, "worker", id === "failed" ? "failed" : null);
    }
    enqueue("pending");
    enqueue("other", "two");
    const rows = reviews.operations("one");
    assert.deepEqual(rows.map(row => row.id), ["pending", "11", "10", "9", "8", "7", "6", "5", "4", "3", "2", "failed"]);
    assert.equal(rows.at(-1)?.previous_decision, "original");
    assert.deepEqual(reviews.operations("two").map(row => row.id), ["other"]);
    assert.deepEqual(reviews.operations("one"), rows);
  } finally {
    reviews.close();
  }
});

Deno.test("deduplication keeps an older pHash across ID changes and CSV rewrites in either order", () => {
  const dir = Deno.makeTempDirSync();
  try {
    const store = new Ratings(dir);
    const older = `1,${MD5},2,3,2026-01-01T10:00:00,ABCDEF000000000F`;
    const newer = `2,${MD5},4,5,2026-01-01T11:00:00,`;
    for (const rows of [[older, newer], [newer, older]]) {
      Deno.writeTextFileSync(store.csvPath, ["image_id,md5,x,y,timestamp,phash", ...rows, ""].join("\n"));
      assert.equal(store.getByMd5(MD5)?.phash, "abcdef000000000f");
      store.update(() => {});
      assert.deepEqual(store.export().trim().split(/\r?\n/), [
        "image_id,md5,x,y,timestamp,phash", newer + "abcdef000000000f",
      ]);
    }
    store.update(rows => {
      rows.set(`3:${MD5}`, { image_id: "3", md5: MD5, x: 0, y: 1, timestamp: "2026-01-02", phash: "" });
    });
    assert.equal(new Ratings(dir).getByMd5(MD5)?.phash, "abcdef000000000f");
  } finally {
    Deno.removeSync(dir, { recursive: true });
  }
});

Deno.test("audit drift averages signed differences over reviewed rows only", () => {
  const reviews = new ImportReviews(":memory:");
  try {
    const rows = [1, 2, 3].map(i => ({
      image_id: String(i), md5: String(i).repeat(32), timestamp: "", x: 1, y: 2,
    }));
    reviews.startRatingAudit("source", rows);
    assert.equal(reviews.ratingAuditMetrics("source")?.drift_x, null);
    assert.ok(reviews.reviewRatingAudit("source", { ...rows[0], x: 4, y: -3 }, ""));
    assert.ok(reviews.reviewRatingAudit("source", { ...rows[1], x: 0, y: 3 }, ""));
    assert.deepEqual({ ...reviews.ratingAuditMetrics("source") }, {
      sampled: 3, reviewed: 2, mae_x: 2, mae_y: 3, drift_x: 1, drift_y: -2,
    });
  } finally {
    reviews.close();
  }
});

Deno.test("reads and edits MonScorer CSV without dropping legacy pHash", () => {
  const directory = Deno.makeTempDirSync();
  try {
    const ratingsFile = join(directory, "ratings.csv");
    Deno.writeTextFileSync(ratingsFile, `image_id,md5,x,y\r\n1,${MD5},2,3\r\n`);
    Deno.writeTextFileSync(
      join(directory, "rating-phashes.csv"),
      `image_id,md5,phash\r\n1,${MD5},000000000000000f\r\n`,
    );
    const store = new Ratings(directory);
    const id = { image_id: "1", md5: MD5 };
    store.update(ratings => store.change(ratings, [{ ...id, x: -3, y: 1, previous: { x: 2, y: 3 } }]));
    const newStore = new Ratings(directory);
    const saved = newStore.read().get(`1:${MD5}`)!;
    assert.equal(saved.phash, "000000000000000f");
    assert.equal(saved.x, -3);
    assert.throws(() => newStore.change(newStore.read(), [{ ...id, x: 0, y: 0, previous: { x: 2, y: 3 } }]), {
      status: 409,
    });
  } finally {
    Deno.removeSync(directory, { recursive: true });
  }
});

Deno.test("single saves preserve CSV edits, cached snapshots and one row per MD5", () => {
  const dir = Deno.makeTempDirSync();
  try {
    const store = new Ratings(dir);
    const row = { image_id: "1", md5: MD5, x: 1, y: 1, timestamp: "2026-01-01", phash: "" };
    assert.equal(store.saveOne(row), 1);
    assert.equal(store.saveOne({ ...row, image_id: "2", md5: "a".repeat(32) }), 2);
    assert.equal(store.size, 2);
    assert.deepEqual([...store.md5s()], [MD5, "a".repeat(32)]);
    store.read().get(`1:${MD5}`)!.x = 7;
    assert.equal(store.getByMd5(MD5)?.x, 1);
    assert.equal(store.saveOne({ ...row, x: 3, timestamp: "2026-01-02" }), 2);
    const edited = store.export().replace(",3,1,", ",5,1,");
    Deno.writeTextFileSync(store.csvPath, edited);
    assert.equal(store.getByMd5(MD5)?.x, 5);
    assert.equal(edited.trim().split(/\r?\n/).length, 3);
    Deno.removeSync(store.csvPath);
    assert.deepEqual([...store.md5s()], []);
    assert.equal(store.size, 0);
  } finally {
    Deno.removeSync(dir, { recursive: true });
  }
});

Deno.test("migrates import decisions and recovers an interrupted legacy rating edit", () => {
  const directory = Deno.makeTempDirSync();
  try {
    const sqlite = join(directory, "state.sqlite");
    const db = new DatabaseSync(sqlite);
    db.exec(`
      CREATE TABLE import_reviews (report TEXT, md5 TEXT, label INTEGER, PRIMARY KEY(report, md5));
      CREATE TABLE rating_commits (operation TEXT PRIMARY KEY);
    `);
    db.prepare("INSERT INTO import_reviews(report, md5, label) VALUES (?, ?, ?)").run("report", MD5, 1);
    db.close();

    const ratingsFile = join(directory, "ratings.csv");
    const timestamp = "2026-01-02T03:04:05.001Z";
    Deno.writeTextFileSync(ratingsFile, `image_id,md5,x,y,timestamp,phash\r\n1,${MD5},6,4,${timestamp},\r\n`);
    const journal = join(directory, "pending-rating-batch.json");
    Deno.writeTextFileSync(
      journal,
      JSON.stringify({
        dataset: sqlite,
        operation: "interrupted",
        changes: [[["1", MD5], { x: 1, y: 2, timestamp: "", phash: "" }, {
          x: 6,
          y: 4,
          timestamp,
          phash: "",
        }]],
      }),
    );
    const ratings = new Ratings(directory);
    ratings.recoverLegacyEdit();
    assert.equal(ratings.read().get(`1:${MD5}`)?.x, 1);
    assert.throws(() => Deno.statSync(journal), Deno.errors.NotFound);

    const reviews = new ImportReviews(sqlite);
    try {
      assert.equal(reviews.reviews("report").get(`:${MD5}`), 1);
      reviews.review("report", ["default", "streaming"], MD5, 0);
      assert.equal(reviews.reviews("report").get(`default:${MD5}`), 0);
      assert.equal(reviews.reviews("report").get(`streaming:${MD5}`), 0);
    } finally {
      reviews.close();
    }
  } finally {
    Deno.removeSync(directory, { recursive: true });
  }
});

Deno.test("ratings use UTC time and CSV order for equal timestamps across time zones", () => {
  const dir = Deno.makeTempDirSync();
  try {
    const store = new Ratings(dir);
    const stamps = ["2026-01-02T10:00:00+03:00", "2026-01-02T08:00:00Z", "2026-01-02T07:30:00", "", "invalid"];
    const rows = stamps.map((stamp, i) => `${i + 1},${MD5},1,2,${stamp},\n`);
    Deno.writeTextFileSync(store.csvPath, "image_id,md5,x,y,timestamp,phash\n" + rows.join(""));
    assert.equal(store.getByMd5(MD5)?.image_id, "2");
    Deno.writeTextFileSync(store.csvPath, `6,${MD5},1,2,2026-01-02T11:00:00.000999+03:00,\n`, { append: true });
    assert.equal(store.getByMd5(MD5)?.image_id, "6");
  } finally {
    Deno.removeSync(dir, { recursive: true });
  }
});

Deno.test("concurrent rating writers preserve single saves and batch edits", async () => {
  const dir = Deno.makeTempDirSync();
  const url = new URL("./testdata/ratings-writer.ts", import.meta.url);
  const workers = Array.from({ length: 2 }, () => new Worker(url.href, { type: "module" }));
  try {
    await Promise.all(workers.map((worker, index) => new Promise<void>((resolve, reject) => {
      worker.onmessage = () => resolve();
      worker.onerror = event => { event.preventDefault(); reject(new Error(event.message)); };
      worker.postMessage({ dir, offset: index * 40 });
    })));
    const rows = new Ratings(dir).read();
    assert.equal(rows.size, 80);
    for (const row of rows.values()) assert.equal(row.x, Number(row.image_id) % 2 ? 1 : 3);
  } finally {
    for (const worker of workers) worker.terminate();
    Deno.removeSync(dir, { recursive: true });
  }
});
