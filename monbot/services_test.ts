import { day, expiryTime } from "./expiry.ts";
import { type Image, Scorer } from "./services.ts";

Deno.test("score lookup sends MD5 and SHA-256, preserving positions of misses", async () => {
  const image: Image = {
    id: 1,
    md5: "a".repeat(32),
    sha256: "b".repeat(64),
    canonical_path: "image.png",
    is_inbox: true,
    tags: [],
  };
  const miss = { ...image, md5: "c".repeat(32), sha256: "d".repeat(64) };
  const scorer = new Scorer("http://localhost", "test", (_input, init) => {
    const expected = [{ md5: image.md5, sha256: image.sha256 }, {
      md5: miss.md5,
      sha256: miss.sha256,
    }];
    if (init?.body !== JSON.stringify(expected)) {
      throw new Error("incorrect lookup keys");
    }
    return Promise.resolve(Response.json({
      revision: "rev-1",
      results: [{ sha256: image.sha256, import_score: 0.7 }, {
        sha256: miss.sha256,
        cache_miss: true,
      }],
    }));
  });
  const result = await scorer.scores([
    { ...image, md5: undefined },
    image,
    miss,
  ]);
  if (
    result[0] !== undefined || result[1]?.import_score !== 0.7 ||
    result[1]?.revision !== "rev-1" || scorer.revision !== "rev-1" ||
    result[2] !== undefined
  ) {
    throw new Error("incorrect batch result mapping");
  }
});

Deno.test("expiryTime enforces tiered retention and all 5 protected meta tags", () => {
  const base: Image = {
    id: 1,
    sha256: "a".repeat(64),
    canonical_path: "image.jpg",
    is_inbox: true,
    ingested_at: "2026-12-01T00:00:00Z",
    tags: [],
  };
  const ingested = Date.parse(base.ingested_at!);
  if (expiryTime(base, "rejected") !== ingested + 2 * day) {
    throw new Error("rejected should expire in 2 days");
  }
  if (expiryTime(base, "recommended") !== ingested + 5 * day) {
    throw new Error("recommended should expire in 5 days");
  }
  if (expiryTime(base, "uncertain") !== ingested + 5 * day) {
    throw new Error("uncertain should expire in 5 days");
  }
  if (expiryTime(base, "unavailable") !== undefined) {
    throw new Error("unscored images should not expire");
  }
  for (
    const name of ["train", "import", "no_import", "train_import", "validation"]
  ) {
    const protectedImg = { ...base, tags: [{ category: "meta", name }] };
    if (expiryTime(protectedImg, "rejected") !== undefined) {
      throw new Error(`meta:${name} should protect from expiry`);
    }
  }
});
