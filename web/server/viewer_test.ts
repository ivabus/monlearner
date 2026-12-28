import assert from "node:assert/strict";
import { HttpError, Router } from "./http.ts";
import type { ImageRow, Monbooru } from "./monbooru.ts";
import { registerViewer, withRatingCeiling } from "./viewer.ts";

function viewer(source: Partial<Monbooru>, isSfw = () => true) {
  const router = new Router();
  registerViewer(router, () => source as Monbooru, isSfw);
  return (path: string) => router.respond(new Request(`http://localhost/api/viewer/${path}`));
}

Deno.test("rating ceilings group the entire query and omit empty groups", () => {
  assert.equal(withRatingCeiling(" cat OR dog ", "explicit"), "( cat OR dog )");
  assert.equal(withRatingCeiling("cat", "questionable"), "-rating:explicit AND ( cat )");
  assert.equal(
    withRatingCeiling("cat OR dog", "sensitive"),
    "-rating:questionable -rating:explicit AND ( cat OR dog )",
  );
  assert.equal(withRatingCeiling(" ", "general"), "-rating:sensitive -rating:questionable -rating:explicit");
  assert.equal(withRatingCeiling("", "explicit"), "");
});

const md5 = "a".repeat(32);

Deno.test("SFW thumbnails bind metadata, checksum and bytes to one gallery", async () => {
  const calls: string[] = [];
  let row: ImageRow = { id: 7, md5: md5.toUpperCase(), rating: "general" };
  const get = viewer({
    gallery: "configured",
    open(endpoint, gallery, params, options) {
      calls.push(`${gallery}/${endpoint}`);
      assert.deepEqual(params, {});
      assert.ok(options?.signal);
      return Promise.resolve(Response.json(row));
    },
    file(image, thumb, signal) {
      calls.push(`${image.gallery}/thumbnail`);
      assert.deepEqual(image, { id: "7", gallery: image.gallery, md5 });
      assert.equal(thumb, true);
      assert.ok(signal);
      return Promise.resolve({ bytes: new Uint8Array([1]), mime: "image/jpeg" });
    },
  });
  const path = `thumbnail/7/${md5}`;
  assert.equal((await get(path)).status, 200);
  assert.equal((await get(path + "?gallery=selected")).status, 200);
  assert.deepEqual(calls, [
    "configured/images/7",
    "configured/thumbnail",
    "selected/images/7",
    "selected/thumbnail",
  ]);

  row = { id: 7, md5: "b".repeat(32), rating: "general" };
  await assert.rejects(get(path), { status: 409 });
  row = { id: 7, rating: "general" };
  await assert.rejects(get(path), { status: 409 });
  row = { id: 7, md5, rating: "explicit" };
  await assert.rejects(get(path), { status: 403 });
  assert.deepEqual(calls.slice(4), Array(3).fill("configured/images/7"));
});

Deno.test("thumbnail rejects unsafe bytes when SFW turns on during fetch", async () => {
  let sfw = false;
  const get = viewer({
    gallery: "default",
    open: () => Promise.resolve(Response.json({ id: 7, md5, rating: "explicit" })),
    file() {
      sfw = true;
      return Promise.resolve({ bytes: new Uint8Array([1]), mime: "image/jpeg" });
    },
  }, () => sfw);
  await assert.rejects(get(`thumbnail/7/${md5}`), { status: 403 });
});

Deno.test("search post-filters upstream results at every ceiling, allowing unrated rows outside SFW", async () => {
  const ratings = ["general", " Sensitive ", "questionable", "explicit", null, "", "unknown"];
  const results = [
    ...ratings.map((rating, i) => ({ id: i + 1, md5, rating })),
    { id: 8, md5, file_type: "AVIF", tags: [{ category: "rating", name: "general" }] },
    { id: 9, md5, file_type: "jxl", tags: [{ category: "rating", name: "Explicit" }] },
    { id: 10, md5, file_type: "mp4", tags: [{ category: "rating", name: "general" }] },
  ];
  const get = viewer({
    galleryFor: () => "default",
    open: () => Promise.resolve(Response.json({ results, total: results.length })),
  }, () => false);
  for (
    const [max, ids] of Object.entries({
      general: ["1", "5", "6", "8"],
      sensitive: ["1", "2", "5", "6", "8"],
      questionable: ["1", "2", "3", "5", "6", "8"],
      explicit: ["1", "2", "3", "4", "5", "6", "8", "9"],
    })
  ) {
    const data = await (await get(`search?q=cat+OR+dog&max_rating=${max}`)).json();
    assert.deepEqual(data.results.map((row: ImageRow) => row.id), ids);
    assert.equal(data.results.find((row: ImageRow) => row.id === "8")?.rating, "general");
    if (max === "explicit") assert.equal(data.results.at(-1)?.rating, "explicit");
    assert.equal(data.skipped_non_photos, 1);
  }
});

Deno.test("SFW search skips non-photos, variants and unverified relations", async () => {
  const results = [
    { id: 1, md5, rating: "general", file_type: "jpg" },
    { id: 2, md5, rating: "explicit" },
    { id: 3, md5, rating: "general", file_type: "mp4" },
    { id: 4, md5, rating: "general" },
    { id: 5, md5, rating: "general" },
    { id: 6, md5, rating: "general" },
    { id: 7, md5, rating: "general" },
    { id: 8, md5, rating: null },
  ];
  const get = viewer({
    galleryFor: () => "default",
    open(endpoint, _gallery, params) {
      if (endpoint === "images/search") {
        assert.equal(params?.q, "( cat OR dog ) AND rating:general");
        return Promise.resolve(Response.json({ results, total: results.length }));
      }
      switch (endpoint) {
        case "images/1/relations":
          return Promise.resolve(Response.json({ derivative_sources: [] }));
        case "images/4/relations":
          return Promise.resolve(Response.json({ derivative_source: { id: 1 } }));
        case "images/5/relations":
          return Promise.resolve(Response.json({ derivative_sources: [1, 4] }));
        case "images/6/relations":
          throw new HttpError(502, "Unavailable");
        default:
          return Promise.resolve(Response.json({}));
      }
    },
  });
  const data = await (await get("search?q=cat+OR+dog&max_rating=explicit&skip_variants=1")).json();
  assert.deepEqual(data.results.map((row: ImageRow) => row.id), ["1"]);
  assert.equal(data.skipped_non_photos, 1);
  assert.equal(data.skipped_variants, 2);
  assert.equal(data.variant_check_failed, 2);
});

Deno.test("thumbnail rejects an ambiguous active gallery and checks MD5 even outside SFW", async () => {
  const get = viewer({
    gallery: "",
    open: () => Promise.resolve(Response.json({ id: 7, md5: "b".repeat(32) })),
    file: () => assert.fail("Unverified thumbnail must not be fetched"),
  }, () => false);
  await assert.rejects(get(`thumbnail/7/${md5}`), { status: 409, message: "Не указана галерея миниатюры." });
  await assert.rejects(get(`thumbnail/7/${md5}?gallery=selected`), { status: 409 });
});

Deno.test("filtered pages preserve pagination and relation aborts propagate", async () => {
  let abort = false;
  const get = viewer({
    galleryFor: () => "default",
    open(endpoint) {
      if (endpoint === "images/search") {
        return Promise.resolve(Response.json({
          page: 1,
          limit: 1,
          total: 2,
          results: [{ id: 7, md5, rating: "general" }],
        }));
      }
      if (abort) throw new DOMException("Cancelled", "AbortError");
      return Promise.resolve(Response.json({ derivative_sources: [3] }));
    },
  });
  const path = "search?skip_variants=1&limit=1";
  const data = await (await get(path)).json();
  assert.deepEqual(data.results, []);
  assert.equal(data.has_more, true);
  assert.equal(data.skipped_variants, 1);
  abort = true;
  await assert.rejects(get(path), { name: "AbortError" });
});
