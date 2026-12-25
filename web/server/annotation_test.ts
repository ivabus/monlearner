import assert from "node:assert/strict";
import { join } from "node:path";
import { Annotation } from "./annotation.ts";
import { digest, key, Router } from "./http.ts";
import { ImportReviews, Ratings } from "./storage.ts";

Deno.test("X/Y queue skips rated MD5s across IDs and keeps the newest rating", async () => {
  const directory = Deno.makeTempDirSync();
  try {
    const store = new Ratings(directory);
    store.configure({ token: "test", gallery: "default", query: "meta:train" });
    const rated = digest(new Uint8Array([1, 2])), freshBytes = new Uint8Array([3, 4]);
    const fresh = digest(freshBytes);
    // The latest rating can occur earlier in a CSV imported from another machine.
    Deno.writeTextFileSync(store.csvPath,
      `image_id,md5,x,y,timestamp,phash\n8,${rated},2,3,2026-12-02T00:00:00Z,\n2,${rated},5,3,2026-12-01T00:00:00Z,\n`);
    assert.equal([...store.read().values()][0].image_id, "8");
    const annotation = new Annotation(store, ["default"], () => Promise.resolve());
    const source = annotation.source();
    source.search = () => Promise.resolve({ total: 2, results: [
      { id: "100", md5: rated, gallery: "default" }, { id: "101", md5: fresh, gallery: "default" },
    ] });
    source.file = row => {
      assert.equal(row.id, "101", "already rated image must be skipped before fetching bytes");
      return Promise.resolve({ bytes: freshBytes, mime: "image/png" });
    };
    annotation.source = () => source;
    const router = new Router();
    annotation.register(router);
    const image = await router.respond(new Request("http://localhost/api/random"));
    assert.equal(image.headers.get("X-Image-MD5"), fresh);
    const edit = await router.respond(new Request("http://localhost/api/rating", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image_id: "100", md5: rated, x: -1, y: 1 }),
    }));
    assert.deepEqual(await edit.json(), { count: 1 });
    assert.equal([...store.read().values()][0].image_id, "100");
    assert.equal(store.export().trim().split(/\r?\n/).length, 2);
  } finally {
    Deno.removeSync(directory, { recursive: true });
  }
});

Deno.test("blind review serves saved identities without scores and updates an existing rating", async () => {
  const directory = Deno.makeTempDirSync();
  try {
    const store = new Ratings(directory);
    store.configure({ token: "test" });
    const data = new Uint8Array([1, 2]);
    const rating = { image_id: "2", md5: digest(data), x: 8, y: -7, timestamp: "", phash: "" };
    store.saveOne(rating);
    const annotation = new Annotation(store, ["default"], () => Promise.resolve());
    const source = annotation.source();
    source.matches = (ids) => {
      assert.deepEqual(ids, ["2"]);
      return Promise.resolve([{ id: "2", md5: rating.md5 }]);
    };
    source.file = () => Promise.resolve({ bytes: data, mime: "image/png" });
    annotation.source = () => source;
    const router = new Router();
    annotation.register(router);
    const url = "http://localhost/api/blind-review";
    const image = await router.respond(new Request(url));
    assert.equal(image.headers.get("X-Image-MD5"), rating.md5);
    assert.equal(image.headers.get("X-Rating-X"), null);
    assert.equal(image.headers.get("X-Rating-Y"), null);
    const edit = () =>
      router.respond(
        new Request("http://localhost/api/rating", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            image_id: rating.image_id,
            md5: rating.md5,
            x: -1,
            y: 1,
            review_timestamp: image.headers.get("X-Review-Timestamp"),
          }),
        }),
      );
    assert.deepEqual(await (await edit()).json(), { count: 1 });
    assert.equal(store.read().get(key(rating))!.x, -1);
    await assert.rejects(edit, { status: 409 });
    const cursor = image.headers.get("X-Image-Queue-Cursor");
    await assert.rejects(() => router.respond(new Request(url + "?after=" + cursor)), { code: "exhausted" });
  } finally {
    Deno.removeSync(directory, { recursive: true });
  }
});

Deno.test("control reassessment preserves the original rating and measures agreement", async () => {
  const directory = await Deno.makeTempDir();
  const reviews = new ImportReviews(join(directory, "state.sqlite"));
  try {
    const store = new Ratings(directory);
    store.configure({ token: "test" });
    const data = new Uint8Array([1, 2]);
    const rating = { image_id: "2", md5: digest(data), x: 8, y: -7, timestamp: "2026-01-02T03:04:05.001Z", phash: "" };
    store.saveOne(rating);
    const annotation = new Annotation(store, ["default"], () => Promise.resolve(), reviews);
    const source = annotation.source();
    source.matches = () => Promise.resolve([{ id: "2", md5: rating.md5 }]);
    source.file = () => Promise.resolve({ bytes: data, mime: "image/png" });
    annotation.source = () => source;
    const router = new Router();
    annotation.register(router);
    const url = "http://localhost/api/blind-audit";
    const image = await router.respond(new Request(url));
    assert.equal(image.headers.get("X-Audit-Review"), "1");
    assert.equal(image.headers.get("X-Rating-Y"), null);
    assert.equal(image.headers.get("X-Image-Page"), null);
    const edit = (x: number) => router.respond(new Request(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image_id: "2", md5: rating.md5, x, y: -3, review_timestamp: rating.timestamp }),
    }));
    assert.deepEqual(await (await edit(7)).json(), { sampled: 1, reviewed: 1, mae_x: 1, mae_y: 4 });
    assert.deepEqual(await (await edit(7)).json(), { sampled: 1, reviewed: 1, mae_x: 1, mae_y: 4 });
    await assert.rejects(() => edit(6), { status: 409 });
    assert.deepEqual(store.read().get(key(rating)), rating);
    await assert.rejects(() => router.respond(new Request(url)), { code: "exhausted" });
  } finally {
    reviews.close();
    await Deno.remove(directory, { recursive: true });
  }
});

Deno.test("startup connection is used for queue validation and previous image history", async () => {
  const dir = Deno.makeTempDirSync();
  try {
    const store = new Ratings(dir);
    store.configure({ query: "meta:train" });
    const source = { ...store.config, url: "http://example.invalid", gallery: "default", token: "test" };
    const router = new Router();
    new Annotation(store, ["default"], async () => {}, undefined, () => source).register(router);
    const state = async () => (await router.respond(new Request("http://localhost/api/state"))).json();
    const previous = (queued?: object) => router.respond(new Request("http://localhost/api/previous", {
      method: "POST", headers: { "content-type": "application/json" },
      body: JSON.stringify({ image_id: "7", md5: "a".repeat(32), queued }),
    }));
    assert.equal((await state()).configured, true);
    assert.equal((await previous()).status, 200);
    const queued = { image_id: "8", md5: "b".repeat(32), url: source.url, source_gallery: source.gallery,
      query: store.config.query };
    assert.equal((await previous(queued)).status, 200);
    assert.equal((await state()).can_go_back, true);
    assert.equal(store.previous(source)?.image_id, "7");
    assert.equal(store.previous(), null);
    source.url = "http://another.invalid";
    assert.equal((await state()).can_go_back, false);
    await assert.rejects(previous(queued), { status: 409, code: "queue_scope" });
    assert.equal(store.config.token, "");
  } finally {
    Deno.removeSync(dir, { recursive: true });
  }
});
