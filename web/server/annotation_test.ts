import assert from "node:assert/strict";
import { join } from "node:path";
import { Annotation } from "./annotation.ts";
import { digest, IMAGE_QUERY, key, Router } from "./http.ts";
import { Inference } from "./inference.ts";
import { registerSfw } from "./main.ts";
import { registerModels } from "./model-routes.ts";
import { Monbooru } from "./monbooru.ts";
import { SfwState } from "./sfw.ts";
import { DEFAULT_SOURCE, ImportReviews, Ratings } from "./storage.ts";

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
    const read = store.read;
    store.read = () => { throw new Error("Queue validation must use the MD5 index"); };
    const state = await (await router.respond(new Request("http://localhost/api/state"))).json();
    assert.equal(state.count, 1);
    assert.equal(state.can_go_back, true);
    assert.deepEqual(await annotation.progress(source, ""), { total: 2, rated: 1 });
    const image = await router.respond(new Request("http://localhost/api/random"));
    assert.equal(image.headers.get("X-Image-MD5"), fresh);
    await assert.rejects(router.respond(new Request("http://localhost/api/previous", {
      method: "POST", headers: { "content-type": "application/json" },
      body: JSON.stringify({
        image_id: "101", md5: fresh,
        queued: { image_id: "100", md5: rated, url: store.config.url, source_gallery: "default", query: "meta:train" },
      }),
    })), { status: 409, code: "queue_stale" });
    store.read = read;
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

Deno.test("Two first ratings for the same MD5 across image IDs commit only once", async () => {
  const dir = Deno.makeTempDirSync();
  try {
    const md5 = "a".repeat(32);
    const save = (image_id: string, expected_unrated: unknown) => {
      const store = new Ratings(dir), router = new Router();
      new Annotation(store, [], async () => {}).register(router);
      return router.respond(new Request("http://localhost/api/rating", {
        method: "POST", headers: { "content-type": "application/json" },
        body: JSON.stringify({ image_id, md5, x: Number(image_id), y: 1, expected_unrated }),
      }));
    };
    const results = await Promise.allSettled([save("1", true), save("2", true)]);
    const winner = results.findIndex(r => r.status === "fulfilled");
    assert.notEqual(winner, -1);
    const conflict = results[1 - winner];
    assert(conflict.status === "rejected" && conflict.reason.status === 409);
    assert.equal(new Ratings(dir).getByMd5(md5)?.x, winner + 1);
    await assert.rejects(save("3", "true"), { status: 400 });
    assert.equal((await save("3", false)).status, 200);
    assert.equal(new Ratings(dir).getByMd5(md5)?.x, 3);
  } finally {
    Deno.removeSync(dir, { recursive: true });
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
    const summary = { sampled: 1, reviewed: 1, mae_x: 1, mae_y: 4, drift_x: -1, drift_y: 4 };
    assert.deepEqual(await (await edit(7)).json(), summary);
    assert.deepEqual(await (await edit(7)).json(), summary);
    await assert.rejects(() => edit(6), { status: 409 });
    assert.deepEqual(store.read().get(key(rating)), rating);
    await assert.rejects(() => router.respond(new Request(url)), { code: "exhausted" });
  } finally {
    reviews.close();
    await Deno.remove(directory, { recursive: true });
  }
});

Deno.test("control reassessment follows an MD5 to a new gallery ID and guards the sampled revision", async () => {
  const dir = Deno.makeTempDirSync();
  const reviews = new ImportReviews(join(dir, "state.sqlite"));
  try {
    const store = new Ratings(dir);
    store.configure({ token: "test", gallery: "streaming" });
    const bytes = new Uint8Array([9, 8, 7]), md5 = digest(bytes);
    const original = { image_id: "2", md5, x: -1, y: 4, timestamp: " 2026-02-01T10:00:00\t", phash: "" };
    store.saveOne(original);
    const annotation = new Annotation(store, ["streaming", "default"], async () => {}, reviews);
    const source = annotation.source();
    source.matches = (ids, field) => {
      assert.deepEqual(ids, [field === "id" ? "2" : md5]);
      return Promise.resolve(field === "id"
        ? [{ id: "2", md5: "a".repeat(32), gallery: "streaming" }]
        : [{ id: "99", md5, gallery: "default" }]);
    };
    source.file = row => {
      assert.equal(row.id, "99");
      return Promise.resolve({ bytes, mime: "image/png" });
    };
    annotation.source = () => source;
    const router = new Router();
    annotation.register(router);
    const url = "http://localhost/api/blind-audit";
    const { headers } = await router.respond(new Request(url));
    assert.equal(headers.get("X-Image-Id"), "99");
    assert.equal(headers.get("X-Image-Gallery"), "default");
    const audit = JSON.parse(headers.get("X-Audit-Identity")!);
    assert.equal(headers.get("X-Review-Timestamp"), original.timestamp.trim());
    assert.deepEqual(audit, { source: source.url, position: 1, md5, original_timestamp: original.timestamp.trim() });
    const post = (audit_identity: unknown, extra = {}) => router.respond(new Request(url, {
      method: "POST", headers: { "content-type": "application/json" },
      body: JSON.stringify({ image_id: "99", md5, x: 2, y: 2, audit_identity, ...extra }),
    }));
    for (const change of [{ source: "other" }, { position: 2 }, { md5: "a".repeat(32) }, { original_timestamp: "" }]) {
      await assert.rejects(post({ ...audit, ...change }), { status: 409 });
    }
    await assert.rejects(post({ ...audit, position: "1" }), { status: 400 });
    await assert.rejects(post(audit, { review_timestamp: "" }), { status: 409 });
    const summary = { sampled: 1, reviewed: 1, mae_x: 3, mae_y: 2, drift_x: 3, drift_y: -2 };
    assert.deepEqual(await (await post(audit)).json(), summary);
    assert.deepEqual(await (await post({ ...audit, original_timestamp: original.timestamp }, {
      review_timestamp: headers.get("X-Review-Timestamp"),
    })).json(), summary);
    assert.deepEqual(await (await post(audit, { review_timestamp: original.timestamp })).json(), summary);
    await assert.rejects(post(audit, { y: 3 }), { status: 409 });
    assert.deepEqual(await (await router.respond(new Request(url + "/metrics"))).json(), summary);
    assert.deepEqual(store.getByMd5(md5), original);
  } finally {
    reviews.close();
    Deno.removeSync(dir, { recursive: true });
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

Deno.test("saved image routes follow the MD5 when the old ID belongs to another image", async () => {
  const dir = Deno.makeTempDirSync();
  const reviews = new ImportReviews(join(dir, "reviews.sqlite"));
  try {
    const store = new Ratings(dir), sfw = new SfwState(dir), router = new Router();
    store.configure({ token: "test", gallery: "default" });
    const bytes = new Uint8Array([9, 8, 7]), md5 = digest(bytes);
    const original = { image_id: "2", md5, x: -1, y: 4, timestamp: "" };
    store.saveOne(original);
    const annotation = new Annotation(store, ["default"], async () => {}, reviews,
      undefined, undefined, undefined, () => sfw.enabled());
    const source = annotation.source();
    const matches: (string | undefined)[] = [];
    source.matches = (values, field) => {
      matches.push(field);
      assert.deepEqual(values, [field === "id" ? original.image_id : md5]);
      return Promise.resolve(field === "id"
        ? [{ id: 2, md5: "a".repeat(32), rating: "general" }]
        : [{ id: 99, md5: md5.toUpperCase(), rating: "general" }]);
    };
    source.file = row => {
      assert.equal(row.id, 99);
      return Promise.resolve({ bytes, mime: "image/png" });
    };
    annotation.source = () => source;
    annotation.register(router);
    registerModels(router, new Inference(dir, []), () => source, () => source, sfw);
    const get = (path: string) => router.respond(new Request("http://localhost/api/" + path));
    const { sfw_epoch, sfw_version } = await (await get("state")).json();
    sfw.set(true);
    const currentScope = `sfw_epoch=${sfw_epoch}&sfw_version=${sfw.version()}`;
    const paths = ["blind-audit", "previous", `previous/2/${md5}`, `image/2/${md5}`];
    for (const path of ["blind-audit", "previous"]) {
      await assert.rejects(router.respond(new Request(
        `http://localhost/api/${path}?sfw_epoch=${sfw_epoch}&sfw_version=${sfw_version}`,
        { method: "POST", headers: { "content-type": "application/json" }, body: "{}" },
      )), { status: 403 });
    }
    for (const path of paths) {
      matches.length = 0;
      for (const scope of [
        `sfw_epoch=${sfw_epoch}&sfw_version=${sfw_version}`,
        `sfw_epoch=old&sfw_version=${sfw.version()}`,
        `sfw_version=${sfw.version()}`,
      ]) {
        await assert.rejects(get(`${path}?${scope}`), { status: 403 });
      }
      assert.deepEqual(matches, []);
      const { headers } = await get(`${path}?${currentScope}`);
      assert.equal(headers.get("X-SFW-Epoch"), sfw_epoch);
      assert.equal(headers.get("X-SFW-Version"), String(sfw.version()));
      assert.equal(headers.get("X-Image-Id"), "99");
      assert.equal(headers.get("X-Image-MD5"), md5);
      assert.deepEqual(matches, ["id", "md5"]);
    }
    store.remember({ ...original, gallery: "", point: [original.x, original.y] });
    for (const path of ["previous", "blind-review"]) {
      assert.equal((await get(path)).headers.get("X-Image-Id"), "99");
    }
  } finally {
    reviews.close();
    Deno.removeSync(dir, { recursive: true });
  }
});

Deno.test("SFW rejects X/Y writes affecting a hidden or unverifiable MD5", async () => {
  const dir = Deno.makeTempDirSync();
  const reviews = new ImportReviews(join(dir, "reviews.sqlite"));
  try {
    const store = new Ratings(dir), sfw = new SfwState(dir), router = new Router();
    const allowed = { image_id: "1", md5: "1".repeat(32), x: 1, y: 2, timestamp: "", phash: "1".repeat(16) };
    const hidden = { ...allowed, image_id: "2", md5: "2".repeat(32) };
    store.saveOne(allowed);
    store.saveOne(hidden);
    const annotation = new Annotation(store, ["default"], async () => {}, reviews);
    const source = annotation.source();
    let rows = [
      { id: 9, md5: allowed.md5, tags: [{ category: "rating", name: "general" }] },
      { id: 2, md5: hidden.md5, rating: "explicit" },
    ];
    let changeDuringLookup = false;
    source.matches = (hashes, field, query, signal) => {
      assert.equal(field, "md5");
      assert.equal(query, "rating:general");
      assert.ok(signal);
      if (changeDuringLookup) {
        sfw.set(false);
        sfw.set(true);
      }
      return Promise.resolve(rows.filter(row => hashes.includes(row.md5)));
    };
    annotation.source = () => source;
    annotation.register(router);
    registerModels(router, new Inference(dir, []), () => source, () => source, sfw);
    sfw.set(true);
    const post = (path: string, body: object) => router.respond(new Request("http://localhost/api/" + path, {
      method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body),
    }));
    const original = store.export();
    for (const [path, body] of [
      ["rating", { ...hidden, x: 8 }],
      ["rating-edit", { entries: [{ ...hidden, changes: { x: 8 } }] }],
      ["rating-pair", { entries: [allowed, hidden], x: 8 }],
      ["rating-restore", { ...hidden }],
      ["rating-restore", { ...allowed, kept: { ...hidden, previous: { ...hidden, x: 8 }, current: hidden } }],
      ["blind-audit", { ...hidden, review_timestamp: "" }],
    ] as const) {
      await assert.rejects(post(path, body), { status: 403 });
      assert.equal(store.export(), original);
    }
    rows = [];
    await assert.rejects(post("rating", allowed), { status: 403 });
    assert.equal(store.export(), original);
    rows = [{ id: 9, md5: allowed.md5, rating: "general" }];
    changeDuringLookup = true;
    await assert.rejects(post("rating", { ...allowed, x: 8 }), { status: 403 });
    assert.equal(store.export(), original);
    changeDuringLookup = false;
    assert.equal((await post("rating", { ...allowed, x: 8 })).status, 200);
    assert.equal(store.getByMd5(allowed.md5)?.x, 8);
    sfw.set(false);
    assert.equal((await post("rating", { ...hidden, x: 8 })).status, 200);
    assert.equal(store.getByMd5(hidden.md5)?.x, 8);
  } finally {
    reviews.close();
    Deno.removeSync(dir, { recursive: true });
  }
});

Deno.test("Prefetched images require the same SFW version and server epoch on queue handoff", async () => {
  const dir = Deno.makeTempDirSync();
  try {
    const store = new Ratings(dir);
    store.configure({ token: "test", gallery: "default" });
    const bytes = new Uint8Array([5]), md5 = digest(bytes);
    let sfw = new SfwState(dir);
    const start = () => {
      const router = new Router();
      const annotation = new Annotation(
        store, ["default"], async () => {}, undefined, undefined, undefined, undefined, () => sfw.enabled(),
      );
      const source = annotation.source();
      annotation.source = () => source;
      source.search = () => Promise.resolve({ results: [{ id: "2", md5, gallery: "default", rating: "general" }] });
      source.file = () => Promise.resolve({ bytes, mime: "image/png" });
      annotation.register(router);
      registerModels(router, new Inference(dir, []), () => source, () => source, sfw);
      return router;
    };
    let router = start();
    const get = (path: string) => router.respond(new Request("http://localhost/api/" + path));
    const previous = (scope: object) => router.respond(new Request("http://localhost/api/previous", {
      method: "POST", headers: { "content-type": "application/json" },
      body: JSON.stringify({
        image_id: "1", md5: "b".repeat(32),
        queued: { image_id: "2", md5, query: "", url: store.config.url, source_gallery: "default", ...scope },
      }),
    }));
    const stale = { status: 409, code: "queue_scope" };
    const { sfw_epoch, sfw_version } = await (await get("state")).json();
    const image = await get("random");
    assert.equal(image.headers.get("X-SFW-Epoch"), sfw.epoch());
    assert.equal(image.headers.get("X-SFW-Version"), "0");
    await assert.rejects(previous({}), stale);
    const pending = get("queue");
    sfw.set(true);
    sfw.set(false);
    await assert.rejects(pending, stale);
    await assert.rejects(previous({ sfw_epoch, sfw_version }), stale);
    await assert.rejects(get(`queue?sfw_epoch=${sfw_epoch}&sfw_version=0`), stale);
    const version = sfw.version();
    sfw = new SfwState(dir);
    router = start();
    await assert.rejects(previous({ sfw_epoch, sfw_version: version }), stale);
    assert.equal(store.previous(), null);
    assert.equal((await previous({ sfw_epoch: sfw.epoch(), sfw_version: version })).status, 200);
    assert.equal(store.previous()?.image_id, "1");
  } finally {
    Deno.removeSync(dir, { recursive: true });
  }
});

Deno.test("An empty prefetch still validates the original scope before writing history", async () => {
  const dir = Deno.makeTempDirSync();
  try {
    const store = new Ratings(dir), sfw = new SfwState(dir), router = new Router();
    store.configure({ token: "test" });
    const annotation = new Annotation(store, [], async () => {});
    annotation.register(router);
    const source = () => annotation.source();
    registerModels(router, new Inference(dir, []), source, source, sfw);
    const state = async () => (await router.respond(new Request("http://localhost/api/state"))).json();
    const previous = (scope: object) => router.respond(new Request("http://localhost/api/previous", {
      method: "POST", headers: { "content-type": "application/json" },
      body: JSON.stringify({ image_id: "1", md5: "a".repeat(32), ...scope }),
    }));
    const { sfw_epoch, sfw_version, sfw: initial } = await state();
    assert.equal(initial, false);
    sfw.set(true);
    const stale = { status: 409, code: "queue_scope" };
    await assert.rejects(previous({}), stale);
    await assert.rejects(previous({ sfw_epoch, sfw_version }), stale);
    await assert.rejects(previous({ sfw_epoch: "old", sfw_version: sfw.version() }), stale);
    const current = { sfw: true, sfw_epoch: sfw.epoch(), sfw_version: sfw.version() };
    await assert.rejects(previous({ sfw_epoch, sfw_version, queued: {
      image_id: "2", md5: "b".repeat(32), query: "", url: store.config.url, source_gallery: "", ...current,
    } }), stale);
    assert.equal(store.previous(), null);
    const recovered = await state();
    for (const [field, value] of Object.entries(current)) assert.equal(recovered[field], value);
    assert.deepEqual(await (await previous(current)).json(), { can_go_back: true, ...current });
    assert.equal(store.previous()?.image_id, "1");
  } finally {
    Deno.removeSync(dir, { recursive: true });
  }
});

Deno.test("Failed random and queue fetches report scope changes before exhaustion or upstream errors", async () => {
  const dir = Deno.makeTempDirSync();
  try {
    const store = new Ratings(dir), sfw = new SfwState(dir), router = new Router();
    store.configure({ token: "test" });
    const annotation = new Annotation(store, [], async () => {});
    const source = annotation.source();
    annotation.source = () => source;
    annotation.register(router);
    registerModels(router, new Inference(dir, []), () => source, () => source, sfw);
    const get = (path: string) => router.respond(new Request("http://localhost/api/" + path));
    for (const path of ["random", "queue"]) {
      source.search = () => {
        sfw.set(true);
        sfw.set(false);
        return path === "random" ? Promise.resolve({ results: [] }) : Promise.reject(new Error("offline"));
      };
      await assert.rejects(get(path), { status: 409, code: "queue_scope" });
    }
    source.search = () => Promise.resolve({ results: [] });
    await assert.rejects(get("queue"), { status: 404, code: "empty_query" });
  } finally {
    Deno.removeSync(dir, { recursive: true });
  }
});

Deno.test("SFW protects queue, saved history, blind reviews and direct image requests across toggles", async () => {
  const dir = Deno.makeTempDirSync();
  const reviews = new ImportReviews(join(dir, "reviews.sqlite"));
  const open = Monbooru.prototype.open;
  try {
    const store = new Ratings(dir);
    store.configure({ token: "test", gallery: "default" });
    const images = ["explicit", "general"].map((rating, i) => {
      const bytes = new Uint8Array([i + 1]);
      return { id: String(i + 1), md5: digest(bytes), rating, bytes };
    });
    const [hidden, allowed] = images;
    const sfw = new SfwState(dir);
    const annotation = new Annotation(
      store, ["default"], async () => {}, reviews, undefined, undefined, undefined, () => sfw.enabled(),
    );
    const router = new Router();
    annotation.register(router);
    const get = (path: string) => router.respond(new Request("http://localhost/api/" + path));
    const queries: string[] = [];
    const files: string[] = [];
    Monbooru.prototype.open = (endpoint, gallery, params) => {
      assert.equal(gallery, "default");
      if (endpoint === "images/search") {
        const q = String(params?.q);
        queries.push(q);
        const results = images.map(({ id, md5, rating }) => ({ id, md5, rating }));
        return Promise.resolve(Response.json({ results, total: q.includes("rating:general") ? 1 : 2 }));
      }
      const image = images.find(row => endpoint === `images/${row.id}/file`);
      assert.ok(image);
      files.push(image.id);
      return Promise.resolve(new Response(image.bytes, { headers: { "content-type": "image/png" } }));
    };

    assert.equal((await get("random")).headers.get("X-Image-MD5"), hidden.md5);
    assert.deepEqual(await (await get("query-progress")).json(), { total: 2, rated: 0 });
    queries.length = files.length = 0;
    sfw.set(true);
    assert.deepEqual(await (await get("query-progress")).json(), { total: 1, rated: 0 });
    for (const path of ["random", "queue?query=cat%20OR%20dog"]) {
      assert.equal((await get(path)).headers.get("X-Image-MD5"), allowed.md5);
    }
    for (const image of images) {
      store.saveOne({
        image_id: image.id, md5: image.md5, x: 1, y: 2, phash: "",
        timestamp: `2026-01-0${3 - Number(image.id)}T00:00:00Z`,
      });
    }
    store.remember({ image_id: hidden.id, md5: hidden.md5, gallery: "default", point: null });
    for (const path of ["previous", "blind-review", "blind-audit"]) {
      assert.equal((await get(path)).headers.get("X-Image-MD5"), allowed.md5);
    }
    for (const path of ["previous", "image"]) {
      await assert.rejects(() => get(`${path}/${hidden.id}/${hidden.md5}?gallery=default`), { status: 404 });
      const image = await get(`${path}/${allowed.id}/${allowed.md5}?gallery=default`);
      assert.deepEqual(new Uint8Array(await image.arrayBuffer()), allowed.bytes);
    }
    await assert.rejects(() => get("random?query=" + hidden.md5), { status: 404 });
    assert.ok(queries.every(q => q.endsWith(" AND rating:general")));
    assert.ok(files.every(id => id === allowed.id));

    await router.respond(new Request("http://localhost/api/source", {
      method: "POST", headers: { "content-type": "application/json" },
      body: JSON.stringify(store.config),
    }));
    assert.equal(queries.at(-1), IMAGE_QUERY);
    assert.equal(annotation.source().sfw, true);
    sfw.set(false);
    assert.equal((await get(`image/${hidden.id}/${hidden.md5}`)).headers.get("X-Image-MD5"), hidden.md5);
  } finally {
    Monbooru.prototype.open = open;
    reviews.close();
    Deno.removeSync(dir, { recursive: true });
  }
});

Deno.test("SFW queue skips unverifiable originals and advances past a partially filtered page", async () => {
  const dir = Deno.makeTempDirSync();
  try {
    const store = new Ratings(dir);
    store.configure({ token: "test" });
    const bytes = new Uint8Array([9]), md5 = digest(bytes);
    const warmed: string[] = [];
    const annotation = new Annotation(
      store, ["default"], hash => Promise.resolve(warmed.push(hash)),
      undefined, undefined, undefined, undefined, () => true,
    );
    const source = annotation.source();
    annotation.source = () => source;
    const pages: number[] = [];
    source.open = (endpoint, _gallery, params) => {
      assert.equal(endpoint, "images/search");
      const page = Number(params?.page);
      pages.push(page);
      const results = page === 1
        ? Array.from({ length: 40 }, (_, i) => ({
          id: i + 1, md5: i === 1 ? undefined : "a".repeat(32),
          is_missing: i > 1, rating: i === 39 ? "explicit" : "general",
        }))
        : [{ id: 41, rating: "general", md5: md5.toUpperCase() }];
      return Promise.resolve(Response.json({ results }));
    };
    source.file = row => Promise.resolve({
      bytes: row.id === 41 ? bytes : new Uint8Array([1]), mime: "image/png",
    });
    const router = new Router();
    annotation.register(router);
    for (const path of ["random", "queue"]) {
      const image = await router.respond(new Request("http://localhost/api/" + path));
      assert.equal(image.headers.get("X-Image-MD5"), md5);
      assert.equal(image.headers.get("X-Image-Queue-Cursor"), "2:0:0");
      assert.deepEqual(new Uint8Array(await image.arrayBuffer()), bytes);
    }
    assert.deepEqual(pages, [1, 2, 1, 2]);
    assert.deepEqual(warmed, [md5, md5]);
  } finally {
    Deno.removeSync(dir, { recursive: true });
  }
});

Deno.test("failed SFW writes preserve the last committed value and version", () => {
  const dir = Deno.makeTempDirSync();
  try {
    const state = new SfwState(dir);
    state.set(true);
    state.set(true);
    assert.equal(state.version(), 2);
    const path = join(dir, "sfw.json");
    Deno.removeSync(path);
    Deno.mkdirSync(path); // Force the atomic rename to fail, even with elevated privileges.
    assert.throws(() => state.set(false));
    assert.equal(state.enabled(), true);
    assert.equal(state.version(), 2);
  } finally {
    Deno.removeSync(dir, { recursive: true });
  }
});

Deno.test("annotation refuses non-general bytes when SFW is enabled during the download", async () => {
  const dir = Deno.makeTempDirSync();
  try {
    const store = new Ratings(dir);
    store.configure({ token: "test", gallery: "default" });
    const sfw = new SfwState(dir);
    const annotation = new Annotation(
      store, ["default"], async () => {}, undefined, undefined, undefined, undefined, () => sfw.enabled(),
    );
    const source = annotation.source();
    annotation.source = () => source;
    const bytes = new Uint8Array([5, 6]), md5 = digest(bytes);
    const row = { id: "1", gallery: "default", md5, rating: "explicit" };
    source.search = () => Promise.resolve({ results: [row], total: 1 });
    const router = new Router();
    annotation.register(router);
    for (const path of ["random", "queue", "image/1/" + md5, "previous/1/" + md5]) {
      sfw.set(false);
      const started = Promise.withResolvers<void>();
      const download = Promise.withResolvers<{ bytes: typeof bytes; mime: string }>();
      source.file = () => {
        started.resolve();
        return download.promise;
      };
      const pending = router.respond(new Request("http://localhost/api/" + path));
      await started.promise;
      sfw.set(true);
      assert.equal(source.sfw, true);
      download.resolve({ bytes, mime: "image/png" });
      await assert.rejects(pending, path === "random" || path === "queue"
        ? { status: 409, code: "queue_scope" } : { status: 403 });
    }
  } finally {
    Deno.removeSync(dir, { recursive: true });
  }
});

Deno.test("SFW routes require a boolean and persist both states across reloads", async () => {
  const dir = Deno.makeTempDirSync();
  try {
    const worker = new Inference(dir, []);
    worker.info = () => Promise.resolve({ xy: null, import: null });
    const reload = () => {
      const router = new Router();
      const sfw = new SfwState(dir);
      const source = () => new Monbooru(DEFAULT_SOURCE, [], undefined, () => sfw.enabled());
      registerSfw(router, sfw);
      registerModels(router, worker, source, source, sfw);
      return router;
    };
    let router = reload();
    const get = async (path = "sfw") =>
      (await router.respond(new Request("http://localhost/api/" + path))).json();
    const post = (body: object) => router.respond(new Request("http://localhost/api/sfw", {
      method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body),
    }));
    let { epoch } = await get();
    assert.ok(typeof epoch === "string" && epoch.length > 0);
    assert.deepEqual(await get(), { sfw: false, version: 0, epoch });
    let version = 0;
    for (const sfw of [true, false]) {
      version++;
      assert.deepEqual(await (await post({ sfw })).json(), { sfw, version, epoch });
      assert.equal((await get("config")).sfw, sfw);
      assert.equal((await get("config")).sfw_version, version);
      assert.equal((await get("config")).sfw_epoch, epoch);
      for (const body of [{}, { sfw: null }, { sfw: 1 }, { sfw: "false" }]) {
        await assert.rejects(() => post(body), { status: 400 });
      }
      assert.deepEqual(await get(), { sfw, version, epoch });
      router = reload();
      const restarted = await get();
      assert.notEqual(restarted.epoch, epoch);
      epoch = restarted.epoch;
      assert.ok(typeof epoch === "string" && epoch.length > 0);
      assert.deepEqual(restarted, { sfw, version, epoch });
      assert.equal((await get("config")).sfw_version, version);
      assert.equal((await get("config")).sfw_epoch, epoch);
      assert.equal((await get("config")).sfw, sfw);
    }
  } finally {
    Deno.removeSync(dir, { recursive: true });
  }
});

Deno.test("SFW inference filters free text, image IDs and MD5s before fetching an original", async () => {
  const router = new Router();
  const worker = new Inference(".", []);
  worker.info = () => Promise.resolve({
    xy: {
      revision: "xy", encoder_name: "test", image_size: 384, fusion: true, backbone: "test",
      axes: { x: "X", y: "Y" }, oof_available: false, threshold: null, uncertainty: null,
    },
    import: null,
  });
  const source = new Monbooru({ ...DEFAULT_SOURCE, token: "test" }, ["default"], undefined, true);
  const md5 = "b".repeat(32);
  const requests: string[] = [];
  source.open = (endpoint, _gallery, params) => {
    requests.push(endpoint);
    assert.match(String(params?.q), / AND rating:general$/);
    return Promise.resolve(Response.json({ results: [{ id: 8, md5, rating: "explicit" }] }));
  };
  registerModels(router, worker, () => source, () => source);
  for (const query of ["cat OR rating:explicit", "id:8", md5]) {
    await assert.rejects(() => router.respond(new Request("http://localhost/api/inference", {
      method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ query }),
    })), { status: 404 });
  }
  assert.deepEqual(requests, Array(3).fill("images/search"));
});
