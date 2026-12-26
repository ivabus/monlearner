import assert from "node:assert/strict";
import { digest } from "./http.ts";
import { Monbooru, monbooruEndpoint } from "./monbooru.ts";
import { DEFAULT_SOURCE } from "./storage.ts";

Deno.test("forwarding only routes the selected Monbooru address and keeps its history key", () => {
  const url = "http://gallery.local:8455";
  const forward = { source: url, port: 18455 };
  const config = { ...DEFAULT_SOURCE, url: url + "/" };
  const source = new Monbooru(config, ["default", "streaming"], forward);
  assert.equal(source.url, url);
  assert.equal(source.endpoint, "http://127.0.0.1:18455");
  assert.equal(monbooruEndpoint(config.url, forward), source.endpoint);
  assert.equal(monbooruEndpoint("http://another.local:8455", forward), "http://another.local:8455");
  assert.equal(monbooruEndpoint("http://gallery.local:8455/other", forward), "http://gallery.local:8455/other");
  assert.equal(new Monbooru(config, []).endpoint, url);
});

Deno.test("SFW groups search terms, filters results and only bypasses the requested search", async () => {
  const source = new Monbooru(DEFAULT_SOURCE, ["default"], undefined, true);
  const queries: string[] = [];
  source.open = (endpoint, gallery, params) => {
    assert.equal(endpoint, "images/search");
    assert.equal(gallery, "default");
    queries.push(String(params?.q));
    return Promise.resolve(Response.json({ results: [
      { id: 1, rating: "explicit" },
      { id: 2, tags: [{ category: "rating", name: "general" }] },
      { id: 3 },
    ] }));
  };
  const q = "cat OR dog";
  const filtered = await source.search("default", q, { q: "unfiltered" });
  assert.equal(filtered.rawCount, 3);
  assert.deepEqual(filtered.results.map(row => row.id), [2]);
  const probe = await source.search("default", q, {}, false, undefined, true);
  assert.equal(probe.results.length, 3);
  await source.search("default", "", {});
  assert.deepEqual((await source.matches(["1", "2"], "id")).map(row => row.id), [2]);
  assert.deepEqual(queries, [
    "( cat OR dog ) AND rating:general",
    q,
    "rating:general",
    "( id:1 OR id:2 ) AND rating:general",
  ]);
});

Deno.test("SFW scans advance across hidden pages and reject non-advancing cursors", async () => {
  const source = new Monbooru(DEFAULT_SOURCE, [], undefined, true);
  const pages = [
    [{ id: 1 }, { id: 2 }],
    [{ id: 3, rating: "general" }, { id: 4 }],
    [{ id: 5, rating: "general" }],
    [],
  ];
  const queries: string[] = [];
  source.open = (_endpoint, _gallery, params) => {
    queries.push(String(params?.q));
    return Promise.resolve(Response.json({ results: pages.shift() ?? [{ id: 1 }] }));
  };
  const rows = await Array.fromAsync(source.scan("default", "cat", "asc", undefined, 2));
  assert.deepEqual(rows.map(row => row.id), [3, 5]);
  assert.match(queries[1], /id:>2/);
  assert.match(queries[2], /id:>4/);
  await assert.rejects(Array.fromAsync(source.scan("default", "cat", "asc", "1")), { status: 502 });
});

Deno.test("SFW checks direct original metadata before downloading any bytes", async () => {
  const source = new Monbooru(DEFAULT_SOURCE, ["default"], undefined, true);
  const bytes = new Uint8Array([5, 6]), md5 = digest(bytes);
  const signal = new AbortController().signal;
  let rating: string | undefined;
  const requests: string[] = [];
  source.open = (endpoint, gallery, _params, options) => {
    assert.equal(gallery, "default");
    assert.equal(options?.signal, signal);
    requests.push(endpoint);
    if (endpoint === "images/7") return Promise.resolve(Response.json({ id: 7, md5, rating }));
    assert.equal(endpoint, "images/7/file");
    return Promise.resolve(new Response(bytes, { headers: { "content-type": "image/png" } }));
  };
  const original = () => source.original(md5, "default", "7", signal);
  for (rating of [undefined, "explicit"]) {
    await assert.rejects(original, { status: 403, message: "Изображение скрыто глобальным режимом SFW." });
  }
  rating = "general";
  assert.deepEqual((await original()).bytes, bytes);
  assert.deepEqual(requests, ["images/7", "images/7", "images/7", "images/7/file"]);
});

Deno.test("SFW MD5 searches protect both thumbnails and originals", async () => {
  const source = new Monbooru(DEFAULT_SOURCE, ["default"], undefined, true);
  const md5 = "a".repeat(32);
  source.open = (endpoint, _gallery, params) => {
    assert.equal(endpoint, "images/search");
    assert.equal(params?.q, `( md5:${md5} ) AND rating:general`);
    return Promise.resolve(Response.json({ results: [{ id: 1, md5, rating: "sensitive" }] }));
  };
  assert.equal(await source.thumbnail(md5), null);
  await assert.rejects(() => source.original(md5), { status: 404 });
});

Deno.test("live SFW checks originals and thumbnails again after the file download", async () => {
  let sfw = false;
  const source = new Monbooru(DEFAULT_SOURCE, ["default"], undefined, () => sfw);
  const bytes = new Uint8Array([255, 216, 1]), md5 = digest(bytes);
  const row = { id: "7", md5, rating: "explicit" };
  source.open = endpoint => {
    if (endpoint === "images/search") return Promise.resolve(Response.json({ results: [row] }));
    if (endpoint === "images/7") return Promise.resolve(Response.json(row));
    assert.match(endpoint, /^images\/7\/(file|thumbnail)$/);
    sfw = true;
    return Promise.resolve(new Response(bytes, { headers: { "content-type": "image/jpeg" } }));
  };
  for (const get of [
    () => source.original(md5),
    () => source.original(md5, "default", "7"),
    () => source.thumbnail(md5),
  ]) {
    sfw = false;
    await assert.rejects(get, { status: 403, message: "Изображение скрыто глобальным режимом SFW." });
  }
  assert.deepEqual(await source.thumbnail(md5, undefined, true), bytes);
  assert.deepEqual((await source.original(md5, undefined, undefined, undefined, true)).bytes, bytes);
  assert.equal(await source.thumbnail(md5), null);
  row.rating = "general";
  sfw = false;
  assert.deepEqual((await source.original(md5, "default", "7")).bytes, bytes);
});
