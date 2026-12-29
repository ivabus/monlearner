import assert from "node:assert/strict";
import { digest, Router } from "./http.ts";
import type { ModelInfo } from "./inference.ts";
import { Monbooru } from "./monbooru.ts";
import { classifyRoute } from "./observability.ts";
import { DEFAULT_SOURCE } from "./storage.ts";
import {
  parseDanbooru,
  parseGalleryDump,
  publicNetwork,
  registerUrlFeed,
  type UrlFeedItem,
  validateFeedUrl,
} from "./url-feed.ts";

const site = "https://danbooru.donmai.us";
const address = site + "/posts?tags=cat";
const bytes = new TextEncoder().encode("original png");
const md5 = digest(bytes);
const image = (data = "sample") => new Response(data, { headers: { "Content-Type": "image/png" } });
const post = (id: number, rating = "g") => ({
  id,
  rating,
  md5: id === 1 ? md5 : digest(String(id)),
  image_width: 1200,
  image_height: 900,
  file_url: `https://cdn.example.com/${id}.png`,
  large_file_url: `https://cdn.example.com/${id}-small.jpg`,
  file_ext: "png",
  file_size: bytes.length,
  source: "https://art.example.com/work",
  tag_string_artist: "test_artist",
  tag_string_copyright: "series",
  tag_string_character: "name",
  tag_string_general: "cat",
  tag_string_meta: "highres",
  tag_string: "cat name series highres test_artist solo",
});

Deno.test("SSRF rejects local names, special addresses, mapped IPv6 and non-web URLs", () => {
  for (
    const host of [
      "localhost",
      "LOCALHOST.",
      "x.local",
      "host.internal.",
      "127.1",
      "127.255.0.7",
      "0",
      "0x7f000001",
      "012.1.1.1",
      "172.16.0.1",
      "172.31.255.254",
      "10.3.2.1",
      "192.168.3.1",
      "169.254.169.254",
      "100.64.0.1",
      "[::]",
      "[::1]",
      "[::ffff:127.0.0.1]",
      "[fc00::1]",
      "[fd12::1]",
      "[fe80::a]",
      "[febf::1]",
      "[ff02::1]",
      "foo.localhost",
      "local",
    ]
  ) {
    assert.throws(() => validateFeedUrl(`https://${host}/p`), { status: 400 }, host);
  }
  for (
    const value of [
      "",
      "ftp://example.com",
      "javascript:void(0)",
      "file:///tmp/test",
      "http://user@example.com",
      null,
    ]
  ) {
    assert.throws(() => validateFeedUrl(value), { status: 400 });
  }
  for (const host of ["example.com", "172.32.0.1", "8.8.8.8", "[2606:4700:4700::1111]"]) {
    assert.equal(validateFeedUrl(`https://${host}/#x`).hostname, host);
  }
});

Deno.test("Danbooru posts, pools, single posts, favorites and SFW filters", () => {
  const parse = (path: string, sfw = false, cursor?: string) =>
    parseDanbooru(new URL(site + path), sfw, cursor);
  const a = parse("/posts?tags=cat+order%3Ascore&page=7");
  assert.equal(a.tags, "cat order:score");
  assert.equal(a.page, 7);
  assert.equal(parse("/posts?tags=cat+rating:e+-rating:g", true, "danbooru:page:2").tags, "cat rating:g");
  assert.equal(parse("/posts", true).tags, "rating:g");
  assert.equal(parse("/pools/123").pool, "123");
  assert.equal(parse("/posts/456").single, "456");
  assert.equal(parse("/favorites?user_id=12").userId, 12);
  assert.equal(parse("/favorites?tags=ordfav:alice").tags, "ordfav:alice");
  assert.equal(parse("/favorites?ordfav=alice", true).tags, "ordfav:alice rating:g");
  assert.throws(() => parse("/posts", false, "gdl:offset:1"), { status: 400 });
  assert.throws(() => parseDanbooru(new URL(site + ":9090/posts"), false), { status: 400 });
});

Deno.test("gallery-dl inherits post metadata, filters media and keeps only explicit general ratings under SFW", () => {
  const url = new URL("https://www.pixiv.net/users/1");
  const dump = [
    [2, {
      category: "pixiv",
      id: 12,
      rating: "General",
      tags: ["a", "b"],
      user: { name: "Artist" },
      height: 42,
    }],
    [3, "https://i.pximg.net/a.png?q=1", {
      id: 12,
      parent_url: "https://www.pixiv.net/artworks/10",
      width: 50,
      preview_url: "https://img.example.com/preview.jpg",
      md5,
    }],
    [3, "https://i.pximg.net/a.webm", {}],
    [3, "https://i.pximg.net/a.zip", {}],
    [3, "https://i.pximg.net/a.mp4", {}],
    [3, "https://i.pximg.net/b.jpg", { id: 13 }],
    [2, { rating: "q", artist: "guest", tags: "cat dog" }],
    [3, "https://img.example.com/file", { extension: "AVIF" }],
    [3, "http://127.0.0.1/file.jpg", {}],
    [3, "https://img.example.com/c.jxl", { rating: "s" }],
    [3, "https://img.example.com/d.gif", { rating: "safe" }],
    [3, "https://img.example.com/e.webp", { rating: "g" }],
  ];
  const { items, count } = parseGalleryDump(dump, url, false);
  assert.equal(count, 10);
  assert.equal(items.length, 6);
  assert.deepEqual(items.map((i) => i.rating), [
    "general",
    null,
    null,
    "sensitive",
    null,
    "general",
  ]);
  assert.deepEqual(items[0].tags, ["artist:Artist", "general:a", "general:b"]);
  assert.equal(items[0].artist, "Artist");
  assert.equal(items[0].post_url, "https://www.pixiv.net/artworks/12");
  assert.equal(items[0].parent_url, "https://www.pixiv.net/artworks/10");
  assert.equal(items[0].sample_url, "https://img.example.com/preview.jpg");
  assert.equal(items[0].md5, md5);
  assert.equal(items[0].width, 50);
  assert.equal(items[0].height, 42);
  assert.equal(items[2].sample_url, items[2].file_url);
  assert.deepEqual(parseGalleryDump(dump, url, true).items, [items[0], items[5]]);
});

Deno.test("gallery-dl derives booru parent URLs and retains explicit parent links", () => {
  for (
    const [category, base, path] of [
      ["gelbooru", "https://gelbooru.com", "/index.php?page=post&s=view&id="],
      ["rule34", "https://rule34.xxx", "/index.php?page=post&s=view&id="],
      ["yandere", "https://yande.re", "/post/show/"],
      ["other", "https://example.com", "/posts/"],
    ]
  ) {
    const url = new URL(base);
    const post_url = category === "other" ? base + path + "42" : undefined;
    const { items: [item] } = parseGalleryDump(
      [
        [3, post(1).file_url, { category, id: 42, post_url, parent_id: "17" }],
      ],
      url,
      false,
    );
    assert.equal(item.post_url, base + path + "42");
    assert.equal(item.parent_url, base + path + "17");
  }
  const parent = site + "/posts/23";
  const { items: [item] } = parseGalleryDump(
    [
      [3, post(1).file_url, { parent_id: 17, parent: { url: parent } }],
    ],
    new URL("https://example.com/art/42"),
    false,
  );
  assert.equal(item.parent_url, parent);
});

Deno.test("gallery-dl links Pixiv pages and Twitter photos to their own canonical first page", () => {
  const pixiv = "https://www.pixiv.net/artworks/42";
  const twitter = "https://x.com/i/status/31";
  const external = site + "/posts/77";
  const dump = [
    [2, { category: "pixiv", id: 42, count: 3 }],
    [3, post(1).file_url, { num: 0, parent_url: pixiv }],
    [3, post(2).file_url, { num: 1 }],
    [3, post(3).file_url, { num: 2, parent_url: external }],
    [2, { category: "twitter", tweet_id: "31", count: 2 }],
    [3, post(4).file_url, { num: 1 }],
    [3, post(5).file_url, { num: 2 }],
  ];
  const url = new URL("https://example.com/feed");
  const { items } = parseGalleryDump(dump, url, false);
  assert.deepEqual(items.map((item) => [item.post_url, item.parent_url]), [
    [pixiv, null],
    [pixiv + "#page=1", pixiv],
    [pixiv + "#page=2", external],
    [twitter, null],
    [twitter + "#page=1", twitter],
  ]);
  const { items: [later] } = parseGalleryDump(
    [
      [3, post(3).file_url, { post_url: pixiv, count: 3, page: 2 }],
    ],
    url,
    false,
  );
  assert.equal(later.post_url, pixiv + "#page=2");
  assert.equal(later.parent_url, pixiv);
});

Deno.test("gallery-dl keeps exact numeric tweet IDs when linking a continuation photo", () => {
  const tweet = "1826497312345678912";
  const dump = `[[3, "${post(1).file_url}", {"category":"twitter","tweet_id":${tweet},"count":3,"num":3}]]`;
  const { items: [item] } = parseGalleryDump(dump, new URL("https://x.com/example"), false);
  assert.equal(item.source_id, tweet);
  assert.equal(item.post_url, `https://x.com/i/status/${tweet}#page=2`);
  assert.equal(item.parent_url, `https://x.com/i/status/${tweet}`);
});

Deno.test("gallery-dl numbers distinct files sharing a post URL before applying SFW", () => {
  const post_url = "https://example.com/art/42";
  const { items } = parseGalleryDump(
    [
      [3, post(1).file_url, { post_url, rating: "s" }],
      [3, post(2).file_url, { post_url, rating: "g" }],
      [3, post(2).file_url, { post_url, rating: "g" }],
      [3, post(3).file_url, { post_url, rating: "g" }],
    ],
    new URL("https://example.com/feed"),
    true,
  );
  assert.deepEqual(items.map((item) => [item.post_url, item.parent_url]), [
    [post_url + "#page=1", post_url],
    [post_url + "#page=2", post_url],
  ]);
});

Deno.test("gallery-dl only inherits a rating for two matching nonempty post IDs", () => {
  const url = new URL("https://example.com/gallery");
  const prefix = "a".repeat(64);
  for (
    const [parent, child] of [
      [undefined, 1],
      [1, undefined],
      ["", ""],
      [undefined, undefined],
      [1, 2],
      [prefix + "1", prefix + "2"],
    ]
  ) {
    const dump = [
      [2, { id: parent, rating: "g" }],
      [3, "https://example.com/a.jpg", { id: child }],
    ];
    assert.equal(parseGalleryDump(dump, url, false).items[0].rating, null);
    assert.deepEqual(parseGalleryDump(dump, url, true).items, []);
  }
  const dump = [
    [2, { post_id: "1", rating: "g" }],
    [3, "https://example.com/a.jpg", { id: 1 }],
    [3, "https://example.com/b.jpg", { id: 1, rating: "e" }],
  ];
  assert.equal(parseGalleryDump(dump, url, true).items.length, 1);
});

type Media = (url: URL, init: RequestInit) => Response | Promise<Response>;
type ScoreRow = { md5?: string; file?: string; no_cache?: boolean };
type TagChange = { path: string; gallery: string | null; tags: string[] };
function fixture(posts: unknown[], python = false) {
  const calls = {
    requests: [] as URL[],
    files: [] as string[],
    batches: [] as ScoreRow[][],
    forms: [] as { form: FormData; gallery: string | null }[],
    searches: [] as URL[],
    paths: [] as string[],
    tagPosts: [] as TagChange[],
    tagDeletes: [] as TagChange[],
    patches: [] as { path: string; gallery: string | null; body: unknown }[],
    enrichments: [] as { path: string; gallery: string | null; body: Record<string, unknown> }[],
    disposed: 0,
  };
  const state = {
    sfw: false,
    rev: 0,
    duplicate: "streaming",
    duplicateFields: {} as Record<string, unknown>,
    otherFields: null as Record<string, unknown> | null,
    enrichStatus: 200,
    slow: false,
    batchStatus: (_rows: ScoreRow[]) => 200,
    revision: "r",
    upload: (name: string) =>
      Response.json({
        image: { id: 12345, tags: [{ category: "meta", name }, { category: "meta", name: "manual_search" }] },
      }, { status: 201 }),
    tagResponse: (tags: string[], _method: string) => Response.json(tags),
    patchResponse: () => Response.json({ is_inbox: false }),
    media: ((url: URL) => image(url.pathname.endsWith(".png") ? "original png" : "sample")) as Media,
    source:
      ((url: URL) =>
        url.pathname === "/posts.json" ? Response.json(posts) : Response.json(posts[0])) as Media,
  };
  const router = new Router();
  const original = globalThis.fetch;
  globalThis.fetch = (input, init) => {
    const url = new URL(String(input));
    if (url.pathname === "/api/v1/images/search") {
      calls.searches.push(url);
      if (state.slow) return Promise.reject(new Error("offline"));
      return Promise.resolve(
        Response.json({
          results: url.searchParams.get("gallery") === state.duplicate
            ? [{ id: 901, md5, rating: "general", ...state.duplicateFields }]
            : state.otherFields
            ? [{ id: 902, md5, rating: "general", ...state.otherFields }]
            : [],
        }),
      );
    }
    if (url.pathname === "/api/v1/images") {
      assert.equal(init?.method, "POST");
      assert.equal(new Headers(init.headers).get("Authorization"), "Bearer mock");
      assert.ok(init.body instanceof FormData);
      calls.forms.push({ form: init.body, gallery: url.searchParams.get("gallery") });
      return Promise.resolve(
        state.upload(url.searchParams.get("gallery") === "default" ? "import" : "streaming"),
      );
    }
    if (/^\/api\/v1\/images\/\d+\/enrich$/.test(url.pathname)) {
      assert.equal(init?.method, "POST");
      assert.equal(new Headers(init.headers).get("Content-Type"), "application/json");
      calls.enrichments.push({
        path: url.pathname,
        gallery: url.searchParams.get("gallery"),
        body: JSON.parse(String(init.body)),
      });
      return Promise.resolve(Response.json({}, { status: state.enrichStatus }));
    }
    if (/^\/api\/v1\/images\/\d+\/tags$/.test(url.pathname)) {
      assert.ok(init?.method === "POST" || init?.method === "DELETE");
      const { tags, via } = JSON.parse(String(init.body));
      assert.equal(via, "monlearner-url-feed");
      const changes = init.method === "POST" ? calls.tagPosts : calls.tagDeletes;
      changes.push({ path: url.pathname, gallery: url.searchParams.get("gallery"), tags });
      return Promise.resolve(state.tagResponse(tags, init.method));
    }
    if (/^\/api\/v1\/images\/\d+$/.test(url.pathname)) {
      assert.equal(init?.method, "PATCH");
      assert.equal(new Headers(init.headers).get("Content-Type"), "application/json");
      calls.patches.push({
        path: url.pathname,
        gallery: url.searchParams.get("gallery"),
        body: JSON.parse(String(init.body)),
      });
      return Promise.resolve(state.patchResponse());
    }
    if (url.pathname === "/health") {
      return Promise.resolve(Response.json({
        revision: "r",
        import_score_mode: "regression",
        has_rank: true,
        import_threshold: 1,
        import_band: [0.5, 1.5],
      }));
    }
    assert.equal(url.pathname, "/score-batch");
    const rows: ScoreRow[] = JSON.parse(String(init?.body));
    calls.batches.push(rows);
    const status = state.batchStatus(rows);
    if (status !== 200) return Promise.resolve(new Response(null, { status }));
    return Promise.resolve(Response.json({
      revision: state.revision,
      results: rows.map((row) => {
        if (row.md5) {
          assert.deepEqual(Object.keys(row), ["md5"]);
          return row.md5 === md5
            ? { md5, import_score: 2, import_std: 0.1, rank: 5, rank_std: 0.3 }
            : { cache_miss: true };
        }
        assert.ok(row.file);
        assert.deepEqual(row, { file: row.file, no_cache: true });
        assert.match(row.file, /^\/tmp\/monlearner-url-feed-/);
        assert.equal(Deno.readTextFileSync(row.file), "sample");
        calls.paths.push(row.file);
        return { file: row.file, import_score: 1, rank: 3, rank_std: 0.4 };
      }),
    }));
  };
  registerUrlFeed(router, {
    getMonbooru: () => new Monbooru({ ...DEFAULT_SOURCE, token: "mock" }, ["other"]),
    sfw: { enabled: () => state.sfw, version: () => state.rev },
    scorerUrl: python ? undefined : "http://scorer.test",
    worker: {
      info: () =>
        Promise.resolve({
          xy: null,
          import: { revision: "p", threshold: 1, uncertainty: null, import_mode: "regression" } as ModelInfo,
        }),
      predictImport: (rows) => {
        assert.ok(python);
        const values: Record<string, number> = {};
        for (const row of rows) {
          if (row.data) {
            assert.equal(Reflect.get(row, "no_cache"), true);
            assert.equal(row.md5, digest("sample"));
            assert.equal(atob(row.data), "sample");
            values[row.md5] = -1;
          } else assert.deepEqual(row, { md5 });
        }
        return Promise.resolve({ values, problem: null });
      },
    },
    network: () =>
      Promise.resolve({
        proxy: "",
        [Symbol.dispose]() {
          calls.disposed++;
        },
        fetch: async (url, init) => {
          assert.equal(init.redirect, "manual");
          assert.ok(init.signal);
          assert.ok(new Headers(init.headers).has("User-Agent"));
          if (url.hostname.endsWith(".donmai.us") || url.hostname === "aibooru.online") {
            calls.requests.push(url);
            return await state.source(url, init);
          }
          assert.ok(new Headers(init.headers).get("Referer"));
          calls.files.push(url.pathname);
          return await state.media(url, init);
        },
      }),
  });
  const request = (path: string, body?: unknown, signal?: AbortSignal) =>
    router.respond(
      new Request(
        "http://localhost" + path,
        body === undefined ? { signal } : {
          method: "POST",
          body: JSON.stringify(body),
          headers: { "content-type": "application/json" },
          signal,
        },
      ),
    );
  const scan = (params: Record<string, unknown> = {}, signal?: AbortSignal) =>
    request("/api/url-feed/scan", { url: address, ...params }, signal);
  async function events(params: Record<string, unknown> = {}) {
    const response = await scan(params);
    assert.equal(response.headers.get("content-type"), "application/x-ndjson");
    const lines = (await response.text()).trim().split("\n").map((line) => JSON.parse(line));
    const items: UrlFeedItem[] = lines.filter((e) => e.type === "item").map((e) => e.item);
    return { lines, items };
  }
  const push = async (tokens: string[], gallery?: string, decision?: unknown) =>
    (await (await request("/api/url-feed/import", { tokens, gallery, decision })).json()).results;
  return {
    calls,
    state,
    request,
    events,
    push,
    scan,
    [Symbol.dispose]() {
      globalThis.fetch = original;
    },
  };
}

Deno.test("scan streams cache hits first, then sample batches without original hashes and cleans all files", async () => {
  using app = fixture([
    post(2),
    post(1),
    post(3, "s"),
    { ...post(4), file_ext: "mp4" },
    { ...post(5), is_deleted: true },
    { ...post(6), is_banned: true },
    { id: 7, rating: "g" },
  ]);
  app.state.sfw = true;
  const { lines, items } = await app.events({ sfw: false });
  assert.deepEqual(lines.map((e) => e.type), ["meta", "item", "progress", "item", "progress", "done"]);
  assert.deepEqual(lines[0], {
    type: "meta",
    score_mode: "regression",
    threshold: 1,
    band: [0.5, 1.5],
    has_rank: true,
    source: "danbooru",
    normalized_url: address,
    total_found: 2,
    duplicates: 1,
    next_cursor: null,
    has_more: false,
  });
  assert.equal(app.calls.requests[0].searchParams.get("tags"), "cat rating:g");
  assert.deepEqual(app.calls.batches[0], [{ md5: post(2).md5 }, { md5 }]);
  assert.deepEqual(app.calls.files, ["/2-small.jpg"]);
  assert.equal(app.calls.paths.length, 1);
  assert.throws(() => Deno.statSync(app.calls.paths[0]), Deno.errors.NotFound);
  assert.deepEqual(items.map((i) => i.score_source), ["cache", "sample"]);
  assert.deepEqual(items.map((i) => i.source_index), [1, 0]);
  assert.ok(items.every((i) => i.can_import === true));
  assert.equal(items[0].already_in_gallery, "streaming");
  assert.equal(items[0].existing_image_id, 901);
  assert.equal(items[0].preview_url, "/api/url-feed/preview?token=" + items[0].import_token);
  assert.equal(items[0].import_std, 0.1);
  assert.equal(items[0].rank_std, 0.3);
  assert.equal(items[0].rank, 5);
  assert.equal(items[0].recommendation, "recommended");
  assert.equal(items[1].recommendation, "uncertain");
  assert.equal(items[1].import_score, 1);
  assert.deepEqual(lines.at(-1), {
    type: "done",
    scored: 2,
    cached: 1,
    total: 2,
    duplicates: 1,
    next_cursor: null,
    has_more: false,
  });
});

Deno.test("scan derives already_decided from the matched gallery and tags without extra lookups", async () => {
  using app = fixture([post(1)]);
  for (
    const [gallery, tags, decided] of [
      ["", undefined, null],
      ["streaming", undefined, null],
      ["streaming", ["meta:streaming"], null],
      ["streaming", [{ category: "meta", name: "import" }], "import"],
      ["streaming", ["meta:no_import", "meta:manual_search"], null],
      ["default", undefined, "import"],
      ["default", [{ category: "meta", name: "no_import" }, "meta:import"], "no_import"],
    ] as const
  ) {
    app.state.duplicate = gallery;
    app.state.duplicateFields = { tags, is_inbox: true };
    const before = app.calls.searches.length;
    const { items: [item] } = await app.events();
    assert.equal(app.calls.searches.length - before, 2);
    assert.equal(item.already_decided, decided);
    assert.equal(item.already_in_gallery, gallery || null);
    assert.equal(item.existing_image_id, gallery ? 901 : null);
    assert.equal(item.source_index, 0);
    assert.equal(item.can_import, true);
  }
});

Deno.test("scan prioritizes explicit rejection across galleries and leaves unfinished rejects retryable", async () => {
  using app = fixture([post(1)]);
  for (
    const [main, streaming, is_inbox, expected] of [
      [[], ["meta:no_import"], false, "no_import"],
      [["meta:import"], ["meta:no_import"], undefined, "no_import"],
      [["meta:no_import"], ["meta:import"], true, "no_import"],
      [["meta:no_import"], ["meta:no_import"], true, "no_import"],
      [[], ["meta:no_import"], true, null],
      [[], ["meta:streaming"], true, "import"],
    ] as const
  ) {
    app.state.duplicateFields = { tags: streaming, is_inbox };
    app.state.otherFields = { tags: main };
    const { items: [item] } = await app.events();
    assert.equal(item.already_decided, expected);
    assert.equal(item.already_in_gallery, "default");
    assert.equal(item.existing_image_id, 902);
  }
});

Deno.test("pages advance, clamp limits, deduplicate IDs and preserve cursors when SFW hides posts", async () => {
  using app = fixture([post(1), post(2, "e")]);
  app.state.slow = true;
  const { lines, items } = await app.events({ sfw: true, limit: 2, pages: 8, cursor: "danbooru:page:4" });
  assert.deepEqual(app.calls.requests.map((url) => url.searchParams.get("page")), ["4", "5", "6", "7", "8"]);
  assert.equal(lines.at(-1).next_cursor, "danbooru:page:9");
  assert.equal(items.length, 1);
  assert.equal(items[0].already_in_gallery, null);
  await app.events({ limit: 900, pages: 0 });
  assert.equal(app.calls.requests.at(-1)?.searchParams.get("limit"), "100");
  await app.events({ limit: 0 });
  assert.equal(app.calls.requests.at(-1)?.searchParams.get("limit"), "1");
  await assert.rejects(app.scan({ url: "http://localhost/" }), { status: 400 });
});

Deno.test("single posts and pools filter non-general posts and preserve custom order", async () => {
  using app = fixture([post(1, "e")]);
  assert.equal((await app.events({ url: site + "/posts/1", sfw: true })).items.length, 0);
  assert.equal(app.calls.requests[0].pathname, "/posts/1.json");
  app.state.source = (url) =>
    url.pathname === "/pools/42.json"
      ? Response.json({ post_ids: [3, 2, 1] })
      : Response.json([post(3), post(2, "q")]);
  const { items, lines } = await app.events({ url: site + "/pools/42", limit: 2, sfw: true });
  assert.equal(app.calls.requests.at(-1)?.searchParams.get("tags"), "id:3,2 order:custom rating:g");
  assert.deepEqual(items.map((i) => i.source_id), ["3"]);
  assert.equal(lines[0].next_cursor, "danbooru:page:2");
});

Deno.test("one cache request, four file workers, bounded gallery lookups and progress", async () => {
  using app = fixture(Array.from({ length: 42 }, (_, i) => post(i + 1)));
  let active = 0, peak = 0;
  app.state.media = async () => {
    peak = Math.max(peak, ++active);
    await new Promise((resolve) => setTimeout(resolve, 1));
    active--;
    return image();
  };
  const { items } = await app.events({ limit: 50 });
  assert.equal(items.length, 42);
  assert.equal(peak, 4);
  assert.equal(app.calls.searches.length, 4);
  assert.equal(app.calls.batches[0].length, 42);
  assert.ok(app.calls.batches.slice(1).every((batch) => batch.length <= 4));
  assert.equal(app.calls.batches.length, 12);
});

Deno.test("Python fallback keys sample bytes by their own digest", async () => {
  using app = fixture([post(1)], true);
  const { items } = await app.events();
  assert.equal(items[0].recommendation, "rejected");
  assert.equal(items[0].md5, md5);
  assert.equal(items[0].import_score, -1);
});

Deno.test("preview uses the sample and import verifies the original, uploads categorized multipart and skips duplicates", async () => {
  using app = fixture([{ ...post(1), parent_id: 77 }, post(2)]);
  const { items: [first, second] } = await app.events();
  const preview = await app.request(first.preview_url);
  assert.equal(preview.headers.get("cache-control"), "no-store");
  assert.equal(await preview.text(), "sample");
  assert.equal(app.calls.files.at(-1), "/1-small.jpg");
  const token = first.import_token;
  assert.deepEqual(await app.push([token], "streaming"), [{
    token,
    status: "duplicate",
    image_id: 901,
    gallery: "streaming",
    md5,
  }]);
  assert.equal(app.calls.files.length, 2);
  assert.deepEqual(await app.push([token]), [{
    token,
    status: "imported",
    image_id: 12345,
    gallery: "default",
    md5,
  }]);
  assert.equal(app.calls.files.at(-1), "/1.png");
  assert.equal(app.calls.forms[0].gallery, "default");
  const { form } = app.calls.forms[0];
  assert.equal(form.get("source"), "danbooru");
  assert.equal(form.get("md5"), md5);
  assert.equal(form.get("source_md5"), md5);
  assert.equal(form.get("parent_url"), site + "/posts/77");
  assert.equal(form.has("withheld_categories"), false);
  assert.equal(form.get("via"), "monlearner-url-feed");
  assert.equal(form.get("origin"), "monlearner-url-feed");
  assert.equal(form.get("url"), site + "/posts/1");
  assert.equal(form.get("original"), post(1).source);
  assert.equal(form.get("post_id"), "1");
  assert.deepEqual(JSON.parse(String(form.get("tags"))), [
    "artist:test_artist",
    "copyright:series",
    "character:name",
    "meta:highres",
    "general:cat",
    "general:solo",
    "rating:general",
  ]);
  assert.deepEqual(JSON.parse(String(form.get("client_tags"))), ["meta:import", "meta:manual_search"]);
  assert.equal(await (form.get("file") as File).text(), "original png");
  const [mismatch] = await app.push([second.import_token]);
  assert.equal(mismatch.status, "error");
  assert.deepEqual(Object.keys(mismatch).sort(), ["error", "status", "token"]);
  assert.match(mismatch.error, /MD5/);
  assert.equal(app.calls.forms.length, 1);
  app.state.duplicate = "";
  await app.push([token], "streaming");
  assert.deepEqual(JSON.parse(String(app.calls.forms[1].form.get("client_tags"))), [
    "meta:streaming",
    "meta:manual_search",
  ]);
});

Deno.test("existing images receive provenance and parent links without reconciling source tags", async () => {
  using app = fixture([{ ...post(1), parent_id: 77 }]);
  app.state.duplicateFields = { tags: ["meta:streaming", "meta:manual_search", "artist:existing"] };
  const { items: [{ import_token: token }] } = await app.events();
  assert.equal((await app.push([token], "streaming"))[0].status, "duplicate");
  assert.deepEqual(app.calls.enrichments, [{
    path: "/api/v1/images/901/enrich",
    gallery: "streaming",
    body: {
      source: "danbooru",
      post_id: "1",
      url: site + "/posts/1",
      parent_url: site + "/posts/77",
      original: post(1).source,
      source_md5: md5,
      post_width: 1200,
      post_height: 900,
      post_ext: "png",
      post_size: bytes.length,
      tags: [],
      withheld_categories: ["artist", "character", "copyright", "general", "meta", "rating"],
    },
  }]);
  app.state.enrichStatus = 404;
  assert.equal((await app.push([token], "streaming"))[0].status, "duplicate");
  assert.equal(app.calls.enrichments.length, 2);
  assert.deepEqual(app.calls.forms, []);
  assert.deepEqual(app.calls.files, []);
  assert.deepEqual(app.calls.tagPosts, []);
  assert.deepEqual(app.calls.tagDeletes, []);
});

Deno.test("coalesced imports keep the second post's provenance for identical bytes", async () => {
  using app = fixture([post(1), { ...post(2), md5, parent_id: 45 }]);
  const { items } = await app.events();
  const results = await app.push(items.map((item) => item.import_token));
  assert.equal(results[0].status, "imported");
  assert.equal(results[1].status, "duplicate");
  assert.equal(app.calls.forms.length, 1);
  assert.equal(app.calls.enrichments.length, 1);
  const [extra] = app.calls.enrichments;
  assert.equal(extra.path, "/api/v1/images/12345/enrich");
  assert.equal(extra.gallery, "default");
  assert.equal(extra.body.url, site + "/posts/2");
  assert.equal(extra.body.parent_url, site + "/posts/45");
});

Deno.test("swipes override gallery and upload only the requested client labels, closing rejects", async () => {
  using app = fixture([{
    ...post(1),
    tag_string_meta: "import no_import streaming manual_search highres",
    tag_string: "meta:import meta:no_import meta:streaming meta:manual_search",
  }]);
  app.state.duplicate = "";
  const { items: [{ import_token: token }] } = await app.events();
  for (
    const [decision, gallery, required] of [
      ["accept", "default", ["meta:import", "meta:manual_search"]],
      ["reject", "streaming", ["meta:no_import", "meta:manual_search"]],
    ] as const
  ) {
    app.state.upload = () =>
      Response.json({ image: { id: 42, is_inbox: true, tags: required } }, { status: 201 });
    const other = gallery === "default" ? "streaming" : "default";
    assert.deepEqual(await app.push([token, token], other, decision), [
      { token, status: "imported", decision, gallery, image_id: 42, md5 },
      { token, status: "duplicate", decision, gallery, image_id: 42, md5 },
    ]);
    const upload = app.calls.forms.at(-1)!;
    assert.equal(upload.gallery, gallery);
    assert.equal(upload.form.get("gallery"), gallery);
    assert.deepEqual(JSON.parse(String(upload.form.get("client_tags"))), required);
    const tags: string[] = JSON.parse(String(upload.form.get("tags")));
    assert.deepEqual(tags.filter((tag) => tag.startsWith("meta:")), ["meta:highres"]);
    assert.equal(app.calls.patches.length, decision === "reject" ? 1 : 0);
  }
  assert.equal(app.calls.forms.length, 2);
  assert.deepEqual(app.calls.tagPosts, []);
  assert.deepEqual(app.calls.tagDeletes, []);
  assert.deepEqual(app.calls.patches, [
    { path: "/api/v1/images/42", gallery: "streaming", body: { is_inbox: false } },
  ]);
});

Deno.test("accept reconciles a streaming copy and closes a true or unknown inbox", async () => {
  for (const is_inbox of [true, undefined, false]) {
    using app = fixture([post(1)]);
    app.state.duplicateFields = { tags: ["meta:no_import"], is_inbox };
    app.state.tagResponse = (_, method) =>
      Response.json(method === "POST" ? ["meta:no_import", "meta:import"] : ["meta:import"]);
    const { items: [{ import_token: token }] } = await app.events();
    assert.deepEqual(await app.push([token], undefined, "accept"), [
      { token, status: "imported", decision: "accept", gallery: "default", image_id: 12345, md5 },
    ]);
    assert.deepEqual(app.calls.searches.slice(2).map((url) => url.searchParams.get("gallery")), [
      "default",
      "streaming",
    ]);
    assert.equal(app.calls.searches.at(-1)!.searchParams.get("q"), "md5:" + md5);
    const copy = { path: "/api/v1/images/901/tags", gallery: "streaming" };
    assert.deepEqual(app.calls.tagPosts, [{ ...copy, tags: ["meta:import"] }]);
    assert.deepEqual(app.calls.tagDeletes, [{ ...copy, tags: ["meta:no_import"] }]);
    assert.deepEqual(
      app.calls.patches,
      is_inbox === false ? [] : [
        { path: "/api/v1/images/901", gallery: "streaming", body: { is_inbox: false } },
      ],
    );
    assert.deepEqual(app.calls.enrichments, []);
  }
});

Deno.test("reject labels the default copy after confirming the streaming duplicate", async () => {
  using app = fixture([post(1)]);
  const required = ["meta:no_import", "meta:manual_search"];
  app.state.duplicateFields = { tags: required, is_inbox: true };
  app.state.otherFields = { tags: ["meta:import"] };
  app.state.tagResponse = (_, method) =>
    Response.json(method === "POST" ? [...required, "meta:import"] : required);
  const { items: [{ import_token: token }] } = await app.events();
  assert.deepEqual(await app.push([token], undefined, "reject"), [
    { token, status: "duplicate", decision: "reject", gallery: "streaming", image_id: 901, md5 },
  ]);
  assert.deepEqual(app.calls.patches, [
    { path: "/api/v1/images/901", gallery: "streaming", body: { is_inbox: false } },
  ]);
  const copy = { path: "/api/v1/images/902/tags", gallery: "default" };
  assert.deepEqual(app.calls.tagPosts, [{ ...copy, tags: required }]);
  assert.deepEqual(app.calls.tagDeletes, [{ ...copy, tags: ["meta:import"] }]);
  assert.equal(app.calls.enrichments[0].path, "/api/v1/images/901/enrich");
  assert.deepEqual(app.calls.forms, []);
});

Deno.test("accept fails if the streaming copy still has the opposite label", async () => {
  using app = fixture([post(1)]);
  const tags = ["meta:import", "meta:no_import"];
  app.state.duplicateFields = { tags, is_inbox: false };
  app.state.tagResponse = () => Response.json(tags);
  const { items: [{ import_token: token }] } = await app.events();
  const [result] = await app.push([token], undefined, "accept");
  assert.equal(result.status, "error");
  assert.match(result.error, /meta:no_import/);
  assert.deepEqual(app.calls.tagPosts, []);
  assert.equal(app.calls.tagDeletes[0].gallery, "streaming");
});

Deno.test("swipes repair existing labels in place and preserve unrelated tags", async () => {
  for (
    const [decision, gallery, initial, missing, opposite] of [
      ["accept", "default", ["meta:no_import"], ["meta:import", "meta:manual_search"], "meta:no_import"],
      ["reject", "streaming", ["meta:import"], ["meta:no_import", "meta:manual_search"], "meta:import"],
      ["reject", "streaming", ["meta:no_import"], ["meta:manual_search"], null],
      ["reject", "streaming", ["meta:manual_search"], ["meta:no_import"], null],
      ["accept", "default", ["meta:import", "meta:manual_search", "meta:no_import"], [], "meta:no_import"],
      ["accept", "default", ["meta:import"], ["meta:manual_search"], null],
    ] as const
  ) {
    using app = fixture([post(1)]);
    app.state.duplicate = gallery;
    const tags = new Set<string>(["general:cat", ...initial]);
    app.state.duplicateFields = { tags: [...tags], is_inbox: true };
    app.state.patchResponse = () => Response.json({ id: 901, tags: [...tags], is_inbox: false });
    app.state.tagResponse = (changes, method) => {
      for (const tag of changes) {
        if (method === "POST") tags.add(tag);
        else tags.delete(tag);
      }
      return Response.json({ tags: [...tags] });
    };
    const { items: [{ import_token: token }] } = await app.events();
    assert.deepEqual(await app.push([token], undefined, decision), [
      { token, status: "duplicate", decision, gallery, image_id: 901, md5 },
    ]);
    const path = "/api/v1/images/901/tags";
    assert.deepEqual(app.calls.tagPosts, missing.length ? [{ path, gallery, tags: missing }] : []);
    assert.deepEqual(app.calls.tagDeletes, opposite ? [{ path, gallery, tags: [opposite] }] : []);
    const patch = { path: "/api/v1/images/901", gallery, body: { is_inbox: false } };
    assert.deepEqual(app.calls.patches, decision === "reject" ? [patch] : []);
    const expected = decision === "reject"
      ? ["meta:no_import", "meta:manual_search"]
      : ["meta:import", "meta:manual_search"];
    assert.deepEqual(tags, new Set(["general:cat", ...expected]));
    assert.deepEqual(app.calls.files, []);
    assert.deepEqual(app.calls.forms, []);
  }
});

Deno.test("reject retries only the inbox PATCH and requires an explicit false", async () => {
  using app = fixture([post(1)]);
  const tags = ["meta:no_import", "meta:manual_search"];
  app.state.duplicateFields = { tags };
  const { items: [{ import_token: token }] } = await app.events();
  app.state.patchResponse = () => Response.json({ image: { is_inbox: app.calls.patches.length === 1 } });
  assert.deepEqual(await app.push([token], undefined, "reject"), [
    { token, status: "duplicate", decision: "reject", gallery: "streaming", image_id: 901, md5 },
  ]);
  assert.equal(app.calls.patches.length, 2);
  app.state.patchResponse = () => Response.json({});
  const [failed] = await app.push([token], undefined, "reject");
  assert.deepEqual(failed, {
    token,
    decision: "reject",
    status: "error",
    error: "Monbooru не подтвердил удаление из входящих.",
  });
  assert.equal(app.calls.patches.length, 4);
  app.state.duplicateFields = { tags, is_inbox: false };
  assert.equal((await app.push([token], undefined, "reject"))[0].status, "duplicate");
  assert.equal(app.calls.patches.length, 4);
  assert.deepEqual(app.calls.tagPosts, []);
  assert.deepEqual(app.calls.forms, []);
});

Deno.test("swipes fail if Monbooru leaves conflicting tags or drops a required tag", async () => {
  using app = fixture([post(1)]);
  app.state.duplicate = "";
  const { items: [{ import_token: token }] } = await app.events();
  for (
    const [decision, initial, final, unconfirmed] of [
      ["accept", ["meta:import", "meta:manual_search", "meta:no_import"], [
        "meta:import",
        "meta:manual_search",
        "meta:no_import",
      ], "meta:no_import"],
      ["accept", [], [], "meta:import"],
      ["accept", ["meta:import"], ["meta:import"], "meta:manual_search"],
      ["reject", ["meta:no_import"], ["meta:no_import"], "meta:manual_search"],
      ["reject", ["meta:manual_search"], ["meta:manual_search"], "meta:no_import"],
      [
        "reject",
        ["meta:import", "meta:no_import", "meta:manual_search"],
        ["meta:no_import"],
        "meta:manual_search",
      ],
    ] as const
  ) {
    app.state.upload = () => Response.json({ image: { id: 12, tags: initial, is_inbox: true } });
    app.state.tagResponse = () => Response.json(final);
    const [result] = await app.push([token], undefined, decision);
    assert.deepEqual(result, { token, status: "error", decision, error: result.error });
    assert.ok(result.error.includes(unconfirmed));
  }
  assert.equal(app.calls.patches.length, 3);
});

Deno.test("invalid swipe decisions fail before any import work", async () => {
  using app = fixture([]);
  for (const decision of ["skip", "", "Accept", null, 0, false, ["reject"], {}]) {
    await assert.rejects(app.push(["token"], "default", decision), { status: 400 });
  }
  assert.equal(app.calls.disposed, 0);
});

Deno.test("a refused replacement leaves the old decision intact", async () => {
  using app = fixture([post(1)]);
  app.state.duplicate = "default";
  app.state.duplicateFields = { tags: ["meta:no_import"] };
  app.state.tagResponse = () =>
    Response.json({ tags: ["meta:import", "meta:no_import"], rejected_tags: ["meta:import"] });
  const { items: [{ import_token: token }] } = await app.events();
  const [failed] = await app.push([token], undefined, "accept");
  assert.equal(failed.status, "error");
  assert.match(failed.error, /meta:import/);
  assert.deepEqual(app.calls.tagDeletes, []);
});

Deno.test("a change to SFW stops a pending reject before retry or tag repair", async () => {
  using app = fixture([post(1, "e")]);
  const { items: [{ import_token: token }] } = await app.events();
  app.state.patchResponse = () => {
    app.state.sfw = true;
    return Response.json({ is_inbox: true });
  };
  assert.deepEqual(await app.push([token], undefined, "reject"), [
    { token, status: "error", decision: "reject", error: "Скрыто режимом SFW." },
  ]);
  assert.equal(app.calls.patches.length, 1);
  assert.deepEqual(app.calls.tagPosts, []);
});

Deno.test("SFW is checked again for preview, import and every stream pull", async () => {
  using app = fixture([post(1, "e")]);
  const { items: [item] } = await app.events();
  app.state.sfw = true;
  await assert.rejects(app.request(item.preview_url), { status: 403 });
  const [result] = await app.push([item.import_token]);
  assert.equal(result.error, "Скрыто режимом SFW.");
  assert.equal(app.calls.files.length, 0);
  app.state.sfw = false;
  app.state.media = () => {
    app.state.sfw = true;
    return image();
  };
  await assert.rejects(app.request(item.preview_url), { status: 403 });
  app.state.sfw = false;
  const reader = (await app.scan()).body!.getReader();
  await reader.read();
  app.state.rev++;
  await assert.rejects(reader.read(), { status: 403 });
  assert.equal(app.calls.forms.length, 0);
});

Deno.test("redirects, content type, size limits and unknown tokens fail closed", async () => {
  using app = fixture([post(1)]);
  const { items: [item] } = await app.events();
  for (const host of ["127.0.0.1", "169.254.169.254", "foo.internal", "[::1]"]) {
    app.state.media = () => Response.redirect(`http://${host}/secret`);
    await assert.rejects(app.request(item.preview_url), { status: 400 });
    assert.equal((await app.push([item.import_token]))[0].status, "error");
  }
  assert.equal(app.calls.files.includes("/secret"), false);
  assert.equal(app.calls.forms.length, 0);
  app.state.media = () => new Response("<html>");
  await assert.rejects(app.request(item.preview_url), { status: 502 });
  app.state.media = () =>
    new Response("x", { headers: { "Content-Length": "16777217", "Content-Type": "image/png" } });
  await assert.rejects(app.request(item.preview_url), { status: 413 });
  await assert.rejects(app.request("/api/url-feed/preview?token=unknown"), { status: 404 });
  assert.equal((await app.push(["unknown"]))[0].status, "error");
  await assert.rejects(app.push([]), { status: 400 });
  await assert.rejects(app.push(Array(51).fill("a")), { status: 400 });
  await assert.rejects(app.push(["a"], "other"), { status: 400 });
});

Deno.test("cancelling the response interrupts sample downloads before any file scoring", async () => {
  using app = fixture([post(2)]);
  const started = Promise.withResolvers<void>();
  let aborted = false;
  app.state.media = (_url, init) =>
    new Promise((_, reject) => {
      init.signal!.addEventListener("abort", () => {
        aborted = true;
        reject(init.signal!.reason);
      }, { once: true });
      started.resolve();
    });
  const reader = (await app.scan()).body!.getReader();
  await reader.read();
  const next = reader.read();
  await started.promise;
  await reader.cancel();
  await next;
  assert.ok(aborted);
  assert.equal(app.calls.batches.length, 1);
});

Deno.test("an aborted request never starts the next mini-batch", async () => {
  using app = fixture(Array.from({ length: 10 }, (_, i) => post(i + 2)));
  const controller = new AbortController();
  const reader = (await app.scan({}, controller.signal)).body!.getReader();
  await reader.read();
  await reader.read();
  controller.abort();
  assert.ok((await reader.read()).done);
  assert.equal(app.calls.files.length, 4);
  assert.equal(app.calls.batches.length, 2);
});

Deno.test("token TTL is absolute and imports use two concurrent downloads", async () => {
  using app = fixture(Array.from({ length: 5 }, (_, i) => ({ ...post(i + 1), md5: undefined })));
  app.state.duplicate = "";
  const { items } = await app.events();
  let active = 0, peak = 0;
  app.state.media = async (url) => {
    peak = Math.max(peak, ++active);
    await new Promise((resolve) => setTimeout(resolve, 1));
    active--;
    return image(url.pathname.padEnd(bytes.length, "_"));
  };
  const results = await app.push(items.map((i) => i.import_token));
  assert.equal(peak, 2);
  assert.ok(results.every((r: { status: string }) => r.status === "imported"));
  assert.equal(app.calls.forms.length, 5);
  const now = Date.now;
  try {
    Date.now = () => now() + 7_200_001;
    await assert.rejects(app.request(items[0].preview_url), { status: 404 });
  } finally {
    Date.now = now;
  }
});

Deno.test("URL feed SLA classes", () => {
  assert.equal(classifyRoute("/api/url-feed/scan"), "heavy");
  assert.equal(classifyRoute("/api/url-feed/import"), "ml");
  assert.equal(classifyRoute("/api/url-feed/preview?token=x"), "media");
});

Deno.test({
  name: "outbound proxy rejects a private target before connecting",
  ignore: (await Deno.permissions.query({ name: "net" })).state !== "granted",
  async fn() {
    using network = await publicNetwork();
    const response = await network.fetch(new URL("http://127.0.0.1:8455/"), {
      signal: AbortSignal.timeout(2000),
    });
    assert.equal(response.status, 403);
    await response.body?.cancel();
  },
});

Deno.test("LRU retains a recently previewed token and evicts the oldest unused one after 2000", async () => {
  using app = fixture([]);
  let id = 0;
  app.state.source = (url) =>
    Response.json(
      Array.from({ length: Number(url.searchParams.get("limit")) }, () => ({ ...post(++id), md5 })),
    );
  const params = { limit: 100, pages: 5 };
  const { items: [recent, old] } = await app.events(params);
  assert.equal(app.calls.batches[0].length, 500);
  for (let i = 0; i < 3; i++) await app.events(params);
  await (await app.request(recent.preview_url)).body?.cancel();
  await app.events({ limit: 1 });
  await assert.rejects(app.request(old.preview_url), { status: 404 });
  await (await app.request(recent.preview_url)).body?.cancel();
});

Deno.test("favorites resolve numeric users and no Danbooru credentials go to AIBooru", async () => {
  using app = fixture([]);
  const auth: string[] = [];
  app.state.source = (url, init) => {
    auth.push(new Headers(init.headers).get("Authorization") ?? "");
    return Response.json(url.pathname === "/users/123.json" ? { name: "alice" } : [post(1)]);
  };
  const { items } = await app.events({ url: "https://aibooru.online/favorites?user_id=123", sfw: true });
  assert.equal(app.calls.requests[1].searchParams.get("tags"), "ordfav:alice rating:g");
  assert.deepEqual(auth, ["", ""]);
  assert.equal(items[0].source, "aibooru");
});

Deno.test("Pixiv CDN uses a site referer for preview, scoring and import", async () => {
  using app = fixture([{
    ...post(1),
    md5: undefined,
    large_file_url: "https://i.pximg.net/preview.jpg",
    file_url: "https://i.pximg.net/file.png",
  }]);
  app.state.duplicate = "";
  const referers: string[] = [];
  app.state.media = (url, init) => {
    referers.push(new Headers(init.headers).get("Referer") ?? "");
    return image(url.pathname.endsWith(".png") ? "original png" : "sample");
  };
  const { items: [item] } = await app.events();
  await (await app.request(item.preview_url)).body?.cancel();
  assert.equal((await app.push([item.import_token]))[0].status, "imported");
  assert.deepEqual(referers, Array(3).fill("https://www.pixiv.net/"));
});

Deno.test("Danbooru keeps the pasted limit across continuation pages unless explicitly overridden", async () => {
  using app = fixture([post(1), post(2)]);
  const url = address + "&page=7&limit=2";
  const { lines } = await app.events({ url });
  const cursor = lines.at(-1).next_cursor;
  assert.equal(cursor, "danbooru:page:8");
  await app.events({ url, cursor });
  await app.events({ url, limit: 3 });
  await app.events({ url: address + "&limit=-2" });
  assert.deepEqual(app.calls.requests.map(({ searchParams: p }) => [p.get("page"), p.get("limit")]), [
    ["7", "2"],
    ["8", "2"],
    ["7", "3"],
    ["1", "40"],
  ]);
});

Deno.test("preview-only posts can be scored but cannot share an import task or match a duplicate", async () => {
  using app = fixture([
    post(1),
    { ...post(2), file_url: null, md5 },
    {
      ...post(3),
      file_url: "",
      large_file_url: null,
      preview_file_url: "https://cdn.example.com/3-thumb.jpg",
    },
  ]);
  const { items: [full, large, thumb] } = await app.events();
  assert.equal(large.score_source, "cache");
  assert.equal(thumb.score_source, "sample");
  for (const item of [large, thumb]) {
    assert.equal(item.can_import, false);
    assert.equal(item.file_url, null);
    assert.equal(await (await app.request(item.preview_url)).text(), "sample");
  }
  assert.deepEqual(app.calls.files, ["/3-thumb.jpg", "/2-small.jpg", "/3-thumb.jpg"]);
  const results = await app.push([full.import_token, large.import_token, thumb.import_token], "streaming");
  assert.equal(results[0].status, "duplicate");
  assert.deepEqual(
    results.slice(1),
    [large, thumb].map(({ import_token: token }) => ({
      token,
      status: "error",
      error: "У поста отсутствует ссылка на оригинал.",
    })),
  );
  assert.equal(app.calls.forms.length, 0);
  assert.equal(app.calls.files.length, 3);
});

Deno.test("incorrect original size prevents upload even without a source digest", async () => {
  using app = fixture([{ ...post(1), md5: undefined, file_size: bytes.length + 1 }]);
  const { items: [item] } = await app.events();
  const [result] = await app.push([item.import_token]);
  assert.equal(result.status, "error");
  assert.match(result.error, /Размер оригинала/);
  assert.equal(app.calls.forms.length, 0);
});

Deno.test("computed MD5 unlocks imported and duplicate images without becoming a source claim on retry", async () => {
  using app = fixture([{ ...post(1), md5: null, file_size: 0 }]);
  const { items: [item] } = await app.events();
  const token = item.import_token;
  assert.equal(item.md5, null);
  assert.deepEqual(await app.push([token], "streaming"), [
    { token, status: "duplicate", gallery: "streaming", image_id: 901, md5 },
  ]);
  assert.equal(app.calls.enrichments[0].body.source_md5, null);
  assert.deepEqual(await app.push([token, token]), [
    { token, status: "imported", gallery: "default", image_id: 12345, md5 },
    { token, status: "duplicate", gallery: "default", image_id: 12345, md5 },
  ]);
  assert.equal(app.calls.forms.length, 1);
  const { form } = app.calls.forms[0];
  assert.equal(form.has("source_md5"), false);
  assert.equal(form.has("md5"), false);
  assert.equal((form.get("file") as File).name, md5 + ".png");
});

Deno.test("tag cap withholds only categories that lost distinct tags, including flattened Danbooru names", async () => {
  const names = Array.from({ length: 301 }, (_, i) => "name" + i).join(" ");
  using app = fixture([{
    ...post(1),
    tag_string_character: names,
    tag_string_general: "",
    tag_string: names + " test_artist series highres",
  }]);
  const { items: [item] } = await app.events();
  assert.equal(item.tags.length, 300);
  const [result] = await app.push([item.import_token]);
  assert.equal(result.status, "imported");
  assert.deepEqual(JSON.parse(String(app.calls.forms[0].form.get("withheld_categories"))), [
    "character",
    "meta",
  ]);
});

Deno.test("required tags are verified on search hits, bare uploads and duplicate envelopes", async () => {
  using app = fixture([post(1)]);
  const { items: [item] } = await app.events();
  const token = item.import_token;
  app.state.tagResponse = (tags) =>
    Response.json({ tags: tags.map((tag) => ({ name: tag.split(":")[1], category: "meta" })) });
  await app.push([token], "streaming");
  app.state.upload = () => Response.json({ id: 21, tags: [] }, { status: 201 });
  assert.deepEqual(await app.push([token]), [{
    token,
    status: "imported",
    gallery: "default",
    image_id: 21,
    md5,
  }]);
  app.state.upload = () =>
    Response.json({
      image: {
        id: 22,
        tags: [{ category: "meta", name: "import" }, { category: "meta", name: "manual_search" }],
      },
      rejected_tags: ["meta:import"],
    });
  // POST /tags returns all tags, including the already confirmed manual_search.
  app.state.tagResponse = (tags) => Response.json([...tags, "meta:manual_search"]);
  assert.deepEqual(await app.push([token]), [{
    token,
    status: "duplicate",
    gallery: "default",
    image_id: 22,
    md5,
  }]);
  assert.deepEqual(app.calls.tagPosts, [
    { path: "/api/v1/images/901/tags", gallery: "streaming", tags: ["meta:streaming", "meta:manual_search"] },
    { path: "/api/v1/images/21/tags", gallery: "default", tags: ["meta:import", "meta:manual_search"] },
    { path: "/api/v1/images/22/tags", gallery: "default", tags: ["meta:import"] },
  ]);
  app.state.tagResponse = () => Response.json({ tags: [], rejected_tags: ["meta:import"] });
  for (const status of [200, 201]) {
    app.state.upload = () => Response.json({ image: { id: 23 } }, { status });
    const [result] = await app.push([token]);
    assert.deepEqual(result, {
      token,
      status: "error",
      error: "Monbooru не подтвердил добавление тега meta:import.",
    });
  }
});

Deno.test("request abort between frames disposes the proxy without another read", async () => {
  using app = fixture([post(1)]);
  const controller = new AbortController();
  const reader = (await app.scan({}, controller.signal)).body!.getReader();
  await reader.read();
  assert.equal(app.calls.disposed, 0);
  controller.abort();
  await new Promise((resolve) => setTimeout(resolve, 0));
  assert.equal(app.calls.disposed, 1);
  assert.equal(app.calls.batches.length, 0);
  assert.ok((await reader.read()).done);
});

Deno.test("scans and preview requests share six slots and queued aborts release their place", async () => {
  using app = fixture(Array.from({ length: 4 }, (_, i) => post(i + 2)));
  const { items: [item] } = await app.events();
  const full = Promise.withResolvers<void>(), finish = Promise.withResolvers<void>();
  let active = 0, peak = 0;
  app.state.media = async () => {
    peak = Math.max(peak, ++active);
    if (active === 6) full.resolve();
    await finish.promise;
    active--;
    return image();
  };
  const previews = Array.from({ length: 6 }, () => app.request(item.preview_url));
  await full.promise;
  const abort = new AbortController();
  const cancelled = app.request(item.preview_url, undefined, abort.signal);
  const scans = [app.events(), app.events()];
  await new Promise((resolve) => setTimeout(resolve, 5));
  abort.abort();
  finish.resolve();
  await assert.rejects(cancelled, { name: "AbortError" });
  for (const preview of await Promise.all(previews)) await preview.body?.cancel();
  for (const { items } of await Promise.all(scans)) assert.equal(items.length, 4);
  assert.equal(peak, 6);
  assert.equal(active, 0);
  assert.equal(app.calls.files.length, 4 + 6 + 8);
});

Deno.test("concurrent import requests share the two original download slots", async () => {
  using app = fixture([post(1)]);
  const { items: [item] } = await app.events();
  let active = 0, peak = 0;
  app.state.media = async () => {
    peak = Math.max(peak, ++active);
    await new Promise((resolve) => setTimeout(resolve, 2));
    active--;
    return image("original png");
  };
  const results = await Promise.all(Array.from({ length: 6 }, () => app.push([item.import_token])));
  assert.ok(results.every(([result]) => result.status === "imported"));
  assert.equal(peak, 2);
});

Deno.test("large metadata evicts tokens below the count cap, retaining recently previewed entries", async () => {
  const tags = Array.from({ length: 300 }, (_, i) => "a".repeat(190) + i).join(" ");
  using app = fixture(
    Array.from({ length: 80 }, (_, i) => ({ ...post(i + 1), md5, tag_string_general: tags })),
  );
  const { items: [recent, old] } = await app.events({ limit: 80 });
  await (await app.request(recent.preview_url)).body?.cancel();
  await app.events({ limit: 80 });
  await assert.rejects(app.request(old.preview_url), { status: 404 });
  await (await app.request(recent.preview_url)).body?.cancel();
});

Deno.test("busy lookup or sample batches keep usable items, warn and finish without retrying as cache misses", async () => {
  for (const status of [429, 503, 504]) {
    for (const lookup of [true, false]) {
      using app = fixture([post(1), { ...post(2), md5: null }]);
      app.state.batchStatus = (rows) => Boolean(rows[0].md5) === lookup ? status : 200;
      const { lines, items } = await app.events();
      assert.equal(lines.at(-1).type, "done");
      assert.equal(lines.at(-1).scored, 1);
      const warnings = lines.filter((line) => line.type === "warning");
      assert.equal(warnings.length, 1);
      assert.ok(warnings[0].message.includes(String(status)));
      assert.equal(items.length, 2);
      assert.equal(app.calls.batches.length, 2);
      assert.deepEqual(app.calls.files, ["/2-small.jpg"]);
      const affected = items.find((item) => item.source_index === (lookup ? 0 : 1))!;
      assert.equal(affected.import_score, null);
      assert.equal(affected.rank, null);
      assert.equal(affected.score_source, null);
      assert.equal(await (await app.request(affected.preview_url)).text(), "sample");
      assert.equal((await app.push([affected.import_token]))[0].status, "imported");
    }
  }
});

Deno.test("a model revision change after a busy lookup still stops the scan", async () => {
  using app = fixture([post(1), { ...post(2), md5: null }]);
  app.state.batchStatus = (rows) => rows[0].md5 ? 503 : 200;
  app.state.revision = "changed";
  const { lines, items } = await app.events();
  assert.deepEqual(lines.map((e) => e.type), ["meta", "warning", "item", "error"]);
  assert.match(lines.at(-1).error, /сменил модель/);
  assert.equal(items.length, 1);
  assert.throws(() => Deno.statSync(app.calls.paths[0]), Deno.errors.NotFound);
});

Deno.test("a 503 only affects the failed sample batch and temporary files are removed", async () => {
  using app = fixture(Array.from({ length: 5 }, (_, i) => post(i + 2)));
  app.state.batchStatus = (rows) => rows.length === 4 ? 503 : 200;
  const { lines, items } = await app.events();
  assert.deepEqual(items.map((item) => item.import_score), [null, null, null, null, 1]);
  assert.equal(lines.at(-1).scored, 1);
  for (const row of app.calls.batches[1]) assert.throws(() => Deno.statSync(row.file!), Deno.errors.NotFound);
});

Deno.test("an abort during a busy lookup suppresses the warning and following batches", async () => {
  using app = fixture([post(1), { ...post(2), md5: undefined }]);
  const controller = new AbortController();
  app.state.batchStatus = () => {
    controller.abort();
    return 503;
  };
  const reader = (await app.scan({}, controller.signal)).body!.getReader();
  await reader.read();
  assert.equal((await reader.read()).done, true);
  await new Promise((resolve) => setTimeout(resolve, 0));
  assert.equal(app.calls.disposed, 1);
  assert.equal(app.calls.batches.length, 1);
  assert.deepEqual(app.calls.files, []);
});
