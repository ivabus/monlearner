import assert from "node:assert/strict";
import { day, expiryTime } from "./expiry.ts";
import {
  applyGroupDecisions,
  compareScores,
  explainScore,
  formatImportScore,
  GlobalSfw,
  groupDecision,
  type Image,
  Monbooru,
  RankedFeed,
  recommendationStatus,
  RevisionChanged,
  Scorer,
  ScoreRevision,
} from "./services.ts";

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
      results: [
        { sha256: image.sha256, import_score: 0.7, import_std: 0.125 },
        {
          sha256: miss.sha256,
          cache_miss: true,
        },
      ],
    }));
  });
  const result = await scorer.scores([
    { ...image, md5: undefined },
    image,
    miss,
  ]);
  assert.equal(result[1]?.import_std, 0.125);
  assert.equal(formatImportScore(result[1]!), "0,7 ±0,13");
  assert.equal(formatImportScore({ import_score: -2, import_std: 0 }), "-2 ±0");
  assert.equal(formatImportScore({ import_score: -2 }), "-2");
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
  assert.equal(
    expiryTime({ ...base, recommended: "false" }),
    ingested + 2 * day,
  );
  assert.equal(
    expiryTime({ ...base, recommended: "true" }),
    ingested + 5 * day,
  );
  assert.equal(
    expiryTime({ ...base, recommended: "maybe" }),
    ingested + 5 * day,
  );
  assert.equal(expiryTime(base), undefined);
  assert.equal(expiryTime({ ...base, recommended: null }), undefined);
  assert.equal(expiryTime({ ...base, recommended: "unknown" }), undefined);
  for (
    const name of ["train", "import", "no_import", "train_import", "validation"]
  ) {
    const protectedImg = {
      ...base,
      recommended: "false",
      tags: [{ category: "meta", name }],
    };
    assert.equal(expiryTime(protectedImg), undefined, `meta:${name}`);
  }
});

Deno.test("global SFW caches briefly and retries failed refreshes", async () => {
  let now = 0;
  let calls = 0;
  let value: unknown = false;
  const sfw = new GlobalSfw("https://example.test/", "test", (input, init) => {
    assert.equal(input, "https://example.test/api/sfw");
    assert.equal(
      new Headers(init?.headers).get("Authorization"),
      "Bearer test",
    );
    assert.equal(init?.redirect, "error");
    calls++;
    return Promise.resolve(Response.json({ sfw: value }));
  }, () => now);
  assert.deepEqual(await Promise.all([sfw.enabled(), sfw.enabled()]), [
    false,
    false,
  ]);
  assert.equal(calls, 1);
  value = true;
  now = 4_999;
  assert.equal(await sfw.enabled(), false);
  now = 5_000;
  value = "invalid";
  await assert.rejects(() => sfw.enabled(), /MonLearner SFW/);
  value = true;
  assert.equal(await sfw.enabled(), true);
  assert.equal(calls, 3);
});

function fixture(id: number): Image {
  return {
    id,
    md5: String(id).padStart(32, "0"),
    sha256: String(id).padStart(64, "0"),
    canonical_path: `/streaming/${id}.jpg`,
    is_inbox: true,
    tags: [{ category: "rating", name: "general" }],
  };
}

function galleryMock(
  handle: (url: URL, init: RequestInit, gallery: string | null) => Response,
) {
  return new Monbooru(
    "http://localhost",
    "test",
    (input, init = {}) =>
      Promise.resolve(
        handle(
          new URL(String(input)),
          init,
          new Headers(init.headers).get("X-Monbooru-Gallery"),
        ),
      ),
  );
}

Deno.test("expiry inbox uses saved categories and surfaces incomplete fetches", async () => {
  let fail = false;
  const dates = fixture(1);
  const seen: string[] = [];
  const gallery = galleryMock(({ searchParams }) => {
    assert.equal(searchParams.get("sort"), "id");
    const query = searchParams.get("q")!;
    assert.match(query, /rating:general/);
    const category = /recommended:(true|maybe|false)/.exec(query)![1];
    seen.push(category);
    if (fail && category === "maybe") {
      return new Response(null, { status: 503 });
    }
    return Response.json({
      results: category === "false"
        ? [dates, {
          ...fixture(2),
          tags: [{ category: "rating", name: "explicit" }],
        }]
        : [],
    });
  });
  assert.deepEqual(await Array.fromAsync(gallery.expiryInbox("general")), [
    { ...dates, recommended: "false" },
  ]);
  assert.deepEqual(seen, ["true", "maybe", "false"]);
  fail = true;
  await assert.rejects(
    () => Array.fromAsync(gallery.expiryInbox("general")),
    /HTTP 503/,
  );
});

Deno.test("Explain uses the card's scores, signed margin, band and ensemble spread", () => {
  const image = fixture(1);
  image.tags.push({ category: "style", name: "-5" });
  const score = Object.freeze({
    x: 0,
    y: 1.25,
    import_score: -0.5,
    import_threshold: 0,
    import_band: [-1, 1] as [number, number],
    import_std: 0.125,
  });
  assert.equal(
    explainScore(image, score),
    [
      "X 0 · Y +1,25",
      "Импорт -0,5 · Порог 0",
      "Отступ от порога -0,5",
      "Зона неопределённости от -1 до 1",
      "Разброс ансамбля (σ) 0,13",
    ].join("\n"),
  );
  const positive = explainScore(image, {
    import_score: 0.5,
    import_threshold: -1,
    import_std: 0,
  });
  assert.match(positive, /Отступ от порога \+1,5/);
  assert.match(positive, /\(σ\) 0$/);
});

Deno.test("Explain falls back to stored axes without inventing missing predictions", () => {
  const image = fixture(1);
  image.tags.push(
    { category: "style", name: "-2" },
    { category: "quality", name: "3.5" },
  );
  assert.equal(
    explainScore(image),
    [
      "X -2 · Y +3,5",
      "Импорт — · Порог —",
      "Отступ от порога —",
      "Зона неопределённости —",
      "Разброс ансамбля (σ) —",
    ].join("\n"),
  );
  assert.match(
    explainScore(image, { import_score: 1, import_std: -1 }),
    /Импорт 1 · Порог —\nОтступ от порога —[\s\S]*\(σ\) —$/,
  );
});

Deno.test("Explain preserves the sign of tiny margins and leaves exact ties unsigned", () => {
  for (
    const [value, expected] of [
      [0.50001, "+0,00001"],
      [0.49999, "-0,00001"],
      [0.5 + Number.EPSILON, "+2,2E-16"],
      [0.5, "0"],
    ] as const
  ) {
    const text = explainScore(fixture(1), {
      import_score: value,
      import_threshold: 0.5,
    });
    assert.equal(text.split("\n")[2], `Отступ от порога ${expected}`);
  }
});

Deno.test("rest rejects only variants and requeues the anchor before any retries", () => {
  const cards = [fixture(3), fixture(1), fixture(2)];
  const { decision, targets, individual } = groupDecision(cards, "rest");
  assert.equal(decision, "reject");
  assert.deepEqual(targets, [cards[1], cards[2]]);
  individual.push(targets[1]);
  assert.deepEqual(individual, [cards[0], cards[2]]);
  assert.deepEqual(groupDecision(cards, "import_train"), {
    decision: "import_train",
    targets: cards,
    individual: [],
  });
});

Deno.test("pre-commit inbox or hash changes remain stale without writes", async () => {
  const image = fixture(1);
  for (const change of [{ is_inbox: false }, { sha256: fixture(2).sha256 }]) {
    const gallery = galleryMock(({ pathname }, init) => {
      assert.equal(pathname, "/api/v1/images/1");
      assert.equal(init.method ?? "GET", "GET");
      return Response.json({ ...image, ...change });
    });
    for (const action of ["import", "remove", "reject"] as const) {
      assert.deepEqual(await gallery.decide(image, action), {
        outcome: "stale",
      });
    }
  }
});

Deno.test("rest and bulk rejection never relabel a retained source or its approved copy", async () => {
  const image = fixture(1);
  const copy = { ...image, id: 2, canonical_path: "/default/1.jpg" };
  const approved = {
    ...copy,
    tags: ["import", "streaming"].map((name) => ({ category: "meta", name })),
  };
  for (const action of ["rest", "reject", "reject_train"] as const) {
    const writes: string[] = [];
    const gallery = galleryMock(({ pathname }, init, name) => {
      if (init.method) writes.push(pathname);
      if (name === "streaming") return Response.json(image);
      if (pathname.endsWith("/search")) {
        // The search result can predate an approval already visible in detail.
        return Response.json({
          results: [action === "rest" ? approved : copy],
        });
      }
      return Response.json(approved);
    });
    const cards = action === "rest"
      ? [{ image: fixture(3) }, { image }]
      : [{ image }];
    const plan = groupDecision(cards, action);
    const results = await Array.fromAsync(applyGroupDecisions(gallery, plan));
    assert.deepEqual(results.map((result) => result.outcome), ["stale"]);
    assert.deepEqual(writes, []);
  }
});

Deno.test("single rejection preserves a retained source and its approved default copy", async () => {
  const image = fixture(1);
  const copy = { ...image, id: 2, canonical_path: "/default/1.jpg" };
  const tag = { category: "meta", name: "import" };
  for (const approval of ["source", "search", "detail"]) {
    const gallery = galleryMock(({ pathname }, init, name) => {
      assert.equal(init.method ?? "GET", "GET");
      if (name === "streaming") {
        return Response.json(
          approval === "source"
            ? { ...image, tags: [...image.tags, tag] }
            : image,
        );
      }
      if (pathname.endsWith("/search")) {
        return Response.json({
          results: [approval === "search" ? { ...copy, tags: [tag] } : copy],
        });
      }
      assert.equal(approval, "detail");
      return Response.json({ ...copy, tags: [tag] });
    });
    for (const action of ["reject", "reject_train"] as const) {
      assert.deepEqual(await gallery.decide(image, action), {
        outcome: "stale",
      });
    }
  }
});

Deno.test("group recovery keeps anchor, destination 404s and untried cards across a log failure", async () => {
  const cards = [5, 4, 3, 2, 1].map((id) => ({ image: fixture(id) }));
  const plan = groupDecision(cards, "rest");
  const gallery = galleryMock(({ pathname, searchParams }, init, name) => {
    if (name === "default") {
      if (searchParams.get("q") === `hash:${fixture(4).sha256}`) {
        return new Response(null, { status: 404 });
      }
      return Response.json({ results: [] });
    }
    if (pathname.endsWith("/3")) return new Response(null, { status: 404 });
    if (pathname.endsWith("/tags")) {
      return Response.json([{ category: "meta", name: "no_import" }]);
    }
    if (init.method === "PATCH") return new Response(null, { status: 204 });
    return Response.json(fixture(Number(pathname.split("/").at(-1))));
  });
  const outcomes: string[] = [];
  await assert.rejects(async () => {
    for await (const { outcome } of applyGroupDecisions(gallery, plan)) {
      outcomes.push(outcome);
      if (outcome === "applied") throw new Error("log full");
    }
  }, /log full/);
  assert.deepEqual(outcomes, ["failed", "unavailable", "applied"]);
  assert.deepEqual(plan.individual, [cards[0], cards[1], cards[4]]);
});

Deno.test("verified import copies, checks the proof, labels default, then guards streaming", async () => {
  const image = fixture(1);
  const copy = { ...image, id: 2, canonical_path: "/default/1.jpg" };
  for (
    const failure of [
      "copy",
      "verify",
      "tags",
      "missing_label",
      "missing_copy",
      "reversed",
      "lost_after_conflict",
      "kept",
      "protected",
      "gone",
      "unsupported",
      "cleanup_error",
      "none",
    ]
  ) {
    const steps: string[] = [];
    const carried = ["none", "missing_label"].includes(failure)
      ? ["validation"]
      : [];
    const gallery = galleryMock(({ pathname, searchParams }, init, name) => {
      switch (pathname.slice("/api/v1/".length)) {
        case "images/1":
          if (steps.includes("delete")) {
            steps.push("confirm");
            assert.equal(name, "streaming");
            assert.equal(init.method ?? "GET", "GET");
            if (failure === "gone") return new Response(null, { status: 404 });
          }
          return Response.json({
            ...image,
            tags: [
              ...image.tags,
              ...carried.map((name) => ({ category: "meta", name })),
            ],
          });
        case "images/search":
          assert.equal(name, "default");
          return Response.json({ results: [] });
        case "openapi.json":
          return Response.json({
            paths: {
              "/images/{id}/transfer-copy": {
                post: { operationId: "verifiedTransferCopy" },
              },
              "/images/{id}/verify-file": {
                get: { operationId: "verifyOriginalFile" },
              },
            },
          });
        case "images/1/transfer-copy":
          steps.push("copy");
          assert.equal(name, "streaming");
          assert.equal(searchParams.get("gallery"), "streaming");
          assert.equal(init.method, "POST");
          assert.deepEqual(JSON.parse(String(init.body)), {
            target: "default",
            sha256: image.sha256,
            md5: image.md5,
          });
          return failure === "copy"
            ? new Response(null, { status: 400 })
            : Response.json(copy);
        case "images/2/verify-file":
          steps.push("verify");
          assert.equal(name, "default");
          assert.equal(searchParams.get("sha256"), image.sha256);
          assert.equal(searchParams.get("md5"), image.md5);
          return Response.json({
            verified: failure !== "verify",
            gallery: name,
            id: "2",
            md5: image.md5,
            sha256: image.sha256,
          });
        case "images/2/tags":
          steps.push("tags");
          assert.equal(name, "default");
          assert.equal(init.method, "POST");
          assert.deepEqual(JSON.parse(String(init.body)).tags.sort(), [
            "meta:import",
            "meta:streaming",
            "meta:train",
            ...carried.map((name) => `meta:${name}`),
          ]);
          return Response.json(
            failure === "tags"
              ? []
              : ["import", "streaming", "train", ...carried].map((name) => ({
                category: "meta",
                name,
              })),
          );
        case "images/2": {
          steps.push("labels");
          assert.equal(name, "default");
          assert.equal(init.method ?? "GET", "GET");
          const after = steps.includes("delete");
          if (
            failure === "missing_copy" ||
            (after && failure === "lost_after_conflict")
          ) {
            return new Response(null, { status: 404 });
          }
          const labels = ["import", "streaming", "train"];
          if (failure !== "missing_label") labels.push(...carried);
          if (after && failure === "reversed") labels.push("no_import");
          return Response.json({
            ...copy,
            tags: labels.map((name) => ({ category: "meta", name })),
          });
        }
        case "images/1/guarded":
          steps.push("delete");
          assert.equal(name, "streaming");
          assert.equal(init.method, "DELETE");
          assert.deepEqual(JSON.parse(String(init.body)), {
            sha256: image.sha256,
            tag_category: "meta",
            tag_name: "no_import",
            protected_tag_names: failure === "none"
              ? ["train", "train_import"]
              : ["train", "train_import", "validation"],
          });
          if (
            ["protected", "reversed", "lost_after_conflict"].includes(failure)
          ) {
            return new Response(null, { status: 412 });
          }
          if (failure === "gone" || failure === "unsupported") {
            return new Response(null, { status: 404 });
          }
          if (failure === "cleanup_error") {
            return new Response(null, { status: 503 });
          }
          return failure === "kept"
            ? Response.json({ kept_changed_files: 1 })
            : new Response(null, { status: 204 });
        default:
          throw new Error(`Unexpected request: ${pathname}`);
      }
    });
    const decision = gallery.decide(image, "import_train");
    const order = ["copy", "verify", "tags", "labels", "delete"];
    if (["copy", "verify", "tags"].includes(failure)) {
      await assert.rejects(decision, /HTTP 400|проверить копию|служебные теги/);
      assert.deepEqual(steps, order.slice(0, order.indexOf(failure) + 1));
      continue;
    }
    if (
      ["missing_label", "missing_copy", "reversed", "lost_after_conflict"]
        .includes(failure)
    ) {
      await assert.rejects(decision, /HTTP 404|подтвердить импорт/);
      assert.deepEqual(
        steps,
        failure.startsWith("missing_")
          ? order.slice(0, -1)
          : [...order, "labels"],
      );
      continue;
    }
    const result = await decision;
    assert.equal(result.outcome, "applied");
    const warnings: Record<string, string> = {
      kept: "files_retained",
      protected: "source_retained",
      unsupported: "source_retained",
      cleanup_error: "cleanup_unconfirmed",
    };
    assert.equal(result.warning, warnings[failure]);
    if (failure === "gone" || failure === "unsupported") order.push("confirm");
    if (["protected", "unsupported", "cleanup_error"].includes(failure)) {
      order.push("labels");
    }
    assert.deepEqual(steps, order);
  }
});

Deno.test("Remove protects meta:import and checks for changed files", async () => {
  const image = fixture(3);
  for (const status of [204, 200, 412]) {
    const gallery = galleryMock(({ pathname }, init, name) => {
      if (pathname.endsWith("/3")) return Response.json(image);
      if (pathname.endsWith("/search")) return Response.json({ results: [] });
      assert.equal(pathname, "/api/v1/images/3/guarded");
      assert.equal(name, "streaming");
      assert.equal(init.method, "DELETE");
      assert.deepEqual(JSON.parse(String(init.body)), {
        sha256: image.sha256,
        tag_category: "meta",
        tag_name: "import",
        protected_tag_names: [
          "no_import",
          "train_import",
          "validation",
        ],
      });
      return status === 200
        ? Response.json({ kept_changed_files: 1 })
        : new Response(null, { status });
    });
    assert.deepEqual(
      await gallery.decide(image, "remove"),
      status === 412
        ? { outcome: "stale" }
        : status === 200
        ? { outcome: "applied", warning: "files_retained" }
        : { outcome: "applied" },
    );
  }
});

Deno.test("missing scores sort after the entire negative regression range", () => {
  const cards = [undefined, -10, -1, 0, undefined, -4].map((import_score) => ({
    score: { import_score },
  }));
  assert.deepEqual(
    cards.sort(compareScores).map(({ score }) => score.import_score),
    [0, -1, -4, -10, undefined, undefined],
  );
});

Deno.test("ranked cards must still match the active rating after refresh", async () => {
  const cases = [
    { rating: "general", expected: [1] },
    { rating: "unrated", expected: [2] },
    { rating: "explicit", expected: [3] },
    { rating: "all", expected: [4, 3, 2, 1] },
  ];
  for (const { rating, expected } of cases) {
    const gallery = galleryMock(({ pathname }) => {
      if (pathname.endsWith("/search")) {
        return Response.json({
          results: [4, 3, 2, 1].map((id) => ({
            ...fixture(id),
            recommended: "true",
            import_score: id,
          })),
        });
      }
      const image = fixture(Number(pathname.split("/").at(-1)));
      if (image.id === 2 || image.id === 3) image.tags = [];
      if (image.id >= 3) {
        image.tags.push({ category: "rating", name: "explicit" });
      }
      return Response.json(image);
    });
    const feed = new RankedFeed(gallery, undefined, rating, "recommended");
    for (const id of expected) assert.equal((await feed.next())?.image.id, id);
    assert.equal(await feed.next(), undefined);
  }
});

Deno.test("unavailable without a scorer excludes saved recommendations in search and on refresh", async () => {
  const refreshed: number[] = [];
  const gallery = galleryMock(({ pathname, searchParams }) => {
    if (pathname.endsWith("/search")) {
      const terms = searchParams.get("q")!.split(" ");
      for (const value of ["true", "false", "maybe"]) {
        assert(terms.includes(`-recommended:${value}`));
      }
      return Response.json({
        results: ["true", "false", "maybe", null, undefined].map(
          (recommended, index) => ({ ...fixture(5 - index), recommended }),
        ),
      });
    }
    const id = Number(pathname.split("/").at(-1));
    refreshed.push(id);
    return Response.json({
      ...fixture(id),
      recommended: id === 2 ? "false" : null,
    });
  });
  const feed = new RankedFeed(gallery, undefined, "general", "unavailable");
  assert.equal((await feed.next())?.image.id, 1);
  assert.equal(await feed.next(), undefined);
  assert.deepEqual(refreshed, [2, 1]);
});

Deno.test("ranked filters page lazily using the full saved score and ID, including ties", async () => {
  for (
    const [filter, category] of [["recommended", "true"], [
      "uncertain",
      "maybe",
    ], ["rejected", "false"]] as const
  ) {
    const value = filter === "recommended"
      ? 9
      : filter === "uncertain"
      ? 0
      : -3.455555555;
    let searches = 0;
    const gallery = galleryMock(({ pathname, searchParams: params }) => {
      if (!pathname.endsWith("/search")) {
        return Response.json(fixture(Number(pathname.split("/").at(-1))));
      }
      searches++;
      assert.equal(params.get("sort"), "import_score");
      assert.equal(params.get("order"), "desc");
      assert.equal(params.get("include_total"), "false");
      const q = params.get("q")!.split(" ");
      for (
        const term of [
          "rating:general",
          "inbox:true",
          "-meta:import",
          "-meta:no_import",
          "-meta:train_import",
          `recommended:${category}`,
        ]
      ) assert(q.includes(term));
      assert.equal(
        params.get("after_import_score"),
        searches === 1 ? null : `${value}~2`,
      );
      const ids = searches === 1
        ? Array.from({ length: Number(params.get("limit")) }, (_, i) => 17 - i)
        : [1];
      return Response.json({
        results: ids.map((id) => ({
          ...fixture(id),
          import_score: value,
          recommended: category,
        })),
      });
    });
    const feed = new RankedFeed(gallery, undefined, "general", filter);
    for (let id = 17; id >= 1; id--) {
      const entry = await feed.next();
      assert.equal(entry?.image.id, id);
      assert.equal(entry?.score?.import_score, value);
      assert.equal(recommendationStatus(entry?.score), filter);
      assert.equal(searches, id === 1 ? 2 : 1);
    }
    assert.equal(await feed.next(), undefined);
    assert.equal(searches, 2);
  }
});

Deno.test("batch scan restarts once on revision drift after unsupported or unscored search", async () => {
  for (const unstable of [false, true]) {
    const cursors: string[] = [];
    const gallery = galleryMock(({ pathname, searchParams: params }) => {
      if (!pathname.endsWith("/search")) {
        return Response.json(fixture(Number(pathname.split("/").at(-1))));
      }
      if (params.get("sort") === "import_score") {
        return unstable
          ? Response.json({
            results: [{
              ...fixture(65),
              import_score: null,
              recommended: null,
            }],
          })
          : new Response(null, { status: 400 });
      }
      const cursor = params.get("q")!.match(/id:<\d+/)?.[0] ?? "start";
      cursors.push(cursor);
      const results = cursor === "start"
        ? Array.from({ length: 64 }, (_, i) => fixture(65 - i))
        : [fixture(1)];
      return Response.json({ results });
    });
    const revisions = ["old", "new", "new", unstable ? "newer" : "new"];
    const scorer = new Scorer("http://localhost", "test", (_input, init) => {
      const revision = revisions.shift();
      assert(revision);
      const batch = JSON.parse(String(init?.body)) as Image[];
      return Promise.resolve(
        Response.json({
          revision,
          results: batch.map(({ sha256 }) => ({
            sha256,
            import_threshold: 0,
            import_score: revision === "old"
              ? 10
              : Number(sha256) === 1
              ? 5
              : -1,
          })),
        }),
      );
    });
    const feed = new RankedFeed(gallery, scorer, "general", "recommended");
    if (unstable) {
      await assert.rejects(feed.next(), RevisionChanged);
    } else {
      const first = await feed.next();
      assert.equal(first?.image.id, 1);
      assert.equal(first?.score?.revision, "new");
      assert.equal(await feed.next(), undefined);
    }
    assert.deepEqual(cursors, ["start", "id:<2", "start", "id:<2"]);
    assert.equal(revisions.length, 0);
  }
});

Deno.test("revision pin ignores empty values and checks per-item and batch revisions", async () => {
  const pin = new ScoreRevision();
  const image = fixture(42);
  const results = [
    { revision: "", results: [image] },
    { results: [{ ...image, revision: "a" }] },
    { revision: "a", results: [{ ...image, revision: "b" }] },
    { revision: "b", results: [{ ...image, cache_miss: true }] },
  ];
  const scorer = new Scorer(
    "http://localhost",
    "test",
    () => Promise.resolve(Response.json(results.shift())),
  );
  await scorer.scores([image], pin);
  assert.equal(pin.value, undefined);
  await scorer.scores([image], pin);
  assert.equal(pin.value, "a");
  await assert.rejects(scorer.scores([image], pin), RevisionChanged);
  await assert.rejects(scorer.scores([image], pin), RevisionChanged);
  assert.equal(pin.value, "a");
});

for (const continuation of ["nonempty", "empty changed", "empty stable"]) {
  Deno.test(`cursor revision check avoids replaying shown cards (${continuation})`, async () => {
    const cursors: (string | null)[] = [];
    let healthChecks = 0;
    const gallery = galleryMock(({ pathname, searchParams }) => {
      if (!pathname.endsWith("/search")) {
        return Response.json(fixture(Number(pathname.split("/").at(-1))));
      }
      assert.equal(searchParams.get("sort"), "import_score");
      cursors.push(searchParams.get("after_import_score"));
      const ids = cursors.length === 1
        ? Array.from({ length: 16 }, (_, i) => 18 - i)
        : cursors.length === 2
        ? continuation === "nonempty" ? [2] : []
        : [18, 1];
      return Response.json({
        results: ids.map((id) => ({
          ...fixture(id),
          import_score: 4,
          recommended: "true",
        })),
      });
    });
    const scorer = new Scorer("http://localhost", "test", (input, init) => {
      if (new URL(String(input)).pathname === "/health") {
        healthChecks++;
        assert.equal(init?.method ?? "GET", "GET");
        assert.equal(
          new Headers(init?.headers).get("Authorization"),
          "Bearer test",
        );
        return Promise.resolve(Response.json({
          revision: continuation === "empty stable" ? "old" : "new",
        }));
      }
      const batch = JSON.parse(String(init?.body)) as Image[];
      return Promise.resolve(Response.json({
        revision: cursors.length === 1 ? "old" : "new",
        results: batch.map(({ sha256 }) => ({
          sha256,
          import_score: 4,
          import_std: 0.3,
        })),
      }));
    });
    const feed = new RankedFeed(gallery, scorer, "general", "recommended");
    for (let id = 18; id >= 3; id--) {
      assert.equal((await feed.next())?.image.id, id);
    }
    const next = await feed.next();
    assert.equal(healthChecks, continuation === "nonempty" ? 0 : 1);
    if (continuation === "empty stable") {
      assert.equal(next, undefined);
      assert.deepEqual(cursors, [null, "4~3"]);
      assert.equal(await feed.next(), undefined);
      assert.equal(healthChecks, 1);
      return;
    }
    assert.equal(next?.image.id, 1);
    assert.equal(next?.score?.revision, "new");
    assert.equal(next?.score?.import_std, 0.3);
    assert.deepEqual(cursors, [null, "4~3", null]);
    assert.equal(await feed.next(), undefined);
  });
}
