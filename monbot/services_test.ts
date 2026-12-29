import assert from "node:assert/strict";
import type { Api, Context, InlineKeyboard } from "grammy";
import {
  AlertTracker,
  type DeepHealth,
  formatHealth,
  formatSla,
  type SlaStatus,
  startAlertPoller,
} from "./alerts.ts";
import {
  ArenaSessions,
  composePairCollage,
  MonLearnerClient,
} from "./arena.ts";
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
  PendingDeletes,
  RankedFeed,
  rankLabel,
  recommendationStatus,
  RevisionChanged,
  runFfmpeg,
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
        {
          sha256: image.sha256,
          import_score: 0.7,
          import_std: 0.125,
          rank: 6.1,
        },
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
  assert.equal(rankLabel(result[1]), " · Rank +6,1");
  assert.equal(rankLabel({ rank: 0 }), " · Rank 0");
  assert.equal(rankLabel({ rank: NaN }), "");
  assert.equal(rankLabel(), "");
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

Deno.test("forced SFW refresh bypasses cached false and supersedes pending checks", async () => {
  const delayed = Promise.withResolvers<Response>();
  let calls = 0;
  const sfw = new GlobalSfw("https://learner.test", "test", () => {
    calls++;
    if (calls === 2) return delayed.promise;
    if (calls === 4) {
      return Promise.resolve(new Response(null, { status: 503 }));
    }
    return Promise.resolve(Response.json({ sfw: calls !== 1 }));
  }, () => 0);
  assert.equal(await sfw.enabled(), false);
  const old = sfw.enabled(true);
  assert.equal(await sfw.enabled(true), true);
  delayed.resolve(Response.json({ sfw: false }));
  assert.equal(await old, true);
  assert.equal(await sfw.enabled(), true);
  await assert.rejects(sfw.enabled(true), /503/);
  assert.equal(await sfw.enabled(), true);
  assert.equal(calls, 5);
});

Deno.test("cleanup retries failed Telegram deletes and forgets absent messages", async () => {
  const calls: number[][] = [];
  const deletes = new PendingDeletes((chat, message) => {
    calls.push([chat, message]);
    if (message === 1) {
      return Promise.reject(
        new Error("Bad Request: message to delete not found"),
      );
    }
    if (chat === 2 && calls.length === 3) {
      return Promise.reject(new Error("timeout"));
    }
    return Promise.resolve(true);
  });
  deletes.add(1, 1);
  deletes.add(1, 2);
  deletes.add(2, 2);
  await deletes.retry();
  assert.equal(deletes.size, 1);
  await deletes.retry();
  assert.equal(deletes.size, 0);
  assert.deepEqual(calls, [[1, 1], [1, 2], [2, 2], [2, 2]]);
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

const health: DeepHealth = {
  status: "ok",
  generated_at: "2026-01-01T00:00:00Z",
  uptime_seconds: 100,
  services: Object.fromEntries(
    ["monlearner", "python_worker", "monbooru", "scorer", "monembeddb"]
      .map((name) => [name, { ok: true, latency_ms: 4, detail: "ok" }]),
  ),
  memory: {
    rss_mb: 145,
    heap_used_mb: 42,
    system_free_mb: 1820,
    system_total_mb: 8192,
    pressure: "normal",
  },
  sla: {
    status: "ok",
    breaches: 0,
    errors_5xx: 0,
    worst_class: "interactive",
    worst_p95_ms: 74,
  },
  backup: {
    ok: true,
    last_backup_at: "2025-12-31T19:00:00Z",
    age_hours: 5,
    stale: false,
    verify_ok: true,
    error: null,
  },
  alerts: [],
};
const sla: SlaStatus = {
  generated_at: health.generated_at,
  uptime_seconds: 100,
  total_requests: 420,
  error_5xx_count: 0,
  breach_count: 1,
  classes: {
    interactive: {
      target_p95_ms: 150,
      alert_ms: 500,
      count: 100,
      p50_ms: 30,
      p95_ms: 74,
      p99_ms: 105,
      breaches: 1,
      errors_5xx: 0,
      status: "warn",
    },
  },
  routes: [{ route: "GET /fast", p95_ms: 10 }, {
    route: "GET /slow",
    p95_ms: 500,
    breaches: 1,
  }],
  slow_requests: [{
    route: "GET /slow",
    method: "GET",
    path: "/slow",
    duration_ms: 600,
  }],
};

const arenaState = {
  sfw: false,
  today_matches: 1,
  daily_goal: 100,
  active_matches: 2,
  items_count: 4,
};
function arenaPair(a: number, b: number, mode = "top") {
  const item = (id: number) => ({
    md5: String(id).repeat(32),
    image_id: String(id),
    rating: "general",
    gallery: "default",
    elo: 1600,
    matches: 2,
    preview_url: `/api/arena/image?image_id=${id}&kind=thumb`,
    original_url: `/api/arena/image?image_id=${id}&kind=original`,
  });
  const left = item(a), right = item(b);
  return { left, right, mode, pair_id: `${left.md5}:${right.md5}` };
}

Deno.test("MonLearner uses authenticated Arena routes and typed health and SLA responses", async () => {
  const pair = arenaPair(1, 2);
  const vote = {
    match_id: "test-vote",
    left_md5: pair.left.md5,
    right_md5: pair.right.md5,
    mode: "top",
    outcome: "left",
  } as const;
  const change = {
    md5: pair.left.md5,
    delta_elo: 14,
    elo_after: 1614,
    matches: 3,
  };
  const responses: Record<string, unknown> = {
    "/api/arena/pairs?mode=top&count=2": { pairs: [pair] },
    "/api/arena/vote": { match: vote, left: change, state: arenaState },
    "/api/arena/undo": { undone_match_id: vote.match_id, state: arenaState },
    "/api/arena/state": arenaState,
    "/api/health/deep": health,
    "/api/observability/sla": sla,
  };
  const client = new MonLearnerClient(
    "https://learner.test/",
    "test",
    (input, init) => {
      const url = new URL(String(input));
      assert.equal(url.origin, "https://learner.test");
      const headers = new Headers(init?.headers);
      assert.equal(headers.get("authorization"), "Bearer test");
      assert.equal(init?.redirect, "error");
      assert.ok(init?.signal);
      const path = url.pathname + url.search;
      if (path.endsWith("/vote") || path.endsWith("/undo")) {
        assert.equal(init?.method, "POST");
        assert.equal(headers.get("content-type"), "application/json");
        assert.deepEqual(
          JSON.parse(String(init?.body)),
          path.endsWith("/vote") ? vote : { expected_match_id: vote.match_id },
        );
      } else assert.equal(init?.method, "GET");
      if (path === pair.left.preview_url) {
        return Promise.resolve(
          new Response(new Uint8Array([1, 2, 3])),
        );
      }
      return Promise.resolve(
        path in responses
          ? Response.json(responses[path])
          : new Response(null, { status: 403 }),
      );
    },
  );
  assert.deepEqual((await client.arenaPair("top", 2)).pairs, [pair]);
  assert.deepEqual(await client.arenaStatus(), arenaState);
  assert.equal((await client.arenaVote(vote)).left.delta_elo, 14);
  assert.equal(
    (await client.arenaUndo(vote.match_id)).undone_match_id,
    vote.match_id,
  );
  assert.deepEqual(
    await client.fetchImage(pair.left.preview_url),
    new Uint8Array([1, 2, 3]),
  );
  await assert.rejects(client.fetchImage("https://other.test/x"), /адрес/);
  await assert.rejects(client.fetchImage(pair.right.preview_url), /HTTP 403/);
  assert.deepEqual(await client.deepHealth(), health);
  assert.deepEqual(await client.slaStatus(), sla);
});

Deno.test("Arena reuses the message, rejects stale votes, guards undo and keeps challenger blind", async () => {
  const first = arenaPair(1, 2), second = arenaPair(3, 4);
  const votes: Record<string, unknown>[] = [];
  const undos: unknown[] = [];
  const client = new MonLearnerClient(
    "https://learner.test",
    "test",
    (input, init) => {
      const url = new URL(String(input));
      const reply = (data: unknown) => Promise.resolve(Response.json(data));
      if (url.pathname.endsWith("/state")) return reply(arenaState);
      if (url.pathname.endsWith("/pairs")) {
        const pairs = url.searchParams.get("mode") === "challenger"
          ? [arenaPair(1, 3, "challenger")]
          : [first, second];
        return reply({ pairs });
      }
      if (url.pathname.endsWith("/image")) {
        return Promise.resolve(
          new Response("photo"),
        );
      }
      const body = JSON.parse(String(init?.body));
      const changes = {
        left: {
          md5: first.left.md5,
          delta_elo: 14,
          elo_after: 1614,
          matches: 3,
        },
        right: {
          md5: first.right.md5,
          delta_elo: -14,
          elo_after: 1586,
          matches: 3,
        },
        state: arenaState,
      };
      if (url.pathname.endsWith("/vote")) {
        votes.push(body);
        return reply({ ...changes, match: body });
      }
      undos.push(body);
      return reply({ ...changes, undone_match_id: body.expected_match_id });
    },
  );
  let key = "", caption = "", sent = 0, edits = 0;
  let failEdit = false;
  const readKeyboard = (keyboard: InlineKeyboard) => {
    const button = keyboard.inline_keyboard[0][0];
    assert.ok("callback_data" in button);
    key = button.callback_data.split(":")[2];
  };
  const ctx = {
    chat: { id: 42 },
    callbackQuery: { message: { message_id: 7 } },
    answerCallbackQuery: () => Promise.resolve(),
    editMessageCaption(
      options: { caption: string; reply_markup: InlineKeyboard },
    ) {
      caption = options.caption;
      readKeyboard(options.reply_markup);
      return Promise.resolve(true);
    },
    replyWithPhoto(
      _file: unknown,
      options: { caption: string; reply_markup: InlineKeyboard },
    ) {
      sent++;
      caption = options.caption;
      readKeyboard(options.reply_markup);
      return Promise.resolve({ message_id: 7 });
    },
  } as unknown as Context;
  const api = {
    editMessageMedia(
      chat: number,
      message: number,
      media: { caption: string },
      options: { reply_markup: InlineKeyboard },
    ) {
      assert.equal(chat, 42);
      assert.equal(message, 7);
      if (failEdit) throw new Error("Telegram timeout");
      edits++;
      caption = media.caption;
      readKeyboard(options.reply_markup);
      return Promise.resolve(true);
    },
  } as unknown as Api;
  const arena = new ArenaSessions(
    client,
    api,
    () => Promise.resolve(false),
    () => "test-photo",
    () => Promise.resolve(new Uint8Array([1])),
  );
  await arena.start(ctx);
  const original = key;
  await arena.handle(ctx, "left", key);
  assert.match(caption, /#3 · Elo/);
  assert.match(caption, /✓ #1 \+14 Elo/);
  await arena.handle(ctx, "right", original);
  assert.equal(votes.length, 1);
  assert.equal(votes[0].match_id, original);
  assert.equal(votes[0].mode, "top");
  await arena.handle(ctx, "undo", key);
  assert.deepEqual(undos, [{ expected_match_id: original }]);
  assert.match(caption, /#1 · Elo/);
  await arena.handle(ctx, "challenger", key);
  assert.doesNotMatch(caption, /Elo/);
  assert.equal(sent, 1);
  assert.equal(edits, 3);
  assert.equal(votes.length, 1);
  failEdit = true;
  const previous = key;
  await arena.handle(ctx, "right", previous);
  assert.match(caption, /✓ #3/);
  assert.doesNotMatch(caption, /Elo/);
  assert.match(caption, /Обновить/);
  assert.notEqual(key, previous);
  await arena.handle(ctx, "right", previous);
  failEdit = false;
  await arena.handle(ctx, "skip", key);
  assert.equal(votes.length, 2);
  assert.equal(edits, 4);
});

function arenaScenario(
  pairs: (query: URLSearchParams) => ReturnType<typeof arenaPair>[],
  sfw: GlobalSfw,
  failDeleteOnce?: number,
) {
  const calls = {
    captions: [] as string[],
    replies: [] as string[],
    queries: [] as URLSearchParams[],
    deletes: [] as number[],
    markup: 0,
    zoom: 0,
    undo: 0,
    key: "",
  };
  const client = new MonLearnerClient(
    "https://learner.test",
    "test",
    (input, init) => {
      const { pathname, searchParams } = new URL(String(input));
      if (pathname.endsWith("/pairs")) {
        calls.queries.push(searchParams);
        return Promise.resolve(Response.json({ pairs: pairs(searchParams) }));
      }
      if (pathname.endsWith("/state")) {
        return Promise.resolve(
          Response.json(arenaState),
        );
      }
      if (pathname.endsWith("/image")) {
        const bad = searchParams.get("image_id") === "9";
        return Promise.resolve(
          new Response("image", { status: bad ? 404 : 200 }),
        );
      }
      if (pathname.endsWith("/undo")) calls.undo++;
      const vote = JSON.parse(String(init?.body));
      return Promise.resolve(Response.json({
        state: arenaState,
        match: { ...vote, undone: true },
        left: { md5: vote.left_md5 },
        right: { md5: vote.right_md5 },
      }));
    },
  );
  client.zoomPhoto = () => Promise.resolve(new Uint8Array([1]));
  const record = (caption: string, keyboard: InlineKeyboard) => {
    calls.captions.push(caption);
    const button = keyboard.inline_keyboard[0][0];
    assert.ok("callback_data" in button);
    calls.key = button.callback_data.split(":")[2];
  };
  const ctx = {
    chat: { id: 42 },
    callbackQuery: { message: { message_id: 7 } },
    answerCallbackQuery: () => Promise.resolve(),
    reply(text: string) {
      calls.replies.push(text);
      return Promise.resolve();
    },
    replyWithPhoto(
      _file: unknown,
      options: { caption: string; reply_markup: InlineKeyboard },
    ) {
      record(options.caption, options.reply_markup);
      return Promise.resolve({ message_id: 7 });
    },
    editMessageReplyMarkup() {
      calls.markup++;
      return Promise.reject(new Error("Bad Request: message is not modified"));
    },
    replyWithMediaGroup() {
      calls.zoom++;
      return Promise.resolve([{ message_id: 8 }, { message_id: 9 }]);
    },
  } as unknown as Context;
  const api = {
    editMessageMedia(
      _chat: number,
      _message: number,
      media: { caption: string },
      options: { reply_markup: InlineKeyboard },
    ) {
      record(media.caption, options.reply_markup);
      return Promise.resolve(true);
    },
    deleteMessage(_chat: number, id: number) {
      calls.deletes.push(id);
      if (id === failDeleteOnce) {
        failDeleteOnce = undefined;
        return Promise.reject(new Error("Telegram timeout"));
      }
      return Promise.resolve(true);
    },
  } as unknown as Api;
  const arena = new ArenaSessions(
    client,
    api,
    (force) => sfw.enabled(force),
    () => "photo",
    () => Promise.resolve(new Uint8Array([1])),
  );
  return {
    calls,
    reset: () => arena.reset(),
    start: () => arena.start(ctx),
    handle: (action: string) => arena.handle(ctx, action, calls.key),
  };
}

Deno.test("Arena reset keeps failed zoom deletes after the session is gone", async () => {
  const sfw = new GlobalSfw(
    "https://learner.test",
    "test",
    () => Promise.resolve(Response.json({ sfw: false })),
  );
  const { start, handle, reset, calls } = arenaScenario(
    () => [arenaPair(1, 2)],
    sfw,
    8,
  );
  await start();
  await handle("zoom");
  assert.equal(calls.zoom, 1);
  await reset();
  assert.deepEqual(calls.deletes.toSorted(), [7, 8, 9]);
  await reset();
  await reset();
  assert.deepEqual(calls.deletes.slice(3), [8]);
});

Deno.test("Arena skips failed previews, excludes the voted pair on fallback and never confirms an undone match", async () => {
  const first = arenaPair(9, 2),
    second = arenaPair(3, 4),
    third = arenaPair(5, 6);
  let request = 0;
  const sfw = new GlobalSfw(
    "https://learner.test",
    "test",
    () => Promise.resolve(Response.json({ sfw: false })),
  );
  const { start, handle, calls } = arenaScenario(() => {
    request++;
    return request === 1 ? [first, second] : request === 2 ? [] : [third];
  }, sfw);
  await start();
  assert.match(calls.captions[0], /#3 · Elo/);
  await handle("mode");
  await handle("back");
  assert.equal(calls.markup, 2);
  await handle("left");
  assert.equal(calls.queries[2].get("exclude"), second.pair_id);
  assert.deepEqual(calls.queries[2].getAll("exclude_md5"), [first.left.md5]);
  assert.match(calls.captions[1], /#5 · Elo/);
  assert.match(
    [...calls.captions, ...calls.replies].join(" "),
    /уже отмен[её]н/i,
  );
  assert.doesNotMatch(calls.captions[1], /✓/);
  await handle("undo");
  assert.equal(calls.undo, 0);
});

for (const action of ["skip", "zoom"]) {
  Deno.test(`Arena forces SFW before ${action} and replaces unsafe media even within cache TTL`, async () => {
    const first = arenaPair(1, 2),
      next = arenaPair(3, 4),
      safe = arenaPair(5, 6);
    first.left.rating = "explicit";
    next.right.rating = "sensitive";
    let enabled = false;
    const sfw = new GlobalSfw(
      "https://learner.test",
      "test",
      () => Promise.resolve(Response.json({ sfw: enabled })),
      () => 0,
    );
    const { calls, start, handle } = arenaScenario(
      (query) => query.get("rating") === "general" ? [safe] : [first, next],
      sfw,
    );
    await start();
    enabled = true;
    assert.equal(await sfw.enabled(), false);
    await handle(action);
    assert.equal(calls.zoom, 0);
    assert.ok(calls.deletes.includes(7));
    assert.equal(calls.captions.length, 2);
    assert.match(calls.captions[1], /#5 · Elo/);
    assert.doesNotMatch(calls.captions[1], /#3|#4/);
  });
}

Deno.test("Arena fails closed when the SFW check for a prepared collage fails", async () => {
  const unsafe = arenaPair(1, 2);
  unsafe.left.rating = "unknown";
  let fail = false;
  const sfw = new GlobalSfw(
    "https://learner.test",
    "test",
    () =>
      Promise.resolve(
        fail
          ? new Response(null, { status: 503 })
          : Response.json({ sfw: false }),
      ),
    () => 0,
  );
  assert.equal(await sfw.enabled(), false);
  fail = true;
  const { calls, start } = arenaScenario(() => [unsafe], sfw);
  await start();
  assert.deepEqual(calls.captions, []);
});

Deno.test("Health and SLA show all services, storage, class thresholds and ordered slow routes", () => {
  const summary = formatHealth(health, sla);
  for (const service in health.services) assert.ok(summary.includes(service));
  assert.match(summary, /RSS 145 МБ/);
  assert.match(summary, /interactive · p95 74 мс/);
  assert.match(summary, /Резервная копия · в норме · проверена · возраст 5 ч/);
  const unknown = formatHealth({
    ...health,
    backup: { ...health.backup, verify_ok: null },
  });
  assert.match(unknown, /без проверки/);
  assert.match(unknown, /interactive · p95 74 мс/);
  const report = formatSla(sla);
  assert.match(report, /p50 30 мс · p95 74 мс · p99 105 мс/);
  assert.match(report, /Цель p95 150 мс/);
  assert.ok(report.indexOf("/slow") < report.indexOf("/fast"));
  assert.match(report, /GET \/slow · 600 мс/);
  assert.doesNotMatch(report, /GET GET/);
});

Deno.test("Health tolerates unavailable memory pressure, unprobed SSH and new status labels", () => {
  const summary = formatHealth({
    ...health,
    memory: {
      ...health.memory,
      pressure: "unknown",
      system_free_mb: null,
      system_total_mb: null,
    },
    services: {
      monembeddb: { ok: true, detail: "ssh (not probed)", latency_ms: 0 },
    },
  });
  assert.match(summary, /нагрузка на память — нет данных/);
  assert.match(summary, /⚪ monembeddb · Не проверен/);
  assert.doesNotMatch(summary, /✅ monembeddb|0 мс/);
  const future = structuredClone(health);
  Object.assign(future, { status: "future" });
  Object.assign(future.memory, { pressure: null });
  Object.assign(future.sla, { status: "idle" });
  assert.match(
    formatHealth(future),
    /MonLearner · future[^]*нагрузка на память — неизвестно[^]*SLA · idle/,
  );
  const report = structuredClone(sla);
  Object.assign(report.classes.interactive, { status: "idle" });
  assert.match(formatSla(report), /interactive · idle/);
});

function deliveredAlerts(cooldownMs?: number) {
  const tracker = new AlertTracker(cooldownMs);
  return (snapshot: Pick<DeepHealth, "alerts"> | null, now: number) =>
    tracker.update(snapshot, now).map((delivery) => {
      delivery.delivered(now);
      return delivery.message;
    });
}

Deno.test("AlertTracker deduplicates per key until cooldown and reports recovery once", () => {
  const update = deliveredAlerts(1000);
  const backup = {
    key: "backup",
    severity: "warn",
    title: "Резервная копия",
    detail: "Старше 36 ч",
  } as const;
  const ram = {
    key: "memory",
    severity: "critical",
    title: "Память",
    detail: "100 МБ",
  } as const;
  const alerts = [backup, ram];
  const warning = "⚠️ Резервная копия\nСтарше 36 ч";
  assert.deepEqual(update({ alerts: [backup, backup] }, 0), [warning]);
  assert.deepEqual(update({ alerts }, 250), ["🚨 Память\n100 МБ"]);
  assert.deepEqual(update({ alerts }, 999), []);
  assert.deepEqual(update({ alerts }, 1000), [warning]);
  assert.deepEqual(update({ alerts: [ram] }, 1100), [
    "✅ Восстановлено: Резервная копия",
  ]);
  assert.deepEqual(update({ alerts }, 1200), [warning]);
  assert.equal(update(health, 1220).length, 2);
  assert.deepEqual(update(health, 1230), []);
});

Deno.test("AlertTracker needs two consecutive failures and does not clear active alerts during an outage", () => {
  const update = deliveredAlerts();
  const active = {
    alerts: [{ key: "sla", severity: "warn", title: "SLA", detail: "" }],
  } as const;
  const snapshot = { alerts: [...active.alerts] };
  assert.deepEqual(update(snapshot, 0), ["⚠️ SLA"]);
  assert.deepEqual(update(null, 1), []);
  assert.deepEqual(update(snapshot, 2), []);
  assert.deepEqual(update(null, 3), []);
  assert.match(update(null, 4)[0], /🚨 MonLearner недоступен/);
  assert.deepEqual(update(null, 5), []);
  assert.deepEqual(update(snapshot, 6), [
    "✅ Восстановлено: Доступ к MonLearner",
  ]);
  assert.deepEqual(update(health, 7), ["✅ Восстановлено: SLA"]);
});

Deno.test("Alert poller retries per recipient, escalates immediately and retries failed recoveries", async () => {
  const finished = Promise.withResolvers<void>();
  let poll = 0;
  const calls: [number, number, string][] = [];
  const stop = startAlertPoller({
    client: {
      deepHealth() {
        poll++;
        if (poll === 8) finished.resolve();
        const severity = poll <= 2 ? "warn" : "critical";
        return Promise.resolve({
          ...health,
          alerts: poll <= 4
            ? [{ key: "memory", title: "Память", detail: "", severity }]
            : [],
        } as DeepHealth);
      },
    },
    userIds: [1, 2, 2],
    intervalSeconds: 0.001,
    cooldownSeconds: 1800,
    send(userId, message) {
      calls.push([poll, userId, message]);
      return userId === 1 && [1, 3, 5].includes(poll)
        ? Promise.reject(new Error("temporary failure"))
        : Promise.resolve();
    },
  });
  try {
    await finished.promise;
  } finally {
    stop();
  }
  assert.deepEqual(calls, [
    [1, 1, "⚠️ Память"],
    [1, 2, "⚠️ Память"],
    [2, 1, "⚠️ Память"],
    [3, 1, "🚨 Память"],
    [3, 2, "🚨 Память"],
    [4, 1, "🚨 Память"],
    [5, 1, "✅ Восстановлено: Память"],
    [5, 2, "✅ Восстановлено: Память"],
    [6, 1, "✅ Восстановлено: Память"],
  ]);
});

Deno.test("Alert poller honors zero interval and aborts in-flight requests on stop", async () => {
  let polls = 0, deliveries = 0;
  const pending = Promise.withResolvers<DeepHealth>();
  let signalUsed: AbortSignal | undefined;
  const options = {
    client: {
      deepHealth(signal?: AbortSignal) {
        polls++;
        signalUsed = signal;
        return pending.promise;
      },
    },
    userIds: [1],
    send: () => Promise.resolve(++deliveries),
  };
  startAlertPoller({ ...options, intervalSeconds: 0 })();
  assert.equal(polls, 0);
  const stop = startAlertPoller(options);
  assert.equal(polls, 1);
  stop();
  assert.equal(signalUsed?.aborted, true);
  pending.resolve({
    ...health,
    alerts: [{ key: "sla", severity: "warn", title: "SLA", detail: "" }],
  });
  await Promise.resolve();
  assert.equal(deliveries, 0);
});

function ffmpegAvailable() {
  if (
    Deno.permissions.querySync({ name: "run", command: "ffmpeg" }).state !==
      "granted"
  ) return false;
  try {
    return new Deno.Command("ffmpeg", {
      args: ["-version"],
      stdout: "null",
      stderr: "null",
    }).outputSync().success;
  } catch (error) {
    if (error instanceof Deno.errors.NotFound) return false;
    throw error;
  }
}

Deno.test({
  name: "ffmpeg timeout cancels a stalled input stream and reaps the process",
  ignore: !ffmpegAvailable(),
  async fn() {
    let cancelled = false;
    const input = new ReadableStream<Uint8Array>({
      cancel() {
        cancelled = true;
        return new Promise<void>(() => {});
      },
    });
    const output = await runFfmpeg(
      input,
      ["-f", "image2pipe", "-i", "pipe:0", "-f", "null", "-"],
      "ffmpeg",
      100,
    );
    assert.equal(output.length, 0);
    assert.ok(cancelled);
    assert.equal(input.locked, false);
  },
});

Deno.test({
  name:
    "composePairCollage creates a landscape JPEG with red on the left and blue on the right",
  ignore: !ffmpegAvailable(),
  async fn() {
    const png = (color: string, size: string) =>
      runFfmpeg(new Blob().stream(), [
        "-f",
        "lavfi",
        "-i",
        `color=${color}:s=${size}`,
        "-frames:v",
        "1",
        "-c:v",
        "png",
        "-f",
        "image2pipe",
        "pipe:1",
      ], "ffmpeg");
    const photo = await composePairCollage(
      await png("red", "80x160"),
      await png("blue", "128x90"),
      "ffmpeg",
    );
    assert.deepEqual([...photo.slice(0, 2)], [0xff, 0xd8]);
    assert.deepEqual([...photo.slice(-2)], [0xff, 0xd9]);
    const rgb = await runFfmpeg(new Blob([photo]).stream(), [
      "-f",
      "image2pipe",
      "-i",
      "pipe:0",
      "-frames:v",
      "1",
      "-pix_fmt",
      "rgb24",
      "-f",
      "rawvideo",
      "pipe:1",
    ], "ffmpeg");
    const width = 1606, height = 800;
    assert.equal(rgb.length, width * height * 3);
    const pixel = (x: number) => (width * (height / 2) + x) * 3;
    assert.ok(rgb[pixel(400)] > 240 && rgb[pixel(400) + 2] < 15);
    assert.ok(rgb[pixel(1206)] < 15 && rgb[pixel(1206) + 2] > 240);
  },
});
