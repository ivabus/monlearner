import assert from "node:assert/strict";
import { join } from "node:path";
import {
  activePhashGroups,
  adaptiveKFactor,
  ARENA_ITEMS_COLUMNS,
  ARENA_MATCHES_COLUMNS,
  type ArenaItem,
  type ArenaMatch,
  type ArenaOutcome,
  ArenaStore,
  BT_AUTO_FLUSH_INTERVAL,
  BT_GROUP_PRIOR_STD,
  BT_PRIOR_STD,
  ELO_BOOTSTRAP_SCALE,
  ELO_CENTER,
  ELO_LOGIT_SCALE,
  eloExpected,
  normalizeEloScores,
  outcomeValue,
  PHASH_GROUP_MAX_BITS,
  recomputeArenaRatings,
} from "./arena-storage.ts";
import { type ArenaDeps, phashDistance, registerArena, selectPairs } from "./arena.ts";
import { HttpError, Router } from "./http.ts";
import { Monbooru } from "./monbooru.ts";
import { DEFAULT_SOURCE } from "./storage.ts";

function item(id: number, init_elo = ELO_CENTER): ArenaItem {
  return {
    md5: id.toString(16).padStart(32, "0"),
    image_id: String(id),
    gallery: "default",
    sha256: id.toString(16).padStart(64, "0"),
    phash: "",
    rating: "general",
    source: "import_dataset",
    label: null,
    init_elo,
    elo: init_elo,
    score: 0,
    matches: 0,
    wins: 0,
    losses: 0,
    draws: 0,
    updated_at: "",
  };
}

function match(a: number, b: number, outcome: ArenaOutcome = "left", undone = false): ArenaMatch {
  const left = item(a), right = item(b);
  return {
    match_id: crypto.randomUUID(),
    timestamp: "2026-01-01T00:00:00Z",
    left_md5: left.md5,
    right_md5: right.md5,
    left_image_id: left.image_id,
    right_image_id: right.image_id,
    left_gallery: left.gallery,
    right_gallery: right.gallery,
    outcome,
    undone,
    mode: "mixed",
    k_factor: 48,
    left_elo_before: 1500,
    right_elo_before: 1500,
    left_elo_after: 1500,
    right_elo_after: 1500,
  };
}

function temporaryStore() {
  const dir = Deno.makeTempDirSync();
  return {
    dir,
    store: new ArenaStore(dir),
    [Symbol.dispose]() {
      Deno.removeSync(dir, { recursive: true });
    },
  };
}

Deno.test("Arena uses the median, population standard deviation, and symmetric score limits", () => {
  assert.deepEqual(normalizeEloScores([]), { center: 1500, std: 150, sigma_span: 3 });
  assert.deepEqual(normalizeEloScores([item(1, 800), item(2, 800)]), {
    center: 800,
    std: 150,
    sigma_span: 3,
  });
  const nearTies = [item(1, 1500.0005), item(2, 1499.9995)];
  nearTies[0].score = 3;
  assert.equal(normalizeEloScores(nearTies).std, ELO_BOOTSTRAP_SCALE);
  assert.deepEqual(nearTies.map((row) => row.score), [0, 0]);
  assert.equal(normalizeEloScores([item(1, -0.001), item(2, 0.001)]).std, 0.001);
  const items = [1000, 1200, 1400, 2000].map((elo, i) => item(i + 1, elo));
  const scale = normalizeEloScores(items);
  assert.equal(scale.center, 1300);
  assert.equal(scale.std, Math.sqrt(140000));
  assert.equal(items[1].score, -1000 / (3 * scale.std));
  const outliers = [
    item(1, 0),
    ...Array.from({ length: 30 }, (_, i) => item(i + 2, 1485 + i)),
    item(32, 3000),
  ];
  normalizeEloScores(outliers);
  assert.equal(outliers[0].score, -10);
  assert.equal(outliers.at(-1)!.score, 10);
  assert(outliers.every(({ score }, i) => Math.abs(score) <= 10 && (!i || outliers[i - 1].score < score)));
});

for (const mode of ["bt-map", "elo-replay"] as const) {
  Deno.test(`Arena ${mode} rebuilds counts, ignores undone matches and restores idle priors`, () => {
    const items = [item(1), item(2), { ...item(3, 1760.123), elo: 2000, matches: 5, draws: 5 }];
    const stats = recomputeArenaRatings(items, [match(1, 2), match(1, 3, "right", true)], mode);
    const [winner, loser, idle] = items;
    assert.equal(stats.activeItems, 2);
    assert.equal(stats.activeMatches, 1);
    assert(winner.elo > 1500 && loser.elo < 1500 && winner.score > loser.score);
    assert.equal(winner.wins, 1);
    assert.equal(loser.losses, 1);
    assert.equal(idle.elo, idle.init_elo);
    assert.equal(idle.matches + idle.wins + idle.losses + idle.draws, 0);
    if (mode === "elo-replay") {
      assert.equal(winner.elo, 1524);
      assert.equal(loser.elo, 1476);
    } else {
      const gradient = (winner.elo - 1500) * ELO_LOGIT_SCALE / BT_PRIOR_STD ** 2 +
        eloExpected(winner.elo, loser.elo) - 1;
      assert(Math.abs(gradient) < 1e-6);
    }
    recomputeArenaRatings(items, [], mode);
    assert(items.every((row) => row.elo === row.init_elo && !row.matches));
  });
}

Deno.test("BT-MAP is invariant to permutations of items and comparisons, including draws", () => {
  const items = [item(1, 1521), item(2, 1390), item(3), item(4, 2100)];
  const reversed = items.toReversed().map((row) => ({ ...row }));
  const matches = [match(1, 2), match(1, 3, "draw"), match(2, 3, "right"), match(4, 2, "right"), match(3, 1)];
  recomputeArenaRatings(items, matches);
  recomputeArenaRatings(reversed, matches.toReversed());
  assert.equal(items[0].draws, 1);
  assert.equal(items[2].wins, 2);
  for (const [i, row] of reversed.reverse().entries()) {
    assert(Math.abs(items[i].elo - row.elo) < 1e-8);
    assert(Math.abs(items[i].score - row.score) < 1e-8);
  }
  const previous = items.map((row) => row.elo);
  recomputeArenaRatings(items, matches);
  assert(items.every((row, i) => Math.abs(row.elo - previous[i]) < 0.001));
});

// Each adjacent pair differs by nine bits, with 18 bits between the endpoints.
const chain = ["0000000000000000", "80000000000000FF", "800001ff000000ff"];

function clone(id: number, init = ELO_CENTER) {
  return { ...item(id, init), phash: chain[id - 1] };
}

// Reference results from python/arena_data.py, including the solver stopping tolerance.
function assertRatings(items: ArenaItem[], expected: readonly number[]) {
  assert.equal(items.length, expected.length);
  items.forEach(({ elo }, i) => assert(Math.abs(elo - expected[i]) < 1e-10, `${elo} vs ${expected[i]}`));
}

Deno.test("BT-MAP pulls an unplayed clone toward the winner without crediting a match", () => {
  assert.equal(PHASH_GROUP_MAX_BITS, 9);
  assert.equal(BT_GROUP_PRIOR_STD, 75);
  const items = [clone(1), clone(2), item(3)];
  const result = recomputeArenaRatings(items, [match(1, 3)]);
  assertRatings(items, [1543.1702527227249, 1533.6938554279798, 1423.1358918492951]);
  assert.equal(items[1].matches, 0);
  assert.equal(result.activeItems, 2);
  recomputeArenaRatings(items, [match(1, 3, "left", true)]);
  assert(items.every((row) => row.elo === row.init_elo));
});

Deno.test("BT-MAP separates played pHash siblings with opposite results", () => {
  const items = [clone(1), clone(2), item(3)];
  recomputeArenaRatings(items, [match(1, 3), match(2, 3, "right")]);
  assertRatings(items, [1513.6371749853697, 1486.3628250146303, 1500]);
  assert.equal(items[0].wins, 1);
  assert.equal(items[1].losses, 1);
});

Deno.test("BT-MAP leaves entirely unplayed groups and invalid hashes at their exact priors", () => {
  const items = [
    clone(1, 1392.81),
    clone(2, 1742.92),
    { ...item(3), phash: "FFFFFFFFFFFFFFFF" },
    item(4),
    { ...item(5), phash: "fffffffffffffffz" },
    { ...item(6), phash: "fffffffffffffff" },
    { ...item(7), phash: "fffffffffffffc00" }, // Ten bits away.
    item(8),
  ];
  for (const row of items) row.elo = 1710;
  assert.deepEqual(activePhashGroups(items, [2, 3]), []);
  recomputeArenaRatings(items, [match(3, 4), match(1, 2, "left", true), match(1, 99)]);
  for (const row of items.filter((row) => !row.matches)) assert.equal(row.elo, row.init_elo);
});

Deno.test("BT-MAP follows a transitive pHash chain through an unplayed bridge", () => {
  const items = [clone(1), clone(2), clone(3), item(4)];
  assert.deepEqual(activePhashGroups(items, [0], 8), []);
  assert.deepEqual(activePhashGroups(items, [0]), [[0, 1, 2]]);
  recomputeArenaRatings(items, [match(1, 4)]);
  assertRatings(items, [1532.9146894581081, 1523.1487921656797, 1523.1487921656797, 1420.7877262105321]);
});

Deno.test("pHash groups expand duplicate seeds and unplayed bridges in item order", () => {
  const items = [clone(3), clone(2), clone(1), { phash: chain[1].toLowerCase() }, clone(3)];
  assert.deepEqual(activePhashGroups(items, [4, 2, 0]), [[0, 1, 2, 3, 4]]);
  assert.deepEqual(activePhashGroups(items, [3], 0), [[1, 3]]);
});

Deno.test("BT-MAP matches Python across permutations, warm starts and groups joining match components", () => {
  const items = [
    clone(1, 1530),
    clone(2, 1450),
    clone(3, 1400),
    item(4, 1690),
    { ...item(5, 1580), phash: "ffffffffffffffff" },
    { ...item(6), phash: "fffffffffffffff0" },
    item(7, 1100),
  ];
  const warm = [1500, 1900, 1200, 1550, 1350, 1400, 1310];
  items.forEach((row, i) => row.elo = warm[i]);
  const matches = [
    match(1, 4),
    match(3, 5, "draw"),
    match(3, 5, "right"),
    match(3, 5),
    match(5, 3),
    match(7, 4, "right"),
  ];
  const reversed = items.toReversed().map((row) => ({ ...row }));
  recomputeArenaRatings(items, matches, "bt-map", BT_PRIOR_STD, 42);
  recomputeArenaRatings(reversed, matches.toReversed(), "bt-map", BT_PRIOR_STD, 42);
  assert.deepEqual(reversed.reverse(), items);
  assertRatings(items, [
    1503.0477373408846,
    1493.9156727720635,
    1490.5936520174894,
    1567.3854309552908,
    1556.6202116099582,
    1552.03107093032,
    1086.4062243739934,
  ]);
});

Deno.test("BT-MAP strong pHash priors converge from opposite warm starts", () => {
  for (const [std, winner] of [[1, 1500.0028781117276], [5, 1500.071881084559]]) {
    for (const [left, right] of [[1500, 1500], [2300, 850], [850, 2300]]) {
      const items = [{ ...clone(1), elo: left }, { ...clone(2), elo: right }];
      recomputeArenaRatings(items, [match(1, 2)], "bt-map", BT_PRIOR_STD, std);
      assertRatings(items, [winner, 2 * ELO_CENTER - winner]);
    }
  }
});

Deno.test("BT-MAP accepts disabled group priors, rejects invalid ones and leaves replay uncoupled", () => {
  for (const std of [0, null]) {
    const items = [clone(1), clone(2), item(3)];
    recomputeArenaRatings(items, [match(1, 3)], "bt-map", BT_PRIOR_STD, std);
    assertRatings(items, [1570.700040130538, 1500, 1429.299959869462]);
    assert.equal(items[1].elo, items[1].init_elo);
  }
  for (const std of [-1, NaN, Infinity, -Infinity, 1e-200]) {
    assert.throws(() => recomputeArenaRatings([], [], "bt-map", BT_PRIOR_STD, std), { status: 400 });
  }
  const items = [clone(1), clone(2), item(3)];
  recomputeArenaRatings(items, [match(1, 3)], "elo-replay");
  assert.deepEqual(items.map((row) => row.elo), [1524, 1500, 1476]);
});

Deno.test("BT-MAP clusters 30,000 pHashes with 1,200 played items and recomputes in under 250 ms", () => {
  let seed = 12345678;
  function random32() {
    seed ^= seed << 13;
    seed ^= seed >>> 17;
    seed ^= seed << 5;
    return seed;
  }
  const hex = (x: number) => (x >>> 0).toString(16).padStart(8, "0");
  const items = Array.from({ length: 30_000 }, (_, i) => {
    const row = item(i + 1);
    row.phash = hex(random32()) + hex(random32());
    return row;
  });
  const played = Array.from({ length: 1200 }, (_, i) => i);
  for (const i of played) {
    // Nine flipped bits spread across all five index blocks.
    const hash = items[i].phash;
    items[i + played.length].phash = hex(parseInt(hash.slice(0, 8), 16) ^ 0x41041) +
      hex(parseInt(hash.slice(8), 16) ^ 0x1041041);
  }
  const matches = Array.from({ length: 600 }, (_, i) => match(2 * i + 1, 2 * i + 2));
  const start = performance.now();
  const groups = activePhashGroups(items, played);
  const clustered = performance.now();
  const { activeItems } = recomputeArenaRatings(items, matches);
  const elapsed = performance.now() - clustered;
  assert(clustered - start < 100, `Clustering took ${clustered - start} ms`);
  assert(elapsed < 250, `Recomputing took ${elapsed} ms`);
  assert.equal(activeItems, played.length);
  assert.equal(groups.length, played.length);
  for (const i of played) {
    assert(groups[i].includes(i + played.length));
    const sibling = items[i + played.length];
    assert.equal(sibling.matches, 0);
    assert((sibling.elo - ELO_CENTER) * (items[i].elo - ELO_CENTER) > 0);
  }
});

Deno.test("BT-MAP groups and rates 30,000 items with 5,000 identical pHashes in under 200 ms", () => {
  const items = Array.from({ length: 30_000 }, (_, i) => {
    const row = item(i + 1);
    // The unrelated hashes share index buckets with the clones, but differ by at least 16 bits.
    row.phash = i < 5000 ? "00000000000000ff" : "0000ffff0000" + i.toString(16).padStart(4, "0");
    return row;
  });
  items.at(-1)!.phash = "ffffffffffffffff";
  const matches = [match(5000, items.length)];
  const start = performance.now();
  const groups = activePhashGroups(items, [4999, items.length - 1]);
  const { activeItems } = recomputeArenaRatings(items, matches);
  const elapsed = performance.now() - start;
  assert(elapsed < 200, `Grouping and recomputing took ${elapsed} ms`);
  assert.deepEqual(groups, [Array.from({ length: 5000 }, (_, i) => i)]);
  assert.equal(activeItems, 2);
  assert(items[0].elo > ELO_CENTER);
  assert.equal(items[0].matches, 0);
  assert.equal(items[5000].elo, ELO_CENTER);
});

Deno.test("Elo replay uses each participant's own K and the pre-match ratings", () => {
  assert.equal(adaptiveKFactor(-1), 48);
  assert.equal(adaptiveKFactor(10000), 16);
  assert(Math.abs(eloExpected(1500, 1900) - 1 / 11) < Number.EPSILON);
  assert.equal(eloExpected(1e308, -1e308), 1);
  assert.equal(eloExpected(-1e308, 1e308), 0);
  assert.deepEqual((["left", "draw", "right"] as const).map(outcomeValue), [1, 0.5, 0]);
  const items = [item(1), item(2), item(3)];
  const first = { ...match(1, 2), timestamp: "2026-01-01T03:00:00+03:00" };
  const second = { ...match(1, 3, "right"), timestamp: "2026-01-01T00:00:01Z" };
  recomputeArenaRatings(items, [second, first], "elo-replay");
  const p = eloExpected(1524, 1500);
  assert.equal(items[0].elo, 1524 - adaptiveKFactor(1) * p);
  assert.equal(items[2].elo, 1500 + 48 * p);
});

Deno.test("ArenaStore persists votes, metadata, model changes and successive undo across snapshots", () => {
  using temp = temporaryStore();
  const { dir, store } = temp;
  const observer = new ArenaStore(dir);
  assert.equal(observer.stats().items_count, 0);
  const a = item(1), b = item(2), c = item(3, 1700);
  assert.deepEqual(store.upsertItems([a, b, c, a]), { added: 3, updated: 0, skipped: 1, items: 3 });
  assert.equal(observer.readItems().length, 3);
  observer.readItems()[0].elo = -999;
  assert.equal(observer.readItems()[0].elo, 1500);
  const vote = { leftMd5: a.md5, rightMd5: b.md5, outcome: "left", mode: "random" } as const;
  const first = store.recordVote(vote);
  assert(first.left.delta_elo > 0 && first.right.delta_elo < 0);
  assert.equal(first.match.left_elo_after, first.left.elo_after);
  assert.equal(first.match.right_elo_before, first.right.elo_before);
  assert.equal(first.match.k_factor, 48);
  assert.equal(first.state.compared_items, 2);
  assert.equal(first.state.can_undo, true);
  assert.deepEqual(observer.readMatches(), [first.match]);
  const recovered = observer.readItems()[0];
  const second = observer.recordVote({ ...vote, rightMd5: c.md5, outcome: "draw" });
  assert.equal(second.match.k_factor, (48 + adaptiveKFactor(1)) / 2);
  assert.equal(second.left.score_before, recovered.score);
  assert.equal(store.stats().last_match?.match_id, second.match.match_id);
  assert.equal(store.upsertItems([{ ...a, source: "manual", label: 1, init_elo: 1530 }]).updated, 1);
  const fresh = new ArenaStore(dir);
  assert.equal(fresh.stats().active_matches, 2);
  assert.equal(fresh.readItems()[0].matches, 2);
  assert.equal(fresh.readItems()[0].draws, 1);
  assert.equal(fresh.readItems()[0].init_elo, 1530);
  assert.equal(fresh.stats().by_source.manual, 1);
  const recomputed = fresh.recompute("elo-replay");
  assert.equal(recomputed.activeItems, 3);
  assert(recomputed.elapsed_ms >= 0);
  assert.deepEqual(new ArenaStore(dir).readItems(), store.readItems());
  const undo = store.undoLastVote();
  assert.equal(undo.undone_match_id, second.match.match_id);
  assert.equal(undo.left.matches, 1);
  assert.equal(undo.right.elo_after, 1700);
  assert.equal(fresh.readMatches()[1].undone, true);
  assert.equal(fresh.undoLastVote().undone_match_id, first.match.match_id);
  assert.equal(store.readItems()[0].elo, 1530);
  assert.equal(store.stats().can_undo, false);
  assert.equal(store.stats().active_matches, 0);
  assert.equal(store.stats().total_matches, 2);
  assert.throws(() => store.undoLastVote(), { status: 409 });
  assert.throws(() => store.recordVote({ ...vote, rightMd5: a.md5 }), { status: 400 });
  assert.throws(() => store.recordVote({ ...vote, leftMd5: item(99).md5 }), { status: 404 });
  assert.deepEqual([...Deno.readDirSync(dir)].map((file) => file.name).sort(), [
    "arena-items.csv",
    "arena-matches.csv",
    "arena-meta.json",
    "arena.lock",
  ]);
  for (const [file, columns] of [["items", ARENA_ITEMS_COLUMNS], ["matches", ARENA_MATCHES_COLUMNS]]) {
    const contents = Deno.readTextFileSync(join(dir, `arena-${file}.csv`));
    assert.equal(contents.split("\r\n")[0], columns);
  }
});

Deno.test("ArenaStore reloads externally edited CSV and paginates filtered leaderboard", () => {
  using temp = temporaryStore();
  const { dir, store } = temp;
  const inbox = { ...item(1, 1400), gallery: "streaming", source: "inbox", label: 0 } as const;
  store.upsertItems([item(2, 1600), inbox, item(3, 1700), item(4, 1550)]);
  const board = store.leaderboard({
    source: "import_dataset",
    sort: "score",
    order: "asc",
    offset: 1,
    limit: 1,
  });
  assert.equal(board.total, 3);
  assert.equal(board.items[0].image_id, "2");
  assert.equal(store.leaderboard({ label: "0", gallery: "streaming" }).items[0].md5, inbox.md5);
  assert.equal(store.leaderboard({ label: "unlabelled" }).total, 3);
  assert.equal(store.leaderboard({ q: "0003" }).items[0].image_id, "3");
  const path = join(dir, "arena-items.csv");
  const csv = Deno.readTextFileSync(path).replace(",general,", ",explicit,");
  Deno.writeTextFileSync(path, csv);
  assert.equal(store.leaderboard({ rating: "explicit" }).total, 1);
  Deno.writeTextFileSync(path, csv.replace(",explicit,", ",bad,"));
  assert.throws(() => store.readItems(), { status: 500 });
});

Deno.test("Arena pair selection handles small pools, filters and unordered exclusions", () => {
  const a = item(1), b = item(2);
  assert.deepEqual(selectPairs([], []), []);
  assert.deepEqual(selectPairs([a], []), []);
  const [pair] = selectPairs([a, b], []);
  assert.equal(selectPairs([a, b], []).length, 1);
  assert.equal(selectPairs([a, b], [], { exclude: [pair.pair_id] }).length, 0);
  assert.equal(selectPairs([a, b], [match(2, 1)]).length, 0);
  assert.equal(selectPairs([a, b], [match(2, 1, "draw", true)]).length, 1);
  const filters = { source: "inbox", gallery: "streaming", rating: "sensitive", label: 1 } as const;
  const rows = [a, b, item(3), item(4), item(5), item(6)].map((row) => ({ ...row, ...filters } as ArenaItem));
  rows[2].source = "manual";
  rows[3].gallery = "default";
  rows[4].rating = "general";
  rows[5].label = null;
  assert.deepEqual(selectPairs(rows, [], filters).map((row) => row.pair_id), [pair.pair_id]);
});

for (const mode of ["mixed", "balanced", "random"] as const) {
  Deno.test(`Arena ${mode} pairs are unique and honor recent matches and exclusions`, () => {
    const pool = Array.from({ length: 15 }, (_, i) => item(i + 1, 1200 + i * 50));
    const pairs = selectPairs(pool, [match(1, 2)], {
      mode,
      count: 20,
      exclude: [[pool[2].md5, pool[1].md5]],
    });
    assert.equal(pairs.length, 12);
    assert.equal(new Set(pairs.map((pair) => pair.pair_id)).size, 12);
    for (const pair of pairs) {
      assert.notEqual(pair.left.md5, pair.right.md5);
      assert.notEqual(pair.pair_id, `${pool[0].md5}:${pool[1].md5}`);
      assert.notEqual(pair.pair_id, `${pool[1].md5}:${pool[2].md5}`);
      if (mode !== "mixed") assert.equal(pair.mode, mode);
      if (pair.mode === "balanced") assert(Math.abs(pair.left.elo - pair.right.elo) <= 220);
    }
    assert.equal(selectPairs(pool, [], { mode, count: 0 }).length, 1);
    assert.equal(selectPairs(pool, [], { mode }).length, 6);
  });
}

function api(temp: ReturnType<typeof temporaryStore>, overrides: Partial<ArenaDeps> = {}) {
  const router = new Router();
  const source = new Monbooru({ ...DEFAULT_SOURCE, url: "https://booru.test" }, ["default", "streaming"]);
  const close = registerArena(router, {
    store: temp.store,
    arenaDir: temp.dir,
    getMonbooru: () => source,
    checkpointPath: "head.pt",
    cacheDir: temp.dir,
    device: "cpu",
    bootstrapCheckpointPath: join(temp.dir, "arena-bootstrap.pt"),
    ...overrides,
  });
  function respond(path: string, body?: object) {
    return router.respond(
      new Request(
        `http://localhost/api/arena/${path}`,
        body === undefined ? {} : {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        },
      ),
    );
  }
  return {
    respond,
    async request(path: string, body?: object) {
      const response = await respond(path, body);
      assert(response.ok);
      return response.json();
    },
    [Symbol.asyncDispose]: close,
  };
}

Deno.test("Arena HTTP ingests explicit items, serves pairs and leaderboard, votes, replays and undoes", async () => {
  using temp = temporaryStore();
  const a = item(1), b = item(2);
  await using client = api(temp, {
    scoreBootstrap: (inputs, signal) => {
      assert(signal);
      assert.equal(inputs[0].sha256, a.sha256);
      return Promise.resolve({ [a.md5]: 1540 });
    },
  });
  const { request } = client;
  assert.equal((await request("state")).items_count, 0);
  const result = await request("ingest", {
    items: [
      {
        image_id: 1,
        md5: a.md5.toUpperCase(),
        sha256: a.sha256,
        gallery: "streaming",
        source: "inbox",
        rating: "general",
      },
      { image_id: "2", md5: b.md5, gallery: "default", init_elo: 9999 },
    ],
  });
  assert.equal(result.added, 2);
  assert.deepEqual(temp.store.readItems().map((row) => row.init_elo), [1540, 1500]);
  const state = await request("state");
  assert.equal(state.items_count, 2);
  assert.equal(state.by_source.manual, 1);
  assert.equal(state.bootstrap_job.status, "idle");
  const { pairs } = await request("pairs?mode=balanced&count=12&exclude=");
  assert.equal(pairs.length, 1);
  assert.match(pairs[0].left.preview_url, /^\/api\/arena\/image\?.*kind=thumb$/);
  assert.match(pairs[0].left.original_url, /^\/api\/arena\/image\?.*kind=original$/);
  assert.deepEqual((await request(`pairs?exclude=${b.md5},${a.md5}`)).pairs, []);
  const vote = await request("vote", {
    left_md5: a.md5,
    right_md5: b.md5,
    outcome: "left",
    mode: "balanced",
  });
  assert.equal(vote.state.active_matches, 1);
  assert(vote.left.elo_after > 1540);
  assert.equal(vote.right.matches, 1);
  assert.equal(vote.match.mode, "balanced");
  assert.deepEqual((await request("pairs")).pairs, []);
  const board = await request("leaderboard?sort=score_desc&source=inbox&label=unlabelled&query=1&limit=1");
  assert.equal(board.total, 1);
  assert.equal(board.items[0].rank, 1);
  assert.equal(board.items[0].monbooru_url, `https://booru.test/i/${a.sha256}`);
  assert.match(board.items[0].preview_url, /gallery=streaming/);
  const replay = await request("recompute", { mode: "elo-replay" });
  assert.equal(replay.activeMatches, 1);
  assert.equal(replay.state.rating_mode, "elo-replay");
  const paged = await request("leaderboard?sort=elo&order=asc&page=2&limit=1");
  assert.equal(paged.items[0].md5, a.md5);
  assert.equal(paged.items[0].elo, 1540 + 48 * (1 - eloExpected(1540, 1500)));
  const undo = await request("undo", { rating_mode: "elo-replay" });
  assert.equal(undo.undone_match_id, vote.match.match_id);
  assert.equal(undo.left.elo_after, 1540);
  assert.equal(undo.state.can_undo, false);
  assert.equal((await request("state")).total_matches, 1);
  assert.equal((await request("pairs")).pairs.length, 1);
});

Deno.test("Arena HTTP rejects invalid votes, filters, metadata and duplicate undo without writing", async () => {
  using temp = temporaryStore();
  await using client = api(temp);
  const { request } = client;
  const vote = { left_md5: item(1).md5, right_md5: item(2).md5, outcome: "left" };
  await assert.rejects(request("vote", vote), { status: 404 });
  await assert.rejects(request("vote", { ...vote, outcome: "win" }), { status: 400 });
  await assert.rejects(request("vote", { ...vote, mode: "bad" }), { status: 400 });
  await assert.rejects(request("vote", { ...vote, rating_mode: "bad" }), { status: 400 });
  await assert.rejects(request("vote", { ...vote, left_md5: "bad" }), { status: 400 });
  await assert.rejects(request("vote", { ...vote, left_md5: vote.right_md5 }), { status: 400 });
  await assert.rejects(request("undo", {}), { status: 409 });
  await assert.rejects(request("recompute", { prior_std: 0 }), { status: 400 });
  await assert.rejects(request("pairs?source=bad"), { status: 400 });
  await assert.rejects(request("pairs?exclude=bad"), { status: 400 });
  await assert.rejects(request("leaderboard?sort=bad"), { status: 400 });
  await assert.rejects(request("ingest", { items: [item(1), { ...item(2), gallery: "bad" }] }), {
    status: 400,
  });
  await assert.rejects(request("ingest", { items: [item(1)], from: "inbox" }), { status: 400 });
  await assert.rejects(request("bootstrap", { offline: "no" }), { status: 400 });
  await assert.rejects(request("bootstrap", {}), { status: 409 });
  assert.equal((await request("bootstrap")).status, "idle");
  assert.equal(temp.store.stats().items_count, 0);
  assert.equal(temp.store.stats().total_matches, 0);
});

Deno.test("Arena inbox skips existing images, reads rating tags and falls back when inference is unavailable", async () => {
  using temp = temporaryStore();
  temp.store.upsertItems([item(5)]);
  let searched = false;
  class Inbox extends Monbooru {
    override open(endpoint: string, gallery: string, params: Record<string, string | number> = {}) {
      assert.equal(endpoint, "images/search");
      assert.equal(gallery, "streaming");
      assert.match(String(params.q), /inbox:true -meta:import -meta:no_import/);
      searched = true;
      return Promise.resolve(Response.json({
        results: [5, 4, 3].map((id) => ({
          id,
          md5: item(id).md5,
          sha256: item(id).sha256,
          tags: [{ category: "rating", name: "sensitive" }],
        })),
      }));
    }
  }
  await using client = api(temp, {
    getMonbooru: () => new Inbox(DEFAULT_SOURCE, ["streaming"]),
    scoreBootstrap: () => Promise.reject(new Error("Модель недоступна.")),
  });
  const result = await client.request("ingest", { from: "inbox", limit: 0 });
  assert(searched);
  assert.equal(result.added, 1);
  const inbox = temp.store.leaderboard({ source: "inbox" }).items;
  assert.equal(inbox.length, 1);
  assert.equal(inbox[0].image_id, "4");
  assert.equal(inbox[0].rating, "sensitive");
  assert.equal(inbox[0].init_elo, 1500);
});

Deno.test("Arena image validates the live Monbooru identity and streams cacheable image responses", async () => {
  using temp = temporaryStore();
  class Images extends Monbooru {
    override open(endpoint: string, gallery: string) {
      assert.equal(gallery, "default");
      if (endpoint === "images/1") {
        return Promise.resolve(Response.json({ id: 1, gallery, md5: item(1).md5 }));
      }
      assert(["images/1/thumbnail", "images/1/file"].includes(endpoint));
      const type = endpoint.endsWith("file") ? "image/png" : "image/jpeg";
      return Promise.resolve(new Response("bytes", { headers: { "Content-Type": type } }));
    }
  }
  await using client = api(temp, { getMonbooru: () => new Images(DEFAULT_SOURCE, ["default"]) });
  const path = `image?gallery=default&image_id=1&md5=${item(1).md5}`;
  for (const [kind, type] of [["", "image/jpeg"], ["&kind=original", "image/png"]]) {
    const response = await client.respond(path + kind);
    assert.equal(response.headers.get("Content-Type"), type);
    assert.equal(response.headers.get("Cache-Control"), "private, max-age=300");
    assert.equal(await response.text(), "bytes");
  }
  await assert.rejects(client.respond(path.replace(item(1).md5, item(2).md5)), { status: 409 });
  await assert.rejects(client.respond(path.replace("default", "other")), { status: 400 });
  await assert.rejects(client.respond(path + "&kind=bad"), { status: 400 });
});

Deno.test("Arena images follow a moved MD5 on metadata or file 404 and verify its new identity", async () => {
  using temp = temporaryStore();
  const md5 = item(1).md5;
  let movedMd5 = md5, missingMetadata = true;
  class Moved extends Monbooru {
    override open(endpoint: string, gallery: string, params: Record<string, string | number> = {}) {
      if (endpoint === "images/search") {
        assert.equal(params.q, `md5:${md5}`);
        return Promise.resolve(Response.json({ results: gallery === "default" ? [{ id: 9, md5 }] : [] }));
      }
      if (gallery === "streaming") {
        if (!missingMetadata && endpoint === "images/1") {
          return Promise.resolve(Response.json({ id: 1, md5, gallery }));
        }
        return Promise.reject(new HttpError(404, "Moved"));
      }
      assert.equal(gallery, "default");
      if (endpoint === "images/9") return Promise.resolve(Response.json({ id: 9, md5: movedMd5, gallery }));
      return Promise.resolve(new Response(endpoint, { headers: { "Content-Type": "image/jpeg" } }));
    }
  }
  await using client = api(temp, { getMonbooru: () => new Moved(DEFAULT_SOURCE, ["streaming", "default"]) });
  const path = `image?gallery=streaming&image_id=1&md5=${md5}`;
  assert.equal(await (await client.respond(path)).text(), "images/9/thumbnail");
  missingMetadata = false;
  assert.equal(await (await client.respond(path + "&kind=original")).text(), "images/9/file");
  movedMd5 = item(2).md5;
  await assert.rejects(client.respond(path), { status: 409 });
});

Deno.test("ArenaStore serializes simultaneous votes without losing journal entries", async () => {
  using temp = temporaryStore();
  const { store, dir } = temp;
  store.upsertItems([item(1), item(2)]);
  const module = new URL("./arena-storage.ts", import.meta.url);
  const script = `
    import { ArenaStore } from "${module.href}";
    self.onmessage = ({ data: { dir, vote } }) => {
      const store = new ArenaStore(dir);
      for (let i = 0; i < 4; i++) store.recordVote(vote);
      self.postMessage("ok");
    };
  `;
  const workers = ["left", "right"].map(() =>
    new Worker("data:application/javascript," + encodeURIComponent(script), { type: "module" })
  );
  try {
    await Promise.all(workers.map((worker, i) =>
      new Promise<void>((resolve, reject) => {
        worker.onmessage = () => resolve();
        worker.onerror = (event) => {
          event.preventDefault();
          reject(new Error(event.message));
        };
        const vote = {
          leftMd5: item(1).md5,
          rightMd5: item(2).md5,
          outcome: i ? "left" : "right",
          mode: "random",
        };
        worker.postMessage({ dir, vote });
      })
    ));
    assert.equal(store.stats().active_matches, 8);
    assert.equal(new Set(store.readMatches().map((row) => row.match_id)).size, 8);
    for (const row of store.readItems()) {
      assert.equal(row.matches, 8);
      assert.equal(row.wins, 4);
      assert.equal(row.losses, 4);
    }
  } finally {
    for (const worker of workers) worker.terminate();
  }
});

Deno.test("Arena bootstrap forwards configuration, rejects overlap, redacts logs and stops on shutdown", async () => {
  using temp = temporaryStore();
  const OriginalCommand = Deno.Command;
  const status = Promise.withResolvers<Deno.CommandStatus>();
  const token = "test-token";
  let command: Deno.CommandOptions = {};
  let killed = false;
  Deno.Command = class extends OriginalCommand {
    constructor(program: string | URL, options: Deno.CommandOptions = {}) {
      super(program, options);
      command = options;
    }
    override spawn() {
      return {
        status: status.promise,
        stdout: new Response("MONLEARNER_PROGRESS\tОбучение\n").body!,
        stderr: new Response(token + "\n").body!,
        kill(signal: Deno.Signal) {
          killed = true;
          status.resolve({ success: false, code: 143, signal });
        },
      } as Deno.ChildProcess;
    }
  };
  try {
    const source = new Monbooru({ ...DEFAULT_SOURCE, token }, ["default"]);
    const client = api(temp, {
      getMonbooru: () => source,
      monbooruForward: { source: source.url, port: 8000 },
      monembeddb: () => ({ ssh: "training.local" }),
    });
    try {
      const response = await client.respond("bootstrap", { offline: false });
      assert.equal(response.status, 202);
      const job = await response.json();
      assert.equal(job.status, "running");
      assert(job.run_id);
      assert.equal(command.env?.MONBOORU_TOKEN, token);
      const args = command.args!;
      assert(!args.includes(token));
      assert(args.includes("init-arena"));
      assert.equal(args[args.indexOf("--arena-dir") + 1], temp.dir);
      assert.equal(args[args.indexOf("--monbooru-url") + 1], "http://127.0.0.1:8000");
      assert.equal(args[args.indexOf("--monembeddb-ssh") + 1], "training.local");
      await assert.rejects(client.request("bootstrap", {}), { status: 409 });
      assert.equal((await client.request("state")).bootstrap_job.run_id, job.run_id);
    } finally {
      await client[Symbol.asyncDispose]();
    }
    assert(killed);
    const final = await client.request("bootstrap");
    assert.equal(final.status, "failed");
    assert(final.log.includes("Обучение"));
    assert(!JSON.stringify(final).includes(token));
  } finally {
    Deno.Command = OriginalCommand;
  }
});

Deno.test("BT-MAP recenters disconnected warm starts independently, including 1,000 draws", () => {
  const items = [item(1), item(2), item(3, 1650), item(4, 1750)];
  items[0].elo = items[1].elo = 1600;
  items[2].elo = items[3].elo = 1300;
  const matches = Array.from({ length: 1000 }, () => match(1, 2, "draw"));
  matches.push(match(2, 3, "left", true), match(3, 4));
  recomputeArenaRatings(items, matches);
  for (const row of items.slice(0, 2)) {
    assert.equal(row.draws, 1000);
    assert(Math.abs(row.elo - 1500) < 1e-3);
  }
  assert(Math.abs((items[2].elo + items[3].elo) / 2 - 1700) < 1e-8);
});

Deno.test("Elo replay preserves CSV order for equal ratingTime values", () => {
  const items = [item(1), item(2), item(3)];
  const first = { ...match(1, 2), timestamp: "2026-01-01T03:00:00+03:00", match_id: "z" };
  const second = { ...match(1, 3, "right"), timestamp: "2026-01-01 00:00:00", match_id: "a" };
  recomputeArenaRatings(items, [first, second], "elo-replay");
  assert.equal(items[1].elo, 1476);
  assert.equal(items[2].elo, 1500 + 48 * eloExpected(1524, 1500));
});

const vote = { leftMd5: item(1).md5, rightMd5: item(2).md5, outcome: "left", mode: "random" } as const;
const httpVote = { left_md5: vote.leftMd5, right_md5: vote.rightMd5, outcome: vote.outcome };

Deno.test("ArenaStore repairs empty, truncated and invalid metadata even with a current journal", () => {
  using temp = temporaryStore();
  const { store, dir } = temp;
  store.upsertItems([item(1), item(2)]);
  store.recordVote({ ...vote, matchId: "recover" });
  store.flush();
  const path = join(dir, "arena-meta.json"), items = join(dir, "arena-items.csv");
  const meta = JSON.parse(Deno.readTextFileSync(path));
  const journal = Deno.readTextFileSync(join(dir, "arena-matches.csv"));
  const expected = store.readItems();
  for (
    const invalid of [
      "",
      '{"rating_mode":',
      "null",
      "{}",
      JSON.stringify({ ...meta, rating_mode: "unknown" }),
      JSON.stringify({ ...meta, prior_std: -1 }),
      JSON.stringify({ ...meta, group_prior_std: -1 }),
      JSON.stringify({ ...meta, pending_bt_matches: "0" }),
      JSON.stringify({ ...meta, last_recomputed_match_id: 123 }),
      JSON.stringify({ ...meta, updated_at: null }),
    ]
  ) {
    const stale = Deno.readTextFileSync(items).replace(`,${expected[0].elo},`, ",9999,");
    Deno.writeTextFileSync(items, stale);
    Deno.writeTextFileSync(path, invalid);
    const reopened = new ArenaStore(dir);
    const [winner] = reopened.readItems();
    assert(Math.abs(winner.elo - expected[0].elo) < 1e-3);
    assert.equal(winner.wins, 1);
    assert.equal(reopened.stats().active_matches, 1);
    assert.equal(Deno.readTextFileSync(join(dir, "arena-matches.csv")), journal);
    const repaired = JSON.parse(Deno.readTextFileSync(path));
    assert.deepEqual({ ...repaired, updated_at: meta.updated_at }, meta);
  }
});

Deno.test("ArenaStore live flush and pending restart agree exactly for strong pHash priors", () => {
  for (
    const [std, expected] of [
      [1, [1538.9114709553762, 1538.9245247293263, 1422.1640043152977]],
      [5, [1538.7710011287907, 1539.0971297212739, 1422.1318691499353]],
    ] as const
  ) {
    using live = temporaryStore();
    using pending = temporaryStore();
    for (const { store } of [live, pending]) {
      store.upsertItems([clone(1, 1200), clone(2, 1800), item(3)]);
      store.recordVote({ ...vote, rightMd5: item(3).md5, groupPriorStd: std });
      assert.equal(store.stats().pending_bt_matches, 1);
    }
    live.store.flush();
    const restarted = new ArenaStore(pending.dir);
    const fitted = live.store.readItems();
    assertRatings(fitted, expected);
    assert.deepEqual(restarted.readItems().map((row) => row.elo), fitted.map((row) => row.elo));
    assert.equal(restarted.stats().pending_bt_matches, 0);
  }
});

Deno.test("ArenaStore preserves custom and disabled group priors through checkpoints and recovery", () => {
  using temp = temporaryStore();
  const { store, dir } = temp;
  const path = join(dir, "arena-meta.json");
  const meta = () => JSON.parse(Deno.readTextFileSync(path));
  const duel = { ...vote, rightMd5: item(3).md5 };
  store.upsertItems([clone(1), clone(2), item(3)]);
  assert.equal(meta().group_prior_std, BT_GROUP_PRIOR_STD);
  assert.throws(() => store.recordVote({ ...duel, groupPriorStd: -1 }), { status: 400 });
  assert.equal(store.readMatches().length, 0);
  for (const std of [42, 0, null]) {
    store.recompute("bt-map", BT_PRIOR_STD, std);
    assert.equal(new ArenaStore(dir).stats().group_prior_std, std);
    store.recordVote(duel);
    assert.equal(meta().group_prior_std, std);
    assert.equal(meta().pending_bt_matches, 1);
    const reopened = new ArenaStore(dir);
    const expected = [clone(1), clone(2), item(3)];
    recomputeArenaRatings(expected, reopened.readMatches(), "bt-map", BT_PRIOR_STD, std);
    assertRatings(reopened.readItems(), expected.map((row) => row.elo));
    assert.equal(meta().group_prior_std, std);
    assert.equal(meta().pending_bt_matches, 0);
    assert.equal(reopened.undoLastVote().state.group_prior_std, std);
  }
});

Deno.test("ArenaStore recouples a clean legacy checkpoint with active matches on load", () => {
  using temp = temporaryStore();
  const { store, dir } = temp;
  const path = join(dir, "arena-meta.json");
  store.upsertItems([clone(1), clone(2), item(3)]);
  store.recordVote({ ...vote, rightMd5: item(3).md5, groupPriorStd: null, matchId: "legacy" });
  store.flush();
  assert.equal(store.readItems()[1].elo, ELO_CENTER);
  const legacy = JSON.parse(Deno.readTextFileSync(path));
  assert.equal(legacy.pending_bt_matches, 0);
  assert.equal(legacy.last_recomputed_match_id, "legacy");
  delete legacy.group_prior_std;
  Deno.writeTextFileSync(path, JSON.stringify(legacy));
  const migrated = new ArenaStore(dir);
  const expected = [clone(1), clone(2), item(3)];
  recomputeArenaRatings(expected, migrated.readMatches());
  assertRatings(migrated.readItems(), expected.map((row) => row.elo));
  const repaired = JSON.parse(Deno.readTextFileSync(path));
  assert.equal(repaired.group_prior_std, BT_GROUP_PRIOR_STD);
  assert.equal(repaired.last_recomputed_match_id, "legacy");
  assert.equal(repaired.pending_bt_matches, 0);
  assert.equal(migrated.stats().spring_linked_items, 1);
  const reopened = new ArenaStore(dir);
  assert.deepEqual(reopened.readItems(), migrated.readItems());
  assert.equal(reopened.stats().spring_linked_items, 1);
  assert.equal(reopened.recompute("bt-map", BT_PRIOR_STD, 0).state.spring_linked_items, 0);
  assert.equal(reopened.recompute("elo-replay", BT_PRIOR_STD, BT_GROUP_PRIOR_STD).state.spring_linked_items, 0);
});

Deno.test("Arena preserves prior_std across pending recovery, clean reopen and omitted HTTP options", async () => {
  using temp = temporaryStore();
  const { store, dir } = temp;
  const prior = 73;
  const meta = () => JSON.parse(Deno.readTextFileSync(join(dir, "arena-meta.json")));
  store.upsertItems([item(1), item(2)]);
  await using client = api(temp);
  await client.request("recompute", { prior_std: prior });
  assert.equal(meta().prior_std, prior);
  assert.equal(new ArenaStore(dir).stats().prior_std, prior);
  await client.request("vote", httpVote);
  assert.equal(meta().prior_std, prior);
  assert.equal(meta().pending_bt_matches, 1);
  const recovered = new ArenaStore(dir);
  const expected = [item(1), item(2)];
  recomputeArenaRatings(expected, recovered.readMatches(), "bt-map", prior);
  assert(Math.abs(recovered.readItems()[0].elo - expected[0].elo) < 1e-3);
  assert.equal(meta().pending_bt_matches, 0);
  assert.equal((await client.request("recompute", {})).state.prior_std, prior);
  await client.request("ingest", { items: [item(3)] });
  assert.equal(meta().prior_std, prior);
  await client.request("vote", { ...httpVote, outcome: "draw" });
  await client.request("undo", {});
  assert.equal(meta().prior_std, prior);
  assert(Math.abs(store.readItems()[0].elo - expected[0].elo) < 1e-3);
});

Deno.test("ArenaStore adopts a clean external checkpoint without rewriting Python's ratings", () => {
  using temp = temporaryStore();
  const { store, dir } = temp;
  store.upsertItems([item(1), item(2)]);
  store.recordVote({ ...vote, matchId: "external" });
  const writer = new ArenaStore(dir);
  writer.recompute("elo-replay", 83);
  const items = join(dir, "arena-items.csv"), meta = join(dir, "arena-meta.json");
  const checkpoint = Deno.readTextFileSync(items), sidecar = Deno.readTextFileSync(meta);
  Deno.utimeSync(items, 0, 0);
  const inode = Deno.statSync(items).ino;
  store.flush();
  assert.equal(store.stats().rating_mode, "elo-replay");
  assert.equal(store.stats().prior_std, 83);
  assert.equal(store.stats().pending_bt_matches, 0);
  assert.equal(store.readItems()[0].elo, 1524);
  assert.equal(Deno.statSync(items).ino, inode);
  assert.equal(Deno.readTextFileSync(items), checkpoint);
  assert.equal(Deno.readTextFileSync(meta), sidecar);
  assert.equal(store.recordVote(vote).state.prior_std, 83);
});

Deno.test("Arena HTTP accepts only identical normalized retries for a match_id", async () => {
  using temp = temporaryStore();
  const a = item(10), b = item(11), c = item(12);
  temp.store.upsertItems([a, b, c]);
  await using client = api(temp);
  const payload = { match_id: "retry", left_md5: a.md5, right_md5: b.md5, outcome: "left" };
  const first = await client.request("vote", payload);
  assert.deepEqual(
    await client.request("vote", {
      ...payload,
      left_md5: a.md5.toUpperCase(),
      right_md5: b.md5.toUpperCase(),
    }),
    first,
  );
  for (const change of [{ outcome: "right" }, { left_md5: c.md5 }, { right_md5: c.md5 }]) {
    await assert.rejects(client.request("vote", { ...payload, ...change }), {
      status: 409,
      message: "Конфликт идемпотентности: этот match_id уже использован для другого боя.",
    });
  }
  assert.deepEqual(temp.store.readMatches(), [first.match]);
});

Deno.test("Explicit inbox ingest preserves imports and only fills missing pHashes by default", async () => {
  using temp = temporaryStore();
  const a = { ...item(1, 1720), label: 1 as const, phash: "1234567890abcdef" };
  const b = { ...item(2, 1410), label: 0 as const };
  temp.store.upsertItems([a, b]);
  const [original] = temp.store.readItems();
  await using client = api(temp);
  const incoming = [a, b, item(3)].map((row) => ({
    md5: row.md5,
    image_id: "9",
    gallery: "streaming",
    source: "inbox",
    phash: "ffffffffffffffff",
  }));
  const duplicate = await client.request("ingest", { items: [incoming[0]] });
  assert.deepEqual(duplicate, { added: 0, updated: 0, skipped: 1, items: 2 });
  assert.deepEqual(temp.store.readItems()[0], original);
  const counts = await client.request("ingest", { items: incoming });
  assert.deepEqual(counts, { added: 1, updated: 1, skipped: 1, items: 3 });
  const [saved, filled] = new ArenaStore(temp.dir).readItems();
  // Adding the third item changes the distribution used to normalize scores.
  assert.deepEqual(saved, { ...original, score: saved.score });
  assert.equal(filled.phash, incoming[1].phash);
  assert.equal(filled.label, b.label);
  assert.equal(filled.init_elo, b.init_elo);
  assert.equal(filled.source, b.source);
  assert.equal((await client.request("ingest", { items: incoming })).skipped, 3);
  await client.request("ingest", { items: [incoming[0]], overwrite: true });
  const [replaced] = temp.store.readItems();
  assert.equal(replaced.source, "inbox");
  assert.equal(replaced.label, null);
  assert.equal(replaced.init_elo, ELO_CENTER);
  assert.equal(replaced.phash, incoming[0].phash);
});

Deno.test("Arena rejects 3,000 alternating near duplicates in under 100 ms", () => {
  const pool = Array.from({ length: 3000 }, (_, i) => ({
    ...item(i + 1),
    phash: i % 2 ? "0000000000000001" : "0000000000000000",
  }));
  const start = performance.now();
  const pairs = selectPairs(pool, []);
  const elapsed = performance.now() - start;
  assert.deepEqual(pairs, []);
  assert(elapsed < 100, `Selecting near-duplicates took ${elapsed} ms`);
  // Both outliers are near the main cluster but 10 bits from each other.
  pool[0].phash = "000000000000001f";
  pool[1].phash = "00000000000003e0";
  const sparse = selectPairs(pool, [], { mode: "balanced" });
  assert.deepEqual(sparse.map((pair) => pair.pair_id), [`${pool[0].md5}:${pool[1].md5}`]);
});

Deno.test("ArenaStore appends one durable line per vote and checkpoints only at the configured interval", () => {
  using temp = temporaryStore();
  assert.equal(temp.store.autoFlushInterval, BT_AUTO_FLUSH_INTERVAL);
  assert.equal(BT_AUTO_FLUSH_INTERVAL, 25);
  const store = new ArenaStore(temp.dir, 3);
  const items = join(temp.dir, "arena-items.csv"), matches = join(temp.dir, "arena-matches.csv");
  const meta = () => JSON.parse(Deno.readTextFileSync(join(temp.dir, "arena-meta.json")));
  store.upsertItems([item(1), item(2)]);
  const initial = Deno.readTextFileSync(items), inode = Deno.statSync(items).ino;
  const first = store.recordVote({ ...vote, matchId: "one" });
  assert.equal(first.left.elo_after, 1524);
  assert.equal(first.right.elo_after, 1476);
  assert.equal(first.left.delta_score, 10 * 24 / 450);
  assert.equal(first.state.pending_bt_matches, 1);
  const line = Deno.readTextFileSync(matches), journalInode = Deno.statSync(matches).ino;
  assert.equal(line.split("\r\n").length, 3);
  assert.deepEqual(store.recordVote({ ...vote, matchId: "one" }), first);
  assert.equal(Deno.readTextFileSync(matches), line);
  store.recordVote({ ...vote, matchId: "two", outcome: "draw" });
  assert.equal(meta().pending_bt_matches, 2);
  assert.equal(meta().last_recomputed_match_id, null);
  assert.equal(Deno.statSync(matches).ino, journalInode);
  assert(Deno.readTextFileSync(matches).startsWith(line));
  assert.equal(Deno.readTextFileSync(matches).split("\r\n").length, 4);
  assert.equal(Deno.readTextFileSync(items), initial);
  assert.equal(Deno.statSync(items).ino, inode);
  const snapshot = store.readSnapshot();
  assert.equal(snapshot.items[0].matches, 2);
  assert.equal(snapshot.matches.length, 2);
  snapshot.items[0].matches = 99;
  snapshot.matches[0].undone = true;
  const third = store.recordVote({ ...vote, matchId: "three" });
  assert.equal(third.state.pending_bt_matches, 0);
  assert.equal(meta().last_recomputed_match_id, "three");
  assert.notEqual(Deno.readTextFileSync(items), initial);
  assert.equal(store.readItems()[0].matches, 3);
  const expected = [item(1), item(2)];
  recomputeArenaRatings(expected, store.readMatches());
  assert(Math.abs(expected[0].elo - store.readItems()[0].elo) < 1e-3);
  const checkpoint = Deno.statSync(items).ino;
  store.flush();
  assert.equal(Deno.statSync(items).ino, checkpoint);
  store.recordVote(vote);
  store.flush();
  assert.equal(meta().pending_bt_matches, 0);
  assert.equal(new ArenaStore(temp.dir).readItems()[0].matches, 4);
});

Deno.test("ArenaStore catches up from a pending journal, stale metadata and interrupted final append", () => {
  using temp = temporaryStore();
  const { dir, store } = temp;
  const path = join(dir, "arena-items.csv"), journal = join(dir, "arena-matches.csv");
  const meta = join(dir, "arena-meta.json");
  store.upsertItems([item(1), item(2)], "elo-replay");
  const clean = Deno.readTextFileSync(meta);
  const first = store.recordVote({ ...vote, matchId: "recover" });
  const pending = Deno.readTextFileSync(path);
  const restarted = new ArenaStore(dir);
  assert.notEqual(Deno.readTextFileSync(path), pending);
  assert.equal(restarted.stats().pending_bt_matches, 0);
  assert.equal(restarted.stats().rating_mode, "elo-replay");
  assert.equal(restarted.readItems()[0].elo, 1524);
  assert.deepEqual(restarted.recordVote({ ...vote, matchId: "recover" }).match, first.match);
  assert.equal(restarted.stats().active_matches, 1);
  restarted.recordVote({ ...vote, outcome: "draw" });
  Deno.writeTextFileSync(meta, clean);
  const complete = Deno.readTextFileSync(journal);
  Deno.writeTextFileSync(journal, "torn,2026-01-01", { append: true });
  Deno.utimeSync(journal, 0, 0);
  const recovered = new ArenaStore(dir);
  assert.equal(Deno.readTextFileSync(journal), complete);
  assert.equal(recovered.readItems()[0].draws, 1);
  assert.equal(recovered.stats().pending_bt_matches, 0);
  assert.equal(recovered.stats().total_matches, 2);
  assert.equal(JSON.parse(Deno.readTextFileSync(meta)).rating_mode, "elo-replay");
  // Same count and IDs, but the external writer changed an outcome.
  Deno.writeTextFileSync(journal, complete.replace(",left,", ",right,"));
  Deno.utimeSync(journal, new Date(), new Date(Date.now() + 1000));
  assert.equal(recovered.readItems()[0].losses, 1);
});

Deno.test("pHash cutoff and failed-preview exclusions apply in every pairing mode", () => {
  const a = { ...item(1), phash: "0000000000000000", source: "inbox" as const };
  assert.equal(phashDistance(a.phash, "FFFFFFFFFFFFFFFF"), 64);
  assert.equal(phashDistance("", a.phash), null);
  assert.equal(phashDistance("x".repeat(16), a.phash), null);
  for (const mode of ["mixed", "random", "balanced", "explore", "inbox"] as const) {
    for (let distance = 0; distance <= 10; distance++) {
      const phash = ((1n << BigInt(distance)) - 1n).toString(16).padStart(16, "0");
      const b = { ...item(2), phash };
      assert.equal(phashDistance(a.phash, phash), distance);
      assert.equal(selectPairs([a, b], [], { mode }).length, Number(distance === 10));
    }
    const b = { ...item(2), phash: "0000000000000001" }, c = item(3);
    assert.equal(selectPairs([a, b, c], [], { mode }).length, 2);
    assert.deepEqual(selectPairs([a, b, c], [], { mode, exclude_md5: new Set([c.md5]) }), []);
  }
});

Deno.test("Arena HTTP protects retries and cross-tab undo, counts today and flushes at shutdown", async () => {
  using temp = temporaryStore();
  const { store, dir } = temp;
  store.upsertItems([item(1), item(2), item(3)]);
  {
    await using client = api(temp);
    const { request } = client;
    assert.equal((await request("state")).today_matches, 0);
    assert.equal((await request("state")).daily_goal, 100);
    const first = await request("vote", { ...httpVote, match_id: "tab-a", rating_mode: "elo-replay" });
    assert.equal(first.state.today_matches, 1);
    assert.equal(first.state.pending_bt_matches, 1);
    assert.deepEqual(await request("vote", { ...httpVote, match_id: "tab-a" }), first);
    const second = await request("vote", { ...httpVote, match_id: "tab-b", outcome: "right" });
    assert.equal(second.state.today_matches, 2);
    assert.equal(second.state.rating_mode, "elo-replay");
    const files = ["arena-items.csv", "arena-matches.csv", "arena-meta.json"];
    const snapshot = () => files.map((file) => Deno.readTextFileSync(join(dir, file)));
    const before = snapshot();
    await assert.rejects(request("undo", { expected_match_id: "tab-a" }), {
      status: 409,
      message: "Последний бой изменился в другой вкладке. Обновите состояние.",
    });
    assert.deepEqual(snapshot(), before);
    assert.equal((await request("state")).today_matches, 2);
    const undone = await request("undo", { expected_match_id: "tab-b" });
    assert.equal(undone.state.today_matches, 1);
    assert.equal(undone.state.last_match.match_id, "tab-a");
    assert.equal(undone.state.pending_bt_matches, 0);
    await assert.rejects(request("vote", { ...httpVote, match_id: "tab-b" }), { status: 409 });
    assert.equal(
      (await request("vote", { ...httpVote, match_id: "tab-b", outcome: "right" })).match.undone,
      true,
    );
    assert.equal((await request("state")).today_matches, 1);
    await request("vote", { ...httpVote, match_id: "tab-c" });
    assert.equal(store.stats().pending_bt_matches, 1);
  }
  assert.equal(store.stats().pending_bt_matches, 0);
  assert.equal(store.stats().today_matches, 2);
  assert.equal(new ArenaStore(dir).stats().rating_mode, "elo-replay");
});

Deno.test("Arena HTTP excludes near duplicates and failed MD5s and skips empty or unchanged ingests", async () => {
  using temp = temporaryStore();
  const { store, dir } = temp;
  const a = { ...item(1), phash: "0000000000000000" };
  const b = { ...item(2), phash: "00000000000001ff" };
  const c = { ...item(3), phash: "ffffffffffffffff" };
  await using client = api(temp);
  const { request } = client;
  await request("ingest", { items: [a, b], rating_mode: "elo-replay" });
  await request("ingest", { items: [c] });
  assert.equal((await request("state")).rating_mode, "elo-replay");
  assert.equal((await request("pairs?mode=random")).pairs.length, 2);
  assert.deepEqual((await request("pairs?exclude_md5=" + c.md5)).pairs, []);
  assert.deepEqual((await request("pairs?exclude_md5=" + a.md5 + "&exclude_md5=" + b.md5)).pairs, []);
  await assert.rejects(request("pairs?exclude_md5=bad"), { status: 400 });
  await request("vote", httpVote);
  const inode = Deno.statSync(join(dir, "arena-items.csv")).ino;
  assert.equal((await request("ingest", { items: [], rating_mode: "bt-map" })).added, 0);
  assert.equal((await request("ingest", { items: [c] })).skipped, 1);
  assert.equal(store.stats().rating_mode, "elo-replay");
  assert.equal(store.stats().pending_bt_matches, 1);
  assert.equal(Deno.statSync(join(dir, "arena-items.csv")).ino, inode);
});

Deno.test("Inbox insert-only ingest preserves a labelled import added while scoring", async () => {
  using temp = temporaryStore();
  const labelled = { ...item(1, 1720), label: 1 as const };
  class Inbox extends Monbooru {
    override open(_endpoint: string, _gallery: string, params: Record<string, string | number> = {}) {
      const results = String(params.q).includes("id:<") ? [] : [{ id: 1, md5: labelled.md5 }];
      return Promise.resolve(Response.json({ results }));
    }
  }
  await using client = api(temp, {
    getMonbooru: () => new Inbox(DEFAULT_SOURCE, ["streaming"]),
    scoreBootstrap: () => {
      new ArenaStore(temp.dir).upsertItems([labelled], "elo-replay");
      return Promise.resolve({ [labelled.md5]: 1200 });
    },
  });
  const result = await client.request("ingest", { from: "inbox", limit: 1 });
  assert.deepEqual(result, { added: 0, updated: 0, skipped: 1, items: 1 });
  const [saved] = temp.store.readItems();
  assert.equal(saved.label, 1);
  assert.equal(saved.source, "import_dataset");
  assert.equal(saved.init_elo, 1720);
  assert.equal(temp.store.stats().rating_mode, "elo-replay");
  assert.equal((await client.request("ingest", { from: "inbox" })).added, 0);
});

Deno.test("A stale store cannot checkpoint or undo another tab's pending vote on conflict", () => {
  using temp = temporaryStore();
  const { dir, store } = temp;
  store.upsertItems([item(1), item(2)]);
  const stale = new ArenaStore(dir);
  store.recordVote({ ...vote, matchId: "newer" });
  const revisions = () =>
    ["arena-items.csv", "arena-matches.csv", "arena-meta.json"].map((name) => {
      const path = join(dir, name);
      return [Deno.statSync(path).ino, Deno.readTextFileSync(path)];
    });
  const before = revisions();
  assert.throws(() => stale.undoLastVote(undefined, undefined, "older"), { status: 409 });
  assert.deepEqual(revisions(), before);
  assert.equal(store.stats().pending_bt_matches, 1);
});

Deno.test("Arena counts active matches by server-local day and repairs a missing sidecar by count", () => {
  using temp = temporaryStore();
  const { dir, store } = temp;
  store.upsertItems([item(1), item(2)]);
  const old = store.recordVote(vote);
  const journal = join(dir, "arena-matches.csv");
  const history = Deno.readTextFileSync(journal).replace(old.match.timestamp, "2000-01-01T12:00:00Z");
  Deno.writeTextFileSync(journal, history.trimEnd());
  Deno.utimeSync(journal, 0, 0);
  Deno.removeSync(join(dir, "arena-meta.json"));
  const restarted = new ArenaStore(dir);
  assert.equal(restarted.readItems()[0].matches, 1);
  assert.equal(restarted.stats().active_matches, 1);
  assert.equal(restarted.stats().today_matches, 0);
  assert.equal(restarted.recordVote(vote).state.today_matches, 1);
  assert.equal(new ArenaStore(dir).readMatches().length, 2);
  assert.equal(restarted.undoLastVote().state.today_matches, 0);
});
