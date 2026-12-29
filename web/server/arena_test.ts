import assert from "node:assert/strict";
import { join } from "node:path";
import {
  activePhashGroups,
  adaptiveKFactor,
  ARENA_ITEMS_COLUMNS,
  ARENA_MATCHES_COLUMNS,
  ARENA_VARIANT_GROUPS_FILENAME,
  ARENA_VARIANTS_FILENAME,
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
  MATCH_MODES,
  normalizeEloScores,
  outcomeValue,
  PHASH_GROUP_MAX_BITS,
  recomputeArenaRatings,
  VARIANT_GROUP_PRIOR_STD,
  type VariantGroup,
  type VariantPair,
} from "./arena-storage.ts";
import {
  type ArenaDeps,
  buildRuntimeElo,
  buildVariantCandidateClusters,
  type ChallengerScores,
  phashDistance,
  registerArena,
  selectPairs,
} from "./arena.ts";
import { HttpError, Router } from "./http.ts";
import { Inference, type ModelInfo } from "./inference.ts";
import { challengerScorer } from "./main.ts";
import { Monbooru } from "./monbooru.ts";
import { Predictions, routerSfw } from "./predict.ts";
import { Recommendations } from "./recommendations.ts";
import { isGeneralRating, SfwState } from "./sfw.ts";
import { DEFAULT_SOURCE, ImportReviews } from "./storage.ts";

const extendedModes = ["placement", "gauntlet", "cold_spots", "disputes", "redemption", "same_artist"] as const;
const testArtists = new Map([1, 2, 3, 4].map(id => [item(id).md5, ["test"]]));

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

function comparison(...values: [number, number][]): ChallengerScores {
  return {
    available: true, active_revision: "active", candidate_revision: "candidate",
    active: Object.fromEntries(values.map(([active], i) => [item(i + 1).md5, active])),
    candidate: Object.fromEntries(values.map(([, candidate], i) => [item(i + 1).md5, candidate])),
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

Deno.test("SFW only defaults off for a missing file and rejects invalid or unreadable state", () => {
  using temp = temporaryStore();
  const path = join(temp.dir, "sfw.json");
  assert.equal(new SfwState(temp.dir).enabled(), false);
  for (
    const invalid of [
      "{",
      "null",
      "{}",
      '{"sfw":"true"}',
      '{"sfw":true,"revision":-1}',
      '{"sfw":false,"revision":null}',
      '{"sfw":true,"revision":1.5}',
    ]
  ) {
    Deno.writeTextFileSync(path, invalid);
    assert.throws(() => new SfwState(temp.dir), /sfw\.json/);
  }
  Deno.removeSync(path);
  Deno.mkdirSync(path);
  assert.throws(() => new SfwState(temp.dir), /sfw\.json/);
});

Deno.test({
  name: "SFW refuses to start without read permission",
  permissions: { read: false },
  fn() {
    assert.throws(() => new SfwState("."), /sfw\.json/);
  },
});

Deno.test("SFW migrates legacy state, persists revisions and changes epoch on restart", () => {
  using temp = temporaryStore();
  const path = join(temp.dir, "sfw.json");
  Deno.writeTextFileSync(path, '{"sfw":true}');
  const first = new SfwState(temp.dir), epoch = first.epoch();
  assert(epoch);
  assert(first.enabled());
  assert.equal(first.version(), 0);
  first.set(false);
  first.set(false);
  assert.equal(first.epoch(), epoch);
  assert.equal(JSON.parse(Deno.readTextFileSync(path)).revision, 2);
  const next = new SfwState(temp.dir);
  assert.notEqual(next.epoch(), epoch);
  assert.equal(next.version(), 2);
  assert.equal(next.enabled(), false);
  next.set(true);
  assert.equal(new SfwState(temp.dir).version(), 3);
});

Deno.test("SFW requires every available rating to agree on general", () => {
  const general = { category: "rating", name: " General " };
  const explicit = { category: "rating", name: "explicit" };
  assert(isGeneralRating({ rating: "GENERAL", tags: [general] }));
  assert(isGeneralRating({ rating: "general", tags: [{ category: "artist", name: "someone" }] }));
  assert(isGeneralRating({ tags: [general] }));
  assert(!isGeneralRating({}));
  assert(!isGeneralRating({ rating: "general", tags: [general, explicit] }));
  assert(!isGeneralRating({ rating: "general", tags: [explicit] }));
  assert(!isGeneralRating({ rating: "explicit", tags: [general] }));
});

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
  assert.equal(items[1].score, 10 * Math.tanh(-100 / (3 * scale.std)));
  const outliers = [
    item(1, 0),
    ...Array.from({ length: 30 }, (_, i) => item(i + 2, 1485 + i)),
    item(32, 2400),
    item(33, 3000),
  ];
  normalizeEloScores(outliers);
  assert(outliers[0].score > -10 && outliers[0].score < -7);
  assert(outliers.at(-2)!.score < outliers.at(-1)!.score && outliers.at(-1)!.score < 10);
  assert(outliers.every(({ score }, i) => Math.abs(score) <= 10 && (!i || outliers[i - 1].score < score)));
});

Deno.test("Arena leaderboard tie-breaks equal scores by Elo and supports played_only", () => {
  using temp = temporaryStore();
  const { store } = temp;
  // Two extreme outliers saturate float64 tanh to +10.0; tie-breaking must still rank higher Elo first.
  const bulk = Array.from({ length: 20 }, (_, i) => item(i + 10, 1500));
  const gmLow = item(1, 1e6);
  const gmHigh = item(2, 2e6);
  const mid = item(3, 1600);
  store.upsertItems([gmLow, gmHigh, mid, ...bulk]);
  store.recordVote({ leftMd5: gmHigh.md5, rightMd5: mid.md5, outcome: "left", mode: "random", ratingMode: "bt-map" });
  const topTwo = store.leaderboard({ sort: "score", order: "desc", limit: 2 });
  assert.deepEqual(topTwo.items.map((x) => x.image_id), ["2", "1"]);
  const played = store.leaderboard({ sort: "score", order: "desc", played_only: true });
  assert.deepEqual(played.items.map((x) => x.image_id), ["2", "3"]);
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

function variantGroup(primary: string, ...others: string[]): VariantGroup {
  return { id: "group1", primary_md5: primary, members: [primary, ...others], updated_at: "2026-01-01T00:00:00Z" };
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

Deno.test("BT-MAP transfers evidence to one-hop embedding variants only, unless group priors are disabled", () => {
  const items = [item(1), item(2), item(3), item(4)];
  const [a, b, c] = items.map((row) => row.md5);
  const variants: VariantPair[] = [[a, b, 0.96], [b, c, 0.99]];
  const matches = [match(1, 4)];
  const result = recomputeArenaRatings(items, matches, "bt-map", BT_PRIOR_STD, BT_GROUP_PRIOR_STD, variants);
  assert.equal(result.activeItems, 2);
  assert(items[1].elo > ELO_CENTER && items[1].elo < items[0].elo);
  assert.equal(items[1].matches, 0);
  assert.equal(items[2].elo, items[2].init_elo);
  recomputeArenaRatings(items, matches, "bt-map", BT_PRIOR_STD, null, variants);
  assert.equal(items[1].elo, items[1].init_elo);
});

Deno.test("BT-MAP reduces the Elo gap between played embedding variants with opposite results", () => {
  const matches = [match(1, 3), match(2, 3, "right")];
  const gap = (variants: VariantPair[]) => {
    const items = [item(1), item(2), item(3)];
    recomputeArenaRatings(items, matches, "bt-map", BT_PRIOR_STD, BT_GROUP_PRIOR_STD, variants);
    return items[0].elo - items[1].elo;
  };
  const linked = gap([[item(1).md5, item(2).md5, 0.96]]);
  assert(linked > 0 && linked < gap([]));
  for (const sim of [0.93, 0.95, 0.9599]) assert.equal(gap([[item(1).md5, item(2).md5, sim]]), gap([]));
});

Deno.test("BT-MAP pools confirmed variants at std 20 exactly once, with or without pHash and embeddings", () => {
  assert.equal(VARIANT_GROUP_PRIOR_STD, 20);
  const items = [item(1), item(2), item(3), item(4)];
  const [a, b, c] = items.map(row => row.md5);
  const groups = [variantGroup(c, a, b)];
  const matches = [match(1, 4), match(2, 4), match(1, 4)];
  const result = recomputeArenaRatings(items, matches, "bt-map", BT_PRIOR_STD, BT_GROUP_PRIOR_STD, [], groups);
  assert.equal(result.springLinkedItems, 1);
  assert.deepEqual(items.map(row => row.matches), [2, 1, 0, 3]);
  assert(items[2].elo > ELO_CENTER && items[0].elo - items[2].elo < 5);
  const expected = items.map(row => row.elo);
  const reference = [clone(1), clone(2), clone(3), item(4)];
  recomputeArenaRatings(reference, matches, "bt-map", BT_PRIOR_STD, 20);
  assertRatings(reference, expected);
  const overlapping = [clone(1), clone(2), clone(3), item(4)];
  recomputeArenaRatings(overlapping, matches, "bt-map", BT_PRIOR_STD, BT_GROUP_PRIOR_STD, [[a, c, 0.99]], groups);
  assertRatings(overlapping, expected);
});

Deno.test("BT-MAP dismissal suppresses independent and overlapping pHash and embedding springs", () => {
  const matches = [match(1, 3)];
  const plain = [item(1), item(2), item(3)];
  recomputeArenaRatings(plain, matches);
  const [a, b] = plain.map(row => row.md5);
  for (const phash of [false, true]) {
    for (const embedding of [false, true]) {
      if (!phash && !embedding) continue;
      const rows = phash ? [clone(1), clone(2), item(3)] : [item(1), item(2), item(3)];
      const result = recomputeArenaRatings(
        rows, matches, "bt-map", BT_PRIOR_STD, BT_GROUP_PRIOR_STD, embedding ? [[a, b, 0.99]] : [], [], [[b, a]],
      );
      assert.equal(result.springLinkedItems, 0);
      assertRatings(rows, plain.map(row => row.elo));
    }
  }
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
  assert(clustered - start < 250, `Clustering took ${clustered - start} ms`);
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
  assert.equal(store.ratingByMd5(item(2).md5), "general");
  assert.equal(store.ratingByMd5(item(99).md5), undefined);
  const csv = Deno.readTextFileSync(path).replace(",general,", ",explicit,");
  Deno.writeTextFileSync(path, csv);
  assert.equal(store.ratingByMd5(item(2).md5), "explicit");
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
  assert.equal(selectPairs([a, b], [match(2, 1)]).length, 1);
  assert.equal(selectPairs([a, b], [match(2, 1, "draw", true)]).length, 1);
  const filters = { source: "inbox", gallery: "streaming", rating: "sensitive", label: 1 } as const;
  const rows = [a, b, item(3), item(4), item(5), item(6)].map((row) => ({ ...row, ...filters } as ArenaItem));
  rows[2].source = "manual";
  rows[3].gallery = "default";
  rows[4].rating = "general";
  rows[5].label = null;
  assert.deepEqual(selectPairs(rows, [], filters).map((row) => row.pair_id), [pair.pair_id]);
});

Deno.test("Arena excludes embedding pairs at or above 0.96 from normal matches and rematches", () => {
  const pool = [item(1), item(2)];
  const [a, b] = pool.map((row) => row.md5);
  for (const mode of MATCH_MODES) {
    if (mode === "variants") continue;
    const options = { mode, artistsByMd5: testArtists, rng: () => 0.5, challengerScores: comparison([0, 1], [1, 0]) };
    for (const sim of [0.96, 0.99]) {
      const variantPairs: VariantPair[] = [[b, a, sim]];
      assert.deepEqual(selectPairs(pool, [], { ...options, variantPairs }), [], mode);
      assert.deepEqual(selectPairs(pool, [match(1, 2)], { ...options, variantPairs }), [], mode);
    }
    for (const sim of [0.93, 0.9599]) {
      const pairs = selectPairs(pool, [], { ...options, variantPairs: [[a, b, sim]] });
      assert.equal(pairs.length, 1, mode);
      assert(!("similarity" in pairs[0]) && !("phash_bits" in pairs[0]));
    }
  }
});

Deno.test("Battle chooses one visible group representative, respecting primary, anchors and exclusions", () => {
  const pool = [item(1, 1500), item(2, 1580), item(3, 1540), item(4)];
  const [a, b, c, d] = pool.map(row => row.md5);
  const variantGroups = [variantGroup(a, b, c)];
  const challengerScores = comparison([1, 4], [2, 3], [3, 2], [4, 1]);
  for (const mode of MATCH_MODES) {
    if (mode === "variants") continue;
    const options = { mode, variantGroups, challengerScores, artistsByMd5: testArtists, rng: () => 0.5 };
    const ids = (extra: { anchorMd5s?: Set<string>; exclude_md5?: string; validationMd5s?: Set<string> }) =>
      selectPairs(pool, [], { ...options, ...extra }).map(pair => pair.pair_id);
    assert.deepEqual(ids({}), [`${a}:${d}`], mode);
    assert.deepEqual(ids({ exclude_md5: a }), [`${b}:${d}`], mode);
    assert.deepEqual(ids({ anchorMd5s: new Set([a, b]) }), [`${a}:${d}`], mode);
    assert.deepEqual(ids({ anchorMd5s: new Set([b, c]) }), [`${b}:${d}`], mode);
    assert.deepEqual(ids({ anchorMd5s: new Set([c]), validationMd5s: new Set([b]) }), [`${c}:${d}`], mode);
  }
  assert.equal(selectPairs(pool, [], { mode: "variants", variantGroups, variantPairs: [[a, b, 0.99]] }).length, 1);
});

Deno.test("Dismissed pairs can fight even inside an identical pHash pool, except when explicitly blocked", () => {
  const [a, b] = [item(1).md5, item(2).md5];
  for (const pool of [[item(1), item(2)], [clone(1), clone(2)], [clone(1), { ...clone(2), phash: chain[0] }]]) {
    for (const mode of MATCH_MODES) {
      if (mode === "variants") continue;
      const options = {
        mode, artistsByMd5: testArtists,
        variantPairs: [[a, b, 0.96]] as VariantPair[], dismissedPairs: [[b, a]] as [string, string][],
        challengerScores: comparison([0, 1], [1, 0]), rng: () => 0.5,
      };
      assert.equal(selectPairs(pool, [], options).length, 1, mode);
      assert.deepEqual(selectPairs(pool, [], { ...options, exclude: [[a, b]] }), [], mode);
      const strict = mode === "challenger" || extendedModes.some(name => name === mode);
      assert.equal(selectPairs(pool, [match(1, 2)], options).length, strict ? 0 : 1, mode);
    }
  }
});

Deno.test("Variant clusters use internal edges and prefer played members with deterministic tie breaks", () => {
  const rows = [item(1, 1700), item(2, 1510), item(3, 1510), item(4), item(5), item(6)];
  rows[1].matches = 1;
  rows[2].matches = 2;
  const [a, b, c, d, e, f] = rows.map(row => row.md5);
  const visible = new Map(rows.map(row => [row.md5, row]));
  const clusters = buildVariantCandidateClusters(visible, [
    [c, a, 0.98], [b, c, 0.96], [b, a, 0.95], [d, a, 0.99], [b, e, 0.99], [f, item(7).md5, 1],
  ], 0.96, new Set([`${a}:${d}`]), new Set([e]));
  assert.equal(clusters.length, 1);
  assert.deepEqual(clusters[0], {
    members: [rows[1], rows[0], rows[2]], suggested_primary_md5: b,
    min_sim: 0.96, avg_sim: 0.97, max_sim: 0.98, min_elo: 1510, max_elo: 1700, span_elo: 190, total_matches: 3,
  });
  const unplayed = buildVariantCandidateClusters(visible, [[f, d, 0.98]]);
  assert.equal(unplayed[0].suggested_primary_md5, d);
});

Deno.test("Oversized clusters break equal-weight ties by MD5 and omit isolated leftovers", () => {
  const rows = Array.from({ length: 18 }, (_, i) => item(i + 1));
  const visible = new Map(rows.map(row => [row.md5, row]));
  const [a, b] = rows.map(row => row.md5);
  const pairs: VariantPair[] = [[b, a, 0.97], [a, rows[2].md5, 0.97], [b, rows[3].md5, 0.97]];
  for (const row of rows.slice(4).reverse()) {
    pairs.push([b, row.md5, 0.97], [a, row.md5, 0.97]);
  }
  const cards = buildVariantCandidateClusters(visible, pairs);
  assert.equal(cards.length, 1);
  assert.deepEqual(cards[0].members, [...rows.slice(0, 3), ...rows.slice(4, 17)]);
});

Deno.test("Arena variants merge duplicate sources even inside a four-bit pHash ball", () => {
  const pool = ["0000000000000000", "000000000000000f", "00000000000000f0"]
    .map((phash, i) => ({ ...item(i + 1), phash }));
  const [a, b, c] = pool.map((row) => row.md5);
  const pairs = selectPairs(pool, [], { mode: "variants", variantPairs: [[b, a, 0.93], [a, b, 0.95]] });
  assert.equal(pairs.length, 3);
  assert(pairs.every((pair) => pair.mode === "variants"));
  const byId = new Map(pairs.map((pair) => [pair.pair_id, pair]));
  assert.equal(byId.get(`${a}:${b}`)?.similarity, 0.95);
  assert.equal(byId.get(`${a}:${b}`)?.phash_bits, 4);
  assert.equal(byId.get(`${a}:${c}`)?.phash_bits, 4);
  assert.equal(byId.get(`${b}:${c}`)?.phash_bits, 8);
  assert.equal(byId.get(`${b}:${c}`)?.similarity, undefined);
  // The endpoints of a transitive component are not necessarily duplicates.
  const direct = selectPairs([clone(1), clone(2), clone(3)], [], { mode: "variants" });
  assert.deepEqual(direct.map((pair) => pair.pair_id).sort(), [`${a}:${b}`, `${b}:${c}`]);
});

Deno.test("Arena variants only serve in-pool embedding edges at or above 0.93", () => {
  const pool = [item(1), item(2), item(3)];
  const [a, b, c] = pool.map((row) => row.md5);
  const variantPairs: VariantPair[] = [[a, a, 1], [b, item(4).md5, 0.99], [a, c, 0.9299]];
  assert.deepEqual(selectPairs(pool, [match(1, 2)], { mode: "variants", variantPairs }), []);
  variantPairs.push([b, a, 0.93]);
  const pairs = selectPairs(pool, [], { mode: "variants", variantPairs });
  assert.deepEqual(pairs.map((pair) => pair.pair_id), [`${a}:${b}`]);
  assert.equal(pairs[0].similarity, 0.93);
  assert.equal(pairs[0].phash_bits, undefined);
});

Deno.test("Arena variants keep embedding edges beyond the scan limit of a large duplicate group", () => {
  const pool = Array.from({ length: 257 }, (_, i) => ({ ...item(i + 1), phash: chain[0] }));
  const first = pool[0], last = pool.at(-1)!;
  first.elo = 1800;
  last.elo = 1200;
  const [pair] = selectPairs(pool, [], {
    mode: "variants", count: 1, variantPairs: [[last.md5, first.md5, 0.97]],
  });
  assert.equal(pair.pair_id, `${first.md5}:${last.md5}`);
  assert.equal(pair.similarity, 0.97);
  assert.equal(pair.phash_bits, 0);
});

Deno.test("Arena variants prioritize unseen pairs, then Elo drift, even beyond the cooldown window", () => {
  const pool = [item(1, 2100), item(2), item(3, 1700), item(4), item(5), item(6)];
  const [a, b, c, d, e, f] = pool.map((row) => row.md5);
  const variantPairs: VariantPair[] = [[a, b, 0.99], [e, f, 0.98], [c, d, 0.94]];
  const history = [match(2, 1), ...Array.from({ length: 200 }, () => match(1, 5)), match(3, 4, "draw", true)];
  const pairs = selectPairs(pool, history, { mode: "variants", variantPairs, rng: () => 0.5 });
  assert.deepEqual(pairs.map((pair) => pair.pair_id), [`${c}:${d}`, `${e}:${f}`, `${a}:${b}`]);
});

Deno.test("Arena variants defer a third appearance until other eligible pairs run out", () => {
  const pool = [item(1, 1900), item(2), item(3, 1550), item(4, 1600), item(5), item(6)];
  const [a, b, c, d, e, f] = pool.map((row) => row.md5);
  const variantPairs: VariantPair[] = [[a, b, 0.95], [a, c, 0.95], [a, d, 0.95], [e, f, 0.95]];
  const ids = (count: number) =>
    selectPairs(pool, [], { mode: "variants", variantPairs, count }).map((row) => row.pair_id);
  assert.deepEqual(ids(3), [`${a}:${b}`, `${a}:${c}`, `${e}:${f}`]);
  assert.deepEqual(ids(6), [`${a}:${b}`, `${a}:${c}`, `${e}:${f}`, `${a}:${d}`]);
});

Deno.test("Arena variants enforce query_one_side, SFW and explicit exclusions on fresh and recent pairs", () => {
  const pool = [item(1), item(2), item(3), item(4), { ...item(5), rating: "explicit" as const }];
  const [a, b, c, d, e] = pool.map((row) => row.md5);
  const variantPairs: VariantPair[] = [
    [a, b, 0.95], [c, d, 0.95], [a, c, 0.95], [b, d, 0.95], [a, e, 0.99],
  ];
  const options = { mode: "variants", rating: "general", anchorMd5s: new Set([a, b]), variantPairs } as const;
  for (const history of [[], [match(1, 2), match(3, 4), match(5, 1), match(4, 2), match(3, 1)]]) {
    const pairs = selectPairs(pool, history, { ...options, exclude: [[d, b]] });
    assert.deepEqual(pairs.map((pair) => pair.pair_id), [`${a}:${c}`]);
    assert.deepEqual(selectPairs(pool, history, { ...options, anchorMd5s: new Set([e]) }), []);
    assert.equal(selectPairs(pool.slice(0, 2), history, options).length, 1);
  }
});

Deno.test("Arena flips each mode at the 50% boundary without changing the selected pair", () => {
  const pool = [{ ...item(1), source: "inbox" as const }, item(2), item(3)];
  const variantPairs: VariantPair[] = [[pool[0].md5, pool[1].md5, 0.95]];
  for (const mode of MATCH_MODES) {
    const options = {
      mode, count: 1, variantPairs, challengerScores: comparison([0, 2], [1, 1], [2, 0]),
      artistsByMd5: testArtists, exclude_md5: mode === "placement" ? pool[2].md5 : undefined,
    };
    let draws = 0;
    const [first] = selectPairs(pool, [], { ...options, rng: () => {
      draws++;
      return 0.5;
    } });
    // Replay the same selection, changing only the final presentation draw.
    const [second] = selectPairs(pool, [], { ...options, rng: () => --draws ? 0.5 : 0.499999 });
    assert.equal(draws, 0);
    assert.equal(first.pair_id, second.pair_id);
    assert.equal(first.left, second.right);
    assert.equal(first.right, second.left);
  }
});

Deno.test("Arena relaxes cooldown oldest first after exhausting fresh pairs and preserves hard exclusions", () => {
  const pool = [item(1), item(2), item(3), item(4)];
  const [a, b, c, d] = pool.map((row) => row.md5);
  const recent = [match(2, 1), match(1, 3), match(1, 2), match(3, 2), match(3, 1, "draw", true)];
  const variantPairs: VariantPair[] = [[a, b, 0.95], [a, c, 0.95], [b, c, 0.95], [a, d, 0.95]];
  for (const mode of MATCH_MODES) {
    // Series and targeted modes have a strict cooldown, tested separately below.
    if (extendedModes.some(name => name === mode)) continue;
    const options = { mode, variantPairs, challengerScores: comparison([1, 3], [2, 2], [3, 1]) };
    const pairs = selectPairs(pool, recent, { ...options, exclude_md5: d, exclude: [[b, c]] });
    assert.deepEqual(pairs.map((pair) => pair.pair_id), mode === "challenger" ? [] : [`${a}:${c}`, `${a}:${b}`]);
    assert.equal(selectPairs([clone(1), clone(2)], recent, options).length, Number(mode === "variants"));
    assert.deepEqual(
      selectPairs(pool.slice(0, 3), recent.slice(0, 2), { ...options, count: 1 })
        .map((pair) => pair.pair_id),
      [`${b}:${c}`],
    );
  }
  assert.deepEqual(selectPairs([item(1), item(2, 1800)], recent, { mode: "balanced" }), []);
});

const pairId = (a: ArenaItem, b: ArenaItem) => [a.md5, b.md5].sort().join(":");

Deno.test("Arena mode order matches the shared contract", () => {
  assert.deepEqual(MATCH_MODES, [
    "mixed", "balanced", "random", "explore", "inbox", "smart", "bridge", "top", "variants", "challenger",
    ...extendedModes,
  ]);
});

Deno.test("Placement gives the newest inbox item seven ordered anchors and allows explicit focus", () => {
  const anchors = [0, 180, -180, 90, -90, 270, -270].map((offset, index) => ({
    ...item(index + 1, ELO_CENTER + offset),
    matches: 3,
  }));
  const oldInbox = { ...item(20), source: "inbox" as const, updated_at: "2026-01-01" };
  const newInbox = { ...item(21), source: "inbox" as const, updated_at: "2026-01-02" };
  const unplayed = item(22);
  const pool = [oldInbox, newInbox, unplayed, ...anchors];
  const options = { mode: "placement", count: 1, rng: () => 0.5 } as const;

  const pairs = selectPairs(pool, [], options);
  assert.deepEqual(pairs.map((pair) => pair.pair_id), anchors.map((anchor) => pairId(newInbox, anchor)));
  for (const pair of pairs) {
    assert.equal(pair.focus_md5, newInbox.md5);
    assert.equal(pair.reason, "placement");
  }
  const focused = selectPairs(pool, [match(1, 22)], { ...options, focusMd5: unplayed.md5 });
  const focusedIds = new Set(focused.map((pair) => pair.pair_id));
  assert(!focusedIds.has(pairId(unplayed, anchors[0])));
  assert(anchors.slice(1).every((anchor) => focusedIds.has(pairId(unplayed, anchor))));
  assert(focused.every((pair) => pair.focus_md5 === unplayed.md5));
});

Deno.test("Gauntlet prioritizes inbox cards and reuses only an explicit champion", () => {
  const inbox = [1, 2].map((id) => ({ ...item(id), source: "inbox" as const }));
  const pool = [...inbox, ...Array.from({ length: 5 }, (_, i) => item(i + 3))];
  const options = { mode: "gauntlet", count: 6, rng: () => 0.5 } as const;
  const pairs = selectPairs(pool, [], options);
  assert.equal(pairs.length, 3);
  assert.equal(new Set(pairs.flatMap(({ left, right }) => [left.md5, right.md5])).size, 6);
  assert(pairs.every((pair) => pair.reason === "gauntlet"));
  assert(pairs.slice(0, 2).some(({ left, right }) => left.source === "inbox" || right.source === "inbox"));

  const champion = pool[2];
  const challenge = selectPairs(pool, [match(3, 7)], { ...options, championMd5: champion.md5 });
  assert.equal(challenge.length, 5);
  assert(challenge.every(({ left, right }) => [left.md5, right.md5].includes(champion.md5)));
  assert.equal(new Set(challenge.map((pair) => pair.pair_id)).size, 5);
  assert(challenge.slice(0, 2).every(({ left, right }) => left.source === "inbox" || right.source === "inbox"));
});

Deno.test("Cold spots prefer embedding novelty and fall back to Elo distance from played cards", () => {
  const played = { ...item(1), matches: 4, phash: "0000000000000000" };
  const byEmbedding = item(2, 1600);
  const byElo = item(3, 1900);
  const phashTwin = { ...item(4, 2000), phash: "0000000000000001" };
  const variant = item(5, 2100);
  const pool = [played, byEmbedding, byElo, phashTwin, variant];
  const options = {
    mode: "cold_spots",
    count: 1,
    rng: () => 0.5,
    variantPairs: [[played.md5, variant.md5, 0.98] as VariantPair],
  } as const;
  const [semantic] = selectPairs(pool, [], {
    ...options,
    coldScoresByMd5: new Map([[byEmbedding.md5, 0.81], [byElo.md5, 0.62]]),
  });
  assert.equal(semantic.reason, "cold_spot");
  assert(Math.abs(semantic.cold_similarity! - 0.19) < 1e-12);
  assert([semantic.left.md5, semantic.right.md5].includes(byEmbedding.md5));

  const [fallback] = selectPairs(pool, [], options);
  assert.equal(fallback.reason, "cold_spot");
  assert([fallback.left.md5, fallback.right.md5].includes(byElo.md5));
  assert.equal(fallback.cold_similarity, undefined);
});

Deno.test("Cold spots ignore the candidate itself but keep other played cards at the same Elo", () => {
  const anchor = { ...item(1, 1500), matches: 4 };
  const tied = { ...item(2, 1500), matches: 1 };
  const isolated = { ...item(3, 1800), matches: 1 };
  const [pair] = selectPairs([tied, anchor, isolated], [], { mode: "cold_spots", count: 1 });
  assert.equal(pair.pair_id, pairId(isolated, anchor));
});

Deno.test("Disputes count a win on cooldown when finding cycles but never offer its rematch", () => {
  const [a, b, c] = [1, 2, 3].map(id => ({ ...item(id), matches: 2 }));
  const padding = Array.from({ length: 11 }, () => match(4, 5));
  const history = [match(1, 2), match(2, 3), ...padding, match(3, 1)];
  const pairs = selectPairs([a, b, c], history, { mode: "disputes" });
  assert.deepEqual(pairs.map(pair => pair.pair_id).sort(), [pairId(a, b), pairId(b, c)]);
  assert(pairs.every(pair => pair.reason === "cycle"));
});

Deno.test("Disputes surface old upsets, cycles, draws and model clashes outside cooldown", () => {
  const a = { ...item(1, 1200), matches: 4 }, b = { ...item(2, 1800), matches: 4 };
  const c = { ...item(3, 1500), matches: 4 };
  const cooldown = Array.from({ length: 12 }, (_, i) => match(i + 10, i + 30));
  const options = { mode: "disputes", count: 1, rng: () => 0.5 } as const;

  const upset = { ...match(1, 2, "left"), left_elo_before: 1200, right_elo_before: 1800 };
  const draw = match(1, 2, "draw");
  for (const [history, reason] of [[[upset], "upset"], [[draw], "draw"]] as const) {
    const [pair] = selectPairs([a, b], [...history, ...cooldown], options);
    assert.equal(pair.reason, reason);
    assert.equal(pair.pair_id, pairId(a, b));
    assert.deepEqual(selectPairs([a, b], [...cooldown, ...history], options), []);
    assert.deepEqual(selectPairs([a, b], [...history, ...cooldown], { ...options, exclude: pairId(a, b) }), []);
    assert.deepEqual(selectPairs([a, b], [...history, ...cooldown.slice(1), match(9, 8, "draw", true)], options), []);
  }

  const cycle = [match(1, 2), match(2, 3), match(3, 1)];
  const edges = selectPairs([a, b, c], [...cycle, ...cooldown], { ...options, count: 6 });
  assert.equal(edges.length, 3);
  assert(edges.every(pair => pair.reason === "cycle"));
  assert.equal(selectPairs([a, b], [], {
    ...options,
    modelScores: new Map([[a.md5, 6], [b.md5, -6]]),
  })[0].reason, "model_clash");
  assert.equal(selectPairs([a, { ...b, elo: a.elo + 20 }], [], options)[0].mode, "disputes");
});

Deno.test("Redemption uses low Elo, low Z, rejected labels and X/Y boosts against the middle", () => {
  const pool = Array.from({ length: 10 }, (_, i) => ({
    ...item(i + 1, 1300 + i * 40),
    matches: i === 5 ? 2 : 0,
    label: i === 9 ? 0 as const : null,
  }));
  const lowZ = pool[8], rejected = pool[9];
  const options = {
    mode: "redemption",
    count: 1,
    modelScores: new Map([[lowZ.md5, -10]]),
  } as const;

  for (const [rated, xy, expected] of [
    [lowZ, { x: 1.99, y: 1.99 }, pool[2]],
    [lowZ, { x: 2, y: -3 }, lowZ],
    [rejected, { x: 0, y: 4.99 }, pool[2]],
    [rejected, { x: 0, y: 5 }, rejected],
  ] as const) {
    const draws = [0.3, 0.3, 0.3, 0.32, 0.38];
    const [pair] = selectPairs(pool, [], {
      ...options,
      rng: () => draws.shift() ?? 0.5,
      xyRatingsByMd5: new Map([[rated.md5, xy]]),
    });
    assert.equal(pair.reason, "redemption");
    assert.equal(pair.pair_id, pairId(expected, pool[5]));
  }
});

Deno.test("Same artist pairs only shared artists and excludes pHash and embedding variants", () => {
  const a = { ...item(1), phash: "0000000000000000" };
  const twin = { ...item(2), phash: "0000000000000001" };
  const variant = item(3);
  const collaborator = item(4);
  const other = item(5);
  const pool = [a, twin, variant, collaborator, other];
  const options = {
    mode: "same_artist",
    count: 12,
    rng: () => 0.5,
    anchorMd5s: new Set([a.md5]),
    variantPairs: [[a.md5, variant.md5, 0.99] as VariantPair],
    artistsByMd5: new Map([
      [a.md5, ["shared", "solo"]],
      [twin.md5, ["shared"]],
      [variant.md5, ["solo"]],
      [collaborator.md5, ["another", "shared"]],
      [other.md5, ["different"]],
    ]),
  } as const;

  const [pair, unexpected] = selectPairs(pool, [], options);
  assert.equal(unexpected, undefined);
  assert.equal(pair.pair_id, pairId(a, collaborator));
  assert.equal(pair.artist, "shared");
  assert.equal(pair.reason, "same_artist");
  assert.deepEqual(selectPairs(pool, [], { ...options, artistsByMd5: undefined }), []);
  const generic = new Map(pool.map(row => [row.md5, [" ", "unknown_artist", "artist_request", "anonymous"]]));
  assert.deepEqual(selectPairs(pool, [], { ...options, artistsByMd5: generic }), []);
});

Deno.test("Extended Arena modes honor SFW, hard pairs, failed previews and strict cooldown", () => {
  const a = { ...item(1, 1400), source: "inbox" as const, label: 0 as const };
  const b = { ...item(2, 1500), matches: 3 };
  const c = { ...item(3, 1500), matches: 3, rating: "explicit" as const };
  const pool = [a, b, c];
  const artistsByMd5 = new Map(pool.map((row) => [row.md5, ["test"]]));
  for (const mode of extendedModes) {
    const options = {
      mode,
      rng: () => 0.5,
      count: 1,
      rating: "general",
      focusMd5: a.md5,
      championMd5: a.md5,
      artistsByMd5,
    } as const;
    const [pair] = selectPairs(pool, [], options);
    const [flipped] = selectPairs(pool, [], { ...options, rng: () => 0.499999 });
    assert.equal(pair.pair_id, pairId(a, b), mode);
    assert.equal(pair.pair_id, flipped.pair_id, mode);
    assert.equal(pair.left, flipped.right, mode);
    assert.equal(pair.right, flipped.left, mode);
    assert.deepEqual(selectPairs(pool, [match(1, 2)], options), [], mode);
    assert.deepEqual(selectPairs(pool, [match(1, 2, "left", true)], options).map((pair) => pair.pair_id), [pairId(a, b)], mode);
    assert.deepEqual(selectPairs(pool, [], { ...options, exclude_md5: b.md5 }), [], mode);
    assert.deepEqual(selectPairs(pool, [], { ...options, exclude: [[b.md5, a.md5]] }), [], mode);
    assert.deepEqual(selectPairs(pool, [], { ...options, variantPairs: [[a.md5, b.md5, 0.96]] }), [], mode);
    assert.deepEqual(selectPairs(pool, [], { ...options, validationMd5s: new Set([b.md5]) }), [], mode);
    assert.deepEqual(selectPairs([{ ...a, phash: "0000000000000000" }, { ...b, phash: "0000000000000001" }, c], [], options), [], mode);
  }
});

function seededRandom() {
  const original = Math.random;
  let seed = 42;
  Math.random = () => (seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 2 ** 32;
  return {
    [Symbol.dispose]() {
      Math.random = original;
    },
  };
}

Deno.test("Arena explore samples the full Elo range inside quintiles", () => {
  using _random = seededRandom();
  const pool = Array.from({ length: 26 }, (_, i) => ({ ...item(i + 1, 1200 + i * 10), matches: i ? 1 : 0 }));
  const opponents = new Set<string>();
  for (let i = 0; i < 300; i++) {
    const [pair] = selectPairs(pool, [], { mode: "explore", count: 1 });
    opponents.add(pair.left.matches ? pair.left.md5 : pair.right.md5);
  }
  assert.equal(opponents.size, 25);
});

Deno.test("Arena smart counts active edges and provisionally updates precision within a batch", () => {
  const original = Math.random;
  Math.random = () => 0.5;
  try {
    // Separate hidden opponents keep all four visible items in distinct components.
    const hidden = [item(5), item(6)].map((row) => ({ ...row, rating: "explicit" as const }));
    const pool = [item(1), item(2), item(3), item(4), ...hidden];
    const history = [match(1, 5), match(6, 2), match(3, 5, "draw", true)];
    const pairs = selectPairs(pool, history, { mode: "smart", count: 2, rating: "general" });
    assert.deepEqual(pairs.map(pair => pair.pair_id), [
      `${pool[2].md5}:${pool[3].md5}`,
      `${pool[0].md5}:${pool[1].md5}`,
    ]);
    assert(pool.every(row => row.matches === 0));
    const large = Array.from({ length: 130 }, (_, i) => item(i + 1, 1200 + i));
    large[0].elo = large[1].elo = 800; // Perfectly even, outside the threshold shortlist.
    const [pair] = selectPairs(large, [], { mode: "smart", count: 1, thresholdElo: 1329 });
    assert.equal(pair.pair_id, `${large[128].md5}:${large[129].md5}`);
  } finally {
    Math.random = original;
  }
});

Deno.test("Arena smart favors first matches, threshold proximity, uncertainty and played anchors", () => {
  using _random = seededRandom();
  const pool = Array.from({ length: 16 }, (_, i) => ({ ...item(i + 1, 1800), matches: 1 }));
  pool[0].matches = 0;
  pool[1].elo = 1200;
  pool[2].matches = 3;
  const uncertaintyByMd5 = new Map([[pool[3].md5, 4], [pool[4].md5, NaN]]);
  const counts = pool.map(() => 0);
  for (let i = 0; i < 1000; i++) {
    const [pair] = selectPairs(pool, [], { mode: "smart", count: 1, thresholdElo: 1800, uncertaintyByMd5 });
    assert.equal(pair.mode, "smart");
    for (const row of [pair.left, pair.right]) counts[pool.indexOf(row)]++;
  }
  const baseline = counts.slice(4).reduce((sum, n) => sum + n, 0) / 12;
  assert(counts[0] > 2 * baseline);
  assert.equal(counts[1], 0); // Pure smart never takes a random detour to the distant outlier.
  assert(counts[2] > 2 * baseline);
  assert(counts[3] > 2 * baseline);
});

Deno.test("Arena smart reserves established anchors even when newcomers fill the shortlist", () => {
  const fresh = Array.from({ length: 130 }, (_, i) => item(i + 1));
  const anchors = Array.from({ length: 24 }, (_, i) => ({ ...item(i + 131, 1550 + i), matches: 3 }));
  const history = anchors.flatMap((_, i) => [1, 2, 3].map(() => match(i + 131, 155, "draw")));
  const pool = [...fresh, ...anchors, { ...item(155), rating: "explicit" as const }];
  const [pair] = selectPairs(pool, history, {
    mode: "smart", count: 1, rating: "general", rng: () => 0.5,
    disagreementByMd5: new Map([[anchors[23].md5, 1]]),
  });
  assert.equal(pair.mode, "smart");
  assert.deepEqual([pair.left.matches, pair.right.matches].sort(), [0, 3]);
  assert([pair.left, pair.right].includes(anchors[23]));
});

Deno.test("Arena smart gives anchor and cross-rating bridges more than a tie-break", () => {
  const fresh = item(1), other = item(2), anchor = { ...item(3, 1750), matches: 3 };
  const select = (draw: number) => selectPairs([fresh, other, anchor], [], {
    mode: "smart", count: 1, rng: () => draw,
  })[0];
  // Even without the occasional extra preference, avoid a new two-item island.
  const first = select(0.5);
  assert([first.left, first.right].includes(anchor));
  other.matches = 1;
  assert.equal(select(0.5).pair_id, `${fresh.md5}:${other.md5}`);
  assert.equal(select(0.2).pair_id, `${fresh.md5}:${anchor.md5}`);

  const sensitive = { ...item(4, 1580), rating: "sensitive" as const };
  const [bridge] = selectPairs([fresh, other, sensitive], [], { mode: "smart", count: 1, rng: () => 0.5 });
  assert.notEqual(bridge.left.rating, bridge.right.rating);
});

Deno.test("Arena smart joins three islands with two bridges, including after a mixed random pick", () => {
  const pool = Array.from({ length: 6 }, (_, i) => ({ ...item(i + 1, i < 4 ? 1500 : 1620), matches: 1 }));
  const history = [match(1, 2), match(3, 4), match(5, 6), match(2, 4, "draw", true)];
  for (const mode of ["smart", "mixed"] as const) {
    // After the six shortlist ties, force random to connect 1 and 3, then draw smart.
    const draws = mode === "mixed" ? [...pool.map(() => 0.5), 0.7, 0, 0.4, 0.5, 0.2] : [];
    const [first, second] = selectPairs(pool, history, { mode, count: 2, rng: () => draws.shift() ?? 0.5 });
    assert.equal(first.mode, mode === "mixed" ? "random" : "smart");
    assert.equal(first.pair_id, `${pool[0].md5}:${pool[2].md5}`);
    assert.equal(second.mode, "smart");
    // The unused endpoints 2 and 4 are closer in Elo, but now in the same component.
    assert.deepEqual([second.left.elo, second.right.elo].sort(), [1500, 1620]);
  }
});

Deno.test("Arena bridge stitches six distinct played chains in decreasing size before singletons", () => {
  const pool = [item(1)], history: ArenaMatch[] = [];
  const starts: number[] = [];
  for (let size = 2; size <= 8; size++) {
    const start = pool.length + 1;
    starts.push(start);
    for (let i = 0; i < size; i++) {
      pool.push(item(start + i, 1500 + size * 10 - i));
      if (i) history.push(match(start + i - 1, start + i));
    }
  }
  history.push(match(starts[0], starts[1], "draw", true));
  const pairs = selectPairs(pool, history, { mode: "bridge", count: 8, rng: () => 0.5 });
  assert.deepEqual(pairs.slice(0, 7).map((pair) => pair.mode), Array(7).fill("bridge"));
  assert.deepEqual(pairs.slice(0, 7).map((pair) => Number(pair.left.image_id)), [
    ...starts.slice(0, -1).reverse(), 1,
  ]);
  // The closest opponent for each successive chain belongs to the one just stitched.
  assert.deepEqual(pairs.slice(0, 7).map((pair) => pair.right.elo), [1573, 1564, 1555, 1546, 1537, 1528, 1519]);
  assert.equal(pairs[7].mode, "balanced");
});

Deno.test("Arena bridge finds the closest eligible member through filters, exclusions and pHash ties", () => {
  const pool = [
    item(1, 1500), item(2, 1580), clone(3, 1600), item(4, 1595), { ...item(5, 1600), phash: chain[1] }, item(6),
  ];
  const history = [match(1, 2), match(2, 3), match(3, 4), match(5, 6)];
  const [pair] = selectPairs(pool, history, {
    mode: "bridge", count: 1, exclude_md5: item(2).md5, exclude: [[item(4).md5, item(5).md5]],
  });
  assert.equal(pair.mode, "bridge");
  assert.equal(pair.pair_id, `${item(1).md5}:${item(5).md5}`);
});

Deno.test("Arena top stays in the filtered upper Elo tier and respects its floor and cap", () => {
  for (const [size, tier] of [[50, 16], [201, 21], [3000, 250]]) {
    const pool = Array.from({ length: size }, (_, i) => item(i + 1, 2800 - size + i));
    pool.push({ ...item(size + 1, 3000), rating: "explicit" });
    const pairs = selectPairs(pool, [], { mode: "top", rating: "general", count: 12, rng: () => 0 });
    assert.equal(pairs.length, 12);
    assert.equal(new Set(pairs.map((pair) => pair.pair_id)).size, 12);
    const participants = pairs.flatMap(({ left, right }) => [left, right]);
    assert.equal(Math.min(...participants.map((row) => row.elo)), 2800 - tier);
    assert(participants.every((row) => row.elo < 2800));
    assert(pairs.every((pair) => pair.mode === "top"));
  }
});

Deno.test("Arena top falls back to balanced when the entire tier consists of near duplicates", () => {
  const pool = Array.from({ length: 16 }, (_, i) => ({ ...item(i + 1, 2400), phash: chain[0] }));
  const other = item(17, 2300);
  const [pair] = selectPairs([...pool, other], [], { mode: "top", count: 1, rng: () => 0 });
  assert.equal(pair.mode, "balanced");
  assert([pair.left, pair.right].includes(other));
});

Deno.test("Arena top mixes rising contenders and high model-score gems against top-tier defenders", () => {
  const top = Array.from({ length: 16 }, (_, i) => ({ ...item(i + 1, 2000 + i * 5), matches: 5 }));
  const rising = Array.from({ length: 40 }, (_, i) => ({ ...item(100 + i, 1750 + i * 2), matches: 0 }));
  const gem = { ...item(999, 1400), matches: 0 };
  const pool = [...top, ...rising, gem];
  const topMd5s = new Set(top.map((r) => r.md5));
  const modelScores = new Map<string, number>([[gem.md5, 9.8]]);
  // rng = 0.8 triggers qualifier duels (~28% share) where one side is outside topTier and one is inside topTier.
  const pairs = selectPairs(pool, [], { mode: "top", count: 6, rng: () => 0.8, modelScores });
  assert.equal(pairs.length, 6);
  assert(pairs.every((p) => p.mode === "top"));
  assert(pairs.every((p) => topMd5s.has(p.left.md5) !== topMd5s.has(p.right.md5)));
});

Deno.test("Arena query_one_side pairs exactly one query image against the rest of the pool across modes", async () => {
  const pool = [
    item(1, 1600),
    item(2, 1610),
    ...Array.from({ length: 20 }, (_, i) => item(10 + i, 1500 + i * 10)),
  ];
  const anchors = new Set([pool[0].md5, pool[1].md5]);
  for (const mode of ["balanced", "random", "smart", "top", "mixed"] as const) {
    const pairs = selectPairs(pool, [], { mode, count: 4, anchorMd5s: anchors });
    assert(pairs.length > 0, `expected pairs for ${mode}`);
    for (const pair of pairs) {
      assert.equal(anchors.has(pair.left.md5) !== anchors.has(pair.right.md5), true, `mode=${mode}`);
    }
  }
  // End-to-end HTTP check for query_one_side=1
  using temp = temporaryStore();
  temp.store.upsertItems(pool);
  const source = new Monbooru({ ...DEFAULT_SOURCE, token: "test-token" }, ["default", "streaming"]);
  source.scan = async function* (gallery) {
    if (gallery === "default") {
      yield { id: "1", gallery, md5: pool[0].md5, sha256: pool[0].sha256, tags: [{ category: "rating", name: "general" }] };
    }
  };
  await using client = api(temp, { getMonbooru: () => source });
  const res = await client.request("pairs?mode=balanced&monbooru_query=artist:test&query_one_side=1&count=3");
  assert.equal(res.pairs.length, 3);
  for (const pair of res.pairs) {
    assert.equal((pair.left.md5 === pool[0].md5) !== (pair.right.md5 === pool[0].md5), true);
  }
});

Deno.test("Arena falls back to balanced and random when the smart shortlist contains only near duplicates", () => {
  const pool = Array.from({ length: 128 }, (_, i) => ({ ...item(i + 1), phash: "0000000000000000" }));
  const close = { ...item(129, 1580), phash: "ffffffffffffffff" };
  for (const mode of ["smart", "mixed"] as const) {
    const [pair] = selectPairs([...pool, close], [], { mode, count: 1, rng: () => 0.2 });
    assert.equal(pair.mode, "balanced");
    assert([pair.left, pair.right].includes(close));
  }
  const far = { ...item(130, 1800), phash: "ffffffffffffffff" };
  for (const mode of ["smart", "mixed"] as const) {
    const [pair] = selectPairs([...pool, far], [], { mode, count: 1, rng: () => 0.2 });
    assert.equal(pair.mode, "random");
    assert([pair.left, pair.right].includes(far));
  }
});

const rankModel: ModelInfo = {
  revision: "two-head", encoder_name: "test", image_size: 384, fusion: true, backbone: "test",
  axes: { x: "X", y: "Y" }, oof_available: false, threshold: 0, uncertainty: null,
  import_mode: "regression", has_rank: true,
};

Deno.test("Predictions.run preserves Rank and its dispersion across cached and original batches", async () => {
  const worker = new Inference(".", []);
  const source = new Monbooru(DEFAULT_SOURCE, ["default"]);
  const predictions = new Predictions(worker, () => source, () => source);
  const [a, b] = [item(1), item(2)];
  source.original = () => Promise.resolve({ bytes: new Uint8Array([1]), mime: "test", row: { id: 2 }, page: "" });
  worker.predictImport = ([input]) => {
    const md5 = input.data ? b.md5 : a.md5;
    return Promise.resolve({
      values: { [md5]: 5 }, std: { [md5]: 1 },
      rank: { [md5]: input.data ? -3 : 0 }, rank_std: { [md5]: input.data ? 0 : 0.2 }, problem: null,
    });
  };
  const result = await predictions.run("import", [a, b], undefined, rankModel);
  assert.deepEqual(result.rank, { [a.md5]: 0, [b.md5]: -3 });
  assert.deepEqual(result.rank_std, { [a.md5]: 0.2, [b.md5]: 0 });
  assert.deepEqual(result.std, { [a.md5]: 1, [b.md5]: 1 });
  worker.predictImport = () => Promise.resolve({ values: { [a.md5]: 2 }, problem: null });
  const legacy = await predictions.run("import", [a], undefined, { ...rankModel, has_rank: false });
  assert.equal(legacy.rank, undefined);
  assert.equal(legacy.rank_std, undefined);
});

Deno.test("Arena signals prefer Rank and fall back to Import per report row", async () => {
  using temp = temporaryStore();
  const worker = new Inference(temp.dir, []);
  worker.cachedInfo = () => ({ xy: null, import: rankModel });
  const source = () => new Monbooru(DEFAULT_SOURCE, ["default"]);
  const path = join(temp.dir, "report.csv"), a = item(1).md5, b = item(2).md5;
  Deno.writeTextFileSync(path, "gallery,image_id,md5,label,meta_validation,import_score,import_std,rank,rank_std,target_score\n" +
    `default,1,${a},1,0,7,0.7,0,0.2,2\n` +
    `default,2,${b},0,0,-4,0.5,,,1\n`);
  const reviews = new ImportReviews(join(temp.dir, "reviews.sqlite"));
  try {
    const app = new Recommendations(source, new Predictions(worker, source, source), reviews, path, "", false);
    const signals = await app.getArenaSignals();
    assert.deepEqual(signals.disagreementByMd5, new Map([[a, 2], [b, 5]]));
    assert.deepEqual(signals.uncertaintyByMd5, new Map([[a, 0.2], [b, 0.5]]));
    assert.deepEqual(await app.getRankScoreMap(), new Map([[a, 0], [b, -4]]));
    assert.deepEqual(await app.getModelScoreMap(), new Map([[a, 7], [b, -4]]));
  } finally {
    reviews.close();
  }
});

Deno.test("Arena smart uses both model signals to shortlist and score pairs through HTTP", async () => {
  using temp = temporaryStore();
  const pool = Array.from({ length: 128 }, (_, i) => item(i + 1, 1560));
  const uncertain = item(129, 1640), disputed = item(130, 1640);
  temp.store.upsertItems([...pool, uncertain, disputed]);
  let signalCalls = 0;
  await using client = api(temp, {
    thresholdElo: ELO_CENTER, rng: () => 0.5,
    getArenaSignals: () => {
      signalCalls++;
      return Promise.resolve({
        uncertaintyByMd5: new Map([[uncertain.md5, 4]]),
        disagreementByMd5: new Map([[disputed.md5, 4]]),
      });
    },
  });
  await client.request("pairs?mode=random&count=1");
  await client.request("pairs?mode=balanced&count=1");
  await client.request("pairs?mode=explore&count=1");
  assert.equal(signalCalls, 0);
  const { pairs } = await client.request("pairs?mode=smart&count=1");
  assert.equal(signalCalls, 1);
  assert.equal(pairs[0].pair_id, `${uncertain.md5}:${disputed.md5}`);

  // Inside a small shortlist, disagreement can outweigh a slightly better Elo match.
  disputed.elo = 1650;
  const [pair] = selectPairs([pool[0], pool[1], disputed], [], {
    mode: "smart", count: 1, rng: () => 0.5, disagreementByMd5: new Map([[disputed.md5, 4]]),
  });
  assert([pair.left, pair.right].includes(disputed));
});

Deno.test("Arena default mix respects the four draw ranges, SFW, near duplicates and cooldown", async () => {
  using temp = temporaryStore();
  const pool = [clone(1), clone(2), item(3), item(4), item(5), item(6), item(7), item(8)];
  temp.store.upsertItems([...pool, { ...item(9), rating: "explicit" }]);
  let draw = 0;
  await using client = api(temp, { isSfw: () => true, rng: () => draw });
  await client.request("vote", { left_md5: pool[2].md5, right_md5: pool[3].md5, outcome: "draw" });
  const cases = [[0.349, "smart"], [0.35, "balanced"], [0.65, "random"], [0.85, "explore"]] as const;
  for (const [value, expected] of cases) {
    draw = value;
    const { pairs } = await client.request("pairs?count=6&rating=explicit");
    assert.equal(pairs.length, 6);
    for (const { mode, pair_id, left, right } of pairs) {
      assert.equal(mode, expected);
      assert.equal(left.rating, "general");
      assert.equal(right.rating, "general");
      assert.notEqual(pair_id, `${pool[0].md5}:${pool[1].md5}`);
      assert.notEqual(pair_id, `${pool[2].md5}:${pool[3].md5}`);
    }
  }
});

Deno.test("Arena smart connects a cold start early and learns the threshold in 120 votes", () => {
  function simulate(mode: "smart" | "balanced") {
    using _random = seededRandom();
    const pool = Array.from({ length: 60 }, (_, i) => item(i + 1));
    const history: ArenaMatch[] = [];
    // Permute the true ranks independently of input order, with 30 items on each side.
    const rank = (row: ArenaItem) => Number(row.image_id) * 17 % pool.length;
    const components = pool.map((_, i) => i);
    let halfway = 0;
    for (let batch = 0; batch < 20; batch++) {
      const pairs = selectPairs(pool, history, { mode, count: 6 });
      assert.equal(pairs.length, 6);
      for (const { left, right } of pairs) {
        const a = pool.indexOf(left), b = pool.indexOf(right);
        history.push(match(a + 1, b + 1, rank(left) > rank(right) ? "left" : "right"));
        const old = components[b];
        for (let i = 0; i < components.length; i++) {
          if (components[i] === old) components[i] = components[a];
        }
      }
      recomputeArenaRatings(pool, history);
      if (history.length === 60) halfway = new Set(components).size;
    }
    const correct = pool.filter((row) => (row.elo >= ELO_CENTER) === (rank(row) >= 30));
    return { halfway, components: new Set(components).size, balancedAccuracy: correct.length / pool.length };
  }
  const smart = simulate("smart"), balanced = simulate("balanced");
  assert(smart.halfway < balanced.halfway);
  assert.equal(smart.components, 1);
  assert(smart.balancedAccuracy >= 0.85, `Balanced accuracy was ${smart.balancedAccuracy}`);
});

for (const mode of ["mixed", "balanced", "random", "smart"] as const) {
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
    router,
    respond,
    async request(path: string, body?: object) {
      const response = await respond(path, body);
      assert(response.ok);
      return response.json();
    },
    [Symbol.asyncDispose]: close,
  };
}

Deno.test("Arena vote reports rebuilt ratings after periodic flush and both rating mode changes", () => {
  using temp = temporaryStore();
  const { store } = temp;
  const items = [item(1, 1800), item(2, 1300), item(3, 1500)];
  store.upsertItems(items);
  const vote = { leftMd5: items[0].md5, rightMd5: items[1].md5, outcome: "right", mode: "random" } as const;
  for (let i = 1; i < BT_AUTO_FLUSH_INTERVAL; i++) store.recordVote(vote);
  const periodic = store.recordVote({ ...vote, matchId: "periodic" });
  const assertCurrent = (result: typeof periodic) => {
    for (const update of [result.left, result.right]) {
      const row = store.itemByMd5(update.md5)!;
      assert.equal(update.elo_after, row.elo);
      assert.equal(update.score_after, row.score);
    }
    assert.equal(result.state.pending_bt_matches, 0);
  };
  assertCurrent(periodic);
  assert.deepEqual(store.recordVote({ ...vote, matchId: "periodic" }), periodic);
  for (const ratingMode of ["elo-replay", "bt-map"] as const) {
    const expected = items.map((row) => ({ ...row }));
    recomputeArenaRatings(expected, store.readMatches(), ratingMode);
    const result = store.recordVote({ ...vote, ratingMode });
    assert.equal(result.state.rating_mode, ratingMode);
    assert.equal(result.left.elo_before, expected[0].elo);
    assert.equal(result.right.elo_before, expected[1].elo);
    assertCurrent(result);
    recomputeArenaRatings(expected, store.readMatches(), ratingMode);
    assertRatings(store.readItems(), expected.map((row) => row.elo));
  }
});

Deno.test("Arena HTTP loads arena-variants.json for both modes and isolates SFW pairs", async () => {
  using temp = temporaryStore();
  const pool = [item(1), item(2), { ...item(3), rating: "explicit" as const }];
  temp.store.upsertItems(pool);
  const [a, b, c] = pool.map((row) => row.md5);
  Deno.writeTextFileSync(join(temp.dir, ARENA_VARIANTS_FILENAME), JSON.stringify({
    version: 1, pairs: [[a, b, 0.96], [b, c, 0.99]],
  }));
  let sfw = false;
  await using client = api(temp, { isSfw: () => sfw });
  const path = "pairs?mode=variants";
  assert.equal((await client.request(path)).pairs.length, 2);
  sfw = true;
  const { pairs } = await client.request(path + "&rating=explicit");
  assert.equal(pairs.length, 1);
  assert.equal(pairs[0].mode, "variants");
  assert.equal(pairs[0].pair_id, `${a}:${b}`);
  assert.equal(pairs[0].similarity, 0.96);
  assert.equal(pairs[0].left.rating, "general");
  assert.equal(pairs[0].right.rating, "general");
  assert.deepEqual((await client.request("pairs?mode=random")).pairs, []);
});

for (const mode of extendedModes) {
  Deno.test(`Arena HTTP serves and records ${mode} pairs under global SFW`, async () => {
    using temp = temporaryStore();
    const focus = { ...item(1, 1250), source: "inbox" as const, label: 0 as const };
    const hidden = { ...item(12), rating: "explicit" as const };
    const pool = [focus, ...Array.from({ length: 10 }, (_, i) => item(i + 2, 1350 + i * 35)), hidden];
    temp.store.upsertItems(pool);
    for (let i = 2; i < 10; i += 2) {
      for (let trial = 0; trial < 3; trial++) {
        temp.store.recordVote({
          leftMd5: item(i).md5,
          rightMd5: item(i + 1).md5,
          outcome: "draw",
          mode: "random",
        });
      }
    }

    const source = new Monbooru({ ...DEFAULT_SOURCE, token: "test" }, ["default"]);
    const rows = pool.map((row) => ({
      id: row.image_id, gallery: row.gallery, md5: row.md5, sha256: row.sha256,
      tags: [{ category: "rating", name: row.rating }, { category: "artist", name: "test" }],
    }));
    const artistsQueried: string[] = [];
    const seedRequests: { values: string[]; query: string }[] = [];
    source.matches = (values, _field, query = "") => {
      seedRequests.push({ values, query });
      return Promise.resolve(rows.filter((row) => values.includes(row.md5)));
    };
    source.search = (_gallery, query) => {
      artistsQueried.push(query);
      // Include a stale remote result to exercise the stored SFW filter.
      return Promise.resolve({ results: rows, rawCount: rows.length, total: rows.length });
    };

    let modelReads = 0, xyReads = 0;
    await using client = api(temp, {
      isSfw: () => true, getMonbooru: () => source,
      getModelScores: () => {
        modelReads++;
        return Promise.resolve(new Map(pool.map((row, i) => [row.md5, -i])));
      },
      getXyRatings: () => {
        xyReads++;
        return new Map([[focus.md5, { x: 7, y: 1 }]]);
      },
    });
    const params = new URLSearchParams({ mode, count: "1", rating: "explicit" });
    const selected = pool[5].md5;
    if (mode === "placement") params.set("focus_md5", selected);
    if (mode === "gauntlet") params.set("champion_md5", selected);
    const { pairs } = await client.request(`pairs?${params}`);
    assert(pairs.length > 0, mode);
    assert.equal(
      modelReads,
      Number(mode === "disputes" || mode === "redemption" || mode === "placement" || mode === "cold_spots"),
    );
    assert.equal(xyReads, Number(mode === "redemption"));
    const reasons = {
      placement: "placement", gauntlet: "gauntlet", cold_spots: "cold_spot",
      redemption: "redemption", same_artist: "same_artist",
    } as const;
    for (const pair of pairs) {
      assert.equal(pair.mode, mode);
      assert.equal(pair.left.rating, "general");
      assert.equal(pair.right.rating, "general");
      assert(![pair.left.md5, pair.right.md5].includes(hidden.md5));
      if (mode !== "disputes") assert.equal(pair.reason, reasons[mode]);
      else assert.equal(pair.reason, "model_clash");
      if (mode === "placement") assert.equal(pair.focus_md5, selected);
      if (mode === "gauntlet") assert([pair.left.md5, pair.right.md5].includes(selected));
      if (mode === "same_artist") assert.equal(pair.artist, "test");
    }
    if (mode === "same_artist") {
      assert.equal(seedRequests.length, 1);
      assert.equal(seedRequests[0].values.length, 8);
      assert(!seedRequests[0].values.includes(hidden.md5));
      assert.match(seedRequests[0].query, /rating:general/);
      assert.equal(artistsQueried.length, 1);
      assert.match(artistsQueried[0], /artist:test/);
      assert.match(artistsQueried[0], /rating:general/);
      await client.request(`pairs?${params}`);
      assert.equal(seedRequests.length, 1);
      assert.equal(artistsQueried.length, 1);
    }

    const [pair] = pairs;
    const vote = { mode, left_md5: pair.left.md5, right_md5: pair.right.md5, outcome: "draw" };
    await assert.rejects(client.request("vote", { ...vote, right_md5: hidden.md5 }), { status: 403 });
    const { match: recorded } = await client.request("vote", vote);
    assert.equal(recorded.mode, mode);
    assert.equal(recorded.left_md5, vote.left_md5);
    assert.equal(recorded.right_md5, vote.right_md5);
    assert.equal(new ArenaStore(temp.dir).readMatches().at(-1)?.mode, mode);
    const next = await client.request(`pairs?${params}`);
    assert(!next.pairs.some((row: { pair_id: string }) => row.pair_id === pair.pair_id));
  });
}

Deno.test("Arena HTTP validates optional focus and champion MD5s and needs a token for artist pairs", async () => {
  using temp = temporaryStore();
  temp.store.upsertItems([item(1), item(2)]);
  await using client = api(temp);
  for (const [mode, param] of [["placement", "focus_md5"], ["gauntlet", "champion_md5"]]) {
    for (const value of ["", "12", "f".repeat(33), "z".repeat(32)]) {
      await assert.rejects(client.request(`pairs?mode=${mode}&${param}=${value}`), { status: 400 });
    }
  }
  assert.deepEqual((await client.request("pairs?mode=same_artist")).pairs, []);
});

Deno.test("Cold spots bound fusion searches, cache by SFW and played set, and survive outages", async () => {
  using temp = temporaryStore();
  const rows = Array.from({ length: 41 }, (_, i) => item(i + 1));
  rows[2].rating = rows[3].rating = "explicit";
  temp.store.upsertItems(rows);
  const play = (a: number, b: number) => temp.store.recordVote({
    leftMd5: item(a).md5, rightMd5: item(b).md5, outcome: "draw", mode: "random",
  });
  play(1, 2);
  play(2, 3);
  writeVariants(temp.dir, [[item(1).md5, item(5).md5, 0.94]]);
  let sfw = true, offline = false, inFlight = 0, peak = 0;
  const calls: { md5: string; candidate_md5s: string[]; model: string; limit: number }[] = [];
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async (input, init) => {
    if (offline) throw new TypeError("offline");
    if (String(input) !== "http://embed.test/v1/embeddings/search" || init?.method !== "POST") {
      throw new Error("Unexpected request");
    }
    const body = JSON.parse(String(init.body));
    calls.push(body);
    peak = Math.max(peak, ++inFlight);
    await Promise.resolve();
    inFlight--;
    return Response.json({ results: [{ similarity: body.md5 === item(6).md5 ? 0.25 : 0.75 }] });
  };
  try {
    await using client = api(temp, {
      isSfw: () => sfw, monembeddb: () => ({ url: "http://embed.test/" }), rng: () => 0,
    });
    const path = "pairs?mode=cold_spots&count=1";
    const [pair] = (await client.request(path)).pairs;
    assert.equal(calls.length, 32);
    assert.equal(peak, 8);
    assert.equal(new Set(calls.map(call => call.md5)).size, 32);
    for (const call of calls) {
      assert.equal(call.model, "fusion");
      assert.equal(call.limit, 1);
      assert.deepEqual(call.candidate_md5s.toSorted(), [item(1).md5, item(2).md5]);
      assert(!rows.slice(0, 5).some(row => row.md5 === call.md5));
    }
    assert.equal(pair.cold_similarity, 0.25);
    assert([pair.left.md5, pair.right.md5].includes(item(6).md5));
    await client.request(path);
    assert.equal(calls.length, 32);
    sfw = false;
    await client.request(path);
    assert.equal(calls.length, 64);
    assert(calls.at(-1)!.candidate_md5s.includes(item(3).md5));
    play(6, 7);
    offline = true;
    const [fallback] = (await client.request(path)).pairs;
    assert.equal(fallback.reason, "cold_spot");
    assert.equal(fallback.cold_similarity, undefined);
  } finally {
    globalThis.fetch = originalFetch;
  }
});

Deno.test("Cold spots support the bundled MonEmbedDB search API and reject in-flight SFW changes", async () => {
  using temp = temporaryStore();
  temp.store.upsertItems([item(1), item(2), item(3)]);
  temp.store.recordVote({ leftMd5: item(1).md5, rightMd5: item(2).md5, outcome: "draw", mode: "random" });
  let sfw = false, switchSfw = false;
  const originalFetch = globalThis.fetch;
  const urls: string[] = [];
  globalThis.fetch = (input, init) => {
    urls.push(String(input));
    if (String(input).endsWith("/embeddings/search")) return Promise.resolve(new Response(null, { status: 405 }));
    if (switchSfw) sfw = true;
    const { top_k } = JSON.parse(String(init?.body));
    return Promise.resolve(Response.json({ results: [{ similarity: top_k === 1 ? 0.125 : 0.9 }] }));
  };
  try {
    await using client = api(temp, { isSfw: () => sfw, monembeddb: () => ({ url: "http://embed.test" }) });
    const path = "pairs?mode=cold_spots";
    assert.equal((await client.request(path)).pairs[0].cold_similarity, 0.125);
    assert.deepEqual(urls, ["http://embed.test/v1/embeddings/search", "http://embed.test/v1/search/similar"]);
    switchSfw = true;
    await assert.rejects(client.request(path + "&exclude_md5=" + item(2).md5), { status: 403 });
  } finally {
    globalThis.fetch = originalFetch;
  }
});

function writeVariants(dir: string, pairs: VariantPair[]) {
  Deno.writeTextFileSync(join(dir, ARENA_VARIANTS_FILENAME), JSON.stringify({ version: 1, pairs }));
}

Deno.test("Variants HTTP splits large components by strongest neighbors, sorts, filters and pages scored cards", async () => {
  using temp = temporaryStore();
  const rows = Array.from({ length: 23 }, (_, i) => item(i + 1, i === 22 ? 1700 : 1500));
  for (const row of rows.slice(19, 21)) {
    row.gallery = "streaming";
    row.source = "inbox";
    row.label = 1;
  }
  temp.store.upsertItems(rows);
  const md5 = (id: number) => rows[id - 1].md5;
  writeVariants(temp.dir, [
    ...rows.slice(1, 16).map((row): VariantPair => [md5(1), row.md5, 0.98]),
    [md5(1), md5(17), 0.93], [md5(17), md5(18), 0.95], [md5(17), md5(19), 0.95],
    [md5(20), md5(21), 0.99], [md5(22), md5(23), 0.96],
  ]);
  await using client = api(temp, { getModelScores: () => Promise.resolve(new Map([[md5(20), 0.75]])) });
  const result = await client.request("variants");
  assert.equal(result.view, "candidates");
  assert.equal(result.total, 3);
  assert.equal(result.limit, 12);
  assert.equal(result.candidates[0].members[0].model_score, 0.75);
  assert.match(result.candidates[0].members[0].preview_url, /kind=thumb/);
  const wide = await client.request("variants?view=candidates&min_sim=0.93&sort=size_desc");
  assert.deepEqual(wide.summary, { groups_count: 0, grouped_items: 0, dismissed_pairs: 0, candidate_clusters: 4 });
  assert.deepEqual(wide.candidates.map((row: { members: ArenaItem[] }) => row.members.length), [16, 3, 2, 2]);
  assert.deepEqual(wide.candidates[0].members.map((m: ArenaItem) => m.md5), rows.slice(0, 16).map(m => m.md5));
  assert.equal(wide.candidates[0].min_sim, 0.98);
  assert.equal(wide.candidates[1].max_sim, 0.95);
  const drift = await client.request("variants?sort=drift_desc&limit=1");
  assert.equal(drift.candidates[0].span_elo, 200);
  assert.equal(drift.total, 3);
  const second = await client.request("variants?sort=sim_desc&offset=1&limit=1");
  assert.equal(second.candidates[0].members.length, 16);
  assert.equal(second.candidates.length, 1);
  assert.equal((await client.request("variants?min_sim=0.99")).total, 1);
  assert.equal((await client.request("variants?source=inbox&gallery=streaming&label=1")).total, 1);
  assert.equal((await client.request("variants?label=0")).total, 0);
  assert.equal((await client.request("variants?q=23")).total, 1);
  const found = await client.request("variants?q=" + md5(10).toUpperCase());
  assert.equal(found.total, 1);
  assert.equal(found.summary.candidate_clusters, 3);
  assert.equal(found.candidates[0].members.length, 16);
  for (const invalid of [
    "view=other", "sort=elo", "min_sim=NaN", "min_sim=Infinity", "min_sim=0.929", "min_sim=1",
    "limit=0", "limit=51", "limit=1.5", "offset=-1", "offset=0.5", "gallery=invalid",
  ]) await assert.rejects(client.request("variants?" + invalid), { status: 400 });
});

Deno.test("Variants HTTP persists decisions, recomputes ratings and supports changing or dissolving a group", async () => {
  using temp = temporaryStore();
  const rows = [item(1), item(2), item(3), item(4), item(5)];
  const [a, b, c, d, e] = rows.map(row => row.md5);
  temp.store.upsertItems(rows);
  writeVariants(temp.dir, [[a, b, 0.95], [a, d, 0.99], [b, c, 0.95]]);
  await using client = api(temp, { getModelScores: () => Promise.resolve(new Map([[c, 1.25]])) });
  await client.request("vote", { left_md5: a, right_md5: e, outcome: "left" });
  await client.request("recompute", { mode: "bt-map" });
  const rating = (md5: string) => temp.store.itemByMd5(md5)!.elo;
  assert(rating(d) > ELO_CENTER);
  const dismissed = await client.request("variants/dismiss", { md5s: [d, a] });
  assert.equal(dismissed.dismissed_added, 1);
  assert.equal(dismissed.state.active_matches, 1);
  assert.equal(rating(d), ELO_CENTER);
  assert.equal((await client.request("variants/dismiss", { md5s: [a, d] })).dismissed_added, 0);
  assert.equal((await client.request("variants")).total, 0);
  assert.equal((await client.request("variants?min_sim=0.93")).total, 1);
  const { group, state } = await client.request("variants/confirm", {
    members: [a, b, c], primary_md5: b, excluded_md5s: [d],
  });
  assert.equal(group.primary_md5, b);
  assert.equal(state.spring_linked_items, 2);
  assert(rating(c) > ELO_CENTER && Math.abs(rating(c) - rating(a)) < 5);
  assert.equal((await client.request("variants?min_sim=0.93")).total, 0);
  const stored = JSON.parse(Deno.readTextFileSync(join(temp.dir, ARENA_VARIANT_GROUPS_FILENAME)));
  assert.deepEqual(stored.groups, [group]);
  assert.deepEqual(stored.dismissed, [[a, d], [b, d], [c, d]]);
  const group_id = group.id;
  const changed = await client.request("variants/primary", { group_id, primary_md5: c });
  assert.equal(changed.group.primary_md5, c);
  assert.equal(new ArenaStore(temp.dir).readVariantGroups().groups[0].primary_md5, c);
  const listing = await client.request("variants?view=groups&q=" + group_id);
  assert.equal(listing.total, 1);
  assert.equal(listing.groups[0].total_matches, 1);
  assert.equal(listing.groups[0].members.find((row: ArenaItem) => row.md5 === c).model_score, 1.25);
  assert.equal(listing.groups[0].primary_md5, c);
  assert.deepEqual(listing.summary, { groups_count: 1, grouped_items: 3, dismissed_pairs: 3, candidate_clusters: 0 });
  assert.equal((await client.request("variants?view=groups&q=" + d)).total, 0);
  assert.equal((await client.request("variants?view=groups&q=" + a)).total, 1);
  assert.equal((await client.request("variants/ungroup", { group_id, md5: b })).removed, true);
  assert.equal(rating(b), ELO_CENTER);
  assert.deepEqual(temp.store.readVariantGroups().groups[0].members, [a, c]);
  const dissolved = await client.request("variants/ungroup", { group_id });
  assert.equal(dissolved.removed, true);
  assert.equal(dissolved.state.spring_linked_items, 0);
  assert.equal(rating(c), ELO_CENTER);
  assert.deepEqual(new ArenaStore(temp.dir).readVariantGroups().groups, []);
  assert.equal((await client.request("variants?min_sim=0.93")).total, 1);
  for (const [action, body] of [
    ["confirm", { members: a }], ["confirm", { members: [a, 2] }], ["confirm", { members: [a, b], excluded_md5s: c }],
    ["confirm", { members: [a, b], primary_md5: c }], ["dismiss", { md5s: [a, null] }], ["dismiss", { md5s: {} }],
    ["ungroup", {}], ["primary", { primary_md5: b }],
  ] as const) await assert.rejects(client.request("variants/" + action, body), { status: 400 });
});

Deno.test("Variants HTTP checks SFW after scoring and excludes hidden items from search, metrics and edits", async () => {
  using temp = temporaryStore();
  const rows = Array.from({ length: 8 }, (_, i) => item(i + 1, i < 3 ? 1500 : 1750));
  for (const row of rows.slice(3)) row.rating = "explicit";
  const [a, b, c, d, e, f, g, h] = rows.map(row => row.md5);
  temp.store.upsertItems(rows);
  writeVariants(temp.dir, [[a, b, 0.97], [a, d, 0.99], [d, e, 0.99]]);
  let sfw = false;
  await using client = api(temp, {
    isSfw: () => sfw,
    getModelScores: () => {
      sfw = true;
      return Promise.resolve(new Map([[d, 5]]));
    },
  });
  const { group } = await client.request("variants/confirm", { members: [c, f], primary_md5: f });
  await client.request("variants/confirm", { members: [g, h] });
  const candidates = await client.request("variants?rating=explicit");
  assert.deepEqual(candidates.summary, { groups_count: 1, grouped_items: 1, dismissed_pairs: 0, candidate_clusters: 1 });
  assert.deepEqual(candidates.candidates[0].members.map((m: ArenaItem) => m.md5), [a, b]);
  assert.equal(candidates.candidates[0].max_sim, 0.97);
  const groups = await client.request("variants?view=groups&rating=explicit");
  assert.equal(groups.total, 1);
  assert.equal(groups.groups[0].primary_md5, null);
  assert.equal(groups.groups[0].max_elo, 1500);
  assert.deepEqual(groups.groups[0].members.map((m: ArenaItem) => m.md5), [c]);
  for (const md5 of [d, e, f, g, h]) assert(!JSON.stringify([groups, candidates]).includes(md5));
  assert.equal((await client.request("variants?view=groups&q=" + f)).total, 0);
  assert.equal((await client.request("variants?q=" + d)).total, 0);
  const group_id = group.id;
  await assert.rejects(client.request("variants/confirm", { members: [a, d] }), { status: 403 });
  await assert.rejects(client.request("variants/confirm", { members: [a, b], excluded_md5s: [e] }), { status: 403 });
  await assert.rejects(client.request("variants/dismiss", { md5s: [b, e] }), { status: 403 });
  await assert.rejects(client.request("variants/primary", { group_id, primary_md5: f }), { status: 403 });
  await assert.rejects(client.request("variants/ungroup", { group_id, md5: f }), { status: 403 });
  await assert.rejects(client.request("variants/ungroup", { group_id }), { status: 403 });
  assert.equal(temp.store.readVariantGroups().groups.length, 2);
});

Deno.test("Collapsed leaderboard keeps the best rank, displays the primary and counts only visible members", async () => {
  using temp = temporaryStore();
  const rows = [item(1, 1800), item(2, 1700), item(3, 1400), item(4, 1600), item(5), item(6, 1550)];
  rows[2].rating = "explicit";
  const [a, b, c, d, e, f] = rows.map(row => row.md5);
  temp.store.upsertItems(rows);
  let sfw = false;
  await using client = api(temp, { isSfw: () => sfw });
  const first = await client.request("variants/confirm", { members: [a, c], primary_md5: c });
  const second = await client.request("variants/confirm", { members: [d, e, f], primary_md5: e });
  const large = await client.request("variants?view=groups&sort=size_desc&limit=1");
  assert.equal(large.total, 2);
  assert.equal(large.groups[0].id, second.group.id);
  const drift = await client.request("variants?view=groups&sort=drift_desc");
  assert.equal(drift.groups[0].id, first.group.id);
  assert.equal(drift.groups[0].span_elo, 400);
  const board = await client.request("leaderboard?sort=elo_desc&collapse_variants=1&limit=2");
  assert.equal(board.total, 3);
  assert.equal(board.items[0].rank, 1);
  assert.equal(board.items[0].md5, c);
  assert.equal(board.items[0].variant_count, 2);
  assert.equal(board.items[0].variant_group_id, first.group.id);
  assert.equal(board.items[1].md5, b);
  const tail = await client.request("leaderboard?collapse_variants=true&offset=2");
  assert.equal(tail.items[0].rank, 3);
  assert.equal(tail.items[0].md5, e);
  assert.equal(tail.items[0].variant_count, 3);
  assert.equal((await client.request("leaderboard?collapse_variants=0")).total, 6);
  sfw = true;
  const safe = await client.request("leaderboard?collapse_variants=1");
  assert.equal(safe.items[0].md5, a);
  assert.equal(safe.items[0].variant_count, 1);
  assert(!JSON.stringify(safe).includes(c));
});

Deno.test("Challenger summary and matchmaking agree on representatives and dismissed duplicate checks", async () => {
  using temp = temporaryStore();
  const rows = [clone(1), clone(2), clone(3), item(4), item(5)];
  rows[1].phash = rows[2].phash = rows[0].phash;
  const [a, b, c, d, e] = rows.map(row => row.md5);
  temp.store.upsertItems(rows);
  writeVariants(temp.dir, [[a, b, 0.99], [b, d, 0.96], [c, d, 0.99]]);
  const scores = comparison([1, 5], [2, 4], [3, 3], [4, 2], [5, 1]);
  await using client = api(temp, { getChallengerScores: () => Promise.resolve(scores) });
  await client.request("variants/confirm", { members: [d, e], primary_md5: d });
  async function check(expected: string[]) {
    const { pairs } = await client.request("pairs?mode=challenger");
    assert.deepEqual(pairs.map((pair: { pair_id: string }) => pair.pair_id).sort(), expected.sort());
    assert.equal((await client.request("challenger-summary")).reversals, expected.length);
  }
  await check([`${a}:${d}`]);
  await client.request("variants/dismiss", { md5s: [b, a] });
  await client.request("variants/dismiss", { md5s: [b, d] });
  await check([`${a}:${b}`, `${a}:${d}`, `${b}:${d}`]);
  const normal = await client.request("pairs?mode=random&count=12");
  assert.deepEqual(normal.pairs.map((pair: { pair_id: string }) => pair.pair_id).sort(), [
    `${a}:${b}`, `${a}:${d}`, `${b}:${d}`,
  ]);
});

Deno.test("Arena serves both orientations and keeps a retried vote tied to its displayed sides", async () => {
  using temp = temporaryStore();
  temp.store.upsertItems([item(1), item(2)]);
  const draws = [0.25, 0.75];
  await using client = api(temp, {
    rng: () => draws.shift()!,
    getChallengerScores: () => Promise.resolve(comparison([1, 2], [2, 1])),
  });
  const get = async () => (await client.request("pairs?mode=challenger")).pairs[0];
  const first = await get(), next = await get();
  assert.equal(first.pair_id, next.pair_id);
  assert.equal(first.left.md5, next.right.md5);
  const payload = {
    match_id: "displayed", mode: "challenger", outcome: "left",
    left_md5: next.left.md5, right_md5: next.right.md5,
  };
  const result = await client.request("vote", payload);
  assert.equal(result.match.match_id, payload.match_id);
  assert.equal(result.match.left_md5, next.left.md5);
  assert.deepEqual(await client.request("vote", payload), result);
  assert.equal(temp.store.stats().total_matches, 1);
});

Deno.test("Challenger ranks only reversals, randomizes sides and never falls back to regular pairs", async () => {
  using _random = seededRandom();
  using temp = temporaryStore();
  const rows = [clone(1), clone(2), clone(3), item(4), item(5), item(6), item(7)];
  temp.store.upsertItems(rows);
  const scores = comparison([0, 5], [5, -5], [4, 1], [1, 2], [6, 6], [NaN, 10]);
  await using client = api(temp, {
    getChallengerScores: signal => {
      assert(signal);
      return Promise.resolve(scores);
    },
  });
  const [a, b, c, d] = rows.map(row => row.md5);
  const url = "pairs?mode=challenger";
  const { pairs } = await client.request(url);
  assert.deepEqual(pairs.map((pair: { pair_id: string }) => pair.pair_id), [
    `${b}:${d}`, `${a}:${c}`, `${a}:${d}`, `${c}:${d}`,
  ]);
  assert.equal((await client.request("challenger-summary")).reversals, 4);
  for (const pair of pairs) {
    assert.equal(pair.mode, "challenger");
    assert.doesNotMatch(JSON.stringify(pair), /candidate|active_score|delta/);
  }
  const sides = new Set();
  for (let i = 0; i < 20; i++) sides.add((await client.request(url + "&count=1")).pairs[0].left.md5);
  assert.deepEqual(sides, new Set([b, d]));
  await client.request("vote", { left_md5: d, right_md5: b, mode: "mixed", outcome: "draw" });
  assert.deepEqual((await client.request(url + `&exclude=${c}:${a}&exclude_md5=${a}`)).pairs
    .map((pair: { pair_id: string }) => pair.pair_id), [`${c}:${d}`]);
  scores.available = false;
  scores.problem = "No candidate";
  assert.deepEqual((await client.request(url)).pairs, []);
  assert.deepEqual(await client.request("challenger-summary"), {
    available: false, problem: "No candidate", active_revision: "active", candidate_revision: "candidate",
    reversals: 0, votes: 0, candidate_wins: 0, active_wins: 0, draws: 0, candidate_win_rate: null,
  });
});

Deno.test("Challenger tallies current disagreements only, excluding undo, hidden rows and other modes", async () => {
  using temp = temporaryStore();
  let sfw = false;
  const rows = [item(1), item(2), item(3), { ...item(4), rating: "explicit" as const }, item(5)];
  temp.store.upsertItems(rows);
  const scores = comparison([1, 3], [2, 1], [3, 2], [4, 0]);
  await using client = api(temp, { isSfw: () => sfw, getChallengerScores: () => Promise.resolve(scores) });
  const vote = (a: number, b: number, outcome: ArenaOutcome, mode = "challenger") =>
    client.request("vote", { left_md5: item(a).md5, right_md5: item(b).md5, outcome, mode });
  await vote(2, 1, "draw");
  assert.equal((await client.request("challenger-summary")).candidate_win_rate, null);
  await vote(1, 2, "left");
  await vote(3, 1, "right");
  await vote(2, 1, "left");
  await vote(2, 3, "left"); // Both models agree.
  await vote(1, 5, "right"); // Missing predictions.
  await vote(1, 3, "right", "smart");
  await vote(4, 1, "left");
  await vote(1, 2, "right");
  await client.request("undo", {});
  assert.equal((await client.request("challenger-summary")).votes, 5);
  sfw = true;
  await assert.rejects(vote(1, 4, "left"), { status: 403 });
  assert.deepEqual(await client.request("challenger-summary"), {
    available: true, problem: null, active_revision: "active", candidate_revision: "candidate",
    reversals: 2, votes: 4, candidate_wins: 2, active_wins: 1, draws: 1, candidate_win_rate: 2 / 3,
  });
  assert.deepEqual((await client.request("pairs?mode=challenger")).pairs, []);
  assert.equal(new ArenaStore(temp.dir).readMatches()[0].mode, "challenger");
});

Deno.test("Challenger treats a tie in only one model as a disagreement and honors the batch limit", () => {
  const rows = Array.from({ length: 60 }, (_, i) => item(i + 1));
  const scores = comparison(...rows.map((_, i): [number, number] => [i % 7, (i * 3) % 8]));
  const expected: number[] = [];
  for (const [i, a] of rows.entries()) {
    for (const b of rows.slice(0, i)) {
      const active = scores.active[a.md5] - scores.active[b.md5];
      const candidate = scores.candidate[a.md5] - scores.candidate[b.md5];
      if (Math.sign(active) !== Math.sign(candidate)) expected.push(Math.abs(candidate - active));
    }
  }
  const pairs = selectPairs(rows, [], { mode: "challenger", challengerScores: scores, count: 100 });
  assert.deepEqual(pairs.map(({ left, right }) => Math.abs(
    (scores.active[left.md5] - scores.active[right.md5]) -
    (scores.candidate[left.md5] - scores.candidate[right.md5]),
  )), expected.sort((a, b) => b - a).slice(0, 12));
  assert.deepEqual(selectPairs(rows, [], { mode: "challenger" }), []);
});

Deno.test("Challenger scorer reads all movers and invalidates scores when the candidate changes", async () => {
  using temp = temporaryStore();
  const worker = new Inference(temp.dir, []);
  const path = join(temp.dir, "candidate.pt"), getScores = challengerScorer(worker, path);
  assert.equal((await getScores()).available, false);
  Deno.writeTextFileSync(path, "first");
  worker.info = () => Promise.resolve({
    xy: null,
    import: {
      revision: "active", encoder_name: "test", image_size: 384, fusion: true, backbone: "test",
      axes: { x: "X", y: "Y" }, oof_available: true, threshold: 0, uncertainty: null, import_mode: "regression",
    },
  });
  let calls = 0;
  worker.compareModels = (kind, candidate, limit) => {
    assert.equal(kind, "import");
    assert.equal(candidate, path);
    assert(limit && limit > 20);
    calls++;
    return Promise.resolve({
      kind, available: true, active_revision: "active", candidate_revision: String(calls),
      compared: 1, active_metrics: {}, candidate_metrics: {}, delta_metrics: {},
      top_movers: [{ md5: item(1).md5, active_score: 0, candidate_score: calls, delta: calls }],
    });
  };
  assert.equal((await getScores()).active[item(1).md5], 0);
  assert.equal((await getScores()).candidate[item(1).md5], 1);
  Deno.writeTextFileSync(path, "second");
  assert.equal((await getScores()).candidate[item(1).md5], 2);
});

Deno.test("Arena validation follows confirmed variants and pHash transitively across group revisions", async () => {
  using temp = temporaryStore();
  const [a, b, c, d, e] = [item(1), clone(2), clone(3), item(4), item(5)];
  temp.store.upsertItems([a, b, c, d, e]);
  Deno.writeTextFileSync(join(temp.dir, "arena-validation.json"), JSON.stringify({ validation_md5s: [a.md5] }));
  const snapshot = (extraItems: ArenaItem[] = []) => temp.store.readSnapshot({ withValidation: true, extraItems });
  assert.deepEqual(snapshot().validationMd5s, new Set([a.md5]));

  const path = join(temp.dir, ARENA_VARIANT_GROUPS_FILENAME);
  Deno.writeTextFileSync(path, JSON.stringify({
    version: 1, groups: [variantGroup(b.md5, a.md5)], dismissed: [],
  }));
  const heldOut = new Set([a.md5, b.md5, c.md5]);
  assert.deepEqual(snapshot().validationMd5s, heldOut);
  const extra = { ...item(6), phash: c.phash };
  assert.deepEqual(snapshot([extra]).validationMd5s, new Set([...heldOut, extra.md5]));
  const scores = comparison([1, 5], [2, 4], [3, 3], [4, 2], [5, 1]);
  await using client = api(temp, { getChallengerScores: () => Promise.resolve(scores) });
  for (const mode of ["random", "challenger&include_validation=1"]) {
    const { pairs } = await client.request(`pairs?mode=${mode}&count=1`);
    assert.deepEqual(pairs.map((pair: { pair_id: string }) => pair.pair_id), [pairId(d, e)]);
  }
  Deno.removeSync(path);
  assert.deepEqual(snapshot().validationMd5s, new Set([a.md5]));
});

Deno.test("External validation follows alternating pHash and variant links through a temporary card", () => {
  using temp = temporaryStore();
  const sample = clone(1), a = clone(2), b = { ...item(3), phash: "ffffffffffffffff" };
  const bridge = { ...item(4), phash: "fffffffffffffffe" }, d = item(5);
  temp.store.upsertItems([a, b, d, item(6)]);
  Deno.writeTextFileSync(join(temp.dir, "arena-validation.json"), JSON.stringify({
    validation_samples: [[sample.md5, sample.phash]],
  }));
  Deno.writeTextFileSync(join(temp.dir, ARENA_VARIANT_GROUPS_FILENAME), JSON.stringify({
    version: 1, dismissed: [], groups: [
      { ...variantGroup(d.md5, bridge.md5), id: "group2" }, variantGroup(a.md5, b.md5),
    ],
  }));
  const { validationMd5s } = temp.store.readSnapshot({ withValidation: true, extraItems: [bridge] });
  assert.deepEqual(validationMd5s, new Set([sample.md5, a.md5, b.md5, bridge.md5, d.md5]));
  assert.deepEqual(temp.store.readSnapshot({ withValidation: true }).validationMd5s, new Set([sample.md5, a.md5, b.md5]));
});

Deno.test("Arena excludes validation MD5s and pHash groups unless opted in and keeps SFW active", async () => {
  using temp = temporaryStore();
  const scores = comparison([1, 7], [2, 6], [3, 5], [4, 4], [5, 3], [6, 2], [7, 1]);
  await using client = api(temp, { isSfw: () => true, getChallengerScores: () => Promise.resolve(scores) });
  const path = join(temp.dir, "arena-validation.json");
  const rows = [clone(1), clone(2), clone(3), item(4), item(5), item(6), {
    ...item(7),
    rating: "explicit" as const,
  }];
  temp.store.upsertItems(rows);
  Deno.writeTextFileSync(
    path,
    JSON.stringify({
      validation_md5s: [item(4).md5],
      validation_samples: [[item(99).md5, chain[0]]],
    }),
  );
  const onlyPair = `${item(5).md5}:${item(6).md5}`;
  Deno.writeTextFileSync(join(temp.dir, ARENA_VARIANTS_FILENAME), JSON.stringify({
    version: 1,
    pairs: [[item(5).md5, item(6).md5, 0.95], [item(4).md5, item(6).md5, 0.95]],
  }));
  for (const mode of MATCH_MODES) {
    const { pairs } = await client.request(`pairs?mode=${mode}`);
    if (mode === "same_artist") {
      assert.deepEqual(pairs, []); // No connected Monbooru.
      continue;
    }
    assert.equal(pairs.length, 1, mode);
    assert.equal(pairs[0].pair_id, onlyPair);
  }
  const blind = await client.request("pairs?mode=challenger&include_validation=1&rating=explicit");
  assert.deepEqual(blind.pairs.map((pair: { pair_id: string }) => pair.pair_id), [onlyPair]);
  assert.equal((await client.request("challenger-summary")).reversals, 1);
  const { pairs } = await client.request("pairs?mode=smart&include_validation=1&count=12");
  assert.equal(pairs.length, 12);
  assert(
    pairs.every(({ left, right }: { left: ArenaItem; right: ArenaItem }) =>
      left.rating === "general" && right.rating === "general"
    ),
  );
  await assert.rejects(client.request("pairs?include_validation=true"), { status: 400 });
  Deno.writeTextFileSync(path, JSON.stringify({ validation_md5s: [item(4).md5, item(5).md5] }));
  assert.equal((await client.request("pairs?include_validation=0")).pairs.length, 4);
  Deno.writeTextFileSync(path, "{");
  await assert.rejects(client.request("pairs"), { status: 500 });
  Deno.removeSync(path);
  assert.equal((await client.request("pairs?mode=smart")).pairs.length, 6);
  await client.request("vote", {
    left_md5: item(5).md5,
    right_md5: item(6).md5,
    outcome: "draw",
    mode: "smart",
  });
  assert.equal(new ArenaStore(temp.dir).readMatches()[0].mode, "smart");
});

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
  assert.equal(vote.state.sfw, false);
  assert(vote.left.elo_after > 1540);
  assert.equal(vote.right.matches, 1);
  assert.equal(vote.match.mode, "balanced");
  assert.equal((await request("pairs")).pairs.length, 1);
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
  assert.equal(undo.state.sfw, false);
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
      assert.match(String(params.q), /inbox:true -meta:import -meta:no_import -meta:validation/);
      searched = true;
      return Promise.resolve(Response.json({
        results: [6, 5, 4, 3].map((id) => ({
          id,
          md5: item(id).md5,
          sha256: item(id).sha256,
          tags: [{ category: "rating", name: "sensitive" }, ...(id === 6 ? [{ category: "meta", name: "validation" }] : [])],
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
  const heavyJob = { busy: true };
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
      heavyJob,
    });
    try {
      await assert.rejects(client.request("bootstrap", { offline: true }), { status: 409 });
      heavyJob.busy = false;
      await assert.rejects(client.request("bootstrap", { offline: "yes" }), { status: 400 });
      assert.equal(heavyJob.busy, false);
      const starting = client.respond("bootstrap", { offline: false });
      assert.equal(heavyJob.busy, true);
      const response = await starting;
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
      assert.equal(heavyJob.busy, true);
    } finally {
      await client[Symbol.asyncDispose]();
    }
    assert(killed);
    assert.equal(heavyJob.busy, false);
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

Deno.test("Unsafe combined BT precision and derivatives never mutate the journal or checkpoint", async () => {
  using temp = temporaryStore();
  const { dir, store } = temp;
  store.upsertItems([clone(1, 1200), clone(2, 1800)]);
  store.recordVote(vote);
  store.flush();
  await using client = api(temp);
  const files = () => ["arena-items.csv", "arena-matches.csv", "arena-meta.json"]
    .map(name => Deno.readTextFileSync(join(dir, name)));
  const before = files();
  for (const options of [
    { prior_std: 1.5e-152, group_prior_std: 1.5e-152 },
    { prior_std: 1.5e-152 },
    { group_prior_std: 1.5e-152 },
  ]) {
    await assert.rejects(client.request("vote", { ...httpVote, ...options }), { status: 400 });
    await assert.rejects(client.request("undo", options), { status: 400 });
    await assert.rejects(client.request("recompute", options), { status: 400 });
    assert.deepEqual(files(), before);
    assert.equal(store.stats().active_matches, 1);
  }
  store.upsertItems([clone(1, -1e200), clone(2, 1e200)]);
  assert.throws(() => store.recordVote({ ...vote, groupPriorStd: 1e-100 }), { status: 400 });
  assert.equal(new ArenaStore(dir).stats().total_matches, 1);
});

Deno.test("Arena rejects ineffective BT precisions and persists finite scores for extreme Elo", async () => {
  using temp = temporaryStore();
  const { dir, store } = temp;
  store.upsertItems([item(1, -1e200), item(2, 1e200)]);
  await using client = api(temp);
  for (const value of [1e300, 1e-300]) {
    for (const field of ["prior_std", "group_prior_std"]) {
      await assert.rejects(client.request("vote", { ...httpVote, [field]: value }), { status: 400 });
      await assert.rejects(client.request("recompute", { [field]: value }), { status: 400 });
    }
  }
  assert.equal(store.stats().total_matches, 0);
  assert.equal(store.stats().elo_stats.std, 1e200);
  for (const mode of ["elo-replay", "bt-map"] as const) {
    store.recordVote(vote);
    store.recompute(mode);
    const [left, right] = new ArenaStore(dir).readItems();
    const expected = 10 * Math.tanh(1 / 3);
    assert(Math.abs(left.score + expected) < 1e-12);
    assert(Math.abs(right.score - expected) < 1e-12);
  }
  const extremes = [item(1, -Number.MAX_VALUE), item(2, Number.MAX_VALUE)];
  assert.equal(normalizeEloScores(extremes).std, Number.MAX_VALUE);
  assert.deepEqual(extremes.map(row => row.score), [-10 * Math.tanh(1 / 3), 10 * Math.tanh(1 / 3)]);
});

Deno.test("Orphan matches stay in the journal without blocking undo or forcing repeated checkpoints", () => {
  using temp = temporaryStore();
  const { dir, store } = temp;
  store.upsertItems([item(1), item(2), item(3)]);
  store.recordVote({ ...vote, matchId: "valid" });
  store.recordVote({ ...vote, matchId: "orphan", rightMd5: item(3).md5 });
  store.flush();
  const path = join(dir, "arena-items.csv");
  const rows = Deno.readTextFileSync(path).split("\r\n").filter(line => !line.startsWith(item(3).md5));
  Deno.writeTextFileSync(path, rows.join("\r\n"));
  const observer = new ArenaStore(dir);
  assert.equal(observer.stats().last_match?.match_id, "valid");
  assert.equal(observer.stats().active_matches, 1);
  assert.equal(observer.stats().total_matches, 2);
  const checkpoint = Deno.statSync(path).ino;
  assert.equal(new ArenaStore(dir).stats().active_matches, 1);
  assert.equal(Deno.statSync(path).ino, checkpoint);
  assert.equal(store.undoLastVote(undefined, undefined, "valid").state.can_undo, false);
  assert.deepEqual(store.readMatches().map(m => m.undone), [true, false]);
  assert.equal(new ArenaStore(dir).stats().active_matches, 0);
});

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
    const warn = console.warn, warnings: string[] = [];
    let reopened: ArenaStore;
    try {
      console.warn = (message) => warnings.push(message);
      reopened = new ArenaStore(dir);
    } finally {
      console.warn = warn;
    }
    assert.equal(warnings.length, 1);
    assert.match(warnings[0], /arena-meta\.json/);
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
  assert.equal(
    reopened.recompute("elo-replay", BT_PRIOR_STD, BT_GROUP_PRIOR_STD).state.spring_linked_items,
    0,
  );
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
  assert.equal(store.readSnapshot().priorStd, prior);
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

Deno.test("Explicit ingest can only replace existing items with overwrite enabled", async () => {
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
  const duplicate = await client.request("ingest", { items: [{ ...incoming[0], source: "manual" }] });
  assert.deepEqual(duplicate, { added: 0, updated: 0, skipped: 1, items: 2 });
  assert.deepEqual(temp.store.readItems()[0], original);
  const counts = await client.request("ingest", { items: incoming });
  assert.deepEqual(counts, { added: 1, updated: 0, skipped: 2, items: 3 });
  const [saved, preserved] = new ArenaStore(temp.dir).readItems();
  // Adding the third item changes the distribution used to normalize scores.
  assert.deepEqual(saved, { ...original, score: saved.score });
  assert.equal(preserved.phash, b.phash);
  assert.equal(preserved.label, b.label);
  assert.equal(preserved.init_elo, b.init_elo);
  assert.equal(preserved.source, b.source);
  assert.equal((await client.request("ingest", { items: incoming })).skipped, 3);
  await client.request("ingest", { items: [incoming[0]], overwrite: true });
  const [replaced] = temp.store.readItems();
  assert.equal(replaced.source, "inbox");
  assert.equal(replaced.label, null);
  assert.equal(replaced.init_elo, ELO_CENTER);
  assert.equal(replaced.phash, incoming[0].phash);
});

Deno.test("Manual ingest in SFW requires verified general images and protects existing ratings", async () => {
  using temp = temporaryStore();
  const hidden = { ...item(1), rating: "explicit" as const };
  temp.store.upsertItems([hidden, item(2)]);
  const original = temp.store.readItems();
  const source = new Monbooru({ ...DEFAULT_SOURCE, token: "test" }, ["default"]);
  const calls: string[] = [];
  source.open = (path) => {
    calls.push(path);
    const id = Number(path.split("/")[1]);
    return Promise.resolve(Response.json({
      id: String(id),
      md5: item(id === 4 ? 1 : id).md5,
      rating: id === 3 ? "explicit" : "general",
    }));
  };
  await using client = api(temp, { isSfw: () => true, getMonbooru: () => source });
  assert.equal((await client.request("ingest", { items: [item(1)] })).skipped, 1);
  for (const body of [
    { items: [item(1)], overwrite: true },
    { items: [{ ...item(2), rating: "explicit" }], overwrite: true },
    { items: [item(3)] },
    { items: [item(4)] },
  ]) {
    await assert.rejects(client.request("ingest", body), { status: 403 });
    assert.deepEqual(temp.store.readItems(), original);
  }
  assert.deepEqual(calls, ["images/3", "images/4"]);
  assert.equal((await client.request("ingest", { items: [{ ...item(5), rating: null }] })).added, 1);
  assert.equal(temp.store.ratingByMd5(item(5).md5), "general");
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
  assert.equal(first.left.delta_score, 10 * Math.tanh(24 / 450));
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
  for (const mode of MATCH_MODES) {
    const options = { mode, artistsByMd5: testArtists, challengerScores: comparison([1, 3], [2, 2], [3, 1]) };
    for (let distance = 0; distance <= 10; distance++) {
      const phash = ((1n << BigInt(distance)) - 1n).toString(16).padStart(16, "0");
      const b = { ...item(2), phash };
      assert.equal(phashDistance(a.phash, phash), distance);
      const close = distance <= PHASH_GROUP_MAX_BITS;
      assert.equal(selectPairs([a, b], [], options).length, Number(mode === "variants" ? close : !close));
    }
    const b = { ...item(2), phash: "0000000000000001" }, c = item(3);
    const single = ["variants", "placement", "gauntlet", "redemption"].includes(mode);
    assert.equal(selectPairs([a, b, c], [], options).length, single ? 1 : 2, mode);
    const failed = mode === "variants" ? a : c;
    assert.deepEqual(selectPairs([a, b, c], [], { ...options, exclude_md5: new Set([failed.md5]) }), []);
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
    assert.equal(first.state.pending_bt_matches, 0);
    assert.deepEqual(await request("vote", { ...httpVote, match_id: "tab-a" }), first);
    const second = await request("vote", { ...httpVote, match_id: "tab-b", outcome: "right" });
    assert.equal(second.state.today_matches, 2);
    assert.equal(second.state.rating_mode, "elo-replay");
    assert.equal(second.state.pending_bt_matches, 1);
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

Deno.test("Arena SFW guards every vote mode, retries, undo and nested state after a rating changes", async () => {
  using temp = temporaryStore();
  const { store, dir } = temp;
  store.upsertItems([item(1), item(2), item(3), { ...item(4), rating: "unknown" }]);
  const visible = { ...httpVote, match_id: "visible" };
  const hidden = { ...httpVote, right_md5: item(3).md5, match_id: "hidden" };
  await using client = api(temp, { isSfw: () => true });
  await client.request("vote", visible);
  await client.request("vote", hidden);
  new ArenaStore(dir).upsertItems([{ ...item(3), rating: "explicit" }]);
  const journal = join(dir, "arena-matches.csv"), before = Deno.readTextFileSync(journal);
  await assert.rejects(client.request("undo", { expected_match_id: "hidden" }), { status: 403 });
  for (const mode of MATCH_MODES) {
    await assert.rejects(client.request("vote", { ...hidden, mode }), { status: 403 });
    await assert.rejects(client.request("vote", { ...hidden, mode, match_id: "visible" }), { status: 403 });
    await assert.rejects(client.request("vote", { ...httpVote, mode, left_md5: item(4).md5 }), { status: 403 });
  }
  await assert.rejects(client.request("undo", {}), { status: 403 });
  assert.equal(Deno.readTextFileSync(journal), before);
  const checkHidden = (state: { last_match: ArenaMatch | null; can_undo: boolean; sfw: boolean }) => {
    assert.equal(state.sfw, true);
    assert.equal(state.last_match, null);
    assert.equal(state.can_undo, false);
  };
  checkHidden(await client.request("state"));
  checkHidden((await client.request("vote", visible)).state);
  checkHidden((await client.request("recompute", {})).state);
  const next = await client.request("vote", httpVote);
  assert.equal(next.state.last_match.match_id, next.match.match_id);
  checkHidden((await client.request("undo", { expected_match_id: next.match.match_id })).state);
  assert.equal(store.stats().last_match?.match_id, "hidden");
});

Deno.test("Arena ingestion rejects contradictory ratings before scoring or persisting any item", async () => {
  using temp = temporaryStore();
  let scored = false;
  await using client = api(temp, { scoreBootstrap: () => {
    scored = true;
    return Promise.resolve({});
  } });
  const general = { category: "rating", name: "general" }, explicit = { ...general, name: "explicit" };
  for (const evidence of [
    { rating: "general", tags: [explicit] },
    { rating: "explicit", tags: [general] },
    { rating: null, tags: [general, explicit] },
    { rating: null, tags: [explicit, general] },
  ]) {
    await assert.rejects(client.request("ingest", { items: [item(1), { ...item(2), ...evidence }] }), { status: 400 });
  }
  await assert.rejects(client.request("ingest", { items: [{ ...item(2), rating: "explicit" }, item(2)] }), { status: 400 });
  assert.equal(scored, false);
  assert.equal(temp.store.stats().items_count, 0);
});

Deno.test("Arena normalizes rating evidence and rejects duplicate stored MD5s", async () => {
  using temp = temporaryStore();
  await using client = api(temp);
  const row = { ...item(10), rating: " GENERAL ", tags: [{ category: "rating", name: " General " }] };
  await client.request("ingest", { items: [row] });
  assert.equal(temp.store.ratingByMd5(row.md5), "general");
  const path = join(temp.dir, "arena-items.csv");
  const [header, line] = Deno.readTextFileSync(path).trimEnd().split(/\r?\n/);
  const general = line.replace(",general,", ", GENERAL ,");
  const sameRating = line.replace(row.md5, row.md5.toUpperCase());
  const explicit = line.replace(row.md5, row.md5.toUpperCase()).replace(",general,", ", EXPLICIT ,");
  Deno.writeTextFileSync(path, [header, general, ""].join("\n"));
  assert.equal(temp.store.ratingByMd5(row.md5), "general");
  for (const rows of [[general, explicit], [explicit, general], [general, sameRating]]) {
    const contents = [header, ...rows, ""].join("\n");
    Deno.writeTextFileSync(path, contents);
    assert.throws(() => temp.store.ratingByMd5(row.md5), { status: 500 });
    assert.throws(() => new ArenaStore(temp.dir), { status: 500 });
    assert.equal(Deno.readTextFileSync(path), contents);
  }
  Deno.writeTextFileSync(path, [header, general, ""].join("\n"));
});

Deno.test("Inbox ingestion rechecks SFW after scanning and scoring, including a round trip", async () => {
  using temp = temporaryStore();
  const source = new Monbooru(DEFAULT_SOURCE, ["streaming"]);
  const sfw = new SfwState(temp.dir);
  let roundTrip = false;
  source.scan = async function* (gallery) {
    yield { id: 1, gallery, md5: item(1).md5, rating: "explicit" };
    sfw.set(true);
  };
  await using client = api(temp, {
    getMonbooru: () => source,
    isSfw: () => sfw.enabled(),
    scoreBootstrap: () => {
      if (roundTrip) sfw.set(false);
      return Promise.resolve({});
    },
  });
  routerSfw.set(client.router, sfw);
  for (roundTrip of [false, true]) {
    sfw.set(false);
    await assert.rejects(client.request("ingest", { from: "inbox" }), { status: 403 });
    assert.equal(temp.store.stats().items_count, 0);
  }
});

Deno.test("SFW rechecks the indexed rating after an Arena image download without scanning items", async () => {
  using temp = temporaryStore();
  const row = item(1);
  temp.store.upsertItems([row]);
  temp.store.readItems = () => assert.fail("Image requests must not copy the full Arena");
  const source = new Monbooru(DEFAULT_SOURCE, ["default"]);
  source.open = (path) => {
    if (path === "images/1") return Promise.resolve(Response.json({ ...row, id: "1" }));
    temp.store.upsertItems([{ ...row, rating: "explicit" }]);
    return Promise.resolve(new Response("bytes", { headers: { "Content-Type": "image/jpeg" } }));
  };
  await using client = api(temp, { isSfw: () => true, getMonbooru: () => source });
  await assert.rejects(client.respond(`image?gallery=default&image_id=1&md5=${row.md5}`), { status: 403 });
});

Deno.test("global SFW overrides Arena filters, restricts inbox and checks stored and live image ratings", async () => {
  using temp = temporaryStore();
  temp.store.upsertItems([item(1), item(2), { ...item(3), rating: "explicit" }, {
    ...item(4),
    rating: "unknown",
  }]);
  const source = new Monbooru({ ...DEFAULT_SOURCE, token: "test-token" }, ["default", "streaming"]);
  source.scan = async function* (gallery, query) {
    assert.equal(gallery, "streaming");
    assert.match(query, /rating:general/);
    for (const [id, name] of [[7, "sensitive"], [6, ""], [5, "general"]] as const) {
      yield { id, gallery, md5: item(id).md5, sha256: item(id).sha256, tags: [{ category: "rating", name }] };
    }
  };
  source.open = (path, gallery) => {
    const [, id, asset] = path.split("/");
    assert(["1", "2"].includes(id), "hidden stored items must not reach Monbooru");
    if (asset) {
      assert.equal(id, "1");
      return Promise.resolve(new Response("bytes", { headers: { "Content-Type": "image/jpeg" } }));
    }
    return Promise.resolve(Response.json({
      id,
      gallery,
      md5: item(Number(id)).md5,
      rating: "general",
      tags: [{ category: "rating", name: id === "1" ? "general" : "explicit" }],
    }));
  };
  let sfw = false;
  await using client = api(temp, { isSfw: () => sfw, getMonbooru: () => source });
  assert.equal((await client.request("leaderboard")).total, 4);
  sfw = true;
  assert.equal((await client.request("state")).sfw, true);
  for (const rating of ["all", "explicit", "unknown"]) {
    const { pairs } = await client.request("pairs?rating=" + rating);
    assert.equal(pairs.length, 1);
    assert.deepEqual([pairs[0].left.image_id, pairs[0].right.image_id].sort(), ["1", "2"]);
    const board = await client.request("leaderboard?rating=" + rating);
    assert.equal(board.total, 2);
    assert.deepEqual(board.items.map((row: ArenaItem) => row.rating), ["general", "general"]);
  }
  for (const kind of ["thumb", "original"]) {
    const get = (id: number) =>
      client.respond(`image?gallery=default&image_id=${id}&md5=${item(id).md5}&kind=${kind}`);
    for (const id of [2, 3, 4]) await assert.rejects(get(id), { status: 403 });
    assert.equal(await (await get(1)).text(), "bytes");
  }
  assert.equal((await client.request("ingest", { from: "inbox" })).added, 1);
  assert.deepEqual(temp.store.leaderboard({ source: "inbox" }).items.map((row) => row.image_id), ["5"]);
  const metadata = source.open;
  source.open = (path, gallery) => {
    if (path === "images/2") return metadata(path, gallery);
    sfw = true;
    return Promise.resolve(new Response("bytes", { headers: { "Content-Type": "image/jpeg" } }));
  };
  for (const kind of ["thumb", "original"]) {
    sfw = false;
    await assert.rejects(client.respond(`image?gallery=default&image_id=2&md5=${item(2).md5}&kind=${kind}`), {
      status: 403,
    });
  }
});

Deno.test("Arena retries skipped train_import tags and caches newly added and existing tags", async () => {
  using temp = temporaryStore();
  const [a, b] = [item(1), item(2)];
  temp.store.upsertItems([a, b]);
  const source = new Monbooru({ ...DEFAULT_SOURCE, token: "test" }, ["default"]);
  const calls: string[] = [];
  source.open = (path) => {
    calls.push(path);
    if (path === "images/1") return Promise.resolve(Response.json({ md5: a.md5, is_missing: calls.length === 1 }));
    if (path === "images/2") {
      return Promise.resolve(Response.json({ md5: b.md5, tags: [{ category: "meta", name: "train_import" }] }));
    }
    return Promise.resolve(Response.json({}));
  };
  await using client = api(temp, { getMonbooru: () => source });
  const vote = () => client.request("vote", { left_md5: a.md5, right_md5: b.md5, outcome: "draw" });
  assert.equal((await vote()).train_import_tagged, undefined);
  assert.deepEqual((await vote()).train_import_tagged, [a.md5]);
  assert.equal((await vote()).train_import_tagged, undefined);
  assert.deepEqual(calls, ["images/1", "images/2", "images/1", "images/1/tags"]);
});

Deno.test("Arena Monbooru query filters pairs, promotes external default items on vote and tags meta:train_import", async () => {
  using temp = temporaryStore();
  temp.store.upsertItems([item(1), item(2), item(3)]);
  const source = new Monbooru({ ...DEFAULT_SOURCE, token: "test" }, ["default", "streaming"]);
  let scans = 0;
  const rowsById = new Map([
    ["1", { id: "1", gallery: "default", md5: item(1).md5, sha256: item(1).sha256, tags: [{ category: "rating", name: "general" }, { category: "meta", name: "import" }] }],
    ["10", { id: "10", gallery: "default", md5: item(10).md5, sha256: item(10).sha256, tags: [{ category: "rating", name: "general" }] }],
    ["11", { id: "11", gallery: "default", md5: item(11).md5, sha256: item(11).sha256, tags: [{ category: "rating", name: "explicit" }, { category: "meta", name: "import" }] }],
    ["12", { id: "12", gallery: "default", md5: item(12).md5, sha256: item(12).sha256, tags: [{ category: "rating", name: "general" }, { category: "meta", name: "validation" }] }],
  ]);
  const tagPosts: { path: string; gallery: string; tags: string[] }[] = [];
  source.scan = async function* (gallery, query) {
    scans++;
    if (query.includes("artist:empty")) return;
    if (gallery === "default") {
      for (const row of rowsById.values()) yield row;
    }
  };
  source.open = (path, gallery, _params, options) => {
    if (options?.method === "POST" && path.endsWith("/tags")) {
      const body = JSON.parse(String(options.body));
      tagPosts.push({ path, gallery, tags: body.tags });
      return Promise.resolve(Response.json({ tags: body.tags.map((t: string) => ({ category: "meta", name: t.split(":")[1] })) }));
    }
    const id = path.split("/")[1];
    return Promise.resolve(Response.json(rowsById.get(id) ?? {}));
  };
  let sfw = false;
  await using client = api(temp, {
    isSfw: () => sfw,
    getMonbooru: () => source,
    scoreBootstrap: (rows) => Promise.resolve(Object.fromEntries(rows.map((r, i) => [r.md5, 1520 + i * 10]))),
  });

  // Empty query match never falls back to the unfiltered Arena pool.
  assert.equal((await client.request("pairs?query=artist:empty")).pairs.length, 0);

  // Without ingest_default, only existing Arena item #1 matches, so no pair can be formed and nothing is added.
  const before = await client.request("pairs?query=artist:foo");
  assert.equal(before.pairs.length, 0);
  assert.equal(temp.store.readItems().length, 3);
  const scansAfterFirst = scans;
  assert.equal((await client.request("pairs?query=artist:foo")).pairs.length, 0);
  assert.equal(scans, scansAfterFirst);

  // Enabling ingest_default yields pairs with external #10 and #11 (skipping #12 validation), WITHOUT bloating arena-items yet.
  const pulled = await client.request("pairs?query=artist:foo&ingest_default=1&count=2");
  assert.equal(pulled.pairs.length, 2);
  assert.equal(temp.store.readItems().length, 3);
  assert.equal(tagPosts.length, 0);

  const vote = { left_md5: item(10).md5, right_md5: item(11).md5, outcome: "left" };
  await client.request("vote", {
    left_md5: item(1).md5, right_md5: item(2).md5, outcome: "left", match_id: "existing",
  });
  for (const [invalid, status] of [
    [{ ...vote, right_md5: vote.left_md5 }, 400],
    [{ ...vote, right_md5: item(999).md5 }, 404],
    [{ ...vote, match_id: "invalid id" }, 400],
    [{ ...vote, match_id: "existing" }, 409],
    [{ ...vote, outcome: "wrong" }, 400],
    [{ ...vote, prior_std: 1e-150 }, 400],
  ] as const) {
    await assert.rejects(client.request("vote", invalid), { status });
    assert.equal(temp.store.readItems().length, 3);
    assert.equal(temp.store.readMatches().length, 1);
    assert.equal(tagPosts.length, 0);
  }

  // Voting on a pair with external untagged #10 and labelled #11 promotes BOTH into the Arena pool
  // and adds meta:train_import ONLY to untagged #10 (not already-labelled #11).
  const voted = await client.request("vote", {
    left_md5: item(10).md5,
    right_md5: item(11).md5,
    outcome: "left",
    mode: "mixed",
  });
  assert.equal(voted.pool_added, 2);
  assert.equal(voted.state.items_count, 5);
  assert.deepEqual(voted.train_import_tagged, [item(10).md5]);
  assert.deepEqual(tagPosts, [{ path: "images/10/tags", gallery: "default", tags: ["meta:train_import"] }]);
  const stored = new Map(temp.store.readItems().map((row) => [row.image_id, row]));
  assert.equal(stored.get("10")?.source, "manual");
  assert.equal(stored.get("10")?.label, null);
  assert.equal(stored.get("11")?.label, 1);
  assert.equal(stored.has("12"), false);

  // A second vote involving #10 does NOT re-POST meta:train_import.
  await client.request("vote", { left_md5: item(10).md5, right_md5: item(1).md5, outcome: "right", mode: "mixed" });
  assert.equal(tagPosts.length, 1);

  // Leaderboard shows only items actually in the Arena pool matching monbooru_query (plus local q filter).
  const board = await client.request("leaderboard?monbooru_query=artist:foo");
  assert.deepEqual(board.items.map((row: ArenaItem) => row.image_id).sort(), ["1", "10", "11"]);
  const narrowed = await client.request("leaderboard?monbooru_query=artist:foo&q=11");
  assert.deepEqual(narrowed.items.map((row: ArenaItem) => row.image_id), ["11"]);

  // Global SFW hides explicit #11 even when querying.
  sfw = true;
  const sfwBoard = await client.request("leaderboard?monbooru_query=artist:foo");
  assert.deepEqual(sfwBoard.items.map((row: ArenaItem) => row.image_id).sort(), ["1", "10"]);

  // Explicit POST /api/arena/ingest { from: "default" } also ingests external no_import images without meta:streaming.
  sfw = false;
  source.scan = async function* (gallery) {
    assert.equal(gallery, "default");
    yield {
      id: "13", gallery, md5: item(13).md5, sha256: item(13).sha256,
      tags: [{ category: "rating", name: "general" }, { category: "meta", name: "no_import" }],
    };
  };
  const direct = await client.request("ingest", { from: "default", query: "tag:new", limit: 10 });
  assert.equal(direct.added, 1);
  assert.equal(temp.store.readItems().find((row) => row.image_id === "13")?.label, 0);
});

Deno.test("Arena validation exclusion follows pHash neighbors through temporary default items", async () => {
  using temp = temporaryStore();
  temp.store.upsertItems([clone(1), item(4)]);
  Deno.writeTextFileSync(join(temp.dir, "arena-validation.json"), JSON.stringify({
    validation_md5s: [item(1).md5],
  }));
  const source = new Monbooru({ ...DEFAULT_SOURCE, token: "test" }, ["default", "streaming"]);
  source.scan = async function* (gallery) {
    if (gallery !== "default") return;
    for (const row of [clone(1), clone(2), clone(3), item(4)]) {
      yield { ...row, id: row.image_id };
    }
  };
  await using client = api(temp, { getMonbooru: () => source });
  const path = "pairs?query=artist:foo&ingest_default=1&mode=random";
  assert.deepEqual((await client.request(path)).pairs, []);
  const { pairs } = await client.request(path + "&include_validation=1");
  assert(pairs.some(({ pair_id }: { pair_id: string }) => pair_id === `${item(3).md5}:${item(4).md5}`));
  assert.equal(temp.store.readItems().length, 2);
});

Deno.test("Arena chains reject SFW changes while awaiting scores, including a round trip", async () => {
  using temp = temporaryStore();
  const sfw = new SfwState(temp.dir);
  temp.store.upsertItems([item(1), { ...item(2), rating: "explicit" }, item(3)]);
  temp.store.recordVote({ leftMd5: item(1).md5, rightMd5: item(2).md5, outcome: "left", mode: "mixed" });
  temp.store.recordVote({ leftMd5: item(1).md5, rightMd5: item(3).md5, outcome: "left", mode: "mixed" });
  let blocked = Promise.withResolvers<Map<string, number>>();
  await using client = api(temp, { getModelScores: () => blocked.promise });
  routerSfw.set(client.router, sfw);
  for (const path of ["chains", `chain/${item(1).md5}`, `chain?id=${item(1).md5}`]) {
    for (const roundTrip of [false, true]) {
      sfw.set(false);
      blocked = Promise.withResolvers();
      const request = client.request(path);
      sfw.set(true);
      if (roundTrip) sfw.set(false);
      blocked.resolve(new Map());
      await assert.rejects(request, { status: 403 });
    }
  }
  sfw.set(true);
  const detail = await client.request(`chain/${item(1).md5}`);
  assert.deepEqual(detail.nodes.map((row: ArenaItem) => row.md5), [item(1).md5, item(3).md5]);
});

Deno.test("Arena ranks model conflicts before pagination and includes predictions in both chain views", async () => {
  using temp = temporaryStore();
  const { store } = temp;
  store.upsertItems([item(1), item(2), item(3, 1300), item(4), item(5, 2000), item(6)]);
  store.recordVote({ leftMd5: item(1).md5, rightMd5: item(2).md5, outcome: "left", mode: "top" });
  store.recordVote({ leftMd5: item(3).md5, rightMd5: item(4).md5, outcome: "draw", mode: "bridge" });
  const scores = new Map(store.readItems().map((row) => [row.md5, row.score]));
  scores.set(item(3).md5, 8);
  scores.set(item(6).md5, -2);
  scores.delete(item(4).md5);
  let calls = 0;
  await using client = api(temp, {
    getModelScores: () => {
      calls++;
      return Promise.resolve(scores);
    },
  });
  const first = await client.request("leaderboard?sort=conflict_desc&limit=1");
  assert.equal(first.total, 5);
  assert.equal(first.items.length, 1);
  assert.equal(first.items[0].image_id, "3");
  assert.equal(first.items[0].model_score, 8);
  // Equal gaps put played images first, then higher Elo.
  const rest = await client.request("leaderboard?sort=conflict_desc&offset=1&limit=4");
  assert.deepEqual(rest.items.map((row: ArenaItem) => row.image_id), ["6", "1", "2", "5"]);
  assert.equal(rest.items[0].rank, 2);
  assert.equal((await client.request("leaderboard?sort=conflict_desc&played_only=1")).total, 3);
  const board = await client.request("leaderboard?sort=elo_desc");
  const { chains } = await client.request("chains?q=3");
  const detail = await client.request(`chain?id=${chains[0].id}`);
  for (const cards of [board.items, chains[0].preview_items, detail.nodes]) {
    assert.equal(cards.find((row: ArenaItem) => row.image_id === "3").model_score, 8);
    assert.equal(cards.find((row: ArenaItem) => row.image_id === "4").model_score, null);
  }
  assert.equal(calls, 6);
});

Deno.test("Arena still serves cards when model scores are unavailable", async () => {
  using temp = temporaryStore();
  temp.store.upsertItems([item(1), item(2)]);
  await using client = api(temp, { getModelScores: () => Promise.reject(new Error("offline")) });
  assert.equal((await client.request("leaderboard")).items[0].model_score, null);
  assert.equal((await client.request("leaderboard?sort=conflict_desc")).total, 0);
});

Deno.test("Arena chains API groups match components, filters, expands details, and enforces SFW", async () => {
  using temp = temporaryStore();
  let sfw = false;
  const rows = [
    { ...item(1, 1800), rating: "general" as const },
    { ...item(2, 1600), rating: "general" as const },
    { ...item(3, 1400), rating: "explicit" as const },
    { ...item(4, 1550), rating: "general" as const },
    { ...item(5, 1450), rating: "general" as const },
    { ...item(6, 1500), rating: "general" as const }, // Unplayed singleton — must not form a chain.
  ];
  temp.store.upsertItems(rows);
  // Component A: 1-2-3 with a cycle (3 nodes, 3 matches -> 1 cycle)
  temp.store.recordVote({ leftMd5: rows[0].md5, rightMd5: rows[1].md5, outcome: "left", mode: "mixed" });
  temp.store.recordVote({ leftMd5: rows[1].md5, rightMd5: rows[2].md5, outcome: "left", mode: "mixed" });
  temp.store.recordVote({ leftMd5: rows[0].md5, rightMd5: rows[2].md5, outcome: "left", mode: "mixed" });
  // Component B: 4-5 (2 nodes, 1 match -> tree, 0 cycles)
  temp.store.recordVote({ leftMd5: rows[3].md5, rightMd5: rows[4].md5, outcome: "draw", mode: "random" });
  // Undone match linking A and B must be ignored.
  temp.store.recordVote({ leftMd5: rows[1].md5, rightMd5: rows[3].md5, outcome: "left", mode: "smart" });
  temp.store.undoLastVote("bt-map");

  await using client = api(temp, { isSfw: () => sfw });
  const all = await client.request("chains?sort=size_desc");
  assert.equal(all.summary.total_chains, 2);
  assert.equal(all.summary.total_nodes, 5);
  assert.equal(all.summary.total_matches, 4);
  assert.equal(all.summary.largest_size, 3);
  assert.equal(all.summary.chains_ge_3, 1);
  assert.equal(all.summary.isolated_pairs, 1);
  assert.equal(all.summary.cycles, 1);
  assert.equal(all.summary.chains_with_cycles, 1);
  assert.deepEqual(all.chains.map((c: { size: number; cycles: number }) => [c.size, c.cycles]), [[3, 1], [2, 0]]);

  const largeOnly = await client.request("chains?min_size=3");
  assert.equal(largeOnly.total, 1);
  assert.equal(largeOnly.chains[0].size, 3);

  const page = await client.request("chains?limit=1&offset=1");
  assert.equal(page.chains[0].cycles, 0);
  assert.deepEqual(page.summary, all.summary);

  const search = await client.request("chains?q=5");
  assert.equal(search.total, 1);
  assert.equal(search.chains[0].size, 2);
  assert.deepEqual(search.chains[0].matched_md5s, [rows[4].md5]);

  const detail = await client.request(`chain/${all.chains[0].id}`);
  assert.equal(detail.size, 3);
  assert.equal(detail.matches_count, 3);
  assert.equal(detail.edges.length, 3);
  assert.deepEqual(detail.nodes.map((n: { image_id: string }) => n.image_id), ["1", "2", "3"]);

  // In SFW mode, explicit #3 and its two edges are stripped completely from both list and detail.
  sfw = true;
  const sfwChains = await client.request("chains");
  assert.equal(sfwChains.summary.total_chains, 2);
  assert.equal(sfwChains.summary.total_nodes, 4);
  assert.equal(sfwChains.summary.total_matches, 2);
  assert.equal(sfwChains.summary.cycles, 0);
  assert.equal(sfwChains.summary.chains_with_cycles, 0);
  assert.deepEqual(sfwChains.chains.map((c: { size: number }) => c.size), [2, 2]);
  const sfwDetail = await client.request(`chain?id=${rows[0].md5}`);
  assert.deepEqual(sfwDetail.nodes.map((n: { image_id: string }) => n.image_id), ["1", "2"]);
  assert.equal(sfwDetail.edges.length, 1);
  await assert.rejects(client.request(`chain?id=${rows[2].md5}`), { status: 404 });
});

Deno.test("buildRuntimeElo averages ties at both empirical quantile boundaries", () => {
  const played = [1300, 1500, 1700].map((elo, i) => ({ ...item(i + 1, elo), matches: 2 }));
  const newcomer = item(4);
  for (const [values, z, expected] of [[[1, 1, 3], 1, 1400], [[1, 3, 3], 3, 1600]] as const) {
    const scores = new Map(played.map((row, i) => [row.md5, values[i]]));
    scores.set(newcomer.md5, z);
    assert.equal(buildRuntimeElo([...played, newcomer], scores)(newcomer), expected);
  }
});

Deno.test("buildRuntimeElo maps unplayed items monotonically onto played Elo without altering played items", () => {
  const played = [1300, 1400, 1500, 1600, 1700].map((elo, i) => ({
    ...item(i + 1, ELO_CENTER),
    elo,
    matches: 3,
  }));
  const highNewcomer = item(10, ELO_CENTER);
  const lowNewcomer = item(11, ELO_CENTER);
  const midNewcomer = item(12, ELO_CENTER);
  const springLinked = { ...item(13, ELO_CENTER), elo: 1620, matches: 0 };
  const all = [...played, highNewcomer, lowNewcomer, midNewcomer, springLinked];

  const scores = new Map<string, number>([
    [played[0].md5, -4],
    [played[1].md5, -2],
    [played[2].md5, 0],
    [played[3].md5, 2],
    [played[4].md5, 4],
    [highNewcomer.md5, 9],
    [lowNewcomer.md5, -9],
    [midNewcomer.md5, 1],
    [springLinked.md5, -5],
  ]);
  const runtime = buildRuntimeElo(all, scores);
  // Played items and spring-linked siblings keep their stored Elo.
  for (const row of played) assert.equal(runtime(row), row.elo);
  assert.equal(runtime(springLinked), 1620);
  // Unplayed items clamp inside played Elo range and interpolate linearly by quantile.
  assert.equal(runtime(highNewcomer), 1700);
  assert.equal(runtime(lowNewcomer), 1300);
  assert.equal(runtime(midNewcomer), 1550);

  // Strictly positive affine rescaling of Z produces identical runtime Elo (scale-invariant).
  const rescaled = new Map([...scores].map(([k, v]) => [k, v * 3.5 + 11.2]));
  const runtimeRescaled = buildRuntimeElo(all, rescaled);
  for (const row of all) assert.equal(Math.round(runtimeRescaled(row) * 1e9), Math.round(runtime(row) * 1e9));
});

Deno.test("placement and top use runtime Z for unplayed items while keeping topTier played", () => {
  const played = Array.from({ length: 20 }, (_, i) => ({
    ...item(i + 1, ELO_CENTER),
    elo: 1300 + i * 25,
    matches: 4,
  }));
  const newcomer = item(100, ELO_CENTER);
  const pool = [...played, newcomer];
  const modelScores = new Map<string, number>(
    played.map((row, i) => [row.md5, -5 + i * 0.5]),
  );
  modelScores.set(newcomer.md5, 8.0); // Top-percentile Z despite flat elo = 1500.

  // Placement first anchor (offset 0) should land near top played Elo (~1775), not 1500.
  const placementPairs = selectPairs(pool, [], {
    mode: "placement",
    focusMd5: newcomer.md5,
    count: 7,
    rng: () => 0.4,
    modelScores,
  });
  assert.equal(placementPairs.length, 7);
  const firstAnchor = placementPairs[0].left.md5 === newcomer.md5 ? placementPairs[0].right : placementPairs[0].left;
  assert(firstAnchor.elo >= 1700, `expected high-Elo first anchor for high-Z newcomer, got ${firstAnchor.elo}`);

  // In top mode, when rng < 0.72 (defender-vs-defender), unplayed newcomer stays out of topTier.
  const topPairs = selectPairs(pool, [], { mode: "top", count: 8, rng: () => 0.1, modelScores });
  assert.equal(topPairs.length, 8);
  assert(topPairs.every((p) => p.left.matches > 0 && p.right.matches > 0));
});

Deno.test("POST /api/arena/recompute supports reset_init_elo to recompute purely from matches", async () => {
  using temp = temporaryStore();
  const { store } = temp;
  const a = item(1, 1850);
  const b = item(2, 1200);
  const unplayed = item(3, 1950);
  store.upsertItems([a, b, unplayed]);
  // b beats a despite starting with a much lower bootstrap prior.
  store.recordVote({ leftMd5: a.md5, rightMd5: b.md5, outcome: "right", mode: "mixed", ratingMode: "bt-map" });
  store.flush();
  // Before reset, unplayed still carries its stale bootstrap prior (1950).
  assert.equal(store.itemByMd5(unplayed.md5)!.init_elo, 1950);
  assert.equal(store.itemByMd5(unplayed.md5)!.elo, 1950);

  await using client = api(temp);
  await assert.rejects(
    client.request("recompute", { reset_init_elo: "yes" }),
    { status: 400 },
  );
  const res = await client.request("recompute", {
    rating_mode: "bt-map",
    reset_init_elo: true,
  });
  assert.equal(res.mode, "bt-map");
  const after = new Map(store.readItems().map((row) => [row.md5, row]));
  for (const row of after.values()) assert.equal(row.init_elo, ELO_CENTER);
  assert.equal(after.get(unplayed.md5)!.elo, ELO_CENTER);
  assert(after.get(b.md5)!.elo > ELO_CENTER);
  assert(after.get(a.md5)!.elo < ELO_CENTER);
  assert.equal(Math.round((after.get(a.md5)!.elo + after.get(b.md5)!.elo) * 1e6), Math.round(2 * ELO_CENTER * 1e6));
});
