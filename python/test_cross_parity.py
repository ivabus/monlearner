"""Cross-language arena tests. Run from the repo root with Deno on PATH."""

import json
import random
import subprocess
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

if __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from arena_data import (
    ARENA_ITEMS_FILENAME, ARENA_MATCHES_FILENAME, MATCH_MODES, ArenaItem, ArenaMatch,
    read_arena_snapshot, recompute_arena_ratings, write_arena_items, write_arena_matches,
)


def deno_eval(script, payload):
    source = """
        import { ArenaStore, recomputeArenaRatings } from "./web/server/arena-storage.ts";
        const input = await new Response(Deno.stdin.readable).json();
    """ + script
    result = subprocess.run(
        ["deno", "eval", "--no-lock", source], cwd=Path(__file__).resolve().parents[1],
        input=json.dumps(payload, allow_nan=False), text=True, capture_output=True, timeout=60,
    )
    if result.returncode:
        raise AssertionError(f"deno eval failed ({result.returncode})\n{result.stderr}")
    return json.loads(result.stdout)


def snapshot(items, matches):
    # Deno keeps 64-bit image IDs as decimal strings, including in the journal.
    return {
        "items": [dict(vars(i), image_id=str(i.image_id)) for i in items],
        "matches": [dict(vars(m), left_image_id=str(m.left_image_id), right_image_id=str(m.right_image_id))
                    for m in matches],
    }


def deno_ratings(graphs, mode, **options):
    # Batch graphs over stdin to avoid both per-graph startup and argv size limits.
    return deno_eval("""
        console.log(JSON.stringify(input.graphs.map(({ items, matches }) => {
            const result = recomputeArenaRatings(
                items, matches, input.mode, input.prior_std, input.group_prior_std, input.variant_pairs,
                input.variant_groups, input.dismissed_pairs,
            );
            return { items, ...result };
        })));
    """, {"mode": mode, "graphs": [snapshot(*graph) for graph in graphs], **options})


def item(i, prior=1500.0, offset=0.0):
    return ArenaItem(f"{i:032x}", i, "streaming" if i % 2 else "default",
                     init_elo=prior, elo=prior + offset)


def match(key, left, right, outcome, timestamp="2026-01-01T00:00:00.000Z", *, undone=False):
    return ArenaMatch(str(key), timestamp, left.md5, right.md5, left.image_id, right.image_id,
                      left.gallery, right.gallery, outcome, undone=undone)


def random_graph(rng, size):
    items = [item(i, rng.uniform(1100, 1900), rng.uniform(-500, 500)) for i in range(1, size + 1)]
    # Some partitions are singletons. Undone votes can span partitions.
    cuts = sorted(rng.sample(range(1, size), rng.randint(0, min(4, size - 2))))
    groups = [items[a:b] for a, b in zip([0, *cuts], [*cuts, size]) if b - a >= 2]
    matches = []
    for i in range(rng.randint(size, 6 * size)):
        undone = rng.random() < 0.15
        left, right = rng.sample(items if undone else rng.choice(groups), 2)
        matches.append(match(i, left, right, rng.choice(("left", "right", "draw")), undone=undone))
    return items, matches


def random_phash_graph(rng):
    base = rng.getrandbits(64)
    # Disjoint bit flips make each hop a neighbour, but keep the endpoints 12–18 bits apart.
    bits = rng.sample(range(64), 18)
    middle = base ^ sum(1 << bit for bit in bits[:rng.randint(6, 9)])
    end = middle ^ sum(1 << bit for bit in bits[9:9 + rng.randint(6, 9)])
    clones = base ^ 0xAAAAAAAAAAAAAAAA
    idle = base ^ 0xFFFFFFFFFFFFFFFF
    hashes = [base, middle, end, idle, idle ^ 1] + [clones] * rng.randint(3, 10)
    items = [replace(item(i, rng.uniform(1100, 1900), rng.uniform(-500, 500)), phash=f"{h:016x}")
             for i, h in enumerate(hashes, 1)]
    a, bridge, c, idle_a, _, winner, loser, *unplayed = items
    start = len(items) + 1
    opponents = [item(i, rng.uniform(1100, 1900), rng.uniform(-500, 500))
                 for i in range(start, start + rng.randint(2, 30))]
    split = rng.randrange(1, len(opponents))
    first, second = opponents[:split], opponents[split:]
    # Only undone votes touch the bridge, the idle group or both partitions.
    matches = [
        match("a", a, first[0], "left"),
        match("win", winner, second[0], "left"),
        match("loss", loser, second[0], "right"),
        match("undone", bridge, idle_a, "draw", undone=True),
        match("cross", first[0], unplayed[0], "left", undone=True),
    ]
    first.append(a)
    if rng.random() < 0.5:
        first.append(c)
        matches.append(match("c", c, first[0], "right"))
    second.extend([winner, loser])
    for i in range(rng.randint(1, len(opponents) * 5)):
        left, right = rng.sample(rng.choice((first, second)), 2)
        matches.append(match(i, left, right, rng.choice(("left", "right", "draw")), undone=rng.random() < 0.1))
    items.extend(opponents)
    rng.shuffle(items)
    rng.shuffle(matches)
    return items, matches


class CrossParityTest(unittest.TestCase):
    def assert_ratings(self, items, matches, deno, mode, delta, *, score_delta=None, **options):
        if score_delta is None:
            score_delta = delta
        rows, scale = recompute_arena_ratings(items, matches, mode=mode, **options)
        self.assertEqual(deno["activeMatches"], sum(not m.undone for m in matches))
        self.assertEqual(deno["activeItems"], sum(i.matches > 0 for i in rows))
        self.assertEqual(len(rows), len(items))
        for row, other in zip(rows, deno["items"], strict=True):
            self.assertEqual(row.md5, other["md5"])
            for field in ("matches", "wins", "losses", "draws"):
                self.assertEqual(getattr(row, field), other[field], f"{row.md5} {field}")
            self.assertLess(abs(row.elo - other["elo"]), delta, f"{row.md5} elo")
            self.assertLess(abs(row.score - other["score"]), score_delta, f"{row.md5} score")
            self.assertTrue(-10 <= row.score <= 10)
            self.assertTrue(-10 <= other["score"] <= 10)
        for field in ("center", "std", "sigma_span"):
            self.assertAlmostEqual(scale[field], deno["scale"][field], delta=delta, msg=field)
        return rows

    def test_bt_map_all_matchmaking_modes_match_deno(self):
        items = [item(i) for i in range(1, len(MATCH_MODES) + 2)]
        matches = [
            replace(match(i, items[0], items[i], "left"), mode=mode)
            for i, mode in enumerate(MATCH_MODES, 1)
        ]
        result, = deno_ratings([(items, matches)], "bt-map")
        rows = self.assert_ratings(items, matches, result, "bt-map", 1e-5)
        self.assertEqual(rows[0].wins, len(MATCH_MODES))

    def test_randomized_bt_map_and_normalization(self):
        rng = random.Random(20261225)
        sizes = list(range(2, 61))
        sizes.extend(rng.randint(2, 60) for _ in range(100 - len(sizes)))
        graphs = [random_graph(rng, size) for size in sizes]
        results = deno_ratings(graphs, "bt-map")
        self.assertEqual(len(results), 100)
        for index, ((items, matches), result) in enumerate(zip(graphs, results, strict=True)):
            with self.subTest(graph=index, items=len(items), votes=len(matches)):
                self.assert_ratings(items, matches, result, "bt-map", 1e-5)

    def test_bt_map_phash_group_spring_matches_deno(self):
        rng = random.Random(20261226)
        graphs = [random_phash_graph(rng) for _ in range(60)]
        for std in (75.0, 40.0, 150.0, 0, None):
            results = deno_ratings(graphs, "bt-map", group_prior_std=std)
            for index, ((items, matches), result) in enumerate(zip(graphs, results, strict=True)):
                with self.subTest(graph=index, group_prior_std=std):
                    rows = self.assert_ratings(items, matches, result, "bt-map", 1e-4,
                                               score_delta=1e-5, group_prior_std=std)
                    for row in rows:
                        # IDs 4 and 5 form the idle group. IDs 2 and 3 include the transitive hop.
                        if row.image_id in (4, 5) or (not std and not row.matches):
                            self.assertEqual(row.elo, row.init_elo)
                        elif row.phash and not row.matches:
                            self.assertNotEqual(row.elo, row.init_elo)

    def test_bt_map_phash_confirmed_and_auto_variant_springs_match_deno(self):
        rng = random.Random(20261227)
        hashes = ["0" * 16, "0" * 15 + "1", "f" * 16, "f" * 15 + "e"] + [""] * 8 + [f"{0x3ff:016x}"]
        items = [replace(item(i, rng.uniform(1200, 1800), rng.uniform(-200, 200)), phash=h)
                 for i, h in enumerate(hashes, 1)]
        a, clone_a, b, clone_b, c, d, x, y, z, idle, loose, dismissed, false_clone = items
        matches = [
            match(1, a, c, "left"), match(2, c, a, "draw"), match(3, d, b, "right"),
            match(4, b, d, "draw"), match(5, a, c, "right"), match(6, x, idle, "left", undone=True),
        ]
        # A's confirmed group overlaps its pHash group. B's replaces its pHash group.
        groups = [[z.md5, a.md5], [clone_b.md5, b.md5]]
        exclusions = [(false_clone.md5, clone_a.md5), (dismissed.md5, b.md5)]
        pairs = [
            (a.md5, loose.md5, .95), (a.md5, x.md5, .96), (b.md5, y.md5, .981),
            (x.md5, y.md5, .97), (x.md5, a.md5, .94), (clone_b.md5, x.md5, .97),
            (a.md5, clone_a.md5, .99), (a.md5, z.md5, .99), (b.md5, clone_b.md5, 1.),
            (b.md5, dismissed.md5, .99), (z.md5, idle.md5, .97),
        ]
        rng.shuffle(items)
        rng.shuffle(matches)
        rng.shuffle(pairs)
        graphs = [(items, matches), (items[::-1], matches[::-1])]
        for std in (65., 0, None):
            options = dict(prior_std=175., group_prior_std=std, variant_pairs=pairs,
                           variant_groups=groups, dismissed_pairs=exclusions)
            results = deno_ratings(graphs, "bt-map", **options)
            for graph, result in zip(graphs, results, strict=True):
                with self.subTest(group_prior_std=std, first=graph[0][0].md5):
                    rows = self.assert_ratings(*graph, result, "bt-map", 1e-4, score_delta=1e-5, **options)
                    by_md5 = {row.md5: row for row in rows}
                    for sibling in (clone_a, clone_b, x, y, z):
                        row = by_md5[sibling.md5]
                        self.assertEqual(row.matches, 0)
                        self.assertEqual(row.elo != sibling.init_elo, bool(std))
                    for excluded in (idle, loose, dismissed, false_clone):
                        self.assertEqual(by_md5[excluded.md5].elo, excluded.init_elo)

    def test_normalization_compresses_both_tails_smoothly(self):
        items = [item(1, 500), item(2, 2500), item(3, 3200)] + [item(i) for i in range(4, 24)]
        result, = deno_ratings([(items, [])], "bt-map")
        rows = self.assert_ratings(items, [], result, "bt-map", 1e-5)
        self.assertTrue(-10 < rows[0].score < -5)
        self.assertTrue(5 < rows[1].score < rows[2].score < 10)
        self.assertAlmostEqual(rows[2].score, result["items"][2]["score"], delta=1e-5)

    def test_replay_timestamp_order(self):
        a, b, c, d = items = [item(i, offset=100 * i) for i in range(1, 5)]
        first = "2026-01-01T00:00:00.123999Z"
        graphs = []
        for second in (first, "2026-01-01T03:00:00.123001+03:00"):
            # The first CSV row is one millisecond later. The tied rows have
            # reverse-sorted IDs and must reach B before C.
            graphs.append((items, [
                match("later", a, d, "draw", "2025-12-31T19:00:00.124-05:00"),
                match("ignored", b, d, "right", undone=True),
                match("z", a, b, "left", first),
                match("a", a, c, "right", second),
            ]))
        for graph, result in zip(graphs, deno_ratings(graphs, "elo-replay"), strict=True):
            with self.subTest(timestamp=graph[1][-1].timestamp):
                rows = self.assert_ratings(*graph, result, "elo-replay", 1e-6)
                self.assertEqual(rows[1].elo, 1476)
                self.assertEqual(result["items"][1]["elo"], 1476)
                self.assertGreater(rows[2].elo, 1524)
                self.assertEqual(rows[3].draws, 1)
                # D's draw only moves its rating if it occurs after both wins.
                self.assertNotEqual(rows[3].elo, 1500)

    def test_replay_extreme_elo(self):
        low, high = items = [item(1, 0), item(2, 124000)]
        matches = [match(1, low, high, "left"), match(2, high, low, "draw")]
        result, = deno_ratings([(items, matches)], "elo-replay")
        rows = self.assert_ratings(items, matches, result, "elo-replay", 1e-6)
        self.assertGreater(rows[0].elo, 48)
        self.assertLess(rows[1].elo, 124000 - 48)

    def test_bt_map_recenters_disconnected_warm_starts(self):
        a, b, c, d = items = [item(1, offset=100), item(2, offset=100),
                              item(3, offset=-300), item(4, offset=-300)]
        matches = [match(i, a, b, "draw") for i in range(1000)]
        matches.extend([match("bridge", b, c, "left", undone=True), match("other", c, d, "draw")])
        result, = deno_ratings([(items, matches)], "bt-map")
        rows = self.assert_ratings(items, matches, result, "bt-map", 1e-5)
        self.assertEqual(result["scale"]["std"], 150)
        for i, row in enumerate(rows):
            self.assertEqual(row.draws, 1000 if i < 2 else 1)
            self.assertAlmostEqual(row.elo, 1500.0, delta=1e-4)
            self.assertAlmostEqual(result["items"][i]["elo"], 1500.0, delta=1e-4)

    def test_csv_round_trip(self):
        directory = self.enterContext(TemporaryDirectory())
        items_path = Path(directory) / ARENA_ITEMS_FILENAME
        matches_path = Path(directory) / ARENA_MATCHES_FILENAME
        original = deno_eval("""
            const store = new ArenaStore(input);
            const items = ["1", "2", "3", "9007199254740993", "5"].map((image_id, i) => ({
                image_id, md5: (i + 1).toString(16).padStart(32, "0"),
                gallery: i % 2 ? "streaming" : "default", init_elo: 1500,
                rating: i ? "general" : "unknown", label: [null, 0, 1][i % 3],
                source: ["manual", "inbox", "import_dataset"][i % 3],
                sha256: i ? "a".repeat(64) : "", phash: i ? "b".repeat(16) : "",
            }));
            store.upsertItems(items, "elo-replay");
            for (const [l, r, outcome] of [[0, 1, "left"], [2, 3, "right"], [1, 4, "left"]]) {
                store.recordVote({ leftMd5: items[l].md5, rightMd5: items[r].md5, outcome, mode: "mixed" });
            }
            store.undoLastVote();
            store.recordVote({ leftMd5: items[0].md5, rightMd5: items[3].md5, outcome: "draw", mode: "balanced" });
            store.flush();
            console.log(JSON.stringify(store.readSnapshot()));
        """, directory)
        items, matches = read_arena_snapshot(items_path, matches_path)
        # The CSVs carry the records, while readSnapshot also reports rating metadata.
        records = {"items": original["items"], "matches": original["matches"]}
        self.assertEqual(snapshot(items, matches), records)
        self.assertEqual([m.undone for m in matches], [False, False, True, False])
        self.assertEqual([i.matches for i in items], [2, 1, 1, 2, 0])
        self.assertEqual([i.elo for i in items], [1524, 1476, 1476, 1524, 1500])
        rows, _ = recompute_arena_ratings(items, matches, mode="elo-replay")
        for replayed, stored in zip(rows, items, strict=True):
            # Python divides before scaling by 10 to avoid overflow. Deno multiplies first.
            self.assertAlmostEqual(replayed.score, stored.score, delta=1e-14)
            self.assertEqual(replace(replayed, score=stored.score), stored)
        # Only the Python CSVs are available on the return trip. Write the
        # checkpoint last so ArenaStore reads it without a journal rebuild.
        output = self.enterContext(TemporaryDirectory())
        write_arena_matches(Path(output) / ARENA_MATCHES_FILENAME, matches)
        write_arena_items(Path(output) / ARENA_ITEMS_FILENAME, items)
        restored = deno_eval("console.log(JSON.stringify(new ArenaStore(input).readSnapshot()));", output)
        self.assertEqual({"items": restored["items"], "matches": restored["matches"]}, records)

    def test_flat_init_elo_scale_uses_played_items_and_matches_deno(self):
        # 200 unplayed items at flat init_elo=1500 must not collapse the scale std of played items.
        played = [item(i, prior=1500.0) for i in range(1, 7)]
        unplayed = [item(i, prior=1500.0) for i in range(100, 300)]
        items = played + unplayed
        matches = [
            match(1, played[0], played[1], "left"),
            match(2, played[0], played[2], "left"),
            match(3, played[1], played[3], "left"),
            match(4, played[2], played[4], "left"),
            match(5, played[3], played[5], "left"),
            match(6, played[4], played[5], "left"),
        ]
        result, = deno_ratings([(items, matches)], "bt-map")
        rows = self.assert_ratings(items, matches, result, "bt-map", 1e-5)
        played_only, played_scale = recompute_arena_ratings(played, matches, mode="bt-map")
        self.assertAlmostEqual(result["scale"]["std"], played_scale["std"], delta=1e-5)
        self.assertAlmostEqual(result["scale"]["center"], played_scale["center"], delta=1e-5)
        self.assertGreater(result["scale"]["std"], 50.0)
        for row, expected in zip(rows[:len(played)], played_only, strict=True):
            self.assertAlmostEqual(row.score, expected.score, delta=1e-5)


if __name__ == "__main__":
    unittest.main()
