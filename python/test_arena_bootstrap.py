import csv
import fcntl
import json
import math
import random
import sys
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
from itertools import combinations, product
from pathlib import Path
from tempfile import TemporaryDirectory
from timeit import repeat
from types import SimpleNamespace
from unittest.mock import patch

import torch

# Support both discovery in python/ and unittest python/test_arena_bootstrap.py from the project root.
if __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import arena_bootstrap
import arena_data
from arena_bootstrap import (
    BOOTSTRAP_KIND,
    TinyBootstrapHead,
    load_bootstrap_model,
    logits_to_init_elo,
    predict_bootstrap_elo,
    train_arena_bootstrap,
)
from arena_data import (
    ARENA_BOOTSTRAP_FILENAME,
    ARENA_ITEMS_FILENAME,
    ARENA_MATCHES_FILENAME,
    ARENA_META_FILENAME,
    ARENA_VALIDATION_FILENAME,
    ARENA_VARIANT_GROUPS_FILENAME,
    ARENA_VARIANTS_FILENAME,
    BT_GROUP_PRIOR_STD,
    BT_PRIOR_STD,
    ELO_BOOTSTRAP_SCALE,
    ELO_CENTER,
    ELO_LOGIT_SCALE,
    ITEM_FIELDS,
    MATCH_FIELDS,
    MIN_ELO_STD,
    ArenaItem,
    ArenaMatch,
    VariantGroup,
    active_phash_groups,
    adaptive_k_factor,
    elo_expected,
    merge_bootstrap_items,
    normalize_elo_scores,
    outcome_value,
    read_arena_items,
    read_arena_matches,
    read_arena_meta,
    read_arena_snapshot,
    read_arena_validation,
    read_arena_variant_groups,
    read_arena_variants,
    recompute_arena_ratings,
    write_arena_checkpoint,
    write_arena_items,
    write_arena_matches,
    write_arena_meta,
)
from import_model import RATINGS, ImportImage, build_image_rating, import_features, validation_metrics
from import_training import recompute_arena_files
from similar import close_phash_pairs, embedding_pair_page


def item(i, elo=ELO_CENTER):
    return ArenaItem(f"{i:032x}", i, "default", f"{i:064x}", init_elo=elo, elo=elo)


def match(i, left, right, outcome="left", *, undone=False):
    return ArenaMatch(
        str(i), f"2026-01-01T00:00:{i:02d}Z", left.md5, right.md5, left.image_id, right.image_id,
        left.gallery, right.gallery, outcome, undone=undone,
    )


def strong_spring_case():
    a, b = [replace(item(i, elo), phash="f" * 16) for i, elo in ((1, 1200.), (2, 1800.))]
    opponent = item(3)
    return [a, b, opponent], [match(1, a, opponent)]


class ArenaStorageTest(unittest.TestCase):
    def test_variant_groups_canonicalize_members_and_dismissals(self):
        path = Path(self.enterContext(TemporaryDirectory())) / ARENA_VARIANT_GROUPS_FILENAME
        self.assertEqual(read_arena_variant_groups(path), ([], []))
        a, b, c, d = (item(i).md5 for i in range(10, 14))
        groups = [
            dict(id="one", primary_md5=b.upper(), members=[b, a.upper(), a], updated_at="yesterday"),
            dict(id="two", primary_md5=c, members=[d, c]),
        ]
        dismissed = [[d, b], [c.upper(), a], [b.upper(), d], [c, c.upper()]]
        path.write_text(json.dumps(dict(version=1, groups=groups, dismissed=dismissed)))
        self.assertEqual(read_arena_variant_groups(path), (
            [VariantGroup("one", b, (a, b), "yesterday"), VariantGroup("two", c, (c, d))],
            [(a, c), (b, d)],
        ))

    def test_variant_groups_reject_invalid_files(self):
        path = Path(self.enterContext(TemporaryDirectory())) / ARENA_VARIANT_GROUPS_FILENAME
        a, b, c, d = (item(i).md5 for i in range(10, 14))
        group = dict(id="one", primary_md5=a, members=[a, b])
        data = dict(version=1, groups=[group], dismissed=[])
        invalid = [
            [], {}, dict(data, version=True), dict(data, version=1.0), dict(data, version=2),
            dict(data, groups={}), dict(data, dismissed=None), dict(version=1, groups=[]),
            dict(data, groups=[group, dict(id="two", primary_md5=c, members=[c, b.upper()])]),
            dict(data, groups=[group, dict(id="one", primary_md5=c, members=[c, d])]),
        ]
        for entry in (None, dict(group, id=""), dict(group, id=1), dict(group, members=None),
                      dict(group, members=[a]), dict(group, members=[a, a.upper()]),
                      dict(group, members=[a, b, None]), dict(group, members=[a, "g" * 32]),
                      dict(group, primary_md5=c), dict(group, primary_md5=1), dict(group, updated_at=1)):
            invalid.append(dict(data, groups=[entry]))
        for pair in (None, [a], [a, b, c], [a, 5], ["a" * 31, b], [a, "z" * 32]):
            invalid.append(dict(data, dismissed=[pair]))
        for raw in ["{", *map(json.dumps, invalid)]:
            with self.subTest(raw=raw):
                path.write_text(raw)
                with self.assertRaises(ValueError) as error:
                    read_arena_variant_groups(path)
                self.assertEqual(str(error.exception), f"Некорректный файл групп вариантов Арены {path}.")

    def test_variant_sidecar_canonicalizes_pairs_and_rejects_invalid_entries(self):
        path = Path(self.enterContext(TemporaryDirectory())) / ARENA_VARIANTS_FILENAME
        self.assertEqual(read_arena_variants(path), [])
        a, b, c = (item(i).md5 for i in (10, 11, 12))
        pairs = [
            [c, b, 1.000001], [b.upper(), a, .95321], [a, b, .93],
            [a, a, .95], [a, c, .9299],
        ]
        path.write_text(json.dumps({"version": 1, "pairs": pairs}))
        self.assertEqual(read_arena_variants(path), [(a, b, .95321), (b, c, 1.)])
        for raw in ("{", "[]", '{"version":2,"pairs":[]}', '{"version":1,"pairs":{}}'):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                path.write_text(raw)
                read_arena_variants(path)
        for pair in ([a, b], [None, b, .95], [a, "z" * 32, .95],
                     [a, b, True], [a, b, "0.95"], [a, b, math.nan], [a, b, 1.00002]):
            with self.subTest(pair=pair), self.assertRaises(ValueError):
                path.write_text(json.dumps({"version": 1, "pairs": [*pairs, pair]}))
                read_arena_variants(path)

    def test_compute_variant_pairs_masks_diagonal_and_roundtrips(self):
        import arena_variants

        md5s = [item(i).md5 for i in (1, 2, 3, 4)]
        # Three identical vectors + one orthogonal vector: diagonal masking must return top_k neighbors cleanly.
        vecs = torch.tensor([
            [1.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
        ])
        pairs = arena_variants.compute_variant_pairs(md5s, vecs, min_similarity=0.93, top_k=2)
        self.assertEqual([(a, b) for a, b, _ in pairs], [
            (md5s[0], md5s[1]), (md5s[0], md5s[2]), (md5s[1], md5s[2]),
        ])
        with self.assertRaises(ValueError):
            arena_variants.compute_variant_pairs([md5s[0], md5s[0]], vecs[:2])
        with self.assertRaises(ValueError):
            arena_variants.compute_variant_pairs(md5s, vecs, min_similarity=0.90)
        path = Path(self.enterContext(TemporaryDirectory())) / ARENA_VARIANTS_FILENAME
        written = arena_variants.write_arena_variants(path, pairs, embedding_count=4)
        self.assertEqual(read_arena_variants(path), written)

    def test_variant_sidecars_used_for_snapshot_recovery_bootstrap_and_recompute(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        items_path, matches_path = root / ARENA_ITEMS_FILENAME, root / ARENA_MATCHES_FILENAME
        a, b, opponent, confirmed, dismissed = items = [item(i) for i in range(1, 6)]
        matches = [replace(match(1, a, opponent), mode="variants")]
        pairs = [(a.md5, b.md5, .96), (a.md5, dismissed.md5, .99)]
        group = VariantGroup("confirmed", a.md5, (a.md5, confirmed.md5))
        exclusions = [(dismissed.md5, a.md5)]
        (root / ARENA_VARIANTS_FILENAME).write_text(json.dumps({"version": 1, "pairs": pairs}))
        (root / ARENA_VARIANT_GROUPS_FILENAME).write_text(json.dumps(
            dict(version=1, groups=[vars(group)], dismissed=exclusions),
        ))
        write_arena_items(items_path, items)
        write_arena_matches(matches_path, matches)
        expected, scale = recompute_arena_ratings(
            items, matches, variant_pairs=pairs, variant_groups=[group], dismissed_pairs=exclusions,
        )
        self.assertGreater(expected[3].elo, expected[1].elo)
        self.assertGreater(expected[1].elo, ELO_CENTER)
        self.assertEqual(expected[4].elo, ELO_CENTER)
        self.assertEqual(read_arena_snapshot(items_path, matches_path), (expected, matches))
        self.assertEqual(arena_data.merge_bootstrap_files(items_path, matches_path, []), (expected, scale))
        write_arena_items(items_path, items)
        with redirect_stdout(StringIO()):
            self.assertEqual(recompute_arena_files(root, "bt-map"), scale)
        self.assertEqual(read_arena_items(items_path), expected)

    def test_disabled_coupling_skips_both_variant_sidecars(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        items_path, matches_path = root / ARENA_ITEMS_FILENAME, root / ARENA_MATCHES_FILENAME
        items = [item(1), item(2)]
        matches = [match(1, *items)]
        write_arena_matches(matches_path, matches)
        for name in (ARENA_VARIANTS_FILENAME, ARENA_VARIANT_GROUPS_FILENAME):
            (root / name).write_text("{")
        for mode, std in (("elo-replay", 75.), ("bt-map", 0), ("bt-map", None)):
            with self.subTest(mode=mode, std=std):
                write_arena_checkpoint(items_path, matches_path, items, [], mode=mode, group_prior_std=std)
                expected, scale = recompute_arena_ratings(items, matches, mode=mode, group_prior_std=std)
                self.assertEqual(read_arena_snapshot(items_path, matches_path), (expected, matches))
                self.assertEqual(arena_data.merge_bootstrap_files(items_path, matches_path, []), (expected, scale))
                write_arena_items(items_path, items)
                with redirect_stdout(StringIO()):
                    self.assertEqual(recompute_arena_files(root, mode), scale)

    def test_items_and_matches_roundtrip_under_sidecar_locks(self):
        left = replace(item(1), gallery="streaming", source="inbox", rating="general", updated_at='вчера, "тест"')
        right = replace(item(2), label=0, phash="f" * 16, elo=1520.5, score=1.23, matches=1, wins=1)
        items = [left, right, replace(item(3), label=1)]
        matches = [replace(match(1, left, right, "right"), left_elo_after=1476.0, right_elo_after=1524.0),
                   replace(match(2, right, left, "draw", undone=True), mode="balanced", k_factor=41.7)]
        with TemporaryDirectory() as directory:
            for filename, fields, rows, read, write in (
                (ARENA_ITEMS_FILENAME, ITEM_FIELDS, items, read_arena_items, write_arena_items),
                (ARENA_MATCHES_FILENAME, MATCH_FIELDS, matches, read_arena_matches, write_arena_matches),
            ):
                path = Path(directory) / filename
                self.assertEqual(read(path), [])
                lock = Path(str(path) + ".lock")

                def check_lock(_fd):
                    with lock.open("a") as other, self.assertRaises(BlockingIOError):
                        fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)

                with patch("arena_data.os.fsync", side_effect=check_lock) as sync:
                    write(path, rows)
                sync.assert_called_once()
                self.assertEqual(path.read_text().splitlines()[0], ",".join(fields))
                with patch("arena_data.fcntl.flock", wraps=fcntl.flock) as flock:
                    self.assertEqual(read(path), rows)
                self.assertEqual([(Path(call.args[0].name).name, call.args[1]) for call in flock.call_args_list],
                                 [("arena.lock", fcntl.LOCK_SH), (lock.name, fcntl.LOCK_SH)])
                with lock.open("a") as other:
                    fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
                write(path, [])
                self.assertEqual(read(path), [])

    def test_snapshot_holds_all_three_shared_locks_during_both_reads(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        items_path, matches_path = root / ARENA_ITEMS_FILENAME, root / ARENA_MATCHES_FILENAME
        items = [item(1), item(2)]
        matches = [match(1, *items)]
        write_arena_items(items_path, items)
        write_arena_matches(matches_path, matches)
        read_csv = arena_data._read_csv

        def check_locks(*args):
            for path in (root / "arena", items_path, matches_path):
                with Path(str(path) + ".lock").open("a") as other:
                    with self.assertRaises(BlockingIOError):
                        fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    fcntl.flock(other, fcntl.LOCK_SH | fcntl.LOCK_NB)
            return read_csv(*args)

        with patch("arena_data._read_csv", side_effect=check_locks) as read:
            expected, _ = recompute_arena_ratings(items, matches)
            self.assertEqual(read_arena_snapshot(items_path, matches_path), (expected, matches))
        self.assertEqual(read.call_count, 2)

    def test_snapshot_recovers_pending_votes_and_stale_match_id_without_writing(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        items_path, matches_path = root / ARENA_ITEMS_FILENAME, root / ARENA_MATCHES_FILENAME
        meta_path = root / ARENA_META_FILENAME
        a, b = item(1), item(2)
        matches = [match(2, a, b), match(3, a, b, undone=True)]
        write_arena_matches(matches_path, matches)
        stale, _ = recompute_arena_ratings([a, b], [match(1, b, a)])
        for pending, last_id, mode, items in (
            (1, None, "bt-map", [a, b]),
            (1, "2", "bt-map", stale),
            (0, "1", "elo-replay", stale),
        ):
            with self.subTest(pending=pending, last_id=last_id):
                write_arena_items(items_path, items)
                write_arena_meta(meta_path, rating_mode=mode, prior_std=85.0, pending_bt_matches=pending,
                                 last_recomputed_match_id=last_id)
                before = [path.read_bytes() for path in (items_path, matches_path, meta_path)]
                expected, _ = recompute_arena_ratings(items, matches, mode=mode, prior_std=85.0)
                self.assertEqual(read_arena_snapshot(items_path, matches_path), (expected, matches))
                self.assertEqual([path.read_bytes() for path in (items_path, matches_path, meta_path)], before)

    def test_checkpoint_and_bootstrap_preserve_settings_until_overridden(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        items_path, matches_path = root / ARENA_ITEMS_FILENAME, root / ARENA_MATCHES_FILENAME
        meta_path = root / ARENA_META_FILENAME
        a, b = item(1), item(2)
        matches = [match(1, a, b), match(2, b, a, undone=True)]
        write_arena_matches(matches_path, matches)
        items, _ = recompute_arena_ratings([a, b], matches, mode="elo-replay")
        with arena_data.arena_lock(root / "arena"):
            write_arena_checkpoint(items_path, matches_path, items, matches, mode="elo-replay", prior_std=120.0)
        self.assertEqual(read_arena_items(items_path), items)
        meta = read_arena_meta(meta_path)
        self.assertRegex(meta.pop("updated_at"), r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}Z$")
        self.assertEqual(meta, dict(rating_mode="elo-replay", prior_std=120.0, group_prior_std=BT_GROUP_PRIOR_STD,
                                    pending_bt_matches=0, last_recomputed_match_id="1"))
        write_arena_meta(meta_path, **dict(meta, pending_bt_matches=1))
        merged, _ = arena_data.merge_bootstrap_files(items_path, matches_path, [item(3)])
        self.assertEqual(merged, recompute_arena_ratings([a, b, item(3)], matches, mode="elo-replay")[0])
        refreshed = read_arena_meta(meta_path)
        self.assertEqual({k: refreshed[k] for k in meta}, meta)
        arena_data.merge_bootstrap_files(items_path, matches_path, [], mode="bt-map", prior_std=95.0)
        updated = read_arena_meta(meta_path)
        self.assertEqual((updated["rating_mode"], updated["prior_std"]), ("bt-map", 95.0))
        self.assertEqual(read_arena_matches(matches_path), matches)

    def test_group_prior_survives_snapshot_recovery_and_bootstrap(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        items_path, matches_path = root / ARENA_ITEMS_FILENAME, root / ARENA_MATCHES_FILENAME
        meta_path = root / ARENA_META_FILENAME
        a, b = [replace(item(i), phash="f" * 16) for i in (1, 2)]
        items = [a, b, item(3)]
        matches = [match(1, a, items[2])]
        write_arena_matches(matches_path, matches)
        for std in (None, 0.0, 120.0, BT_GROUP_PRIOR_STD):
            with self.subTest(std=std):
                write_arena_checkpoint(items_path, matches_path, items, [], group_prior_std=std)
                self.assertEqual(json.loads(meta_path.read_text())["group_prior_std"], std)
                if std == BT_GROUP_PRIOR_STD:
                    meta_path.write_text('{"rating_mode":"bt-map"}')
                self.assertEqual(read_arena_meta(meta_path)["group_prior_std"], std)
                expected, _ = recompute_arena_ratings(items, matches, group_prior_std=std)
                self.assertEqual(read_arena_snapshot(items_path, matches_path), (expected, matches))
                merged, _ = arena_data.merge_bootstrap_files(items_path, matches_path, [])
                self.assertEqual(merged, expected)
                self.assertEqual(read_arena_meta(meta_path)["group_prior_std"], std)

    def test_snapshot_recomputes_clean_legacy_checkpoint_in_memory(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        items_path, matches_path = root / ARENA_ITEMS_FILENAME, root / ARENA_MATCHES_FILENAME
        meta_path = root / ARENA_META_FILENAME
        a, b = [replace(item(i), phash="f" * 16) for i in (1, 2)]
        items = [a, b, item(3)]
        matches = [match(1, a, items[2])]
        write_arena_matches(matches_path, matches)
        stale, _ = recompute_arena_ratings(items, matches, prior_std=120.0, group_prior_std=None)
        write_arena_checkpoint(items_path, matches_path, stale, matches, prior_std=120.0, group_prior_std=None)
        self.assertEqual(read_arena_snapshot(items_path, matches_path), (stale, matches))
        meta = json.loads(meta_path.read_text())
        del meta["group_prior_std"]
        meta_path.write_text(json.dumps(meta))
        before = [path.read_bytes() for path in (items_path, matches_path, meta_path)]
        expected, _ = recompute_arena_ratings(items, matches, prior_std=120.0, group_prior_std=BT_GROUP_PRIOR_STD)
        self.assertGreater(expected[1].elo, stale[1].elo)
        self.assertEqual(read_arena_snapshot(items_path, matches_path), (expected, matches))
        self.assertEqual([path.read_bytes() for path in (items_path, matches_path, meta_path)], before)

    def test_pending_snapshot_ignores_provisional_elo_for_strong_springs(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        items_path, matches_path = root / ARENA_ITEMS_FILENAME, root / ARENA_MATCHES_FILENAME
        items, matches = strong_spring_case()
        write_arena_matches(matches_path, matches)
        for std in (1.0, 5.0):
            write_arena_meta(root / ARENA_META_FILENAME, rating_mode="bt-map", prior_std=BT_PRIOR_STD,
                             group_prior_std=std, pending_bt_matches=1, last_recomputed_match_id=None)
            expected, _ = recompute_arena_ratings(items, matches, group_prior_std=std)
            for start in ([1500., 1500., 1500.], [1900., 1100., 1700.], [row.elo for row in expected]):
                with self.subTest(std=std, start=start):
                    write_arena_items(items_path, [replace(r, elo=e) for r, e in zip(expected, start, strict=True)])
                    self.assertEqual(read_arena_snapshot(items_path, matches_path), (expected, matches))

    def test_invalid_group_prior_rejected_before_checkpoint_replacement(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        items_path, matches_path = root / ARENA_ITEMS_FILENAME, root / ARENA_MATCHES_FILENAME
        meta_path = root / ARENA_META_FILENAME
        write_arena_items(items_path, [item(1)])
        for std in (-1, math.inf, math.nan, 1e-180, True, False, "75"):
            with self.subTest(std=std):
                meta_path.write_text(json.dumps({"group_prior_std": std}))
                self.assertIsNone(read_arena_meta(meta_path))
                with self.assertRaises(ValueError):
                    write_arena_checkpoint(items_path, matches_path, [], [], group_prior_std=std)
                self.assertEqual(read_arena_items(items_path), [item(1)])
                with self.assertRaises(ValueError):
                    recompute_arena_ratings([], [], group_prior_std=std)

    def test_missing_or_corrupt_meta_and_failed_atomic_replacement(self):
        path = Path(self.enterContext(TemporaryDirectory())) / ARENA_META_FILENAME
        self.assertIsNone(read_arena_meta(path))
        for data in (b"{", b"\xff", b"[]", b'{"prior_std": 1e-180}', b'{"pending_bt_matches": "1"}'):
            path.write_bytes(data)
            self.assertIsNone(read_arena_meta(path))
        with patch("arena_data.os.fsync", side_effect=OSError), self.assertRaises(OSError):
            write_arena_meta(path, rating_mode="bt-map", prior_std=200, pending_bt_matches=0,
                             last_recomputed_match_id=None)
        self.assertEqual(path.read_bytes(), data)
        self.assertEqual(list(path.parent.iterdir()), [path])

    def test_match_journal_recovers_only_a_malformed_unterminated_final_line(self):
        path = Path(self.enterContext(TemporaryDirectory())) / ARENA_MATCHES_FILENAME
        self.assertEqual(read_arena_matches(path), [])
        path.touch()
        self.assertEqual(read_arena_matches(path), [])
        vote = match(1, item(1), item(2))
        write_arena_matches(path, [vote])
        full = path.read_bytes()
        path.write_bytes(full.rstrip(b"\r\n"))
        self.assertEqual(read_arena_matches(path), [vote])
        for tail in (b"2,2026-", b'"unfinished', b"2,\xe2", full.splitlines()[1].replace(b",left,", b",bad,")):
            with self.subTest(tail=tail):
                path.write_bytes(full + tail)
                self.assertEqual(read_arena_matches(path), [vote])
                self.assertEqual(path.read_bytes(), full + tail)
                for suffix in (b"\n", b"\n" + full.splitlines()[1]):
                    path.write_bytes(full + tail + suffix)
                    with self.assertRaisesRegex(ValueError, "строка 3"):
                        read_arena_matches(path)

    def test_readers_reuse_exclusive_arena_lock_during_recompute(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        flock = fcntl.flock
        with (arena_data.arena_lock(root / "arena"),
              patch("arena_data.fcntl.flock", side_effect=lambda fd, mode: flock(fd, mode | fcntl.LOCK_NB))):
            self.assertEqual(read_arena_items(root / ARENA_ITEMS_FILENAME), [])
            self.assertEqual(read_arena_matches(root / ARENA_MATCHES_FILENAME), [])
            with (root / "arena.lock").open("a") as other, self.assertRaises(BlockingIOError):
                flock(other, fcntl.LOCK_SH | fcntl.LOCK_NB)

    def test_item_validation_and_case_insensitive_duplicates(self):
        path = Path(self.enterContext(TemporaryDirectory())) / ARENA_ITEMS_FILENAME
        lower = replace(item(10), phash="ab" * 8)
        upper = replace(lower, md5=lower.md5.upper(), sha256=lower.sha256.upper(), phash=lower.phash.upper())
        write_arena_items(path, [upper])
        self.assertEqual(read_arena_items(path), [lower])
        write_arena_items(path, [lower, upper])
        with self.assertRaisesRegex(ValueError, "строка 3"):
            read_arena_items(path)
        for field, value in (
            ("md5", "g" * 32), ("sha256", "a" * 63), ("phash", "x" * 16), ("gallery", "other"),
            ("rating", "safe"), ("source", "other"), ("label", 2), ("image_id", 0), ("image_id", 2**63),
            ("matches", -1), ("wins", -1), ("losses", -1), ("draws", -1), ("elo", float("inf")),
        ):
            with self.subTest(field=field, value=value):
                write_arena_items(path, [replace(lower, **{field: value})])
                with self.assertRaisesRegex(ValueError, "строка 2"):
                    read_arena_items(path)

    def test_match_validation_and_hash_normalization(self):
        path = Path(self.enterContext(TemporaryDirectory())) / ARENA_MATCHES_FILENAME
        a, b = item(10), item(11)
        vote = replace(match(1, a, b), mode="challenger")
        write_arena_matches(path, [replace(vote, left_md5=a.md5.upper(), right_md5=b.md5.upper())])
        self.assertEqual(read_arena_matches(path), [vote])
        for field, value in (
            ("match_id", ""), ("left_md5", b.md5.upper()), ("right_md5", "f" * 31), ("left_md5", "x" * 32),
            ("left_gallery", "other"), ("right_gallery", ""), ("left_image_id", -1), ("right_image_id", 0),
            ("mode", "other"), ("outcome", "other"),
        ):
            with self.subTest(field=field):
                write_arena_matches(path, [replace(vote, **{field: value})])
                with self.assertRaisesRegex(ValueError, "строка 2"):
                    read_arena_matches(path)
        for mode in ("bt-map", "elo-replay"):
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                recompute_arena_ratings([a], [match(1, a, a)], mode=mode)

    def test_failed_write_leaves_previous_csv_and_removes_temporary_file(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / ARENA_ITEMS_FILENAME
            write_arena_items(path, [item(1)])
            before = set(path.parent.iterdir())
            with patch("arena_data.os.fsync", side_effect=OSError), self.assertRaises(OSError):
                write_arena_items(path, [item(2)])
            self.assertEqual(read_arena_items(path), [item(1)])
            self.assertEqual(set(path.parent.iterdir()), before)

    def test_bad_record_does_not_silently_reset_ratings(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / ARENA_ITEMS_FILENAME
            path.write_text(",".join(ITEM_FIELDS) + "\ninvalid\n")
            with self.assertRaisesRegex(ValueError, "строка 2"):
                read_arena_items(path)


class SimilarityTest(unittest.TestCase):
    def test_phash_index_matches_all_pairs_and_components(self):
        rng = random.Random(20261227)
        hashes = [rng.getrandbits(64) for _ in range(512)]
        # Cover every distribution of up to nine flips, including the cases
        # where only one of the four probes can succeed, and the first misses.
        for counts in product(range(11), repeat=4):
            if sum(counts) <= 10:
                base = rng.getrandbits(64)
                mask = sum(1 << (16 * part + bit) for part, count in enumerate(counts)
                           for bit in rng.sample(range(16), count))
                hashes.extend((base, base ^ mask))
        for _ in range(12):
            base = rng.getrandbits(64)
            hashes.extend(base ^ sum(1 << bit for bit in rng.sample(range(64), distance))
                          for distance in range(10))
        hashes.extend((0, 0, 1 << 63, 2**64 - 1))
        rng.shuffle(hashes)
        items = [replace(item(i + 1), phash=f"{h:016x}") for i, h in enumerate(hashes)]
        pairs = [(bits, i, j) for (i, a), (j, b) in combinations(enumerate(hashes), 2)
                 if (bits := (a ^ b).bit_count()) <= 10]
        for limit in (0, 3, 6, 7, 8, 9, 10):
            with self.subTest(max_bits=limit):
                expected = [pair for pair in pairs if pair[0] <= limit]
                self.assertEqual(list(close_phash_pairs(zip(hashes, range(len(hashes))), limit)), expected)
                # Build a reference graph over individual items, including duplicates.
                edges = [[] for _ in items]
                for _, i, j in expected:
                    edges[i].append(j)
                    edges[j].append(i)
                for seeds in (range(0, len(items), 7), range(len(items))):
                    seen = set()
                    groups = []
                    for seed in seeds:
                        if seed in seen:
                            continue
                        group = [seed]
                        seen.add(seed)
                        for i in group:
                            for j in edges[i]:
                                if j not in seen:
                                    group.append(j)
                                    seen.add(j)
                        if len(group) > 1:
                            groups.append(sorted(group))
                    self.assertEqual(sorted(active_phash_groups(items, seeds, limit)), sorted(groups))

    def test_tiled_cosine_matches_full_matrix_and_all_pages(self):
        rng = random.Random(42)
        # Unit vectors with exactly representable dot products and frequent ties.
        vectors = torch.tensor([[rng.choice((-.5, .5)) for _ in range(4)] for _ in range(41)])
        similarity = vectors @ vectors.T
        for axis in (None, "x", "y", "both"):
            rows = [dict(id=i, x=i % 5, y=i % 3) if axis else SimpleNamespace(id=i, label=i % 2)
                    for i in range(len(vectors))]
            items = list(zip(rows, vectors))
            pairs = []
            for i, left in enumerate(rows):
                for j, right in enumerate(rows):
                    score = float(similarity[i, j])
                    if score < 0 or (axis and i >= j):
                        continue
                    if axis is None and (left.label != 1 or right.label != 0):
                        continue
                    gap = None
                    if axis:
                        keys = ("x", "y") if axis == "both" else (axis,)
                        gap = math.sqrt(sum((left[key] - right[key]) ** 2 for key in keys))
                        if gap < 2:
                            continue
                    pairs.append((score, gap, left, right))
            pairs.sort(key=lambda pair: (pair[1] or 0, pair[0]), reverse=True)
            size = 23
            pages = math.ceil(len(pairs) / size)
            with patch("similar._TILE_ROWS", 5), patch("similar._TILE_COLUMNS", 8):
                for page in range(1, pages + 2):
                    with self.subTest(axis=axis, page=page):
                        result = embedding_pair_page(items, 0, page, size, axis=axis, min_gap=2)
                        current = min(page, pages)
                        visible = pairs[(current - 1) * size:current * size]
                        self.assertEqual(result, (len(items), len(pairs), current, pages, visible))

    def test_cosine_ties_across_full_size_tiles(self):
        positive, negative = torch.tensor([1., 0.]), torch.tensor([-1., 0.])
        items = [(SimpleNamespace(id=i, label=1), positive) for i in range(257)]
        hits = (0, 4095, 4096, 4098)
        items.extend((SimpleNamespace(id=j, label=0), positive if j in hits else negative) for j in range(4099))
        expected = list(product(range(257), hits))
        for page in (1, 2, 999):
            covered, total, current, pages, visible = embedding_pair_page(items, 1, page, 7)
            self.assertEqual((covered, total, pages), (len(items), len(expected), math.ceil(len(expected) / 7)))
            self.assertEqual(current, min(page, pages))
            self.assertEqual([(a.id, b.id) for _, _, a, b in visible], expected[(current - 1) * 7:current * 7])


class ArenaRatingsTest(unittest.TestCase):
    def test_auto_variant_spring_starts_at_hard_similarity(self):
        a, b, opponent = items = [item(1), item(2), item(3)]
        matches = [match(1, a, opponent)]
        baseline = recompute_arena_ratings(items, matches)
        for sim in (.93, .95, math.nextafter(.96, 0.)):
            with self.subTest(sim=sim):
                self.assertEqual(recompute_arena_ratings(items, matches, variant_pairs=[(a.md5, b.md5, sim)]),
                                 baseline)
        for sim in (.96, 1.):
            with self.subTest(sim=sim):
                (winner, sibling, loser), _ = recompute_arena_ratings(
                    items, matches, variant_pairs=[(a.md5, b.md5, sim)], tol=1e-12,
                )
                self.assertGreater(sibling.elo, b.init_elo)
                self.assertEqual((sibling.matches, sibling.wins, sibling.losses, sibling.draws), (0, 0, 0, 0))
                ratio = (sibling.elo - ELO_CENTER) / (winner.elo - ELO_CENTER)
                self.assertAlmostEqual(ratio, BT_PRIOR_STD ** 2 / (BT_PRIOR_STD ** 2 + 60. ** 2))
                self.assertAlmostEqual(winner.elo + sibling.elo + loser.elo, 3 * ELO_CENTER)

    def test_confirmed_group_shares_evidence_without_auto_variants(self):
        a, b, opponent = items = [item(1), item(2), item(3)]
        matches = [match(1, a, opponent)]
        group = VariantGroup("siblings", b.md5, (a.md5, b.md5))
        expected = recompute_arena_ratings(items, matches, variant_groups=[group], tol=1e-12)
        (winner, sibling, loser), _ = expected
        self.assertGreater(winner.elo, ELO_CENTER)
        ratio = (sibling.elo - ELO_CENTER) / (winner.elo - ELO_CENTER)
        self.assertGreater(ratio, .95)
        self.assertAlmostEqual(ratio, BT_PRIOR_STD ** 2 / (BT_PRIOR_STD ** 2 + 2 * 20. ** 2))
        self.assertEqual((sibling.matches, sibling.wins, sibling.losses, sibling.draws), (0, 0, 0, 0))
        self.assertAlmostEqual(winner.elo + sibling.elo + loser.elo, 3 * ELO_CENTER)
        # A redundant internal edge or pHash group must not increase the precision.
        clones = [replace(row, phash="f" * 16) for row in (a, b)] + [opponent]
        for sim in (.95, .99):
            with self.subTest(sim=sim):
                rows, scale = recompute_arena_ratings(
                    clones, matches, variant_pairs=[(a.md5, b.md5, sim)], tol=1e-12,
                    variant_groups=[[b.md5, a.md5, b.md5, item(4).md5]],
                )
                self.assertEqual(([replace(row, phash="") for row in rows], scale), expected)

    def test_confirmed_played_siblings_pool_opposite_results(self):
        a, b, opponent = items = [item(1), item(2), item(3)]
        matches = [match(1, a, opponent), match(2, opponent, b)]
        baseline, _ = recompute_arena_ratings(items, matches)
        (winner, loser, other), _ = recompute_arena_ratings(items, matches, variant_groups=[[a.md5, b.md5]])
        self.assertGreater(winner.elo, loser.elo)
        self.assertLess(winner.elo - loser.elo, .05 * (baseline[0].elo - baseline[1].elo))
        self.assertAlmostEqual(other.elo, ELO_CENTER)
        self.assertEqual((winner.wins, loser.losses), (1, 1))

    def test_overlapping_phash_and_confirmed_groups_keep_separate_precisions(self):
        a, clone = [replace(item(i), phash="f" * 16) for i in (1, 2)]
        sibling, opponent = item(3), item(4)
        items = [a, clone, sibling, opponent]
        matches = [match(1, a, opponent), match(2, opponent, a, "draw")]
        rows, scale = recompute_arena_ratings(
            items, matches, variant_groups=[[a.md5, sibling.md5]], group_prior_std=65., tol=1e-12,
        )
        for row, std in ((rows[1], 65.), (rows[2], 20.)):
            ratio = (row.elo - ELO_CENTER) / (rows[0].elo - ELO_CENTER)
            self.assertAlmostEqual(ratio, BT_PRIOR_STD ** 2 / (BT_PRIOR_STD ** 2 + 2 * std ** 2))
        permuted, other_scale = recompute_arena_ratings(
            items[::-1], matches[::-1], variant_groups=[[sibling.md5, a.md5]], group_prior_std=65., tol=1e-12,
        )
        self.assertEqual((permuted[::-1], other_scale), (rows, scale))

    def test_confirmed_groups_require_two_present_members_and_a_played_member(self):
        a, b, c, opponent = items = [item(1), item(2, 1350.), item(3, 1700.), item(4)]
        matches = [match(1, a, opponent), match(2, b, c, undone=True)]
        pairs = [(a.md5, b.md5, .96)]
        groups = [[a.md5, a.md5, item(5).md5], [b.md5, c.md5]]
        expected = recompute_arena_ratings(items, matches, variant_pairs=pairs)
        self.assertEqual(expected[0][2].elo, c.init_elo)
        self.assertEqual(recompute_arena_ratings(items, matches, variant_pairs=pairs, variant_groups=groups), expected)

    def test_dismissal_suppresses_auto_and_phash_springs(self):
        a, b, opponent = item(1), item(2), item(3)
        matches = [match(1, a, opponent)]
        exclusions = [(b.md5, a.md5), (a.md5, item(4).md5)]
        for hashes, pairs in (
            (("", ""), [(a.md5, b.md5, .99)]),
            (("0" * 16, "00000000000001ff"), [(a.md5, b.md5, .96)]),
            (("a" * 16, "a" * 16), []),
        ):
            with self.subTest(hashes=hashes):
                items = [replace(a, phash=hashes[0]), replace(b, phash=hashes[1]), opponent]
                coupled, _ = recompute_arena_ratings(items, matches, variant_pairs=pairs)
                self.assertGreater(coupled[1].elo, ELO_CENTER)
                self.assertEqual(recompute_arena_ratings(items, matches, variant_pairs=pairs, dismissed_pairs=exclusions),
                                 recompute_arena_ratings(items, matches, group_prior_std=0))

    def test_dismissed_phash_bridge_keeps_only_reachable_components(self):
        a, b, c, d = [replace(item(i), phash=f"{h:016x}") for i, h in enumerate(
            (0, 0x1ff, 0x3ffff, 0x7ffffff), 1)]
        opponent = item(5)
        items = [a, b, c, d, opponent]
        matches = [match(1, a, opponent)]
        dismissed = [(c.md5, b.md5)]
        rows, _ = recompute_arena_ratings(items, matches, dismissed_pairs=dismissed)
        self.assertGreater(rows[1].elo, ELO_CENTER)
        self.assertEqual([r.elo for r in rows[2:4]], [ELO_CENTER, ELO_CENTER])
        rows, _ = recompute_arena_ratings(items, [*matches, match(2, opponent, d)], dismissed_pairs=dismissed)
        self.assertGreater(rows[1].elo, ELO_CENTER)
        self.assertLess(rows[2].elo, ELO_CENTER)
        # A third clone still connects both endpoints of a dismissed edge.
        triangle = [a, b, replace(c, phash=b.phash), opponent]
        self.assertEqual(recompute_arena_ratings(triangle, matches, dismissed_pairs=dismissed),
                         recompute_arena_ratings(triangle, matches))

    def test_variant_spring_reduces_drift_between_played_siblings(self):
        a, b, opponent = items = [item(1), item(2), item(3)]
        matches = [match(i, a, opponent) for i in range(20)] + [match(i + 20, opponent, b) for i in range(20)]
        baseline, _ = recompute_arena_ratings(items, matches)
        rows, _ = recompute_arena_ratings(items, matches, variant_pairs=[(a.md5, b.md5, .96)])
        self.assertGreater(baseline[0].elo - baseline[1].elo, 400.)
        self.assertLess(rows[0].elo - rows[1].elo, baseline[0].elo - baseline[1].elo)
        self.assertGreater(rows[0].elo, rows[1].elo)
        self.assertEqual((rows[0].wins, rows[1].losses), (20, 20))

    def test_only_played_items_recruit_one_hop_variants(self):
        a, b, c, opponent = item(1), item(2), replace(item(3, 1333.), elo=1700.), item(4)
        clone = replace(item(5), phash="f" * 16)
        a = replace(a, phash=clone.phash)
        items = [a, b, c, opponent, clone]
        matches = [match(1, a, opponent), match(2, b, c, undone=True)]
        pairs = [(a.md5, b.md5, .96), (b.md5, c.md5, .96), (clone.md5, c.md5, .96)]
        rows, scale = recompute_arena_ratings(items, matches, variant_pairs=pairs)
        self.assertGreater(rows[1].elo, b.init_elo)
        self.assertEqual(rows[2].elo, c.init_elo)
        self.assertEqual((rows, scale), recompute_arena_ratings(items, matches, variant_pairs=pairs[:1]))

    def test_variant_first_step_uses_mean_endpoint_degree_and_twice_the_precision(self):
        a, b, c, opponent = items = [item(i) for i in range(1, 5)]
        pairs = [(a.md5, sibling.md5, .96) for sibling in (b, c)]
        rows, _ = recompute_arena_ratings(items, [match(1, a, opponent)], variant_pairs=pairs, max_iter=1)
        # All priors coincide, so only the match contributes to the initial gradient.
        # Recentering cancels in the difference between the winner and an idle sibling.
        weight = (ELO_LOGIT_SCALE / 60.) ** 2 / 1.5
        curvature = (ELO_LOGIT_SCALE / BT_PRIOR_STD) ** 2 + .5 + 2 * (2 * weight)
        self.assertAlmostEqual(rows[0].elo - rows[1].elo, .5 * ELO_LOGIT_SCALE / curvature)

    def test_variant_clique_normalizes_by_active_degree(self):
        clique = [item(i) for i in range(1, 25)]
        opponent = item(25)
        pairs = [(a.md5, b.md5, .96) for a, b in combinations(clique, 2)]
        rows, _ = recompute_arena_ratings(
            [*clique, opponent], [match(1, clique[0], opponent)], variant_pairs=pairs, tol=1e-12,
        )
        # By symmetry the idle siblings exert no force on each other. Each winner edge
        # has 1/(n-1) of the precision of an isolated pair.
        degree = len(clique) - 1
        ratio = BT_PRIOR_STD ** 2 / (BT_PRIOR_STD ** 2 + degree * 60. ** 2)
        for row in rows[1:-1]:
            self.assertAlmostEqual((row.elo - ELO_CENTER) / (rows[0].elo - ELO_CENTER), ratio)

    def test_phash_group_skips_internal_variant_edge_before_degree_normalization(self):
        items, matches = strong_spring_case()
        a, b, opponent = items
        pairs = [(a.md5, opponent.md5, .97)]
        expected = recompute_arena_ratings(items, matches, variant_pairs=pairs)
        pairs.append((a.md5, b.md5, .96))
        self.assertEqual(recompute_arena_ratings(items, matches, variant_pairs=pairs), expected)

    def test_variant_solver_canonicalizes_edges_and_is_permutation_invariant(self):
        a, b, c, d, e = items = [item(i, 1250. + 80 * i) for i in range(1, 6)]
        matches = [match(1, a, d), match(2, c, a, "draw"), match(3, d, c), match(4, a, d, "right")]
        pairs = [(a.md5, b.md5, .98), (b.md5, c.md5, .97), (c.md5, e.md5, .96), (b.md5, e.md5, .99)]
        rows, scale = recompute_arena_ratings(items, matches, variant_pairs=pairs)
        pairs.extend([(b.md5, a.md5, .96), (a.md5, e.md5, .95), (c.md5, c.md5, .96),
                      (d.md5, b.md5, math.inf), (d.md5, item(6).md5, .97)])
        permuted, other_scale = recompute_arena_ratings([e, c, a, b, d], matches[::-1], variant_pairs=pairs[::-1])
        self.assertEqual({r.md5: r for r in rows}, {r.md5: r for r in permuted})
        self.assertEqual(scale, other_scale)

    def test_variant_springs_disabled_without_group_prior_or_in_replay(self):
        a, b, opponent = items = [item(1, 1400.), item(2, 1700.), item(3)]
        matches = [match(1, a, opponent)]
        pairs = [(a.md5, b.md5, .96)]
        for options in ({"group_prior_std": None}, {"group_prior_std": 0}, {"mode": "elo-replay"}):
            with self.subTest(options=options):
                self.assertEqual(recompute_arena_ratings(items, matches, variant_pairs=pairs,
                                                         variant_groups=[[a.md5, b.md5]], **options),
                                 recompute_arena_ratings(items, matches, **options))
        self.assertEqual(recompute_arena_ratings(items, [], variant_pairs=pairs), recompute_arena_ratings(items, []))
        self.assertEqual(recompute_arena_ratings(items, matches, variant_pairs=[]),
                         recompute_arena_ratings(items, matches))

    def test_unplayed_phash_clone_follows_winner_at_nine_bits(self):
        a, b, opponent = replace(item(1), phash="0" * 16), replace(item(2), phash="00000000000001FF"), item(3)
        (winner, clone, loser), _ = recompute_arena_ratings([a, b, opponent], [match(1, a, opponent)])
        self.assertGreater(winner.elo, ELO_CENTER)
        self.assertEqual((clone.matches, clone.wins, clone.losses, clone.draws), (0, 0, 0, 0))
        # At the optimum the clone's prior balances half the pair's spring force.
        ratio = (clone.elo - ELO_CENTER) / (winner.elo - ELO_CENTER)
        self.assertAlmostEqual(ratio, 200 ** 2 / (200 ** 2 + 2 * 75 ** 2), delta=1e-6)
        self.assertAlmostEqual(winner.elo + clone.elo + loser.elo, 3 * ELO_CENTER)

    def test_opposite_results_separate_played_phash_clones(self):
        a, b = [replace(item(i), phash="a" * 16) for i in (1, 2)]
        opponent = item(3)
        matches = [match(2 * i, a, opponent) for i in range(30)] + [match(2 * i + 1, opponent, b) for i in range(30)]
        (winner, loser, other), _ = recompute_arena_ratings([a, b, opponent], matches)
        self.assertGreater(winner.elo - loser.elo, 400.0)
        self.assertAlmostEqual(other.elo, ELO_CENTER)
        self.assertEqual((winner.wins, loser.losses), (30, 30))

    def test_unplayed_phash_group_restores_exact_priors_even_after_undo(self):
        a, b = replace(item(1), phash="0" * 16), item(2)
        c = replace(item(3, 1333.125), phash="00000000000003ff", elo=1600.0, matches=1)
        d = replace(item(4, 1799.875), phash=c.phash, elo=1400.0)
        items = [a, b, c, d]
        self.assertEqual(active_phash_groups(items, {0, 1}), [])
        rows, _ = recompute_arena_ratings(items, [match(1, a, b), match(2, c, a, undone=True)])
        self.assertEqual([r.elo for r in rows[2:]], [c.init_elo, d.init_elo])
        self.assertEqual([r.matches for r in rows[2:]], [0, 0])

    def test_phash_group_crosses_unplayed_bridge_and_ignores_invalid_hashes(self):
        a, b, c = [replace(item(i), phash=f"{h:016x}") for i, h in enumerate((0, 0x3f, 0xfff), 1)]
        invalid = [replace(item(i), phash=h) for i, h in enumerate(
            ("", "0" * 15, "0" * 17, "g" * 16, "+" + "0" * 15, "0_" + "0" * 14), 4)]
        items = [a, b, c, *invalid]
        self.assertEqual(active_phash_groups(items, {0, 3}), [[0, 1, 2]])
        self.assertEqual(active_phash_groups(items, [0, 2], max_bits=5), [])
        self.assertEqual(active_phash_groups(items, [0, 2], max_bits=6), [[0, 1, 2]])
        rows, _ = recompute_arena_ratings(items, [match(1, a, invalid[0])])
        self.assertGreater(rows[2].elo, ELO_CENTER)
        self.assertEqual(rows[1].elo, rows[2].elo)
        self.assertTrue(all(r.elo == r.init_elo for r in rows[4:]))

    def test_phash_group_scans_duplicate_hash_only_once(self):
        items = [ArenaItem(f"{i:032x}", i, "default", phash="f" * 16 if i <= 5000 else f"{i:016x}")
                 for i in range(1, 30001)]
        with patch("arena_data.np.bitwise_count", wraps=arena_data.np.bitwise_count) as scan:
            self.assertEqual(active_phash_groups(items, [4999, 0]), [list(range(5000))])
        scan.assert_called_once()
        # Only the seed and three low chunks (3fff, 5fff, 6fff) reach verification.
        self.assertEqual(scan.call_args.args[0].size, 4)
        timings = repeat(lambda: active_phash_groups(items, [4999]), number=1, repeat=3)
        self.assertLess(min(timings), 0.1)

    def test_phash_groups_expand_interleaved_duplicates_and_unplayed_bridges(self):
        hashes = (0xfff, 2**64 - 1, 0, 0x3f, 2**64 - 1, 0xfff, 0)
        items = [replace(item(i), phash=f"{h:016x}") for i, h in enumerate(hashes, 1)]
        items[4] = replace(items[4], phash=items[4].phash.upper())
        self.assertEqual(active_phash_groups(items, [4, 6, 5], max_bits=6), [[0, 2, 3, 5, 6], [1, 4]])
        self.assertEqual(active_phash_groups(items, [5], max_bits=0), [[0, 5]])

    def test_phash_groups_join_match_components_before_first_step(self):
        a, b = [replace(item(i), phash="a" * 16, elo=elo) for i, elo in ((1, 1600.), (2, 1400.))]
        c, d = item(3), item(4)
        rows, _ = recompute_arena_ratings([a, b, c, d], [match(1, a, c), match(2, b, d)], max_iter=0)
        for row, expected in zip(rows, [a, b, c, d], strict=True):
            self.assertAlmostEqual(row.elo, expected.elo)

    def test_three_item_spring_uses_absolute_ratings_and_full_majorizer(self):
        a, b, c = [replace(item(i, elo), phash="f" * 16) for i, elo in enumerate((1500., 1600., 1400.), 1)]
        opponent = item(4)
        # The draw and the individual priors have zero initial gradient.
        rows, _ = recompute_arena_ratings([a, b, c, opponent], [match(1, a, opponent, "draw")], max_iter=1)
        # Opposite displacements cancel, so the subsequent group shift is zero.
        step = 100.0 / ((BT_GROUP_PRIOR_STD / BT_PRIOR_STD) ** 2 + 1.0)
        self.assertAlmostEqual(rows[1].elo, b.init_elo - step)
        self.assertAlmostEqual(rows[2].elo, c.init_elo + step)

    def test_strong_phash_springs_converge_from_different_warm_starts(self):
        items, matches = strong_spring_case()
        for std, expected in ((1.0, 1538.91146961805), (5.0, 1538.77099980171)):
            # The shared default tolerance is in logits. Tighten it to compare Elo within 1e-10.
            options = dict(group_prior_std=std, max_iter=24, tol=1e-12)
            fitted, _ = recompute_arena_ratings(items, matches, **options)
            self.assertAlmostEqual(fitted[0].elo, expected, delta=1e-10)
            for start in ([r.init_elo for r in items], [1500., 1500., 1500.], [1900., 1100., 1700.],
                          [row.elo for row in fitted]):
                with self.subTest(std=std, start=start):
                    warm = [replace(row, elo=elo) for row, elo in zip(items, start, strict=True)]
                    rows, _ = recompute_arena_ratings(warm, matches, **options)
                    for row, reference in zip(rows, fitted, strict=True):
                        self.assertAlmostEqual(row.elo, reference.elo, delta=1e-10)
                    rows, _ = recompute_arena_ratings(warm, matches, group_prior_std=std, max_iter=24)
                    winner, clone, opponent = rows
                    self.assertAlmostEqual(winner.elo, expected, delta=1e-5)
                    residual = elo_expected(winner.elo, opponent.elo) - 1.0
                    spring = (winner.elo - clone.elo) * ELO_LOGIT_SCALE / (2 * std ** 2)
                    prior = [(row.elo - row.init_elo) * ELO_LOGIT_SCALE / BT_PRIOR_STD ** 2 for row in rows]
                    gradient = [prior[0] + residual + spring, prior[1] - spring, prior[2] - residual]
                    self.assertLess(max(map(abs, gradient)), 1e-7)

    def test_grouped_bt_map_is_exactly_invariant_to_item_and_match_permutations(self):
        items = [replace(item(i, 1250.0 + 80 * i), phash=f"{h:016x}")
                 for i, h in enumerate((0, 63, 4095, 2**64 - 1, 2**64 - 2, 0xaaaaaaaaaaaaaaaa), 1)]
        a, b, c, d, e, f = items
        matches = [match(1, a, d), match(2, c, f, "draw"), match(3, f, a), match(4, a, f, "right"),
                   match(5, d, c), match(6, a, d, "draw"), match(7, f, d)]
        rows, scale = recompute_arena_ratings(items, matches)
        permuted, other_scale = recompute_arena_ratings([e, c, a, f, b, d], matches[::-1])
        self.assertEqual({r.md5: r for r in rows}, {r.md5: r for r in permuted})
        self.assertEqual(scale, other_scale)

    def test_disabled_phash_spring_matches_uncoupled_bt_map_exactly(self):
        items = [item(1, 1400.0), item(2, 1650.0), item(3)]
        matches = [match(1, items[0], items[1])]
        expected, scale = recompute_arena_ratings(items, matches)
        clones = [replace(row, phash="a" * 16) for row in items]
        for std in (None, 0):
            with self.subTest(std=std), patch("arena_data.active_phash_groups") as group:
                rows, actual_scale = recompute_arena_ratings(clones, matches, group_prior_std=std)
                group.assert_not_called()
                self.assertEqual([replace(r, phash="") for r in rows], expected)
                self.assertEqual(actual_scale, scale)

    def test_expected_score_saturates_for_extreme_differences(self):
        self.assertEqual(elo_expected(0, 124000), 0.0)
        self.assertEqual(elo_expected(124000, 0), 1.0)

    def test_replay_preserves_csv_order_within_the_same_utc_millisecond(self):
        a, b, c = item(1), item(2), item(3)
        first = replace(match(2, a, b), timestamp="2026-01-01T00:00:00.123999Z")
        for stamp in (first.timestamp, "2026-01-01T03:00:00.123001+03:00"):
            with self.subTest(stamp=stamp):
                second = replace(match(1, a, c), timestamp=stamp)
                rows, _ = recompute_arena_ratings([a, b, c], [first, second], mode="elo-replay")
                self.assertEqual(rows[1].elo, 1476)
                self.assertGreater(rows[2].elo, 1476)

    def test_bt_map_recenters_disconnected_warm_starts_before_and_after_steps(self):
        a, b = [replace(item(i), elo=1600.) for i in (1, 2)]
        draws = [match(i, a, b, "draw") for i in range(1000)]
        rows, _ = recompute_arena_ratings([a, b], draws)
        for row in rows:
            self.assertAlmostEqual(row.elo, 1500., delta=1e-4)
        c, d, e = [replace(item(i, 1400. + i * 20), elo=1200.) for i in (3, 4, 5)]
        votes = [*draws, match(1, c, d), match(2, c, e), match(3, b, c, undone=True)]
        for steps in (0, 1):
            rows, _ = recompute_arena_ratings([a, b, c, d, e], votes, max_iter=steps)
            for group in (rows[:2], rows[2:]):
                self.assertAlmostEqual(sum(row.elo - row.init_elo for row in group), 0.)

    def test_bt_map_small_step_with_large_gradient_keeps_iterating(self):
        a, b, c = replace(item(1), elo=1500.00015), item(2), replace(item(3), elo=1499.99985)
        draws = [match(i, left, right, "draw") for left, right in ((a, b), (b, c)) for i in range(1000)]
        first, _ = recompute_arena_ratings([a, b, c], draws, max_iter=1)
        self.assertLess(abs(first[0].elo - a.elo) / ELO_LOGIT_SCALE, 1e-6)
        fitted, _ = recompute_arena_ratings([a, b, c], draws)
        self.assertLess(abs(fitted[0].elo - ELO_CENTER), abs(first[0].elo - ELO_CENTER))

    def test_replay_resets_state_and_uses_individual_k_in_timestamp_order(self):
        a, b, c = replace(item(1), elo=900.0, matches=100, losses=100), item(2), item(3)
        first = replace(match(2, a, b), timestamp="2026-01-01T03:00:01+03:00", k_factor=1.0)
        second = replace(match(1, c, a, "right"), timestamp="2026-01-01T00:00:02Z")
        matches = [second, match(3, a, b, undone=True), first, match(4, item(4), a)]
        result, scale = recompute_arena_ratings([a, b, c], matches, mode="elo-replay")
        residual = 1.0 / (1.0 + 10.0 ** (24 / 400))
        self.assertAlmostEqual(result[0].elo, 1524 + 48 / math.sqrt(1.25) * residual)
        self.assertEqual(result[1].elo, 1476)
        self.assertAlmostEqual(result[2].elo, 1500 - 48 * residual)
        self.assertEqual([(r.matches, r.wins, r.losses, r.draws) for r in result],
                         [(2, 2, 0, 0), (1, 0, 1, 0), (1, 0, 1, 0)])
        self.assertEqual(recompute_arena_ratings(result, matches[::-1], mode="elo-replay"), (result, scale))
        self.assertEqual(adaptive_k_factor(-1), 48)
        self.assertEqual(adaptive_k_factor(100), 16)
        self.assertAlmostEqual(elo_expected(1900, 1500), 10 / 11)
        with self.assertRaises(ValueError):
            outcome_value("skip")

    def test_bt_map_solves_pair_and_restores_unmatched_priors_exactly(self):
        a, b = item(1), item(2)
        c = replace(item(3, 1654.125), matches=1, wins=1, elo=1333.0)
        matches = [match(1, a, b), match(2, b, a, undone=True), match(3, c, item(4))]
        (winner, loser, idle), _ = recompute_arena_ratings([a, b, c], matches)
        self.assertEqual(idle.elo, c.init_elo)
        self.assertEqual((idle.matches, idle.wins), (0, 0))
        self.assertEqual((winner.matches, winner.wins, loser.matches, loser.losses), (1, 1, 1, 1))
        self.assertGreater(winner.elo, loser.elo)
        self.assertAlmostEqual(winner.elo + loser.elo, 2 * ELO_CENTER)
        expected_shift = (1 - elo_expected(winner.elo, loser.elo)) * BT_PRIOR_STD ** 2 / ELO_LOGIT_SCALE
        self.assertAlmostEqual(winner.elo - ELO_CENTER, expected_shift, delta=1e-4)
        self.assertEqual(recompute_arena_ratings([a, b, c], matches[:1])[0], [winner, loser, idle])

    def test_bt_map_is_invariant_to_match_order_and_counts_draws(self):
        a, b, c = item(1, 1320.0), item(2, 1560.0), item(3)
        matches = [match(1, a, b), match(2, a, c, "right"), match(3, c, b, "draw"), match(4, b, a)]
        rows, _ = recompute_arena_ratings([a, b, c], matches)
        permuted, _ = recompute_arena_ratings([a, b, c], matches[2:] + matches[:2])
        for row, other in zip(rows, permuted, strict=True):
            self.assertAlmostEqual(row.elo, other.elo, delta=1e-4)
        self.assertEqual([(r.matches, r.wins, r.losses, r.draws) for r in rows], [(3, 1, 2, 0), (3, 1, 1, 1), (2, 1, 0, 1)])
        self.assertAlmostEqual(sum(r.elo for r in rows), sum(r.init_elo for r in rows), delta=0.001)

    def test_bt_map_prior_pull_and_clipped_steps_from_extreme_warm_start(self):
        a, b = item(1), item(2)
        matches = [match(i, a, b) for i in range(20)]
        one, _ = recompute_arena_ratings([a, b], matches[:1])
        many, _ = recompute_arena_ratings([a, b], matches)
        strong, _ = recompute_arena_ratings([a, b], matches, prior_std=50)
        self.assertLess(one[0].elo, many[0].elo)
        self.assertLess(strong[0].elo, many[0].elo)
        warm, _ = recompute_arena_ratings([replace(a, elo=-100000), replace(b, elo=103000)], matches)
        self.assertAlmostEqual(warm[0].elo, many[0].elo, delta=1e-4)
        with self.assertRaises(ValueError):
            recompute_arena_ratings([a, b], matches, prior_std=1e-180)

    def test_warm_started_symmetric_cycle_has_zero_scores(self):
        a, b, c = replace(item(1), elo=1550.), replace(item(2), elo=1460.), replace(item(3), elo=1490.)
        matches = [match(1, a, b), match(2, b, c), match(3, c, a)]
        rows, scale = recompute_arena_ratings([a, b, c], matches)
        self.assertEqual([row.score for row in rows], [0.0, 0.0, 0.0])
        self.assertEqual(scale["std"], ELO_BOOTSTRAP_SCALE)

    def test_normalization_uses_population_std_median_and_smooth_tanh(self):
        items = [item(i, elo) for i, elo in enumerate((1000.0, 1300.0, 1500.0, 2200.0))]
        rows, scale = normalize_elo_scores(items)
        self.assertEqual(scale["center"], 1400.0)
        self.assertAlmostEqual(scale["std"], math.sqrt((500 ** 2 + 200 ** 2 + 700 ** 2) / 4))
        scores = [r.score for r in rows]
        self.assertTrue(all(-10 < score < 10 for score in scores))
        self.assertTrue(all(a < b for a, b in zip(scores, scores[1:])))
        # Grandmaster outliers stay strictly ordered inside (-10, 10) instead of clamping to a flat +10 plateau.
        tight, _ = normalize_elo_scores([item(1, 1000.0), item(2, 1500.0), item(3, 2200.0), item(4, 2600.0)], sigma_span=0.5)
        self.assertTrue(all(-10 <= r.score <= 10 for r in tight))
        self.assertLess(tight[2].score, tight[3].score)
        for same in ([], [item(1)], [item(1), item(2)]):
            rows, scale = normalize_elo_scores(same)
            self.assertEqual(scale, {"center": ELO_CENTER, "std": ELO_BOOTSTRAP_SCALE, "sigma_span": 3.0})
            self.assertTrue(all(row.score == 0 for row in rows))
        self.assertEqual(MIN_ELO_STD, 1e-3)
        for spread, expected in ((0.99e-3, ELO_BOOTSTRAP_SCALE), (1e-3, 1e-3), (1e200, 1e200)):
            rows, scale = normalize_elo_scores([item(1, -spread), item(2, spread)])
            self.assertEqual(scale["std"], expected)
            if spread < MIN_ELO_STD:
                self.assertEqual([row.score for row in rows], [0.0, 0.0])
            else:
                self.assertAlmostEqual(rows[1].score, 10.0 * math.tanh(1.0 / 3.0))

    def test_merge_updates_metadata_and_preserves_inbox_manual_and_matches(self):
        a, b = item(1), replace(item(2), gallery="streaming", source="inbox")
        manual = replace(item(3, 1278.0), source="manual")
        new = replace(a, gallery="streaming", label=1, rating="explicit", init_elo=1600.0)
        matches = [match(1, a, b)]
        rows, _ = merge_bootstrap_items([a, b, manual], [new, item(4)], matches)
        self.assertEqual([r.md5 for r in rows], [a.md5, b.md5, manual.md5, item(4).md5])
        self.assertEqual((rows[0].gallery, rows[0].label, rows[0].rating, rows[0].init_elo),
                         ("streaming", 1, "explicit", 1600))
        self.assertGreater(rows[0].elo, new.init_elo)
        self.assertLess(rows[1].elo, b.init_elo)
        self.assertEqual((rows[0].wins, rows[1].losses, rows[1].source), (1, 1, "inbox"))
        self.assertEqual((rows[2].source, rows[2].elo), ("manual", 1278.0))


class ArenaBootstrapTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.args = SimpleNamespace(rating_checkpoint=self.root / "rating.pt", seed=42, epochs=2, batch_size=2,
                                    bootstrap_output=self.root / ARENA_BOOTSTRAP_FILENAME)
        self.encoder = SimpleNamespace(device=torch.device("cpu"), signature="test", spec=SimpleNamespace(token_dim=3))
        self.rows = [ImportImage(i, "default", f"{i:032x}", f"{i:064x}", phash, i % 2, i % 4)
                     for i, phash in enumerate(("0" * 16, "0" * 15 + "1", "f" * 16, "f" * 15 + "e"), 1)]
        self.embeddings = torch.randn(4, 3, generator=torch.Generator().manual_seed(42))
        self.xy = torch.tensor([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6], [0.7, 0.8]])
        self.inputs = import_features(self.embeddings, self.xy)
        classifier = build_image_rating((), 3)
        torch.save({
            "kind": "monbooru-image-rating-v1", "classes": RATINGS[:-1], "encoder_signature": "test",
            "feature_dim": 3, "widths": [], "model": classifier.state_dict(),
        }, self.args.rating_checkpoint)

    def test_tiny_head_normalizes_only_continuous_features(self):
        head = TinyBootstrapHead(3, (8, 4), dropout=0.2).eval()
        ratings = torch.tensor([0, 3, 4, 1])
        codes = torch.nn.functional.one_hot(ratings, len(RATINGS)).float()
        normalized = torch.nn.functional.layer_norm(self.inputs, (5,))
        expected = head.head(torch.cat((normalized, codes, head.rating(ratings)), dim=1))
        self.assertEqual(expected.shape, (4, 1))
        torch.testing.assert_close(head.mean_logits(self.inputs, ratings), expected)
        torch.testing.assert_close(head(self.inputs, ratings), expected.sigmoid())
        torch.testing.assert_close(head(self.inputs), head(self.inputs, torch.full_like(ratings, 4)))

    def test_logit_mapping_clips_and_handles_constant_predictions(self):
        logits = torch.tensor([-10.0, -1.0, 1.0, 3.0, 12.0])
        torch.testing.assert_close(logits_to_init_elo(logits, 1, 2), torch.tensor([975., 1350., 1500., 1650., 2025.]))
        torch.testing.assert_close(logits_to_init_elo(logits, 1, 1e-9, center=1234), torch.full_like(logits, 1234))

    def test_missing_rating_checkpoint_fails_before_reading_images(self):
        with patch("arena_bootstrap.training_images") as images:
            for checkpoint in (None, self.root / "missing.pt", self.root):
                with self.subTest(checkpoint=checkpoint), self.assertRaisesRegex(ValueError, "rating-checkpoint"):
                    self.args.rating_checkpoint = checkpoint
                    train_arena_bootstrap(self.args, self.encoder, {}, object())
            images.assert_not_called()

    def test_failed_merge_preserves_active_checkpoint_and_cleans_staging_file(self):
        output = self.args.bootstrap_output
        output.write_bytes(b"active checkpoint")
        matches = self.root / ARENA_MATCHES_FILENAME
        matches.write_text("invalid header\n")
        before = set(self.root.iterdir())
        with (patch("arena_bootstrap.import_inputs", return_value=(self.rows, self.inputs, self.xy)),
              self.assertRaisesRegex(ValueError, "заголовок CSV")):
            train_arena_bootstrap(self.args, self.encoder, {}, None, rows=self.rows, progress=lambda text: None)
        self.assertEqual(output.read_bytes(), b"active checkpoint")
        self.assertEqual({path for path in self.root.iterdir() if path.suffix != ".lock"}, before)

    def test_directory_output_rejected_before_publication(self):
        self.args.bootstrap_output.mkdir()
        before = set(self.root.iterdir())
        with self.assertRaisesRegex(ValueError, "каталог"):
            train_arena_bootstrap(self.args, self.encoder, {}, None, rows=self.rows, progress=lambda text: None)
        self.assertEqual(set(self.root.iterdir()), before)

    def test_checkpoint_replaced_after_items_under_all_three_locks(self):
        output = self.args.bootstrap_output
        items = self.root / ARENA_ITEMS_FILENAME
        matches = self.root / ARENA_MATCHES_FILENAME
        original_replace = Path.replace
        published = []

        def check_replace(source, target):
            if target in (output, self.root / ARENA_META_FILENAME, self.root / ARENA_VALIDATION_FILENAME):
                self.assertEqual(source.parent, target.parent)
                self.assertTrue(items.is_file())
                for path in (self.root / "arena", items, matches):
                    with Path(str(path) + ".lock").open("a") as other, self.assertRaises(BlockingIOError):
                        fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
                published.append(target)
            return original_replace(source, target)

        with (patch("arena_bootstrap.import_inputs", return_value=(self.rows, self.inputs, self.xy)),
              patch.object(Path, "replace", check_replace)):
            train_arena_bootstrap(self.args, self.encoder, {}, None, rows=self.rows, progress=lambda text: None)
        self.assertEqual(published, [self.root / ARENA_META_FILENAME, self.root / ARENA_VALIDATION_FILENAME, output])

    def check_validation_split(self, source, validation):
        embeddings = torch.randn(10, 3, generator=torch.Generator().manual_seed(123))
        xy = torch.arange(20).reshape(10, 2).float() / 20
        features = import_features(embeddings, xy)

        def inputs(args, rows, encoder, model, source, *, use_oof_xy):
            self.assertTrue(use_oof_xy)
            indices = [r.image_id - 1 for r in rows]
            return rows, features[indices], xy[indices]

        with (patch("arena_bootstrap.import_inputs", side_effect=inputs),
              patch("arena_bootstrap._fit_bootstrap", wraps=arena_bootstrap._fit_bootstrap) as fit):
            train_arena_bootstrap(self.args, self.encoder, {}, source, progress=lambda text: None)
        self.assertEqual(fit.call_count, 3)
        folds = torch.cat([call.args[0] for call in fit.call_args_list[:-1]])
        self.assertCountEqual(folds.tolist(), features[:4].tolist())
        self.assertCountEqual(fit.call_args.args[0].tolist(), features[:4].tolist())

        saved = torch.load(self.args.bootstrap_output, weights_only=True)
        self.assertEqual(saved["train_images"], 4)
        self.assertCountEqual(saved["oof_logits"], [r.md5 for r in self.rows])
        logits = torch.tensor(list(saved["oof_logits"].values()), dtype=torch.float64)
        self.assertAlmostEqual(saved["logit_mean"], float(logits.mean()))
        self.assertAlmostEqual(saved["logit_std"], float(logits.std(unbiased=False)))

        items = {r.md5: r for r in read_arena_items(self.root / ARENA_ITEMS_FILENAME)}
        self.assertCountEqual(items, [r.md5 for r in self.rows + validation])
        indices = [r.image_id - 1 for r in validation]
        _, elos = predict_bootstrap_elo(saved, self.encoder, embeddings[indices], xy[indices])
        for row, elo in zip(validation, elos, strict=True):
            self.assertAlmostEqual(items[row.md5].init_elo, elo)
            self.assertEqual(items[row.md5].label, row.label)

    def test_online_validation_copy_and_phash_neighbour_are_excluded_from_fitting(self):
        source = object()
        held_out = ImportImage(5, "default", item(5).md5, item(5).sha256, "", 1)
        tagged_copy = replace(held_out, gallery="streaming", label=None, phash="5" * 16)
        external = ImportImage(7, "streaming", item(7).md5, "", "a" * 16, None)
        neighbour = ImportImage(6, "default", item(6).md5, item(6).sha256, "5" * 15 + "4", 0)
        with (patch("arena_bootstrap.training_images", return_value=[*self.rows, held_out, neighbour]),
              patch("arena_bootstrap.tagged_validation_images", return_value=[tagged_copy, external]) as tagged):
            self.check_validation_split(source, [held_out])
        tagged.assert_called_once_with(source)
        path = self.root / ARENA_VALIDATION_FILENAME
        manifest = json.loads(path.read_text())
        self.assertCountEqual(manifest["validation_md5s"], [held_out.md5, external.md5])
        expected = [(r.md5, r.phash) for r in (held_out, tagged_copy, external)]
        self.assertCountEqual(manifest["validation_samples"], [list(pair) for pair in expected])
        self.assertCountEqual(read_arena_validation(path), expected)
        self.assertIn("updated_at", manifest)

    def test_offline_regression_report_keeps_unlabelled_validation_and_phash_bridges(self):
        self.args.offline = True
        self.args.dataset = self.root / "regression.csv"
        held_out = ImportImage(5, "default", item(5).md5, item(5).sha256, "5" * 16, 1, has_validation_tag=True)
        # The labelled neighbour is 16 bits from validation, connected only through the unlabelled bridge.
        bridge = ImportImage(6, "default", item(6).md5, "", "5" * 14 + "aa", None)
        neighbour = ImportImage(7, "default", item(7).md5, item(7).sha256, "5" * 12 + "aaaa", 0)
        unlabelled = ImportImage(8, "streaming", item(8).md5, "", "a" * 16, None, has_validation_tag=True)
        other_neighbour = ImportImage(9, "default", item(9).md5, item(9).sha256, "a" * 15 + "b", 1)
        unrelated = ImportImage(10, "default", item(10).md5, "", "", None)
        with self.args.dataset.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("gallery", "image_id", "md5", "sha256", "phash", "label", "rating",
                             "meta_validation", "score_mode"))
            for row in [*self.rows, held_out, bridge, neighbour, unlabelled, other_neighbour, unrelated]:
                writer.writerow((row.gallery, row.image_id, row.md5, row.sha256, row.phash, row.label,
                                 RATINGS[row.rating], int(row.has_validation_tag), "regression"))
        self.check_validation_split(None, [held_out, unlabelled])
        self.assertCountEqual(read_arena_validation(self.root / ARENA_VALIDATION_FILENAME),
                              [(r.md5, r.phash) for r in (held_out, unlabelled)])

    def test_oof_keeps_unlabelled_bridges_and_confirmed_variants_together(self):
        rows = [replace(row, phash=h) for row, h in zip(self.rows, ("0" * 16, "0" * 12 + "ffff", "", ""))]
        bridge = replace(rows[0], image_id=5, md5=item(5).md5, phash="0" * 14 + "ff", label=None)
        (self.root / "arena-variant-groups.json").write_text(json.dumps({
            "version": 1, "dismissed": [], "groups": [{
                "id": "siblings", "primary_md5": rows[1].md5, "members": [rows[1].md5, rows[2].md5],
            }],
        }))
        with (patch("arena_bootstrap.import_inputs", return_value=(rows, self.inputs, self.xy)) as inputs,
              patch("arena_bootstrap._fit_bootstrap", wraps=arena_bootstrap._fit_bootstrap) as fit):
            train_arena_bootstrap(self.args, self.encoder, {}, None, rows=[*rows, bridge], progress=lambda _: None)
        self.assertEqual(inputs.call_args.args[1], rows)
        self.assertCountEqual([call.args[0].tolist() for call in fit.call_args_list[:-1]],
                              [self.inputs[:3].tolist(), self.inputs[3:].tolist()])

    def test_grouped_training_preserves_matches_and_predicts_inbox_elo(self):
        inbox = replace(item(5), source="inbox", gallery="streaming")
        items_path, matches_path = self.root / ARENA_ITEMS_FILENAME, self.root / ARENA_MATCHES_FILENAME
        write_arena_items(items_path, [inbox, item(1)])
        write_arena_matches(matches_path, [match(1, item(1), inbox)])
        before = matches_path.read_bytes()
        score_model = {"backbone": "fusion-v03", "encoder": "test", "oof_predictions": {"unused": [1, 2]}}
        with (patch("arena_bootstrap.import_inputs", return_value=(self.rows, self.inputs, self.xy)) as inputs,
              patch("arena_bootstrap._fit_bootstrap", wraps=arena_bootstrap._fit_bootstrap) as fit,
              patch("arena_bootstrap.REPORT_TRAINING_LOSS", True), redirect_stdout(StringIO()) as log):
            train_arena_bootstrap(self.args, self.encoder, score_model, None, rows=self.rows)
        inputs.assert_called_once_with(self.args, self.rows, self.encoder, score_model, None, use_oof_xy=True)
        self.assertIn("MONLEARNER_PROGRESS\t", log.getvalue())
        self.assertEqual(fit.call_count, 3)
        self.assertCountEqual([call.args[0].tolist() for call in fit.call_args_list[:2]],
                              [self.inputs[:2].tolist(), self.inputs[2:].tolist()])
        torch.testing.assert_close(fit.call_args.args[0], self.inputs)
        saved = torch.load(self.args.bootstrap_output, weights_only=True)
        self.assertEqual(saved["kind"], BOOTSTRAP_KIND)
        self.assertEqual(saved["train_images"], len(self.rows))
        self.assertEqual(saved["score_model"], {"backbone": "fusion-v03", "encoder": "test"})
        self.assertEqual(saved["hidden_widths"], [8])
        self.assertEqual(saved["dropout"], 0.25)
        self.assertEqual(saved["weight_decay"], 0.01)
        logits = torch.tensor([saved["oof_logits"][r.md5] for r in self.rows], dtype=torch.float64)
        self.assertAlmostEqual(saved["logit_mean"], float(logits.mean()))
        self.assertAlmostEqual(saved["logit_std"], float(logits.std(unbiased=False)))
        targets = torch.tensor([r.label for r in self.rows], dtype=torch.float32)
        self.assertEqual(saved["metrics"]["oof"], validation_metrics(logits.sigmoid(), targets, 0.5))
        rows = {row.md5: row for row in read_arena_items(items_path)}
        self.assertEqual(len(rows), 5)
        self.assertEqual(matches_path.read_bytes(), before)
        self.assertEqual((rows[inbox.md5].source, rows[inbox.md5].losses), ("inbox", 1))
        self.assertEqual(rows[item(1).md5].wins, 1)
        elos = logits_to_init_elo(logits, saved["logit_mean"], saved["logit_std"])
        for row, elo in zip(self.rows, elos.tolist(), strict=True):
            self.assertEqual(rows[row.md5].init_elo, elo)
            self.assertEqual(rows[row.md5].rating, RATINGS[row.rating])
            self.assertEqual(rows[row.md5].label, row.label)
            self.assertEqual(rows[row.md5].source, "import_dataset")

        head, metadata = load_bootstrap_model(saved, self.encoder)
        self.assertIs(metadata, saved)
        self.assertFalse(head.training)
        self.assertIsNotNone(head.image_rating)
        for ratings in (None, torch.tensor([0, 1, 2, 4])):
            predicted, init_elos = predict_bootstrap_elo(saved, self.encoder, self.embeddings, self.xy, ratings)
            expected = head.mean_logits(self.inputs, ratings).detach().flatten().double()
            self.assertEqual(predicted, expected.tolist())
            self.assertEqual(init_elos, logits_to_init_elo(expected, saved["logit_mean"], saved["logit_std"]).tolist())
            if ratings is None:
                self.assertEqual(saved["metrics"]["train"], validation_metrics(expected.sigmoid(), targets, 0.5))

    def test_offline_single_group_uses_train_predictions(self):
        rows = sorted(self.rows[:2], key=lambda row: row.label)
        self.args.offline = True
        self.args.dataset = self.root / "import.csv"
        self.args.dataset.write_text("gallery,image_id,md5,sha256,phash,label,rating\n" + "".join(
            f"{r.gallery},{r.image_id},{r.md5},{r.sha256},{r.phash},{r.label},{RATINGS[r.rating]}\n" for r in rows
        ))
        messages = []
        with (patch("arena_bootstrap.import_inputs", return_value=(rows, self.inputs[:2], self.xy[:2])) as inputs,
              patch("arena_bootstrap._fit_bootstrap", wraps=arena_bootstrap._fit_bootstrap) as fit):
            train_arena_bootstrap(self.args, self.encoder, {}, None, progress=messages.append)
        self.assertEqual(inputs.call_args.args[1], rows)
        self.assertTrue(messages)
        fit.assert_called_once()
        saved = torch.load(self.args.bootstrap_output, weights_only=True)
        self.assertIsNone(saved["metrics"]["oof"])
        self.assertEqual(saved["oof_logits"], {})
        logits, elos = predict_bootstrap_elo(saved, self.encoder, self.embeddings[:2], self.xy[:2])
        self.assertAlmostEqual(saved["logit_mean"], sum(logits) / 2)
        self.assertEqual([r.init_elo for r in read_arena_items(self.root / ARENA_ITEMS_FILENAME)], elos)

    def test_online_bootstrap_keeps_csv_in_arena_dir_with_separate_checkpoint(self):
        self.args.arena_dir = self.root / "arena"
        self.args.bootstrap_output = self.root / "models" / "custom.pt"
        self.args.hidden_widths = (6, 3)
        self.args.dropout = 0.0
        self.args.clip_z = 0.5
        source = object()
        with (patch("arena_bootstrap.training_images", return_value=self.rows) as images,
              patch("arena_bootstrap.tagged_validation_images", return_value=[]),
              patch("arena_bootstrap.import_inputs", return_value=(self.rows, self.inputs, self.xy)),
              redirect_stdout(StringIO())):
            train_arena_bootstrap(self.args, self.encoder, {}, source)
        images.assert_called_once_with(source)
        saved = torch.load(self.args.bootstrap_output, weights_only=True)
        self.assertEqual(saved["hidden_widths"], [6, 3])
        self.assertEqual(saved["dropout"], 0.0)
        self.assertEqual(saved["clip_z"], 0.5)
        self.assertFalse((self.args.bootstrap_output.parent / ARENA_ITEMS_FILENAME).exists())
        self.assertTrue((self.args.arena_dir / "arena.lock").is_file())
        rows = read_arena_items(self.args.arena_dir / ARENA_ITEMS_FILENAME)
        self.assertEqual(len(rows), len(self.rows))
        self.assertEqual(max(abs(row.init_elo - ELO_CENTER) for row in rows), ELO_BOOTSTRAP_SCALE * 0.5)
