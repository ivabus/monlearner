import csv
import io
import json
import math
import os
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

if __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import arena_data
import bench_heads as bench
import import_regressor as reg
import train
from import_model import RATINGS, import_features
from model import linear_head, normalize


class BenchmarkTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        cls.ratings = [
            train.Rating(i, f"{i:032x}", i - 7., (i * 3) % 11 - 5., "", "")
            for i in range(1, 15)
        ]
        # Exactly nine bits separate the first two images.
        cls.ratings[0] = replace(cls.ratings[0], phash="0000000000000000")
        cls.ratings[1] = replace(cls.ratings[1], phash="00000000000001ff")
        cls.embeddings = torch.randn(len(cls.ratings), 12, generator=torch.Generator().manual_seed(2))
        cls.embeddings[:, 0] = torch.arange(len(cls.ratings))
        xy = normalize(torch.tensor([(row.x, row.y) for row in cls.ratings]))
        cls.inputs = import_features(cls.embeddings, xy)
        priors = [
            arena_data.ArenaItem(row.md5, row.image_id, "default", phash=row.phash, rating=RATINGS[i % 4],
                                 init_elo=1400 + 15 * i)
            for i, row in enumerate(cls.ratings)
        ]
        cls.matches = [
            arena_data.ArenaMatch(str(i), "", a.md5, b.md5, a.image_id, b.image_id, "default", "default",
                                  "draw" if i % 7 == 0 else "right")
            for i, (a, b) in enumerate(combinations(priors[:-1], 2))
        ]
        cls.matches.append(replace(cls.matches[1], match_id="undo", outcome="left", undone=True))
        cls.items, _ = arena_data.recompute_arena_ratings(priors, cls.matches)

    def setUp(self):
        self.log = self.enterContext(redirect_stdout(io.StringIO()))

    def check_grid(self, rows, names, metrics, sort_key):
        self.assertCountEqual([row["config"] for row in rows], names)
        values = [row[sort_key] for row in rows]
        self.assertEqual(values, sorted(values))
        for row in rows:
            with self.subTest(config=row["config"]):
                for metric in (*metrics, "elapsed_s"):
                    self.assertTrue(math.isfinite(row[metric]), metric)
                self.assertGreater(row["elapsed_s"], 0)
                self.assertIn(f"{row['config']} · OOF MAE", self.log.getvalue())

    def test_xy_grid(self):
        rows = bench.benchmark_xy(self.ratings, self.embeddings, epochs=2, folds=2)
        self.assertEqual(len(rows), len(bench.XY_CONFIGS))
        self.check_grid(rows, bench.XY_CONFIGS, (
            "oof_mae_x", "oof_mae_y", "oof_mae_mean", "spearman_x", "spearman_y", "kendall_x", "kendall_y",
            "opposite_sign_mae", "residual_correlation",
        ), "oof_mae_mean")
        for row in rows:
            self.assertAlmostEqual(row["oof_mae_mean"], (row["oof_mae_x"] + row["oof_mae_y"]) / 2)

    def test_signed_diagnostics_exclude_zero_and_handle_constant_residuals(self):
        targets = torch.tensor([[-2., 2.], [1., -1.], [0., 1.], [-1., -1.]])
        errors = torch.tensor([[2., -2.], [1., -1.], [0., 0.], [6., -6.]])
        stats = bench.xy_diagnostics(targets + errors, targets)
        self.assertEqual(stats["opposite_sign_count"], 2)
        self.assertEqual(stats["opposite_sign_mae"], 1.5)
        self.assertAlmostEqual(stats["residual_correlation"], -1.)
        empty = bench.xy_diagnostics(targets[2:], targets[2:])
        self.assertIsNone(empty["opposite_sign_mae"])
        self.assertIsNone(empty["residual_correlation"])

    def test_bootstrap_resamples_whole_groups_and_pairs(self):
        losses = [2., 2., 2., 2.]
        alternative = [0., 6., 1., 5.]
        groups = [[0, 1], [2, 3]]
        self.assertEqual(bench.paired_group_bootstrap_ci(losses, alternative, groups), (1., 1.))
        self.assertEqual(bench.paired_group_bootstrap_ci(alternative, losses, groups), (-1., -1.))
        with self.assertRaises(ValueError):
            bench.paired_group_bootstrap_ci(losses, alternative, [[0, 1], [1, 2]])

    def test_regressor_grid(self):
        rows = bench.benchmark_regressor(self.items, self.matches, self.inputs, epochs=2, folds=2)
        self.assertEqual(len(rows), 6)
        self.check_grid(rows, bench.REGRESSOR_CONFIGS, (
            "oof_mae", "oof_rmse", "spearman", "kendall", "compared_mae", "pairwise_acc",
        ), "oof_mae")
        for row in rows:
            self.assertTrue(0 <= row["pairwise_acc"] <= 1)
            self.assertLessEqual(row["oof_mae"], row["oof_rmse"])

    def test_ridge_ignores_suppressed_clone_features_in_fitting_and_tuning(self):
        matches = [m for m in self.matches if self.items[1].md5 not in (m.left_md5, m.right_md5)]
        targets, weights, _ = bench.arena_partition(self.items, matches, range(12))
        self.assertEqual(weights[1], 0.)
        ratings = torch.tensor([reg.arena_import_row(item).rating for item in self.items])
        inputs = self.inputs[:12]
        changed = inputs.clone()
        changed[1] = -100 * inputs[0]
        # In these two splits, including the clone in the inner fit or validation changes the winning alpha.
        for valid in (None, [2, 11], [0, 1, 2, 4, 10]):
            with self.subTest(valid=valid):
                inner = None
                if valid is not None:
                    fit = [i for i in range(12) if i not in valid]
                    inner = fit, valid, bench.arena_partition(self.items, matches, fit)
                args = ratings[:12], targets, self.inputs[12:], ratings[12:], inner
                expected = bench.ridge_scores(inputs, *args, weights=weights)
                actual = bench.ridge_scores(changed, *args, weights=weights)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_ridge_weighted_intercept_and_empty_partition(self):
        inputs = torch.ones(3, 4)
        ratings = torch.zeros(3, dtype=torch.long)
        targets = torch.tensor([-4., 4., 9.])
        args = inputs, ratings, targets, inputs[:1], ratings[:1], None
        scores = bench.ridge_scores(*args, weights=torch.tensor([1., 3., 0.]))
        torch.testing.assert_close(scores, torch.tensor([2.]))
        empty = bench.ridge_scores(*args, weights=torch.zeros(3))
        torch.testing.assert_close(empty, torch.zeros(1))

    def test_adaptive_training_uses_only_local_priors_and_votes(self):
        # Poison the stored Elo so a full-arena warm start cannot pass unnoticed.
        items = [replace(row, elo=5000. + i) for i, row in enumerate(self.items)]
        # Leave the second member of the first pHash group without local matches.
        matches = [m for m in self.matches if items[1].md5 not in (m.left_md5, m.right_md5)]
        observed = []

        def check_fit(data, **kwargs):
            inputs, _, targets = data
            indices = inputs[:, 0].long().tolist()
            priors = [replace(items[i], elo=items[i].init_elo) for i in indices]
            rated, scale = arena_data.recompute_arena_ratings(priors, matches)
            torch.testing.assert_close(targets, torch.tensor([row.score for row in rated]))
            counts = torch.tensor([row.matches for row in rated])
            weights = reg.arena_sample_weights(counts)
            if 1 in indices:
                self.assertGreater(counts[indices.index(0)], 0)
                weights[indices.index(1)] = 0.
            torch.testing.assert_close(kwargs["weights"], weights)
            self.assertAlmostEqual(kwargs["elo_half_span"], reg.elo_half_span_from_scale(scale))
            expected = reg.training_pairs(priors, matches)
            for actual, wanted in zip(kwargs["pair_indices"], expected, strict=True):
                torch.testing.assert_close(actual, wanted)
            observed.append(set(indices))
            return original_fit(data, **kwargs)

        original_fit = reg.fit_regressor_member
        with (patch.object(reg, "fit_regressor_member", side_effect=check_fit),
              patch.object(train, "rating_groups", wraps=train.rating_groups) as grouping,
              patch.object(reg, "DEFAULT_REGRESSOR_EPOCHS", 2), patch.object(reg, "MIN_REGRESSOR_EPOCHS", 1)):
            bench.benchmark_regressor(items, matches, self.inputs, folds=2, configs=["reg-128-d0.3-b256"])
        grouping.assert_called_once_with(items)
        self.assertEqual(len(observed), 2 * 3 * 2)
        inner_sets, outer_sets = [], []
        for fold in (observed[:6], observed[6:]):
            # All three members tune before any member refits on the full outer split.
            inner_sets.extend(fold[:3])
            outer = fold[3]
            self.assertEqual(fold[3:], [outer] * 3)
            for inner in fold[:3]:
                self.assertLess(inner, outer)
            self.assertEqual(0 in outer, 1 in outer)
            outer_sets.append(outer)
        self.assertTrue(any(1 in inner for inner in inner_sets))
        self.assertCountEqual([*outer_sets[0], *outer_sets[1]], range(len(items)))

    def test_fold_parity_and_grouping(self):
        self.assertEqual(bench.benchmark_folds(self.ratings, 10, 13),
                         train.grouped_folds(train.rating_groups(self.ratings), 13))
        for count in (2, 3, 5, 10):
            folds = bench.benchmark_folds(self.ratings, count, 42)
            self.assertEqual(len(folds), count)
            self.assertTrue(any([0, 1] in fold for fold in folds))
            self.assertCountEqual([i for fold in folds for group in fold for i in group], range(len(self.ratings)))
        with self.assertRaisesRegex(ValueError, "independent"):
            bench.benchmark_folds(self.ratings[:2], 2, 42)

    def test_reports(self):
        xy = bench.benchmark_xy(self.ratings, self.embeddings, configs=["ridge", "huber"], folds=2)
        arena = bench.benchmark_regressor(self.items, self.matches, self.inputs, configs=["reg-ridge"], folds=2)
        self.assertCountEqual([row["config"] for row in xy], ["ridge", "huber"])
        table = bench.format_markdown(xy)
        lines = table.splitlines()
        self.assertEqual(len(lines), 4)
        self.assertEqual(len(set(map(len, lines))), 1)
        self.assertIn("oof_mae_mean", lines[0])
        self.assertIn(xy[0]["config"], lines[2])
        self.assertIn("—", bench.format_markdown([dict(arena[0], pairwise_acc=None)]))
        rows = xy + arena
        with patch.object(Path, "mkdir"), patch.object(Path, "open") as opened:
            stream = io.StringIO()
            opened.return_value.__enter__.return_value = stream
            bench.write_csv(Path("results.csv"), rows)
            parsed = list(csv.DictReader(io.StringIO(stream.getvalue())))
        self.assertEqual([r["config"] for r in parsed], [r["config"] for r in rows])
        self.assertEqual(float(parsed[-1]["oof_mae"]), arena[0]["oof_mae"])
        self.assertEqual(parsed[-1]["spearman_x"], "")
        with patch.object(Path, "mkdir"), patch.object(Path, "write_text") as write:
            bench.write_json(Path("results.json"), rows)
            self.assertEqual(json.loads(write.call_args.args[0]), rows)

    def test_parser_and_selection(self):
        parser = bench.make_parser()
        defaults = parser.parse_args([])
        self.assertEqual((defaults.target, defaults.backbone, defaults.folds, defaults.seed, defaults.mps_workers),
                         ("xy", "fusion-v03", 10, 42, 2))
        self.assertIsNone(defaults.configs)
        self.assertIsNone(defaults.epochs)
        args = parser.parse_args([
            "--target", "both", "--csv", "xy.csv", "--arena-dir", "arena", "--checkpoint", "xy.pt",
            "--rating-checkpoint", "rating.pt", "--cache", "cache", "--backbone", "fusion-v03-large",
            "--device", "mps", "--mps-workers", "4", "--folds", "3", "--seed", "8", "--epochs", "2",
            "--configs", "ridge", "reg-ridge", "--output-csv", "table.csv", "--output-json", "metrics.json",
            "--monembeddb-url", "https://example.org",
        ])
        self.assertEqual((args.csv, args.arena_dir, args.checkpoint, args.rating_checkpoint, args.cache),
                         tuple(map(Path, ("xy.csv", "arena", "xy.pt", "rating.pt", "cache"))))
        self.assertEqual((args.seed, args.epochs, args.folds, args.mps_workers), (8, 2, 3, 4))
        self.assertEqual(args.configs, ["ridge", "reg-ridge"])
        self.assertEqual(parser.parse_args(["--monembeddb-ssh", "host"]).monembeddb_ssh, "host")
        for flags in (["--configs", "nope"], ["--configs", "reg-ridge"], ["--folds", "1"],
                      ["--csv", "xy.csv", "--output-csv", "xy.csv"]):
            with self.subTest(flags=flags), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                bench.main(flags)

    def cli_fixture(self):
        directory = Path(self.enterContext(TemporaryDirectory()))
        encoder = bench.cache_encoder("fusion-v03", torch.device("cpu"))
        dim = encoder.spec.token_dim
        checkpoint = {
            "encoder": encoder.signature, "backbone": encoder.backbone, "blocks": list(encoder.blocks), "axes": {},
            "head": linear_head(dim).state_dict(), "oof_predictions": {self.items[0].md5: [10., -10.]},
        }
        torch.save(checkpoint, directory / "head.pt")
        arena_data.write_arena_items(directory / "arena-items.csv", self.items)
        vectors = torch.randn(len(self.items), dim, generator=torch.Generator().manual_seed(1))
        cache = train.fusion_cache_dir(directory, encoder.signature)
        cache.mkdir(parents=True)
        for row, vector in zip(self.items[:-1], vectors[:-1], strict=True):
            torch.save(vector.clone(), cache / f"{row.md5}.pt")
        return directory, [
            "--arena-dir", str(directory), "--checkpoint", str(directory / "head.pt"), "--cache", str(directory),
            "--folds", "2", "--device", "cpu", "--output-json", str(directory / "results.json"),
        ]

    def test_cli_both_uses_cache_and_checkpoint_oof_coordinates(self):
        directory, args = self.cli_fixture()
        arena_data.write_arena_matches(directory / "arena-matches.csv", self.matches)
        with (directory / "ratings.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(vars(self.ratings[0])))
            writer.writeheader()
            writer.writerows(map(vars, self.ratings))
        with (patch.object(bench, "fetch_embeddings") as fetch,
              patch.object(bench, "benchmark_regressor", wraps=bench.benchmark_regressor) as run,
              patch.object(train, "embedding_batches", side_effect=AssertionError("cache misses must not run inference"))):
            bench.main([*args, "--csv", str(directory / "ratings.csv"), "--target", "both",
                        "--configs", "ridge", "reg-ridge"])
        fetch.assert_not_called()
        self.assertEqual(self.log.getvalue().count("13/14"), 2)
        torch.testing.assert_close(run.call_args.args[2][0, -2:], torch.tensor([1., -1.]))
        results = json.loads((directory / "results.json").read_text())
        self.assertEqual([row["config"] for row in results], ["ridge", "reg-ridge"])

    def test_regressor_cli_accepts_missing_or_empty_matches(self):
        directory, args = self.cli_fixture()
        journal = directory / "arena-matches.csv"
        for empty in (False, True):
            with self.subTest(empty=empty):
                if empty:
                    journal.touch()
                bench.main([*args, "--target", "regressor", "--configs", "reg-ridge"])
                result, = json.loads((directory / "results.json").read_text())
                self.assertTrue(math.isfinite(result["oof_mae"]))
                self.assertIsNone(result["compared_mae"])
                self.assertIsNone(result["pairwise_acc"])
                self.assertEqual(journal.exists(), empty)

    def test_regressor_cli_uses_group_prior_for_reference_and_all_folds(self):
        directory, args = self.cli_fixture()
        arena_data.write_arena_matches(directory / "arena-matches.csv", self.matches)
        for settings in ({}, {"group_prior_std": 40.}, {"group_prior_std": 0}, {"group_prior_std": None}):
            with self.subTest(settings=settings):
                (directory / "arena-meta.json").write_text(json.dumps({"rating_mode": "bt-map", **settings}))
                recompute = arena_data.recompute_arena_ratings
                with patch.object(arena_data, "recompute_arena_ratings", wraps=recompute) as rate:
                    bench.main([*args, "--target", "regressor", "--configs", "reg-ridge"])
                # Full reference, cache-covered reference, then an outer and inner partition per fold.
                self.assertEqual(rate.call_count, 6)
                for call in rate.call_args_list:
                    self.assertEqual(call.kwargs["group_prior_std"],
                                     settings.get("group_prior_std", arena_data.BT_GROUP_PRIOR_STD))

    def test_validation_match_flip_cannot_change_oof_metrics(self):
        directory = Path(self.enterContext(TemporaryDirectory()))
        # An external anchor excludes the first two images. A CSV tag excludes the third.
        (directory / "arena-validation.json").write_text(json.dumps({
            "validation_samples": [("f" * 32, "0000000000000000")],
        }))
        dataset = directory / "tags.csv"
        dataset.write_text("image_id,gallery,md5,sha256,phash,meta_validation\n"
                           f"3,default,{self.items[2].md5},,,1\n")
        cross = next(m for m in self.matches if m.left_image_id == 1 and m.right_image_id == 4)

        def run(outcome):
            matches = [replace(m, outcome=outcome) if m == cross else m for m in self.matches]
            rated, _ = arena_data.recompute_arena_ratings(self.items, matches)
            arena_data.write_arena_items(directory / "arena-items.csv", rated)
            arena_data.write_arena_matches(directory / "arena-matches.csv", matches)
            items, local, group_prior_std = bench.read_arena(directory, dataset)
            self.assertEqual([item.image_id for item in items], list(range(4, 15)))
            self.assertTrue(all(m.left_image_id > 3 and m.right_image_id > 3 for m in local))
            self.assertEqual(sum(item.matches for item in items), 2 * len(local))
            row, = bench.benchmark_regressor(items, local, self.inputs[3:], configs=["reg-ridge"], folds=2,
                                             group_prior_std=group_prior_std)
            return rated[3].score, row

        first_score, first = run("left")
        second_score, second = run("right")
        self.assertNotEqual(first_score, second_score)
        for metric in ("oof_mae", "spearman", "compared_mae"):
            self.assertTrue(math.isfinite(first[metric]))
            self.assertEqual(first[metric], second[metric])

    def test_external_fetch_only_requests_misses(self):
        encoder = bench.cache_encoder("fusion-v03", torch.device("cpu"))
        directory = Path(self.enterContext(TemporaryDirectory()))
        args = bench.make_parser().parse_args(["--cache", str(directory), "--monembeddb-ssh", "host"])
        rows = self.ratings[:5]
        cache = train.fusion_cache_dir(directory, encoder.signature)
        cache.mkdir(parents=True)
        dim = encoder.spec.token_dim
        torch.save(torch.ones(dim), cache / f"{rows[0].md5}.pt")
        torch.save(torch.ones(dim + 1), cache / f"{rows[1].md5}.pt")
        (cache / f"{rows[2].md5}.pt").write_bytes(b"broken torch archive")
        torch.save(torch.full((dim,), torch.nan), cache / f"{rows[3].md5}.pt")
        with (patch.object(bench, "fetch_embeddings", return_value={rows[1].md5: torch.zeros(dim)}) as fetch,
              self.assertLogs("train", "WARNING")):
            available, embeddings = bench.load_embeddings(rows, encoder, args)
        fetch.assert_called_once_with(rows[1:], encoder, None, "host")
        self.assertEqual(available, rows[:2])
        torch.testing.assert_close(embeddings, torch.stack((torch.ones(dim), torch.zeros(dim))))

    def test_corrupt_component_cache_does_not_hide_other_local_hits(self):
        encoder = bench.cache_encoder("fusion-v03", torch.device("cpu"))
        directory = Path(self.enterContext(TemporaryDirectory()))
        args = bench.make_parser().parse_args(["--cache", str(directory)])
        rows = self.ratings[:3]
        dino = train.dino_bank(directory, encoder.dino)
        siglip = directory / encoder.siglip_signature
        fused = train.fusion_cache_dir(directory, encoder.signature)
        for folder in (dino, siglip, fused):
            folder.mkdir(parents=True)
        for row in rows:
            torch.save(torch.ones(encoder.siglip_dim), siglip / f"{row.md5}.pt")
        torch.save(torch.ones(len(encoder.dino.all_blocks) * encoder.dino.spec.token_dim), dino / f"{rows[0].md5}.pt")
        for row in rows[1:]:
            (dino / f"{row.md5}.pt").write_bytes(b"broken")
        torch.save(torch.ones(encoder.spec.token_dim), fused / f"{rows[1].md5}.pt")
        with self.assertLogs("train", "WARNING"):
            available, embeddings = bench.load_embeddings(rows, encoder, args)
        self.assertEqual(available, rows[:2])
        torch.testing.assert_close(embeddings[0], torch.zeros(encoder.spec.token_dim))
        torch.testing.assert_close(embeddings[1], torch.ones(encoder.spec.token_dim))

    def test_worker_limit_is_scoped(self):
        with patch.dict(os.environ, MONLEARNER_MPS_WORKERS="7"), patch("training_pool.os.cpu_count", return_value=8):
            self.assertEqual(bench.worker_count(torch.device("mps"), 5, 3), 3)
            self.assertEqual(bench.worker_count(torch.device("cpu"), 5, 3), 1)
            self.assertEqual(os.environ["MONLEARNER_MPS_WORKERS"], "7")

    def test_worker_snapshot_and_out_of_order_folds(self):
        def reversed_jobs(data, evaluate, jobs, workers):
            self.assertEqual(workers, 2)
            snapshot = io.BytesIO()
            torch.save(data, snapshot)
            snapshot.seek(0)
            shared = torch.load(snapshot, weights_only=True, map_location="cpu")
            for job in reversed(jobs):
                yield evaluate(shared, *job)

        for benchmark, inputs, name in (
            (bench.benchmark_xy, (self.ratings, self.embeddings), "ridge"),
            (bench.benchmark_regressor, (self.items, self.matches, self.inputs), "reg-ridge"),
        ):
            with self.subTest(name=name):
                expected, = benchmark(*inputs, configs=[name], folds=3)
                with (patch.object(bench, "parallel_training", side_effect=reversed_jobs) as pool,
                      patch("training_pool.os.cpu_count", return_value=4)):
                    actual, = benchmark(*inputs, configs=[name], folds=3, device="mps", mps_workers=2)
                pool.assert_called_once()
                del expected["elapsed_s"], actual["elapsed_s"]
                self.assertEqual(expected, actual)


if __name__ == "__main__":
    unittest.main()
