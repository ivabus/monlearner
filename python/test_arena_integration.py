import base64
import csv
import hashlib
import json
import math
import os
import subprocess
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from datetime import UTC, datetime
from io import BytesIO, StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from PIL import Image
from safetensors import safe_open

if __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import cli
from arena_bootstrap import BOOTSTRAP_KIND, TinyBootstrapHead, predict_bootstrap_elo
from arena_data import (
    ArenaItem, ArenaMatch, active_phash_groups, normalize_elo_scores, read_arena_items, read_arena_matches,
    recompute_arena_ratings, write_arena_items, write_arena_matches,
)
from images import ImageError, decode_image, md5_bytes
from import_evaluation import SAMPLE_FIELDS, evaluate_import, ranking_metrics
from import_model import (
    KERNEL_RIDGE_IMPORT, KIND, RATINGS, ImportImage, build_image_rating, build_import_regressor,
    default_import_dataset, is_regression_checkpoint, load_import_regressor, resolve_import_threshold,
)
from import_regressor import (
    IMPORT_REGRESSOR_ARCH, TWO_HEAD_REGRESSOR_ARCH, ImportRegressorEnsemble, TwoHeadRegressorEnsemble,
    choose_regression_threshold, fit_regressor_ensemble, fit_two_head_ensemble, train_import_regressor,
)
from inference import Inference, LoadedModel
from inference_graph import model_graphs
from inference_inspection import capture_head, weight_tensors
from model import BACKBONES, FUSION_PRESETS, SeparateMLPHead, atomic_save, linear_head, score_head
from train import fit_evaluated_head, fit_mlp


def setUpModule():
    unittest.addModuleCleanup(torch.set_num_threads, torch.get_num_threads())
    torch.set_num_threads(1)


class ArenaIntegrationTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.manual_seed(123)
        self.xy = self.root / "head.pt"
        self.rating = self.root / "rating.pt"
        self.output = self.root / "import.pt"
        self.report = self.root / "report.csv"
        self.bootstrap = self.root / "arena-bootstrap.pt"
        self.items = self.root / "arena-items.csv"
        self.matches = self.root / "arena-matches.csv"
        backbone = "fusion-v03"
        self.dim = BACKBONES[backbone].token_dim
        self.encoder = SimpleNamespace(
            signature="fixture", device=torch.device("cpu"), spec=BACKBONES[backbone], backbone=backbone,
            image_size=FUSION_PRESETS[backbone].image_size, dino=object(),
        )
        self.score_head = linear_head(self.dim).eval()
        self.score = {
            "encoder": self.encoder.signature, "backbone": backbone, "blocks": [12],
            "head": self.score_head.state_dict(), "axes": {"x": "X", "y": "Y"},
        }
        self.classifier = {
            "kind": "monbooru-image-rating-v1", "classes": RATINGS[:-1], "encoder_signature": self.encoder.signature,
            "feature_dim": self.dim, "widths": [], "model": build_image_rating((), self.dim).state_dict(),
        }
        torch.save(self.score, self.xy)
        torch.save(self.classifier, self.rating)
        self.rows = [ImportImage(i, "default", f"{i:032x}", f"{i:064x}", "", i % 2, i % 4) for i in range(1, 5)]
        self.vectors = {row.md5: torch.randn(self.dim) for row in self.rows}
        self.common = ["--device", "cpu", "--checkpoint", self.xy, "--rating-checkpoint", self.rating,
                       "--arena-dir", self.root, "--cache", self.root / "cache"]
        self.train = ["train-import", *self.common, "--output", self.output, "--report", self.report]
        self.make_encoder = self.enterContext(patch("cli.make_encoder", return_value=self.encoder))
        self.collect = self.enterContext(patch("import_model.collect_fusion_embeddings", return_value=self.vectors))

    def run_cli(self, *args):
        with (patch("sys.argv", ["cli.py", *map(str, args)]), patch("cli.signal.signal"),
              patch.dict(os.environ, MONBOORU_TOKEN="test"), redirect_stdout(StringIO()) as log):
            cli.main()
        return log.getvalue()

    def write_arena(self):
        items = [ArenaItem(r.md5, r.image_id, r.gallery, r.sha256, rating=RATINGS[r.rating], label=r.label)
                 for r in self.rows]
        vote = ArenaMatch("1", "2026-01-01", items[0].md5, items[1].md5, 1, 2, "default", "default", "left")
        matches = [vote, replace(vote, match_id="2", outcome="right", undone=True)]
        write_arena_items(self.items, items)
        write_arena_matches(self.matches, matches)
        return items, matches

    def test_variant_file_preserves_similarity_around_hard_spring_threshold(self):
        from arena_data import VARIANT_HARD_SIMILARITY, read_arena_variants
        from arena_variants import ARENA_VARIANTS_FILENAME, write_arena_variants

        a, b, c, d = (row.md5 for row in self.rows)
        pairs = [(a, b, 0.95996), (a, c, 0.96), (a, d, 0.96004)]
        path = self.root / ARENA_VARIANTS_FILENAME
        self.assertEqual(write_arena_variants(path, pairs), pairs)
        persisted = read_arena_variants(path)
        self.assertEqual(persisted, pairs)
        self.assertEqual([sim >= VARIANT_HARD_SIMILARITY for _, _, sim in persisted], [False, True, True])

    def test_sync_arena_variants_keeps_edges_with_missing_embeddings(self):
        from arena_data import read_arena_variants
        from arena_variants import ARENA_VARIANTS_FILENAME, write_arena_variants

        items, _ = self.write_arena()
        a, b, c, d = (item.md5 for item in items)
        removed = "f" * 32
        path = self.root / ARENA_VARIANTS_FILENAME
        write_arena_variants(path, [(a, b, 0.98), (a, c, 0.99), (b, d, 0.95123), (b, removed, 0.99)])
        cached = {a: torch.tensor([0.0, 1.0]), c: torch.tensor([1.0, 0.0]), d: torch.tensor([1.0, 0.0])}
        args = ["sync-arena-variants", "--arena-dir", self.root, "--cache", self.root / "cache",
                "--device", "cpu", "--no-recompute"]
        with patch("arena_variants._load_local_cached_embeddings", return_value=cached) as load:
            self.run_cli(*args)
            self.assertEqual({item.md5 for item in load.call_args.args[0]}, {a, b, c, d})
            self.assertEqual(read_arena_variants(path), [(a, b, 0.98), (b, d, 0.95123), (c, d, 1.0)])

            cached[b] = cached[a]
            self.run_cli(*args)
        self.assertEqual(read_arena_variants(path), [(a, b, 1.0), (c, d, 1.0)])

    def regression_checkpoint(self):
        head = ImportRegressorEnsemble(self.dim, (8, 4), 2, .2).eval()
        with torch.no_grad():
            for member in head.members:
                member.head[-2].weight.zero_()
                member.head[-2].bias.fill_(-1.1)
        saved = {
            "kind": KIND, "score_model": self.score, "import_architecture": IMPORT_REGRESSOR_ARCH,
            "model": head.state_dict(), "hidden_widths": [8, 4], "ensemble_size": 2, "dropout": .2,
            "image_rating": self.classifier, "pairwise_weight": .25, "elo_scale": {"center": 1500.},
            "threshold": -6.,
        }
        torch.save(saved, self.output)
        return saved

    def worker(self, **options):
        worker = Inference(SimpleNamespace(
            checkpoint=self.xy, import_checkpoint=self.output, cache=self.root / "cache",
            device="cpu", weights=None, **options,
        ))
        self.addCleanup(worker.close)
        return worker

    def bootstrap_checkpoint(self):
        saved = {
            "kind": BOOTSTRAP_KIND, "score_model": self.score, "image_rating": self.classifier,
            "model": TinyBootstrapHead(self.dim).state_dict(), "hidden_widths": [8], "dropout": .25,
            "logit_mean": .1, "logit_std": .7, "elo_center": 1500., "elo_scale": 150., "clip_z": 3.5,
        }
        atomic_save(saved, self.bootstrap)
        return saved

    def test_arena_parser_defaults_and_external_source_exclusion(self):
        parser = cli.make_parser()
        args = parser.parse_args(["init-arena"])
        self.assertEqual((args.device, args.cache, args.embed_batch_size, args.workers), ("auto", cli.DEFAULT_CACHE, 2, 4))
        self.assertEqual((args.checkpoint, args.rating_checkpoint, args.arena_dir),
                         (cli.DEFAULT_CHECKPOINT, cli.ROOT / ".monlearner/rating-model.pt", cli.ROOT / ".monlearner"))
        self.assertEqual((args.bootstrap_output, args.dataset, args.offline), (None, None, False))
        self.assertEqual((args.hidden_widths, args.dropout, args.weight_decay, args.epochs, args.lr, args.batch_size,
                          args.clip_z, args.prior_std, args.seed), ((8,), .25, .01, 25, .0003, 32, 3.5, None, 42))
        recompute = parser.parse_args(["recompute-arena"])
        self.assertEqual((recompute.mode, recompute.prior_std, recompute.arena_dir), ("bt-map", 200., args.arena_dir))
        with self.assertRaises(SystemExit), redirect_stderr(StringIO()):
            parser.parse_args(["init-arena", "--monembeddb-url", "http://example.test", "--monembeddb-ssh", "host"])
        with self.assertRaises(SystemExit), redirect_stderr(StringIO()):
            self.run_cli("init-arena", "--offline", "--monembeddb-ssh", "host")

    def test_init_arena_web_online_flags_and_custom_output(self):
        output = self.root / "models" / "custom.pt"
        weights = self.root / "encoder.safetensors"
        with (patch("arena_bootstrap.training_images", return_value=self.rows) as images,
              patch("arena_bootstrap.tagged_validation_images", return_value=[])):
            self.run_cli("init-arena", *self.common, "--bootstrap-output", output, "--weights", weights,
                         "--monbooru-url", "https://example.test", "--monembeddb-ssh", "embed",
                         "--hidden-widths", 6, 3, "--dropout", .05, "--weight-decay", .02,
                         "--epochs", 1, "--lr", .001, "--batch-size", 2, "--clip-z", 2, "--prior-std", 150,
                         "--seed", 10, "--embed-batch-size", 3, "--workers", 1)
        self.assertEqual(images.call_args.args[0].url, "https://example.test")
        self.assertEqual(self.make_encoder.call_args.args[-1], weights)
        self.assertFalse(self.make_encoder.call_args.kwargs["local_files_only"])
        self.assertEqual(self.collect.call_args.kwargs["external"], (None, "embed"))
        saved = torch.load(output, weights_only=True)
        self.assertEqual((saved["kind"], saved["hidden_widths"], saved["clip_z"]), (BOOTSTRAP_KIND, [6, 3], 2.))
        self.assertEqual(len(read_arena_items(self.items)), len(self.rows))
        self.assertFalse(self.bootstrap.exists())
        with (patch("arena_bootstrap.training_images", return_value=self.rows),
              patch("arena_bootstrap.tagged_validation_images", return_value=[])):
            self.run_cli("init-arena", *self.common, "--epochs", 1)
        self.assertEqual(json.loads((self.root / "arena-meta.json").read_text())["prior_std"], 150.)

    def test_init_arena_web_offline_dataset_and_default_output(self):
        dataset = self.root / "offline.csv"
        dataset.write_text("gallery,image_id,md5,sha256,phash,label,rating\n" + "".join(
            f"{r.gallery},{r.image_id},{r.md5},{r.sha256},,{r.label},{RATINGS[r.rating]}\n" for r in self.rows
        ))
        with patch("cli.Monbooru") as remote:
            self.run_cli("init-arena", *self.common, "--offline", "--dataset", dataset,
                         "--monbooru-config", self.root / "missing.json", "--epochs", 1)
        remote.assert_not_called()
        self.assertTrue(self.make_encoder.call_args.kwargs["local_files_only"])
        self.assertTrue(self.collect.call_args.kwargs["cache_only"])
        self.assertEqual(torch.load(self.bootstrap, weights_only=True)["train_images"], 4)
        self.assertCountEqual([item.md5 for item in read_arena_items(self.items)], self.vectors)

    def test_init_arena_checks_journal_before_training_and_again_at_publication(self):
        items, matches = self.write_arena()
        played, _ = recompute_arena_ratings(items, matches)
        write_arena_items(self.items, played)
        self.bootstrap.write_bytes(b"previous")
        before = self.items.read_bytes()
        self.matches.unlink()
        with redirect_stderr(StringIO()) as error, self.assertRaises(SystemExit):
            self.run_cli("init-arena", *self.common)
        self.assertIn("arena-matches.csv", error.getvalue())
        self.make_encoder.assert_not_called()

        def lose_journal(_source):
            write_arena_matches(self.matches, [])
            return self.rows

        write_arena_matches(self.matches, matches)
        with (patch("arena_bootstrap.training_images", side_effect=lose_journal),
              patch("arena_bootstrap.tagged_validation_images", return_value=[]),
              redirect_stderr(StringIO()) as error, self.assertRaises(SystemExit)):
            self.run_cli("init-arena", *self.common, "--epochs", 1)
        self.assertIn("arena-matches.csv", error.getvalue())
        self.assertEqual(self.items.read_bytes(), before)
        self.assertEqual(self.bootstrap.read_bytes(), b"previous")
        for name in ("arena-meta.json", "arena-validation.json"):
            self.assertFalse((self.root / name).exists())

    def test_init_arena_checks_metadata_with_unplayed_items(self):
        self.write_arena()
        self.matches.write_bytes(b"")
        meta = self.root / "arena-meta.json"
        for state in ({"pending_bt_matches": 1}, {"last_recomputed_match_id": "vote"}):
            meta.write_text(json.dumps(state))
            with self.subTest(state=state), redirect_stderr(StringIO()) as error, self.assertRaises(SystemExit):
                self.run_cli("init-arena", *self.common)
            self.assertIn("arena-matches.csv", error.getvalue())
            self.assertEqual(json.loads(meta.read_text()), state)
        self.make_encoder.assert_not_called()

    def test_matchmaking_modes_round_trip_through_csv_and_bt_map(self):
        modes = ("placement", "gauntlet", "cold_spots", "disputes", "redemption", "same_artist")
        _, votes = self.write_arena()
        matches = [replace(votes[0], match_id=str(i), mode=mode) for i, mode in enumerate(modes, 1)]
        write_arena_matches(self.matches, matches)
        self.assertEqual(read_arena_matches(self.matches), matches)

        self.run_cli("recompute-arena", "--arena-dir", self.root, "--mode", "bt-map")
        self.assertEqual(read_arena_matches(self.matches), matches)
        left, right, *_ = read_arena_items(self.items)
        self.assertEqual((left.wins, right.losses), (len(modes), len(modes)))
        self.assertGreater(left.elo, left.init_elo)
        self.assertLess(right.elo, right.init_elo)

    def test_recompute_modes_ignore_undone_matches_and_preserve_log(self):
        for mode in ("bt-map", "elo-replay"):
            with self.subTest(mode=mode):
                items, matches = self.write_arena()
                original = self.matches.read_bytes()
                log = self.run_cli("recompute-arena", "--arena-dir", self.root, "--mode", mode, "--prior-std", 110)
                expected, scale = recompute_arena_ratings(items, matches, mode=mode, prior_std=110)
                self.assertEqual(read_arena_items(self.items), expected)
                self.assertEqual(self.matches.read_bytes(), original)
                for field in (mode, "4 изображений", "1 активных матчей", f"Elo {scale['center']:.1f}"):
                    self.assertIn(field, log)
        self.make_encoder.assert_not_called()

    def test_frozen_elo_scale_survives_pool_shifts_and_singletons(self):
        items, matches = self.write_arena()
        anchor = {"center": 1450., "std": 100., "sigma_span": 2.}
        singleton, scale = normalize_elo_scores(items[:1], anchor_scale=anchor)
        self.assertEqual(scale, anchor)
        self.assertAlmostEqual(singleton[0].score, 10. * math.tanh(50. / 200.))
        extra = [ArenaItem(f"{i:032x}", i, "default", init_elo=2200.) for i in range(5, 11)]
        for mode in ("bt-map", "elo-replay"):
            with self.subTest(mode=mode):
                initial, _ = recompute_arena_ratings(items, matches, mode=mode, anchor_scale=anchor)
                shifted, scale = recompute_arena_ratings(items + extra, matches, mode=mode, anchor_scale=anchor)
                self.assertEqual(scale, anchor)
                self.assertEqual(shifted[:len(items)], initial)
                self.assertAlmostEqual(shifted[-1].score, 10. * math.tanh((2200. - 1450.) / 200.))
                for row in initial:
                    self.assertAlmostEqual(row.score, 10. * math.tanh((row.elo - 1450.) / 200.))

    def test_large_finite_elo_spread_does_not_saturate_scores(self):
        for spread in (4e307, sys.float_info.max):
            items = [ArenaItem(str(i), i, "default", elo=elo) for i, elo in enumerate((-spread, spread), 1)]
            rows, scale = normalize_elo_scores(items)
            self.assertEqual(scale["std"], spread)
            self.assertAlmostEqual(rows[0].score, -10 * math.tanh(1 / 3))
            self.assertAlmostEqual(rows[1].score, 10 * math.tanh(1 / 3))
        rows, scale = normalize_elo_scores([items[0], items[1], items[1], items[1]])
        self.assertEqual(scale["center"], sys.float_info.max)
        self.assertAlmostEqual(scale["std"] / sys.float_info.max, 3 ** .5 / 2)
        self.assertAlmostEqual(rows[0].score, 10 * math.tanh(-4 / (3 * 3 ** .5)))
        self.assertEqual(rows[1].score, 0.)

    def test_image_axis_limit_applies_to_width_and_height(self):
        for size in ((32768, 1), (1, 32768), (32769, 1), (1, 32769)):
            with self.subTest(size=size):
                data = BytesIO()
                Image.new("RGB", size).save(data, format="PNG")
                if max(size) == 32768:
                    self.assertEqual(decode_image(data.getvalue()).size, size)
                else:
                    with self.assertRaisesRegex(ImageError, "32768"):
                        decode_image(data.getvalue())

    def test_cached_phash_groups_follow_active_seeds_and_keep_unplayed_bridges(self):
        items = [ArenaItem(str(i), i, "default", phash=f"{h:016x}")
                 for i, h in enumerate((0, 3, 15, 2**64 - 1, 2**64 - 2), 1)]
        first = active_phash_groups(items, [0], max_bits=2)
        self.assertEqual(first, [[0, 1, 2]])
        first[0].clear()
        played = [replace(item, matches=1) for item in items]
        with patch("arena_data.np.bitwise_count", side_effect=AssertionError("unexpected rescan")):
            self.assertEqual(active_phash_groups(played, [2], max_bits=2), [[0, 1, 2]])
        self.assertEqual(active_phash_groups(items, [3], max_bits=2), [[3, 4]])
        self.assertEqual(active_phash_groups(items, [0, 4], max_bits=1), [[3, 4]])
        self.assertEqual(active_phash_groups(items[::-1], [4], max_bits=2), [[2, 3, 4]])

    def test_bt_counts_reset_and_follow_each_endpoint_after_group_sorting(self):
        items, votes = self.write_arena()
        items = [replace(item, phash="a" * 16, matches=8, wins=5, losses=2, draws=1) for item in items]
        vote = votes[0]
        votes.extend([replace(vote, right_md5=items[2].md5, outcome="right"),
                      replace(vote, left_md5=items[2].md5, outcome="draw"),
                      replace(vote, right_md5="f" * 32)])
        rows, _ = recompute_arena_ratings(items[::-1], votes)
        self.assertEqual([(r.matches, r.wins, r.losses, r.draws) for r in rows],
                         [(0, 0, 0, 0), (2, 1, 0, 1), (2, 0, 1, 1), (2, 1, 1, 0)])

    def test_invalid_frozen_scales_and_underflowing_priors(self):
        anchor = {"center": 1500., "std": 150., "sigma_span": 3.}
        for scale in ({}, dict(anchor, center=float("nan")), dict(anchor, std=0), dict(anchor, std=True),
                      dict(anchor, sigma_span=-1), dict(anchor, sigma_span=float("inf")),
                      dict(anchor, std=1e308), dict(anchor, std=1e-250, sigma_span=1e-250)):
            with self.subTest(scale=scale), self.assertRaises(ValueError):
                normalize_elo_scores([], anchor_scale=scale)
        for name in ("prior_std", "group_prior_std"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                recompute_arena_ratings([], [], **{name: 1e300})
        for disabled in (None, 0.):
            self.assertEqual(recompute_arena_ratings([], [], group_prior_std=disabled)[0], [])

    def test_smart_mode_votes_round_trip(self):
        _, matches = self.write_arena()
        vote = replace(matches[0], mode="smart")
        write_arena_matches(self.matches, [vote])
        self.assertEqual(read_arena_matches(self.matches), [vote])

    def test_training_defaults_resolved_by_architecture(self):
        defaults = cli.make_parser().parse_args(["train-import"])
        self.assertFalse(defaults.no_oof)
        self.assertEqual((defaults.architecture, defaults.epochs, defaults.lr, defaults.hidden_widths),
                         ("mlp", None, None, None))
        self.assertEqual((defaults.ensemble_size, defaults.dropout, defaults.pairwise_weight, defaults.match_weight_alpha,
                          defaults.recompute_arena), (1, .3, 1., 2., "bt-map"))
        self.assertIsNone(defaults.batch_size)
        self.assertIsNone(defaults.binary_aux_weight)
        self.assertIsNone(defaults.label_smoothing)
        for architecture in ("mlp", "rbf", "regressor"):
            with self.subTest(architecture=architecture), patch("cli.train_import") as train:
                self.run_cli(*self.train, "--architecture", architecture)
                args = train.call_args.args[0]
                expected = (None, .0003, (256, 256)) if architecture == "regressor" else (40, .00015, (32, 32))
                self.assertEqual((args.epochs, args.lr, args.hidden_widths), expected)
                self.assertEqual(args.batch_size, 512 if architecture == "regressor" else 32)
                self.assertEqual(args.binary_aux_weight, .15 if architecture == "regressor" else 0.)
                self.assertEqual(args.label_smoothing, .05 if architecture == "regressor" else 0.)
                if architecture == "regressor":
                    self.assertEqual((args.played_weight, args.unplayed_weight), (4., 1.))

    def test_regressor_training_overrides_and_validation(self):
        flags = [*self.train, "--architecture", "regressor"]
        with patch("cli.train_import") as train:
            self.run_cli(*flags, "--batch-size", 64, "--played-weight", 0, "--unplayed-weight", .5)
            args = train.call_args.args[0]
            self.assertEqual((args.batch_size, args.played_weight, args.unplayed_weight), (64, 0., .5))
        for flag, value in (("--played-weight", -1), ("--played-weight", "nan"), ("--unplayed-weight", 0),
                            ("--unplayed-weight", "inf"), ("--dropout", -0.1), ("--dropout", 1)):
            with self.subTest(flag=flag, value=value), redirect_stderr(StringIO()) as error:
                with self.assertRaises(SystemExit):
                    self.run_cli(*flags, flag, value)
                self.assertIn(flag, error.getvalue())

    def test_regressor_online_and_offline_train_from_arena(self):
        for offline in (False, True):
            with self.subTest(offline=offline):
                items, matches = self.write_arena()
                flags = ["--offline"] if offline else ["--monembeddb-url", "http://embed.test"]
                with (patch("import_regressor.tagged_validation_images", return_value=[self.rows[-1]]) as tagged,
                      patch("cli.read_import_dataset", side_effect=AssertionError("unexpected classification CSV"))):
                    self.run_cli(*self.train, "--architecture", "regressor", "--calibration-dataset", self.output,
                                 "--epochs", 1, "--lr", .001, "--hidden-widths", 5, "--ensemble-size", 2,
                                 "--dropout", .05, "--pairwise-weight", .4, "--match-weight-alpha", .75, *flags)
                self.assertEqual(tagged.call_count, int(not offline))
                self.assertEqual(self.make_encoder.call_args.kwargs["local_files_only"], offline)
                self.assertEqual(self.collect.call_args.kwargs["cache_only"], offline)
                saved = torch.load(self.output, weights_only=True)
                self.assertEqual((saved["train_images"], saved["validation_images"]), (4, 0) if offline else (3, 1))
                self.assertEqual((saved["ensemble_epochs"], saved["learning_rate"], saved["hidden_widths"]), ([1, 1], .001, [5]))
                self.assertEqual((saved["dropout"], saved["pairwise_weight"], saved["match_weight_alpha"]), (.05, .4, .75))
                self.assertEqual((saved["batch_size"], saved["played_weight"], saved["unplayed_weight"]), (512, 4., 1.))
                self.assertEqual(saved["xy_checkpoint_sha256"], hashlib.sha256(self.xy.read_bytes()).hexdigest())
                self.assertEqual(saved["import_architecture"], TWO_HEAD_REGRESSOR_ARCH)
                self.assertTrue(saved["has_rank"])
                expected, _ = recompute_arena_ratings(items, matches)
                self.assertEqual(read_arena_items(self.items), expected)
                # The online run holds out the last item for validation.
                _, scale = recompute_arena_ratings(items if offline else items[:-1], matches)
                self.assertEqual(saved["elo_scale"], scale)
                with self.report.open() as stream:
                    report = {row["md5"]: row for row in csv.DictReader(stream)}
                self.assertEqual(report[items[0].md5]["matches"], "1")
                self.assertEqual(report[items[1].md5]["score_mode"], "regression")
                self.assertLess(float(report[items[1].md5]["target_score"]), 0.)

    def test_offline_regressor_accepts_unlabelled_validation_csv_and_skips_recompute(self):
        self.write_arena()
        before = self.items.read_bytes()
        dataset = self.root / "tags.csv"
        row = self.rows[-1]
        dataset.write_text("gallery,image_id,md5,sha256,phash,meta_validation\n"
                           f"default,{row.image_id},{row.md5},{row.sha256},,1\n")
        self.run_cli(*self.train, "--architecture", "regressor", "--offline", "--dataset", dataset,
                     "--epochs", 1, "--hidden-widths", 5, "--ensemble-size", 1, "--recompute-arena", "none")
        self.assertEqual(self.items.read_bytes(), before)
        self.assertEqual(torch.load(self.output, weights_only=True)["validation_samples"], [(row.md5, "")])
        with self.report.open(newline="") as stream:
            for prediction in csv.DictReader(stream):
                self.assertEqual(float(prediction["import_std"]), 0.)
                self.assertEqual(float(prediction["train_import_std"]), 0.)

    def test_offline_regressor_does_not_rediscover_dataset_after_path_checks(self):
        self.write_arena()
        with patch("import_model.default_import_dataset", wraps=default_import_dataset) as select:
            self.run_cli(*self.train, "--architecture", "regressor", "--offline", "--no-oof",
                         "--epochs", 1, "--hidden-widths", 5, "--ensemble-size", 1)
        select.assert_called_once_with(self.root / "import-validation.csv", self.root / "import-training.csv",
                                       require_binary_labels=False)

    def test_failed_checkpoint_replacement_preserves_explicit_report(self):
        self.write_arena()
        dataset, calibration = self.root / "train.csv", self.root / "calibration.csv"
        for path, rows in ((dataset, self.rows[:2]), (calibration, self.rows[2:])):
            path.write_text("gallery,image_id,md5,sha256,phash,label,rating\n" + "".join(
                f"default,{r.image_id},{r.md5},{r.sha256},,{r.label},{RATINGS[r.rating]}\n" for r in rows
            ))
        replace_file = os.replace

        def fail_checkpoint(src, dst):
            if Path(dst) == self.output:
                raise OSError("checkpoint replacement failed")
            return replace_file(src, dst)

        self.output.write_bytes(b"previous model")
        self.report.write_bytes(b"previous report")
        for architecture in ("mlp", "regressor"):
            with (self.subTest(architecture=architecture), patch("model.os.replace", side_effect=fail_checkpoint),
                  redirect_stderr(StringIO()) as error, self.assertRaises(SystemExit)):
                self.run_cli(*self.train, "--architecture", architecture, "--offline", "--dataset", dataset,
                             "--calibration-dataset", calibration, "--epochs", 1, "--hidden-widths", 5)
            self.assertIn("checkpoint replacement failed", error.getvalue())
            self.assertEqual(self.output.read_bytes(), b"previous model")
            self.assertEqual(self.report.read_bytes(), b"previous report")

    def test_no_oof_cli_fixed_epochs_train_only_threshold_and_report(self):
        items, _ = self.write_arena()
        with (patch("import_regressor.tagged_validation_images", return_value=self.rows[2:]),
              patch("import_regressor.grouped_folds", side_effect=AssertionError("unexpected OOF")),
              patch("import_regressor.fit_two_head_ensemble", wraps=fit_two_head_ensemble) as fit,
              patch("import_regressor.choose_regression_threshold", wraps=choose_regression_threshold) as choose):
            log = self.run_cli(*self.train, "--architecture", "regressor", "--no-oof", "--epochs", 1,
                               "--ensemble-size", 2, "--hidden-widths", 5)
        fit.assert_called_once()
        self.assertEqual(len(fit.call_args.args[0]), 2)
        saved = torch.load(self.output, weights_only=True)
        self.assertTrue(saved["oof_skipped"])
        self.assertEqual(saved["threshold_source"], "train")
        self.assertIn("ВНИМАНИЕ", log)
        self.assertEqual(saved["threshold_selection"]["kind"], "train_balanced_accuracy")
        self.assertEqual(saved["oof_predictions"], {})
        self.assertIsNone(saved["metrics"]["oof"])
        self.assertIsNone(saved["metrics"]["tag_oof"])
        self.assertFalse(saved["evaluation"]["oof_threshold_tuned_on_same_predictions"])
        for key in ("oof_folds", "oof_images", "oof_workers"):
            self.assertEqual(saved["evaluation"][key], 0)
        with self.report.open(newline="") as stream:
            report = {row["md5"]: row for row in csv.DictReader(stream)}
        self.assertEqual(set(report), {item.md5 for item in items})
        for i, item in enumerate(items):
            row = report[item.md5]
            self.assertEqual(row["oof_fold"], "")
            self.assertEqual(row["meta_validation"], str(int(i >= 2)))
            self.assertEqual(row["import_score"], row["train_import_score"])
            self.assertEqual(row["import_std"], row["train_import_std"])
            self.assertGreater(float(row["import_std"]), 0)
        train_scores = torch.tensor([float(report[item.md5]["import_score"]) for item in items[:2]])
        expected = train_scores, torch.tensor([1, 0])
        choose.assert_called_once()
        torch.testing.assert_close(choose.call_args.args, expected)
        self.assertEqual((saved["threshold"], saved["uncertainty_band"]), choose_regression_threshold(*expected))
        for name in ("train", "validation"):
            stats = saved["metrics"][name]
            self.assertEqual(stats["images"], 2)
            for key in ("by_rating", "positive_xy", "mean_member_std", "roc_auc", "precision_at_k", "pairwise_accuracy"):
                self.assertIn(key, stats)
        for text in ("(train)", "(validation)", "MedAE", "P90", "R²", "Spearman", "Bias", "ROC-AUC", "AP",
                     "BalAcc", "F1", "Prec", "Rec", "P@50", "Auto-Prec", "general", "X>0,Y>0"):
            self.assertIn(text, log)

    def test_joint_training_exports_only_v06_regressor_tensors(self):
        for no_oof in (False, True):
            with self.subTest(no_oof=no_oof):
                self.check_v06_export(no_oof)

    def check_v06_export(self, no_oof):
        rust = Path(__file__).resolve().parents[1] / "rust-infer"
        spec = json.loads((rust / "model/architecture-v0.6.json").read_text())
        self.encoder.signature = spec["encoder_signature"]
        torch.save(dict(self.classifier, encoder_signature=self.encoder.signature), self.rating)
        score = dict(self.score, encoder=self.encoder.signature, image_size=spec["image_size"],
                     head_kind=spec["head_kind"], architecture_version=spec["xy_version"],
                     head=SeparateMLPHead(self.dim, hidden_width=spec["head_hidden"]).state_dict(),
                     hidden_widths=[spec["head_hidden"]] * 2)
        items, matches = self.write_arena()
        args = cli.make_parser().parse_args([*map(str, self.train), "--offline", "--architecture", "regressor",
                                             "--epochs", "2", "--lr", ".001", "--hidden-widths", "8",
                                             "--ensemble-size", "2", *(["--no-oof"] if no_oof else [])])
        args.xy_checkpoint_sha256 = "fixture"
        with redirect_stdout(StringIO()):
            train_import_regressor(args, self.encoder, score, None, items=items, matches=matches, binary_aux_weight=.15)
        saved = torch.load(self.output, weights_only=True)
        self.assertEqual(saved["oof_skipped"], no_oof)
        self.assertEqual(saved["threshold_source"], "holdout" if no_oof else "oof")
        expected = TwoHeadRegressorEnsemble(self.dim, (8,), 2)
        expected.load_state_dict(saved["model"], strict=True)
        asset = self.root / "head.safetensors"
        subprocess.run([sys.executable, rust / "export_head.py", "--architecture", "0.6",
                        "--import-checkpoint", self.output, "--output", asset], check=True, stdout=subprocess.PIPE)
        with safe_open(asset, framework="pt") as exported:
            self.assertEqual(exported.metadata()["import_score_mode"], "regression")
            self.assertEqual(exported.metadata()["import_rating"], TWO_HEAD_REGRESSOR_ARCH)
            self.assertEqual(json.loads(exported.metadata()["import_threshold"]), saved["threshold"])
            self.assertEqual(json.loads(exported.metadata().get("import_band", "null")), saved["uncertainty_band"])
            self.assertEqual({key for key in exported.keys() if key.startswith("import.")},
                             {f"import.{key}" for key in expected.state_dict()})
            for key, tensor in saved["model"].items():
                torch.testing.assert_close(exported.get_tensor(f"import.{key}"), tensor, rtol=0, atol=0)

    def test_offline_classifiers_skip_regression_and_unlabelled_reports(self):
        fallback = self.root / "import-training.csv"
        report = self.root / "import-validation.csv"
        header = "gallery,image_id,md5,sha256,phash,label,rating,score_mode\n"
        row = self.rows[0]
        prefix = f"default,{row.image_id},{row.md5},{row.sha256},,"
        fallback.write_text(header + prefix + "1,general,classification\n")
        os.utime(fallback, (1, 1))
        for mode, label in (("regression", ""), ("regression", "1"), ("classification", "")):
            with self.subTest(mode=mode, label=label):
                report.write_text(header + prefix + f"{label},general,{mode}\n")
                self.assertEqual(default_import_dataset(report, fallback), fallback)
                self.assertEqual(default_import_dataset(report, fallback, require_binary_labels=False), report)
        report.write_text(header + prefix + "1,general,classification\n")
        self.assertEqual(default_import_dataset(report, fallback), report)
        report.write_text(header + prefix + ",general,regression\n")
        for architecture in ("mlp", "rbf"):
            with (self.subTest(architecture=architecture), patch("cli.DEFAULT_IMPORT_REPORT", report),
                  patch("cli.DEFAULT_IMPORT_DATASET", fallback), patch("cli.train_import") as train):
                self.run_cli(*self.train, "--offline", "--architecture", architecture)
                self.assertEqual(train.call_args.args[0].dataset, fallback)
                self.assertEqual([r.label for r in train.call_args.kwargs["rows"]], [1])

    def test_budget_metrics_split_boundary_ties_by_expected_hits(self):
        scores = torch.tensor([3., 1., 1., 1., -2.])
        labels = torch.tensor([1., 0., 0., 1., 0.])
        for order in (torch.arange(5), torch.tensor([4, 3, 0, 1, 2])):
            metrics = ranking_metrics(scores[order], labels[order], (1, 2, 4, 10))
            self.assertEqual(metrics["1"], {"reviewed": 1, "precision": 1., "recall": .5, "ndcg": 1.})
            self.assertAlmostEqual(metrics["2"]["precision"], 2 / 3)
            self.assertAlmostEqual(metrics["2"]["recall"], 2 / 3)
            self.assertAlmostEqual(metrics["2"]["ndcg"], (1 + (1 / 3) / math.log2(3)) / (1 + 1 / math.log2(3)))
            self.assertEqual({k: v for k, v in metrics["4"].items() if k != "ndcg"},
                             {"reviewed": 4, "precision": .5, "recall": 1.})
            self.assertGreater(metrics["4"]["ndcg"], 0.8)
            self.assertEqual({k: v for k, v in metrics["10"].items() if k != "ndcg"},
                             {"reviewed": 5, "precision": .4, "recall": 1.})
            self.assertAlmostEqual(metrics["10"]["ndcg"], metrics["4"]["ndcg"])

    def test_evaluation_rejects_nonfinite_variants_and_json_before_publish(self):
        saved = self.regression_checkpoint()
        saved["no_rating_model"] = saved["model"]
        args = SimpleNamespace(sample=self.root / "sample.csv", report=self.report, budget=[2])
        source = SimpleNamespace(url="https://example.test")
        with args.sample.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(SAMPLE_FIELDS)
            for row in self.rows:
                writer.writerow((row.image_id, row.md5, row.sha256, row.label, "", source.url, "rev", "2026-01-01"))
        self.report.write_text("previous")
        self.enterContext(patch("import_evaluation.gallery_images", return_value=self.rows))
        self.enterContext(patch("import_evaluation.import_inputs", return_value=(self.rows, None, None)))
        for i, mode in enumerate(("image_rating", "gallery_rating", "without_rating")):
            predictions = torch.zeros(3, len(self.rows))
            predictions[i, 0] = float("nan") if i != 1 else float("inf")
            with (self.subTest(mode=mode), patch("import_evaluation.import_scores", side_effect=predictions),
                  self.assertRaisesRegex(ValueError, mode)):
                evaluate_import(args, self.encoder, saved, source, "rev")
            self.assertEqual(self.report.read_text(), "previous")
        with (patch("import_evaluation.import_scores", return_value=torch.zeros(len(self.rows))),
              patch("import_evaluation._signed_score_metrics", return_value={"mae": float("nan")}),
              self.assertRaises(ValueError)):
            evaluate_import(args, self.encoder, saved, source, "rev")
        self.assertEqual(self.report.read_text(), "previous")

    def test_evaluate_import_reports_auto_metrics_including_general(self):
        saved = dict(self.regression_checkpoint(), threshold=0., uncertainty_band=[-1., 1.])
        args = SimpleNamespace(sample=self.root / "sample.csv", report=self.report, budget=[2])
        source = SimpleNamespace(url="https://example.test")
        rows = [replace(row, rating=0 if i < 3 else 3) for i, row in enumerate(self.rows)]
        with args.sample.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(SAMPLE_FIELDS)
            for row in rows:
                writer.writerow((row.image_id, row.md5, row.sha256, row.label, "", source.url, "rev", "2026-01-01"))
        with (patch("import_evaluation.gallery_images", return_value=rows),
              patch("import_evaluation.import_inputs", return_value=(rows, None, None)),
              patch("import_evaluation.import_scores", return_value=torch.tensor([2., -2., 1., 3.])),
              redirect_stdout(StringIO())):
            evaluate_import(args, self.encoder, saved, source, "rev")
        result = json.loads(self.report.read_text())
        self.assertEqual(result["uncertainty_band"], [-1., 1.])
        for metrics in result["variants"].values():
            self.assertEqual(metrics["auto_coverage"], .75)
            self.assertEqual(metrics["auto_precision"], .5)
            general = metrics["by_rating"]["general"]
            self.assertEqual(general["auto_precision"], 1.)
            self.assertEqual(general["auto_recall"], 1.)
            self.assertEqual(general["auto_recall_total"], .5)
            self.assertEqual(general["auto_coverage"], 2 / 3)
            self.assertEqual(general["auto_error_rate"], 0.)
            self.assertIsNone(metrics["by_rating"]["explicit"]["auto_recall_total"])

    def test_evaluate_import_signed_scores_and_binary_labels(self):
        # The first two embedding coordinates determine the sign independently of rating.
        head = ImportRegressorEnsemble(self.dim, (), 1)
        with torch.no_grad():
            linear = head.members[0].head[1]
            linear.weight.zero_()
            linear.weight[0, :2] = torch.tensor([1., -1.])
            linear.bias.zero_()
        for row, value in zip(self.rows, (1., -1., 0., -1.), strict=True):
            self.vectors[row.md5].zero_()[0] = value
        torch.save({
            "kind": KIND, "score_model": self.score, "import_architecture": IMPORT_REGRESSOR_ARCH,
            "model": head.state_dict(), "hidden_widths": [], "ensemble_size": 1,
            "image_rating": self.classifier, "threshold": 2.,
        }, self.output)
        revision = hashlib.sha256(self.output.read_bytes()).hexdigest()
        sample = self.root / "sample.csv"
        url = "https://example.test"
        with sample.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(SAMPLE_FIELDS)
            for row in self.rows:
                writer.writerow((row.image_id, row.md5, row.sha256, row.label, "", url, revision, "2026-01-01"))
        with (patch("import_evaluation.gallery_images", return_value=self.rows),
              patch("torch.nn.functional.binary_cross_entropy", side_effect=AssertionError("unexpected BCE"))):
            self.run_cli("evaluate-import", "--checkpoint", self.output, "--sample", sample, "--device", "cpu",
                         "--cache", self.root / "cache", "--monbooru-url", url, "--report", self.report, "--budget", 2)
        result = json.loads(self.report.read_text())
        self.assertEqual(result["threshold"], 2.)
        self.assertEqual(set(result["variants"]), {"image_rating", "gallery_rating"})
        for metrics in result["variants"].values():
            self.assertEqual(metrics, {
                "roc_auc": 1., "average_precision": 1., "balanced_accuracy": .75, "accuracy": .75,
                "precision": 1., "recall": .5, "tp": 1, "fp": 0, "tn": 2, "fn": 1,
                "at_budget": {"2": {"reviewed": 2, "precision": 1., "recall": 1., "ndcg": 1.}},
            })

    def test_smoke_test_legacy_and_multiblock_xy_heads(self):
        encoder = SimpleNamespace(signature="base", backbone="base", spec=BACKBONES["base"],
                                  image_size=224, legacy_dim=6144, device=torch.device("cpu"))
        for blocks, head, dim in ((None, score_head(6144), 6144), ([9, 10, 11, 12], linear_head(3072), 3072)):
            with self.subTest(blocks=blocks):
                torch.save(dict(self.score, encoder=encoder.signature, backbone=encoder.backbone,
                                blocks=blocks, head=head.state_dict()), self.xy)
                model = LoadedModel(self.xy, "xy")
                model.initialize(encoder)
                expected = model.evaluate(torch.zeros(1, dim))[0]
                self.assertEqual(model.smoke_test(), {"ok": True, "sample_output": expected})

    def test_both_xy_training_paths_save_utc_timestamps(self):
        args = SimpleNamespace(head="ridge", layers=[12], output=self.xy, seed=1, epochs=1, batch_size=4, lr=.001)
        encoder = SimpleNamespace(signature="base", backbone="base", image_size=224, legacy_dim=8, device=torch.device("cpu"))
        data = (torch.randn(4, 8), torch.rand(4, 2))
        for head in ("ridge", "mlp"):
            with self.subTest(head=head), redirect_stdout(StringIO()):
                before = datetime.now(UTC)
                if head == "ridge":
                    fit_evaluated_head(args, encoder, self.score["axes"], data, [[0, 1, 2, 3]], list(self.vectors))
                else:
                    fit_mlp(args, encoder, self.score["axes"], data, data, {})
                stamp = datetime.fromisoformat(LoadedModel(self.xy, "xy").info()["trained_at"])
                self.assertEqual(stamp.tzinfo, UTC)
                self.assertLessEqual(before, stamp)
                self.assertLessEqual(stamp, datetime.now(UTC))

    def test_loaded_model_timestamps_and_xy_smoke_test(self):
        saved = self.regression_checkpoint()
        for kind, path, checkpoint in (("xy", self.xy, self.score), ("import", self.output, saved)):
            with self.subTest(kind=kind):
                self.assertIsNone(LoadedModel(path, kind).info()["trained_at"])
                trained_at = "2026-12-05T00:00:00+00:00"
                torch.save(dict(checkpoint, trained_at=trained_at), path)
                before = datetime.now(UTC)
                model = LoadedModel(path, kind)
                info = model.info()
                self.assertEqual(info["trained_at"], trained_at)
                activated = datetime.fromisoformat(info["activated_at"])
                self.assertEqual(activated.tzinfo, UTC)
                self.assertLessEqual(before, activated)
                self.assertLessEqual(activated, datetime.now(UTC))
                self.assertEqual(model.info()["activated_at"], info["activated_at"])
        xy = LoadedModel(self.xy, "xy")
        with self.assertRaisesRegex(ValueError, "инициализировать"):
            xy.smoke_test()
        xy.initialize(self.encoder)
        expected = xy.evaluate(torch.zeros(1, self.dim))[0]
        self.assertEqual(xy.smoke_test(), {"ok": True, "sample_output": expected})
        for output in ({"x": 0.}, {"x": 0., "y": 10.1}, {"x": float("inf"), "y": 0.}):
            with self.subTest(output=output), patch.object(xy, "evaluate", return_value=[output]):
                with self.assertRaises(ValueError):
                    xy.smoke_test()

    def test_smoke_rejects_nan_in_unused_rating_row_and_image_rating_bias(self):
        self.regression_checkpoint()
        for field in ("rating", "image_rating"):
            with self.subTest(field=field), torch.no_grad():
                model = LoadedModel(self.output, "import")
                model.initialize(self.encoder)
                regressor = model.head.regressor
                if field == "rating":
                    # The image classifier can only select the four known ratings.
                    regressor.members[0].rating.weight[-1, 0] = float("nan")
                else:
                    regressor.image_rating[0].bias[0] = float("nan")
                self.assertTrue(torch.isfinite(model.head(torch.zeros(1, self.dim))).all())
                with self.assertRaisesRegex(ValueError, "NaN"):
                    model.smoke_test()

    def test_smoke_rejects_empty_rbf_or_nonfinite_buffers(self):
        for count, corrupt in ((0, None), (1, "alpha"), (1, "support")):
            with self.subTest(count=count, corrupt=corrupt):
                saved = {
                    "kind": KIND, "score_model": self.score, "import_architecture": KERNEL_RIDGE_IMPORT,
                    "kernel": dict(dino_dim=768, xy_scale=1., rating_scale=1., gamma=1., prior=0.),
                    "calibration": dict(slope=1., bias=0.),
                    "model": {"alpha": torch.zeros(count), "support": torch.zeros(count, self.dim + 2 + len(RATINGS))},
                }
                if corrupt:
                    saved["model"][corrupt].fill_(float("inf"))
                torch.save(saved, self.output)
                model = LoadedModel(self.output, "import")
                model.initialize(self.encoder)
                with self.assertRaisesRegex(ValueError, "Inf" if corrupt else "RBF"):
                    model.smoke_test()

    def test_reload_rejects_corrupt_cold_start_on_every_attempt(self):
        saved = self.regression_checkpoint()
        saved["model"]["members.0.rating.weight"][-1, 0] = float("nan")
        atomic_save(saved, self.output)
        worker = self.worker()
        cold = worker.models["import"]
        self.assertIsNotNone(cold)
        with patch("inference.make_encoder", return_value=self.encoder), redirect_stderr(StringIO()):
            for _ in range(2):
                result = worker.reload(["import"], offline=True)
                self.assertEqual(result["outcomes"], {"import": "failed"})
                self.assertFalse(result["smoke"]["import"]["ok"])
                self.assertIn("NaN", result["smoke"]["import"]["error"])
                self.assertNotIn("import", worker.validated_revisions)
                self.assertIs(worker.models["import"], cold)

    def test_reload_validates_cold_start_once_and_preserves_activation_time(self):
        worker = self.worker()
        cold = worker.models["xy"]
        cold.activated_at = "2020-01-01T00:00:00+00:00"
        with patch("inference.make_encoder", return_value=self.encoder) as make:
            first = worker.reload(["xy"], offline=True)
            self.assertEqual(first["outcomes"], {"xy": "loaded"})
            self.assertTrue(first["smoke"]["xy"]["ok"])
            self.assertEqual(worker.validated_revisions, {"xy": cold.id})
            self.assertNotEqual(first["info"]["xy"]["activated_at"], cold.activated_at)
            second = worker.reload(["xy"], offline=True)
            self.assertEqual(second["outcomes"], {"xy": "current"})
            self.assertEqual(second["smoke"], {})
            self.assertEqual(first["info"], second["info"])
            make.assert_called_once()
            self.assertTrue(make.call_args.kwargs["local_files_only"])

    def test_reload_rejects_nan_import_candidate_before_publication(self):
        saved = self.regression_checkpoint()
        worker = self.worker()
        active = worker.models["import"]
        active.initialize(self.encoder)
        original = self.output.read_bytes()
        report = b"md5,score\n"
        digest = hashlib.sha256(report).hexdigest()
        reports = self.root / ".import-reports"
        reports.mkdir()
        (reports / f"{digest}.csv").write_bytes(report)
        saved["validation_report_sha256"] = digest
        candidate = self.root / ".import-candidate-test"
        corrupt = dict(saved["model"])
        key = "members.0.head.1.weight"
        corrupt[key] = torch.full_like(corrupt[key], float("nan"))
        for field, invalid, message in (("model", corrupt, "Пробный прогноз"), ("threshold", float("nan"), "threshold"),
                                        ("uncertainty_band", [-5., 3.], "uncertainty_band"),
                                        ("trained_at", float("nan"), "JSON")):
            with self.subTest(field=field), redirect_stderr(StringIO()):
                atomic_save({**saved, field: invalid}, candidate)
                result = worker.reload(["import"], candidate.name, offline=True)
                self.assertEqual(result["outcomes"], {"import": "failed"})
                self.assertIs(result["smoke"]["import"]["ok"], False)
                self.assertIn(message, result["smoke"]["import"]["error"])
                self.assertIs(worker.models["import"], active)
                self.assertNotIn("import", worker.validated_revisions)
                self.assertEqual(result["info"]["import"], active.info())
                self.assertEqual(self.output.read_bytes(), original)
                self.assertTrue(candidate.exists())

        atomic_save(saved, candidate)
        result = worker.execute({"op": "reload", "kinds": ["import"], "candidate": candidate.name})
        self.assertEqual(result["outcomes"], {"import": "loaded"})
        self.assertEqual(result["smoke"]["import"], active.smoke_test())
        self.assertIsNot(worker.models["import"], active)
        self.assertFalse(candidate.exists())
        self.assertEqual(torch.load(self.output, weights_only=True)["validation_report_sha256"], digest)
        self.assertEqual(worker.reload(["import"])["smoke"], {})

    def test_regressor_build_load_and_signed_predictions(self):
        saved = self.regression_checkpoint()
        self.assertTrue(is_regression_checkpoint(saved))
        self.assertTrue(is_regression_checkpoint({"score_mode": "regression"}))
        self.assertFalse(is_regression_checkpoint({}))
        default = build_import_regressor({"import_architecture": IMPORT_REGRESSOR_ARCH}, 3)
        self.assertIsInstance(default, ImportRegressorEnsemble)
        self.assertEqual(len(default.members), 1)
        self.assertEqual([layer.out_features for layer in default.members[0].head
                          if isinstance(layer, torch.nn.Linear)], [256, 256, 1])
        self.assertEqual(default.members[0].head[3].p, .3)
        minimal = {k: v for k, v in saved.items() if k not in ("ensemble_size", "hidden_widths")}
        defaults = LoadedModel(self.output, "import", saved=minimal).info()["import_regressor"]
        self.assertEqual((defaults["members"], defaults["hidden_widths"]), (len(default.members), [256, 256]))
        model = load_import_regressor(saved, self.encoder)
        self.assertFalse(model.training)
        self.assertIsNotNone(model.image_rating)
        self.assertEqual(len(model.members), 2)
        self.assertEqual(model.members[1].head[3].p, .2)
        for name, weight in saved["model"].items():
            torch.testing.assert_close(model.state_dict()[name], weight)
        loaded = LoadedModel(self.output, "import")
        loaded.initialize(self.encoder)
        info = loaded.info()
        self.assertEqual(info["import_mode"], "regression")
        self.assertEqual(info["score_range"], [-10., 10.])
        self.assertEqual(info["elo_scale"], saved["elo_scale"])
        self.assertEqual(info["import_regressor"], {"members": 2, "hidden_widths": [8, 4], "pairwise_weight": .25})
        features = torch.stack(list(self.vectors.values()))
        raw = loaded.head(features).tolist()
        self.assertTrue(all(-10 < score < -1 for score in raw))
        self.assertNotEqual(raw, [round(score, 2) for score in raw])
        self.assertEqual(loaded.evaluate(features), raw)
        with torch.no_grad():
            for member in loaded.head.regressor.members:
                member.head[-2].bias.fill_(.0008)
        score = loaded.evaluate(features)[0]
        self.assertGreater(score, .003)
        self.assertLess(round(score, 2), .003)

    def test_import_smoke_test_checks_metadata_on_each_score_scale(self):
        regression = self.regression_checkpoint()
        classification = {"kind": KIND, "score_model": self.score, "hidden_widths": [4]}
        classification["model"] = build_import_regressor(classification, self.dim).state_dict()
        for saved, low, high in ((regression, -10, 10), (classification, 0, 1)):
            model = LoadedModel(self.output, "import", saved=saved)
            model.initialize(self.encoder)
            for threshold, band in ((None, None), (None, [low, high]), (low, (low, high)), (high, [high, high])):
                with self.subTest(low=low, threshold=threshold, band=band):
                    saved.update(threshold=threshold, uncertainty_band=band)
                    self.assertTrue(model.smoke_test()["ok"])
            for threshold in (False, "0", float("inf"), float("nan"), low - .1, high + .1):
                with self.subTest(low=low, threshold=threshold), self.assertRaisesRegex(ValueError, "threshold"):
                    saved.update(threshold=threshold, uncertainty_band=None)
                    model.smoke_test()
            for band in ("01", [low], [low, low, high], [high, low], [False, high], [low, float("nan")],
                         [low - .1, high], [low, high + .1], [high, high]):
                with self.subTest(low=low, band=band), self.assertRaisesRegex(ValueError, "uncertainty_band"):
                    saved.update(threshold=low, uncertainty_band=band)
                    model.smoke_test()

    def test_classification_info_evaluation_and_threshold(self):
        saved = {"kind": KIND, "score_model": self.score, "threshold": .5, "hidden_widths": [4]}
        saved["model"] = build_import_regressor(saved, self.dim).state_dict()
        torch.save(saved, self.output)
        model = LoadedModel(self.output, "import")
        model.initialize(self.encoder)
        info = model.info()
        self.assertEqual((info["import_mode"], info["score_range"], info["import_regressor"]),
                         ("classification", [0., 1.], None))
        features = torch.stack(list(self.vectors.values()))
        self.assertEqual(model.evaluate(features), model.head(features).tolist())
        self.assertEqual(model.smoke_test(), {"ok": True, "sample_output": model.evaluate(torch.zeros(1, self.dim))[0]})
        for output in (-.1, 1.1, float("nan"), [0.5]):
            with self.subTest(output=output), patch.object(model, "evaluate", return_value=[output]):
                with self.assertRaises(ValueError):
                    model.smoke_test()
        args = cli.make_parser().parse_args(["predict-import", "--checkpoint", str(self.output), "--threshold", "-1"])
        with self.assertRaisesRegex(ValueError, "0 <= --threshold <= 1"):
            cli.run_import_command(args, {}, "token")
        self.make_encoder.assert_not_called()

    def test_import_threshold_fallback_and_validation(self):
        for mode, default, low, high in (("regression", 0., -10, 10), ("classification", .5, 0, 1)):
            with self.subTest(mode=mode):
                saved = {"score_mode": mode}
                self.assertEqual(resolve_import_threshold(saved), default)
                self.assertEqual(resolve_import_threshold(dict(saved, threshold=None)), default)
                self.assertEqual(resolve_import_threshold(dict(saved, threshold=high), low), low)
                for invalid in (False, "0", float("nan"), float("inf"), low - 1, high + 1):
                    with self.assertRaisesRegex(ValueError, "threshold"):
                        resolve_import_threshold(dict(saved, threshold=invalid))
                    with self.assertRaisesRegex(ValueError, "threshold"):
                        resolve_import_threshold(saved, invalid)
        saved = self.regression_checkpoint()
        flags = ["predict-import", "--checkpoint", self.output, "--report", self.report]
        torch.save(dict(saved, threshold=float("nan")), self.output)
        with self.assertRaises(SystemExit), redirect_stderr(StringIO()):
            self.run_cli(*flags)
        self.make_encoder.assert_not_called()
        del saved["threshold"]
        torch.save(saved, self.output)
        with patch("import_model.pending_images", return_value=self.rows):
            self.run_cli(*flags, "--device", "cpu")
        with self.report.open() as stream:
            self.assertEqual({float(r["threshold"]) for r in csv.DictReader(stream)}, {0.})

    def test_predict_import_regression_csv_and_threshold_bounds(self):
        self.regression_checkpoint()
        flags = ["predict-import", "--device", "cpu", "--checkpoint", self.output, "--report", self.report,
                 "--cache", self.root / "cache"]
        with patch("import_model.pending_images", return_value=self.rows):
            for threshold, recommended in ((-10, "1"), (10, "0"), (-4, "0")):
                log = self.run_cli(*flags, "--threshold", threshold)
                self.assertIn(f"при пороге {threshold}", log)
                with self.report.open() as stream:
                    rows = list(csv.DictReader(stream))
                self.assertEqual(len(rows), 4)
                for row in rows:
                    self.assertEqual((row["score_mode"], row["recommend_import"]), ("regression", recommended))
                    self.assertLess(float(row["import_score"]), -4)
                    self.assertEqual(float(row["threshold"]), threshold)
        with patch("import_model.pending_images", return_value=[]):
            self.run_cli(*flags)
            self.assertIn("score_mode", self.report.read_text())
        for threshold in (-10.1, 10.1, "nan"):
            with self.assertRaises(SystemExit), redirect_stderr(StringIO()) as error:
                self.run_cli(*flags, "--threshold", threshold)
            self.assertIn("-10 <= --threshold <= 10", error.getvalue())

    def test_regression_graph_weights_and_activation_labels(self):
        saved = self.regression_checkpoint()
        model = LoadedModel(self.output, "import")
        model.initialize(self.encoder)
        graph = model_graphs("import", saved, model.backbone, model.size)["import"]
        nodes = {node["id"]: node for node in graph}
        tensors = weight_tensors("import", saved)["import"]
        with capture_head("import", model.head) as recorded:
            score = model.head(next(iter(self.vectors.values()))[None])
        layers = {name: (value, operation) for name, value, operation, _ in recorded["import"]}
        for index in range(2):
            member = f"members.{index}"
            self.assertEqual(nodes[member]["label"], f"Участник {index + 1}")
            self.assertEqual([layer["label"] for layer in nodes[member]["layers"][:2]],
                             ["Эмбеддинг rating", "Concat + one-hot"])
            for name in (f"{member}.rating", f"{member}.head.1"):
                self.assertIn(name, {layer["name"] for layer in nodes[member]["layers"]})
                self.assertIn(name, layers)
                torch.testing.assert_close(tensors[name], saved["model"][f"{name}.weight"])
        self.assertIn("image_rating.0", tensors)
        self.assertEqual(nodes["aggregate"]["label"], "Ансамбль регрессора")
        self.assertEqual(nodes["aggregate"]["layers"][0]["label"], "Среднее выходов")
        self.assertEqual(nodes["output"]["label"], "Оценка импорта")
        self.assertEqual(nodes["output"]["layers"][0]["detail"], "−10…+10")
        self.assertEqual(layers["output"][1], "Score")
        torch.testing.assert_close(layers["output"][0], score)
        model.head(next(iter(self.vectors.values()))[None])
        self.assertEqual(len(recorded["import"]), len(layers))

    def test_arena_rpc_missing_override_and_independent_model(self):
        self.xy.unlink()
        worker = self.worker(arena_bootstrap=self.root / "elsewhere.pt")
        row = self.rows[0]
        request = {"op": "predict_arena_init", "rows": [{"md5": row.md5, "sha256": row.sha256}]}
        empty = {"values": {}, "problem": None}
        with patch("inference.make_encoder", return_value=self.encoder) as make:
            self.assertEqual(worker.execute(request), empty)
            self.bootstrap_checkpoint()
            self.assertEqual(worker.execute(dict(request, bootstrap_path=None)), empty)
            make.assert_not_called()
            worker.embeddings.put(self.encoder.signature, row.md5, self.vectors[row.md5], row.sha256)
            explicit = dict(request, bootstrap_path=str(self.bootstrap))
            result = worker.execute(explicit)
            self.assertIsInstance(result["values"][row.md5], float)
            self.assertIsNone(result["problem"])
            make.assert_called_once()
            self.bootstrap.unlink()
            self.assertEqual(worker.execute(explicit), empty)

    def test_arena_rpc_shares_encoder_caches_heads_and_reloads_elo(self):
        self.regression_checkpoint()
        saved = self.bootstrap_checkpoint()
        row = self.rows[0]
        vector = self.vectors[row.md5]
        _, expected = predict_bootstrap_elo(saved, self.encoder, vector[None], self.score_head(vector[None]))
        request = {"op": "predict_arena_init", "rows": [{"md5": row.md5, "sha256": row.sha256}]}
        for kind in ("xy", "import"):
            with self.subTest(kind=kind), patch("inference.make_encoder") as make:
                atomic_save(saved, self.bootstrap)
                worker = self.worker()
                worker.models[kind].initialize(self.encoder)
                worker.embeddings.put(self.encoder.signature, row.md5, vector, row.sha256)
                with patch("inference.torch.load", wraps=torch.load) as load:
                    first = worker.execute(request)
                    self.assertEqual(first, {"values": {row.md5: expected[0]}, "problem": None})
                    cached = worker.arena_bootstrap
                    self.assertIs(cached.encoder, self.encoder)
                    self.assertEqual(worker.execute(request), first)
                    self.assertIs(worker.arena_bootstrap, cached)
                    self.assertEqual(load.call_count, 1)
                    atomic_save(dict(saved, elo_center=1600.), self.bootstrap)
                    updated = worker.execute(request)
                    self.assertAlmostEqual(updated["values"][row.md5], expected[0] + 100.)
                    self.assertIsNot(worker.arena_bootstrap, cached)
                    self.assertEqual(load.call_count, 2)
                make.assert_not_called()

    def test_arena_rpc_rejects_corrupt_replacement_and_keeps_cached_model(self):
        saved = self.bootstrap_checkpoint()
        worker = self.worker()
        worker.models["xy"].initialize(self.encoder)
        row = self.rows[0]
        worker.embeddings.put(self.encoder.signature, row.md5, self.vectors[row.md5], row.sha256)
        request = {"op": "predict_arena_init", "rows": [{"md5": row.md5, "sha256": row.sha256}]}
        first = worker.execute(request)
        cached = worker.arena_bootstrap
        for field, value in (("elo_scale", float("nan")), ("elo_scale", 0), ("clip_z", -1),
                             ("logit_std", float("inf")), ("logit_mean", True), ("elo_center", "1500")):
            with self.subTest(field=field, value=value):
                atomic_save(dict(saved, **{field: value}), self.bootstrap)
                with self.assertRaisesRegex(ValueError, field):
                    worker.execute(request)
                self.assertIs(worker.arena_bootstrap, cached)
        corrupt = dict(saved["model"])
        corrupt["rating.weight"] = torch.full_like(corrupt["rating.weight"], float("nan"))
        atomic_save(dict(saved, model=corrupt), self.bootstrap)
        with self.assertRaisesRegex(ValueError, "NaN"):
            worker.execute(request)
        self.assertIs(worker.arena_bootstrap, cached)
        atomic_save(saved, self.bootstrap)
        with patch("inference.logits_to_init_elo", return_value=torch.tensor([float("inf")])):
            for rows in ([], request["rows"]):
                with self.subTest(rows=rows), self.assertRaisesRegex(ValueError, "Elo"):
                    worker.execute(dict(request, rows=rows))
                self.assertIs(worker.arena_bootstrap, cached)
        self.assertEqual(cached.predictions, first["values"])
        self.assertEqual(worker.execute(request), first)
        self.assertIsNot(worker.arena_bootstrap, cached)

    def test_arena_rpc_decodes_misses_caches_embeddings_and_reports_bad_images(self):
        self.bootstrap_checkpoint()
        worker = self.worker()
        stream = BytesIO()
        Image.new("RGB", (2, 2), "red").save(stream, "PNG")
        raw = stream.getvalue()
        md5, sha = md5_bytes(raw), hashlib.sha256(raw).hexdigest()
        data = base64.b64encode(raw).decode()
        self.encoder.prepare = Mock(return_value=torch.zeros(3, 2, 2))
        self.encoder.encode = Mock(return_value=torch.stack([self.vectors[self.rows[0].md5]]))
        request = {"op": "predict_arena_init", "rows": [
            {"md5": md5, "sha256": sha, "data": data}, {"md5": "0" * 32, "data": data},
        ]}
        with patch("inference.make_encoder", return_value=self.encoder) as make, \
                patch("inference.cached_dino_features", return_value={}):
            result = worker.execute(request)
            self.assertEqual(set(result["values"]), {md5})
            self.assertIn("MD5", result["problem"])
            self.encoder.encode.assert_called_once()
            worker.initialize(worker.models["xy"])
            make.assert_called_once()
            vector = worker.embeddings.get(self.encoder.signature, md5, sha)
            torch.testing.assert_close(vector, self.encoder.encode.return_value[0])
            self.assertIn(md5, worker.predict(worker.models["xy"], [{"md5": md5, "sha256": sha}])["values"])
            with self.assertRaisesRegex(ValueError, "MD5"):
                worker.execute(dict(request, rows=[{"md5": "../invalid"}]))


if __name__ == "__main__":
    unittest.main()
