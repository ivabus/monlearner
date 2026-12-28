import json
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch

import arena_data
from cli import make_parser
from import_model import (
    KERNEL_RIDGE_IMPORT,
    ImportImage,
    build_import_regressor,
    import_kernel_features,
    read_import_dataset,
    tagged_validation_images,
    training_images,
    validation_metrics,
    write_report,
)
from import_training import (
    IMPORT_LOSS_HALF_LIVES,
    IMPORT_TRAIN_TAG_MULTIPLIER,
    MAX_RBF_SUPPORTS,
    choose_import_threshold,
    import_loss_weights,
    recompute_arena_files,
    split_import_datasets,
    train_import,
)


class ArenaGroupPriorTest(unittest.TestCase):
    def test_training_and_standalone_recompute_preserve_group_prior(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        items_path = root / arena_data.ARENA_ITEMS_FILENAME
        meta_path = root / arena_data.ARENA_META_FILENAME
        items = [arena_data.ArenaItem(f"{i:032x}", i, "default", phash="a" * 16 if i < 3 else "")
                 for i in range(1, 4)]
        matches = [arena_data.ArenaMatch("vote", "", items[0].md5, items[2].md5, 1, 3,
                                         "default", "default", "left")]
        arena_data.write_arena_matches(root / arena_data.ARENA_MATCHES_FILENAME, matches)
        for settings in ({}, {"group_prior_std": 40.0}, {"group_prior_std": 0}, {"group_prior_std": None}):
            std = settings.get("group_prior_std", arena_data.BT_GROUP_PRIOR_STD)
            expected, scale = arena_data.recompute_arena_ratings(items, matches, group_prior_std=std)
            for mode in ("none", "bt-map", "standalone"):
                with self.subTest(settings=settings, mode=mode):
                    arena_data.write_arena_items(items_path, items)
                    meta = json.dumps({"rating_mode": "bt-map", **settings})
                    meta_path.write_text(meta)
                    if mode == "standalone":
                        with redirect_stdout(StringIO()):
                            self.assertEqual(recompute_arena_files(root, "bt-map"), scale)
                    else:
                        args = SimpleNamespace(architecture="regressor", arena_dir=root, recompute_arena=mode)
                        with patch("import_regressor.train_import_regressor", autospec=True) as train:
                            train_import(args, None, {}, None)
                        self.assertEqual(train.call_args.kwargs["items"], expected)
                        self.assertEqual(train.call_args.kwargs["elo_scale"], scale)
                        self.assertEqual(train.call_args.kwargs["group_prior_std"], std)
                    if mode == "none":
                        self.assertEqual(meta_path.read_text(), meta)
                        self.assertEqual(arena_data.read_arena_items(items_path), items)
                    else:
                        self.assertEqual(json.loads(meta_path.read_text())["group_prior_std"], std)
                        self.assertEqual(arena_data.read_arena_items(items_path), expected)


class ImportKernelTest(unittest.TestCase):
    def test_checkpoint_uses_rbf_and_platt(self):
        inputs = torch.tensor([[2.0, 3.0, 0.0, 0.0], [-2.0, 3.0, 0.0, 0.0]])
        ratings = torch.zeros(2, dtype=torch.long)
        features = {"dino_dim": 1, "xy_scale": 0.35, "rating_scale": 0.2}
        saved = {
            "import_architecture": KERNEL_RIDGE_IMPORT,
            "kernel": {**features, "gamma": 0.5, "prior": 0.2},
            "calibration": {"slope": 2.0, "bias": -1.0},
            "model": {"support": import_kernel_features(inputs[:1], ratings[:1], **features),
                      "alpha": torch.tensor([0.7])},
        }
        head = build_import_regressor(saved, feature_dim=2)
        head.load_state_dict(saved["model"])
        expected = (2 * (torch.tensor([0.0, -2.0]).exp() * 0.7 + 0.2) - 1).sigmoid()
        torch.testing.assert_close(head(inputs, ratings).flatten(), expected)


class ImportThresholdTest(unittest.TestCase):
    def test_inverted_ranking_never_scores_below_a_constant_prediction(self):
        targets = torch.tensor([1., 0.])
        for scores in (torch.tensor([0.1, 0.9]), torch.tensor([0., 1.])):
            threshold = choose_import_threshold(scores, targets)
            self.assertEqual(validation_metrics(scores, targets, threshold)["balanced_accuracy"], 0.5)

    def test_optimizes_balanced_accuracy_without_splitting_tied_scores(self):
        scores = torch.tensor([0.1, 0.3, 0.3, 0.4, 0.9])
        targets = torch.tensor([0, 0, 1, 1, 1])
        threshold = choose_import_threshold(scores, targets)
        self.assertAlmostEqual(threshold, 0.35)
        self.assertAlmostEqual(validation_metrics(scores, targets, threshold)["balanced_accuracy"], 5 / 6)
        self.assertEqual(choose_import_threshold(torch.ones(5), targets), 0.5)

    def test_cli_flag(self):
        self.assertTrue(make_parser().parse_args(["train-import", "--tune-threshold"]).tune_threshold)


class ImportAgeDecayTest(unittest.TestCase):
    def test_switch_removes_age_weight_but_preserves_training_tag(self):
        rows = [SimpleNamespace(ingested_at=None, gallery="streaming", image_id=i,
                                has_train_tag=i in (1, 2), has_train_import_tag=i in (2, 3))
                for i in range(1, 6)]
        default = import_loss_weights(rows)
        self.assertTrue((default[2] > 1).all())
        self.assertTrue((default[3] < 1).all())
        self.assertTrue((default[4] == 1).all())
        disabled = import_loss_weights(rows, age_decay=False)
        members = len(IMPORT_LOSS_HALF_LIVES)
        expected = torch.tensor([[IMPORT_TRAIN_TAG_MULTIPLIER] * members] * 3 + [[1] * members] * 2)
        torch.testing.assert_close(disabled, expected.to(torch.float32))
        uniform = import_loss_weights(rows, age_decay=False, train_tag_multiplier=1)
        torch.testing.assert_close(uniform, torch.ones_like(disabled))

    def test_tag_from_other_copy_survives_report_for_offline_training(self):
        default = ImportImage(1, "default", "a" * 32, "b" * 64, "", 1, has_train_tag=True)
        copy = replace(default, gallery="streaming", has_train_tag=False, has_train_import_tag=True)
        with patch("import_model.gallery_images", side_effect=([], [default], [], [copy])):
            rows = training_images(None)
        self.assertEqual(rows, [replace(default, has_train_import_tag=True)])
        with TemporaryDirectory() as directory:
            report = Path(directory) / "validation.csv"
            scores = torch.tensor([0.6])
            write_report(report, rows, scores, torch.zeros((1, 2)), 0.5, validation={}, tag_scores=scores)
            self.assertEqual(read_import_dataset(report), rows)
            lines = report.read_text().splitlines()
            report.write_text("\n".join(line.rsplit(",", 2)[0] for line in lines) + "\n")
            self.assertEqual(read_import_dataset(report), [default])

    def test_cli_switch_is_opt_in_and_available_offline(self):
        parser = make_parser()
        self.assertFalse(parser.parse_args(["train-import"]).no_age_decay)
        self.assertTrue(parser.parse_args(["train-import", "--offline", "--no-age-decay"]).no_age_decay)


class ImportValidationTest(unittest.TestCase):
    def test_confirmed_variant_links_validation_to_platt_and_training(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        a, b, c, d = [ImportImage(i, "default", f"{i:032x}", "", "", i % 2) for i in range(4)]
        valid = replace(a, has_validation_tag=True)
        b, c = replace(b, phash="0" * 16), replace(c, phash="0" * 15 + "1")
        (root / "arena-variant-groups.json").write_text(json.dumps({
            "version": 1, "dismissed": [], "groups": [
                {"id": "siblings", "primary_md5": a.md5, "members": [a.md5, b.md5]},
            ],
        }))
        self.assertEqual(split_import_datasets([valid, b, d], [c], directory=root), ([d], [], [valid]))

    def test_validation_excludes_platt_through_a_training_bridge(self):
        def image(i, phash):
            return ImportImage(i, "default", f"{i:032x}", f"{i:064x}", f"{phash:016x}", i % 2)

        valid = replace(image(1, 0), has_validation_tag=True)
        bridge = image(2, 0xff)
        calibration = image(3, 0xffff)
        other = image(4, 0xffffffffffffffff)
        train = image(5, 0xaaaaaaaaaaaaaaaa)
        # A second snapshot lacks the pHash of the same original.
        duplicate = replace(other, phash="")
        self.assertEqual(split_import_datasets([valid, bridge, train, duplicate], [calibration, other]),
                         ([train], [other], [valid]))

    def test_web_rbf_finishes_with_single_class_validation(self):
        rows = [ImportImage(i, "default", f"{i:032x}", f"{i:064x}", "", i % 2) for i in range(1, 7)]
        encoder = SimpleNamespace(device=torch.device("cpu"), signature="test", spec=SimpleNamespace(token_dim=1792))
        rng = torch.Generator().manual_seed(42)

        def inputs(_args, batch, *_args_unused, **_kwargs):
            return batch, torch.randn(len(batch), 1794, generator=rng), torch.zeros(len(batch), 2)

        with TemporaryDirectory() as directory:
            root = Path(directory)
            args = SimpleNamespace(architecture="rbf", calibration_dataset=root / "calibration.csv",
                                   rating_checkpoint=root / "rating.pt", output=root / "import.pt",
                                   report=root / "report.csv", seed=42, train_tag_multiplier=1, xy_checkpoint_sha256="test")
            scores = torch.tensor([0.6, 0.4])
            write_report(args.calibration_dataset, rows[2:4], scores, torch.zeros((2, 2)), 0.5,
                         validation={}, tag_scores=scores)
            torch.save({}, args.rating_checkpoint)
            for sample in rows[4:]:
                with (patch("import_training.REPORT_TRAINING_LOSS", True),
                      patch("import_training.image_rating_model", return_value=torch.nn.Linear(1792, 4)),
                      patch("import_training.import_inputs", side_effect=inputs),
                      redirect_stdout(StringIO()) as log):
                    train_import(args, encoder, {"backbone": "fusion-v03"}, None,
                                 rows=[*rows[:2], replace(sample, has_validation_tag=True)])
                saved = torch.load(args.output, weights_only=True)
                self.assertEqual(saved["evaluation"]["oof_metrics_scale"], "calibrated")
                self.assertIsNone(saved["metrics"]["validation"]["balanced_accuracy"])
                self.assertIn("balanced accuracy н/д", log.getvalue())
                if sample.label == 0:
                    self.assertIn("AP н/д", log.getvalue())

    def test_tagged_copies_in_both_galleries_hold_out_labelled_rows(self):
        default = ImportImage(1, "default", "a" * 32, "a" * 64, "", 1, has_train_tag=True)
        streaming = ImportImage(2, "streaming", "b" * 32, "b" * 64, "f" * 16, 0)
        near_copy = replace(streaming, image_id=3, md5="c" * 32, phash="f" * 15 + "e")
        other = replace(default, image_id=4, md5="d" * 32)
        # The tagged copies have no import decision and live in the opposite gallery.
        tagged_default = replace(streaming, gallery="default", label=None)
        tagged_streaming = replace(default, gallery="streaming", label=None)
        with patch("import_model.gallery_images", side_effect=([tagged_default], [tagged_streaming])) as search:
            tagged = tagged_validation_images(None)
        self.assertEqual([call.args[1:3] for call in search.call_args_list],
                         [("default", "meta:validation"), ("streaming", "meta:validation")])
        train, calibration, valid = split_import_datasets(
            [default, streaming, near_copy, other], [default, near_copy], tagged,
        )
        self.assertEqual(train, [other])
        self.assertEqual(calibration, [])
        self.assertEqual(valid, [replace(row, has_validation_tag=True) for row in (default, streaming)])

    def test_offline_report_keeps_validation_out_of_fit(self):
        train = ImportImage(1, "default", "a" * 32, "a" * 64, "", 1)
        valid = ImportImage(2, "streaming", "b" * 32, "b" * 64, "", 0, has_validation_tag=True)
        with TemporaryDirectory() as directory:
            report = Path(directory) / "report.csv"
            scores = torch.tensor([0.6, 0.4])
            write_report(report, [train, valid], scores, torch.zeros((2, 2)), 0.5, validation={}, tag_scores=scores)
            self.assertEqual(split_import_datasets(read_import_dataset(report), [valid]), ([train], [], [valid]))

    def test_final_model_reports_validation_without_oof(self):
        rows = [ImportImage(i, "default", f"{i:032x}", f"{i:064x}", "", i % 2) for i in range(1, 7)]
        training, calibration = rows[:2], rows[2:4]
        validation = [replace(row, gallery="streaming", has_validation_tag=True) for row in rows[4:]]

        def inputs(_args, batch, _encoder, _score_model, _source, *, use_oof_xy=False):
            self.assertTrue(use_oof_xy)
            return batch, torch.ones((len(batch), 3)), torch.zeros((len(batch), 2))

        with TemporaryDirectory() as directory:
            root = Path(directory)
            args = SimpleNamespace(calibration_dataset=root / "calibration.csv", rating_checkpoint=root / "rating.pt",
                                   output=root / "import.pt", report=root / "report.csv", hidden_widths=(4,),
                                   epochs=1, seed=42, lr=0.001, batch_size=2, train_tag_multiplier=1,
                                   xy_checkpoint_sha256="test")
            scores = torch.tensor([0.6, 0.4])
            write_report(args.calibration_dataset, calibration, scores, torch.zeros((2, 2)), 0.5,
                         validation={}, tag_scores=scores)
            torch.save({}, args.rating_checkpoint)
            encoder = SimpleNamespace(device=torch.device("cpu"), signature="test", spec=SimpleNamespace(token_dim=1))
            with patch("import_training.image_rating_model", return_value=torch.nn.Linear(1, 4)), \
                    patch("import_training.import_inputs", side_effect=inputs):
                train_import(args, encoder, {}, None, rows=[*training, *validation])
            saved = torch.load(args.output, weights_only=True)
            self.assertEqual(saved["batch_size"], 2)
            self.assertEqual(saved["loss"]["meta_train_multiplier"], 1)
            self.assertEqual(saved["train_images"], 2)
            self.assertEqual(saved["validation_images"], 2)
            self.assertIsNone(saved["metrics"]["oof"])
            self.assertIn("accuracy", saved["metrics"]["validation"])
            self.assertIn("accuracy", saved["metrics"]["tag_validation"])
            self.assertEqual({r.md5 for r in read_import_dataset(args.report) if r.has_validation_tag},
                             {r.md5 for r in validation})

            args.tune_threshold = True
            with patch("import_training.image_rating_model", return_value=torch.nn.Linear(1, 4)), \
                    patch("import_training.import_inputs", side_effect=inputs):
                train_import(args, encoder, {}, None, rows=[*training, *validation])
            tuned = torch.load(args.output, weights_only=True)
            self.assertEqual(tuned["threshold_selection"]["kind"], "oof_balanced_accuracy")
            self.assertTrue(tuned["evaluation"]["oof_threshold_tuned_on_same_predictions"])
            self.assertEqual(tuned["evaluation"]["oof_images"], len(training))

    def test_rbf_rejects_more_than_max_supports_before_embedding(self):
        rows = [ImportImage(i, "default", f"{i:032x}", f"{i:064x}", "", i % 2) for i in range(1, 6)]
        encoder = SimpleNamespace(device=torch.device("cpu"), signature="test", spec=SimpleNamespace(token_dim=1792))
        with TemporaryDirectory() as directory:
            root = Path(directory)
            args = SimpleNamespace(architecture="rbf", calibration_dataset=root / "calibration.csv",
                                   rating_checkpoint=root / "rating.pt", output=root / "import.pt",
                                   report=root / "report.csv", seed=42, train_tag_multiplier=1, xy_checkpoint_sha256="test")
            scores = torch.tensor([0.6, 0.4])
            write_report(args.calibration_dataset, rows[3:5], scores, torch.zeros((2, 2)), 0.5,
                         validation={}, tag_scores=scores)
            with patch("import_training.MAX_RBF_SUPPORTS", 2):
                with self.assertRaisesRegex(ValueError, "не более 2 опор"):
                    train_import(args, encoder, {"backbone": "fusion-v03"}, None, rows=rows[:3])
