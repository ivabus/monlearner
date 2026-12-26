import io
import pickle
import struct
import sys
import unittest
from contextlib import redirect_stdout
from itertools import permutations
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

if __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import train
from cli import make_parser
from import_regressor import ImportRegressorEnsemble
from inference_graph import ModelGraph
from inference_inspection import capture_head
from model import SeparateMLPHead, SharedTrunkMLPHead, build_score_head
from similar import embedding_pair_order, embedding_pair_page
from train import fit_separate_head


class TrainingHyperparametersTest(unittest.TestCase):
    def test_hash_backfill_is_independent_of_row_order(self):
        md5, phash = "a" * 32, "b" * 16
        rows = [
            f"1,{md5},1,2,2026-01-01,{'f' * 16}\n",
            f"2,{md5},1,2,2026-01-02T03:00:00+03:00,{'a' * 16}\n",
            f"3,{md5},1,2,2026-01-02T00:00:00Z,{phash}\n",
            f"4,{md5},3,4,2026-01-03,\n",
        ]
        for order in permutations(rows):
            path = Mock()
            path.open.return_value = io.StringIO("image_id,md5,x,y,timestamp,phash\n" + "".join(order))
            self.assertEqual(train.read_ratings(path), [train.Rating(4, md5, 3, 4, phash, "2026-01-03")])

    def test_corrupt_embedding_is_a_logged_cache_miss(self):
        for error in (OSError, RuntimeError, EOFError, ValueError, pickle.UnpicklingError, struct.error):
            with self.subTest(error=error), patch("torch.load", side_effect=error), self.assertLogs("train", "WARNING"):
                self.assertIsNone(train.read_embedding(Mock(), 3))

    def test_fusion_batches_only_complete_pairs(self):
        dino = dict(enumerate(torch.randn(1026, 3)))
        siglip = dict(enumerate(torch.randn(1026, 5), start=1))
        with patch("train.fuse_features", wraps=train.fuse_features) as fuse:
            result = dict(train.fused_feature_items(dino, siglip))
        self.assertEqual([len(call.args[0]) for call in fuse.call_args_list], [1024, 1])
        self.assertEqual(set(result), set(range(1, 1026)))
        for key in (1, 1024, 1025):
            torch.testing.assert_close(result[key], train.fuse_features(dino[key], siglip[key]))

    def test_best_epoch_can_precede_warmup(self):
        args = SimpleNamespace(lr=.001, batch_size=2, patience=1)
        data = torch.randn(4, 3), torch.rand(4, 1)
        with (patch.object(train, "MIN_SEPARATE_MLP_EPOCHS", 3),
              patch("train.F.l1_loss", side_effect=torch.tensor([.1, .2, .3])) as validation):
            best = train.train_mlp_axis(torch.nn.Linear(3, 1), *data, args, torch.device("cpu"), 42, 8, data)
        self.assertEqual((best, validation.call_count), (1, 3))

    def test_refit_epochs_match_optimizer_steps_with_partial_batches(self):
        self.assertEqual(train.mlp_refit_epochs(30, 9, 17, 8), 20)
        self.assertEqual(train.mlp_refit_epochs(75, 1, 100, 8), 6)
        self.assertEqual(train.mlp_refit_epochs(1, 10, 11, 256), 1)
        self.assertEqual(train.mlp_refit_epochs(2, 1, 100, 32), 1)
        self.assertEqual(train.mlp_refit_epochs(10, 100, 1, 8), 35)
        self.assertEqual(train.mlp_refit_epochs(80, 100, 1, 8), 120)

    def test_refit_tunes_without_saving_discarded_weights(self):
        args = make_parser().parse_args(["train", "--epochs-y", "1", "--batch-size", "2", "--patience", "1"])
        args.lr, args.epochs, args.hidden_widths, args.dropout = .001, 8, (4,), 0.
        data = torch.randn(6, 3), torch.rand(6, 2)
        with (patch.object(train, "MIN_SEPARATE_MLP_EPOCHS", 3),
              patch("train.F.l1_loss", side_effect=torch.tensor([.3, .2, .1, .2])) as validation,
              patch.object(torch.nn.Sequential, "state_dict") as snapshot):
            _, settings = fit_separate_head(args, data, [[0, 1], [2, 3], [4, 5]], .3, torch.device("cpu"), refit=True)
        snapshot.assert_not_called()
        self.assertEqual(validation.call_count, 4)
        self.assertEqual(settings["epochs"], {"x": 2, "y": 1})

    def test_shared_export_is_independent_and_loads_as_v03(self):
        head = SharedTrunkMLPHead().eval()
        features = torch.randn(3, 1792)
        separate = head.to_separate_mlp_head()
        self.assertIsInstance(separate, SeparateMLPHead)
        self.assertNotEqual(separate.x[1].weight.data_ptr(), separate.y[1].weight.data_ptr())
        saved = {"head_kind": "separate-mlp", "architecture_version": "0.3", "blocks": [12]}
        loaded, _ = build_score_head(saved, "fusion-v03", 384)
        loaded.load_state_dict(separate.state_dict(), strict=True)
        torch.testing.assert_close(loaded.eval()(features), head(features))

    def test_gap_loss_and_joint_training(self):
        pred, truth = torch.tensor([[.2, .8]]), torch.tensor([[.8, .2]])
        self.assertGreater(train.xy_loss(pred, truth, .5), train.xy_loss(pred, truth))
        args = make_parser().parse_args(["train", "--epochs-x", "1", "--epochs-y", "1"])
        args.lr, args.epochs, args.hidden_widths, args.dropout = .001, 3, (6, 4), 0.
        args.shared_trunk, args.gap_loss_weight = True, .5
        data = torch.randn(4, 3), torch.rand(4, 2)
        head, settings = fit_separate_head(args, data, [[0, 1], [2, 3]], .2, torch.device("cpu"), refit=True)
        self.assertEqual(settings["epochs"], {"x": 1, "y": 1})
        torch.testing.assert_close(head.x[1].weight, head.y[1].weight)
        args.epochs_y = 2
        with self.assertRaisesRegex(ValueError, "matching"):
            fit_separate_head(args, data, [[0, 1], [2, 3]], .2, torch.device("cpu"))

    def test_incomplete_oof_does_not_save(self):
        args = SimpleNamespace(seed=42, head="ridge")
        data = torch.randn(2, 3), torch.rand(2, 2)
        encoder = SimpleNamespace(device=torch.device("cpu"))
        with (patch.object(train, "fit_xy_head", return_value=(torch.nn.Linear(3, 2), {})),
              patch.object(train, "evaluate_xy_fold", return_value=(0, [[.1, .2]])),
              patch.object(train, "atomic_save") as save, redirect_stdout(io.StringIO()),
              self.assertRaisesRegex(RuntimeError, "OOF")):
            train.fit_evaluated_head(args, encoder, {}, data, [[0], [1]], ["a", "b"])
        save.assert_not_called()

    def test_regression_graph_and_hooks_agree_on_member_sigmoids(self):
        regressor = ImportRegressorEnsemble(3, (4,), member_count=2).eval()
        graph = ModelGraph("fusion-v03", 384, [12]).import_model(regressor, {})
        names = [layer["name"] for node in graph for layer in node["layers"] if layer["label"] == "Sigmoid"]
        with capture_head("import", SimpleNamespace(regressor=regressor)) as recorded:
            score = regressor(torch.randn(1, 5))
        activations = {name: v for name, v, operation, _ in recorded["import"] if operation == "Sigmoid"}
        self.assertEqual(len(names), 2)
        self.assertCountEqual(names, activations)
        torch.testing.assert_close(torch.stack(list(activations.values())).mean() * 20 - 10, score.squeeze())

    def test_similarity_across_blocks_preserves_global_indices_and_ties(self):
        rows = [{"x": i % 3, "id": i} for i in range(260)]
        items = [(row, torch.ones(2)) for row in rows]
        pairs = [(i, j) for i in range(260) for j in range(i + 1, 260) if abs(i % 3 - j % 3) == 2]
        count, total, page, pages, visible = embedding_pair_page(items, .99, 9999, 7, axis="x", min_gap=2)
        self.assertEqual((count, total, page), (260, len(pairs), pages))
        self.assertEqual([(a["id"], b["id"]) for _, _, a, b in visible], pairs[(pages - 1) * 7:])
        with patch("similar.embedding_pair_order", wraps=embedding_pair_order) as sort:
            _, _, _, _, first = embedding_pair_page(items, .99, 1, 7, axis="x", min_gap=2)
        self.assertEqual(sort.call_count, 2)
        self.assertEqual([(a["id"], b["id"]) for _, _, a, b in first], pairs[:7])

    def test_label_pair_pagination_sorts_at_and_above_retention_limit(self):
        items = [(SimpleNamespace(label=1), torch.tensor([1., 0.]))]
        for i, vector in enumerate(([-1., 0.], [0., 1.], [1., 0.], [0., -1.], [.5, .5])):
            items.append((SimpleNamespace(label=0, id=i), torch.tensor(vector)))
        for page, size, expected in ((2, 2, [1, 3]), (1, 5, [2, 4, 1, 3, 0])):
            _, total, _, _, visible = embedding_pair_page(items, -1, page, size)
            self.assertEqual(total, 5)
            self.assertEqual([right.id for _, _, _, right in visible], expected)

    def test_cli_accepts_independent_axis_epochs(self):
        parser = make_parser()
        xy = parser.parse_args(["train", "--lr", "2e-4", "--epochs-x", "1", "--epochs-y", "3"])
        self.assertEqual((xy.lr, xy.epochs_x, xy.epochs_y), (0.0002, 1, 3))
        recommendation = parser.parse_args(["train-import", "--lr", "3e-4", "--epochs", "7"])
        self.assertEqual((recommendation.lr, recommendation.epochs), (0.0003, 7))

    def test_cli_training_options_are_opt_in(self):
        parser = make_parser()
        defaults = parser.parse_args(["train"])
        self.assertEqual((defaults.shared_trunk, defaults.gap_loss_weight, defaults.cosine_lr), (False, 0., False))
        self.assertEqual((defaults.input_dropout, defaults.swa_epochs, defaults.ema_decay), (0., 0, 0.))
        self.assertEqual(parser.parse_args(["train-import"]).binary_aux_weight, 0.)
        xy = parser.parse_args([
            "train", "--shared-trunk", "--gap-loss-weight", ".4", "--cosine-lr",
            "--input-dropout", ".2", "--swa-epochs", "5",
        ])
        self.assertEqual((xy.shared_trunk, xy.gap_loss_weight, xy.cosine_lr), (True, .4, True))
        self.assertEqual((xy.input_dropout, xy.swa_epochs), (.2, 5))
        self.assertEqual(parser.parse_args(["train", "--ema-decay", ".9"]).ema_decay, .9)
        reg = parser.parse_args(["train-import", "--architecture", "regressor", "--binary-aux-weight", ".25"])
        self.assertEqual(reg.binary_aux_weight, .25)

    def test_cosine_endpoints_and_single_epoch(self):
        args = SimpleNamespace(lr=.02, cosine_lr=False)
        self.assertEqual(train._epoch_lr(args, 3, 3), args.lr)
        args.cosine_lr = True
        self.assertEqual(train._epoch_lr(args, 1, 1), args.lr)
        self.assertAlmostEqual(train._epoch_lr(args, 1, 3), args.lr)
        self.assertAlmostEqual(train._epoch_lr(args, 2, 3), .525 * args.lr)
        self.assertAlmostEqual(train._epoch_lr(args, 3, 3), .05 * args.lr)

    def test_weight_averaging_uses_each_axis_horizon(self):
        args = make_parser().parse_args(["train", "--epochs-x", "2", "--epochs-y", "3"])
        args.lr, args.hidden_widths, args.dropout = .01, [4], 0.
        data = torch.randn(5, 3), torch.rand(5, 2)

        def fit():
            return fit_separate_head(args, data, [[0, 1], [2, 3, 4]], .2, torch.device("cpu"))[0].state_dict()

        last = fit()
        args.epochs_x, args.epochs_y = 1, 2
        previous = fit()
        args.epochs_x, args.epochs_y, args.swa_epochs = 2, 3, 2
        averaged = fit()
        for key in last:
            torch.testing.assert_close(averaged[key], (previous[key] + last[key]) / 2)
        args.swa_epochs, args.ema_decay = 0, .8
        ema = fit()
        for key in last:
            if key.startswith("x."):
                torch.testing.assert_close(ema[key], previous[key] * .8 + last[key] * .2)

    def test_input_dropout_only_applies_while_training(self):
        args = make_parser().parse_args(["train", "--epochs-x", "2", "--epochs-y", "2", "--input-dropout", ".3"])
        args.lr, args.hidden_widths, args.dropout = .001, [4], 0.
        data = torch.randn(5, 3), torch.rand(5, 2)
        with patch("train.F.dropout", wraps=train.F.dropout) as dropout:
            head, settings = fit_separate_head(args, data, [[0, 1], [2, 3, 4]], .2, torch.device("cpu"))
        self.assertEqual(settings["input_dropout"], .3)
        self.assertEqual([call.kwargs["p"] for call in dropout.call_args_list], [.3, .3])
        self.assertFalse(head.training)
        torch.testing.assert_close(head(data[0]), head(data[0]))

    def test_fixed_epoch_counts_are_not_raised_to_early_stopping_minimum(self):
        args = make_parser().parse_args(["train", "--epochs-x", "1", "--epochs-y", "2"])
        args.lr, args.epochs, args.hidden_widths, args.dropout = 0.0003, 100, (4,), 0.0
        data = torch.randn(6, 3), torch.rand(6, 2)
        with patch("train.REPORT_TRAINING_LOSS", True), patch("train.report_training_loss") as loss:
            _, settings = fit_separate_head(args, data, [[0, 1], [2, 3], [4, 5]], 0.3, torch.device("cpu"), refit=True)
        self.assertEqual(settings["epochs"], {"x": 1, "y": 2})
        self.assertEqual(settings["learning_rate"], 0.0003)
        self.assertEqual([(call.args[0].split()[-1], call.args[2], call.args[4]) for call in loss.call_args_list], [
            ("X", 1, 1), ("Y", 1, 2), ("Y", 2, 2),
        ])
