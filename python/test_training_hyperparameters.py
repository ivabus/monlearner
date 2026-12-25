import unittest
from unittest.mock import patch

import torch

from cli import make_parser
from train import fit_separate_head


class TrainingHyperparametersTest(unittest.TestCase):
    def test_cli_accepts_independent_axis_epochs(self):
        parser = make_parser()
        xy = parser.parse_args(["train", "--lr", "2e-4", "--epochs-x", "1", "--epochs-y", "3"])
        self.assertEqual((xy.lr, xy.epochs_x, xy.epochs_y), (0.0002, 1, 3))
        recommendation = parser.parse_args(["train-import", "--lr", "3e-4", "--epochs", "7"])
        self.assertEqual((recommendation.lr, recommendation.epochs), (0.0003, 7))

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
