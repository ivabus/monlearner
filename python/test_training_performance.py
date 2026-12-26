import io
import os
import random
import unittest
from contextlib import redirect_stdout
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch
from PIL import Image

import train
from model import FusionEncoder, SeparateMLPHead, denormalize
from similar import close_phash_pairs
from training_pool import ResidentXYBatches, tensor_loader, training_workers, xy_training_batches


class TrainingPerformanceTest(unittest.TestCase):
    def test_twenty_lanes_match_scalar_folds_and_normalize_only_once(self):
        # Nine singleton groups and one large pHash cluster give both short
        # minibatches and a missing optimizer step in the first fold.
        groups = [list(range(6))] + [[i] for i in range(6, 15)]
        rng = torch.Generator().manual_seed(7)
        x, y = torch.randn(15, 7, generator=rng), torch.rand(15, 2, generator=rng)
        args = SimpleNamespace(
            head="separate-mlp", backbone="fusion-v03", layers=[12], val_fraction=.2, seed=13,
            hidden_widths=[9, 4], dropout=0., epochs_x=2, epochs_y=3, lr=.002, cosine_lr=True,
            batch_size=4, output="unused",
        )
        encoder = SimpleNamespace(device=torch.device("cpu"), signature="test", backbone=args.backbone, image_size=384)
        md5s = [f"{i:032x}" for i in range(len(x))]
        with (patch("train.atomic_save") as save, redirect_stdout(io.StringIO()),
              patch("train.F.layer_norm", wraps=train.F.layer_norm) as normalize,
              patch("train.torch.bmm", wraps=torch.bmm) as bmm,
              patch("train.parallel_training", side_effect=AssertionError("unexpected worker pool"))):
            train.fit_evaluated_head(args, encoder, {}, (x, y), groups, md5s)
        normalize.assert_called_once()
        self.assertEqual(normalize.call_args.args[0].shape, x.shape)
        self.assertEqual({call.args[0].size(0) for call in bmm.call_args_list}, {2, 20})
        self.assertLessEqual(max(call.args[0].size(1) for call in bmm.call_args_list), args.batch_size)
        saved = save.call_args.args[0]
        self.assertEqual(saved["evaluation"]["oof_mae"]["folds"], 10)
        self.assertEqual(saved["epochs"], {"x": 2, "y": 3})
        for fold in [*train.grouped_folds(groups, args.seed), []]:
            held_out = [i for group in fold for i in group]
            rows = sorted(set(range(len(x))) - set(held_out))
            reference = SeparateMLPHead(x.shape[1], hidden_widths=args.hidden_widths, dropout=0.)
            for axis, model in enumerate((reference.x, reference.y)):
                train.train_mlp_axis(
                    model, x[rows], y[rows, axis:axis + 1], args, encoder.device,
                    args.seed + 1000 * axis, (args.epochs_x, args.epochs_y)[axis], fixed_epochs=True,
                )
            if held_out:
                actual = torch.tensor([saved["oof_predictions"][md5s[i]] for i in held_out])
                torch.testing.assert_close(actual, denormalize(reference.eval()(x[held_out])), atol=1e-5, rtol=1e-5)
            else:
                torch.testing.assert_close(saved["head"], reference.state_dict())

    def test_lane_selection_stops_independently_and_refits_on_all_rows(self):
        args = SimpleNamespace(
            backbone="fusion-v03", seed=5, hidden_widths=[4], dropout=0., lr=.001, batch_size=3,
            epochs=9, patience=1, epochs_x=None, epochs_y=None,
        )
        data = torch.randn(8, 3), torch.rand(8, 2)
        groups = [[i, i + 1] for i in range(0, 8, 2)]
        # X stops at epoch 3. Its later (lower) MAE must be ignored.
        scores = [torch.tensor(pair)[:, None] for pair in ((.1, .4), (.2, .3), (.3, .2), (.01, .1), (.02, .2))]
        with (patch("train.MIN_SEPARATE_MLP_EPOCHS", 3),
              patch("train.F.l1_loss", side_effect=scores) as validation):
            head, settings = train.fit_separate_head(args, data, groups, .25, torch.device("cpu"), refit=True)
        self.assertEqual(validation.call_count, 5)
        self.assertEqual(settings["epochs"], {"x": 1, "y": 3})
        args.epochs_x, args.epochs_y = 1, 3
        fixed, _ = train.fit_separate_head(args, data, groups, .25, torch.device("cpu"))
        torch.testing.assert_close(head.state_dict(), fixed.state_dict())

    def test_mps_worker_limit_and_override(self):
        mps = torch.device("mps")
        with patch.dict(os.environ), patch("training_pool.os.cpu_count", return_value=16) as cpu_count:
            os.environ.pop("MONLEARNER_MPS_WORKERS", None)
            self.assertEqual(training_workers(mps, 12), 2)
            for raw, expected in (("1", 1), ("6", 6), ("99", 10), ("0", 2), ("-1", 2), ("bad", 2)):
                with self.subTest(raw=raw):
                    os.environ["MONLEARNER_MPS_WORKERS"] = raw
                    self.assertEqual(training_workers(mps, 12), expected)
            os.environ["MONLEARNER_MPS_WORKERS"] = "8"
            self.assertEqual(training_workers(mps, 3), 3)
            self.assertEqual(training_workers(torch.device("cpu"), 8), 1)
            cpu_count.return_value = 4
            self.assertEqual(training_workers(mps, 12), 4)
            cpu_count.return_value = None
            self.assertEqual(training_workers(mps, 12), 1)

    def test_phash_pairs_match_scalar_reference_including_high_bits_and_duplicates(self):
        rng = random.Random(3)
        values = [rng.getrandbits(64) for _ in range(250)] + [0, 1 << 63, 0, 2**64 - 1]
        items = [(v, i) for i, v in enumerate(values)]
        for limit in (0, 1, 9, 32, 64):
            expected = [(d, i, j) for (a, i), (b, j) in combinations(items, 2) if (d := (a ^ b).bit_count()) <= limit]
            self.assertEqual(list(close_phash_pairs(iter(items), limit)), expected)
        self.assertEqual(list(close_phash_pairs([], 9)), [])

    def test_resident_loader_preserves_order_across_epochs_and_tail_batch(self):
        x = torch.arange(42).reshape(14, 3)
        y = x[:, :1]
        def collect(loader):
            torch.manual_seed(123)
            return [[(a.tolist(), b.tolist()) for a, b in loader] for _ in range(3)]
        old = tensor_loader(x, y, batch_size=4, shuffle=True)
        self.assertEqual(collect(old), collect(ResidentXYBatches(x, y, torch.device('cpu'), 4)))
        with patch('training_pool.MAX_RESIDENT_XY_BYTES', 1):
            self.assertEqual(collect(old), collect(xy_training_batches(x, y, torch.device('mps'), 4)))

    def test_fusion_can_prepare_without_models_and_rejects_changed_weights(self):
        with TemporaryDirectory() as tmp:
            weights = Path(tmp) / 'weights'
            weights.write_bytes(b'test')
            with patch('model.cached_weights_path', return_value=weights), patch('model.timm.create_model') as build:
                encoder = FusionEncoder(weights, torch.device('cpu'), backbone='fusion-v03')
                self.assertEqual(encoder.prepare(Image.new('RGB', (5, 9))).shape, (2, 3, 384, 384))
                self.assertEqual((encoder.dino.padding, encoder.padding), ((124, 116, 104), (128, 128, 128)))
                build.assert_not_called()
                weights.write_bytes(b'new snapshot')
                with self.assertRaises(OSError):
                    _ = encoder.dino.model
                with self.assertRaises(OSError):
                    _ = encoder.siglip
                build.assert_not_called()
