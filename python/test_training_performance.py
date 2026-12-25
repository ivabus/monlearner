import os
import random
import unittest
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from PIL import Image

from model import FusionEncoder
from similar import close_phash_pairs
from training_pool import ResidentXYBatches, tensor_loader, training_workers, xy_training_batches


class TrainingPerformanceTest(unittest.TestCase):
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
