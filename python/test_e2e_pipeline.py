"""Offline lifecycle of the Arena import model, including the Rust asset boundary."""

import csv
import hashlib
import json
import math
import statistics
import subprocess
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch
from safetensors import safe_open

from arena_bootstrap import predict_bootstrap_elo, train_arena_bootstrap
from arena_data import (
    ArenaMatch, read_arena_items, read_arena_matches, recompute_arena_ratings, write_arena_checkpoint, write_arena_matches,
)
from images import md5_bytes
from import_model import RATINGS, RatingEnsemble, build_image_rating
from import_regressor import train_import_regressor
from inference import Inference, LoadedModel
from model import BACKBONES, SeparateMLPHead, atomic_save, fuse_features
from train import fusion_cache_dir, store_embeddings


RUST = Path(__file__).resolve().parents[1] / "rust-infer"


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


class PipelineTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(torch.random.fork_rng(devices=[]))
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        torch.manual_seed(123)
        self.xy = self.root / "head.pt"
        self.rating = self.root / "rating-model.pt"
        self.output = self.root / "import-model.pt"
        self.report = self.root / "import-validation.csv"
        self.cache = self.root / "cache"
        self.dataset = self.root / "import-training.csv"
        self.items = self.root / "arena-items.csv"
        self.matches = self.root / "arena-matches.csv"
        self.bootstrap = self.root / "arena-bootstrap.pt"

        spec = json.loads((RUST / "model/architecture-v0.6.json").read_text(encoding="utf-8"))
        # Only the encoder metadata is needed when all fusion vectors are cached.
        self.encoder = SimpleNamespace(
            signature=spec["encoder_signature"], backbone="fusion-v03", spec=BACKBONES["fusion-v03"],
            device=torch.device("cpu"), image_size=384, blocks=(12,),
            dino=SimpleNamespace(signature="dino", spec=BACKBONES["base"], all_blocks=range(1, 13), legacy_blocks=()),
            siglip_signature="siglip", siglip_dim=1024,
        )
        self.xy_head = SeparateMLPHead(1792, hidden_widths=[512, 512]).eval()
        torch.save({
            "encoder": self.encoder.signature, "backbone": "fusion-v03", "image_size": 384, "blocks": [12],
            "head_kind": "separate-mlp", "architecture_version": "0.3", "hidden_widths": [512, 512],
            "head": self.xy_head.state_dict(), "axes": {"x": "X", "y": "Y"},
        }, self.xy)
        torch.save({
            "kind": "monbooru-image-rating-v1", "encoder_signature": self.encoder.signature,
            "classes": RATINGS[:-1], "feature_dim": 1792, "widths": [64],
            "model": build_image_rating([64], 1792).state_dict(),
        }, self.rating)

    def write_dataset(self):
        # Use subsampled RGB and grayscale pixels as the two synthetic feature blocks.
        pixels = torch.randint(256, (24, 32, 32, 3), dtype=torch.uint8)
        images = [b"P6\n32 32\n255\n" + image.numpy().tobytes() for image in pixels]
        self.md5s = [md5_bytes(image) for image in images]
        self.features = fuse_features(pixels[:, ::2, ::2].flatten(1).float(), pixels.float().mean(-1).flatten(1))
        store_embeddings(fusion_cache_dir(self.cache, self.encoder.signature), self.md5s, self.features, 1792)

        # Two tagged images, a near duplicate, and a neighbor connected only through that duplicate.
        phashes = [md5[:16] for md5 in self.md5s[:20]] + [f"{bits:016x}" for bits in (0, 1, 0xff, 0xffff)]
        with self.dataset.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(("gallery", "image_id", "md5", "sha256", "phash", "label", "rating", "meta_validation"))
            for i, image in enumerate(images):
                writer.writerow((
                    "default" if i % 2 else "streaming", i + 1, self.md5s[i], hashlib.sha256(image).hexdigest(),
                    phashes[i], i % 2, RATINGS[i % 4], int(i in (20, 21)),
                ))

    def bootstrap_arena(self, common):
        with redirect_stdout(StringIO()):
            train_arena_bootstrap(SimpleNamespace(**common, epochs=3), self.encoder, load(self.xy), source=None)
        self.assertTrue(self.bootstrap.is_file())
        self.assertTrue(self.items.is_file())
        saved = load(self.bootstrap)
        self.assertEqual(saved["kind"], "arena-bootstrap-v1")
        self.assertEqual(saved["train_images"], 20)
        self.assertCountEqual(saved["oof_logits"], self.md5s[:20])
        logits = list(saved["oof_logits"].values())
        self.assertAlmostEqual(saved["logit_mean"], statistics.mean(logits))
        self.assertAlmostEqual(saved["logit_std"], statistics.pstdev(logits))
        self.assertGreater(saved["logit_std"], 0)
        items = read_arena_items(self.items)
        self.assertCountEqual([item.md5 for item in items], self.md5s[:22])
        for item in items:
            self.assertEqual(item.elo, item.init_elo)
        return sorted(items, key=lambda item: item.image_id)

    def play_matches(self, items):
        # An 18-image cycle followed by two undone votes involving only unplayed images.
        matches = []
        for i in range(20):
            left = items[i]
            right = items[(i + 1) % 18] if i < 18 else items[i + 2]
            matches.append(ArenaMatch(
                str(i + 1), f"2026-01-01T00:00:{i:02d}Z", left.md5, right.md5, left.image_id, right.image_id,
                left.gallery, right.gallery, ("left", "right", "draw")[i % 3], undone=i >= 18,
            ))
        write_arena_matches(self.matches, matches)
        votes = read_arena_matches(self.matches)
        self.assertEqual(votes, matches)
        rated, scale = recompute_arena_ratings(items, votes, mode="bt-map")
        permuted, _ = recompute_arena_ratings(items, votes[::-1], mode="bt-map")
        self.assertEqual(rated, permuted)
        self.assertEqual(sum(item.wins for item in rated), 12)
        self.assertEqual(sum(item.losses for item in rated), 12)
        self.assertEqual(sum(item.draws for item in rated), 12)
        self.assertAlmostEqual(scale["center"], statistics.median(item.elo for item in rated))
        self.assertAlmostEqual(scale["std"], statistics.pstdev(item.elo for item in rated))
        for item in rated:
            self.assertTrue(-10 < item.score < 10, item)
            self.assertAlmostEqual(item.score, 10 * math.tanh((item.elo - scale["center"]) / (3 * scale["std"])))
            if item.image_id <= 18:
                self.assertEqual(item.matches, 2)
                self.assertNotAlmostEqual(item.elo, item.init_elo)
            else:
                self.assertEqual(item.matches, 0)
                self.assertEqual(item.elo, item.init_elo)
        write_arena_checkpoint(self.items, self.matches, rated, votes)
        return rated

    def train_regressor(self, common, rated):
        args = SimpleNamespace(
            **common, output=self.output, report=self.report,
            xy_checkpoint_sha256=hashlib.sha256(self.xy.read_bytes()).hexdigest(),
            ensemble_size=2, hidden_widths=(16, 8), epochs=6, pairwise_weight=0.25, played_weight=4.0, batch_size=16,
        )
        with redirect_stdout(StringIO()):
            train_import_regressor(args, self.encoder, load(self.xy), source=None)
        self.assertTrue(self.output.is_file())
        saved = load(self.output)
        self.assertEqual(saved["score_mode"], "regression")
        self.assertEqual(saved["import_architecture"], "two-head-import-regressor-v1")
        self.assertTrue(saved["has_rank"])
        self.assertEqual(saved["played_weight"], 4.0)
        self.assertEqual(saved["pairwise_weight"], 0.25)
        self.assertEqual(saved["ensemble_size"], 2)
        self.assertEqual(saved["ensemble_epochs"], [6, 6])
        self.assertEqual(saved["hidden_widths"], [16, 8])
        self.assertEqual(saved["batch_size"], 16)
        self.assertCountEqual([key for key, _ in saved["training_samples"]], self.md5s[:20])
        self.assertCountEqual([key for key, _ in saved["validation_samples"]], self.md5s[20:22])
        self.assertCountEqual(saved["oof_predictions"], self.md5s[:20])
        self.assertEqual(saved["metrics"]["oof"]["pairwise_accuracy"]["matches"], 12)
        self.assertEqual(saved["validation_report_sha256"], hashlib.sha256(self.report.read_bytes()).hexdigest())
        with self.report.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        self.assertCountEqual([row["md5"] for row in rows], self.md5s[:22])
        by_md5 = {item.md5: item for item in rated}
        errors = {"oof": [], "validation": []}
        for row in rows:
            item = by_md5[row["md5"]]
            score, target = float(row["import_score"]), float(row["target_score"])
            rank = float(row["rank"])
            self.assertEqual(row["score_mode"], "regression")
            self.assertTrue(-10 <= score <= 10)
            self.assertTrue(-10 <= rank <= 10)
            self.assertAlmostEqual(target, item.score, places=5)
            self.assertEqual(float(row["elo"]), item.elo)
            self.assertEqual(int(row["matches"]), item.matches)
            if item.image_id <= 20:
                self.assertEqual(row["meta_validation"], "0")
                self.assertGreater(int(row["oof_fold"]), 0)
                self.assertEqual(score, saved["oof_predictions"][item.md5])
                self.assertEqual(rank, saved["oof_rank_predictions"][item.md5])
                errors["oof"].append(rank - target)
            else:
                self.assertEqual(row["meta_validation"], "1")
                self.assertEqual(row["oof_fold"], "")
                self.assertEqual(score, float(row["train_import_score"]))
                self.assertEqual(rank, float(row["train_rank"]))
                errors["validation"].append(rank - target)
        for split, values in errors.items():
            metrics = saved["metrics"][split]
            self.assertEqual(metrics["images"], len(values))
            self.assertAlmostEqual(metrics["mae"], statistics.mean(map(abs, values)))
            self.assertAlmostEqual(metrics["rmse"], math.sqrt(statistics.mean(v * v for v in values)))
            for key in ("kendall", "spearman"):
                self.assertTrue(-1 <= metrics[key] <= 1)
        return saved, rows

    def check_inference(self, saved, rows):
        worker = Inference(SimpleNamespace(
            checkpoint=self.xy, import_checkpoint=self.output, cache=self.cache, device="cpu", weights=None,
        ))
        self.addCleanup(worker.close)
        active = worker.models["import"]
        self.assertIsInstance(active, LoadedModel)
        active.initialize(self.encoder)
        info = active.info()
        self.assertEqual(info["import_mode"], "regression")
        self.assertEqual(info["score_range"], [-10.0, 10.0])
        self.assertEqual(info["trained_at"], saved["trained_at"])
        for key in ("trained_at", "activated_at"):
            self.assertIsNotNone(datetime.fromisoformat(info[key]).tzinfo)
        smoke = active.smoke_test()
        self.assertIs(smoke["ok"], True)
        self.assertTrue(-10 <= smoke["sample_output"] <= 10)

        candidate = self.root / ".import-candidate-nan"
        corrupt = load(self.output)
        corrupt["model"]["members.0.trunk.1.weight"].fill_(float("nan"))
        atomic_save(corrupt, candidate)
        # A bad report or candidate name would also return "failed" before running the smoke test.
        broken = LoadedModel(candidate, "import")
        broken.initialize(self.encoder)
        with self.assertRaises(ValueError) as rejected:
            broken.smoke_test()
        with redirect_stderr(StringIO()):
            result = worker.reload(["import"], candidate=candidate.name, offline=True)
        self.assertEqual(result["outcomes"]["import"], "failed")
        self.assertIs(result["smoke"]["import"]["ok"], False)
        self.assertEqual(result["smoke"]["import"]["error"], str(rejected.exception))
        self.assertIs(worker.models["import"], active)
        self.assertEqual(worker.models["import"].smoke_test(), smoke)
        self.assertTrue(candidate.is_file())

        request = [{"md5": md5} for md5 in self.md5s[:22]]
        predictions = worker.execute({"op": "predict", "kind": "import", "revision": active.id, "rows": request})
        self.assertIsNone(predictions["problem"])
        for row in rows:
            predicted = predictions["values"][row["md5"]]
            self.assertAlmostEqual(predicted["score"], float(row["train_import_score"]), delta=1e-5)
            self.assertAlmostEqual(predicted["std"], float(row["train_import_std"]), delta=1e-5)
            self.assertAlmostEqual(predicted["rank"], float(row["train_rank"]), delta=1e-5)
            self.assertAlmostEqual(predicted["rank_std"], float(row["train_rank_std"]), delta=1e-5)
        with torch.inference_mode():
            actual = worker.predict_arena_init({"rows": request, "bootstrap_path": str(self.bootstrap)})
            features = self.features[:22]
            _, expected = predict_bootstrap_elo(load(self.bootstrap), self.encoder, features, self.xy_head(features))
        self.assertIsNone(actual["problem"])
        self.assertCountEqual(actual["values"], self.md5s[:22])
        for md5, elo in zip(self.md5s[:22], expected, strict=True):
            self.assertAlmostEqual(actual["values"][md5], elo, delta=1e-3)
        # Only held-out items were initialized with the final head. Training items used OOF logits.
        for item in read_arena_items(self.items):
            if item.md5 in self.md5s[20:22]:
                self.assertAlmostEqual(actual["values"][item.md5], item.init_elo, delta=1e-3)

    def check_rust_export(self, saved):
        output = self.root / "import.safetensors"
        result = subprocess.run([
            sys.executable, RUST / "export_head.py", "--architecture", "0.6",
            "--import-checkpoint", self.output, "--output", output,
        ], capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        expected = {
            **saved["score_model"]["head"],
            **{f"import.{key}": value for key, value in saved["model"].items()},
            **{f"image_rating.{key}": value for key, value in saved["image_rating"]["model"].items()},
        }
        with safe_open(output, framework="pt", device="cpu") as asset:
            metadata = asset.metadata()
            self.assertEqual(metadata["architecture"], "0.6")
            self.assertEqual(metadata["import_score_mode"], "regression")
            self.assertEqual(metadata["import_regressor_members"], "2")
            self.assertEqual(json.loads(metadata["import_widths"]), [16, 8])
            self.assertEqual(json.loads(metadata["image_rating_widths"]), [64])
            self.assertCountEqual(asset.keys(), expected)
            for key, tensor in expected.items():
                torch.testing.assert_close(asset.get_tensor(key), tensor, rtol=0, atol=0, msg=key)

    def test_arena_to_rust_export(self):
        self.write_dataset()
        common = dict(
            offline=True, dataset=self.dataset, cache=self.cache, arena_dir=self.root,
            rating_checkpoint=self.rating, seed=42, workers=1, embed_batch_size=2,
        )
        items = self.bootstrap_arena(common)
        rated = self.play_matches(items)
        saved, rows = self.train_regressor(common, rated)
        self.check_inference(saved, rows)
        self.check_rust_export(saved)

    def test_legacy_rating_ensemble(self):
        # Legacy checkpoints predate score_mode and score_range.
        torch.save({
            "kind": "streaming-import-v1", "import_architecture": "rating-ensemble-v1",
            "score_model": load(self.xy), "image_rating": load(self.rating), "hidden_widths": [16, 8],
            "model": RatingEnsemble(1792, [16, 8]).state_dict(), "threshold": 0.5,
        }, self.output)
        model = LoadedModel(self.output, "import")
        model.initialize(self.encoder)
        info = model.info()
        self.assertEqual(info["import_mode"], "classification")
        self.assertEqual(info["score_range"], [0.0, 1.0])
        smoke = model.smoke_test()
        self.assertIs(smoke["ok"], True)
        self.assertTrue(0 <= smoke["sample_output"] <= 1)


if __name__ == "__main__":
    unittest.main()
