import base64
from collections import OrderedDict
from contextlib import redirect_stderr
import hashlib
from io import BytesIO, StringIO
import json
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
from PIL import Image

if __package__ == "python":
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import concepts
from images import ImageError
from import_model import KIND, RATINGS, build_image_rating, import_features
from import_regressor import (
    IMPORT_REGRESSOR_ARCH, TWO_HEAD_REGRESSOR_ARCH, ImportRegressorEnsemble, TwoHeadRegressorEnsemble,
)
from inference import ArenaBootstrapModel, Inference, LoadedModel, _validate_import_metadata
from model import ALL_BLOCKS, BACKBONES, FEATURE_DIM, LEGACY_BLOCKS, fuse_features, linear_head
from monembeddb import FUSION_DIM, SIGLIP_MODEL, compatible_signature
from similar import embedding_pair_page
from train import fusion_cache_dir


class SimilarityPaginationTest(unittest.TestCase):
    def test_invalid_page_ranges_are_rejected_before_tiling(self):
        for page, size in ((0, 1), (-1, 12), (1, 0), (1, -1), (1.5, 1)):
            with self.subTest(page=page, size=size), self.assertRaises(ValueError):
                embedding_pair_page([], 0., page, size)

    def test_retention_limit_bounds_last_page_and_count(self):
        vector = torch.tensor([1., 0.])
        items = [(SimpleNamespace(label=label, id=i), vector) for label in (1, 0) for i in range(5)]
        with patch("similar._MAX_RETAINED_PAIRS", 10), patch("similar._TILE_COLUMNS", 3):
            for requested, size, page, pages, expected in (
                (1, 4, 1, 3, [(0, 0), (0, 1), (0, 2), (0, 3)]),
                (2, 4, 2, 3, [(0, 4), (1, 0), (1, 1), (1, 2)]),
                (10 ** 30, 4, 3, 3, [(1, 3), (1, 4)]),
                (2, 30, 1, 1, [(i, j) for i in range(2) for j in range(5)]),
            ):
                with self.subTest(requested=requested, size=size):
                    covered, count, current, page_count, pairs = embedding_pair_page(items, 1., requested, size)
                    self.assertEqual((covered, count, current, page_count), (10, 10, page, pages))
                    self.assertEqual([(left.id, right.id) for _, _, left, right in pairs], expected)

    def test_cosine_rounds_only_values_within_one_part_per_million_of_one(self):
        items = [(SimpleNamespace(label=1), torch.tensor([1., 0.]))]
        items.extend((SimpleNamespace(label=0, id=i), torch.tensor([1., offset]))
                     for i, offset in enumerate((.001, .002)))
        _, count, _, _, pairs = embedding_pair_page(items, 1., 1, 10)
        self.assertEqual(count, 1)
        self.assertEqual([(score, right.id) for score, _, _, right in pairs], [(1., 0)])


class RatingActivationTest(unittest.TestCase):
    def test_xy_candidate_is_published_only_after_successful_initialization(self):
        with TemporaryDirectory() as directory:
            target = Path(directory) / "head.pt"
            candidate = Path(directory) / ".xy-candidate-test"
            worker = Inference(SimpleNamespace(
                checkpoint=target, import_checkpoint=target.with_name("import.pt"),
                cache=Path(directory), device="cpu", weights=None,
            ))
            self.addCleanup(worker.close)
            target.write_bytes(b"active")
            candidate.write_bytes(b"candidate")
            old = SimpleNamespace(revision="old", id="old", encoder=object(), info=lambda: "old")
            new = SimpleNamespace(revision="new", id="new", encoder=object(), info=lambda: "new")
            worker.models["xy"] = old
            worker.device = SimpleNamespace(type="mps")
            worker.initialize = Mock(side_effect=[RuntimeError("initialization failed"), {"ok": True}])
            request = {"op": "reload", "kinds": ["xy"], "candidate": candidate.name}
            with (patch("inference.LoadedModel", return_value=new),
                  patch("inference.checkpoint_file_revision", return_value="new"),
                  patch("inference.torch.mps.empty_cache", side_effect=RuntimeError("cleanup failed")) as cleanup,
                  redirect_stderr(StringIO())):
                self.assertEqual(worker.execute(request)["outcomes"], {"xy": "failed"})
                self.assertEqual(target.read_bytes(), b"active")
                self.assertIs(worker.models["xy"], old)
                self.assertEqual(worker.validated_revisions, {})
                cleanup.assert_not_called()
                self.assertEqual(worker.execute(request)["outcomes"], {"xy": "loaded"})
                cleanup.assert_called_once()
                self.assertEqual(worker.validated_revisions, {"xy": "new"})
                self.assertEqual(worker.reload(["xy"])["outcomes"], {"xy": "current"})
            self.assertEqual(target.read_bytes(), b"candidate")
            self.assertIs(worker.models["xy"], new)
            self.assertFalse(candidate.exists())


class InferenceTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.xy = self.root / "head.pt"
        self.imp = self.root / "import.pt"
        self.worker = Inference(SimpleNamespace(
            checkpoint=self.xy, import_checkpoint=self.imp, cache=self.root, device="cpu", weights=None,
        ))
        self.addCleanup(self.worker.close)
        self.keys = [f"{i:032x}" for i in range(5)]
        self.encoder = SimpleNamespace(signature=compatible_signature(), backbone="fusion-v03",
                                       spec=BACKBONES["fusion-v03"], device=torch.device("cpu"), image_size=384)
        self.score = {"backbone": self.encoder.backbone, "encoder": self.encoder.signature, "blocks": [12],
                      "head": linear_head(FUSION_DIM).state_dict(), "axes": {"x": "X", "y": "Y"}}

    def activate(self, kind, saved):
        path = self.worker.paths[kind]
        torch.save(saved, path)
        model = self.worker.models[kind] = LoadedModel(path, kind)
        return model

    def test_json_lines_escape_unpaired_surrogates_and_keep_serving(self):
        requests = [{"op": "semantic_search", "query": "\ud800", "candidate_md5s": []}, {"op": "info"}]
        process = subprocess.run(
            [sys.executable, "-B", str(Path(__file__).with_name("inference.py")),
             "--cache", self.root, "--device", "cpu"],
            input="".join(json.dumps(request) + "\n" for request in requests).encode(),
            capture_output=True, check=True, timeout=60,
        )
        first, second = map(json.loads, process.stdout.decode("ascii").splitlines())
        self.assertEqual(first["result"]["query"], "\ud800")
        self.assertEqual(second["result"], {"xy": None, "import": None, "has_xy": False,
                                            "checkpoint": None, "axes": None, "import_model": None})

    def save_v07(self):
        head = TwoHeadRegressorEnsemble(FUSION_DIM, [8], 2, meta_widths=[4], xy_dim=0).eval()
        classifier = build_image_rating([], FUSION_DIM)
        with torch.no_grad():
            classifier[0].weight.zero_()
            classifier[0].bias.zero_()
            classifier[0].weight[:, :4].copy_(torch.eye(4))
        saved = {
            "kind": KIND, "score_model": None, "architecture_version": "0.7", "has_xy": False, "xy_dim": 0,
            "import_architecture": TWO_HEAD_REGRESSOR_ARCH, "hidden_widths": [8], "meta_widths": [4],
            "ensemble_size": 2, "model": head.state_dict(), "encoder": self.encoder.signature,
            "blocks": [12], "threshold": .25, "uncertainty_band": [-1., 1.],
            "oof_predictions": {self.keys[0]: 1.2},
            "image_rating": {"kind": "monbooru-image-rating-v1", "encoder_signature": self.encoder.signature,
                             "feature_dim": FUSION_DIM, "classes": RATINGS[:-1], "widths": [],
                             "model": classifier.state_dict()},
        }
        torch.save(saved, self.imp)
        return head

    def test_v07_reload_and_info_without_xy(self):
        worker = Inference(SimpleNamespace(checkpoint=None, import_checkpoint=None, cache=self.root,
                                           device="cpu", weights=None))
        self.addCleanup(worker.close)
        self.assertEqual(worker.execute({"op": "reload"})["outcomes"], {"xy": "missing", "import": "missing"})
        self.save_v07()
        with (patch("inference.make_encoder", return_value=self.encoder) as make,
              patch("import_model.import_features", side_effect=AssertionError)):
            result = worker.execute({"op": "reload", "kinds": ["xy", "import"], "offline": True,
                                     "checkpoint": None, "import_checkpoint": str(self.imp)})
        self.assertEqual(result["outcomes"], {"xy": "missing", "import": "loaded"}, result["smoke"])
        self.assertEqual(worker.reload()["outcomes"], {"xy": "missing", "import": "current"})
        make.assert_called_once_with("fusion-v03", 384, worker.device, None, local_files_only=True)
        info = worker.execute({"op": "info"})
        self.assertEqual(result["info"], info)
        self.assertFalse(info["has_xy"])
        self.assertIsNone(info["axes"])
        self.assertIsNone(info["checkpoint"])
        self.assertIsNone(info["xy"])
        self.assertEqual(info["import_model"], info["import"])
        self.assertTrue(info["import"]["has_rank"])
        self.assertFalse(info["import"]["has_xy"])
        self.assertIsNone(info["import"]["axes"])
        model = worker.models["import"]
        self.assertEqual(model.blocks, (12,))
        self.assertIsNone(model.head.score_head)
        self.assertEqual(worker.execute({"op": "oof", "kind": "import"}), {})
        cold = Inference(SimpleNamespace(import_checkpoint=self.imp, cache=self.root, device="cpu", weights=None))
        self.addCleanup(cold.close)
        self.assertEqual(cold.info()["import"]["revision"], model.id)
        self.assertIsNone(cold.models["import"].encoder)

    def test_v07_switch_keeps_xy_until_import_passes_smoke(self):
        old = self.activate("xy", self.score)
        self.worker.concept_axes[f"{old.id}:x:0"] = {}
        self.save_v07()
        request = {"op": "reload", "checkpoint": None, "import_checkpoint": str(self.imp)}
        with patch("inference.make_encoder", side_effect=ValueError("offline")), redirect_stderr(StringIO()):
            self.assertEqual(self.worker.execute(request)["outcomes"]["import"], "failed")
        self.assertIs(self.worker.models["xy"], old)
        self.assertEqual(self.worker.paths["xy"], self.xy)
        self.assertTrue(self.worker.concept_axes)
        with patch("inference.make_encoder", return_value=self.encoder):
            self.assertEqual(self.worker.execute(request)["outcomes"]["import"], "loaded")
        self.assertIsNone(self.worker.models["xy"])
        self.assertIsNone(self.worker.paths["xy"])
        self.assertFalse(self.worker.concept_axes)

    def test_v07_predictions_without_xy(self):
        head = self.save_v07()
        worker = self.worker
        with patch("inference.make_encoder", return_value=self.encoder):
            self.assertEqual(worker.reload()["outcomes"], {"xy": "missing", "import": "loaded"})
        model = worker.models["import"]
        features = torch.eye(4, FUSION_DIM)
        rows = [{"md5": key} for key in self.keys[:4]]
        for row, vector in zip(rows, features, strict=True):
            worker.embeddings.put(self.encoder.signature, row["md5"], vector)
        with torch.no_grad():
            imp, rank = head.member_both_scores(features, torch.arange(4))
            imp, rank = imp * 20 - 10, rank * 20 - 10
        with patch("inference.import_features", side_effect=AssertionError):
            batch = worker.execute({"op": "predict", "revision": model.id, "rows": rows})
            model.predictions.clear()
            single = worker.execute({"op": "predict_import", "revision": model.id, "rows": rows[:1]})
        json.dumps(batch, allow_nan=False)
        for i, row in enumerate(rows):
            prediction = batch["values"][row["md5"]]
            self.assertIsNone(prediction["x"])
            self.assertIsNone(prediction["y"])
            self.assertEqual(prediction["rating"], RATINGS[i])
            self.assertEqual(prediction["threshold"], .25)
            self.assertEqual(prediction["uncertainty_band"], [-1., 1.])
            score = prediction["import_score"]
            self.assertEqual(prediction["recommendation"],
                             "uncertain" if -1 <= score <= 1 else "recommended" if score >= .25 else "rejected")
            for name, members in (("import_score", imp), ("rank", rank)):
                self.assertAlmostEqual(prediction[name], members[:, i].mean().item(), places=5)
                std = "import_std" if name == "import_score" else "rank_std"
                self.assertAlmostEqual(prediction[std], members[:, i].std(unbiased=False).item(), places=5)
            if i == 0:
                for key in ("import_score", "import_std", "rank", "rank_std"):
                    self.assertAlmostEqual(single["values"][row["md5"]][key], prediction[key], places=5)

    def test_v07_concepts_and_heatmap_selection_without_xy(self):
        self.save_v07()
        worker = Inference(SimpleNamespace(import_checkpoint=self.imp, cache=self.root, device="cpu", weights=None))
        self.addCleanup(worker.close)
        for key, vector in zip(self.keys[:4], torch.eye(4, FUSION_DIM), strict=True):
            worker.embeddings.put(self.encoder.signature, key, vector)
        for axis in ("x", "y"):
            with self.assertRaisesRegex(ValueError, "Модель X/Y не загружена"):
                worker.execute({"op": "patch_heatmap", "head": axis})
        for axis in ("import", "rank"):
            report = worker.execute({"op": "discover_concepts", "head": "import", "axis": axis,
                                     "candidate_md5s": self.keys[:4], "n_axes": 2})
            self.assertTrue(report["available"], report["problem"])
            self.assertEqual(report["axis"], axis)
            self.assertEqual(report["analyzed"], 4)
            self.assertIsNone(worker.models["import"].encoder)

        self.prepare_heatmap_encoder()
        self.encoder.encode = Mock(return_value=torch.zeros(1, FUSION_DIM))
        buffer = BytesIO()
        Image.new("RGB", (8, 4)).save(buffer, "PNG")
        data = base64.b64encode(buffer.getvalue()).decode()
        with patch("inference.make_encoder", return_value=self.encoder):
            for axis in ("import", "rank"):
                result = worker.execute({"op": "patch_heatmap", "head": axis, "data": data})
                self.assertTrue(result["available"], result["problem"])
                self.assertEqual(result["head"], axis)
                self.assertEqual((result["grid_rows"], result["grid_cols"]), (48, 48))
                self.assertTrue(any(result["combined"]))

    def prepare_heatmap_encoder(self):
        self.encoder.blocks = (12,)
        self.encoder.prepare = Mock(return_value=torch.zeros(2, 3, 1, 1))
        self.encoder.dino = SimpleNamespace(model=Mock())
        self.encoder.dino.model.forward_intermediates.side_effect = (
            lambda pixels, **_: (torch.randn(len(pixels), 576, 768),)
        )
        self.encoder.siglip = SimpleNamespace(attn_pool=lambda tokens: tokens.mean(1),
                                              forward_features=lambda pixels: torch.randn(len(pixels), 576, 1024))

    def test_reload_only_evicts_axes_for_the_replaced_revision(self):
        xy = self.activate("xy", self.score)
        imp = self.activate("import", {"kind": KIND, "score_model": self.score})
        xy_axis, import_axis = f"{xy.id}:x-y:0:abc", f"{imp.id}:import:0:def"
        self.worker.concept_axes.update({xy_axis: {}, import_axis: {}})
        with patch.object(self.worker, "initialize", return_value={"ok": True}):
            self.assertEqual(self.worker.reload(["xy"])["outcomes"], {"xy": "loaded"})
            self.assertIn(xy_axis, self.worker.concept_axes)
            torch.save(dict(self.score, trained_at="later"), self.xy)
            self.assertEqual(self.worker.reload(["xy"])["outcomes"], {"xy": "loaded"})
        self.assertEqual(list(self.worker.concept_axes), [import_axis])

    def test_multi_kind_reload_stages_both_and_rolls_back_on_failed_smoke(self):
        old_xy = self.activate("xy", self.score)
        old_import = self.activate("import", {"kind": KIND, "score_model": self.score})
        axis_id = f"{old_xy.id}:x:0"
        self.worker.concept_axes[axis_id] = {"w": torch.ones(FUSION_DIM), "signature": self.encoder.signature}
        previous = {"xy": old_xy.id, "import": old_import.id}
        self.worker.validated_revisions.update(previous)
        torch.save(dict(self.score, trained_at="later"), self.xy)
        torch.save(dict(old_import.saved, threshold=.1), self.imp)

        def smoke(model, **kwargs):
            self.assertIs(self.worker.models["xy"], old_xy)
            self.assertIs(self.worker.models["import"], old_import)
            if model.kind == "import":
                raise ValueError("invalid import")
            return {"ok": True}

        with patch.object(self.worker, "initialize", side_effect=smoke), redirect_stderr(StringIO()):
            result = self.worker.reload(["xy", "import"])
            self.assertEqual(result["outcomes"], {"xy": "failed", "import": "failed"})
            self.assertEqual(result["smoke"]["import"]["error"], "invalid import")
        self.assertEqual(self.worker.models, {"xy": old_xy, "import": old_import})
        self.assertEqual(self.worker.validated_revisions, previous)
        self.assertIn(axis_id, self.worker.concept_axes)
        torch.save(old_import.saved, self.imp)
        with patch.object(self.worker, "initialize", return_value={"ok": True}):
            self.assertEqual(self.worker.reload(["xy", "import"])["outcomes"], {"xy": "loaded", "import": "loaded"})
        self.assertNotEqual(self.worker.models["xy"].id, old_xy.id)
        self.assertNotEqual(self.worker.models["import"].id, old_import.id)
        self.assertFalse(self.worker.concept_axes)
        self.assertFalse(self.worker.execute({"op": "search_concept_axis", "axis_id": axis_id})["available"])

    def test_info_keeps_nested_metrics_and_omits_duplicate_reports(self):
        xy = {"train_mae": {"x": .2, "y": .3}, "oof_mae": None}
        metrics = {"train": {"images": 20, "mae": .6}, "oof": None,
                   "validation": {"by_rating": {"general": {"roc_auc": .75}}, "precision_at_k": {"20": .8}}}
        self.activate("xy", dict(self.score, metrics=xy))
        model = self.activate("import", {"kind": KIND, "score_model": self.score,
                                         "metrics": dict(metrics, tag_train=metrics["train"])})
        info = self.worker.execute({"op": "info"})
        self.assertTrue(info["has_xy"])
        self.assertEqual(info["axes"], self.score["axes"])
        self.assertEqual(info["xy"]["metrics"], xy)
        self.assertEqual(info["import"]["metrics"], metrics)
        model.saved["metrics"]["validation"]["spearman"] = float("nan")
        self.assertIsNone(json.loads(json.dumps(model.info(), allow_nan=False))["metrics"]["validation"]["spearman"])

    def test_info_wraps_legacy_xy_metrics_in_validation(self):
        losses = {"mse": .05, "mae_x": 1., "mae_y": 2.}
        self.activate("xy", dict(self.score, metrics=losses))
        self.assertEqual(self.worker.execute({"op": "info"})["xy"]["metrics"], {"validation": losses})

    def test_unknown_axis_precedes_empty_candidate_shortcut(self):
        request = {"op": "search_concept_axis", "axis_id": "expired", "candidate_md5s": [], "direction": -1}
        self.assertEqual(self.worker.execute(request), {
            "available": False, "unknown_axis": True, "axis_id": "expired", "direction": -1, "results": [],
            "problem": "Ось концептов устарела или не найдена — выполните поиск осей заново",
        })

    def test_rediscovery_preserves_earlier_steering_vector_and_results(self):
        self.score["head"]["1.bias"].fill_(.5)
        weight = self.score["head"]["1.weight"]
        weight.zero_()
        weight[0, :len(self.keys)] = torch.arange(len(self.keys)) * .001
        self.activate("xy", self.score)
        for key, row in zip(self.keys, torch.eye(len(self.keys), FUSION_DIM)):
            self.worker.embeddings.put(self.encoder.signature, key, row)
        request = {"op": "discover_concepts", "head": "xy", "axis": "x", "n_axes": 1}
        first = self.worker.execute(dict(request, candidate_md5s=self.keys[:3]))["axes"][0]["axis_id"]
        original = self.worker.concept_axes[first]["w"].clone()
        search = {"op": "search_concept_axis", "axis_id": first}
        before = self.worker.execute(search)
        self.assertTrue(before["results"])
        second = self.worker.execute(dict(request, candidate_md5s=self.keys[2:]))["axes"][0]["axis_id"]
        self.assertNotEqual(first, second)
        self.assertIn(second, self.worker.concept_axes)
        self.assertTrue(torch.equal(self.worker.concept_axes[first]["w"], original))
        self.assertEqual(self.worker.execute(search), before)

    def test_concept_search_filters_remote_and_local_and_reverses_direction(self):
        first, second, outside, zero = self.keys[:4]
        vector = torch.zeros(FUSION_DIM)
        vector[0] = 1
        axis_id = "revision:x:0"
        self.worker.concept_axes[axis_id] = {"w": vector, "signature": self.encoder.signature}
        for key, scale in ((first, 2), (second, -3), (outside, 1), (zero, 0)):
            self.worker.embeddings.put(self.encoder.signature, key, vector * scale)
        request = {"op": "search_concept_axis", "axis_id": axis_id, "candidate_md5s": [first, second, zero]}
        self.worker.monembeddb.configure(url="http://127.0.0.1:1")
        remote = [{"md5": key, "similarity": .5} for key in (outside, second)]
        with patch("monembeddb.search_similar", return_value={"results": remote}) as search:
            result = self.worker.execute(dict(request, direction=-1, top_k=150))
            self.assertEqual(result["results"], remote[1:])
            search.assert_called_once_with(self.worker.monembeddb, vector=(-vector).tolist(), model="fusion",
                                           top_k=100, candidate_md5s=request["candidate_md5s"])
            self.assertEqual(self.worker.execute(dict(request, candidate_md5s=[]))["results"], [])
            search.assert_called_once()
        for hits in ([], remote[:1]):
            with self.subTest(hits=hits), patch("monembeddb.search_similar", return_value={"results": hits}):
                result = self.worker.execute(request)
                self.assertEqual([row["md5"] for row in result["results"]], [first, second])
        with patch("monembeddb.search_similar", side_effect=OSError("offline")), redirect_stderr(StringIO()):
            result = self.worker.execute(request)
            self.assertTrue(result["available"], result["problem"])
            self.assertEqual(result["direction"], 1)
            self.assertEqual(result["results"], [{"md5": first, "similarity": 1.}, {"md5": second, "similarity": -1.}])
            self.assertEqual(self.worker.execute(dict(request, top_k=0, direction=-1))["results"],
                             [{"md5": second, "similarity": 1.}])

    def test_concept_search_scores_resident_vectors_before_bounded_disk_batches(self):
        signature = self.encoder.signature
        target, orthogonal = torch.eye(2, FUSION_DIM)
        self.worker.concept_axes["axis"] = {"w": target, "signature": signature}
        directory = fusion_cache_dir(self.root, signature)
        directory.mkdir(parents=True)
        keys = [f"{i:032x}" for i in range(7)]
        for key in keys[:5]:
            torch.save(orthogonal if key in keys[:2] else -target, directory / f"{key}.pt")
        self.worker.embeddings.limit = 2
        for restricted in (True, False):
            self.worker.embeddings.put(signature, keys[5], orthogonal)
            self.worker.embeddings.put(signature, keys[6], target)
            request = {"op": "search_concept_axis", "axis_id": "axis", "top_k": 2}
            if restricted:
                request["candidate_md5s"] = keys[1:]
            with (self.subTest(restricted=restricted), patch("inference.CONCEPT_SEARCH_BATCH", 2),
                  patch.object(self.worker, "_local_vectors", wraps=self.worker._local_vectors) as read):
                result = self.worker.execute(request)
                self.assertEqual(result["results"], [{"md5": keys[6], "similarity": 1.},
                                                     {"md5": keys[1 if restricted else 0], "similarity": 0.}])
                batches = [call.args[0] for call in read.call_args_list]
                self.assertEqual(batches[0], set(keys[5:]))
                self.assertTrue(all(len(batch) <= 2 for batch in batches))
                self.assertCountEqual([key for batch in batches for key in batch], request.get("candidate_md5s", keys))

    def test_discovery_subsamples_before_local_and_remote_embedding_reads(self):
        self.activate("xy", self.score)
        self.worker.monembeddb.configure(url="http://127.0.0.1:1")
        keys = [f"{i:032x}" for i in range(20_000)]
        vector = torch.ones(FUSION_DIM)
        request = {"op": "discover_concepts", "head": "xy", "axis": "x", "max_samples": 50,
                   "candidate_md5s": keys[::-1]}
        with (patch.object(self.worker, "_local_vectors", wraps=self.worker._local_vectors) as local,
              patch.object(self.worker.monembeddb, "fetch",
                           side_effect=lambda rows, *a, **kw: {row.md5: (vector, "") for row in rows}) as fetch,
              patch("concepts.discover_concepts", return_value=({"axes": []}, {})) as discover):
            self.worker.execute(request)
            local.assert_called_once_with(set(keys[:50]), signature=self.encoder.signature)
            fetch.assert_called_once()
            self.assertEqual([row.md5 for row in fetch.call_args.args[0]], keys[:50])
            self.assertEqual(discover.call_args.args[2], keys[:50])
            self.assertEqual(discover.call_args.kwargs["max_samples"], 50)
            # Reordering the same gallery must reuse the warmed sample.
            self.worker.execute(dict(request, candidate_md5s=keys))
            fetch.assert_called_once()
            self.assertEqual(discover.call_args.args[2], keys[:50])

    def test_discovery_refills_missing_embeddings_from_unrestricted_gallery(self):
        self.activate("xy", self.score)
        self.worker.monembeddb.configure(url="http://127.0.0.1:1")
        keys = [f"{i:032x}" for i in range(100)]
        self.worker.embeddings.put(self.encoder.signature, keys[0], torch.ones(FUSION_DIM))
        request = {"op": "discover_concepts", "head": "xy", "axis": "x", "max_samples": 3,
                   "tags_by_md5": {keys[1]: [], keys[2]: []}, "gallery_md5s": keys[3:]}
        with (patch.object(self.worker.monembeddb, "fetch", side_effect=[
                {}, {key: (torch.ones(FUSION_DIM), "") for key in reversed(keys[3:6])},
              ]) as fetch, patch("concepts.discover_concepts", return_value=({"axes": []}, {})) as discover):
            self.worker.execute(request)
            self.assertEqual([[row.md5 for row in call.args[0]] for call in fetch.call_args_list],
                             [keys[1:3], keys[3:6]])
            self.assertEqual(discover.call_args.args[2], [keys[0], keys[3], keys[4]])

    def test_discovery_bounds_separate_oof_reads_within_allowlist(self):
        keys = [f"{i:032x}" for i in range(100)]
        self.activate("xy", dict(self.score, oof_predictions={key: (1., 2.) for key in keys[10:]}))
        self.worker.monembeddb.configure(url="http://127.0.0.1:1")
        ratings = self.root / "ratings.csv"
        ratings.write_text("image_id,md5,x,y\n" + "".join(f"{i},{key},1,2\n" for i, key in enumerate(keys[20:], 1)))
        request = {"op": "discover_concepts", "head": "xy", "axis": "x", "max_samples": 5,
                   "candidate_md5s": keys[:80], "ratings_path": str(ratings)}
        vector = torch.ones(FUSION_DIM)
        with (patch.object(self.worker.monembeddb, "fetch",
                           side_effect=lambda rows, *a, **kw: {row.md5: (vector, "") for row in rows}) as fetch,
              patch("concepts.discover_concepts", return_value=({"axes": []}, {})),
              patch("concepts.discover_blind_spots", return_value=[]) as blind):
            self.worker.execute(request)
            sampled = random.Random(concepts.SEED).sample(keys[20:80], 5)
            self.assertEqual([[row.md5 for row in call.args[0]] for call in fetch.call_args_list],
                             [keys[:5], sorted(sampled)])
            self.assertEqual(blind.call_args.args[1], sampled)

    def test_discovery_samples_sorted_gallery_before_stacking(self):
        model = self.activate("xy", self.score)
        model.initialize(self.encoder)
        vectors = {f"{i:032x}": i for i in reversed(range(30_000))}
        with (patch.object(self.worker, "_concept_vectors", return_value=vectors),
              patch("concepts.torch.stack", side_effect=ValueError("stop before allocation")) as stack):
            self.worker.execute({"op": "discover_concepts", "head": "xy", "axis": "x"})
        stack.assert_called_once_with(random.Random(503).sample(range(30_000), 6144))

    def test_blind_spots_sample_aligned_oof_rows_before_stacking(self):
        vectors = {f"{i:032x}": i for i in reversed(range(10_000))}
        predictions = {key: (i + 1, 0) for key, i in vectors.items()}
        ratings = {key: (i - 1, 0) for key, i in vectors.items()}
        model = SimpleNamespace(kind="xy", saved={"oof_predictions": predictions})
        with (patch("inference.torch.stack") as stack, patch("concepts.discover_blind_spots") as blind):
            self.worker._concept_blind_spots(model, "x", vectors, {}, {}, ratings)
        sampled = random.Random(concepts.SEED).sample(range(10_000), 8192)
        stack.assert_called_once_with(sampled)
        self.assertEqual(blind.call_args.args[1:], ([f"{i:032x}" for i in sampled],
                                                   [i - 1 for i in sampled], [i + 1 for i in sampled]))

    def test_blind_spot_failure_preserves_discovered_axes(self):
        self.score["head"]["1.bias"].fill_(.5)
        weight = self.score["head"]["1.weight"]
        weight.zero_()
        weight[0, 0] = .005
        self.activate("xy", self.score)
        for key, row in zip(self.keys, torch.eye(3, FUSION_DIM)):
            self.worker.embeddings.put(self.encoder.signature, key, row)
        for error in (RuntimeError("SVD failed"), MemoryError()):
            with (self.subTest(error=error), redirect_stderr(StringIO()),
                  patch.object(self.worker, "_concept_blind_spots", side_effect=error) as blind):
                self.worker.concept_axes.clear()
                result = self.worker.execute({"op": "discover_concepts", "head": "xy", "axis": "x", "n_axes": 1})
                blind.assert_called_once()
                self.assertTrue(result["available"], result["problem"])
                self.assertEqual(result["blind_spots"], [])
                self.assertIn(result["axes"][0]["axis_id"], self.worker.concept_axes)

    def test_discovery_joins_allowed_vectors_and_xy_ratings_without_loading_towers(self):
        first, second, third, outside = self.keys[:4]
        inputs = torch.eye(4, FUSION_DIM)
        self.worker.embeddings.put(self.encoder.signature, first, inputs[0])
        self.worker.embeddings.put(self.encoder.signature, outside, inputs[3])
        self.worker.monembeddb.configure(url="http://127.0.0.1:1")
        self.score["head"]["1.bias"].fill_(.5)
        self.score["head"]["1.weight"].zero_()
        self.score["head"]["1.weight"][0, 0] = .005
        self.score["head"]["1.weight"][1, 1] = .005
        model = self.activate("xy", dict(self.score, oof_predictions={first: [3., 1.], second: [1., 4.],
                                                                    outside: [2., 2.]}))
        (self.root / "ratings.csv").write_text(
            f"image_id,md5,x,y\n1,{first},5,1\n2,{second},1,2\n3,{outside},1,2\n"
        )
        request = {"op": "discover_concepts", "head": "xy", "axis": "x-y", "n_axes": 0,
                   "candidate_md5s": [third, first, second], "artists_by_md5": {first: "artist"},
                   "tags_by_md5": {first: [{"name": "sky", "category": "general"}]}}
        remote = {second: (inputs[1], "b" * 64), third: (inputs[2], ""), outside: (inputs[3], "")}
        with (patch.object(self.worker.monembeddb, "fetch", return_value=remote) as fetch,
              patch("concepts.discover_blind_spots", wraps=concepts.discover_blind_spots) as blind,
              patch("inference.make_encoder", side_effect=AssertionError("unexpected tower load"))):
            result = self.worker.execute(request)
            self.assertTrue(result["available"], result["problem"])
            self.assertEqual([row.md5 for row in fetch.call_args.args[0]], [second, third])
            self.assertEqual(blind.call_args.args[1:], ([first, second], [4., -1.], [2., -3.]))
            self.assertEqual(result["analyzed"], 3)
            self.assertEqual(result["revision"], model.id)
            axis, = result["axes"]
            vector = self.worker.concept_axes[axis["axis_id"]]["w"]
            suffix = hashlib.sha256(vector.numpy().tobytes()).hexdigest()[:16]
            self.assertEqual(axis["axis_id"], f"{model.id}:x-y:0:{suffix}")
            self.assertTrue(axis["steerable"])
            self.assertEqual(self.worker.concept_axes[axis["axis_id"]]["w"].shape, (FUSION_DIM,))
            json.dumps(result, allow_nan=False)
            self.assertFalse(self.worker.execute(dict(request, candidate_md5s=[]))["available"])
            fetch.assert_called_once()
        self.assertIsNone(model.encoder)
        self.worker.monembeddb.configure()
        search = {"op": "search_concept_axis", "axis_id": axis["axis_id"], "candidate_md5s": [first, second]}
        self.assertEqual(len(self.worker.execute(search)["results"]), 2)
        with patch("inference.MAX_CONCEPT_AXES", 2):
            self.worker.execute(dict(request, axis="x"))
            self.worker.execute(search)
            y = self.worker.execute(dict(request, axis="y"))["axes"][0]
            self.assertEqual(list(self.worker.concept_axes), [axis["axis_id"], y["axis_id"]])

    def test_xy_blind_spots_prefer_configured_ratings_and_merge_nonempty_phashes(self):
        first, second, third = self.keys[:3]
        self.activate("xy", dict(self.score, oof_predictions={key: [1., 2.] for key in self.keys[:3]},
                                 xy_training_samples=[(first, "a" * 16), (second, "b" * 16)]))
        for key, row in zip(self.keys, torch.eye(3, FUSION_DIM)):
            self.worker.embeddings.put(self.encoder.signature, key, row)
        header = "image_id,md5,x,y,phash\n"
        (self.root / "ratings.csv").write_text(header + f"1,{first},8,5,\n2,{second},9,6,\n")
        configured = self.root / "custom" / "ratings.csv"
        configured.parent.mkdir()
        configured.write_text(header + f"1,{first},3,2,0000000000000000\n2,{second},4,3,\n"
                              f"3,{third},5,4,0000000000000001\n")
        request = {"op": "discover_concepts", "head": "xy", "axis": "x", "ratings_path": str(configured),
                   "artists_by_md5": {first: ["first", "second"], second: "second"}}
        with patch("concepts.discover_blind_spots", return_value=[]) as blind:
            result = self.worker.execute(request)
            self.assertTrue(result["available"], result["problem"])
            self.assertEqual(blind.call_args.args[1:3], ([first, second, third], [3., 4., 5.]))
            self.assertEqual(blind.call_args.kwargs["phashes"],
                             {first: "0" * 16, second: "b" * 16, third: "0" * 15 + "1"})
            self.assertEqual(blind.call_args.kwargs["artists_by_md5"], request["artists_by_md5"])
            self.worker.execute(dict(request, ratings_path=str(self.root / "missing.csv")))
            self.assertEqual(blind.call_args.args[1:3], ([first, second], [8., 9.]))

    def test_partial_ratings_preserve_classifier_predictions_for_missing_keys(self):
        classifier = build_image_rating([], FUSION_DIM)
        with torch.no_grad():
            classifier[0].weight.zero_()
            classifier[0].bias.zero_()
            classifier[0].weight[:, :4].copy_(torch.eye(4))
        image_rating = {"kind": "monbooru-image-rating-v1", "encoder_signature": self.encoder.signature,
                        "feature_dim": FUSION_DIM, "classes": RATINGS[:-1], "widths": [],
                        "model": classifier.state_dict()}
        head = ImportRegressorEnsemble(FUSION_DIM, [4], 2)
        self.activate("import", {"kind": KIND, "score_model": self.score, "image_rating": image_rating,
                      "import_architecture": IMPORT_REGRESSOR_ARCH, "hidden_widths": [4],
                      "ensemble_size": 2, "model": head.state_dict()})
        for key, row in zip(self.keys, torch.eye(4, FUSION_DIM)):
            self.worker.embeddings.put(self.encoder.signature, key, row)
        request = {"op": "discover_concepts", "head": "import", "axis": "import",
                   "ratings_by_md5": {self.keys[0]: "unknown", self.keys[2]: "general"}}
        with patch("concepts.discover_concepts", wraps=concepts.discover_concepts) as discover:
            result = self.worker.execute(request)
            self.assertTrue(result["available"], result["problem"])
            self.assertEqual(discover.call_args.kwargs["ratings"], ["unknown", 1, "general", 3])

    def test_import_discovery_uses_verified_targets_and_only_oof_residuals(self):
        first, second, third = self.keys[:3]
        report = (f"md5,target_score,import_score,label\n{first},-2,1,1\n{second},4,2,1\n{third},3,3,0\n").encode()
        digest = hashlib.sha256(report).hexdigest()
        directory = self.root / ".import-reports"
        directory.mkdir()
        (directory / f"{digest}.csv").write_bytes(report)
        head = ImportRegressorEnsemble(FUSION_DIM, [4], 2)
        model = self.activate("import", {"kind": KIND, "score_model": self.score,
                              "import_architecture": IMPORT_REGRESSOR_ARCH, "hidden_widths": [4],
                              "ensemble_size": 2, "model": head.state_dict(), "validation_report_sha256": digest,
                              "oof_predictions": {first: -1., second: 2.}})
        for key, vector in zip(self.keys, torch.eye(len(self.keys), FUSION_DIM)):
            self.worker.embeddings.put(self.encoder.signature, key, vector)
        request = {"op": "discover_concepts", "head": "import", "axis": "import", "n_axes": 99,
                   "ratings_by_md5": {second: "general"}}
        with (patch("concepts.discover_concepts", wraps=concepts.discover_concepts) as discover,
              patch("concepts.discover_blind_spots", return_value=[{"cluster_id": 1}]) as blind):
            result = self.worker.execute(request)
            self.assertTrue(result["available"], result["problem"])
            self.assertEqual(result["revision"], model.id)
            self.assertEqual(discover.call_args.kwargs["n_axes"], 20)
            self.assertEqual(discover.call_args.kwargs["ratings"][1], "general")
            self.assertIsNotNone(discover.call_args.kwargs["xy_head"])
            self.assertEqual(blind.call_args.args[1:], ([first, second], [-2., 4.], [-1., 2.]))
            self.assertEqual(result["blind_spots"], [{"cluster_id": 1}])
            (directory / f"{digest}.csv").write_bytes(report + b"changed")
            with redirect_stderr(StringIO()):
                result = self.worker.execute(request)
            self.assertTrue(result["available"], result["problem"])
            self.assertEqual(result["blind_spots"], [])
            model.saved["oof_predictions"] = {}
            with patch("inference._validation_report", side_effect=AssertionError("no OOF data")):
                self.assertEqual(self.worker.execute(request)["blind_spots"], [])
            blind.assert_called_once()

    def test_patch_heatmap_checks_revision_before_loading_encoder(self):
        model = self.activate("xy", self.score)
        request = {"op": "patch_heatmap", "head": "y", "expected_revision": "stale", "data": "YWJj"}
        with patch.object(self.worker, "initialize", side_effect=AssertionError("unexpected tower load")):
            result = self.worker.execute(request)
            self.assertFalse(result["available"])
            self.assertEqual(result["head"], "y")
            self.assertEqual(result["model_revision"], model.id)
            self.assertEqual(result["problem"], "Модель обновилась — пересчитайте оценку изображения")
            missing = self.worker.execute({"op": "patch_heatmap", "head": "import", "data": "YWJj"})
            self.assertFalse(missing["available"])
            self.assertIsNone(missing["model_revision"])

    def test_patch_heatmap_decodes_image_and_differentiates_both_heads(self):
        buffer = BytesIO()
        Image.new("RGB", (8, 4)).save(buffer, "PNG")
        data = base64.b64encode(buffer.getvalue()).decode()
        self.activate("xy", self.score)
        head = ImportRegressorEnsemble(FUSION_DIM, [4], 2)
        self.activate("import", {"kind": KIND, "score_model": self.score,
                      "import_architecture": IMPORT_REGRESSOR_ARCH, "hidden_widths": [4],
                      "ensemble_size": 2, "model": head.state_dict()})
        self.prepare_heatmap_encoder()
        compute = concepts.compute_patch_heatmap

        def check_gradients(*args, **kwargs):
            self.assertFalse(torch.is_inference_mode_enabled())
            self.assertTrue(torch.is_grad_enabled())
            return compute(*args, **kwargs)

        with (patch.object(self.worker, "_encoder_for", return_value=self.encoder),
              patch("concepts.compute_patch_heatmap", side_effect=check_gradients)):
            for name in ("x", "y", "import"):
                revision = self.worker.models["import" if name == "import" else "xy"].id
                request = {"op": "patch_heatmap", "head": name, "data": data}
                if name != "x":
                    request["expected_revision"] = revision
                result = self.worker.execute(request)
                self.assertTrue(result["available"], result["problem"])
                self.assertEqual(result["model_revision"], revision)
                self.assertEqual(result["head"], name)
                self.assertEqual((result["grid_rows"], result["grid_cols"]), (48, 48))
                self.assertEqual(result["content_box"], [0., .25, 1., .75])
                for grid in ("combined", "dino", "siglip"):
                    self.assertEqual(len(result[grid]), 48 * 48)
                    self.assertTrue(all(-1 <= value <= 1 for value in result[grid]))
                json.dumps(result, allow_nan=False)
            coarse = self.worker.execute({"op": "patch_heatmap", "head": "x", "data": data, "subpixel": 1})
            self.assertEqual((coarse["grid_rows"], coarse["grid_cols"]), (24, 24))
            with self.assertRaises(ImageError):
                self.worker.execute({"op": "patch_heatmap", "head": "x", "data": "YWJj"})

    def test_missing_import_does_not_cancel_xy_reload(self):
        old_import = self.activate("import", {"kind": KIND, "score_model": self.score})
        self.worker.validated_revisions["import"] = old_import.id
        self.imp.unlink()
        torch.save(self.score, self.xy)
        with patch.object(self.worker, "_encoder_for", return_value=self.encoder):
            result = self.worker.reload(["xy", "import"])
        self.assertEqual(result["outcomes"], {"xy": "loaded", "import": "missing"})
        self.assertTrue(result["smoke"]["xy"]["ok"])
        self.assertIs(self.worker.models["import"], old_import)
        self.assertEqual(self.worker.validated_revisions, {"xy": self.worker.models["xy"].id, "import": old_import.id})

    def test_default_threshold_must_be_inside_band_and_logit_std_nonnegative(self):
        for saved, low, high in (({}, 0, 1), ({"score_mode": "regression"}, -10, 10)):
            with self.assertRaisesRegex(ValueError, "uncertainty_band"):
                _validate_import_metadata(dict(saved, uncertainty_band=[.6, .9]), low, high)
        model = ArenaBootstrapModel.__new__(ArenaBootstrapModel)
        model.saved = {"logit_mean": 1., "logit_std": -.1}
        with self.assertRaisesRegex(ValueError, "logit_std"):
            model.initialize(self.encoder)

    def test_import_metadata_is_validated_when_loading_a_checkpoint(self):
        base = {"kind": KIND, "score_model": self.score}
        cases = (
            ({"threshold": float("nan")}, "threshold"),
            ({"threshold": 2.}, "threshold"),
            ({"uncertainty_band": [.2, float("inf")]}, "uncertainty_band"),
            ({"uncertainty_band": [.8, .2]}, "uncertainty_band"),
            ({"uncertainty_band": [.6, .9]}, "uncertainty_band"),
            ({"score_mode": "regression", "threshold": -3., "uncertainty_band": [-11., 4.]}, "uncertainty_band"),
        )
        for metadata, field in cases:
            with self.subTest(metadata=metadata), self.assertRaisesRegex(ValueError, field):
                torch.save({**base, **metadata}, self.imp)
                LoadedModel(self.imp, "import")
        for metadata in ({"uncertainty_band": [0., 1.]},
                         {"score_mode": "regression", "threshold": -3., "uncertainty_band": [-5., 1.]}):
            with self.subTest(metadata=metadata):
                torch.save({**base, **metadata}, self.imp)
                self.assertEqual(LoadedModel(self.imp, "import").saved["uncertainty_band"],
                                 metadata["uncertainty_band"])

    def test_reload_rechecks_earlier_checkpoint_after_final_smoke(self):
        torch.save(self.score, self.xy)
        torch.save({"kind": KIND, "score_model": self.score}, self.imp)

        def smoke(model, **kwargs):
            if model.kind == "import":
                self.xy.write_bytes(b"changed")
            return {"ok": True}

        with patch.object(self.worker, "initialize", side_effect=smoke):
            result = self.worker.reload(["xy", "import"])
        self.assertEqual(result["outcomes"], {"xy": "failed", "import": "failed"})
        self.assertEqual(self.worker.models, {"xy": None, "import": None})
        self.assertFalse(self.worker.validated_revisions)

    def test_fifo_prediction_cache_and_sha_conflict(self):
        model = self.activate("xy", self.score)
        model.initialize(self.encoder)
        self.assertIsInstance(model.predictions, OrderedDict)
        first, second, third = self.keys[:3]
        with patch("inference.MAX_PREDICTION_CACHE", 2):
            for key in (first, second, first, third):
                self.worker.embeddings.put(self.encoder.signature, key, torch.zeros(FUSION_DIM), "a" * 64)
                self.worker.predict(model, [{"md5": key, "sha256": "A" * 64}])
        self.assertEqual(list(model.predictions), [second, third])
        self.assertEqual(set(model.prediction_shas), {second, third})
        directory = fusion_cache_dir(self.root, self.encoder.signature)
        directory.mkdir(parents=True)
        torch.save(torch.zeros(FUSION_DIM), directory / f"{third}.pt")
        self.assertEqual(self.worker.predict(model, [{"md5": third, "sha256": "b" * 64}])["values"], {})

    def test_nonfinite_predictions_leave_scores_and_verified_shas_untouched(self):
        model = self.activate("xy", self.score)
        model.initialize(self.encoder)
        rows = [{"md5": key, "sha256": "a" * 64} for key in self.keys[:2]]
        for row in rows:
            self.worker.embeddings.put(self.encoder.signature, row["md5"], torch.ones(FUSION_DIM), row["sha256"])
        for bad in (float("inf"), {"x": 0., "y": float("nan")}, {"score": 1., "std": -float("inf")}):
            with self.subTest(bad=bad), patch.object(model, "predict_batch", return_value=[1., bad]):
                with self.assertRaises(ValueError):
                    self.worker.predict(model, rows)
                self.assertFalse(model.predictions)
                self.assertFalse(model.prediction_shas)
        self.assertEqual(len(self.worker.predict(model, rows)["values"]), 2)

    def test_cold_md5_only_disk_hit_does_not_verify_requested_sha(self):
        model = self.activate("xy", self.score)
        model.initialize(self.encoder)
        key = self.keys[0]
        directory = fusion_cache_dir(self.root, self.encoder.signature)
        directory.mkdir(parents=True)
        torch.save(torch.zeros(FUSION_DIM), directory / f"{key}.pt")
        rows = [{"md5": key, "sha256": "a" * 64}]
        self.assertIn(key, self.worker.predict(model, rows)["values"])
        self.assertNotIn(key, model.prediction_shas)
        self.assertIsNone(self.worker.embeddings.sha256(self.encoder.signature, key))
        self.assertEqual(self.worker.predict(model, rows)["values"], {})
        self.worker.embeddings.put(self.encoder.signature, key, torch.ones(FUSION_DIM), "a" * 64)
        self.assertIn(key, self.worker.predict(model, rows)["values"])
        self.assertEqual(model.prediction_shas[key], "a" * 64)

    def test_regression_prediction_and_cache_include_population_std(self):
        head = ImportRegressorEnsemble(FUSION_DIM, [4], 2).eval()
        with torch.no_grad():
            for member, bias in zip(head.members, (-1., 1.)):
                member.head[-2].weight.zero_()
                member.head[-2].bias.fill_(bias)
        model = self.activate("import", {"kind": KIND, "score_model": self.score,
                              "import_architecture": IMPORT_REGRESSOR_ARCH, "hidden_widths": [4],
                              "ensemble_size": 2, "model": head.state_dict()})
        model.initialize(self.encoder)
        key, features = self.keys[0], torch.zeros(1, FUSION_DIM)
        self.worker.embeddings.put(self.encoder.signature, key, features[0])
        with torch.inference_mode():
            inputs = import_features(features, model.head.score_head(features))
            expected = {"score": head(inputs).item(), "std": head.member_std(inputs).item()}
        self.assertGreater(expected["std"], 0)
        request = {"op": "predict", "kind": "import", "revision": model.id, "rows": [{"md5": key}]}
        regressor = model.head.regressor
        with patch.object(regressor, "member_scores", wraps=regressor.member_scores) as member_scores:
            self.assertEqual(self.worker.execute(request)["values"][key], expected)
            member_scores.assert_called_once()
        with patch.object(model, "predict_batch", side_effect=AssertionError("cache miss")):
            self.assertEqual(self.worker.execute(dict(request, op="predict_import"))["values"][key], expected)

    def test_compare_import_joins_oof_and_verified_validation_report_without_activation(self):
        first, second, third = self.keys[:3]
        directory = self.root / ".import-reports"
        directory.mkdir()

        def saved(score, threshold, predictions):
            report = f"md5,import_score,meta_validation,label,image_id,gallery\n{third},{score},1,1,123,default\n".encode()
            digest = hashlib.sha256(report).hexdigest()
            (directory / f"{digest}.csv").write_bytes(report)
            return {"kind": KIND, "score_model": self.score, "threshold": threshold, "oof_predictions": predictions,
                    "metrics": {"oof": {"accuracy": score}}, "validation_report_sha256": digest}

        active = self.activate("import", saved(.1, .5, {first: .6, second: .8}))
        path = self.root / "candidate.pt"
        torch.save(saved(.9, .7, {first: .6}), path)
        original = path.read_bytes()
        result = self.worker.execute({"op": "compare_models", "kind": "import", "candidate_path": str(path), "limit": 1})
        self.assertTrue(result["available"], result["problem"])
        self.assertEqual(result["compared"], 2)
        self.assertEqual(result["threshold_flips"], {"total": 2, "to_recommended": 1, "to_rejected": 1})
        self.assertEqual(result["delta_metrics"]["oof_accuracy"], .8)
        self.assertEqual([row["md5"] for row in result["top_movers"]], [third])
        self.assertEqual(result["top_movers"][0]["label"], 1)
        self.assertEqual(result["top_movers"][0]["flip"], 1)
        self.assertEqual([(row["md5"], row["flip"]) for row in result["top_flips"]], [(third, 1), (first, -1)])
        self.assertIs(self.worker.models["import"], active)
        self.assertEqual(path.read_bytes(), original)

    def test_top_flips_rank_all_crossings_independently_of_mover_limit(self):
        keys = [f"{i:032x}" for i in range(23)]
        before = {key: .5 for key in keys}
        after = {key: .5 - i / 100 for i, key in enumerate(keys)}
        after[keys[0]] = 1.
        saved = {"kind": KIND, "score_model": self.score, "threshold": .5, "oof_predictions": before}
        self.activate("import", saved)
        path = self.root / "candidate.pt"
        torch.save(dict(saved, oof_predictions=after), path)
        result = self.worker.compare_models({"kind": "import", "candidate_path": str(path), "limit": 1})
        self.assertEqual(result["threshold_flips"], {"total": 22, "to_recommended": 0, "to_rejected": 22})
        self.assertEqual([row["flip"] for row in result["top_movers"]], [0])
        self.assertEqual([row["md5"] for row in result["top_flips"]], keys[::-1][:20])

    def test_compare_only_subtracts_oof_losses_on_the_same_scale(self):
        saved = {"kind": KIND, "score_model": self.score, "oof_predictions": {self.keys[0]: .5},
                 "evaluation": {"oof_metrics_scale": "before_platt"},
                 "metrics": {"oof": {"bce": .75, "logloss": .5, "accuracy": .25}}}
        self.activate("import", saved)
        path = self.root / "candidate.pt"
        for scale, expected in (("calibrated", None), ("before_platt", -.25)):
            with self.subTest(scale=scale):
                torch.save(dict(saved, evaluation={"oof_metrics_scale": scale},
                                metrics={"oof": {"bce": .5, "logloss": .25, "accuracy": .5}}), path)
                result = self.worker.compare_models({"kind": "import", "candidate_path": str(path)})
                self.assertTrue(result["available"], result["problem"])
                self.assertEqual(result["delta_metrics"]["oof_bce"], expected)
                self.assertEqual(result["delta_metrics"]["oof_logloss"], expected)
                self.assertEqual(result["delta_metrics"]["oof_accuracy"], .25)
                self.assertEqual(result["candidate_metrics"]["oof_bce"], .5)

    def test_compare_xy_oof_and_cached_features(self):
        first, second = self.keys[:2]
        active = self.activate("xy", dict(self.score, oof_predictions={first: [1., 2.], second: [2., 3.]}))
        path = self.root / "candidate.pt"
        torch.save(dict(self.score, oof_predictions={first: [2., -2.]}), path)
        request = {"op": "compare_models", "kind": "xy", "candidate_path": str(path)}
        result = self.worker.execute(request)
        self.assertEqual(result["compared"], 1)
        self.assertEqual(result["top_movers"][0]["delta"], -4.)
        self.assertEqual(result["top_movers"][0]["flip"], 0)
        self.assertEqual(result["top_flips"], [])
        self.assertIsNone(result["threshold_flips"])
        torch.save(self.score, path)
        self.worker.embeddings.put(self.encoder.signature, first, torch.ones(FUSION_DIM))
        result = self.worker.execute(request)
        self.assertTrue(result["available"], result["problem"])
        self.assertEqual(result["top_movers"][0]["delta"], 0.)
        self.assertIsNone(active.encoder)
        path.unlink()
        self.assertFalse(self.worker.execute(request)["available"])

    def test_neighbors_filters_remote_results_and_falls_back_to_local_cosine(self):
        query, first, second, excluded, outside = self.keys
        self.worker.monembeddb.configure(url="http://127.0.0.1:1")
        request = {"op": "neighbors", "md5": query, "candidate_md5s": [query, first, second, excluded],
                   "exclude_md5s": [excluded], "top_k": 1}
        remote = [{"md5": key, "similarity": .5} for key in (query, excluded, outside, first)]
        with patch("monembeddb.search_similar", return_value={"results": remote}) as search:
            self.assertEqual(self.worker.execute(request)["results"], [remote[-1]])
            self.assertIs(search.call_args.args[0], self.worker.monembeddb)
            self.assertEqual(search.call_args.kwargs["candidate_md5s"], request["candidate_md5s"])
        directory = fusion_cache_dir(self.root, self.encoder.signature)
        directory.mkdir(parents=True)
        for key, x, y in ((query, 5, 1), (first, 5, -1), (second, -5, 1), (excluded, 5, 1), (outside, 5, 1)):
            vector = torch.zeros(FUSION_DIM)
            vector[0], vector[-1] = x, y
            torch.save(vector, directory / f"{key}.pt")
        with (patch.object(self.worker.monembeddb, "_read_with_retry", side_effect=OSError("offline")) as read,
              redirect_stderr(StringIO())):
            for _ in range(2):
                self.assertEqual(self.worker.execute(request)["results"][0]["md5"], first)
            read.assert_called_once()
        self.worker.monembeddb.configure()
        result = self.worker.execute(dict(request, model=SIGLIP_MODEL))
        self.assertEqual(result["results"], [{"md5": second, "similarity": 1., "sha256": None}])
        self.assertEqual(self.worker.execute(dict(request, candidate_md5s=[]))["results"], [])

    def test_semantic_search_and_taste_share_local_and_remote_vectors_offline(self):
        first, second, outside = self.keys[:3]
        text = torch.eye(2, 1024)
        self.worker.embeddings.put(self.encoder.signature, first, torch.cat([torch.zeros(768), text[0]]))
        self.worker.embeddings.put(self.encoder.signature, outside, torch.cat([torch.zeros(768), text[1]]))
        self.worker.monembeddb.configure(url="http://127.0.0.1:1")
        self.activate("import", {"kind": KIND, "score_model": self.score, "oof_predictions": {first: .9, second: .2}})
        request = {"op": "semantic_search", "query": "light", "negative_query": "dark", "negative_weight": .5,
                   "candidate_md5s": [first, second], "top_k": 1}
        with (patch("semantic_search.encode_texts", return_value=text) as encode,
              patch("monembeddb.fetch_siglip_embeddings", return_value={second: text[1]}) as fetch):
            result = self.worker.execute(request)
            encode.assert_called_once_with(["light", "dark"], local_files_only=True)
            self.assertTrue(result["available"], result["problem"])
            self.assertEqual(result["coverage"], 2)
            self.assertEqual(set(result["scores"]), {first, second})
            self.assertLess(result["scores"][second], 0.)
            self.assertEqual([row["md5"] for row in result["ranked"]], [first])
            self.assertEqual(self.worker.execute(dict(request, candidate_md5s=[]))["coverage"], 0)
            taste = self.worker.execute({"op": "taste_vocabulary", "concepts": [["light", "dark"]]})
            self.assertTrue(taste["available"], taste["problem"])
            self.assertAlmostEqual(taste["concepts"][0]["spearman"], 1.)
            fetch.assert_called_once_with([second], self.worker.monembeddb)
        with patch("semantic_search.encode_texts", side_effect=RuntimeError("weights unavailable")):
            result = self.worker.execute(request)
            self.assertFalse(result["available"])
            self.assertIn("weights unavailable", result["problem"])
            self.assertEqual(result["ranked"], [])
            self.assertEqual(result["scores"], {})

    def test_semantic_search_candidate_cache_miss_returns_empty_results(self):
        key = self.keys[0]
        request = {"op": "semantic_search", "query": "light", "candidate_md5s": [key]}
        expected = {"available": True, "problem": None, "query": "light", "negative_query": None,
                    "coverage": 0, "scores": {}, "ranked": []}
        with patch("semantic_search.encode_texts") as encode:
            self.assertEqual(self.worker.execute(request), expected)
            self.worker.monembeddb.configure(url="http://127.0.0.1:1")
            with patch("monembeddb.fetch_siglip_embeddings", return_value={}) as fetch:
                self.assertEqual(self.worker.execute(request), expected)
                fetch.assert_called_once_with([key], self.worker.monembeddb)
            encode.assert_not_called()
        self.assertFalse(self.worker.execute(dict(request, candidate_md5s=None))["available"])

    def test_siglip_matches_raw_and_compatible_fusion_caches(self):
        query, base, large, incompatible = self.keys[:4]
        signature = compatible_signature()
        weights = signature.rsplit("-", 1)[-1]
        large_signature = f"fusion-v1-test-large-size384-{weights}"
        other_signature = f"fusion-v1-test-large-size384-{'0' * 64}"
        score = dict(self.score, backbone="fusion-v03-large", encoder=large_signature)
        self.activate("xy", score)
        self.activate("import", {"kind": KIND, "score_model": dict(score, encoder=other_signature)})
        raw = torch.linspace(3., 5., 1024)
        standalone = self.root / f"siglip2-attention-v1-test-{weights}"
        standalone.mkdir()
        torch.save(raw, standalone / f"{query}.pt")
        for key, encoder, width in ((base, signature, 768), (large, large_signature, 1024),
                                    (incompatible, other_signature, 1024)):
            directory = fusion_cache_dir(self.root, encoder)
            directory.mkdir(parents=True)
            torch.save(fuse_features(torch.zeros(width), raw), directory / f"{key}.pt")
        result = self.worker.neighbors({"md5": query, "model": SIGLIP_MODEL})
        self.assertEqual(result["results"], [{"md5": key, "similarity": 1., "sha256": None} for key in (base, large)])
        keys, vectors = self.worker._siglip_vectors({query, large, incompatible})
        self.assertEqual(keys, [query, large])
        torch.testing.assert_close(vectors[0], vectors[1])

    def test_custom_fusion_discovery_uses_cold_and_initialized_split_caches(self):
        dino = f"v1-test-{'a' * 64}-size384"
        weights = "b" * 64
        signature = f"fusion-v1-{dino}-{weights}"
        model = self.activate("xy", dict(self.score, encoder=signature))
        request = {"op": "discover_concepts", "head": "xy", "axis": "x", "n_axes": 1}
        for initialized in (False, True):
            with self.subTest(initialized=initialized):
                if initialized:
                    self.encoder.signature = signature
                    self.encoder.dino = SimpleNamespace(signature="actual-dino", spec=BACKBONES["base"],
                                                        all_blocks=ALL_BLOCKS, legacy_blocks=LEGACY_BLOCKS,
                                                        legacy_dim=FEATURE_DIM)
                    self.encoder.siglip_signature = "actual-siglip"
                    self.encoder.siglip_dim = 1024
                    model.initialize(self.encoder)
                dino_dir = self.root / f"{self.encoder.dino.signature if initialized else dino}-patch-means"
                siglip_dir = self.root / (self.encoder.siglip_signature if initialized
                                          else f"siglip2-attention-v1-test-{weights}")
                dino_dir.mkdir()
                siglip_dir.mkdir()
                keys = self.keys[2:4] if initialized else self.keys[:2]
                for i, key in enumerate(keys):
                    d = torch.arange(12 * 768).float().roll(i)
                    s = torch.arange(1024).float().roll(i)
                    torch.save(d, dino_dir / f"{key}.pt")
                    torch.save(s, siglip_dir / f"{key}.pt")
                    self.worker.embeddings.put(SIGLIP_MODEL, key, -s)
                with patch("inference.make_encoder", side_effect=AssertionError("unexpected tower load")):
                    result = self.worker.execute(request)
                self.assertTrue(result["available"], result["problem"])
                self.assertEqual(result["analyzed"], 4 if initialized else 2)
                torch.testing.assert_close(self.worker.embeddings.get(signature, keys[-1]), fuse_features(d[-768:], s))
                self.assertEqual(self.worker._local_vectors({keys[0]}, signature=signature).keys(), {keys[0]})

    def test_neighbors_can_read_split_training_cache_without_vision_weights(self):
        query, other = self.keys[:2]
        dino, weights = compatible_signature().removeprefix("fusion-v1-").rsplit("-", 1)
        dino_dir = self.root / f"{dino}-patch-means"
        siglip_dir = self.root / f"siglip2-attention-v1-test-{weights}"
        dino_dir.mkdir()
        siglip_dir.mkdir()
        for key in (query, other):
            torch.save(torch.arange(12 * 768).float(), dino_dir / f"{key}.pt")
            torch.save(torch.arange(1024).float(), siglip_dir / f"{key}.pt")
        for model in ("fusion", SIGLIP_MODEL):
            result = self.worker.execute({"op": "neighbors", "md5": query, "model": model})
            self.assertTrue(result["available"], result["problem"])
            self.assertEqual(result["results"], [{"md5": other, "sha256": None, "similarity": 1.}])
