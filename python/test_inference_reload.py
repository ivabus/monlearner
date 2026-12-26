from collections import OrderedDict
from contextlib import redirect_stderr
import hashlib
from io import StringIO
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

if __package__ == "python":
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from import_model import KIND, import_features
from import_regressor import IMPORT_REGRESSOR_ARCH, ImportRegressorEnsemble
from inference import ArenaBootstrapModel, Inference, LoadedModel, _validate_import_metadata
from model import BACKBONES, fuse_features, linear_head
from monembeddb import FUSION_DIM, SIGLIP_MODEL, compatible_signature
from train import fusion_cache_dir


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

    def test_multi_kind_reload_stages_both_and_rolls_back_on_failed_smoke(self):
        old_xy = self.activate("xy", self.score)
        old_import = self.activate("import", {"kind": KIND, "score_model": self.score})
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
        torch.save(old_import.saved, self.imp)
        with patch.object(self.worker, "initialize", return_value={"ok": True}):
            self.assertEqual(self.worker.reload(["xy", "import"])["outcomes"], {"xy": "loaded", "import": "loaded"})
        self.assertNotEqual(self.worker.models["xy"].id, old_xy.id)
        self.assertNotEqual(self.worker.models["import"].id, old_import.id)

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
        self.assertEqual(self.worker.execute(request)["values"][key], expected)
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
        self.assertIs(self.worker.models["import"], active)
        self.assertEqual(path.read_bytes(), original)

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
