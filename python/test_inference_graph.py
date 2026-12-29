import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

if __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from import_model import (
    EMBEDDING_RATING_MLP, KIND, RATING_ENSEMBLE, RATINGS, build_image_rating, build_import_regressor,
)
from import_regressor import IMPORT_REGRESSOR_ARCH, TWO_HEAD_REGRESSOR_ARCH, TwoHeadRegressorEnsemble
from inference import Inference, LoadedModel
from inference_inspection import capture_head
from model import BACKBONES, SeparateMLPHead


DIM = BACKBONES["fusion-v03"].token_dim


class InferenceGraphTest(unittest.TestCase):
    def setUp(self):
        self.score = {
            "backbone": "fusion-v03", "blocks": [12], "axes": {"x": "Стиль", "y": "Качество"},
            "head_kind": "separate-mlp", "architecture_version": "0.3", "hidden_widths": [8, 6],
            "head": SeparateMLPHead(DIM, hidden_widths=[8, 6]).state_dict(),
        }
        self.saved = {
            "kind": KIND, "score_model": self.score, "import_architecture": TWO_HEAD_REGRESSOR_ARCH,
            "hidden_widths": [9, 7], "meta_widths": [5], "ensemble_size": 2, "has_rank": True,
        }
        self.head = TwoHeadRegressorEnsemble(DIM, [9, 7], member_count=2, meta_widths=[5]).eval()
        self.saved["model"] = self.head.state_dict()

    def weights(self, saved):
        # Exercise the worker's combined response without reading checkpoints or loading encoders.
        with patch("inference.checkpoint_file_revision", return_value=(1, 2, 3, 4)):
            models = {kind: LoadedModel(None, kind, data) for kind, data in (("xy", self.score), ("import", saved))}
        result = Inference.execute(SimpleNamespace(models=models), {"op": "weights"})
        return json.loads(json.dumps(result, allow_nan=False))

    def check_graph(self, snapshot, axis):
        nodes, layers = {}, {}
        for node in snapshot["graphs"][axis]:
            self.assertNotIn(node["id"], nodes)
            self.assertTrue(set(node["inputs"]) <= nodes.keys())
            for layer in node["layers"]:
                self.assertTrue(set(layer["sources"]) <= set(node["inputs"]))
                if name := layer["name"]:
                    self.assertNotIn(name, layers)
                    layers[name] = layer
            nodes[node["id"]] = node
        for view in snapshot["layers"][axis]:
            name = view["name"]
            layer = layers[name]
            rows, cols = view["shape"]
            self.assertEqual(view["grid"], [min(rows, 48), min(cols, 112)])
            self.assertEqual(len(view["values"]), view["grid"][0] * view["grid"][1])
            network = view["network"]
            shape = [cols, rows] if name.endswith(".rating") else [rows, cols]
            self.assertEqual(network["shape"], shape)
            self.assertEqual(layer["width"], shape[0])
            self.assertEqual(len(network["values"]), len(network["inputs"]) * len(network["outputs"]))
            if layer["label"] == "Linear":
                self.assertEqual(layer["detail"], f"{cols} → {rows}")
        return nodes

    def test_weights_includes_xy_and_both_regression_outputs(self):
        self.saved["image_rating"] = {"widths": [6], "model": build_image_rating([6], DIM).state_dict()}
        response = self.weights(self.saved)
        for axis in ("x", "y"):
            nodes = self.check_graph(response["xy"], axis)
            self.assertEqual(nodes["output"]["detail"], self.score["axes"][axis])
            self.assertEqual(nodes["axis.2"]["layers"][-1]["label"], "Sigmoid")

        snapshot = response["import"]
        nodes = self.check_graph(snapshot, "import")
        self.assertEqual(nodes["rating"]["layers"][-1]["label"], "Argmax")
        shapes = {view["name"]: view["shape"] for view in snapshot["layers"]["import"]}
        self.assertEqual(shapes["image_rating.0"], [6, DIM])
        for i in range(2):
            member = f"members.{i}"
            self.assertEqual(nodes[member]["inputs"], ["context", "rating"])
            self.assertEqual(shapes[f"{member}.rating"], [len(RATINGS), 4])
            self.assertEqual(shapes[f"{member}.trunk.1"], [9, DIM + 2 + len(RATINGS) + 4])
            self.assertEqual(shapes[f"{member}.meta_head.1"], [5, 3 + len(RATINGS)])
            for branch, module in (("rank", "rank_head"), ("residual", "import_residual")):
                node = nodes[f"{member}.{branch}"]
                self.assertEqual(node["inputs"], [member])
                self.assertEqual(node["layers"][0]["name"], f"{member}.{module}")
                self.assertEqual(shapes[f"{member}.{module}"], [1, 7])
            self.assertEqual(nodes[f"{member}.meta"]["inputs"], ["score.x", "score.y", f"{member}.rank", "rating"])
            self.assertEqual(nodes[f"{member}.sum"]["inputs"], [f"{member}.meta", f"{member}.residual"])
            self.assertEqual(nodes[f"{member}.rankScore"]["inputs"], [f"{member}.rank"])
            self.assertEqual([layer["label"] for layer in nodes[f"{member}.sum"]["layers"]],
                             ["Сумма логитов", "Sigmoid"])
            self.assertEqual(nodes[f"{member}.rankScore"]["layers"][0]["label"], "Sigmoid")

        for output, aggregate, branch in (("output", "aggregate", "sum"), ("rankOutput", "rankAggregate", "rankScore")):
            self.assertEqual(nodes[aggregate]["inputs"], [f"members.{i}.{branch}" for i in range(2)])
            self.assertEqual(nodes[aggregate]["layers"][0]["label"], "Среднее выходов")
            self.assertEqual(nodes[output]["inputs"], [aggregate])
            self.assertEqual(nodes[output]["tone"], "io")
            self.assertEqual(nodes[output]["layers"][0]["detail"], "−10…+10")

    def test_v07_graph_has_raw_context_and_no_xy_dependencies(self):
        saved = dict(self.saved, architecture_version="0.7", score_model=None, xy_dim=0, has_xy=False,
                     encoder="fusion-test", blocks=[12], backbone="fusion-v03", image_size=384,
                     hidden_widths=[256, 256], ensemble_size=1)
        head = TwoHeadRegressorEnsemble(DIM, [256, 256], member_count=1, meta_widths=[5], xy_dim=0).eval()
        saved["model"] = head.state_dict()
        with patch("inference.checkpoint_file_revision", return_value=(1, 2, 3, 4)):
            model = LoadedModel(None, "import", saved)
        worker = SimpleNamespace(models={"xy": None, "import": model})
        response = json.loads(json.dumps(Inference.execute(worker, {"op": "weights"}), allow_nan=False))
        self.assertIsNone(response["xy"])
        nodes = self.check_graph(response["import"], "import")
        for label in ("score.x", "score.y", "X/Y"):
            self.assertNotIn(label, json.dumps(nodes))
        self.assertEqual(nodes["dino"]["detail"], "Эмбеддинг · 768")
        self.assertEqual(nodes["siglip"]["detail"], "Эмбеддинг · 1024")
        self.assertEqual(nodes["features"]["inputs"], ["dino", "siglip"])
        self.assertEqual(nodes["context"]["inputs"], ["features"])
        self.assertEqual(nodes["context"]["layers"][0]["width"], DIM)
        self.assertEqual(nodes["members.0"]["inputs"], ["context", "rating"])
        self.assertEqual(nodes["members.0.meta"]["inputs"], ["members.0.rank", "rating"])
        self.assertEqual(nodes["members.0.meta"]["layers"][0]["width"], 1 + len(RATINGS))
        self.assertEqual(nodes["members.0.sum"]["inputs"], ["members.0.meta", "members.0.residual"])
        self.assertEqual(nodes["rankOutput"]["inputs"], ["rankAggregate"])
        self.assertEqual(nodes["output"]["inputs"], ["aggregate"])
        layers = {layer["name"]: layer for node in nodes.values() for layer in node["layers"] if layer["name"]}
        self.assertEqual(layers["members.0.trunk.1"]["detail"], "1801 → 256")
        self.assertEqual(layers["members.0.trunk.4"]["detail"], "256 → 256")
        with capture_head("import", SimpleNamespace(regressor=head)) as recorded:
            head(torch.randn(1, DIM))
        self.assertEqual({name: value.numel() for name, value, _, _ in recorded["import"]},
                         {name: layer["width"] for name, layer in layers.items()})

    def test_graph_matches_activation_hooks_without_rating_classifier_or_rank_flag(self):
        del self.saved["has_rank"]
        nodes = self.check_graph(self.weights(self.saved)["import"], "import")
        self.assertEqual(nodes["rating"]["tone"], "io")
        self.assertIn("rankOutput", nodes)
        layers = {layer["name"]: layer for node in nodes.values() for layer in node["layers"] if layer["name"]}
        inputs = torch.randn(1, DIM + 2)
        with capture_head("import", SimpleNamespace(regressor=self.head)) as recorded:
            score = self.head(inputs)
        trace = {name: value for name, value, _, _ in recorded["import"]}
        self.assertEqual(layers.keys(), trace.keys())
        for name, value in trace.items():
            self.assertEqual(layers[name]["width"], value.numel())
        rank_logits = torch.stack([trace[f"members.{i}.rank_head"] for i in range(2)])
        import_logits = torch.stack([trace[f"members.{i}.meta_head.4"] + trace[f"members.{i}.import_residual"]
                                     for i in range(2)])
        torch.testing.assert_close(import_logits.sigmoid().mean(0) * 20 - 10, score[0])
        torch.testing.assert_close(rank_logits.sigmoid().mean(0) * 20 - 10, self.head.rank_scores(inputs)[0])

    def test_legacy_import_graphs(self):
        for architecture in (IMPORT_REGRESSOR_ARCH, EMBEDDING_RATING_MLP, RATING_ENSEMBLE):
            with self.subTest(architecture=architecture):
                saved = {"kind": KIND, "score_model": self.score, "import_architecture": architecture,
                         "hidden_widths": [6], "ensemble_size": 2}
                if architecture == RATING_ENSEMBLE:
                    saved["calibration"] = {"slope": 1.5, "bias": -0.5}
                saved["model"] = build_import_regressor(saved, DIM).state_dict()
                nodes = self.check_graph(self.weights(saved)["import"], "import")
                self.assertNotIn("rankOutput", nodes)
                output = [layer["label"] for layer in nodes["output"]["layers"]]
                if architecture == IMPORT_REGRESSOR_ARCH:
                    self.assertEqual(nodes["aggregate"]["inputs"], ["members.0", "members.1"])
                    self.assertEqual(nodes["members.0"]["layers"][-1]["label"], "Sigmoid")
                    self.assertEqual(output, ["Шкала оценки"])
                elif architecture == EMBEDDING_RATING_MLP:
                    self.assertNotIn("context", nodes)
                    self.assertEqual(nodes["classifier"]["inputs"], ["features", "rating"])
                    self.assertEqual(output, ["Sigmoid"])
                else:
                    self.assertEqual(output, ["Калибровка Platt", "Sigmoid"])


if __name__ == "__main__":
    unittest.main()
