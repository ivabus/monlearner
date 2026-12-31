"""Offline checks for SigLIP 2 text inference, cosine search and concept probes."""

import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

if __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import semantic_search as semantic


class SemanticSearchTest(unittest.TestCase):
    def test_cosine_coverage_and_percentiles_are_independent_of_top_k(self):
        matrix = torch.tensor([[0., 7.], [-3., 0.], [2., 0.], [0., 0.], [float("nan"), 1.]])
        result = semantic.rank_vectors([5, 0], ["middle", "last", "first", "zero", "nan"], matrix, top_k=2)
        self.assertEqual(result["coverage"], 3)
        self.assertEqual(result["scores"], {"middle": 0., "last": -1., "first": 1.})
        self.assertEqual(result["ranked"], [
            {"md5": "first", "score": 1., "percentile": 1.},
            {"md5": "middle", "score": 0., "percentile": .5},
        ])
        json.dumps(result, allow_nan=False)

    def test_percentile_ties_and_singleton(self):
        result = semantic.rank_vectors([1, 0], ["b", "a", "c"], [[1, 0], [2, 0], [-1, 0]])
        self.assertEqual([row["md5"] for row in result["ranked"]], ["b", "a", "c"])
        self.assertEqual([row["percentile"] for row in result["ranked"]], [.75, .75, 0.])
        single = semantic.rank_vectors([1, 0], ["a"], [[1, 1]])
        self.assertEqual(single["ranked"][0]["percentile"], 1.)
        empty = {"coverage": 0, "scores": {}, "ranked": []}
        self.assertEqual(semantic.rank_vectors([1, 0], ["a"], [[0., 0.]]), empty)
        self.assertEqual(semantic.rank_vectors([1, 0], [], torch.empty(0, 2)), empty)

    def test_contrastive_query_changes_the_winner(self):
        args = [1., 0.], ["neutral", "contrast"], [[2., 0.], [2., -1.]]
        plain = semantic.rank_vectors(*args)
        self.assertEqual(plain["ranked"][0]["md5"], "neutral")
        contrast = semantic.rank_vectors(*args, negative_vec=[0., 1.])
        self.assertEqual(contrast["ranked"][0]["md5"], "contrast")
        self.assertAlmostEqual(contrast["scores"]["contrast"], 1., places=6)
        self.assertEqual(semantic.rank_vectors(*args, negative_vec=[0., 1.], negative_weight=0.), plain)
        scaled = semantic.rank_vectors([2., 0.], ["a"], [[2., -1.]], negative_vec=[0., 1.], negative_weight=1.)
        self.assertAlmostEqual(scaled["scores"]["a"], 1., places=6)

    def test_invalid_queries_fail_without_nonfinite_json(self):
        for query in ([0., 0.], [float("nan"), 1.], [1., 0., 0.]):
            with self.subTest(query=query), self.assertRaises(ValueError):
                semantic.rank_vectors(query, ["a"], [[1., 1.]])
        with self.assertRaises(ValueError):
            semantic.rank_vectors([1., 0.], ["a"], [[1., 1.]], negative_vec=[1., 0.], negative_weight=1)
        with self.assertRaises(ValueError):
            semantic.rank_vectors([1., 0.], ["a"], [[1., 1.]], negative_weight=float("nan"))

    def test_taste_probes_are_paired_rank_correlations(self):
        pairs = {("warm", "cold"): ([1., 0.], [-1., 0.]), ("cold", "warm"): ([-1., 0.], [1., 0.])}
        keys = ["warmest", "mid", "coldest", "tied", "unrated", "zero"]
        matrix = [[2., 0.], [0., 1.], [-1., 0.], [0., 3.], [1., 1.], [0., 0.]]
        targets = {"coldest": -10., "zero": 5., "tied": 1., "mid": 1., "warmest": 2.}
        positive, negative = semantic.probe_taste_vocabulary(pairs, keys, matrix, targets)
        self.assertEqual(positive["coverage"], 4)
        self.assertAlmostEqual(positive["spearman"], 1.)
        self.assertAlmostEqual(negative["spearman"], -1.)
        self.assertEqual(positive["top_md5s"][0], "warmest")
        self.assertEqual(positive["bottom_md5s"][0], "coldest")
        self.assertNotIn("unrated", positive["top_md5s"])
        self.assertIn(("warm golden lighting", "cold blue lighting"), semantic.DEFAULT_TASTE_CONCEPTS)

    def test_constant_or_missing_taste_scores_are_undefined(self):
        for targets in ({}, {"a": 5., "b": 5.}, {"a": float("inf"), "b": 5.}):
            concept, = semantic.probe_taste_vocabulary(
                {("a", "b"): torch.eye(2)}, ["a", "b"], torch.eye(2), targets,
            )
            self.assertIsNone(concept["spearman"])
            json.dumps(concept, allow_nan=False)

    def test_offline_miss_and_empty_batch_need_no_network(self):
        semantic._load_encoder.cache_clear()
        with (patch.object(Path, "is_file", return_value=False),
              patch("huggingface_hub.hf_hub_download", side_effect=OSError("offline")) as download):
            self.assertEqual(semantic.encode_texts([]).shape, (0, 1024))
            download.assert_not_called()
            with self.assertRaisesRegex(semantic.SemanticSearchUnavailable, "tokenizer.json.*model.safetensors"):
                semantic.encode_texts(["warm lighting"], local_files_only=True)
            self.assertTrue(download.call_args.kwargs["local_files_only"])

    def test_invalid_utf8_in_later_batch_never_touches_encoder(self):
        with patch.object(semantic, "_load_encoder") as load:
            with self.assertRaises(ValueError):
                semantic.encode_texts(["warm"] * 16 + ["bad\ud800"], local_files_only=True)
            load.assert_not_called()
            load.cache_clear.assert_not_called()

    def test_failed_load_does_not_clear_another_cached_encoder(self):
        with patch.object(semantic, "_load_encoder", side_effect=OSError("offline")) as load:
            with self.assertRaises(semantic.SemanticSearchUnavailable):
                semantic.encode_texts(["warm"], local_files_only=True)
            load.cache_clear.assert_not_called()

    def test_local_encoder_maps_only_text_tensors_and_caches_the_result(self):
        semantic._load_encoder.cache_clear()
        self.addCleanup(semantic._load_encoder.cache_clear)
        position = "text_model.embeddings.position_embedding.weight"
        with (patch.object(Path, "is_file", return_value=True),
              patch("huggingface_hub.hf_hub_download") as download,
              patch("safetensors.safe_open") as open_archive,
              patch.object(semantic, "_tokenizer") as tokenizer,
              patch.object(semantic, "_text_forward") as forward):
            archive = open_archive.return_value.__enter__.return_value
            archive.keys.return_value = [position, "vision_model.embeddings.position_embedding.weight"]
            archive.get_tensor.return_value = torch.zeros(64, 1024)
            tokenizer.return_value.return_value = torch.ones(1, 64, dtype=torch.long)
            forward.return_value = torch.full((1, 1024), 2.)
            for _ in range(2):
                result = semantic.encode_texts([" Warm "], local_files_only=True)
                torch.testing.assert_close(result.norm(dim=1), torch.ones(1))
            download.assert_not_called()
            tokenizer.return_value.assert_called_with(["warm"])
            archive.get_tensor.assert_called_once_with(position)
            self.assertEqual(set(forward.call_args.args[1]), {"embeddings.position_embedding.weight"})

    def test_forward_failure_reopens_repaired_text_archive(self):
        semantic._load_encoder.cache_clear()
        self.addCleanup(semantic._load_encoder.cache_clear)
        with (patch.object(Path, "is_file", return_value=True),
              patch("safetensors.safe_open") as open_archive,
              patch.object(semantic, "_tokenizer", return_value=lambda _: torch.zeros(1, 64, dtype=torch.long)),
              patch.object(semantic, "_text_forward", side_effect=[KeyError("head.weight"), torch.ones(1, 1024)])):
            archive = open_archive.return_value.__enter__.return_value
            archive.keys.return_value = ["text_model.embeddings.position_embedding.weight"]
            archive.get_tensor.return_value = torch.zeros(64, 1024)
            with self.assertRaises(semantic.SemanticSearchUnavailable):
                semantic.encode_texts(["warm"], local_files_only=True)
            self.assertEqual(semantic._load_encoder.cache_info().currsize, 0)
            result = semantic.encode_texts(["warm"], local_files_only=True)
            self.assertEqual(open_archive.call_count, 2)
            torch.testing.assert_close(result.norm(dim=1), torch.ones(1))

    def test_native_bpe_merges_padding_truncation_and_byte_fallback(self):
        vocab = ["<pad>", "<eos>", "a", "b", "▁", "▁b", "ab", "<0xC3>", "<0xA9>"]
        tokenize = semantic._bpe_tokenizer({
            "type": "BPE", "vocab": {key: i for i, key in enumerate(vocab)},
            "merges": [["▁", "b"], ["a", "b"]],
        })
        ids = tokenize(["ab bé", "a" * 100])
        self.assertEqual(ids.shape, (2, 64))
        self.assertEqual(ids[0, :6].tolist(), [6, 5, 7, 8, 1, 0])
        self.assertEqual(ids[1].tolist(), [2] * 63 + [1])

    def test_native_fallback_matches_added_tokens_before_bpe(self):
        config = {
            "model": {"type": "BPE", "vocab": {"<pad>": 0, "<eos>": 1, "a": 2, "aa": 3, "▁": 4},
                      "merges": [["a", "a"]]},
            "added_tokens": [{"content": "<m", "id": 5}, {"content": "<mask>", "id": 6},
                             {"content": "[x]", "id": 7}],
        }
        with (patch.dict(sys.modules, {"transformers": None}),
              patch.object(Path, "read_text", return_value=json.dumps(config))):
            tokenize = semantic._tokenizer(Path("tokenizer.json"))
        ids = tokenize(["aa<mask>a[x]<mask> aa", "<mask>" * 80])
        self.assertEqual(ids[0, :9].tolist(), [3, 6, 2, 7, 6, 4, 3, 1, 0])
        self.assertEqual(ids[1].tolist(), [6] * 63 + [1])

    def test_native_transformer_attends_to_the_full_prompt_and_pools_last_position(self):
        weights = {"embeddings.token_embedding.weight": torch.eye(4),
                   "embeddings.position_embedding.weight": torch.zeros(3, 4)}
        for name in ("layer_norm1", "layer_norm2", "final_layer_norm"):
            prefix = "" if name == "final_layer_norm" else "encoder.layers.0."
            weights[prefix + name + ".weight"] = torch.ones(4)
            weights[prefix + name + ".bias"] = torch.zeros(4)
        for name in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
                     "self_attn.out_proj", "mlp.fc1", "mlp.fc2", "head"):
            prefix = "" if name == "head" else "encoder.layers.0."
            weights[prefix + name + ".weight"] = torch.eye(4) if name in (
                "head", "self_attn.v_proj", "self_attn.out_proj") else torch.zeros(4, 4)
            weights[prefix + name + ".bias"] = torch.zeros(4)
        ids = torch.tensor([[1, 2, 0], [1, 3, 0]])
        actual = semantic._text_forward(ids, weights, layers=1, heads=2)
        tokens = torch.eye(4)[ids]
        # Zero Q/K give uniform attention. Identity V and a zero MLP leave one residual update.
        pooled = tokens[:, -1] + torch.nn.functional.layer_norm(tokens, (4,), eps=1e-6).mean(1)
        torch.testing.assert_close(actual, torch.nn.functional.layer_norm(pooled, (4,), eps=1e-6))

    def test_inference_disable_flags_short_circuit_text_and_similarity(self):
        from tempfile import TemporaryDirectory
        from types import SimpleNamespace
        import inference

        with TemporaryDirectory() as tmp:
            worker = inference.Inference(SimpleNamespace(
                checkpoint=None,
                import_checkpoint=None,
                arena_bootstrap=None,
                cache=Path(tmp),
                no_cache=False,
                disable_text_search=True,
                disable_similarity=True,
                weights=None,
                device="cpu",
                monembeddb_url=None,
                monembeddb_ssh=None,
            ))
            try:
                sem = worker.execute({"op": "semantic_search", "query": "sky"})
                self.assertFalse(sem["available"])
                self.assertEqual(sem["coverage"], 0)
                taste = worker.execute({"op": "taste_vocabulary"})
                self.assertFalse(taste["available"])
                self.assertEqual(taste["concepts"], [])
                nbrs = worker.execute({"op": "neighbors", "md5": "a" * 32})
                self.assertFalse(nbrs["available"])
                self.assertEqual(nbrs["results"], [])
                axis = worker.execute({"op": "search_concept_axis", "axis_id": "x:0:1", "direction": 1})
                self.assertFalse(axis["available"])
                self.assertEqual(axis["results"], [])
            finally:
                worker.close()


if __name__ == "__main__":
    unittest.main()
