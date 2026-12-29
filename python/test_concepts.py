"""Offline checks for model-derived axes, replicated errors and patch attribution."""

import io
import json
import random
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F

if __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import concepts
from import_model import RATINGS, import_features
from import_regressor import ImportRegressorEnsemble, TwoHeadRegressorEnsemble
from model import SeparateMLPHead, score_head
from train import split_groups

DIM = 1792


def keys(n):
    return [f"{i:032x}" for i in range(n)]


def features(n, seed=123):
    return torch.randn(n, DIM, generator=torch.Generator().manual_seed(seed))


def signal(n, seed=123):
    """Fixed-norm features with an ordered signal and independent nuisance channels."""
    t = torch.linspace(-1, 1, n)
    z = torch.zeros(n, DIM)
    z[:, 0] = 4 * t
    z[:, 1] = -4 * t
    nuisance = features(n, seed)[:, :16]
    nuisance = F.normalize(nuisance, dim=1) * (DIM / 2 - z[:, 0].square()).sqrt()[:, None]
    z[:, 768:784], z[:, 784:800] = nuisance, -nuisance
    return z


def signal_head():
    head = SeparateMLPHead(DIM, hidden_widths=(1,), dropout=0.).eval()
    with torch.no_grad():
        for branch, index in ((head.x, 0), (head.y, 1)):
            branch[1].weight.zero_()
            branch[1].weight[0, index] = .5
            branch[1].bias.fill_(3.)
            branch[4].weight.fill_(.25)
            branch[4].bias.fill_(-.75)
    return head


class ConceptTests(unittest.TestCase):
    def setUp(self):
        state = torch.random.get_rng_state()
        self.addCleanup(torch.random.set_rng_state, state)
        torch.manual_seed(47)

    def test_exact_linear_gradient_statistics_and_legacy_head(self):
        z = features(72)
        head = nn.Linear(DIM, 2, bias=False)
        with torch.no_grad():
            head.weight.zero_()
            head.weight[0, 0] = .03
            head.weight[0, -1] = .04
        result, vectors = concepts.discover_concepts(head, z, keys(len(z)), axis="x", n_axes=2)
        self.assertAlmostEqual(result["global_r2"], 1., places=6)
        self.assertAlmostEqual(result["mean_grad_cosine"], 1., places=6)
        self.assertAlmostEqual(result["effective_rank"], 1., places=6)
        self.assertAlmostEqual(result["encoder_share"]["dino"], .36, places=6)
        self.assertAlmostEqual(result["encoder_share"]["siglip"], .64, places=6)
        self.assertEqual(len(vectors), 2)
        self.assertTrue(head.training)
        self.assertIsNone(head.weight.grad)
        legacy, _ = concepts.discover_concepts(score_head(DIM), z, keys(len(z)), axis="y", n_axes=3)
        self.assertEqual(len(legacy["axes"]), 3)
        self.assertGreater(legacy["effective_rank"], 1)
        json.dumps(legacy, allow_nan=False)

    def test_xy_and_contrast_under_inference_mode(self):
        with torch.inference_mode():
            head, z = signal_head(), signal(320)
            self.assertTrue(head.x[1].weight.is_inference())
            state = torch.random.get_rng_state()
            for axis, highest in (("x", 319), ("y", 0), ("x-y", 319)):
                with self.subTest(axis=axis):
                    report, vectors = concepts.discover_concepts(head, z, keys(len(z)), axis=axis, revision="test")
                    self.assertEqual((report["head"], report["axis"], report["revision"]), ("xy", axis, "test"))
                    self.assertEqual(report["analyzed"], len(z))
                    first = report["axes"][0]
                    self.assertEqual(first["label_status"], "visual_only")
                    self.assertGreater(first["score_corr"], .99)
                    self.assertGreater(first["variance_ratio"], .99)
                    self.assertEqual(first["positive_exemplars"][0]["md5"], keys(320)[highest])
                    self.assertEqual(first["negative_exemplars"][0]["md5"], keys(320)[319 - highest])
                    self.assertTrue(first["steerable"])
                    w = vectors[first["axis_id"]]
                    self.assertEqual(w.shape, (DIM,))
                    self.assertAlmostEqual(float(w.norm()), 1., places=5)
                    self.assertGreater(first["dino_share"], .99)
                    self.assertAlmostEqual(first["siglip_share"] + first["dino_share"], 1.)
                    self.assertNotIn("steering_vectors", report)
                    json.dumps(report, allow_nan=False)
            self.assertTrue(torch.equal(state, torch.random.get_rng_state()))

    def test_identical_branches_have_no_contrast_axes(self):
        head = signal_head()
        head.y.load_state_dict(head.x.state_dict())
        z = signal(64)
        with patch("torch.linalg.eigvalsh", side_effect=AssertionError("zero gradients need no eigensolve")):
            report, steering = concepts.discover_concepts(head, z, keys(len(z)), axis="x-y")
        self.assertEqual((report["axes"], steering), ([], {}))
        self.assertIsNone(report["effective_rank"])
        self.assertIsNone(report["mean_grad_cosine"])
        self.assertEqual(report["encoder_share"], {"dino": 0., "siglip": 0.})

    def test_gradient_statistics_reject_overflow_from_finite_inputs(self):
        z = features(4)
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            concepts._gradient_stats(z, torch.full_like(z, 1e20), torch.arange(len(z)))

    def test_centered_ridge_matches_direct_solution_and_unseen_cosine_recall(self):
        z = signal(384)
        head = signal_head()
        result, vectors = concepts.discover_concepts(head, z, keys(len(z)), n_axes=1)
        axis, = result["axes"]
        w = vectors[axis["axis_id"]]
        h = head.x[:3](z).detach().double().flatten()
        x = z.double() - z.double().mean(0)
        expected = x.T @ torch.linalg.solve(x @ x.T + 100 * torch.eye(len(z)), h - h.mean())
        torch.testing.assert_close(w, F.normalize(expected, dim=0).float(), atol=2e-5, rtol=2e-5)
        unseen = signal(300, seed=909)
        matches = F.cosine_similarity(unseen, w).topk(30).indices
        truth = head.x[:3](unseen).flatten().topk(30).indices
        self.assertGreater(float(torch.isin(matches, truth).float().mean()), .85)

    def test_axes_are_orthogonal_and_explain_centered_hidden_variance(self):
        z, head = features(7), SeparateMLPHead(DIM, hidden_widths=(4,)).eval()
        report, _ = concepts.discover_concepts(head, z, keys(len(z)), axis="y", n_axes=4)
        hidden = head.y[:3](z).detach()
        energy = torch.linalg.svdvals(hidden - hidden.mean(0)).square()
        projections = torch.zeros(len(z), len(report["axes"]))
        for axis in report["axes"]:
            for row in axis["positive_exemplars"] + axis["negative_exemplars"]:
                projections[int(row["md5"], 16), axis["index"]] = row["projection"]
        torch.testing.assert_close(projections.T @ projections, energy.diag(), atol=1e-5, rtol=1e-5)
        ratios = torch.tensor([axis["variance_ratio"] for axis in report["axes"]])
        torch.testing.assert_close(ratios, energy / energy.sum())

    def test_import_uses_all_three_members_and_context(self):
        z = features(48)
        xy, codes = torch.rand(len(z), 2), torch.arange(len(z)) % len(RATINGS)
        head = ImportRegressorEnsemble(DIM, member_count=3).eval()
        inputs = z.clone().requires_grad_()
        combined = import_features(inputs, xy)
        expected = head(combined, codes)
        grad, = torch.autograd.grad(expected.sum(), inputs)
        dino = grad[:, :768].square().sum() / grad.square().sum()
        hidden = torch.cat([m.head[:3](m.features(combined, codes)) for m in head.members], 1).detach()
        self.assertEqual(hidden.shape, (48, 768))
        singular = torch.linalg.svdvals(hidden - hidden.mean(0))
        with torch.inference_mode():
            report, vectors = concepts.discover_concepts(
                head, z, keys(len(z)), axis="import", xy=xy, ratings=[RATINGS[i] for i in codes], n_axes=4,
            )
        self.assertEqual(report["head"], "import")
        self.assertEqual(len(vectors), 4)
        self.assertAlmostEqual(report["encoder_share"]["dino"], float(dino), places=6)
        ratios = [a["variance_ratio"] for a in report["axes"]]
        self.assertTrue(all(a["score_corr"] >= 0 for a in report["axes"]))
        self.assertTrue(all(a >= b for a, b in zip(ratios, ratios[1:])))
        self.assertAlmostEqual(ratios[0], float(singular[0].square() / singular.square().sum()), delta=.003)
        for exemplar in report["axes"][0]["positive_exemplars"]:
            self.assertAlmostEqual(exemplar["score"], float(expected.detach()[int(exemplar["md5"], 16), 0]), places=5)
        self.assertTrue(all(p.grad is None for p in head.parameters()))

    def test_two_head_import_uses_trunk_activations_and_full_rank_derivative(self):
        head = TwoHeadRegressorEnsemble(DIM, (8,), member_count=2, dropout=0., meta_widths=())
        z = features(5).requires_grad_()
        codes = torch.arange(len(z))
        xy = torch.full((len(z), 2), .5)
        with torch.no_grad():
            for member in head.members:
                member.import_residual.weight.zero_()
                member.meta_head[-1].weight.zero_()
                member.meta_head[-1].weight[0, 2] = 2.  # Only the Rank logit feeds Meta.

        training = head(import_features(z, xy), codes)
        training.sum().backward()
        self.assertEqual(z.grad.count_nonzero(), 0)
        self.assertTrue(all(m.rank_head.weight.grad is None for m in head.members))

        head.eval()
        inputs = import_features(z, xy)
        full = head(inputs, codes, detach_rank=False)
        grad, = torch.autograd.grad(full.sum(), z)
        self.assertGreater(grad.abs().max().item(), 0.)
        torch.testing.assert_close(full, training, rtol=0, atol=0)
        expected = torch.cat([m.encode(inputs, codes)[0] for m in head.members], dim=1)
        with torch.inference_mode():
            scores, gradients, hidden = concepts._responses(head, z, "import", xy, codes, None, "cpu")
        torch.testing.assert_close(scores, full.flatten())
        torch.testing.assert_close(gradients, grad)
        torch.testing.assert_close(hidden, expected)

    def test_v07_both_targets_use_raw_embeddings_and_shared_trunk_hooks(self):
        head = TwoHeadRegressorEnsemble(DIM, (8,), member_count=2, xy_dim=0, meta_widths=()).eval()
        z = features(8).requires_grad_()
        codes = torch.arange(len(z)) % len(RATINGS)
        with torch.no_grad():
            for member in head.members:
                # The only route from import to the embedding is through Rank.
                member.import_residual.weight.zero_()
                member.meta_head[-1].weight.zero_()
                member.meta_head[-1].weight[0, 0] = 1.
            expected = torch.cat([m.encode(z, codes)[0] for m in head.members], dim=1)
        for axis in ("import", "rank"):
            with self.subTest(axis=axis), patch("concepts.import_features", side_effect=AssertionError):
                output = head(z, codes, detach_rank=False) if axis == "import" else head.rank_scores(z, codes)
                grad, = torch.autograd.grad(output.sum(), z)
                self.assertGreater(grad.abs().max().item(), 0.)
                scores, gradients, hidden = concepts._responses(head, z, axis, None, codes, None, "cpu")
                torch.testing.assert_close(scores, output.flatten())
                torch.testing.assert_close(gradients, grad)
                torch.testing.assert_close(hidden, expected)
                report, _ = concepts.discover_concepts(head, z, keys(len(z)), axis=axis, ratings=codes, n_axes=2)
                self.assertEqual((report["head"], report["axis"]), ("import", axis))
                self.assertEqual(len(report["axes"]), 2)
                json.dumps(report, allow_nan=False)

    def test_subsample_alignment_and_supplied_scores(self):
        z = signal(190)
        ids = keys(len(z))
        options = dict(axis="x", scores=-torch.arange(len(z)), max_samples=60, n_axes=1)
        head = signal_head()
        result, _ = concepts.discover_concepts(head, z, ids, **options)
        repeated, _ = concepts.discover_concepts(head, z, ids, **options)
        self.assertEqual(result, repeated)
        unstacked, _ = concepts.discover_concepts(head, dict(zip(ids, z)), ids, **options)
        self.assertEqual(result, unstacked)
        self.assertEqual(result["analyzed"], 60)
        first = result["axes"][0]
        self.assertGreater(first["score_corr"], .999)
        for row in first["positive_exemplars"]:
            self.assertEqual(row["score"], -int(row["md5"], 16))
            self.assertLess(int(row["md5"], 16), 95)

    def test_tags_and_exemplars_require_independent_evidence(self):
        z, head = signal(600), signal_head()
        ids = keys(len(z))
        artists = {key: f"artist-{(i // 3) % 20}" for i, key in enumerate(ids)}
        variant_hashes = {len(z) - 1: 0, len(z) - 4: 511, len(z) - 7: 1023}
        phashes = {ids[i]: value for i, value in variant_hashes.items()}
        train, test = concepts._tag_split(list(artists.values()), image_groups=[list(variant_hashes)])
        self.assertEqual((len(train), len(test)), (450, 150))
        self.assertFalse({artists[ids[i]] for i in train} & {artists[ids[i]] for i in test})
        heldout = set(test)
        tags = {}
        for i, key in enumerate(ids):
            high = i >= 300
            entries = [{"category": "general", "name": "high" if high else "low"}] * 2
            if high:
                entries += [{"category": "character", "name": "character_name"},
                            {"category": "copyright", "name": "series_name"},
                            {"category": "artist", "name": "leak"}]
                entries += [{"category": "general", "name": prefix + ":leak"}
                            for prefix in ("meta", "style", "quality", "rating")]
            if high != (i in heldout):
                entries.append({"category": "general", "name": "reverses"})
            if i > 594:
                entries.extend([{"category": "general", "name": "rare"}] * 10)
            tags[key] = entries
        result, _ = concepts.discover_concepts(head, z, ids, artists_by_md5=artists, tags_by_md5=tags, phashes=phashes)
        axis = result["axes"][0]
        self.assertEqual(axis["label_status"], "verified_tags")
        self.assertEqual({tag["tag"] for tag in axis["positive_tags"]}, {"high", "character_name", "series_name"})
        self.assertEqual([tag["tag"] for tag in axis["negative_tags"]], ["low"])
        for tag in axis["positive_tags"]:
            self.assertTrue(tag["heldout_consistent"])
            self.assertEqual((tag["top_count"], tag["bottom_count"], tag["artists"]), (60, 0, 20))
        examples = axis["positive_exemplars"]
        self.assertEqual(len({row["artist"] for row in examples}), 6)
        self.assertEqual(examples[0]["md5"], ids[-1])
        self.assertNotIn(ids[-4], [row["md5"] for row in examples])
        self.assertIn(ids[-7], [row["md5"] for row in examples])
        for metadata in (None, {key: f"artist-{i % 2}" for i, key in enumerate(ids)}):
            result, _ = concepts.discover_concepts(head, z, ids, tags_by_md5=tags, artists_by_md5=metadata)
            self.assertEqual(result["axes"][0]["label_status"], "visual_only")

    def test_heldout_tags_cannot_supply_discovery_images_or_artists(self):
        split = [list(range(120)), list(range(120, 180))]
        artists = [f"disc-{i % 2}" if i < 118 else f"other-{i}" for i in range(180)]
        tags = [set() for _ in artists]
        for name, rows in (("nine-images", range(111, 120)), ("two-artists", range(108, 118)),
                           ("verified", range(110, 120)), ("no-heldout", range(110, 120))):
            for i in rows:
                tags[i].add(("general", name))
        for i in range(174, 180):
            for name in ("nine-images", "two-artists", "verified"):
                tags[i].add(("general", name))
        positive, negative = concepts._tag_evidence(list(range(180)), artists, tags, split)
        self.assertEqual([row["tag"] for row in positive], ["verified"])
        self.assertEqual(negative, [])
        for cutoff in (12, 108, 126, 174):
            with self.subTest(cutoff=cutoff):
                values = list(range(180))
                values[cutoff] = values[cutoff - 1]
                self.assertEqual(concepts._tag_evidence(values, artists, tags, split), ([], []))

    def test_coartists_stay_together_across_transitive_and_unsampled_bridges(self):
        artists = ["a", ["b", "a"], "c, b", "d c", ["d"], "solo", None, []]
        train, held = concepts._tag_split(artists)
        self.assertCountEqual([train, held], [list(range(5)), [5]])
        self.assertCountEqual(concepts._tag_split(artists, [4, 0, 5]), [[0, 1], [2]])
        ids = keys(len(artists))
        names, hashes = concepts._metadata(ids, None, dict(zip(ids, artists)))
        examples = concepts._exemplars([1, 0, 2, 3, 4, 5], range(8), range(8), ids, names, hashes)
        self.assertEqual([row["artist"] for row in examples], ["b, a", "d, c", "solo"])

    def test_tag_split_keeps_transitive_phash_variants_with_their_artists(self):
        artists = ["a", None, "b", ["b", "c"], "c", "solo"]
        hashes = [0, 511, 1023, None, None, None]
        groups = concepts._image_groups(keys(len(artists)), hashes)
        train, held = concepts._tag_split(artists, [4, 0, 5], image_groups=groups)
        self.assertCountEqual([train, held], [[0, 1], [2]])

    def test_degenerate_and_invalid_features(self):
        head = nn.Linear(DIM, 2, bias=False)
        nn.init.zeros_(head.weight)
        result, vectors = concepts.discover_concepts(head, torch.ones(8, DIM), keys(8))
        self.assertEqual((result["axes"], vectors), ([], {}))
        self.assertIsNone(result["global_r2"])
        self.assertIsNone(result["effective_rank"])
        json.dumps(result, allow_nan=False)
        repeated = features(1).expand(64, -1)
        result, vectors = concepts.discover_concepts(SeparateMLPHead(DIM, hidden_widths=(12,)), repeated, keys(64))
        self.assertEqual((result["axes"], vectors), ([], {}))
        for bad in (torch.zeros(8, 20), torch.full((8, DIM), torch.nan), torch.zeros(7, DIM)):
            with self.assertRaises(ValueError):
                concepts.discover_concepts(head, bad, keys(8))
        for options in ({"xy": torch.zeros(7, 2)}, {"ratings": [8] * 8}, {"axis": "unknown"}):
            with self.assertRaises(ValueError):
                concepts.discover_concepts(head, features(8), keys(8), **options)


class BlindSpotTests(unittest.TestCase):
    def test_finite_inputs_cannot_return_overflowed_residuals_or_means(self):
        n = 32
        z = features(n)
        for target in (-1e308, 0.):
            with self.subTest(target=target), self.assertRaisesRegex(ValueError, "Non-finite"):
                concepts.discover_blind_spots(z, keys(n), [target] * n, [1e308] * n)

    def test_near_zero_bias_does_not_establish_directional_agreement(self):
        n = 320
        z = torch.eye(8, DIM)[torch.arange(n) // 40]
        train, test = split_groups([[i] for i in range(n)], .35, concepts.SEED)
        for train_bias, test_bias in ((5e-8, .25), (.25, 5e-8), (.25, .25)):
            with self.subTest(train=train_bias, test=test_bias):
                preds = [.2] * n
                for rows, bias in ((train, train_bias), (test, test_bias)):
                    affected = [i for i in rows if i < 40]
                    for j, i in enumerate(affected):
                        preds[i] = bias + (4. if j % 2 else -4.)
                    if len(affected) % 2:
                        preds[affected[-1]] = bias
                cluster = concepts.discover_blind_spots(z, keys(n), [0.] * n, preds)[0]
                self.assertAlmostEqual(cluster["signed_bias"], train_bias, places=12)
                self.assertAlmostEqual(cluster["eval_bias"], test_bias, places=12)
                self.assertEqual(cluster["replicated"], min(train_bias, test_bias) > 1e-6)

    def test_large_evaluation_error_alone_does_not_replicate(self):
        n = 320
        group = torch.arange(n) // 40
        z = torch.eye(8, DIM)[group]
        _, held = split_groups([[i] for i in range(n)], .35, concepts.SEED)
        errors = torch.where(group == 3, .3, .2)
        affected = [i for i in held if group[i] == 3]
        self.assertGreaterEqual(len(affected), 5)
        errors[affected] = 4.
        clusters = concepts.discover_blind_spots(z, keys(n), torch.zeros(n), errors)
        cluster, = [row for row in clusters if row["eval_mae"] == 4.]
        self.assertGreater(cluster["signed_bias"], 0)
        self.assertLess(cluster["mae"], cluster["overall_mae"] + .15)
        self.assertFalse(cluster["replicated"])

    def test_replicated_cluster_and_bias_reversal_without_evaluation_leakage(self):
        n = 640
        ids = keys(n)
        z = torch.zeros(n, DIM)
        group = torch.arange(n) // 80
        z[torch.arange(n), group] = 8.
        errors = torch.where(group == 5, 4., -.2)
        rng = random.Random(12)
        phashes = []
        for _ in range(n // 2):
            h = rng.getrandbits(64)
            phashes.extend([f"{h:016x}", f"{h ^ 511:016x}"])
        artists = {key: f"a{i % 19}" for i, key in enumerate(ids)}
        options = dict(phashes=phashes, artists_by_md5=artists)
        targets = torch.zeros(n)
        result = concepts.discover_blind_spots(z, ids, targets, errors, **options)
        self.assertEqual(result, concepts.discover_blind_spots(z, ids, targets, errors, **options))
        self.assertEqual(len(result), 8)
        self.assertEqual(sum(row["count"] for row in result), round(n * .65))
        self.assertTrue(all(row["count"] % 2 == 0 for row in result))
        first = result[0]
        self.assertTrue(first["replicated"])
        self.assertEqual(sum(row["replicated"] for row in result), 1)
        self.assertEqual((first["mae"], first["signed_bias"], first["eval_mae"], first["eval_bias"]), (4.,) * 4)
        self.assertEqual(len({row["artist"] for row in first["exemplars"]}), 6)
        self.assertEqual(len({int(row["md5"], 16) // 2 for row in first["exemplars"]}), 6)
        _, test = split_groups([[i, i + 1] for i in range(0, n, 2)], .35, concepts.SEED)
        errors[test] *= -2
        reversed_bias = concepts.discover_blind_spots(z, ids, targets, errors, **options)[0]
        self.assertFalse(reversed_bias["replicated"])
        self.assertEqual(reversed_bias["eval_bias"], -8.)
        self.assertEqual(reversed_bias["exemplars"], first["exemplars"])
        json.dumps(result, allow_nan=False)

    def test_no_independent_groups_or_no_errors(self):
        z = features(64)
        targets = torch.zeros(len(z))
        self.assertEqual(concepts.discover_blind_spots(z, keys(len(z)), targets, targets), [])
        self.assertEqual(concepts.discover_blind_spots(
            z, keys(len(z)), targets, targets + 1, phashes=["0000000000000000"] * len(z),
        ), [])

    def test_replication_requires_five_heldout_phash_groups(self):
        n = 240
        rng = random.Random(12)
        base_hashes = [rng.getrandbits(64) for _ in range(n // 3)]
        hashes = [h ^ mask for h in base_hashes for mask in (0, 511, 1023)]
        groups = [list(range(i, i + 3)) for i in range(0, n, 3)]
        discovery, heldout = split_groups(groups, .35, concepts.SEED)
        for heldout_groups in (4, 5):
            with self.subTest(heldout_groups=heldout_groups):
                affected = discovery[:30] + heldout[:heldout_groups * 3]
                z = torch.zeros(n, DIM)
                z[affected, 0] = 1.
                preds = torch.full((n,), .2)
                preds[affected] = 4.
                first = concepts.discover_blind_spots(z, keys(n), torch.zeros(n), preds, phashes=hashes)[0]
                self.assertEqual(first["eval_mae"], 4.)
                self.assertEqual(first["replicated"], heldout_groups == 5)


def image_bytes(size):
    stream = io.BytesIO()
    Image.new("RGB", size, "white").save(stream, "PNG")
    return stream.getvalue()


class WeightedPool(nn.Module):
    def __init__(self):
        super().__init__()
        weights = torch.linspace(.1, 2., 576)
        self.register_buffer("weights", weights / weights.sum())

    def forward(self, tokens):
        if not torch.is_grad_enabled() or not tokens.is_leaf or not tokens.requires_grad:
            raise AssertionError("Attention pooling needs differentiable patch tokens.")
        return (tokens * self.weights[None, :, None]).sum(1)


class FakeFusion:
    image_size = 384
    backbone = "fusion-v03"
    blocks = (12,)

    def __init__(self):
        self.dino = SimpleNamespace(model=SimpleNamespace(forward_intermediates=self.dino_forward))
        self.siglip = SimpleNamespace(forward_features=self.siglip_forward, attn_pool=WeightedPool())
        tokens = features(576, seed=111)[None]
        self.d, self.s = tokens.split((768, 1024), dim=-1)
        self.calls = []

    def prepare(self, image):
        self.calls.append(image.size)
        return torch.stack((torch.zeros(3, 384, 384), torch.ones(3, 384, 384)))

    def dino_forward(self, pixels, **options):
        self.calls.append(("dino", torch.is_grad_enabled(), float(pixels.mean()), options))
        return [self.d.expand(pixels.shape[0], -1, -1)]

    def siglip_forward(self, pixels):
        self.calls.append(("siglip", torch.is_grad_enabled(), float(pixels.mean())))
        return self.s.expand(pixels.shape[0], -1, -1)


def analytic_attribution(tokens, spatial, weights):
    """Closed-form derivative of the linear score through layer norm and pooling."""
    tokens, spatial = tokens[0].double(), spatial.double()
    pooled = spatial @ tokens
    centered = pooled - pooled.mean()
    inv_std = (centered.square().mean() + 1e-5).rsqrt()
    normalized = centered * inv_std
    grad = (weights - weights.mean() - normalized * (weights * normalized).mean()) * inv_std
    return (tokens @ grad) * spatial


class HeatmapTests(unittest.TestCase):
    def test_subpixel_content_is_rejected_before_encoder_preparation(self):
        encoder = FakeFusion()
        for size in ((1, 1000), (1000, 1), (385, 1), (1, 385)):
            with self.subTest(size=size):
                result = concepts.compute_patch_heatmap(encoder, None, image_bytes(size))
                self.assertFalse(result["available"])
                self.assertEqual(result["problem"], "Слишком экстремальные пропорции изображения для карты внимания")
                self.assertEqual(result["combined"], [])
        self.assertFalse(encoder.calls)
        result = concepts.compute_patch_heatmap(encoder, nn.Linear(DIM, 2), image_bytes((384, 1)))
        self.assertTrue(result["available"])

    def test_exact_signed_grids_and_no_backbone_graph(self):
        with torch.inference_mode():
            encoder = FakeFusion()
            head = nn.Linear(DIM, 2, bias=False)
            head.weight[0].copy_(torch.linspace(-1., 1., DIM))
            head.weight[1].copy_(-head.weight[0])
            result = concepts.compute_patch_heatmap(encoder, head, image_bytes((768, 382)))
            self.assertTrue(result["available"])
            self.assertEqual((result["grid_rows"], result["grid_cols"], result["head"]), (24, 24, "x"))
            # 191px of content, with 96px above and 97px below.
            self.assertEqual(result["content_box"], [0., 96 / 384, 1., 287 / 384])
            self.assertEqual(encoder.calls[0], (768, 382))
            self.assertEqual(encoder.calls[1], ("dino", False, 0., {
                "indices": [11], "return_prefix_tokens": False, "norm": True,
                "stop_early": True, "output_fmt": "NLC", "intermediates_only": True,
            }))
            self.assertEqual(encoder.calls[2], ("siglip", False, 1.))
            w = head.weight[0].double()
            dino = analytic_attribution(encoder.d, torch.full((576,), 1 / 576), w[:768])
            siglip = analytic_attribution(encoder.s, encoder.siglip.attn_pool.weights, w[768:])
            combined = dino + siglip
            scale = combined.abs().quantile(.98)
            for name, attribution in (("combined", combined), ("dino", dino), ("siglip", siglip)):
                actual = torch.tensor(result[name])
                self.assertEqual(actual.shape, (576,))
                self.assertTrue(torch.isfinite(actual).all())
                self.assertLess(float(actual.min()), 0)
                self.assertGreater(float(actual.max()), 0)
                torch.testing.assert_close(actual, (attribution / scale).clamp(-1, 1).float(), atol=2e-6, rtol=2e-5)
            self.assertAlmostEqual(result["dino_share"], float(dino.abs().sum() / (dino.abs().sum() + siglip.abs().sum())),
                                   places=6)
            self.assertAlmostEqual(result["dino_share"] + result["siglip_share"], 1.)
            self.assertFalse(encoder.d.requires_grad)
            self.assertIsNone(head.weight.grad)
            json.dumps(result, allow_nan=False)
        y = concepts.compute_patch_heatmap(encoder, head, image_bytes((386, 768)), head_kind="y")
        self.assertEqual(y["content_box"], [96 / 384, 0., 289 / 384, 1.])
        torch.testing.assert_close(torch.tensor(y["combined"]), -torch.tensor(result["combined"]))

    def test_import_chain_rule_and_flat_grids(self):
        encoder = FakeFusion()
        data = image_bytes((32, 32))
        xy_head = nn.Linear(DIM, 2, bias=False)
        regressor = nn.Linear(DIM + 2, 1, bias=False)
        with torch.no_grad():
            regressor.weight.zero_()
            regressor.weight[0, -1] = 1.
        y = concepts.compute_patch_heatmap(encoder, xy_head, data, head_kind="y")
        result = concepts.compute_patch_heatmap(encoder, regressor, data, head_kind="import", xy_head=xy_head)
        self.assertEqual(result["head"], "import")
        self.assertEqual(result["content_box"], [0., 0., 1., 1.])
        torch.testing.assert_close(torch.tensor(result["combined"]), torch.tensor(y["combined"]), atol=2e-6, rtol=2e-5)
        real_head = ImportRegressorEnsemble(DIM, widths=(8,)).eval()
        actual = concepts.compute_patch_heatmap(encoder, real_head, data, head_kind="import", xy_head=xy_head)
        self.assertTrue(actual["available"])
        self.assertEqual(len(actual["combined"]), 576)
        json.dumps(actual, allow_nan=False)
        with torch.no_grad():
            xy_head.weight.zero_()
        flat = concepts.compute_patch_heatmap(encoder, xy_head, data)
        self.assertEqual(flat["combined"], [0.] * 576)
        json.dumps(flat, allow_nan=False)

    def test_unsupported_encoders(self):
        result = concepts.compute_patch_heatmap(object(), None, b"")
        self.assertFalse(result["available"])
        self.assertIn("fusion-v03", result["problem"])
        encoder = FakeFusion()
        encoder.d = encoder.d[:, :-1]
        self.assertFalse(concepts.compute_patch_heatmap(encoder, None, image_bytes((32, 32)))["available"])

    def test_subpixel_2_produces_48x48_grid(self):
        with torch.inference_mode():
            encoder = FakeFusion()
            head = nn.Linear(DIM, 2, bias=False)
            head.weight[0].copy_(torch.linspace(-1., 1., DIM))
            result = concepts.compute_patch_heatmap(
                encoder, head, image_bytes((384, 384)), subpixel=2
            )
            self.assertTrue(result["available"])
            self.assertEqual((result["grid_rows"], result["grid_cols"]), (48, 48))
            self.assertEqual(len(result["combined"]), 48 * 48)
            self.assertEqual(len(result["dino"]), 48 * 48)
            self.assertEqual(len(result["siglip"]), 48 * 48)
            self.assertAlmostEqual(result["dino_share"] + result["siglip_share"], 1.0, places=6)
            json.dumps(result, allow_nan=False)

    def test_subpixel_import_and_rank_share_one_unshifted_rating(self):
        encoder = FakeFusion()
        pixels = torch.arange(384.).expand(2, 3, 384, 384)
        encoder.prepare = lambda image: pixels
        base = torch.zeros(1, DIM)
        base[0, 2] = 1.
        head = TwoHeadRegressorEnsemble(DIM, (8,), meta_widths=(4,)).eval()
        head.image_rating = nn.Linear(DIM, 4, bias=False)
        with torch.no_grad():
            head.image_rating.weight.zero_()
            head.image_rating.weight[:, :4] = torch.eye(4)
        classified, used = [], []
        head.image_rating.register_forward_hook(lambda _, args, out: classified.append(args[0]))
        head.members[0].rating.register_forward_hook(lambda _, args, out: used.extend(args[0].tolist()))
        for axis, rating in (("import", None), ("rank", None), ("import", "general"), ("rank", "unknown")):
            with self.subTest(axis=axis, rating=rating), torch.inference_mode():
                classified.clear()
                used.clear()
                with patch.object(encoder, "encode", create=True, return_value=base) as encode:
                    result = concepts.compute_patch_heatmap(
                        encoder, head, image_bytes((32, 32)), head_kind=axis, rating=rating, subpixel=2,
                    )
                self.assertTrue(result["available"])
                if rating is None:
                    encode.assert_called_once()
                    torch.testing.assert_close(encode.call_args.args[0], pixels.unsqueeze(0))
                    self.assertEqual(len(classified), 1)
                    torch.testing.assert_close(classified[0], base)
                else:
                    encode.assert_not_called()
                    self.assertFalse(classified)
                self.assertEqual(used, [2 if rating is None else RATINGS.index(rating)] * 4)

    def test_v07_subpixel_maps_without_score_head(self):
        encoder = FakeFusion()
        head = TwoHeadRegressorEnsemble(DIM, (8,), member_count=1, xy_dim=0, meta_widths=()).eval()
        with torch.no_grad():
            head.members[0].import_residual.weight.zero_()
            head.members[0].meta_head[-1].weight.zero_()
            head.members[0].meta_head[-1].weight[0, 0] = 1.
        for axis in ("import", "rank"):
            with self.subTest(axis=axis), torch.inference_mode(), patch("concepts.import_features", side_effect=AssertionError):
                result = concepts.compute_patch_heatmap(
                    encoder, head, image_bytes((32, 32)), head_kind=axis, subpixel=2,
                )
                self.assertTrue(result["available"], result["problem"])
                self.assertEqual((result["grid_rows"], result["grid_cols"]), (48, 48))
                self.assertEqual(len(result["combined"]), 48 * 48)
                self.assertTrue(any(result["combined"]))
                json.dumps(result, allow_nan=False)

    def test_two_head_rank_heatmap_differs_from_import_and_rejects_single_head(self):
        encoder = FakeFusion()
        data = image_bytes((32, 32))
        xy_head = nn.Linear(DIM, 2, bias=False)
        torch.manual_seed(7)
        two_head = TwoHeadRegressorEnsemble(DIM, widths=(8,), meta_widths=(8,), member_count=1).eval()
        imp = concepts.compute_patch_heatmap(encoder, two_head, data, head_kind="import", xy_head=xy_head, subpixel=2)
        rk = concepts.compute_patch_heatmap(encoder, two_head, data, head_kind="rank", xy_head=xy_head, subpixel=2)
        self.assertTrue(rk["available"])
        self.assertEqual(rk["head"], "rank")
        self.assertEqual((rk["grid_rows"], rk["grid_cols"]), (48, 48))
        self.assertEqual(len(rk["combined"]), 48 * 48)
        self.assertNotEqual(imp["combined"], rk["combined"])
        json.dumps(rk, allow_nan=False)

        single_head = ImportRegressorEnsemble(DIM, widths=(8,)).eval()
        with self.assertRaises(ValueError):
            concepts.compute_patch_heatmap(encoder, single_head, data, head_kind="rank", xy_head=xy_head)


if __name__ == "__main__":
    unittest.main()
