import csv
import fcntl
import hashlib
import json
import math
import sys
import unittest
import weakref
from contextlib import redirect_stdout
from io import StringIO
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

# Also support running this file as python.test_import_regressor from the project root.
if __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import arena_data
import cli
from arena_data import ArenaItem, ArenaMatch, recompute_arena_ratings, write_arena_items, write_arena_matches
from import_model import (
    KIND, RATINGS, ImportImage, build_image_rating, image_rating_model, import_inputs, import_scores,
    load_import_model, load_import_regressor, write_report,
)
from import_regressor import (
    ELO_LOGIT_SCALE,
    IMPORT_REGRESSOR_ARCH,
    MIN_REGRESSOR_EPOCHS,
    REGRESSOR_PATIENCE,
    TWO_HEAD_REGRESSOR_ARCH,
    ImportRegressorEnsemble,
    TwoHeadRegressorEnsemble,
    _calibration_split,
    _fit_regressor_ensemble_batched,
    _regressor_predictions,
    _two_head_validation_metric,
    arena_sample_weights,
    choose_regression_threshold,
    fit_regressor_ensemble,
    fit_regressor_member,
    fit_two_head_ensemble,
    fit_two_head_member,
    kendall_tau_b,
    pairwise_bt_loss,
    pairwise_match_accuracy,
    rank_import_correlation,
    regression_metrics,
    spearman_rank_correlation,
    suppress_unplayed_group_clones,
    train_import_regressor,
    training_pairs,
    write_regression_report,
)
from import_training import recompute_arena_files, train_import
from model import BACKBONES, denormalize, linear_head


def setUpModule():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    unittest.addModuleCleanup(torch.set_num_threads, threads)


def match(left, right, outcome, undone=False):
    return SimpleNamespace(left_md5=left, right_md5=right, outcome=outcome, undone=undone)


class ImportRegressorTest(unittest.TestCase):
    def test_pure_two_head_fit_and_attribution(self):
        torch.manual_seed(211)
        embeddings = torch.randn(10, 1792)
        ratings = torch.arange(10) % len(RATINGS)
        labels = torch.arange(10) % 2
        pairs = (torch.arange(0, 10, 2), torch.arange(1, 10, 2), torch.ones(5))
        model, epochs = fit_two_head_ensemble(
            embeddings, ratings, torch.zeros(10), 1792, widths=(16, 8), member_count=2, xy_dim=0,
            epochs=2, batch_size=4, pair_indices=pairs, binary_labels=labels,
        )
        self.assertEqual(epochs, [2, 2])
        self.assertEqual((model.xy_dim, model.has_xy, model.has_rank), (0, False, True))
        member = model.members[0]
        self.assertEqual(member.trunk[1].in_features, 1801)
        self.assertEqual(member.meta_head[1].in_features, 6)
        codes = torch.nn.functional.one_hot(ratings, len(RATINGS)).float()
        h = member.trunk(torch.cat((embeddings, codes, member.rating(ratings)), dim=1))
        rank = member.rank_head(h)
        expected = member.meta_head(torch.cat((rank, codes), dim=1)) + member.import_residual(h)
        imp, actual_rank = member.forward_logits(embeddings, ratings)
        self.assertTrue(torch.equal(imp, expected))
        self.assertTrue(torch.equal(actual_rank, rank))

        # Isolate the path through Rank so the residual cannot mask an accidental detach.
        with torch.no_grad():
            for m in model.members:
                m.import_residual.weight.zero_()
        embeddings.requires_grad_()
        model.zero_grad(set_to_none=True)
        model(embeddings, ratings).sum().backward()
        self.assertIsNone(member.rank_head.weight.grad)
        self.assertEqual(embeddings.grad.count_nonzero(), 0)
        model(embeddings, ratings, detach_rank=False).sum().backward()
        for grad in (member.rank_head.weight.grad, embeddings.grad):
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(grad.abs().sum(), 0)
        with self.assertRaisesRegex(ValueError, "xy_dim"):
            TwoHeadRegressorEnsemble(1792, xy_dim=1)

    def test_v06_load_without_xy_metadata_preserves_logits_and_keys(self):
        torch.manual_seed(77)
        encoder = SimpleNamespace(spec=BACKBONES["fusion-v03"], backbone="fusion-v03", image_size=384,
                                  device="cpu", signature="fixture")
        xy = linear_head(1792).eval()
        ensemble = TwoHeadRegressorEnsemble(1792, (12, 8)).eval()
        saved = {
            "kind": KIND, "import_architecture": TWO_HEAD_REGRESSOR_ARCH, "hidden_widths": [12, 8],
            "model": ensemble.state_dict(), "score_model": {
                "head": xy.state_dict(), "encoder": encoder.signature, "blocks": [12], "axes": {},
            },
        }
        loaded = load_import_model(saved, encoder)
        self.assertEqual((loaded.xy_dim, loaded.has_xy, loaded.has_rank), (2, True, True))
        self.assertEqual(loaded.regressor.state_dict().keys(), saved["model"].keys())
        embeddings = torch.randn(5, 1792)
        ratings = torch.arange(5)
        inputs = torch.cat((embeddings, xy(embeddings) * 2 - 1), dim=1)
        member = ensemble.members[0]
        codes = torch.eye(5)
        h = member.trunk(torch.cat((inputs, codes, member.rating(ratings)), dim=1))
        rank = member.rank_head(h)
        meta = member.meta_head(torch.cat((inputs[:, -2:], rank, codes), dim=1))
        imp = meta + member.import_residual(h)
        self.assertTrue(torch.equal(loaded(embeddings, ratings), denormalize(imp.sigmoid()).flatten()))
        self.assertTrue(torch.equal(loaded.rank_scores(embeddings, ratings), denormalize(rank.sigmoid()).flatten()))

    def test_fixed_epoch_calibration_holds_out_whole_groups_and_counts_only_labels(self):
        groups = [[i, i + 1] for i in range(0, 100, 2)]
        labels = torch.tensor([0, 1] * 5 + [-1] * 90)
        train, valid = _calibration_split(groups, labels, 42)
        self.assertIn(valid, groups[:5])
        self.assertCountEqual(train + valid, range(100))
        self.assertEqual(int((labels[train] >= 0).sum()), 8)
        self.assertIsNone(_calibration_split(groups, torch.tensor([1] + [0] * 99), 42))

    def test_ensemble_scores_ratings_and_uncertainty(self):
        torch.manual_seed(32)
        model = ImportRegressorEnsemble(6, (16, 8), 3, dropout=.2).eval()
        inputs = torch.randn(12, 8)
        unknown = torch.full((12,), len(RATINGS) - 1)
        torch.testing.assert_close(model(inputs), model(inputs, unknown))
        model.image_rating = torch.nn.Linear(6, 4)
        codes = model.image_rating(inputs[:, :-2]).argmax(1)
        members = torch.stack([member(inputs, codes) for member in model.members])
        self.assertEqual(members.shape, (3, 12, 1))
        scores = model(inputs)
        self.assertEqual(scores.shape, (12, 1))
        self.assertTrue(((scores > -10) & (scores < 10)).all())
        normalized = model.normalized_scores(inputs)
        self.assertTrue(((normalized >= 0) & (normalized <= 1)).all())
        torch.testing.assert_close(normalized, members.mean(0))
        torch.testing.assert_close(scores, denormalize(normalized))
        torch.testing.assert_close(scores, model(inputs, codes))
        torch.testing.assert_close(model.member_std(inputs), denormalize(members).std(0, unbiased=False))
        self.assertFalse(torch.equal(scores, model(inputs, unknown)))
        single = ImportRegressorEnsemble(6, (4,), 1).eval()
        torch.testing.assert_close(single.member_std(inputs), torch.zeros(12, 1))
        self.assertFalse(model.members[0].head[0].elementwise_affine)
        self.assertEqual(model.members[0].head[1].in_features, 8 + len(RATINGS) + 4)

    def test_batched_predictions_share_member_outputs_for_score_and_std(self):
        torch.manual_seed(32)
        model = ImportRegressorEnsemble(6, (8,), 3).eval()
        inputs = torch.randn(513, 8)
        codes = torch.arange(len(inputs)) % len(RATINGS)
        expected = import_scores(model, inputs, "cpu", codes)
        expected_std = model.member_std(inputs, codes).flatten()
        for tags in (None, codes.roll(1)):
            with (self.subTest(visual=tags is not None),
                  patch.object(model, "member_scores", wraps=model.member_scores) as members):
                scores, tag_scores, std = _regressor_predictions(model, inputs, codes, "cpu", tags)
                self.assertEqual(members.call_count, 3 if tags is None else 6)
            torch.testing.assert_close(scores, expected)
            torch.testing.assert_close(std, expected_std)
            expected_tag = expected if tags is None else import_scores(model, inputs, "cpu", tags)
            torch.testing.assert_close(tag_scores, expected_tag)

    def test_played_and_unplayed_weights(self):
        counts = torch.tensor([-1, 0, 1, 10])
        expected = torch.tensor([1., 1., 4 + 2 * math.log(2), 4 + 2 * math.log(11)], dtype=torch.float64)
        torch.testing.assert_close(arena_sample_weights(counts), expected)
        torch.testing.assert_close(arena_sample_weights(counts, alpha=2., played_weight=4., unplayed_weight=1.),
                                   expected)
        torch.testing.assert_close(arena_sample_weights(counts, alpha=0., played_weight=3., unplayed_weight=.5),
                                   torch.tensor([.5, .5, 3., 3.], dtype=torch.float64))

    def test_suppress_unplayed_group_clones(self):
        for matches, suppressed in (
            ([0, 3, 0, 0], [0, 2, 3]),
            ([2, 0, 0, 5], [1, 2]),
            ([0, 0, 0, 0], []),
        ):
            with self.subTest(matches=matches):
                counts = torch.tensor(matches)
                weights = arena_sample_weights(counts, unplayed_weight=.25)
                expected = weights.clone()
                expected[suppressed] = 0.
                actual = suppress_unplayed_group_clones(weights, counts[:, None], [range(4)])
                torch.testing.assert_close(actual, expected)
                torch.testing.assert_close(weights, arena_sample_weights(counts, unplayed_weight=.25))

    def test_large_weights_normalize_before_float32_conversion(self):
        data = torch.randn(4, 5), torch.zeros(4, dtype=torch.long), torch.arange(4.)

        def fit(weights):
            model, _ = fit_regressor_member(data, 3, (4,), 2, 42, "cpu", .002, None, weights=weights)
            return model.state_dict()

        counts = torch.tensor([1, 1, 0, 0])
        huge = arena_sample_weights(counts, alpha=0, played_weight=1e308, unplayed_weight=5e307)
        torch.testing.assert_close(fit(huge), fit(torch.tensor([2., 2., 1., 1.])), rtol=0, atol=0)
        for value in (float("inf"), float("nan")):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "конечными"):
                fit(torch.tensor([value, 1., 1., 1.]))
        with self.assertRaisesRegex(ValueError, "Суммарный вес"):
            fit(torch.zeros(4))

    def test_empty_pairs_have_zero_loss_and_gradient(self):
        scores = torch.tensor([.75, .25], requires_grad=True)
        empty = torch.empty(0, dtype=torch.long)
        loss = pairwise_bt_loss(scores, empty, empty, torch.empty(0), elo_half_span=400)
        self.assertEqual(loss.item(), 0.)
        loss.backward()
        torch.testing.assert_close(scores.grad, torch.zeros_like(scores))

    def test_pair_only_fit_with_zero_played_weight(self):
        data = torch.randn(2, 5), torch.zeros(2, dtype=torch.long), torch.zeros(2)
        weights = arena_sample_weights(torch.ones(2), alpha=0., played_weight=0.)
        pairs = torch.tensor([0]), torch.tensor([1]), torch.ones(1)
        member, _ = fit_regressor_member(data, 3, (4,), 1, 42, "cpu", .002, None,
                                         weights=weights, pair_indices=pairs)
        self.assertTrue(torch.isfinite(member(*data[:2])).all())

    def test_pairwise_gradients(self):
        left, right = torch.tensor([0]), torch.tensor([1])
        scores = torch.tensor([[.75], [.25]], requires_grad=True)
        loss = pairwise_bt_loss(scores, left, right, torch.ones(1), elo_half_span=400)
        self.assertAlmostEqual(float(loss.detach()), math.log1p(math.exp(-400 / ELO_LOGIT_SCALE)), places=6)
        loss.backward()
        self.assertLess(scores.grad[0], 0)
        self.assertGreater(scores.grad[1], 0)
        reverse = pairwise_bt_loss(scores, left, right, torch.zeros(1), elo_half_span=400)
        self.assertLess(loss, reverse)

    def test_tail_batches_receive_proportional_pairs_at_uniform_scale(self):
        n = 544
        data = torch.randn(n, 6), torch.zeros(n, dtype=torch.long), torch.zeros(n)
        pairs = torch.arange(34), torch.arange(34) + 1, torch.ones(34)
        original = torch.nn.functional.binary_cross_entropy_with_logits

        def observe(logits, targets, **kwargs):
            counts.append(logits.shape[-1])
            loss = original(logits, targets, **kwargs)
            # Every batch uses the same epoch-level pair ratio scale without tail amplification.
            loss.register_hook(lambda grad: gradients.append(grad.reshape(members, -1).sum(1)))
            return loss

        expected_weight = 0.25 * (34 / n)
        for members in (1, 3):
            counts, gradients = [], []
            with (self.subTest(members=members),
                  patch("import_regressor.F.binary_cross_entropy_with_logits", side_effect=observe)):
                fit_regressor_ensemble(*data, 4, (8,), epochs=1, member_count=members, batch_size=512,
                                       pair_indices=pairs, pairwise_weight=.25)
                self.assertEqual(counts, [32, 2])
                torch.testing.assert_close(torch.stack(gradients), torch.full((2, members), expected_weight))

    def test_auxiliary_labels_mask_missing_rows_and_only_change_training(self):
        inputs = torch.randn(12, 6, generator=torch.Generator().manual_seed(7))
        data = inputs, torch.arange(12) % 4, torch.linspace(-3., 3., 12)
        labels = torch.tensor([1., 0., -1.] + [-1.] * 9)

        def fit(members, weight, labels):
            model, _ = fit_regressor_ensemble(
                *data, 4, (8,), epochs=3, member_count=members, batch_size=4, dropout=0.,
                binary_labels=labels, binary_aux_weight=weight,
            )
            return model.state_dict()

        for members in (1, 2):
            with self.subTest(members=members):
                baseline = fit(members, 0., labels)
                joint = fit(members, .15, labels)
                self.assertEqual(joint.keys(), baseline.keys())
                ImportRegressorEnsemble(4, (8,), members).load_state_dict(joint, strict=True)
                torch.testing.assert_close(fit(members, .15, None), baseline, rtol=0, atol=0)
                torch.testing.assert_close(fit(members, .15, torch.full_like(labels, -1)), baseline, rtol=0, atol=0)
                missing = labels.masked_fill(labels < 0, float("nan"))
                torch.testing.assert_close(fit(members, .15, missing), joint, rtol=0, atol=0)
                flipped = fit(members, .15, torch.where(labels < 0, labels, 1 - labels))
                for i in range(members):
                    key = f"members.{i}.head.1.weight"
                    self.assertFalse(torch.equal(joint[key], baseline[key]))
                    self.assertFalse(torch.equal(joint[key], flipped[key]))

    def test_fits_nonlinear_scores_with_and_without_matches(self):
        rng = torch.Generator().manual_seed(77)
        inputs = torch.randn(256, 10, generator=rng)
        ratings = torch.randint(4, (256,), generator=rng)
        targets = 7 * torch.tanh(.8 * inputs[:, 0] - .45 * inputs[:, 1] + .3 * inputs[:, 2].square() - .2)
        left, right = torch.randint(192, (2, 1000), generator=rng)
        pairs = left, right, (targets[left] > targets[right]).float()
        for weight in (0., .5):
            with self.subTest(pairwise_weight=weight):
                model, epochs = fit_regressor_ensemble(
                    inputs[:192], ratings[:192], targets[:192], 8, (48, 24), 40, 42, "cpu", .005,
                    member_count=2, dropout=0, batch_size=64, pair_indices=pairs, pairwise_weight=weight,
                    elo_half_span=450, weights=arena_sample_weights(torch.arange(192) % 10),
                )
                self.assertEqual(epochs, [40, 40])
                self.assertFalse(model.training)
                for member in model.members:
                    torch.testing.assert_close(member.rating.weight[-1], torch.zeros(4))
                self.assertFalse(torch.equal(model.members[0].head[1].weight, model.members[1].head[1].weight))
                metrics = regression_metrics(model(inputs[192:], ratings[192:]), targets[192:])
                self.assertGreater(metrics["spearman"], .9)
                self.assertLess(metrics["mae"], 1.5)

    def test_adaptive_patience_and_fixed_epochs(self):
        inputs = torch.randn(10, 5)
        data = inputs, torch.zeros(10, dtype=torch.long), torch.zeros(10)
        with patch("import_regressor.REPORT_TRAINING_LOSS", True), redirect_stdout(StringIO()) as log:
            _, best = fit_regressor_member(data, 3, (4,), None, 42, "cpu", 0., "Подбор", validation=data)
            _, fixed = fit_regressor_member(data, 3, (4,), 2, 42, "cpu", 0., "Обучение", validation=data)
        self.assertEqual(best, MIN_REGRESSOR_EPOCHS)
        self.assertEqual(fixed, 2)
        self.assertEqual(log.getvalue().count("MONLEARNER_LOSS\t"), MIN_REGRESSOR_EPOCHS + REGRESSOR_PATIENCE + 2)
        last = json.loads(log.getvalue().splitlines()[-1].split("\t")[1])
        self.assertEqual(last[:3], ["Обучение", "Smooth L1", 2])
        self.assertEqual(last[-1], 2)

    def test_batched_auxiliary_tuning_uses_only_inner_training_labels(self):
        inputs = torch.arange(10.).unsqueeze(1).repeat(1, 5)
        labels = torch.arange(10) % 2
        groups = [[i, i + 1] for i in range(0, 10, 2)]
        with (patch("import_regressor._fit_regressor_ensemble_batched", wraps=_fit_regressor_ensemble_batched) as fit,
              patch("import_regressor.F.one_hot", wraps=torch.nn.functional.one_hot) as one_hot,
              patch("import_regressor.MIN_REGRESSOR_EPOCHS", 1), patch("import_regressor.DEFAULT_REGRESSOR_EPOCHS", 2)):
            _, epochs = fit_regressor_ensemble(
                inputs, torch.zeros(10, dtype=torch.long), inputs[:, 0], 3, (4,), member_count=2,
                lr=0., groups=groups, binary_labels=labels, binary_aux_weight=.15,
            )
        self.assertEqual(epochs, [1, 1])
        # One encoding per partition, independent of the number of epochs.
        self.assertEqual([len(call.args[0]) for call in one_hot.call_args_list], [8, 2, 10])
        tune, refit = fit.call_args_list
        ids = tune.args[0][0][:, 0].long()
        held_out = tune.kwargs["validation"][0][:, 0].long().tolist()
        self.assertEqual(set(ids.tolist()), set(range(10)) - set(held_out))
        torch.testing.assert_close(tune.kwargs["binary_labels"], labels[ids])
        torch.testing.assert_close(refit.kwargs["binary_labels"], labels)

    def test_adaptive_split_remaps_pairs_before_full_refit(self):
        inputs = torch.arange(10.).unsqueeze(1).repeat(1, 5)
        groups = [[i, i + 1] for i in range(0, 10, 2)]
        left, right = torch.triu_indices(10, 10, offset=1)
        pairs = left, right, torch.zeros_like(left, dtype=torch.float32)
        with patch("import_regressor.fit_regressor_member", wraps=fit_regressor_member) as fit:
            _, epochs = fit_regressor_ensemble(
                inputs, torch.zeros(10, dtype=torch.long), inputs[:, 0], 3, (4,), epochs=None,
                lr=0., member_count=1, groups=groups, pair_indices=pairs, weights=torch.arange(1., 11.),
                binary_labels=torch.arange(10) % 2, binary_aux_weight=.15,
            )
        self.assertEqual(epochs, [MIN_REGRESSOR_EPOCHS])
        tune, refit = fit.call_args_list
        valid_ids = tune.kwargs["validation"][0][:, 0].long().tolist()
        self.assertIn(valid_ids, groups)
        self.assertEqual(refit.kwargs["epochs"], MIN_REGRESSOR_EPOCHS)
        for call, expected in ((tune, set(range(10)) - set(valid_ids)), (refit, set(range(10)))):
            ids = call.args[0][0][:, 0].long()
            self.assertEqual(set(ids.tolist()), expected)
            torch.testing.assert_close(call.kwargs["weights"], ids.float() + 1)
            torch.testing.assert_close(call.kwargs["binary_labels"], ids % 2)
            a, b, _ = call.kwargs["pair_indices"]
            self.assertCountEqual(zip(ids[a].tolist(), ids[b].tolist(), strict=True), combinations(sorted(expected), 2))


class RegressionMetricsTest(unittest.TestCase):
    def test_error_distribution_uncertainty_and_slices(self):
        scores = torch.tensor([-4., -2., -1., 1., 2., 4.])
        targets = torch.tensor([-2., -3., 0., 1., -1., 8.])
        result = regression_metrics(
            scores[:, None], targets, member_stds=torch.tensor([2., 1., 1., 0., 3., 4.]),
            matches_counts=torch.tensor([1, 0, 0, 2, 0, 0]),
            binary_labels=torch.tensor([0, 1, 0, 1, 0, 1]), threshold=0., band=[-1., 1.],
            ratings=torch.tensor([0, 0, 1, 1, 2, 3]),
            xy=torch.tensor([[1, 1], [0, 1], [1, 0], [1, 2], [-1, 1], [-1, -1]]),
        )
        for key, expected in {
            "images": 6, "mae": 11 / 6, "rmse": math.sqrt(31 / 6), "median_ae": 1.5, "p90_ae": 3.5,
            "r2": 1 - 31 / 77.5, "bias": -.5, "score_std": math.sqrt(7), "target_std": math.sqrt(77.5 / 6),
            "mean_member_std": 11 / 6, "error_uncertainty_corr": 1, "compared_images": 2, "compared_bias": -1.,
            "specificity": 2 / 3, "positive_rate": .5, "f1": 2 / 3, "uncertain_count": 2, "uncertain_share": 1 / 3,
            "auto_precision": .5, "auto_recall": .5, "auto_error_rate": .5,
            "auto_recall_total": 1 / 3, "auto_coverage": 2 / 3,
        }.items():
            with self.subTest(key=key):
                self.assertAlmostEqual(result[key], expected)
        self.assertEqual(set(result["by_rating"]), set(RATINGS[:-1]))
        self.assertEqual(result["by_rating"]["general"], {
            "images": 2, "mae": 1.5, "roc_auc": 1., "balanced_accuracy": .5, "precision": 0., "recall": 0.,
        })
        self.assertIsNone(result["by_rating"]["questionable"]["roc_auc"])
        self.assertEqual(result["positive_xy"], {
            "images": 2, "mae": 1., "roc_auc": 1., "balanced_accuracy": 1., "precision": 1., "recall": 1.,
        })
        json.dumps(result, allow_nan=False)

    def test_ranking_ties_and_unknown_labels(self):
        # Ten certain hits followed by a tie across all three review budgets.
        scores = torch.tensor([3.] + [2.] * 10 + [1.] * 100)
        labels = torch.tensor([-1] + [1] * 10 + [0] * 80 + [1] * 20)
        for order in (torch.arange(len(scores)), torch.arange(len(scores) - 1, -1, -1)):
            metrics = regression_metrics(scores[order], scores[order], binary_labels=labels[order],
                                         threshold=2., band=[1., 2.])
            self.assertAlmostEqual(metrics["positive_rate"], 10 / 110)
            self.assertEqual(metrics["uncertain_count"], 110)
            self.assertEqual(metrics["uncertain_share"], 1.)
            self.assertEqual(metrics["auto_coverage"], 0.)
            self.assertEqual(metrics["auto_recall_total"], 0.)
            for key in ("auto_precision", "auto_recall", "auto_error_rate"):
                self.assertIsNone(metrics[key])
            for k in (20, 50, 100):
                hits = 10 + (k - 10) * .2
                self.assertAlmostEqual(metrics["precision_at_k"][str(k)], hits / k)
                self.assertAlmostEqual(metrics["recall_at_k"][str(k)], hits / 30)

    def test_r2_is_undefined_for_constant_and_nearly_constant_float64_targets(self):
        targets = torch.full((3,), 0.1, dtype=torch.float64)
        scores = torch.zeros_like(targets)
        self.assertIsNone(regression_metrics(scores, targets)["r2"])
        targets[0] += 1e-8
        self.assertIsNone(regression_metrics(scores, targets)["r2"])

    def test_degenerate_slices_and_unlabelled_regression_stay_json_safe(self):
        for n in (0, 1, 3):
            scores = torch.ones(n)
            metrics = regression_metrics(scores, scores, member_stds=scores, matches_counts=torch.zeros(n),
                                         ratings=["explicit"] * n, xy=torch.zeros(n, 2),
                                         binary_labels=torch.full((n,), -1), threshold=0.)
            self.assertIsNone(metrics["r2"])
            self.assertIsNone(metrics["error_uncertainty_corr"])
            self.assertEqual(metrics["compared_images"], 0)
            self.assertEqual(metrics["positive_xy"]["images"], 0)
            self.assertIsNone(metrics["positive_xy"]["mae"])
            if n:
                self.assertEqual(metrics["score_std"], 0.)
                self.assertEqual(metrics["by_rating"]["explicit"]["images"], n)
                self.assertIsNone(metrics["by_rating"]["explicit"]["precision"])
            json.dumps(metrics, allow_nan=False)

    def test_ranks_and_ties(self):
        x = torch.tensor([1, 1, 2, 3])
        y = torch.tensor([1, 2, 2, 3])
        for measure in (spearman_rank_correlation, kendall_tau_b):
            self.assertAlmostEqual(measure(x, x), 1)
            self.assertAlmostEqual(measure(x, -x), -1)
            self.assertIsNone(measure(x, torch.ones_like(x)))
            self.assertIsNone(measure(x[:0], y[:0]))
        self.assertAlmostEqual(spearman_rank_correlation(x[:, None], y), 5 / 6)
        self.assertAlmostEqual(kendall_tau_b(x, y), 4 / 5)

    def test_kendall_matches_direct_pair_counts(self):
        rng = torch.Generator().manual_seed(77)
        for n in (5, 12, 30, 80):
            x, y = torch.randint(5, (2, n), generator=rng)
            pairs = list(combinations(range(n), 2))
            dx = [(int(x[i]) - int(x[j])) for i, j in pairs]
            dy = [(int(y[i]) - int(y[j])) for i, j in pairs]
            numerator = sum((a * b > 0) - (a * b < 0) for a, b in zip(dx, dy, strict=True))
            scale = math.sqrt(sum(a != 0 for a in dx) * sum(b != 0 for b in dy))
            self.assertAlmostEqual(kendall_tau_b(x, y), numerator / scale)

    def test_rank_metrics_on_5000_items(self):
        x = torch.arange(5000)
        y = torch.randperm(5000, generator=torch.Generator().manual_seed(3))
        start = perf_counter()
        for measure in (spearman_rank_correlation, kendall_tau_b):
            self.assertTrue(math.isfinite(measure(x, y)))
        self.assertLess(perf_counter() - start, .2)

    def test_pairwise_accuracy_excludes_unknown_undone_and_drawn_matches(self):
        matches = [
            match("a", "b", "right"), match("c", "a", "left"), match("a", "c", "left"),
            match("c", "b", "right"), match("a", "b", "left", True), match("a", "b", "draw"),
            match("c", "d", "left"),
        ]
        self.assertEqual(pairwise_match_accuracy({"a": -3., "b": 2., "c": 2.}, matches),
                         {"matches": 4, "accuracy": .5, "correct": 2, "ties": 1,
                          "severe_inversions": 1, "severe_inversion_rate": .25})
        self.assertIsNone(pairwise_match_accuracy({}, matches)["accuracy"])
        _, _, outcomes = training_pairs([SimpleNamespace(md5=key) for key in "abc"], matches)
        self.assertEqual(outcomes.tolist(), [0., 1., 1., 0., .5])

    def test_pairwise_accuracy_rejects_nonfinite_predictions(self):
        for value in (float("nan"), float("inf"), -float("inf")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                pairwise_match_accuracy({"a": value, "b": 1.}, [match("a", "b", "right")])

    def test_signed_threshold_uncertainty_and_missing_labels(self):
        scores = torch.tensor([-9., -6., -6., -5., 1., 9.])
        labels = torch.tensor([0, 0, 1, 1, 1, -1])
        threshold, band = choose_regression_threshold(scores, labels)
        self.assertEqual(threshold, -5.5)
        self.assertEqual(band, [-6., -5.5])
        metrics = regression_metrics(scores, scores + 1, matches_counts=torch.tensor([1, 2, 0, 0, 0, 0]),
                                     binary_labels=labels, threshold=threshold)
        self.assertEqual((metrics["images"], metrics["mae"], metrics["rmse"]), (6, 1, 1))
        self.assertEqual((metrics["compared_images"], metrics["compared_mae"], metrics["compared_spearman"]), (2, 1, 1))
        self.assertAlmostEqual(metrics["roc_auc"], 11 / 12)
        self.assertAlmostEqual(metrics["average_precision"], (2 + 3 / 4) / 3)
        self.assertAlmostEqual(metrics["balanced_accuracy"], 5 / 6)
        self.assertEqual([metrics[key] for key in ("tp", "fp", "tn", "fn")], [2, 0, 2, 1])
        self.assertEqual((metrics["precision"], metrics["recall"], metrics["accuracy"]), (1, 2 / 3, .8))
        for single in (-1, 0, 1):
            missing = torch.full_like(labels, single)
            self.assertEqual(choose_regression_threshold(scores, missing), (0., None))
            self.assertNotIn("roc_auc", regression_metrics(scores, scores, binary_labels=missing))


class ArenaTrainingTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.args = SimpleNamespace(
            output=self.root / "import.pt", report=self.root / "report.csv", arena_dir=self.root,
            hidden_widths=(12, 8), ensemble_size=2, epochs=3, lr=.002, seed=4, batch_size=4, dropout=.1,
            pairwise_weight=.25, match_weight_alpha=.5, xy_checkpoint_sha256="xy-test",
            rating_checkpoint=self.root / "rating.pt",
        )
        self.encoder = SimpleNamespace(device=torch.device("cpu"), signature="test", spec=SimpleNamespace(token_dim=6))
        torch.manual_seed(9)
        torch.save({
            "kind": "monbooru-image-rating-v1", "encoder_signature": "test", "feature_dim": 6,
            "classes": RATINGS[:-1], "widths": [4], "model": build_image_rating([4], 6).state_dict(),
        }, self.args.rating_checkpoint)
        self.features = torch.randn(16, 8)
        self.features[:, 0] = torch.arange(len(self.features))

    def inputs(self, args, rows, encoder, score_model, source, *, use_oof_xy=False):
        self.assertFalse(use_oof_xy)
        return rows, self.features[[row.image_id for row in rows]], torch.zeros(len(rows), 2)

    def test_standalone_cli_checkpoint_report_and_reload(self):
        encoder = SimpleNamespace(spec=BACKBONES["fusion-v03"], backbone="fusion-v03", image_size=384,
                                  device=torch.device("cpu"), signature="fusion-test")
        items = [ArenaItem(f"{i:032x}", i, "default", f"{i:064x}", rating=RATINGS[i % 4], label=i % 2)
                 for i in range(1, 13)]
        matches = [ArenaMatch(str(i), "", a.md5, b.md5, a.image_id, b.image_id, "default", "default", "left")
                   for i, (a, b) in enumerate(combinations(items, 2))]
        write_arena_items(self.root / "arena-items.csv", items)
        write_arena_matches(self.root / "arena-matches.csv", matches)
        arena_data.write_arena_validation(self.root / "arena-validation.json", [(x.md5, "") for x in items[-2:]])
        vectors = {item.md5: torch.randn(1792) for item in items}
        embeddings = torch.stack(list(vectors.values()))
        torch.save({
            "kind": "monbooru-image-rating-v1", "encoder_signature": encoder.signature, "feature_dim": 1792,
            "classes": RATINGS[:-1], "widths": [4], "model": build_image_rating([4], 1792).state_dict(),
        }, self.args.rating_checkpoint)
        flags = ["train-import", "--offline", "--arena-dir", str(self.root), "--cache", str(self.root),
                 "--output", str(self.args.output), "--report", str(self.args.report), "--epochs", "1",
                 "--device", "cpu", "--recompute-arena", "none"]
        for visual in (False, True):
            extra = (["--checkpoint", str(self.root / "missing.pt"), "--no-xy", "--hidden-widths", "16", "8",
                      "--rating-checkpoint", str(self.args.rating_checkpoint), "--no-oof"] if visual else [])
            args = cli.make_parser().parse_args(flags + extra)
            if not visual:
                self.assertIsNone(args.checkpoint)
            with (self.subTest(visual=visual), patch("cli.make_encoder", return_value=encoder) as make,
                  patch("cli.DEFAULT_RATING_CHECKPOINT", self.root / "absent.pt"),
                  patch("import_model.collect_fusion_embeddings", return_value=vectors),
                  patch("import_model.load_head", side_effect=AssertionError("unexpected X/Y")),
                  redirect_stdout(StringIO()) as log):
                cli.run_import_command(args, {}, "")
                self.assertEqual(make.call_args.args[:2], ("fusion-v03", 384))
                saved = torch.load(self.args.output, map_location="cpu", weights_only=True)
                expected = {
                    "kind": KIND, "architecture": TWO_HEAD_REGRESSOR_ARCH, "import_architecture": TWO_HEAD_REGRESSOR_ARCH,
                    "architecture_version": "0.7", "xy_dim": 0, "has_xy": False, "has_rank": True,
                    "score_model": None, "xy_checkpoint_sha256": None, "xy_training_samples": 0,
                    "encoder": encoder.signature, "backbone": "fusion-v03", "image_size": 384, "blocks": [12],
                    "feature_dim": 1792, "hidden_widths": [16, 8] if visual else [256, 256],
                    "validation_images": 2, "rating_mode": "visual" if visual else "gallery_only",
                }
                self.assertEqual({key: saved[key] for key in expected}, expected)
                self.assertNotIn("X>0,Y>0", log.getvalue())
                for stats in saved["metrics"].values():
                    if stats is not None:
                        self.assertNotIn("positive_xy", stats)
                if not visual:
                    self.assertEqual(len(saved["oof_rank_predictions"]), 10)
                    self.assertEqual(saved["evaluation"]["oof_folds"], 5)
                with self.args.report.open(newline="") as stream:
                    rows = {r["md5"]: r for r in csv.DictReader(stream)}
                self.assertTrue(all((r["x"], r["y"]) == ("", "") for r in rows.values()))
                loaded = load_import_model(saved, encoder)
                self.assertIsNone(loaded.score_head)
                self.assertEqual(loaded.blocks, (12,))
                model = loaded.regressor
                for head in (model, loaded):
                    self.assertEqual((head.xy_dim, head.has_xy, head.has_rank), (0, False, True))
                ratings = None if visual else torch.tensor([RATINGS.index(item.rating) for item in items])
                scores = import_scores(model, embeddings, "cpu", ratings)
                torch.testing.assert_close(scores, loaded(embeddings, ratings))
                for key, values in (("train_import_score", scores), ("train_rank", loaded.rank_scores(embeddings, ratings))):
                    self.assertTrue(torch.isfinite(values).all())
                    self.assertTrue((values.abs() <= 10).all())
                    torch.testing.assert_close(values, torch.tensor([float(rows[item.md5][key]) for item in items]))
                with self.assertRaisesRegex(ValueError, "энкодер"):
                    load_import_regressor(dict(saved, encoder="other"), encoder)
                pending = [ImportImage(i.image_id, i.gallery, i.md5, i.sha256, "", None, RATINGS.index(i.rating))
                           for i in items]
                predict = cli.make_parser().parse_args([
                    "predict-import", "--checkpoint", str(self.args.output), "--device", "cpu",
                    "--cache", str(self.root), "--report", str(self.root / "predict.csv"),
                ])
                with patch("import_model.pending_images", return_value=pending), patch("cli.Monbooru"):
                    cli.run_import_command(predict, {}, "")
                with predict.report.open(newline="") as stream:
                    predictions = {r["md5"]: r for r in csv.DictReader(stream)}
                for md5, row in rows.items():
                    prediction = predictions[md5]
                    self.assertEqual((prediction["x"], prediction["y"]), ("", ""))
                    self.assertEqual(prediction["rank"], row["train_rank"])
                    self.assertEqual(prediction["import_score"], row["train_import_score"])

    def test_explicit_checkpoint_selects_v06_without_architecture_flag(self):
        path = self.root / "head.pt"
        torch.save({"backbone": "fusion-v03", "image_size": 384, "encoder": "fixture"}, path)
        args = cli.make_parser().parse_args(["train-import", "--offline", "--arena-dir", str(self.root),
                                              "--checkpoint", str(path), "--device", "cpu"])
        with patch("cli.make_encoder"), patch("cli.train_import") as train, redirect_stdout(StringIO()):
            cli.run_import_command(args, {}, "")
        self.assertEqual(args.architecture, "regressor")
        self.assertEqual(args.xy_checkpoint_sha256, hashlib.sha256(path.read_bytes()).hexdigest())
        self.assertEqual(train.call_args.args[2]["encoder"], "fixture")

    def test_played_arena_requires_journal_before_recompute_or_training(self):
        items = self.root / "arena-items.csv"
        journal = self.root / "arena-matches.csv"
        meta = self.root / "arena-meta.json"
        write_arena_items(items, [ArenaItem("a" * 32, 1, "default", matches=1, wins=1, elo=1524),
                                  ArenaItem("b" * 32, 2, "default", matches=1, losses=1, elo=1476)])
        meta.write_text('{"rating_mode":"bt-map"}')
        before = items.read_bytes(), meta.read_bytes()
        self.args.architecture = "regressor"
        for kind in ("missing", "empty", "header"):
            if kind == "empty":
                journal.write_bytes(b"")
            elif kind == "header":
                write_arena_matches(journal, [])
            with self.subTest(kind=kind):
                with self.assertRaisesRegex(ValueError, "arena-matches.csv"):
                    recompute_arena_files(self.root, "elo-replay")
                with self.assertRaisesRegex(ValueError, "arena-matches.csv"), redirect_stdout(StringIO()):
                    train_import_regressor(self.args, self.encoder, {}, None)
                for mode in ("none", "bt-map"):
                    self.args.recompute_arena = mode
                    with self.assertRaisesRegex(ValueError, "arena-matches.csv"):
                        train_import(self.args, self.encoder, {}, None)
                self.assertEqual((items.read_bytes(), meta.read_bytes()), before)

    def test_metadata_requires_journal_even_before_item_counters_are_flushed(self):
        items = self.root / "arena-items.csv"
        meta = self.root / "arena-meta.json"
        write_arena_items(items, [ArenaItem("a" * 32, 1, "default")])
        self.args.architecture = "regressor"
        for state in ({"pending_bt_matches": 1}, {"last_recomputed_match_id": "vote"}):
            meta.write_text(json.dumps(state))
            before = items.read_bytes(), meta.read_bytes()
            with self.subTest(state=state), redirect_stdout(StringIO()):
                with self.assertRaisesRegex(ValueError, "arena-matches.csv"):
                    recompute_arena_files(self.root, "bt-map")
                for train in (train_import, train_import_regressor):
                    with self.assertRaisesRegex(ValueError, "arena-matches.csv"):
                        train(self.args, self.encoder, {}, None)
                self.assertEqual((items.read_bytes(), meta.read_bytes()), before)

    def test_cli_rejects_arena_sidecar_and_custom_dataset_collisions(self):
        dataset = self.root / "custom.csv"
        dataset.write_text("original")
        parser = cli.make_parser()
        for path in (self.root / "arena-meta.json", self.root / "arena-validation.json", dataset,
                     self.root / "arena.lock", self.root / "arena-items.csv.lock",
                     self.root / "arena-matches.csv.lock", self.root / "sfw.json"):
            for flag in ("--output", "--report"):
                with self.subTest(flag=flag, path=path):
                    args = parser.parse_args(["train-import", "--architecture", "regressor", "--offline",
                                              "--arena-dir", str(self.root), "--dataset", str(dataset),
                                              "--checkpoint", str(self.root / "missing.pt"), flag, str(path)])
                    with self.assertRaisesRegex(ValueError, "разные пути"):
                        cli.run_import_command(args, {}, "")
            with self.subTest(bootstrap=path):
                args = parser.parse_args(["init-arena", "--offline", "--arena-dir", str(self.root),
                                          "--dataset", str(dataset), "--bootstrap-output", str(path)])
                with self.assertRaisesRegex(ValueError, "разные пути"):
                    cli.run_import_command(args, {}, "")
        self.assertEqual(dataset.read_text(), "original")

    def test_custom_arena_paths_and_implicit_dataset_checked_before_recompute(self):
        directory = self.root / "custom"
        self.args.arena_items = directory / "items.csv"
        self.args.arena_matches = directory / "votes.csv"
        self.args.architecture = "regressor"
        self.args.recompute_arena = "bt-map"
        items = [ArenaItem(f"{i:032x}", i, "default") for i in (1, 2)]
        write_arena_items(self.args.arena_items, items)
        write_arena_matches(self.args.arena_matches, [
            ArenaMatch("vote", "", items[0].md5, items[1].md5, 1, 2, "default", "default", "left"),
        ])
        dataset = directory / "import-training.csv"
        dataset.write_text("gallery,image_id,md5,sha256,phash,label,rating,meta_validation\n")
        for path in (dataset, directory / "items.csv.lock", directory / "votes.csv.lock"):
            for train in (train_import, train_import_regressor):
                with (self.subTest(path=path, train=train), patch.object(self.args, "report", path),
                      self.assertRaisesRegex(ValueError, "разные пути")):
                    train(self.args, self.encoder, {}, None)
        self.assertFalse((directory / "arena-meta.json").exists())
        with patch("import_regressor.train_import_regressor") as train:
            train_import(self.args, self.encoder, {}, None)
        self.assertEqual(train.call_args.kwargs["matches"][0].match_id, "vote")
        self.assertEqual(arena_data.read_arena_items(self.args.arena_items)[0].wins, 1)

    def test_offline_regressor_can_refresh_its_standard_report(self):
        self.args.report = self.root / "import-validation.csv"
        self.args.report.write_text("image_id,gallery,md5,sha256,phash,label,rating,meta_validation\n")
        self.args.dataset = self.args.report
        self.args.no_oof = True
        items = [ArenaItem(f"{i:032x}", i, "default") for i in (1, 2)]
        with patch("import_regressor.import_inputs", side_effect=self.inputs), redirect_stdout(StringIO()):
            train_import_regressor(self.args, self.encoder, {}, None, items=items, matches=[])
        with self.args.report.open() as stream:
            self.assertEqual({row["md5"] for row in csv.DictReader(stream)}, {item.md5 for item in items})

    def test_nonfinite_xy_predictions_rejected_before_and_after_oof_substitution(self):
        row = ImportImage(1, "default", "a" * 32, "", "", None)
        self.args.cache, self.args.embed_batch_size, self.args.workers = self.root, 1, 1
        with (patch("import_model.runtime_embeddings", return_value={}),
              patch("import_model.collect_fusion_embeddings", return_value={row.md5: torch.zeros(6)}),
              redirect_stdout(StringIO())):
            for prediction, oof in ((torch.nan, 0.), (0., torch.inf)):
                head = Mock(return_value=torch.full((1, 2), prediction))
                score = {"oof_predictions": {row.md5: [oof, 0.]}}
                with (self.subTest(prediction=prediction), patch("import_model.load_head", return_value=(head, {}, ())),
                      self.assertRaisesRegex(ValueError, "X/Y")):
                    import_inputs(self.args, [row], self.encoder, score, None, use_oof_xy=True)

    def test_nonfinite_visual_logits_fail_before_argmax_in_training_and_prediction(self):
        items = [ArenaItem(f"{i:032x}", i, "default") for i in (1, 2)]
        head = torch.nn.Linear(6, 4)
        with torch.no_grad():
            head.weight.fill_(torch.finfo(torch.float32).max)
        self.features.fill_(2.)
        model = ImportRegressorEnsemble(6, (4,), 1)
        model.image_rating = head
        with (patch("import_regressor.import_inputs", side_effect=self.inputs),
              patch("import_regressor.image_rating_model", return_value=head), redirect_stdout(StringIO()),
              self.assertRaisesRegex(ValueError, "логитах")):
            train_import_regressor(self.args, self.encoder, {}, None, items=items, matches=[])
        with self.assertRaisesRegex(ValueError, "логитах"):
            import_scores(model, self.features, "cpu")
        self.assertFalse(self.args.report.exists())
        self.assertFalse(self.args.output.exists())

    def test_unused_nan_parameter_cannot_publish_report_or_checkpoint(self):
        items = [ArenaItem(f"{i:032x}", i, "default", rating="general") for i in (1, 2)]
        self.args.no_oof = True
        self.args.rating_checkpoint = None
        model = ImportRegressorEnsemble(6, (4,), 1).eval()
        with torch.no_grad():
            model.members[0].rating.weight[-1, 0] = torch.nan
        for path in (self.args.report, self.args.output):
            path.write_bytes(b"previous")
        with (patch("import_regressor.import_inputs", side_effect=self.inputs),
              patch("import_regressor.fit_regressor_ensemble", return_value=(model, [1])),
              redirect_stdout(StringIO()), self.assertRaisesRegex(ValueError, "NaN")):
            train_import_regressor(self.args, self.encoder, {}, None, items=items, matches=[])
        for path in (self.args.report, self.args.output):
            self.assertEqual(path.read_bytes(), b"previous")
        self.assertFalse((self.root / ".import-reports").exists())

    def test_reports_reject_nonfinite_predictions_before_replacement(self):
        self.args.report.write_text("previous")
        rows = [ImportImage(1, "default", "a" * 32, "", "", None)]
        for write in (write_report, write_regression_report):
            for field in ("scores", "coordinates", "train_scores", "tag_scores"):
                values = dict(scores=torch.zeros(1), coordinates=torch.zeros(1, 2),
                              train_scores=torch.zeros(1), tag_scores=torch.zeros(1))
                values[field].fill_(torch.nan)
                with self.subTest(write=write, field=field), self.assertRaisesRegex(ValueError, "NaN"):
                    write(self.args.report, rows, threshold=.5, **values)
                self.assertEqual(self.args.report.read_text(), "previous")

    def test_regression_report_validates_only_effective_target_and_elo(self):
        for field, column in (("score", "target_score"), ("elo", "elo")):
            row = ArenaItem("a" * 32, 1, "default", **{field: math.inf})
            data = self.args.report, [row], torch.zeros(1), torch.zeros(1, 2), 0.
            self.args.report.write_text("previous")
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "Inf"):
                write_regression_report(*data)
            self.assertEqual(self.args.report.read_text(), "previous")
            with redirect_stdout(StringIO()):
                write_regression_report(*data, **{column + "s": [1.]})
            with self.args.report.open() as stream:
                self.assertEqual(float(next(csv.DictReader(stream))[column]), 1.)

    def test_no_oof_rejects_options_requiring_oof(self):
        parser = cli.make_parser()
        for flag in ("--tune-threshold", "--full-validation"):
            with self.subTest(flag=flag):
                args = parser.parse_args(["train-import", "--architecture", "regressor", "--no-oof", flag])
                with self.assertRaisesRegex(ValueError, f"--no-oof.*{flag}"):
                    cli.run_import_command(args, {}, "")
                with self.assertRaisesRegex(ValueError, f"--no-oof.*{flag}"):
                    train_import_regressor(args, self.encoder, {}, None, items=[], matches=[])

    def test_no_oof_tunes_on_pre_refit_predictions_for_whole_phash_groups(self):
        # Grouping moves image 6 next to 1. Image 9 is a clone of the external validation anchor.
        hashes = {1: "a" * 16, 6: "a" * 16, 9: "b" * 16, 10: "b" * 16}
        items = [ArenaItem(f"{i:032x}", i, "default", label=i % 2, phash=hashes.get(i, ""))
                 for i in range(1, 11)]
        self.args.no_oof = True
        self.args.epochs = None
        self.args.binary_aux_weight = .15
        for size in (1, 2):
            self.args.ensemble_size = size
            events = []

            def fit(data, **options):
                ids = data[0][:, 0].long()
                events.append(set(ids.tolist()))
                torch.testing.assert_close(options["binary_labels"], ids % 2)
                return trainer(data, **options)

            def predict(model, inputs, codes, device, tag_codes=None):
                scores = _regressor_predictions(model, inputs, codes, device, tag_codes)
                events.append((inputs[:, 0].long().tolist(), scores[0]))
                return scores

            trainer = fit_regressor_member if size == 1 else _fit_regressor_ensemble_batched
            with (self.subTest(size=size), patch("import_regressor.import_inputs", side_effect=self.inputs),
                  patch("import_regressor.grouped_folds", side_effect=AssertionError("unexpected OOF")),
                  patch("import_regressor.split_groups", side_effect=lambda groups, *_: (sum(groups[1:], []), groups[0])),
                  patch("import_regressor.MIN_REGRESSOR_EPOCHS", 1), patch("import_regressor.DEFAULT_REGRESSOR_EPOCHS", 2),
                  patch(f"import_regressor.{trainer.__name__}", side_effect=fit),
                  patch("import_regressor._regressor_predictions", side_effect=predict),
                  patch("import_regressor.choose_regression_threshold", wraps=choose_regression_threshold) as choose,
                  redirect_stdout(StringIO())):
                train_import_regressor(self.args, self.encoder, {}, None, items=items, matches=[],
                                       validation_samples=[(items[-1].md5, items[-1].phash)])
                tune, (valid_ids, valid_scores), refit, (final_ids, _) = events
                self.assertEqual(tune, {2, 3, 4, 5, 7, 8})
                self.assertEqual(valid_ids, [1, 6])
                self.assertEqual(refit, set(range(1, 9)))
                self.assertEqual(final_ids, [*range(1, 9), 10])
                expected = valid_scores, torch.tensor([1, 0])
                choose.assert_called_once()
                torch.testing.assert_close(choose.call_args.args, expected)
                saved = torch.load(self.args.output, weights_only=True)
                self.assertEqual(saved["threshold_source"], "holdout")
                self.assertEqual(saved["threshold_selection"]["kind"], "holdout_balanced_accuracy")
                self.assertEqual((saved["threshold"], saved["uncertainty_band"]), choose_regression_threshold(*expected))
                self.assertEqual(saved["validation_images"], 1)

    def test_no_oof_one_class_holdout_does_not_borrow_validation_or_train_labels(self):
        items = [ArenaItem(f"{i:032x}", i, "default", label=i % 2) for i in range(6)]
        self.args.no_oof = True
        self.args.epochs = None
        with (patch("import_regressor.import_inputs", side_effect=self.inputs),
              patch("import_regressor.MIN_REGRESSOR_EPOCHS", 1), patch("import_regressor.DEFAULT_REGRESSOR_EPOCHS", 2),
              patch("import_regressor.choose_regression_threshold", wraps=choose_regression_threshold) as choose,
              redirect_stdout(StringIO())):
            train_import_regressor(self.args, self.encoder, {}, None, items=items, matches=[],
                                   validation_samples=[(item.md5, "") for item in items[-2:]])
        choose.assert_called_once()
        self.assertEqual(len(choose.call_args.args[1]), 1)
        saved = torch.load(self.args.output, weights_only=True)
        self.assertEqual(saved["threshold_source"], "holdout")
        self.assertEqual(saved["threshold_selection"]["kind"], "fixed")
        self.assertEqual((saved["threshold"], saved["uncertainty_band"]), (0., None))
        for split in ("train", "validation"):
            self.assertIn("roc_auc", saved["metrics"][split])

    def test_no_oof_single_group_without_holdout_uses_train(self):
        self.args.no_oof = True
        self.args.epochs = None
        items = [ArenaItem(f"{i:032x}", i, "default", phash="a" * 16, label=i % 2) for i in (1, 2)]
        with (patch("import_regressor.import_inputs", side_effect=self.inputs),
              patch("import_regressor.DEFAULT_REGRESSOR_EPOCHS", 2),
              patch("import_regressor.split_groups", side_effect=AssertionError("unexpected holdout")),
              redirect_stdout(StringIO())):
            train_import_regressor(self.args, self.encoder, {}, None, items=items, matches=[])
        saved = torch.load(self.args.output, weights_only=True)
        self.assertEqual(saved["threshold_source"], "train")
        self.assertEqual(saved["ensemble_epochs"], [2, 2])

    def test_oof_single_phash_group_keeps_default_threshold_even_with_both_classes(self):
        items = [ArenaItem(f"{i:032x}", i, "default", phash="a" * 16, label=i % 2) for i in (1, 2)]
        with patch("import_regressor.import_inputs", side_effect=self.inputs), redirect_stdout(StringIO()) as log:
            train_import_regressor(self.args, self.encoder, {}, None, items=items, matches=[])
        saved = torch.load(self.args.output, weights_only=True)
        self.assertEqual(saved["evaluation"]["oof_folds"], 0)
        self.assertEqual(saved["oof_predictions"], {})
        self.assertEqual(saved["threshold_source"], "default")
        self.assertEqual(saved["threshold_selection"]["kind"], "fixed")
        self.assertEqual((saved["threshold"], saved["uncertainty_band"]), (0., None))
        self.assertIn("OOF-фолды пропущены · меньше двух независимых групп pHash", log.getvalue())
        self.assertNotIn("нет обоих классов", log.getvalue())

    def test_independent_fold_epochs_and_matching_report_uncertainty(self):
        items = [ArenaItem(f"{i:032x}", i, "default", label=i % 2) for i in range(1, 12)]
        self.args.epochs = None
        self.args.binary_aux_weight = .15
        self.args.rating_checkpoint = None
        choices = [[11, 40], [16, 20], [15, 25], [13, 30], [12, 19]]
        expected_std = []
        models = []
        self.encoder.dino = SimpleNamespace(model=object())
        self.encoder.siglip = object()

        def extract(*args, **kwargs):
            self.assertIn("model", vars(self.encoder.dino))
            self.assertIn("siglip", vars(self.encoder))
            return self.inputs(*args, **kwargs)

        def fit(inputs, ratings, targets, dim, widths, epochs, *args, **kwargs):
            self.assertNotIn("model", vars(self.encoder.dino))
            self.assertNotIn("siglip", vars(self.encoder))
            self.assertTrue(all(ref() is None for ref in models))
            index = len(expected_std)
            self.assertEqual(epochs, None if index < 5 else [13, 25])
            self.assertEqual(kwargs["binary_aux_weight"], .15)
            torch.testing.assert_close(kwargs["binary_labels"], inputs[:, 0].long() % 2)
            self.assertNotIn(11, inputs[:, 0].tolist())
            model = ImportRegressorEnsemble(dim, widths, 2).eval()
            models.append(weakref.ref(model))
            with torch.no_grad():
                for i, member in enumerate(model.members):
                    member.head[-2].weight.zero_()
                    member.head[-2].bias.fill_(i * (index + 1) / 4)
                expected_std.append(model.member_std(inputs[:1], ratings[:1]).item())
            return model, choices[index] if index < 5 else epochs

        with (patch("import_regressor.import_inputs", side_effect=extract),
              patch("import_regressor.regression_metrics", wraps=regression_metrics) as metrics,
              patch("import_regressor.fit_regressor_ensemble", side_effect=fit), redirect_stdout(StringIO())):
            train_import_regressor(self.args, self.encoder, {}, None, items=items, matches=[],
                                   validation_samples=[(items[-1].md5, "")])
        self.assertEqual(len(expected_std), 6)
        saved = torch.load(self.args.output, weights_only=True)
        self.assertFalse(saved["oof_skipped"])
        self.assertEqual(saved["threshold_source"], "oof")
        self.assertEqual(saved["ensemble_epochs"], [13, 25])
        self.assertEqual(metrics.call_count, 3)
        for split in ("train", "oof", "validation"):
            self.assertEqual(saved["metrics"][split], saved["metrics"]["tag_" + split])
            self.assertIn("mean_member_std", saved["metrics"][split])
            self.assertIn("error_uncertainty_corr", saved["metrics"][split])
            self.assertIn("positive_xy", saved["metrics"][split])
        with self.args.report.open(newline="") as stream:
            report = list(csv.DictReader(stream))
        self.assertEqual(len(report), len(items))
        self.assertAlmostEqual(saved["metrics"]["oof"]["mean_member_std"],
                               sum(float(row["import_std"]) for row in report if row["oof_fold"]) / 10)
        for row in report:
            fold = int(row["oof_fold"] or 6)
            self.assertEqual(float(row["import_std"]), expected_std[fold - 1])
            self.assertEqual(float(row["train_import_std"]), expected_std[-1])

    def test_unplayed_clone_weight_depends_on_partition_matches(self):
        items = [ArenaItem(f"{i:032x}", i, "default", phash=f"{i:016x}" if i in (0, 2) else "")
                 for i in range(4)]
        matches = [match(items[0].md5, items[1].md5, "left")]
        self.args.unplayed_weight = .25
        with (patch("import_regressor.import_inputs", side_effect=self.inputs),
              patch("import_regressor.fit_regressor_ensemble", wraps=fit_regressor_ensemble) as fit,
              redirect_stdout(StringIO())):
            train_import_regressor(self.args, self.encoder, {}, None, items=items, matches=matches)

        observed = []
        for call in fit.call_args_list:
            ids = call.args[0][:, 0].long().tolist()
            weights = dict(zip(ids, call.kwargs["weights"].tolist(), strict=True))
            if 2 in weights:
                played = 1 in weights
                self.assertAlmostEqual(weights[0], 4 + .5 * math.log(2) if played else .25)
                self.assertEqual(weights[2], 0. if played else .25)
                observed.append(played)
        # Holding out the opponent removes the group's only match.
        self.assertCountEqual(observed, [False, True, True])

    def test_zero_group_prior_disables_clone_spring_in_training_partitions(self):
        items = [ArenaItem(f"{i:032x}", i, "default", phash="a" * 16 if i < 2 else "") for i in range(5)]
        matches = [match(items[0].md5, items[2].md5, "left")]
        rated, _ = recompute_arena_ratings(items, matches)
        self.assertGreater(rated[1].score, 0)
        with (patch("import_regressor.import_inputs", side_effect=self.inputs),
              patch("import_regressor.fit_regressor_ensemble", wraps=fit_regressor_ensemble) as fit,
              redirect_stdout(StringIO())):
            train_import_regressor(self.args, self.encoder, {}, None, items=rated, matches=matches, group_prior_std=0)

        played_partitions = []
        for call in fit.call_args_list:
            ids = call.args[0][:, 0].long().tolist()
            scores = dict(zip(ids, call.args[2].tolist(), strict=True))
            if 1 in scores and 2 in scores:
                self.assertGreater(scores[0], 0)
                self.assertEqual(scores[1], 0)
                played_partitions.append(len(ids))
        self.assertIn(len(items), played_partitions)
        self.assertTrue(any(size < len(items) for size in played_partitions))

    def test_matching_folds_validation_report_and_reload(self):
        # A tagged copy holds out 1, plus 2 and 3 through a transitive pHash bridge.
        # Items 5 and 6 must be assigned to the same OOF fold.
        hashes = {1: 0, 2: 0xff, 3: 0xffff, 5: 0xaaaaaaaaaaaaaaaa, 6: 0xaaaaaaaaaaaaaaab}
        items = [
            SimpleNamespace(
                image_id=i, md5=f"{i:032x}", gallery="default", sha256=f"{i:064x}",
                phash=f"{hashes[i]:016x}" if i in hashes else "", rating=RATINGS[i % 4],
                label=i % 2 if i != 7 else None, init_elo=1500, elo=1500 + 45 * (i - 7), score=i - 7.,
                matches=11, has_validation_tag=i == 4,
            ) for i in range(1, 13)
        ]
        tagged = ImportImage(101, "streaming", items[0].md5, items[0].sha256, "", None, has_validation_tag=True)
        matches = [match(a.md5, b.md5, "right") for a, b in combinations(items, 2)]
        matches.append(match(items[4].md5, items[5].md5, "left", True))
        scale = {"center": 1500., "std": 150., "sigma_span": 3.}
        training = set(range(5, 13))
        priors = {item.image_id: ArenaItem(item.md5, item.image_id, item.gallery, phash=item.phash) for item in items}
        fits = []

        def observe(data, **options):
            inputs, ratings, targets = data
            ids = inputs[:, 0].long()
            self.assertTrue(set(ids.tolist()) <= training)
            expected, _ = recompute_arena_ratings([priors[i] for i in ids.tolist()], matches)
            torch.testing.assert_close(targets, torch.tensor([item.score for item in expected]))
            torch.testing.assert_close(ratings, ids % 4)
            left, right, outcomes = options["pair_indices"]
            actual = list(zip(ids[left].tolist(), ids[right].tolist(), strict=True))
            self.assertCountEqual(actual, combinations(sorted(ids.tolist()), 2))
            self.assertTrue((outcomes == 0).all())
            fits.append(set(ids.tolist()))
            return fit_two_head_member(data, **options)

        with (patch("import_regressor.import_inputs", side_effect=self.inputs),
              patch("import_regressor.tagged_validation_images", return_value=[tagged]),
              patch("import_regressor.fit_two_head_member", side_effect=observe),
              redirect_stdout(StringIO())):
            train_import_regressor(self.args, self.encoder, {"encoder": "test"}, object(),
                                   items=items, matches=matches, elo_scale=scale)
        saved = torch.load(self.args.output, map_location="cpu", weights_only=True)
        self.assertEqual(saved["kind"], KIND)
        self.assertEqual(saved["score_mode"], "regression")
        self.assertEqual(saved["score_range"], [-10., 10.])
        _, final_scale = recompute_arena_ratings([priors[i] for i in sorted(training)], matches)
        self.assertEqual(saved["elo_scale"], final_scale)
        self.assertNotEqual(saved["elo_scale"], scale)
        self.assertEqual(saved["rating_mode"], "visual")
        self.assertEqual((saved["played_weight"], saved["unplayed_weight"]), (4., 1.))
        self.assertEqual(saved["import_architecture"], TWO_HEAD_REGRESSOR_ARCH)
        self.assertEqual((saved["architecture_version"], saved["xy_dim"], saved["has_xy"]), ("0.6", 2, True))
        self.assertTrue(saved["has_rank"])
        self.assertEqual(saved["ensemble_epochs"], [3, 3])
        self.assertEqual(saved["ensemble_seeds"], [4, 5])
        self.assertEqual(saved["train_images"], 8)
        self.assertEqual(saved["validation_images"], 2)
        self.assertEqual(saved["evaluation"]["oof_folds"], 5)
        self.assertEqual(saved["xy_checkpoint_sha256"], "xy-test")
        self.assertEqual(saved["score_model"], {"encoder": "test"})
        oof = saved["oof_predictions"]
        oof_rank = saved["oof_rank_predictions"]
        self.assertEqual(set(oof), {f"{i:032x}" for i in training})
        self.assertEqual(set(oof_rank), set(oof))
        self.assertEqual(set(dict(saved["training_samples"])), set(oof))
        self.assertTrue(all(-10 < value < 10 for value in oof.values()))
        self.assertTrue(all(-10 < value < 10 for value in oof_rank.values()))
        for name in ("train", "oof", "validation"):
            metrics = saved["metrics"][name]
            for key in ("mae", "rmse", "spearman", "kendall", "roc_auc", "average_precision"):
                self.assertTrue(math.isfinite(metrics[key]))
            self.assertIn("rank_import_correlation", metrics)
        self.assertEqual(saved["metrics"]["oof"]["pairwise_accuracy"], pairwise_match_accuracy(oof_rank, matches))
        self.assertEqual(saved["metrics"]["oof"]["pairwise_accuracy"]["matches"], 28)
        self.assertEqual(saved["metrics"]["validation"]["pairwise_accuracy"]["matches"], 1)
        digest = hashlib.sha256(self.args.report.read_bytes()).hexdigest()
        self.assertEqual(saved["validation_report_sha256"], digest)
        self.assertEqual((self.root / ".import-reports" / f"{digest}.csv").read_bytes(), self.args.report.read_bytes())
        with self.args.report.open(newline="") as stream:
            report = {int(row["image_id"]): row for row in csv.DictReader(stream)}
        self.assertEqual(set(report), training | {1, 4})
        self.assertEqual(report[5]["oof_fold"], report[6]["oof_fold"])
        self.assertEqual(report[7]["label"], "")
        self.assertEqual(len(fits), 12)
        for fold in range(1, 6):
            valid = {i for i in training if report[i]["oof_fold"] == str(fold)}
            self.assertTrue(valid)
            self.assertEqual(fits[2 * fold - 2:2 * fold], [training - valid] * 2)
        self.assertEqual(fits[-2:], [training, training])
        for i, row in report.items():
            self.assertEqual(row["score_mode"], "regression")
            self.assertEqual(int(row["meta_validation"]), int(i in (1, 4)))
            self.assertEqual(float(row["target_score"]), i - 7.)
            self.assertEqual(float(row["elo"]), items[i - 1].elo)
            self.assertEqual(int(row["matches"]), 11)
            if i in training:
                self.assertEqual(float(row["import_score"]), oof[row["md5"]])
            else:
                self.assertEqual(row["oof_fold"], "")
        model = TwoHeadRegressorEnsemble(
            6, saved["hidden_widths"], saved["ensemble_size"], saved["dropout"],
            meta_widths=tuple(saved["meta_widths"]),
        )
        model.load_state_dict(saved["model"])
        model.image_rating = image_rating_model(saved["image_rating"], self.encoder.signature, 6)
        ids = [*sorted(training), 1, 4]
        predictions = import_scores(model.eval(), self.features[ids], self.encoder.device)
        self.assertEqual(predictions.tolist(), [float(report[i]["train_import_score"]) for i in ids])
        ranks = model.rank_scores(self.features[ids]).flatten().tolist()
        for actual, expected in zip(ranks, [float(report[i]["train_rank"]) for i in ids], strict=True):
            self.assertAlmostEqual(actual, expected, places=5)

    def test_validation_match_cannot_change_any_fit(self):
        priors = [ArenaItem(f"{i:032x}", i, "default", init_elo=1420. + 17 * i, elo=1420. + 17 * i)
                  for i in range(1, 8)]
        tagged = ImportImage(7, "default", priors[-1].md5, "", "", None, has_validation_tag=True)
        self.args.epochs = None
        self.args.recompute_arena = "none"
        self.args.ensemble_size = 1
        self.args.rating_checkpoint = None
        self.args.batch_size = None
        self.args.played_weight = 6.
        self.args.unplayed_weight = .25
        del self.args.match_weight_alpha

        def run(outcome):
            matches = [match(a.md5, b.md5, "right") for a, b in combinations(priors[:5], 2)]
            matches.extend([match(priors[0].md5, tagged.md5, outcome), match(priors[5].md5, tagged.md5, "left")])
            # Change the stored full-arena Elo, labels and scale as a real vote would.
            items, scale = recompute_arena_ratings(priors, matches)
            fits = []

            def observe(data, **options):
                features, _, targets = data
                local = [priors[i - 1] for i in features[:, 0].long().tolist()]
                self.assertNotIn(priors[-1], local)
                expected, local_scale = recompute_arena_ratings(local, matches)
                weights = torch.tensor([6 + 2 * math.log1p(i.matches) if i.matches else .25 for i in expected],
                                       dtype=torch.float64)
                torch.testing.assert_close(targets, torch.tensor([i.score for i in expected]), rtol=0, atol=0)
                torch.testing.assert_close(options["weights"], weights)
                self.assertEqual(options["elo_half_span"], local_scale["std"] * local_scale["sigma_span"])
                member, epochs = fit_regressor_member(data, **options)
                fits.append((targets, options["weights"], options["elo_half_span"], member.state_dict()))
                return member, epochs

            with (patch("import_regressor.import_inputs", side_effect=self.inputs),
                  patch("import_regressor.tagged_validation_images", return_value=[tagged]),
                  patch("import_regressor.DEFAULT_REGRESSOR_EPOCHS", 2),
                  patch("import_regressor.MIN_REGRESSOR_EPOCHS", 1),
                  patch("import_regressor.fit_regressor_member", side_effect=observe),
                  redirect_stdout(StringIO())):
                train_import_regressor(self.args, self.encoder, {}, object(), items=items, matches=matches,
                                       elo_scale=scale)
            saved = torch.load(self.args.output, weights_only=True)
            self.assertEqual(len(fits), 2 * saved["evaluation"]["oof_folds"] + 1)
            self.assertEqual(saved["rating_mode"], "gallery_only")
            self.assertEqual(saved["batch_size"], 512)
            self.assertEqual((saved["played_weight"], saved["unplayed_weight"], saved["match_weight_alpha"]),
                             (6., .25, 2.))
            return items[0].score, fits, saved

        first_score, first_fits, first = run("left")
        second_score, second_fits, second = run("right")
        self.assertNotEqual(first_score, second_score)
        torch.testing.assert_close(first_fits, second_fits, rtol=0, atol=0)
        torch.testing.assert_close(first["model"], second["model"], rtol=0, atol=0)
        self.assertEqual(first["elo_scale"], second["elo_scale"])
        self.assertEqual(first["oof_predictions"], second["oof_predictions"])

    def test_invalid_options_and_missing_rating_checkpoint(self):
        for name, value, error in (("played_weight", -1., "неотрицательными"),
                                   ("binary_aux_weight", -1., "неотрицательным"),
                                   ("binary_aux_weight", float("nan"), "конечным"),
                                   ("unplayed_weight", 0., "положительным"),
                                   ("dropout", -.1, "Dropout"), ("dropout", 1., "Dropout")):
            with self.subTest(name=name, value=value), patch.object(self.args, name, value, create=True):
                with self.assertRaisesRegex(ValueError, error):
                    train_import_regressor(self.args, self.encoder, {}, None, items=[], matches=[])
        self.args.rating_checkpoint = self.root / "missing.pt"
        with self.assertRaisesRegex(ValueError, "Файл визуального классификатора rating не найден: .*missing.pt"):
            train_import_regressor(self.args, self.encoder, {}, None)

    def test_shared_snapshot_and_elo_replay(self):
        items = [ArenaItem(f"{i:032x}", i, "default") for i in range(1, 4)]
        matches = [ArenaMatch("match", "", items[0].md5, items[1].md5, 1, 2, "default", "default", "right")]
        self.args.recompute_arena = "elo-replay"
        with (patch("arena_data.read_arena_snapshot", create=True, return_value=(items, matches)) as read,
              patch("import_regressor.import_inputs", side_effect=self.inputs), redirect_stdout(StringIO())):
            train_import_regressor(self.args, self.encoder, {}, None)
        read.assert_called_once_with(self.root / "arena-items.csv", self.root / "arena-matches.csv")
        saved = torch.load(self.args.output, weights_only=True)
        self.assertEqual(saved["elo_scale"], recompute_arena_ratings(items, matches, mode="elo-replay")[1])

    def test_offline_arena_validation_without_dataset(self):
        items = [ArenaItem(f"{i:032x}", i, "default", phash="0000000000000001" if i == 2 else "")
                 for i in range(1, 6)]
        write_arena_items(self.root / "arena-items.csv", items)
        (self.root / "arena-validation.json").write_text(json.dumps({
            "validation_samples": [(items[0].md5, ""), ("f" * 32, "0000000000000000")],
        }))
        self.args.architecture = "regressor"
        self.args.recompute_arena = "none"
        with patch("import_regressor.import_inputs", side_effect=self.inputs), redirect_stdout(StringIO()):
            train_import(self.args, self.encoder, {}, None)
        saved = torch.load(self.args.output, weights_only=True)
        self.assertEqual(saved["validation_samples"], [(items[0].md5, "")])
        self.assertEqual(set(saved["oof_predictions"]), {row.md5 for row in items[2:]})
        self.assertEqual(saved["train_images"], 3)

    def test_export_tags_and_pre_filter_components_in_oof(self):
        hashes = ["0" * 16, "00000000000001ff", "000000000003ffff", "", "", "", "", ""]
        items = [ArenaItem(f"{i:032x}", i, "default", phash=h, label=i % 2)
                 for i, h in enumerate(hashes, 1)]
        self.args.dataset = self.root / "import.csv"
        self.args.dataset.write_text(
            "md5,tags\n"
            f"{items[4].md5},meta:import meta:validation meta:train\n"
            f"{items[6].md5},meta:validation_other\n"
        )
        (self.root / "arena-variant-groups.json").write_text(json.dumps({
            "version": 1, "dismissed": [],
            "groups": [{"id": str(i), "primary_md5": items[i].md5,
                        "members": [items[i].md5, items[i + 1].md5]} for i in (2, 4)],
        }))

        def partial_inputs(args, rows, *rest, **kwargs):
            return self.inputs(args, [r for r in rows if r.image_id != 2], *rest, **kwargs)

        with patch("import_regressor.import_inputs", side_effect=partial_inputs), redirect_stdout(StringIO()):
            train_import_regressor(self.args, self.encoder, {}, None, items=items, matches=[])
        saved = torch.load(self.args.output, weights_only=True)
        self.assertEqual(saved["validation_samples"], [(items[4].md5, "")])
        self.assertEqual(set(saved["oof_predictions"]), {items[i].md5 for i in (0, 2, 3, 6, 7)})
        with self.args.report.open() as stream:
            folds = {int(row["image_id"]): row["oof_fold"] for row in csv.DictReader(stream)}
        self.assertEqual(folds[1], folds[3])
        self.assertEqual(folds[3], folds[4])
        self.assertEqual(len({folds[1], folds[7], folds[8]}), 3)

    def test_offline_unlabelled_bridge_outside_arena_excludes_neighbour(self):
        items = [ArenaItem(f"{i:032x}", i, "default", phash="0" * 12 + "ffff" if i == 1 else "")
                 for i in range(1, 4)]
        self.args.dataset = self.root / "report-input.csv"
        self.args.dataset.write_text(
            "md5,phash,label,meta_validation\n"
            f"{'a' * 32},0000000000000000,,1\n"
            f"{'b' * 32},00000000000000ff,,0\n"
        )
        with patch("import_regressor.import_inputs", side_effect=self.inputs), redirect_stdout(StringIO()):
            train_import_regressor(self.args, self.encoder, {}, None, items=items, matches=[])
        saved = torch.load(self.args.output, weights_only=True)
        self.assertEqual(saved["training_samples"], [(item.md5, "") for item in items[1:]])
        self.assertEqual(saved["validation_images"], 0)

    def test_sidecar_combines_with_unlabelled_report_or_online_tags(self):
        items = [ArenaItem(f"{i:032x}", i, "default") for i in range(1, 6)]
        arena_data.write_arena_validation(self.root / "arena-validation.json", [(items[0].md5, "")])
        (self.root / "import-validation.csv").write_text(
            "image_id,gallery,md5,sha256,phash,label,rating,score_mode,meta_validation\n"
            f"2,default,{items[1].md5},,,,unknown,regression,1\n"
        )
        online = ImportImage(3, "default", items[2].md5, "", "", None, has_validation_tag=True)
        for source, other in ((None, items[1]), (object(), items[2])):
            with (self.subTest(online=source is not None), redirect_stdout(StringIO()),
                  patch("import_regressor.tagged_validation_images", return_value=[online]),
                  patch("import_regressor.import_inputs", side_effect=self.inputs)):
                train_import_regressor(self.args, self.encoder, {}, source, items=items, matches=[])
                saved = torch.load(self.args.output, weights_only=True)
                self.assertEqual(saved["validation_samples"], [(items[0].md5, ""), (other.md5, "")])

    def test_all_played_without_pointwise_or_pairwise_loss(self):
        items = [ArenaItem(f"{i:032x}", i, "default") for i in range(1, 5)]
        matches = [match(a.md5, b.md5, "left") for a, b in combinations(items, 2)]
        self.args.played_weight = self.args.match_weight_alpha = self.args.pairwise_weight = 0.
        with (patch("import_regressor.import_inputs", side_effect=self.inputs), redirect_stdout(StringIO()),
              self.assertRaisesRegex(ValueError, "Суммарный вес обучающих примеров равен нулю при отсутствии парных матчей")):
            train_import_regressor(self.args, self.encoder, {}, None, items=items, matches=matches)
        self.assertFalse(self.args.output.exists())

    def test_recompute_and_read_only_training_pass_one_snapshot(self):
        self.args.architecture = "regressor"
        items = [ArenaItem(f"{i:032x}", i, "default") for i in range(1, 4)]
        matches = [ArenaMatch("vote", "", items[0].md5, items[1].md5, 1, 2, "default", "default", "left")]
        items_path = self.root / "arena-items.csv"
        meta_path = self.root / "arena-meta.json"
        write_arena_matches(self.root / "arena-matches.csv", matches)
        expected, scale = recompute_arena_ratings(items, matches, mode="elo-replay")

        def check_lock(shared):
            with (self.root / "arena.lock").open("a") as probe:
                with self.assertRaises(BlockingIOError):
                    fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
                if shared:
                    fcntl.flock(probe, fcntl.LOCK_SH | fcntl.LOCK_NB)
                else:
                    with self.assertRaises(BlockingIOError):
                        fcntl.flock(probe, fcntl.LOCK_SH | fcntl.LOCK_NB)

        def recompute(*args, **kwargs):
            check_lock(self.args.recompute_arena == "none")
            return recompute_arena_ratings(*args, **kwargs)

        def check_released(*args, **kwargs):
            with (self.root / "arena.lock").open("a") as probe:
                fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)

        for mode in ("none", "elo-replay"):
            self.args.recompute_arena = mode
            write_arena_items(items_path, items)
            meta_path.write_text(json.dumps({"rating_mode": "elo-replay", "pending_bt_matches": 1}))
            before = items_path.read_bytes(), meta_path.read_bytes()
            with (self.subTest(mode=mode), patch("arena_data.recompute_arena_ratings", side_effect=recompute),
                  patch("import_regressor.train_import_regressor", side_effect=check_released) as train):
                train_import(self.args, self.encoder, {}, None)
                self.assertEqual(train.call_args.kwargs["items"], expected)
                self.assertEqual(train.call_args.kwargs["matches"], matches)
                self.assertEqual(train.call_args.kwargs["elo_scale"], scale)
                if mode == "none":
                    self.assertEqual((items_path.read_bytes(), meta_path.read_bytes()), before)
                else:
                    self.assertNotEqual(items_path.read_bytes(), before[0])
                    meta = json.loads(meta_path.read_text())
                    self.assertEqual(meta["last_recomputed_match_id"], "vote")
                    self.assertEqual(meta["pending_bt_matches"], 0)

    def test_invalid_weights_cannot_rewrite_arena(self):
        self.args.architecture = "regressor"
        self.args.recompute_arena = "bt-map"
        items_path = self.root / "arena-items.csv"
        write_arena_items(items_path, [ArenaItem("a" * 32, 1, "default", score=5)])
        before = items_path.read_bytes()
        for name in ("pairwise_weight", "match_weight_alpha"):
            with (self.subTest(name=name), patch.object(self.args, name, -1),
                  self.assertRaisesRegex(ValueError, "неотрицательными")):
                train_import(self.args, self.encoder, {}, None)
            self.assertEqual(items_path.read_bytes(), before)
            self.assertFalse((self.root / "arena-meta.json").exists())

    def test_offline_arena_csv_with_no_binary_labels(self):
        items = [ArenaItem(f"{i:032x}", i, "default", sha256=f"{i:064x}", score=i - 3., elo=1400 + i * 25)
                 for i in range(1, 6)]
        write_arena_items(self.root / "arena-items.csv", items)
        write_arena_matches(self.root / "arena-matches.csv", [
            ArenaMatch("match", "", items[0].md5, items[1].md5, 1, 2, "default", "default", "right"),
        ])
        self.args.dataset = self.root / "tags.csv"
        self.args.dataset.write_text("image_id,gallery,md5,sha256,phash,meta_validation\n"
                                     f"5,default,{items[-1].md5},{items[-1].sha256},,1\n")
        with patch("import_regressor.import_inputs", side_effect=self.inputs), redirect_stdout(StringIO()):
            train_import_regressor(self.args, self.encoder, {}, None)
        saved = torch.load(self.args.output, weights_only=True)
        self.assertEqual(saved["threshold"], 0.)
        self.assertIsNone(saved["uncertainty_band"])
        self.assertEqual(saved["train_images"], 4)
        self.assertEqual(saved["validation_images"], 1)
        self.assertNotIn(items[-1].md5, saved["oof_predictions"])
        self.assertNotIn("roc_auc", saved["metrics"]["oof"])
        self.assertEqual(saved["metrics"]["oof"]["pairwise_accuracy"]["matches"], 1)

    def test_pairwise_bt_loss_visits_each_pair_once_per_epoch(self):
        generator = torch.Generator().manual_seed(7)
        inputs = torch.randn(64, 6, generator=generator)
        ratings = torch.zeros(64, dtype=torch.long)
        targets = torch.linspace(-5.0, 5.0, 64)
        pair_indices = (torch.arange(0, 10), torch.arange(10, 20), torch.ones(10))
        seen_counts = []
        original = pairwise_bt_loss

        def spy(pred, left, right, pair_targets, *, elo_half_span):
            seen_counts.append(len(left))
            return original(pred, left, right, pair_targets, elo_half_span=elo_half_span)

        with patch("import_regressor.pairwise_bt_loss", side_effect=spy):
            fit_regressor_member(
                (inputs, ratings, targets), 4, (8,), epochs=3, seed=7, device="cpu", lr=1e-3, series=None,
                batch_size=8, pair_indices=pair_indices, pairwise_weight=0.25, elo_half_span=400.0,
            )
        # 10 pairs across 3 epochs = 30 total pair evaluations (not 8 batches * 10 * 3 = 240).
        self.assertEqual(sum(seen_counts), 30)

    def test_batched_ensemble_matches_unpacked_members_and_converges(self):
        rng = torch.Generator().manual_seed(99)
        inputs = torch.randn(128, 10, generator=rng)
        ratings = torch.randint(4, (128,), generator=rng)
        targets = 6.0 * torch.tanh(0.7 * inputs[:, 0] - 0.5 * inputs[:, 1])
        left, right = torch.randint(96, (2, 40), generator=rng)
        pairs = (left, right, (targets[left] > targets[right]).float())
        model, epochs = fit_regressor_ensemble(
            inputs[:96], ratings[:96], targets[:96], 8, (32, 16), [8, 12, 10], 42, "cpu", 0.005,
            member_count=3, dropout=0.0, batch_size=32, pair_indices=pairs, pairwise_weight=0.25,
            elo_half_span=400.0,
        )
        self.assertEqual(epochs, [8, 12, 10])
        self.assertEqual(len(model.members), 3)
        for member in model.members:
            self.assertFalse(member.training)
            torch.testing.assert_close(member.rating.weight[-1], torch.zeros(4))
        self.assertFalse(torch.equal(model.members[0].head[1].weight, model.members[1].head[1].weight))
        preds = model(inputs[96:], ratings[96:])
        metrics = regression_metrics(preds, targets[96:])
        self.assertGreater(metrics["spearman"], 0.85)
        self.assertLess(metrics["mae"], 2.0)

    def test_single_mlp_default_converges_with_cosine_and_swa(self):
        rng = torch.Generator().manual_seed(123)
        inputs = torch.randn(128, 10, generator=rng)
        ratings = torch.randint(4, (128,), generator=rng)
        targets = 6.0 * torch.tanh(0.8 * inputs[:, 0] - 0.6 * inputs[:, 1])
        labels = (targets > 0).long()
        model, epochs = fit_regressor_ensemble(
            inputs[:96], ratings[:96], targets[:96], 8, (32, 16), 20, 42, "cpu", 0.005,
            dropout=0.0, batch_size=32, binary_labels=labels[:96], binary_aux_weight=0.15,
        )
        self.assertEqual(len(model.members), 1)
        self.assertEqual(epochs, [20])
        preds = model(inputs[96:], ratings[96:])
        metrics = regression_metrics(preds, targets[96:], binary_labels=labels[96:])
        self.assertGreater(metrics["spearman"], 0.85)
        self.assertGreater(metrics["roc_auc"], 0.90)

    def test_direct_bce_bt_ignores_bootstrap_targets_and_converges(self):
        rng = torch.Generator().manual_seed(2026)
        inputs = torch.randn(160, 10, generator=rng)
        ratings = torch.randint(4, (160,), generator=rng)
        true_score = 4.0 * inputs[:, 0] - 3.0 * inputs[:, 1]
        labels = (true_score > 0).long()
        labels[:20] = -1  # Unlabelled external images participating via Arena matches only.
        left, right = torch.randint(120, (2, 80), generator=rng)
        pairs = (left, right, (true_score[left] > true_score[right]).float())
        for members in (1, 2):
            with self.subTest(members=members):
                # Targets are deliberately zeroed out to prove zero dependence on Tiny MLP / init_elo.
                zeros = torch.zeros(120)
                model, epochs = fit_regressor_ensemble(
                    inputs[:120], ratings[:120], zeros, 8, (32, 16), 25, 42, "cpu", 0.005,
                    member_count=members, dropout=0.0, batch_size=32, pair_indices=pairs, pairwise_weight=0.5,
                    binary_labels=labels[:120], objective="direct", label_smoothing=0.05, logit_l2=0.005,
                )
                self.assertEqual(len(model.members), members)
                self.assertEqual(epochs, [25] * members)
                preds = model(inputs[120:], ratings[120:])
                self.assertTrue(torch.isfinite(preds).all())
                metrics = regression_metrics(preds, true_score[120:], binary_labels=labels[120:])
                self.assertGreater(metrics["roc_auc"], 0.92)
                self.assertGreater(metrics["spearman"], 0.85)

    def test_direct_pair_only_zero_l2_and_sparse_validation_stay_safe(self):
        rng = torch.Generator().manual_seed(314)
        inputs = torch.randn(4, 6, generator=rng)
        ratings = torch.zeros(4, dtype=torch.long)
        zeros = torch.zeros(4)
        one_pair = (torch.tensor([0]), torch.tensor([1]), torch.tensor([1.0]))
        for members in (1, 2):
            model, epochs = fit_regressor_ensemble(
                inputs, ratings, zeros, 4, (8,), 2, 7, "cpu", 1e-3,
                member_count=members, dropout=0.0, batch_size=2, pair_indices=one_pair,
                pairwise_weight=0.5, binary_labels=None, objective="direct", logit_l2=0.0,
            )
            self.assertEqual(epochs, [2] * members)
            self.assertTrue(torch.isfinite(model(inputs, ratings)).all())

        # Adaptive direct mode must never depend on valid_targets when validation has no labels or pairs.
        tr_inputs = torch.randn(10, 6, generator=rng)
        tr_ratings = torch.zeros(10, dtype=torch.long)
        tr_labels = torch.tensor([0, 1, 0, 1, 0, 1, 0, 1, -1, -1])
        groups = [[i] for i in range(10)]
        with patch("import_regressor.DEFAULT_REGRESSOR_DIRECT_FALLBACK_EPOCHS", 3):
            m1, e1 = fit_regressor_ensemble(
                tr_inputs, tr_ratings, torch.zeros(10), 4, (8,), None, 7, "cpu", 1e-3,
                member_count=1, dropout=0.0, batch_size=4, binary_labels=tr_labels,
                objective="direct", groups=groups,
            )
            m2, e2 = fit_regressor_ensemble(
                tr_inputs, tr_ratings, torch.linspace(-9, 9, 10), 4, (8,), None, 7, "cpu", 1e-3,
                member_count=1, dropout=0.0, batch_size=4, binary_labels=tr_labels,
                objective="direct", groups=groups,
            )
        self.assertEqual(e1, e2)
        for k in m1.state_dict():
            torch.testing.assert_close(m1.state_dict()[k], m2.state_dict()[k])

    def test_direct_validation_metric_is_scale_invariant(self):
        from import_regressor import _direct_validation_metric

        u = torch.tensor([-2.0, -0.5, 0.2, 1.5, 0.8, -1.2])
        labels = torch.tensor([0.0, 0.0, 1.0, 1.0, 0.0, 1.0])  # Contains deliberate label noise.
        pairs = (torch.tensor([3, 2, 0]), torch.tensor([0, 1, 5]), torch.tensor([1.0, 1.0, 0.0]))
        s = torch.tensor(0.0)
        b = torch.tensor(0.0)
        m1 = _direct_validation_metric(u, labels, pairs, 0.5, s, b)
        m10 = _direct_validation_metric(u * 10.0 + 3.0, labels, pairs, 0.5, s, b)
        self.assertAlmostEqual(m1, m10, places=12)
        # Pair-only mode is also scale- and shift-invariant.
        p1 = _direct_validation_metric(u, None, pairs, 0.5, s, b)
        p10 = _direct_validation_metric(u * 10.0 - 4.0, None, pairs, 0.5, s, b)
        self.assertAlmostEqual(p1, p10, places=7)

    def test_direct_input_dropout_auto_pos_weight_and_bias_bake(self):
        from import_regressor import _auto_pos_weight, _drop_visual_features

        self.assertAlmostEqual(_auto_pos_weight(torch.tensor([1, 1, 1, 0])), 1 / 3)
        self.assertEqual(_auto_pos_weight(torch.tensor([1] * 100 + [0])), 0.25)
        self.assertEqual(_auto_pos_weight(torch.tensor([1, -1, -1])), 1.0)
        xb = torch.ones(4, 10)
        dropped = _drop_visual_features(xb, 8, 0.5)
        # X/Y tail columns (last 2) must never be dropped.
        torch.testing.assert_close(dropped[:, 8:], torch.ones(4, 2))

        rng = torch.Generator().manual_seed(99)
        inputs = torch.randn(160, 10, generator=rng)
        ratings = torch.zeros(160, dtype=torch.long)
        # Imbalanced 80% positive dataset to verify class-balanced pos_weight + bias baking centers predictions.
        labels = (inputs[:, 0] > -0.85).long()
        model, _ = fit_regressor_ensemble(
            inputs, ratings, torch.zeros(160), 8, (32, 16), 25, 42, "cpu", 0.005,
            member_count=1, dropout=0.1, batch_size=32, pairwise_weight=0.0,
            binary_labels=labels, objective="direct", input_dropout=0.25,
        )
        with torch.no_grad():
            scores = model(inputs, ratings).squeeze(1)
        thr, _ = choose_regression_threshold(scores, labels)
        self.assertTrue(-4.0 < thr < 4.0, f"expected centered threshold after bias bake, got {thr}")

    def test_relative_ordering_metrics_are_monotone_invariant(self):
        # 20 items: first 12 have >=3 matches, mixed positive/negative labels.
        targets = torch.linspace(-8.0, 9.0, 20)
        preds = targets + torch.tensor([
            0.2, -0.4, 0.8, -0.1, 1.5, -1.2, 0.3, 0.0, -0.6, 0.5,
            -0.3, 0.4, 0.1, -0.7, 0.9, -0.2, 0.6, -0.5, 0.2, -0.1,
        ])
        counts = torch.tensor([5, 4, 3, 6, 3, 4, 3, 5, 3, 4, 3, 8, 2, 1, 1, 1, 0, 0, 0, 0])
        labels = torch.tensor([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1])

        base = regression_metrics(preds, targets, matches_counts=counts, binary_labels=labels, threshold=0.0)
        shifted = regression_metrics(preds * 3.7 - 12.0, targets * 0.5 + 4.0, matches_counts=counts,
                                     binary_labels=labels, threshold=0.0)
        warped = regression_metrics(torch.exp(preds / 5.0), torch.exp(targets / 6.0), matches_counts=counts,
                                    binary_labels=labels, threshold=0.0)

        self.assertEqual(base["reliable_images"], 12)
        self.assertEqual(base["pos_compared_images"], 9)
        self.assertEqual(base["pos_reliable_images"], 6)
        self.assertGreater(base["reliable_spearman"], 0.8)
        self.assertGreater(base["reliable_kendall"], 0.6)
        self.assertGreater(base["reliable_ndcg_at_k"]["20"], 0.85)
        self.assertGreater(base["ndcg_at_k"]["20"], 0.8)
        self.assertIsNotNone(base["top10_overlap"])
        self.assertIsNotNone(base["pos_compared_spearman"])
        self.assertIsNotNone(base["pos_compared_kendall"])
        self.assertIsNotNone(base["pos_reliable_spearman"])

        for variant in (shifted, warped):
            for key in (
                "compared_spearman", "compared_kendall", "reliable_spearman", "reliable_kendall",
                "top10_overlap", "pos_compared_spearman", "pos_compared_kendall", "pos_reliable_spearman",
            ):
                self.assertAlmostEqual(base[key], variant[key], places=10, msg=f"mismatch on {key}")
            for k in ("20", "50", "100"):
                self.assertAlmostEqual(base["reliable_ndcg_at_k"][k], variant["reliable_ndcg_at_k"][k], places=10)
                self.assertAlmostEqual(base["ndcg_at_k"][k], variant["ndcg_at_k"][k], places=10)

    def test_pairwise_ordering_slices_and_severe_inversions(self):
        md5s = [f"{i:032x}" for i in range(1, 11)]
        # Strictly increasing scores: md5s[0] lowest (pct=0.0), md5s[9] highest (pct=1.0).
        scores = {md5: float(i) for i, md5 in enumerate(md5s)}
        warped = {md5: math.exp(score / 3.0) - 5.0 for md5, score in scores.items()}
        elos = {md5: 1300.0 + 40.0 * i for i, md5 in enumerate(md5s)}
        matches = [
            match(md5s[9], md5s[0], "left"),   # correct, |ΔElo|=360
            match(md5s[1], md5s[8], "left"),   # severe inversion (Δpct=7/9 >= 0.20), |ΔElo|=280
            match(md5s[4], md5s[5], "left"),   # mild inversion (Δpct=1/9 < 0.20), |ΔElo|=40
            match(md5s[6], md5s[7], "right"),  # correct, |ΔElo|=40
        ]
        all_stats = pairwise_match_accuracy(scores, matches)
        warped_stats = pairwise_match_accuracy(warped, matches)
        self.assertEqual(all_stats, warped_stats)
        self.assertEqual(all_stats["matches"], 4)
        self.assertAlmostEqual(all_stats["accuracy"], 0.5)
        self.assertEqual(all_stats["severe_inversions"], 1)
        self.assertAlmostEqual(all_stats["severe_inversion_rate"], 0.25)

        conf = pairwise_match_accuracy(scores, matches, elo_by_md5=elos, min_elo_gap=100.0)
        self.assertEqual(conf["matches"], 2)
        self.assertAlmostEqual(conf["accuracy"], 0.5)
        self.assertAlmostEqual(conf["severe_inversion_rate"], 0.5)

        anchor = pairwise_match_accuracy(scores, matches, require_one_in={md5s[0], md5s[8]})
        self.assertEqual(anchor["matches"], 2)
        self.assertAlmostEqual(anchor["accuracy"], 0.5)

        fold_map = {md5s[9]: 1, md5s[0]: 1, md5s[1]: 1, md5s[8]: 2, md5s[4]: 2, md5s[5]: 2, md5s[6]: 1, md5s[7]: 2}
        within = pairwise_match_accuracy(scores, matches, same_group=fold_map)
        self.assertEqual(within["matches"], 2)
        self.assertAlmostEqual(within["accuracy"], 0.5)

        pos = pairwise_match_accuracy(scores, matches, allowed_md5s={md5s[4], md5s[5], md5s[6], md5s[7]})
        self.assertEqual(pos["matches"], 2)
        self.assertAlmostEqual(pos["accuracy"], 0.5)

    def test_cross_subset_pairs_degree_weights_and_smoothing(self):
        from import_regressor import (
            _direct_validation_metric,
            _pair_degree_weights,
            _smooth_pair_targets,
            cross_subset_pairs,
        )

        # Nodes 0,1,2 in train; 3,4 in valid.
        pairs = (
            torch.tensor([0, 3, 1, 3, 2]),
            torch.tensor([1, 0, 4, 4, 3]),
            torch.tensor([1.0, 1.0, 1.0, 0.0, 0.5]),
        )
        cross = cross_subset_pairs(pairs, train_indices=[0, 1, 2], valid_indices=[3, 4], size=5)
        self.assertIsNotNone(cross)
        val_idx, compact_anchor, val_won, unique_anchors = cross
        # Expected cross matches: (3 vs 0 -> val 0 won=1.0), (1 vs 4 -> val 1 won=0.0), (2 vs 3 -> val 0 won=0.5).
        self.assertEqual(len(val_idx), 3)
        decoded = sorted(
            (int(val_idx[i]), int(unique_anchors[compact_anchor[i]]), round(float(val_won[i]), 3))
            for i in range(len(val_idx))
        )
        self.assertEqual(decoded, [(0, 0, 1.0), (0, 2, 0.5), (1, 1, 0.0)])

        # Degree weights: hub node 0 appears 6 times, leaves appear once; mean must be 1.0.
        left = torch.tensor([0, 0, 0, 0, 0, 0, 7])
        right = torch.tensor([1, 2, 3, 4, 5, 6, 8])
        w = _pair_degree_weights(left, right, 9)
        self.assertAlmostEqual(float(w.mean().item()), 1.0, places=5)
        self.assertGreater(float(w[6].item()), float(w[0].item()))

        # Pair target smoothing preserves 0.5 draws exactly.
        smoothed = _smooth_pair_targets(torch.tensor([0.0, 0.5, 1.0]), 0.05)
        torch.testing.assert_close(smoothed, torch.tensor([0.025, 0.5, 0.975]))

        # Early stopping metric with cross_pairs is scale/shift invariant and responds to pairwise_weight > 1.
        u_val = torch.tensor([-1.0, 2.0, -0.5, 1.5])
        u_anc = torch.tensor([0.0, 1.0])
        labels = torch.tensor([0.0, 1.0, 0.0, 1.0])  # perfect bin_err = 0.0
        cp = (torch.tensor([0, 1]), torch.tensor([0, 1]), torch.tensor([1.0, 0.0]))  # both wrong -> pair_err = 1.0
        s, b = torch.tensor(0.0), torch.tensor(0.0)
        m_pw1 = _direct_validation_metric(u_val, labels, None, 1.0, s, b, cross_pairs=cp, u_anchors=u_anc)
        m_pw1_scaled = _direct_validation_metric(
            u_val * 7.0 - 3.0, labels, None, 1.0, s, b, cross_pairs=cp, u_anchors=u_anc * 7.0 - 3.0,
        )
        m_pw3 = _direct_validation_metric(u_val, labels, None, 3.0, s, b, cross_pairs=cp, u_anchors=u_anc)
        self.assertAlmostEqual(m_pw1, m_pw1_scaled, places=12)
        self.assertGreater(m_pw3, m_pw1)

    def test_two_head_validation_with_only_cross_subset_draws(self):
        cross = (torch.tensor([0, 1]), torch.tensor([1, 0]), torch.tensor([.5, .5]))

        def metric(gap):
            return _two_head_validation_metric(
                torch.zeros(2), torch.tensor([1., -1.]) + gap, None, None, 1.,
                cross_pairs=cross, rank_anchors=torch.tensor([-1., 1.]),
            )

        self.assertAlmostEqual(metric(0.), math.log(2.), places=6)
        self.assertGreater(metric(2.), metric(0.))
        self.assertAlmostEqual(metric(-2.), metric(2.), places=6)

    def test_unknown_rating_fallback_ignores_only_inactive_rows(self):
        data = (torch.arange(16.).reshape(4, 4), torch.tensor([0, 1, RATINGS.index("unknown"), 2]), torch.zeros(4))
        labels = torch.tensor([0, 1, -1, -1])
        pair = (torch.tensor([2]), torch.tensor([0]), torch.tensor([1.]))
        for fit, options in (
            (fit_two_head_member, {}),
            (fit_regressor_member, {"objective": "direct"}),
            (_fit_regressor_ensemble_batched, {"objective": "direct", "member_count": 2}),
        ):
            for pairs in (None, pair):
                with self.subTest(fit=fit.__name__, played=pairs is not None):
                    result, _ = fit(
                        data, 2, (4,), 1, 42, "cpu", 1e-3, None,
                        binary_labels=labels, pair_indices=pairs, **options,
                    )
                    for member in result if isinstance(result, list) else [result]:
                        self.assertEqual(bool(member.rating.weight[-1].any()), pairs is not None)

    def test_direct_training_skips_unlabelled_unplayed_rows_from_batches(self):
        from import_regressor import _active_batch_indices, _training_batches, fit_two_head_member

        labels = torch.tensor([1.0, 0.0, -1.0, -1.0, -1.0, -1.0])
        pairs = (torch.tensor([0, 3]), torch.tensor([1, 0]), torch.tensor([1.0, 0.0]))
        active = _active_batch_indices(6, labels, pairs, direct=True)
        self.assertIsNotNone(active)
        self.assertEqual(active.tolist(), [0, 1, 3])
        self.assertIsNone(_active_batch_indices(6, labels, pairs, direct=False))

        gen = torch.Generator().manual_seed(7)
        seen_rows, seen_pairs = [], []
        for batch, selected in _training_batches(6, 2, 2, gen, torch.device("cpu"), active_indices=active):
            seen_rows.extend(batch.tolist())
            if selected is not None:
                seen_pairs.extend(selected.tolist())
        self.assertEqual(sorted(seen_rows), [0, 1, 3])
        self.assertEqual(sorted(seen_pairs), [0, 1])

        # Appending unlabelled unplayed rows leaves two-head training weights identical.
        torch.manual_seed(11)
        x_base = torch.randn(12, 10)
        r_base = torch.randint(0, 4, (12,))
        t_base = torch.linspace(-5.0, 5.0, 12)
        y_base = torch.tensor([0, 1] * 6, dtype=torch.long)
        p_base = (torch.tensor([0, 2, 4, 6]), torch.tensor([1, 3, 5, 7]), torch.tensor([1.0, 0.0, 1.0, 0.0]))

        m1, _ = fit_two_head_member(
            (x_base, r_base, t_base), 8, (16,), 4, 42, torch.device("cpu"), 1e-2, None,
            batch_size=4, pair_indices=p_base, pairwise_weight=1.0, binary_labels=y_base,
            dropout=0.0, meta_dropout=0.0, input_dropout=0.0,
        )
        x_ext = torch.cat((x_base, torch.randn(8, 10)))
        r_ext = torch.cat((r_base, torch.full((8,), RATINGS.index("unknown"))))
        t_ext = torch.cat((t_base, torch.zeros(8)))
        y_ext = torch.cat((y_base, torch.full((8,), -1, dtype=torch.long)))
        m2, _ = fit_two_head_member(
            (x_ext, r_ext, t_ext), 8, (16,), 4, 42, torch.device("cpu"), 1e-2, None,
            batch_size=4, pair_indices=p_base, pairwise_weight=1.0, binary_labels=y_ext,
            dropout=0.0, meta_dropout=0.0, input_dropout=0.0,
        )
        for key in m1.state_dict():
            torch.testing.assert_close(m1.state_dict()[key], m2.state_dict()[key])
