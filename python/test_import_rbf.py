import unittest

import torch

from import_model import import_kernel_features
from import_rbf import KERNEL, RIDGE, fit_joint_rbf, prepare_joint_rbf


class JointRBFTest(unittest.TestCase):
    def test_shared_kernel_matches_independent_fold_and_norm_cache_reloads(self):
        x = torch.randn(19, 1794, generator=torch.Generator().manual_seed(42))
        r = torch.arange(len(x)) % 5
        y = (r < 2).float()
        train = [8, 1, 11, 4, 18, 7, 5]
        shared = fit_joint_rbf(x, r, y, prepared=prepare_joint_rbf(x, r), indices=train)
        separate = fit_joint_rbf(x[train], r[train], y[train])
        torch.testing.assert_close(shared.mean_logits(x, r), separate.mean_logits(x, r))
        state = separate.state_dict()
        self.assertNotIn('support_norms', state)
        state['support'] = state['support'] * .75
        shared.load_state_dict(state)
        torch.testing.assert_close(shared.support_norms, state['support'].square().sum(1))

    def test_fit_matches_dense_reference_and_production_features(self):
        rng = torch.Generator().manual_seed(11)
        # Correlated embeddings exercise off-diagonal kernel entries.
        inputs = torch.randn(20, 1794, generator=rng) * .1
        inputs[:, :-2] += torch.randn(1792, generator=rng)
        ratings = torch.arange(len(inputs)) % 5
        targets = (ratings > 1).float()
        model = fit_joint_rbf(inputs, ratings, targets)
        support = import_kernel_features(inputs, ratings, dino_dim=768, xy_scale=.2, rating_scale=.12)
        torch.testing.assert_close(model.support, support)
        kernel = (-KERNEL['gamma'] * torch.cdist(support.double(), support.double()).square()).exp()
        alpha = torch.linalg.solve(kernel + RIDGE * torch.eye(len(inputs)), targets.double() - targets.mean())
        expected = kernel @ alpha + targets.mean()
        torch.testing.assert_close(model.mean_logits(inputs, ratings).flatten().double(), expected,
                                   atol=3e-4, rtol=3e-4)
