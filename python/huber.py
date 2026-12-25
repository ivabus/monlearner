from itertools import product
from math import sqrt

import torch
import torch.nn.functional as F

from model import SCORE_MAX, SCORE_MIN
from ridge import ridge_parameters, select_by_mae

HUBER_OPTIONS = tuple(product((0.05, 0.15, 0.45, 1.35), (0.75, 1.5, 3.0)))


def huber_parameters(inputs, targets, options):
    dim = inputs.shape[1]
    scale = sqrt(dim)
    features = F.layer_norm(inputs.double(), (dim,))
    mean_feature = features.mean(0)
    mean_target = targets.double().mean(0)
    x = (features - mean_feature) / scale
    y = targets.double() - mean_target
    alphas = x.new_tensor([alpha for alpha, _ in options]).view(-1, 1, 1)
    deltas = x.new_tensor([delta for _, delta in options]).view(-1, 1, 1) / (SCORE_MAX - SCORE_MIN)

    # Start from the quadratic solution at the same regularization.
    unique_alphas = tuple(dict.fromkeys(alpha for alpha, _ in options))
    initial, _biases = ridge_parameters(inputs, targets, unique_alphas)
    indices = [unique_alphas.index(alpha) for alpha, _ in options]
    weights = torch.nn.Parameter(initial[indices].transpose(1, 2).contiguous() * scale)
    bias = torch.nn.Parameter(x.new_zeros((len(options), 1, y.shape[1])))
    optimizer = torch.optim.LBFGS(
        [weights, bias], max_iter=80, line_search_fn="strong_wolfe",
        tolerance_grad=1e-8, tolerance_change=1e-11,
    )

    def closure():
        optimizer.zero_grad(set_to_none=True)
        residual = (x @ weights + bias - y).abs()
        small = torch.minimum(residual, deltas)
        loss = (0.5 * small.square() + deltas * (residual - small)).sum()
        loss = loss + 0.5 * (alphas * weights.square()).sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    coefficients = weights.detach().transpose(1, 2) / scale
    intercepts = bias.detach().squeeze(1) + mean_target - coefficients @ mean_feature
    return coefficients, intercepts


def select_huber(inputs, targets, validation, validation_targets):
    weights, biases = huber_parameters(inputs, targets, HUBER_OPTIONS)
    choices, best = select_by_mae(weights, biases, validation, validation_targets)
    return tuple(HUBER_OPTIONS[index] for index in choices), best
