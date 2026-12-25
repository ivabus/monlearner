import torch
import torch.nn.functional as F

DEFAULT_ALPHAS = (0.03, 0.1, 0.3, 1.0, 3.0, 10.0)


def ridge_parameters(inputs, targets, alphas):
    """Fit an intercept and a pair of linear regressors for each regularization value."""
    dim = inputs.shape[1]
    features = F.layer_norm(inputs.double(), (dim,))
    feature_mean = features.mean(0)
    target_mean = targets.double().mean(0)
    x = features - feature_mean
    y = targets.double() - target_mean

    # Solve the smaller system, in feature space or sample space.
    if len(x) >= dim:
        gram, rhs = x.T @ x / dim, x.T @ y
        project = None
    else:
        gram, rhs = x @ x.T / dim, y
        project = x.T
    identity = torch.eye(len(gram), dtype=gram.dtype, device=gram.device)
    weights = []
    for alpha in alphas:
        solution = torch.linalg.solve(gram + alpha * identity, rhs)
        coefficients = solution if project is None else project @ solution
        weights.append(coefficients.T / dim)
    weights = torch.stack(weights)
    return weights, target_mean - weights @ feature_mean


def select_by_mae(weights, biases, validation, validation_targets):
    features = F.layer_norm(validation.double(), (validation.shape[1],))
    predicted = (features @ weights.transpose(1, 2) + biases[:, None]).clamp(0.0, 1.0)
    choices = (predicted - validation_targets).abs().mean(1).argmin(0)
    axes = torch.arange(validation_targets.shape[1], device=choices.device)
    return choices.tolist(), predicted[choices, :, axes].T


def select_ridge(inputs, targets, validation, validation_targets, alphas=DEFAULT_ALPHAS):
    weights, biases = ridge_parameters(inputs, targets, alphas)
    choices, best = select_by_mae(weights, biases, validation, validation_targets)
    return tuple(alphas[index] for index in choices), best
