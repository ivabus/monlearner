"""Full joint RBF for the production import architecture."""
import torch

from import_model import KernelRidgeImportHead, import_kernel_features

KERNEL = dict(dino_dim=768, xy_scale=.2, rating_scale=.12, gamma=2.5)
RIDGE = .2


@torch.no_grad()
def prepare_joint_rbf(inputs, ratings, progress=lambda _text: None):
    # Keep the dense fit on CPU; inference can still use CPU, CUDA or Metal.
    x = import_kernel_features(inputs.cpu(), ratings.cpu(), **{k: v for k, v in KERNEL.items() if k != 'gamma'})
    progress(f'Ядро · {len(x):,} опор · {len(x)**2 * x.element_size() / 2**20:.0f} МиБ · CPU')
    kernel = x.new_empty((len(x), len(x)))
    norms = x.square().sum(1)
    for i in range(0, len(x), 512):
        end = min(i + 512, len(x))
        dist = torch.addmm(norms[i:end, None] + norms, x[i:end], x.T, alpha=-2)
        kernel[i:end] = dist.clamp_min_(0).mul_(-KERNEL['gamma']).exp_()
        if i == 0 or i % 2048 == 0 or end == len(x):
            progress(f'Матрица ядра: {end:,} / {len(x):,}')
    kernel.diagonal().fill_(1 + RIDGE)
    return x, kernel


@torch.no_grad()
def fit_joint_rbf(inputs, ratings, targets, progress=lambda _text: None, *, prepared=None, indices=None):
    x, kernel = prepared if prepared is not None else prepare_joint_rbf(inputs, ratings, progress)
    y = targets.cpu().to(x.dtype)
    if indices is not None:
        idx = torch.as_tensor(indices, dtype=torch.long)
        x, y = x[idx], y[idx]
        # Mask held-out columns with zeros instead of allocating a second O(N²)
        # matrix for this fold. Only train rows participate in CG updates.
        full_direction = kernel.new_zeros(len(kernel))
    prior = y.mean().item()
    residual = y - prior
    direction = residual.clone()
    coeff = torch.zeros_like(y)
    square = residual.dot(residual)
    tolerance = float(square) * 1e-7
    for iteration in range(1, 301):
        if float(square) <= tolerance:
            break
        if iteration == 1 or iteration % 25 == 0:
            progress(f'Решение ridge: итерация {iteration}')
        if indices is None:
            product = kernel @ direction
        else:
            full_direction[idx] = direction
            product = (kernel @ full_direction)[idx]
        step = square / direction.dot(product)
        coeff.add_(step * direction)
        residual.sub_(step * product)
        next_square = residual.dot(residual)
        direction.mul_(next_square / square).add_(residual)
        square = next_square
    if not torch.isfinite(square) or float(square) > tolerance:
        raise ValueError('Решение RBF не сошлось.')
    model = KernelRidgeImportHead(inputs.shape[1] - 2, len(x), {"slope": 1., "bias": 0.}, **KERNEL, prior=prior)
    model.support.copy_(x)
    model.alpha.copy_(coeff)
    model.refresh_support_norms()
    return model
