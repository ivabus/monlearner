"""Compact views of the prediction heads in the local inference worker."""

from contextlib import contextmanager

import torch
from torch import nn

from inference_graph import score_layer_shared
from import_model import EmbeddingRatingImportHead
from import_regressor import ImportRegressorEnsemble, TwoHeadRegressorEnsemble
from model import SeparateMLPHead


def color_limit(value):
    absolute = value.abs()
    return float(absolute.quantile(.98)) or float(absolute.max())


def tensor_view(name, value, operation=None):
    value = value.detach().to(device="cpu", dtype=torch.float32)
    if operation is None:
        rows, columns = value.reshape(1, -1).shape if value.ndim == 1 else value.shape
        height, width = min(rows, 48), min(columns, 112)
        matrix = value.reshape(rows, columns)
        if (height, width) != (rows, columns):
            high = nn.functional.adaptive_max_pool2d(matrix[None], (height, width))[0]
            low = -nn.functional.adaptive_max_pool2d(-matrix[None], (height, width))[0]
            matrix = torch.where(high >= -low, high, low)
    else:
        rows, columns = 1, value.numel()
        height, width = rows, columns
        matrix = value
    displayed = matrix.flatten()
    return {
        "name": name,
        "operation": operation,
        "shape": [rows, columns],
        "grid": [height, width],
        "range": [float(value.min()), float(value.max())],
        "limit": color_limit(displayed),
        "values": [float(f"{number:.5g}") for number in displayed.tolist()],
    }


def activation_view(name, value, operation, inputs):
    view = tensor_view(name, value, operation)
    if inputs is not None:
        vector = inputs.detach().to(device="cpu", dtype=torch.float32).flatten()
        view["input"] = {"values": vector.tolist(), "limit": color_limit(vector)}
    return view


def weight_tensors(kind, saved):
    if kind == "import":
        weights = dict(saved["model"])
        if classifier := saved.get("image_rating"):
            weights.update((f"image_rating.{name}", value) for name, value in classifier["model"].items())
        tensors = {
            name.removesuffix(".weight"): value
            for name, value in weights.items() if name.endswith(".weight")
        }
        return {"import": tensors}

    weights = [(name.removesuffix(".weight"), value) for name, value in saved["head"].items()
               if name.endswith(".weight")]
    if any(name.startswith("x.") for name, _ in weights):
        return {axis: {
            name[2:]: value for name, value in weights if name.startswith(f"{axis}.")
        } for axis in ("x", "y")}
    # Older heads have a shared trunk and a single linear layer with two output rows.
    (output_name, output), shared = weights[-1], weights[:-1]
    shared_tensors = {f"shared.{name}": value for name, value in shared}
    return {axis: {**shared_tensors, output_name: output[index:index + 1]}
            for index, axis in enumerate(("x", "y"))}


def connection_matrix(name, value):
    # Embedding lookup maps a category (stored row) to its feature coordinates.
    return value.T if name.endswith(".rating") else value


def weight_network(name, value):
    matrix = connection_matrix(name, value).float()
    rows, columns = matrix.shape
    inputs = torch.linspace(0, columns - 1, min(columns, 8)).round().long()
    outputs = torch.linspace(0, rows - 1, min(rows, 8)).round().long()
    links = matrix[outputs[:, None], inputs]
    absolute = matrix.abs()
    by_output = torch.arange(rows) * columns + absolute.argmax(dim=1)
    by_input = absolute.argmax(dim=0) * columns + torch.arange(columns)
    pairs = torch.cat((by_output, by_input)).unique()
    edge_outputs, edge_inputs = pairs // columns, pairs % columns
    return {
        "shape": [rows, columns],
        "inputs": inputs.tolist(),
        "outputs": outputs.tolist(),
        "values": links.flatten().tolist(),
        "limit": float(links.abs().amax()),
        "overview": {
            "inputs": edge_inputs.tolist(),
            "outputs": edge_outputs.tolist(),
            "values": matrix[edge_outputs, edge_inputs].tolist(),
            "limit": float(absolute.amax()),
        },
    }


def weight_views(tensors):
    views = {}
    for head, layers in tensors.items():
        views[head] = []
        for name, value in layers.items():
            view = tensor_view(name, value)
            if value.ndim == 2:
                view["network"] = weight_network(name, value)
            views[head].append(view)
    return views


@contextmanager
def capture_head(kind, head):
    recorded = {"import": []} if kind == "import" else {"x": [], "y": []}
    handles = []
    operations = (nn.Linear, nn.LayerNorm, nn.GELU, nn.Embedding, nn.Sigmoid, nn.Hardtanh)

    def watch(module, name, axis, index=None, operation=None):
        label = operation or type(module).__name__

        def capture(_module, inputs, output):
            value = output[0] if index is None else output[0, index:index + 1]
            entry = None
            if isinstance(module, (nn.Linear, nn.LayerNorm)):
                entry = inputs[0][0].detach()
            elif isinstance(module, nn.Embedding):
                entry = nn.functional.one_hot(inputs[0], module.num_embeddings)[0].detach()
            recorded[axis].append((name, value.detach(), label, entry))

        handles.append(module.register_forward_hook(capture))

    def watch_score(scorer, axis):
        separate = isinstance(scorer, SeparateMLPHead)
        branch = getattr(scorer, axis) if separate else scorer
        for name, module in branch.named_children():
            if isinstance(module, operations):
                shared = score_layer_shared(separate, module)
                index = None if separate or shared else ("x", "y").index(axis)
                watch(module, f"{'shared.' if shared else ''}{name}", axis, index)

    def capture_context(_module, inputs):
        recorded["import"].append(("context", inputs[0][0].detach(), "Concat", None))

    try:
        if kind == "import":
            regression = isinstance(head.regressor, (ImportRegressorEnsemble, TwoHeadRegressorEnsemble))
            if not isinstance(head.regressor, EmbeddingRatingImportHead):
                handles.append(head.regressor.register_forward_pre_hook(capture_context))
            for name, module in head.regressor.named_modules():
                if isinstance(module, operations) and (regression or not isinstance(module, nn.Sigmoid)):
                    watch(module, name, "import")
            operation = "Score" if regression else "Probability"
            watch(head.regressor, "output", "import", operation=operation)
        else:
            for axis in recorded:
                watch_score(head, axis)
        yield recorded
    finally:
        for handle in handles:
            handle.remove()

