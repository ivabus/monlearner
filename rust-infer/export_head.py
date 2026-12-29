"""Export a Python checkpoint as a Rust inference asset."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parent.parent
RUST_ROOT = ROOT / "rust-infer"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--architecture", choices=("0.1", "0.2", "0.3", "0.5", "0.6", "0.7"))
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--import-checkpoint", type=Path, help="Export a standalone or X/Y-dependent import model.")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    default_architecture = args.architecture or "0.3"
    checkpoint = ROOT / f"head-v{default_architecture}.pt"
    checkpoint = args.import_checkpoint or args.checkpoint or (checkpoint if checkpoint.is_file() else ROOT / "head.pt")
    suffix = "import" if args.import_checkpoint else f"v{default_architecture}"
    output = args.output or RUST_ROOT / f"dist/monlearner-head-{suffix}.safetensors"
    for source in (checkpoint, args.checkpoint):
        if source is not None and (
            output.resolve() == source.resolve() or (output.exists() and source.exists() and output.samefile(source))
        ):
            parser.error("Output must differ from the input checkpoint.")
    if args.import_checkpoint is None and args.architecture in ("0.6", "0.7"):
        parser.error(f"v{args.architecture} requires --import-checkpoint with an import regressor.")
    torch.set_num_threads(4)
    with checkpoint.open("rb") as stream:
        fingerprint = hashlib.file_digest(stream, "sha256").hexdigest()
        stream.seek(0)
        saved = torch.load(stream, map_location="cpu", weights_only=True)
    recommendation = saved if args.import_checkpoint else None
    standalone = (
        isinstance(recommendation, dict)
        and recommendation.get("score_model") is None
        and type(recommendation.get("xy_dim", 0)) is int
        and recommendation.get("xy_dim", 0) == 0
    )
    if args.architecture is None:
        args.architecture = default_architecture
        if standalone:
            args.architecture = "0.7"
        elif args.checkpoint and args.import_checkpoint:
            args.architecture = "0.6"
    if args.checkpoint and args.import_checkpoint and args.architecture != "0.6":
        parser.error("--checkpoint and --import-checkpoint can be combined only for v0.6.")
    spec = json.loads((RUST_ROOT / f"model/architecture-v{args.architecture}.json").read_text(encoding="utf-8"))
    if recommendation is not None:
        if not isinstance(recommendation, dict) or recommendation.get("kind") != "streaming-import-v1":
            parser.error("Provide a checkpoint created by train-import.")
        if args.architecture == "0.6" and recommendation.get("import_architecture") not in (
            "xy-style-import-regressor-v1",
            "two-head-import-regressor-v1",
        ):
            parser.error("v0.6 requires an xy-style-import-regressor-v1 or two-head-import-regressor-v1 checkpoint.")
        if args.architecture == "0.7":
            encoder = recommendation.get("encoder_signature") or recommendation.get("encoder")
            if (
                not standalone or recommendation.get("import_architecture") != "two-head-import-regressor-v1"
                or recommendation.get("architecture_version", "0.7") != "0.7"
                or encoder != spec["encoder_signature"]
                or recommendation.get("feature_dim", spec["head_inputs"]) != spec["head_inputs"]
                or recommendation.get("has_xy", False) is not False
                or recommendation.get("has_rank", True) is not True
                or recommendation.get("score_mode", "regression") != "regression"
            ):
                parser.error("v0.7 requires a compatible standalone two-head-import-regressor-v1 checkpoint.")
        saved = recommendation.get("score_model")
    inputs = spec["head_inputs"]
    tensors = {}
    metadata = {
        "architecture": spec["version"],
        "head_format": spec["head_format"],
        "encoder_signature": spec["encoder_signature"],
        "python_checkpoint_sha256": fingerprint,
    }

    def store_layer(state, source, target, n_in, n_out):
        for field, shape in (("weight", (n_out, n_in)), ("bias", (n_out,))):
            key = f"{source}.{field}"
            tensor = state.get(key)
            if tensor is None or tensor.shape != shape or tensor.dtype != torch.float32 or not torch.isfinite(tensor).all():
                parser.error(f"Invalid v{spec['version']} head tensor {key}.")
            tensors[f"{target}.{field}"] = tensor.contiguous()

    def store_tensor(state, source, target, shape):
        tensor = state.get(source)
        if tensor is None or tensor.shape != shape or tensor.dtype != torch.float32 or not torch.isfinite(tensor).all():
            parser.error(f"Invalid v{spec['version']} head tensor {source}.")
        tensors[target] = tensor.contiguous()

    def read_platt(calibration):
        if not isinstance(calibration, dict) or calibration.get("kind", "platt") != "platt":
            parser.error("Invalid Platt calibration format.")
        slope, bias = calibration.get("slope"), calibration.get("bias")
        if (type(slope) not in (int, float) or not math.isfinite(slope) or slope <= 0
                or type(bias) not in (int, float) or not math.isfinite(bias)):
            parser.error("Invalid Platt calibration parameters.")
        return slope, bias

    def xy_weights(checkpoint):
        if (
            not isinstance(checkpoint, dict)
            or checkpoint.get("encoder") != spec["encoder_signature"]
            or any(checkpoint.get(key) != spec[key] for key in ("backbone", "image_size", "blocks", "head_kind"))
            or (args.architecture != "0.1"
                and checkpoint.get("architecture_version") != spec.get("xy_version", spec["version"]))
        ):
            parser.error(f"Checkpoint must match the frozen MonLearner v{spec['version']} architecture.")
        return checkpoint["head"]

    if args.architecture != "0.7":
        trained = xy_weights(saved)
        if args.architecture == "0.1":
            layers = [("1", "head", inputs, spec["head_outputs"])]
        else:
            hidden = spec["head_hidden"]
            layers = [
                (f"{axis}.{index}", f"{axis}.{index}", n_in, n_out)
                for axis in ("x", "y")
                for index, n_in, n_out in ((1, inputs, hidden), (4, hidden, hidden), (7, hidden, 1))
            ]
        for source, target, n_in, n_out in layers:
            store_layer(trained, source, target, n_in, n_out)
        if args.checkpoint and args.import_checkpoint:
            separate = xy_weights(torch.load(args.checkpoint, map_location="cpu", weights_only=True))
            if separate.keys() != trained.keys() or any(
                separate[key].dtype != tensor.dtype or not torch.equal(separate[key], tensor)
                for key, tensor in trained.items()
            ):
                parser.error("The X/Y checkpoint must match the import model's frozen X/Y weights.")
    if args.architecture == "0.5" and recommendation is None:
        parser.error("v0.5 requires --import-checkpoint with a kernel-ridge import model.")
    if recommendation is not None:
        score_min, score_max = (-10, 10) if args.architecture in ("0.6", "0.7") else (0, 1)

        def score_float(value, field):
            if type(value) not in (int, float) or not score_min <= value <= score_max:
                parser.error(f"Invalid import {field}.")
            return float(value)

        threshold = recommendation.get("threshold")
        if threshold is None and args.architecture in ("0.6", "0.7"):
            threshold = 0.0
        threshold = score_float(threshold, "threshold")
        metadata["import_threshold"] = json.dumps(float(threshold))
        band = recommendation.get("uncertainty_band")
        if band is not None:
            if not isinstance(band, (list, tuple)) or len(band) != 2:
                parser.error("Invalid import uncertainty band.")
            band = [score_float(value, "uncertainty band") for value in band]
            if not band[0] <= threshold <= band[1]:
                parser.error("Invalid import uncertainty band.")
            metadata["import_band"] = json.dumps(band)
        elif args.architecture == "0.7":
            metadata["import_band"] = "null"
    if args.architecture in ("0.6", "0.7"):
        widths = recommendation.get("hidden_widths")
        members = recommendation.get("ensemble_size")
        if not isinstance(widths, list) or not widths or any(type(w) is not int or w < 1 for w in widths):
            parser.error("Invalid import regressor widths.")
        if type(members) is not int or not 1 <= members <= 16:
            parser.error("Invalid import regressor ensemble size.")
        classifier = recommendation.get("image_rating")
        if args.architecture == "0.6" or classifier is not None:
            if (not isinstance(classifier, dict) or classifier.get("kind") != "monbooru-image-rating-v1"
                    or classifier.get("encoder_signature") != spec["encoder_signature"]
                    or classifier.get("feature_dim") != inputs
                    or tuple(classifier.get("classes") or ()) != ("general", "sensitive", "questionable", "explicit")
                    or not isinstance(classifier.get("model"), dict)):
                parser.error(f"v{args.architecture} requires a compatible visual rating classifier.")
            rating_widths = classifier.get("widths")
            if not isinstance(rating_widths, (list, tuple)) or any(type(w) is not int or w < 1 for w in rating_widths):
                parser.error("Invalid visual rating widths.")
            for i, (n_in, n_out) in enumerate(zip([inputs, *rating_widths], [*rating_widths, 4], strict=True)):
                store_layer(classifier["model"], str(i * 3), f"image_rating.{i * 3}", n_in, n_out)
            metadata["image_rating_widths"] = json.dumps(rating_widths)
        state = recommendation.get("model")
        if not isinstance(state, dict):
            parser.error("Missing import regressor weights.")
        arch_name = recommendation.get("import_architecture")
        if arch_name == "two-head-import-regressor-v1":
            meta_widths = recommendation.get("meta_widths")
            is_v07 = args.architecture == "0.7"
            if (
                not isinstance(meta_widths, list) or (not meta_widths and not is_v07)
                or any(type(w) is not int or w < 1 for w in meta_widths)
            ):
                parser.error("Invalid two-head meta_widths.")
            xy_dim = 0 if is_v07 else 2
            for member in range(members):
                prefix = f"members.{member}"
                target = f"import.m{member}" if is_v07 else f"import.{prefix}"
                store_tensor(state, f"{prefix}.rating.weight", f"{target}.rating.weight", (5, 4))
                trunk_in = inputs + xy_dim + 5 + 4
                for i, (n_in, n_out) in enumerate(zip([trunk_in, *widths[:-1]], widths, strict=True)):
                    layer = f"trunk.{i * 3 + 1}"
                    store_layer(state, f"{prefix}.{layer}", f"{target}.{layer}", n_in, n_out)
                store_layer(state, f"{prefix}.rank_head", f"{target}.rank_head", widths[-1], 1)
                meta_target = "meta" if is_v07 else "meta_head"
                for i, (n_in, n_out) in enumerate(zip([xy_dim + 1 + 5, *meta_widths], [*meta_widths, 1], strict=True)):
                    index = i * 3 + 1
                    store_layer(state, f"{prefix}.meta_head.{index}", f"{target}.{meta_target}.{index}", n_in, n_out)
                residual_target = "residual" if is_v07 else "import_residual"
                store_layer(state, f"{prefix}.import_residual", f"{target}.{residual_target}", widths[-1], 1)
            if len(state) != sum(key.startswith("import.") for key in tensors):
                parser.error("Two-head regressor weights do not match ensemble_size, hidden_widths and meta_widths.")
            if is_v07:
                calibration = recommendation.get("import_calibration")
                if calibration is None:
                    calibration = recommendation.get("calibration")
                if calibration is None:
                    calibration = {"a": 1.0, "b": 0.0}
                if not isinstance(calibration, dict) or any(
                    type(calibration.get(key)) not in (int, float) or not math.isfinite(calibration[key])
                    for key in ("a", "b")
                ):
                    parser.error("Invalid affine import calibration.")
                revision = recommendation.get("revision") or fingerprint
                if not isinstance(revision, str):
                    parser.error("Invalid import checkpoint revision.")
                metadata.update(
                    architecture_version=spec["version"],
                    has_xy="false",
                    xy_dim=str(xy_dim),
                    has_rank="true",
                    import_architecture=arch_name,
                    import_score_mode="regression",
                    import_calibration=json.dumps({key: calibration[key] for key in ("a", "b")}),
                    hidden_widths=json.dumps(widths),
                    meta_widths=json.dumps(meta_widths),
                    ensemble_size=str(members),
                    revision=revision,
                )
            else:
                metadata.update(
                    import_widths=json.dumps(widths),
                    import_meta_widths=json.dumps(meta_widths),
                    import_rating=arch_name,
                    import_score_mode="regression",
                    import_regressor_members=str(members),
                )
        else:
            for member in range(members):
                prefix = f"members.{member}"
                store_tensor(state, f"{prefix}.rating.weight", f"import.{prefix}.rating.weight", (5, 4))
                for i, (n_in, n_out) in enumerate(zip([inputs + 2 + 5 + 4, *widths], [*widths, 1], strict=True)):
                    layer = f"{prefix}.head.{i * 3 + 1}"
                    store_layer(state, layer, f"import.{layer}", n_in, n_out)
            if set(state) != {key.removeprefix("import.") for key in tensors if key.startswith("import.")}:
                parser.error("Import regressor weights do not match ensemble_size and hidden_widths.")
            metadata.update(import_widths=json.dumps(widths),
                            import_rating="xy-style-import-regressor-v1", import_score_mode="regression",
                            import_regressor_members=str(members), image_rating_widths=json.dumps(rating_widths))
    elif recommendation is not None and args.architecture == "0.5":
        if recommendation.get("import_architecture") != "kernel-ridge-import-v1":
            parser.error("v0.5 requires a kernel-ridge import checkpoint.")
        if recommendation.get("kernel_approximation") is not None:
            parser.error("v0.5 requires full RBF, not a Nyström checkpoint.")
        kernel = recommendation.get("kernel", {})
        dim = kernel.get("dino_dim")
        names = ("gamma", "xy_scale", "rating_scale", "prior")
        if (dim != 768 or any(type(kernel.get(k)) not in (int, float) or not math.isfinite(kernel[k]) for k in names)
                or kernel["gamma"] <= 0 or min(kernel["xy_scale"], kernel["rating_scale"]) < 0):
            parser.error("Invalid RBF kernel parameters.")
        state = recommendation["model"]
        alpha = state.get("alpha")
        supports = len(alpha) if isinstance(alpha, torch.Tensor) and alpha.ndim == 1 else 0
        if not 0 < supports <= 65536 or len(recommendation.get("training_samples", [])) != supports:
            parser.error("Full RBF must have one support per training sample (at most 65,536).")
        store_tensor(state, "support", "import.support", (supports, inputs + 7))
        store_tensor(state, "alpha", "import.alpha", (supports,))
        slope, bias = read_platt(recommendation.get("calibration"))
        classifier = recommendation.get("image_rating") or {}
        widths = classifier.get("widths")
        if (classifier.get("kind") != "monbooru-image-rating-v1"
                or classifier.get("encoder_signature") != spec["encoder_signature"]
                or classifier.get("feature_dim") != inputs
                or tuple(classifier.get("classes", ())) != ("general", "sensitive", "questionable", "explicit")
                or not isinstance(widths, (list, tuple)) or any(type(w) is not int or w < 1 for w in widths)):
            parser.error("v0.5 requires a compatible visual rating classifier.")
        for i, (n_in, n_out) in enumerate(zip([inputs, *widths], [*widths, 4], strict=True)):
            store_layer(classifier["model"], str(i * 3), f"image_rating.{i * 3}", n_in, n_out)
        metadata.update(import_widths="[]", import_rating="kernel-ridge-import-v1",
                        image_rating_widths=json.dumps(widths),
                        import_kernel=json.dumps({k: kernel[k] for k in names} | {
                            "dino_dim": dim, "supports": supports, "slope": slope, "bias": bias,
                        }))
    elif recommendation is not None:
        widths = recommendation.get("hidden_widths", [256, 32])
        if not isinstance(widths, (list, tuple)) or any(type(width) is not int or width < 1 for width in widths):
            parser.error("Invalid import head widths.")
        architecture = recommendation.get("import_architecture")
        state = recommendation["model"]
        import_inputs = inputs + 2
        import_outputs = 1
        if architecture in ("rating-ensemble-v1", "stacked-visual-moe-v1", "calibrated-visual-moe-v1"):
            # Fold one-hot and the learned embedding into the first linear layer.
            # Block-diagonal layers preserve independent experts in a batched forward pass.
            stacked = architecture == "stacked-visual-moe-v1"
            calibrated = architecture == "calibrated-visual-moe-v1"
            moe = stacked or calibrated
            ensemble_platt = None
            member_count = 4 if moe else 3
            if moe:
                routing = recommendation.get("routing", {})
                if not widths or routing.get("cluster_count") != member_count or routing.get("neighbors") != 2:
                    parser.error("Expected four MoE experts with hidden layers and top-2 routing.")
                store_tensor(state, "center", "import.center", (inputs,))
                store_tensor(state, "centroids", "import.centroids", (member_count, inputs))
                import_outputs = member_count
            if stacked:
                stack = recommendation.get("stack", {})
                temperature = routing.get("temperature")
                if (stack.get("signal_source") != "mixture" or stack.get("use_context") is not True
                        or not isinstance(temperature, (int, float)) or not math.isfinite(temperature) or temperature <= 0):
                    parser.error("Expected a top-2, embedding and rating stack.")
                stack_widths = stack.get("hidden_widths", (32, 32))
                if (not isinstance(stack_widths, (list, tuple)) or not stack_widths
                        or any(type(width) is not int or width < 1 for width in stack_widths)):
                    parser.error("Invalid stacked MoE head widths.")
                metadata["import_moe_temperature"] = str(temperature)
                if tuple(stack_widths) != (32, 32):
                    metadata["import_stack_widths"] = json.dumps(stack_widths)
                for i, (n_in, n_out) in enumerate(zip([1 + inputs + 5, *stack_widths], [*stack_widths, 1], strict=True)):
                    store_layer(state, f"stack.head.{i * 3}", f"import.stack.{i * 3}", n_in, n_out)
            elif calibrated:
                metadata["import_moe_platt"] = json.dumps(read_platt(recommendation.get("calibration")))
            elif not widths or len(recommendation.get("ensemble_seeds") or ()) != member_count:
                parser.error("Expected three ensemble members with hidden layers.")
            elif (calibration := recommendation.get("calibration")) is not None:
                ensemble_platt = read_platt(calibration)
                metadata["import_ensemble_platt"] = json.dumps(ensemble_platt)
            members = []
            for member in range(member_count):
                prefix = f"members.{member}"
                embedding = state[f"{prefix}.rating.weight"]
                if embedding.shape != (5, 4):
                    parser.error("Invalid rating embedding shape.")
                weights = [state[f"{prefix}.head.{i * 3}.weight"] for i in range(len(widths) + 1)]
                biases = [state[f"{prefix}.head.{i * 3}.bias"] for i in range(len(widths) + 1)]
                first = weights[0]
                weights[0] = torch.cat((first[:, :import_inputs],
                    first[:, import_inputs:import_inputs + 5] + first[:, -4:] @ embedding.T), dim=1)
                members.append((weights, biases))
            packed = {}
            for i in range(len(widths) + 1):
                weights = [w[i] for w, _ in members]
                biases = [b[i] for _, b in members]
                average_output = i == len(widths) and not moe
                if average_output:
                    weight = torch.cat(weights, dim=1) / member_count
                    bias = torch.stack(biases).mean(dim=0)
                    if ensemble_platt is not None:
                        slope, shift = ensemble_platt
                        weight, bias = weight * slope, bias * slope + shift
                elif i == 0:
                    weight = torch.cat(weights)
                    bias = torch.cat(biases)
                else:
                    weight = torch.block_diag(*weights)
                    bias = torch.cat(biases)
                packed[f"{i * 3}.weight"] = weight
                packed[f"{i * 3}.bias"] = bias
            state = packed
            widths = [member_count * width for width in widths]
            import_inputs += 5
            metadata["import_rating"] = architecture
            classifier = recommendation.get("image_rating")
            if (
                not isinstance(classifier, dict)
                or classifier.get("kind") != "monbooru-image-rating-v1"
                or classifier.get("encoder_signature") != spec["encoder_signature"]
                or classifier.get("feature_dim") != inputs
                or tuple(classifier.get("classes", ())) != ("general", "sensitive", "questionable", "explicit")
            ):
                parser.error("The import head requires a compatible visual rating classifier.")
            rating_widths = classifier.get("widths")
            if not isinstance(rating_widths, (list, tuple)) or any(type(w) is not int or w < 1 for w in rating_widths):
                parser.error("Invalid visual rating widths.")
            metadata["image_rating_widths"] = json.dumps(rating_widths)
            for i, (n_in, n_out) in enumerate(zip([inputs, *rating_widths], [*rating_widths, 4], strict=True)):
                store_layer(classifier["model"], str(i * 3), f"image_rating.{i * 3}", n_in, n_out)
        elif architecture == "kernel-ridge-import-v1":
            parser.error("Use --architecture 0.5 for full RBF import checkpoints.")
        elif architecture is not None:
            parser.error("Unknown import architecture.")
        metadata["import_widths"] = json.dumps(widths)
        for index, (n_in, n_out) in enumerate(zip([import_inputs, *widths], [*widths, import_outputs], strict=True)):
            store_layer(state, str(index * 3), f"import.{index * 3}", n_in, n_out)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        path = Path(temp) / "head.safetensors"
        save_file(tensors, path, metadata=metadata)
        limit_mib = 512 if args.architecture in ("0.5", "0.6", "0.7") else 24
        if path.stat().st_size > limit_mib * 1024 * 1024:
            parser.error(f"Exported head exceeds the Rust limit of {limit_mib} MiB.")
        path.replace(output)
    print(f"Exported v{spec['version']} head to {output}")


if __name__ == "__main__":
    main()
