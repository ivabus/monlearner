"""Export the MonLearner ONNX auto-tagger and its monbooru labels."""

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import onnx
import torch
from torch import nn

from model import SCORE_MAX, SCORE_MIN, FusionEncoder, denormalize, fuse_features, load_head, weights_path

ROOT = Path(__file__).resolve().parent.parent
LABELS = ("style", "quality")
FILL = (254, 252, 255)


def outer_fill(has_content, dim):
    # Keep fully matching lines inside the image. Only the outside runs are padding.
    count = has_content.to(torch.int32)
    return (count.cumsum(dim) == 0) | (count.flip((dim,)).cumsum(dim).flip((dim,)) == 0)


class AutoTagger(nn.Module):
    def __init__(self, encoder, head):
        super().__init__()
        self.dino = encoder.dino.model
        self.siglip = encoder.siglip
        self.head = head
        self.register_buffer("fill", torch.tensor(FILL, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("bins", torch.arange(SCORE_MIN, SCORE_MAX + 1, dtype=torch.float32))
        for name, branch in (("dino", encoder.dino), ("siglip", encoder)):
            normalize = branch.transform.transforms[-1]
            for key, values in (("pad", branch.padding), ("mean", normalize.mean), ("std", normalize.std)):
                self.register_buffer(f"{name}_{key}", torch.tensor(values, dtype=torch.float32).view(1, 3, 1, 1))

    def forward(self, rgb):
        content = ~(rgb == self.fill).all(dim=1, keepdim=True)
        pad = outer_fill(content.any(dim=3, keepdim=True), 2) | outer_fill(content.any(dim=2, keepdim=True), 3)
        pad = pad & content.any(dim=(2, 3), keepdim=True)
        dino_rgb = torch.where(pad, self.dino_pad, rgb)
        siglip_rgb = torch.where(pad, self.siglip_pad, rgb)
        dino_input = (dino_rgb / 255.0 - self.dino_mean) / self.dino_std
        siglip_input = (siglip_rgb / 255.0 - self.siglip_mean) / self.siglip_std

        tokens = self.dino.forward_features(dino_input)
        dino = tokens[:, self.dino.num_prefix_tokens:].mean(1)
        siglip = self.siglip.forward_head(self.siglip.forward_features(siglip_input), pre_logits=True)
        scores = denormalize(self.head(fuse_features(dino, siglip)))
        tag_scores = (scores.round().unsqueeze(-1) == self.bins).flatten(1).to(torch.float32)
        return tag_scores, scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "head.pt")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    with args.checkpoint.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
        stream.seek(0)
        saved = torch.load(stream, map_location="cpu", weights_only=True)
    version = saved.get("architecture_version", "0.1")
    if version not in ("0.1", "0.2", "0.3"):
        parser.error(f"Unsupported MonLearner architecture version: {version}.")
    spec = json.loads((ROOT / f"rust-infer/model/architecture-v{version}.json").read_text(encoding="utf-8"))
    expected = {key: spec[key] for key in ("backbone", "image_size", "blocks", "head_kind")}
    if saved.get("encoder") != spec["encoder_signature"] or any(saved.get(key) != value for key, value in expected.items()):
        parser.error(f"Checkpoint must match the frozen MonLearner v{version} architecture.")
    if args.output is None:
        args.output = ROOT / "dist" / "monbooru" / f"monlearner-v{version.replace('.', '_')}"
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.output.resolve().name):
        parser.error("The model directory name must use letters, digits, underscores, or hyphens.")
    if not all(tensor.dtype == torch.float32 and torch.isfinite(tensor).all() for tensor in saved["head"].values()):
        parser.error("Checkpoint head parameters must be finite float32 tensors.")
    size = expected["image_size"]
    backbone = expected["backbone"]
    encoder = FusionEncoder(weights_path(None, backbone), torch.device("cpu"), size, backbone=backbone)
    head, _, _ = load_head(saved, encoder)
    model = AutoTagger(encoder, head).eval()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temp:
        staging = Path(temp)
        model_path = staging / "model.onnx"
        with torch.no_grad():
            torch.onnx.export(
                model, (torch.zeros(1, 3, size, size),), str(model_path),
                input_names=["rgb"], output_names=["tags", "scores"], opset_version=17,
                dynamo=False, external_data=False,
            )
        graph = onnx.load(model_path)
        onnx.helper.set_model_props(graph, {
            "architecture": version,
            "encoder_signature": spec["encoder_signature"],
            "python_checkpoint_sha256": checksum,
        })
        onnx.save(graph, model_path)
        onnx.checker.check_model(model_path)

        with (staging / "tags.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("index", "name", "category"))
            values = range(int(SCORE_MIN), int(SCORE_MAX) + 1)
            for offset, category in enumerate(LABELS):
                writer.writerows((offset * len(values) + index, score, category) for index, score in enumerate(values))
        profile = {
            "version": 1,
            "profile": {
                "input_size": size, "layout": "nchw", "channels": "rgb", "normalize": "none",
                "pad": "fill", "fill_color": FILL, "activation": "sigmoid_in_model",
                "label_format": "csv", "category_scheme": "name_string", "output_index": 0,
            },
        }
        (staging / "tagger.json").write_text(json.dumps(profile, indent=2) + "\n", encoding="utf-8")

        args.output.mkdir(exist_ok=True)
        for name in ("tags.csv", "tagger.json", "model.onnx"):
            (staging / name).replace(args.output / name)
    print(f"Exported MonLearner v{version} to {args.output}")


if __name__ == "__main__":
    main()
