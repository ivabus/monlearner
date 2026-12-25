"""Check a synthetic v0.6 export. Pass --binary to compare Rust CLI and HTTP scores with PyTorch."""

import argparse
import hashlib
import json
import os
import secrets
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors import safe_open

RUST = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(RUST.parent / "python"))

from import_model import KIND, RATINGS, build_image_rating, import_features
from import_regressor import IMPORT_REGRESSOR_ARCH, ImportRegressorEnsemble
from model import SeparateMLPHead, denormalize


def fixture(spec):
    dim = spec["head_inputs"]
    widths, members, rating_widths = [32, 17], 3, [13]
    xy = SeparateMLPHead(dim, hidden_width=spec["head_hidden"]).eval()
    classifier = build_image_rating(rating_widths, dim).eval()
    ensemble = ImportRegressorEnsemble(dim, widths, members).eval()
    # Give the members distinct logits and make rating changes visible in the scores.
    with torch.no_grad():
        for i, member in enumerate(ensemble.members):
            member.head[1].weight[:, -11:].mul_(8)
            member.head[7].weight.mul_(5)
            member.head[7].bias.fill_(i - 1)
    checkpoint = {
        "kind": KIND, "import_architecture": IMPORT_REGRESSOR_ARCH, "score_mode": "regression",
        "score_range": [-10., 10.], "threshold": -1.25, "uncertainty_band": [-3., 1.5],
        "ensemble_size": members, "hidden_widths": widths, "model": ensemble.state_dict(),
        "score_model": {
            **{key: spec[key] for key in ("backbone", "image_size", "blocks", "head_kind")},
            "encoder": spec["encoder_signature"], "architecture_version": spec["xy_version"],
            "head": xy.state_dict(),
        },
        "image_rating": {
            "kind": "monbooru-image-rating-v1", "encoder_signature": spec["encoder_signature"],
            "feature_dim": dim, "classes": RATINGS[:-1], "widths": rating_widths, "model": classifier.state_dict(),
        },
    }
    return checkpoint, xy, classifier, ensemble


def check_export(spec, saved, checkpoint, head):
    subprocess.run([sys.executable, RUST / "export_head.py", "--architecture", "0.6",
                    "--import-checkpoint", checkpoint, "--output", head], check=True)
    expected = {
        **saved["score_model"]["head"],
        **{f"image_rating.{k}": v for k, v in saved["image_rating"]["model"].items()},
        **{f"import.{k}": v for k, v in saved["model"].items()},
    }
    with safe_open(head, framework="pt") as asset:
        meta = asset.metadata()
        assert meta["architecture"] == "0.6" and meta["head_format"] == "monlearner.separate-mlp-regressor-head.v1"
        assert meta["encoder_signature"] == spec["encoder_signature"]
        assert meta["python_checkpoint_sha256"] == hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        assert meta["import_rating"] == "xy-style-import-regressor-v1" and meta["import_score_mode"] == "regression"
        assert int(meta["import_regressor_members"]) == saved["ensemble_size"]
        assert json.loads(meta["import_widths"]) == saved["hidden_widths"]
        assert json.loads(meta["image_rating_widths"]) == saved["image_rating"]["widths"]
        assert float(meta["import_threshold"]) == saved["threshold"]
        assert json.loads(meta["import_band"]) == saved["uncertainty_band"]
        assert set(asset.keys()) == set(expected)
        for name, tensor in expected.items():
            actual = asset.get_tensor(name)
            assert actual.dtype == torch.float32 and actual.shape == tensor.shape and torch.equal(actual, tensor), name
    print(f"Verified v0.6 metadata and all {len(expected)} tensor names, shapes, dtypes and values.", flush=True)


@torch.inference_mode()
def check_rust(args, tmp, head, saved, xy_head, classifier, ensemble):
    from verify_rbf_batch import health, port, request, start

    ratings = [None, *RATINGS, None, None] * 4
    features = torch.randn(len(ratings), 1792)
    xy = xy_head(features)
    codes = classifier(features).argmax(1)
    for i, rating in enumerate(ratings):
        if rating is not None:
            codes[i] = RATINGS.index(rating)
    expected = ensemble(import_features(features, xy), codes).flatten()
    assert expected.min() < 0 and expected.max() > 1
    originals = [f"v0.6 fixture {i}".encode() for i in range(len(ratings))]
    keys = [hashlib.md5(data, usedforsecurity=False).hexdigest() for data in originals]
    items = [{"md5": key, "embeddings": {"dinov3_b16_384_v1": row[:768], "siglip2_large_384_v1": row[768:]}}
             for key, row in zip(keys, features.tolist(), strict=True)]
    # Encoder loading is lazy. Sparse placeholders satisfy startup size checks for cache-only scoring.
    for name, size in (("dinov3.safetensors", 342_579_728), ("siglip2-large-384.safetensors", 1_265_164_744)):
        with (tmp / name).open("wb") as stream:
            stream.truncate(size)
    with ExitStack() as stack:
        bind = f"127.0.0.1:{port()}"
        store_url = f"http://{bind}"
        store = start(stack, [args.store.resolve()], tmp / "store.log",
                      {**os.environ, "MONEMBEDDB_DIR": str(tmp / "db"), "MONEMBEDDB_BIND": bind})
        health(store_url, store, tmp / "store.log")
        request(store_url, "/v1/embeddings/batch", data={"items": items}, method="PUT")
        env = {**os.environ, "MONEMBEDDB_URL": store_url}
        command = [args.binary.resolve(), "--architecture", "0.6", "--weights-dir", tmp, "--head", head]
        token = secrets.token_hex(24)
        token_file = tmp / "token"
        token_file.write_text(token)
        token_file.chmod(0o600)
        address = f"127.0.0.1:{port()}"
        url = f"http://{address}"
        scorer = start(stack, [*command, "--http", address, "1", token_file], tmp / "scorer.log", env)
        info = health(url, scorer, tmp / "scorer.log", token)
        assert info["architecture"] == "0.6" and info["image_rating"] and info["import_rating"]
        payload = [{"md5": key, "rating": rating} for key, rating in zip(keys, ratings, strict=True)]
        rows = request(url, "/score-batch", token, payload)["results"]
        original = tmp / "sample.bin"
        original.write_bytes(originals[0])
        cli = json.loads(subprocess.check_output([*command, original], env=env))
        for row in [info, cli, *rows]:
            assert row["import_score_mode"] == "regression" and row["import_threshold"] == saved["threshold"], row
            assert row["import_band"] == saved["uncertainty_band"]
        assert abs(cli["import_score"] - expected[0].item()) < 1e-4
        actual = torch.tensor([row["import_score"] for row in rows])
        actual_xy = torch.tensor([[row["x"], row["y"]] for row in rows])
        torch.testing.assert_close(actual_xy, denormalize(xy), atol=1e-4, rtol=0)
        torch.testing.assert_close(actual, expected, atol=1e-4, rtol=0)
        print(f"Verified CLI, /health and {len(rows)} HTTP scores. Max import error {(actual - expected).abs().max():.7g}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, help="Rust inference binary for optional CPU parity checks.")
    parser.add_argument("--store", type=Path, default=RUST.parent / "monembeddb/target/debug/monembeddb")
    parser.add_argument("--cargo-test", action="store_true")
    args = parser.parse_args()
    torch.manual_seed(42)
    torch.set_num_threads(4)
    spec = json.loads((RUST / "model/architecture-v0.6.json").read_text())
    saved, xy, classifier, ensemble = fixture(spec)
    with TemporaryDirectory(dir=RUST) as directory:
        tmp = Path(directory)
        checkpoint, head = tmp / "regressor.pt", tmp / "regressor.safetensors"
        torch.save(saved, checkpoint)
        check_export(spec, saved, checkpoint, head)
        if args.binary:
            check_rust(args, tmp, head, saved, xy, classifier, ensemble)
    if args.cargo_test:
        subprocess.run(["cargo", "test", "--manifest-path", RUST / "Cargo.toml"], check=True)


if __name__ == "__main__":
    main()
