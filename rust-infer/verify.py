"""Compare the macOS CLI with Python using an exported Rust inference head."""

import argparse
import hashlib
import json
import math
import os
import secrets
import socket
import subprocess
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import URLError
from urllib.request import Request, urlopen

import numpy as np
import torch
from PIL import Image, ImageOps
from safetensors import safe_open
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

from images import decode_image
from import_model import ImportMapHead
from model import FUSION_BACKBONE, FUSION_V03_BACKBONE, FusionEncoder, SeparateMLPHead, denormalize, linear_head, weights_path


def fixtures(directory):
    def pattern(width, height):
        yy, xx = np.mgrid[:height, :width]
        return np.stack([
            (7 * xx + 3 * yy + 59 * (xx > width // 3)) % 256,
            (2 * xx + 11 * yy + 113 * (yy < height // 4)) % 256,
            (5 * xx + 13 * yy) % 256,
        ], axis=2).astype("uint8")

    rgb = Image.fromarray(pattern(937, 555))
    rgb.save(directory / "landscape.png")
    alpha = np.mgrid[:81, :119][1].astype("uint8") * 2
    Image.fromarray(np.dstack([pattern(119, 81), alpha])).save(directory / "alpha.png")
    orientation = Image.Exif()
    orientation[274] = 6
    rgb.save(directory / "rotated.jpg", quality=92, exif=orientation)
    rgb.save(directory / "image.webp", lossless=True)
    rgb.save(directory / "image.bmp")
    rgb.save(directory / "image.tiff")
    rgb.save(directory / "palette.gif")
    # Inference uses the first frame of a multi-frame image.
    rgb.save(directory / "animated.gif", save_all=True, append_images=[Image.new("RGB", rgb.size, "orange")])
    Image.fromarray(pattern(255, 613)).save(directory / "portrait.avif", quality=92)
    Image.fromarray(pattern(255, 613)).save(directory / "portrait.jxl")
    return sorted(directory.iterdir())


def import_category(score, threshold, band):
    if band and band[0] <= score <= band[1]:
        return "uncertain"
    return "recommended" if score >= threshold else "rejected"


def stop_http(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def verify_import_http(command, directory, paths, formats, scores, checkpoint, tolerance, decoder_tolerance, store_binary):
    threshold = checkpoint["threshold"]
    band = checkpoint.get("uncertainty_band")
    if band:
        for boundary, outside in zip(band, (-math.inf, math.inf), strict=True):
            assert import_category(boundary, threshold, band) == "uncertain"
            assert import_category(math.nextafter(boundary, outside), threshold, band) != "uncertain"
    assert import_category(threshold, threshold, None) == "recommended"
    assert import_category(math.nextafter(threshold, -math.inf), threshold, None) == "rejected"

    token_file = directory / "verify-http.token"
    token = secrets.token_hex(24)
    token_file.write_text(token, encoding="utf-8")
    token_file.chmod(0o600)
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    log_path = directory / "verify-http.log"
    request_headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}

    def request(endpoint, payload=None, timeout=120):
        body = json.dumps(payload).encode() if payload is not None else None
        url = f"http://127.0.0.1:{port}{endpoint}"
        with urlopen(Request(url, data=body, headers=request_headers), timeout=timeout) as response:
            return json.load(response)

    with ExitStack() as stack:
        environment = dict(os.environ)
        environment.pop("MONEMBEDDB_URL", None)
        if store_binary is not None:
            with socket.socket() as listener:
                listener.bind(("127.0.0.1", 0))
                store_port = listener.getsockname()[1]
            store_address = f"127.0.0.1:{store_port}"
            store_url = f"http://{store_address}"
            log = stack.enter_context((directory / "verify-store.log").open("w+"))
            store = stack.enter_context(subprocess.Popen(
                [store_binary], cwd=directory, stdout=log, stderr=subprocess.STDOUT,
                env={**environment, "MONEMBEDDB_DIR": str(directory / "embedding-store"),
                     "MONEMBEDDB_BIND": store_address},
            ))
            stack.callback(stop_http, store)
            deadline = time.monotonic() + 30
            while True:
                try:
                    with urlopen(store_url + "/health", timeout=1):
                        break
                except (URLError, TimeoutError):
                    if store.poll() is not None or time.monotonic() >= deadline:
                        log.seek(0)
                        raise RuntimeError(f"monembeddb did not start: {log.read()}") from None
                    time.sleep(0.1)
            environment["MONEMBEDDB_URL"] = store_url
        log = stack.enter_context(log_path.open("w+", encoding="utf-8"))
        process = stack.enter_context(subprocess.Popen(
            [*command, "--http", f"127.0.0.1:{port}", "2", token_file],
            cwd=directory, stdout=log, stderr=subprocess.STDOUT, env=environment,
        ))
        stack.callback(stop_http, process)
        deadline = time.monotonic() + 30
        while True:
            try:
                health = request("/health", timeout=1)
                break
            except (URLError, TimeoutError):
                if process.poll() is not None or time.monotonic() >= deadline:
                    log.seek(0)
                    raise RuntimeError(f"Rust HTTP scorer did not start: {log.read()}") from None
                time.sleep(0.1)
        assert health.get("image_rating") is True
        revision = health["revision"]
        hashes = []
        for path in paths:
            data = path.read_bytes()
            hashes.append({"md5": hashlib.md5(data).hexdigest(),
                           "sha256": hashlib.sha256(data).hexdigest()})
        cold = []
        limit = min(health["batch_limit"], 4)
        cache_limit = health["cache_batch_limit"]
        for index in range(0, len(paths), cache_limit):
            misses = request("/score-batch", hashes[index:index + cache_limit])
            assert misses["revision"] == revision and all(item.get("cache_miss") for item in misses["results"])
        start = time.perf_counter()
        for index in range(0, len(paths), limit):
            group = hashes[index:index + limit]
            with_file = [{**item, "file": str(path)} for item, path in zip(group, paths[index:index + limit], strict=True)]
            scored = request("/score-batch", with_file)
            assert scored["revision"] == revision
            cold.extend(scored["results"])
        cold_ms = (time.perf_counter() - start) * 1000
        start = time.perf_counter()
        warm = []
        if store_binary is not None:
            for index in range(0, len(paths), cache_limit):
                cached = request("/score-batch", hashes[index:index + cache_limit])
                assert cached["revision"] == revision
                warm.extend(cached["results"])
        else:
            warm = cold
        warm_ms = (time.perf_counter() - start) * 1000
        max_delta = 0.0
        for path, digest, expected, miss, hit in zip(paths, hashes, scores, cold, warm, strict=True):
            for actual in (miss, hit):
                assert actual.get("sha256") == digest["sha256"] and not actual.get("error"), actual
                assert actual.get("import_threshold") == threshold and actual.get("import_band") == band, actual
                score = actual["import_score"]
                assert import_category(score, threshold, band) == import_category(expected, threshold, band), (
                    path, expected, score, threshold, band,
                )
            assert abs(miss["import_score"] - hit["import_score"]) <= 1e-5, (path, miss, hit)
            delta = max(abs(actual["import_score"] - expected) for actual in (miss, hit))
            max_delta = max(max_delta, delta)
            if delta > tolerance:
                assert (
                    decoder_tolerance is not None and formats[path] in {"JPEG", "AVIF", "JXL"}
                    and delta <= decoder_tolerance
                ), (path, expected, miss["import_score"], delta)
                decoded = directory / "shared-pixels-import.png"
                decode_image(path.read_bytes()).save(decoded)
                result = request("/score-batch", [{"file": str(decoded)}])["results"][0]
                assert abs(result["import_score"] - expected) <= tolerance, (path, expected, result)
                print(f"{path.name} {formats[path]}: raw import delta {delta:.6f}"
                      f" · shared RGB delta {abs(result['import_score'] - expected):.6f}")
        boundaries = [threshold, *(band or [])]
        nearest = min(abs(score - boundary) for score in scores for boundary in boundaries)
        hits = f" · hits {warm_ms:.0f} ms" if store_binary is not None else ""
        print(f"Import HTTP {health['device']}: {len(paths)} files · cold {cold_ms:.0f} ms{hits}"
              f" · max score delta {max_delta:.6f} · nearest decision boundary {nearest:.6f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--architecture", choices=("0.1", "0.2", "0.3", "0.5"), default="0.3")
    parser.add_argument("--binary", type=Path)
    parser.add_argument("--head", type=Path)
    parser.add_argument("--device", choices=("cpu", "metal"))
    parser.add_argument("--tolerance", type=float, default=0.02)
    parser.add_argument("--import-checkpoint", type=Path, help="Compare import scores with this PyTorch checkpoint via Rust HTTP.")
    parser.add_argument("--embedding-store-binary", type=Path, default=ROOT / "monembeddb/target/debug/monembeddb")
    parser.add_argument("--import-tolerance", type=float, default=0.005)
    parser.add_argument("--decoder-import-tolerance", type=float,
                        help="Allow this raw JPEG/AVIF/JXL score delta after a strict shared-RGB and category check.")
    parser.add_argument("images", type=Path, nargs="*")
    args = parser.parse_args()
    store_binary = args.embedding_store_binary.resolve() if args.architecture in {"0.3", "0.5"} else None
    if args.import_checkpoint and store_binary is not None and not store_binary.is_file():
        parser.error("Build monembeddb or pass --embedding-store-binary for the v0.3 HTTP check.")
    dist = ROOT / "rust-infer/dist"
    args.binary = args.binary or dist / f"monlearner-v{args.architecture}"
    args.head = args.head or dist / f"monlearner-head-v{args.architecture}.safetensors"
    torch.set_num_threads(4)
    backbone = FUSION_V03_BACKBONE if args.architecture in {"0.3", "0.5"} else FUSION_BACKBONE
    encoder = FusionEncoder(weights_path(None, backbone), torch.device("cpu"), backbone=backbone)
    head_path = args.head.resolve()
    tensors = load_file(head_path)
    with safe_open(head_path, framework="pt") as asset:
        metadata = asset.metadata()
    weight_key = "head.weight" if args.architecture == "0.1" else "x.1.weight"
    import_checkpoint = None
    import_head = None
    if args.import_checkpoint:
        with args.import_checkpoint.open("rb") as stream:
            fingerprint = hashlib.file_digest(stream, "sha256").hexdigest()
            if metadata.get("python_checkpoint_sha256") != fingerprint:
                parser.error("--head needs to be exported from the given --import-checkpoint.")
            stream.seek(0)
            import_checkpoint = torch.load(stream, map_location="cpu", weights_only=True)
        import_head = ImportMapHead(encoder, import_checkpoint).eval()
        head = import_head.score_head
    elif args.architecture == "0.1":
        head = linear_head(1536).eval()
        head.load_state_dict({"1.weight": tensors["head.weight"], "1.bias": tensors["head.bias"]})
    else:
        head = SeparateMLPHead(encoder.spec.token_dim, hidden_width=tensors[weight_key].shape[0]).eval()
        head.load_state_dict(tensors)

    with TemporaryDirectory(prefix="monlearner-v01-") as temp:
        directory = Path(temp)
        paths = fixtures(directory) + [file.resolve() for file in args.images]
        paths = list(dict.fromkeys(paths))
        formats = {}
        for path in paths:
            with Image.open(path) as image:
                formats[path] = image.format
        expected = []
        expected_import = []
        with torch.inference_mode():
            for file in paths:
                image = decode_image(file.read_bytes())
                features = encoder.encode(encoder.prepare(image).unsqueeze(0), encoder.blocks)
                expected.append([round(v, 2) for v in denormalize(head(features))[0].tolist()])
                if import_head:
                    expected_import.append(float(import_head(features)[0]))

        binary = args.binary.resolve()
        cli = [binary, "--architecture", args.architecture]
        info = json.loads(subprocess.check_output([*cli, "--model-info"], cwd=directory))
        for field in ("architecture", "head_format", "encoder_signature"):
            assert info[field] == metadata[field], field
        if args.device:
            cli.extend(["--device", args.device])
        command = [*cli, "--head", head_path]
        if import_checkpoint is not None:
            verify_import_http(
                command, directory, paths, formats, expected_import, import_checkpoint,
                args.import_tolerance, args.decoder_import_tolerance, store_binary,
            )
        result = subprocess.check_output([*command, "--", *paths], cwd=directory, text=True)
        results = [json.loads(line) for line in result.splitlines()]
        assert len(results) == len(paths)
        max_error = 0.0
        for path, scores, model in zip(paths, expected, results):
            assert model["file"] == str(path)
            difference = max(abs(scores[i] - model[axis]) for i, axis in enumerate(("x", "y")))
            print(path.name, "Python", scores, "Rust", [model["x"], model["y"]],
                  f"max abs error {difference:.3f}")
            if (
                args.architecture == "0.3"
                and (formats[path] in {"AVIF", "JXL"}
                     or (formats[path] == "JPEG" and args.decoder_import_tolerance is not None))
                and difference > args.tolerance + 1e-8
            ):
                assert difference <= 0.06 + 1e-8, (path, difference)
                decoded = directory / "decoded-rgb.png"
                rgb = decode_image(path.read_bytes())
                reference = scores
                if formats[path] in {"AVIF", "JXL"}:
                    # These decoder fixtures also share a resized input.
                    side = encoder.image_size
                    rgb = ImageOps.pad(rgb, (side, side), Image.Resampling.BICUBIC)
                    with torch.inference_mode():
                        features = encoder.encode(encoder.prepare(rgb).unsqueeze(0))
                        reference = [round(v, 2) for v in denormalize(head(features))[0].tolist()]
                rgb.save(decoded)
                same_rgb = json.loads(subprocess.check_output([*command, decoded], cwd=directory))
                difference = max(abs(reference[i] - same_rgb[axis]) for i, axis in enumerate(("x", "y")))
                print(path.name, f"same RGB max abs error {difference:.3f}")
            max_error = max(max_error, difference)
        assert max_error <= args.tolerance + 1e-8, max_error
        result = subprocess.check_output([*command, "-"], input=paths[0].read_bytes(), cwd=directory)
        stdin_prediction = json.loads(result)
        assert stdin_prediction == {**results[0], "file": "-"}
        invalid = subprocess.run(
            [*command, "-"], check=False, input=b"not an image", cwd=directory, capture_output=True,
        )
        assert invalid.returncode and not invalid.stdout
        if args.architecture != "0.1":
            stream = subprocess.check_output(
                [*command, "--stream"], cwd=directory, text=True,
                input="\n".join(json.dumps(str(path)) for path in (paths[0], directory / "missing", paths[1])) + "\n",
            )
            first, failed, second = map(json.loads, stream.splitlines())
            assert failed["error"]
            for prediction, reference in zip((first, second), results):
                assert prediction["file"] == reference["file"]
                for axis in ("x", "y"):
                    assert round(prediction[axis], 2) == reference[axis]
        print(f"Maximum score difference {max_error:.3f}")

        incompatible = directory / "incompatible.safetensors"
        for field, value, error in (
            ("architecture", "unknown", "architecture mismatch"),
            ("encoder_signature", "other-encoder", "encoder signature mismatch"),
            ("head_format", "other-format", "head format mismatch"),
        ):
            save_file(tensors, incompatible, metadata={**metadata, field: value})
            rejected = subprocess.run(
                [*cli, "--head", incompatible, paths[0]], check=False, cwd=directory,
                capture_output=True, text=True,
            )
            assert rejected.returncode and not rejected.stdout and error in rejected.stderr, rejected
            print(f"Rejected incompatible {field}")

        wrong_shape = {**tensors, weight_key: tensors[weight_key][:, :-1].contiguous()}
        save_file(wrong_shape, incompatible, metadata=metadata)
        rejected = subprocess.run(
            [*cli, "--head", incompatible, paths[0]], check=False, cwd=directory,
            capture_output=True, text=True,
        )
        assert rejected.returncode and not rejected.stdout and "shape" in rejected.stderr, rejected
        print("Rejected incompatible head shape")


if __name__ == "__main__":
    main()
