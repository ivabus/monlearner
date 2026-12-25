"""Verify a v0.5 RBF head against Python through an isolated 512-item cache batch."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import hashlib
import json
import math
import os
from pathlib import Path
import secrets
import socket
import statistics
import subprocess
import time
from tempfile import TemporaryDirectory
from urllib.error import URLError
from urllib.request import Request, urlopen

from verify import stop_http
from import_model import build_import_regressor, image_rating_model, import_features
from model import build_score_head, checkpoint_settings, denormalize
import torch
from PIL import Image


def port():
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        return sock.getsockname()[1]


def request(base, endpoint, token=None, data=None, method=None):
    headers = {'Content-Type': 'application/json'}
    if token:
        headers['Authorization'] = f'Bearer {token}'
    body = None if data is None else json.dumps(data).encode()
    with urlopen(Request(base + endpoint, data=body, headers=headers, method=method), timeout=30) as reply:
        return json.load(reply)


def health(base, process, path, token=None):
    end = time.monotonic() + 30
    while True:
        try:
            return request(base, '/health', token)
        except (URLError, TimeoutError):
            if process.poll() is not None or time.monotonic() >= end:
                raise RuntimeError(path.read_text()) from None
            time.sleep(.15)


def start(stack, command, filename, env):
    log = stack.enter_context(filename.open('wb'))
    process = stack.enter_context(subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT))
    stack.callback(stop_http, process)
    return process


def mixed_benchmark(url, token, tmp, device, hot, samples):
    def score(items):
        started = time.monotonic()
        rows = request(url, '/score-batch', token, items)['results']
        assert len(rows) == len(items) and all('import_score' in row for row in rows), rows[:1]
        return (time.monotonic() - started) * 1000

    hits, misses = [], []
    with ThreadPoolExecutor(max_workers=1) as pool:
        for i in range(samples + 1):
            cold = []
            for j in range(8):
                path = tmp / f'mixed-{device}-{j}.jpg'
                # Unique originals even across devices when reusing the test DB.
                Image.new('RGB', (1200, 800), (35, j, 12)).save(path, comment=f'{device}-{i}-{j}'.encode())
                key = hashlib.md5(path.read_bytes(), usedforsecurity=False).hexdigest()
                cold.append({'file': str(path), 'md5': key})
            assert all(r.get('cache_miss') for r in request(url, '/score-batch', token,
                       [{'md5': r['md5']} for r in cold])['results'])
            if i == 0:
                score(cold)  # load encoders before measuring
                continue
            background = pool.submit(score, cold)
            time.sleep(.05)
            hits.append(score(hot))
            misses.append(background.result())
    print(f'{device}: {samples} mixed requests · 8 hits during 8 file misses · '
          f'hit p50 {statistics.median(hits):.0f} ms · p95 {sorted(hits)[math.ceil(.95*samples)-1]:.0f} ms · '
          f'miss p50 {statistics.median(misses):.0f} ms', flush=True)


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--head', type=Path, default=root/'dist/monlearner-head-v0.5.safetensors')
    parser.add_argument('--binary', type=Path, default=root/'dist/monlearner-v0.5-metal')
    parser.add_argument('--store', type=Path, default=root.parent/'monembeddb/target/release/monembeddb')
    parser.add_argument('--features', type=Path, help='Frozen import sweep features.pt; otherwise use synthetic embeddings.')
    parser.add_argument('--device', choices=('cpu', 'metal'), action='append')
    parser.add_argument('--mixed-samples', type=int, default=0, help='Also measure hot lookup latency during file misses.')
    args = parser.parse_args()
    if args.mixed_samples < 0:
        parser.error('--mixed-samples must be nonnegative')
    torch.set_num_threads(4)
    saved = torch.load(args.checkpoint, weights_only=True)
    dim = saved['image_rating']['feature_dim']
    if args.features:
        fixture = torch.load(args.features, weights_only=True)
        embeddings = torch.cat([fixture['val'][0], fixture['train'][0][:84]])[:, :dim].contiguous()
    else:
        embeddings = torch.randn(512, dim, generator=torch.Generator().manual_seed(42))
    assert len(embeddings) == 512
    xy_head, _ = build_score_head(saved['score_model'], *checkpoint_settings(saved['score_model']))
    xy_head.load_state_dict(saved['score_model']['head'])
    regressor = build_import_regressor(saved, dim)
    regressor.load_state_dict(saved['model'])
    classifier = saved['image_rating']
    regressor.image_rating = image_rating_model(classifier, classifier['encoder_signature'], dim)
    with torch.inference_mode():
        xy = xy_head.eval()(embeddings)
        expected = regressor.eval()(import_features(embeddings, xy)).flatten()
    xs = embeddings.tolist()
    # Not images: a successful file-only score must have used the digest cache.
    originals = [f'cache batch fixture {i}'.encode() for i in range(len(xs))]
    keys = [hashlib.md5(data, usedforsecurity=False).hexdigest() for data in originals]
    items = [dict(md5=k, embeddings=dict(dinov3_b16_384_v1=z[:768], siglip2_large_384_v1=z[768:]))
             for k, z in zip(keys, xs, strict=True)]
    with TemporaryDirectory() as tmp, ExitStack() as stack:
        tmp = Path(tmp)
        store_addr = f'127.0.0.1:{port()}'
        store_url = 'http://' + store_addr
        store_log = tmp/'store.log'
        store = start(stack, [args.store.resolve()], store_log,
                      {**os.environ, 'MONEMBEDDB_DIR': str(tmp/'store'), 'MONEMBEDDB_BIND': store_addr})
        health(store_url, store, store_log)
        request(store_url, '/v1/embeddings/batch', data={'items': items}, method='PUT')
        files = []
        for i, data in enumerate(originals[:8]):
            file = tmp / f'{i}.bin'
            file.write_bytes(data)
            files.append({'file': str(file)})
        token = secrets.token_hex(24)
        token_file = tmp/'http.token'
        token_file.write_text(token)
        token_file.chmod(0o600)
        for device in args.device or ('cpu', 'metal'):
            with ExitStack() as scorer_stack:
                address = f'127.0.0.1:{port()}'
                url = 'http://' + address
                scorer_log = tmp/f'{device}.log'
                command = [args.binary.resolve(), '--device', device, '--head', args.head.resolve(),
                           '--http', address, '4' if args.mixed_samples else '1', token_file]
                scorer = start(scorer_stack, command, scorer_log, {**os.environ, 'MONEMBEDDB_URL': store_url})
                info = health(url, scorer, scorer_log, token)
                assert info['architecture'] == '0.5' and info['kernel_ridge'] and info['cache_batch_limit'] == 512, info
                payload = [{'md5': k} for k in keys]
                def batch():
                    then = time.monotonic()
                    reply = request(url, '/score-batch', token, payload)
                    return reply['results'], (time.monotonic() - then) * 1000

                rows, elapsed = batch()
                warm = [batch()[1] for _ in range(3)]
                assert len(rows) == 512 and all('import_score' in row for row in rows), rows[:2]
                threshold = saved['threshold']
                assert all(row['import_threshold'] == threshold for row in rows)
                actual_xy = torch.tensor([(row['x'],row['y']) for row in rows])
                actual = torch.tensor([row['import_score'] for row in rows])
                torch.testing.assert_close(actual_xy, denormalize(xy), atol=5e-4, rtol=0)
                torch.testing.assert_close(actual, expected, atol=5e-4, rtol=0)
                assert torch.equal(actual >= threshold, expected >= threshold)
                # Mix paths (no MD5), supplied digests, and an individual error.
                mixed = [files[3], payload[7], {**files[0], 'sha256': '00' * 32}, files[1], files[3]]
                found = request(url, '/score-batch', token, mixed)['results']
                assert len(found) == len(mixed) and 'error' in found[2]
                for pos, i in ((0, 3), (1, 7), (3, 1), (4, 3)):
                    assert abs(found[pos]['import_score'] - rows[i]['import_score']) < 5e-4
                    if 'file' in mixed[pos]:
                        assert found[pos]['sha256'] == hashlib.sha256(originals[i]).hexdigest()
                print(f'{device}: 512 cache hits · first {elapsed:.0f} ms · warm median {statistics.median(warm):.0f} ms; max X/Y error '
                      f'{(actual_xy-denormalize(xy)).abs().max():.6g}, max import error '
                      f'{(actual-expected).abs().max():.6g}; all decisions match', flush=True)
                if args.mixed_samples:
                    mixed_benchmark(url, token, tmp, device, payload[:8], args.mixed_samples)


if __name__ == '__main__':
    main()
