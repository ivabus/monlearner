"""End-to-end check with real v0.3 weights on an Apple Metal GPU. No production DB."""
import hashlib
import json
import os
from pathlib import Path
import secrets
import socket
import struct
import subprocess
import tempfile
import time
from contextlib import ExitStack
from urllib.error import URLError
from urllib.request import ProxyHandler, Request, build_opener
import zlib

ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT.parent / 'rust-infer/dist'
http = build_opener(ProxyHandler({}))


def png_chunk(kind, data):
    return struct.pack('>I', len(data)) + kind + data + struct.pack('>I', zlib.crc32(kind + data))


def run():
    with tempfile.TemporaryDirectory() as directory, ExitStack() as processes:
        root = Path(directory)
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            addr = f'127.0.0.1:{sock.getsockname()[1]}'
        url = 'http://' + addr
        token = secrets.token_hex(32)
        token_path = root / 'token'
        token_path.write_text(token)

        def start(args, **env):
            clean_env = {k: v for k, v in os.environ.items() if not k.startswith('MONEMBEDDB_')}
            p = subprocess.Popen(args, stderr=subprocess.PIPE, text=True, env=clean_env | env)
            processes.callback(p.wait)
            processes.callback(p.terminate)
            return p

        store = start([ROOT / 'target/debug/monembeddb'], MONEMBEDDB_DIR=str(root / 'db'),
                      MONEMBEDDB_MAP_MIB='32', MONEMBEDDB_BIND='127.0.0.1:0',
                      MONEMBEDDB_RUNTIME_TOKEN_FILE=str(token_path), MONEMBEDDB_RUNTIME_URL=url)
        line = store.stderr.readline().strip()
        assert line.startswith('monembeddb listening on '), line
        store_url = 'http://' + line.split()[-1]
        runtime = start([DIST / 'monlearner-v0.3-metal', '--device', 'metal', '--head',
                         DIST / 'monlearner-head-v0.3.safetensors', '--http', addr, '2', token_path],
                        MONEMBEDDB_URL=store_url)
        health = Request(url + '/health', headers={'Authorization': 'Bearer ' + token})
        deadline = time.monotonic() + 60
        while True:
            if runtime.poll() is not None:
                raise RuntimeError(runtime.stderr.read())
            try:
                with http.open(health, timeout=2) as reply:
                    status = json.load(reply)
                break
            except URLError:
                if time.monotonic() > deadline:
                    raise
                time.sleep(0.2)
        assert status['device'] == 'metal' and status['embedding_store'] and status['embeddings']
        image = (b'\x89PNG\r\n\x1a\n' + png_chunk(b'IHDR', struct.pack('>IIBBBBB', 16, 16, 8, 2, 0, 0, 0))
                 + png_chunk(b'IDAT', zlib.compress((b'\0' + b'\x80\x60\x40' * 16) * 16)) + png_chunk(b'IEND', b''))
        request = Request(store_url + '/v1/embeddings', data=image, headers={'Content-Type': 'image/png'})
        with http.open(request, timeout=180) as reply:
            cold = json.load(reply)
        assert cold['md5'] == hashlib.md5(image).hexdigest() and cold['sha256'] == hashlib.sha256(image).hexdigest()
        assert {k: len(v) for k, v in cold['embeddings'].items()} == {'dinov3_b16_384_v1': 768, 'siglip2_large_384_v1': 1024}
        runtime.terminate()
        runtime.wait()
        with http.open(request, timeout=5) as reply:
            assert json.load(reply) == cold
        print('OK: Metal inference, persistence, and cache hit with the runtime stopped')


if __name__ == '__main__':
    run()
