"""Read compatible normalized v0.3 features from MonEmbedDB."""

from contextlib import contextmanager
import http.client
import json
from pathlib import Path
import re
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from urllib.parse import urlsplit

import numpy as np
import torch


ARCH = Path(__file__).resolve().parents[1] / "rust-infer/model/architecture-v0.3.json"
MODELS = (("dinov3_b16_384_v1", 768), ("siglip2_large_384_v1", 1024))
FUSION_F32 = "application/vnd.monembeddb.fusion-f32-v1"
FUSION_DIM = sum(dim for _, dim in MODELS)
VECTOR_BYTES = FUSION_DIM * 4
BATCH_SIZE = 1024
BINARY_BODY_LIMIT = 10 * 1024 * 1024
JSON_BODY_LIMIT = 64 * 1024 * 1024
SSH_HOST = re.compile(r"(?:[A-Za-z0-9_][A-Za-z0-9_.-]*@)?[A-Za-z0-9][A-Za-z0-9.-]*")

_COMPATIBLE_SIGNATURE = None


def compatible_signature():
    global _COMPATIBLE_SIGNATURE
    if _COMPATIBLE_SIGNATURE is None:
        _COMPATIBLE_SIGNATURE = json.loads(ARCH.read_text())["encoder_signature"]
    return _COMPATIBLE_SIGNATURE


class UnixHTTPConnection(http.client.HTTPConnection):
    def __init__(self, path, timeout=15):
        super().__init__("localhost", timeout=timeout)
        self.path = path

    def connect(self):
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            sock.settimeout(self.timeout)
            sock.connect(self.path)
        except BaseException:
            sock.close()
            raise
        self.sock = sock


def endpoint(url, timeout=15):
    parsed = urlsplit(url)
    if (parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.username is not None
            or parsed.password is not None or parsed.query or parsed.fragment or parsed.path not in ("", "/")):
        raise ValueError("--monembeddb-url должен быть базовым HTTP(S)-адресом без логина и пути.")
    connection = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    return connection(parsed.hostname, parsed.port, timeout=timeout)


def validate_ssh(ssh):
    if not SSH_HOST.fullmatch(ssh):
        raise ValueError("Некорректный SSH-адрес MonEmbedDB.")
    return ssh


def _open_ssh_tunnel(ssh, timeout=15):
    validate_ssh(ssh)
    temp = TemporaryDirectory(prefix="monemb-", dir="/tmp")
    process = None
    try:
        path = str(Path(temp.name).resolve() / "http.sock")
        process = subprocess.Popen([
            "ssh", "-NT", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5",
            "-o", "ExitOnForwardFailure=yes", "-o", "ControlMaster=no", "-o", "ControlPath=none",
            "-L", f"{path}:127.0.0.1:18458", ssh,
        ], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        deadline = time.monotonic() + 8
        while not Path(path).is_socket():
            if process.poll() is not None or time.monotonic() >= deadline:
                raise OSError("Не удалось открыть SSH-туннель к MonEmbedDB.")
            time.sleep(.05)
        return temp, process, UnixHTTPConnection(path, timeout=timeout)
    except BaseException:
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        temp.cleanup()
        raise


def _close_tunnel(temp, process, conn):
    if conn is not None:
        try:
            conn.close()
        except OSError:
            pass
    if process is not None and process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
    if temp is not None:
        temp.cleanup()


@contextmanager
def session(url, ssh):
    if not ssh:
        conn = endpoint(url)
        try:
            yield conn
        finally:
            conn.close()
        return
    temp, process, conn = _open_ssh_tunnel(ssh)
    try:
        yield conn
    finally:
        _close_tunnel(temp, process, conn)


def parse_fusion_batch(raw, rows, *, with_sha=False):
    view = memoryview(raw)
    pos = 0
    total = len(view)
    features = {}
    for row in rows:
        if pos + 17 > total:
            raise ValueError("Неполный бинарный ответ MonEmbedDB.")
        if view[pos:pos + 16].tobytes() != bytes.fromhex(row.md5):
            raise ValueError("MonEmbedDB вернул другой MD5.")
        tag = view[pos + 16]
        pos += 17
        if tag == 0:
            continue
        if tag == 1:
            stored_sha = None
        elif tag == 2:
            if pos + 32 > total:
                raise ValueError("Неполный SHA-256 в ответе MonEmbedDB.")
            stored_sha = view[pos:pos + 32].tobytes()
            pos += 32
        else:
            raise ValueError(f"Неизвестный тег записи MonEmbedDB: {tag}.")
        if pos + VECTOR_BYTES > total:
            raise ValueError("Неполный вектор в ответе MonEmbedDB.")
        vector_bytes = view[pos:pos + VECTOR_BYTES]
        pos += VECTOR_BYTES
        sha = (getattr(row, "sha256", None) or "").lower()
        if sha and (stored_sha is None or stored_sha != bytes.fromhex(sha)):
            continue
        vector = np.frombuffer(vector_bytes, dtype="<f4", count=FUSION_DIM).astype(np.float32, copy=True)
        fused = torch.from_numpy(vector)
        if torch.isfinite(fused).all():
            features[row.md5] = (fused, stored_sha.hex() if stored_sha is not None else "") if with_sha else fused
    if pos != total:
        raise ValueError("Лишние байты в конце бинарного ответа MonEmbedDB.")
    return features


def parse_json_batch(raw, rows, *, with_sha=False):
    payload = json.loads(raw)
    results = payload.get("results") if isinstance(payload, dict) else None
    if not isinstance(results, list) or len(results) != len(rows):
        raise ValueError("MonEmbedDB вернул неполный батч.")
    features = {}
    for row, result in zip(rows, results, strict=True):
        if not isinstance(result, dict) or result.get("md5") != row.md5:
            continue
        sha = (getattr(row, "sha256", None) or "").lower()
        stored_sha = (result.get("sha256") or "").lower() if isinstance(result.get("sha256"), str) else ""
        if sha and stored_sha != sha:
            continue
        vectors = result.get("embeddings")
        if not isinstance(vectors, dict):
            continue
        values = [vectors.get(name) for name, _ in MODELS]
        if not all(isinstance(vector, list) and len(vector) == dim and all(type(v) in (int, float) for v in vector)
                   for vector, (_, dim) in zip(values, MODELS, strict=True)):
            continue
        try:
            fused = torch.tensor(values[0] + values[1], dtype=torch.float32)
        except (RuntimeError, OverflowError):
            continue
        if torch.isfinite(fused).all():
            features[row.md5] = (fused, stored_sha) if with_sha else fused
    return features


def read_batch(conn, rows, *, with_sha=False):
    body = json.dumps({"items": [row.md5 for row in rows]}).encode()
    conn.request("POST", "/v1/embeddings/batch", body, {
        "Content-Type": "application/json",
        "Accept": FUSION_F32,
    })
    with conn.getresponse() as response:
        if response.status != 200:
            response.read(4096)
            raise OSError(f"MonEmbedDB ответил HTTP {response.status}.")
        content_type = (response.getheader("Content-Type") or "").split(";", 1)[0].strip().lower()
        binary = content_type == FUSION_F32
        limit = BINARY_BODY_LIMIT if binary else JSON_BODY_LIMIT
        raw = response.read(limit + 1)
    if len(raw) > limit:
        raise ValueError("Ответ MonEmbedDB превышает лимит.")
    return parse_fusion_batch(raw, rows, with_sha=with_sha) if binary else parse_json_batch(raw, rows, with_sha=with_sha)


class MonEmbedDBClient:
    """Reusable MonEmbedDB client with keep-alive HTTP / persistent SSH tunnel and failure backoff."""

    def __init__(self, url=None, ssh=None, *, timeout=10, cooldown=30.0):
        self.url = url or None
        self.ssh = ssh or None
        if self.url and self.ssh:
            raise ValueError("Укажите либо --monembeddb-url, либо --monembeddb-ssh.")
        if self.url:
            endpoint(self.url, timeout=timeout).close()
        elif self.ssh:
            validate_ssh(self.ssh)
        self.timeout = timeout
        self.cooldown = cooldown
        self._retry_after = 0.0
        self._temp = None
        self._process = None
        self._conn = None

    @property
    def enabled(self):
        return bool(self.url or self.ssh)

    def configure(self, url=None, ssh=None):
        url = url or None
        ssh = ssh or None
        if url == self.url and ssh == self.ssh:
            return
        if url and ssh:
            raise ValueError("Укажите либо --monembeddb-url, либо --monembeddb-ssh.")
        if url:
            endpoint(url, timeout=self.timeout).close()
        elif ssh:
            validate_ssh(ssh)
        self.close()
        self.url = url
        self.ssh = ssh
        self._retry_after = 0.0

    def close(self):
        _close_tunnel(self._temp, self._process, self._conn)
        self._temp = None
        self._process = None
        self._conn = None

    def _connection(self):
        if self._conn is not None and (self._process is None or self._process.poll() is None):
            return self._conn
        self.close()
        if self.ssh:
            self._temp, self._process, self._conn = _open_ssh_tunnel(self.ssh, timeout=self.timeout)
        else:
            self._conn = endpoint(self.url, timeout=self.timeout)
        return self._conn

    def _read_with_retry(self, batch, *, with_sha=False):
        reused = self._conn is not None
        try:
            return read_batch(self._connection(), batch, with_sha=with_sha)
        except (OSError, http.client.HTTPException):
            self.close()
            if not reused:
                raise
            return read_batch(self._connection(), batch, with_sha=with_sha)

    def fetch(self, rows, signature, *, with_sha=False):
        if not rows or not self.enabled or signature != compatible_signature():
            return {}
        if time.monotonic() < self._retry_after:
            return {}
        by_md5 = {}
        for row in rows:
            existing = by_md5.get(row.md5)
            if existing is None or (not getattr(existing, "sha256", None) and getattr(row, "sha256", None)):
                by_md5[row.md5] = row
        deduped = list(by_md5.values())
        features = {}
        try:
            for i in range(0, len(deduped), BATCH_SIZE):
                features.update(self._read_with_retry(deduped[i:i + BATCH_SIZE], with_sha=with_sha))
        except (OSError, ValueError, http.client.HTTPException) as error:
            self.close()
            self._retry_after = time.monotonic() + self.cooldown
            print(f"MonEmbedDB · {error}", file=sys.stderr, flush=True)
        return features


def fetch_embeddings(rows, encoder, url=None, ssh=None):
    if not rows or not (url or ssh):
        return {}
    if encoder.signature != compatible_signature():
        raise ValueError("MonEmbedDB поддерживает только совместимую связку DINOv3 B/16 + SigLIP 2 Large (v0.3, 384 px).")
    features = {}
    print(f"MonEmbedDB · запрашиваю эмбеддинги для {len(rows)} изображений…", flush=True)
    try:
        with session(url, ssh) as conn:
            for i in range(0, len(rows), BATCH_SIZE):
                features.update(read_batch(conn, rows[i:i + BATCH_SIZE]))
    except (OSError, ValueError, http.client.HTTPException) as error:
        print(f"MonEmbedDB · {error} Использую уже полученные и локальные эмбеддинги.", flush=True)
    print(f"MonEmbedDB · получено {len(features)} из {len(rows)}. Промахи будут рассчитаны локально.", flush=True)
    return features
