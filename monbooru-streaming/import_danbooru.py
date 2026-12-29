"""Import Danbooru posts into monbooru's streaming gallery."""

import argparse
import asyncio
import atexit
import base64
from collections import Counter
from contextlib import aclosing, closing, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal
import fcntl
import hashlib
from http.client import BadStatusLine, HTTPResponse, IncompleteRead, RemoteDisconnected
import io
import json
import logging
from pathlib import Path
import re
import shutil
import sqlite3
from ssl import SSLError
import tempfile
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import HTTPHandler, HTTPRedirectHandler, HTTPSHandler, ProxyHandler, Request, build_opener
from urllib.response import addclosehook
from uuid import uuid4

ROOT = Path(__file__).resolve().parent.parent
DANBOORU = "https://danbooru.donmai.us"
GALLERY = "streaming"
REJECTED_RETENTION = timedelta(days=2)
RECOMMENDED_RETENTION = timedelta(days=5)
STREAMING_TAG = "meta:streaming"
RETENTION_TAGS = {"train", "import", "no_import", "train_import", "validation"}
MODEL_ARCHITECTURE = "0.3"  # X/Y weights and rescore history are shared across import heads.
SCORER_MODES = {MODEL_ARCHITECTURE: "classification", "0.5": "classification", "0.6": "regression", "0.7": "regression"}
VIA = f"monlearner-v{MODEL_ARCHITECTURE}"
MAX_POSTS = 200
MONBOORU_PAGE_LIMIT = 200
MAX_CACHE_BATCH = 512
IMPORT_INTERVAL = 15 * 60
MAX_FILE = 64 * 1024 * 1024
DOWNLOAD_DEADLINE_SECONDS = 180.0
DOWNLOAD_READ_TIMEOUT = 30.0
DOWNLOAD_DEADLINE = ContextVar("download_deadline", default=None)
MAX_RETRY_ATTEMPTS = 12
TERMINAL_CDN_STATUSES = frozenset({403, 404, 410, 451})
IMAGE_EXTENSIONS = {"avif", "bmp", "gif", "jpeg", "jpg", "jxl", "png", "tiff", "webp"}
VIDEO_EXTENSIONS = {"mp4", "webm"}
CATEGORIES = ("general", "artist", "copyright", "character", "meta")
MODEL_CATEGORIES = ("style", "quality")
RATINGS = {"g": "general", "s": "sensitive", "q": "questionable", "e": "explicit"}
LOG = logging.getLogger("monbooru-streaming")


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def download_timeout(deadline):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("download deadline exceeded")
    return min(DOWNLOAD_READ_TIMEOUT, remaining)


class DownloadReader(io.RawIOBase):
    """Bound each socket read, including HTTP headers and chunk framing."""

    def __init__(self, stream, sock, deadline):
        self.stream, self.sock, self.deadline = stream, sock, deadline

    def readable(self):
        return True

    def readinto(self, buf):
        self.sock.settimeout(download_timeout(self.deadline))
        # A normal readinto may keep issuing recv calls until the buffer fills.
        return self.stream.readinto1(buf)

    def close(self):
        self.stream.close()
        super().close()


class StreamingResponse(HTTPResponse):
    def __init__(self, sock, *args, **kwargs):
        super().__init__(sock, *args, **kwargs)
        # A pooled connection may serve downloads and JSON calls in any order.
        if (deadline := DOWNLOAD_DEADLINE.get()) is not None:
            self.fp = io.BufferedReader(DownloadReader(self.fp, sock, deadline))


class KeepAliveHandler(HTTPHandler, HTTPSHandler):
    """Keep urllib's proxy, TLS and error handling, but lease http.client sockets exclusively."""

    def __init__(self):
        super().__init__()
        self.lock = threading.Lock()
        self.idle = []

    def close(self):
        with self.lock:
            idle, self.idle = self.idle, []
        for _, connection in idle:
            connection.close()

    def take(self, key):
        with self.lock:
            for index in range(len(self.idle) - 1, -1, -1):
                if self.idle[index][0] == key:
                    return self.idle.pop(index)[1]
        return None

    def release(self, key, connection, response):
        # addclosehook runs before response.close(), so an unread body is still detectable.
        if response.will_close or not response.isclosed() or response.length:
            connection.close()
            return
        with self.lock:
            self.idle.append((key, connection))
            if len(self.idle) <= 16:
                return
            _, oldest = self.idle.pop(0)
        oldest.close()

    def do_open(self, http_class, req, **kwargs):
        # urllib supplies HTTPConnection or HTTPSConnection and resolves any proxy first.
        origin = urlsplit(req.full_url)
        key = (origin.scheme, origin.hostname, origin.port, req.type, req.host)
        headers = {name.title(): value for name, value in req.header_items()}
        tunnel_headers = {}
        if req._tunnel_host and "Proxy-Authorization" in headers:
            tunnel_headers["Proxy-Authorization"] = headers.pop("Proxy-Authorization")
        connection = self.take(key)
        while True:
            reused = connection is not None
            if not reused:
                connection = http_class(req.host, timeout=req.timeout, **kwargs)
                connection.response_class = StreamingResponse
            try:
                if reused:
                    connection.timeout = req.timeout
                    connection.sock.settimeout(req.timeout)
                elif req._tunnel_host:
                    connection.set_tunnel(req._tunnel_host, headers=tunnel_headers)
                connection.request(req.get_method(), req.selector, req.data, headers,
                                   encode_chunked=req.has_header("Transfer-encoding"))
                response = connection.getresponse()
                break
            except (RemoteDisconnected, BadStatusLine, BrokenPipeError, ConnectionResetError) as error:
                connection.close()
                if not reused:
                    raise URLError(error) from error
                # Retry a stale lease exactly once, always on a fresh socket.
                connection = None
            except OSError as error:
                connection.close()
                raise URLError(error) from error
            except BaseException:
                connection.close()
                raise
        response.url = req.full_url
        response.msg = response.reason
        return addclosehook(response, self.release, key, connection, response)


HTTP_POOL = KeepAliveHandler()
SCORER_POOL = KeepAliveHandler()
atexit.register(HTTP_POOL.close)
atexit.register(SCORER_POOL.close)
HTTP = build_opener(HTTP_POOL, NoRedirect())
SCORER_HTTP = build_opener(SCORER_POOL, ProxyHandler({}), NoRedirect())


class SkipPost(Exception):
    """The post has no original this importer can evaluate."""


class RetryPost(Exception):
    """A per-post failure that can be retried in a later cycle."""


def parse_response(data):
    try:
        return json.loads(data)
    except (ValueError, RecursionError) as error:
        raise RetryPost("invalid JSON response") from error


def get_json(request, *, timeout=30, opener=HTTP):
    try:
        with opener.open(request, timeout=timeout) as response:
            data = response.read(16 * 1024 * 1024 + 1)
            if len(data) > 16 * 1024 * 1024:
                raise RetryPost("JSON response exceeds 16 MiB")
            if response.status == 204:
                return response.status, None
            return response.status, parse_response(data)
    except HTTPError as error:
        code = None
        with error:
            try:
                payload = json.loads(error.read(4096))
                message, code = payload.get("error", error.reason), payload.get("code")
            except (ValueError, AttributeError, RecursionError, OSError, IncompleteRead):
                message = error.reason
        failure = HTTPError(error.url, error.code, message, error.headers, None)
        failure.api_code = code
        raise failure from None


def retry_read(read, *args):
    for delay in (0.5, 2, None):
        try:
            return read(*args)
        except (URLError, TimeoutError, ConnectionError, SSLError, IncompleteRead) as error:
            if isinstance(error, HTTPError):
                error.close()
                if error.code not in (408, 500, 502, 503, 504):
                    raise
            if delay is None:
                raise
            time.sleep(delay)


def danbooru_posts(cursor, limit, headers):
    params = {"limit": limit}
    if cursor:
        params["tags"] = f"id:>{cursor} order:id_asc"
    _, posts = retry_read(get_json, Request(f"{DANBOORU}/posts.json?{urlencode(params)}", headers=headers))
    if not isinstance(posts, list) or len(posts) > limit or not all(isinstance(post, dict) for post in posts):
        raise RetryPost("unexpected Danbooru posts.json response")
    ids = [post.get("id") for post in posts]
    if any(type(post_id) is not int or post_id <= cursor for post_id in ids):
        raise RetryPost("Danbooru returned a post outside the requested ID range")
    if len(set(ids)) != len(ids) or (cursor and ids != sorted(ids)):
        raise RetryPost("Danbooru did not return unique IDs in ascending order")
    return sorted(posts, key=lambda post: post["id"])


class State:
    def __init__(self, db, scope):
        self.db = db
        db.executescript("""
            CREATE TABLE IF NOT EXISTS cursor (
                singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
                scope TEXT NOT NULL,
                last_id INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS retention_cursor (
                singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
                after_id INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS pending (
                id INTEGER PRIMARY KEY,
                post TEXT NOT NULL,
                attempts INTEGER NOT NULL DEFAULT 0,
                retry_at INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS dead_letter (
                id INTEGER PRIMARY KEY,
                post TEXT NOT NULL,
                attempts INTEGER NOT NULL,
                error TEXT NOT NULL,
                failed_at INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS rescore_pending (
                id INTEGER PRIMARY KEY,
                attempts INTEGER NOT NULL DEFAULT 0,
                retry_at INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS rescore_progress (
                singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
                revision TEXT NOT NULL,
                after_id INTEGER NOT NULL,
                through_id INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS model_assets (
                path TEXT PRIMARY KEY,
                stamp TEXT NOT NULL,
                sha256 TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS scorer_revisions (
                device TEXT NOT NULL,
                rating_digest TEXT NOT NULL,
                fingerprint TEXT NOT NULL,
                PRIMARY KEY (device, rating_digest)
            );
        """)
        with db:
            db.execute("INSERT OR IGNORE INTO cursor VALUES (1, ?, 0)", (scope,))
            saved_scope, = db.execute("SELECT scope FROM cursor").fetchone()
            if saved_scope != scope:
                raise ValueError("state belongs to a different monbooru URL; choose another --state path")

    @property
    def last_id(self):
        return self.db.execute("SELECT last_id FROM cursor").fetchone()[0]

    def retention_after(self):
        row = self.db.execute("SELECT after_id FROM retention_cursor").fetchone()
        return row[0] if row else 0

    def save_retention_after(self, after):
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO retention_cursor VALUES (1, ?)", (after,))

    def enqueue(self, posts):
        if posts:
            with self.db:
                self.db.executemany("INSERT INTO pending (id, post) VALUES (?, ?)", (
                    (post["id"], json.dumps(post)) for post in posts
                ))
                self.db.execute("UPDATE cursor SET last_id = ?", (posts[-1]["id"],))

    def due(self, now, limit, *, fresh=None):
        condition = ""
        if fresh is not None:
            condition = "AND attempts = 0" if fresh else "AND attempts > 0"
        return [(json.loads(post), attempts) for post, attempts in self.db.execute(
            f"SELECT post, attempts FROM pending WHERE retry_at <= ? {condition} ORDER BY id LIMIT ?", (now, limit),
        )]

    def complete(self, job):
        table = "rescore_pending" if job.rescore else "pending"
        with self.db:
            self.db.execute(f"DELETE FROM {table} WHERE id = ?", (job.id,))

    def dead_letter(self, job, error):
        # Gallery IDs and Danbooru IDs can overlap. Keep the original ID in the payload.
        key = -job.id if job.rescore else job.id
        post = dict(job.post, rescore=True) if job.rescore else job.post
        table = "rescore_pending" if job.rescore else "pending"
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO dead_letter VALUES (?, ?, ?, ?, ?)", (
                key, json.dumps(post), job.attempts + 1, str(error), int(time.time()),
            ))
            self.db.execute(f"DELETE FROM {table} WHERE id = ?", (job.id,))

    def retry(self, job):
        table = "rescore_pending" if job.rescore else "pending"
        delay = min(300 * 2 ** min(job.attempts, 7), 6 * 3600)
        with self.db:
            self.db.execute(f"UPDATE {table} SET attempts = ?, retry_at = ? WHERE id = ?", (
                job.attempts + 1, int(time.time()) + delay, job.id,
            ))

    def rescore_progress(self):
        return self.db.execute("SELECT revision, after_id, through_id FROM rescore_progress").fetchone()

    def start_rescore(self, revision, through_id):
        with self.db:
            self.db.execute("DELETE FROM rescore_pending")
            self.db.execute("INSERT OR REPLACE INTO rescore_progress VALUES (1, ?, 0, ?)", (revision, through_id))

    def enqueue_rescore(self, ids, after_id):
        with self.db:
            self.db.executemany("INSERT INTO rescore_pending (id) VALUES (?)", ((item,) for item in ids))
            self.db.execute("UPDATE rescore_progress SET after_id = ?", (after_id,))

    def due_rescore(self, now, limit):
        return list(self.db.execute(
            "SELECT id, attempts FROM rescore_pending WHERE retry_at <= ? ORDER BY id LIMIT ?", (now, limit),
        ))

    def asset_hash(self, path, stamp):
        key = str(path.absolute())
        cached = self.db.execute("SELECT sha256 FROM model_assets WHERE path = ? AND stamp = ?", (key, stamp)).fetchone()
        if cached:
            return cached[0]
        with path.open("rb") as asset:
            digest = hashlib.file_digest(asset, "sha256").hexdigest()
        if asset_stamp(path) != stamp:
            raise RetryPost(f"model asset changed while hashing: {path}")
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO model_assets VALUES (?, ?, ?)", (key, stamp, digest))
        return digest

    def scorer_fingerprint(self, device, rating):
        stored = self.db.execute("SELECT fingerprint FROM scorer_revisions WHERE device = ? AND rating_digest = ?",
                                 (device, rating)).fetchone()
        return stored[0] if stored else None

    def record_scorer_fingerprint(self, device, rating, fingerprint):
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO scorer_revisions VALUES (?, ?, ?)", (device, rating, fingerprint))


def asset_stamp(path):
    info = path.stat()
    return json.dumps((info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns))


@dataclass(frozen=True)
class ModelRevision:
    fingerprint: str
    assets: tuple[tuple[Path, str], ...]
    scorer_revision: str | None = None
    batch_limit: int = 1
    cache_batch_limit: int = 1
    import_score_mode: str | None = None
    has_xy: bool = True

    def check(self):
        for path, stamp in self.assets:
            if asset_stamp(path) != stamp:
                raise RuntimeError(f"model asset changed during the cycle: {path}")


def local_model_revision(args, state):
    assets = tuple((path, asset_stamp(path)) for path in (args.binary, args.head))
    hashes = [state.asset_hash(path, stamp) for path, stamp in assets]
    digest = hashlib.sha256(":".join(hashes).encode()).hexdigest()
    return ModelRevision(f"{MODEL_ARCHITECTURE}:{digest}", assets, has_xy=args.architecture != "0.7")


def scorer_request(args, path, payload=None):
    headers = {"Authorization": f"Bearer {args.scorer_token}"}
    body = None
    if payload is not None:
        body = json.dumps(payload).encode()
        headers["Content-Type"] = "application/json"
    return get_json(Request(args.scorer_url + path, data=body, headers=headers), timeout=80, opener=SCORER_HTTP)[1]


def read_head_header(stream):
    length = int.from_bytes(stream.read(8), "little")
    if not 0 < length <= 1024 * 1024:
        raise ValueError(f"Invalid Rust head metadata: {stream.name}")
    return json.loads(stream.read(length))


def rating_signature(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        header = read_head_header(stream)
        data_start = stream.tell()
        names = sorted(name for name in header if name.startswith(("x.", "y.", "head.")))
        if not names:
            raise ValueError(f"No X/Y tensors in Rust head: {path}")
        for name in names:
            start, end = header[name]["data_offsets"]
            stream.seek(data_start + start)
            data = stream.read(end - start)
            if len(data) != end - start:
                raise ValueError(f"Incomplete X/Y tensor in Rust head: {path}")
            digest.update(name.encode() + b"\0")
            digest.update(data)
    return digest.hexdigest()


def model_revision(args, state):
    if not args.scorer_url:
        return local_model_revision(args, state)
    service = scorer_request(args, "/health")
    if not isinstance(service, dict) or not all(isinstance(service.get(key), str) and service[key]
                                                for key in ("architecture", "device", "revision")):
        raise RetryPost("invalid Rust HTTP scorer health response")
    architecture = service["architecture"]
    if architecture not in SCORER_MODES or service["device"] != args.device:
        raise ValueError("Rust HTTP scorer architecture or device does not match monstream")
    if architecture == "0.5" and service.get("kernel_ridge") is not True:
        raise ValueError("Rust HTTP scorer v0.5 has no RBF import head")
    mode = SCORER_MODES[architecture]
    has_xy = architecture != "0.7" and service.get("has_xy", True) is not False
    if service.get("import_score_mode", "classification" if has_xy else "regression") != mode:
        raise ValueError(f"Rust HTTP scorer v{architecture} requires import_score_mode={mode}")
    batch_limit = service.get("batch_limit", 1)
    if type(batch_limit) is not int or not 1 <= batch_limit <= 8:
        raise ValueError("invalid Rust HTTP scorer batch limit")
    cache_batch_limit = service.get("cache_batch_limit", batch_limit)
    if type(cache_batch_limit) is not int or not batch_limit <= cache_batch_limit <= MAX_CACHE_BATCH:
        raise ValueError("invalid Rust HTTP scorer cache batch limit")
    if not has_xy:
        return ModelRevision(f"{architecture}:{service['revision']}", (), service["revision"],
                             batch_limit, cache_batch_limit, mode, has_xy=False)
    rating = service.get("rating_revision")
    if not isinstance(rating, str) or not rating:
        raise ValueError("Rust HTTP scorer did not report a valid rating_revision (import head required)")
    fingerprint = state.scorer_fingerprint(args.device, rating)
    if fingerprint is None:
        if args.binary.is_file() and args.head.is_file() and rating_signature(args.head) == rating:
            # Switching transport with the same X/Y tensors should not rescore the gallery.
            fingerprint = local_model_revision(args, state).fingerprint
        else:
            digest = hashlib.sha256(f"rating:{args.device}:{rating}".encode()).hexdigest()
            fingerprint = f"{MODEL_ARCHITECTURE}:{digest}"
        state.record_scorer_fingerprint(args.device, rating, fingerprint)
    return ModelRevision(fingerprint, (), service["revision"], batch_limit, cache_batch_limit, mode)


@contextmanager
def state_db(path):
    if path is None:
        with closing(sqlite3.connect(":memory:")) as db:
            yield db
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(path.suffix + ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with closing(sqlite3.connect(path)) as db:
            db.execute("PRAGMA journal_mode = WAL")
            db.execute("PRAGMA synchronous = NORMAL")
            db.execute("PRAGMA busy_timeout = 5000")
            yield db


def danbooru_tags(post):
    tags, categorized = [], set()
    fields = ("tag_string", "rating", *(f"tag_string_{category}" for category in CATEGORIES))
    if any(not isinstance(post.get(key, ""), str) for key in fields):
        raise RetryPost("invalid Danbooru tags or rating")
    for category in CATEGORIES:
        for name in post.get(f"tag_string_{category}", "").split():
            tags.append(f"{category}:{name}")
            categorized.add(name)
    tags.extend(f"general:{name}" for name in post.get("tag_string", "").split() if name not in categorized)
    if rating := RATINGS.get(post.get("rating")):
        tags.append(f"rating:{rating}")
    return list(dict.fromkeys(tags))


def score_value(value):
    if not value:
        return "0"
    if round(value, 2):
        return f"{value:.2f}".rstrip("0").rstrip(".")
    return format(Decimal(str(value)), "f")


def model_tags(scores):
    if scores is None:
        return []
    return [f"{category}:{score_value(value)}" for category, value in zip(MODEL_CATEGORIES, scores, strict=True)]


def source_fields(job):
    post = job.post
    fields = {"source": "danbooru", "url": f"{DANBOORU}/posts/{job.id}", "post_id": str(job.id)}
    for key, target in (("file_ext", "post_ext"), ("file_size", "post_size"),
                        ("image_width", "post_width"), ("image_height", "post_height")):
        if value := post.get(key):
            fields[target] = value
    if original := post.get("source"):
        if not isinstance(original, str):
            raise RetryPost("invalid Danbooru source")
        fields["original"] = original[:2048]
    if parent := post.get("parent_id"):
        fields["parent_url"] = f"{DANBOORU}/posts/{parent}"
    return fields


def has_streaming_scores(tags, *, has_xy=True):
    if not isinstance(tags, list) or not all(isinstance(tag, dict) for tag in tags):
        return False
    if not any(tag.get("category") == "meta" and tag.get("name") == "streaming" for tag in tags):
        return False
    if not has_xy:
        return True
    for category in MODEL_CATEGORIES:
        values = [tag.get("name") for tag in tags if tag.get("category") == category]
        if len(values) != 1 or not isinstance(values[0], str):
            return False
        try:
            if not -10 <= float(values[0]) <= 10:
                return False
        except ValueError:
            return False
    return True


def normalized_file_type(extension):
    extension = extension.lower() if isinstance(extension, str) else ""
    return "jpeg" if extension == "jpg" else extension


def original_size(record):
    size = record.get("file_size")
    if size is not None:
        if type(size) is not int or size <= 0:
            raise RetryPost("invalid original file_size")
        if size > MAX_FILE:
            raise SkipPost("original exceeds 64 MiB")
    return size


def original_md5(record):
    md5 = record.get("md5")
    if md5 is None:
        return None
    if not isinstance(md5, str) or not re.fullmatch(r"[a-fA-F0-9]{32}", md5):
        raise RetryPost("invalid original MD5")
    return md5.lower()


def multipart(fields, path):
    boundary = uuid4().hex
    prefix = b"".join(
        (f'--{boundary}\r\nContent-Disposition: form-data; name="{key}"\r\n\r\n'
         f"{value}\r\n").encode()
        for key, value in fields.items()
    )
    prefix += (
        f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{path.name}"\r\n'
        "Content-Type: application/octet-stream\r\n\r\n"
    ).encode()
    suffix = f"\r\n--{boundary}--\r\n".encode()

    class Body:
        # Each attempt must stream the entire original, including after a stale socket.
        def __iter__(self):
            yield prefix
            with path.open("rb") as file:
                while chunk := file.read(256 * 1024):
                    yield chunk
            yield suffix

    return Body(), {
        "Content-Type": f"multipart/form-data; boundary={boundary}",
        "Content-Length": str(len(prefix) + path.stat().st_size + len(suffix)),
    }


class Monbooru:
    def __init__(self, config):
        settings = json.loads(config.read_text())
        self.url = settings["url"].rstrip("/")
        self.headers = {"Authorization": f"Bearer {settings['token']}", "X-Monbooru-Gallery": GALLERY}

    def request(self, path, *, data=None, headers=None, timeout=30, method=None):
        return get_json(Request(f"{self.url}/api/v1/{path}", data, self.headers | (headers or {}), method=method),
                        timeout=timeout)

    def write_json(self, path, payload, *, method="POST"):
        return self.request(path, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"},
                            method=method)

    def search_images(self, **params):
        params["include_total"] = "false"
        _, response = self.request(f"images/search?{urlencode(params)}")
        results = response.get("results") if isinstance(response, dict) else None
        if not isinstance(results, list) or not all(isinstance(image, dict) for image in results):
            raise RetryPost("invalid monbooru search response")
        return results

    def ensure_categories(self, *, has_xy=True):
        _, categories = self.request("categories")
        if not isinstance(categories, list) or not all(
            isinstance(category, dict) and isinstance(category.get("name"), str) for category in categories
        ):
            raise RetryPost("invalid monbooru categories response")
        names = {category["name"] for category in categories}
        required = (*MODEL_CATEGORIES, "meta") if has_xy else ("meta",)
        for name in required:
            if name not in names:
                try:
                    self.write_json("categories", {"name": name})
                except HTTPError as error:
                    if error.code != 409:
                        raise

    def image_ids(self, *, limit, after=0, through=None):
        params = {"sort": "id", "order": "desc" if through is None else "asc", "limit": limit}
        if through is not None:
            params["q"] = f"id:>{after} id:<={through}"
        ids = [image["id"] for image in self.search_images(**params)]
        if (len(ids) > limit or any(type(image_id) is not int or image_id <= after for image_id in ids)
                or through is not None and (ids != sorted(set(ids)) or any(image_id > through for image_id in ids))):
            raise ValueError("unexpected image IDs from monbooru")
        return ids

    def guarded_delete(self, image_id, sha256, *, rejected_before, recommended_before):
        guard = {
            "sha256": sha256, "tag_category": "meta", "tag_name": "train",
            "protected_tag_names": sorted(RETENTION_TAGS - {"train"}),
            "retention_rejected_before": rejected_before.isoformat(),
            "retention_recommended_before": recommended_before.isoformat(),
        }
        try:
            status, body = self.write_json(f"images/{image_id}/guarded", guard, method="DELETE")
        except HTTPError as error:
            code = error.api_code
            if error.code == 412 and code == "image_protected":
                return "protected"
            if error.code == 412 and code == "image_changed":
                return "changed"
            if error.code == 404 and code == "not_found":
                return "gone"
            raise
        if status == 204:
            return "deleted"
        if status != 200 or not isinstance(body, dict):
            raise RetryPost("unexpected guarded deletion response")
        kept = body.get("kept_changed_files", 0)
        if type(kept) is not int or kept < 0:
            raise RetryPost("unexpected guarded deletion response")
        if kept:
            LOG.warning("Streaming cleanup removed image %s but kept %d changed files",
                        image_id, body["kept_changed_files"])
            return "kept_changed_files"
        return "deleted"

    def check_retention_api(self):
        _, spec = self.request("openapi.json")
        properties = spec
        for key in ("paths", "/images/{id}/guarded", "delete", "requestBody", "content",
                    "application/json", "schema", "properties"):
            properties = properties.get(key) if isinstance(properties, dict) else None
        required = {"protected_tag_names", "retention_rejected_before", "retention_recommended_before"}
        if not isinstance(properties, dict) or not required <= properties.keys():
            raise RetryPost("retention skipped: Monbooru cannot atomically guard tags, age and recommendation")

    def rescore_original(self, job):
        try:
            _, image = self.request(f"images/{job.id}")
            if not isinstance(image, dict) or not isinstance(image.get("file_type"), str):
                raise RetryPost("invalid monbooru image response")
            extension = image["file_type"]
            if image.get("is_missing") or extension not in IMAGE_EXTENSIONS | VIDEO_EXTENSIONS:
                raise SkipPost("original unavailable or unsupported format")
            original_size(image)
            if not isinstance(image.get("sha256"), str) or not re.fullmatch(r"[a-f0-9]{64}", image["sha256"]):
                raise RetryPost("invalid monbooru image SHA-256")
        except HTTPError as error:
            if error.code == 404:
                error.close()
                raise SkipPost("original unavailable") from error
            raise
        job.path = job.path.with_suffix(f".{extension}")
        job.sha256 = image["sha256"]
        job.md5 = original_md5(image)

    def download_for_rescore(self, job):
        if job.sha256 is None:
            self.rescore_original(job)
        endpoint = f"images/{job.id}"
        try:
            request = Request(f"{self.url}/api/v1/{endpoint}/file", headers=self.headers)
            size, digest = download_file(request, job.path, hashlib.sha256(), terminal_statuses=())
        except HTTPError as error:
            if error.code == 404:
                error.close()
                raise SkipPost("original unavailable") from error
            raise
        if not size or digest != job.sha256:
            raise RetryPost("original SHA-256 differs from monbooru metadata")

    def rescore(self, job):
        if job.scores is None:
            return "unchanged"
        endpoint = f"images/{job.id}"
        try:
            _, current = self.request(endpoint)
        except HTTPError as error:
            if error.code == 404:
                return "gone"
            raise
        if not isinstance(current, dict) or current.get("sha256") != job.sha256:
            raise RetryPost("image changed since inference")

        # X/Y rescoring only updates tags; the import decision governs TTL.
        wanted = set(model_tags(job.scores))
        existing = score_forms(current)
        if wanted - existing:
            _, tags = self.write_json(f"{endpoint}/tags", {"tags": sorted(wanted), "via": VIA})
            existing = score_forms(tags)
        if wanted - existing:
            raise RetryPost("monbooru did not accept both new scores")
        if obsolete := existing - wanted:
            _, tags = self.write_json(f"{endpoint}/tags", {"tags": sorted(obsolete)}, method="DELETE")
            if score_forms(tags) != wanted:
                raise RetryPost("monbooru did not replace the previous scores")
        return "rescored"

    def known_original(self, job, *, has_xy=True):
        post = job.post
        md5, size = original_md5(post), post.get("file_size")
        extension = normalized_file_type(post.get("file_ext"))
        if (job.rescore or post.get("is_deleted") or not md5 or type(size) is not int or not 0 < size <= MAX_FILE
                or extension not in IMAGE_EXTENSIONS | VIDEO_EXTENSIONS):
            return False
        matches = self.search_images(q=f"md5:{md5}", limit=2)
        if not isinstance(matches, list) or len(matches) != 1 or not isinstance(matches[0], dict):
            return False
        image = matches[0]
        image_id = image.get("id")
        if (type(image_id) is not int or image_id <= 0 or image.get("is_missing") is not False
                or not isinstance(image.get("md5"), str) or image["md5"].lower() != md5
                or type(image.get("file_size")) is not int or image["file_size"] != size
                or normalized_file_type(image.get("file_type")) != extension
                or not has_streaming_scores(image.get("tags"), has_xy=has_xy)):
            return False
        try:
            status, response = self.write_json(f"images/{image_id}/enrich", {
                **source_fields(job), "tags": danbooru_tags(post), "source_md5": md5, "verify": True,
            })
        except HTTPError as error:
            if error.code not in (404, 409):
                raise
            error.close()
            return False
        if not isinstance(response, dict) or type(response.get("verified")) is not bool:
            raise RetryPost("invalid monbooru enrichment response")
        return status == 200 and response["verified"]

    def upload(self, job):
        post = job.post
        fields = {
            **source_fields(job),
            "via": VIA,
            "tags": json.dumps(danbooru_tags(post)),
            "client_tags": json.dumps([*model_tags(job.scores), STREAMING_TAG]),
        }
        if md5 := original_md5(post):
            fields["md5"] = md5
        body, headers = multipart(fields, job.path)
        try:
            status, response = self.request("images", data=body, headers=headers, timeout=120)
        except HTTPError as error:
            if error.code in (413, 415):
                raise SkipPost(f"monbooru HTTP {error.code}: {error.reason}") from error
            raise
        image = response.get("image", response) if isinstance(response, dict) else None
        image_id = image.get("id") if isinstance(image, dict) else None
        if status not in (200, 201) or type(image_id) is not int or image_id <= 0:
            raise RetryPost("monbooru did not confirm the image ID")
        if warnings := response.get("tag_warnings"):
            LOG.warning("Post %s, monbooru image %s, tag warnings %s", job.id, image_id, warnings)
        if rejected := response.get("rejected_tags"):
            LOG.warning("Post %s, monbooru image %s, rejected tags %s", job.id, image_id, rejected)
        tags = response_tags(image)
        if not any(tag["category"] == "meta" and tag["name"] == "streaming" for tag in tags):
            raise RetryPost(f"monbooru did not confirm {STREAMING_TAG} for image {image_id}")
        wanted = set(model_tags(job.scores))
        existing = score_forms(tags)
        if wanted - existing:
            raise RetryPost("monbooru did not accept both new scores")
        if status == 200 and wanted and (obsolete := existing - wanted):
            self.write_json(f"images/{image_id}/tags", {"tags": sorted(obsolete)}, method="DELETE")
        return image_id, "imported" if status == 201 else "merged"


@dataclass
class Job:
    post: dict
    attempts: int
    path: Path
    scores: tuple[float, float] | None = None
    rescore: bool = False
    sha256: str | None = None
    md5: str | None = None

    @property
    def id(self):
        return self.post["id"]

    @property
    def is_video(self):
        return self.path.suffix[1:] in VIDEO_EXTENSIONS


def response_tags(tags):
    if isinstance(tags, dict):
        tags = tags.get("tags")
    if not isinstance(tags, list) or not all(
        isinstance(tag, dict) and isinstance(tag.get("category"), str) and isinstance(tag.get("name"), str)
        for tag in tags
    ):
        raise RetryPost("invalid monbooru tags response")
    return tags


def score_forms(tags):
    return {f"{tag['category']}:{tag['name']}" for tag in response_tags(tags) if tag["category"] in MODEL_CATEGORIES}


def download_file(request, path, digest, *, terminal_statuses=TERMINAL_CDN_STATUSES):
    size = 0
    deadline = time.monotonic() + DOWNLOAD_DEADLINE_SECONDS
    token = DOWNLOAD_DEADLINE.set(deadline)
    try:
        with HTTP.open(request, timeout=download_timeout(deadline)) as response, path.open("wb") as file:
            buf = memoryview(bytearray(256 * 1024))
            while True:
                count = response.readinto(buf)
                download_timeout(deadline)
                if not count:
                    break
                size += count
                if size > MAX_FILE:
                    raise SkipPost("original exceeds 64 MiB")
                chunk = buf[:count]
                digest.update(chunk)
                file.write(chunk)
    except TimeoutError:
        path.unlink(missing_ok=True)
        raise
    except HTTPError as error:
        if error.code in terminal_statuses:
            error.close()
            raise SkipPost(f"CDN HTTP {error.code}") from None
        raise
    finally:
        DOWNLOAD_DEADLINE.reset(token)
    return size, digest.hexdigest()


def download(job, user_agent):
    post = job.post
    if post.get("is_deleted") or not (url := post.get("file_url")):
        raise SkipPost("original unavailable")
    extension = post.get("file_ext")
    if not isinstance(url, str) or not isinstance(extension, str):
        raise RetryPost("invalid Danbooru original metadata")
    if extension not in IMAGE_EXTENSIONS | VIDEO_EXTENSIONS:
        raise SkipPost(f"unsupported original format {extension!r}")
    expected_size = original_size(post)
    md5 = original_md5(post)
    try:
        host = urlsplit(url)
    except ValueError as error:
        raise RetryPost("invalid Danbooru original URL") from error
    if host.scheme != "https" or not (host.hostname or "").endswith((".donmai.us", ".donmai.moe")):
        raise RetryPost("unexpected Danbooru original URL")

    job.path = job.path.with_suffix(f".{extension}")
    request = Request(url, headers={"User-Agent": user_agent, "Referer": f"{DANBOORU}/posts/{job.id}"})
    size, digest = download_file(request, job.path, hashlib.md5(usedforsecurity=False))
    if not size or (expected_size is not None and size != expected_size):
        raise RetryPost("original size mismatch")
    if md5 and digest != md5:
        raise RetryPost("original MD5 mismatch")


async def video_frame(job, ffmpeg):
    if not ffmpeg:
        raise RetryPost("ffmpeg is required to score the first frame of a video")
    output = job.path.with_suffix(".frame.png")
    process = await asyncio.create_subprocess_exec(
        ffmpeg, "-nostdin", "-loglevel", "error", "-i", str(job.path), "-map", "0:v:0",
        "-frames:v", "1", str(output), stderr=asyncio.subprocess.PIPE,
    )
    try:
        try:
            _, error = await asyncio.wait_for(process.communicate(), 60)
        except TimeoutError:
            raise RetryPost("ffmpeg timed out") from None
        finally:
            await stop_process(process)
        if process.returncode or not output.is_file():
            raise SkipPost(f"could not decode the first video frame: {error.decode(errors='replace').strip()}")
    except BaseException:
        output.unlink(missing_ok=True)
        raise
    return output


async def stop_process(process):
    if process.returncode is None:
        try:
            process.kill()
        except ProcessLookupError:
            pass
        await process.wait()


class Predictor:
    def __init__(self, args, revision):
        self.args = args
        self.import_score_mode = revision.import_score_mode if revision else None
        self.has_xy = getattr(revision, "has_xy", True)
        if not args.scorer_url:
            self.command = [str(args.binary), "--architecture", args.architecture, "--device", args.device,
                            "--head", str(args.head), "--stream"]
            self.import_score_mode = SCORER_MODES[args.architecture]
            self.has_xy = args.architecture != "0.7"
        self.ffmpeg = args.ffmpeg
        self.revision = revision
        self.batch_limit = revision.batch_limit if args.scorer_url and revision else 1
        self.cache_batch_limit = revision.cache_batch_limit if args.scorer_url and revision else 1
        self.process = None
        self.lock = asyncio.Lock()
        # Imports and rescoring share this predictor, including the local stream.
        self.video_slots = asyncio.Semaphore(2)

    async def extract_frame(self, job):
        async with self.video_slots:
            return await video_frame(job, self.ffmpeg)

    async def predict(self, job):
        path = job.path
        frame = None
        try:
            if job.is_video:
                frame = await self.extract_frame(job)
                path = frame
            if self.args.scorer_url:
                digest = job.sha256 if job.rescore and frame is None else None
                return await self.score_file(path, digest)
            async with self.lock:
                return await self.score_file(path)
        finally:
            if frame:
                frame.unlink(missing_ok=True)

    async def score_file(self, path, digest=None):
        if self.args.scorer_url:
            try:
                # HTTP accepts an absolute path on this host.
                payload = {"file": str(path.absolute())}
                if digest is not None:
                    payload["sha256"] = digest
                answer = await asyncio.to_thread(scorer_request, self.args, "/score", payload)
            except HTTPError as error:
                if error.code == 422 and getattr(error, "api_code", None) == "invalid_image":
                    raise SkipPost(f"Rust inference: {error.reason}") from None
                raise RetryPost(f"Rust HTTP scorer returned {error.code}") from error
            except (OSError, IncompleteRead) as error:
                raise RetryPost("Rust HTTP scorer unavailable") from error
            if not isinstance(answer, dict):
                raise RetryPost("invalid Rust HTTP scorer response")
            if self.revision and answer.get("revision") != self.revision.scorer_revision:
                raise RetryPost("Rust HTTP scorer model changed during the cycle")
            if digest is not None and answer.get("sha256") != digest:
                raise RetryPost("Rust HTTP scorer returned another image digest")
            return self.read_scores(answer, path.absolute(), self.import_score_mode)
        starting = self.process is None
        if starting:
            if self.revision:
                self.revision.check()
            self.process = await asyncio.create_subprocess_exec(
                *self.command, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            )
        self.process.stdin.write((json.dumps(str(path)) + "\n").encode())
        try:
            await self.process.stdin.drain()
        except (BrokenPipeError, ConnectionResetError) as error:
            raise RuntimeError("Rust inference closed its input stream") from error
        try:
            line = await asyncio.wait_for(self.process.stdout.readline(), 120)
        except TimeoutError:
            await self.close()
            raise RetryPost("Rust inference timed out") from None
        if not line:
            raise RuntimeError(f"Rust inference process exited with status {await self.process.wait()}")
        if starting and self.revision:
            self.revision.check()
        return self.read_scores(parse_response(line), path, self.import_score_mode)

    async def request_batch(self, payloads):
        try:
            response = await asyncio.to_thread(scorer_request, self.args, "/score-batch", payloads)
        except HTTPError as error:
            raise RetryPost(f"Rust HTTP scorer returned {error.code}") from error
        except (OSError, IncompleteRead) as error:
            raise RetryPost("Rust HTTP scorer unavailable") from error
        if not isinstance(response, dict):
            raise RetryPost("Rust HTTP scorer returned an invalid batch")
        if self.revision and response.get("revision") != self.revision.scorer_revision:
            raise RetryPost("Rust HTTP scorer model changed during the cycle")
        results = response.get("results")
        if not isinstance(results, list) or len(results) != len(payloads) or not all(isinstance(item, dict) for item in results):
            raise RetryPost("Rust HTTP scorer returned an invalid batch")
        return results

    async def predict_batches(self, jobs, monbooru):
        cache_jobs = [job for job in jobs if job.rescore and not job.is_video]
        remaining = [job for job in jobs if not job.rescore or job.is_video]
        if cache_jobs:
            try:
                hits = await self.request_batch([
                    {"sha256": job.sha256, **({"md5": job.md5} if job.md5 else {})}
                    for job in cache_jobs
                ])
            except RetryPost as error:
                for job in cache_jobs:
                    yield job, error
            else:
                for job, answer in zip(cache_jobs, hits, strict=True):
                    if answer.get("error"):
                        yield job, self.batch_scores(answer, None, self.import_score_mode)
                    elif answer.get("sha256") != job.sha256:
                        yield job, RetryPost("Rust HTTP scorer returned another image digest")
                    elif answer.get("cache_miss"):
                        remaining.append(job)
                    else:
                        yield job, self.batch_scores(answer, None, self.import_score_mode)

        if remaining:
            async with aclosing(self.predict_files(remaining, monbooru)) as results:
                async for result in results:
                    yield result

    async def predict_files(self, jobs, monbooru):
        async def prepare(job, frames):
            if job.rescore:
                await asyncio.to_thread(retry_read, monbooru.download_for_rescore, job)
            path = job.path
            if job.is_video:
                path = await self.extract_frame(job)
                frames.append(path)
            payload = {"file": str(path.absolute())}
            if job.rescore and not job.is_video:
                payload["sha256"] = job.sha256
                if job.md5:
                    payload["md5"] = job.md5
            return payload

        # Never gather a ready image and a slow ffmpeg invocation in the same group.
        def file_groups():
            for video in (False, True):
                lane = [job for job in jobs if job.is_video == video]
                for i in range(0, len(lane), self.batch_limit):
                    yield lane[i:i + self.batch_limit]

        groups = file_groups()

        def start_group():
            group = next(groups, None)
            if group is None:
                return None
            frames = []
            pending = asyncio.gather(*(prepare(job, frames) for job in group), return_exceptions=True)
            return group, frames, pending

        # Prepare at most one group ahead while the scorer handles the current files.
        upcoming = start_group()
        try:
            while upcoming:
                group, frames, pending = upcoming
                prepared = await asyncio.shield(pending)
                upcoming = start_group()
                try:
                    async with aclosing(self.score_prepared(group, prepared)) as results:
                        async for result in results:
                            yield result
                finally:
                    for frame in frames:
                        frame.unlink(missing_ok=True)
        finally:
            # Threaded downloads must finish before the temporary directory goes away.
            if upcoming:
                _, frames, pending = upcoming
                await pending
                for frame in frames:
                    frame.unlink(missing_ok=True)

    async def score_prepared(self, jobs, prepared):
        ready = []
        for job, item in zip(jobs, prepared, strict=True):
            if isinstance(item, BaseException):
                yield job, item
            else:
                ready.append((job, item))
        if ready:
            try:
                scores = await self.request_batch([item for _, item in ready])
            except RetryPost as error:
                for job, _ in ready:
                    yield job, error
            else:
                for (job, item), answer in zip(ready, scores, strict=True):
                    if not answer.get("error") and "sha256" in item and item["sha256"] != answer.get("sha256"):
                        yield job, RetryPost("Rust HTTP scorer returned another image digest")
                    else:
                        yield job, self.batch_scores(answer, item["file"], self.import_score_mode)

    @classmethod
    def batch_scores(cls, answer, path, expected_mode=None):
        try:
            return cls.read_scores(answer, path, expected_mode)
        except (SkipPost, RetryPost) as error:
            return error
        except (RuntimeError, ValueError, KeyError, TypeError) as error:
            return RetryPost(f"Invalid Rust HTTP scorer response: {error}")

    @staticmethod
    def read_scores(answer, path, expected_mode=None):
        if not isinstance(answer, dict):
            raise RetryPost("invalid Rust inference response")
        if answer.get("file") != (str(path) if path is not None else None):
            raise RetryPost("Rust inference returned a result for a different file")
        if error := answer.get("error"):
            failure = SkipPost if answer.get("code") == "invalid_image" else RetryPost
            raise failure(f"Rust inference: {error}")
        scores = answer.get("x"), answer.get("y")
        no_xy = scores == (None, None)
        if not no_xy and any(type(value) not in (int, float) or not -10 <= value <= 10 for value in scores):
            raise RetryPost("Rust inference returned an invalid score")
        if no_xy or "import_score" in answer or expected_mode == "regression":
            mode = answer.get("import_score_mode", expected_mode or ("regression" if no_xy else "classification"))
            if mode not in ("classification", "regression") or (expected_mode and mode != expected_mode):
                raise RetryPost("Rust inference returned an unexpected import_score_mode")
            low, high = (-10, 10) if mode == "regression" else (0, 1)
            value = answer.get("import_score")
            if type(value) not in (int, float) or not low <= value <= high:
                raise RetryPost("Rust inference returned an invalid import_score")
            if no_xy:
                threshold = answer.get("import_threshold")
                if threshold is not None and (type(threshold) not in (int, float) or not low <= threshold <= high):
                    raise RetryPost("Rust inference returned an invalid import_threshold")
                band = answer.get("import_band")
                if band is not None and (not isinstance(band, list) or len(band) != 2 or threshold is None
                                         or any(type(v) not in (int, float) for v in band)
                                         or not low <= band[0] <= threshold <= band[1] <= high):
                    raise RetryPost("Rust inference returned an invalid import_band")
                rank = answer.get("rank")
                if rank is not None and (type(rank) not in (int, float) or not -10 <= rank <= 10):
                    raise RetryPost("Rust inference returned an invalid rank")
                return None
        return float(scores[0]), float(scores[1])

    async def close(self):
        if self.process:
            self.process.stdin.close()
            try:
                await asyncio.wait_for(self.process.wait(), 2)
            except TimeoutError:
                await stop_process(self.process)
            self.process = None


async def pipeline(args, monbooru, state, pending, directory, user_agent, predictor):
    downloads = asyncio.Queue(maxsize=8)
    # Only metadata waits here. A run of videos cannot fill the download queue
    # with originals on disk or prevent later static images from reaching it.
    videos = asyncio.Queue(maxsize=len(pending))
    predictions = asyncio.Queue(maxsize=4)
    uploads = asyncio.Queue(maxsize=4)
    downloader_count, video_count, uploader_count = 4, 2, 2
    counts = Counter()

    def finish(job, result):
        job.path.unlink(missing_ok=True)
        counts[result] += 1
        state.complete(job)

    async def handle_job(name, job, handle):
        try:
            await handle(job)
        except SkipPost as error:
            LOG.info("%s %s skipped at %s: %s", "Image" if job.rescore else "Post", job.id, name, error)
            finish(job, "skipped")
        except (OSError, IncompleteRead, RetryPost) as error:
            if job.attempts + 1 >= MAX_RETRY_ATTEMPTS:
                LOG.warning(
                    "%s %s reached %s attempts at %s; archiving in dead_letter: %s",
                    "Image" if job.rescore else "Post", job.id, MAX_RETRY_ATTEMPTS, name, error,
                )
                state.dead_letter(job, error)
                job.path.unlink(missing_ok=True)
                counts["dead_letter"] += 1
            else:
                LOG.warning("%s %s will retry %s: %s", "Image" if job.rescore else "Post", job.id, name, error)
                job.path.unlink(missing_ok=True)
                counts["retry"] += 1
                state.retry(job)

    async def worker(name, queue, handle):
        while (job := await queue.get()) is not None:
            await handle_job(name, job, handle)

    async def feed():
        for item, attempts, rescore in pending:
            prefix = "monbooru" if rescore else "danbooru"
            job = Job(item, attempts, directory / f"{prefix}-{item['id']}", rescore=rescore)
            queue = videos if not rescore and normalized_file_type(item.get("file_ext")) in VIDEO_EXTENSIONS else downloads
            await queue.put(job)
        for _ in range(downloader_count):
            await downloads.put(None)

    async def fetch_original(job):
        if (not args.dry_run and job.post.get("md5")
                and await asyncio.to_thread(monbooru.known_original, job, has_xy=getattr(predictor, "has_xy", True))):
            finish(job, "dedup_md5")
            return False
        await asyncio.to_thread(retry_read, download, job, user_agent)
        return True

    async def fetch(job):
        if job.rescore:
            await asyncio.to_thread(retry_read, monbooru.rescore_original, job)
            if job.is_video:
                await videos.put(job)
                return
            if predictor.batch_limit == 1:
                await asyncio.to_thread(retry_read, monbooru.download_for_rescore, job)
        elif not await fetch_original(job):
            return
        await predictions.put(job)

    async def fetch_all():
        async with asyncio.TaskGroup() as group:
            for _ in range(downloader_count):
                group.create_task(worker("download", downloads, fetch))
        await predictions.put(None)
        for _ in range(video_count):
            await videos.put(None)

    async def scored(job, result):
        if isinstance(result, BaseException):
            raise result
        job.scores = result
        await uploads.put(job)

    async def score(job):
        await scored(job, await predictor.predict(job))

    async def score_group(jobs):
        async with aclosing(predictor.predict_batches(jobs, monbooru)) as results:
            async for job, result in results:
                await handle_job("predict", job, lambda current: scored(current, result))

    async def prepare_video(job):
        if not job.rescore and not await fetch_original(job):
            return
        if predictor.batch_limit > 1:
            # The batch path fetches rescore originals after checking cache eligibility.
            await score_group([job])
        else:
            if job.rescore:
                await asyncio.to_thread(retry_read, monbooru.download_for_rescore, job)
            await score(job)

    async def score_batches():
        ended = False
        while not ended and (first := await predictions.get()) is not None:
            jobs = [first]
            bulk_rescore = first.rescore and predictor.cache_batch_limit > predictor.batch_limit
            limit = predictor.cache_batch_limit if bulk_rescore else predictor.batch_limit
            deadline = None if bulk_rescore else asyncio.get_running_loop().time() + 0.02
            while len(jobs) < limit:
                try:
                    async with asyncio.timeout_at(deadline):
                        job = await predictions.get()
                except TimeoutError:
                    break
                if job is None:
                    ended = True
                    break
                jobs.append(job)
            await score_group(jobs)

    async def score_all():
        async with asyncio.TaskGroup() as group:
            for _ in range(video_count):
                group.create_task(worker("video", videos, prepare_video))
            if predictor.batch_limit > 1:
                group.create_task(score_batches())
            else:
                group.create_task(worker("predict", predictions, score))
        for _ in range(uploader_count):
            await uploads.put(None)

    async def push(job):
        if job.rescore:
            result = await asyncio.to_thread(monbooru.rescore, job)
            LOG.info("Image %s %s, %s", job.id, result, " ".join(model_tags(job.scores)))
            finish(job, result)
            return
        if args.dry_run:
            LOG.info("Post %s would import with %s and %s source tags", job.id,
                     " ".join(model_tags(job.scores)), len(danbooru_tags(job.post)))
            finish(job, "would_import")
            return
        image_id, result = await asyncio.to_thread(monbooru.upload, job)
        LOG.info("Post %s %s as monbooru image %s, %s", job.id, result, image_id,
                 " ".join(model_tags(job.scores)))
        finish(job, result)

    async with asyncio.TaskGroup() as group:
        group.create_task(feed())
        group.create_task(fetch_all())
        group.create_task(score_all())
        for _ in range(uploader_count):
            group.create_task(worker("upload", uploads, push))
    return counts


async def prepare_rescore(monbooru, state, revision, now, *, force=False):
    # This queue only writes X/Y tags. Keep its cursor intact for a rollback.
    if not revision.has_xy:
        return False
    progress = state.rescore_progress()
    if not force and (progress is None or not progress[0].startswith(f"{MODEL_ARCHITECTURE}:")):
        state.start_rescore(revision.fingerprint, 0)
        LOG.info("Recorded architecture %s model %s for new posts", MODEL_ARCHITECTURE, revision.fingerprint[:16])
        return False
    if force or progress[0] != revision.fingerprint:
        newest = await asyncio.to_thread(monbooru.image_ids, limit=1)
        state.start_rescore(revision.fingerprint, newest[0] if newest else 0)
        if newest:
            LOG.info("Model %s, queued rescore through image ID %s", revision.fingerprint[:12], newest[0])
        return bool(newest)
    if progress[1] < progress[2] or state.due_rescore(now, 1):
        return True
    return False


async def queue_rescore(monbooru, state, now, limit):
    _, after, through = state.rescore_progress()
    due = state.due_rescore(now, limit)
    remaining = limit - len(due)
    if remaining and after < through:
        new = []
        while len(new) < remaining and after < through:
            page_limit = min(MONBOORU_PAGE_LIMIT, remaining - len(new))
            page = await asyncio.to_thread(monbooru.image_ids, limit=page_limit, after=after, through=through)
            new.extend(page)
            after = page[-1] if len(page) == page_limit else through
        state.enqueue_rescore(new, after)
        due = state.due_rescore(now, limit)
    return [({"id": image_id}, attempts, True) for image_id, attempts in due]


def cleanup_streaming(monbooru, now):
    return retention_pass(monbooru, now)[0]


def retention_pass(monbooru, now, *, after=0, budget=None):
    monbooru.check_retention_api()
    now = datetime.fromtimestamp(now, timezone.utc)
    rejected_before = now - REJECTED_RETENTION
    recommended_before = now - RECOMMENDED_RETENTION
    # Search through the end of the UTC cutoff day. Deletion rechecks the
    # actual recommendation and exact timestamps inside the transaction.
    exclude_protected = " ".join(f"-meta:{tag}" for tag in sorted(RETENTION_TAGS))

    def query(after):
        # ID-sorted results omit recommendation fields. Require a saved
        # recommendation in every search branch, including for MP4/WebM.
        return " OR ".join(
            f"id:>{after} recommended:{value} date:<={cutoff.date()}T23:59:59Z {exclude_protected}"
            for value, cutoff in (("false", rejected_before), ("true", recommended_before),
                                  ("maybe", recommended_before))
        )

    counts = Counter()
    deadline = None if budget is None else time.monotonic() + budget
    while images := monbooru.search_images(q=query(after), sort="id", order="asc", limit=50):
        ids = [image.get("id") for image in images]
        if len(ids) > 50 or any(type(i) is not int for i in ids) or ids != sorted(set(ids)) or ids[0] <= after:
            raise RetryPost("unexpected image IDs from monbooru")
        candidates = [
            image for image in images
            if ("recommended" not in image or image["recommended"] is not None)
            and not any(tag["category"] == "meta" and tag["name"] in RETENTION_TAGS for tag in response_tags(image))
        ]
        for image in candidates:
            if deadline is not None and time.monotonic() >= deadline:
                return counts, after
            if not isinstance(image.get("ingested_at"), str):
                raise RetryPost("invalid monbooru ingestion time")
            added = datetime.fromisoformat(image["ingested_at"])
            if added.tzinfo is None:
                raise ValueError("streaming ingestion time needs a timezone")
            digest = image["sha256"]
            if not isinstance(digest, str) or not re.fullmatch(r"[a-f0-9]{64}", digest):
                raise ValueError("invalid SHA-256 from the streaming gallery")
            if added <= rejected_before:
                result = monbooru.guarded_delete(image["id"], digest, rejected_before=rejected_before,
                                                 recommended_before=recommended_before)
                counts[result] += 1
                if result == "deleted":
                    LOG.info("Streaming cleanup removed expired image %s", image["id"])
            after = image["id"]
        after = ids[-1]
        if deadline is not None and time.monotonic() >= deadline:
            return counts, after
    return counts, 0


def danbooru_headers(args):
    headers = {"User-Agent": f"MonLearner/{MODEL_ARCHITECTURE} (monbooru streaming importer)"}
    if args.danbooru_config:
        config = json.loads(args.danbooru_config.read_text())
        if user_id := config.get("user_id"):
            headers["User-Agent"] = f"MonLearner/{MODEL_ARCHITECTURE} (user #{int(user_id)})"
        if key := config.get("api_key"):
            credentials = f"{config['login']}:{key}".encode()
            headers["Authorization"] = f"Basic {base64.b64encode(credentials).decode()}"
    return headers


async def process_batch(args, monbooru, state, jobs, user_agent, predictor):
    with tempfile.TemporaryDirectory(prefix="monbooru-streaming-") as temp:
        return await pipeline(args, monbooru, state, jobs, Path(temp), user_agent, predictor)


async def import_batch(args, monbooru, state, headers, predictor):
    now = int(time.time())
    failed = False
    limit = args.limit if args.limit is not None else MAX_POSTS
    retries = state.due(now, limit, fresh=False)
    # A single slot goes to a due retry. Larger batches reserve a quarter for discovery.
    reserved = (limit + 3) // 4 if limit >= 2 else 0
    fresh_limit = max(reserved, limit - len(retries))
    fresh = state.due(now, fresh_limit, fresh=True)
    if remaining := fresh_limit - len(fresh):
        try:
            posts = await asyncio.to_thread(danbooru_posts, state.last_id, remaining, headers)
        except (OSError, IncompleteRead, RetryPost, ValueError) as error:
            LOG.error("Danbooru posts.json failed: %s", error)
            failed = True
        else:
            state.enqueue(posts)
            LOG.info("Discovered %s posts, last ID %s", len(posts), state.last_id)
            fresh.extend((post, 0) for post in posts)
    due = retries[:limit - len(fresh)] + fresh
    if not due:
        return Counter(), failed
    if monbooru:
        try:
            await asyncio.to_thread(monbooru.ensure_categories, has_xy=predictor.has_xy)
        except (OSError, IncompleteRead, RetryPost, ValueError, KeyError) as error:
            LOG.error("Import setup failed: %s", error)
            return Counter(), True
    jobs = [(post, attempts, False) for post, attempts in due]
    LOG.info("Queued %d new posts and %d retries", len(fresh), len(jobs) - len(fresh))
    return await process_batch(args, monbooru, state, jobs, headers["User-Agent"], predictor), failed


async def poll_imports(args, monbooru, state, predictor, rescore_done):
    counts = Counter()
    failed = False
    try:
        headers = danbooru_headers(args)
    except (OSError, ValueError, KeyError, TypeError) as error:
        LOG.error("Danbooru configuration failed: %s", error)
        return counts, True
    while True:
        next_poll = time.monotonic() + IMPORT_INTERVAL
        batch, batch_failed = await import_batch(args, monbooru, state, headers, predictor)
        counts.update(batch)
        failed |= batch_failed
        if rescore_done.is_set():
            return counts, failed
        try:
            await asyncio.wait_for(rescore_done.wait(), max(0, next_poll - time.monotonic()))
        except TimeoutError:
            continue
        return counts, failed


async def drain_rescore(args, monbooru, state, revision, predictor, rescore_done):
    counts = Counter()
    try:
        if monbooru is None or not await prepare_rescore(
            monbooru, state, revision, int(time.time()), force=args.rescore,
        ):
            return counts, False
        await asyncio.to_thread(monbooru.ensure_categories)
        limit = args.limit if args.limit is not None else max(MAX_POSTS, predictor.cache_batch_limit)
        while jobs := await queue_rescore(monbooru, state, int(time.time()), limit):
            LOG.info("Queued %d existing images for rescore", len(jobs))
            counts.update(await process_batch(args, monbooru, state, jobs, "", predictor))
            _, after, through = state.rescore_progress()
            LOG.info("Rescore batch completed, cursor %d/%d", after, through)
        return counts, False
    except (OSError, IncompleteRead, RetryPost, ValueError, KeyError) as error:
        LOG.error("Rescore failed: %s", error)
        return counts, True
    finally:
        rescore_done.set()


async def run_retention(monbooru, state):
    if monbooru is None:
        return False
    try:
        cleanup, after = await asyncio.to_thread(
            retention_pass, monbooru, int(time.time()), after=state.retention_after(), budget=60,
        )
        state.save_retention_after(after)
        LOG.info("Streaming cleanup cursor %d: %s", after, dict(cleanup))
        return False
    except (OSError, IncompleteRead, RetryPost, ValueError, KeyError) as error:
        LOG.error("Streaming cleanup failed: %s", error)
        return True


async def run_streaming(args, monbooru, state, revision):
    predictor = Predictor(args, revision)
    rescore_done = asyncio.Event()
    try:
        async with asyncio.TaskGroup() as group:
            rescore = group.create_task(drain_rescore(args, monbooru, state, revision, predictor, rescore_done))
            imports = group.create_task(poll_imports(args, monbooru, state, predictor, rescore_done))
            retention = group.create_task(run_retention(monbooru, state))
    finally:
        await predictor.close()
    imports_done, imports_failed = imports.result()
    rescored, rescore_failed = rescore.result()
    counts = imports_done + rescored
    if counts:
        LOG.info("Cycle completed, %s", ", ".join(f"{key}={value}" for key, value in sorted(counts.items())))
    return int(imports_failed or rescore_failed or retention.result() or counts["retry"] > 0 or counts["dead_letter"] > 0)


def run(args):
    monbooru = None if args.dry_run else Monbooru(args.monbooru_config)
    with state_db(None if args.dry_run else args.state) as db:
        state = State(db, f"{monbooru.url}/{GALLERY}" if monbooru else "dry-run")
        revision = model_revision(args, state) if monbooru else None
        LOG.info("Monstream ready; state and scorer revision verified")
        return asyncio.run(run_streaming(args, monbooru, state, revision))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    dist = ROOT / "rust-infer/dist"
    parser.add_argument("--monbooru-config", type=Path, default=ROOT.parent / "monscorer/config.json",
                        help="JSON file with monbooru URL and read/write token")
    parser.add_argument("--danbooru-config", type=Path, help="JSON with user_id and optional login/api_key")
    parser.add_argument("--state", type=Path, default=ROOT / ".monlearner/monbooru-streaming.sqlite3")
    parser.add_argument("--limit", type=int, help="cap import and rescore batches (defaults depend on scorer capability)")
    parser.add_argument("--binary", type=Path)
    parser.add_argument("--head", type=Path, default=dist / f"monlearner-head-v{MODEL_ARCHITECTURE}.safetensors")
    parser.add_argument("--scorer-url", help="Loopback URL of the shared Rust scorer")
    parser.add_argument("--scorer-token-file", type=Path, help="Bearer token file for the shared Rust scorer")
    parser.add_argument("--device", choices=("cpu", "metal"), default="cpu")
    parser.add_argument("--ffmpeg", default=shutil.which("ffmpeg"))
    parser.add_argument("--dry-run", action="store_true", help="score posts without writing to monbooru or disk state")
    parser.add_argument("--rescore", action="store_true", help="queue existing streaming images for a one-time rescore")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    if args.limit is not None and not 1 <= args.limit <= MAX_POSTS:
        parser.error(f"--limit must be between 1 and {MAX_POSTS}")
    if args.dry_run and args.rescore:
        parser.error("--dry-run is for new Danbooru posts and cannot be combined with --rescore")
    try:
        settings = json.loads(args.monbooru_config.read_text()) if args.monbooru_config.is_file() else {}
        args.scorer_url = args.scorer_url or settings.get("scorer_url")
        args.head = args.head.absolute()
        args.architecture = MODEL_ARCHITECTURE
        if not args.scorer_url and args.head.is_file():
            with args.head.open("rb") as stream:
                args.architecture = read_head_header(stream).get("__metadata__", {}).get("architecture")
            if args.architecture not in SCORER_MODES:
                parser.error(f"unsupported Rust head architecture: {args.architecture}")
        if args.binary is None:
            suffix = "-metal" if args.device == "metal" else ""
            args.binary = dist / f"monlearner-v{args.architecture}{suffix}"
        args.binary = args.binary.absolute()
        token_path = args.scorer_token_file or settings.get("scorer_token_file")
        if args.scorer_url:
            parsed = urlsplit(args.scorer_url)
            if (parsed.scheme != "http" or parsed.hostname not in ("127.0.0.1", "::1") or not parsed.port
                    or parsed.username is not None or parsed.path not in ("", "/") or parsed.query or parsed.fragment):
                parser.error("--scorer-url must be a loopback HTTP address with a port")
            if not token_path:
                parser.error("provide --scorer-token-file with --scorer-url")
            args.scorer_url = args.scorer_url.rstrip("/")
            args.scorer_token = Path(token_path).read_text().strip()
            if len(args.scorer_token) < 32 or not args.scorer_token.isascii() or not args.scorer_token.isalnum():
                parser.error("invalid shared scorer token")
        else:
            for path in (args.binary, args.head):
                if not path.is_file():
                    parser.error(f"required Rust inference asset is missing: {path}")
    except (OSError, ValueError, TypeError) as error:
        parser.error(str(error))
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    try:
        return run(args)
    except BlockingIOError:
        LOG.info("A previous streaming import is still running")
        return 0
    except (OSError, RetryPost, ValueError, KeyError) as error:
        LOG.error("Streaming import failed: %s", error)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
