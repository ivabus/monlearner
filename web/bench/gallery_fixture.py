"""Loopback-only, disposable Monbooru fixture for the HTTP latency sweep (not a general query parser)."""

import hashlib
import io
import json
import random
import re
import time
from bisect import bisect_right
from email.parser import BytesParser
from email.policy import default as mime_policy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from urllib.parse import parse_qs, urlsplit

from PIL import Image


def tag(s):
    category, name = s.split(":", 1)
    return {"category": category, "name": name}


class Gallery:
    def __init__(self):
        self.rows, self.files = {}, {}
        self.requests = 0
        self.delay = 0
        self.fail_id = None
        for i in range(1, 49):
            width, height = 420 + i * 2, 320 + i
            b = io.BytesIO()
            if i == 37:
                width, height = 2560, 1920
                Image.frombytes("RGB", (width, height), random.Random(37).randbytes(width * height * 3)).save(
                    b, "JPEG", quality=90
                )
            else:
                Image.new("RGB", (width, height), (i * 5, 120, 40)).save(b, "JPEG")
            data = self.files[i] = b.getvalue()
            tags = ["rating:general"]
            if i <= 32:
                tags.append("meta:import" if i % 2 else "meta:no_import")
            if i % 3:
                tags += ["style:2", "quality:3"]
            if i == 33:
                tags.append("meta:train_import")
            self.rows[i] = {
                "id": i,
                "gallery": "default" if i <= 24 else "streaming",
                "md5": hashlib.md5(data).hexdigest(),
                "sha256": hashlib.sha256(data).hexdigest(),
                "phash": f"{random.Random(i // 2).getrandbits(64):016x}",
                "tags": list(map(tag, tags)),
                "canonical_path": f"/fixture/orig/{i}.jpg",
                "width": width,
                "height": height,
                "file_size": len(data),
                "is_inbox": i >= 33,
            }
        self.index()

    def index(self):
        self.scans = {}
        self.by_md5 = {(r["gallery"], r["md5"]): r for r in self.rows.values()}
        self.by_id = {(r["gallery"], r["id"]): r for r in self.rows.values()}

    def search(self, p):
        q = p.get("q", "")
        scan = not self.files and p.get("sort") == "id" and p.get("order") == "asc" and "page" not in p
        if scan:
            # Frozen snapshots: emulate indexed cursor scans, not repeated full scans in Python.
            cursor = re.search(r" id:>(\d+)$", q)
            after = int(cursor[1]) if cursor else 0
            q = q[: cursor.start()] if cursor else q
            cache_key = (p.get("gallery"), q)
            if cache_key in self.scans:
                keys, rows = self.scans[cache_key]
                start = bisect_right(keys, after)
                return {"total": len(rows), "results": rows[start : start + int(p["limit"])]}
        hashes = re.findall(r"\bmd5:([a-f0-9]{32})", q)
        ids = re.findall(r"\bid:(\d+)\b", q)
        rows = (
            [
                self.by_md5[p.get("gallery"), k]
                for k in dict.fromkeys(hashes)
                if (p.get("gallery"), k) in self.by_md5
            ]
            if hashes
            else [
                self.by_id[p.get("gallery"), int(k)]
                for k in dict.fromkeys(ids)
                if (p.get("gallery"), int(k)) in self.by_id
            ]
            if ids
            else self.rows.values()
        )
        rows = [r for r in rows if r["gallery"] == p.get("gallery")]
        if m := re.search(r"hash:([a-f0-9]{64})", q):
            rows = [r for r in rows if r["sha256"] == m[1]]
        if m := re.search(r"id:([<>])(\d+)", q):
            rows = [r for r in rows if (r["id"] > int(m[2]) if m[1] == ">" else r["id"] < int(m[2]))]
        eligible = "( inbox:true OR meta:train_import )"
        if eligible in q:
            rows = [r for r in rows if r["is_inbox"] or tag("meta:train_import") in r["tags"]]
            q = q.replace(eligible, "")
        elif "inbox:true" in q:
            rows = [r for r in rows if r["is_inbox"]]
        required = re.findall(r"(-?)(meta:[a-z_]+|rating:general)", q)
        categories = re.findall(r"(-?)recommended:(true|maybe|false)", q)

        def keep(r):
            labels = {f"{t['category']}:{t['name']}" for t in r["tags"]}
            if "meta:import OR meta:no_import" in q:
                return bool(labels & {"meta:import", "meta:no_import"})
            for neg, t in required:
                if (t in labels) == bool(neg):
                    return False
            for neg, category in categories:
                if (category == r.get("bucket", ("true", "maybe", "false")[r["id"] % 3])) == bool(neg):
                    return False
            return True

        rows = [r for r in rows if keep(r)]
        if p.get("sort") == "import_score":
            def prediction(row):
                bucket = row.get("bucket", ("true", "maybe", "false")[row["id"] % 3])
                score = row.get("import_score", {"true": .85, "maybe": .5, "false": .1}.get(bucket))
                return {**row, "import_score": score, "recommended": bucket if score is not None else None}

            direction = 1 if p.get("order") == "asc" else -1

            def position(score, image_id):
                return score is None, direction * (score or 0), direction * image_id

            rows = sorted(map(prediction, rows), key=lambda r: position(r["import_score"], r["id"]))
            if cursor := p.get("after_import_score"):
                value, image_id = cursor.split("~")
                after = position(None if value == "none" else float(value), int(image_id))
                rows = [r for r in rows if position(r["import_score"], r["id"]) > after]
        else:
            rows.sort(
                key=lambda r: ((r["file_size"] if p.get("sort") == "filesize" else 0), r["id"]),
                reverse=p.get("order") == "desc",
            )
        if p.get("sort") == "random":
            random.Random(42).shuffle(rows)
        limit = int(p.get("limit", 200))
        start = (int(p.get("page", 1)) - 1) * limit
        if scan:
            keys = [r["id"] for r in rows]
            self.scans[cache_key] = (keys, rows)
            start = bisect_right(keys, after)
        return {"total": len(rows), "results": rows[start : start + limit]}

    def __enter__(self):
        g = self

        class Handler(BaseHTTPRequestHandler):
            def handle_request(self):
                g.requests += 1
                if g.delay:
                    time.sleep(g.delay)
                u = urlsplit(self.path)
                p = {k: v[0] for k, v in parse_qs(u.query).items()}
                path = u.path.removeprefix("/api/v1/")
                m = re.fullmatch(r"images/(\d+)(?:/(file|thumbnail|tags|guarded))?", path)
                data = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                status, mime = 200, "application/json"
                if self.command == "GET" and path == "images/search":
                    body = g.search(p)
                elif self.command == "POST" and path == "images" and p.get("gallery") == "default":
                    message = BytesParser(policy=mime_policy).parsebytes(
                        b"Content-Type: " + self.headers["Content-Type"].encode() + b"\r\n\r\n" + data
                    )
                    parts = {
                        part.get_param("name", header="content-disposition"): part.get_payload(decode=True)
                        for part in message.iter_parts()
                    }
                    image = parts["file"]
                    original = g.by_md5["streaming", hashlib.md5(image).hexdigest()]
                    copy_id = max(g.files) + 1
                    g.files[copy_id] = image
                    body = {
                        **original,
                        "id": copy_id,
                        "gallery": "default",
                        "canonical_path": f"/fixture/copy/{copy_id}.jpg",
                        "tags": list(map(tag, json.loads(parts["client_tags"]))),
                    }
                    g.rows[copy_id] = body
                    g.index()
                elif m and (r := g.by_id.get((p.get("gallery"), int(m[1])))):
                    id_ = r["id"]
                    if self.command == "GET" and m[2] in ("file", "thumbnail"):
                        if id_ in g.files:
                            body, mime = g.files[id_], "image/jpeg"
                        else:
                            status, body = 404, {}
                    elif self.command == "GET" and not m[2]:
                        if g.fail_id == id_:
                            g.fail_id = None
                            status, body = 503, {}
                        else:
                            body = r
                    elif m[2] == "tags":
                        change = list(map(tag, json.loads(data)["tags"]))
                        r["tags"] = [t for t in r["tags"] if t not in change] + (
                            change if self.command == "POST" else []
                        )
                        body = r["tags"]
                    elif self.command == "PATCH":
                        r["is_inbox"] = json.loads(data)["is_inbox"]
                        body = r
                    elif (
                        self.command == "DELETE"
                        and m[2] == "guarded"
                        and json.loads(data)["sha256"] == r["sha256"]
                    ):
                        del g.rows[id_]
                        g.index()
                        body = {"kept_changed_files": 0}
                    else:
                        status, body = 400, {}
                else:
                    status, body = 404, {}
                out = body if isinstance(body, bytes) else json.dumps(body, separators=(",", ":")).encode()
                self.send_response(status)
                self.send_header("Content-Type", mime)
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                try:
                    self.wfile.write(out)
                except (BrokenPipeError, ConnectionResetError):
                    pass  # The browser cancels prefetches when the active filter changes.

            do_GET = do_POST = do_PATCH = do_DELETE = handle_request

            def log_message(self, *_):
                pass

        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.http.server_port}"
        self.thread = Thread(target=self.http.serve_forever, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.http.shutdown()
        self.http.server_close()
        self.thread.join()
