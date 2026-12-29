"""Rescore Monbooru galleries through the shared rust-infer HTTP service.

Run with --dry-run first. Rerun the same command without --force to resume.
Cache lookups for all galleries finish before any originals are encoded.
"""

import argparse
from contextlib import ExitStack, closing
from dataclasses import dataclass
import hashlib
from http.client import HTTPException
from ipaddress import ip_address
import json
import math
import os
from pathlib import Path
import random
import signal
import sqlite3
import sys
import time
import tomllib
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener


MAX_BATCH = 512
DEFAULT_SCORER_URL = "http://127.0.0.1:18457"
RANGES = {"classification": (0, 1), "regression": (-10, 10)}
RED, YELLOW, GREEN = (242, 118, 119), (255, 208, 116), (117, 222, 166)


def classify(score, threshold, band, mode):
    """Mirror scoreRange.classify and transition in recommendation/client.go."""
    low, high = RANGES[mode]

    def valid(n):
        return type(n) in (int, float) and low <= n <= high

    if not valid(score) or not valid(threshold):
        raise ValueError(f"invalid {mode} import_score or import_threshold")

    def transition(boundary, limit, start, end):
        half = min(.02 * (high - low), boundary - low, high - boundary, limit)
        if score >= boundary + half:
            return end
        if score <= boundary - half:
            return start
        fraction = (score - (boundary - half)) / (2 * half)
        return tuple(a + (b - a) * fraction for a, b in zip(start, end))

    value = "true" if score >= threshold else "false"
    if band is None:
        color = transition(threshold, high - low, RED, GREEN)
    else:
        if (not isinstance(band, list) or len(band) != 2 or not all(map(valid, band))
                or not band[0] <= threshold <= band[1]):
            raise ValueError(f"invalid {mode} import_band")
        left, right = band
        if left <= score <= right:
            value = "maybe"
        limit = (right - left) / 4
        if left == score == right:
            color = YELLOW
        elif score < (left + right) / 2:
            color = transition(left, limit, RED, YELLOW)
        else:
            color = transition(right, limit, YELLOW, GREEN)
    # All channels are positive. Go's math.Round rounds half up.
    return value, "#" + "".join(f"{math.floor(c + .5):02x}" for c in color)


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


class RescoreStopped(Exception):
    """Unwind a cancelled HTTP request without recording a scoring error."""


class Scorer:
    def __init__(self, args, config, base, progress):
        self.progress = progress
        url = args.scorer_url or config.get("endpoint") or DEFAULT_SCORER_URL
        parsed = urlsplit(url)
        if (parsed.scheme != "http" or not parsed.hostname or not parsed.port or parsed.username is not None
                or parsed.query or parsed.fragment or parsed.path not in ("", "/")
                or not (parsed.hostname == "localhost" or ip_address(parsed.hostname).is_loopback)):
            raise ValueError("expected a loopback HTTP scorer URL with a port")
        self.url = url.rstrip("/")
        token = os.environ.get("MONLEARNER_SCORER_TOKEN", "").strip()
        if args.token_file:
            token = args.token_file.read_text().strip()
        elif not token and config.get("token_file"):
            token = (base / config["token_file"]).read_text().strip()
        if not token or not token.isascii() or any(c.isspace() for c in token):
            raise ValueError("provide a valid --token-file or MONLEARNER_SCORER_TOKEN")
        self.headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
        self.timeout = args.timeout
        self.http = build_opener(ProxyHandler({}), NoRedirect())
        health = self.request("/health")
        head = health.get("revision")
        if health.get("status") != "ok" or not isinstance(head, str) or not head.strip():
            raise ValueError("scorer /health requires status ok and a nonempty revision")
        if "import_threshold" in health and health["import_threshold"] is None:
            raise ValueError("scorer /health reports no import head")
        if config.get("head"):
            with (base / config["head"]).open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != head:
                    raise ValueError("scorer /health revision differs from recommendation.head")

        # The wire revision identifies the head. Monbooru's newHTTPClient
        # namespaces the stored revision by transport version and device.
        device = args.recommendation_device or config.get("device") or "cpu"
        if device not in ("cpu", "metal"):
            raise ValueError("invalid recommendation device")
        self.head = head
        self.revision = hashlib.sha256(f"http:score-v1:{device}:{head}".encode()).hexdigest()
        standalone = health.get("architecture") == "0.7" or health.get("has_xy") is False
        self.mode = health.get("import_score_mode", "regression" if standalone else "classification")
        if not isinstance(self.mode, str) or self.mode not in RANGES or (standalone and self.mode != "regression"):
            raise ValueError("invalid scorer /health import_score_mode")
        self.threshold = health.get("import_threshold")
        self.band = health.get("import_band")
        self.has_rank = bool(health.get("has_rank"))
        cache = health.get("cache_batch_limit", health.get("batch_limit", 1))
        encoder = health.get("encoder_batch", 1)
        file_limit = health.get("batch_limit", encoder)
        if any(type(n) is not int or n < 1 for n in (cache, encoder, file_limit)):
            raise ValueError("invalid scorer /health batch limits")
        self.batch_size = min(args.batch_size, cache, MAX_BATCH)
        self.file_batch = min(encoder, file_limit, self.batch_size)

    def request(self, route, payload=None):
        body = None if payload is None else json.dumps(payload).encode()
        req = Request(self.url + route, data=body, headers=self.headers)
        for attempt in range(5):
            self.progress.check_stopped()
            try:
                with self.http.open(req, timeout=self.timeout) as response:
                    if response.status != 200:
                        raise ValueError(f"{route} returned HTTP {response.status}")
                    data = json.loads(response.read(1 << 20))
                    if not isinstance(data, dict):
                        raise ValueError(f"invalid {route} response")
                    return data
            except HTTPError as exc:
                exc.close()
                self.progress.check_stopped()
                if exc.code not in (429, 502, 503, 504) or attempt == 4:
                    raise ValueError(f"{route} returned HTTP {exc.code}") from exc
            except (OSError, HTTPException):  # Includes TimeoutError and URLError.
                self.progress.check_stopped()
                if attempt == 4:
                    raise
            self.progress.wait_retry(.25 * 2 ** attempt * random.uniform(.75, 1.25))

    def score(self, items):
        reply = self.request("/score-batch", items)
        if reply.get("revision") != self.head:
            raise ValueError("scorer revision changed during the run")
        results = reply.get("results")
        if (not isinstance(results, list) or len(results) != len(items)
                or not all(isinstance(r, dict) for r in results)):
            raise ValueError("invalid /score-batch results")
        for item, result in zip(items, results):
            if result.get("error"):
                continue
            if result.get("revision") != self.head:
                raise ValueError("invalid item revision in /score-batch")
            if result.get("sha256") != item["sha256"] or result.get("file") != item.get("file"):
                raise ValueError("unexpected digest or file in /score-batch")
        return results


@dataclass
class Progress:
    total: int = 0
    done: int = 0
    saved: int = 0
    misses: int = 0
    recovered: int = 0
    errors: int = 0
    changed: int = 0
    stop_signal: int = 0
    last: float = 0

    @property
    def stopped(self):
        return bool(self.stop_signal)

    def stop(self, signum, frame):
        self.stop_signal = signum

    def check_stopped(self):
        if self.stopped:
            raise RescoreStopped

    def wait_retry(self, delay):
        # Keep the signal handler lock-free. Python resumes sleep after a signal.
        deadline = time.monotonic() + delay
        while (remaining := deadline - time.monotonic()) > 0:
            self.check_stopped()
            time.sleep(min(.05, remaining))

    def start(self, phase, total):
        self.phase, self.total, self.done = phase, total, 0
        self.started = time.monotonic()
        self.last = 0

    def show(self, final=False):
        now = time.monotonic()
        tty = sys.stderr.isatty()
        if not final and now - self.last < (.2 if tty else 10):
            return
        self.last = now
        fraction = self.done / self.total if self.total else 1
        rate = self.done / max(now - self.started, .001)
        eta = round((self.total - self.done) / rate) if rate else 0
        bar = ("#" * int(20 * fraction)).ljust(20, ".")
        line = (f"{self.phase} [{bar}] {self.done:,} / {self.total:,} ({fraction:.1%})"
                f" · {rate:,.0f} img/s · ETA {eta // 60}m{eta % 60:02d}s"
                f" · misses {self.misses:,} · errors {self.errors:,}")
        print(("\r" if tty else "") + line, end="" if tty and not final else "\n",
              file=sys.stderr, flush=True)


class Gallery:
    def __init__(self, db, path, root, args, scorer):
        self.db, self.path, self.root = db, path, root
        self.misses = [] if args.fallback_files else None
        db.execute("PRAGMA busy_timeout = 10000")
        db.execute("PRAGMA foreign_keys = ON")
        columns = {r[1] for r in db.execute("PRAGMA table_info(image_recommendations)")}
        self.with_mode = "score_mode" in columns
        self.with_rank = "rank" in columns
        if not {"image_id", "sha256", "revision", "score", "value", "color"} <= columns:
            raise ValueError(f"{path}: incompatible image_recommendations schema")
        if scorer.mode == "regression" and not self.with_mode:
            raise ValueError(f"{path}: regression requires image_recommendations.score_mode. "
                             "Start Monbooru first to migrate the gallery database.")
        if scorer.has_rank and not self.with_rank:
            raise ValueError(f"{path}: scorer with has_rank=true requires image_recommendations.rank. "
                             "Start Monbooru first to migrate the gallery database.")

        eligible = """i.is_missing = 0 AND i.sha256 <> ''
            AND i.file_type IN ('jpeg','png','webp','avif','jxl','gif')"""
        if args.scope == "inbox":
            eligible += " AND i.is_inbox = 1"
        self.params = ()
        if not args.force:
            eligible += """ AND NOT EXISTS (SELECT 1 FROM image_recommendations r
                WHERE r.image_id = i.id AND r.sha256 = i.sha256 AND r.revision = ?"""
            self.params = (scorer.revision,)
            if self.with_mode:
                eligible += " AND COALESCE(NULLIF(r.score_mode, ''), 'classification') = ?"
                self.params += (scorer.mode,)
            if scorer.has_rank:
                eligible += " AND r.rank IS NOT NULL"
            eligible += ")"
        # Keep keyset pages on the rowid b-tree, even with file_type indexes.
        source = f"FROM images AS i NOT INDEXED WHERE {eligible}"
        self.count, self.max_id = db.execute(f"SELECT count(*), max(i.id) {source}", self.params).fetchone()
        images = {r[1] for r in db.execute("PRAGMA table_info(images)")}
        if args.fallback_files and "canonical_path" not in images:
            raise ValueError(f"{path}: --fallback-files requires images.canonical_path")
        md5 = "i.md5" if "md5" in images else "''"
        stored_revision = "(SELECT revision FROM image_recommendations WHERE image_id = i.id)"
        self.cache_query = f"SELECT i.id, i.sha256, {md5}, {stored_revision} {source}"
        self.file_query = f"SELECT i.id, i.sha256, {md5}, i.canonical_path {source}"
        self.stale = db.execute("SELECT count(*) FROM image_recommendations WHERE revision <> ?",
                                (scorer.revision,)).fetchone()[0]

        # Recheck eligibility, digest and the original revision under the write lock.
        fields = ["revision", "score", "value", "color"]
        if self.with_mode:
            fields.append("score_mode")
        if self.with_rank:
            fields.append("rank")
        updates = ", ".join(f"{key} = excluded.{key}" for key in ["sha256", *fields])
        self.upsert = f"""INSERT INTO image_recommendations (image_id, sha256, {', '.join(fields)})
            SELECT i.id, i.sha256, {', '.join('?' for _ in fields)} FROM images i
            WHERE i.id = ? AND i.sha256 = ? AND {eligible}
              AND {stored_revision} IS ?
            ON CONFLICT(image_id) DO UPDATE SET {updates}"""

    def prune(self, revision):
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            return self.db.execute("DELETE FROM image_recommendations WHERE revision <> ?", (revision,)).rowcount

    def save(self, rows):
        if not rows:
            return 0
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            return self.db.executemany(self.upsert, rows).rowcount

    def batch(self, scorer, progress, batch, files=False):
        items = [item for _, item, _ in batch]
        results = scorer.score(items)
        rows = []
        for (image_id, item, initial_revision), result in zip(batch, results):
            try:
                if result.get("error"):
                    raise ValueError(result["error"])
                if result.get("cache_miss") is True and not files:
                    if self.misses is not None:
                        self.misses.append((image_id, initial_revision))
                    progress.misses += 1
                    continue
                if result.get("import_score_mode") not in (None, "", scorer.mode):
                    raise ValueError("import_score_mode differs from /health")
                score = result.get("import_score")
                value, color = classify(score, result.get("import_threshold", scorer.threshold),
                                        result.get("import_band", scorer.band), scorer.mode)
            except ValueError as exc:
                progress.errors += 1
                if progress.errors <= 10:
                    print(f"\n{self.path} image {image_id}: {exc}", file=sys.stderr)
                continue
            mode = (scorer.mode,) if self.with_mode else ()
            raw_rank = result.get("rank")
            rank_val = float(raw_rank) if type(raw_rank) in (int, float) and math.isfinite(raw_rank) and -10 <= raw_rank <= 10 else None
            rank_col = (rank_val,) if self.with_rank else ()
            rows.append((scorer.revision, score, value, color, *mode, *rank_col, image_id, item["sha256"],
                         *self.params, initial_revision))
        saved = self.save(rows)
        progress.saved += saved
        progress.changed += len(rows) - saved
        if files:
            progress.recovered += saved
        progress.done += len(batch)
        progress.show()

    @staticmethod
    def item(sha256, md5):
        return {"sha256": sha256, **({"md5": md5} if md5 else {})}

    def cache_pass(self, scorer, progress):
        last_id = None
        while not progress.stopped and progress.done < progress.total:
            limit = min(scorer.batch_size, progress.total - progress.done)
            after = " AND i.id > ?" if last_id is not None else ""
            params = self.params + (() if last_id is None else (last_id,))
            page = self.db.execute(self.cache_query + after + " AND i.id <= ? ORDER BY i.id ASC LIMIT ?",
                                   (*params, self.max_id, limit)).fetchall()
            if not page or progress.stopped:
                break
            last_id = page[-1][0]
            self.batch(scorer, progress,
                       [(idx, self.item(sha, md5), revision) for idx, sha, md5, revision in page])
            if len(page) < limit:
                break

    def file_pass(self, scorer, progress):
        # Keep the original revisions across both passes. Re-read paths in bounded pages.
        batch = []
        for start in range(0, len(self.misses), MAX_BATCH):
            if progress.stopped:
                return
            revisions = dict(self.misses[start:start + MAX_BATCH])
            query = self.file_query + f" AND i.id IN ({','.join('?' for _ in revisions)}) ORDER BY i.id"
            page = self.db.execute(query, (*self.params, *revisions)).fetchall()
            progress.done += len(revisions) - len(page)
            for idx, sha, md5, name in page:
                if progress.stopped:
                    return
                try:
                    path = (self.root / name).resolve(strict=True)
                    if not path.is_relative_to(self.root) or not path.is_file():
                        progress.done += 1
                        continue
                except (OSError, RuntimeError, ValueError):
                    progress.done += 1
                    continue
                batch.append((idx, dict(self.item(sha, md5), file=str(path)), revisions[idx]))
                if len(batch) == scorer.file_batch:
                    self.batch(scorer, progress, batch, files=True)
                    batch = []
            progress.show()
        if batch and not progress.stopped:
            self.batch(scorer, progress, batch, files=True)


def arguments(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--db", type=Path, action="append", help="existing monbooru.db (repeatable)")
    source.add_argument("--data", type=Path, help="directory containing gallery subdirectories")
    parser.add_argument("--gallery", action="append", help="gallery under --data (default: default and streaming)")
    parser.add_argument("--monbooru-toml", type=Path, help="read paths and recommendation settings")
    parser.add_argument("--scorer-url", help=f"loopback scorer (default {DEFAULT_SCORER_URL})")
    parser.add_argument("--recommendation-device", choices=("cpu", "metal"),
                        help="override recommendation.device for Monbooru's stored revision (default cpu)")
    parser.add_argument("--token-file", type=Path, help="overrides MONLEARNER_SCORER_TOKEN and TOML")
    parser.add_argument("--scope", choices=("all", "inbox"), default="all")
    parser.add_argument("--batch-size", type=int, default=MAX_BATCH, help="cache batch size (default 512)")
    parser.add_argument("--fallback-files", action="store_true", help="encode available originals on cache misses")
    parser.add_argument("--gallery-root", action="append", metavar="[NAME=]PATH",
                        help="originals root, optionally per gallery (default database directory)")
    parser.add_argument("--prune-stale", action="store_true", help="delete other revisions across each entire gallery")
    resume = parser.add_mutually_exclusive_group()
    resume.add_argument("--force", action="store_true", help="rescore even current rows")
    resume.add_argument("--resume", dest="force", action="store_false", help="skip current rows (default)")
    parser.add_argument("--dry-run", action="store_true", help="only check health and count rows")
    parser.add_argument("--limit", type=int, help="maximum number of images to attempt across all galleries")
    parser.add_argument("--timeout", type=float, default=120, help="seconds per HTTP request (default 120)")
    args = parser.parse_args(argv)
    if args.db and args.gallery:
        parser.error("--gallery requires a data directory, not --db")
    if args.batch_size < 1 or args.limit is not None and args.limit < 0:
        parser.error("--batch-size must be positive and --limit must be nonnegative")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be finite and positive")
    return args


def gallery_paths(args, config, base):
    paths = args.db
    if not paths:
        data = args.data
        if data is None:
            setting = config.get("paths", {}).get("data_path")
            if not setting:
                raise ValueError("provide --db, --data or paths.data_path in --monbooru-toml")
            data = base / setting
        paths = []
        for name in args.gallery or ("default", "streaming"):
            if name in ("", ".", "..") or Path(name).name != name:
                raise ValueError(f"invalid gallery name: {name!r}")
            paths.append(data / name / "monbooru.db")
    configured = {g["name"]: base / g["gallery_path"] for g in config.get("galleries", []) if g.get("gallery_path")}
    roots = {}
    common = None
    for spec in args.gallery_root or []:
        name, sep, path = spec.partition("=")
        if sep:
            if not path or name not in {p.parent.name for p in paths}:
                raise ValueError(f"invalid gallery root mapping: {spec}")
            roots[name] = Path(path)
        else:
            common = Path(spec)
    for path in dict.fromkeys(p.resolve() for p in paths):
        name = path.parent.name
        yield path, (roots.get(name) or common or configured.get(name, path.parent)).resolve()


def run(args, progress):
    base, config = Path.cwd(), {}
    if args.monbooru_toml:
        base = args.monbooru_toml.resolve().parent
        with args.monbooru_toml.open("rb") as stream:
            config = tomllib.load(stream)
    paths = list(gallery_paths(args, config, base))
    scorer = Scorer(args, config.get("recommendation", {}), base, progress)
    print(f"Scorer {scorer.head} · {scorer.mode} · Monbooru revision {scorer.revision}"
          f" · cache batch {scorer.batch_size} · file batch {scorer.file_batch}", flush=True)
    with ExitStack() as stack:
        galleries = []
        for path, root in paths:
            uri = path.as_uri() + ("?mode=ro" if args.dry_run else "?mode=rw")
            db = stack.enter_context(closing(sqlite3.connect(uri, uri=True, isolation_level=None)))
            gallery = Gallery(db, path, root, args, scorer)
            galleries.append(gallery)
            print(f"{path} · {gallery.count:,} pending · {gallery.stale:,} stale"
                  f" · score_mode column {'yes' if gallery.with_mode else 'no'}")
        pending = sum(g.count for g in galleries)
        total = pending if args.limit is None else min(pending, args.limit)
        print(f"{'Dry run' if args.dry_run else 'Plan'} · scope {args.scope} · {total:,} images"
              f" · prune stale {args.prune_stale} · fallback files {args.fallback_files}", flush=True)
        if args.dry_run:
            return
        progress.start("Cache", total)
        for gallery in galleries:
            gallery.cache_pass(scorer, progress)
        progress.show(final=True)
        cache_complete = progress.done == pending
        if args.fallback_files and progress.misses and not progress.stopped:
            progress.start("Files", progress.misses)
            for gallery in galleries:
                gallery.file_pass(scorer, progress)
            progress.show(final=True)
        if args.prune_stale and cache_complete and progress.done == progress.total and not progress.errors:
            for gallery in galleries:
                progress.check_stopped()
                print(f"{gallery.path} · pruned {gallery.prune(scorer.revision):,}", flush=True)


def main(argv=None):
    args = arguments(argv)
    progress = Progress()
    with ExitStack() as stack:
        for sig in (signal.SIGINT, signal.SIGTERM):
            previous = signal.signal(sig, progress.stop)
            stack.callback(signal.signal, sig, previous)
        try:
            run(args, progress)
        except RescoreStopped:
            pass
        except (OSError, HTTPException, sqlite3.Error, ValueError) as exc:
            print(f"\nRescore failed: {exc}", file=sys.stderr)
            progress.errors += 1
        if not args.dry_run:
            status = "Stopped" if progress.stopped else "Failed" if progress.errors else "Finished"
            print(f"{status} · saved {progress.saved:,}"
                  f" · misses {progress.misses:,} · recovered {progress.recovered:,}"
                  f" · changed {progress.changed:,} · errors {progress.errors:,}", flush=True)
            if progress.stopped or progress.errors or progress.misses > progress.recovered:
                print("Rerun without --force to resume. Use --fallback-files for uncached originals.")
    return 128 + progress.stop_signal if progress.stopped else int(progress.errors > 0)


if __name__ == "__main__":
    sys.exit(main())
