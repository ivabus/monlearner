"""Unit tests and end-to-end tests against an authenticated local scorer."""

from contextlib import closing, redirect_stderr, redirect_stdout
import hashlib
from http.client import HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import signal
import sqlite3
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch
from urllib.error import HTTPError, URLError

if __package__:
    from . import rescore_gallery as cli
else:
    import rescore_gallery as cli


TOKEN = "Ab12" * 10
HEAD = "a" * 64
REVISION = hashlib.sha256(f"http:score-v1:cpu:{HEAD}".encode()).hexdigest()
METAL_REVISION = hashlib.sha256(f"http:score-v1:metal:{HEAD}".encode()).hexdigest()
SCHEMA = Path(__file__).resolve().parents[1] / "monbooru/internal/db/schema.sql"


def sha(idx):
    return f"{idx:064x}"


class ColorTests(unittest.TestCase):
    def test_go_categories_and_gradients(self):
        # Endpoints, inclusive cutoffs, Go half rounding, narrow and collapsed bands.
        for mode, score, threshold, band, value, color in (
            ("classification", 0, .6, None, "false", "#f27677"),
            ("classification", 1, .6, None, "true", "#75dea6"),
            ("classification", .49, .5, None, "false", "#d39083"),
            ("classification", .51, .5, None, "true", "#94c49a"),
            ("classification", .005, .01, None, "false", "#d39083"),
            ("classification", .5, .5, [.5, .5], "maybe", "#ffd074"),
            ("classification", .495, .5, [.49, .51], "maybe", "#ffd074"),
            ("classification", .49, .5, [.49, .51], "maybe", "#f9a376"),
            ("classification", .51, .5, [.49, .51], "maybe", "#bad78d"),
            ("regression", -10, -10, None, "true", "#75dea6"),
            ("regression", 10, 10, None, "true", "#75dea6"),
            ("regression", 0, 0, None, "true", "#b4aa8f"),
            ("regression", -.2, 0, None, "false", "#d39083"),
            ("regression", -4.2, -3, [-4, -2], "false", "#f58d76"),
            ("regression", -4, -3, [-4, -2], "maybe", "#f9a376"),
            ("regression", -2, -3, [-4, -2], "maybe", "#bad78d"),
            ("regression", -1.8, -3, [-4, -2], "true", "#98db9a"),
            ("regression", 0, 0, [-10, 10], "maybe", "#ffd074"),
        ):
            with self.subTest(mode=mode, score=score, threshold=threshold, band=band):
                self.assertEqual(cli.classify(score, threshold, band, mode), (value, color))

    def test_rejects_invalid_numbers_and_bands(self):
        for score, threshold, band in (
            (True, .5, None), ("0", .5, None), (float("nan"), .5, None),
            (.5, float("inf"), None), (.5, None, None), (.5, -.1, None),
            (.5, .5, [.6, .7]), (.5, .5, [.3, .4]), (.5, .5, [.6, .4]),
            (.5, .5, [.3]), (.5, .5, "xy"), (.5, .5, [False, 1]),
            (.5, .5, [0, float("nan")]), (.5, .5, [-.1, .5]), (.5, .5, [.5, 1.1]),
        ):
            with self.subTest(score=score, threshold=threshold, band=band), self.assertRaises(ValueError):
                cli.classify(score, threshold, band, "classification")


class RetryTests(unittest.TestCase):
    def setUp(self):
        self.scorer = cli.Scorer.__new__(cli.Scorer)
        self.scorer.url, self.scorer.headers, self.scorer.timeout = "http://localhost", {}, 1
        self.scorer.http = Mock()
        self.scorer.progress = cli.Progress()
        self.wait_retry = self.enterContext(patch.object(self.scorer.progress, "wait_retry"))

    def test_transient_errors_retry_with_jitter(self):
        failures = [HTTPError("url", code, "busy", {}, None) for code in (429, 502, 503, 504)]
        failures.extend([TimeoutError(), URLError("reset"), HTTPException(), OSError()])
        for failure in failures:
            with self.subTest(failure=failure):
                self.wait_retry.reset_mock()
                reply = io.BytesIO(b'{"status":"ok"}')
                reply.status = 200
                self.scorer.http.open.side_effect = [failure, reply]
                with patch.object(cli.random, "uniform", return_value=1.2):
                    self.assertEqual(self.scorer.request("/health"), {"status": "ok"})
                self.wait_retry.assert_called_once_with(.3)

    def test_attempt_limit_and_permanent_errors(self):
        for error, expected, attempts in [
            (TimeoutError(), TimeoutError, 5),
            (HTTPError("url", 503, "busy", {}, None), ValueError, 5),
            (HTTPError("url", 401, "unauthorized", {}, None), ValueError, 1),
        ]:
            with self.subTest(error=error), patch.object(cli.random, "uniform", return_value=1):
                self.wait_retry.reset_mock()
                self.scorer.http.open.reset_mock()
                self.scorer.http.open.side_effect = error
                with self.assertRaises(expected):
                    self.scorer.request("/score-batch", [{"sha256": sha(1)}])
                self.assertEqual(self.scorer.http.open.call_count, attempts)
                self.assertEqual([call.args[0] for call in self.wait_retry.call_args_list], [.25, .5, 1, 2][:attempts-1])

    def test_stop_before_attempt_or_during_failed_request_prevents_retry(self):
        progress = self.scorer.progress

        def stop_then_fail(*args, **kwargs):
            progress.stop(signal.SIGTERM, None)
            raise TimeoutError()

        self.scorer.http.open.side_effect = stop_then_fail
        with self.assertRaises(cli.RescoreStopped):
            self.scorer.request("/health")
        with self.assertRaises(cli.RescoreStopped):
            self.scorer.request("/health")
        self.scorer.http.open.assert_called_once()
        self.wait_retry.assert_not_called()

    def test_stop_during_backoff_interrupts_sleep_and_prevents_next_attempt(self):
        progress = self.scorer.progress = cli.Progress()
        self.scorer.http.open.side_effect = TimeoutError()
        with patch.object(cli.time, "sleep", side_effect=lambda _: progress.stop(signal.SIGTERM, None)) as sleep:
            with self.assertRaises(cli.RescoreStopped):
                self.scorer.request("/health")
        sleep.assert_called_once()
        self.assertLessEqual(sleep.call_args.args[0], .05)
        self.scorer.http.open.assert_called_once()


class MockScorer(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def respond(self, data, status=200):
        body = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def authorized(self):
        if self.headers.get("Authorization") == f"Bearer {TOKEN}":
            return True
        self.respond({"error": "bad token"}, 401)
        return False

    def do_GET(self):
        if self.authorized():
            self.server.routes.append(self.path)
            self.respond(self.server.health, 200 if self.path == "/health" else 404)

    def do_POST(self):
        if not self.authorized():
            return
        if self.path != "/score-batch" or self.headers.get_content_type() != "application/json":
            self.respond({}, 400)
            return
        self.server.routes.append(self.path)
        items = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.batches.append(items)
        results = []
        revision = self.server.health["revision"]
        for item in items:
            digest = item["sha256"]
            result = {"revision": revision, "sha256": digest, "file": item.get("file")}
            if digest in self.server.misses and "file" not in item:
                result["cache_miss"] = True
            else:
                result.update(import_score=.8, import_threshold=.5, import_band=None)
                result.update(self.server.scores.get(digest, {}))
            results.append(result)
        answer = {"revision": revision, "results": results}
        if self.server.on_batch:
            self.server.on_batch(answer)
        self.respond(answer)


class GalleryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        server = self.server = ThreadingHTTPServer(("127.0.0.1", 0), MockScorer)
        self.addCleanup(server.server_close)
        server.health = dict(status="ok", revision=HEAD, device="metal", architecture="0.5",
                             import_score_mode="classification", cache_batch_limit=3, encoder_batch=2)
        server.batches, server.routes, server.misses, server.scores = [], [], set(), {}
        server.on_batch = None
        thread = threading.Thread(target=server.serve_forever, args=(.01,), daemon=True)
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(server.shutdown)
        self.url = f"http://127.0.0.1:{server.server_port}"
        self.token = self.root / "token"
        self.token.write_text(TOKEN + "\n")
        self.auth = ["--scorer-url", self.url, "--token-file", str(self.token)]

    def gallery(self, count, name="default", *, legacy=False):
        path = self.root / name / "monbooru.db"
        path.parent.mkdir()
        with closing(sqlite3.connect(path)) as db, db:
            db.create_function("random_key", 2, lambda idx, seed: idx, deterministic=True)
            db.create_function("basename", 1, os.path.basename, deterministic=True)
            db.executescript(SCHEMA.read_text())
            db.execute("ALTER TABLE images ADD COLUMN basename_lower TEXT GENERATED ALWAYS AS "
                       "(lower(basename(canonical_path))) VIRTUAL")
            if legacy:
                db.execute("ALTER TABLE image_recommendations DROP COLUMN score_mode")
            formats = ("jpeg", "png", "webp", "avif", "jxl", "gif")
            db.executemany("""INSERT INTO images (id, sha256, md5, canonical_path, file_type, file_size)
                              VALUES (?, ?, ?, ?, ?, 100)""",
                           [(i, sha(i), f"{i:032x}", f"{i}.jpg", formats[(i - 1) % 6])
                            for i in range(1, count + 1)])
        return path

    def sql(self, path, query, params=()):
        with closing(sqlite3.connect(path)) as db, db:
            db.create_function("random_key", 2, lambda idx, seed: idx, deterministic=True)
            db.create_function("basename", 1, os.path.basename, deterministic=True)
            return db.execute(query, params).fetchall()

    def seed(self, path, idx, revision=REVISION, digest=None):
        self.sql(path, """INSERT INTO image_recommendations (image_id, sha256, revision, score, value, color)
                          VALUES (?, ?, ?, .1, 'false', '#f27677')""", (idx, digest or sha(idx), revision))

    def invoke(self, *args, auth=True, status=0):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = cli.main([*(self.auth if auth else []), *map(str, args)])
        output = out.getvalue() + err.getvalue()
        self.assertEqual(code, status, output)
        return output

    def requested(self):
        return [[int(item["sha256"], 16) for item in batch] for batch in self.server.batches]

    def test_default_endpoint_and_revision_device(self):
        args = cli.arguments(["--token-file", str(self.token)])
        self.assertIsNone(args.recommendation_device)
        with patch.object(cli.Scorer, "request", return_value=self.server.health):
            scorer = cli.Scorer(args, {}, self.root, cli.Progress())
        self.assertEqual(scorer.url, "http://127.0.0.1:18457")
        self.assertEqual(scorer.revision, REVISION)  # The service advertises Metal.
        path = self.gallery(1)
        config = self.root / "monbooru.toml"
        config.write_text('[recommendation]\n')
        self.invoke("--db", path, "--monbooru-toml", config)
        self.invoke("--db", path)
        self.assertEqual(self.requested(), [[1]])
        self.invoke("--db", path, "--recommendation-device", "metal")
        self.assertEqual(self.sql(path, "SELECT revision FROM image_recommendations"), [(METAL_REVISION,)])
        config.write_text('[recommendation]\ndevice = "metal"\n')
        self.invoke("--db", path, "--monbooru-toml", config)
        self.assertEqual(self.requested(), [[1], [1]])
        self.invoke("--db", path, "--monbooru-toml", config, "--recommendation-device", "cpu")
        self.assertEqual(self.sql(path, "SELECT revision FROM image_recommendations"), [(REVISION,)])

    def test_regression_requires_migration_before_any_pruning_or_scoring(self):
        first = self.gallery(1)
        self.seed(first, 1, "old")
        legacy = self.gallery(1, "streaming", legacy=True)
        self.server.health["import_score_mode"] = "regression"
        output = self.invoke("--db", first, "--db", legacy, "--prune-stale", "--force", status=1)
        self.assertIn("score_mode", output)
        self.assertIn("Start Monbooru", output)
        self.assertEqual(self.requested(), [])
        self.assertEqual(self.sql(first, "SELECT revision FROM image_recommendations"), [("old",)])
        self.assertEqual(self.sql(legacy, "SELECT * FROM image_recommendations"), [])

    def test_rank_requires_migration_before_any_pruning_or_scoring(self):
        first = self.gallery(1)
        self.seed(first, 1, "old")
        legacy = self.gallery(1, "streaming")
        self.sql(legacy, "ALTER TABLE image_recommendations DROP COLUMN rank")
        self.server.health.update(architecture="0.7", has_xy=False, has_rank=True, import_score_mode="regression")
        output = self.invoke("--db", first, "--db", legacy, "--prune-stale", "--force", status=1)
        self.assertIn("image_recommendations.rank", output)
        self.assertIn("Start Monbooru", output)
        self.assertEqual(self.requested(), [])
        self.assertEqual(self.sql(first, "SELECT revision FROM image_recommendations"), [("old",)])
        self.assertEqual(self.sql(legacy, "SELECT * FROM image_recommendations"), [])

    def test_resume_replaces_only_wrong_mode_within_revision(self):
        path = self.gallery(3)
        for idx in (1, 2, 3):
            self.seed(path, idx)
        self.sql(path, "UPDATE image_recommendations SET score_mode='classification' WHERE image_id=2")
        self.sql(path, "UPDATE image_recommendations SET score_mode='regression' WHERE image_id=3")
        self.server.health["import_score_mode"] = "regression"
        self.invoke("--db", path, "--resume")
        self.assertEqual(self.requested(), [[1, 2]])
        self.assertEqual(self.sql(path, "SELECT DISTINCT score_mode FROM image_recommendations"), [("regression",)])
        self.sql(path, "UPDATE image_recommendations SET score_mode='' WHERE image_id=1")
        self.server.health["import_score_mode"] = "classification"
        self.invoke("--db", path, "--resume")
        self.assertEqual(self.requested(), [[1, 2], [2, 3]])
        self.assertEqual(self.sql(path, "SELECT score_mode FROM image_recommendations ORDER BY image_id"),
                         [("",), ("classification",), ("classification",)])

    def test_regression_and_keyset_batches(self):
        path = self.gallery(6)
        self.server.health.update(architecture="0.6", import_score_mode="regression")
        for i, score in enumerate((-10, -4, -3, -2, 2.5, 10), 1):
            self.server.scores[sha(i)] = dict(import_score=score, import_threshold=-3, import_band=[-4, -2])
        self.server.scores[sha(1)]["import_score_mode"] = "regression"
        output = self.invoke("--db", path)
        self.assertIn("saved 6", output)
        self.assertEqual(self.server.routes, ["/health", "/score-batch", "/score-batch"])
        self.assertEqual(self.requested(), [[1, 2, 3], [4, 5, 6]])
        self.assertEqual(self.server.batches[0][0], {"sha256": sha(1), "md5": f"{1:032x}"})
        self.assertEqual(self.sql(path, "SELECT DISTINCT revision, score_mode FROM image_recommendations"),
                         [(REVISION, "regression")])
        self.assertEqual(self.sql(path, "SELECT score, value, color FROM image_recommendations ORDER BY image_id"), [
            (-10, "false", "#f27677"), (-4, "maybe", "#f9a376"), (-3, "maybe", "#ffd074"),
            (-2, "maybe", "#bad78d"), (2.5, "true", "#75dea6"), (10, "true", "#75dea6")])

    def test_v07_regression_saves_rank_without_xy_and_resumes(self):
        path = self.gallery(2)
        self.server.health.update(architecture="0.7", has_xy=False, has_rank=True,
                                  import_score_mode="regression", import_threshold=-3)
        self.server.scores[sha(1)] = dict(x=None, y=None, import_score=-5, import_threshold=-3,
                                          import_band=[-4, -2], import_score_mode="regression", rank=0)
        self.server.scores[sha(2)] = dict(import_score=-3, import_threshold=-3,
                                          import_band=[-4, -2], import_score_mode="regression", rank=4.5)
        query = "SELECT image_id, score, score_mode, value, rank FROM image_recommendations ORDER BY image_id"
        expected = [(1, -5, "regression", "false", 0), (2, -3, "regression", "maybe", 4.5)]

        self.invoke("--db", path)
        self.assertEqual(self.requested(), [[1, 2]])
        self.assertEqual(self.sql(path, query), expected)

        self.invoke("--db", path, "--resume")
        self.assertEqual(self.requested(), [[1, 2]])
        self.assertEqual(self.sql(path, query), expected)

        self.sql(path, "UPDATE image_recommendations SET rank=NULL WHERE image_id=2")
        self.invoke("--db", path, "--resume")
        self.assertEqual(self.requested(), [[1, 2], [2]])
        self.assertEqual(self.sql(path, query), expected)

    def test_standalone_score_uses_health_threshold_and_band_when_omitted(self):
        path = self.gallery(1)
        self.server.health.update(architecture="0.7", has_xy=False, has_rank=True,
                                  import_threshold=-3, import_band=[-4, -2])
        del self.server.health["import_score_mode"]
        self.server.scores[sha(1)] = dict(x=None, y=None, import_score=-2.5, rank=-1)

        def omit_boundaries(reply):
            del reply["results"][0]["import_threshold"], reply["results"][0]["import_band"]

        self.server.on_batch = omit_boundaries
        self.invoke("--db", path)
        self.assertEqual(self.sql(path, "SELECT score, score_mode, value, rank FROM image_recommendations"),
                         [(-2.5, "regression", "maybe", -1)])

    def test_classifier_legacy_schema_and_legacy_scorer(self):
        path = self.gallery(3, legacy=True)
        for i, score in enumerate((0, .6, 1), 1):
            self.server.scores[sha(i)] = dict(import_score=score, import_threshold=.6, import_band=[.5, .7])
        self.invoke("--db", path, "--batch-size", 2)
        self.assertEqual(self.requested(), [[1, 2], [3]])
        self.assertEqual(self.sql(path, "SELECT score, value, color FROM image_recommendations ORDER BY image_id"),
                         [(0, "false", "#f27677"), (.6, "maybe", "#ffd074"), (1, "true", "#75dea6")])
        self.server.health.update(architecture="0.3", batch_limit=2)
        del self.server.health["import_score_mode"], self.server.health["cache_batch_limit"]
        other = self.gallery(1, "other")
        self.invoke("--db", other)
        self.assertEqual(self.sql(other, "SELECT score_mode FROM image_recommendations"), [("classification",)])

    def test_resume_force_and_digest_changes(self):
        path = self.gallery(4)
        self.seed(path, 1)
        self.seed(path, 2, digest=sha(100))
        self.seed(path, 3, revision="yesterday")
        self.invoke("--db", path, "--resume")
        self.assertEqual(self.requested(), [[2, 3, 4]])
        self.assertEqual(self.sql(path, "SELECT sha256, score FROM image_recommendations ORDER BY image_id"),
                         [(sha(1), .1), (sha(2), .8), (sha(3), .8), (sha(4), .8)])
        self.invoke("--db", path)
        self.assertEqual(self.requested(), [[2, 3, 4]])
        self.invoke("--db", path, "--force", "--limit", 1)
        self.assertEqual(self.requested()[-1], [1])
        self.assertEqual(self.sql(path, "SELECT DISTINCT score FROM image_recommendations"), [(.8,)])

    def test_cache_limit_is_hard_capped_at_512(self):
        path = self.gallery(513)
        self.server.health["cache_batch_limit"] = 1024
        self.invoke("--db", path, "--batch-size", 1024)
        self.assertEqual([len(batch) for batch in self.server.batches], [512, 1])
        self.assertEqual(self.sql(path, "SELECT count(*) FROM image_recommendations"), [(513,)])

    def test_filter_scope_archived_and_global_limit(self):
        path = self.gallery(6)
        other = self.gallery(4, "streaming")
        self.sql(path, "UPDATE images SET is_missing=1 WHERE id=1")
        self.sql(path, "UPDATE images SET is_inbox=0 WHERE id=2")
        self.sql(path, "UPDATE images SET file_type='mp4' WHERE id=3")
        self.sql(path, "UPDATE images SET sha256='' WHERE id=4")
        self.sql(path, "UPDATE images SET md5='' WHERE id=5")
        self.invoke("--db", path, "--db", other, "--scope", "inbox", "--limit", 3)
        self.assertEqual(self.requested(), [[5, 6], [1]])
        self.assertEqual(self.server.batches[0][0], {"sha256": sha(5)})
        self.invoke("--data", self.root, "--gallery", "default")
        self.assertEqual(self.requested()[-1], [2])

    def test_prune_only_after_healthy_response_and_dry_run_never_writes(self):
        path = self.gallery(3)
        self.seed(path, 1)
        self.seed(path, 2, "old")
        before = path.read_bytes()
        output = self.invoke("--db", path, "--prune-stale", "--dry-run")
        self.assertIn("2 pending", output)
        self.assertIn("1 stale", output)
        self.assertEqual(path.read_bytes(), before)
        self.assertEqual(self.server.routes, ["/health"])
        for field, bad in (("revision", ""), ("status", "failed"), ("cache_batch_limit", -1),
                           ("import_threshold", None)):
            with self.subTest(field=field), patch.dict(self.server.health, {field: bad}):
                self.invoke("--db", path, "--prune-stale", status=1)
                self.assertEqual(path.read_bytes(), before)
        self.server.misses.add(sha(2))
        self.invoke("--db", path, "--prune-stale")
        self.assertEqual(self.sql(path, "SELECT image_id, score FROM image_recommendations ORDER BY image_id"),
                         [(1, .1), (3, .8)])

    def test_auth_failure_or_wrong_configured_head_prevents_pruning(self):
        path = self.gallery(1)
        self.seed(path, 1, "old")
        config = self.root / "monbooru.toml"
        config.write_text('[recommendation]\nhead = "head.bin"\n')
        (self.root / "head.bin").write_bytes(b"another model")
        output = self.invoke("--db", path, "--monbooru-toml", config, "--prune-stale", status=1)
        self.assertIn("recommendation.head", output)
        self.token.write_text("x" * 40)
        output = self.invoke("--db", path, "--prune-stale", status=1)
        self.assertIn("HTTP 401", output)
        self.assertNotIn("x" * 40, output)
        self.assertEqual(self.sql(path, "SELECT revision FROM image_recommendations"), [("old",)])

    def test_missing_second_database_does_not_create_or_modify_any_gallery(self):
        path = self.gallery(1)
        self.seed(path, 1, "old")
        missing = self.root / "missing.db"
        self.invoke("--db", path, "--db", missing, "--prune-stale", status=1)
        self.assertFalse(missing.exists())
        self.assertEqual(self.sql(path, "SELECT revision FROM image_recommendations"), [("old",)])

    def test_cache_misses_then_bounded_originals_after_all_galleries(self):
        path = self.gallery(6)
        self.gallery(1, "streaming")
        originals = self.root / "originals"
        originals.mkdir()
        for i in (2, 3, 4):
            (originals / f"{i}.jpg").touch()
        self.sql(path, "UPDATE images SET canonical_path=? WHERE id=3", (str(originals / "3.jpg"),))
        (originals / "5.jpg").symlink_to(self.token)
        self.server.misses.update(sha(i) for i in range(2, 7))
        output = self.invoke("--db", path)
        self.assertIn("misses 5", output)
        self.assertEqual(self.sql(path, "SELECT image_id FROM image_recommendations"), [(1,)])
        self.server.batches.clear()
        output = self.invoke("--data", self.root, "--fallback-files", "--gallery-root", f"default={originals}")
        self.assertIn("recovered 3", output)
        self.assertEqual(self.requested(), [[2, 3, 4], [5, 6], [1], [2, 3], [4]])
        self.assertEqual([item["file"] for batch in self.server.batches for item in batch if "file" in item],
                         [str(originals / f"{i}.jpg") for i in (2, 3, 4)])
        self.assertEqual(self.sql(path, "SELECT image_id FROM image_recommendations ORDER BY image_id"),
                         [(1,), (2,), (3,), (4,)])

    def test_toml_relative_paths_device_and_environment_token(self):
        path = self.gallery(1)
        (path.parent / "1.jpg").touch()
        self.server.misses.add(sha(1))
        config = self.root / "monbooru.toml"
        config.write_text(f'''[paths]
data_path = "."
[recommendation]
endpoint = "{self.url}/"
token_file = "token"
device = "cpu"
''')
        with patch.dict(os.environ, {"MONLEARNER_SCORER_TOKEN": ""}):
            self.invoke("--monbooru-toml", config, "--gallery", "default", "--fallback-files", auth=False)
        cpu = hashlib.sha256(f"http:score-v1:cpu:{HEAD}".encode()).hexdigest()
        self.assertEqual(self.sql(path, "SELECT revision FROM image_recommendations"), [(cpu,)])
        self.token.unlink()
        with patch.dict(os.environ, {"MONLEARNER_SCORER_TOKEN": TOKEN}):
            self.invoke("--monbooru-toml", config, "--db", path, auth=False)
        self.assertEqual(self.requested(), [[1], [1]])

    def test_invalid_scores_leave_prior_rows_intact(self):
        path = self.gallery(3)
        self.seed(path, 1, revision="old")
        self.server.scores[sha(2)] = {"import_threshold": float("inf")}
        self.server.scores[sha(3)] = {"import_band": [.6, .7]}
        for mode, score in (("classification", 1.5), ("regression", 11), ("regression", -11)):
            with self.subTest(mode=mode, score=score):
                self.server.health["import_score_mode"] = mode
                self.server.scores[sha(1)] = {"import_score": score}
                output = self.invoke("--db", path, status=1)
                self.assertIn("errors 3", output)
                self.assertEqual(self.sql(path, "SELECT image_id, revision, score FROM image_recommendations"),
                                 [(1, "old", .1)])

    def test_bad_items_do_not_discard_valid_neighbors(self):
        path = self.gallery(3)
        self.server.scores[sha(1)] = {"import_score_mode": "regression"}
        self.server.scores[sha(2)] = {"error": "encoder failed"}
        output = self.invoke("--db", path, status=1)
        self.assertIn("errors 2", output)
        self.assertEqual(self.sql(path, "SELECT image_id FROM image_recommendations"), [(3,)])

    def test_invalid_batch_identity_or_length_cannot_write(self):
        path = self.gallery(2)
        for change in (lambda r: r.update(revision="other"),
                       lambda r: r["results"].pop(),
                       lambda r: r["results"][1].update(revision="other"),
                       lambda r: r["results"][1].update(sha256=sha(1)),
                       lambda r: r["results"][1].update(file="/wrong")):
            self.server.on_batch = change
            self.invoke("--db", path, status=1)
            self.assertEqual(self.sql(path, "SELECT * FROM image_recommendations"), [])

    def test_image_changed_during_http_is_rechecked(self):
        path = self.gallery(3)
        self.sql(path, "PRAGMA journal_mode=WAL")
        self.server.on_batch = lambda _: self.sql(path, "UPDATE images SET sha256=? WHERE id=2", (sha(12),))
        output = self.invoke("--db", path)
        self.assertIn("changed 1", output)
        self.assertEqual(self.sql(path, "SELECT image_id FROM image_recommendations ORDER BY image_id"), [(1,), (3,)])

    def test_batch_keeps_recommendations_written_during_scoring(self):
        for mode in ("--resume", "--force"):
            with self.subTest(mode=mode):
                path = self.gallery(3, mode.removeprefix("--"))
                self.seed(path, 1, revision="old")
                self.seed(path, 3, revision="old")

                def save_new_model(_):
                    self.sql(path, "UPDATE image_recommendations SET revision='newer' WHERE image_id=1")
                    self.seed(path, 2, revision="newer")

                self.server.on_batch = save_new_model
                output = self.invoke("--db", path, mode)
                self.assertIn("changed 2", output)
                self.assertEqual(self.sql(path, "SELECT revision, score FROM image_recommendations ORDER BY image_id"),
                                 [("newer", .1), ("newer", .1), (REVISION, .8)])

    def test_file_fallback_keeps_recommendation_written_during_cache_lookup(self):
        path = self.gallery(1)
        (path.parent / "1.jpg").touch()
        self.server.misses.add(sha(1))

        def save_new_model(reply):
            if reply["results"][0].get("cache_miss"):
                self.seed(path, 1, revision="newer")

        self.server.on_batch = save_new_model
        output = self.invoke("--db", path, "--fallback-files", "--force")
        self.assertIn("changed 1", output)
        self.assertEqual(self.requested(), [[1], [1]])
        self.assertEqual(self.sql(path, "SELECT revision, score FROM image_recommendations"), [("newer", .1)])

    def test_hot_reload_between_batches_stops_then_resumes_under_new_revision(self):
        path = self.gallery(4)
        new_head = "b" * 64
        self.server.health["hot_reload"] = True
        self.server.on_batch = lambda _: self.server.health.update(revision=new_head)
        self.assertIn("revision changed", self.invoke("--db", path, status=1))
        query = "SELECT revision, count(*) FROM image_recommendations GROUP BY revision"
        self.assertEqual(self.sql(path, query), [(REVISION, 3)])
        self.server.on_batch = None
        self.invoke("--db", path, "--resume")
        revision = hashlib.sha256(f"http:score-v1:cpu:{new_head}".encode()).hexdigest()
        self.assertEqual(self.sql(path, query), [(revision, 4)])

    def test_write_failure_rolls_back_only_current_batch(self):
        path = self.gallery(6)
        self.sql(path, """CREATE TRIGGER fail BEFORE INSERT ON image_recommendations WHEN NEW.image_id=5
                          BEGIN SELECT RAISE(ABORT, 'write failed'); END""")
        self.invoke("--db", path, status=1)
        self.assertEqual(self.sql(path, "SELECT image_id FROM image_recommendations ORDER BY image_id"),
                         [(1,), (2,), (3,)])
        self.sql(path, "DROP TRIGGER fail")
        self.invoke("--db", path)
        self.assertEqual(self.requested(), [[1, 2, 3], [4, 5, 6], [4, 5, 6]])

    def test_prune_skipped_after_limit_or_scoring_error(self):
        path = self.gallery(2)
        self.seed(path, 2, "old")
        self.invoke("--db", path, "--prune-stale", "--limit", 1)
        self.server.scores[sha(2)] = dict(error="failed")
        self.invoke("--db", path, "--prune-stale", status=1)
        self.assertEqual(self.sql(path, "SELECT revision FROM image_recommendations WHERE image_id=2"), [("old",)])

    def test_sigint_and_sigterm_commit_inflight_batch_skip_prune_then_resume(self):
        for sig in (signal.SIGINT, signal.SIGTERM):
            with self.subTest(signal=sig):
                path = self.gallery(4, sig.name)
                self.seed(path, 4, "old")
                started, release = threading.Event(), threading.Event()

                def pause(_):
                    started.set()
                    release.wait(10)

                self.server.on_batch = pause
                with subprocess.Popen([sys.executable, cli.__file__, *self.auth, "--db", str(path), "--prune-stale"],
                                      stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as proc:
                    try:
                        self.assertTrue(started.wait(10))
                        proc.send_signal(sig)
                    finally:
                        release.set()
                    out, err = proc.communicate(timeout=10)
                self.assertEqual(proc.returncode, 128 + sig, err)
                self.assertIn("Stopped", out)
                self.assertIn("resume", out)
                self.assertNotIn("pruned", out)
                self.assertEqual(self.sql(path, "SELECT revision FROM image_recommendations ORDER BY image_id"),
                                 [(REVISION,)] * 3 + [("old",)])
                self.server.on_batch = None
                self.invoke("--db", path)
                self.assertEqual(self.requested()[-1], [4])


if __name__ == "__main__":
    unittest.main()
