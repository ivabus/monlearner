"""Exercise every registered web route over loopback; never contact the configured gallery/runtime.

From repo root: .venv/bin/python web/bench/requests.py --output /tmp/requests.csv
Requires deno, built web/dist, the v0.3 X/Y and import checkpoints, local encoder weights and report.
"""

import argparse
import csv
import hashlib
import http.client
import json
import mmap
import os
import shlex
import shutil
import signal
import sqlite3
import statistics
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

from gallery_fixture import Gallery, tag

ROOT = Path(__file__).resolve().parents[2]
STATE = ROOT / ".monlearner"


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def rated(r):
    i = r["id"]
    return {
        "image_id": str(i),
        "md5": r["md5"],
        "x": i % 8,
        "y": i % 7,
        "timestamp": f"2026-01-01T00:{i % 60:02d}:00Z",
        "phash": r["phash"],
    }


class Sweep:
    def __init__(self, port, gallery, samples):
        self.http = http.client.HTTPConnection("127.0.0.1", port, timeout=180)
        self.gallery, self.samples = gallery, samples
        self.results, self.covered = [], set()

    def call(self, path, body=None, n=None, *, name=None, track=True):
        if n is None:
            n = self.samples + 1 if body is None else 1
        headers = {}
        method = "GET" if body is None else "POST"
        data = None
        if body is not None:
            raw = isinstance(body, bytes)
            data = body if raw else json.dumps(body).encode()
            headers["Content-Type"] = "application/octet-stream" if raw else "application/json"
        times, firsts, upstream = [], [], []
        for _ in range(n):
            start = time.perf_counter()
            calls = self.gallery.requests
            self.http.request(method, path, data, headers)
            res = self.http.getresponse()
            ndjson = "ndjson" in res.getheader("content-type", "")
            first = res.readline() if ndjson else res.read(1)
            firsts.append((time.perf_counter() - start) * 1000)
            payload = first + res.read()
            times.append((time.perf_counter() - start) * 1000)
            upstream.append(self.gallery.requests - calls)
            if not 200 <= res.status < 300:
                raise RuntimeError(f"{method} {path}: {res.status} {payload[:500]!r}")
            if ndjson:
                frames = [json.loads(v) for v in payload.splitlines()]
                assert frames
                for frame in frames:
                    assert (
                        frame.get("kind") != "import-error"
                        and not frame.get("problem")
                        and not frame.get("warning")
                    ), str(frame)[:300]
        route = res.getheader("x-bench-route")
        self.covered.add(route)
        if track:
            med = lambda v: round(statistics.median(v[1:]), 2) if n > 1 else ""
            rec = {
                "scenario": name or path,
                "route": route,
                "status": res.status,
                "samples": n,
                "first_ms": round(times[0], 2),
                "first_ttfb_ms": round(firsts[0], 2),
                "repeat_ms": med(times),
                "repeat_ttfb_ms": med(firsts),
                "bytes": len(payload),
                "first_upstream": upstream[0],
                "repeat_upstream": med(upstream),
                "job_seconds": "",
            }
            self.results.append(rec)
            print(f"{route:<50} {rec['first_ms']:8.2f} {rec['repeat_ms']!s:>8}  {rec['scenario']}", flush=True)
        self.headers = res.headers
        return (
            json.loads(payload) if "application/json" in res.getheader("content-type", "") and payload else None
        )

    def wait(self, path, predicate):
        deadline = time.monotonic() + 180
        while time.monotonic() < deadline:
            state = self.call(path, n=1, track=False)
            if predicate(state):
                return state
            time.sleep(0.1)
        raise TimeoutError(path)


def review_feed(s, g):
    """Trace the actual cursor chain rather than timing a cheap page of zero matches."""
    g.delay = 0.010
    try:
        first = s.call("/api/import-review", n=4, name="feed +10ms first page")
        assert first["before"] and first["cards"]
        second = s.call("/api/import-review?before=" + first["before"], n=4, name="feed +10ms next page")
        assert second["cards"] and not (
            {r["md5"] for r in second["cards"]} & {r["md5"] for r in first["cards"]}
        )
        params = "&".join("id=" + r["image_id"] for r in first["cards"])
        resp = s.call(
            "/api/import-review/recommendations?details=1&" + params,
            n=4,
            name="feed +10ms eight detailed scores",
        )
        assert all(resp[r["image_id"]].get("probability") is not None for r in first["cards"])
        card = first["cards"][0]
        s.call(
            f"/api/import-outliers/decision/{card['image_id']}/{card['md5']}?gallery=streaming&sha256={card['sha256']}",
            n=4,
            name="feed +10ms current decision state",
        )
        # Sparse stored recommendation (1 in 32); collect the SAME 8 cards in the same order.
        for i in range(1001, 1257):
            g.rows[i] = {
                **g.rows[48],
                "id": i,
                "md5": hashlib.md5(str(i).encode()).hexdigest(),
                "bucket": "maybe" if i % 32 == 0 else "false",
            }
        g.index()
        times = []
        upstream = []
        pages = []
        for _ in range(4):
            cards = []
            cursor = ""
            calls = g.requests
            start = time.perf_counter()
            page_count = 0
            while len(cards) < 8:
                batch = s.call("/api/import-review?recommendation=uncertain" + cursor, n=1, track=False)
                cards.extend(r["image_id"] for r in batch["cards"])
                page_count += 1
                assert batch["before"] or len(cards) >= 8
                cursor = "&before=" + str(batch["before"])
            assert cards[:8] == [str(i) for i in range(1248, 1023, -32)]
            times.append((time.perf_counter() - start) * 1000)
            upstream.append(g.requests - calls)
            pages.append(page_count)
        s.results.append(
            {
                **s.results[-1],
                "scenario": "feed +10ms sparse: collect 8",
                "route": "GET /api/import-review",
                "first_ms": round(times[0], 2),
                "repeat_ms": round(statistics.median(times[1:]), 2),
                "first_ttfb_ms": "",
                "repeat_ttfb_ms": "",
                "bytes": "",
                "first_upstream": upstream[0],
                "repeat_upstream": statistics.median(upstream[1:]),
            }
        )
        print("sparse feed:", pages, "HTTP pages;", times, "ms;", upstream, "upstream calls", flush=True)
    finally:
        for i in range(1001, 1257):
            g.rows.pop(i, None)
        g.index()
        g.delay = 0


def exercise(s, tmp, g):
    get = s.call

    def post(path, data):
        return s.call(path, data, n=1)

    def item(i):
        return {"image_id": str(i), "md5": g.rows[i]["md5"]}

    def ident(i):
        return f"{i}/{g.rows[i]['md5']}"

    def point(i):
        return {k: v for k, v in rated(g.rows[i]).items() if k not in ("timestamp", "phash")}

    def expected():
        return {
            "training": False,
            "importing": False,
            "rejecting": False,
            "inbox": True,
            "default_exists": False,
            "default_importing": False,
            "default_rejecting": False,
        }

    for page in ("/", "/similar", "/outliers", "/import-outliers", "/import-review", "/training", "/inference"):
        get(page)
    for file in sorted((ROOT / "web/dist").rglob("*")):
        if file.suffix in {".css", ".js", ".woff", ".woff2"}:
            get("/static/" + file.relative_to(ROOT / "web/dist").as_posix())
    get("/api/state")
    xy = get("/api/config")["model_revision"]
    post("/api/source", {"url": g.url, "gallery": "", "token": "fixture"})
    post("/api/query", {"query": ""})
    post("/api/axes", {"x": "X", "y": "Y"})
    get("/ratings.csv")
    get("/api/query-progress")
    get("/api/random")
    get("/api/random?query=" + item(1)["md5"], name="random by MD5")
    post("/api/previous", {**item(1), "gallery": "default"})
    get("/api/previous")
    get("/api/previous/" + ident(2))
    get("/api/blind-review")
    get("/api/blind-audit")
    h = s.headers
    post(
        "/api/blind-audit",
        {
            "image_id": h["X-Image-Id"],
            "md5": h["X-Image-MD5"],
            "review_timestamp": h["X-Review-Timestamp"],
            "x": 3,
            "y": 2,
        },
    )
    get("/api/blind-audit/metrics")
    get("/api/inference/file?name=test.jpg", g.files[48], n=s.samples + 1)
    analysis = get("/api/inference/file?name=large.jpg", g.files[37], n=s.samples + 1)
    assert analysis["recommendation"] and not analysis["recommendation_error"]
    for query in (item(1)["md5"], "id:2", "rating:general"):
        get(
            "/api/inference",
            {"query": query},
            n=s.samples + 1,
            name="inference " + ("MD5" if len(query) == 32 else query),
        )
    get("/api/predict/gallery", item(1), n=s.samples + 1)
    get("/api/inference/metrics")
    get("/api/inference/weights")
    get(f"/api/inference/weights/links?head=x&layer=1&side=output&index=0&revision={xy}", name="neuron links")
    get("/api/map")
    get("/api/map?sfw=1")
    get("/api/map?stream=1&colors=1")
    get("/api/map/import")
    for collection in ("default", "recommender"):
        for params in ("?colors=0", "?stream=1&colors=0", "?stream=1&colors=1", "?colors=1"):
            get("/api/map/" + collection + params)
    for source in ("final", "oof"):
        get("/api/outliers?prediction=" + source)
    for asset in ("image", "thumbnail"):
        get(f"/api/map/{asset}/" + ident(2))
    for mode in ("xy", "recommender"):
        for metric in ("phash", "embedding"):
            get(f"/api/similar?mode={mode}&metric={metric}")
    get("/api/similar/original/" + ident(1))
    get("/api/similar/original/" + ident(34) + "?gallery=streaming")
    post("/api/rating", point(17))
    post("/api/rating-edit", {"entries": [{**point(3), "changes": {"x": 5}}]})
    post("/api/rating-pair", {"entries": [point(5), point(6)], "x": 1})
    post("/api/map/ratings", {"entries": [{**point(4), "x": 7, "previous": point(4)}]})
    for action in ("remove-smaller", "save-and-remove"):
        undo = post("/api/similar/" + action, {"entries": [point(1), point(2)], "smaller": 0, "x": 2})
        post("/api/rating-restore", {**undo["removed"], **{k: v for k, v in undo.items() if k != "removed"}})
    get("/api/import-outliers")
    for page in ("import-review", "import-outliers"):
        get(f"/api/{page}/thumbnail/" + ident(34) + "?gallery=streaming")
    get("/api/import-outliers/image/" + ident(34) + "?gallery=streaming")
    get("/api/import-outliers/decision/" + ident(34) + "?gallery=streaming")
    for params in (
        "",
        "?sort=filesize",
        "?sort=random",
        "?sort=recommendation",
        "?train_import_only=1",
        "?recommendation=recommended",
    ):
        get("/api/import-review" + params)
    for params in ("", "&details=1", "&details=1&stream=1"):
        get("/api/import-review/recommendations?id=34&id=35" + params)
    post(
        "/api/import-review/activity",
        {
            "visit_id": str(uuid.uuid4()),
            "sequence": 1,
            "event": "visit_started",
            "client_at": "2026-01-01T00:00:00.000Z",
            "details": {},
        },
    )
    post(
        "/api/similar/recommendation-labels",
        {
            "entries": [{**item(i), "gallery": "default", "label": i % 2} for i in (1, 2)],
            "action": "keep-right",
        },
    )
    post(
        "/api/import-review/decision/" + ident(34),
        {"gallery": "streaming", "decision": "reject", "expected": expected()},
    )
    post("/api/import-outliers/decision/" + ident(7), {"gallery": "default", "decision": "reject"})
    post("/api/import-review/delete/" + ident(35), {"gallery": "streaming", "sha256": g.rows[35]["sha256"]})
    review_feed(s, g)
    ops = "/api/import-review/operations"
    get(ops)
    op = str(uuid.uuid4())
    g.fail_id = 36
    post(ops, {**item(36), "id": op, "decision": "reject", "expected": expected()})
    s.wait(ops, lambda rows: any(r["id"] == op and r["status"] == "failed" for r in rows))
    post(f"{ops}/{op}/retry", {})
    s.wait(
        ops,
        lambda rows: not any(r["id"] == op and r["status"] in ("pending", "running", "failed") for r in rows),
    )
    # Time a successful, verified transfer, not just the 202 acknowledging the queue.
    op = str(uuid.uuid4())
    start = time.monotonic()
    calls = g.requests
    s.call(
        ops,
        {**item(37), "id": op, "decision": "import_train", "expected": expected()},
        name="enqueue large import",
    )
    state = s.wait(ops, lambda rows: any(r["id"] == op and r["status"] in ("saved", "failed") for r in rows))
    assert next(r for r in state if r["id"] == op)["status"] == "saved" and 37 not in g.rows, state[0]
    s.results[-1]["job_seconds"] = round(time.monotonic() - start, 3)
    print(
        f"large import: {len(g.files[37])} bytes, {g.requests - calls} upstream requests including verification",
        flush=True,
    )
    for path, params in [
        ("/api/training", {"epochs_x": 1, "epochs_y": 1}),
        ("/api/map/import/training", {"offline": True}),
    ]:
        get(path)
        start = time.monotonic()
        post(path, params)
        job = s.wait(path, lambda state: state["status"] != "running")
        assert job["status"] == "succeeded", job["log"][-5:]
        archive = Path(job["log_path"])
        assert archive.is_relative_to(tmp) and job["run_id"] in archive.name
        journal = archive.read_text()
        assert "MONLEARNER_PROGRESS\t" in journal and journal.endswith(job["message"] + "\n")
        s.results[-1]["job_seconds"] = round(time.monotonic() - start, 2)
        print(f"{path}: job complete in {s.results[-1]['job_seconds']:.2f} s", flush=True)
    post("/api/models/reload", {})
    # Replace the benchmark symlink, never its target. Exercise a real revision change, not just stat().
    shutil.copyfile(STATE / "import-model.pt", tmp / "replacement.pt")
    (tmp / "replacement.pt").replace(tmp / "import.pt")
    loaded = s.call("/api/models/reload", {}, name="reload changed checkpoint")
    assert loaded["models"]["import"] == "loaded"
    post("/api/runtime/deploy-models", {})
    post("/api/runtime/restart", {})


def scale(s, tmp, g):
    # Real ratings with an available local feature. The fixture provides metadata, NOT original bytes for these rows.
    cache = STATE / "embeddings"
    sig = json.loads((ROOT / "rust-infer/model/architecture-v0.3.json").read_text())["encoder_signature"]
    norm = Path("normalized-fusion") / hashlib.sha256(sig.encode()).hexdigest()
    dino = sig.removeprefix("fusion-v1-").rsplit("-", 1)[0] + "-patch-means"
    siglip = "siglip2-attention-v1-1.0.31-" + sig.rsplit("-", 1)[1]
    for name in (dino, siglip):
        (tmp / "cache" / name).symlink_to(cache / name, target_is_directory=True)
    (tmp / "cache" / norm).mkdir(exist_ok=True, parents=True)
    g.rows.clear()
    g.files.clear()
    data = []
    with (ROOT / "export/ratings.csv").open() as f:
        for row in csv.DictReader(f):
            key = row["md5"]
            file = key + ".pt"
            original = cache / norm / file
            if original.is_file():
                (tmp / "cache" / norm / file).symlink_to(original)
            elif not all((cache / name / file).is_file() for name in (dino, siglip)):
                continue
            r = {
                "id": int(row["image_id"]),
                "md5": key,
                "sha256": hashlib.sha256(key.encode()).hexdigest(),
                "gallery": "default",
                "tags": [tag("rating:general")],
                "phash": row["phash"],
                "is_inbox": False,
                "width": 384,
                "height": 384,
                "file_size": 1,
            }
            if r["id"] in g.rows:
                r["gallery"] = "streaming"
                assert -r["id"] not in g.rows
                g.rows[-r["id"]] = r
            else:
                g.rows[r["id"]] = r
            data.append(row)
    g.index()
    write_csv(tmp / "ratings/ratings.csv", data)
    print(f"scale: {len(data)} actual ratings", flush=True)
    for path in [
        "/api/state",
        "/api/query-progress",
        "/api/map",
        "/api/map?query=rating:general",
        "/api/map/import",
        "/api/map/import?query=rating:general",
        "/api/map?stream=1&colors=1",
        "/api/outliers?prediction=final",
        "/api/outliers?prediction=oof",
        "/api/similar?metric=phash",
        "/api/similar?metric=embedding",
        "/api/similar?metric=embedding&page=2",
    ]:
        result = s.call(path, name="scale " + path)
        if path.startswith("/api/map/import"):
            assert not result["problem"] and len(result["predictions"]) == len(data)
    g.delay = 0.010
    for path in ["/api/map/import", "/api/map/import?query=rating:general"]:
        result = s.call(path, name="scale +10ms " + path, n=4)
        if "?" not in path:
            control = result["predictions"]
        else:
            assert result["predictions"] == control, "A/B must score exactly the same rows"
    g.delay = 0

    # Largest supported cached workload in the local report. No stand-in image bytes on a miss.
    runtime = set()
    for device in ("metal", "cpu"):
        name = f"runtime-{device}-embeddings.bin"
        if not (cache / name).is_file():
            continue
        (tmp / "cache" / name).symlink_to(cache / name)
        with (cache / name).open("rb") as file, mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as bank:
            header = f"monlearner:normalized-fusion:1:{sig}:1792:{str(device == 'metal').lower()}"
            stride = 32 + 1792 * 4
            if bank[:32] == hashlib.sha256(header.encode()).digest():
                runtime.update(bank[i : i + 32].hex() for i in range(32, len(bank) - stride + 1, stride))
    g.rows.clear()
    with (STATE / "import-validation.csv").open() as f:
        for row in csv.DictReader(f):
            key = row["md5"]
            file = key + ".pt"
            original = cache / norm / file
            if original.is_file():
                if not (tmp / "cache" / norm / file).exists():
                    (tmp / "cache" / norm / file).symlink_to(original)
            elif row["sha256"] not in runtime and not all(
                (cache / name / file).is_file() for name in (dino, siglip)
            ):
                continue
            r = {
                "id": int(row["image_id"]),
                "md5": key,
                "sha256": row["sha256"],
                "gallery": row["gallery"],
                "phash": row["phash"],
                "tags": [tag("meta:import" if row["label"] == "1" else "meta:no_import")],
                "is_inbox": False,
                "width": 384,
                "height": 384,
                "file_size": 1,
            }
            g.rows[len(g.rows)] = r
    g.index()
    print(
        f"large labeled fixture: {len(g.rows)}, default: {sum(r['gallery'] == 'default' for r in g.rows.values())}",
        flush=True,
    )
    # Refresh the import snapshot and measure pagination as well as repeated cold scans (default).
    for path in [
        "/api/similar?mode=recommender&refresh=1&metric=phash",
        "/api/similar?mode=recommender&metric=phash",
        "/api/similar?mode=recommender&metric=embedding",
        "/api/similar?mode=recommender&metric=embedding&page=2&continuation=1",
        "/api/map/recommender?stream=1&colors=1",
        "/api/map/default?stream=1&colors=1",
    ]:
        s.call(path, name="large " + path, n=4)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--browser-feed",
        action="store_true",
        help="Run only the optional Chromium review-feed trace (requires Playwright)",
    )
    p.add_argument("--device", choices=("cpu", "auto", "mps", "cuda"), default="cpu")
    p.add_argument("--samples", type=int, default=5)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    assert args.samples >= 1
    with tempfile.TemporaryDirectory(prefix="monlearner-web-bench-") as folder, Gallery() as gallery:
        tmp = Path(folder)
        ratings = tmp / "ratings"
        ratings.mkdir()
        (tmp / "cache").mkdir()
        write_csv(ratings / "ratings.csv", [rated(gallery.rows[i]) for i in range(1, 17)])
        for filename, ids in [("train.csv", range(1, 17)), ("cal.csv", range(19, 25))]:
            write_csv(
                tmp / filename,
                [
                    {
                        **{k: gallery.rows[i][k] for k in ("md5", "sha256", "gallery", "phash")},
                        "image_id": i,
                        "rating": "general",
                        "label": i % 2,
                    }
                    for i in ids
                ],
            )
        for name, path in [("xy.pt", ROOT / "head.pt"), ("import.pt", STATE / "import-model.pt")]:
            (tmp / name).symlink_to(path)
        # Fail closed: only local Python inference/training can execute. Both remote operations are explicit NO-OPs.
        shim = tmp / "uv"
        py = shlex.quote(sys.executable)
        shim.write_text(f"""#!/bin/sh
while [ "$#" -gt 0 ] && [ "$1" != python ]; do shift; done
[ "$#" -gt 0 ] || exit 70
shift
[ "$1" = -u ] && shift
case "$1:$2" in
python/inference.py:*) exec {py} -u "$@";;
python/cli.py:train) exec {py} -u "$@";;
python/cli.py:train-import) exec {py} -u "$@" --calibration-dataset {shlex.quote(str(tmp / "cal.csv"))};;
monbooru-streaming/monctl.py:deploy|monbooru-streaming/monctl.py:restart) exit 0;;
*) exit 71;;
esac
""")
        shim.chmod(0o700)
        # Preserve the size of the polling tables, but never replay a user's pending operation.
        with (
            sqlite3.connect((STATE / "dataset.sqlite3").as_uri() + "?mode=ro", uri=True) as source,
            sqlite3.connect(tmp / "reviews.sqlite") as dest,
        ):
            source.backup(dest)
            dest.execute("DELETE FROM import_operations WHERE status='pending'")
            dest.execute(
                "UPDATE import_operations SET source=? WHERE source=(SELECT source FROM import_operations GROUP BY source ORDER BY count(*) DESC LIMIT 1)",
                (gallery.url,),
            )
        cmd = [
            shutil.which("deno"),
            "run",
            "--no-prompt",
            "--allow-env=MONBOORU_TOKEN,INIT_CWD",
            "--allow-read",
            f"--allow-write={tmp}",
            "--allow-net=127.0.0.1",
            "--allow-run=uv",
            str(ROOT / "web/bench/app.ts"),
            "--monbooru-url",
            gallery.url,
            "--ratings-dir",
            ratings,
            "--reviews-db",
            tmp / "reviews.sqlite",
            "--cache",
            tmp / "cache",
            "--checkpoint",
            tmp / "xy.pt",
            "--import-checkpoint",
            tmp / "import.pt",
            "--import-report",
            STATE / "import-validation.csv",
            "--import-dataset",
            tmp / "train.csv",
            "--device",
            args.device,
        ]
        env = {
            **os.environ,
            "MONBOORU_TOKEN": "fixture",
            "HF_HUB_OFFLINE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PATH": f"{tmp}:" + os.environ["PATH"],
        }
        with subprocess.Popen(
            cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, text=True, start_new_session=True
        ) as child:
            try:
                banner = json.loads(child.stdout.readline())
                if args.browser_feed:
                    from browser_feed import measure

                    write_csv(args.output, measure(banner["port"], gallery, args.samples))
                    return
                s = Sweep(banner["port"], gallery, args.samples)
                try:
                    exercise(s, tmp, gallery)
                    missing = set(banner["routes"]) - s.covered
                    assert not missing, f"untested registered routes: {missing}"
                    print(f"{len(s.covered)} registered routes exercised", flush=True)
                    scale(s, tmp, gallery)
                finally:
                    s.http.close()
                    if s.results:
                        write_csv(args.output, s.results)
            finally:
                if child.poll() is None:
                    child.terminate()
                    try:
                        child.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        os.killpg(child.pid, signal.SIGKILL)


if __name__ == "__main__":
    main()
