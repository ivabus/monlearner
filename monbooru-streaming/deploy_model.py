"""Deploy the MonLearner import model, with optional X/Y, to the shared scorer."""

import argparse
import hashlib
import inspect
import json
import math
import os
from http.client import HTTPException
from pathlib import Path
import shlex
import shutil
import socket
import struct
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory, TemporaryFile
from urllib.request import ProxyHandler, Request, build_opener
import zlib

ROOT = Path(__file__).resolve().parent.parent
HOST = "effundam-x.local"
REMOTE_ROOT = "~/mon/monlearner"
HTTP = build_opener(ProxyHandler({}))
ARCHITECTURE = "0.3"
DIST = ROOT / "rust-infer/dist"
DEFAULT_IMPORT_CHECKPOINT = ROOT / ".monlearner/import-model.pt"
RUNTIME_FILES = ("monlearner-v0.3", "monlearner-head-v0.3.safetensors", "import_danbooru.py")
ENCODERS = {
    "dinov3.safetensors": (342_579_728, "1f9ed8a2378d65e24bb710ba522ac9fa7be4e036d7aefb4384ce022833926332"),
    "siglip2-large-384.safetensors": (1_265_164_744, "5aceb4e0c3cb7d93853cf2ebc58f6c8351ae5694901dd1e0c308b4409dedf42d"),
}


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def read_header(file):
    size = int.from_bytes(file.read(8), "little")
    if not 0 < size <= 1024 * 1024:
        raise RuntimeError(f"Invalid Safetensors header: {file.name}")
    return json.loads(file.read(size))


def head_metadata(path):
    with path.open("rb") as file:
        return read_header(file).get("__metadata__", {})


def model_signature(path):
    with path.open("rb") as file:
        header = read_header(file)
        # A re-export can shuffle JSON keys or change the checkpoint hash.
        header.get("__metadata__", {}).pop("python_checkpoint_sha256", None)
        return header, hashlib.file_digest(file, "sha256").digest()


def model_fingerprint(path):
    header, tensors = model_signature(path)
    return hashlib.sha256(json.dumps(header, sort_keys=True, separators=(",", ":")).encode() + tensors).hexdigest()


def health(url, headers=None):
    try:
        with HTTP.open(Request(url + "/health", headers=headers or {}), timeout=2) as reply:
            data = json.load(reply)
            return data if isinstance(data, dict) and data.get("status") == "ok" else {}
    except (HTTPException, OSError, ValueError):
        return {}


def score_mode_matches(head_architecture, live):
    if head_architecture in ("0.6", "0.7"):
        return live.get("architecture") == head_architecture and live.get("import_score_mode") == "regression"
    # Older classifiers do not advertise a score mode.
    return live.get("architecture") not in ("0.6", "0.7") and live.get("import_score_mode") != "regression"


def check_binary_device(info, device):
    if device == "metal" and info.get("metal_enabled") is not True:
        raise RuntimeError("The Metal service requires a scorer with metal_enabled=true in --model-info")


def smoke_image_rating(url, headers, digest, directory, *, live=None):
    if live is None:
        live = health(url, headers)
    mode = live.get("import_score_mode", "classification")
    if mode not in ("classification", "regression"):
        raise RuntimeError("Invalid live import-score mode")
    low, high = (-10, 10) if mode == "regression" else (0, 1)

    def chunk(kind, data):
        return struct.pack('>I', len(data)) + kind + data + struct.pack('>I', zlib.crc32(kind + data))

    # Fixed synthetic fixture: no user data and at most one added cache entry.
    image = (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', 16, 16, 8, 2, 0, 0, 0))
             + chunk(b'IDAT', zlib.compress((b'\0' + b'\x23\x47\x89' * 16) * 16)) + chunk(b'IEND', b''))
    hashes = {"md5": hashlib.md5(image).hexdigest(), "sha256": hashlib.sha256(image).hexdigest()}

    def post(route, payload):
        request = Request(url + route, data=json.dumps(payload).encode(),
                          headers={**headers, "Content-Type": "application/json"})
        with HTTP.open(request, timeout=90) as reply:
            return json.load(reply)

    def valid(value):
        return type(value) in (int, float) and low <= value <= high and math.isfinite(value)

    def check(result):
        if not isinstance(result, dict):
            raise RuntimeError("Invalid live import-score response")
        threshold = result.get("import_threshold")
        band = result.get("import_band")
        # Only legacy classifiers omit the mode from both health and scores.
        legacy_mode = "classification" if "import_score_mode" not in live else None
        if (result.get("error") or result.get("cache_miss") or result.get("sha256") != hashes["sha256"]
                or result.get("revision") != digest or result.get("import_score_mode", legacy_mode) != mode
                or not valid(result.get("import_score")) or not valid(threshold)
                or (band is not None and (not isinstance(band, list) or len(band) != 2
                                          or not all(map(valid, band)) or not band[0] <= threshold <= band[1]))):
            raise RuntimeError("Live scorer failed the MonEmbedDB import-score check")

    def cached():
        reply = post("/score-batch", [hashes])
        if (not isinstance(reply, dict) or reply.get("revision") != digest or reply.get("error")
                or not isinstance(reply.get("results"), list) or len(reply["results"]) != 1
                or not isinstance(reply["results"][0], dict)):
            raise RuntimeError("Invalid live import-score batch envelope")
        return reply["results"][0]

    batch = cached()
    if batch.get("cache_miss") is True:
        fixture = directory / "smoke.png"
        fixture.write_bytes(image)
        check(post("/score", {**hashes, "file": str(fixture)}))
        batch = cached()
    check(batch)
    print("Verified live import scoring by MD5 through MonEmbedDB.", flush=True)


SIGNATURES = "\n".join(inspect.getsource(fn) for fn in (sha256, read_header, model_signature, model_fingerprint))
SCORER_CHECKS = "\n".join(inspect.getsource(fn) for fn in (
    head_metadata, health, score_mode_matches, check_binary_device, smoke_image_rating,
))

INSTALL = r"""
import fcntl, hashlib, json, math, os, plistlib, re, shutil, signal, struct, subprocess, sys, tempfile, time, tomllib, zlib
from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener
""" + SIGNATURES + SCORER_CHECKS + r"""

class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


SCORER = "dev.ivabus.monlearner-scorer"
MONBOORU = "system/org.nixos.mon"
MONSTREAM_KICKSTART = ["/bin/launchctl", "kickstart", "-k", "system/org.nixos.monstream"]
HTTP = build_opener(ProxyHandler({}), NoRedirect())
ENCODERS = {
    "dinov3.safetensors": (342_579_728, "1f9ed8a2378d65e24bb710ba522ac9fa7be4e036d7aefb4384ce022833926332"),
    "siglip2-large-384.safetensors": (1_265_164_744, "5aceb4e0c3cb7d93853cf2ebc58f6c8351ae5694901dd1e0c308b4409dedf42d"),
}


def copy_exact(source, target, total):
    remaining = total
    while remaining > 0:
        chunk = source.read(min(1024 * 1024, remaining))
        if not chunk:
            raise RuntimeError(f"Unexpected EOF: {remaining} bytes remaining")
        target.write(chunk)
        remaining -= len(chunk)


def service_pid(label):
    status = subprocess.check_output(["/bin/launchctl", "print", label], text=True, timeout=5)
    properties = re.search(r"(?m)^\s*properties = (.+)$", status)
    if properties is None or "keepalive" not in properties[1].split(" | "):
        raise RuntimeError(f"launchd service {label} must have KeepAlive enabled")
    pid = re.search(r"(?m)^\s*pid = (\d+)$", status)
    return int(pid[1]) if pid else None


def restart(label, ready):
    previous = service_pid(label)
    if previous is not None:
        try:
            os.kill(previous, signal.SIGTERM)
        except ProcessLookupError:
            pass
    deadline = time.monotonic() + 45
    while time.monotonic() < deadline:
        pid = service_pid(label)
        if pid is not None and pid != previous and ready():
            return
        time.sleep(0.25)
    raise RuntimeError(f"{label} did not become ready after restart")


def reload_head(url, headers, head, digest):
    # The launcher resolved current at startup, so {} would reload the old release.
    request = Request(url + "/admin/reload-head", data=json.dumps({"head": str(head)}).encode(),
                      headers={**headers, "Content-Type": "application/json"})
    try:
        with HTTP.open(request, timeout=90) as reply:
            if reply.status != 200:
                return False
            result = json.load(reply)
    except HTTPError as error:
        error.close()
        return False
    except (HTTPException, OSError, ValueError):
        return False
    return isinstance(result, dict) and result.get("ok") is True and result.get("revision") == digest


def can_kick_monstream():
    return subprocess.run(
        ["/usr/bin/sudo", "-n", "-l", *MONSTREAM_KICKSTART],
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5,
    ).returncode == 0


def require_monstream_restart():
    if not can_kick_monstream():
        raise RuntimeError("Missing non-interactive permission to restart monstream; apply the scoped sudo rule in RELEASES.md")


def kick_monstream():
    subprocess.run(["/usr/bin/sudo", "-n", *MONSTREAM_KICKSTART], check=True, timeout=15,
                   stdin=subprocess.DEVNULL)
    print("Restarted monstream; not waiting for the import cycle.", flush=True)


def acquire_release_lock(held):
    try:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        raise RuntimeError("Another scorer release operation is running; retry later") from error


def sync_dir(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def point(link, release):
    with tempfile.TemporaryDirectory(dir=link.parent) as directory:
        staged = Path(directory) / link.name
        staged.symlink_to(release)
        staged.replace(link)
        sync_dir(link.parent)


def install(expected_digest="", head_size="", binary_digest="", expects_image_rating="", expects_moe=""):
    home = Path.home()
    system_plist = Path("/Library/LaunchDaemons/org.nixos.monlearner-scorer.plist")
    if system_plist.is_file():
        scorer = "system/org.nixos.monlearner-scorer"
        plist = system_plist
    else:
        scorer = f"gui/{os.getuid()}/{SCORER}"
        plist = home / "Library/LaunchAgents" / f"{SCORER}.plist"
    arguments = plistlib.loads(plist.read_bytes())["ProgramArguments"]
    launcher = Path(arguments[0])
    if launcher.name != "launch-scorer.sh" or "--head" in arguments:
        raise RuntimeError("Migrate launchd to launch-scorer.sh first (see RELEASES.md)")
    release_root = launcher.resolve(strict=True).parent
    releases = release_root / "releases"
    current = release_root / "current"
    previous = release_root / "previous"
    pending = release_root / "pending"
    component_pending = release_root / "component-pending.json"
    binary_only = expected_digest == "binary"
    if binary_only and not binary_digest:
        raise RuntimeError("Missing scorer binary SHA-256")

    def resolve_release(link):
        path = link.resolve(strict=True)
        if not link.is_symlink() or path.parent != releases or not path.is_dir():
            raise RuntimeError(f"Invalid release pointer: {link}")
        return path
    http = arguments.index("--http")
    url = "http://" + arguments[http + 1]
    headers = {"Authorization": "Bearer " + Path(arguments[http + 3]).read_text().strip()}
    device = arguments[arguments.index("--device") + 1]

    root = home / "mon/monlearner-streaming"
    stream = json.loads((root / ".monlearner/monbooru.json").read_text())
    monbooru = tomllib.loads((home / "monbooru.toml").read_text())["recommendation"]
    if (
        monbooru["endpoint"].rstrip("/") != url or stream["scorer_url"].rstrip("/") != url
        or Path(monbooru["head"]) != current / "head.safetensors"
    ):
        raise RuntimeError("Monbooru and monstream must use the shared scorer and its head")

    def scorer_ready(digest, check_rating=False, check_moe=False):
        live = health(url, headers)
        return (live.get("revision") == digest and live.get("device") == device
                and (not check_rating or live.get("image_rating") is True)
                and (not check_moe or live.get(check_moe) is True))

    def monbooru_ready():
        return bool(health("http://127.0.0.1:8455"))

    def checked_health():
        # Read the selected head even on binary-only upgrades, restarts and rollback.
        architecture = head_metadata(current / "head.safetensors").get("architecture")
        live = health(url, headers)
        if not score_mode_matches(architecture, live):
            raise RuntimeError(
                f"Head v{architecture} does not match scorer /health: architecture={live.get('architecture')!r}, "
                f"import_score_mode={live.get('import_score_mode')!r} (v0.6 and v0.7 require regression)"
            )
        return live

    def smoke_release(digest, *, require_store=False):
        live = checked_health()
        if require_store and live.get("embedding_store") is not True:
            raise RuntimeError("The shared scorer needs MONEMBEDDB_URL and MonEmbedDB")
        with tempfile.TemporaryDirectory(dir=release_root) as fixture:
            smoke_image_rating(url, headers, digest, Path(fixture), live=live)

    def finish():
        pending.unlink()
        sync_dir(release_root)

    def restore_release(release, restart_downstream=True):
        digest = sha256(release / "head.safetensors")
        point(current, release)
        restart(scorer, lambda: scorer_ready(digest))
        smoke_release(digest)
        if restart_downstream:
            restart(MONBOORU, monbooru_ready)
            kick_monstream()

    def rollback(restart_downstream=True):
        release = resolve_release(pending)
        restore_release(release, restart_downstream)
        finish()
        print(f"Restored {release.name}.", flush=True)

    def restore_fallback(restart_downstream=True):
        if pending.is_symlink():
            try:
                rollback(restart_downstream)
            except Exception as error:
                raise RuntimeError("Rollback failed; release and pending pointer retained. Retry --rollback.") from error

    # Serialize release operations, not the independent importer/SQLite cycle.
    lock = release_root / ".scorer-release.lock"
    if expected_digest == "encoders":
        filename, size_str, file_sha = head_size, binary_digest, expects_image_rating
        if filename not in ENCODERS:
            raise RuntimeError(f"Unexpected encoder file: {filename}")
        expected_size, pinned_sha = ENCODERS[filename]
        if int(size_str) != expected_size or file_sha != pinned_sha:
            raise RuntimeError(f"Encoder manifest mismatch for {filename}")
        encoders_dir = release_root / "encoders"
        encoders_dir.mkdir(mode=0o700, exist_ok=True)
        with lock.open("a") as held:
            acquire_release_lock(held)
            with tempfile.TemporaryDirectory(prefix=".encoder-", dir=encoders_dir) as tmp:
                staged = Path(tmp) / filename
                with staged.open("wb") as file:
                    copy_exact(sys.stdin.buffer, file, expected_size)
                    file.flush()
                    os.fsync(file.fileno())
                if sha256(staged) != pinned_sha:
                    raise RuntimeError(f"Received encoder SHA-256 mismatch for {filename}")
                staged.chmod(0o400)
                staged.replace(encoders_dir / filename)
                sync_dir(encoders_dir)
        print(f"Installed encoder {filename} ({expected_size} bytes).", flush=True)
        return

    if expected_digest in {"status", "restart"}:
        with lock.open("a") as held:
            if expected_digest == "status":
                try:
                    fcntl.flock(held, fcntl.LOCK_SH | fcntl.LOCK_NB)
                except BlockingIOError:
                    print(json.dumps({"busy": True}))
                    return
            else:
                acquire_release_lock(held)
            active = resolve_release(current)
            head = active / "head.safetensors"
            digest = sha256(head)
            if expected_digest == "restart":
                if pending.is_symlink():
                    raise RuntimeError("Unfinished deployment; run rollback first")
                if component_pending.is_file():
                    raise RuntimeError("Recover the pending component deployment first")
                require_monstream_restart()
                restart(scorer, lambda: scorer_ready(digest))
                smoke_release(digest)
                restart(MONBOORU, monbooru_ready)
                kick_monstream()
                print("Scorer and Monbooru are ready; monstream was kicked.", flush=True)
                return
            live = health(url, headers)
            head_architecture = head_metadata(head).get("architecture")
            embed_url = plistlib.loads(plist.read_bytes()).get("EnvironmentVariables", {}).get(
                "MONEMBEDDB_URL", "http://127.0.0.1:18458",
            ).rstrip("/")

            def service(label, ready):
                try:
                    pid = service_pid(label)
                except (OSError, RuntimeError, subprocess.SubprocessError):
                    pid = None
                return {"pid": pid, "ready": bool(pid and ready)}

            # A pruned historical release makes manual rollback unavailable,
            # but is not needed to inspect or replace a healthy current release.
            previous_name = missing_previous = None
            if previous.is_symlink():
                try:
                    previous_name = resolve_release(previous).name
                except FileNotFoundError:
                    target = previous.resolve(strict=False)
                    if target.parent != releases:
                        raise RuntimeError(f"Invalid release pointer: {previous}")
                    missing_previous = target.name

            encoders_dir = release_root / "encoders"
            encoders = {}
            for name, (size, expected_sha) in ENCODERS.items():
                path = encoders_dir / name
                present = path.is_file()
                size_ok = present and path.stat().st_size == size
                sha_ok = size_ok and sha256(path) == expected_sha
                encoders[name] = {
                    "present": present,
                    "size_ok": size_ok,
                    "sha_ok": sha_ok,
                }
            print(json.dumps({
                "release": active.name,
                "previous": previous_name,
                "missing_previous": missing_previous,
                "pending": resolve_release(pending).name if pending.is_symlink() else None,
                "head_sha256": digest,
                "model_fingerprint": model_fingerprint(head),
                "binary_sha256": sha256(active / "scorer"),
                "live_revision": live.get("revision"),
                "hot_reload": live.get("hot_reload") is True,
                "rating_revision": live.get("rating_revision"),
                "has_xy": live.get("has_xy"),
                "architecture": live.get("architecture"),
                "head_architecture": head_architecture,
                "import_score_mode": live.get("import_score_mode"),
                "live_device": live.get("device"),
                "expected_device": device,
                "embedding_store_configured": live.get("embedding_store") is True,
                "embedding_store_reachable": bool(health(embed_url)),
                "encoders": encoders,
                "encoders_ready": all(entry["sha_ok"] for entry in encoders.values()),
                "component_pending": component_pending.is_file(),
                "scorer": service(scorer, live.get("revision") == digest and live.get("device") == device
                                  and score_mode_matches(head_architecture, live)),
                "monbooru": service(MONBOORU, monbooru_ready()),
                "monstream_restart_allowed": can_kick_monstream(),
            }))
        return

    with tempfile.TemporaryDirectory(prefix=".staging-", dir=releases) as temp:
        staging = Path(temp)
        staged_head = staging / "head.safetensors"
        staged_binary = staging / "scorer"
        if expected_digest and not binary_only:
            with staged_head.open("wb") as file:
                copy_exact(sys.stdin.buffer, file, int(head_size))
                file.flush()
                os.fsync(file.fileno())
            if sha256(staged_head) != expected_digest:
                raise RuntimeError("Received model SHA-256 mismatch")
        if binary_digest:
            with staged_binary.open("wb") as file:
                shutil.copyfileobj(sys.stdin.buffer, file)
                file.flush()
                os.fsync(file.fileno())
            if sha256(staged_binary) != binary_digest:
                raise RuntimeError("Received scorer binary SHA-256 mismatch")
            staged_binary.chmod(0o500)
            subprocess.run(["/usr/bin/codesign", "--verify", "--strict", staged_binary], check=True, timeout=30)
            if device == "metal":
                info = json.loads(subprocess.check_output([staged_binary, "--model-info"], timeout=30))
                check_binary_device(info, device)

        with lock.open("a") as held:
            acquire_release_lock(held)
            if component_pending.is_file():
                raise RuntimeError("Recover the pending component deployment first")
            if not expected_digest:
                require_monstream_restart()
                if pending.is_symlink():
                    rollback()
                    return
                target = resolve_release(previous)
                active = resolve_release(current)
                if target == active:
                    raise RuntimeError("Previous release is already active")
                point(pending, active)
                try:
                    restore_release(target)
                    point(previous, active)
                    finish()
                except (Exception, KeyboardInterrupt):
                    restore_fallback()
                    raise
                print(f"Restored {target.name}.", flush=True)
                return
            if pending.is_symlink():
                raise RuntimeError("Unfinished deployment; run deploy_model.py --rollback first")

            old = resolve_release(current)
            if not binary_digest:
                required_arch = head_metadata(staged_head).get("architecture")
                if expects_moe == "rbf":
                    required_arch = "0.5"
                if required_arch in ("0.5", "0.6", "0.7"):
                    try:
                        info = json.loads(subprocess.check_output(
                            [old / "scorer", "--architecture", required_arch, "--model-info"], timeout=30,
                        ))
                        on_disk_arch = info.get("architecture")
                    except (OSError, ValueError, subprocess.SubprocessError):
                        on_disk_arch = health(url, headers).get("architecture")
                    if on_disk_arch != required_arch:
                        raise RuntimeError(f"A head-only deploy requires the v{required_arch} scorer; supply --scorer-binary for an upgrade.")
                os.link(old / "scorer", staged_binary)
            if binary_only or model_signature(staged_head) == model_signature(old / "head.safetensors"):
                staged_head.unlink(missing_ok=True)
                os.link(old / "head.safetensors", staged_head)
            else:
                staged_head.chmod(0o400)
            digest = sha256(staged_head)
            old_binary_hash = sha256(old / "scorer")
            binary_hash = binary_digest or old_binary_hash
            binary_changed = binary_hash != old_binary_hash
            head_changed = digest != sha256(old / "head.safetensors")
            if not binary_changed and not head_changed:
                if not scorer_ready(digest) or not monbooru_ready():
                    raise RuntimeError("Release unchanged but unhealthy; use monctl restart")
                checked_health()
                print("Release unchanged; not restarting.", flush=True)
                return
            release = releases / f"{digest}-{binary_hash}"
            # Downstream services consume the same head and endpoint after a binary-only upgrade.
            if head_changed:
                require_monstream_restart()
            for label in ((scorer, MONBOORU) if head_changed else (scorer,)):
                if (pid := service_pid(label)) is not None:
                    os.kill(pid, 0)
            # Match launch-scorer.sh even when the binary defaults to another
            # architecture. Bootstrap heads without metadata use the default.
            architecture = head_metadata(staged_head).get("architecture")
            arch_args = ["--architecture", architecture] if architecture else []
            subprocess.run(
                [staged_binary, *arch_args, "--device", "cpu", "--head", staged_head, "--stream"],
                stdin=subprocess.DEVNULL, check=True, timeout=30,
                env={**os.environ, "MONLEARNER_WEIGHTS_DIR": str(release_root / "encoders")},
            )
            if release != old:
                if release.exists():
                    if sha256(release / "scorer") != binary_hash or sha256(release / "head.safetensors") != digest:
                        raise RuntimeError(f"Corrupt release: {release}")
                else:
                    sync_dir(staging)
                    staging.rename(release)
                    sync_dir(releases)

            check_rating = expects_image_rating == "yes"
            check_moe = {"stacked": "stacked_moe", "calibrated": "calibrated_moe", "rbf": "kernel_ridge"}.get(expects_moe)
            changed = release != old
            reloaded = False
            try:
                if changed:
                    point(pending, old)
                    point(current, release)
                if head_changed and not binary_changed and health(url, headers).get("hot_reload") is True:
                    reloaded = (reload_head(url, headers, release / "head.safetensors", digest)
                                and scorer_ready(digest, check_rating, check_moe))
                    if not reloaded:
                        print("Could not verify head reload. Restarting scorer via launchd.", flush=True)
                if not reloaded:
                    restart(scorer, lambda: scorer_ready(digest, check_rating, check_moe))
                smoke_release(digest, require_store=True)
                if head_changed:
                    restart(MONBOORU, monbooru_ready)
                    kick_monstream()
                if changed:
                    point(previous, old)
                    finish()
            except (Exception, KeyboardInterrupt):
                restore_fallback(restart_downstream=head_changed)
                raise

    actions = "; scorer head hot-reloaded" if reloaded else "; scorer restarted"
    if head_changed:
        actions += "; Monbooru and monstream restarted"
    print(f"Activated scorer release {digest}-{binary_hash}{actions}.", flush=True)


install(*sys.argv[1:])
"""

INSTALL_RUNTIME = """
import fcntl, hashlib, json, os, shutil, sqlite3, subprocess, sys, tarfile, tempfile
from contextlib import closing
from pathlib import Path
""" + SIGNATURES + """

root = Path.home() / "mon/monlearner-streaming"
dist = root / "rust-infer/dist"
state = root / ".monlearner/monbooru-streaming.sqlite3"
paths = {
    "monlearner-v0.3": dist / "monlearner-v0.3",
    "monlearner-head-v0.3.safetensors": dist / "monlearner-head-v0.3.safetensors",
    "import_danbooru.py": root / "monbooru-streaming/import_danbooru.py",
}
manifest = json.loads(sys.argv[1])
if set(manifest) != set(paths):
    raise SystemExit("Unexpected runtime manifest")

with tempfile.TemporaryDirectory(dir=dist) as temp:
    staging = Path(temp)
    with tarfile.open(fileobj=sys.stdin.buffer, mode="r|") as package:
        received = set()
        for member in package:
            if member.name not in paths or not member.isfile() or member.name in received:
                raise SystemExit(f"Unexpected runtime package entry {member.name}")
            staged = staging / member.name
            with package.extractfile(member) as source, staged.open("wb") as target:
                shutil.copyfileobj(source, target)
            if sha256(staged) != manifest[member.name]:
                raise SystemExit(f"Received runtime SHA-256 mismatch for {member.name}")
            received.add(member.name)
    if received != set(paths):
        raise SystemExit("Incomplete runtime package")

    binary = staging / "monlearner-v0.3"
    binary.chmod(0o755)
    head = staging / "monlearner-head-v0.3.safetensors"
    head.chmod(0o600)
    importer = staging / "import_danbooru.py"
    importer.chmod(0o644)
    compile(importer.read_bytes(), str(importer), "exec")
    subprocess.run([binary, "--head", head, "--stream"], stdin=subprocess.DEVNULL, check=True)

    with state.with_suffix(state.suffix + ".lock").open("a") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        changed = {}
        for name, path in paths.items():
            fingerprint = model_signature if path.suffix == ".safetensors" else sha256
            if not path.exists() or fingerprint(path) != fingerprint(staging / name):
                changed[name] = path
        if not changed:
            print("This MonLearner v0.3 runtime is already active.", flush=True)
            raise SystemExit(0)
        backup_root = root / ".monlearner/runtime-backups"
        backup_root.mkdir(mode=0o700, exist_ok=True)
        backup = Path(tempfile.mkdtemp(prefix="before-v0.3-", dir=backup_root))
        if state.is_file():
            with closing(sqlite3.connect(state.as_uri() + "?mode=ro", uri=True)) as source, closing(
                sqlite3.connect(backup / state.name)
            ) as target:
                source.backup(target)
        for name, path in changed.items():
            if path.exists():
                os.link(path, backup / path.name)
            (staging / name).replace(path)
        print(f"Installed MonLearner v0.3. Previous runtime backup: {backup}", flush=True)
"""


def is_local_host():
    if os.environ.get("MONLEARNER_FORCE_SSH") == "1":
        return False
    if os.environ.get("MONLEARNER_LOCAL_HOST") == "1":
        return True
    target = HOST.removesuffix(".local").lower()
    names = {socket.gethostname().split(".")[0].lower()}
    if hasattr(os, "uname"):
        names.add(os.uname().nodename.split(".")[0].lower())
    return target in names


def ssh_args():
    return [
        "ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", "-o", "ServerAliveInterval=10",
        "-o", "ServerAliveCountMax=3", "-o", "ControlMaster=auto", "-o", "ControlPersist=120",
        "-o", "ControlPath=~/.ssh/mon-%C", HOST,
    ]


def deploy(script, arguments, source, *, capture=False):
    if is_local_host():
        command = [sys.executable, "-c", script, *arguments]
    else:
        command = [*ssh_args(), shlex.join(("python3", "-c", script, *arguments))]
    completed = subprocess.run(command, stdin=source, check=True, capture_output=capture, text=capture, timeout=600)
    return completed.stdout


def binary_info(binary):
    return json.loads(subprocess.check_output([Path(binary).resolve(), "--model-info"], timeout=30))


def sync_encoders(weights_dir=None):
    import os
    directory = Path(
        weights_dir
        or os.environ.get("MONLEARNER_WEIGHTS_DIR")
        or os.environ.get("MONLEARNER_V01_ASSET_DIR")
        or (ROOT / ".monlearner")
    )
    status = json.loads(deploy(INSTALL, ("status",), subprocess.DEVNULL, capture=True))
    if status.get("busy"):
        raise RuntimeError("Another scorer release operation is running; retry later")
    remote_encoders = status.get("encoders") or {}
    uploaded = []
    for name, (expected_size, expected_sha) in ENCODERS.items():
        if remote_encoders.get(name, {}).get("sha_ok"):
            continue
        local = directory / name
        if not local.is_file():
            raise RuntimeError(f"Missing local encoder weights: {local}")
        if local.stat().st_size != expected_size or sha256(local) != expected_sha:
            raise RuntimeError(f"Local encoder weights {local} do not match pinned size/SHA-256")
        with local.open("rb") as payload:
            deploy(INSTALL, ("encoders", name, str(expected_size), expected_sha), payload)
        uploaded.append(name)
    return uploaded


def deploy_runtime(head, *, dry_run):
    binary = DIST / RUNTIME_FILES[0]
    importer = ROOT / "monbooru-streaming" / RUNTIME_FILES[2]
    subprocess.run([binary, "--head", head, "--stream"], stdin=subprocess.DEVNULL, check=True)
    compile(importer.read_bytes(), str(importer), "exec")
    if dry_run:
        print(f"Validated MonLearner v{ARCHITECTURE} runtime for {HOST}")
        return
    with TemporaryFile() as archive, tarfile.open(fileobj=archive, mode="w") as package:
        manifest = {}
        for name, path in zip(RUNTIME_FILES, (binary, head, importer)):
            with path.open("rb") as file:
                manifest[name] = hashlib.file_digest(file, "sha256").hexdigest()
                file.seek(0)
                package.addfile(package.gettarinfo(fileobj=file, arcname=name), file)
        package.close()
        archive.seek(0)
        deploy(INSTALL_RUNTIME, (json.dumps(manifest),), archive)


def load_import_checkpoint(import_checkpoint):
    import torch

    torch.set_num_threads(4)
    return torch.load(import_checkpoint, map_location="cpu", weights_only=True)


def standalone_import(saved):
    return saved.get("kind") == "streaming-import-v1" and (
        saved.get("xy_dim") == 0 or saved.get("score_model") is None
        or saved.get("has_xy") is False or saved.get("architecture_version") == "0.7"
    )


def checkpoints_compatible(checkpoint, import_checkpoint):
    return rating_compatible(checkpoint, load_import_checkpoint(import_checkpoint))


def rating_compatible(checkpoint, saved):
    import torch

    if standalone_import(saved):
        return True, "0.7", saved.get("validation_report_sha256")
    if saved.get("kind") != "streaming-import-v1":
        return False, None, None
    if checkpoint is None or not checkpoint.is_file():
        return False, None, None
    rating = torch.load(checkpoint, map_location="cpu", weights_only=True)
    frozen = saved["score_model"]
    compatible = (
        frozen["encoder"] == rating["encoder"]
        and frozen["head"].keys() == rating["head"].keys()
        and all(torch.equal(value, rating["head"][key]) for key, value in frozen["head"].items())
    )
    arch = {
        "kernel-ridge-import-v1": "0.5",
        "xy-style-import-regressor-v1": "0.6",
        "two-head-import-regressor-v1": "0.6",
    }.get(saved.get("import_architecture"), ARCHITECTURE)
    if arch == "0.6":
        compatible = compatible and all(
            model.get("backbone", "fusion-v03") == "fusion-v03"
            and model.get("architecture_version", ARCHITECTURE) == ARCHITECTURE
            for model in (rating, frozen)
        )
    return compatible, arch if compatible else None, saved.get("validation_report_sha256")


def checkpoint_report_sha256(import_checkpoint):
    return load_import_checkpoint(import_checkpoint).get("validation_report_sha256")


def trained_checkpoint_differs(trained, active):
    return trained is not None and trained.is_file() and (
        active is None or not active.is_file() or trained.stat().st_size != active.stat().st_size
        or sha256(trained) != sha256(active)
    )


def select_deploy_pair(active_xy, trained_xy, active_imp, trained_imp):
    has_new_imp = trained_checkpoint_differs(trained_imp, active_imp)
    target = trained_imp if has_new_imp else active_imp
    if not target.is_file():
        return {"error": "Не найден чекпойнт рекомендателя."}
    saved = load_import_checkpoint(target)
    if standalone_import(saved):
        return {
            "promote": ["import"] if has_new_imp else [], "architecture": "0.7",
            "import_report_sha256": saved.get("validation_report_sha256") if has_new_imp else None,
            "warning": None,
        }
    has_new_xy = trained_checkpoint_differs(trained_xy, active_xy)
    if has_new_xy and has_new_imp:
        ok, arch, report_sha = rating_compatible(trained_xy, saved)
        if ok:
            return {"promote": ["xy", "import"], "architecture": arch, "import_report_sha256": report_sha, "warning": None}
        if active_xy is not None and active_xy.is_file():
            ok, arch, report_sha = rating_compatible(active_xy, saved)
            if ok:
                return {
                    "promote": ["import"],
                    "architecture": arch,
                    "import_report_sha256": report_sha,
                    "warning": (
                        "Новая модель X/Y в .trained/head.pt не совпадает с рекомендателем и оставлена неактивной. "
                        "Активируйте её на странице обучения и переобучите рекомендатель."
                    ),
                }
        if active_imp.is_file():
            ok, arch, _ = checkpoints_compatible(trained_xy, active_imp)
            if ok and arch != "0.7":
                return {
                    "promote": ["xy"],
                    "architecture": arch,
                    "import_report_sha256": None,
                    "warning": "Новый рекомендатель в .trained/ не совпадает с X/Y и оставлен неактивным.",
                }
        return {
            "error": (
                "Обученные модели X/Y и рекомендателя несовместимы друг с другом. "
                "Активируйте X/Y на странице обучения и переобучите рекомендатель."
            ),
        }
    if has_new_imp:
        ok, arch, report_sha = rating_compatible(active_xy, saved)
        if ok:
            return {"promote": ["import"], "architecture": arch, "import_report_sha256": report_sha, "warning": None}
        return {"error": "Обученный рекомендатель не совпадает с активной моделью X/Y. Переобучите рекомендатель."}
    if has_new_xy:
        ok, arch, _ = rating_compatible(trained_xy, saved)
        if ok:
            return {"promote": ["xy"], "architecture": arch, "import_report_sha256": None, "warning": None}
        return {
            "error": (
                "Новая модель X/Y в .trained/head.pt отличается от весов X/Y внутри рекомендателя. "
                "Сначала активируйте X/Y на странице обучения и переобучите рекомендатель."
            ),
        }
    if active_xy is not None and active_xy.is_file():
        ok, arch, _ = rating_compatible(active_xy, saved)
        if ok:
            return {"promote": [], "architecture": arch, "import_report_sha256": None, "warning": None}
        return {"error": "Активный рекомендатель не совпадает с активной моделью X/Y. Переобучите рекомендатель."}
    return {"error": "Не найдены активные чекпойнты X/Y и рекомендателя."}


def verify_rating_head(import_checkpoint, checkpoint):
    ok, arch, _ = checkpoints_compatible(checkpoint, import_checkpoint)
    if not ok:
        if checkpoint is None or not checkpoint.is_file():
            raise SystemExit("This import model requires an X/Y checkpoint (head.pt).")
        raise SystemExit(f"The import model was trained with different X/Y weights. Retrain it with {checkpoint}.")
    return arch


def export_shared_head(checkpoint, import_checkpoint, staged, *, quiet=False):
    with TemporaryDirectory(dir=staged.parent) as temp:
        snapshot = Path(temp) / "import-model.pt"
        shutil.copyfile(import_checkpoint, snapshot)
        architecture = verify_rating_head(snapshot, checkpoint)
        export_head(staged, "--import-checkpoint", str(snapshot), quiet=quiet, architecture=architecture)
    if architecture in ("0.6", "0.7") and not score_mode_matches(architecture, head_metadata(staged)):
        raise SystemExit(f"Expected a v{architecture} head with import_score_mode=regression.")
    return architecture


def export_head(staged, *args, quiet=False, architecture=ARCHITECTURE):
    arch_args = [] if architecture == "0.7" else ["--architecture", architecture]
    subprocess.run([
        sys.executable, str(ROOT / "rust-infer/export_head.py"), *arch_args,
        *args, "--output", str(staged),
    ], check=True, stdout=subprocess.DEVNULL if quiet else None)
    if architecture == "0.7":
        # Safetensors randomizes metadata order. Keep the wire SHA reproducible
        # without changing the header span or any tensor offsets.
        with staged.open("r+b") as file:
            header = read_header(file)
            size = file.tell() - 8
            data = json.dumps(header, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
            if len(data) > size:
                raise RuntimeError("Canonical Safetensors header exceeds its original size")
            file.seek(8)
            file.write(data.ljust(size))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", nargs="?", type=Path, help="legacy X/Y checkpoint (default: head.pt)")
    parser.add_argument("--checkpoint", dest="xy_checkpoint", type=Path, help="legacy X/Y checkpoint")
    parser.add_argument("--import-checkpoint", type=Path, help="import model (default: .monlearner/import-model.pt)")
    parser.add_argument("--scorer-binary", type=Path, help="optionally upgrade the shared scorer binary atomically with the head")
    parser.add_argument("--dry-run", action="store_true", help="export and validate locally")
    parser.add_argument("--runtime", action="store_true", help="install the legacy local monstream runtime")
    parser.add_argument("--rollback", action="store_true", help="recover a pending deploy or restore the previous shared release")
    parser.add_argument("--resolve-pair", action="store_true", help="print JSON compatibility plan for active and .trained checkpoints")
    parser.add_argument("--trained-checkpoint", type=Path, help="trained X/Y checkpoint candidate")
    parser.add_argument("--trained-import-checkpoint", type=Path, help="trained import checkpoint candidate")
    parser.add_argument("--checkpoint-report-sha256", type=Path, help="print validation_report_sha256 of an import checkpoint")
    args = parser.parse_args(argv)
    if args.checkpoint and args.xy_checkpoint:
        parser.error("provide the X/Y checkpoint only once")
    args.checkpoint = args.xy_checkpoint or args.checkpoint or ROOT / "head.pt"
    if args.checkpoint_report_sha256 is not None:
        print(json.dumps({"sha256": checkpoint_report_sha256(args.checkpoint_report_sha256)}))
        return
    if args.resolve_pair:
        active_imp = args.import_checkpoint or DEFAULT_IMPORT_CHECKPOINT
        trained_xy = args.trained_checkpoint or (args.checkpoint.parent / ".trained" / args.checkpoint.name)
        trained_imp = args.trained_import_checkpoint or (active_imp.parent / ".trained" / active_imp.name)
        print(json.dumps(select_deploy_pair(args.checkpoint, trained_xy, active_imp, trained_imp), ensure_ascii=False))
        return
    if args.rollback:
        if args.runtime or args.dry_run or args.scorer_binary or args.import_checkpoint or args.checkpoint != ROOT / "head.pt":
            parser.error("--rollback must be used on its own")
        deploy(INSTALL, (), subprocess.DEVNULL)
        return
    if args.runtime and args.scorer_binary is not None:
        parser.error("--scorer-binary applies to the shared scorer, outside --runtime")
    if args.runtime and args.import_checkpoint is not None:
        parser.error("--import-checkpoint applies to the shared scorer, outside --runtime")
    with TemporaryDirectory(prefix="monlearner-deploy-") as temp:
        staged = Path(temp) / "monlearner-head-import.safetensors"
        if args.runtime:
            export_head(staged, "--checkpoint", str(args.checkpoint))
            deploy_runtime(staged, dry_run=args.dry_run)
            return
        import_checkpoint = args.import_checkpoint or DEFAULT_IMPORT_CHECKPOINT
        architecture = export_shared_head(args.checkpoint, import_checkpoint, staged)
        scorer_binary = args.scorer_binary.resolve() if args.scorer_binary is not None else None
        if scorer_binary is not None:
            info = binary_info(scorer_binary)
            if info.get("architecture") != architecture:
                parser.error(f"The supplied scorer binary defaults to v{info.get('architecture')}, expected v{architecture}.")
        digest = sha256(staged)
        if args.dry_run:
            if scorer_binary is not None:
                subprocess.run(
                    [scorer_binary, "--device", "cpu", "--head", staged, "--stream"],
                    stdin=subprocess.DEVNULL, check=True, timeout=30,
                )
            inputs = str(import_checkpoint) if architecture == "0.7" else f"{args.checkpoint} and {import_checkpoint}"
            print(f"Validated v{architecture} from {inputs} for {HOST}\nSHA-256 {digest}")
            return
        header = head_metadata(staged)
        expects_image_rating = "yes" if "image_rating_widths" in header else "no"
        expects_moe = "rbf" if "import_kernel" in header else (
            "calibrated" if "import_moe_platt" in header else ("stacked" if "import_moe_temperature" in header else "no")
        )
        size = str(staged.stat().st_size)
        # SSH reads the underlying descriptor, so open a fresh stream at byte zero.
        with staged.open("rb") as file:
            if scorer_binary is None:
                deploy(INSTALL, (digest, size, "", expects_image_rating, expects_moe), file)
            else:
                with scorer_binary.open("rb") as binary:
                    binary_digest = hashlib.file_digest(binary, "sha256").hexdigest()
                remote = json.loads(deploy(INSTALL, ("status",), subprocess.DEVNULL, capture=True))
                if remote.get("busy"):
                    raise RuntimeError("Another scorer release operation is running; retry later")
                check_binary_device(info, remote.get("expected_device"))
                if remote.get("binary_sha256") == binary_digest:
                    deploy(INSTALL, (digest, size, "", expects_image_rating, expects_moe), file)
                else:
                    if info.get("embedded_encoders") is False:
                        sync_encoders()
                    with TemporaryFile() as payload, scorer_binary.open("rb") as binary:
                        shutil.copyfileobj(file, payload)
                        shutil.copyfileobj(binary, payload)
                        payload.seek(0)
                        deploy(INSTALL, (digest, size, binary_digest, expects_image_rating, expects_moe), payload)


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as error:
        sys.exit(error.returncode)
