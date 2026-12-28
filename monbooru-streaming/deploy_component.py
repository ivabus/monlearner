"""Independent deployment of the monbot and monstream launchd payloads."""

import argparse
import hashlib
import os
from pathlib import Path
import shlex
import subprocess
import sys

from deploy_model import is_local_host, ssh_args

REMOTE = r'''
import fcntl, hashlib, json, os, plistlib, re, shutil, signal, subprocess, sys, tempfile, time
from pathlib import Path

component, action, expected, size = sys.argv[1:]
base = Path.home() / 'mon'
root = base / 'scorer-release'
manifest = root / 'components.json'
journal = root / 'component-pending.json'
targets = {
    'monbot': base / 'monbot/monbot',
    'monstream': base / 'monlearner-streaming/monbooru-streaming/import_danbooru.py',
}

def digest(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()

def sync(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)

def publish(path, data):
    fd, name = tempfile.mkstemp(dir=path.parent, prefix='.component-')
    with os.fdopen(fd, 'w') as file:
        try:
            json.dump(data, file, indent=2)
            file.write('\n')
            file.flush()
            os.fsync(file.fileno())
            os.replace(name, path)
            sync(path.parent)
        finally:
            Path(name).unlink(missing_ok=True)

def get_manifest():
    return json.loads(manifest.read_text()) if manifest.is_file() else {'schema': 1, 'components': {}}

def record(name, path, readiness, previous=None, *, prior_record=None):
    data = get_manifest()
    if prior_record is None:
        prior_record = data['components'].get(name, {})
    current = digest(path)
    resolved_prev = previous if previous is not None else prior_record.get('previous_sha256')
    entry = {'sha256': current, 'readiness': readiness, 'confirmed_at': int(time.time())}
    if resolved_prev and resolved_prev != current:
        entry['previous_sha256'] = resolved_prev
    data['components'][name] = entry
    publish(manifest, data)

def tail_lines(log, offset, partial):
    if not log.is_file():
        return [], offset, partial
    size = log.stat().st_size
    if size < offset:
        offset = 0
        partial = b''
    if size == offset:
        return [], offset, partial
    with log.open('rb') as file:
        file.seek(offset)
        chunk = file.read()
        offset += len(chunk)
    if not chunk:
        return [], offset, partial
    data = partial + chunk
    parts = data.split(b'\n')
    return parts[:-1], offset, parts[-1]

def launch(name, *, candidate=False):
    label = 'system/org.nixos.' + name
    def pid():
        result = subprocess.check_output(['/bin/launchctl', 'print', label], text=True, timeout=5)
        found = re.search(r'(?m)^\s*pid = (\d+)$', result)
        return int(found[1]) if found else None
    if name == 'monstream':
        plist = plistlib.loads(Path('/Library/LaunchDaemons/org.nixos.monstream.plist').read_bytes())
        log = Path(plist['StandardErrorPath'])
        offset = log.stat().st_size if log.is_file() else 0
        partial = b''
        kicked = 0
        subprocess.run(['/usr/bin/sudo', '-n', '/bin/launchctl', 'kickstart', '-k', label], check=True, timeout=15)
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            lines, offset, partial = tail_lines(log, offset, partial)
            if any(b'Monstream ready; state and scorer revision verified' in line for line in lines):
                return 'state_and_scorer_verified'
            if kicked < 2 and any(b'A previous streaming import is still running' in line for line in lines):
                kicked += 1
                time.sleep(1.5)
                subprocess.run(['/usr/bin/sudo', '-n', '/bin/launchctl', 'kickstart', '-k', label], check=True, timeout=15)
            time.sleep(0.5)
        raise RuntimeError('monstream did not open its state and confirm the scorer revision')
    old = pid()
    if old is None and candidate:
        raise RuntimeError('monbot not running; start the launchd job before deployment')
    plist = plistlib.loads(Path('/Library/LaunchDaemons/org.nixos.monbot.plist').read_bytes())
    log = Path(plist['StandardOutPath'])
    offset = log.stat().st_size if log.is_file() else 0
    partial = b''
    if old is not None:
        os.kill(old, signal.SIGTERM)
    deadline = time.monotonic() + 60
    started = False
    while time.monotonic() < deadline:
        lines, offset, partial = tail_lines(log, offset, partial)
        started |= any('Monbot запущен'.encode() in line for line in lines)
        current = pid()
        if current is not None and current != old and (started or not candidate):
            return 'telegram_polling_started' if started else 'launchd_pid_changed'
        time.sleep(0.5)
    raise RuntimeError('monbot did not restart')

def recover(saved):
    name = saved['component']
    target = targets[name]
    backup = target.with_name(saved['backup'])
    if digest(backup) != saved['sha256']:
        raise RuntimeError('rollback backup corrupted')
    if digest(target) != saved['sha256']:
        with tempfile.TemporaryDirectory(dir=target.parent) as directory:
            staged = Path(directory) / 'restore'
            os.link(backup, staged)
            staged.replace(target)
            sync(target.parent)
    record(name, target, launch(name), prior_record=saved.get('previous_record'))
    journal.unlink()
    sync(root)
    backup.unlink()

with (root / '.scorer-release.lock').open('a') as lock:
    lock_mode = fcntl.LOCK_SH if action == 'status' else fcntl.LOCK_EX
    try:
        fcntl.flock(lock, lock_mode | fcntl.LOCK_NB)
    except BlockingIOError:
        if action == 'status':
            print(json.dumps({'busy': True}))
            raise SystemExit(0)
        raise RuntimeError('another scorer or component release operation is running')
    saved = json.loads(journal.read_text()) if journal.is_file() else None
    if action == 'status':
        scorer = root / 'current'
        print(json.dumps({**get_manifest(), 'pending': saved, 'scorer': {
            'release': scorer.resolve(strict=True).name,
            'binary_sha256': digest(scorer / 'scorer'), 'head_sha256': digest(scorer / 'head.safetensors'),
            'pending': (root / 'pending').is_symlink(),
        }, 'on_disk': {name: digest(path) for name, path in targets.items()}}))
    elif action == 'recover':
        if not saved:
            raise RuntimeError('no pending component transaction')
        recover(saved)
        print('Recovered', saved['component'])
    else:
        if saved or (root / 'pending').is_symlink():
            raise RuntimeError('recover the pending deployment first')
        target = targets[component]
        old = digest(target)
        receipt = get_manifest()['components'].get(component, {})
        previous = None
        if action == 'rollback':
            expected = receipt.get('previous_sha256')
            if receipt.get('sha256') != old or not expected:
                raise RuntimeError('no previous component recorded for this artifact')
            previous = target.with_name('.deploy-backup-' + expected)
            size = previous.stat().st_size
        if old == expected:
            print(component, 'unchanged; not restarting')
            sys.exit(0)
        with tempfile.TemporaryDirectory(dir=target.parent, prefix='.deploy-') as directory:
            staged = Path(directory) / target.name
            with staged.open('wb') as file:
                if previous:
                    with previous.open('rb') as source:
                        shutil.copyfileobj(source, file)
                else:
                    shutil.copyfileobj(sys.stdin.buffer, file)
                file.flush()
                os.fsync(file.fileno())
            if staged.stat().st_size != int(size) or digest(staged) != expected:
                raise RuntimeError('transferred artifact does not match its manifest')
            if component == 'monbot':
                subprocess.run(['/usr/bin/codesign', '--verify', '--strict', staged], check=True, timeout=15)
            else:
                compile(staged.read_bytes(), str(target), 'exec')
                subprocess.run(['/usr/bin/sudo', '-n', '-l', '/bin/launchctl', 'kickstart', '-k',
                                'system/org.nixos.monstream'], check=True, timeout=5, stdout=subprocess.DEVNULL)
            staged.chmod(target.stat().st_mode & 0o777)
            backup = target.with_name('.deploy-backup-' + old)
            if not backup.exists():
                os.link(target, backup)
            if digest(backup) != old:
                raise RuntimeError('rollback backup corrupted')
            sync(target.parent)
            saved = {'component': component, 'backup': backup.name, 'sha256': old, 'candidate': expected,
                     'previous_record': receipt}
            publish(journal, saved)
            try:
                staged.replace(target)
                sync(target.parent)
                launch_result = launch(component, candidate=action == 'deploy')
                record(component, target, launch_result, previous=old)
            except (Exception, KeyboardInterrupt):
                recover(saved)
                raise
            journal.unlink()
            sync(root)
            print('Activated', component, expected)
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('status', 'deploy', 'recover', 'rollback'))
    parser.add_argument('component', nargs='?', choices=('monbot', 'monstream'))
    parser.add_argument('artifact', nargs='?', type=Path)
    args = parser.parse_args()
    if args.action == 'deploy' and not (args.component and args.artifact):
        parser.error('deploy requires component and artifact')
    if args.action == 'rollback' and (not args.component or args.artifact):
        parser.error('rollback requires a component only')
    if args.action in ('status', 'recover') and (args.component or args.artifact):
        parser.error('unexpected positional arguments')
    with (args.artifact or Path(os.devnull)).open('rb') as file:
        sha = hashlib.file_digest(file, 'sha256').hexdigest() if args.artifact else ''
        size = os.fstat(file.fileno()).st_size
        file.seek(0)
        arguments = ('-c', REMOTE, args.component or '', args.action, sha, str(size))
        if is_local_host():
            command = [sys.executable, *arguments]
        else:
            command = [*ssh_args(), shlex.join(('python3', *arguments))]
        subprocess.run(command, stdin=file, check=True, timeout=180)


if __name__ == '__main__':
    main()
