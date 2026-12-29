#!/usr/bin/env python3
"""Consistent MonLearner and Monbooru backups. No project imports required."""

import argparse
from contextlib import closing, contextmanager
import csv
from datetime import datetime, timedelta, timezone
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import plistlib
import re
import secrets
import shutil
import socket
import sqlite3
import subprocess
import sys
import tarfile
from tempfile import NamedTemporaryFile, TemporaryDirectory
import time

ROOT = Path(__file__).resolve().parents[1]
ARENA_FILES = (
    'arena-items.csv', 'arena-matches.csv', 'arena-meta.json',
    'arena-variant-groups.json', 'arena-variants.json', 'arena-validation.json',
    'arena-bootstrap.pt',
)
GALLERY_DBS = ('gallery.db', 'monbooru.db')
ARCHIVE_FORMAT = 'monlearner-backup-%Y%m%dT%H%M%S.%fZ.tar.gz'
LEGACY_ARCHIVE_FORMAT = 'monlearner-backup-%Y%m%dT%H%M%SZ.tar.gz'
UTC_FORMAT = '%Y-%m-%dT%H:%M:%SZ'
BLOCK = 1024 * 1024
SQLITE_BACKUP_TIMEOUT = 120
UINT64_MASK = (1 << 64) - 1


def now():
    return datetime.now(timezone.utc)


@contextmanager
def atomic_file(path):
    with NamedTemporaryFile(dir=path.parent, prefix='.' + path.name, delete=False) as tmp:
        try:
            os.fchmod(tmp.fileno(), 0o600)
            yield tmp
            tmp.flush()
            os.fsync(tmp.fileno())
            tmp.close()
            os.replace(tmp.name, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)


@contextmanager
def file_lock(path, mode=fcntl.LOCK_SH):
    with path.with_name(path.name + '.lock').open('a') as lock:
        fcntl.flock(lock, mode)
        yield


def random_key(image_id, seed):
    # Monbooru RandomSortKey (internal/db/db.go) uses uint64 wraparound.
    if not isinstance(image_id, int) or not isinstance(seed, int):
        return None
    x = (image_id * 0x9E3779B97F4A7C15 ^ seed * 0xBF58476D1CE4E5B9) & UINT64_MASK
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & UINT64_MASK
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & UINT64_MASK
    return (x ^ (x >> 31)) & 0x7FFFFFFFFFFFFFFF


def basename(path):
    if not isinstance(path, str):
        return None
    return path[max(path.rfind('/'), path.rfind('\\')) + 1:]


def reject_symlink(source):
    if source.is_symlink():
        raise ValueError(f'Недопустимая ссылка в данных: {source.name}')


def backup_sqlite(source, target):
    # Read-only mode also prevents a disappearing source becoming an empty database.
    reject_symlink(source)
    uri = source.resolve(strict=True).as_uri() + '?mode=ro'
    deadline = time.monotonic() + SQLITE_BACKUP_TIMEOUT

    def progress(status, remaining, total):
        if time.monotonic() >= deadline:
            raise TimeoutError(f'Превышено время копирования SQLite: {source.name}')

    with closing(sqlite3.connect(uri, uri=True, timeout=1)) as src, \
            closing(sqlite3.connect(target, timeout=1)) as dst:
        src.backup(dst, pages=256, progress=progress)


def gallery_databases(args):
    if args.monbooru_db:
        return [path.expanduser() for path in args.monbooru_db]
    config = args.monbooru_toml
    if config is None:
        config = next((p for p in (args.root / 'monbooru.toml', Path.home() / 'monbooru.toml')
                       if p.is_file()), None)
    override = os.environ.get('MONBOORU_PATHS_DATA_PATH')
    settings = {}
    if config is not None:
        try:
            import tomllib
        except ImportError:
            raise ValueError('Для monbooru.toml нужен Python 3.11+ или явные --monbooru-db') from None
        config = config.expanduser()
        with config.open('rb') as stream:
            settings = tomllib.load(stream)
    if override:
        data = Path(override).expanduser().absolute()
    elif config is not None:
        data = config.parent / Path(settings.get('paths', {}).get('data_path', 'data')).expanduser()
    else:
        return []
    # Only inspect the configured data directory. gallery_path contains originals.
    names = [entry['name'] for entry in settings.get('galleries', [])]
    if not names:
        names = [p.name for p in sorted(data.iterdir()) if any((p / db).is_file() for db in GALLERY_DBS)]
    if not names:
        raise ValueError(f'В {data} не найдены базы галерей')
    paths = []
    for name in names:
        if not name or Path(name).name != name or name == '..':
            raise ValueError('Недопустимое имя галереи')
        found = [data / name / db for db in GALLERY_DBS if (data / name / db).is_file()]
        if not found:
            raise ValueError(f'Не найдена база галереи {name}')
        paths.extend(found)
    return paths


def csv_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.reader(stream, strict=True)
        header = next(reader, None)
        if header is None and path.name == 'arena-matches.csv':
            return 0  # An empty match journal is valid in arena_data.py.
        if not header:
            raise ValueError(f'{path.name} без заголовка')
        rows = 0
        for row in reader:
            if len(row) != len(header):
                raise ValueError(f'{path.name}, строка {reader.line_num} неверной длины')
            rows += 1
        return rows


def file_info(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(BLOCK), b''):
            digest.update(chunk)
    info = {'sha256': digest.hexdigest(), 'size_bytes': path.stat().st_size}
    if path.suffix == '.csv':
        info['rows'] = csv_rows(path)
    return info


def copy_state(source, target):
    reject_symlink(source)
    # Do not follow a link swapped in between the check and open.
    with open(source, 'rb', opener=lambda path, flags: os.open(path, flags | os.O_NOFOLLOW)) as src, \
            target.open('xb') as dst:
        shutil.copyfileobj(src, dst, BLOCK)


def stage_snapshot(args, stage):
    data = args.data_dir
    root_ratings = args.root / 'ratings.csv'
    ratings = args.ratings
    if ratings is None:
        candidates = (args.root.parent / 'monscorer/ratings.csv', data / 'ratings.csv')
        ratings = next((p for p in candidates if p.is_file()), root_ratings)
    with file_lock(ratings):
        copy_state(ratings, stage / 'ratings.csv')
    if root_ratings.is_file() and not root_ratings.samefile(ratings):
        (stage / 'root').mkdir()
        with file_lock(root_ratings):
            copy_state(root_ratings, stage / 'root/ratings.csv')

    # Match arena_data.py and the web writer. Release before hashing or SQLite I/O.
    with file_lock(data / 'arena'):
        for name in ARENA_FILES:
            source = data / name
            reject_symlink(source)
            if source.is_file():
                with file_lock(source):
                    copy_state(source, stage / name)
    for source in (args.root / 'head.pt', data / 'import-model.pt', data / 'sfw.json'):
        reject_symlink(source)
        if source.is_file():
            copy_state(source, stage / source.name)

    backup_sqlite(data / 'dataset.sqlite3', stage / 'dataset.sqlite3')
    # A move from streaming to default can then appear twice, but never disappear.
    galleries = dict.fromkeys(gallery_databases(args))
    for source in sorted(galleries, key=lambda p: p.parent.name != 'streaming'):
        source = source.absolute()
        if source.name not in GALLERY_DBS or source.parent.name in ('', '..'):
            raise ValueError('Ожидается путь к gallery.db или monbooru.db')
        target = stage / 'monbooru' / source.parent.name / source.name
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            raise ValueError(f'Повторяется имя галереи {source.parent.name}')
        backup_sqlite(source, target)

    files = {str(p.relative_to(stage)): file_info(p) for p in sorted(stage.rglob('*')) if p.is_file()}
    manifest = {'created_at': now().strftime(UTC_FORMAT), 'files': files}
    (stage / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    return manifest


def archive_timestamp(name):
    for fmt in (ARCHIVE_FORMAT, LEGACY_ARCHIVE_FORMAT):
        try:
            timestamp = datetime.strptime(name, fmt)
        except ValueError:
            continue
        if timestamp.strftime(fmt) == name:
            return timestamp
    return None


def archives(dest):
    entries = []
    for path in dest.glob('monlearner-backup-*.tar.gz'):
        if path.is_symlink() or not path.is_file():
            continue
        if timestamp := archive_timestamp(path.name):
            entries.append((path, timestamp))
    yield from sorted(entries, key=lambda entry: entry[1], reverse=True)


def prune_archives(dest, keep_daily, keep_weekly, keep_monthly, *, protected=None):
    limits = keep_daily, keep_weekly, keep_monthly
    if min(limits) < 0 or not any(limits):
        raise ValueError('Нужно оставить хотя бы одну копию')
    buckets = [set() for _ in limits]
    for path, timestamp in archives(dest):
        periods = timestamp.date(), timestamp.isocalendar()[:2], (timestamp.year, timestamp.month)
        keep = False
        for seen, period, limit in zip(buckets, periods, limits):
            if len(seen) < limit and period not in seen:
                seen.add(period)
                keep = True
        if not keep and path != protected:
            path.unlink()


def write_archive(dest, stage):
    dest.mkdir(parents=True, exist_ok=True, mode=0o700)
    if dest.is_symlink():
        raise ValueError('Каталог архивов не должен быть символической ссылкой')
    if (dest.stat().st_mode & 0o777) != 0o700:
        # Never change permissions of an unrelated directory supplied by mistake.
        if any(not p.name.startswith('monlearner-backup-') for p in dest.iterdir()):
            raise ValueError('Для архивов нужен отдельный каталог с правами 0700')
        dest.chmod(0o700)
    timestamp = now()
    with NamedTemporaryFile(dir=dest, prefix='.monlearner-backup-') as output:
        with tarfile.open(fileobj=output, mode='w:gz', compresslevel=3) as archive:
            for file in sorted(stage.rglob('*')):
                if file.is_file():
                    archive.add(file, arcname=str(file.relative_to(stage)), recursive=False)
        output.flush()
        os.fsync(output.fileno())
        # Publish the completed file atomically, without replacing an earlier backup.
        while True:
            path = dest / timestamp.strftime(ARCHIVE_FORMAT)
            if not path.with_name(path.name + '.corrupt').exists():
                try:
                    os.link(output.name, path)
                    return path
                except FileExistsError:
                    pass
            timestamp += timedelta(microseconds=1)


def extract_archive(path, stage):
    # Do not let tar links, absolute paths or duplicate members escape/overwrite files.
    with gzip.open(path, 'rb') as stream, tarfile.open(fileobj=stream, mode='r|') as archive:
        for member in archive:
            name = Path(member.name)
            if not member.isfile() or name.is_absolute() or '..' in name.parts:
                raise ValueError('Недопустимый элемент архива')
            target = stage / name
            target.parent.mkdir(exist_ok=True, parents=True)
            with archive.extractfile(member) as source, target.open('xb') as output:
                shutil.copyfileobj(source, output, BLOCK)
        # tar stops at its end marker, before gzip checks the CRC and length.
        while stream.read(BLOCK):
            pass


def verify_snapshot(stage):
    paths = {}
    for path in stage.rglob('*'):
        if path.is_symlink() or not (path.is_dir() or path.is_file()):
            raise ValueError('Недопустимый файл в копии')
        if path.is_file():
            paths[str(path.relative_to(stage))] = path
    if 'manifest.json' not in paths:
        raise ValueError('В копии нет manifest.json')
    manifest = json.loads(paths.pop('manifest.json').read_text(encoding='utf-8'))
    datetime.strptime(manifest['created_at'], UTC_FORMAT)
    files = manifest['files']
    if not {'ratings.csv', 'dataset.sqlite3'} <= paths.keys() or paths.keys() != files.keys():
        raise ValueError('Состав копии не совпадает с манифестом')
    for name, path in paths.items():
        expected = files[name]
        if path.suffix == '.csv' and (type(expected.get('rows')) is not int or expected['rows'] < 0):
            raise ValueError(f'Недопустимое число строк {name}')
        if file_info(path) != expected:
            raise ValueError(f'Не совпадают SHA-256, размер или число строк {name}')
        if path.suffix in ('.sqlite3', '.db'):
            with closing(sqlite3.connect(path.as_uri() + '?mode=ro&immutable=1', uri=True)) as db:
                db.create_function('random_key', 2, random_key, deterministic=True)
                db.create_function('basename', 1, basename, deterministic=True)
                if db.execute('PRAGMA integrity_check').fetchall() != [('ok',)]:
                    raise ValueError(f'Ошибка integrity_check для {name}')
    return manifest


def restic(args, *command, cwd=None):
    if not args.restic_repo:
        raise ValueError('Укажите --restic-repo или RESTIC_REPOSITORY')
    env = dict(os.environ, RESTIC_REPOSITORY=args.restic_repo)
    # The backup command runs inside the temporary snapshot.
    if args.restic_password_file:
        env['RESTIC_PASSWORD_FILE'] = str(args.restic_password_file)
    result = subprocess.run(
        ['restic', *command], cwd=cwd, env=env, stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
    )
    if result.returncode:
        # Remote errors may echo credentials or the password command.
        raise RuntimeError(f'restic {command[0]} завершился с кодом {result.returncode}')
    return result.stdout


def restic_backup(args, stage, host, run_tag):
    output = restic(args, 'backup', '--json', '--host', host, '--tag', 'monlearner',
                    '--tag', run_tag, '--group-by', 'host', '.', cwd=stage)
    for line in reversed(output.splitlines()):
        record = json.loads(line)
        if record.get('message_type') == 'summary' and record.get('snapshot_id'):
            return record['snapshot_id']
    raise RuntimeError('restic не вернул идентификатор снимка')


def restore_snapshot(args, stage, snapshot, host):
    if args.backend == 'archive':
        if 'snapshot_id' in snapshot:
            if not archive_timestamp(snapshot['snapshot_id']):
                raise ValueError('Недопустимое имя архива')
            path = args.dest / snapshot['snapshot_id']
            reject_symlink(path)
        else:
            latest = next(archives(args.dest), None)
            if latest is None:
                raise ValueError('Нет архивов для проверки')
            path, _ = latest
        extract_archive(path, stage)
        snapshot.update(snapshot_id=path.name, size_bytes=path.stat().st_size)
    else:
        if 'snapshot_id' not in snapshot:
            latest = restic(args, 'snapshots', '--json', '--host', host, '--tag', 'monlearner', 'latest')
            candidates = json.loads(latest)
            if not candidates:
                raise ValueError('Нет снимков restic для проверки')
            snapshot['snapshot_id'] = candidates[0]['id']
        if not re.fullmatch(r'[0-9a-f]{8,64}', snapshot['snapshot_id']):
            raise ValueError('Недопустимый идентификатор снимка restic')
        restic(args, 'restore', snapshot['snapshot_id'], '--target', str(stage))
    return verify_snapshot(stage)


def load_status(path):
    status = {
        'ok': False, 'last_backup_ok': None, 'last_backup_error': None,
        'last_backup_at': None, 'last_verified_at': None, 'verify_ok': None,
        'backend': None, 'target': None, 'snapshot_id': None, 'size_bytes': 0,
        'items_backed_up': [], 'error': None,
    }
    try:
        stored = json.loads(path.read_text(encoding='utf-8'))
    except (FileNotFoundError, ValueError):
        return status
    if isinstance(stored, dict):
        status.update({key: stored[key] for key in status if key in stored})
        if 'last_backup_ok' not in stored and status['verify_ok'] is not False:
            status['last_backup_ok'] = status['ok']
        if status['last_backup_ok'] is False and 'last_backup_error' not in stored:
            status['last_backup_error'] = status['error']
    return status


def weekly_due(status):
    if status['verify_ok'] is False or not status['last_verified_at']:
        return True
    verified = datetime.strptime(status['last_verified_at'], UTC_FORMAT).date()
    return (now().date() - verified).days >= 7


def perform(args, status):
    verify = args.action == 'verify' or args.verify or (args.verify_weekly and weekly_due(status))
    # Only the timestamp carries a successful verification across skipped runs.
    status['verify_ok'] = None
    target = str(args.dest) if args.backend == 'archive' else args.restic_repo
    # Strip URL credentials and query parameters from public health data.
    safe_target = re.sub(r'://[^/]*@', '://', target or '').split('?', 1)[0]
    limits = args.keep_daily, args.keep_weekly, args.keep_monthly
    snapshot = {}
    if (args.action == 'verify' and status['snapshot_id'] and
            (status['backend'], status['target']) == (args.backend, safe_target)):
        snapshot['snapshot_id'] = status['snapshot_id']
    if not status['snapshot_id']:
        status.update(backend=args.backend, target=safe_target)
    manifest = None
    host = socket.gethostname() if args.backend == 'restic' else None
    if args.action == 'run':
        if min(limits) < 0 or not any(limits):
            raise ValueError('Нужно оставить хотя бы одну копию')
        with TemporaryDirectory(prefix='monlearner-backup-') as tmp:
            stage = Path(tmp)
            manifest = stage_snapshot(args, stage)
            if args.backend == 'archive':
                path = write_archive(args.dest, stage)
                snapshot.update(snapshot_id=path.name, size_bytes=path.stat().st_size)
            else:
                run_tag = 'monlearner-run-' + secrets.token_hex(12)
                snapshot['snapshot_id'] = restic_backup(args, stage, host, run_tag)

    if verify:
        try:
            with TemporaryDirectory(prefix='monlearner-verify-') as tmp:
                verified = restore_snapshot(args, Path(tmp), snapshot, host)
                if manifest is not None and verified != manifest:
                    raise ValueError('Восстановлен другой снимок')
                manifest = verified
                snapshot['last_verified_at'] = now().strftime(UTC_FORMAT)
        except Exception:
            status['verify_ok'] = False
            if args.action == 'run' and args.backend == 'archive':
                path.rename(path.with_name(path.name + '.corrupt'))
            raise
        status['verify_ok'] = True

    # If verification failed, keep the previous recovery points.
    if args.action == 'run':
        if args.backend == 'archive':
            prune_archives(args.dest, *limits, protected=path)
        else:
            # Keep this run even if a future-dated snapshot wins every time bucket.
            # Group by host only so previous run tags expire under the normal policy.
            restic(args, 'forget', '--host', host, '--tag', 'monlearner', '--group-by', 'host',
                   '--keep-tag', run_tag,
                   '--keep-daily', str(args.keep_daily), '--keep-weekly', str(args.keep_weekly),
                   '--keep-monthly', str(args.keep_monthly), '--prune')
        status.update(last_backup_ok=True, last_backup_error=None)

    # Publish successful timestamps only after all steps, including retention.
    if args.backend == 'restic':
        snapshot['size_bytes'] = sum(info['size_bytes'] for info in manifest['files'].values())
    status.update(snapshot, backend=args.backend, target=safe_target,
                  ok=status['last_backup_ok'] is not False, error=status['last_backup_error'],
                  last_backup_at=manifest['created_at'],
                  items_backed_up=list(manifest['files']))


def launchd(args):
    command = [sys.executable, str(Path(__file__).resolve()), 'run', '--verify-weekly',
               '--root', str(args.root), '--data-dir', str(args.data_dir),
               '--backend', args.backend, '--dest', str(args.dest),
               '--keep-daily', str(args.keep_daily), '--keep-weekly', str(args.keep_weekly),
               '--keep-monthly', str(args.keep_monthly)]
    environment = {'PATH': '/run/current-system/sw/bin:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin'}
    if args.ratings:
        command.extend(['--ratings', str(args.ratings)])
    if override := os.environ.get('MONBOORU_PATHS_DATA_PATH'):
        environment['MONBOORU_PATHS_DATA_PATH'] = str(Path(override).expanduser().absolute())
    if args.restic_password_file:
        environment['RESTIC_PASSWORD_FILE'] = str(args.restic_password_file)
    if args.monbooru_toml:
        command.extend(['--monbooru-toml', str(args.monbooru_toml.expanduser().absolute())])
    for path in args.monbooru_db:
        command.extend(['--monbooru-db', str(path.expanduser().absolute())])
    if args.restic_repo and args.backend != 'archive':
        if re.search(r'://[^/]*@|\?', args.restic_repo):
            raise ValueError('Для launchd задайте реквизиты отдельно от адреса restic')
        command.extend(['--restic-repo', args.restic_repo])
    return plistlib.dumps({
        'Label': 'dev.ivabus.monlearner-backup',
        'WorkingDirectory': str(args.root),
        'ProgramArguments': command,
        'EnvironmentVariables': environment,
        'StartCalendarInterval': {'Hour': 3, 'Minute': 0},
        'ProcessType': 'Background',
        'Umask': 0o077,
    }).decode()


def add_arguments(parser):
    parser.add_argument('action', choices=('run', 'verify', 'status', 'print-launchd'))
    parser.add_argument('--root', type=Path, default=ROOT, help='корень MonLearner')
    parser.add_argument('--data-dir', type=Path, help='каталог состояния (по умолчанию .monlearner)')
    parser.add_argument('--ratings', type=Path, help='путь к ratings.csv')
    gallery = parser.add_mutually_exclusive_group()
    gallery.add_argument('--monbooru-db', action='append', type=Path, default=[],
                         help='gallery.db или monbooru.db, можно повторять')
    gallery.add_argument('--monbooru-toml', type=Path, help='по умолчанию monbooru.toml проекта или домашнего каталога')
    parser.add_argument('--backend', choices=('auto', 'archive', 'restic'), default='auto')
    parser.add_argument('--dest', type=Path, help='каталог архивов (по умолчанию .monlearner/backups)')
    parser.add_argument('--restic-repo', default=os.environ.get('RESTIC_REPOSITORY'))
    parser.add_argument('--restic-password-file', type=Path, default=os.environ.get('RESTIC_PASSWORD_FILE') or None)
    parser.add_argument('--keep-daily', type=int, default=7)
    parser.add_argument('--keep-weekly', type=int, default=4)
    parser.add_argument('--keep-monthly', type=int, default=6)
    parser.add_argument('--verify', action='store_true', help='проверить восстановление сразу после создания копии')
    parser.add_argument('--verify-weekly', action='store_true', help='проверять при первом запуске и раз в семь дней')
    parser.add_argument('--json', action='store_true', help='вывести только JSON')


def execute(args):
    args.root = args.root.expanduser().absolute()
    args.data_dir = (args.data_dir or args.root / '.monlearner').expanduser().absolute()
    args.dest = (args.dest or args.data_dir / 'backups').expanduser().absolute()
    if args.ratings:
        args.ratings = args.ratings.expanduser().absolute()
    if args.restic_password_file:
        args.restic_password_file = args.restic_password_file.expanduser().absolute()
    status_file = args.data_dir / 'backup-status.json'
    if args.restic_repo and ':' not in args.restic_repo:
        args.restic_repo = str(Path(args.restic_repo).expanduser().absolute())
    if args.action == 'print-launchd':
        print(launchd(args), end='')
        return 0
    if args.action == 'status':
        status = load_status(status_file)
        if not args.json:
            print(f"Последняя копия — {status['last_backup_at'] or 'нет'}, "
                  f"последняя успешная проверка — {status['last_verified_at'] or 'нет'}")
            if status['error']:
                print(f"Ошибка — {status['error']}")
    else:
        if args.backend == 'auto':
            args.backend = 'restic' if args.restic_repo and shutil.which('restic') else 'archive'
        args.data_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        with file_lock(args.data_dir / 'backup', fcntl.LOCK_EX):
            status = load_status(status_file)
            try:
                perform(args, status)
            except Exception as error:
                status.update(ok=False, error=(str(error) or type(error).__name__)[:300])
                if args.action == 'run':
                    status.update(last_backup_ok=False, last_backup_error=status['error'])
            with atomic_file(status_file) as output:
                output.write(json.dumps(status, ensure_ascii=False, indent=2).encode())
    print(json.dumps(status, ensure_ascii=False, indent=None if args.json else 2))
    if args.action == 'verify':
        return int(status['verify_ok'] is not True)
    return int(args.action != 'status' and not status['ok'])


def main(argv=None):
    parser = argparse.ArgumentParser(description='Резервные копии MonLearner и баз галерей')
    add_arguments(parser)
    try:
        return execute(parser.parse_args(argv))
    except (OSError, ValueError) as error:
        print(f'Ошибка: {error}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
