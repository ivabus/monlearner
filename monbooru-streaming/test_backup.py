from contextlib import closing, redirect_stderr, redirect_stdout
from datetime import datetime, timedelta, timezone
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import plistlib
import shlex
import shutil
import sqlite3
import stat
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import backup
import monctl


STATUS_FIELDS = {
    'ok', 'last_backup_at', 'last_verified_at', 'verify_ok', 'backend', 'target',
    'snapshot_id', 'size_bytes', 'items_backed_up', 'error', 'last_backup_ok', 'last_backup_error',
}
SCHEMA = backup.ROOT / 'monbooru/internal/db/schema.sql'


class BackupTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())) / 'monlearner'
        self.root.mkdir()
        self.enterContext(patch.dict(os.environ, MONBOORU_PATHS_DATA_PATH='', RESTIC_PASSWORD_FILE='',
                                     RESTIC_REPOSITORY=''))
        self.enterContext(patch.object(Path, 'home', return_value=self.root))
        self.data = self.root / '.monlearner'
        self.data.mkdir()
        self.ratings = self.data / 'ratings.csv'
        self.ratings.write_text('md5,comment\na,"one\ntwo"\nb,three\n')
        self.dataset = self.data / 'dataset.sqlite3'
        self.create_database(self.dataset, 'review')
        self.dest = self.data / 'backups'
        self.status = self.data / 'backup-status.json'

    def create_database(self, path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(path)) as db:
            db.execute('CREATE TABLE records (id INTEGER PRIMARY KEY, value TEXT NOT NULL)')
            db.execute('INSERT INTO records (value) VALUES (?)', (value,))
            db.commit()

    def assert_database(self, path, expected_rows):
        with closing(sqlite3.connect(path)) as db:
            self.assertEqual(db.execute('PRAGMA integrity_check').fetchall(), [('ok',)])
            self.assertEqual(db.execute('SELECT id, value FROM records ORDER BY id').fetchall(), expected_rows)

    def invoke(self, subcommand, *args, succeeds=True):
        argv = [subcommand, '--root', str(self.root), *map(str, args)]
        if '--backend' not in argv:
            argv.extend(['--backend', 'archive'])
        with redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()) as err:
            code = backup.main(argv)
        self.assertEqual(code == 0, succeeds, err.getvalue() or out.getvalue())
        return out.getvalue()

    def archive(self):
        archives = list(self.dest.glob('monlearner-backup-*.tar.gz'))
        self.assertEqual(len(archives), 1)
        self.assertRegex(archives[0].name, r'^monlearner-backup-\d{8}T\d{6}\.\d{6}Z\.tar\.gz$')
        return archives[0]

    def read_status(self):
        stored = json.loads(self.status.read_bytes())
        self.assertEqual(set(stored), STATUS_FIELDS)
        return stored

    def assert_utc_timestamp(self, value):
        self.assertIsInstance(value, str)
        self.assertEqual(datetime.fromisoformat(value).utcoffset(), timedelta())

    @unittest.skipUnless(SCHEMA.is_file(), 'Не инициализирован submodule monbooru')
    def test_real_monbooru_expression_indexes_survive_backup_and_verify(self):
        gallery = self.root / 'default/gallery.db'
        gallery.parent.mkdir()
        # Build the indexes independently of the verification functions.
        keys = {1: 4421172779433477103, 2: 1275800575235409919}
        paths = {r'C:\Album/mixed\Cat.JPG': 'Cat.JPG', '/dir/sub/Dog.png': 'Dog.png'}
        with closing(sqlite3.connect(gallery)) as db:
            db.create_function('random_key', 2, lambda i, seed: keys[i] if seed == 42 else None,
                               deterministic=True)
            db.create_function('basename', 1, paths.get, deterministic=True)
            db.executescript(SCHEMA.read_text(encoding='utf-8'))
            # Monbooru adds this generated column and index in internal/db/bootstrap.go.
            db.executescript("""
                ALTER TABLE images ADD COLUMN basename_lower TEXT GENERATED ALWAYS AS
                    (lower(basename(canonical_path))) VIRTUAL;
                CREATE INDEX idx_images_basename_lower_visible ON images(basename_lower)
                    WHERE is_missing = 0 AND basename_lower != '';
            """)
            for i, path in enumerate(paths, 1):
                db.execute('INSERT INTO images(id, sha256, canonical_path, file_type, file_size) '
                           'VALUES (?, ?, ?, ?, ?)', (i, f'{i:064x}', path, 'image', 123))
            db.commit()
        self.invoke('run', '--monbooru-db', gallery, '--verify')
        self.invoke('verify')
        status = self.read_status()
        self.assertTrue(status['verify_ok'])
        self.assertIn('monbooru/default/gallery.db', status['items_backed_up'])

    def test_monbooru_function_types_and_unsigned_wraparound(self):
        self.assertEqual(backup.random_key(-1, -42), 6410661714892906430)
        self.assertEqual(backup.random_key(2**63 - 1, -(2**63)), 3703370420611038912)
        self.assertIsNone(backup.random_key(None, 42))
        self.assertIsNone(backup.random_key(1, 42.0))
        self.assertIsNone(backup.basename(b'file'))
        self.assertEqual(backup.basename('dir/'), '')
        self.assertEqual(backup.basename('file'), 'file')

    def test_busy_sqlite_backup_times_out_and_closes_connections(self):
        target = self.root / 'locked.sqlite3'
        connections = []
        connect = sqlite3.connect

        def capture(*args, **kwargs):
            db = connect(*args, **kwargs)
            connections.append(db)
            return db

        with closing(connect(self.dataset)) as writer:
            writer.execute('BEGIN EXCLUSIVE')
            with (
                patch.object(sqlite3, 'connect', side_effect=capture),
                patch.object(backup, 'SQLITE_BACKUP_TIMEOUT', 0),
                self.assertRaises(TimeoutError),
            ):
                backup.backup_sqlite(self.dataset, target)
        self.assertEqual(len(connections), 2)
        for connection in connections:
            with self.assertRaises(sqlite3.ProgrammingError):
                connection.execute('SELECT 1')

    def test_sqlite_backup_includes_checkpoint_and_committed_wal(self):
        target = self.root / 'snapshot.sqlite3'
        with closing(sqlite3.connect(self.dataset)) as writer:
            self.assertEqual(writer.execute('PRAGMA journal_mode = WAL').fetchone(), ('wal',))
            writer.execute('PRAGMA wal_autocheckpoint = 0')
            writer.execute("UPDATE records SET value = 'checkpointed' WHERE id = 1")
            writer.commit()
            self.assertEqual(writer.execute('PRAGMA wal_checkpoint(TRUNCATE)').fetchone(), (0, 0, 0))
            writer.execute("INSERT INTO records (value) VALUES ('committed WAL')")
            writer.commit()
            wal = self.dataset.with_name(self.dataset.name + '-wal')
            self.assertGreater(wal.stat().st_size, 0)
            writer.execute("UPDATE records SET value = 'uncommitted edit' WHERE id = 1")
            writer.execute("INSERT INTO records (value) VALUES ('uncommitted insert')")
            self.assertTrue(writer.in_transaction)

            backup.backup_sqlite(self.dataset, target)

            self.assertTrue(writer.in_transaction)
            self.assert_database(target, [(1, 'checkpointed'), (2, 'committed WAL')])

    def test_holds_shared_arena_and_file_locks_while_copying(self):
        (self.data / 'arena-items.csv').write_text('md5,score\na,1\n')
        (self.data / 'arena-meta.json').write_text('{"matches": 1}\n')
        locks = {
            'ratings.csv': ['ratings.csv.lock'],
            'arena-items.csv': ['arena.lock', 'arena-items.csv.lock'],
            'arena-meta.json': ['arena.lock', 'arena-meta.json.lock'],
        }
        for name in {name for file_locks in locks.values() for name in file_locks}:
            (self.data / name).touch()
        copied = []
        copyfile = backup.copy_state

        def copy_with_probes(source, target, **kwargs):
            source = Path(source)
            if source.parent == self.data and source.name in locks:
                copied.append(source.name)
                for name in locks[source.name]:
                    with (self.data / name).open('rb') as probe:
                        fcntl.flock(probe, fcntl.LOCK_SH | fcntl.LOCK_NB)
                    with (self.data / name).open('rb') as probe, self.assertRaises(BlockingIOError):
                        fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return copyfile(source, target, **kwargs)

        with patch.object(backup, 'copy_state', side_effect=copy_with_probes):
            self.invoke('run')
        self.assertCountEqual(copied, locks.keys())
        with (self.data / 'arena.lock').open('rb') as probe:
            fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def test_archive_has_verified_manifest_and_private_permissions(self):
        (self.data / 'arena-items.csv').write_text('md5,score\na,1\n')
        (self.data / 'arena-matches.csv').write_text('left,right,winner\na,b,left\n')
        for name in ('arena-meta.json', 'arena-variant-groups.json', 'arena-variants.json', 'arena-validation.json'):
            (self.data / name).write_text('{}\n')
        (self.root / 'head.pt').write_bytes(b'xy model')
        (self.data / 'import-model.pt').write_bytes(b'import model')
        (self.data / 'arena-bootstrap.pt').write_bytes(b'bootstrap')
        (self.data / 'sfw.json').write_text('{}')
        default = self.root / 'galleries/default/gallery.db'
        streaming = self.root / 'galleries/streaming/gallery.db'
        self.create_database(default, 'default gallery')
        self.create_database(streaming, 'streaming gallery')
        for extra in (
            self.root / 'api.token', self.data / 'api.token', self.data / 'monembeddb',
            self.data / 'arena.lock', self.data / 'ratings.csv.lock',
            self.data / 'arena-unknown.json', self.data / 'personal-notes.csv',
            default.parent / 'image.jpg',
        ):
            extra.write_text('excluded')

        self.invoke('run', '--verify', '--monbooru-db', default, '--monbooru-db', streaming)
        path = self.archive()
        self.assertEqual(stat.S_IMODE(self.dest.stat().st_mode), 0o700)
        self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
        self.assertEqual(stat.S_IMODE(self.status.stat().st_mode), 0o600)
        csv_counts = {'ratings.csv': 2, 'arena-items.csv': 1, 'arena-matches.csv': 1}
        db_contents = {
            'dataset.sqlite3': [(1, 'review')],
            'monbooru/default/gallery.db': [(1, 'default gallery')],
            'monbooru/streaming/gallery.db': [(1, 'streaming gallery')],
        }
        expected = set(csv_counts) | set(db_contents) | {
            'arena-meta.json', 'arena-variant-groups.json', 'arena-variants.json',
            'arena-validation.json', 'head.pt', 'import-model.pt', 'arena-bootstrap.pt', 'sfw.json',
        }
        with tarfile.open(path, 'r:gz') as archive:
            files = [member.name for member in archive.getmembers() if member.isfile()]
            self.assertCountEqual(files, expected | {'manifest.json'})
            manifest = json.load(archive.extractfile('manifest.json'))
            self.assertEqual(set(manifest), {'created_at', 'files'})
            self.assert_utc_timestamp(manifest['created_at'])
            self.assertEqual(set(manifest['files']), expected)
            for name in expected:
                with self.subTest(name=name):
                    payload = archive.extractfile(name).read()
                    metadata = {'sha256': hashlib.sha256(payload).hexdigest(), 'size_bytes': len(payload)}
                    if name in csv_counts:
                        metadata['rows'] = csv_counts[name]
                        self.assertEqual(payload, (self.data / name).read_bytes())
                    self.assertEqual(manifest['files'][name], metadata)
                    if name in db_contents:
                        snapshot = self.root / 'restore.sqlite3'
                        snapshot.write_bytes(payload)
                        self.assert_database(snapshot, db_contents[name])

        status = self.read_status()
        self.assertIs(status['ok'], True)
        self.assertIs(status['verify_ok'], True)
        self.assert_utc_timestamp(status['last_backup_at'])
        self.assert_utc_timestamp(status['last_verified_at'])
        self.assertEqual(status['backend'], 'archive')
        self.assertTrue(status['target'])
        self.assertTrue(status['snapshot_id'])
        self.assertEqual(status['size_bytes'], path.stat().st_size)
        self.assertCountEqual(status['items_backed_up'], expected)
        self.assertIsNone(status['error'])
        self.assertEqual(json.loads(self.invoke('status', '--json')), status)

    def test_reads_named_monbooru_gallery_from_toml(self):
        self.create_database(self.root / 'stores/default/monbooru.db', 'configured gallery')
        self.create_database(self.root / 'stores/old/gallery.db', 'archived gallery')
        self.create_database(self.root / 'originals/gallery.db', 'unrelated db')
        config = self.root / 'monbooru.toml'
        config.write_text('[paths]\ndata_path = "stores"\n'
                          '[[galleries]]\nname = "default"\ngallery_path = "originals"\n')

        self.invoke('run', '--verify')

        with tarfile.open(self.archive(), 'r:gz') as archive:
            dbs = [member.name for member in archive.getmembers() if member.name.startswith('monbooru/')
                   and member.isfile()]
            self.assertEqual(len(dbs), 1)
            self.assertEqual(dbs[0], 'monbooru/default/monbooru.db')
            restored = self.root / 'configured.sqlite3'
            restored.write_bytes(archive.extractfile(dbs[0]).read())
            self.assert_database(restored, [(1, 'configured gallery')])

    def test_gallery_env_override_and_streaming_first_with_and_without_toml(self):
        stores = self.root / 'stores'
        default = stores / 'default/gallery.db'
        streaming = stores / 'streaming/gallery.db'
        self.create_database(default, 'default')
        self.create_database(streaming, 'streaming')
        config = self.root / 'monbooru.toml'
        config.write_text('[paths]\ndata_path = "unused"\n[[galleries]]\nname = "default"\n'
                          '[[galleries]]\nname = "streaming"\n')
        with (
            patch.dict(os.environ, MONBOORU_PATHS_DATA_PATH=str(stores)),
            patch.object(backup, 'backup_sqlite', wraps=backup.backup_sqlite) as copy,
        ):
            for mode in ('toml', 'env', 'explicit'):
                with self.subTest(mode=mode):
                    if mode == 'env':
                        config.unlink()
                    flags = ['--monbooru-db', default, '--monbooru-db', streaming] if mode == 'explicit' else []
                    self.invoke('run', '--verify', *flags)
                    self.assertEqual([call.args[0] for call in copy.call_args_list],
                                     [self.dataset, streaming, default])
                    copy.reset_mock()

    def test_ratings_follow_web_store_unless_explicit(self):
        sibling = self.root.parent / 'monscorer/ratings.csv'
        sibling.parent.mkdir()
        sibling.write_text('md5,comment\nc,web\n')
        custom = self.root / 'custom.csv'
        custom.write_text('md5,comment\nd,custom\n')
        for source, flags in ((sibling, []), (custom, ['--ratings', custom])):
            self.invoke('run', '--verify', *flags)
            with tarfile.open(self.dest / self.read_status()['snapshot_id']) as archive:
                self.assertEqual(archive.extractfile('ratings.csv').read(), source.read_bytes())
        self.invoke('run', '--ratings', self.root / 'missing.csv', succeeds=False)

    def test_launchd_runs_daily_with_weekly_verification(self):
        launchd = plistlib.loads(self.invoke('print-launchd').encode())
        self.assertEqual(launchd['Label'], 'dev.ivabus.monlearner-backup')
        self.assertEqual(launchd['StartCalendarInterval'], {'Hour': 3, 'Minute': 0})
        command = launchd['ProgramArguments']
        self.assertIn('run', command)
        self.assertIn('--verify-weekly', command)
        self.assertFalse(self.dest.exists())

    def test_launchd_passes_absolute_password_file_and_paths_without_password(self):
        with patch.dict(os.environ, RESTIC_PASSWORD='secret-value', RESTIC_PASSWORD_FILE='env-file',
                        MONBOORU_PATHS_DATA_PATH='stores'):
            for flags, expected in (([], 'env-file'), (['--restic-password-file', 'cli-file'], 'cli-file')):
                output = self.invoke('print-launchd', '--backend', 'restic', '--ratings', 'custom.csv', *flags)
                self.assertNotIn('secret-value', output)
                plist = plistlib.loads(output.encode())
                env = plist['EnvironmentVariables']
                self.assertEqual(env['RESTIC_PASSWORD_FILE'], str(Path(expected).absolute()))
                self.assertEqual(env['MONBOORU_PATHS_DATA_PATH'], str(Path('stores').absolute()))
                self.assertNotIn('RESTIC_PASSWORD', env)
                command = plist['ProgramArguments']
                self.assertEqual(command[command.index('--ratings') + 1], str(Path('custom.csv').absolute()))

    def test_verify_ok_reports_only_the_current_run(self):
        start = datetime(2026, 12, 12, tzinfo=timezone.utc)
        with patch.object(backup, 'now') as clock:
            clock.return_value = start
            self.invoke('run')
            self.assertIsNone(self.read_status()['verify_ok'])
            self.assertIsNone(self.read_status()['last_verified_at'])

            clock.return_value += timedelta(days=1)
            self.invoke('run', '--verify')
            verified = self.read_status()
            self.assertIs(verified['verify_ok'], True)

            clock.return_value += timedelta(days=1)
            self.invoke('run')
            skipped = self.read_status()
            self.assertIsNone(skipped['verify_ok'])
            self.assertEqual(skipped['last_verified_at'], verified['last_verified_at'])

            (self.dest / skipped['snapshot_id']).write_bytes(b'corrupt')
            self.invoke('verify', succeeds=False)
            failed = self.read_status()
            self.assertIs(failed['verify_ok'], False)
            self.assertEqual(failed['last_verified_at'], verified['last_verified_at'])

            self.invoke('run', '--verify-weekly')
            self.assertIs(self.read_status()['verify_ok'], True)

    def test_weekly_verification_and_root_ratings(self):
        self.ratings.rename(self.root / 'ratings.csv')
        start = datetime(2026, 12, 31, 3, tzinfo=timezone.utc)
        with patch.object(backup, 'now') as clock:
            for day, verified_day in [(0, 0), (1, 0), (6, 0), (7, 7)]:
                clock.return_value = start + timedelta(days=day)
                self.invoke('run', '--verify-weekly')
                status = self.read_status()
                self.assertIs(status['verify_ok'], True if day == verified_day else None)
                self.assertEqual(datetime.fromisoformat(status['last_verified_at']),
                                 start + timedelta(days=verified_day))
                self.assertEqual(datetime.fromisoformat(status['last_backup_at']), clock.return_value)
                self.assertIn('ratings.csv', status['items_backed_up'])

    def test_restic_auto_and_retention_only_apply_to_tagged_snapshots(self):
        repo = self.root / 'repo'
        calls = []
        run_tags = []

        def fake_restic(command, *, cwd, env, **kwargs):
            calls.append(command[1])
            self.assertEqual(command[0], 'restic')
            if command[1] != 'restore':
                self.assertEqual(command[command.index('--tag') + 1], 'monlearner')
                self.assertEqual(command[command.index('--host') + 1], 'this-host')
            self.assertEqual(env['RESTIC_REPOSITORY'], str(repo))
            self.assertEqual(env['RESTIC_PASSWORD_FILE'], str(Path('password-file').absolute()))
            self.assertNotIn(env['RESTIC_PASSWORD'], command)
            output = ''
            if command[1] == 'backup':
                tags = [command[i + 1] for i, flag in enumerate(command) if flag == '--tag']
                self.assertEqual(len(tags), 2)
                self.assertNotEqual(tags[0], tags[1])
                run_tags.append(tags[1])
                self.assertEqual(stat.S_IMODE(cwd.stat().st_mode), 0o700)
                self.assertEqual(command[-1], '.')
                self.assertIn('--json', command)
                shutil.copytree(cwd, repo)
                output = '{"message_type":"status"}\n{"message_type":"summary","snapshot_id":"abc12345"}\n'
            elif command[1] == 'restore':
                self.assertEqual(command[2], 'abc12345')
                shutil.copytree(repo, command[command.index('--target') + 1], dirs_exist_ok=True)
            elif command[1] == 'snapshots':
                output = '[{"id":"abc12345"}]'
            elif command[1] == 'forget':
                self.assertIn('--prune', command)
                self.assertEqual(command[command.index('--group-by') + 1], 'host')
                self.assertEqual(command[command.index('--keep-tag') + 1], run_tags[-1])
                for key, value in [('daily', '3'), ('weekly', '2'), ('monthly', '1')]:
                    self.assertEqual(command[command.index('--keep-' + key) + 1], value)
            return subprocess.CompletedProcess(command, 0, stdout=output)

        with (
            patch.dict(os.environ, RESTIC_REPOSITORY=str(repo), RESTIC_PASSWORD='example-secret',
                       RESTIC_PASSWORD_FILE='password-file'),
            patch.object(backup.socket, 'gethostname', return_value='this-host'),
            patch.object(shutil, 'which', return_value='/bin/restic'),
            patch.object(subprocess, 'run', side_effect=fake_restic),
        ):
            result = self.invoke('run', '--backend', 'auto', '--verify', '--keep-daily', 3,
                                 '--keep-weekly', 2, '--keep-monthly', 1)
            self.assertNotIn('example-secret', result)
            self.assertEqual(calls, ['backup', 'restore', 'forget'])
            self.invoke('verify', '--backend', 'restic')
            self.assertEqual(calls[3:], ['restore'])
            self.status.unlink()
            self.invoke('verify', '--backend', 'restic')
            self.assertEqual(calls[-2:], ['snapshots', 'restore'])
        status = self.read_status()
        self.assertTrue(status['verify_ok'])
        self.assertEqual(status['snapshot_id'], 'abc12345')
        self.assertEqual(status['backend'], 'restic')
        self.assertFalse(self.dest.exists())

    def test_auto_fallback_and_restic_failure_do_not_publish_secrets(self):
        repo = 'rest:https://somebody:private@host/repo'
        with patch.object(shutil, 'which', return_value=None):
            self.invoke('run', '--backend', 'auto', '--restic-repo', repo)
        previous = self.read_status()
        self.assertEqual(previous['backend'], 'archive')
        with (
            patch.dict(os.environ, RESTIC_PASSWORD='private', RESTIC_PASSWORD_FILE='private-path'),
            patch.object(subprocess, 'run', return_value=subprocess.CompletedProcess(
                ['restic'], 12, stdout='private', stderr='private-path')) as run,
        ):
            output = self.invoke('run', '--backend', 'restic', '--restic-repo', repo, succeeds=False)
            run.assert_called_once()
        self.assertNotIn('private', output + self.status.read_text())
        self.assertEqual(self.read_status()['last_backup_at'], previous['last_backup_at'])

    def test_verify_rejects_bad_csv_counts_and_damaged_sqlite_even_with_matching_hashes(self):
        (self.data / 'arena-matches.csv').write_text('left,right\na,b\n')
        self.invoke('run')
        stage = self.root / 'stage'
        stage.mkdir()
        backup.extract_archive(self.archive(), stage)
        manifest_path = stage / 'manifest.json'
        manifest = json.loads(manifest_path.read_bytes())
        matches = manifest['files']['arena-matches.csv']
        for rows in (-1, 2, True):
            matches['rows'] = rows
            manifest_path.write_text(json.dumps(manifest))
            with self.assertRaises(ValueError):
                backup.verify_snapshot(stage)
        matches['rows'] = 1
        database = stage / 'dataset.sqlite3'
        database.write_bytes(b'not a database')
        manifest['files']['dataset.sqlite3'] = backup.file_info(database)
        manifest_path.write_text(json.dumps(manifest))
        with self.assertRaises(sqlite3.DatabaseError):
            backup.verify_snapshot(stage)

    def test_truncated_gzip_and_unsafe_tar_members_fail_verification(self):
        self.invoke('run')
        archive = self.archive()
        archive.write_bytes(archive.read_bytes()[:-4])
        self.invoke('verify', succeeds=False)
        self.assertIs(self.read_status()['verify_ok'], False)
        with tarfile.open(archive, 'w:gz') as malicious:
            malicious.addfile(tarfile.TarInfo('../outside'))
        stage = self.root / 'stage'
        stage.mkdir()
        with self.assertRaises(ValueError):
            backup.extract_archive(archive, stage)
        self.assertFalse((self.root / 'outside').exists())

    def test_failed_write_leaves_previous_archive_and_status_timestamps(self):
        self.invoke('run', '--verify')
        original = self.archive().read_bytes()
        previous = self.read_status()
        with patch.object(tarfile.TarFile, 'add', side_effect=OSError('disk full')):
            self.invoke('run', succeeds=False)
        self.assertEqual(self.archive().read_bytes(), original)
        self.assertEqual(list(self.dest.iterdir()), [self.archive()])
        self.assertEqual(self.read_status()['error'], 'disk full')
        self.assertEqual(self.read_status()['last_backup_at'], previous['last_backup_at'])
        self.assertEqual(self.read_status()['last_verified_at'], previous['last_verified_at'])
        self.invoke('verify')
        status = self.read_status()
        self.assertTrue(status['verify_ok'])
        self.assertFalse(status['last_backup_ok'])
        self.assertFalse(status['ok'])
        self.assertEqual(status['error'], 'disk full')
        self.invoke('run')
        self.assertTrue(self.read_status()['last_backup_ok'])
        self.assertIsNone(self.read_status()['error'])

    def test_failed_run_with_verification_keeps_older_recovery_point(self):
        start = datetime(2026, 12, 12, tzinfo=timezone.utc)
        with patch.object(backup, 'now', return_value=start):
            self.invoke('run', '--verify')
        previous = self.read_status()
        original = self.archive()
        with (
            patch.object(backup, 'now', return_value=start + timedelta(days=1)),
            patch.object(backup, 'verify_snapshot', side_effect=ValueError('bad checksum')),
        ):
            self.invoke('run', '--verify', '--keep-daily', 1, '--keep-weekly', 0,
                        '--keep-monthly', 0, succeeds=False)
        status = self.read_status()
        self.assertFalse(status['ok'])
        self.assertFalse(status['verify_ok'])
        self.assertEqual(status['last_backup_at'], previous['last_backup_at'])
        self.assertEqual(status['last_verified_at'], previous['last_verified_at'])
        self.assertTrue(original.is_file())
        self.assertEqual(len(list(self.dest.glob('*.tar.gz.corrupt'))), 1)
        backup.prune_archives(self.dest, 1, 0, 0)
        self.assertEqual(self.archive(), original)

    def test_identical_timestamps_do_not_overwrite_before_verification(self):
        fixed = datetime(2026, 12, 12, tzinfo=timezone.utc)
        with patch.object(backup, 'now', return_value=fixed):
            self.invoke('run', '--verify')
            original = self.archive()
            payload = original.read_bytes()
            self.ratings.write_text('md5,comment\nc,changed\n')
            write = backup.write_archive

            def corrupt(dest, stage):
                path = write(dest, stage)
                path.write_bytes(b'bad gzip')
                return path

            with patch.object(backup, 'write_archive', side_effect=corrupt):
                self.invoke('run', '--verify', succeeds=False)
            self.assertEqual(original.read_bytes(), payload)
            quarantined, = self.dest.glob('*.corrupt')
            self.assertEqual(quarantined.read_bytes(), b'bad gzip')
            self.invoke('verify')
            self.assertFalse(self.read_status()['ok'])
            self.invoke('run', '--verify')
            self.assertNotEqual(self.read_status()['snapshot_id'], original.name)
            self.assertEqual(quarantined.read_bytes(), b'bad gzip')

    def test_clock_skew_verifies_and_protects_the_new_archive(self):
        start = datetime(2026, 12, 12, tzinfo=timezone.utc)
        with patch.object(backup, 'now', return_value=start) as clock:
            self.invoke('run', '--verify')
            future = self.archive()
            clock.return_value -= timedelta(days=40)
            self.ratings.write_text('md5,comment\nc,now\n')
            self.invoke('run', '--verify', '--keep-daily', 1, '--keep-weekly', 0, '--keep-monthly', 0)
        current = self.dest / self.read_status()['snapshot_id']
        self.assertNotEqual(current, future)
        self.assertTrue(current.is_file())
        self.assertTrue(future.is_file())
        with tarfile.open(current) as archive:
            self.assertEqual(archive.extractfile('ratings.csv').read(), self.ratings.read_bytes())
        self.invoke('verify')
        self.assertEqual(self.read_status()['snapshot_id'], current.name)

    def test_standalone_verify_selects_snapshot_for_requested_directory(self):
        self.invoke('run')
        original = self.archive()
        other = self.root / 'other'
        self.invoke('run', '--dest', other)
        self.invoke('verify')
        self.assertEqual(self.read_status()['snapshot_id'], original.name)

    def test_same_extension_state_symlinks_are_rejected(self):
        for name, target in (('sfw.json', 'config.json'), ('arena-meta.json', 'config.json'),
                             ('ratings.csv', 'private.csv'), ('dataset.sqlite3', 'private.sqlite3')):
            with self.subTest(name=name):
                source = self.data / name
                private = self.data / target
                if source.exists():
                    source.rename(private)
                else:
                    private.write_text('{"secret": true}')
                source.symlink_to(private)
                self.invoke('run', succeeds=False)
                self.assertIn('ссылка', self.read_status()['error'])
                self.assertFalse(self.dest.exists())
                source.unlink()
                private.rename(source)

    def test_refuses_unrelated_databases_and_token_symlinks(self):
        unrelated = self.root / 'monembeddb.db'
        self.create_database(unrelated, 'excluded')
        self.invoke('run', '--monbooru-db', unrelated, succeeds=False)
        token = self.root / 'api.token'
        token.write_text('excluded')
        (self.data / 'sfw.json').symlink_to(token)
        self.invoke('run', succeeds=False)
        self.assertFalse(self.dest.exists())

    def test_verify_detects_corruption_and_failures_keep_success_timestamps(self):
        self.invoke('run', '--verify')
        path = self.archive()
        self.invoke('verify')
        success = self.read_status()
        self.assertIs(success['verify_ok'], True)
        self.assert_utc_timestamp(success['last_backup_at'])
        self.assert_utc_timestamp(success['last_verified_at'])
        changed = path.with_suffix('.tmp')
        with tarfile.open(path, 'r:gz') as source, tarfile.open(changed, 'w:gz') as target:
            for member in source.getmembers():
                if member.name == 'ratings.csv':
                    payload = source.extractfile(member).read().replace(b'three', b'other')
                    target.addfile(member, io.BytesIO(payload))
                else:
                    target.addfile(member, source.extractfile(member))
        changed.replace(path)

        self.invoke('verify', succeeds=False)
        failed_verify = self.read_status()
        self.assertIs(failed_verify['ok'], False)
        self.assertIs(failed_verify['verify_ok'], False)
        self.assertTrue(failed_verify['error'])

        self.assertEqual(failed_verify['last_backup_at'], success['last_backup_at'])
        self.assertEqual(failed_verify['last_verified_at'], success['last_verified_at'])
        for required in (self.ratings, self.dataset):
            with self.subTest(missing=required.name):
                original = required.read_bytes()
                required.unlink()
                self.invoke('run', succeeds=False)
                required.write_bytes(original)
                failed_backup = self.read_status()
                self.assertIs(failed_backup['ok'], False)
                self.assertTrue(failed_backup['error'])
                self.assertEqual(failed_backup['last_backup_at'], success['last_backup_at'])
                self.assertEqual(failed_backup['last_verified_at'], success['last_verified_at'])
        self.assertEqual(self.archive(), path)

    def test_pruning_keeps_newest_per_calendar_bucket(self):
        self.dest.mkdir()
        kept = {
            '20261202T090000Z', '20261201T230000Z',  # Последние два дня, одна неделя.
            '20261129T220000Z',  # Предыдущая неделя.
            '20261130T080000Z',  # Последний снимок ноября, входит в текущую неделю.
            '20261030T150000Z',  # Последний снимок октября.
        }
        dropped = {
            '20261202T020000Z', '20261201T070000Z', '20261129T210000Z',
            '20261128T230000Z', '20261102T210000Z', '20261030T080000Z', '20260930T230000Z',
        }
        for timestamp in kept | dropped:
            (self.dest / f'monlearner-backup-{timestamp}.tar.gz').touch()
        unrelated = {'notes.txt', 'monlearner-backup-invalid.tar.gz', 'other-backup-20260101T000000Z.tar.gz'}
        for name in unrelated:
            (self.dest / name).touch()

        backup.prune_archives(self.dest, keep_daily=2, keep_weekly=2, keep_monthly=3)

        self.assertEqual({path.name for path in self.dest.iterdir()}, unrelated | {
            f'monlearner-backup-{timestamp}.tar.gz' for timestamp in kept
        })


class MonctlBackupTest(unittest.TestCase):
    def test_explicit_host_takes_priority_over_local_detection(self):
        with (
            patch.object(monctl.release, 'is_local_host', return_value=True) as detect,
            patch.object(monctl, 'run_on_server', return_value=17) as remote,
            patch.object(backup, 'execute') as local,
        ):
            argv = ['backup', 'status', '--host=other.local']
            self.assertEqual(monctl.main(argv), 17)
            remote.assert_called_once_with(argv, monctl.release.REMOTE_ROOT, host='other.local')
            detect.assert_not_called()
            local.assert_not_called()

    def test_local_backup_dispatch_accepts_both_local_flag_positions(self):
        arguments = ['--root', 'local project', '--backend', 'archive', '--verify', '--json']
        with (
            patch.object(monctl, 'DEFAULT_REMOTE_DELEGATE', True),
            patch.object(monctl.release, 'is_local_host', return_value=False),
            patch.object(monctl, 'run_on_server') as remote,
            patch.object(backup, 'execute', return_value=17) as local,
        ):
            for argv in (['run', '--local'], ['--local', 'run']):
                with self.subTest(argv=argv):
                    self.assertEqual(monctl.main(['backup', *argv, *arguments]), 17)
                    local.assert_called_once()
                    parsed = local.call_args.args[0]
                    self.assertEqual(parsed.action, 'run')
                    self.assertEqual(parsed.root, Path('local project'))
                    self.assertEqual(parsed.backend, 'archive')
                    self.assertTrue(parsed.verify)
                    self.assertTrue(parsed.json)
                    local.reset_mock()
            remote.assert_not_called()

    def test_remote_backup_dispatch_uses_ssh_options_and_target_host(self):
        ssh_args = ['ssh', '-o', 'BatchMode=yes', 'configured.local']
        flags = ['--backend', 'archive', '--dest', '/backup path', '--verify']
        completed = subprocess.CompletedProcess([], 17)
        with (
            patch.dict(os.environ, {'MONLEARNER_LOCAL_MONCTL': '0'}),
            patch.object(monctl, 'DEFAULT_REMOTE_DELEGATE', True),
            patch.object(monctl.release, 'is_local_host', return_value=False),
            patch.object(monctl.release, 'ssh_args', return_value=ssh_args) as ssh,
            patch.object(monctl.subprocess, 'run', return_value=completed) as command,
            patch.object(backup, 'execute') as local,
        ):
            for host_flags, expected_host in (([], 'configured.local'), (['--host', 'other.local'], 'other.local')):
                with self.subTest(host=expected_host):
                    self.assertEqual(monctl.main(['backup', *host_flags, 'run', *flags]), 17)
                    ssh.assert_called_once()
                    command.assert_called_once()
                    argv = command.call_args.args[0]
                    self.assertEqual(argv[:-1], [*ssh_args[:-1], expected_host])
                    remote = shlex.split(argv[-1])
                    self.assertEqual(remote[:2], ['python3', '-c'])
                    self.assertNotIn('--host', remote)
                    self.assertEqual(remote[-(len(flags) + 2):], ['backup', 'run', *flags])
                    ssh.reset_mock()
                    command.reset_mock()
            local.assert_not_called()


if __name__ == '__main__':
    unittest.main()
