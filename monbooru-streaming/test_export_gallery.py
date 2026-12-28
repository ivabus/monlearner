import csv
import fcntl
import io
import json
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import deploy_model as release
import monctl
from monctl import export_csv


class ExportTest(unittest.TestCase):
    def create_galleries(self, root):
        for gallery in ('default', 'streaming'):
            (root / gallery).mkdir()
            db = sqlite3.connect(root / gallery / 'monbooru.db')
            db.executescript('''
                CREATE TABLE images(id, md5, sha256, ingested_at, file_type, origin, source, url, is_missing);
                INSERT INTO images VALUES (1,'m1','s1','today','gif','api','','',0),
                    (2,'m2','s2','yesterday','cbz','ingest','legacy','',0),
                    (3,'m3','s3','today','png','api','','',1);
                CREATE TABLE tag_categories(id,name);
                INSERT INTO tag_categories VALUES (1,'meta'),(2,'artist'),(3,'rating');
                CREATE TABLE tags(id,category_id,name);
                INSERT INTO tags VALUES (1,1,'train_import'),(2,1,'unrelated'),(3,2,'A, B'),(4,3,'general');
                CREATE TABLE image_tags(image_id,tag_id);
                INSERT INTO image_tags VALUES (1,1),(1,3),(1,4),(2,2),(3,1);
                CREATE TABLE image_sources(image_id,site,post_id,url);
                INSERT INTO image_sources VALUES (1,'A','1','url1'),(1,'B','2','');
            ''')
            db.close()

    def test_gallery_selection_and_metadata(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.create_galleries(root)
            ratings = root / 'ratings.csv'
            ratings.write_bytes(b'image_id,md5,x,y\r\n1,m1,4,5\r\n')
            out = root / 'export'
            export_csv(SimpleNamespace(output_dir=out, data=root, ratings=ratings))
            with (out / 'default.csv').open(newline='') as f:
                first, second = csv.DictReader(f)
            self.assertEqual([first[k] for k in ('artist', 'rating', 'tags', 'type', 'added_via')],
                             ['A, B', 'general', 'meta:train_import', 'animated', 'api'])
            self.assertEqual(json.loads(first['sources']), [{'name': 'A', 'url': 'url1'}, {'name': 'B', 'url': ''}])
            self.assertEqual((second['type'], second['tags']), ('archive', ''))
            self.assertEqual(json.loads(second['sources']), [{'name': 'legacy', 'url': ''}])
            with (out / 'import.csv').open(newline='') as f:
                self.assertEqual(list(csv.DictReader(f)), [first, dict(first, gallery='streaming')])
            self.assertEqual((out / 'ratings.csv').read_bytes(), ratings.read_bytes())

    def test_gallery_snapshots_precede_first_row_and_metadata_is_batched(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.create_galleries(root)
        connect = sqlite3.connect
        streaming = connect(root / 'streaming/monbooru.db')
        self.addCleanup(streaming.close)
        streaming.execute('PRAGMA journal_mode=WAL')
        default = connect(root / 'default/monbooru.db')
        default.executescript('''
            INSERT INTO images VALUES (4,'m4','s4','today','jpg','api','','',0);
            INSERT INTO image_tags VALUES (4,4);
            INSERT INTO image_sources VALUES (4,'C','3','url3');
        ''')
        default.close()
        queries = []

        def traced_connect(*args, **kwargs):
            db = connect(*args, **kwargs)
            db.set_trace_callback(queries.append)
            return db

        class Output(io.StringIO):
            def write(self, row):
                if row.startswith('default,m1,'):
                    with streaming:
                        streaming.execute('DELETE FROM image_tags')
                return super().write(row)

        output = Output()
        with patch.object(sqlite3, 'connect', traced_connect), patch.object(monctl.export_gallery, 'BATCH_SIZE', 2):
            monctl.export_gallery.write_rows(root, output)
        output.seek(0)
        rows = list(csv.DictReader(output))
        self.assertEqual([row['md5'] for row in rows], ['m1', 'm2', 'm4', 'm1'])
        self.assertEqual(rows[-1]['tags'], 'meta:train_import')
        self.assertEqual(rows[2]['rating'], 'general')
        self.assertEqual(json.loads(rows[2]['sources']), [{'name': 'C', 'url': 'url3'}])
        for table in ('image_tags', 'image_sources'):
            self.assertEqual(sum(f'FROM {table}' in sql for sql in queries), 3)

    def test_local_export_holds_both_locks_and_removes_only_stale_managed_files(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.create_galleries(root)
        arena = root / 'arena'
        arena.mkdir()
        out = root / 'export'
        args = SimpleNamespace(output_dir=out, data=root, ratings=root / 'ratings.csv', arena_dir=arena)
        args.ratings.write_text('md5,x,y\n')
        (arena / 'arena-items.csv').write_text('md5,score\n')
        sqlite3.connect(arena / 'dataset.sqlite3').close()
        locks = [root / 'ratings.csv.lock', arena / 'arena.lock']
        for path in locks:
            path.touch()
        copy = shutil.copyfile

        def locked_copy(source, target):
            for path in locks:
                with path.open('rb') as probe, self.assertRaises(BlockingIOError):
                    fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return copy(source, target)

        with patch.object(shutil, 'copyfile', side_effect=locked_copy) as copying:
            export_csv(args)
        self.assertEqual(copying.call_count, 2)
        (out / 'notes.txt').write_text('keep')
        for name in ('arena-items.csv', 'dataset.sqlite3'):
            self.assertTrue((out / name).is_file())
            (arena / name).unlink()
        with patch.object(monctl.export_gallery, 'write_rows', side_effect=sqlite3.OperationalError), \
                self.assertRaises(sqlite3.OperationalError):
            export_csv(args)
        self.assertTrue((out / 'arena-items.csv').is_file())
        self.assertTrue((out / 'dataset.sqlite3').is_file())
        export_csv(args)
        self.assertEqual({p.name for p in out.iterdir()}, {'default.csv', 'import.csv', 'ratings.csv', 'notes.txt'})

    def test_local_export_includes_arena_files_when_present(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.create_galleries(root)
            state = root / '.monlearner'
            state.mkdir()
            (state / 'ratings.csv').write_text('image_id,md5,x,y\n1,m1,1,2\n')
            (state / 'arena-items.csv').write_text('md5,score\nm1,5.0\n')
            (state / 'arena-matches.csv').write_text('left_md5,right_md5,winner\nm1,m2,left\n')
            (state / 'arena-variant-groups.json').write_text('{"groups":[]}\n')
            local_db = sqlite3.connect(state / 'dataset.sqlite3')
            local_db.execute('PRAGMA journal_mode=WAL')
            local_db.execute('CREATE TABLE import_reviews(md5 TEXT, label INTEGER)')
            local_db.execute("INSERT INTO import_reviews VALUES ('m1', 1)")
            local_db.commit()
            out = root / 'export'
            export_csv(SimpleNamespace(output_dir=out, data=root, ratings=state / 'ratings.csv'))
            local_db.close()
            self.assertEqual((out / 'arena-items.csv').read_text(), 'md5,score\nm1,5.0\n')
            self.assertEqual((out / 'arena-matches.csv').read_text(), 'left_md5,right_md5,winner\nm1,m2,left\n')
            self.assertEqual((out / 'arena-variant-groups.json').read_text(), '{"groups":[]}\n')
            self.assertFalse((out / 'arena-meta.json').exists())
            exported_db = sqlite3.connect(out / 'dataset.sqlite3')
            self.assertEqual(exported_db.execute('SELECT md5, label FROM import_reviews').fetchall(), [('m1', 1)])
            exported_db.close()

    def test_remote_state_export_streams_ratings_and_arena_snapshot(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            remote_state = root / 'remote_state'
            remote_state.mkdir()
            (remote_state / 'ratings.csv').write_text('image_id,md5,x,y\n1,m1,4,5\n')
            (remote_state / 'ratings.csv.lock').touch()
            (remote_state / 'arena.lock').touch()
            (remote_state / 'arena-items.csv').write_text('md5,score\nm1,7.5\n')
            (remote_state / 'arena-matches.csv').write_text('left_md5,right_md5,winner\nm1,m2,left\n')
            (remote_state / 'arena-meta.json').write_text('{"matches":1}\n')
            (remote_state / 'ignored-secret.txt').write_text('secret')
            remote_db = sqlite3.connect(remote_state / 'dataset.sqlite3')
            remote_db.execute('PRAGMA journal_mode=WAL')
            remote_db.execute('CREATE TABLE import_reviews(md5 TEXT, label INTEGER)')
            remote_db.execute("INSERT INTO import_reviews VALUES ('m1', 1)")
            remote_db.commit()

            real_run = subprocess.run

            def fake_ssh(command, **kwargs):
                self.assertEqual(command[:-1], release.ssh_args())
                if command[-1] == 'python3 -':
                    kwargs['stdout'].write(','.join(monctl.export_gallery.FIELDS) + '\n')
                    return subprocess.CompletedProcess(command, 0)
                # Execute the real STATE_EXPORT_WORKER locally against remote_state.
                return real_run(
                    [sys.executable, '-c', monctl.STATE_EXPORT_WORKER, str(remote_state), *monctl.ARENA_EXPORT_FILES],
                    stdout=kwargs['stdout'],
                    check=True,
                )

            out = root / 'export'
            with patch.object(release, 'is_local_host', return_value=False), \
                    patch.object(subprocess, 'run', side_effect=fake_ssh) as run:
                export_csv(SimpleNamespace(
                    output_dir=out, data=None, ratings=None, arena_dir=None, local=False, remote_dir=str(remote_state),
                ))
            remote_db.close()
            self.assertEqual(run.call_count, 2)
            self.assertEqual((out / 'ratings.csv').read_text(), 'image_id,md5,x,y\n1,m1,4,5\n')
            self.assertEqual((out / 'arena-items.csv').read_text(), 'md5,score\nm1,7.5\n')
            self.assertEqual((out / 'arena-matches.csv').read_text(), 'left_md5,right_md5,winner\nm1,m2,left\n')
            self.assertEqual((out / 'arena-meta.json').read_text(), '{"matches":1}\n')
            self.assertFalse((out / 'ignored-secret.txt').exists())
            exported_db = sqlite3.connect(out / 'dataset.sqlite3')
            self.assertEqual(exported_db.execute('SELECT md5, label FROM import_reviews').fetchall(), [('m1', 1)])
            exported_db.close()

    def test_remote_state_export_rejects_unexpected_tar_member(self):
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode='w') as archive:
            payload = b'bad'
            info = tarfile.TarInfo('../evil.csv')
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))
        bad_tar = buf.getvalue()

        def fake_ssh(command, **kwargs):
            kwargs['stdout'].write(bad_tar)
            return subprocess.CompletedProcess(command, 0)

        with TemporaryDirectory() as tmp, patch.object(subprocess, 'run', side_effect=fake_ssh):
            with self.assertRaisesRegex(ValueError, 'Неожиданный файл'):
                monctl.extract_remote_state(Path(tmp), '~/mon/monlearner/.monlearner')
