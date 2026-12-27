import csv
import io
import json
from pathlib import Path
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
    def test_gallery_selection_and_metadata(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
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
            with (out / 'import.csv').open(newline='') as f:
                self.assertEqual(list(csv.DictReader(f)), [first, dict(first, gallery='streaming')])
            self.assertEqual((out / 'ratings.csv').read_bytes(), ratings.read_bytes())

    def test_local_export_includes_arena_files_when_present(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for gallery in ('default', 'streaming'):
                (root / gallery).mkdir()
                db = sqlite3.connect(root / gallery / 'monbooru.db')
                db.executescript('''
                    CREATE TABLE images(id, md5, sha256, ingested_at, file_type, origin, source, url, is_missing);
                    CREATE TABLE tag_categories(id,name);
                    CREATE TABLE tags(id,category_id,name);
                    CREATE TABLE image_tags(image_id,tag_id);
                    CREATE TABLE image_sources(image_id,site,post_id,url);
                ''')
                db.close()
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
