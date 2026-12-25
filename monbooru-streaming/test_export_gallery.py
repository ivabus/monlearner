import csv
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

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
