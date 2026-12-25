"""Read-only CSV worker. Also runs standalone on the Monbooru host over SSH."""
import csv
import json
from contextlib import closing
from pathlib import Path
import sqlite3
import sys


FIELDS = ('gallery', 'md5', 'sha256', 'ingested_at', 'rating', 'artist', 'tags', 'sources', 'type', 'added_via')
META = ('train', 'train_import', 'validation', 'import', 'no_import')
TAGGED = '''SELECT it.image_id FROM tags t JOIN tag_categories c ON c.id=t.category_id
            JOIN image_tags it ON it.tag_id=t.id WHERE c.name='meta' AND t.name IN (%s)''' % ','.join('?' * len(META))


def write_rows(data, stream):
    writer = csv.writer(stream)
    writer.writerow(FIELDS)
    for gallery in ('default', 'streaming'):
        path = data / gallery / 'monbooru.db'
        with closing(sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)) as db:
            db.execute('BEGIN')  # Keep images, tags and sources in the same snapshot.
            query = '''SELECT id, md5, sha256, ingested_at, file_type, origin, source, url
                       FROM images WHERE is_missing=0'''
            if gallery == 'streaming':
                query += f' AND id IN ({TAGGED})'
            for image_id, md5, sha, date, ft, via, site, url in db.execute(
                query + ' ORDER BY id', META if gallery == 'streaming' else ()
            ):
                tags = {'rating': [], 'artist': [], 'meta': []}
                for category, name in db.execute('''SELECT c.name, t.name FROM image_tags it
                        JOIN tags t ON t.id=it.tag_id JOIN tag_categories c ON c.id=t.category_id
                        WHERE it.image_id=? AND c.name IN ('rating','artist','meta') ORDER BY t.name''', (image_id,)):
                    if category != 'meta' or name in META:
                        tags[category].append('meta:' + name if category == 'meta' else name)
                sources = list(db.execute('SELECT site,url FROM image_sources WHERE image_id=? ORDER BY site,post_id',
                                          (image_id,))) or ([(site, url)] if site or url else [])
                kind = 'animated' if ft in ('gif', 'mp4', 'webm') else 'archive' if ft in ('cbz', 'zip') else 'image'
                writer.writerow((gallery, md5, sha, date, '; '.join(tags['rating']), '; '.join(tags['artist']),
                                 ' '.join(tags['meta']), json.dumps([{'name': s, 'url': u} for s, u in sources],
                                                                    ensure_ascii=False), kind, via))


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8', newline='')
    write_rows(Path.home() / 'mon/data', sys.stdout)
