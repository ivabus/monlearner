"""Read-only CSV worker. Also runs standalone on the Monbooru host over SSH."""
import csv
import json
from contextlib import ExitStack, closing
from pathlib import Path
import sqlite3
import sys


FIELDS = ('gallery', 'md5', 'sha256', 'ingested_at', 'rating', 'artist', 'tags', 'sources', 'type', 'added_via')
META = ('train', 'train_import', 'validation', 'import', 'no_import')
BATCH_SIZE = 500
TAGGED = '''SELECT it.image_id FROM tags t JOIN tag_categories c ON c.id=t.category_id
            JOIN image_tags it ON it.tag_id=t.id WHERE c.name='meta' AND t.name IN (%s)''' % ','.join('?' * len(META))


def image_metadata(db, ids):
    placeholders = ','.join('?' * len(ids))
    tags = {i: {'rating': [], 'artist': [], 'meta': []} for i in ids}
    sources = {i: [] for i in ids}
    for image_id, category, name in db.execute(f'''
            SELECT it.image_id, c.name, t.name FROM image_tags it
            JOIN tags t ON t.id=it.tag_id JOIN tag_categories c ON c.id=t.category_id
            WHERE it.image_id IN ({placeholders}) AND c.name IN ('rating','artist','meta')
            ORDER BY it.image_id, t.name''', ids):
        if category != 'meta' or name in META:
            tags[image_id][category].append('meta:' + name if category == 'meta' else name)
    for image_id, site, url in db.execute(f'''
            SELECT image_id, site, url FROM image_sources
            WHERE image_id IN ({placeholders}) ORDER BY image_id, site, post_id''', ids):
        sources[image_id].append({'name': site, 'url': url})
    return tags, sources


def write_rows(data, stream):
    writer = csv.writer(stream)
    with ExitStack() as stack:
        galleries = {}
        for gallery in ('default', 'streaming'):
            path = data / gallery / 'monbooru.db'
            db = stack.enter_context(closing(sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)))
            db.execute('BEGIN')
            # A deferred transaction pins its snapshot only on the first read.
            db.execute('SELECT id FROM images LIMIT 1').fetchone()
            galleries[gallery] = db

        writer.writerow(FIELDS)
        for gallery, db in galleries.items():
            query = '''SELECT id, md5, sha256, ingested_at, file_type, origin, source, url
                       FROM images WHERE is_missing=0'''
            if gallery == 'streaming':
                query += f' AND id IN ({TAGGED})'
            cursor = db.execute(query + ' ORDER BY id', META if gallery == 'streaming' else ())
            while rows := cursor.fetchmany(BATCH_SIZE):
                tags, sources = image_metadata(db, [row[0] for row in rows])
                for image_id, md5, sha, date, ft, via, site, url in rows:
                    labels = tags[image_id]
                    links = sources[image_id]
                    if not links and (site or url):
                        links.append({'name': site, 'url': url})
                    kind = 'animated' if ft in ('gif', 'mp4', 'webm') else 'archive' if ft in ('cbz', 'zip') else 'image'
                    writer.writerow((gallery, md5, sha, date, '; '.join(labels['rating']), '; '.join(labels['artist']),
                                     ' '.join(labels['meta']), json.dumps(links, ensure_ascii=False), kind, via))


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8', newline='')
    write_rows(Path.home() / 'mon/data', sys.stdout)
