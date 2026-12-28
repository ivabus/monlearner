"""Remove exact streaming duplicates after preserving training tags in default.

Run on the Monbooru host: plan reads SQLite in read-only mode; apply writes only
through the Monbooru API. Apply is idempotent and journals one result per pair.
"""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import sys
import time
import tomllib
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise HTTPError(req.full_url, code, 'redirect blocked', headers, fp)


HTTP = build_opener(ProxyHandler({}), NoRedirect())

META = {'import', 'no_import', 'train', 'validation', 'train_import'}
DECISIONS = {'import', 'no_import'}


def plan(args):
    db = sqlite3.connect((args.data / 'streaming/monbooru.db').resolve().as_uri() + '?mode=ro', uri=True)
    db.execute('ATTACH DATABASE ? AS dst', ((args.data / 'default/monbooru.db').resolve().as_uri() + '?mode=ro',))
    db.execute('PRAGMA query_only=ON')
    tags = []
    for schema in ('main', 'dst'):
        found = {}
        for image_id, name in db.execute(f'''SELECT it.image_id,t.name FROM {schema}.image_tags it
            JOIN {schema}.tags t ON it.tag_id=t.id WHERE t.category_id IN
            (SELECT id FROM {schema}.tag_categories WHERE name='meta')'''):
            if name in META:
                found.setdefault(image_id, set()).add(name)
        tags.append(found)
    counts = Counter()
    with args.plan.open('x') as f:
        for s, d, sha, sm, dm, sp, dp in db.execute('''SELECT a.id,b.id,a.sha256,a.is_missing,b.is_missing,
            a.canonical_path,b.canonical_path FROM main.images a JOIN dst.images b ON a.sha256=b.sha256
            ORDER BY a.id'''):
            st, dt = tags[0].get(s, set()), tags[1].get(d, set())
            reason = ('marked_missing' if sm or dm else 'decision_conflict' if DECISIONS <= st | dt
                      else 'shared_path' if sp == dp else 'eligible')
            counts[reason] += 1
            if reason == 'eligible' and st - dt:
                counts['needs_tags'] += 1
            row = dict(streaming=s, default=d, sha256=sha, streaming_tags=sorted(st), default_tags=sorted(dt), reason=reason)
            f.write(json.dumps(row) + '\n')
    print(dict(counts), flush=True)


class Skip(Exception):
    pass


class API:
    def __init__(self, file):
        self.config = json.loads(file.read_text())

    def request(self, gallery, route, body=None, method=None):
        headers = {'Authorization': 'Bearer ' + self.config['token'], 'X-Monbooru-Gallery': gallery}
        if body is not None:
            headers['Content-Type'] = 'application/json'
        request = Request(self.config['url'].rstrip('/') + '/api/v1/' + route, headers=headers,
                          data=None if body is None else json.dumps(body).encode(), method=method)
        with HTTP.open(request, timeout=20) as response:
            return None if response.status == 204 else json.load(response)

    def image(self, gallery, image_id, sha):
        row = self.request(gallery, f'images/{image_id}')
        if row.get('id') != image_id or row.get('sha256') != sha or row.get('is_missing'):
            raise Skip(f'{gallery}_identity_changed')
        return row


def meta(row):
    return {t['name'] for t in row['tags'] if t['category'] == 'meta'}


def paths(row, root):
    paths = [Path(row['canonical_path']), *(Path(a) for a in row['aliases'])]
    result = {p.resolve() for p in paths}
    if any(not p.is_relative_to(root) or p == root for p in result):
        raise Skip('path_outside_gallery')
    return result


def file_state(path):
    s = path.stat()
    return (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)


def dedup(api, row, roots):
    sid, did, sha = (row[k] for k in ('streaming', 'default', 'sha256'))
    if not re.fullmatch('[a-f0-9]{64}', sha):
        raise Skip('invalid_sha256')
    d = api.image('default', did, sha)
    try:
        s = api.image('streaming', sid, sha)
    except HTTPError as exc:
        if exc.code != 404:
            raise
        s = None
    if s is not None and paths(s, roots['streaming']) & paths(d, roots['default']):
        raise Skip('shared_path')
    # Also ensure destination paths are inside default when resuming after deletion.
    paths(d, roots['default'])
    dp = Path(d['canonical_path']).resolve(strict=True)
    before = file_state(dp)
    with dp.open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != sha:
            raise Skip('default_hash_mismatch')
    if file_state(dp) != before:
        raise Skip('default_changed_during_read')
    st, dt = (meta(s) if s is not None else set(row['streaming_tags'])), meta(d)
    if DECISIONS <= st | dt:
        raise Skip('decision_conflict')
    missing = (st & META) - dt
    if 'streaming' not in dt:
        missing = missing | {'streaming'}
    if s is None:
        if missing:
            raise Skip('source_gone_and_tags_missing')
        return 'already_absent', []
    if missing:
        api.request('default', f'images/{did}/tags', {'tags': [f'meta:{t}' for t in sorted(missing)],
                                                      'via': 'monlearner'})
    s2, d2 = api.image('streaming', sid, sha), api.image('default', did, sha)
    if 'streaming' not in meta(d2):
        raise Skip('streaming_tag_missing')
    # Do not delete if the review changed concurrently, including a new conflicting label.
    if meta(s2) & META != st & META or meta(d2) & META != (dt | st) & META:
        raise Skip('training_tags_changed')
    if (Path(d2['canonical_path']).resolve(strict=True) != dp or file_state(dp) != before
        or paths(s2, roots['streaming']) & paths(d2, roots['default'])):
        raise Skip('paths_changed')
    sp = Path(s2['canonical_path']).resolve(strict=True)
    if os.path.samefile(dp, sp):
        raise Skip('same_inode')
    # Guard against any newly added training/decision tags that weren't propagated yet.
    protected = sorted(META - (st & META))
    guard = {'sha256': sha, 'tag_category': 'meta'}
    if protected:
        guard['tag_name'] = protected[0]
        if len(protected) > 1:
            guard['protected_tag_names'] = protected[1:]
    else:
        guard['sha256_only'] = True
    try:
        result = api.request('streaming', f'images/{sid}/guarded', guard, 'DELETE')
    except HTTPError as exc:
        if exc.code == 412:
            raise Skip('guarded_delete_rejected') from None
        raise
    if result and result.get('kept_changed_files', 0):
        raise Skip('deleted_row_but_changed_files_remain')
    return 'deleted', sorted(missing)


def apply(args):
    api = API(args.api_config)
    config = tomllib.loads(args.gallery_config.read_text())
    roots = {g['name']: Path(g['gallery_path']).resolve(strict=True) for g in config['galleries']}
    if any(roots[a].is_relative_to(roots[b]) for a, b in (('default', 'streaming'), ('streaming', 'default'))):
        raise ValueError('gallery roots overlap')
    spec = api.request('streaming', 'openapi.json')
    if 'delete' not in spec['paths'].get('/images/{id}/guarded', {}):
        raise ValueError('guarded DELETE required')
    counts = Counter()
    with args.journal.open('a+b') as journal:
        done = set()
        journal.seek(0)
        offset = 0
        for line in journal:
            try:
                event = json.loads(line)
            except (json.JSONDecodeError, UnicodeDecodeError):
                if line.endswith(b'\n'):
                    raise
                # An interrupted write left a partial final record. Retry that pair.
                journal.truncate(offset)
                break
            if event['status'] in {'deleted', 'already_absent', 'deleted_row_but_changed_files_remain'}:
                done.add((event['streaming'], event['sha256']))
            if not line.endswith(b'\n'):
                journal.write(b'\n')
            offset += len(line)
        errors = 0
        for row in map(json.loads, args.plan.read_text().splitlines()):
            if row['reason'] != 'eligible' or (row['streaming'], row['sha256']) in done:
                continue
            if args.limit and sum(counts.values()) >= args.limit:
                break
            added = []
            try:
                status, added = dedup(api, row, roots)
                errors = 0
            except Skip as exc:
                status = str(exc)
            except HTTPError as exc:
                status = f'http_{exc.code}'
                errors += 1
            except (OSError, URLError) as exc:
                status = type(exc).__name__
                errors += 1
            counts[status] += 1
            journal.write((json.dumps({**row, 'status': status, 'added': added}) + '\n').encode())
            journal.flush()
            if errors >= 3:
                sys.exit(f'Stopped after consecutive errors: {dict(counts)}')
            if sum(counts.values()) % 50 == 0:
                print(dict(counts), flush=True)
            time.sleep(.02)
    print(dict(counts), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('plan', 'apply'))
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--data', type=Path, default=Path.home() / 'mon/data')
    parser.add_argument('--gallery-config', type=Path, default=Path.home() / 'monbooru.toml')
    parser.add_argument('--api-config', type=Path, default=Path.home() / 'mon/monlearner-streaming/.monlearner/monbooru.json')
    parser.add_argument('--journal', type=Path)
    parser.add_argument('--limit', type=int, default=0)
    args = parser.parse_args()
    if args.mode == 'apply' and not args.journal:
        parser.error('--journal is required for apply')
    (plan if args.mode == 'plan' else apply)(args)
