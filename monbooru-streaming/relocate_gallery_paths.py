"""Relocate absolute Monbooru paths without rebuilding image IDs or metadata.

For live use stop Monbooru and take verified backups before invoking this tool.
The --probe mode exercises the same migration on an isolated SQLite snapshot.
"""
import argparse
from contextlib import closing
import os
from pathlib import Path
import sqlite3
import tempfile


PATH_FIELDS = [("images", "canonical_path"), ("image_paths", "path")]


def with_functions(db):
    db.create_function("basename", 1, lambda path: os.path.basename(path) if path else "", deterministic=True)
    return db


def connect(path, readonly=False):
    return with_functions(sqlite3.connect(path.resolve().as_uri() + ("?mode=ro" if readonly else "?mode=rw"),
                                          uri=True, timeout=4))


def relocate(path, old, new):
    old, new = str(old) + "/", str(new) + "/"
    with closing(connect(path)) as db, db:
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("BEGIN IMMEDIATE")
        for table, column in PATH_FIELDS:
            total, outside = db.execute(f"SELECT count(*), sum(substr({column},1,?) IS NOT ?) FROM {table}",
                                        (len(old), old)).fetchone()
            if outside:
                raise ValueError(f"{path.name}: {outside} {table}.{column} not under {old}")
            updated = db.execute(f"UPDATE {table} SET {column} = ? || substr({column},?) "
                                 f"WHERE substr({column},1,?) = ?", (new, len(old) + 1, len(old), old)).rowcount
            if updated != total:
                raise ValueError(f"{path.name}: expected {total} changes in {table}, updated {updated}")
            print(f"{path}: {table}.{column}: {updated}", flush=True)
        if db.execute("SELECT count(*) FROM images WHERE folder_path LIKE '/%'").fetchone()[0]:
            raise ValueError(f"{path.name}: unexpected absolute folder_path")
        if db.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
            raise ValueError(f"{path.name}: quick_check failed")
        if db.execute("PRAGMA foreign_key_check").fetchone() is not None:
            raise ValueError(f"{path.name}: foreign_key_check failed")


def backup(source, dest):
    if dest.exists():
        raise FileExistsError(dest)
    with closing(connect(source, readonly=True)) as current, closing(with_functions(sqlite3.connect(dest))) as copy:
        current.backup(copy)
        copy.execute("PRAGMA journal_mode=DELETE")
        if copy.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
            raise ValueError(f"{dest}: quick_check failed")
    with dest.open('rb') as f:
        os.fsync(f.fileno())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("db", type=Path)
    parser.add_argument("old", type=Path)
    parser.add_argument("new", type=Path)
    parser.add_argument("--probe", type=Path, help="parent directory for the disposable DB snapshot")
    args = parser.parse_args()
    if args.probe is None:
        relocate(args.db, args.old, args.new)
    else:
        with tempfile.TemporaryDirectory(dir=args.probe) as tmp:
            path = Path(tmp) / args.db.name
            backup(args.db, path)
            relocate(path, args.old, args.new)
