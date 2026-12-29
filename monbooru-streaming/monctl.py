#!/usr/bin/env python3
"""MonLearner release CLI: compare, deploy, and operate the shared scorer."""

import argparse
from contextlib import ExitStack, contextmanager
import csv
import fcntl
import hashlib
import inspect
import io
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import sqlite3
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory, TemporaryFile

import backup
import deploy_model as release
import export_gallery

sys.path.insert(0, str(release.ROOT / 'python'))

DEFAULT_REMOTE_DELEGATE = True
ARENA_EXPORT_FILES = (
    'arena-items.csv',
    'arena-matches.csv',
    'arena-meta.json',
    'arena-variant-groups.json',
    'arena-variants.json',
    'arena-validation.json',
)
STATE_EXPORT_DB = 'dataset.sqlite3'
STATE_EXPORT_FILES = ('ratings.csv', *ARENA_EXPORT_FILES, STATE_EXPORT_DB)


@contextmanager
def state_locks(ratings, arena_dir):
    with ExitStack() as stack:
        for path in (ratings.with_name(ratings.name + '.lock'), arena_dir / 'arena.lock'):
            if path.is_file():
                lock = stack.enter_context(path.open('rb'))
                fcntl.flock(lock.fileno(), fcntl.LOCK_SH)
        yield


STATE_EXPORT_WORKER = r"""
from contextlib import ExitStack, closing, contextmanager
import fcntl, sqlite3, sys, tarfile
from pathlib import Path
from tempfile import TemporaryDirectory
""" + inspect.getsource(state_locks) + r"""
state = Path(sys.argv[1]).expanduser()
ratings = state / 'ratings.csv'
db_path = state / 'dataset.sqlite3'

with tarfile.open(fileobj=sys.stdout.buffer, mode='w|') as archive:
    with state_locks(ratings, state):
        if not ratings.is_file():
            raise SystemExit(f'Не найден ratings.csv в {state}')
        files = ['ratings.csv', *(name for name in sys.argv[2:] if (state / name).is_file())]
        for name in files:
            path = state / name
            with path.open('rb') as source:
                info = archive.gettarinfo(fileobj=source, arcname=name)
                archive.addfile(info, source)
    if db_path.is_file():
        with TemporaryDirectory(prefix='monctl-db-') as tmp:
            snapshot = Path(tmp) / 'dataset.sqlite3'
            try:
                source_conn = sqlite3.connect(db_path.resolve().as_uri() + '?mode=ro', uri=True, timeout=30)
            except sqlite3.OperationalError:
                source_conn = sqlite3.connect(str(db_path), timeout=30)
            with closing(source_conn) as src, closing(sqlite3.connect(str(snapshot))) as dst:
                src.backup(dst)
            with snapshot.open('rb') as source:
                info = archive.gettarinfo(fileobj=source, arcname='dataset.sqlite3')
                archive.addfile(info, source)
"""


def backup_sqlite(source, target):
    from contextlib import closing

    try:
        conn = sqlite3.connect(source.resolve().as_uri() + '?mode=ro', uri=True, timeout=30)
    except sqlite3.OperationalError:
        conn = sqlite3.connect(str(source), timeout=30)
    with closing(conn) as src, closing(sqlite3.connect(str(target))) as dst:
        src.backup(dst)


SCORER_CONFIG = """
import json, plistlib
from pathlib import Path
plist = Path('/Library/LaunchDaemons/org.nixos.monlearner-scorer.plist')
if not plist.is_file():
    plist = Path.home() / 'Library/LaunchAgents/dev.ivabus.monlearner-scorer.plist'
config = plistlib.loads(plist.read_bytes())
args = config['ProgramArguments']
root = Path(args[0]).resolve(strict=True).parent
"""

SCORER_PROBE = SCORER_CONFIG + """
import subprocess, sys
active = (root / 'current').resolve(strict=True)
if active.parent != root / 'releases' or active.name != sys.argv[1]:
    sys.exit('Active scorer release changed during check')
try:
    info = json.loads(subprocess.check_output(
        [active / 'scorer', '--architecture', sys.argv[2], '--model-info'], timeout=30,
    ))
except (OSError, ValueError, subprocess.SubprocessError):
    info = {}
print(json.dumps(info.get('architecture')))
"""

# The release installer's status mode opens a lock file, even for a shared lock.
DOCTOR_PROBE = SCORER_CONFIG + """
import hashlib
from http.client import HTTPException
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener
""" + inspect.getsource(release.health) + inspect.getsource(release.sha256) + """
class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None

HTTP = build_opener(ProxyHandler({}), NoRedirect())
http = args.index('--http')
token = Path(args[http + 3]).read_text().strip()
head = root / 'current/head.safetensors'
pending = root / 'pending'
embed = config.get('EnvironmentVariables', {}).get('MONEMBEDDB_URL', 'http://127.0.0.1:18458')
live = health('http://' + args[http + 1], {'Authorization': 'Bearer ' + token})
print(json.dumps({
    'scorer': bool(live), 'live_revision': live.get('revision'), 'head_sha256': sha256(head),
    'pending': pending.is_symlink() or pending.exists(),
    'component_pending': (root / 'component-pending.json').exists(),
    'embedding_store_configured': live.get('embedding_store') is True,
    'monembeddb': bool(health(embed.rstrip('/'))), 'monbooru': bool(health('http://127.0.0.1:8455')),
}))
"""


def doctor(remote):
    xy, imp = release.ROOT / 'head.pt', release.DEFAULT_IMPORT_CHECKPOINT
    issues = []
    local = {'checkpoint': str(xy), 'import_checkpoint': str(imp), 'compatible': False}
    if not imp.is_file():
        issues.extend(f'Нет чекпойнта {path}' for path in (xy, imp) if not path.is_file())
    else:
        try:
            compatible, architecture, _ = release.checkpoints_compatible(xy, imp)
            local.update(compatible=compatible, architecture=architecture)
            if architecture == '0.7':
                local['checkpoint'] = None
            elif not xy.is_file():
                issues.append(f'Нет чекпойнта {xy}')
            elif not compatible:
                issues.append('Активные чекпойнты X/Y и импорта несовместимы.')
        except Exception as error:
            # torch.load can raise format-specific pickle and archive errors.
            issues.append(f'Не удалось прочитать чекпойнты: {error}')
    data = {'local': local, 'issues': issues}
    if remote:
        data['remote'] = {}
        try:
            probe = json.loads(release.deploy(DOCTOR_PROBE, (), subprocess.DEVNULL, capture=True))
            if not isinstance(probe, dict) or not all(
                type(probe.get(key)) is bool for key in ('pending', 'component_pending')
            ):
                raise ValueError('Неожиданный ответ удалённой проверки.')
        except subprocess.CalledProcessError as error:
            detail = (error.stderr or '').strip().splitlines()
            issues.append(f'Ошибка SSH: {detail[-1] if detail else error.returncode}')
        except subprocess.TimeoutExpired:
            issues.append('Истекло время ожидания удалённой проверки.')
        except (OSError, ValueError, TypeError, RuntimeError, subprocess.SubprocessError) as error:
            issues.append(f'Не удалось выполнить удалённую проверку: {error}')
        else:
            data['remote'] = probe
            for key in ('scorer', 'embedding_store_configured', 'monembeddb', 'monbooru'):
                if probe.get(key) is not True:
                    issues.append(f'Проверка {key} не пройдена.')
            if not probe.get('head_sha256') or probe['head_sha256'] != probe.get('live_revision'):
                issues.append('Ревизия скорера не совпадает с активной головой.')
            if probe.get('pending'):
                issues.append('Незавершённый релиз скорера (pending).')
            if probe.get('component_pending'):
                issues.append('Незавершённая выкладка компонента (component-pending.json).')
    data['ok'] = not issues
    return data


def validation_rows(path):
    import torch
    from import_model import KIND, is_regression_checkpoint, resolve_import_threshold

    try:
        saved = torch.load(path, map_location='cpu', weights_only=True)
    except Exception as error:
        raise ValueError(f'Не удалось прочитать {path}: {error}') from error
    if (not isinstance(saved, dict) or saved.get('kind') != KIND or not is_regression_checkpoint(saved)
            or saved.get('score_mode', 'regression') != 'regression'):
        raise ValueError(f'Нужен регрессионный чекпойнт импорта: {path}')
    threshold = resolve_import_threshold(saved)
    band = saved.get('uncertainty_band')
    if band is not None and (not isinstance(band, (list, tuple)) or len(band) != 2
                             or not all(type(v) in (float, int) for v in band)
                             or not -10 <= band[0] <= threshold <= band[1] <= 10):
        raise ValueError(f'Неверный uncertainty_band в {path}')
    digest = saved.get('validation_report_sha256')
    if not isinstance(digest, str) or not re.fullmatch('[0-9a-f]{64}', digest):
        raise ValueError(f'Неверный SHA-256 отчёта в {path}')
    report = path.parent / '.import-reports' / f'{digest}.csv'
    raw = report.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f'Не совпадает SHA-256 отчёта {report}')
    rows = {}
    for row in csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))):
        if row.get('meta_validation') != '1':
            continue
        md5 = (row.get('md5') or '').strip().lower()
        if not re.fullmatch('[0-9a-f]{32}', md5) or md5 in rows:
            raise ValueError(f'Неверный или повторный MD5 в {report}')
        if row.get('score_mode', 'regression') != 'regression' or row.get('label', '') not in ('', '0', '1'):
            raise ValueError(f'Неверная строка регрессии в {report}')
        rows[md5] = row
    return rows, threshold, band


def shadow_eval(baseline, candidate):
    import torch
    from import_regressor import regression_metrics

    before, after = validation_rows(baseline), validation_rows(candidate)
    common = sorted(before[0].keys() & after[0].keys())
    if not common:
        raise ValueError('Нет общих изображений с meta_validation=1.')
    for md5 in common:
        left, right = before[0][md5], after[0][md5]
        for field in ('target_score', 'label', 'rating'):
            a, b = left.get(field) or '', right.get(field) or ''
            if field == 'target_score':
                try:
                    a, b = float(a), float(b)
                except ValueError as error:
                    raise ValueError(f'Неверный target_score для MD5 {md5}.') from error
            if a != b:
                raise ValueError(f'Не совпадает {field} для MD5 {md5} в валидационных отчётах.')

    def evaluate(rows, threshold, band):
        sample = [rows[key] for key in common]

        def scores(field):
            values = torch.tensor([float(row.get(field) or 'nan') for row in sample], dtype=torch.float64)
            if not (values.abs() <= 10).all():
                raise ValueError(f'Неверные значения {field} в отчёте.')
            return values

        match_counts = (
            torch.tensor([int(row.get('matches') or 0) for row in sample], dtype=torch.int64)
            if any(row.get('matches') not in (None, '') for row in sample) else None
        )
        metrics = regression_metrics(
            scores('import_score'), scores('target_score'), threshold=threshold, band=band,
            matches_counts=match_counts,
            binary_labels=torch.tensor([int(row.get('label') or -1) for row in sample]),
            ratings=[row.get('rating') or 'unknown' for row in sample],
        )
        result = {
            key: metrics.get(key) for key in (
                'mae', 'roc_auc', 'spearman', 'compared_spearman', 'reliable_spearman', 'reliable_kendall',
                'pos_compared_spearman', 'top10_overlap', 'auto_precision', 'uncertain_share',
            )
        }
        result['precision_at_100'] = metrics.get('precision_at_k', {}).get('100')
        result['ndcg_at_50'] = metrics.get('ndcg_at_k', {}).get('50')
        result['reliable_ndcg_at_50'] = (metrics.get('reliable_ndcg_at_k') or {}).get('50')
        result['general'] = metrics['by_rating'].get('general')
        return result

    def delta(a, b):
        if a is None or b is None:
            return None
        if isinstance(a, dict):
            return {key: delta(value, b[key]) for key, value in a.items()}
        return b - a

    left, right = evaluate(*before), evaluate(*after)
    return {'n': len(common), 'baseline': left, 'candidate': right, 'delta': delta(left, right)}


class Console:
    def __init__(self, plain=False):
        self.color = not plain and sys.stdout.isatty() and 'NO_COLOR' not in os.environ

    def paint(self, text, code):
        return f'\033[{code}m{text}\033[0m' if self.color else text

    def title(self, text):
        print(f'{self.paint("MONLEARNER", "1;36")}  /  {text}  ·  {release.HOST}', flush=True)

    def group(self, title):
        print(f'\n{self.paint(title, "1")}')

    def row(self, key, value, *, ok=None):
        mark = ' ' if ok is None else self.paint('✓' if ok else '!', '32' if ok else '33')
        print(f'  {mark}  {key:<22} {value if value is not None else "—"}', flush=True)


def remote_status(target_arch=None):
    output = release.deploy(release.INSTALL, ('status',), subprocess.DEVNULL, capture=True)
    status = json.loads(output)
    if status.get('busy'):
        raise RuntimeError('Идёт другая операция с релизом скорера. Повторите проверку позже.')
    if target_arch:
        output = release.deploy(SCORER_PROBE, (status['release'], target_arch), subprocess.DEVNULL, capture=True)
        status['binary_architecture'] = json.loads(output)
    return status


def inspect_local(args):
    with TemporaryDirectory(prefix='monctl-check-') as tmp:
        staged = Path(tmp) / 'head.safetensors'
        architecture = release.export_shared_head(args.checkpoint, args.import_checkpoint, staged, quiet=True)
        binary = args.scorer_binary.resolve() if args.scorer_binary else None
        binary_architecture = None
        if binary:
            info = release.binary_info(binary)
            binary_architecture = info.get('architecture')
            if binary_architecture != architecture:
                raise ValueError(f'Для головы v{architecture} нужен скорер v{architecture}, получен v{binary_architecture}.')
            subprocess.run([binary, '--device', 'cpu', '--head', staged, '--stream'],
                           stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, check=True, timeout=30)
        return {
            'checkpoint': None if architecture == '0.7' else str(args.checkpoint),
            'import_checkpoint': str(args.import_checkpoint),
            'architecture': architecture,
            'has_xy': architecture != '0.7',
            'import_score_mode': 'regression' if architecture in ('0.6', '0.7') else 'classification',
            'binary_architecture': binary_architecture,
            'metal_enabled': info.get('metal_enabled') if binary else None,
            'head_sha256': release.sha256(staged), 'model_fingerprint': release.model_fingerprint(staged),
            'binary_sha256': release.sha256(binary) if binary else None,
        }


def compare(local, remote):
    model_changed = local['model_fingerprint'] != remote['model_fingerprint']
    binary_changed = local['binary_sha256'] is not None and local['binary_sha256'] != remote['binary_sha256']
    hot_reload = model_changed and not binary_changed and remote.get('hot_reload') is True
    restart = ['scorer'] if binary_changed or (model_changed and not hot_reload) else []
    if model_changed:
        restart.extend(['monbooru', 'monstream'])
    return {'model_changed': model_changed, 'binary_changed': binary_changed, 'hot_reload': hot_reload, 'restart': restart}


def blocking_issues(remote, local=None):
    issues = [message for bad, message in (
        (remote['pending'], 'Незавершённый релиз: сначала выполните rollback.'),
        (remote.get('component_pending'), 'Незавершённая выкладка компонента: выполните deploy_component.py recover.'),
        (not remote['embedding_store_configured'], 'Скорер не сообщает о подключении MonEmbedDB.'),
        (not remote.get('embedding_store_reachable', False), 'Не отвечает /health MonEmbedDB.'),
        (not remote['monstream_restart_allowed'], 'Не настроено право на перезапуск monstream без пароля.'),
    ) if bad]
    head_arch = remote.get('head_architecture') or remote.get('architecture')
    if not release.score_mode_matches(head_arch, remote):
        issues.append('Режим импорта в /health не соответствует голове. Для v0.6 и v0.7 нужен import_score_mode=regression.')
    if local and local.get('architecture'):
        if local.get('binary_architecture') and remote.get('expected_device') == 'metal' and local.get('metal_enabled') is not True:
            issues.append('Для службы Metal нужен скорер с поддержкой Metal (metal_enabled=true).')
        binary_arch = local.get('binary_architecture') or remote.get('binary_architecture') or remote.get('architecture')
        if binary_arch != local['architecture']:
            issues.append(
                f"Не удалось подтвердить поддержку v{local['architecture']} активным скорером: "
                "передайте совместимый --scorer-binary."
            )
    return issues


def unpromoted_trained_warnings(args, architecture=None):
    warnings = []
    for label, active in (('X/Y', args.checkpoint), ('рекомендатель', args.import_checkpoint)):
        if active is None:
            continue
        trained = active.parent / '.trained' / active.name
        if label == 'X/Y' and trained.is_file() and (
            architecture == '0.7' or (architecture is None and args.import_checkpoint.is_file()
                                      and release.standalone_import(release.load_import_checkpoint(args.import_checkpoint)))
        ):
            continue
        if release.trained_checkpoint_differs(trained, active):
            warnings.append(f'Есть неактивированный чекпойнт {label} в {trained} (monctl использует {active}).')
    return warnings


def brief(value):
    return value[:12] if value else None


def short_release(value):
    if not value:
        return None
    head, sep, binary = value.partition('-')
    return f'{head[:10]} / {binary[:10]}' if sep and len(head) == len(binary) == 64 else value


def render(console, data):
    if local := data.get('local'):
        console.group('Кандидат')
        if local['architecture'] != '0.7':
            console.row('X/Y ↔ import', 'совместимы', ok=True)
        console.row('Архитектура', f'v{local["architecture"]} · {local["import_score_mode"]}')
        console.row('Отпечаток модели', brief(local['model_fingerprint']))
        console.row('SHA-256 головы', brief(local['head_sha256']))
        console.row('SHA-256 бинарника', brief(local['binary_sha256']) or 'использовать активный')
    if remote := data.get('remote'):
        console.group('На хосте')
        console.row('Активный релиз', short_release(remote['release']))
        if missing := remote.get('missing_previous'):
            console.row('Предыдущий релиз', f'{short_release(missing)} · каталог отсутствует, откат к нему недоступен', ok=False)
        else:
            console.row('Предыдущий релиз', short_release(remote['previous']))
        if remote['pending']:
            console.row('Точка отката', short_release(remote['pending']), ok=False)
        console.row('Ревизия: диск / HTTP', f'{brief(remote["head_sha256"])} / {brief(remote["live_revision"]) or "—"}',
                    ok=remote['head_sha256'] == remote['live_revision'])
        console.row('X/Y в HTTP', brief(remote['rating_revision']))
        console.row('Бинарник', brief(remote['binary_sha256']))
        runtime = f'v{remote["architecture"] or "?"} · {remote["live_device"] or "—"}'
        console.row('Скорер', runtime, ok=remote['scorer']['ready'])
        console.row('Горячая замена головы', 'доступна' if remote.get('hot_reload') else 'недоступна')
        console.row('Режим импорта', remote.get('import_score_mode'))
        console.row('Monbooru', f'PID {remote["monbooru"]["pid"] or "—"}', ok=remote['monbooru']['ready'])
        configured = remote['embedding_store_configured']
        reachable = remote.get('embedding_store_reachable', False)
        store_state = f"{'настроен' if configured else 'не настроен'} · /health {'OK' if reachable else 'не отвечает'}"
        console.row('MonEmbedDB', store_state, ok=configured and reachable)
        can_restart = remote['monstream_restart_allowed']
        console.row('monstream', 'перезапуск разрешён' if can_restart else 'перезапуск не разрешён', ok=can_restart)
        if 'encoders_ready' in remote:
            ready = remote['encoders_ready']
            console.row('Энкодеры', 'готовы (encoders/)' if ready else 'не загружены', ok=ready)
    if plan := data.get('plan'):
        console.group('План выкладки')
        console.row('Голова', 'обновится' if plan['model_changed'] else 'без изменений')
        console.row('Бинарник', 'обновится' if plan['binary_changed'] else 'без изменений')
        if plan['hot_reload']:
            console.row('Скорер', 'горячая замена головы, при ошибке — перезапуск')
        console.row('Перезапуск', ' → '.join(plan['restart']) or 'не требуется')
        if 'monstream' in plan['restart']:
            console.row('monstream', 'запускается заново без ожидания цикла')
    for issue in data.get('issues', []):
        console.row('Внимание', issue, ok=False)


def extract_remote_state(stage, remote_dir):
    allowed = set(STATE_EXPORT_FILES)
    extracted = []
    with TemporaryFile() as archive_file:
        subprocess.run(
            [*release.ssh_args(), shlex.join(('python3', '-c', STATE_EXPORT_WORKER, remote_dir, *ARENA_EXPORT_FILES))],
            stdin=subprocess.DEVNULL,
            stdout=archive_file,
            check=True,
            timeout=600,
        )
        archive_file.seek(0)
        with tarfile.open(fileobj=archive_file, mode='r|') as archive:
            seen = set()
            for member in archive:
                if member.name not in allowed or not member.isfile() or member.name in seen:
                    raise ValueError(f'Неожиданный файл в экспорте состояния: {member.name}')
                source = archive.extractfile(member)
                if source is None:
                    raise ValueError(f'Не удалось прочитать {member.name} из экспорта состояния')
                with source, (stage / member.name).open('wb') as target:
                    shutil.copyfileobj(source, target)
                seen.add(member.name)
                extracted.append(member.name)
    if 'ratings.csv' not in extracted:
        raise ValueError('В экспорте состояния отсутствует ratings.csv')
    return extracted


def export_csv(args):
    local_only = bool(getattr(args, 'local', False))
    arena_arg = getattr(args, 'arena_dir', None)
    remote_dir = getattr(args, 'remote_dir', None) or f'{release.REMOTE_ROOT}/.monlearner'
    use_local_state = bool(local_only or args.data or args.ratings or arena_arg or release.is_local_host())
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.monctl-', dir=out) as tmp:
        stage = Path(tmp)
        copied_sources = {}
        if use_local_state:
            scorer = release.ROOT.parent / 'monscorer'
            ratings = args.ratings or (scorer if scorer.is_dir() else release.ROOT / '.monlearner') / 'ratings.csv'
            arena_dir = arena_arg or (args.ratings.parent if args.ratings else release.ROOT / '.monlearner')
            with state_locks(ratings, arena_dir):
                shutil.copyfile(ratings, stage / 'ratings.csv')
                copied_sources['ratings.csv'] = ratings
                for name in ARENA_EXPORT_FILES:
                    candidate = arena_dir / name
                    if candidate.is_file():
                        shutil.copyfile(candidate, stage / name)
                        copied_sources[name] = candidate
            db_candidate = arena_dir / STATE_EXPORT_DB
            if db_candidate.is_file():
                backup_sqlite(db_candidate, stage / STATE_EXPORT_DB)
                copied_sources[STATE_EXPORT_DB] = db_candidate
            state_files = list(copied_sources)
        else:
            state_files = extract_remote_state(stage, remote_dir)
        with (stage / 'rows').open('w+', encoding='utf-8', newline='') as rows:
            if args.data:
                export_gallery.write_rows(args.data, rows)
            elif release.is_local_host():
                export_gallery.write_rows(Path.home() / 'mon/data', rows)
            else:
                with Path(export_gallery.__file__).open('rb') as worker:
                    subprocess.run([*release.ssh_args(), 'python3 -'],
                                   stdin=worker, stdout=rows, check=True)
            rows.seek(0)
            reader = csv.DictReader(rows)
            if reader.fieldnames != list(export_gallery.FIELDS):
                raise ValueError('Неожиданный заголовок экспорта Monbooru')
            with (stage / 'default.csv').open('w', encoding='utf-8', newline='') as default, (stage / 'import.csv').open(
                'w', encoding='utf-8', newline=''
            ) as decisions:
                writers = [csv.DictWriter(f, export_gallery.FIELDS) for f in (default, decisions)]
                for writer in writers:
                    writer.writeheader()
                for row in reader:
                    if row['gallery'] == 'default':
                        writers[0].writerow(row)
                    if row['tags']:
                        writers[1].writerow(row)
        for name in ('default.csv', 'import.csv', *state_files):
            source = copied_sources.get(name)
            if source is None or (out / name).resolve() != source.resolve():
                (stage / name).replace(out / name)
            print(out / name)
        # A writer may have created a source after we released its lock.
        if use_local_state and out.resolve() == arena_dir.resolve():
            return
        for name in STATE_EXPORT_FILES:
            if name not in state_files:
                (out / name).unlink(missing_ok=True)


def model_args(parser, *, binary=True):
    parser.add_argument('--checkpoint', type=Path, default=None, help='чекпойнт X/Y для версий до v0.7 (по умолчанию head.pt)')
    parser.add_argument('--import-checkpoint', type=Path, default=None,
                        help='чекпойнт модели импорта (по умолчанию .monlearner/import-model.pt)')
    if binary:
        parser.add_argument('--scorer-binary', type=Path,
                            help='бинарник для версии головы, например rust-infer/dist/monlearner-v0.6-metal')


def remote_repo_args(parser, *, add_local=True):
    if add_local:
        parser.add_argument('--local', action='store_true',
                            help='работать с локальными файлами вместо удалённого сервера')
    parser.add_argument('--remote-root', default=release.REMOTE_ROOT,
                        help=f'каталог репозитория на сервере (по умолчанию {release.REMOTE_ROOT})')


def should_delegate_remote(args):
    if args.mode == 'backup' and getattr(args, 'host', None):
        return True
    if (
        not DEFAULT_REMOTE_DELEGATE
        or os.environ.get('MONLEARNER_LOCAL_MONCTL') == '1'
        or release.is_local_host()
        or getattr(args, 'local', False)
    ):
        return False
    mode = args.mode
    if mode in {'check', 'deploy', 'deploy-head'}:
        if mode == 'deploy-head' and getattr(args, 'dry_run', False):
            return False
        return not any(
            getattr(args, field, None) is not None
            for field in ('checkpoint', 'import_checkpoint', 'scorer_binary')
        )
    if mode in {'doctor', 'backup'}:
        return True
    if mode == 'shadow-eval':
        return bool(getattr(args, 'remote', False) or not args.candidate.exists())
    return False


def strip_option(argv, name, *, takes_value=True):
    cleaned = []
    skip_next = False
    for item in argv:
        if skip_next:
            skip_next = False
            continue
        if item == name:
            skip_next = takes_value
            continue
        if takes_value and item.startswith(name + '='):
            continue
        cleaned.append(item)
    return cleaned


def run_on_server(argv, remote_root=None, *, host=None):
    root = remote_root or release.REMOTE_ROOT
    forwarded = strip_option(list(argv), '--remote-root', takes_value=True)
    ssh = release.ssh_args()
    if host:
        ssh = [*ssh[:-1], host]
        forwarded = strip_option(forwarded, '--host')
    if forwarded and forwarded[0] == 'shadow-eval':
        forwarded = strip_option(forwarded, '--remote', takes_value=False)
    script = (
        'import os, subprocess, sys; '
        'root = os.path.expanduser(sys.argv[1]); '
        'os.chdir(root); '
        'venv = os.path.join(root, ".venv/bin/python"); '
        'py = venv if os.path.isfile(venv) else sys.executable; '
        'env = {**os.environ, "MONLEARNER_LOCAL_HOST": "1"}; '
        'raise SystemExit(subprocess.call([py, "monbooru-streaming/monctl.py", *sys.argv[2:]], env=env))'
    )
    completed = subprocess.run(
        [*ssh, shlex.join(('python3', '-c', script, root, *forwarded))],
        timeout=None if argv[0] == 'backup' else 600,
    )
    return completed.returncode


def main(argv=None):
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description='MonLearner · управление общим Metal-скорером')
    modes = parser.add_subparsers(dest='mode', required=True)
    backups = modes.add_parser('backup', help='создать или проверить резервную копию', allow_abbrev=False)
    backup.add_arguments(backups)
    remote_repo_args(backups)
    backups.add_argument('--host', help=f'SSH-хост (по умолчанию {release.HOST})')
    export = modes.add_parser('export', help='выгрузить default.csv, import.csv, ratings.csv, Арену и dataset.sqlite3')
    export.add_argument('--output-dir', type=Path, default=Path('export'), help='каталог результата (export)')
    export.add_argument('--data', type=Path, help='читать локальные базы default/ и streaming/ вместо SSH')
    export.add_argument('--ratings', type=Path, help='путь к локальному ratings.csv')
    export.add_argument('--arena-dir', type=Path, help='локальный каталог с arena-*.csv / arena-*.json')
    export.add_argument('--local', action='store_true',
                        help='читать ratings.csv и файлы Арены локально вместо сервера')
    export.add_argument('--remote-dir', help=f'каталог .monlearner на сервере (по умолчанию {release.REMOTE_ROOT}/.monlearner)')
    status = modes.add_parser('status', help='релиз на хосте, ревизии и готовность сервисов')
    check = modes.add_parser('check', help='сверить чекпойнты и показать план без выкладки')
    diagnose = modes.add_parser('doctor', help='проверить активные чекпойнты и состояние сервисов без изменений')
    diagnose.add_argument('--remote', action='store_true', help='также проверить сервисы на хосте')
    remote_repo_args(diagnose)
    shadow = modes.add_parser('shadow-eval', help='сравнить регрессоры на общей валидационной выборке')
    shadow.add_argument('--candidate', type=Path, required=True)
    shadow.add_argument('--baseline', type=Path, default=None)
    shadow.add_argument('--remote', action='store_true', help='выполнить сравнение на удалённом сервере')
    remote_repo_args(shadow)
    for choice in (status, check, diagnose, shadow):
        choice.add_argument('--json', action='store_true', help='машиночитаемый отчёт')
    model_args(check)
    check.add_argument('--local', action='store_true', help='проверить локальные чекпойнты без SSH')
    remote_repo_args(check, add_local=False)
    publish = modes.add_parser('deploy', help='проверить, выложить, перезапустить затронутые сервисы')
    model_args(publish)
    remote_repo_args(publish)
    head = modes.add_parser('deploy-head', help='проверить и выложить только голову')
    model_args(head, binary=False)
    head.add_argument('--dry-run', action='store_true', help='экспортировать и проверить локально без SSH')
    remote_repo_args(head)
    binary = modes.add_parser('deploy-binary', help='обновить только бинарник скорера, сохранив активную голову')
    binary.add_argument('artifact', type=Path)
    encoders = modes.add_parser('deploy-encoders', help='выложить раздельные веса энкодеров (DINOv3 + SigLIP 2) в encoders/')
    encoders.add_argument('--weights-dir', type=Path, help='локальный каталог с dinov3.safetensors и siglip2-large-384.safetensors')
    modes.add_parser('restart', help='перезапустить скорер, Monbooru и monstream без смены релиза')
    modes.add_parser('rollback', help='восстановить предыдущий релиз и проверить сервисы')
    args = parser.parse_args(raw_argv)
    if args.mode == 'backup' and args.host is not None:
        if args.local or not re.fullmatch(r'[\w@][\w.@:-]*', args.host):
            parser.error('Укажите корректный --host без --local')
    if should_delegate_remote(args):
        try:
            if getattr(args, 'host', None):
                return run_on_server(raw_argv, args.remote_root, host=args.host)
            return run_on_server(raw_argv, getattr(args, 'remote_root', None))
        except (OSError, subprocess.SubprocessError) as error:
            detail = error.stderr if isinstance(error, subprocess.CalledProcessError) else None
            detail = (detail.strip().splitlines()[-1] if detail and detail.strip() else str(error))
            if getattr(args, 'json', False):
                print(json.dumps({'host': getattr(args, 'host', None) or release.HOST, 'error': detail}, ensure_ascii=False))
            else:
                print(f'Ошибка: {detail}', file=sys.stderr)
            return 1
        except KeyboardInterrupt:
            print('\nПрервано. Если выкладка уже шла, проверьте status перед повтором.', file=sys.stderr)
            return 130
    if hasattr(args, 'checkpoint') and args.checkpoint is None:
        args.checkpoint = release.ROOT / 'head.pt'
    if hasattr(args, 'import_checkpoint') and args.import_checkpoint is None:
        args.import_checkpoint = release.DEFAULT_IMPORT_CHECKPOINT
    if hasattr(args, 'baseline') and args.baseline is None:
        args.baseline = release.DEFAULT_IMPORT_CHECKPOINT
    as_json = getattr(args, 'json', False)
    console = Console(plain=as_json)
    if not as_json and args.mode != 'backup':
        console.title({'export': 'Экспорт CSV', 'check': 'Сверка', 'status': 'Состояние', 'deploy': 'Выкладка',
                       'doctor': 'Диагностика', 'shadow-eval': 'Сравнение моделей', 'deploy-head': 'Выкладка головы',
                       'deploy-binary': 'Выкладка скорера', 'deploy-encoders': 'Выкладка энкодеров',
                       'restart': 'Перезапуск', 'rollback': 'Откат'}.get(args.mode, args.mode))
    try:
        if args.mode == 'backup':
            return backup.execute(args)
        if args.mode == 'export':
            export_csv(args)
            return 0
        if args.mode == 'doctor':
            data = doctor(args.remote)
            if as_json:
                print(json.dumps(data, ensure_ascii=False))
            else:
                console.row('Модель импорта', data['local'].get('architecture'), ok=data['local']['compatible'])
                if args.remote:
                    for key, value in data['remote'].items():
                        console.row(key, value)
                for issue in data['issues']:
                    console.row('Внимание', issue, ok=False)
            return int(not data['ok'])
        if args.mode == 'shadow-eval':
            data = shadow_eval(args.baseline, args.candidate)
            print(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=None if as_json else 2))
            return 0
        if args.mode in {'check', 'status'}:
            data = {'host': release.HOST}
            if args.mode == 'check':
                data['local'] = inspect_local(args)
                if warnings := unpromoted_trained_warnings(args, data['local'].get('architecture')):
                    data['warnings'] = warnings
            if not getattr(args, 'local', False):
                local = data.get('local', {})
                target_arch = None if local.get('binary_architecture') else local.get('architecture')
                remote = data['remote'] = remote_status(target_arch)
                data['issues'] = blocking_issues(remote, data.get('local'))
                if 'local' in data:
                    data['plan'] = compare(data['local'], remote)
            if as_json:
                print(json.dumps(data, ensure_ascii=False))
            else:
                render(console, data)
                for warning in data.get('warnings', []):
                    console.row('Подсказка', warning, ok=False)
            return int(bool(data.get('issues')) or (args.mode == 'status' and not all(
                data['remote'][service]['ready'] for service in ('scorer', 'monbooru'))))
        if args.mode in {'deploy', 'deploy-head'}:
            for warning in unpromoted_trained_warnings(args):
                console.row('Внимание', warning, ok=False)
            # A path starting with "--" must stay a path when release.main parses it again.
            command = ['--import-checkpoint', str(args.import_checkpoint.absolute())]
            if args.checkpoint is not None and args.checkpoint != release.ROOT / 'head.pt':
                command.insert(0, str(args.checkpoint.absolute()))
            if args.mode == 'deploy-head' and args.dry_run:
                command.append('--dry-run')
            if args.mode == 'deploy' and args.scorer_binary:
                command += ['--scorer-binary', str(args.scorer_binary)]
            release.main(command)
        elif args.mode == 'deploy-binary':
            artifact = args.artifact.resolve()
            digest = release.sha256(artifact)
            remote = remote_status()
            if (remote['binary_sha256'] == digest and not remote['pending']
                    and not remote.get('component_pending') and remote['scorer']['ready']):
                console.row('Без изменений', 'скорер не перезапущен')
                return 0
            info = release.binary_info(artifact)
            release.check_binary_device(info, remote.get('expected_device'))
            if info.get('embedded_encoders') is False:
                release.sync_encoders()
            with artifact.open('rb') as payload:
                release.deploy(release.INSTALL, ('binary', '0', digest), payload)
        elif args.mode == 'deploy-encoders':
            uploaded = release.sync_encoders(args.weights_dir)
            if not uploaded:
                console.row('Без изменений', 'энкодеры уже актуальны')
                return 0
        elif args.mode == 'restart':
            release.deploy(release.INSTALL, ('restart',), subprocess.DEVNULL)
        elif args.mode == 'rollback':
            release.deploy(release.INSTALL, (), subprocess.DEVNULL)
        else:
            raise ValueError(f'Неизвестная команда {args.mode}')
        console.row('Готово', args.mode, ok=True)
        return 0
    except (OSError, ValueError, RuntimeError, sqlite3.Error, csv.Error, subprocess.SubprocessError, SystemExit) as error:
        detail = error.stderr if isinstance(error, subprocess.CalledProcessError) else None
        detail = (detail.strip().splitlines()[-1] if detail and detail.strip() else str(error))
        if as_json:
            print(json.dumps({'host': release.HOST, 'error': detail}, ensure_ascii=False))
        else:
            print(f'Ошибка: {detail}', file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print('\nПрервано. Если выкладка уже шла, проверьте status перед повтором.', file=sys.stderr)
        return 130


if __name__ == '__main__':
    sys.exit(main())
