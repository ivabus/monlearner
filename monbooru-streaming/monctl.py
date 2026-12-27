#!/usr/bin/env python3
"""MonLearner release CLI: compare, deploy, and operate the shared scorer."""

import argparse
import csv
import hashlib
import inspect
import io
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory

import deploy_model as release
import export_gallery

sys.path.insert(0, str(release.ROOT / 'python'))


# The release installer's status mode opens a lock file, even for a shared lock.
DOCTOR_PROBE = """
import hashlib, json, plistlib
from http.client import HTTPException
from pathlib import Path
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener
""" + inspect.getsource(release.health) + inspect.getsource(release.sha256) + """
class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None

HTTP = build_opener(ProxyHandler({}), NoRedirect())
plist = Path('/Library/LaunchDaemons/org.nixos.monlearner-scorer.plist')
if not plist.is_file():
    plist = Path.home() / 'Library/LaunchAgents/dev.ivabus.monlearner-scorer.plist'
config = plistlib.loads(plist.read_bytes())
args = config['ProgramArguments']
http = args.index('--http')
token = Path(args[http + 3]).read_text().strip()
root = Path(args[0]).resolve(strict=True).parent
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
    issues = [f'Нет чекпойнта {path}' for path in (xy, imp) if not path.is_file()]
    local = {'checkpoint': str(xy), 'import_checkpoint': str(imp), 'compatible': False}
    if not issues:
        try:
            compatible, architecture, _ = release.checkpoints_compatible(xy, imp)
            local.update(compatible=compatible, architecture=architecture)
            if not compatible:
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

        metrics = regression_metrics(
            scores('import_score'), scores('target_score'), threshold=threshold, band=band,
            binary_labels=torch.tensor([int(row.get('label') or -1) for row in sample]),
            ratings=[row.get('rating') or 'unknown' for row in sample],
        )
        result = {key: metrics.get(key) for key in ('mae', 'roc_auc', 'spearman', 'auto_precision', 'uncertain_share')}
        result['precision_at_100'] = metrics.get('precision_at_k', {}).get('100')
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


def remote_status():
    output = release.deploy(release.INSTALL, ('status',), subprocess.DEVNULL, capture=True)
    status = json.loads(output)
    if status.get('busy'):
        raise RuntimeError('Идёт другая операция с релизом скорера. Повторите проверку позже.')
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
            'checkpoint': str(args.checkpoint), 'import_checkpoint': str(args.import_checkpoint),
            'architecture': architecture,
            'import_score_mode': 'regression' if architecture == '0.6' else 'classification',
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
        issues.append('Режим импорта в /health не соответствует голове. Для v0.6 нужен import_score_mode=regression.')
    if local and local.get('architecture'):
        if local.get('binary_architecture') and remote.get('expected_device') == 'metal' and local.get('metal_enabled') is not True:
            issues.append('Для службы Metal нужен скорер с поддержкой Metal (metal_enabled=true).')
        target_arch = local.get('binary_architecture') or remote.get('architecture')
        if target_arch and target_arch != local['architecture']:
            issues.append(
                f"Архитектура кандидата v{local['architecture']} не совпадает со скорером v{target_arch}: "
                f"передайте совместимый --scorer-binary."
            )
    return issues


def unpromoted_trained_warnings(args):
    warnings = []
    for label, active in (('X/Y', args.checkpoint), ('рекомендатель', args.import_checkpoint)):
        trained = active.parent / '.trained' / active.name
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


def export_csv(args):
    scorer = release.ROOT.parent / 'monscorer'
    ratings = args.ratings or (scorer if scorer.is_dir() else release.ROOT / '.monlearner') / 'ratings.csv'
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.monctl-', dir=out) as tmp:
        stage = Path(tmp)
        shutil.copyfile(ratings, stage / 'ratings.csv')
        with (stage / 'rows').open('w+', encoding='utf-8', newline='') as rows:
            if args.data:
                export_gallery.write_rows(args.data, rows)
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
        for name in ('default.csv', 'import.csv', 'ratings.csv'):
            if name != 'ratings.csv' or (out / name).resolve() != ratings.resolve():
                (stage / name).replace(out / name)
            print(out / name)


def model_args(parser, *, binary=True):
    parser.add_argument('--checkpoint', type=Path, default=release.ROOT / 'head.pt', help='чекпойнт X/Y')
    parser.add_argument('--import-checkpoint', type=Path, default=release.DEFAULT_IMPORT_CHECKPOINT,
                        help='чекпойнт модели импорта')
    if binary:
        parser.add_argument('--scorer-binary', type=Path,
                            help='бинарник для версии головы, например rust-infer/dist/monlearner-v0.6-metal')


def main(argv=None):
    parser = argparse.ArgumentParser(description='MonLearner · управление общим Metal-скорером')
    modes = parser.add_subparsers(dest='mode', required=True)
    export = modes.add_parser('export', help='выгрузить default.csv, import.csv и ratings.csv')
    export.add_argument('--output-dir', type=Path, default=Path('export'), help='каталог результата (export)')
    export.add_argument('--data', type=Path, help='читать локальные базы default/ и streaming/ вместо SSH')
    export.add_argument('--ratings', type=Path, help='путь к исходному ratings.csv')
    status = modes.add_parser('status', help='релиз на хосте, ревизии и готовность сервисов')
    check = modes.add_parser('check', help='сверить локальные артефакты и показать план без выкладки')
    diagnose = modes.add_parser('doctor', help='проверить активные чекпойнты и состояние сервисов без изменений')
    diagnose.add_argument('--remote', action='store_true', help='также проверить сервисы на хосте')
    shadow = modes.add_parser('shadow-eval', help='сравнить регрессоры на общей валидационной выборке')
    shadow.add_argument('--candidate', type=Path, required=True)
    shadow.add_argument('--baseline', type=Path, default=release.DEFAULT_IMPORT_CHECKPOINT)
    for choice in (status, check, diagnose, shadow):
        choice.add_argument('--json', action='store_true', help='машиночитаемый отчёт')
    model_args(check)
    check.add_argument('--local', action='store_true', help='не подключаться к хосту')
    publish = modes.add_parser('deploy', help='проверить, выложить, перезапустить затронутые сервисы')
    model_args(publish)
    head = modes.add_parser('deploy-head', help='проверить и выложить только голову')
    model_args(head, binary=False)
    head.add_argument('--dry-run', action='store_true', help='экспортировать и проверить локально без SSH')
    binary = modes.add_parser('deploy-binary', help='обновить только бинарник скорера, сохранив активную голову')
    binary.add_argument('artifact', type=Path)
    encoders = modes.add_parser('deploy-encoders', help='выложить раздельные веса энкодеров (DINOv3 + SigLIP 2) в encoders/')
    encoders.add_argument('--weights-dir', type=Path, help='локальный каталог с dinov3.safetensors и siglip2-large-384.safetensors')
    modes.add_parser('restart', help='перезапустить скорер, Monbooru и monstream без смены релиза')
    modes.add_parser('rollback', help='восстановить предыдущий релиз и проверить сервисы')
    args = parser.parse_args(argv)
    as_json = getattr(args, 'json', False)
    console = Console(plain=as_json)
    if not as_json:
        console.title({'export': 'Экспорт CSV', 'check': 'Сверка', 'status': 'Состояние', 'deploy': 'Выкладка',
                       'doctor': 'Диагностика', 'shadow-eval': 'Сравнение моделей', 'deploy-head': 'Выкладка головы',
                       'deploy-binary': 'Выкладка скорера', 'deploy-encoders': 'Выкладка энкодеров',
                       'restart': 'Перезапуск', 'rollback': 'Откат'}.get(args.mode, args.mode))
    try:
        if args.mode == 'export':
            export_csv(args)
            return 0
        if args.mode == 'doctor':
            data = doctor(args.remote)
            if as_json:
                print(json.dumps(data, ensure_ascii=False))
            else:
                console.row('X/Y ↔ import', data['local'].get('architecture'), ok=data['local']['compatible'])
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
                if warnings := unpromoted_trained_warnings(args):
                    data['warnings'] = warnings
            if not getattr(args, 'local', False):
                remote = data['remote'] = remote_status()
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
            command = [str(args.checkpoint.absolute()), '--import-checkpoint', str(args.import_checkpoint.absolute())]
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
