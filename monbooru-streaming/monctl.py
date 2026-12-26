#!/usr/bin/env python3
"""MonLearner release CLI: compare, deploy, and operate the shared scorer."""

import argparse
import csv
import shutil
import sqlite3
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import deploy_model as release
import export_gallery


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


def model_args(parser):
    parser.add_argument('--checkpoint', type=Path, default=release.ROOT / 'head.pt', help='чекпойнт X/Y')
    parser.add_argument('--import-checkpoint', type=Path, default=release.DEFAULT_IMPORT_CHECKPOINT,
                        help='чекпойнт модели импорта')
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
    for choice in (status, check):
        choice.add_argument('--json', action='store_true', help='машиночитаемый отчёт')
    model_args(check)
    check.add_argument('--local', action='store_true', help='не подключаться к хосту')
    publish = modes.add_parser('deploy', help='проверить, выложить, перезапустить затронутые сервисы')
    model_args(publish)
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
                       'deploy-binary': 'Выкладка скорера', 'deploy-encoders': 'Выкладка энкодеров',
                       'restart': 'Перезапуск', 'rollback': 'Откат'}[args.mode])
    try:
        if args.mode == 'export':
            export_csv(args)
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
        if args.mode == 'deploy':
            for warning in unpromoted_trained_warnings(args):
                console.row('Внимание', warning, ok=False)
            command = [str(args.checkpoint), '--import-checkpoint', str(args.import_checkpoint)]
            if args.scorer_binary:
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
        else:
            release.deploy(release.INSTALL, ('restart',) if args.mode == 'restart' else (), subprocess.DEVNULL)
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
