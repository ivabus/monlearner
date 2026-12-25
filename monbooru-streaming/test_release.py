from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
import fcntl
import hashlib
import io
import json
from pathlib import Path
import plistlib
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

# unittest invoked with the file path from the repository root imports this as a package.
if __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import deploy_model
from deploy_model import INSTALL
from import_danbooru import (
    Monbooru, Predictor, RetryPost, SkipPost, cleanup_streaming, model_revision, pipeline, rating_signature,
)
import monctl


def head(value, **metadata):
    header = json.dumps({'__metadata__': metadata}).encode()
    return len(header).to_bytes(8, 'little') + header + value


class ImportCheckpointTest(unittest.TestCase):
    def setUp(self):
        import torch
        self.root = Path(self.enterContext(TemporaryDirectory()))
        (self.root / '.trained').mkdir()
        self.xy = self.root / 'head.pt'
        self.imp = self.root / 'import.pt'
        self.rating = {'encoder': 'fusion', 'backbone': 'fusion-v03', 'architecture_version': '0.3',
                       'head': {'x.1.weight': torch.tensor([1.]), 'y.1.weight': torch.tensor([2.])}}
        self.regressor = {'kind': 'streaming-import-v1', 'import_architecture': 'xy-style-import-regressor-v1',
                          'score_model': self.rating, 'validation_report_sha256': 'a' * 64}
        torch.save(self.rating, self.xy)
        torch.save(self.regressor, self.imp)

    def resolve(self):
        with redirect_stdout(io.StringIO()) as out:
            deploy_model.main(['--resolve-pair', str(self.xy), '--import-checkpoint', str(self.imp)])
        return json.loads(out.getvalue())

    def test_resolve_active_and_trained_regressor(self):
        import torch
        self.assertEqual(self.resolve(), dict(architecture='0.6', promote=[], import_report_sha256=None, warning=None))
        self.imp.rename(self.root / '.trained' / self.imp.name)
        torch.save(dict(self.regressor, import_architecture='kernel-ridge-import-v1'), self.imp)
        self.assertEqual(self.resolve(), dict(architecture='0.6', promote=['import'],
                                              import_report_sha256='a' * 64, warning=None))
        torch.save(dict(self.rating, encoder='old'), self.xy)
        self.assertIn('error', self.resolve())
        torch.save(self.rating, self.root / '.trained' / self.xy.name)
        self.assertEqual(self.resolve(), dict(architecture='0.6', promote=['xy', 'import'],
                                              import_report_sha256='a' * 64, warning=None))

    def test_resolve_rejects_incompatible_xy(self):
        import torch
        for change in ({'backbone': 'other'}, {'architecture_version': '0.5'}, {'encoder': 'other'},
                       {'head': {**self.rating['head'], 'y.1.weight': torch.tensor([3.])}}):
            with self.subTest(change=change):
                torch.save({**self.rating, **change}, self.xy)
                self.assertIn('error', self.resolve())
                with self.assertRaises(SystemExit):
                    deploy_model.verify_rating_head(self.imp, self.xy)

    def test_legacy_import_architectures(self):
        import torch
        for name, version in [(None, '0.3'), ('stacked-visual-moe-v1', '0.3'), ('kernel-ridge-import-v1', '0.5')]:
            with self.subTest(name=name):
                torch.save(dict(self.regressor, import_architecture=name), self.imp)
                self.assertEqual(self.resolve()['architecture'], version)

    def test_monctl_check_and_deploy_export_regressor_with_matching_binary(self):
        binary = self.root / 'monlearner-v0.6-metal'
        binary.write_bytes(b'scorer')
        args = ['--checkpoint', str(self.xy), '--import-checkpoint', str(self.imp), '--scorer-binary', str(binary)]
        payload = head(b'new', architecture='0.6', import_score_mode='regression', image_rating_widths='[]')

        def run(command, **kwargs):
            if command[0] == sys.executable:
                self.assertEqual(Path(command[1]).name, 'export_head.py')
                self.assertEqual(command[2:5], ['--architecture', '0.6', '--import-checkpoint'])
                self.assertEqual(Path(command[5]).read_bytes(), self.imp.read_bytes())
                Path(command[7]).write_bytes(payload)

        with patch.object(subprocess, 'run', side_effect=run), \
                patch.object(subprocess, 'check_output', return_value=b'{"architecture":"0.6","metal_enabled":true}'), \
                patch.object(deploy_model, 'deploy', side_effect=['{"expected_device":"metal"}', None]) as ssh, \
                redirect_stdout(io.StringIO()) as out:
            self.assertEqual(monctl.main(['check', '--local', '--json', *args]), 0)
            local = json.loads(out.getvalue())['local']
            self.assertEqual(local['architecture'], '0.6')
            self.assertEqual(local['binary_architecture'], '0.6')
            self.assertIs(local['metal_enabled'], True)
            self.assertEqual(local['import_score_mode'], 'regression')
            ssh.assert_not_called()
            self.assertEqual(monctl.main(['deploy', *args]), 0)
            self.assertEqual(ssh.call_args.args[1][:3], (hashlib.sha256(payload).hexdigest(), str(len(payload)),
                                                        deploy_model.sha256(binary)))
            with patch.object(subprocess, 'check_output', return_value=b'{"architecture":"0.6","metal_enabled":false}'), \
                    redirect_stderr(io.StringIO()) as err:
                ssh.reset_mock()
                ssh.side_effect = ['{"expected_device":"metal"}']
                self.assertEqual(monctl.main(['deploy', *args]), 1)
                self.assertIn('metal_enabled', err.getvalue())
                self.assertEqual(ssh.call_count, 1)
                self.assertEqual(ssh.call_args.args[1], ('status',))


class SmokeImageRatingTest(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        remote = {}
        exec(INSTALL.rsplit('install(*sys.argv[1:])', 1)[0], remote)
        self.targets = (vars(deploy_model), remote)

    def smoke(self, target, mode, score, *, miss=False, cached_score=None, mutate=None):
        fields = {'revision': 'rev', 'import_threshold': .5, 'import_band': [0, 1]}
        if mode is not None:
            fields['import_score_mode'] = mode

        def respond(request, **kwargs):
            route = request.selector
            if route == '/health':
                body = {'status': 'ok'}
                if mode is not None:
                    body['import_score_mode'] = mode
            elif route == '/score':
                fixture = Path(json.loads(request.data)['file'])
                body = dict(fields, sha256=hashlib.sha256(fixture.read_bytes()).hexdigest(), import_score=score)
            else:
                self.assertEqual(route, '/score-batch')
                if miss and http.call_count == 2:
                    body = {'revision': 'rev', 'results': [{'cache_miss': True}]}
                else:
                    item = dict(json.loads(request.data)[0], **fields,
                                import_score=score if cached_score is None else cached_score)
                    body = {'revision': 'rev', 'results': [item]}
            if mutate and route != '/health':
                mutate(route, body)
            return io.BytesIO(json.dumps(body).encode())

        with patch.object(target['HTTP'], 'open', side_effect=respond) as http, redirect_stdout(io.StringIO()):
            target['smoke_image_rating']('http://localhost', {}, 'rev', self.directory)
            self.assertEqual(http.call_count, 4 if miss else 2)

    def test_local_and_remote_score_ranges(self):
        invalid = [float('nan'), float('inf'), -float('inf'), True, False, '0', None]
        for target in self.targets:
            for mode in ('regression', 'classification', None):
                valid = [0, 0.5, 1]
                if mode == 'regression':
                    valid += [-10, -3.25, 5.5, 10]
                    outside = [-10.01, 10.01]
                else:
                    outside = [-0.01, 1.01]
                for score in valid:
                    with self.subTest(mode=mode, score=score):
                        self.smoke(target, mode, score)
                for score in invalid + outside:
                    with self.subTest(mode=mode, score=score), self.assertRaisesRegex(RuntimeError, 'import-score'):
                        self.smoke(target, mode, score)

    def test_cache_miss_checks_both_fresh_and_cached_scores(self):
        for target in self.targets:
            self.smoke(target, 'regression', -7, miss=True)
            for mode, bad in [('regression', 11), ('classification', -1)]:
                with self.assertRaisesRegex(RuntimeError, 'import-score'):
                    self.smoke(target, mode, bad, miss=True, cached_score=0)
                with self.assertRaisesRegex(RuntimeError, 'import-score'):
                    self.smoke(target, mode, 0, miss=True, cached_score=bad)

    def test_batch_envelope_checked_before_and_after_cache_miss(self):
        for target in self.targets:
            for change in (lambda body: body.pop('revision'), lambda body: body.update(revision='other'),
                           lambda body: body.update(results=[]), lambda body: body.update(results=[{}, {}])):
                for first in (True, False):
                    def mutate(route, body):
                        if route == '/score-batch' and bool(body['results'][0].get('cache_miss')) == first:
                            change(body)

                    with self.subTest(first=first), self.assertRaisesRegex(RuntimeError, 'batch envelope'):
                        self.smoke(target, 'regression', 0, miss=True, mutate=mutate)

    def test_fresh_and_cached_items_require_valid_mode_threshold_and_band(self):
        for target in self.targets:
            for mode, other, outside in [('classification', 'regression', 1.01), ('regression', 'classification', -11)]:
                invalid = {
                    'import_score_mode': [other, 'bad', None],
                    'import_threshold': [outside, True, float('nan'), float('inf'), None],
                    'import_band': [[0], [0, 1, 2], '01', [None, 1], [0, True], [0, float('inf')],
                                    [.6, .8], [.2, .4], [1, 0], [min(0, outside), max(1, outside)]],
                }
                for field, values in invalid.items():
                    for value in values:
                        for endpoint in ('/score', '/score-batch'):
                            def mutate(route, body):
                                if route == endpoint:
                                    item = body if route == '/score' else body['results'][0]
                                    if value is None:
                                        item.pop(field)
                                    else:
                                        item[field] = value

                            with self.subTest(field=field, value=value, mode=mode, endpoint=endpoint), \
                                    self.assertRaisesRegex(RuntimeError, 'import-score'):
                                self.smoke(target, mode, 0, miss=endpoint == '/score', mutate=mutate)


class ScorerCompatibilityTest(unittest.TestCase):
    def test_rating_signature_matches_rust_and_ignores_image_rating(self):
        import struct
        x_bytes = struct.pack('<f', 1.0)
        y_bytes = struct.pack('<f', 2.0)

        def write_head(path, ir_value, imp_value):
            tensors = [
                ('x.0.weight', x_bytes),
                ('y.0.weight', y_bytes),
                ('image_rating.0.weight', struct.pack('<f', ir_value)),
                ('import.alpha', struct.pack('<f', imp_value)),
            ]
            header, body = {}, bytearray()
            for name, raw in tensors:
                start = len(body)
                body.extend(raw)
                header[name] = {'dtype': 'F32', 'shape': [1], 'data_offsets': [start, len(body)]}
            raw_header = json.dumps(header).encode()
            path.write_bytes(len(raw_header).to_bytes(8, 'little') + raw_header + bytes(body))

        expected = hashlib.sha256(b'x.0.weight\0' + x_bytes + b'y.0.weight\0' + y_bytes).hexdigest()
        with TemporaryDirectory() as directory:
            p1, p2 = Path(directory) / 'h1.safetensors', Path(directory) / 'h2.safetensors'
            write_head(p1, 3.0, 4.0)
            write_head(p2, 99.0, 100.0)
            self.assertEqual(rating_signature(p1), expected)
            self.assertEqual(rating_signature(p2), expected)

    def test_accepts_v05_rbf_and_v03_for_rollback(self):
        args = SimpleNamespace(scorer_url='http://localhost', device='metal')
        state = Mock()
        state.scorer_fingerprint.return_value = '0.3:tracked-rating'
        health = {'device': 'metal', 'rating_revision': 'rating', 'revision': 'head',
                  'batch_limit': 8, 'cache_batch_limit': 512}
        for version, extra in [('0.3', {}), ('0.5', {'kernel_ridge': True})]:
            with self.subTest(version=version), patch('import_danbooru.scorer_request',
                                                       return_value=dict(health, architecture=version, **extra)):
                revision = model_revision(args, state)
                self.assertEqual(revision.fingerprint, '0.3:tracked-rating')
                self.assertEqual(revision.cache_batch_limit, 512)
        with patch('import_danbooru.scorer_request', return_value=dict(health, architecture='0.5')):
            with self.assertRaisesRegex(ValueError, 'no RBF import head'):
                model_revision(args, state)


class PipelineTest(unittest.IsolatedAsyncioTestCase):
    def test_only_explicit_invalid_image_is_terminal(self):
        for code in (None, 'scorer_failure'):
            self.assertIsInstance(Predictor.batch_scores({'file': '/image', 'error': 'failed', 'code': code}, '/image'), RetryPost)
        self.assertIsInstance(Predictor.batch_scores({'file': '/image', 'error': 'decode', 'code': 'invalid_image'}, '/image'), SkipPost)

    async def test_initial_import_accepts_zero_and_negative_scores(self):
        scores = {1: (0.0, 2.0), 2: (2.0, -3.0), 3: (-1.0, 2.0)}
        predictor = SimpleNamespace(batch_limit=1, predict=AsyncMock(side_effect=lambda job: scores[job.id]))
        source = Mock(upload=Mock(side_effect=lambda job: (job.id, 'uploaded')))
        state = Mock()
        with TemporaryDirectory() as directory, patch('import_danbooru.download'):
            counts = await pipeline(SimpleNamespace(dry_run=False), source, state,
                                    [({'id': i}, 0, False) for i in scores], Path(directory), 'test', predictor)
        self.assertEqual(counts, {'uploaded': len(scores)})
        self.assertEqual({call.args[0].id: call.args[0].scores for call in source.upload.call_args_list}, scores)
        source.rescore.assert_not_called()
        state.retry.assert_not_called()

    def test_terminal_cdn_http_errors_skip_post(self):
        from urllib.error import HTTPError
        from import_danbooru import Job, download
        with TemporaryDirectory() as directory:
            for code in (403, 404, 410, 451):
                job = Job(
                    {'id': 1, 'file_url': 'https://cdn.donmai.us/original/a.png', 'file_ext': 'png', 'file_size': 10},
                    0, Path(directory) / 'danbooru-1',
                )
                err = HTTPError(job.post['file_url'], code, 'gone', {}, io.BytesIO())
                with patch('import_danbooru.HTTP.open', side_effect=err):
                    with self.assertRaises(SkipPost):
                        download(job, 'test-agent')

    async def test_max_retry_attempts_drops_poison_pill(self):
        from import_danbooru import MAX_RETRY_ATTEMPTS
        predictor = SimpleNamespace(batch_limit=1, predict=AsyncMock(side_effect=RetryPost('transient')))
        source = Mock()
        state = Mock()
        with TemporaryDirectory() as directory, patch('import_danbooru.download'):
            counts = await pipeline(
                SimpleNamespace(dry_run=False), source, state,
                [({'id': 42}, MAX_RETRY_ATTEMPTS - 1, False)], Path(directory), 'test', predictor,
            )
        self.assertEqual(counts, {'skipped': 1})
        state.complete.assert_called_once()
        state.retry.assert_not_called()

    def test_deploy_component_tail_lines_and_record_preserve_previous(self):
        import deploy_component
        # Extract tail_lines and record from REMOTE snippet in an isolated namespace.
        ns = {}
        with patch.object(sys, 'argv', ['x', 'monstream', 'status', '', '0']):
            exec(compile(deploy_component.REMOTE.split("with (root / '.scorer-release.lock')")[0], '<remote>', 'exec'), ns)
        tail_lines = ns['tail_lines']
        with TemporaryDirectory() as directory:
            log = Path(directory) / 'monstream.err.log'
            lines, offset, partial = tail_lines(log, 0, b'')
            self.assertEqual((lines, offset, partial), ([], 0, b''))
            log.write_bytes(b'Monstream ready; ')
            lines, offset, partial = tail_lines(log, offset, partial)
            self.assertEqual(lines, [])
            self.assertEqual(partial, b'Monstream ready; ')
            with log.open('ab') as f:
                f.write(b'state and scorer revision verified\n')
            lines, offset, partial = tail_lines(log, offset, partial)
            self.assertEqual(lines, [b'Monstream ready; state and scorer revision verified'])
            self.assertEqual(partial, b'')

            manifest = Path(directory) / 'components.json'
            target = Path(directory) / 'script.py'
            target.write_text('v1')
            ns['manifest'] = manifest
            ns['record']('monstream', target, 'ok', previous='prev_hash_123')
            ns['record']('monstream', target, 'recovered')
            saved = json.loads(manifest.read_text())
            self.assertEqual(saved['components']['monstream']['previous_sha256'], 'prev_hash_123')


class RetentionTest(unittest.TestCase):
    def setUp(self):
        config = Path(self.enterContext(TemporaryDirectory())) / 'config.json'
        config.write_text('{"url":"http://127.0.0.1","token":"unused"}')
        self.source = Monbooru(config)

    def test_old_server_never_lists_or_deletes(self):
        source = self.source
        source.request = Mock(return_value=(200, {"paths": {"/images/{id}/guarded": {"delete": {}}}}))
        source.search_images = Mock()
        source.write_json = Mock()
        with self.assertRaises(RetryPost):
            cleanup_streaming(source, 0)
        source.search_images.assert_not_called()
        source.write_json.assert_not_called()

    def test_retention_guards_tags_categories_and_exact_cutoffs(self):
        source = self.source
        source.write_json = Mock()
        source.check_retention_api = Mock()
        source.search_images = Mock(side_effect=[[{
            'id': 1, 'sha256': 'a' * 64, 'tags': [], 'ingested_at': '2026-12-06T12:34:56Z',
        }, {
            'id': 2, 'sha256': 'b' * 64, 'tags': [], 'ingested_at': '2026-12-06T12:34:57Z',
        }], []])
        now = datetime(2026, 12, 8, 12, 34, 56, tzinfo=timezone.utc)
        self.assertEqual(cleanup_streaming(source, now.timestamp()), {'deleted': 1})
        self.assertEqual(source.search_images.call_args_list[0].kwargs['q'],
                         'id:>0 recommended:false date:<=2026-12-06 -meta:import -meta:no_import -meta:train -meta:train_import -meta:validation OR '
                         'id:>0 recommended:true date:<=2026-12-03 -meta:import -meta:no_import -meta:train -meta:train_import -meta:validation OR '
                         'id:>0 recommended:maybe date:<=2026-12-03 -meta:import -meta:no_import -meta:train -meta:train_import -meta:validation')
        source.write_json.assert_called_once_with('images/1/guarded', {
            'sha256': 'a' * 64, 'tag_category': 'meta', 'tag_name': 'train',
            'protected_tag_names': ['import', 'no_import', 'train_import', 'validation'],
            'retention_rejected_before': '2026-12-06T12:34:56+00:00',
            'retention_recommended_before': '2026-12-03T12:34:56+00:00',
        }, method='DELETE')

    def test_negative_xy_rescore_updates_tags_without_deleting(self):
        from import_danbooru import model_tags
        job = SimpleNamespace(id=1, sha256='a' * 64, scores=(-2.0, 1.0))
        desired = [dict(zip(('category', 'name'), tag.split(':', 1))) for tag in model_tags(job.scores)]
        self.source.request = Mock(return_value=(200, {'sha256': job.sha256, 'tags': []}))
        self.source.write_json = Mock(return_value=(200, desired))
        self.source.guarded_delete = Mock()
        self.assertEqual(self.source.rescore(job), 'rescored')
        self.source.guarded_delete.assert_not_called()

    def test_scheduled_cleanup_does_not_queue_tagged_image(self):
        self.source.check_retention_api = Mock()
        self.source.search_images = Mock(side_effect=[[
            {'id': 1, 'tags': [{'category': 'meta', 'name': 'train_import'}]},
            {'id': 2, 'tags': [{'category': 'meta', 'name': 'validation'}]},
        ], []])
        self.source.guarded_delete = Mock()
        self.assertFalse(cleanup_streaming(self.source, 0))
        self.source.guarded_delete.assert_not_called()


class CliTest(unittest.TestCase):
    def test_binary_deploy_checks_device_before_encoder_sync_or_upload(self):
        remote = dict(binary_sha256='old', expected_device='metal')
        with patch.object(monctl, 'remote_status', return_value=remote), \
                patch.object(subprocess, 'check_output', return_value=b'{"metal_enabled":false,"embedded_encoders":false}'), \
                patch.object(deploy_model, 'sync_encoders') as sync, patch.object(deploy_model, 'deploy') as deploy, \
                redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()) as err:
            self.assertEqual(monctl.main(['deploy-binary', __file__]), 1)
            self.assertIn('metal_enabled', err.getvalue())
            sync.assert_not_called()
            deploy.assert_not_called()
            remote['expected_device'] = 'cpu'
            self.assertEqual(monctl.main(['deploy-binary', __file__]), 0)
            sync.assert_called_once()
            deploy.assert_called_once()

    def test_check_requires_matching_binary_and_status_requires_regression(self):
        remote = dict(architecture='0.5', head_architecture='0.5', pending=None, embedding_store_configured=True,
                      embedding_store_reachable=True, monstream_restart_allowed=True, scorer={'ready': True},
                      monbooru={'ready': True})
        local = dict(architecture='0.6')
        self.assertIn('--scorer-binary', monctl.blocking_issues(remote, local)[0])
        local['binary_architecture'] = '0.6'
        self.assertEqual(monctl.blocking_issues(remote, local), [])
        remote['expected_device'] = 'metal'
        local['metal_enabled'] = False
        self.assertIn('metal_enabled', monctl.blocking_issues(remote, local)[0])
        local['metal_enabled'] = True
        self.assertEqual(monctl.blocking_issues(remote, local), [])
        remote.update(architecture='0.6', head_architecture='0.6')
        for mode, code in [(None, 1), ('classification', 1), ('regression', 0)]:
            with self.subTest(mode=mode), patch.object(monctl, 'remote_status', return_value=remote), \
                    redirect_stdout(io.StringIO()) as out:
                remote['import_score_mode'] = mode
                self.assertEqual(monctl.main(['status', '--json']), code)
                self.assertEqual(bool(json.loads(out.getvalue())['issues']), bool(code))

    def test_plan_restarts_only_for_changed_release(self):
        local = {'model_fingerprint': 'model', 'binary_sha256': None}
        remote = {**local, 'binary_sha256': 'old', 'scorer': {'ready': True}, 'monbooru': {'ready': True}}
        self.assertEqual(monctl.compare(local, remote)['restart'], [])
        self.assertFalse(monctl.compare(local, remote)['binary_changed'])
        local['binary_sha256'] = 'new'
        self.assertTrue(monctl.compare(local, remote)['binary_changed'])
        self.assertEqual(monctl.compare(local, remote)['restart'], ['scorer'])
        local['model_fingerprint'] = 'other'
        self.assertEqual(monctl.compare(local, remote)['restart'], ['scorer', 'monbooru', 'monstream'])

    def test_local_json_outputs_one_report_without_ssh(self):
        with patch.object(monctl, 'inspect_local', return_value={'model_fingerprint': 'test'}), \
                patch.object(monctl, 'remote_status') as ssh, redirect_stdout(io.StringIO()) as out:
            self.assertEqual(monctl.main(['check', '--local', '--json']), 0)
        ssh.assert_not_called()
        self.assertEqual(json.loads(out.getvalue())['local']['model_fingerprint'], 'test')


class ReleaseTest(unittest.TestCase):
    def setUp(self):
        namespace = {}
        exec(INSTALL.rsplit('install(*sys.argv[1:])', 1)[0], namespace)
        self.ns = namespace
        self.home = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.root = self.home / 'scorer'
        self.old = self.root / 'releases/bootstrap'
        self.old.mkdir(parents=True)
        (self.old / 'head.safetensors').write_bytes(head(b'old'))
        (self.old / 'scorer').write_bytes(b'binary')
        self.current = self.root / 'current'
        self.current.symlink_to(self.old)
        self.pending = self.root / 'pending'
        self.previous = self.root / 'previous'
        state = self.home / 'mon/monlearner-streaming/.monlearner'
        state.mkdir(parents=True)
        url = 'http://127.0.0.1:18457'
        (state / 'monbooru.json').write_text(json.dumps({'scorer_url': url}))
        (self.home / 'monbooru.toml').write_text(
            f'[recommendation]\nendpoint = "{url}"\nhead = "{self.current}/head.safetensors"\n')
        launcher = self.root / 'launch-scorer.sh'
        launcher.touch()
        token = self.home / 'token'
        token.write_text('test')
        agent = self.home / 'Library/LaunchAgents'
        agent.mkdir(parents=True)
        (agent / f'{namespace["SCORER"]}.plist').write_bytes(plistlib.dumps({'ProgramArguments': [
            str(launcher), '--device', 'metal', '--http', '127.0.0.1:18457', '4', str(token),
        ]}))
        self.enterContext(patch.object(Path, 'home', return_value=self.home))
        self.run_command = self.enterContext(patch.object(subprocess, 'run'))
        self.model_info = self.enterContext(patch.object(subprocess, 'check_output',
                                                        return_value=b'{"architecture":"0.3","metal_enabled":true}'))
        self.ns.update(service_pid=lambda label: None, restart=Mock(), kick_monstream=Mock(),
                       can_kick_monstream=lambda: True,
                       health=lambda *args: {'embedding_store': True}, smoke_image_rating=Mock())

    def publish(self, binary=b'', **metadata):
        payload = head(b'new', **metadata)
        self.ns['sys'] = SimpleNamespace(stdin=SimpleNamespace(buffer=io.BytesIO(payload + binary)), stderr=io.StringIO())
        digest = hashlib.sha256(binary).hexdigest() if binary else ''
        self.ns['install'](hashlib.sha256(payload).hexdigest(), str(len(payload)), digest, 'yes', 'no')

    def test_regressor_head_only_requires_v06_before_switch(self):
        with patch.object(subprocess, 'check_output', return_value=b'{"architecture":"0.5"}'):
            with self.assertRaisesRegex(RuntimeError, 'v0.6 scorer'):
                self.publish(architecture='0.6', import_score_mode='regression')
        self.assertEqual(self.current.resolve(), self.old)
        self.ns['restart'].assert_not_called()
        self.assertFalse(self.pending.is_symlink())

    def test_regressor_rollback_on_missing_or_wrong_health_mode(self):
        for live in ({'architecture': '0.6'}, {'architecture': '0.6', 'import_score_mode': 'classification'},
                     {'architecture': '0.5', 'import_score_mode': 'regression'}):
            with self.subTest(live=live):
                self.ns['health'] = lambda *args: (
                    {'architecture': '0.3'} if self.current.resolve() == self.old else dict(live, embedding_store=True)
                )
                self.ns['smoke_image_rating'].reset_mock()
                with self.assertRaisesRegex(RuntimeError, 'import_score_mode'):
                    self.publish(b'new binary', architecture='0.6', import_score_mode='regression')
                self.assertEqual(self.current.resolve(), self.old)
                self.assertFalse(self.pending.is_symlink())
                # Only the restored classifier should reach the smoke check.
                self.ns['smoke_image_rating'].assert_called_once()
                self.assertEqual(self.ns['smoke_image_rating'].call_args.kwargs['live'], {'architecture': '0.3'})

    def test_regressor_active_status_and_unchanged_release_check_mode(self):
        metadata = dict(architecture='0.6', import_score_mode='regression')
        live = dict(metadata, device='metal', embedding_store=True, image_rating=True,
                    revision=hashlib.sha256(head(b'new', **metadata)).hexdigest())
        self.ns['health'] = lambda *args: live
        with patch.object(subprocess, 'check_output', return_value=b'{"architecture":"0.6"}'):
            self.publish(**metadata)
            self.assertEqual(self.ns['smoke_image_rating'].call_args.kwargs['live']['import_score_mode'], 'regression')
            self.ns['service_pid'] = lambda label: 123
            for mode, ready in [('regression', True), ('classification', False)]:
                live['import_score_mode'] = mode
                with redirect_stdout(io.StringIO()) as out:
                    self.ns['install']('status')
                report = json.loads(out.getvalue())
                self.assertEqual(report['head_architecture'], '0.6')
                self.assertEqual(report['import_score_mode'], mode)
                self.assertEqual(report['scorer']['ready'], ready)
            with self.assertRaisesRegex(RuntimeError, 'import_score_mode'):
                self.publish(**metadata)

    def test_identical_release_is_noop(self):
        payload = head(b'old')
        digest = hashlib.sha256(payload).hexdigest()
        self.ns['health'] = lambda *args: {'revision': digest, 'device': 'metal'}
        self.ns['sys'] = SimpleNamespace(stdin=SimpleNamespace(buffer=io.BytesIO(payload)))
        self.ns['install'](digest, str(len(payload)))
        self.ns['restart'].assert_not_called()
        self.ns['kick_monstream'].assert_not_called()

    def test_metal_service_rejects_unverified_binary_before_switch(self):
        for info in (b'{"metal_enabled":false}', b'{}'):
            self.model_info.return_value = info
            binary = b'cpu only'
            self.ns['sys'] = SimpleNamespace(stdin=SimpleNamespace(buffer=io.BytesIO(binary)))
            with self.assertRaisesRegex(RuntimeError, 'metal_enabled'):
                self.ns['install']('binary', '0', hashlib.sha256(binary).hexdigest())
            with self.assertRaisesRegex(RuntimeError, 'metal_enabled'):
                self.publish(binary)
            self.assertEqual(self.current.resolve(), self.old)
            self.assertFalse(self.pending.is_symlink())
            self.ns['restart'].assert_not_called()

    def test_binary_only_preflight_uses_active_head_before_device(self):
        (self.old / 'head.safetensors').write_bytes(head(b'old', architecture='0.6'))
        self.ns['health'] = lambda *args: dict(architecture='0.6', import_score_mode='regression', embedding_store=True)
        payload = b'new binary'
        self.ns['sys'] = SimpleNamespace(stdin=SimpleNamespace(buffer=io.BytesIO(payload)))
        self.ns['install']('binary', '0', hashlib.sha256(payload).hexdigest())
        command = self.run_command.call_args.args[0]
        self.assertEqual(command[1:6], ['--architecture', '0.6', '--device', 'cpu', '--head'])
        self.assertEqual(command[6], command[0].with_name('head.safetensors'))
        self.assertEqual(command[7:], ['--stream'])

    def test_binary_only_preserves_head_and_only_restarts_scorer(self):
        payload = b'new binary'
        self.ns['sys'] = SimpleNamespace(stdin=SimpleNamespace(buffer=io.BytesIO(payload)))
        self.ns['install']('binary', '0', hashlib.sha256(payload).hexdigest())
        self.assertEqual((self.current / 'head.safetensors').read_bytes(), head(b'old'))
        self.assertEqual((self.current / 'scorer').read_bytes(), payload)
        self.ns['restart'].assert_called_once()
        self.assertTrue(self.ns['restart'].call_args.args[0].endswith(self.ns['SCORER']))
        self.ns['kick_monstream'].assert_not_called()

    def test_binary_only_requires_regression_for_active_v06_head(self):
        (self.old / 'head.safetensors').write_bytes(head(b'old', architecture='0.6', import_score_mode='regression'))
        self.ns['health'] = lambda *args: {
            'architecture': '0.6', 'embedding_store': True,
            'import_score_mode': 'regression' if self.current.resolve() == self.old else 'classification',
        }
        payload = b'incompatible binary'
        self.ns['sys'] = SimpleNamespace(stdin=SimpleNamespace(buffer=io.BytesIO(payload)))
        with self.assertRaisesRegex(RuntimeError, 'import_score_mode'):
            self.ns['install']('binary', '0', hashlib.sha256(payload).hexdigest())
        self.assertEqual(self.current.resolve(), self.old)
        self.assertFalse(self.pending.is_symlink())
        self.ns['kick_monstream'].assert_not_called()

    def test_activate_and_rollback(self):
        self.publish(b'new binary')
        self.assertEqual((self.current / 'head.safetensors').read_bytes(), head(b'new'))
        self.assertEqual((self.current / 'scorer').read_bytes(), b'new binary')
        self.assertEqual(self.previous.resolve(), self.old)
        self.assertFalse(self.pending.is_symlink())
        self.ns['install']()
        self.assertEqual(self.current.resolve(), self.old)

    def test_smoke_failure_rolls_back(self):
        self.ns['smoke_image_rating'].side_effect = [RuntimeError('bad scores'), None]
        with self.assertRaisesRegex(RuntimeError, 'bad scores'):
            self.publish()
        self.assertEqual(self.current.resolve(), self.old)
        self.assertFalse(self.pending.is_symlink())

    def test_hard_interruption_leaves_retryable_pending_release(self):
        self.ns['smoke_image_rating'].side_effect = SystemExit
        with self.assertRaises(SystemExit):
            self.publish()
        self.assertNotEqual(self.current.resolve(), self.old)
        self.assertEqual(self.pending.resolve(), self.old)
        with self.assertRaisesRegex(RuntimeError, 'Unfinished deployment'):
            self.publish()
        self.ns['restart'].side_effect = RuntimeError('launchd unavailable')
        with self.assertRaisesRegex(RuntimeError, 'launchd unavailable'):
            self.ns['install']()
        self.assertEqual(self.pending.resolve(), self.old)
        self.ns['restart'].side_effect = None
        self.ns['smoke_image_rating'].side_effect = None
        self.ns['install']()
        self.assertEqual(self.current.resolve(), self.old)
        self.assertFalse(self.pending.is_symlink())

    def test_status_compares_disk_to_running_revision(self):
        digest = hashlib.sha256(head(b'old')).hexdigest()
        self.ns['service_pid'] = lambda label: 123
        self.ns['health'] = lambda *args: {'revision': digest, 'device': 'metal', 'embedding_store': True}
        with redirect_stdout(io.StringIO()) as out:
            self.ns['install']('status')
        data = json.loads(out.getvalue())
        self.assertEqual(data['release'], 'bootstrap')
        self.assertEqual(data['scorer'], {'pid': 123, 'ready': True})
        self.assertEqual(data['binary_sha256'], hashlib.sha256(b'binary').hexdigest())

    def test_missing_previous_warns_without_blocking_binary_deploy(self):
        self.previous.symlink_to('releases/pruned')
        with redirect_stdout(io.StringIO()) as out:
            self.ns['install']('status')
        report = json.loads(out.getvalue())
        self.assertEqual(report['release'], 'bootstrap')
        self.assertIsNone(report['previous'])
        self.assertEqual(report['missing_previous'], 'pruned')
        with self.assertRaises(FileNotFoundError):
            self.ns['install']()  # No valid manual rollback target.
        self.ns['restart'].assert_not_called()
        binary = b'new binary'
        self.ns['sys'] = SimpleNamespace(stdin=SimpleNamespace(buffer=io.BytesIO(binary)))
        self.ns['install']('binary', '0', hashlib.sha256(binary).hexdigest())
        self.assertEqual(self.previous.resolve(strict=True), self.old)
        self.assertEqual((self.current / 'scorer').read_bytes(), binary)

    def test_status_ignores_importer_lock_but_respects_release_lock(self):
        importer_lock = self.home / 'mon/monlearner-streaming/.monlearner/monbooru-streaming.sqlite3.lock'
        with importer_lock.open('a') as lock, redirect_stdout(io.StringIO()) as out:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.ns['install']('status')
        self.assertEqual(json.loads(out.getvalue())['release'], 'bootstrap')
        with (self.root / '.scorer-release.lock').open('a') as lock, redirect_stdout(io.StringIO()) as out:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.ns['install']('status')
        self.assertEqual(json.loads(out.getvalue()), {'busy': True})

    def test_deploy_fails_fast_before_restart_without_permission_or_lock(self):
        self.ns['can_kick_monstream'] = lambda: False
        with self.assertRaisesRegex(RuntimeError, 'Missing non-interactive permission'):
            self.publish()
        with (self.root / '.scorer-release.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with self.assertRaisesRegex(RuntimeError, 'Another scorer release operation'):
                self.publish()
        self.ns['restart'].assert_not_called()
        self.assertEqual(self.current.resolve(), self.old)

    def test_restart_order_and_pending_guard(self):
        self.ns['install']('restart')
        restart = self.ns['restart']
        self.assertEqual(len(restart.call_args_list), 2)
        self.assertTrue(restart.call_args_list[0].args[0].endswith(self.ns['SCORER']))
        self.assertEqual(restart.call_args_list[1].args[0], self.ns['MONBOORU'])
        self.ns['smoke_image_rating'].assert_called_once()
        self.ns['kick_monstream'].assert_called_once()
        self.pending.symlink_to(self.old)
        with self.assertRaisesRegex(RuntimeError, 'Unfinished deployment'):
            self.ns['install']('restart')
        self.assertEqual(restart.call_count, 2)

    def test_launcher_uses_one_release_for_binary_and_head(self):
        # Exercise the real launcher with a harmless stand-in executable.
        binary = self.old / 'scorer'
        binary.write_text('#!/bin/sh\nprintf "%s\\n" "$0" "$MONLEARNER_WEIGHTS_DIR" "$@"\n')
        binary.chmod(0o700)
        launcher = self.root / 'launch-scorer.sh'
        launcher.write_bytes(Path(__file__).with_name(launcher.name).read_bytes())
        with subprocess.Popen(['/bin/sh', launcher, '--device', 'metal'], stdout=subprocess.PIPE, text=True) as child:
            stdout, _ = child.communicate(timeout=5)
            self.assertEqual(child.returncode, 0)
            self.assertEqual(stdout.splitlines(), [
                str(binary), str(self.root / 'encoders'), '--device', 'metal', '--head', str(self.old / 'head.safetensors'),
            ])

    def test_encoders_install_and_status_reporting(self):
        dino_bytes = b'fake-dino-weights'
        siglip_bytes = b'fake-siglip-weights'
        self.ns['ENCODERS'] = {
            'dinov3.safetensors': (len(dino_bytes), hashlib.sha256(dino_bytes).hexdigest()),
            'siglip2-large-384.safetensors': (len(siglip_bytes), hashlib.sha256(siglip_bytes).hexdigest()),
        }
        with redirect_stdout(io.StringIO()) as out:
            self.ns['install']('status')
        self.assertFalse(json.loads(out.getvalue())['encoders_ready'])

        for name, data in [('dinov3.safetensors', dino_bytes), ('siglip2-large-384.safetensors', siglip_bytes)]:
            self.ns['sys'] = SimpleNamespace(stdin=SimpleNamespace(buffer=io.BytesIO(data)))
            self.ns['install']('encoders', name, str(len(data)), hashlib.sha256(data).hexdigest())
            self.assertEqual((self.root / 'encoders' / name).read_bytes(), data)

        with redirect_stdout(io.StringIO()) as out:
            self.ns['install']('status')
        status = json.loads(out.getvalue())
        self.assertTrue(status['encoders_ready'])
        self.assertTrue(status['encoders']['dinov3.safetensors']['size_ok'])
        self.assertTrue(status['encoders']['siglip2-large-384.safetensors']['size_ok'])

    def test_select_deploy_pair_handles_trained_compatibility(self):
        import torch

        def save_xy(path, value):
            torch.save({'encoder': 'e1', 'head': {'x.0.weight': torch.tensor([float(value)])}}, path)

        def save_imp(path, xy_value, report_sha='a' * 64):
            torch.save({
                'kind': 'streaming-import-v1',
                'import_architecture': 'kernel-ridge-import-v1',
                'validation_report_sha256': report_sha,
                'score_model': {'encoder': 'e1', 'head': {'x.0.weight': torch.tensor([float(xy_value)])}},
            }, path)

        with TemporaryDirectory() as directory:
            root = Path(directory)
            active_xy, trained_xy = root / 'head.pt', root / '.trained-head.pt'
            active_imp, trained_imp = root / 'import.pt', root / '.trained-import.pt'
            save_xy(active_xy, 1)
            save_imp(active_imp, 1)

            # Both trained and compatible -> promote both
            save_xy(trained_xy, 2)
            save_imp(trained_imp, 2, 'b' * 64)
            res = deploy_model.select_deploy_pair(active_xy, trained_xy, active_imp, trained_imp)
            self.assertEqual(res['promote'], ['xy', 'import'])
            self.assertEqual(res['architecture'], '0.5')
            self.assertEqual(res['import_report_sha256'], 'b' * 64)
            self.assertIsNone(res['warning'])

            # Trained import matches active XY, but trained XY is newer/mismatched -> promote import with warning
            save_imp(trained_imp, 1, 'c' * 64)
            res = deploy_model.select_deploy_pair(active_xy, trained_xy, active_imp, trained_imp)
            self.assertEqual(res['promote'], ['import'])
            self.assertEqual(res['import_report_sha256'], 'c' * 64)
            self.assertIn('.trained/head.pt', res['warning'])

            # Only mismatched trained XY -> return error instead of silently deploying old head
            trained_imp.unlink()
            res = deploy_model.select_deploy_pair(active_xy, trained_xy, active_imp, trained_imp)
            self.assertIn('error', res)

            # Neither trained -> no promotion needed
            trained_xy.unlink()
            res = deploy_model.select_deploy_pair(active_xy, trained_xy, active_imp, trained_imp)
            self.assertEqual(res['promote'], [])
            self.assertEqual(res['architecture'], '0.5')
