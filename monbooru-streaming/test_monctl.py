import argparse
import asyncio
from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import plistlib
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch
from urllib.error import HTTPError

import torch

import deploy_model as release
import import_danbooru as stream
import monctl


class MonctlTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.xy = self.root / 'head.pt'
        self.imp = self.root / '.monlearner/import-model.pt'
        self.imp.parent.mkdir()
        self.enterContext(patch.multiple(release, ROOT=self.root, DEFAULT_IMPORT_CHECKPOINT=self.imp))
        self.enterContext(patch.object(monctl, 'DEFAULT_REMOTE_DELEGATE', False))
        self.ssh = self.enterContext(patch.object(release, 'deploy'))
        self.rating = {'encoder': 'fusion', 'head': {'x': torch.tensor([1.]), 'y': torch.tensor([-1.])}}
        self.saved = {'kind': 'streaming-import-v1', 'import_architecture': 'xy-style-import-regressor-v1',
                      'score_mode': 'regression', 'score_model': self.rating}
        torch.save(self.rating, self.xy)
        torch.save(self.saved, self.imp)

    def cli(self, *args, code=0):
        with redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()) as err:
            result = monctl.main(list(args))
        self.assertEqual(result, code, err.getvalue() or out.getvalue())
        return json.loads(out.getvalue()) if '--json' in args else out.getvalue()

    def test_only_explicit_rollback_dispatches_empty_install(self):
        with patch.object(argparse.ArgumentParser, 'parse_args', return_value=argparse.Namespace(mode='future')):
            self.cli('future', code=1)
        self.ssh.assert_not_called()
        self.cli('restart')
        self.ssh.assert_called_once_with(release.INSTALL, ('restart',), subprocess.DEVNULL)
        self.ssh.reset_mock()
        self.cli('rollback')
        self.ssh.assert_called_once_with(release.INSTALL, (), subprocess.DEVNULL)

    def test_deploy_head_local_export_and_head_only_release(self):
        header = json.dumps({'__metadata__': {'architecture': '0.6', 'import_score_mode': 'regression'}}).encode()
        payload = len(header).to_bytes(8, 'little') + header + b'weights'
        digest = hashlib.sha256(payload).hexdigest()

        def export(path, *args, architecture, quiet):
            self.assertEqual(architecture, '0.6')
            self.assertEqual(Path(args[1]).read_bytes(), self.imp.read_bytes())
            path.write_bytes(payload)

        with patch.object(release, 'export_head', side_effect=export), patch.object(release, 'ssh_args') as ssh_args:
            self.assertIn('SHA-256 ' + digest, self.cli('deploy-head', '--dry-run'))
            ssh_args.assert_not_called()
            self.ssh.assert_not_called()
            self.cli('deploy-head', '--checkpoint', str(self.xy), '--import-checkpoint', str(self.imp))
            self.ssh.assert_called_once()
            self.assertEqual(self.ssh.call_args.args[1][:3], (digest, str(len(payload)), ''))

    def test_incompatible_heads_never_export_or_deploy(self):
        torch.save(dict(self.rating, encoder='other'), self.xy)
        with patch.object(release, 'export_head') as export:
            self.cli('deploy-head', code=1)
            export.assert_not_called()
        self.assertFalse(self.cli('doctor', '--json', code=1)['ok'])
        self.ssh.assert_not_called()

    def test_head_path_cannot_enable_a_binary_upload(self):
        path = '--scorer-binary=unexpected'
        with patch.object(release, 'main') as deploy:
            self.cli('deploy-head', '--checkpoint=' + path)
        deploy.assert_called_once_with([str(Path(path).absolute()), '--import-checkpoint', str(self.imp)])

    def test_doctor_checks_local_files_and_handles_load_errors(self):
        self.assertTrue(self.cli('doctor', '--json')['local']['compatible'])
        self.xy.write_bytes(b'broken')
        self.assertTrue(self.cli('doctor', '--json', code=1)['issues'])
        self.xy.unlink()
        self.imp.unlink()
        self.assertEqual(len(self.cli('doctor', '--json', code=1)['issues']), 2)
        self.ssh.assert_not_called()

    def test_doctor_remote_executes_one_read_only_probe(self):
        launcher = self.root / 'launch-scorer.sh'
        launcher.touch()
        head = self.root / 'current/head.safetensors'
        head.parent.mkdir()
        head.write_bytes(b'active')
        token = self.root / 'token'
        token.write_text('secret')
        plist = self.root / 'Library/LaunchAgents/dev.ivabus.monlearner-scorer.plist'
        plist.parent.mkdir(parents=True)
        plist.write_bytes(plistlib.dumps({
            'ProgramArguments': [str(launcher), '--http', 'localhost:1234', '4', str(token)],
            'EnvironmentVariables': {'MONEMBEDDB_URL': 'http://localhost:5678/'},
        }))
        revision = release.sha256(head)
        requests = []

        def health(request, timeout):
            requests.append((request.get_method(), request.full_url, request.get_header('Authorization')))
            return io.BytesIO(json.dumps(dict(status='ok', revision=revision, embedding_store=True)).encode())

        def probe(script, arguments, source, *, capture):
            self.assertNotEqual(script, release.INSTALL)
            self.assertTrue(capture)
            with (patch.object(Path, 'home', return_value=self.root), patch.object(Path, 'is_file', return_value=False),
                  patch('urllib.request.build_opener', return_value=Mock(open=health)), redirect_stdout(io.StringIO()) as out):
                exec(script, {})
            return out.getvalue()

        self.ssh.side_effect = probe
        files = set(self.root.rglob('*'))
        data = self.cli('doctor', '--remote', '--json')
        self.assertTrue(data['ok'])
        self.ssh.assert_called_once()
        self.assertEqual(files, set(self.root.rglob('*')))
        self.assertCountEqual(requests, [
            ('GET', 'http://localhost:1234/health', 'Bearer secret'),
            ('GET', 'http://localhost:5678/health', None),
            ('GET', 'http://127.0.0.1:8455/health', None),
        ])
        (self.root / 'pending').symlink_to('missing-release')
        (self.root / 'component-pending.json').write_text('{}')
        pending = self.cli('doctor', '--remote', '--json', code=1)
        self.assertTrue(pending['remote']['pending'])
        self.assertTrue(pending['remote']['component_pending'])
        self.assertEqual(len(pending['issues']), 2)
        self.ssh.side_effect = None
        for change in ({'live_revision': 'stale'}, {'scorer': False}, {'monembeddb': False}, {'monbooru': False}):
            with self.subTest(change=change):
                self.ssh.return_value = json.dumps(data['remote'] | change)
                self.assertFalse(self.cli('doctor', '--remote', '--json', code=1)['ok'])

    def test_doctor_preserves_local_diagnostics_when_remote_fails(self):
        self.xy.unlink()
        for failure in ('null', 'not json', OSError('offline'), subprocess.TimeoutExpired('ssh', 5),
                        subprocess.CalledProcessError(255, 'ssh', stderr='connection refused')):
            with self.subTest(failure=failure):
                self.ssh.side_effect = None if isinstance(failure, str) else failure
                self.ssh.return_value = failure
                data = self.cli('doctor', '--remote', '--json', code=1)
                self.assertFalse(data['ok'])
                self.assertEqual(data['local']['checkpoint'], str(self.xy))
                self.assertIn(str(self.xy), data['issues'][0])
                self.assertEqual(len(data['issues']), 2)
        text = self.cli('doctor', '--remote', code=1)
        self.assertIn('connection refused', text)
        self.assertIn(str(self.xy), text)

    def report(self, path, rows, **metadata):
        raw = ('md5,meta_validation,import_score,target_score,label,rating\n' + rows).encode()
        digest = hashlib.sha256(raw).hexdigest()
        report = path.parent / '.import-reports' / f'{digest}.csv'
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_bytes(raw)
        torch.save(dict(self.saved, validation_report_sha256=digest, **metadata), path)
        return report

    def test_shadow_eval_joins_validation_rows_and_uses_each_operating_point(self):
        candidate = self.root / '.trained/import-model.pt'
        a, b, c, d = (letter * 32 for letter in 'abcd')
        self.report(self.imp, f'{a},1,1,2,1,general\n{b},1,-1,-2,0,general\n{c},0,9,0,0,general\n'
                    f'{d},1,0,0,,sensitive\n', threshold=0., uncertainty_band=[-.5, .5])
        self.report(candidate, f'{c},1,9,0,0,general\n{b},1,-2,-2,0,general\n {a.upper()} ,1,2,2.0,1,general\n',
                    threshold=2.5, uncertainty_band=[1.5, 3.])
        data = self.cli('shadow-eval', '--candidate', str(candidate), '--json')
        self.assertEqual(data['n'], 2)
        self.assertEqual(data['baseline']['auto_precision'], 1.)
        self.assertIsNone(data['candidate']['auto_precision'])
        self.assertIsNone(data['delta']['auto_precision'])
        self.assertEqual(data['delta']['uncertain_share'], .5)
        self.assertEqual(data['delta']['mae'], -1.)
        self.assertEqual(data['candidate']['precision_at_100'], .5)
        self.assertEqual(data['candidate']['roc_auc'], 1.)
        self.assertEqual(data['candidate']['spearman'], 1.)
        self.assertEqual(data['delta']['general']['recall'], -1.)
        self.ssh.assert_not_called()

    def test_shadow_eval_rejects_mismatched_ground_truth(self):
        candidate = self.root / 'candidate.pt'
        md5 = 'a' * 32
        self.report(self.imp, f'{md5},1,2,1,1,general\n')
        for field, truth in [('target_score', '2,1,general'), ('label', '1,0,general'),
                             ('label', '1,,general'), ('rating', '1,1,sensitive')]:
            with self.subTest(field=field, truth=truth):
                self.report(candidate, f'{md5.upper()},1,3,{truth}\n')
                data = self.cli('shadow-eval', '--candidate', str(candidate), '--json', code=1)
                self.assertIn(field, data['error'])
                self.assertIn(md5, data['error'])
                self.assertNotIn('delta', data)

    def test_shadow_eval_rejects_bad_hash_duplicates_and_empty_overlap(self):
        candidate = self.root / 'candidate.pt'
        row = 'a' * 32 + ',1,2,1,1,general\n'
        self.report(self.imp, row)
        args = ('shadow-eval', '--baseline', str(self.imp), '--candidate', str(candidate), '--json')
        for rows in (row + row.upper(), row.replace('a' * 32, 'b' * 32)):
            self.report(candidate, rows)
            self.assertIn('error', self.cli(*args, code=1))
        self.report(candidate, row + '\n').write_text(row)
        self.assertIn('SHA-256', self.cli(*args, code=1)['error'])
        torch.save(dict(self.saved, score_mode='classification', import_architecture='legacy'), candidate)
        self.assertIn('error', self.cli(*args, code=1))


class StreamingTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.post = dict(id=17, file_ext='jpg', file_size=123, md5='a' * 32, rating='g', tag_string='cat',
                         source='https://example.org/image', parent_id=9)
        self.tags = [dict(category='meta', name='streaming'), dict(category='quality', name='0'),
                     dict(category='style', name='-1.5')]
        self.image = dict(id=42, md5=self.post['md5'], file_type='jpeg', file_size=123, tags=self.tags, is_missing=False)
        self.api = stream.Monbooru.__new__(stream.Monbooru)
        self.api.search_images = Mock(return_value=[self.image])
        self.api.write_json = Mock(return_value=(200, {'verified': True}))
        self.api.upload = Mock(return_value=(42, 'merged'))
        self.predictor = SimpleNamespace(batch_limit=1, predict=AsyncMock(return_value=(1, 2)))
        self.state = Mock()

    async def run_job(self, *, dry_run=False, rescore=False, attempts=0):
        return await stream.pipeline(SimpleNamespace(dry_run=dry_run), self.api, self.state,
                                     [(self.post, attempts, rescore)], self.root, 'test', self.predictor)

    async def test_verified_md5_finishes_once_before_image_or_video_download(self):
        with patch.object(stream, 'download') as download:
            for ext, file_type in [('jpg', 'jpeg'), ('jpeg', 'JPG'), ('mp4', 'mp4')]:
                self.post['file_ext'], self.image['file_type'] = ext, file_type
                self.assertEqual(await self.run_job(), {'dedup_md5': 1})
                self.api.search_images.assert_called_once_with(q='md5:' + self.post['md5'], limit=2)
                self.api.write_json.assert_called_once_with('images/42/enrich', {
                    'source': 'danbooru', 'post_id': '17', 'url': f'{stream.DANBOORU}/posts/17',
                    'source_md5': self.post['md5'], 'verify': True, 'tags': ['general:cat', 'rating:general'],
                    'post_ext': ext, 'post_size': 123, 'original': self.post['source'],
                    'parent_url': f'{stream.DANBOORU}/posts/9',
                })
                self.state.complete.assert_called_once()
                self.state.reset_mock()
                self.api.search_images.reset_mock()
                self.api.write_json.reset_mock()
            download.assert_not_called()
            self.predictor.predict.assert_not_awaited()
            self.api.upload.assert_not_called()

    def test_ambiguous_missing_or_unscored_images_never_enrich(self):
        job = stream.Job(self.post, 0, self.root / 'image')
        invalid = [dict(is_missing=True), dict(md5='b' * 32), dict(file_size=124), dict(file_type='png'),
                   dict(tags=self.tags[1:]), dict(tags=self.tags[:-1]), dict(tags=self.tags + self.tags[1:])]
        invalid += [dict(tags=self.tags[:-1] + [dict(category='style', name=v)]) for v in ('nan', '11', 'bad')]
        for matches in [[], [self.image, self.image], *[[self.image | change] for change in invalid]]:
            with self.subTest(matches=matches):
                self.api.search_images.return_value = matches
                self.assertFalse(self.api.known_original(job))
        self.api.write_json.assert_not_called()

    async def test_unverified_enrich_falls_back_to_download(self):
        with patch.object(stream, 'download') as download:
            self.api.write_json.side_effect = [(200, {'verified': False}), (201, {'verified': True}),
                                               HTTPError('test', 409, 'changed', {}, None)]
            for _ in range(3):
                self.assertEqual(await self.run_job(), {'merged': 1})
            self.assertEqual(download.call_count, 3)
            self.assertEqual(self.state.complete.call_count, 3)

    async def test_uppercase_md5_is_normalized_for_dedup_download_and_upload(self):
        digest = hashlib.md5(b'original', usedforsecurity=False).hexdigest()
        self.post.update(md5=digest.upper(), file_size=8, file_url='https://cdn.donmai.us/a.jpg')
        self.image.update(md5=digest.upper(), file_size=8)
        self.assertEqual(await self.run_job(), {'dedup_md5': 1})
        self.api.search_images.assert_called_once_with(q='md5:' + digest, limit=2)
        self.assertEqual(self.api.write_json.call_args.args[1]['source_md5'], digest)
        self.post['file_size'] = None
        del self.api.upload
        self.predictor.predict.return_value = (-1.5, 0)
        self.api.request = Mock(return_value=(201, {'image': self.image}))
        with (patch.object(stream.HTTP, 'open', return_value=io.BytesIO(b'original')),
              patch.object(stream, 'multipart', wraps=stream.multipart) as multipart):
            self.assertEqual(await self.run_job(), {'imported': 1})
        self.assertEqual(multipart.call_args.args[0]['md5'], digest)
        self.assertNotIn('post_size', multipart.call_args.args[0])
        self.api.request.return_value = (200, self.image | {'file_size': None, 'sha256': 'b' * 64})
        job = stream.Job({'id': 42}, 0, self.root / 'rescore', rescore=True)
        self.api.rescore_original(job)
        self.assertEqual(job.md5, digest)

    async def test_malformed_search_retries_only_the_affected_post(self):
        del self.api.search_images
        good = self.post | {'id': 18, 'md5': 'b' * 32}

        def search(path):
            if self.post['md5'] in path:
                return 200, {'results': None}
            return 200, {'results': [self.image | {'md5': good['md5']}]}

        self.api.request = search
        with self.assertLogs(stream.LOG, 'WARNING'), patch.object(stream, 'download') as download:
            result = await stream.pipeline(SimpleNamespace(dry_run=False), self.api, self.state,
                                           [(self.post, 0, False), (good, 0, False)], self.root, 'test', self.predictor)
        self.assertEqual(result, {'retry': 1, 'dedup_md5': 1})
        self.assertEqual(self.state.retry.call_args.args[0].id, 17)
        self.assertEqual(self.state.complete.call_args.args[0].id, 18)
        download.assert_not_called()

    def test_malformed_json_and_image_responses_are_retryable(self):
        for data in (b'{', b'\xff'):
            response = io.BytesIO(data)
            response.status = 200
            with self.assertRaises(stream.RetryPost):
                stream.get_json('url', opener=Mock(open=Mock(return_value=response)))
        job = stream.Job(self.post, 0, self.root / 'image', scores=(1, 2))
        job.path.touch()
        del self.api.search_images, self.api.upload
        self.api.request = Mock()
        for body in (None, [], {}, {'results': [None]}, {'image': None}, {'id': 1, 'tags': [None]}):
            with self.subTest(body=body):
                self.api.request.return_value = (200, body)
                for action in (self.api.known_original, self.api.upload, self.api.rescore_original, self.api.rescore):
                    with self.assertRaises(stream.RetryPost):
                        action(job)
        for size in ('123', True, -1):
            self.post.update(file_size=size, file_url='https://cdn.donmai.us/a.jpg')
            with self.assertRaisesRegex(stream.RetryPost, 'file_size'):
                stream.download(job, 'test')

    async def test_invalid_scorer_envelopes_retry_single_and_batched_jobs(self):
        self.post.pop('md5')
        for limit in (1, 4):
            revision = SimpleNamespace(batch_limit=limit, cache_batch_limit=limit, scorer_revision='rev',
                                       import_score_mode='regression')
            self.predictor = stream.Predictor(SimpleNamespace(scorer_url='test', ffmpeg=None), revision)
            for body in (None, [], {'revision': 'rev', 'results': [None]}):
                with (self.subTest(limit=limit, body=body), patch.object(stream, 'download'),
                      patch.object(stream, 'scorer_request', return_value=body), self.assertLogs(stream.LOG, 'WARNING')):
                    self.assertEqual(await self.run_job(), {'retry': 1})
        self.api.upload.assert_not_called()

    async def test_dry_run_and_rescore_bypass_dedup(self):
        self.api.rescore_original = Mock()
        self.api.download_for_rescore = Mock()
        self.api.rescore = Mock(return_value='rescored')
        with patch.object(stream, 'download') as download:
            self.assertEqual(await self.run_job(dry_run=True), {'would_import': 1})
            self.assertEqual(await self.run_job(rescore=True), {'rescored': 1})
            download.assert_called_once()
        self.api.search_images.assert_not_called()
        self.api.write_json.assert_not_called()

    async def test_ffmpeg_timeout_after_unrelated_retries_then_dead_letter(self):
        self.post = {'id': 17, 'file_ext': 'mp4'}

        def download(job, user_agent):
            job.path = job.path.with_suffix('.mp4')
            job.path.touch()

        async def timeout():
            (self.root / 'danbooru-17.frame.png').write_bytes(b'partial')
            raise TimeoutError

        with (stream.state_db(None) as db, patch.object(stream, 'download', side_effect=download),
              patch.object(asyncio, 'create_subprocess_exec') as spawn, self.assertLogs(stream.LOG, 'WARNING')):
            self.state = stream.State(db, 'test')
            self.state.enqueue([self.post])
            for attempts, limit, result in [(2, 1, 'retry'), (stream.MAX_RETRY_ATTEMPTS - 1, 4, 'dead_letter')]:
                process = Mock(returncode=None, communicate=AsyncMock(side_effect=timeout), wait=AsyncMock())
                spawn.return_value = process
                self.predictor = stream.Predictor(SimpleNamespace(scorer_url='test', ffmpeg='ffmpeg'),
                                                  SimpleNamespace(batch_limit=limit, cache_batch_limit=limit,
                                                                  import_score_mode='regression'))
                self.assertEqual(await self.run_job(attempts=attempts), {result: 1})
                process.kill.assert_called_once()
                process.wait.assert_awaited_once()
                self.assertFalse(list(self.root.iterdir()))
                if result == 'retry':
                    self.assertEqual(self.state.due(10**10, 1), [(self.post, 3)])
            self.assertEqual(self.state.due(10**10, 1), [])
            self.assertEqual(db.execute('SELECT id, attempts, error FROM dead_letter').fetchall(),
                             [(17, stream.MAX_RETRY_ATTEMPTS, 'ffmpeg timed out')])

    async def test_failed_ffmpeg_removes_partial_output(self):
        job = stream.Job(self.post, 0, self.root / 'image.mp4')
        output = job.path.with_suffix('.frame.png')
        output.write_bytes(b'partial')
        process = Mock(returncode=1, communicate=AsyncMock(return_value=(None, b'decode error')))
        with (patch.object(asyncio, 'create_subprocess_exec', return_value=process),
              self.assertRaisesRegex(stream.SkipPost, 'decode error')):
            await stream.video_frame(job, 'ffmpeg')
        self.assertFalse(output.exists())


class RemoteDelegationAndLocalHostTest(unittest.TestCase):
    def test_is_local_host_and_deploy_dispatch(self):
        with patch.dict('os.environ', {}, clear=False), \
                patch.object(release.socket, 'gethostname', return_value='effundam-x.local'), \
                patch.object(release.subprocess, 'run', return_value=SimpleNamespace(stdout='ok')) as run:
            release.os.environ.pop('MONLEARNER_FORCE_SSH', None)
            release.os.environ.pop('MONLEARNER_LOCAL_HOST', None)
            self.assertTrue(release.is_local_host())
            self.assertEqual(release.deploy('print(1)', ('status',), subprocess.DEVNULL, capture=True), 'ok')
            self.assertEqual(run.call_args.args[0], [release.sys.executable, '-c', 'print(1)', 'status'])

        with patch.dict('os.environ', {}, clear=False), \
                patch.object(release.socket, 'gethostname', return_value='macbook.local'), \
                patch.object(release.os, 'uname', return_value=SimpleNamespace(nodename='macbook')), \
                patch.object(release.subprocess, 'run', return_value=SimpleNamespace(stdout='ok')) as run:
            release.os.environ.pop('MONLEARNER_FORCE_SSH', None)
            release.os.environ.pop('MONLEARNER_LOCAL_HOST', None)
            self.assertFalse(release.is_local_host())
            release.deploy('print(1)', ('status',), subprocess.DEVNULL, capture=True)
            self.assertEqual(run.call_args.args[0][:-1], release.ssh_args())

    def test_remote_delegation_defaults_and_opt_outs(self):
        with patch.object(release, 'is_local_host', return_value=False), \
                patch.object(monctl, 'run_on_server', return_value=0) as remote:
            for argv in (
                ['check'],
                ['deploy'],
                ['deploy-head'],
                ['doctor'],
                ['doctor', '--remote', '--json'],
                ['shadow-eval', '--candidate', '.monlearner/.trained/does-not-exist.pt'],
            ):
                with self.subTest(argv=argv):
                    remote.reset_mock()
                    self.assertEqual(monctl.main(argv), 0)
                    remote.assert_called_once_with(argv, release.REMOTE_ROOT)

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            xy = root / 'head.pt'
            imp = root / '.monlearner/import-model.pt'
            imp.parent.mkdir()
            rating = {'encoder': 'fusion', 'head': {'x': torch.tensor([1.]), 'y': torch.tensor([-1.])}}
            torch.save(rating, xy)
            torch.save({'kind': 'streaming-import-v1', 'import_architecture': 'xy-style-import-regressor-v1',
                        'score_mode': 'regression', 'score_model': rating}, imp)
            with patch.multiple(release, ROOT=root, DEFAULT_IMPORT_CHECKPOINT=imp), \
                    patch.object(release, 'is_local_host', return_value=False), \
                    patch.object(monctl, 'run_on_server') as remote, \
                    redirect_stdout(io.StringIO()):
                self.assertEqual(monctl.main(['doctor', '--local', '--json']), 0)
                remote.assert_not_called()
                with patch.object(release, 'is_local_host', return_value=True):
                    self.assertEqual(monctl.main(['doctor', '--json']), 0)
                    remote.assert_not_called()

    def test_run_on_server_strips_remote_root_and_sets_local_host_flag(self):
        with patch.object(subprocess, 'run', return_value=SimpleNamespace(returncode=0)) as run:
            code = monctl.run_on_server(
                ['shadow-eval', '--remote', '--remote-root', '/srv/mon', '--candidate', 'c.pt'],
                '/srv/mon',
            )
        self.assertEqual(code, 0)
        cmd = run.call_args.args[0]
        self.assertEqual(cmd[:-1], release.ssh_args())
        self.assertIn('/srv/mon', cmd[-1])
        self.assertIn('MONLEARNER_LOCAL_HOST', cmd[-1])
        self.assertNotIn('--remote-root', cmd[-1])
        self.assertNotIn('--remote', cmd[-1])
        self.assertIn('c.pt', cmd[-1])
