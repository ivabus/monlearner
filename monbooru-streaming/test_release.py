import asyncio
from contextlib import aclosing, redirect_stderr, redirect_stdout
from datetime import datetime, timezone
import fcntl
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import plistlib
import subprocess
import sys
from tempfile import TemporaryDirectory
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, urlsplit
from urllib.request import ProxyHandler, Request, build_opener

# unittest invoked with the file path from the repository root imports this as a package.
if __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import dedup_galleries
import deploy_component
import deploy_model
from deploy_model import INSTALL
from import_danbooru import (
    MAX_RETRY_ATTEMPTS, Job, KeepAliveHandler, Monbooru, NoRedirect, Predictor, RetryPost, SkipPost, State,
    cleanup_streaming, download_file, get_json, import_batch, model_revision, multipart, pipeline, rating_signature,
    retention_pass, state_db,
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

    def test_trained_warnings_hash_only_equal_sizes(self):
        args = SimpleNamespace(checkpoint=self.xy, import_checkpoint=self.imp)
        trained = self.root / '.trained' / self.xy.name
        trained.write_bytes(b'short')
        with patch.object(deploy_model, 'sha256', wraps=deploy_model.sha256) as digest:
            self.assertEqual(len(monctl.unpromoted_trained_warnings(args)), 1)
            digest.assert_not_called()
            data = self.xy.read_bytes()
            trained.write_bytes(data)
            self.assertEqual(monctl.unpromoted_trained_warnings(args), [])
            trained.write_bytes(bytes([data[0] ^ 1]) + data[1:])
            self.assertEqual(len(monctl.unpromoted_trained_warnings(args)), 1)
            self.assertEqual(digest.call_count, 4)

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


class KeepAliveTest(unittest.TestCase):
    def setUp(self):
        calls = self.calls = []

        class Handler(BaseHTTPRequestHandler):
            protocol_version = 'HTTP/1.1'

            def log_message(self, *args):
                pass

            def do_GET(self):
                body = self.rfile.read(int(self.headers.get('Content-Length', 0)))
                calls.append((self.client_address, self.path, body))
                if self.path == '/fail' or (self.path in ('/disconnect', '/bad-status') and len(calls) == 2):
                    if self.path == '/bad-status':
                        self.wfile.write(b'bad status\r\n')
                    self.close_connection = True
                    return
                data = b'{"error":"unavailable","code":"image_changed"}'
                self.send_response({'/redirect': 302, '/guard': 412}.get(self.path, 200))
                if self.path == '/redirect':
                    self.send_header('Location', '/unexpected')
                self.send_header('Content-Length', str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            do_POST = do_GET

        server = self.enterContext(ThreadingHTTPServer(('127.0.0.1', 0), Handler))
        thread = threading.Thread(target=server.serve_forever, args=(0.01,))
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(server.shutdown)
        self.pool = KeepAliveHandler()
        self.addCleanup(self.pool.close)
        self.opener = build_opener(self.pool, ProxyHandler({}), NoRedirect())
        self.url = f'http://127.0.0.1:{server.server_port}'

    def request(self, path, *args, timeout=3):
        return get_json(Request(self.url + path, *args), timeout=timeout, opener=self.opener)

    def test_disconnect_reconnects_once_and_reuses_replacement(self):
        self.request('/')
        self.assertEqual(self.request('/disconnect')[0], 200)
        self.request('/next', timeout=7)
        first, stale, fresh, reused = [call[0] for call in self.calls]
        self.assertEqual(first, stale)
        self.assertNotEqual(stale, fresh)
        self.assertEqual(fresh, reused)
        self.assertEqual(self.pool.idle[0][1].sock.gettimeout(), 7)
        with self.assertRaises(URLError):
            self.request('/fail')
        self.assertEqual([path for _, path, _ in self.calls].count('/fail'), 2)

    def test_bad_status_replays_complete_multipart(self):
        self.request('/')
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'original.webm'
            path.write_bytes(b'original video')
            body, headers = multipart({'post_id': 7}, path)
            self.assertEqual(self.request('/bad-status', body, headers)[0], 200)
        first, second = [call[2] for call in self.calls[1:]]
        self.assertIn(b'original video', first)
        self.assertEqual(len(first), int(headers['Content-Length']))
        self.assertEqual(first, second)

    def test_unread_body_discarded_and_redirect_and_api_errors_preserved(self):
        with self.opener.open(self.url + '/', timeout=3) as response:
            response.read(1)
        for path, code in (('/redirect', 302), ('/guard', 412)):
            with self.assertRaises(HTTPError) as raised:
                self.request(path)
            self.assertEqual(raised.exception.code, code)
            self.assertEqual(raised.exception.api_code, 'image_changed')
            self.assertEqual(raised.exception.reason, 'unavailable')
        self.assertNotEqual(self.calls[0][0], self.calls[1][0])
        self.assertEqual([call[1] for call in self.calls], ['/', '/redirect', '/guard'])


class PipelineTest(unittest.IsolatedAsyncioTestCase):
    def test_download_reuses_buffer_and_checks_partial_chunk(self):
        data = b'a' * (256 * 1024) + b'end'
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'image'
            response = io.BytesIO(data)
            with patch('import_danbooru.HTTP.open', return_value=response), \
                    patch.object(response, 'readinto', wraps=response.readinto) as readinto:
                self.assertEqual(download_file('url', path, hashlib.sha256()), (len(data), hashlib.sha256(data).hexdigest()))
                self.assertEqual(path.read_bytes(), data)
                self.assertEqual(readinto.call_count, 3)
                buf = readinto.call_args.args[0]
                self.assertEqual(len(buf), 256 * 1024)
                self.assertTrue(all(call.args[0] is buf for call in readinto.call_args_list))
            with patch('import_danbooru.HTTP.open', return_value=io.BytesIO(data)), \
                    patch('import_danbooru.MAX_FILE', len(data) - 1), self.assertRaises(SkipPost):
                download_file('url', path, hashlib.sha256())
            self.assertEqual(path.stat().st_size, 256 * 1024)

    async def test_cache_misses_prefetch_one_group_during_scoring(self):
        predictor = Predictor(SimpleNamespace(scorer_url='test', ffmpeg=None),
                              SimpleNamespace(batch_limit=2, cache_batch_limit=6, import_score_mode='classification'))
        jobs = [Job({'id': i}, 0, Path(f'{i}.jpg'), rescore=True, sha256=str(i)) for i in range(6)]
        loop = asyncio.get_running_loop()
        started = [asyncio.Event() for job in jobs]
        batches = []

        def download(job):
            loop.call_soon_threadsafe(started[job.id].set)
            if job.id == 3:
                raise SkipPost('unavailable')

        async def request(payloads):
            if 'file' not in payloads[0]:
                return [dict(item, cache_miss=item['sha256'] != '5', x=1, y=2) for item in payloads]
            batches.append([item['sha256'] for item in payloads])
            if len(batches) == 1:
                async with asyncio.timeout(5):
                    await started[2].wait()
                    await started[3].wait()
                self.assertFalse(started[4].is_set())
                raise RetryPost('scorer unavailable')
            return [dict(item, x=1, y=2) for item in payloads]

        predictor.request_batch = request
        source = SimpleNamespace(download_for_rescore=download)
        results = [(job.id, result) async for job, result in predictor.predict_batches(jobs, source)]
        self.assertEqual(batches, [['0', '1'], ['2'], ['4']])
        self.assertFalse(started[5].is_set())
        self.assertEqual(sorted(i for i, _ in results), list(range(6)))
        for i, result in results:
            if i in (0, 1):
                self.assertIsInstance(result, RetryPost)
            elif i == 3:
                self.assertIsInstance(result, SkipPost)
            else:
                self.assertEqual(result, (1, 2))

    async def test_mixed_batch_scores_image_while_two_video_slots_are_busy(self):
        predictor = Predictor(SimpleNamespace(scorer_url='test', ffmpeg='ffmpeg'),
                              SimpleNamespace(batch_limit=4, cache_batch_limit=4, import_score_mode='classification'))
        release, busy, image_scored = asyncio.Event(), asyncio.Event(), asyncio.Event()
        active = peak = 0
        payloads = []

        async def frame(job, ffmpeg):
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            if active == 2:
                busy.set()
            try:
                await release.wait()
                path = job.path.with_suffix('.frame.png')
                path.touch()
                return path
            finally:
                active -= 1

        async def request(items):
            payloads.extend(items)
            return [dict(item, x=1, y=2) for item in items]

        async def collect():
            results = {}
            async for job, result in predictor.predict_batches(jobs, Mock()):
                results[job.id] = result
                if job is image:
                    image_scored.set()
            return results

        predictor.request_batch = request
        with TemporaryDirectory() as directory, patch('import_danbooru.video_frame', side_effect=frame):
            root = Path(directory)
            image = Job({'id': 4}, 0, root / '4.jpg')
            videos = [Job({'id': i}, 0, root / f'{i}.{ext}', rescore=True, sha256=f'sha{i}', md5=f'md5{i}')
                      for i, ext in enumerate(('mp4', 'webm', 'mp4', 'webm'))]
            jobs = [*videos, image]
            async with asyncio.TaskGroup() as group:
                task = group.create_task(collect())
                try:
                    async with asyncio.timeout(5):
                        await busy.wait()
                        await image_scored.wait()
                    self.assertEqual(payloads, [{'file': str(image.path.absolute())}])
                finally:
                    release.set()
            self.assertEqual(peak, 2)
            self.assertEqual(task.result(), {job.id: (1, 2) for job in jobs})
            self.assertEqual(payloads[1:], [{'file': str(job.path.with_suffix('.frame.png').absolute())}
                                            for job in videos])
            self.assertEqual(list(root.iterdir()), [])

    async def test_video_backlog_does_not_delay_static_upload_or_replace_originals(self):
        loop = asyncio.get_running_loop()
        pending = [({'id': i, 'file_ext': 'mp4' if i < 12 else 'png'}, 0, False) for i in range(13)]

        def download(job, user_agent):
            job.path = job.path.with_suffix('.' + job.post['file_ext'])
            job.path.write_bytes(b'original')

        async def frame(job, ffmpeg):
            started.set()
            await release.wait()
            path = job.path.with_suffix('.frame.png')
            path.write_bytes(b'first frame')
            return path

        def upload(job):
            self.assertEqual(job.path.suffix, '.' + job.post['file_ext'])
            self.assertEqual(job.path.read_bytes(), b'original')
            if not job.is_video:
                loop.call_soon_threadsafe(uploaded.set)
            return job.id, 'imported'

        async def score(path, digest=None):
            self.assertIsNone(digest)
            self.assertEqual(path.read_bytes(), b'first frame' if path.name.endswith('.frame.png') else b'original')
            return 1, 2

        async def request(items):
            for item in items:
                await score(Path(item['file']))
            return [dict(item, x=1, y=2) for item in items]

        for limit in (1, 4):
            started, release, uploaded = asyncio.Event(), asyncio.Event(), asyncio.Event()
            predictor = Predictor(SimpleNamespace(scorer_url='test', ffmpeg='ffmpeg'),
                                  SimpleNamespace(batch_limit=limit, cache_batch_limit=limit, import_score_mode='classification'))
            predictor.score_file = score
            predictor.request_batch = request
            with self.subTest(limit=limit), TemporaryDirectory() as directory, \
                    patch('import_danbooru.download', side_effect=download), \
                    patch('import_danbooru.video_frame', side_effect=frame):
                async with asyncio.TaskGroup() as group:
                    task = group.create_task(pipeline(SimpleNamespace(dry_run=False), SimpleNamespace(upload=upload),
                                                      Mock(), pending, Path(directory), 'test', predictor))
                    try:
                        async with asyncio.timeout(5):
                            await started.wait()
                            await uploaded.wait()
                    finally:
                        release.set()
                self.assertEqual(task.result(), {'imported': len(pending)})
                self.assertEqual(list(Path(directory).iterdir()), [])

    async def test_closing_batch_cleans_up_prefetched_video_frames(self):
        predictor = Predictor(SimpleNamespace(scorer_url='test', ffmpeg='ffmpeg'),
                              SimpleNamespace(batch_limit=2, cache_batch_limit=4, import_score_mode='classification'))
        predictor.request_batch = AsyncMock(side_effect=lambda items: [dict(item, x=1, y=2) for item in items])

        async def frame(job, ffmpeg):
            path = job.path.with_suffix('.frame.png')
            path.touch()
            return path

        with TemporaryDirectory() as directory, patch('import_danbooru.video_frame', side_effect=frame) as extract:
            jobs = [Job({'id': i}, 0, Path(directory) / f'{i}.mp4', rescore=True) for i in range(4)]
            async with aclosing(predictor.predict_batches(jobs, Mock())) as results:
                self.assertEqual(await anext(results), (jobs[0], (1, 2)))
            self.assertEqual(extract.await_count, 4)
            self.assertEqual(list(Path(directory).iterdir()), [])
            predictor.request_batch.assert_awaited_once()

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
        from import_danbooru import download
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

    async def test_max_retry_attempts_archive_import_and_rescore_separately(self):
        predictor = SimpleNamespace(batch_limit=1, predict=AsyncMock(side_effect=RetryPost('transient')))
        post = {'id': 42, 'file_ext': 'jpg'}
        with state_db(None) as db, TemporaryDirectory() as directory, patch('import_danbooru.download'), \
                self.assertLogs('monbooru-streaming', 'WARNING'):
            state = State(db, 'test')
            state.enqueue([post])
            state.start_rescore('revision', 42)
            state.enqueue_rescore([42], 42)
            counts = await pipeline(
                SimpleNamespace(dry_run=False), Mock(), state,
                [(post, MAX_RETRY_ATTEMPTS - 1, False), ({'id': 42}, MAX_RETRY_ATTEMPTS - 1, True)],
                Path(directory), 'test', predictor,
            )
            self.assertEqual(counts, {'dead_letter': 2})
            self.assertEqual(db.execute('SELECT * FROM pending').fetchall(), [])
            self.assertEqual(db.execute('SELECT * FROM rescore_pending').fetchall(), [])
            rows = db.execute('SELECT id, post, attempts, error, failed_at FROM dead_letter ORDER BY id').fetchall()
            self.assertEqual([(key, json.loads(data)) for key, data, *_ in rows],
                             [(-42, {'id': 42, 'rescore': True}), (42, post)])
            for _, _, attempts, error, failed_at in rows:
                self.assertEqual((attempts, error), (MAX_RETRY_ATTEMPTS, 'transient'))
                self.assertGreater(failed_at, 0)

    async def test_discovery_reserves_quarter_and_backfills_unused_slots(self):
        for limit, new_count in [(5, 2), (5, 1), (5, 0), (2, 1)]:
            with self.subTest(limit=limit, new_count=new_count), state_db(None) as db, \
                    patch('import_danbooru.danbooru_posts', return_value=[{'id': 11 + i} for i in range(new_count)]) as fetch, \
                    patch('import_danbooru.process_batch') as process:
                state = State(db, 'test')
                state.enqueue([{'id': i} for i in range(1, 11)])
                with db:
                    db.execute('UPDATE pending SET attempts=3')
                headers = {'User-Agent': 'test'}
                await import_batch(SimpleNamespace(limit=limit), None, state, headers, None)
                fetch.assert_called_once_with(10, (limit + 3) // 4, headers)
                jobs = process.await_args.args[3]
                self.assertEqual(len(jobs), limit)
                self.assertEqual([post['id'] for post, attempts, _ in jobs if not attempts],
                                 list(range(11, 11 + new_count)))
                self.assertEqual(state.last_id, 10 + new_count)

    async def test_single_slot_prioritizes_due_retry_then_resumes_discovery(self):
        with state_db(None) as db, patch('import_danbooru.danbooru_posts', return_value=[{'id': 3}]) as fetch, \
                patch('import_danbooru.process_batch') as process:
            state = State(db, 'test')
            state.enqueue([{'id': 1}, {'id': 2}])
            with db:
                db.execute('UPDATE pending SET attempts=3 WHERE id=2')
            args = SimpleNamespace(limit=1)
            headers = {'User-Agent': 'test'}
            for expected in [({'id': 2}, 3, False), ({'id': 1}, 0, False)]:
                await import_batch(args, None, state, headers, None)
                self.assertEqual(process.await_args.args[3], [expected])
                fetch.assert_not_called()
                state.complete(Job(expected[0], expected[1], Path('unused')))
            await import_batch(args, None, state, headers, None)
            fetch.assert_called_once_with(2, 1, headers)
            self.assertEqual(process.await_args.args[3], [({'id': 3}, 0, False)])

    def test_deploy_component_tail_lines_and_record_preserve_previous(self):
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


class ComponentReleaseTest(unittest.TestCase):
    def test_recover_after_recording_candidate_keeps_original_previous(self):
        home = Path(self.enterContext(TemporaryDirectory()))
        definitions, body = deploy_component.REMOTE.split("with (root / '.scorer-release.lock')", 1)
        transaction = compile("with (root / '.scorer-release.lock')" + body, '<remote>', 'exec')
        candidate = b'print("candidate")\n'
        candidate_sha = hashlib.sha256(candidate).hexdigest()
        ns = {}
        with patch.object(Path, 'home', return_value=home), \
                patch.object(sys, 'argv', ['x', 'monstream', 'deploy', candidate_sha, str(len(candidate))]):
            exec(compile(definitions, '<remote>', 'exec'), ns)
        ns['root'].mkdir(parents=True)
        target = ns['targets']['monstream']
        target.parent.mkdir(parents=True)
        target.write_bytes(b'print("active")\n')
        original_sha = ns['digest'](target)
        previous_artifact = b'print("previous")\n'
        previous_sha = hashlib.sha256(previous_artifact).hexdigest()
        previous_backup = target.with_name('.deploy-backup-' + previous_sha)
        previous_backup.write_bytes(previous_artifact)
        record = ns['record']
        record('monstream', target, 'verified', previous=previous_sha)
        original_record = ns['get_manifest']()['components']['monstream']

        def stop_after_record(*args, **kwargs):
            record(*args, **kwargs)
            raise SystemExit

        ns.update(record=stop_after_record, launch=Mock(return_value='verified'),
                  sys=SimpleNamespace(stdin=SimpleNamespace(buffer=io.BytesIO(candidate))))
        with patch.object(subprocess, 'run'), self.assertRaises(SystemExit):
            exec(transaction, ns)
        self.assertEqual(json.loads(ns['journal'].read_text())['previous_record'], original_record)
        self.assertEqual(ns['get_manifest']()['components']['monstream']['previous_sha256'], original_sha)
        self.assertEqual(ns['digest'](target), candidate_sha)

        ns.update(action='recover', record=record)
        exec(transaction, ns)
        restored = ns['get_manifest']()['components']['monstream']
        self.assertEqual(restored['sha256'], original_sha)
        self.assertEqual(restored['previous_sha256'], previous_sha)
        self.assertTrue(previous_backup.is_file())
        self.assertEqual(ns['digest'](target), original_sha)
        self.assertFalse(ns['journal'].exists())


class RetentionTest(unittest.TestCase):
    def setUp(self):
        config = Path(self.enterContext(TemporaryDirectory())) / 'config.json'
        config.write_text('{"url":"http://127.0.0.1","token":"unused"}')
        self.source = Monbooru(config)
        self.root = config.parent.resolve()

    def test_id_search_skips_unused_total(self):
        self.source.request = Mock(return_value=(200, {'results': [{'id': 1}]}))
        self.assertEqual(self.source.image_ids(limit=1), [1])
        params = parse_qs(urlsplit(self.source.request.call_args.args[0]).query)
        self.assertEqual(params['include_total'], ['false'])

    def test_merge_requires_both_scores_before_removing_obsolete_tags(self):
        job = Job({'id': 7}, 0, self.root / 'file.jpg', scores=(1, 2))
        job.path.touch()
        tags = [{'category': 'meta', 'name': 'streaming'}, {'category': 'style', 'name': '1'},
                {'category': 'quality', 'name': '3'}]
        self.source.request = Mock(return_value=(200, {'image': {'id': 8, 'tags': tags}}))
        self.source.write_json = Mock()
        with self.assertRaisesRegex(RetryPost, 'both new scores'):
            self.source.upload(job)
        self.source.write_json.assert_not_called()
        tags.append({'category': 'quality', 'name': '2'})
        self.assertEqual(self.source.upload(job), (8, 'merged'))
        self.source.write_json.assert_called_once_with('images/8/tags', {'tags': ['quality:3']}, method='DELETE')

    def test_created_image_requires_both_scores(self):
        job = Job({"id": 7}, 0, self.root / "file.jpg", scores=(1, 2))
        job.path.touch()
        tags = [{"category": "meta", "name": "streaming"}, {"category": "style", "name": "1"}]
        self.source.write_json = Mock()
        self.source.request = Mock(return_value=(201, {"image": {"id": 8, "tags": tags}}))
        with self.assertRaisesRegex(RetryPost, "both new scores"):
            self.source.upload(job)
        tags.append({"category": "quality", "name": "2"})
        self.assertEqual(self.source.upload(job), (8, "imported"))
        self.source.write_json.assert_not_called()

    def test_dedup_repairs_incomplete_last_journal_line(self):
        config = self.root / "galleries.toml"
        for name in ("default", "streaming"):
            (self.root / name).mkdir()
        config.write_text("".join(
            f'[[galleries]]\nname = "{name}"\ngallery_path = "{self.root / name}"\n'
            for name in ("default", "streaming")
        ))
        args = SimpleNamespace(api_config=None, gallery_config=config, journal=self.root / "journal.jsonl",
                               plan=self.root / "plan.jsonl", limit=0)
        rows = [dict(streaming=i, default=i + 2, sha256=f"{i:064x}", reason="eligible") for i in (1, 2)]
        args.plan.write_text("".join(json.dumps(row) + "\n" for row in rows))
        completed = json.dumps({**rows[0], "status": "deleted", "added": []}).encode()
        for tail in (b'\n{"streaming": 2, "status": "', b""):
            with self.subTest(tail=tail), \
                    patch.object(dedup_galleries, "API") as api, \
                    patch.object(dedup_galleries, "dedup", return_value=("already_absent", [])) as dedup, \
                    patch.object(dedup_galleries.time, "sleep"), redirect_stdout(io.StringIO()):
                api.return_value.request.return_value = {"paths": {"/images/{id}/guarded": {"delete": {}}}}
                args.journal.write_bytes(completed + tail)
                dedup_galleries.apply(args)
                dedup_galleries.apply(args)
                dedup.assert_called_once()
                self.assertEqual(dedup.call_args.args[1], rows[1])
                self.assertEqual([json.loads(line) for line in args.journal.read_text().splitlines()], [
                    {**rows[0], "status": "deleted", "added": []},
                    {**rows[1], "status": "already_absent", "added": []},
                ])

    def test_dedup_needs_confirmed_streaming_tag_on_destination(self):
        roots = {gallery: self.root / gallery for gallery in ('streaming', 'default')}
        for root in roots.values():
            root.mkdir()
            (root / 'file').write_bytes(b'image')
        api = Mock()
        api.image.side_effect = lambda gallery, *_: dict(canonical_path=str(roots[gallery] / 'file'), aliases=[], tags=[])
        row = dict(streaming=1, default=2, sha256=hashlib.sha256(b'image').hexdigest())
        with self.assertRaisesRegex(dedup_galleries.Skip, 'streaming_tag_missing'):
            dedup_galleries.dedup(api, row, roots)
        api.request.assert_called_once()
        self.assertEqual(api.request.call_args.args[:2], ('default', 'images/2/tags'))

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
        source.write_json = Mock(return_value=(204, None))
        source.check_retention_api = Mock()
        source.search_images = Mock(side_effect=[[{
            'id': 1, 'sha256': 'a' * 64, 'tags': [], 'ingested_at': '2026-12-06T12:34:56Z',
        }, {
            'id': 2, 'sha256': 'b' * 64, 'tags': [], 'ingested_at': '2026-12-06T12:34:57Z',
        }], []])
        now = datetime(2026, 12, 8, 12, 34, 56, tzinfo=timezone.utc)
        self.assertEqual(cleanup_streaming(source, now.timestamp()), {'deleted': 1})
        excluded = '-meta:import -meta:no_import -meta:train -meta:train_import -meta:validation'
        self.assertEqual(source.search_images.call_args_list[0].kwargs['q'],
                         f'id:>0 recommended:false date:<=2026-12-06T23:59:59Z {excluded} OR '
                         f'id:>0 recommended:true date:<=2026-12-03T23:59:59Z {excluded} OR '
                         f'id:>0 recommended:maybe date:<=2026-12-03T23:59:59Z {excluded}')
        source.write_json.assert_called_once_with('images/1/guarded', {
            'sha256': 'a' * 64, 'tag_category': 'meta', 'tag_name': 'train',
            'protected_tag_names': ['import', 'no_import', 'train_import', 'validation'],
            'retention_rejected_before': '2026-12-06T12:34:56+00:00',
            'retention_recommended_before': '2026-12-03T12:34:56+00:00',
        }, method='DELETE')

    def test_retention_skips_unscored_videos_and_advances_cursor(self):
        source = self.source
        source.check_retention_api = Mock()
        source.guarded_delete = Mock(return_value='deleted')
        image = dict(sha256='a' * 64, tags=[], ingested_at='2026-12-01T00:00:00Z')
        source.search_images = Mock(side_effect=[[
            dict(image, id=1, file_type='mp4', recommended=None),
            dict(image, id=2, file_type='webm', recommended=None),
        ], [
            dict(image, id=3, file_type='webm', recommended='false'),
            dict(image, id=4, file_type='mp4', recommended='maybe'),
        ], []])
        now = datetime(2026, 12, 8, tzinfo=timezone.utc)
        self.assertEqual(retention_pass(source, now.timestamp()), ({'deleted': 2}, 0))
        self.assertIn('id:>2 ', source.search_images.call_args_list[1].kwargs['q'])
        self.assertEqual([call.args[0] for call in source.guarded_delete.call_args_list], [3, 4])

    def test_retention_advances_past_changed_and_protected_video_and_reports_kept_files(self):
        source = self.source
        source.check_retention_api = Mock()
        page = [dict(id=i, sha256='a' * 64, tags=[], ingested_at='2026-12-01T00:00:00Z', file_type=ext)
                for i, ext in enumerate(('jpg', 'mp4', 'png', 'jpeg'), 1)]
        source.search_images = Mock(side_effect=[page, []])
        changed = HTTPError('url', 412, 'changed', {}, None)
        changed.api_code = 'image_changed'
        protected = HTTPError('url', 412, 'protected', {}, None)
        protected.api_code = 'image_protected'
        source.write_json = Mock(side_effect=[changed, protected, (200, {'kept_changed_files': 2}), (204, None)])
        now = datetime(2026, 12, 8, tzinfo=timezone.utc)
        with self.assertLogs('monbooru-streaming', 'WARNING'):
            counts, after = retention_pass(source, now.timestamp())
        self.assertEqual(counts, dict(changed=1, protected=1, kept_changed_files=1, deleted=1))
        self.assertEqual(after, 0)
        self.assertIn('id:>4 ', source.search_images.call_args.kwargs['q'])
        self.assertEqual(source.write_json.call_args_list[1].args[1]['retention_recommended_before'],
                         '2026-12-03T00:00:00+00:00')

    def test_retention_budget_resumes_after_changed_candidate(self):
        source = self.source
        source.check_retention_api = Mock()
        source.search_images = Mock(return_value=[
            dict(id=i, sha256='a' * 64, tags=[], ingested_at='2026-12-01T00:00:00Z') for i in (7, 8)
        ])
        changed = HTTPError('url', 412, 'changed', {}, None)
        changed.api_code = 'image_changed'
        source.write_json = Mock(side_effect=changed)
        now = datetime(2026, 12, 8, tzinfo=timezone.utc)
        with patch('import_danbooru.time') as clock:
            clock.monotonic.side_effect = [0, 1, 60]
            self.assertEqual(retention_pass(source, now.timestamp(), after=6, budget=60), ({'changed': 1}, 7))
        source.write_json.assert_called_once()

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
    def test_ssh_multiplexing_for_deploy_component_and_export(self):
        def run(command, **kwargs):
            if command[-1] == 'python3 -':
                kwargs['stdout'].write(','.join(monctl.export_gallery.FIELDS) + '\n')
            return subprocess.CompletedProcess(command, 0)

        with TemporaryDirectory() as directory, patch.object(subprocess, 'run', side_effect=run) as ssh, \
                patch.dict('os.environ', MONLEARNER_FORCE_SSH='1'), \
                patch.object(sys, 'argv', ['deploy_component.py', 'status']), redirect_stdout(io.StringIO()):
            deploy_model.deploy(INSTALL, ('status',), subprocess.DEVNULL)
            deploy_component.main()
            monctl.export_csv(SimpleNamespace(output_dir=Path(directory), ratings=Path(__file__), data=None))
        self.assertEqual(ssh.call_count, 3)
        for call in ssh.call_args_list:
            command = call.args[0]
            self.assertEqual(command[:-1], deploy_model.ssh_args())
            self.assertEqual((command[0], command[-2]), ('ssh', deploy_model.HOST))
            for option in ('BatchMode=yes', 'ConnectTimeout=5', 'ControlMaster=auto',
                           'ControlPersist=120', 'ControlPath=~/.ssh/mon-%C'):
                self.assertEqual(command[command.index(option) - 1], '-o')

    def test_component_status_runs_locally_on_deploy_host(self):
        with patch.dict('os.environ', MONLEARNER_LOCAL_HOST='0', MONLEARNER_FORCE_SSH='0'), \
                patch.object(deploy_model.socket, 'gethostname', return_value=deploy_model.HOST), \
                patch.object(sys, 'argv', ['deploy_component.py', 'status']), \
                patch.object(subprocess, 'run') as run:
            deploy_component.main()
        self.assertEqual(run.call_args.args[0],
                         [sys.executable, '-c', deploy_component.REMOTE, '', 'status', '', '0'])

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
        remote['hot_reload'] = True
        self.assertFalse(monctl.compare(local, remote)['hot_reload'])
        local['binary_sha256'] = remote['binary_sha256']
        plan = monctl.compare(local, remote)
        self.assertTrue(plan['hot_reload'])
        self.assertEqual(plan['restart'], ['monbooru', 'monstream'])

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

    def enable_reload(self, *, status=200, revision=None):
        live = dict(hot_reload=True, revision=deploy_model.sha256(self.old / 'head.safetensors'),
                    device='metal', image_rating=True, embedding_store=True)
        self.ns['health'] = lambda *args: live

        def restart(label, ready):
            if label != self.ns['MONBOORU']:
                live['revision'] = deploy_model.sha256(self.current / 'head.safetensors')
                self.assertTrue(ready())

        self.ns['restart'].side_effect = restart

        def respond(request, **kwargs):
            self.assertEqual(request.full_url, 'http://127.0.0.1:18457/admin/reload-head')
            self.assertEqual(request.get_method(), 'POST')
            self.assertEqual(request.get_header('Authorization'), 'Bearer test')
            self.assertEqual(request.get_header('Content-type'), 'application/json')
            self.assertEqual(self.pending.resolve(strict=True), self.old)
            path = self.current.resolve(strict=True) / 'head.safetensors'
            self.assertNotEqual(path.parent, self.old)
            self.assertEqual(json.loads(request.data), {'head': str(path)})
            if status != 200:
                raise HTTPError(request.full_url, status, 'failed', {}, io.BytesIO())
            live['revision'] = revision or deploy_model.sha256(path)
            reply = io.BytesIO(json.dumps(dict(ok=True, revision=live['revision'])).encode())
            reply.status = 200
            return reply

        return self.enterContext(patch.object(self.ns['HTTP'], 'open', side_effect=respond))

    def test_hot_reload_head_after_switch_preserves_smoke_and_downstream_restarts(self):
        post = self.enable_reload()
        with redirect_stdout(io.StringIO()) as out:
            self.ns['install']('status')
        self.assertTrue(json.loads(out.getvalue())['hot_reload'])
        self.publish()
        post.assert_called_once()
        self.ns['restart'].assert_called_once()
        self.assertEqual(self.ns['restart'].call_args.args[0], self.ns['MONBOORU'])
        self.ns['kick_monstream'].assert_called_once()
        self.ns['smoke_image_rating'].assert_called_once()
        self.assertEqual(self.ns['smoke_image_rating'].call_args.args[2], deploy_model.sha256(self.current / 'head.safetensors'))
        self.assertEqual(self.previous.resolve(), self.old)
        self.assertFalse(self.pending.is_symlink())

    def test_hot_reload_failure_or_wrong_revision_falls_back_to_launchd(self):
        for kwargs in (dict(status=422), dict(revision='other')):
            with self.subTest(kwargs=kwargs):
                post = self.enable_reload(**kwargs)
                self.publish()
                post.assert_called_once()
                restart = self.ns['restart']
                self.assertEqual(restart.call_count, 2)
                self.assertTrue(restart.call_args_list[0].args[0].endswith(self.ns['SCORER']))
                self.assertEqual(restart.call_args_list[1].args[0], self.ns['MONBOORU'])
                self.assertFalse(self.pending.is_symlink())
                self.ns['install']()
                restart.reset_mock()

    def test_binary_update_never_hot_reloads(self):
        post = self.enable_reload()
        self.publish(b'new binary')
        post.assert_not_called()
        self.assertTrue(self.ns['restart'].call_args_list[0].args[0].endswith(self.ns['SCORER']))

    def test_legacy_scorer_restarts_without_requesting_reload(self):
        with patch.object(self.ns['HTTP'], 'open') as post:
            self.publish()
        post.assert_not_called()
        self.assertTrue(self.ns['restart'].call_args_list[0].args[0].endswith(self.ns['SCORER']))

    def test_hot_reload_smoke_failure_restores_release_and_restarts_scorer(self):
        post = self.enable_reload()
        self.ns['smoke_image_rating'].side_effect = [RuntimeError('bad scores'), None]
        with self.assertRaisesRegex(RuntimeError, 'bad scores'):
            self.publish()
        post.assert_called_once()
        self.assertEqual(self.current.resolve(), self.old)
        self.assertFalse(self.pending.is_symlink())
        self.assertTrue(self.ns['restart'].call_args_list[0].args[0].endswith(self.ns['SCORER']))
        self.assertEqual(self.ns['smoke_image_rating'].call_args.args[2], deploy_model.sha256(self.old / 'head.safetensors'))

    def test_regressor_head_only_requires_v06_before_switch(self):
        with patch.object(subprocess, 'check_output', return_value=b'{"architecture":"0.5"}'):
            with self.assertRaisesRegex(RuntimeError, 'v0.6 scorer'):
                self.publish(architecture='0.6', import_score_mode='regression')
        self.assertEqual(self.current.resolve(), self.old)
        self.ns['restart'].assert_not_called()
        self.assertFalse(self.pending.is_symlink())

    def test_head_only_asks_active_binary_about_requested_architecture(self):
        for architecture, default in [('0.6', '0.5'), ('0.5', '0.6')]:
            with self.subTest(architecture=architecture):
                requested = ['--architecture', architecture]
                active = self.current.resolve()
                self.model_info.side_effect = lambda command, **_: json.dumps({
                    'architecture': architecture if command[1:3] == requested else default,
                }).encode()
                live = {'architecture': architecture, 'embedding_store': True,
                        'import_score_mode': 'regression' if architecture == '0.6' else 'classification'}
                self.ns['health'] = Mock(return_value=live)
                self.publish(architecture=architecture)
                self.model_info.assert_called_with([active / 'scorer', *requested, '--model-info'], timeout=30)
                self.assertNotEqual(self.current.resolve(), active)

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
        active = self.current.resolve()
        self.assertEqual((self.current / 'head.safetensors').read_bytes(), head(b'new'))
        self.assertEqual((self.current / 'scorer').read_bytes(), b'new binary')
        self.assertEqual(self.previous.resolve(), self.old)
        self.assertFalse(self.pending.is_symlink())
        self.ns['install']()
        self.assertEqual(self.current.resolve(), self.old)
        self.assertEqual(self.previous.resolve(), active)
        self.assertFalse(self.pending.is_symlink())

    def test_failed_manual_rollback_restores_active_release(self):
        self.publish()
        active = self.current.resolve()
        for failed_step in ('restart', 'smoke_image_rating'):
            with self.subTest(failed_step=failed_step):
                def fail_on_previous(*args, **kwargs):
                    if self.current.resolve() == self.old:
                        self.assertEqual(self.pending.resolve(), active)
                        raise RuntimeError(f'{failed_step} failed')

                with patch.dict(self.ns, {failed_step: Mock(side_effect=fail_on_previous)}), \
                        self.assertRaisesRegex(RuntimeError, f'{failed_step} failed'):
                    self.ns['install']()
                self.assertEqual(self.current.resolve(), active)
                self.assertEqual(self.previous.resolve(), self.old)
                self.assertFalse(self.pending.is_symlink())

        (self.old / 'head.safetensors').write_bytes(b'')
        with self.assertRaisesRegex(RuntimeError, 'Invalid Safetensors header'):
            self.ns['install']()
        self.assertEqual(self.current.resolve(), active)
        self.assertFalse(self.pending.is_symlink())

    def test_interrupted_manual_rollback_leaves_active_release_as_fallback(self):
        self.publish()
        active = self.current.resolve()
        self.ns['smoke_image_rating'].side_effect = SystemExit
        with self.assertRaises(SystemExit):
            self.ns['install']()
        self.assertEqual(self.current.resolve(), self.old)
        self.assertEqual(self.pending.resolve(), active)

        self.ns['smoke_image_rating'].side_effect = None
        self.ns['install']()
        self.assertEqual(self.current.resolve(), active)
        self.assertFalse(self.pending.is_symlink())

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
