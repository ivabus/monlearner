from collections import OrderedDict
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from http.client import HTTPResponse
from io import BytesIO, StringIO
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory
from threading import Thread
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

if __package__ == "python":
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from inference import EmbeddingCache, Inference, LoadedModel
from monembeddb import (
    ARCH, FUSION_F32, MODELS, SIGLIP_MODEL, MonEmbedDBClient, fetch_embeddings, fetch_siglip_embeddings,
    parse_fusion_batch, search_similar,
)
from train import collect_fusion_embeddings, fusion_cache_dir


def row(index, sha=None):
    return SimpleNamespace(md5=f'{index:032x}', sha256=sha)


def vectors():
    return {name: [float(i)] * size for i, (name, size) in enumerate(MODELS, 1)}


def fusion_record(md5_hex, tag, values=None, sha_hex=None):
    parts = [bytes.fromhex(md5_hex), bytes([tag])]
    if tag == 2:
        parts.append(bytes.fromhex(sha_hex))
    if tag in (1, 2):
        parts.append(struct.pack(f'<{len(values)}f', *values))
    return b''.join(parts)


@contextmanager
def json_server(respond):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            reply = respond(self.path, payload)
            status, body = reply if isinstance(reply, tuple) else (200, reply)
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *_args):
            pass

    with ThreadingHTTPServer(('127.0.0.1', 0), Handler) as server:
        thread = Thread(target=server.serve_forever, args=(.01,))
        thread.start()
        try:
            yield f'http://127.0.0.1:{server.server_port}'
        finally:
            server.shutdown()
            thread.join()


class MonEmbedDBTest(unittest.TestCase):
    def test_search_similar_sends_filters_clamps_top_k_and_requires_one_query(self):
        query, neighbor = row(1).md5, row(2).md5
        response = {'model': 'fusion', 'indexed': 7, 'results': [{'md5': neighbor, 'similarity': .9}]}
        respond = Mock(return_value=response)
        with json_server(respond) as url:
            self.assertEqual(search_similar(url, md5=query, top_k=999, min_similarity=.5,
                                            candidate_md5s=[neighbor], exclude_md5s=[]), response)
            respond.assert_called_once_with('/v1/search/similar', {
                'md5': query, 'model': 'fusion', 'top_k': 200, 'min_similarity': .5,
                'candidate_md5s': [neighbor], 'exclude_md5s': [],
            })
            respond.return_value = dict(response, model=SIGLIP_MODEL)
            search_similar({'url': url}, vector=torch.ones(1024), model=SIGLIP_MODEL, top_k=0, candidate_md5s=[])
            respond.assert_called_with('/v1/search/similar', {
                'vector': [1.] * 1024, 'model': SIGLIP_MODEL, 'top_k': 1, 'candidate_md5s': [],
            })
            for args in ({}, {'md5': query, 'vector': [1.]}):
                with self.assertRaises(ValueError):
                    search_similar(url, **args)
            self.assertEqual(respond.call_count, 2)
            client = MonEmbedDBClient(url=url)
            try:
                respond.return_value = response
                self.assertEqual(search_similar(client, md5=query), response)
                respond.assert_called_with('/v1/search/similar', {'md5': query, 'model': 'fusion', 'top_k': 10})
            finally:
                client.close()

    def test_search_and_siglip_share_the_client_ssh_tunnel(self):
        key = row(1).md5
        response = {'model': 'fusion', 'indexed': 1, 'results': []}
        batch = {'results': [{'md5': key, 'embeddings': {SIGLIP_MODEL: [1.] * 1024}}]}
        conn = Mock()
        client = MonEmbedDBClient(ssh='test@host')
        self.addCleanup(client.close)
        with (patch('monembeddb._open_ssh_tunnel', return_value=(None, None, conn)) as tunnel,
              patch('monembeddb._post', side_effect=[(json.dumps(data), False) for data in (response, batch)]) as post):
            self.assertEqual(search_similar(client, md5=key), response)
            torch.testing.assert_close(fetch_siglip_embeddings([key], client)[key], torch.ones(1024))
            tunnel.assert_called_once()
            self.assertEqual([call.args[0] for call in post.call_args_list], [conn, conn])
            conn.close.assert_not_called()
        client.close()
        conn.close.assert_called_once()

    def test_missing_query_skips_retry_and_cooldown_but_server_failure_backs_off(self):
        response = {'model': 'fusion', 'indexed': 1, 'results': []}
        respond = Mock(return_value=response)
        with json_server(respond) as url:
            client = MonEmbedDBClient(url=url)
            self.addCleanup(client.close)
            self.assertEqual(search_similar(client, md5=row(1).md5), response)
            respond.return_value = (404, {'error': 'missing query'})
            with self.assertRaisesRegex(OSError, '404'):
                search_similar(client, md5=row(2).md5)
            self.assertEqual(respond.call_count, 2)
            self.assertTrue(client.ready)
            respond.return_value = response
            self.assertEqual(search_similar(client, md5=row(1).md5), response)
            respond.return_value = (503, {'error': 'unavailable'})
            with self.assertRaisesRegex(OSError, '503'):
                search_similar(client, md5=row(1).md5)
            self.assertFalse(client.ready)

    def test_client_errors_do_not_retry_or_back_off_other_reads(self):
        item = row(1)
        signature = json.loads(ARCH.read_text())['encoder_signature']
        response = {'model': 'fusion', 'indexed': 1, 'results': []}
        respond = Mock(return_value=response)
        with json_server(respond) as url, redirect_stderr(StringIO()):
            client = MonEmbedDBClient(url=url)
            self.addCleanup(client.close)
            self.assertEqual(search_similar(client, md5=item.md5), response)
            respond.return_value = (400, {'error': 'bad request'})
            with self.assertRaisesRegex(OSError, '400'):
                search_similar(client, vector=[1.])
            self.assertTrue(client.ready)
            self.assertEqual(fetch_siglip_embeddings([item.md5], client), {})
            self.assertTrue(client.ready)
            self.assertEqual(client.fetch([item], signature), {})
            self.assertTrue(client.ready)
            self.assertEqual(respond.call_count, 4)
            respond.return_value = response
            self.assertEqual(search_similar(client, md5=item.md5), response)

    def test_query_miss_only_reuses_connection_after_complete_body(self):
        for headers, body, complete in (
            (b'Content-Length: 4', b'miss', True),
            (b'Content-Length: 5000', b'x' * 5000, False),
            (b'Content-Length: 20', b'miss', False),
            (b'Transfer-Encoding: chunked', b'10\r\nmiss', False),
        ):
            with self.subTest(headers=headers):
                sock = Mock()
                sock.makefile.return_value = BytesIO(b'HTTP/1.1 404 Not Found\r\n' + headers + b'\r\n\r\n' + body)
                response = HTTPResponse(sock)
                response.begin()
                client = MonEmbedDBClient(url='http://127.0.0.1:1')
                self.addCleanup(client.close)
                conn = client._conn = Mock()
                conn.getresponse.return_value = response
                with self.assertRaisesRegex(OSError, '404'):
                    search_similar(client, md5=row(1).md5)
                self.assertTrue(client.ready)
                conn.request.assert_called_once()
                self.assertEqual(conn.close.call_count, 0 if complete else 1)

    def test_search_failure_backs_off_all_reads_until_cooldown_expires(self):
        client = MonEmbedDBClient(url='http://127.0.0.1:1')
        self.addCleanup(client.close)
        key = row(1).md5
        response = {'model': 'fusion', 'indexed': 1, 'results': []}
        replies = [OSError('offline'), (json.dumps(response), False)]
        with (patch('monembeddb.time.monotonic', return_value=100.) as clock,
              patch.object(client, '_read_with_retry', side_effect=replies) as read):
            with self.assertRaisesRegex(OSError, 'offline'):
                search_similar(client, md5=key)
            clock.return_value = 129.9
            with self.assertRaises(OSError):
                search_similar(client, md5=key)
            self.assertEqual(fetch_siglip_embeddings([key], client), {})
            self.assertEqual(client.fetch([row(1)], json.loads(ARCH.read_text())['encoder_signature']), {})
            self.assertEqual(read.call_count, 1)
            clock.return_value = 130.
            self.assertEqual(search_similar(client, md5=key), response)
            self.assertEqual(read.call_count, 2)

    def test_siglip_client_keeps_earlier_batches_and_backs_off_on_invalid_response(self):
        client = MonEmbedDBClient(ssh='test@host')
        self.addCleanup(client.close)
        keys = [row(i).md5 for i in range(2)]
        batch = {'results': [{'md5': keys[0], 'embeddings': {SIGLIP_MODEL: [1.] * 1024}}]}
        replies = [(json.dumps(batch), False), ('{}', False)]
        with (patch('monembeddb.BATCH_SIZE', 1), redirect_stderr(StringIO()),
              patch.object(client, '_read_with_retry', side_effect=replies) as read):
            self.assertEqual(list(fetch_siglip_embeddings(keys, client)), keys[:1])
            with self.assertRaises(OSError):
                search_similar(client, md5=keys[1])
            self.assertEqual(read.call_count, 2)

    def test_siglip_only_chunks_and_rejects_bad_vectors(self):
        keys = [row(i).md5 for i in range(1025)]
        seen = []

        def respond(path, payload):
            seen.append((path, payload['items']))
            items = [{'status': 404} for _ in payload['items']]
            items[0] = {'md5': payload['items'][0], 'embeddings': {SIGLIP_MODEL: [1.] * 1024}}
            if len(items) > 1:
                items[1] = {'md5': keys[1], 'embeddings': {SIGLIP_MODEL: [float('nan')] * 1024}}
                items[2] = {'md5': keys[2], 'embeddings': {SIGLIP_MODEL: [1.]}}
            return {'results': items}

        with json_server(respond) as url:
            features = fetch_siglip_embeddings(keys, url, None)
        path = f'/v1/embeddings/batch?model={SIGLIP_MODEL}'
        self.assertEqual(seen, [(path, keys[:1024]), (path, keys[1024:])])
        self.assertEqual(set(features), {keys[0], keys[-1]})
        torch.testing.assert_close(features[keys[0]], torch.ones(1024))

    def test_http_response_filters_misses_and_wrong_originals(self):
        rows = [row(1, 'a' * 64), row(2, 'b' * 64), row(3), row(4)]
        good = lambda item, sha: {'md5': item.md5, 'sha256': sha, 'embeddings': vectors()}
        invalid = good(rows[3], None)
        invalid['embeddings'][MODELS[0][0]][0] = float('nan')
        payload = {'results': [good(rows[0], rows[0].sha256), good(rows[1], 'c' * 64),
                               {'status': 404, 'error': 'not found'}, invalid]}
        seen = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                seen.append((self.path, self.headers.get('Accept'),
                             json.loads(self.rfile.read(int(self.headers['Content-Length'])))))
                data = json.dumps(payload).encode()
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *_args):
                pass

        with ThreadingHTTPServer(('127.0.0.1', 0), Handler) as server:
            thread = Thread(target=server.serve_forever)
            thread.start()
            try:
                encoder = SimpleNamespace(signature=json.loads(ARCH.read_text())['encoder_signature'])
                with redirect_stdout(StringIO()):
                    result = fetch_embeddings(rows, encoder, f'http://127.0.0.1:{server.server_port}')
            finally:
                server.shutdown()
                thread.join()
        self.assertEqual(seen, [('/v1/embeddings/batch', FUSION_F32, {'items': [item.md5 for item in rows]})])
        self.assertEqual(list(result), [rows[0].md5])
        self.assertTrue(torch.equal(result[rows[0].md5], torch.tensor([1.] * 768 + [2.] * 1024)))

    def test_binary_fusion_protocol_and_client_reuse(self):
        signature = json.loads(ARCH.read_text())['encoder_signature']
        rows = [row(1, 'a' * 64), row(2, 'b' * 64), row(3), row(4), row(5, 'e' * 64)]
        v_good = [1.5] * 768 + [-2.25] * 1024
        v_no_sha = [0.25] * 1792
        v_nan = [float('nan')] + [0.0] * 1791
        binary = b''.join([
            fusion_record(rows[0].md5, 2, v_good, rows[0].sha256),
            fusion_record(rows[1].md5, 2, v_good, 'c' * 64),  # wrong sha256
            fusion_record(rows[2].md5, 1, v_no_sha),           # no sha requested -> accept
            fusion_record(rows[3].md5, 0),                     # miss
            fusion_record(rows[4].md5, 1, v_no_sha),           # sha requested but missing in DB -> reject
        ])
        calls = 0

        class Handler(BaseHTTPRequestHandler):
            protocol_version = 'HTTP/1.1'

            def do_POST(self):
                nonlocal calls
                calls += 1
                self.rfile.read(int(self.headers['Content-Length']))
                self.send_response(200)
                self.send_header('Content-Type', FUSION_F32)
                self.send_header('Content-Length', str(len(binary)))
                self.end_headers()
                self.wfile.write(binary)

            def log_message(self, *_args):
                pass

        with ThreadingHTTPServer(('127.0.0.1', 0), Handler) as server:
            thread = Thread(target=server.serve_forever)
            thread.start()
            client = MonEmbedDBClient(url=f'http://127.0.0.1:{server.server_port}')
            try:
                first = client.fetch(rows, signature, with_sha=True)
                second = client.fetch(rows, signature, with_sha=False)
            finally:
                client.close()
                server.shutdown()
                thread.join()

        self.assertEqual(calls, 2)
        self.assertEqual(set(first), {rows[0].md5, rows[2].md5})
        self.assertEqual(first[rows[0].md5][1], rows[0].sha256)
        self.assertEqual(first[rows[2].md5][1], '')
        torch.testing.assert_close(first[rows[0].md5][0], torch.tensor(v_good))
        torch.testing.assert_close(second[rows[2].md5], torch.tensor(v_no_sha))
        # Reject NaN, bad tags, truncated and trailing bytes.
        self.assertEqual(parse_fusion_batch(fusion_record(rows[2].md5, 1, v_nan), [rows[2]]), {})
        for corrupt in (
            fusion_record(rows[1].md5, 0),
            fusion_record(rows[2].md5, 9),
            fusion_record(rows[2].md5, 1, v_no_sha)[:-4],
            fusion_record(rows[2].md5, 0) + b'\x00',
        ):
            with self.assertRaises(ValueError):
                parse_fusion_batch(corrupt, [rows[2]])

    def test_inference_uses_monembeddb_and_ram_cache_without_vision_encoding(self):
        signature = json.loads(ARCH.read_text())['encoder_signature']
        md5_a, sha_a = f'{10:032x}', 'a' * 64
        md5_b, sha_b = f'{11:032x}', 'b' * 64
        vec_a = [1.0] * 768 + [0.0] * 1024
        vec_b = [1.0] * 768 + [0.0] * 1024
        db = {md5_a: (vec_a, sha_a), md5_b: (vec_b, sha_b)}
        requests_seen = []

        class Handler(BaseHTTPRequestHandler):
            protocol_version = 'HTTP/1.1'

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                requests_seen.append(body['items'])
                out = b''.join(
                    fusion_record(item, 2, db[item][0], db[item][1]) if item in db else fusion_record(item, 0)
                    for item in body['items']
                )
                self.send_response(200)
                self.send_header('Content-Type', FUSION_F32)
                self.send_header('Content-Length', str(len(out)))
                self.end_headers()
                self.wfile.write(out)

            def log_message(self, *_args):
                pass

        with TemporaryDirectory() as tmp, ThreadingHTTPServer(('127.0.0.1', 0), Handler) as server:
            thread = Thread(target=server.serve_forever)
            thread.start()
            client = MonEmbedDBClient(url=f'http://127.0.0.1:{server.server_port}')
            try:
                encoder = SimpleNamespace(
                    backbone='fusion-v03',
                    signature=signature,
                    spec=SimpleNamespace(token_dim=1792),
                    dino=SimpleNamespace(signature='dino', spec=SimpleNamespace(token_dim=768),
                                         all_blocks=tuple(range(1, 13)), legacy_blocks=(9, 10, 11, 12),
                                         legacy_dim=8 * 768),
                    siglip_signature='siglip',
                    siglip_metadata={},
                    siglip_dim=1024,
                    device=torch.device('cpu'),
                )
                def make_model(kind):
                    m = LoadedModel.__new__(LoadedModel)
                    m.kind = kind
                    m.id = f'{kind}-rev'
                    m.encoder = encoder
                    m.blocks = (12,)
                    m.predictions = OrderedDict()
                    m.prediction_shas = {}
                    m.size = 384
                    m.evaluate = lambda feats: (
                        [{'x': 1.0, 'y': 2.0}] * len(feats) if kind == 'xy' else [0.75] * len(feats)
                    )
                    m.compute = Mock(side_effect=AssertionError('vision encoder must not run on MonEmbedDB hit'))
                    return m

                worker = Inference.__new__(Inference)
                worker.cache = Path(tmp)
                worker.monembeddb = client
                worker.embeddings = EmbeddingCache()
                worker.models = {'xy': make_model('xy'), 'import': make_model('import')}
                worker.initialize = lambda _model, **_kw: None

                # 1. predictXY hits MonEmbedDB once and populates RAM embedding cache.
                xy_res = worker.predict(worker.models['xy'], [{'md5': md5_a, 'sha256': sha_a}, {'md5': md5_b}])
                self.assertEqual(xy_res['values'], {md5_a: {'x': 1.0, 'y': 2.0}, md5_b: {'x': 1.0, 'y': 2.0}})
                self.assertEqual(len(requests_seen), 1)

                # 2. predictImport reuses RAM embedding cache -> zero additional MonEmbedDB calls!
                imp_res = worker.predict(worker.models['import'], [{'md5': md5_a, 'sha256': sha_a}, {'md5': md5_b, 'sha256': sha_b}])
                self.assertEqual(imp_res['values'], {md5_a: 0.75, md5_b: 0.75})
                self.assertEqual(len(requests_seen), 1)

                # 3. similarity reuses RAM embedding cache and covers both rows without local .pt files.
                sim_res = worker.execute({
                    'op': 'similarity', 'kind': 'xy', 'axis': 'both', 'minimum': 0.9, 'page': 1, 'gap': 1.0,
                    'rows': [
                        {'image_id': '1', 'md5': md5_a, 'x': 0.0, 'y': 0.0},
                        {'image_id': '2', 'md5': md5_b, 'x': 5.0, 'y': 0.0},
                    ],
                })
                self.assertEqual(sim_res['covered'], 2)
                self.assertEqual(sim_res['count'], 1)
                self.assertNotIn('missing', sim_res)
                self.assertEqual(len(requests_seen), 1)

                # 4. similarity only reports missing MD5s when a legacy runtime-*.bin exists.
                md5_miss = f'{12:032x}'
                sim_no_runtime = worker.execute({
                    'op': 'similarity', 'kind': 'xy', 'axis': 'both', 'minimum': 0.9, 'page': 1, 'gap': 1.0,
                    'rows': [
                        {'image_id': '1', 'md5': md5_a, 'x': 0.0, 'y': 0.0},
                        {'image_id': '3', 'md5': md5_miss, 'x': 5.0, 'y': 0.0},
                    ],
                })
                self.assertNotIn('missing', sim_no_runtime)
                (Path(tmp) / 'runtime-metal-embeddings.bin').write_bytes(b'0' * 32)
                sim_with_runtime = worker.execute({
                    'op': 'similarity', 'kind': 'xy', 'axis': 'both', 'minimum': 0.9, 'page': 1, 'gap': 1.0,
                    'rows': [
                        {'image_id': '1', 'md5': md5_a, 'x': 0.0, 'y': 0.0},
                        {'image_id': '3', 'md5': md5_miss, 'x': 5.0, 'y': 0.0},
                    ],
                })
                self.assertEqual(sim_with_runtime.get('missing'), [md5_miss])
                (Path(tmp) / 'runtime-metal-embeddings.bin').unlink()

                # 5. inspect hits RAM cache without running vision encoder.
                worker.models['xy'].head = torch.nn.Identity()
                with patch('inference.capture_head') as capture:
                    capture.return_value.__enter__.return_value = {}
                    capture.return_value.__exit__.return_value = False
                    inspected = worker.execute({
                        'op': 'inspect', 'kind': 'xy', 'revision': 'xy-rev',
                        'rows': [{'md5': md5_a, 'sha256': sha_a}],
                    })
                self.assertEqual(inspected['values'], {md5_a: {'x': 1.0, 'y': 2.0}})
                worker.models['xy'].compute.assert_not_called()
                wrong = worker.predict(worker.models['xy'], [{'md5': md5_a, 'sha256': 'c' * 64}])
                self.assertEqual(wrong['values'], {})
                self.assertEqual(requests_seen[-1], [md5_a])
            finally:
                client.close()
                server.shutdown()
                thread.join()

    def test_client_backs_off_after_failure_and_resets_on_configure(self):
        signature = json.loads(ARCH.read_text())['encoder_signature']
        client = MonEmbedDBClient(url='http://127.0.0.1:1', timeout=1, cooldown=60.0)
        try:
            with (patch.object(client, '_read_with_retry', side_effect=OSError('unreachable')) as read,
                  redirect_stderr(StringIO())):
                self.assertEqual(client.fetch([row(1)], signature), {})
                self.assertEqual(client.fetch([row(1)], signature), {})
                with self.assertRaises(OSError):
                    search_similar(client, md5=row(1).md5)
                self.assertEqual(read.call_count, 1)
                client.configure(url='http://127.0.0.1:2')
                self.assertEqual(client.fetch([row(1)], signature), {})
                self.assertEqual(read.call_count, 2)
        finally:
            client.close()

    def test_training_fetches_only_missing_and_encodes_only_cache_misses(self):
        local, remote, missing, normalized = row(1), row(2), row(3), row(4)
        encoder = SimpleNamespace(signature='fusion-test', spec=SimpleNamespace(token_dim=1792),
                                  dino=SimpleNamespace(spec=SimpleNamespace(token_dim=768)),
                                  blocks=(12,), siglip_signature='siglip', prepare=None)
        v1, v2 = torch.zeros(768), torch.zeros(1024)
        shared = torch.ones(1792)
        with (TemporaryDirectory() as tmp, redirect_stdout(StringIO()),
              patch('train.cached_dino_features', return_value={local.md5: v1}),
              patch('train.cached_siglip_features', return_value={local.md5: v2}),
              patch('train.fetch_embeddings', return_value={remote.md5: shared}) as fetch,
              patch('train.embedding_batches', return_value=[]) as encode):
            cache = fusion_cache_dir(Path(tmp), encoder.signature)
            cache.mkdir(parents=True)
            torch.save(shared * 3, cache / f'{normalized.md5}.pt')
            torch.save(shared[:-1], cache / f'{remote.md5}.pt')
            torch.save(shared * float('nan'), cache / f'{missing.md5}.pt')
            result = collect_fusion_embeddings([local, remote, missing, normalized], encoder, Path(tmp), None,
                                               None, 2, 1, external=(None, 'effundam-x.local'))
        self.assertEqual(fetch.call_args.args[0], [remote, missing])
        self.assertEqual(encode.call_args.args[0], [missing])
        self.assertIs(result[remote.md5], shared)
        torch.testing.assert_close(result[normalized.md5], shared * 3)
        self.assertTrue(torch.equal(result[local.md5], torch.zeros(1792)))


if __name__ == '__main__':
    unittest.main()
