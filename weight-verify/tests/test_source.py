import hashlib
import math
import re
import struct
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest.mock import patch

import numpy as np

from _fixtures import Checkpoints, header, metadata, tensor, write
from weight_verify.source import INDEX, RawTensor, Source
from weight_verify.verify import compare


class SourceTests(Checkpoints):
    def test_index_two_shards_and_scalar(self):
        write(self.a, {'scale': tensor(1.)}, 'second.safetensors')
        mapping = {'weight': 'model.safetensors', 'scale': 'second.safetensors'}
        metadata(self.a, {'weight_map': mapping}, INDEX)
        source = Source(self.a)
        items = source.inventory()
        self.assertEqual({k: v.shard for k, v in items.items()}, mapping)
        self.assertEqual(items['scale'].shape, ())
        self.assertEqual(items['scale'].read(0, 4), struct.pack('<f', 1))
        with self.assertRaisesRegex(ValueError, 'bounds'):
            items['scale'].read(2, 3)
        for bad in [{'weight': '../bad.safetensors'}, {}, {**mapping, 'extra': 'second.safetensors'},
                    {'weight': 'second.safetensors'}, {'weight': 'model.safetensors', 'scale': 1}]:
            metadata(self.a, {'weight_map': bad}, INDEX)
            with self.assertRaises(ValueError):
                Source(self.a).inventory()

    def test_truncation_duplicate_and_bad_headers(self):
        def item(begin, end, shape=(1,)):
            return dict(dtype='F32', shape=shape, data_offsets=[begin, end])
        path = self.a / 'model.safetensors'
        for bad in [b'', struct.pack('<Q', 2**48), header({'x': item(0, 2)}) + bytes(2),
                    header({'x': item(0, 4), 'y': item(0, 4)}) + bytes(4),
                    header({'x': item(4, 8)}) + bytes(8), header({'x': item(0, 4)}) + bytes(3),
                    header({'x': item(0, 4)}) + bytes(5), header({'x': item(0, 4, [-1])}),
                    header({'x': None}), struct.pack('<Q', 13) + b'{"x":0,"x":1}']:
            path.write_bytes(bad)
            with self.assertRaises(ValueError):
                Source(self.a).inventory()
        for name in ('model.safetensors', 'second.safetensors'):
            write(self.a, {'x': tensor([1])}, name)
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            Source(self.a).inventory()

    def test_stratified_seed_and_sample_limits(self):
        values = {f'{category}.{i}': tensor(np.arange(1, 129))
                  for category in ('embed', 'attn', 'experts') for i in range(10)}
        for root in (self.a, self.b):
            write(root, values)

        def select(seed):
            report = compare(self.a, self.b, mode='sample', seed=seed, sample_elements=13,
                             sample_per_category=2, chunk_elements=2)
            self.assertEqual(report['checked_tensors'], 6)
            self.assertEqual(report['checked_elements'], 78)
            self.assertFalse(report['complete'])
            self.assertEqual(set(report['categories']), {'embed', 'attn', 'routed_expert'})
            return [(row['name'], row['windows']) for row in report['tensors'] if 'windows' in row]
        self.assertEqual(select(123), select(123))
        self.assertNotEqual(select(123), select(321))

    def test_stream_exact_digests_histogram_and_category_weighting(self):
        x = np.linspace(1., 10., 180001, dtype=np.float32)
        y = x * np.float32(.97)
        for root, values in ((self.a, x), (self.b, y)):
            write(root, {'a': tensor(values), 'b': tensor([2., 3.])})
        reads = []
        original = RawTensor.read

        def record(raw, offset, size):
            reads.append(size)
            return original(raw, offset, size)

        with patch.object(RawTensor, 'read', record):
            result = self.check('QUANTIZED_CLEAN', chunk_elements=4093)
        self.assertLessEqual(max(reads), 4093 * 4)
        self.assertEqual(sum(reads), 2 * (x.nbytes + 8))
        self.assertEqual(result['tensors'][0]['sha256'][0]['a'], hashlib.sha256(x.tobytes()).hexdigest())
        metrics = result['categories']['other']
        errors = np.append(abs(x.astype(float) - y), [0., 0.])
        self.assertAlmostEqual(metrics['rmse'], math.sqrt(np.mean(errors**2)))
        self.assertAlmostEqual(metrics['exact_match_frac'], 2 / len(errors))
        self.assertTrue(metrics['p99_9_approx'])
        self.assertAlmostEqual(metrics['p99_9_abs_err'] / np.percentile(errors, 99.9), 1, delta=.016)

    def test_sparse_shard_over_100_gib(self):
        # Only the header and a final scalar occupy disk space.
        length = 101 << 30
        info = {'table': dict(dtype='F32', shape=[length // 4], data_offsets=[0, length]),
                'tail': dict(dtype='F32', shape=[], data_offsets=[length, length + 4])}
        with (self.a / 'model.safetensors').open('wb') as target:
            target.write(header(info))
            target.seek(length, 1)
            target.write(struct.pack('<f', 42.))
        source = Source(self.a)
        self.assertEqual(source.inventory()['tail'].read(0, 4), struct.pack('<f', 42.))


class RangeTests(Checkpoints):
    def setUp(self):
        super().setUp()
        self.shard = 'part.safetensors'
        count = 1 << 19
        self.tensors = {f'attn.{i}': tensor(np.arange(1, count + 1)) for i in range(4)}
        self.start = write(self.a, self.tensors, self.shard)
        write(self.b, self.tensors)
        metadata(self.a, {'weight_map': dict.fromkeys(self.tensors, self.shard)}, INDEX)
        for name in ('config.json', 'generation_config.json', 'tokenizer_config.json', 'tokenizer.json'):
            for root in (self.a, self.b):
                metadata(root, {'model_type': 'fixture'}, name)
        self.requests, self.fault = [], None
        self.rev = 'v1'
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                name = self.path.split('/')[-1]
                path = owner.a / name
                interval = self.headers.get('Range')
                if not path.exists() or (owner.fault == 'denied' and name == 'config.json'):
                    self.send_error(403 if owner.fault == 'denied' else 404)
                    return
                total = path.stat().st_size
                match = re.fullmatch(r'bytes=(\d+)-(\d+)', interval or '')
                if name == owner.shard and not match:
                    self.send_error(400)
                    return
                start, end = map(int, match.groups()) if match else (0, total - 1)
                size = end - start + 1
                owner.requests.append((self.path, interval, size, 'Authorization' in self.headers))
                self.send_response(206 if match and owner.fault != 'ignored' else 200)
                if match:
                    first = start + (owner.fault == 'wrong')
                    self.send_header('Content-Range', f'bytes {first}-{end}/{total}')
                self.send_header('Content-Length', str(size))
                if owner.fault == 'pin':
                    self.send_header('X-Repo-Commit', 'a' * 40)
                self.end_headers()
                with path.open('rb') as src:
                    src.seek(start)
                    self.wfile.write(src.read(size))

            def log_message(self, *args):
                pass

        server = HTTPServer(('localhost', 0), Handler)
        self.base = f'http://localhost:{server.server_port}'
        worker = threading.Thread(target=server.serve_forever, args=(.01,), daemon=True)
        worker.start()
        self.addCleanup(server.server_close)
        self.addCleanup(worker.join)
        self.addCleanup(server.shutdown)

    def run_remote(self, mode='sample'):
        return compare('hf://org/repo@v1', self.b, mode=mode, hf_base_url=self.base,
                       sample_per_category=1, sample_elements=128, seed=123)

    def test_exact_header_and_payload_ranges(self):
        prefix = '/org/repo/resolve/v1/'
        for mode in ('headers', 'sample'):
            self.requests.clear()
            report = self.run_remote(mode)
            self.assertEqual(report['verdict'], 'HEADERS_ONLY' if mode == 'headers' else 'BIT_EXACT')
            expected = ['bytes=0-7', f'bytes=8-{self.start - 1}']
            if mode == 'sample':
                self.assertEqual(report['checked_tensors'], 1)
                row = next(r for r in report['tensors'] if 'windows' in r)
                offset = self.start + list(self.tensors).index(row['name']) * (2 << 20)
                for begin, length in row['windows']:
                    expected.append(f'bytes={offset + begin * 4}-{offset + (begin + length) * 4 - 1}')
            self.assertEqual([interval for url, interval, _, _ in self.requests if url == prefix + self.shard],
                             expected)
            self.assertEqual({url for url, interval, _, _ in self.requests if not interval},
                             {prefix + n for n in ('config.json', 'generation_config.json',
                                                   'tokenizer_config.json', 'tokenizer.json', INDEX)})
            self.assertFalse(any(auth for _, _, _, auth in self.requests))
            self.assertLess(sum(n for _, _, n, _ in self.requests), (self.a / self.shard).stat().st_size // 1000)

    def test_commit_pinning(self):
        self.fault = 'pin'
        report = self.run_remote()
        self.assertEqual(report['reference']['commit'], 'a' * 40)
        self.assertTrue(all('a' * 40 in url for url, *_ in self.requests[1:]))

    def test_unhonored_or_wrong_range_and_auth_denial(self):
        for fault in ('ignored', 'wrong', 'denied'):
            self.fault = fault
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                self.run_remote()

    def test_single_shard_fallback_and_missing_optional_metadata(self):
        (self.a / INDEX).unlink()
        (self.a / self.shard).replace(self.a / 'model.safetensors')
        self.shard = 'model.safetensors'
        for root in (self.a, self.b):
            (root / 'generation_config.json').unlink()
        self.assertEqual(self.run_remote()['verdict'], 'BIT_EXACT')


class ConsistencyTests(Checkpoints):
    def test_replaced_local_shard(self):
        weight = Source(self.a).inventory()['weight']
        write(self.a, {'weight': tensor([2, -3, 4])}, 'new.safetensors')
        (self.a / 'new.safetensors').replace(self.a / 'model.safetensors')
        with self.assertRaisesRegex(ValueError, 'changed'):
            weight.read(0, 4)

    def test_ignored_range_refused_before_body_and_auth_is_private(self):
        # No real credentials, cache access or network activity in this test.
        with patch('weight_verify.source._token', return_value=str(id(self))) as auth, \
                patch('weight_verify.source.urlopen') as open_request:
            response = open_request.return_value.__enter__.return_value
            response.status, response.headers = 200, {'Content-Length': str(500 << 30)}
            for base in ('https://huggingface.co', 'https://mirror.invalid'):
                src = Source('hf://org/model', base)
                with self.assertRaisesRegex(ValueError, 'Range'):
                    src.window('model.safetensors', 0, 8)
                req = open_request.call_args.args[0]
                self.assertNotIn('Authorization', req.headers)
                self.assertEqual('Authorization' in req.unredirected_hdrs, base == 'https://huggingface.co')
                self.assertNotIn(str(id(self)), str(src.provenance()))
            auth.assert_called_once()
            response.read.assert_not_called()

    def test_changed_hub_object_same_length(self):
        with patch('weight_verify.source.urlopen') as open_request:
            src = Source('hf://org/model', 'https://mirror.invalid')
            response = open_request.return_value.__enter__.return_value
            response.status = 206
            response.read.return_value = bytes(8)
            response.headers = {'ETag': 'original', 'Content-Range': 'bytes 0-7/100'}
            src.window('model.safetensors', 0, 8)
            response.headers = {'ETag': 'updated', 'Content-Range': 'bytes 8-15/100'}
            with self.assertRaisesRegex(ValueError, 'changed'):
                src.window('model.safetensors', 8, 8)
