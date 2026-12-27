import io
import unittest
from unittest.mock import patch

from _fixtures import Checkpoints, compare, metadata, tensor, write
from weight_verify.source import Budget, Source

BASE = 'https://mirror.invalid'


class Reply(io.BytesIO):
    status = 200

    def __init__(self, data, length=None):
        super().__init__(data)
        self.headers = {} if length is None else {'Content-Length': str(length)}
        self.taken = 0

    def read(self, n):
        data = super().read(min(3, n))  # allow short reads
        self.taken += len(data)
        return data


class BudgetTests(unittest.TestCase):
    @patch('weight_verify.source.urlopen')
    def test_preflight(self, request):
        source = Source('hf://org/repo', BASE, Budget(7e-9))
        with self.assertRaisesRegex(ValueError, 'max-gb'):
            source.window('file', 0, 8)
        with self.assertRaisesRegex(ValueError, 'max-gb'):
            Source('hf://org/repo', BASE, Budget(0)).metadata('config.json')
        request.assert_not_called()

    @patch('weight_verify.source.urlopen')
    def test_length_and_stream_cap(self, request):
        for length, taken in [(8, 0), (None, 7)]:
            with self.subTest(length=length):
                response = request.return_value = Reply(b'abcdefgh', length)
                budget = Budget(7e-9)
                source = Source('hf://org/repo', BASE, budget)
                with self.assertRaisesRegex(ValueError, 'max-gb'):
                    source.metadata('config.json')
                self.assertEqual(response.taken, taken)
                self.assertEqual(budget.counts()['total'], taken)

    @patch('weight_verify.source.urlopen')
    def test_shared_across_sides(self, request):
        request.side_effect = [Reply(b'1234'), Reply(b'567', 3)]
        budget = Budget(7e-9)
        a, b = [Source('hf://org/repo', BASE, budget, side) for side in ('reference', 'candidate')]
        self.assertEqual(a.metadata('config.json'), b'1234')
        self.assertEqual(b.metadata('config.json'), b'567')
        with self.assertRaisesRegex(ValueError, 'max-gb'):
            a.metadata('config.json')
        self.assertEqual(budget.counts(), dict(reference=4, candidate=3, total=7))
        self.assertEqual(request.call_count, 2)

    @patch('weight_verify.source.urlopen')
    def test_range_length_and_short_body(self, request):
        for length, taken, issue in [(9, 0, 'max-gb'), (8, 5, 'short')]:
            reply = request.return_value = Reply(b'short', length)
            reply.status = 206
            reply.headers['Content-Range'] = 'bytes 0-7/100'
            source = Source('hf://org/repo', BASE, Budget(8e-9))
            with self.assertRaisesRegex(ValueError, issue):
                source.window('part.gguf', 0, 8)
            self.assertEqual(source.budget.counts()['total'], taken)
            self.assertEqual(reply.taken, taken)


class BudgetIntegration(Checkpoints):
    def test_local_free_and_validation(self):
        report = self.cli('--max-gb', '0')
        self.assertEqual(report['remote_bytes'], dict(reference=0, candidate=0, total=0))
        for bad in (-1, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                compare(self.a, self.b, max_gb=bad)

    def test_both_hub_sides_full_and_one_byte_short(self):
        metadata(self.a, {'hidden_size': 3})
        metadata(self.a, {'weight_map': {'w': 'part.safetensors'}}, 'model.safetensors.index.json')
        write(self.a, {'w': tensor([1, 2, 3])}, 'part.safetensors')
        requests = []

        def fetch(req, timeout):
            name = req.full_url.rsplit('/', 1)[1]
            if name in ('config.json', 'model.safetensors.index.json', 'part.safetensors'):
                data = (self.a / name).read_bytes()
            else:
                data = b'{}'
            interval = req.get_header('Range')
            if interval:
                start, end = map(int, interval[6:].split('-'))
                reply = Reply(data[start:end + 1], end - start + 1)
                reply.status = 206
                reply.headers['Content-Range'] = f'bytes {start}-{end}/{len(data)}'
            else:
                reply = Reply(data, len(data))
            requests.append((name, interval))
            return reply

        size = 6 + sum((self.a / n).stat().st_size for n in
                       ('config.json', 'model.safetensors.index.json', 'part.safetensors'))
        with patch('weight_verify.source.urlopen', side_effect=fetch):
            def run(n):
                requests.clear()
                return compare('hf://org/a', 'hf://org/b', hf_base_url=BASE, mode='full', max_gb=n / 1e9)
            report = run(size * 2)
            self.assertEqual(report['verdict'], 'BIT_EXACT')
            self.assertEqual(report['remote_bytes'], dict(reference=size, candidate=size, total=size * 2))
            full = requests.copy()
            report = run(2 * size - 1)
            self.assertEqual(requests, full[:-1])
            self.assertEqual(report['verdict'], 'FAIL_DIFF')
            self.assertIn('max-gb', report['error'])
            self.assertEqual(report['remote_bytes']['total'], 2 * size - 12)
