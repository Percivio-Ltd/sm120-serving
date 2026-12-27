"""Small, independent safetensors writer for integration tests."""
import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from weight_verify.verify import compare


def tensor(values, dtype='F32', shape=None):
    formats = {'F32': '<f4', 'F16': '<f2', 'BF16': '<u2', 'I8': 'i1', 'I64': '<i8'}
    a = np.array(values, dtype=formats.get(dtype, 'u1'))
    return dtype, a.shape if shape is None else shape, a.tobytes()


def header(info):
    raw = json.dumps(info).encode()
    raw += b' ' * (-len(raw) % 8)
    return struct.pack('<Q', len(raw)) + raw


def write(root, tensors, name='model.safetensors'):
    info, data = {'__metadata__': {'format': 'pt'}}, bytearray()
    for key, (dtype, shape, raw) in tensors.items():
        start = len(data)
        data.extend(raw)
        info[key] = dict(dtype=dtype, shape=shape, data_offsets=[start, len(data)])
    prefix = header(info)
    (root / name).write_bytes(prefix + data)
    return len(prefix)


def metadata(root, value, name='config.json'):
    (root / name).write_text(json.dumps(value), encoding='utf-8')


class Checkpoints(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=ROOT)
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.a, self.b = self.tmp / 'ref', self.tmp / 'cand'
        for path in (self.a, self.b):
            path.mkdir()
            write(path, {'weight': tensor([1, -2, 3])})

    def check(self, verdict, **kwargs):
        report = compare(self.a, self.b, mode='full', **kwargs)
        self.assertEqual(report['verdict'], verdict, report)
        json.dumps(report, allow_nan=False)
        return report

    def cli(self, *args, code=0, module=False):
        entry = ['-m', 'weight_verify'] if module else ['verify_weights.py']
        output = self.tmp / 'report.json'
        run = subprocess.run([sys.executable, '-B', *entry, self.a, self.b, '--json', output, *args],
                             cwd=ROOT, capture_output=True, text=True, timeout=60)
        self.assertEqual(run.returncode, code, (run.stdout, run.stderr))
        self.assertFalse(run.stderr, run.stderr)
        report = json.loads(output.read_text())
        self.assertIn(report['verdict'], run.stdout)
        return report
