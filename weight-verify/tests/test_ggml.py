"""Scalar GGML reference calculations, independently indexed by output element."""
import random
import struct
import unittest

import numpy as np

from _fixtures import Checkpoints, tensor, write
from weight_verify.ggml import dequantize


def block(kind, seed):
    rng = random.Random(seed)
    d, m = (-.375, 1.5) if seed == 1 else (.25, -.75)
    fp = struct.pack('<e', d)
    if kind == 'Q8_0':
        values = list(range(-128, 128, 8))
        rng.shuffle(values)
        return fp + struct.pack('<32b', *values), [d * v for v in values]
    if kind == 'Q6_K':
        low, high = rng.randbytes(128), rng.randbytes(64)
        scales = [rng.randrange(-128, 128) for _ in range(16)]
        values = []
        for i in range(256):
            half, j = divmod(i, 128)
            lo = (low[half * 64 + j % 64] >> (4 * (j // 64))) & 15
            hi = (high[half * 32 + j % 32] >> (2 * (j // 32))) & 3
            values.append(d * scales[i // 16] * (lo + 16 * hi - 32))
        return low + high + struct.pack('<16b', *scales) + fp, values
    five = kind.startswith('Q5')
    if not kind.endswith('_K'):
        affine = kind.endswith('_1')
        high = rng.getrandbits(32) if five else 0
        low = rng.randbytes(16)
        values = []
        for i in range(32):
            q = (low[i % 16] >> (4 * (i // 16))) & 15
            q += 16 * ((high >> i) & 1)
            values.append(d * q + m if affine else d * (q - (16 if five else 8)))
        return (fp + (struct.pack('<e', m) if affine else b'') +
                (struct.pack('<I', high) if five else b'') + low), values

    # Pack eight known 6-bit scales and minima into GGML's 12-byte field.
    scales = [1, 17, 52, 63, 49, 32, 19, 5]
    mins = [63, 41, 23, 3, 7, 24, 37, 59]
    table = bytearray(12)
    for i in range(4):
        table[i] = scales[i] | ((scales[i + 4] >> 4) << 6)
        table[i + 4] = mins[i] | ((mins[i + 4] >> 4) << 6)
        table[i + 8] = (scales[i + 4] & 15) | ((mins[i + 4] & 15) << 4)
    high = rng.randbytes(32) if five else b''
    low = rng.randbytes(128)
    values = []
    for i in range(256):
        group, lane = divmod(i, 32)
        q = (low[32 * (group // 2) + lane] >> (4 * (group % 2))) & 15
        if five:
            q += 16 * ((high[lane] >> group) & 1)
        values.append(d * scales[group] * q - m * mins[group])
    return struct.pack('<ee', d, m) + table + high + low, values


class GGMLTests(unittest.TestCase):
    def check(self, kind):
        (a, x), (b, y) = block(kind, 1), block(kind, 2)
        np.testing.assert_array_equal(dequantize(a + b, kind), x + y)

    def test_q8_0(self):
        self.check('Q8_0')

    def test_q4_0(self):
        self.check('Q4_0')

    def test_q4_1(self):
        self.check('Q4_1')

    def test_q5_0(self):
        self.check('Q5_0')

    def test_q5_1(self):
        self.check('Q5_1')

    def test_q4_k(self):
        self.check('Q4_K')

    def test_q5_k(self):
        self.check('Q5_K')

    def test_q6_k(self):
        self.check('Q6_K')


class PackedWindows(Checkpoints):
    def test_unaligned_windows_across_blocks(self):
        from _fixtures import gguf
        self.b = self.b / 'test.gguf'
        for kind, code in [('Q8_0', 8), ('Q4_0', 2), ('Q4_1', 3), ('Q5_0', 6),
                           ('Q5_1', 7), ('Q4_K', 12), ('Q5_K', 13), ('Q6_K', 14)]:
            with self.subTest(kind=kind):
                (a, x), (b, y) = block(kind, 1), block(kind, 2)
                gguf(self.b, {'weight': (code, (2, len(x)), a + b)})
                write(self.a, {'weight': tensor([x, y])})
                self.check('LOSSLESS_EQUIVALENT', chunk_elements=19)
