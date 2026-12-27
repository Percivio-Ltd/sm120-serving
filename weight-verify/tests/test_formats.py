"""Analytical vectors. No framework or safetensors dependency."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from weight_verify.formats import decode, unpack


class FormatTests(unittest.TestCase):
    def test_float_bits(self):
        for dtype, data in [('F32', [0x3f800000, 0xc0200000]), ('BF16', [0x3f80, 0xc020]),
                            ('F16', [0x3c00, 0xc100])]:
            with self.subTest(dtype=dtype):
                raw = np.array(data, '<u4' if dtype == 'F32' else '<u2').tobytes()
                np.testing.assert_equal(decode(raw, dtype), [1, -2.5])

    def test_fp8(self):
        for dtype, bits, values in [
            ('F8_E4M3', [0, 128, 1, 7, 8, 56, 188, 120, 126, 127, 255],
             [0, -0., 2**-9, 7 * 2**-9, 2**-6, 1, -1.5, 256, 448, np.nan, np.nan]),
            ('F8_E5M2', [0, 128, 1, 3, 4, 60, 190, 123, 124, 252, 125],
             [0, -0., 2**-16, 3 * 2**-16, 2**-14, 1, -1.5, 57344, np.inf, -np.inf, np.nan]),
        ]:
            decoded = decode(bytes(bits), dtype)
            np.testing.assert_equal(decoded, values)
            self.assertTrue(np.signbit(decoded[1]))

    def test_nibbles_low_first(self):
        data = bytes.fromhex('1032547698badcfe')
        positive = [0, .5, 1, 1.5, 2, 3, 4, 6]
        np.testing.assert_equal(unpack(data, 'MXFP4'), positive + [-v for v in positive])
        np.testing.assert_equal(unpack(data, 'INT4'), list(range(8)) + list(range(-8, 0)))

    def test_ue8m0(self):
        np.testing.assert_equal(decode(bytes([0, 126, 127, 128, 254, 255]), 'F8_E8M0'),
                                [2.**-127, .5, 1, 2, 2.**127, np.nan])
