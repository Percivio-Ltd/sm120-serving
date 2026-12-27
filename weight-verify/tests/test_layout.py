import hashlib
import math

import numpy as np

from _fixtures import Checkpoints, metadata, tensor, write
from weight_verify.layout import Hashes, weights
from weight_verify.source import Source


class LayoutTests(Checkpoints):
    def test_mxfp4_grouped_blocks_and_corrupt_exponent(self):
        packed = tensor([0x21, 0xba] * 16, 'U8', (1, 2, 16))
        write(self.a, {'proj': tensor([[.25, .5, -.5, -.75] * 8 + [1, 2, -2, -3] * 8])})
        for exponent in (128, 129, 255):
            write(self.b, {'proj_blocks': packed, 'proj_scales': tensor([[126, exponent]], 'U8')})
            report = self.check('LOSSLESS_EQUIVALENT' if exponent == 128 else 'FAIL_DIFF', chunk_elements=7)
            row = report['tensors'][0]
            self.assertEqual(row['dtypes'], ['F32', 'MXFP4'])
            self.assertEqual(row['sha256'][1]['proj_blocks'], hashlib.sha256(packed[2]).hexdigest())
            if exponent == 129:
                self.assertIn('quality_bar', row['failures'])
            elif exponent == 255:
                self.assertIn('candidate_nan', row['anomalies'])

    def test_mxfp4_flat_and_native_scale_dtype(self):
        write(self.a, {'w.weight': tensor([.5] * 32 + [2] * 32)})
        write(self.b, {'w.weight': tensor([0x22] * 32, 'U8'),
                       'w.weight_scale': tensor([126, 128], 'F8_E8M0')})
        self.check('LOSSLESS_EQUIVALENT')
        write(self.b, {'w.weight': tensor([0x22] * 32, 'U8'),
                       'w.weight_scale': tensor([126], 'F8_E8M0')})
        with self.assertRaisesRegex(ValueError, 'block scales'):
            self.check('FAIL_DIFF')

    def test_nvfp4_global_scale_conventions(self):
        data = {'w.weight': tensor([0x93] * 16, 'U8'), 'w.weight_scale': tensor([0x30, 0x40], 'F8_E4M3')}
        for key, global_value, factor in [(None, None, 1), ('w.weight_scale_2', 2, 2),
                                          ('w.weight_global_scale', .5, 2)]:
            with self.subTest(key=key):
                write(self.a, {'w.weight': tensor(np.array([.75, -.25] * 8 + [3, -1] * 8) * factor)})
                write(self.b, {**data, **({key: tensor(global_value)} if key else {})})
                self.check('LOSSLESS_EQUIVALENT', chunk_elements=3)

    def test_nvfp4_zero_global_is_invalid(self):
        write(self.b, {'w.weight': tensor([0x22] * 8, 'U8'), 'w.weight_scale': tensor([56], 'F8_E4M3'),
                       'w.weight_scale_2': tensor(0)})
        with self.assertRaisesRegex(ValueError, 'global scale'):
            weights(Source(self.b), {}, 'auto', None, None)['w.weight'].read(0, 16, Hashes())

    def test_int_blocks(self):
        write(self.a, {'w.weight': tensor([1, -1, 3.5, -4, 2, 4, 6, 8])})
        write(self.b, {'w.weight': tensor([2, -2, 7, -8, 1, 2, 3, 4], 'I8'),
                       'w.weight_scale': tensor([.5, 2], 'F16')})
        self.check('LOSSLESS_EQUIVALENT', chunk_elements=3)
        write(self.b, {'w.weight_packed': tensor([0xe2, 0x87, 0x21, 0x43], 'U8'),
                       'w.weight_scale': tensor([.5, 2])})
        with self.assertRaisesRegex(ValueError, 'ambiguous'):
            self.check('FAIL_DIFF')
        self.check('LOSSLESS_EQUIVALENT', candidate_format='int4', block_size=4, chunk_elements=3)
        with self.assertRaisesRegex(ValueError, 'scale count'):
            self.check('FAIL_DIFF', candidate_format='int4', block_size=2)

    def test_fp8_grid_partial_tiles(self):
        metadata(self.b, {'quantization_config': {'weight_block_size': [2, 3]}})
        metadata(self.a, {})
        write(self.a, {'w.weight': tensor([[1, 1, 1, .5], [1, 1, 1, .5], [2, 2, 2, 4]])})
        scales = tensor([[1, .5], [2, 4]])
        write(self.b, {'w.weight': tensor([[56] * 4] * 3, 'F8_E4M3'),
                       'w.weight_scale_inv': scales})
        report = self.check('LOSSLESS_EQUIVALENT', chunk_elements=3)
        row = report['tensors'][0]
        self.assertEqual(row['sha256'][1]['w.weight_scale_inv'], hashlib.sha256(scales[2]).hexdigest())

    def test_quality_metrics(self):
        x = np.array([1., -2, 3, 4.125])
        y = np.array([1., -2, 3, 4])
        write(self.a, {'q_proj.weight': tensor(x)})
        write(self.b, {'q_proj.weight': tensor([56, 192, 68, 72], 'F8_E4M3')})
        report = self.check('QUANTIZED_CLEAN', chunk_elements=1)
        diff = x - y
        rel = np.linalg.norm(diff) / np.linalg.norm(x)
        expected = dict(max_abs_err=.125, rmse=.0625, mae=.03125, exact_match_frac=.75,
                        p99_9_abs_err=np.percentile(abs(diff), 99.9), rel_l2_err=rel,
                        sqnr_db=-20 * math.log10(rel),
                        cosine_sim=x.dot(y) / np.linalg.norm(x) / np.linalg.norm(y))
        for metrics in [report['categories']['attn'], report['tensors'][0]['metrics']]:
            for key, value in expected.items():
                self.assertAlmostEqual(metrics[key], value, places=12)
        self.check('FAIL_DIFF', min_sqnr_db=40)
        self.check('FAIL_DIFF', min_cosine=.99999)

    def test_same_packed_bytes_different_scales(self):
        raw = {'proj.weight': tensor([0x22] * 16, 'U8')}
        for root, exponent in [(self.a, 127), (self.b, 128)]:
            write(root, {**raw, 'proj.weight_scale': tensor([exponent], 'F8_E8M0')})
        report = self.check('FAIL_DIFF')
        self.assertFalse(report['tensors'][0]['bit_exact'])

    def test_sample_odd_nibble_offset(self):
        write(self.b, {'w.weight': tensor([0x23] * 32, 'U8'),
                       'w.weight_scale': tensor([0x38, 0x40, 0x30, 0x38], 'F8_E4M3')})
        w = weights(Source(self.b), {}, 'auto', None, None)['w.weight']
        np.testing.assert_equal(w.read(13, 6, Hashes()), [1, 1.5, 1, 3, 2, 3])

    def test_native_four_bit_headers_and_raw_nv_scales(self):
        write(self.a, {'w.weight': tensor([1., .5] * 8)})
        for dtype, shape in [('F4', (16,)), ('U8', (8,))]:
            write(self.b, {'w.weight': tensor([0x12] * 8, dtype, shape),
                           'w.weight_scale': tensor([56], 'U8')})
            report = self.check('LOSSLESS_EQUIVALENT', chunk_elements=3)
            self.assertEqual(report['tensors'][0]['dtypes'][1], 'NVFP4')
        write(self.a, {'w.weight': tensor([-1., 2.] * 8)})
        write(self.b, {'w.weight': tensor([0x2f] * 8, 'I4', (16,))})
        self.check('LOSSLESS_EQUIVALENT')

    def test_tiled_fp8_wrap_reads_only_touched_scales(self):
        data = tensor([[56] * 32] * 2, 'F8_E4M3')
        scales = tensor([list(range(1, 17))])
        write(self.b, {'p.weight': data, 'p.weight_scale_inv': scales})
        config = {'quantization_config': {'weight_block_size': [2, 2]}}
        w = weights(Source(self.b), config, 'auto', None, None)['p.weight']
        hashes = Hashes()
        np.testing.assert_equal(w.read(30, 6, hashes), [16, 16, 1, 1, 2, 2])
        self.assertEqual(hashes.ranges['p.weight_scale_inv'], [(0, 8), (60, 64)])
        np.testing.assert_equal(w.read(8, 3, hashes), [5, 5, 6])
        self.assertEqual(hashes.ranges['p.weight_scale_inv'], [(0, 8), (16, 24), (60, 64)])
