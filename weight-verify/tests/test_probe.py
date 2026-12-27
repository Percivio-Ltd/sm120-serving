import json
from unittest.mock import patch

import numpy as np

from _fixtures import Checkpoints, compare, gg_tensor, gguf, metadata, tensor, write
from weight_verify.cli import render
from weight_verify.layout import weights as load_weights
from weight_verify.probe import _blocks, _forward, _inputs, _metrics
from weight_verify.source import RawTensor, Source
from weight_verify.verify import View

BASE = 'model.layers.0.mlp'


def matrices(seed=7, experts=()):
    rng = np.random.default_rng(seed)
    return {p: rng.standard_normal(experts + shape).astype('f4') / 4
            for p, shape in [('gate', (7, 5)), ('up', (7, 5)), ('down', (5, 7))]}


def weights(data, base=BASE, fused=False):
    data = data.copy()
    if fused:
        data['gate_up'] = np.concatenate([data.pop('gate'), data.pop('up')], axis=-2)
    return {f'{base}.{p}_proj.weight': tensor(w) for p, w in data.items()}


class ProbeTests(Checkpoints):
    def setUp(self):
        super().setUp()
        self.data = matrices()
        for root in (self.a, self.b):
            write(root, weights(self.data))

    def test_silu_both_distributions_and_determinism(self):
        for fused_a, fused_b in [(False, False), (True, True), (True, False), (False, True)]:
            write(self.a, weights(self.data, fused=fused_a))
            write(self.b, weights(self.data, fused=fused_b))
            report = compare(self.a, self.b, probe_blocks=1, probe_samples=3, chunk_elements=3)
            self.assertNotEqual(report['verdict'], 'FAIL_DIFF', report['failures'])
            probe = report['probe']
            self.assertEqual(probe['activation'], 'silu')
            self.assertEqual(probe['worst'], dict(rel_l2=0., cosine_sim=1., max_abs_err=0., projected_kl=0.))
            self.assertEqual(set(probe['blocks'][0]['metrics']), {'rmsnorm_gaussian', 'sparse_laplace'})
            self.assertEqual(probe, compare(self.a, self.b, probe_blocks=1, probe_samples=3)['probe'])
            self.assertIn('worst', render(report, 0))

    def test_inputs_rms_and_sparsity(self):
        a, b = np.split(_inputs(np.random.default_rng(7), 100, 128), 2)
        np.testing.assert_allclose((a*a).mean(axis=1), 1, atol=1e-6)
        self.assertTrue(np.all(np.any(b != 0, axis=1)))
        self.assertLess(np.count_nonzero(b), .15 * b.size)
        self.assertGreater(np.max(abs(b)), np.max(abs(a)))

    def test_streamed_forward_matches_dense_math(self):
        x = _inputs(np.random.default_rng(4), 3, 5)
        gate = x @ self.data['gate'].T
        up = x @ self.data['up'].T
        for kind in ('silu', 'gelu', 'relu2'):
            data = self.data.copy()
            if kind == 'relu2':
                del data['gate']
                hidden = np.maximum(up, 0.) ** 2
            elif kind == 'silu':
                hidden = up * gate / (1. + np.exp(-gate))
            else:
                hidden = up * gate * .5 * (1 + np.tanh(np.sqrt(2/np.pi) * (gate + .044715 * gate**3)))
            write(self.a, weights(data, fused=kind == 'silu'))
            tensors = load_weights(Source(self.a), {}, 'auto', None, None)
            side = {n: View(w, w.shape) for n, w in tensors.items()}
            _, keys, _, _ = next(_blocks(side, side, kind))
            for chunk in (3, 16):
                actual = _forward(side, keys, 0, x, kind, chunk)
                np.testing.assert_allclose(actual, hidden @ data['down'].T, atol=1e-14)

    def test_projected_kl_direction_and_zero_outputs(self):
        a = np.array([[1., 2.], [0., 1.]])
        b = a * .5
        projection = np.array([[1., -1., 1.], [2., 1., .5]])
        p, q = (np.exp(x @ projection) for x in (a, b))
        p /= p.sum(axis=1, keepdims=True)
        q /= q.sum(axis=1, keepdims=True)
        m = _metrics(a, b, projection)
        self.assertAlmostEqual(m['projected_kl'], np.sum(p * np.log(p/q)) / len(a))
        self.assertEqual(_metrics(a*0, b*0, projection)['cosine_sim'], 1.)
        self.assertEqual(_metrics(a*0, b, projection)['rel_l2'], 'inf')

    def test_relu2_numerical_metrics_and_projection(self):
        data = self.data.copy()
        del data['gate']
        for i, root in enumerate((self.a, self.b)):
            metadata(root, {'hidden_act': 'relu2'})
            write(root, weights(dict(data, down=data['down'] * (1 + .125 * i))))
        report = self.check('QUANTIZED_CLEAN', probe_blocks=1, max_probe_rel_l2=.13)
        probe = report['probe']
        self.assertEqual(probe['activation'], 'relu2')
        for m in probe['blocks'][0]['metrics'].values():
            self.assertAlmostEqual(m['rel_l2'], .125, places=6)
            self.assertAlmostEqual(m['cosine_sim'], 1.)
            self.assertGreater(m['projected_kl'], 0.)
        report = self.check('FAIL_DIFF', probe_blocks=1, max_probe_rel_l2=.12)
        self.assertEqual(report['failures'], ['probe:' + BASE])

    def test_gelu_and_cosine_gate(self):
        for root in (self.a, self.b):
            metadata(root, {'text_config': {'hidden_activation': 'gelu'}})
        changed = self.data['up'].copy()
        changed[1] *= .92
        write(self.b, weights(dict(self.data, up=changed)))
        result = self.check('FAIL_DIFF', probe_blocks=1, min_probe_cosine=1., max_probe_rel_l2=10)
        self.assertEqual(result['probe']['activation'], 'gelu')
        self.assertLess(result['probe']['worst']['cosine_sim'], 1.)
        self.assertEqual(result['failures'], ['probe:' + BASE])

    def test_targeted_channel_passes_weight_gate_but_fails_probe(self):
        # A small up row supplies the only channel with a large downstream gain.
        gate = np.eye(16, dtype='f4')
        up = gate.copy()
        up[0] *= .01
        down = gate.copy()
        down[0] *= 10000
        for root, factor in ((self.a, 1), (self.b, -1)):
            up[0, 0] = factor * .01
            write(root, weights(dict(gate=gate, up=up, down=down)))
        report = self.check('QUANTIZED_CLEAN')
        self.assertGreater(report['categories']['other']['sqnr_db'], 40.)
        result = self.check('FAIL_DIFF', probe_blocks=1, probe_samples=32)
        self.assertEqual(result['failures'], ['probe:' + BASE])
        self.assertGreater(result['probe']['worst']['rel_l2'], 1.)
        self.assertLess(result['probe']['worst']['cosine_sim'], 0.)
        self.assertTrue(all(not r['failures'] for r in result['tensors']))

    def test_gguf_stacked_experts_and_selected_reads(self):
        data = matrices(experts=(5,))
        write(self.a, weights(data, BASE + '.experts'))
        self.b = self.b / 'model.gguf'
        gguf(self.b, {f'blk.0.ffn_{p}_exps.weight': gg_tensor(x) for p, x in data.items()})
        reads = []
        original = RawTensor.read

        def record(raw, offset, size):
            if raw.shard.endswith('.gguf'):
                reads.append((raw.name, offset, size))
            return original(raw, offset, size)

        with patch.object(RawTensor, 'read', record):
            report = compare(self.a, self.b, probe_blocks=1, seed=8, sample_per_category=1, sample_elements=1,
                             chunk_elements=11)
        self.assertEqual(report['verdict'], 'LOSSLESS_EQUIVALENT')
        probe = report['probe']
        self.assertEqual(probe['eligible'], 5)
        self.assertEqual(probe['worst']['rel_l2'], 0.)
        i = int(probe['blocks'][0]['name'].split('.')[-1])
        self.assertEqual(sum(size for _, _, size in reads), 4 + 3 * 35 * 4)
        self.assertTrue(all(i * 140 <= off < (i + 1) * 140 and size <= 44 for _, off, size in reads[1:]))
        self.assertEqual(compare(self.b, self.a, probe_blocks=1, seed=8)['probe'], probe)

    def test_seeded_choice_and_worst(self):
        many = {}
        for i in range(10):
            many.update(weights(matrices(seed=i), f'model.layers.{i}.mlp'))
        for root in (self.a, self.b):
            write(root, many)

        def run(seed):
            report = compare(self.a, self.b, seed=seed, probe_blocks=3)
            blocks = report['probe']['blocks']
            self.assertEqual(len(blocks), 3)
            return [b['name'] for b in blocks]
        self.assertEqual(run(7), run(7))
        self.assertNotEqual(run(7), run(8))

    def test_fused_stacked_experts_to_split_gguf(self):
        data = matrices(experts=(3,))
        fused = weights(data, BASE + '.experts', fused=True)
        write(self.a, {k.removesuffix('.weight'): v for k, v in fused.items()})
        self.b = self.b / 'model.gguf'
        gguf(self.b, {f'blk.0.ffn_{p}_exps.weight': gg_tensor(x) for p, x in data.items()})
        for left, right in [(self.a, self.b), (self.b, self.a)]:
            result = compare(left, right, mode='full', probe_blocks=3)
            self.assertEqual(result['verdict'], 'LOSSLESS_EQUIVALENT', result['failures'])
            self.assertEqual(result['probe']['eligible'], 3)
            self.assertEqual(result['probe']['worst']['max_abs_err'], 0.)

    def test_nonfinite_and_no_match_fail_closed(self):
        for nonfinite in (np.nan, np.inf):
            data = self.data.copy()
            data['down'] = data['down'].copy()
            data['down'][0, 0] = nonfinite
            write(self.b, weights(data))
            result = compare(self.a, self.b, probe_blocks=1, sample_per_category=1, sample_elements=1)
            self.assertEqual(result['verdict'], 'FAIL_DIFF')
            self.assertIn('probe:' + BASE, result['failures'])
            self.assertIn('rmsnorm_gaussian:nonfinite_output', result['probe']['blocks'][0]['failures'])
            json.dumps(result, allow_nan=False)
        for root in (self.a, self.b):
            write(root, {'w': tensor([1])})
        self.assertIn('probe:no_matched_blocks', self.check('FAIL_DIFF', probe_blocks=1)['failures'])

    def test_cli_and_validation(self):
        result = self.cli('--probe-blocks', '--probe-samples', '3')
        self.assertEqual(result['probe']['samples'], 3)
        for options in [dict(probe_blocks=0), dict(probe_samples=-1), dict(probe_blocks=1, mode='headers'),
                        dict(min_probe_cosine=2), dict(max_probe_rel_l2=float('nan'))]:
            with self.assertRaises(ValueError):
                compare(self.a, self.b, **options)
