import hashlib
import os
from unittest.mock import patch

import numpy as np

from _fixtures import Checkpoints, metadata, tensor, write
from weight_verify.verify import category, compare


class IntegrityTests(Checkpoints):
    def test_complete_and_coverage(self):
        report = self.check('BIT_EXACT')
        self.assertTrue(report['complete'])
        row = report['tensors'][0]
        digest = hashlib.sha256(tensor([1, -2, 3])[2]).hexdigest()
        self.assertEqual(row['sha256'], [{'weight': digest}] * 2)
        self.assertEqual(row['metrics']['sqnr_db'], 'inf')
        self.assertEqual(row['metrics']['cosine_sim'], 1.)

    def test_metadata_integrity(self):
        for name, path, flag in [
            ('tokenizer_config.json', ['chat_template', 'default'], 'chat_template'),
            ('tokenizer_config.json', ['eos_token'], 'special_token'),
            ('tokenizer.json', ['model', 'vocab', 'test'], 'vocab'),
            ('generation_config.json', ['eos_token_id'], 'special_token'),
            ('config.json', ['text_config', 'rope_scaling', 'factor'], 'rope'),
            ('config.json', ['architectures'], 'architecture'),
        ]:
            with self.subTest(name=name, flag=flag):
                for root, value in ((self.a, 1), (self.b, 2)):
                    for key in reversed(path):
                        value = {key: value}
                    metadata(root, value, name)
                report = self.check('FAIL_DIFF')['metadata'][name]
                self.assertIn(flag, report['flags'])
                self.assertEqual(list(report['changes'][0]['path']), path)
                self.assertNotEqual(*report['sha256'])
                for root in (self.a, self.b):
                    metadata(root, {}, name)

    def test_missing_file_and_typed_diff(self):
        metadata(self.a, {'chat_template': 'original'}, 'tokenizer_config.json')
        report = self.check('FAIL_DIFF')
        self.assertIn('chat_template', report['metadata']['tokenizer_config.json']['flags'])
        metadata(self.b, {'chat_template': 'original'}, 'tokenizer_config.json')
        metadata(self.a, {'enabled': True})
        metadata(self.b, {'enabled': 1})
        self.check('FAIL_DIFF')
        (self.b / 'config.json').write_text('{ "enabled" : true }')
        self.check('LOSSLESS_EQUIVALENT')

    def test_storage_only_diffs(self):
        metadata(self.a, {'torch_dtype': 'float32'})
        metadata(self.b, {'torch_dtype': 'float16', 'quantization_config': {'quant_method': 'fp8'}})
        self.assertIn('storage', self.check('LOSSLESS_EQUIVALENT')['metadata']['config.json']['flags'])

    def test_invalid_and_duplicate_json(self):
        for raw in ('{', '{"foo":1,"foo":2}', '{"x":NaN}', '{"x":1e999}', 'null'):
            with self.subTest(raw=raw):
                (self.b / 'config.json').write_text(raw)
                with self.assertRaises(ValueError):
                    self.check('FAIL_DIFF')

    def test_sensitive_flip_and_policy(self):
        for name in ('lm_head.weight', 'model.embed_tokens.weight', 'layer.norm.weight',
                     'mlp.gate.weight', 'mlp.router.weight'):
            with self.subTest(name=name):
                for path in (self.a, self.b):
                    write(path, {name: tensor([1., 2., 3.])})
                shard = self.b / 'model.safetensors'
                data = bytearray(shard.read_bytes())
                data[-4] ^= 1
                shard.write_bytes(data)
                row = self.check('FAIL_DIFF')['tensors'][0]
                self.assertEqual(row['failures'], ['sensitive_diff'])
                self.assertNotEqual(*row['sha256'])
                self.check('QUANTIZED_CLEAN', allow_sensitive_diff=True)
                self.check('FAIL_DIFF', allow_sensitive_diff=True, min_sqnr_db=160)

    def test_signed_zero_bit_diff(self):
        write(self.a, {'lm_head.weight': tensor([1., 0.])})
        write(self.b, {'lm_head.weight': tensor([1., -0.])})
        self.check('FAIL_DIFF')
        self.check('LOSSLESS_EQUIVALENT', allow_sensitive_diff=True)

    def test_nonfinite_zero_and_collapse(self):
        for value, issue in [([np.nan, 2, 3], 'candidate_nan'), ([1, -np.inf, 3], 'candidate_inf'),
                             ([0] * 3, 'all_zero'), ([1, 1, 1], 'collapsed'),
                             ([1, 1.0000001, 1], 'collapsed')]:
            with self.subTest(issue=issue):
                write(self.b, {'weight': tensor(value)})
                row = self.check('FAIL_DIFF', min_sqnr_db=-100, min_cosine=-1)['tensors'][0]
                self.assertIn(issue, row['anomalies'])
        for path in (self.a, self.b):
            write(path, {'weight': tensor([np.inf])})
        self.assertIn('reference_inf', self.check('FAIL_DIFF')['tensors'][0]['anomalies'])

    def test_missing_extra_and_shape(self):
        write(self.a, {'a': tensor([1, 2]), 'b': tensor([3, 4])})
        write(self.b, {'a': tensor([[1, 2]]), 'c': tensor([3, 4])})
        report = self.check('FAIL_DIFF')
        self.assertEqual(report['missing'], ['b'])
        self.assertEqual(report['extra'], ['c'])
        self.assertEqual(report['tensors'][0]['failures'], ['shape_mismatch'])
        self.assertEqual(report['tensors'][0]['candidate_shape'], (1, 2))

    def test_lossless_bfloat_conversion(self):
        write(self.b, {'weight': tensor([0x3f80, 0xc000, 0x4040], 'BF16')})
        self.check('LOSSLESS_EQUIVALENT')

    def test_fused_both_directions_gqa(self):
        for group, parts in [('gate_up', ('gate', 'up')), ('qkv', ('q', 'k', 'v'))]:
            with self.subTest(group=group):
                names = [f'layer.1.{part}_proj.weight' for part in parts]
                x = np.arange(1, (len(parts) + 1) * 2 + 1).reshape(-1, 2)
                write(self.a, {f'layer.1.{group}_proj.weight': tensor(x)})
                split = {name: tensor(y, 'F16') for name, y in zip(names, np.split(x, range(2, len(x))))}
                write(self.b, split)
                self.check('LOSSLESS_EQUIVALENT', chunk_elements=1)
                self.check('FAIL_DIFF', fused=False)
                reverse = compare(self.b, self.a, mode='full')
                self.assertEqual(reverse['verdict'], 'LOSSLESS_EQUIVALENT')
                split[names[-1]] = tensor([[0, 0]])
                write(self.b, split)
                self.check('FAIL_DIFF')

    def test_categories_and_peer_outlier(self):
        for name, cat in [('embed_tokens', 'embed'), ('engram.embedding', 'engram'),
                          ('self_attn.q_proj', 'attn'), ('moe.gate.weight', 'router'),
                          ('shared_experts.gate_proj', 'shared_expert'), ('experts.7.up_proj', 'routed_expert'),
                          ('mtp.layers.1.norm', 'mtp_draft'), ('layernorm', 'norm'),
                          ('lm_head', 'lm_head'), ('mlp.gate_proj.weight', 'other')]:
            self.assertEqual(category(name), cat)
        names = [f'layers.{i}.experts.3.up_proj.weight' for i in range(4)]
        write(self.a, {n: tensor([1., 2., 3.]) for n in names})
        write(self.b, {n: tensor([1., 2., 3.001 if i else 3.1]) for i, n in enumerate(names)})
        self.assertEqual(self.check('FAIL_DIFF')['tensors'][0]['failures'], ['sqnr_outlier'])

    def test_cli_exit_json_and_errors(self):
        self.assertEqual(self.cli('--mode', 'full', module=True)['verdict'], 'BIT_EXACT')
        metadata(self.a, {'chat_template': 'a'}, 'tokenizer_config.json')
        metadata(self.b, {'chat_template': 'b'}, 'tokenizer_config.json')
        report = self.cli('--mode', 'full', code=2)
        self.assertTrue(report['metadata']['tokenizer_config.json']['failed'])
        (self.b / 'model.safetensors').write_bytes(b'bad')
        self.assertIn('error', self.cli('--mode', 'headers', code=2))

    def test_cli_custom_packed_adapter(self):
        (self.tmp / 'custom.py').write_text("""
import numpy as np
from weight_verify.layout import CustomTensor

def load(location, tensors, config):
    if 'encoded' not in tensors:
        return None
    data = tensors['encoded']
    def read(start, count):
        return np.frombuffer(data.read(start, count), 'u1').astype(float) - 8
    return {'weight': CustomTensor((3,), 'OFFSET8', read)}
""")
        write(self.b, {'encoded': tensor([9, 6, 11], 'U8')})
        with patch.dict(os.environ, {'PYTHONPATH': str(self.tmp)}):
            result = self.cli('--mode', 'full', '--adapter', 'custom:load', '--chunk-elements', '2')
        self.assertEqual(result['verdict'], 'LOSSLESS_EQUIVALENT')
        self.assertFalse(result['tensors'][0]['bit_exact'])
