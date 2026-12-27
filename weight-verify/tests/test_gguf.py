import json
import struct

import numpy as np

from _fixtures import Checkpoints, compare, gg_tensor, gguf, metadata, tensor, write
from weight_verify.source import Source


class Containers(Checkpoints):
    def setUp(self):
        super().setUp()
        (self.b / 'model.safetensors').unlink()
        self.file = self.b / 'model.gguf'

    def test_single_v2_v3_order_alignment_and_floats(self):
        x = np.arange(6).reshape(2, 3)
        write(self.a, {'a': tensor(x), 'b': tensor(x), 'c': tensor([1, -2])})
        for version in (2, 3):
            with self.subTest(version=version):
                start = gguf(self.file, {'a': gg_tensor(x), 'b': gg_tensor(x, 'F16'),
                                         'c': gg_tensor([0x3f80, 0xc000], 'BF16')},
                             {'general.alignment': 64}, version)
                inventory = Source(self.file).inventory()
                self.assertEqual(inventory['a'].shape, (2, 3))
                self.assertEqual(inventory['b'].offset, start + 64)
                self.assertEqual(self.check('LOSSLESS_EQUIVALENT')['candidate']['container'], 'gguf')

    def test_split_directory_and_explicit_member(self):
        write(self.a, {'a': tensor([1]), 'b': tensor([2])})
        for i, key in enumerate(('a', 'b')):
            path = self.b / f'weights-{i+1:05d}-of-00002.gguf'
            gguf(path, {key: gg_tensor([i + 1])}, {'split.count': 2, 'split.no': i, 'split.tensors.count': 2})
        self.assertEqual(len(self.check('LOSSLESS_EQUIVALENT')['candidate']['headers_sha256']), 2)
        self.assertEqual(compare(path, self.a, mode='full')['verdict'], 'LOSSLESS_EQUIVALENT')
        gguf(path, {'a': gg_tensor([2])})
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            Source(self.b).inventory()
        gguf(path, {'b': gg_tensor([2])}, {'split.no': 0})
        with self.assertRaisesRegex(ValueError, 'split'):
            Source(self.b).inventory()
        path.unlink()
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            Source(self.b).inventory()

    def test_invalid_headers(self):
        gguf(self.file, {'w': gg_tensor([1])})
        data = self.file.read_bytes()
        for bad in (b'bad!' + data[4:], data[:4] + struct.pack('<I', 1) + data[8:],
                    data[:16] + b'\xff' * 8 + data[24:], data[:-1], data + b'x'):
            self.file.write_bytes(bad)
            with self.assertRaises(ValueError):
                Source(self.file).inventory()
        gguf(self.file, {'w': (8, (2, 16), bytes(34))})
        with self.assertRaisesRegex(ValueError, 'dimensions'):
            Source(self.file).inventory()

    def test_unsupported_fails_including_headers(self):
        for number in (10, 11, 16, 17, 23, 999):
            gguf(self.file, {'weight': (number, (256,), b'')})
            result = compare(self.a, self.b, mode='headers')
            self.assertEqual(result['failures'], ['unsupported_quant_type'])
            self.assertFalse(result['complete'])
        self.assertIn('unsupported_quant_type', self.cli(code=2)['error'])

    def test_canonical_both_directions(self):
        names = {
            'token_embd': 'model.embed_tokens', 'output': 'lm_head', 'output_norm': 'model.norm',
            'blk.0.attn_norm': 'model.layers.0.input_layernorm',
            'blk.0.ffn_norm': 'model.layers.0.post_attention_layernorm',
            'blk.0.attn_output': 'model.layers.0.self_attn.o_proj',
            'blk.0.ffn_gate_inp': 'model.layers.0.mlp.gate',
        }
        for p in ('q', 'k', 'v'):
            names[f'blk.0.attn_{p}'] = f'model.layers.0.self_attn.{p}_proj'
        for p in ('gate', 'up', 'down'):
            names[f'blk.0.ffn_{p}'] = f'model.layers.0.mlp.{p}_proj'
            names[f'blk.0.ffn_{p}_shexp'] = f'model.layers.0.mlp.shared_experts.{p}_proj'
            names[f'blk.0.ffn_{p}_exps'] = f'model.layers.0.mlp.experts.{p}_proj'
        hf, gg = {}, {}
        for i, (raw, logical) in enumerate(names.items()):
            shape = (2, 3, 4) if raw.endswith('_exps') else (2, 3)
            values = np.arange(np.prod(shape)).reshape(shape) + i
            hf[logical + '.weight'] = tensor(values)
            gg[raw + '.weight'] = gg_tensor(values)
        write(self.a, hf)
        gguf(self.file, gg)
        for left, right in ((self.a, self.file), (self.file, self.a)):
            report = compare(left, right, mode='full')
            self.assertEqual(report['verdict'], 'LOSSLESS_EQUIVALENT', report['failures'])
            self.assertEqual(len(report['tensors']), len(names))

    def test_fused_and_stacked_to_individual_experts(self):
        gate, up, down = [np.arange(12).reshape(2, 3, 2) + n for n in (1, 20, 40)]
        hf = {}
        for p, x in [('gate', gate), ('up', up), ('down', down)]:
            for e in range(2):
                hf[f'model.layers.2.mlp.experts.{e}.{p}_proj.weight'] = tensor(x[e])
            hf[f'model.layers.1.mlp.{p}_proj.weight'] = tensor(x[0])
        write(self.a, hf)
        fused = np.concatenate((gate, up), axis=1)
        gguf(self.file, {'blk.2.ffn_gate_up_exps.weight': gg_tensor(fused),
                         'blk.2.ffn_down_exps.weight': gg_tensor(down),
                         'blk.1.ffn_gate_up.weight': gg_tensor(fused[0]),
                         'blk.1.ffn_down.weight': gg_tensor(down[0])})
        self.check('LOSSLESS_EQUIVALENT', chunk_elements=1)
        self.assertEqual(compare(self.file, self.a, mode='full')['verdict'], 'LOSSLESS_EQUIVALENT')
        self.check('FAIL_DIFF', fused=False)

    def test_cross_format_metadata_and_tamper(self):
        write(self.a, {'model.embed_tokens.weight': tensor([[1, 2], [3, 4]])})
        metadata(self.a, dict(model_type='llama', vocab_size=2, hidden_size=2, num_hidden_layers=3,
                              bos_token_id=0, torch_dtype='float32'))
        metadata(self.a, {'model': {'vocab': {'a': 0, 'b': 1}}}, 'tokenizer.json')
        metadata(self.a, {'chat_template': 'original', 'extra': True}, 'tokenizer_config.json')
        fields = {'general.architecture': 'llama', 'llama.embedding_length': 2, 'llama.block_count': 3,
                  'tokenizer.ggml.model': 'fixture', 'tokenizer.ggml.tokens': ['a', 'b'],
                  'tokenizer.ggml.bos_token_id': 0, 'tokenizer.chat_template': 'original'}

        def build(values):
            gguf(self.file, {'token_embd.weight': gg_tensor([[1, 2], [3, 4]])}, values)
        build(fields)
        self.check('LOSSLESS_EQUIVALENT')
        for key, value, tag in [('tokenizer.chat_template', 'altered', 'chat_template'),
                                ('tokenizer.chat_template', None, 'chat_template'),
                                ('general.architecture', 'other', 'architecture'),
                                ('llama.block_count', 4, 'architecture'),
                                ('tokenizer.ggml.bos_token_id', 1, 'special_token'),
                                ('tokenizer.ggml.tokens', ['b', 'a'], 'vocab'),
                                ('tokenizer.ggml.tokens', ['a'], 'vocab')]:
            with self.subTest(key=key, value=value):
                build({k: v for k, v in dict(fields, **{key: value}).items() if v is not None})
                for left, right in ((self.file, self.a), (self.a, self.file)):
                    report = compare(left, right, mode='headers')
                    self.assertEqual(report['verdict'], 'FAIL_DIFF')
                    self.assertTrue(any(tag in m['flags'] for m in report['metadata'].values()))
                    json.dumps(report, allow_nan=False)
