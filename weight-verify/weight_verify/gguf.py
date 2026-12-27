"""GGUF v2/v3 little-endian headers and canonical decoder-only tensor names."""
import math
import re
import struct

from .ggml import BLOCKS
from .source import MAX_HEADER, RawTensor, VerificationFailure, digest

TYPES = {0: 'F32', 1: 'F16', 2: 'Q4_0', 3: 'Q4_1', 6: 'Q5_0', 7: 'Q5_1', 8: 'Q8_0',
         12: 'Q4_K', 13: 'Q5_K', 14: 'Q6_K', 30: 'BF16'}
SCALARS = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}
SPLIT = re.compile(r'(.+)-(\d{5})-of-(\d{5})\.gguf')


def shards(names, explicit=False):
    if not names:
        raise ValueError('no GGUF weights found')
    first = names[0]
    match = SPLIT.fullmatch(first)
    result = [first]
    if match:
        prefix, number, count = match.groups()
        if not 1 <= int(number) <= int(count):
            raise ValueError('invalid GGUF split number')
        result = [f'{prefix}-{i:05d}-of-{count}.gguf' for i in range(1, int(count) + 1)]
    if not explicit and sorted(names) != result:
        raise ValueError('incomplete or ambiguous GGUF set, specify one file')
    return result


class Header:
    """Prefetch only bytes guaranteed by the remaining descriptors, never tensor data."""
    def __init__(self, source, name):
        self.source, self.name = source, name
        self.data = bytearray()
        self.pos = self.reserve = 0

    def take(self, size):
        end = self.pos + size
        if end + self.reserve > MAX_HEADER:
            raise ValueError('GGUF header exceeds 32 MiB')
        if end > len(self.data):
            target = end + min(self.reserve, 256 << 10)
            self.data.extend(self.source.window(self.name, len(self.data), target - len(self.data)))
        start, self.pos = self.pos, end
        return self.data[start:end]

    def unpack(self, fmt):
        fmt = '<' + fmt
        return struct.unpack(fmt, self.take(struct.calcsize(fmt)))

    def string(self):
        return self.take(self.unpack('Q')[0]).decode('utf-8')

    def value(self, kind, depth=0):
        if kind == 8:
            return self.string()
        if kind in SCALARS:
            return self.unpack(SCALARS[kind])[0]
        if kind != 9 or depth >= 8:
            raise ValueError('invalid GGUF metadata type or nesting')
        sub, count = self.unpack('IQ')
        if sub not in (*SCALARS, 8, 9) or count > MAX_HEADER:
            raise ValueError('invalid GGUF array')
        minimum = struct.calcsize('<' + SCALARS[sub]) if sub in SCALARS else 8
        self.reserve += minimum * count
        values = []
        for _ in range(count):
            self.reserve -= minimum
            values.append(self.value(sub, depth + 1))
        return values

    def parse(self):
        magic, version, n, kv = self.unpack('4sIQQ')
        if magic != b'GGUF' or version not in (2, 3):
            raise ValueError('expected little-endian GGUF v2 or v3')
        # A KV pair needs at least 14 bytes, a named 1-D tensor at least 33.
        self.reserve = 14 * kv + 33 * n
        fields = {}
        for _ in range(kv):
            self.reserve -= 14
            key = self.string()
            if not key or key in fields:
                raise ValueError('empty or duplicate GGUF metadata key')
            fields[key] = self.value(self.unpack('I')[0])
        alignment = fields.get('general.alignment', 32)
        if type(alignment) is not int or alignment <= 0 or alignment & (alignment - 1):
            raise ValueError('invalid GGUF alignment')
        entries = []
        for _ in range(n):
            self.reserve -= 33
            name = self.string()
            rank, = self.unpack('I')
            if not name or not 1 <= rank <= 4:
                raise ValueError('invalid GGUF tensor descriptor')
            shape = self.unpack('Q' * rank)[::-1]
            kind, offset = self.unpack('IQ')
            if kind not in TYPES:
                raise VerificationFailure('unsupported_quant_type',
                                          f'unsupported_quant_type: GGML type {kind} for {name}')
            dtype = TYPES[kind]
            width, size = BLOCKS.get(dtype, (1, 4 if dtype == 'F32' else 2))
            if not all(shape) or shape[-1] % width or offset % alignment:
                raise ValueError(f'invalid GGUF dimensions or offset for {name}')
            entries.append((offset, name, shape, dtype, math.prod(shape) // width * size))
        self.take(-self.pos % alignment)
        self.source.headers[self.name] = digest(self.data)
        tensors = []
        cursor = 0
        for offset, name, shape, dtype, size in sorted(entries):
            if offset != cursor + (-cursor % alignment):
                raise ValueError(f'gap or overlap in {self.name}')
            tensors.append(RawTensor(self.source, self.name, name, shape, dtype, self.pos + offset, size))
            cursor = offset + size
        tail = self.source.sizes[self.name] - self.pos - cursor
        if tail not in (0, -cursor % alignment):
            raise ValueError(f'GGUF shard length disagrees with header in {self.name}')
        return fields, tensors


def inventory(source, files):
    source.gguf = {}
    result = {}
    for i, name in enumerate(files):
        fields, tensors = Header(source, name).parse()
        if fields.pop('split.no', i) != i or fields.pop('split.count', len(files)) != len(files):
            raise ValueError('inconsistent GGUF split metadata')
        for key, value in fields.items():
            if source.gguf.setdefault(key, value) != value:
                raise ValueError(f'conflicting GGUF metadata for {key}')
        for t in tensors:
            if t.name in result:
                raise ValueError(f'duplicate GGUF tensor {t.name}')
            result[t.name] = t
    if not result or source.gguf.get('split.tensors.count', len(result)) != len(result):
        raise ValueError('invalid GGUF tensor count')
    return result


ROOTS = {'token_embd': 'model.embed_tokens', 'output': 'lm_head', 'output_norm': 'model.norm'}
LAYERS = {
    'attn_norm': 'input_layernorm', 'ffn_norm': 'post_attention_layernorm',
    'attn_output': 'self_attn.o_proj', 'ffn_gate_inp': 'mlp.gate',
    'ffn_gate_inp_shexp': 'mlp.shared_expert_gate',
    **{f'attn_{p}': f'self_attn.{p}_proj' for p in ('q', 'k', 'v', 'qkv')},
    **{f'ffn_{p}{suffix}': f'mlp.{prefix}{p}_proj'
       for p in ('gate', 'up', 'down', 'gate_up')
       for suffix, prefix in (('', ''), ('_exps', 'experts.'), ('_shexp', 'shared_expert.'))},
}


def canonical(name):
    stem, _, suffix = name.rpartition('.')
    if suffix not in ('weight', 'bias'):
        stem, suffix = name, 'weight'
    match = re.fullmatch(r'blk\.(\d+)\.(\w+)', stem)
    if match and match[2] in LAYERS:
        return f'model.layers.{match[1]}.{LAYERS[match[2]]}.{suffix}'
    return f'{ROOTS[stem]}.{suffix}' if stem in ROOTS else name
