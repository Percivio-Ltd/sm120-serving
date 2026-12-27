"""Turn physical tensors into logical weights with bounded flat-slice readers."""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Callable

import numpy as np

from .formats import STORAGE, decode, unpack
from .ggml import BLOCKS, dequantize
from .gguf import canonical
from .source import RawTensor

PACKED = ('MXFP4', 'NVFP4', 'INT4', 'F4')
FLOATS = ('F16', 'BF16', 'F32', 'F64')
FP8 = ('F8_E4M3', 'F8_E5M2')


@dataclass
class CustomTensor:
    """Adapter output. read(start, count) returns decoded, flat row-major values."""
    shape: tuple
    dtype: str
    read: Callable


class Hashes:
    """Hash physical byte streams once, including scales shared by adjacent windows."""
    def __init__(self):
        self.streams = {}
        self.ranges = {}
        self.cache = {}

    def read(self, tensor, offset, size):
        name = tensor.name
        cached = self.cache.get(name)
        if cached and cached[0] == offset and len(cached[1]) == size:
            return cached[1]
        raw = tensor.read(offset, size)
        if size <= 4096:
            self.cache[name] = offset, raw
        if name not in self.streams:
            self.streams[name] = hashlib.sha256()
            self.ranges[name] = []
        # Tiled FP8 can revisit earlier columns. Hash each byte once in
        # first-read order, coalescing the few disjoint sample intervals.
        spans = self.ranges[name]
        start, stop = offset, offset + size
        for low, high in spans:
            if low >= stop:
                break
            if low > start:
                self.streams[name].update(raw[start - offset:low - offset])
            start = max(start, high)
        if start < stop:
            self.streams[name].update(raw[start - offset:])
        merged = []
        for low, high in sorted(spans + [(offset, stop)]):
            if merged and merged[-1][1] >= low:
                merged[-1] = merged[-1][0], max(merged[-1][1], high)
            else:
                merged.append((low, high))
        self.ranges[name] = merged
        return raw

    def result(self):
        return {name: h.hexdigest() for name, h in self.streams.items()}


@dataclass
class Weight:
    shape: tuple
    dtype: str
    data: RawTensor
    scale: RawTensor | None = None
    block: int = 1
    rows: int = 1
    global_scale: RawTensor | None = None

    def layout(self):
        return [(t.name, t.dtype, t.shape) for t in (self.data, self.scale, self.global_scale) if t]

    def read(self, start, count, hashes):
        if self.dtype in BLOCKS:
            width, size = BLOCKS[self.dtype]
            begin, skip = divmod(start, width)
            length = (skip + count + width - 1) // width
            raw = hashes.read(self.data, begin * size, length * size)
            return dequantize(raw, self.dtype)[skip:skip + count]
        if self.dtype in PACKED:
            begin, end = start // 2, (start + count + 1) // 2
            values = unpack(hashes.read(self.data, begin, end - begin), self.dtype)
            values = values[start % 2:start % 2 + count]
        else:
            dtype = 'I8' if self.dtype == 'INT8' else self.data.dtype
            size = np.dtype(STORAGE[dtype]).itemsize
            values = decode(hashes.read(self.data, start * size, count * size), dtype)
        if self.scale is None:
            return values

        # Most scales are a contiguous run of 1-D blocks. For tiled FP8,
        # select the scale for each (row tile, column tile) in this window.
        width = self.shape[-1]
        if self.rows == 1 and (width % self.block == 0 or self.block >= math.prod(self.shape)):
            first = start // self.block
            last = (start + count - 1) // self.block
            index = None
        else:
            cols = (width + self.block - 1) // self.block
            pos = np.arange(start, start + count, dtype=np.int64)
            index = (pos // width // self.rows) * cols + pos % width // self.block
            first, last = int(index.min()), int(index.max())
        kind = {'MXFP4': 'F8_E8M0', 'NVFP4': 'F8_E4M3'}.get(self.dtype, self.scale.dtype)
        size = np.dtype(STORAGE[kind]).itemsize
        # A short window wrapping within a row tile touches the right edge
        # and the left edge, with a potentially very large gap in between.
        def read_scales(low, high):
            return decode(hashes.read(self.scale, low * size, (high - low + 1) * size), kind)

        if index is not None and count < width and index[-1] < index[0]:
            split = width - start % width
            head = int(index[0])
            tail = int(index[-1])
            if head > tail + 1:
                factors = np.concatenate((read_scales(first, tail), read_scales(head, last)))
                index[:split] -= head - tail - 1
            else:
                factors = read_scales(first, last)
        else:
            factors = read_scales(first, last)
        if index is not None:
            factors = factors[index - first]
        elif first == last:
            factors = factors[0]
        else:
            # Avoid expanding a very large block just to read a few elements.
            factors = factors[(np.arange(count) + start % self.block) // self.block]
        result = values.astype(np.float64) * factors
        if self.global_scale:
            raw = hashes.read(self.global_scale, 0, 4)
            global_value = float(decode(raw, 'F32')[0])
            if not math.isfinite(global_value) or global_value <= 0:
                raise ValueError(f'invalid global scale on {self.data.name}')
            if self.global_scale.name.endswith('global_scale'):
                result /= global_value  # compressed-tensors stores the quantization multiplier
            else:
                result *= global_value  # ModelOpt weight_scale_2
        return result


def _companion(tensors, names):
    matches = {name for name in names if name in tensors}
    if len(matches) > 1:
        raise ValueError(f'ambiguous scales: {sorted(matches)}')
    return tensors[next(iter(matches))] if matches else None


def _weight(name, data, tensors, fmt, config, block_size):
    shape, dtype = data.shape, data.dtype
    plain = Weight(shape, dtype, data)
    if dtype not in ('I8', 'U8', 'F4', 'I4', *FP8) or not shape:
        return name, plain
    blocks = name.endswith('_blocks')
    logical = name.removesuffix('_blocks').removesuffix('_packed')
    stem = logical.removesuffix('.weight')
    scale = _companion(tensors, [
        logical + suffix for suffix in ('_scale', '_scales', '_scale_inv', '.scale', '.scales')
    ] + [stem + '.scales', stem + '.scale', stem + '.weight_scale', stem + '.weight_scale_inv'])
    if scale is None:
        if blocks or name.endswith('_packed') or (fmt != 'auto' and dtype in ('I8', 'U8') and name.endswith('weight')):
            raise ValueError(f'missing quantization scales for {name}')
        if dtype == 'I4':
            plain.dtype = 'INT4'
        return name, plain
    if not scale.count or not data.count:
        raise ValueError(f'empty scaled tensor {name}')

    if dtype in FP8:
        kind = dtype
    elif fmt != 'auto':
        kind = fmt.upper()
    elif dtype == 'I4':
        kind = 'INT4'
    elif blocks or scale.dtype == 'F8_E8M0':
        kind = 'MXFP4'
    elif scale.dtype == 'F8_E4M3':
        kind = 'NVFP4'
    elif scale.dtype == 'U8' and data.nbytes in (8 * scale.count, 16 * scale.count):
        kind = 'MXFP4' if data.nbytes == 16 * scale.count else 'NVFP4'
    elif dtype == 'I8':
        kind = 'INT8'
    else:
        raise ValueError(f'ambiguous packed layout for {name}, specify a format or adapter')

    if dtype in ('F4', 'I4') and kind not in PACKED:
        raise ValueError(f'incompatible packed format for {name}')
    if kind in PACKED and dtype not in ('F4', 'I4'):
        if blocks and shape[-1] == 16 and len(shape) > 1:
            shape = shape[:-2] + (shape[-2] * 32,)
        else:
            shape = shape[:-1] + (2 * shape[-1],)
    count = math.prod(shape)
    rows = 1
    global_scale = None
    if kind in ('MXFP4', 'NVFP4'):
        block = 32 if kind == 'MXFP4' else 16
        allowed = ('U8', 'F8_E8M0') if kind == 'MXFP4' else ('U8', 'F8_E4M3')
        if scale.dtype not in allowed or shape[-1] % block or count != scale.count * block:
            raise ValueError(f'invalid {kind} block scales for {name}')
        if kind == 'NVFP4':
            global_scale = _companion(tensors, [logical + '_scale_2', logical + '_global_scale',
                                                stem + '.global_scale', logical + '.global_scale'])
            if global_scale and (global_scale.count != 1 or global_scale.dtype != 'F32'):
                raise ValueError(f'expected scalar F32 global scale for {name}')
    else:
        if scale.dtype not in (*FLOATS, *FP8, 'F8_E8M0'):
            raise ValueError(f'invalid scale dtype for {name}')
        tile = config.get('weight_block_size')
        if kind in FP8 and tile and len(shape) == 2 and len(scale.shape) == 2:
            if not isinstance(tile, list) or len(tile) != 2 or any(type(x) is not int or x <= 0 for x in tile):
                raise ValueError('invalid weight_block_size')
            rows, block = tile
            expected = tuple((n + b - 1) // b for n, b in zip(shape, tile))
            if scale.shape != expected:
                raise ValueError(f'invalid FP8 scale grid for {name}')
        else:
            block = block_size if kind.startswith('INT') and block_size else count // scale.count
            if block * scale.count != count or (scale.count > 1 and shape[-1] % block):
                raise ValueError(f'invalid scale count for {name}')
    return logical, Weight(shape, kind, data, scale, block, rows, global_scale)


def weights(source, config, fmt, block_size, adapter, tensors=None):
    if tensors is None:
        tensors = source.inventory(allow_empty=adapter is not None)
    if adapter:
        custom = adapter(source.location, tensors, config)
        if custom is not None:
            if not isinstance(custom, dict) or not custom:
                raise ValueError('adapter must return a nonempty mapping or None')
            for name, value in custom.items():
                if (not isinstance(name, str) or not isinstance(value, CustomTensor)
                        or not isinstance(value.dtype, str) or not callable(value.read)
                        or any(type(x) is not int or x < 0 for x in value.shape)):
                    raise ValueError('invalid adapter tensor')
            return custom
    quant = config.get('quantization_config') or {}
    if not isinstance(quant, dict):
        raise ValueError('invalid quantization_config')
    result, used = {}, set()
    for name, data in tensors.items():
        logical, weight = _weight(name, data, tensors, fmt, quant, block_size)
        if source.gguf is not None:
            logical = canonical(logical)
        if logical in result:
            raise ValueError(f'duplicate logical tensor {logical}')
        result[logical] = weight
        for component in (weight.scale, weight.global_scale):
            if component:
                if component.name in used:
                    raise ValueError(f'scale shared between weights: {component.name}')
                used.add(component.name)
    for name in used:
        del result[name]
    if not result:
        raise ValueError('no logical weights found')
    return result
