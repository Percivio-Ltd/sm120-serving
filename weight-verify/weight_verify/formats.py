"""Little-endian storage types and exact lookup tables for low-precision floats."""
import math

import numpy as np


STORAGE = {
    'F64': '<f8', 'F32': '<f4', 'F16': '<f2', 'BF16': '<u2',
    'F8_E4M3': 'u1', 'F8_E5M2': 'u1', 'F8_E8M0': 'u1', 'BOOL': '?',
    **{f'{sign.upper()}{8 * size}': f'<{sign}{size}' for sign in 'iu' for size in (1, 2, 4, 8)},
}
ALIASES = {
    'F4_E2M1': 'F4', 'FLOAT4_E2M1': 'F4',
    'F8_E4M3FN': 'F8_E4M3', 'FLOAT8_E4M3FN': 'F8_E4M3', 'FLOAT8_E5M2': 'F8_E5M2',
    'F8_E8M0FNU': 'F8_E8M0', 'FLOAT8_E8M0FNU': 'F8_E8M0',
    'FLOAT32': 'F32', 'FLOAT16': 'F16', 'BFLOAT16': 'BF16',
}


def _e4m3(code):
    # E4M3FN uses the top exponent for finite values through 448.
    exponent, fraction = divmod(code & 127, 8)
    if exponent == 15 and fraction == 7:
        return math.nan
    value = math.ldexp(fraction + (8 if exponent else 0), max(1, exponent) - 10)
    return -value if code & 128 else value


# E5M2 is the high byte of IEEE binary16. UE8M0 has no zero encoding.
with np.errstate(invalid='ignore'):  # Converting signaling NaN codes is intentional.
    E5M2 = (np.arange(256, dtype=np.uint16) << 8).view(np.float16).astype(np.float32)
TABLES = {
    'F8_E4M3': np.array([_e4m3(i) for i in range(256)], np.float32),
    'F8_E5M2': E5M2,
    'F8_E8M0': np.array([2.**(i - 127) for i in range(255)] + [math.nan], np.float32),
}
E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6], np.float32)
E2M1 = np.concatenate((E2M1, -E2M1))
INT4 = np.array([*range(8), *range(-8, 0)], np.float32)


def decode(raw, dtype):
    values = np.frombuffer(raw, STORAGE[dtype])
    if dtype == 'BF16':
        return (values.astype(np.uint32) << 16).view(np.float32)
    if dtype in TABLES:
        return TABLES[dtype][values]
    return values


def unpack(raw, kind):
    values = np.frombuffer(raw, 'u1')
    table = INT4 if kind == 'INT4' else E2M1
    out = np.empty(2 * values.size, np.float32)
    out[::2] = table[values & 15]
    out[1::2] = table[values >> 4]
    return out
