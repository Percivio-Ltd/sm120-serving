"""Little-endian GGML blocks. Each row of a batch starts a new block."""
import numpy as np

# Values and bytes per block, including embedded scales.
BLOCKS = {
    'Q4_0': (32, 18), 'Q4_1': (32, 20), 'Q5_0': (32, 22), 'Q5_1': (32, 24),
    'Q8_0': (32, 34), 'Q4_K': (256, 144), 'Q5_K': (256, 176), 'Q6_K': (256, 210),
}


def _half(b, offset):
    return b[:, offset:offset + 2].view('<f2').astype(np.float32)


def _nibbles(q):
    # Low half of each group first, then high half.
    return np.concatenate((q & 15, q >> 4), axis=-1)


def dequantize(raw, kind):
    width, size = BLOCKS[kind]
    b = np.frombuffer(raw, 'u1').reshape(-1, size)
    if kind == 'Q6_K':
        # Each 128-value half has four groups sharing the same high-bit lanes.
        lo = _nibbles(b[:, :128].reshape(-1, 2, 64)).reshape(-1, 2, 4, 32)
        hi = b[:, 128:192].reshape(-1, 2, 1, 32)
        bits = (hi >> np.arange(0, 8, 2, dtype='u1')[:, None]) & 3
        q = (lo | (bits << 4)).reshape(-1, 16, 16).astype(np.float32) - 32
        scales = _half(b, 208) * b[:, 192:208].view('i1')
        return (scales[:, :, None] * q).ravel()

    d = _half(b, 0)
    if width == 256:
        # Two sets of four 6-bit scales and minima. The last four borrow
        # the top two bits of each corresponding byte from the first four.
        s, m, tail = b[:, 4:8], b[:, 8:12], b[:, 12:16]
        scales = np.hstack((s & 63, (tail & 15) | ((s >> 6) << 4)))
        mins = np.hstack((m & 63, (tail >> 4) | ((m >> 6) << 4)))
        q = _nibbles(b[:, -128:].reshape(-1, 4, 32)).reshape(-1, 8, 32)
        if kind == 'Q5_K':
            high = b[:, None, 16:48] >> np.arange(8, dtype='u1')[:, None]
            q |= (high & 1) << 4
        return ((d * scales)[:, :, None] * q - (_half(b, 2) * mins)[:, :, None]).ravel()

    if kind == 'Q8_0':
        return (d * b[:, 2:].view('i1')).ravel()
    q = _nibbles(b[:, -16:])
    five = kind.startswith('Q5')
    if five:
        q |= np.unpackbits(b[:, -20:-16], axis=1, bitorder='little') << 4
    if kind.endswith('_1'):
        return (d * q + _half(b, 2)).ravel()
    return (d * (q.astype(np.float32) - (16 if five else 8))).ravel()
