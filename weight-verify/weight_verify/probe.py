"""Deterministic, matrix-streamed feed-forward probes. No model code or routing."""
import math
import random
import re

import numpy as np

from .layout import Hashes

PROJ = re.compile(r'(?:(.+)\.)?(gate_up|gate|up|down)_proj(?:\.weight)?')
FAMILIES = ('rmsnorm_gaussian', 'sparse_laplace')


def _activation(configs):
    for config in configs:
        text = config.get('text_config') or config
        if not isinstance(text, dict):
            raise ValueError('invalid text config')
        for key in ('hidden_act', 'hidden_activation', 'activation_function', 'activation'):
            name = str(text.get(key, '')).lower()
            if name in ('relu2', 'relu_squared', 'squared_relu'):
                return 'relu2'
            if name.startswith('gelu'):
                return 'gelu'
            if name in ('silu', 'swish'):
                return 'silu'
    return 'silu'


def _blocks(left, right, activation):
    groups = {}
    for name in sorted(left.keys() & right.keys()):
        match = PROJ.fullmatch(name)
        shape = left[name].shape
        if not match or shape != right[name].shape or len(shape) not in (2, 3) or not all(shape):
            continue
        group = groups.setdefault(match[1] or 'mlp', {})
        if match[2] in group:
            raise ValueError(f'ambiguous probe projection {name}')
        group[match[2]] = name
    for base, keys in groups.items():
        parts = set(keys)
        if parts not in ({'gate', 'up', 'down'}, {'gate_up', 'down'}):
            if parts != {'up', 'down'} or activation != 'relu2':
                continue
        shape = left[keys['down']].shape
        hidden, middle = shape[-2:]
        if any(left[name].shape != shape[:-2] + (middle * (2 if p == 'gate_up' else 1), hidden)
               for p, name in keys.items() if p != 'down'):
            continue
        if len(shape) == 2:
            yield base, keys, 0, hidden
        else:
            for i in range(shape[0]):
                yield f'{base}.{i}', keys, i, hidden


def _inputs(rng, samples, hidden):
    dense = rng.standard_normal((samples, hidden))
    sparse = rng.laplace(size=dense.shape)
    mask = rng.random(dense.shape) < .1
    empty, = np.where(~mask.any(axis=1))
    mask[empty, rng.integers(hidden, size=len(empty))] = True
    x = np.vstack((dense, sparse * mask))
    return x / np.sqrt(np.mean(x * x, axis=1, keepdims=True) + 1e-8)


def _linear(view, expert, x, chunk):
    rows, cols = view.shape[-2:]
    start = expert * rows * cols
    out = np.zeros((len(x), rows))
    hashes = Hashes()
    step = max(1, chunk // cols)
    for i in range(0, rows, step):
        n = min(step, rows - i)
        for j in range(0, cols, chunk):
            # A column slice is needed only when a single row exceeds the window.
            width = min(chunk, cols - j)
            w = view.read(start + i * cols + j, n * width, hashes).reshape(n, width)
            out[:, i:i + n] += x[:, j:j + width] @ w.T
    return out


def _forward(side, keys, expert, x, activation, chunk):
    def linear(name, values):
        return _linear(side[keys[name]], expert, values, chunk)

    if 'gate_up' in keys:
        gate, up = np.split(linear('gate_up', x), 2, axis=1)
    elif 'gate' in keys:
        gate, up = linear('gate', x), linear('up', x)
    else:
        gate, up = linear('up', x), 1.
    if activation == 'relu2':
        z = np.maximum(gate, 0.) ** 2
    elif activation == 'gelu':
        z = .5 * gate * (1 + np.tanh(math.sqrt(2 / math.pi) * (gate + .044715 * gate**3)))
    else:
        z = gate * np.exp(-np.logaddexp(0., -gate))
    return linear('down', z * up)


def _metrics(a, b, projection):
    def log_probs(x):
        z = x @ projection
        z -= z.max(axis=1, keepdims=True)
        return z - np.log(np.sum(np.exp(z), axis=1, keepdims=True))

    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise FloatingPointError
    diff = a - b
    x, y, err = (float(np.linalg.norm(v)) for v in (a, b, diff))
    if not all(map(math.isfinite, (x, y, err))):
        raise FloatingPointError
    cosine = float(np.sum(a * b)) / (x * y) if x and y else 0.
    p, q = log_probs(a), log_probs(b)
    kl = float(np.sum(np.exp(p) * (p - q)) / len(a))
    if not math.isfinite(kl) or not math.isfinite(cosine):
        raise FloatingPointError
    return dict(rel_l2=err / x if x else 'inf' if err else 0.,
                cosine_sim=min(1., max(-1., cosine)) if err else 1.,
                max_abs_err=float(np.max(np.abs(diff))), projected_kl=max(0., kl))


def _worst(rows):
    return {key: (min if key == 'cosine_sim' else max)((row[key] for row in rows), key=float)
            for key in ('rel_l2', 'cosine_sim', 'max_abs_err', 'projected_kl')} if rows else {}


def probe(sides, configs, seed, count, samples, chunk, min_cosine, max_rel):
    activation = _activation(configs)
    rng = random.Random(seed)
    choices = list(_blocks(*sides, activation))
    blocks = []
    for name, keys, expert, hidden in rng.sample(choices, min(count, len(choices))):
        generator = np.random.default_rng(rng.getrandbits(64))
        x = _inputs(generator, samples, hidden)
        projection = generator.standard_normal((hidden, 32)) / math.sqrt(hidden)
        metrics, failures = {}, []
        with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
            a, b = (_forward(side, keys, expert, x, activation, chunk) for side in sides)
            for i, family in enumerate(FAMILIES):
                sl = slice(i * samples, (i + 1) * samples)
                try:
                    m = metrics[family] = _metrics(a[sl], b[sl], projection)
                except FloatingPointError:
                    failures.append(family + ':nonfinite_output')
                    continue
                if m['cosine_sim'] < min_cosine or float(m['rel_l2']) > max_rel:
                    failures.append(family + ':quality_bar')
        blocks.append(dict(name=name, metrics=metrics, worst=_worst(list(metrics.values())), failures=failures))
    return dict(activation=activation, samples=samples, eligible=len(choices), blocks=blocks,
                worst=_worst([b['worst'] for b in blocks if b['worst']]))
