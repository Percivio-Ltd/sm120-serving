"""Compare inventory first, then stream the selected logical tensors exactly once."""
from __future__ import annotations

import math
import random
import re
import statistics
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from .ggml import BLOCKS
from .layout import CustomTensor, Hashes, Weight, weights
from .metadata import compare_metadata
from .metrics import Stats
from .probe import probe
from .source import HUB, Budget, Source, VerificationFailure


def category(name):
    text = name.lower()
    if 'mtp' in text or 'draft' in text:
        return 'mtp_draft'
    if 'engram' in text:
        return 'engram'
    if 'lm_head' in text or text == 'output.weight':
        return 'lm_head'
    if 'embed' in text or 'tok_embeddings' in text:
        return 'embed'
    if 'norm' in text:
        return 'norm'
    if 'router' in text or re.search(r'(^|[._])gate($|\.|_weight|_bias)', text):
        return 'router'
    if 'shared_expert' in text:
        return 'shared_expert'
    if 'expert' in text:
        return 'routed_expert'
    if any(s in text for s in ('attn', 'attention', 'q_proj', 'k_proj', 'v_proj', 'o_proj')):
        return 'attn'
    return 'other'


def sensitive(name):
    # An MLP gate_proj is a projection, not the MoE routing gate.
    return (category(name) in ('norm', 'router', 'embed', 'lm_head')
            or bool(re.search(r'lm_head|norm|embed|router|(^|[._])gate($|\.|_weight|_bias)', name.lower())))


@dataclass
class View:
    weight: object
    shape: tuple
    offset: int = 0

    def read(self, start, count, hashes):
        start += self.offset
        if isinstance(self.weight, CustomTensor):
            values = np.asarray(self.weight.read(start, count))
            if values.shape != (count,) or values.dtype.kind not in 'biuf':
                raise ValueError('adapter must return the requested number of real values')
            return values
        return self.weight.read(start, count, hashes)


def _expert_views(left, right, mappings):
    """Keep all projections of an expert together when just one stack needs splitting."""
    pattern = re.compile(r'(.*\bexperts)\.((?:gate_up|gate|up|down)_proj(?:\.weight)?)')
    groups = {m[1] for name in left.keys() ^ right.keys() if (m := pattern.fullmatch(name))}
    for side, mapping in zip((left, right), mappings):
        for name in sorted(side):
            match = pattern.fullmatch(name)
            if not match or match[1] not in groups or len(side[name].shape) != 3:
                continue
            stack = side.pop(name)
            count, rows, cols = stack.shape
            if not 1 <= count <= 65536:
                raise ValueError('invalid expert count')
            mapping[name] = []
            for i in range(count):
                part = f'{match[1]}.{i}.{match[2]}'
                if part in side:
                    raise ValueError(f'duplicate expert {part}')
                side[part] = View(stack.weight, (rows, cols), i * rows * cols)
                mapping[name].append(part)


def _split(one, other, mappings):
    for name in sorted(one.keys() - other.keys()):
        match = re.fullmatch(r'(.*\.)?(gate_up_proj|qkv_proj)(\.(?:weight|bias))?', name)
        if not match:
            continue
        prefix, projection, suffix = match.groups('')
        parts = ('gate', 'up') if projection == 'gate_up_proj' else ('q', 'k', 'v')
        names = [prefix + p + '_proj' + suffix for p in parts]
        if not all(n in other and n not in one for n in names):
            continue
        fused = one[name]
        shapes = [other[n].shape for n in names]
        if (len(fused.shape) not in (1, 2) or any(not s or s[1:] != fused.shape[1:] for s in shapes)
                or sum(s[0] for s in shapes) != fused.shape[0]):
            continue
        del one[name]
        offset = fused.offset
        for part, shape in zip(names, shapes):
            one[part] = View(fused.weight, shape, offset)
            offset += math.prod(shape)
        mappings[name] = names


def _windows(total, budget, rng):
    if total <= budget:
        yield 0, total
        return
    strata = min(4, budget)
    for i in range(strata):
        start, end = total * i // strata, total * (i + 1) // strata
        length = budget * (i + 1) // strata - budget * i // strata
        yield rng.randint(start, end - length), length


def _sample_limits(sources, inventories, sample_elements):
    """Leave one block out of the largest tensor in each small remote GGUF shard."""
    limits = {}
    for source, raw in zip(sources, inventories):
        if not source.remote or source.gguf is None:
            continue
        shards = defaultdict(list)
        for t in raw.values():
            shards[t.shard].append(t)
        for name, tensors in shards.items():
            source.unread[name] = [(min(t.offset for t in tensors), max(t.offset + t.nbytes for t in tensors))]
            t = max(tensors, key=lambda item: item.nbytes)
            width = BLOCKS[t.dtype][0] if t.dtype in BLOCKS else 1
            # Four unaligned windows can round outwards by up to eight blocks.
            if width < t.count <= sample_elements + 8 * width:
                limits[t] = t.count - width
    return limits


def _peers(rows):
    groups = defaultdict(list)
    for row in rows:
        if 'sqnr_db' in row.get('metrics', {}):
            key = re.sub(r'(?<=\.)\d+(?=\.)', '#', row['name'])
            groups[key, tuple(row['shape']), tuple(row['dtypes'])].append(row)
    for group in groups.values():
        if len(group) < 3:
            continue
        scores = [min(100., float(r['metrics']['sqnr_db'])) for r in group]
        median = statistics.median(scores)
        for row, score in zip(group, scores):
            if median - score >= 20:
                row['anomalies'].append('sqnr_outlier')


def _measure(row, views, windows, chunk, totals, sqnr, cosine, allow_sensitive):
    stats = Stats()
    hashes = [Hashes(), Hashes()]
    with np.errstate(over='raise', invalid='ignore', divide='raise'):
        for start, length in windows:
            for pos in range(start, start + length, chunk):
                count = min(chunk, start + length - pos)
                stats.add(*(v.read(pos, count, h) for v, h in zip(views, hashes)))
    totals[row['category']].merge(stats)
    row['windows'] = windows
    row['checked'] = sum(n for _, n in windows)
    row['sha256'] = [h.result() for h in hashes]
    a, b = (v.weight for v in views)
    same_layout = isinstance(a, Weight) and isinstance(b, Weight) and a.layout() == b.layout()
    row['bit_exact'] = same_layout and row['sha256'][0] == row['sha256'][1] and a.dtype == b.dtype
    metrics = row['metrics'] = stats.metrics()
    row['anomalies'] = stats.anomalies()
    changed = stats.equal != stats.n
    if changed and (float(metrics['sqnr_db']) < sqnr or metrics['cosine_sim'] < cosine):
        row['failures'].append('quality_bar')
    if sensitive(row['name']) and (changed or (same_layout and not row['bit_exact'])):
        row['sensitive_diff'] = True
        if not allow_sensitive:
            row['failures'].append('sensitive_diff')
    row['lossless'] = not changed and not stats.invalid


def compare(reference, candidate, *, mode='sample', max_gb=None, hf_base_url=HUB, **options):
    """Compare both sources under a shared remote transfer cap."""
    budget = Budget(max_gb)
    sources = [Source(path, hf_base_url, budget, side)
               for path, side in ((reference, 'reference'), (candidate, 'candidate'))]
    try:
        report = _compare(sources, mode, **options)
    except VerificationFailure as exc:
        report = dict(verdict='FAIL_DIFF', mode=mode, complete=False, failures=[exc.flag], error=str(exc))
    except (ValueError, OSError, ArithmeticError, ImportError, RecursionError) as exc:
        # Preserve the library's exceptions and let the CLI report partial reads.
        exc.remote_bytes = budget.counts()
        raise
    report['remote_bytes'] = budget.counts()
    report['max_gb'] = max_gb
    return report


def _compare(sources, mode, *, seed=42, sample_per_category=4,
            sample_elements=65536, chunk_elements=262144, min_sqnr_db=15., min_cosine=.98,
            allow_sensitive_diff=False, reference_format='auto', candidate_format='auto',
            block_size=None, adapter=None, fused=True, probe_blocks=None, probe_samples=8,
            min_probe_cosine=.99, max_probe_rel_l2=.05):
    """Return a strict-JSON-compatible report. A sample verdict only covers the recorded windows."""
    if mode not in ('full', 'sample', 'headers'):
        raise ValueError('expected full, sample or headers mode')
    if not 1 <= chunk_elements <= 1048576 or min(sample_per_category, sample_elements) < 1:
        raise ValueError('invalid chunk or sample size')
    if probe_blocks is not None and (probe_blocks < 1 or mode == 'headers'):
        raise ValueError('--probe-blocks requires a positive count and sample or full mode')
    if probe_samples < 1:
        raise ValueError('--probe-samples must be positive')
    if (not math.isfinite(min_sqnr_db) or not -1 <= min_cosine <= 1 or
            not -1 <= min_probe_cosine <= 1 or not math.isfinite(max_probe_rel_l2) or max_probe_rel_l2 < 0 or
            (block_size is not None and block_size < 1)):
        raise ValueError('invalid quality threshold or block size')

    inventories = [source.inventory(allow_empty=adapter is not None) for source in sources]
    limits = _sample_limits(sources, inventories, sample_elements) if mode == 'sample' else {}
    metadata, configs = compare_metadata(*sources)
    formats = [reference_format, candidate_format]
    sides = []
    provenance = []
    for source, config, fmt, raw in zip(sources, configs, formats, inventories):
        tensors = weights(source, config, fmt, block_size, adapter, raw)
        sides.append({n: View(w, tuple(w.shape)) for n, w in tensors.items()})
        container = 'gguf' if source.gguf is not None else 'safetensors'
        provenance.append(dict(**source.provenance(), container=container, index_sha256=source.index_sha256,
                               headers_sha256=source.headers, tensors=len(tensors),
                               elements=sum(math.prod(w.shape) for w in tensors.values())))
    left, right = sides
    mappings = [{}, {}]
    if any(source.gguf is not None for source in sources):
        for side in sides:
            for name in list(side):
                key = name.replace('.shared_experts.', '.shared_expert.')
                if re.search(r'\bexperts\.(gate_up|gate|up|down)_proj$', key):
                    key += '.weight'
                if key != name:
                    if key in side:
                        raise ValueError(f'duplicate canonical name {key}')
                    side[key] = side.pop(name)
    if fused:
        _expert_views(left, right, mappings)
        _split(left, right, mappings[0])
        _split(right, left, mappings[1])
    missing = sorted(left.keys() - right.keys())
    extra = sorted(right.keys() - left.keys())
    rows, strata = [], defaultdict(list)
    failures = [name for name, m in metadata.items() if m['failed']]
    if missing:
        failures.append('missing')
    if extra:
        failures.append('extra')
    for name in sorted(left.keys() & right.keys()):
        a, b = left[name], right[name]
        row = dict(name=name, category=category(name), shape=a.shape, elements=math.prod(a.shape),
                   dtypes=[a.weight.dtype, b.weight.dtype], failures=[], anomalies=[])
        if a.shape != b.shape:
            row.update(candidate_shape=b.shape, candidate_elements=math.prod(b.shape))
            row['failures'].append('shape_mismatch')
        else:
            strata[row['category']].append(row)
        rows.append(row)
    rng = random.Random(seed)
    categories = defaultdict(Stats)
    selected = []
    if mode != 'headers':
        for group in strata.values():
            if mode == 'sample' and len(group) > sample_per_category:
                group = rng.sample(group, sample_per_category)
            selected.extend(group)
        for row in selected:
            name = row['name']
            total = row['elements']
            if limits:
                for view in (left[name], right[name]):
                    limit = limits.get(getattr(view.weight, 'data', None))
                    if limit is not None and limit > view.offset:
                        total = min(total, limit - view.offset)
            windows = list(_windows(total, sample_elements if mode == 'sample' else total, rng))
            _measure(row, (left[name], right[name]), windows, chunk_elements, categories,
                     min_sqnr_db, min_cosine, allow_sensitive_diff)
        _peers(selected)
    for row in rows:
        for issue in row['anomalies']:
            if issue == 'all_zero' and row['lossless']:
                continue  # unchanged zero biases are common
            row['failures'].append(issue)
        if row['failures']:
            failures.append(row['name'])
    probes = None
    if probe_blocks is not None:
        probes = probe(sides, configs, seed, probe_blocks, probe_samples, chunk_elements,
                       min_probe_cosine, max_probe_rel_l2)
        if not probes['blocks']:
            failures.append('probe:no_matched_blocks')
        failures.extend('probe:' + b['name'] for b in probes['blocks'] if b['failures'])
    checked = sum(row['checked'] for row in selected)
    complete = mode != 'headers' and not (missing or extra) and len(rows) == len(selected) and all(
        row['checked'] == row['elements'] for row in selected)
    if failures:
        verdict = 'FAIL_DIFF'
    elif mode == 'headers':
        verdict = 'HEADERS_ONLY'
    elif not checked:
        verdict = 'FAIL_DIFF'
        failures.append('no comparable elements')
    elif probes and probes['worst']['max_abs_err']:
        verdict = 'QUANTIZED_CLEAN'
    elif (not any(mappings) and provenance[0]['container'] == provenance[1]['container']
          and (sources[0].gguf is None or sources[0].headers == sources[1].headers)
          and all(r['bit_exact'] and r['lossless'] for r in selected)
          and all(m['sha256'][0] == m['sha256'][1] for m in metadata.values())):
        verdict = 'BIT_EXACT'
    elif all(r['lossless'] for r in selected):
        verdict = 'LOSSLESS_EQUIVALENT'
    else:
        verdict = 'QUANTIZED_CLEAN'
    return dict(verdict=verdict, mode=mode, complete=complete, seed=seed,
                checked_tensors=len(selected), checked_elements=checked, failures=failures,
                reference=provenance[0], candidate=provenance[1], metadata=metadata, missing=missing,
                extra=extra, mappings=mappings, tensors=rows,
                categories={k: s.metrics() for k, s in sorted(categories.items())},
                probe=probes,
                policy=dict(min_sqnr_db=min_sqnr_db, min_cosine=min_cosine,
                            allow_sensitive_diff=allow_sensitive_diff, sample_elements=sample_elements,
                            sample_per_category=sample_per_category, formats=formats, block_size=block_size,
                            probe_blocks=probe_blocks, probe_samples=probe_samples,
                            min_probe_cosine=min_probe_cosine, max_probe_rel_l2=max_probe_rel_l2))
