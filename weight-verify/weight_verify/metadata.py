"""JSON integrity checks with bounded, explicit change reporting."""
import json

from .source import digest, parse

FILES = ('config.json', 'generation_config.json', 'tokenizer_config.json', 'tokenizer.json')
ABSENT = object()


def _flags(path):
    key = '.'.join(map(str, path)).lower()
    flags = set()
    if 'chat_template' in key:
        flags.add('chat_template')
    if any(s in key for s in ('special', '_token', 'added_tokens', 'post_processor')):
        flags.add('special_token')
    if 'vocab' in key or 'merges' in key:
        flags.add('vocab')
    if any(s in key for s in ('architectur', 'model_type', 'hidden_size', 'num_hidden_layers',
                              'num_attention_heads', 'num_key_value_heads', 'num_experts', 'head_dim',
                              'intermediate_size', 'max_position')):
        flags.add('architecture')
    if 'rope' in key or 'rotary' in key:
        flags.add('rope')
    return flags


def _short(value):
    if value is ABSENT:
        return '<absent>'
    if isinstance(value, (list, dict)):
        return f'<{type(value).__name__} with {len(value)} entries>'
    if isinstance(value, str):
        value = value[:160]
    return json.dumps(value, ensure_ascii=False)[:160]


def _diff(a, b, path=()):
    if isinstance(a, dict) and isinstance(b, dict):
        for key in sorted(a.keys() | b.keys()):
            yield from _diff(a.get(key, ABSENT), b.get(key, ABSENT), path + (key,))
    elif isinstance(a, list) and isinstance(b, list):
        for i in range(max(len(a), len(b))):
            yield from _diff(a[i] if i < len(a) else ABSENT, b[i] if i < len(b) else ABSENT, path + (i,))
    elif type(a) is not type(b) or a != b:
        yield path, a, b


def _subtree_flags(value):
    flags = set()
    if isinstance(value, dict):
        for key, item in value.items():
            flags.update(_flags([key]))
            flags.update(_subtree_flags(item))
    elif isinstance(value, list):
        for item in value:
            flags.update(_subtree_flags(item))
    return flags


def compare_metadata(left, right):
    reports, configs = {}, [{}, {}]
    for name in FILES:
        a, b = left.metadata(name), right.metadata(name)
        hashes = [digest(a), digest(b)]
        report = reports[name] = dict(sha256=hashes, changes=[], count=0, flags=[], failed=False)
        if a is None and b is None:
            continue
        ref = parse(a) if a is not None else ABSENT
        del a
        cand = ref if hashes[0] == hashes[1] else parse(b) if b is not None else ABSENT
        del b
        if any(v is not ABSENT and not isinstance(v, dict) for v in (ref, cand)):
            raise ValueError(f'expected a JSON object in {name}')
        if name == 'config.json':
            configs = [v if v is not ABSENT else {} for v in (ref, cand)]
        if ref is not cand:
            flags = set()
            for path, old, new in _diff(ref, cand):
                tags = _flags(path) | _subtree_flags(old) | _subtree_flags(new)
                storage = name == 'config.json' and path[:1] in (
                    ('quantization_config',), ('torch_dtype',), ('dtype',))
                if storage:
                    flags.add('storage')
                if not storage or tags:
                    report['failed'] = True
                flags.update(tags)
                report['count'] += 1
                if len(report['changes']) < 64:
                    report['changes'].append(dict(path=path, reference=_short(old), candidate=_short(new)))
            report['flags'] = sorted(flags)
        del ref, cand
    return reports, configs
