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


def _compare(report, name, ref, cand):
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


def compare_metadata(left, right):
    if left.gguf is not None or right.gguf is not None:
        return _compare_gguf(left, right)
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
        _compare(report, name, ref, cand)
        del ref, cand
    return reports, configs


ARCH = {
    'embedding_length': 'hidden_size', 'block_count': 'num_hidden_layers',
    'attention.head_count': 'num_attention_heads', 'attention.head_count_kv': 'num_key_value_heads',
    'feed_forward_length': 'intermediate_size', 'expert_count': 'num_experts',
    'context_length': 'max_position_embeddings', 'vocab_size': 'vocab_size',
}
SPECIAL = {'bos_token_id': 'bos_token_id', 'eos_token_id': 'eos_token_id',
           'padding_token_id': 'pad_token_id', 'unknown_token_id': 'unk_token_id'}


def _gguf_fields(fields, both):
    arch = fields.get('general.architecture')
    config = {dest: fields[f'{arch}.{key}'] for key, dest in ARCH.items() if f'{arch}.{key}' in fields}
    if arch is not None:
        if not isinstance(arch, str):
            raise ValueError('invalid general.architecture')
        config['model_type'] = arch.replace('_', '').lower()
    tokenizer = {k.removeprefix('tokenizer.ggml.'): v for k, v in fields.items() if k.startswith('tokenizer.ggml.')}
    for key, dest in SPECIAL.items():
        if key in tokenizer:
            config[dest] = tokenizer[key]
    if 'tokens' in tokenizer:
        tokens = tokenizer.pop('tokens')
        if not isinstance(tokens, list) or not all(isinstance(t, str) for t in tokens):
            raise ValueError('invalid tokenizer.ggml.tokens')
        tokenizer['vocab'] = {str(i): t for i, t in enumerate(tokens)}
        config.setdefault('vocab_size', len(tokens))
    if not both:
        tokenizer = {k: v for k, v in tokenizer.items() if k in ('vocab', 'merges')}
    chat = {'chat_template': fields['tokenizer.chat_template']} if 'tokenizer.chat_template' in fields else {}
    return config, chat, tokenizer


def _hf_fields(source):
    def load(name):
        raw = source.metadata(name)
        value = parse(raw) if raw is not None else {}
        if not isinstance(value, dict):
            raise ValueError(f'expected a JSON object in {name}')
        return value

    config, tc, tj = load('config.json'), load('tokenizer_config.json'), load('tokenizer.json')
    text = config.get('text_config') or config
    if not isinstance(text, dict) or not isinstance(tj.get('model', {}), dict):
        raise ValueError('invalid text config or tokenizer model')
    core = {k: text[k] for k in (*ARCH.values(), *SPECIAL.values(), 'model_type') if k in text}
    if 'num_local_experts' in text:
        core.setdefault('num_experts', text['num_local_experts'])
    classes = text.get('architectures')
    if isinstance(classes, list) and classes and isinstance(classes[0], str) and classes[0].endswith('ForCausalLM'):
        core.setdefault('model_type', classes[0].removesuffix('ForCausalLM'))
    if isinstance(core.get('model_type'), str):
        core['model_type'] = core['model_type'].replace('_', '').lower()
    model = tj.get('model', {})
    vocab = model.get('vocab')
    tokenizer = {}
    if isinstance(vocab, dict):
        by_id = {str(i): t for t, i in vocab.items()}
        if len(by_id) != len(vocab):
            raise ValueError('duplicate vocabulary ID')
    elif isinstance(vocab, list):
        by_id = {str(i): t[0] if isinstance(t, list) and t else t for i, t in enumerate(vocab)}
    else:
        by_id = {}
    added = tj.get('added_tokens', [])
    if not isinstance(added, list):
        raise ValueError('invalid added_tokens')
    for item in added:
        if isinstance(item, dict) and 'id' in item and 'content' in item:
            by_id[str(item['id'])] = item['content']
    if vocab is not None:
        tokenizer['vocab'] = by_id
        core.setdefault('vocab_size', len(by_id))
    if 'merges' in model:
        if not isinstance(model['merges'], list) or any(
                not isinstance(m, str) and not (isinstance(m, list) and all(isinstance(t, str) for t in m))
                for m in model['merges']):
            raise ValueError('invalid vocabulary merges')
        tokenizer['merges'] = [' '.join(m) if isinstance(m, list) else m for m in model['merges']]
    chat = {'chat_template': tc['chat_template']} if 'chat_template' in tc else {}
    return config, (core, chat, tokenizer)


def _compare_gguf(left, right):
    both = left.gguf is not None and right.gguf is not None
    configs, sides, reports = [], [], {}
    for source in (left, right):
        if source.gguf is not None:
            fields = _gguf_fields(source.gguf, both)
            config = fields[0]
        else:
            config, fields = _hf_fields(source)
        configs.append(config)
        sides.append(fields)
    for name, a, b in zip(('config.json', 'tokenizer_config.json', 'tokenizer.json'), *sides):
        keys = a.keys() | b.keys() if both or name == 'tokenizer_config.json' else a.keys() & b.keys()
        skipped = sorted((a.keys() | b.keys()) - keys)
        a, b = ({k: v for k, v in side.items() if k in keys} for side in (a, b))
        hashes = [digest(json.dumps(side, sort_keys=True).encode()) for side in (a, b)]
        report = reports[name] = dict(sha256=hashes, compared=sorted(keys), unpaired=skipped,
                                      changes=[], count=0, flags=[], failed=False)
        _compare(report, name, a, b)
    return reports, configs
