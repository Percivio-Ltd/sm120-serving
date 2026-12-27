"""Command-line interface for weight-verify."""
import argparse
import importlib
import json
from pathlib import Path

from . import __version__
from .source import HUB, Budget
from .verify import compare


def _plugin(spec):
    module, sep, name = spec.partition(':')
    if not sep or not module or not name:
        raise ValueError('expected --adapter module:callable')
    fn = getattr(importlib.import_module(module), name, None)
    if not callable(fn):
        raise ValueError('adapter callable not found')
    return fn


def _number(value):
    return f'{float(value):.5g}' if value is not None else '-'


def render(report, worst):
    counts = report.get('remote_bytes')
    transfer = ('Remote bytes  reference {reference}  candidate {candidate}  total {total}'.format(**counts)
                if counts else '')
    if 'error' in report:
        return ('FAIL_DIFF  ' + report['error'] + '\n' + transfer).rstrip()
    scope = 'complete' if report['complete'] else 'partial'
    lines = [f"{report['verdict']}  {report['mode']} ({scope})  "
             f"{report['checked_tensors']}/{len(report['tensors'])} matched tensors checked, "
             f"{report['checked_elements']:,} elements"]
    lines.append(transfer)
    for name, item in report['metadata'].items():
        a, b = item['sha256']
        label = 'absent on both' if a is b is None else 'identical' if a == b else 'SHA-256 changed'
        if 'compared' in item:
            label = f"{len(item['compared'])} fields compared, {len(item['unpaired'])} unpaired"
        if item['count']:
            label += f", {item['count']} changes " + ' '.join(item['flags'])
        lines.append(f'  {name}  {label}')
    for key in ('missing', 'extra'):
        if report[key]:
            lines.append(f"  {key} ({len(report[key])})  " + ', '.join(report[key][:10]))
    rows = report['tensors']
    changes = [r for r in rows if r['dtypes'][0] != r['dtypes'][1]]
    lines.append(f"  dtype changes {len(changes)}, split views {sum(map(len, report['mappings']))}")
    if report['categories']:
        labels = ('max', 'p99.9', 'RMSE', 'MAE', 'rel L2', 'SQNR dB', 'cosine', 'exact')
        lines.append(f'{"category":<16}' + ''.join(f' {k:>10}' for k in labels))
        for name, metrics in report['categories'].items():
            fields = ('max_abs_err', 'p99_9_abs_err', 'rmse', 'mae', 'rel_l2_err', 'sqnr_db',
                      'cosine_sim', 'exact_match_frac')
            lines.append(f'{name:<16}' + ''.join(f' {_number(metrics.get(k)):>10}' for k in fields))
    changed = [r for r in rows if 'sqnr_db' in r.get('metrics', {}) and not r['lossless']]
    if changed and worst:
        lines.append('Lowest SQNR (dB)')
        for row in sorted(changed, key=lambda r: float(r['metrics']['sqnr_db']))[:worst]:
            lines.append(f"  {_number(row['metrics']['sqnr_db']):>9}  {row['name']}")
    problems = [r for r in rows if r['failures'] or r['anomalies'] or r.get('sensitive_diff')]
    if problems:
        lines.append(f'Flags on {len(problems)} tensors')
        for row in problems[:12]:
            flags = sorted(set(row['failures'] + row['anomalies'])) or ['sensitive_diff (allowed)']
            lines.append(f"  {row['name']}  {', '.join(flags)}")
    probe = report['probe']
    if probe:
        lines.append(f"Probes  {probe['activation']}  {len(probe['blocks'])}/{probe['eligible']} blocks"
                     f"  {probe['samples']} inputs each (RMSNorm Gaussian, sparse Laplace)")
        lines.append('     rel L2     cosine        max    proj KL  worst by input family')
        for block in probe['blocks'] + [dict(name='worst', worst=probe['worst'], failures=[])]:
            fields = ('rel_l2', 'cosine_sim', 'max_abs_err', 'projected_kl')
            values = ''.join(f' {_number(block["worst"].get(k)):>10}' for k in fields)
            lines.append(f"{values}  {block['name']}  {' '.join(block['failures'])}".rstrip())
    if report['failures']:
        lines.append('Failed checks  ' + ', '.join(report['failures'][:8]))
    if not report['complete']:
        lines.append('No whole-checkpoint equivalence claim.')
    return '\n'.join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(prog='weight-verify', description='Audit safetensors and GGUF checkpoints.',
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--version', action='version', version=f'%(prog)s {__version__}')
    parser.add_argument('reference', help='official directory, GGUF or hf://org/repo[@revision][/file.gguf]')
    parser.add_argument('candidate', help='candidate directory, GGUF or hf://org/repo[@revision][/file.gguf]')
    parser.add_argument('--mode', choices=('headers', 'sample', 'full'), default='sample',
                        help='full transfers every compared weight on remote sources')
    parser.add_argument('--max-gb', type=float, help='combined remote response budget in decimal GB')
    parser.add_argument('--probe-blocks', nargs='?', type=int, const=4, metavar='N',
                        help='probe up to N matched MLP or expert blocks (4 if N omitted)')
    parser.add_argument('--probe-samples', type=int, default=8, help='probe inputs per distribution and block')
    parser.add_argument('--min-probe-cosine', type=float, default=.99, help='minimum probe output cosine')
    parser.add_argument('--max-probe-rel-l2', type=float, default=.05, help='maximum probe output relative L2')
    parser.add_argument('--seed', type=int, default=42, help='seed for stratified samples')
    parser.add_argument('--sample-per-category', type=int, default=4, help='tensor budget per category')
    parser.add_argument('--sample-elements', type=int, default=65536, help='element budget per sampled tensor')
    parser.add_argument('--chunk-elements', type=int, default=262144, help='stream window, at most 1048576')
    parser.add_argument('--min-sqnr-db', type=float, default=15., help='per-tensor SQNR floor')
    parser.add_argument('--min-cosine', type=float, default=.98, help='per-tensor cosine floor')
    parser.add_argument('--allow-sensitive-diff', action='store_true', help='still apply quality and anomaly checks')
    formats = ('auto', 'mxfp4', 'nvfp4', 'int8', 'int4')
    parser.add_argument('--reference-format', type=str.lower, choices=formats, default='auto')
    parser.add_argument('--candidate-format', '--format', type=str.lower, choices=formats, default='auto')
    parser.add_argument('--block-size', type=int, help='INT block size, inferred from scale count by default')
    parser.add_argument('--no-fused', dest='fused', action='store_false', help='disable splitting projections and expert stacks')
    parser.add_argument('--adapter', metavar='MODULE:CALLABLE', help='trusted local layout adapter')
    parser.add_argument('--hf-base-url', default=HUB, help='Hub mirror, credentials only sent to the default Hub')
    parser.add_argument('--json', type=Path, dest='output', metavar='PATH', help='write a machine-readable report')
    parser.add_argument('--worst', type=int, default=10, help='number of lowest-SQNR tensors to show')
    args = vars(parser.parse_args(argv))
    output, worst = args.pop('output'), args.pop('worst')
    if worst < 0:
        parser.error('--worst must be nonnegative')
    try:
        if args['adapter']:
            args['adapter'] = _plugin(args['adapter'])
        report = compare(**args)
    except (ValueError, OSError, ArithmeticError, ImportError, RecursionError) as exc:
        report = dict(verdict='FAIL_DIFF', mode=args['mode'], complete=False, error=str(exc),
                      remote_bytes=getattr(exc, 'remote_bytes', Budget().counts()))
    print(render(report, worst))
    if output:
        try:
            with output.open('w', encoding='utf-8') as target:
                json.dump(report, target, indent=2, allow_nan=False)
                target.write('\n')
        except OSError as exc:
            parser.error(f'cannot write report ({exc.strerror})')
    return 2 if report['verdict'] == 'FAIL_DIFF' else 0
