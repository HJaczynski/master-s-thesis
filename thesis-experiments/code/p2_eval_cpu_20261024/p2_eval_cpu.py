"""CPU deployment evaluation of P2 students (p2-eval-cpu-20261024): accuracy-latency points on stud-3.

Reuses cpu_runtimes_20261021/cpu_study.py by import with this study's protocol (exactly as cpu_int8_mixed_20261022
does): stage_prepare (copy + hash of the source ONNX graph and its source accuracy receipt), stage_convert
(OpenVINO FP32 IR), stage_accuracy (frozen loader/preprocess/rows/scorer, ORT reproduction gate, OV-FP32 runtime
parity gate) and stage_timing (20 warm-ups, 3 passes x 128 development images, per-stage stamps; arm order
shuffled per round; >5 AP loss blocks timing) are the verified P1a implementations, unchanged.

Overrides (this file):
  * cases come from cases.json (written by `--mode resolve`, standard library only, login-node safe): one ONNX
    graph per case with its sha256, the source study receipt it came from (P2 training study, P2b pruning study or
    small-detectors-20261018) and params/MACs;
  * source_root(cfg, case) -> case['source_root'] (absolute), and the ORT reproduction gate compares against
    case['source_accuracy'] (accuracy-onnx-4 for trained students: the training study's own ORT FP32 receipt);
  * stage list: prepare, graph-stats (Conv/Gemm MACs from ONNX shape inference + initializer count), convert,
    accuracy.ort-fp32.{4,1}, accuracy.ov-fp32.4 (runtime gate only, not timed), accuracy.ov-bf16.{4,1}, then
    timing rounds over {ort-fp32, ov-bf16} x {1, 4} threads;
  * identity hashes the cases file, every source receipt and graph, the OpenVINO overlay freeze, the locked lock
    file and the whole runtime copy (this package and every imported sibling package).
CPU only: every worker requires CUDA_VISIBLE_DEVICES='' (small_detectors_20261018.study_common.allocation_gate).
"""
from __future__ import annotations
import argparse
import csv
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys
import time
import traceback
import uuid

HERE = Path(__file__).resolve().parent
RUNTIME = HERE.parent
PREVIOUS = RUNTIME / 'cpu_runtimes_20261021'
if str(PREVIOUS) not in sys.path:
    sys.path.insert(0, str(PREVIOUS))
import cpu_study as base  # noqa: E402  (also puts small_detectors_20261018 and the runtime root on sys.path)
from study_common import read, write, sha, allocation_gate, cpu_signature, decision  # noqa: E402

PROTOCOL = read(HERE / 'protocol.json')
ARMS = PROTOCOL['arms']
TIMED = PROTOCOL['timed_arms']


def protocol_path(cfg):
    return Path(cfg['protocol']) if cfg.get('protocol') else HERE / 'protocol.json'


def configure(cfg):
    """Load this study's protocol (settings['protocol'] overrides the packaged file, e.g. for local tests)."""
    global PROTOCOL, ARMS, TIMED
    PROTOCOL = read(protocol_path(cfg))
    ARMS, TIMED = PROTOCOL['arms'], PROTOCOL['timed_arms']
    return PROTOCOL


def cases_path(cfg):
    return Path(cfg.get('cases_file') or Path(cfg['study_root']) / 'cases.json')


def install(cfg):
    """Bind this study's protocol, arms and case list into the reused cpu_study module (in this process only)."""
    configure(cfg)
    cases = read(cases_path(cfg))['cases']
    p = dict(PROTOCOL, cases=cases, case_arms={'yolo': PROTOCOL['case_arms'], 'ssd': PROTOCOL['case_arms']})
    base.PROTOCOL, base.ARMS, base.GRAPH_STAGE = p, ARMS, PROTOCOL['graph_stages']
    base.source_root = lambda cfg_, case: Path(case['source_root'])
    return p


def validate_splits(cfg):
    """study_common.validate_splits with the split counts taken from the protocol."""
    data = Path(cfg['data'])
    counts = PROTOCOL['data_counts']
    values = {}
    for split, path in (('training', data / 'training-manifest.json'), ('development', data / 'development-manifest.json'),
                        ('calibration', Path(cfg['calibration_manifest']))):
        manifest = read(path)
        ids = [r['id'] for r in manifest['images']]
        if manifest.get('source') != 'train2017' or manifest.get('split') != split:
            raise ValueError(f'Wrong dataset/split: {split}')
        if len(ids) != counts[split] or len(set(ids)) != counts[split]:
            raise ValueError(f'Wrong count/duplicates: {split}')
        if any(r['file_name'] != f"{r['id']:012d}.jpg" for r in manifest['images']):
            raise ValueError('Unexpected or unsafe COCO filename')
        values[split] = ids
    if any(set(values[a]) & set(values[b]) for a, b in [('training', 'development'), ('training', 'calibration'),
                                                        ('development', 'calibration')]):
        raise ValueError('Calibration, development and adaptation overlap')
    ann = read(data / 'annotations/development.json')
    if set(values['development']) != {r['id'] for r in ann['images']}:
        raise ValueError('Annotation membership mismatch')
    return {'development': values['development'], 'counts': {k: len(v) for k, v in values.items()}}


# ---------------------------------------------------------------- resolve (stdlib; login-node safe)
def resolve(cfg, spec_path):
    """Build cases.json from cases-spec.json: graph path/sha256 from <source_root>/completed/export.json, the source
    accuracy receipt, params (checkpoint parameters, ONNX initializer elements) and P2b MACs when recorded."""
    spec = read(spec_path)
    roots = cfg['source_roots']
    out, missing = [], []
    for item in spec['cases']:
        root = Path(roots[item['study']]) / 'results' / item['source_case']
        try:
            export = read(root / 'completed' / 'export.json')
            accuracy = read(root / 'completed' / f"{item['source_accuracy']}.json")
            if export['status'] != 'passed' or accuracy['status'] != 'passed':
                raise ValueError('source receipt not passed')
            graph = Path(export['graph'])
            digest = sha(graph)
            if export.get('graph_sha256') and export['graph_sha256'] != digest:
                raise ValueError('graph sha256 differs from its export receipt')
            if export['outputs'].get(str(graph)) not in (None, digest):
                raise ValueError('graph sha256 differs from the receipt outputs')
        except Exception as error:
            missing.append({'id': item['id'], 'source': str(root), 'reason': str(error)})
            continue
        out.append({'id': item['id'], 'model': item['model'], 'target': 'cpu', 'size': item['size'],
                    'family': 'ssd' if item['model'] == 'ssdlite320' else 'yolo', 'group': item['group'],
                    'role': item['role'], 'control': item.get('control'), 'study': item['study'],
                    'source_case': item['source_case'], 'source_root': str(root), 'source_accuracy': item['source_accuracy'],
                    'graph': str(graph), 'graph_sha256': digest,
                    'params': export.get('params', export.get('checkpoint_parameters')),
                    'onnx_initializer_elements': export.get('onnx_initializer_elements'),
                    'torch_pruning_macs': export.get('macs'), 'source_ORT_accuracy': accuracy['accuracy']})
    value = {'study': PROTOCOL['study'], 'spec': str(spec_path), 'spec_sha256': sha(spec_path), 'cases': out,
             'missing': missing, 'resolved_at': datetime.now(timezone.utc).isoformat()}
    return value


# ---------------------------------------------------------------- contracts
def case_by_id(cfg, case_id):
    return next(c for c in read(cases_path(cfg))['cases'] if c['id'] == case_id)


def identity(cfg, case):
    splits = validate_splits(cfg)
    data = Path(cfg['data'])
    src = Path(case['source_root'])
    paths = [Path(case['graph']), src / 'completed' / 'export.json', src / 'completed' / f"{case['source_accuracy']}.json",
             cases_path(cfg), protocol_path(cfg), data / 'development-manifest.json', data / 'development-images.json',
             data / 'annotations/development.json']
    for key in ('environment_lock', 'openvino_freeze'):
        if cfg.get(key):
            paths.append(Path(cfg[key]))
    paths += sorted(p for p in RUNTIME.rglob('*') if p.is_file() and p.suffix in ('.py', '.json', '.sh')
                    and '__pycache__' not in p.parts)
    if sha(case['graph']) != case['graph_sha256']:
        raise ValueError(f"Source graph changed since resolve: {case['graph']}")
    versions = {d.metadata['Name'].lower(): d.version for d in importlib.metadata.distributions()}
    for name, expected in cfg['expected_packages'].items():
        if versions.get(name) != expected:
            raise ValueError(f'Pinned package differs: {name}: {versions.get(name)} != {expected}')
    return {'case': case, 'settings': cfg, 'splits': splits, 'files': {str(p.resolve()): sha(p) for p in paths},
            'packages': versions, 'python': sys.version, 'executable': sys.executable}


def stage_sequence(case):
    stages = ['prepare', 'graph-stats', 'convert']
    stages += [f'accuracy.{arm}.{t}' for arm, t in PROTOCOL['accuracy_stages']]
    pairs = [(arm, t) for arm in TIMED for t in PROTOCOL['cpu_threads']]
    for r in range(PROTOCOL['timing_rounds']):
        order = list(pairs)
        random.Random(PROTOCOL['seed'] + r).shuffle(order)
        stages += [f'timing.{arm}.{t}.{r}' for arm, t in order]
    return stages


def stage_graph_stats(case, root):
    """Conv/ConvTranspose/Gemm/MatMul MACs of the source ONNX graph via ONNX shape inference (runtime-agnostic)."""
    import onnx
    from onnx import numpy_helper, shape_inference
    path = base.require(root, 'prepare')['onnx']
    model = shape_inference.infer_shapes(onnx.load(path))
    g = model.graph
    shapes = {}
    for v in list(g.value_info) + list(g.input) + list(g.output):
        dims = [d.dim_value for d in v.type.tensor_type.shape.dim]
        if dims and all(d > 0 for d in dims):
            shapes[v.name] = dims
    inits = {t.name: list(t.dims) for t in g.initializer}
    macs, by_op, unknown = 0, {}, 0
    for n in g.node:
        if n.op_type in ('Conv', 'ConvTranspose'):
            w, out = inits.get(n.input[1]), shapes.get(n.output[0])
            if not w or not out:
                unknown += 1
                continue
            groups = next((a.i for a in n.attribute if a.name == 'group'), 1)
            k = 1
            for d in w[2:]:
                k *= d
            spatial = 1
            for d in out[2:]:
                spatial *= d
            m = out[1] * (w[1] if n.op_type == 'Conv' else w[0] // groups) * k * spatial
        elif n.op_type in ('Gemm', 'MatMul'):
            a, out = shapes.get(n.input[0]) or inits.get(n.input[0]), shapes.get(n.output[0])
            if not a or not out:
                unknown += 1
                continue
            m = 1
            for d in out:
                m *= d
            m *= a[-1]
        else:
            continue
        macs += m
        by_op[n.op_type] = by_op.get(n.op_type, 0) + m
    params = sum(numpy_helper.to_array(t).size for t in g.initializer)
    return {'onnx_macs': int(macs), 'onnx_macs_by_op': by_op, 'nodes_without_shape': unknown,
            'onnx_initializer_elements': int(params), 'params': case.get('params'),
            'torch_pruning_macs': case.get('torch_pruning_macs'),
            'scope': 'multiply-accumulates of Conv/ConvTranspose/Gemm/MatMul nodes with inferred static shapes'}


def stage_accuracy(cfg, case, root, work, arm, threads):
    value = base.stage_accuracy(cfg, case, root, work, arm, threads)
    if arm == 'ort-fp32':
        value['reproduction_gate'] = (f"source study ORT FP32 receipt {case['study']}/{case['source_case']}/"
                                      f"{case['source_accuracy']} (trained students: the training study's accuracy-onnx-4)")
    return value


def worker(cfg, case, root, stage):
    import run as base_run
    allocation_gate(case['target'])
    if identity(cfg, case) != read(root / 'identity.json'):
        raise ValueError('Inputs, runtime or settings changed')
    if (root / 'completed' / f'{stage}.json').exists():
        base.require(root, stage)
        print('Already passed:', stage, flush=True)
        return
    pieces = stage.split('.')
    threads = int(pieces[2]) if pieces[0] in ('accuracy', 'timing') else 4
    work = root / 'attempts' / stage / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-' + uuid.uuid4().hex[:8])
    work.mkdir(parents=True, exist_ok=False)
    report = {'status': 'running', 'stage': stage, 'work': str(work)}
    write(work / 'status.json', report)
    try:
        report['hardware'] = base_run.configure_worker(case, threads)
        if stage == 'prepare':
            value = base.stage_prepare(cfg, case, work)
            if value['source_graph_sha256'] != case['graph_sha256']:
                raise ValueError('Prepared graph differs from the cases file sha256')
        elif stage == 'graph-stats':
            value = stage_graph_stats(case, root)
        elif stage == 'convert':
            value = base.stage_convert(root, work)
        elif pieces[0] == 'accuracy':
            value = stage_accuracy(cfg, case, root, work, pieces[1], threads)
        elif pieces[0] == 'timing':
            value = base.stage_timing(cfg, case, root, work, pieces[1], threads, int(pieces[3]))
        else:
            raise ValueError('Unknown stage')
        report.update(value, status='passed')
        report['outputs'] = {str(p): sha(p) for p in work.rglob('*') if p.is_file() and p.name != 'status.json'}
        write(work / 'status.json', report)
        write(root / 'completed' / f'{stage}.json', report)
    except Exception as error:
        report.update(status='failed', error=str(error), traceback=traceback.format_exc())
        write(work / 'status.json', report)
        raise


# ---------------------------------------------------------------- summaries
def summarize(cfg, case, root):
    summary = base.summarize(cfg, case, root)  # timed arms only (protocol case_arms), shared row logic and gates
    try:
        stats = base.require(root, 'graph-stats')
        summary['graph_stats'] = {k: stats[k] for k in ('onnx_macs', 'onnx_initializer_elements', 'params', 'torch_pruning_macs')}
    except Exception as error:
        summary['graph_stats'] = {'status': f'missing: {error}'}
    try:
        summary['ov_fp32_gate'] = base.require(root, 'accuracy.ov-fp32.4')['accuracy']
    except Exception as error:
        summary['ov_fp32_gate'] = {'status': f'missing: {error}'}
    summary['source'] = {k: case[k] for k in ('study', 'source_case', 'source_accuracy', 'group', 'role', 'control')}
    write(root / 'summary.json', summary)
    return summary


def curve_rows(cfg):
    rows = []
    cases = read(cases_path(cfg))['cases']
    by_id = {}
    for case in cases:
        path = Path(cfg['study_root']) / 'results' / case['id'] / 'summary.json'
        if path.exists():
            by_id[case['id']] = read(path)
    for case in cases:
        s = by_id.get(case['id'])
        if not s:
            continue
        control = by_id.get(case.get('control') or '')
        for r in s['results']:
            if r['status'] != 'passed':
                rows.append({'case': case['id'], 'arm': r['arm'], 'threads': r['threads'], 'status': r['status'],
                             'reason': r.get('reason', '')[:200]})
                continue
            row = {'case': case['id'], 'group': case['group'], 'role': case['role'], 'model': case['model'],
                   'size': case['size'], 'arm': r['arm'], 'threads': r['threads'], 'status': 'passed',
                   'AP': 100 * r['accuracy']['AP'], 'APsmall': 100 * r['accuracy']['APsmall'],
                   'median_ms': r['median_ms'], 'median_network_ms': r['median_network_ms'],
                   'median_preprocess_ms': r['median_preprocess_ms'], 'median_postprocess_ms': r['median_postprocess_ms'],
                   'direct_median_ms': r['direct_median_ms'], 'round_spread': (max(r['round_medians_ms']) - min(r['round_medians_ms'])) / r['median_ms'],
                   'params': (s.get('graph_stats') or {}).get('params'), 'onnx_initializer_elements': (s.get('graph_stats') or {}).get('onnx_initializer_elements'),
                   'onnx_macs': (s.get('graph_stats') or {}).get('onnx_macs'), 'torch_pruning_macs': (s.get('graph_stats') or {}).get('torch_pruning_macs'),
                   'control': case.get('control'), 'host': (r.get('hardware') or {}).get('host')}
            if control:
                ref = next((c for c in control['results'] if c['arm'] == r['arm'] and c['threads'] == r['threads']
                            and c['status'] == 'passed'), None)
                if ref:
                    d = decision(ref, r)
                    row.update(delta_AP_vs_control=d['delta_AP_points'], delta_APsmall_vs_control=d['delta_APsmall_points'],
                               latency_ratio_vs_control=d['latency_ratio'],
                               meets_practical_target_vs_control=d['meets_practical_speed_target'])
            rows.append(row)
    return rows


def study_table(cfg):
    rows = curve_rows(cfg)
    root = Path(cfg['study_root']) / 'results'
    root.mkdir(parents=True, exist_ok=True)
    fields = ['case', 'group', 'role', 'model', 'size', 'arm', 'threads', 'status', 'AP', 'APsmall', 'median_ms',
              'median_network_ms', 'median_preprocess_ms', 'median_postprocess_ms', 'direct_median_ms', 'round_spread',
              'params', 'onnx_initializer_elements', 'onnx_macs', 'torch_pruning_macs', 'control', 'delta_AP_vs_control',
              'delta_APsmall_vs_control', 'latency_ratio_vs_control', 'meets_practical_target_vs_control', 'host', 'reason']
    with (root / 'accuracy-latency.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        for r in rows:
            w.writerow(r)
    write(root / 'accuracy-latency.json', {'rows': rows, 'units': 'AP points; ms; MACs per image',
                                           'scope': PROTOCOL['timing_scope']})
    fmt = lambda v, s=2: '' if v is None else (f'{v:.{s}f}' if isinstance(v, float) else str(v))  # noqa: E731
    lines = ['| Case | Arm | Thr | Status | AP | AP-small | E2E ms | Net ms | Params | ONNX GMACs | Control | dAP | dAPs | Latency x |',
             '|---|---|---:|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|']
    for r in rows:
        if r['status'] != 'passed':
            lines.append(f"| {r['case']} | {r['arm']} | {r['threads']} | {r['status']} | | | | | | | | | | {r.get('reason', '')[:60]} |")
            continue
        g = r.get('onnx_macs')
        lines.append(f"| {r['case']} | {r['arm']} | {r['threads']} | passed | {r['AP']:.2f} | {r['APsmall']:.2f} | "
                     f"{r['median_ms']:.3f} | {r['median_network_ms']:.3f} | {fmt(r.get('params'))} | "
                     f"{'' if g is None else f'{g / 1e9:.3f}'} | {r.get('control') or ''} | {fmt(r.get('delta_AP_vs_control'))} | "
                     f"{fmt(r.get('delta_APsmall_vs_control'))} | {fmt(r.get('latency_ratio_vs_control'), 3)} |")
    text = ('# p2-eval-cpu-20261024: CPU accuracy-latency (stud-3)\n\nAP on train2017 development1000 (frozen scorer); timing on '
            'its first 128 images, median of five round medians; deltas vs the case\'s matched control at the same arm and '
            'thread count. CSV/JSON: results/accuracy-latency.csv, results/accuracy-latency.json.\n\n' + '\n'.join(lines) + '\n')
    (root / 'study-summary.md').write_text(text, encoding='utf-8')
    return root / 'study-summary.md'


# ---------------------------------------------------------------- orchestration
def suite(cfg, case, settings_path):
    allocation_gate(case['target'])
    root = Path(cfg['study_root']) / 'results' / case['id']
    root.mkdir(parents=True, exist_ok=True)
    frozen = identity(cfg, case)
    if (root / 'identity.json').exists():
        if read(root / 'identity.json') != frozen:
            raise ValueError('Case identity changed; use a new study root')
    else:
        write(root / 'identity.json', frozen)
    descriptor = os.open(root / 'running.lock', os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.write(descriptor, str(os.getpid()).encode())
    os.close(descriptor)
    try:
        for stage in stage_sequence(case):
            pieces = stage.split('.')
            threads = pieces[2] if pieces[0] in ('accuracy', 'timing') else '4'
            env = dict(os.environ, OMP_NUM_THREADS=threads, MKL_NUM_THREADS=threads, OPENBLAS_NUM_THREADS=threads,
                       NUMEXPR_NUM_THREADS=threads, YOLO_AUTOINSTALL='false', CUDA_VISIBLE_DEVICES='')
            command = [sys.executable, '-u', str(Path(__file__).resolve()), '--settings', str(settings_path),
                       '--case', case['id'], '--mode', 'worker', '--stage', stage]
            log = root / 'logs' / (stage + '-' + uuid.uuid4().hex[:8] + '.log')
            log.parent.mkdir(exist_ok=True)
            started = time.time()
            with log.open('w', encoding='utf-8') as output:
                code = subprocess.run(command, env=env, stdout=output, stderr=subprocess.STDOUT).returncode
            print(f"{'PASS' if code == 0 else 'FAILED'} {case['id']} {stage} {time.time() - started:.0f}s log: {log}", flush=True)
        return summarize(cfg, case, root)
    finally:
        (root / 'running.lock').unlink()


def plan_text(cfg, spec_path=None):
    lines = [f"{PROTOCOL['study']}: {len(stage_sequence({}))} stages per case; arms timed {TIMED} x threads {PROTOCOL['cpu_threads']}"]
    if cases_path(cfg).exists():
        cases = read(cases_path(cfg))['cases']
        lines += [f"{c['id']} [{c['group']}/{c['role']}] {c['source_case']} -> {c['source_accuracy']}" for c in cases]
    elif spec_path:
        lines += [f"{c['id']} [{c['group']}/{c['role']}] (unresolved) {c['study']}:{c['source_case']}" for c in read(spec_path)['cases']]
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--settings', type=Path, required=True)
    parser.add_argument('--case', action='append', default=[])
    parser.add_argument('--mode', choices=['plan', 'resolve', 'all', 'suite', 'worker', 'summarize'], default='plan')
    parser.add_argument('--stage')
    parser.add_argument('--spec', type=Path, default=HERE / 'cases-spec.json')
    parser.add_argument('--allow-missing', action='store_true', help='resolve: write cases.json even if some sources are missing')
    args = parser.parse_args()
    cfg = read(args.settings)
    configure(cfg)
    if args.mode == 'plan':
        print(plan_text(cfg, args.spec))
        return
    if args.mode == 'resolve':
        value = resolve(cfg, args.spec)
        target = cases_path(cfg)
        if target.exists():
            raise SystemExit(f'{target} exists (frozen); use a new study root or cases_file for a new batch')
        if value['missing'] and not args.allow_missing:
            print(json.dumps(value['missing'], indent=2))
            raise SystemExit('Some sources are missing; rerun with --allow-missing to freeze the available subset')
        write(target, value)
        print(f"Resolved {len(value['cases'])} cases ({len(value['missing'])} missing) -> {target}")
        return
    install(cfg)
    cases = read(cases_path(cfg))['cases']
    if args.mode == 'summarize':
        for case in cases:
            root = Path(cfg['study_root']) / 'results' / case['id']
            if root.exists() and (not args.case or case['id'] in args.case):
                print(case['id'], summarize(cfg, case, root)['status'])
        print(study_table(cfg))
        return
    if args.mode == 'worker':
        case = case_by_id(cfg, args.case[0])
        if args.stage not in stage_sequence(case):
            parser.error('Stage does not belong to the case')
        worker(cfg, case, Path(cfg['study_root']) / 'results' / case['id'], args.stage)
        return
    selected = [c for c in cases if not args.case or c['id'] in args.case]
    statuses = {}
    for case in selected:
        try:
            statuses[case['id']] = suite(cfg, case, args.settings.resolve())['status']
        except Exception as error:
            statuses[case['id']] = f'error: {error}'
            traceback.print_exc()
        print('CASE', case['id'], statuses[case['id']], flush=True)
        study_table(cfg)
        if args.mode == 'suite':
            break
    write(Path(cfg['study_root']) / 'results' / f"study-status-{os.environ.get('SLURM_JOB_ID', 'local')}.json", statuses)
    print('STUDY', statuses, flush=True)


if __name__ == '__main__':
    main()
