"""Study contracts for p3-qat-kd-20261029. Standard library only (safe on the Eden login node).

Reuses by import (sys.path insertion of sibling package directories; no sibling file is modified):
  p2_training_20261023/p2_common  receipts (read/write/sha/require/passed/allocation_gate/hardware/ap_gate); it also
                                  puts small_detectors_20261018, conference_2026 and the runtime root on sys.path
  p2_training_20261023/p2_data    P2a label index + adaptation-holdout500 receipt (verify_receipt / load_index)
Torch / NNCF / OpenVINO modules (p3_qat, p3_eval, p2_trainer, p2_kd, p2b_yolo, ov_backend, cpu_study, deploy_ov) are
imported only inside stage workers.
"""
from __future__ import annotations
import importlib.metadata
import random
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
RUNTIME = HERE.parent
P2A = RUNTIME / 'p2_training_20261023'
P2B = RUNTIME / 'p2b_pruning_20261024'
CPU_V2 = RUNTIME / 'cpu_deploy_v2_20261026'
for entry in (str(P2A), str(HERE)):
    if entry not in sys.path:
        sys.path.insert(0, entry)
for entry in (str(P2B), str(RUNTIME / 'cpu_runtimes_20261021')):  # p2b_modules / p2b_yolo, ov_backend / cpu_study (names unique)
    if entry not in sys.path:
        sys.path.append(entry)
import p2_common  # noqa: E402,F401  (sets sys.path for small_detectors_20261018, conference_2026, runtime root)
from p2_common import read, write, sha, require, passed, allocation_gate, hardware, ap_gate  # noqa: E402,F401
import p2_data  # noqa: E402

STUDY = 'p3-qat-kd-20261029'


# ---------------------------------------------------------------- protocol
def protocol_path(cfg):
    return Path(cfg['p3_protocol']) if cfg.get('p3_protocol') else HERE / 'protocol.json'


def load_protocol(cfg):
    return read(protocol_path(cfg))


def p2a_protocol_path(cfg):
    return Path(cfg['p2a_protocol']) if cfg.get('p2a_protocol') else P2A / 'protocol.json'


def load_p2a_protocol(cfg):
    return read(p2a_protocol_path(cfg))


def case_by_id(protocol, case_id):
    for case in protocol['cases']:
        if case['id'] == case_id:
            return case
    raise KeyError(f'Unknown case {case_id}')


def network(protocol, case_or_name):
    name = case_or_name if isinstance(case_or_name, str) else case_or_name['network']
    return protocol['networks'][name]


def grid_item(protocol, gid):
    return next(g for g in protocol['grid'] if g['id'] == gid)


def grid_case(net, arm, gid):
    return f'g-{net}-{arm}-{gid}'


def arms(protocol):
    return list(protocol['arms'])


# ---------------------------------------------------------------- stages
def timing_stages(protocol):
    t = protocol['timing']
    pairs = [(a, th) for a, v in t['arms'].items() if v['timed'] for th in t['threads']]
    out = []
    for r in range(t['rounds']):
        order = list(pairs)
        random.Random(t['seed'] + r).shuffle(order)
        out += [f'timing.{a}.{th}.{r}' for a, th in order]
    return out


def stage_sequence(protocol, case):
    kind = case['kind']
    if kind == 'env':
        return ['versions', 'cuda', 'nncf-smoke']
    if kind == 'ref':
        return ['source', 'calibration', 'fp32-ir', 'ptq-ir', 'holdout-fp32', 'holdout-ptq', 'accuracy-fp32', 'accuracy-ptq']
    if kind == 'qinit':
        return ['quantize', 'export', 'holdout', 'accuracy']
    if kind == 'grid':
        return ['train', 'export', 'holdout']
    if kind == 'select':
        return ['decide'] + [f'accuracy.{a}' for a in arms(protocol)] + ['gate']
    if kind == 'time':
        t = protocol['timing']
        stages = ['useful', 'prepare']
        plain = [a for a, v in t['arms'].items() if not v.get('isa_mode')]
        edge = [a for a, v in t['arms'].items() if v.get('isa_mode')]
        for th in (4, 1):
            stages += [f'accuracy.{a}.{th}' for a in plain]
        modes = sorted({t['arms'][a]['isa_mode'] for a in edge})
        for mode in modes:
            stages.append(f'isa-probe.{mode}')
            for th in (4, 1):
                stages += [f'accuracy.{a}.{th}' for a in edge if t['arms'][a]['isa_mode'] == mode]
        return stages + timing_stages(protocol)
    if kind == 'report':
        return ['table']
    raise ValueError(f'Unknown case kind {kind}')


def stage_threads(protocol, stage):
    pieces = stage.split('.')
    if pieces[0] in ('accuracy', 'timing') and len(pieces) >= 3 and pieces[2].isdigit():
        return int(pieces[2])
    if stage.startswith(('accuracy', 'holdout', 'export', 'fp32-ir', 'ptq-ir', 'isa-probe', 'prepare')):
        return protocol['evaluation']['threads']
    return protocol['training_threads']


def stage_mode(protocol, stage):
    """ISA-cap mode of a time-case stage (None = unrestricted)."""
    pieces = stage.split('.')
    if pieces[0] == 'isa-probe':
        return pieces[1]
    if pieces[0] in ('accuracy', 'timing') and pieces[1] in protocol['timing']['arms']:
        return protocol['timing']['arms'][pieces[1]].get('isa_mode')
    return None


# ---------------------------------------------------------------- roots
def study_root(cfg):
    return Path(cfg['study_root'])


def case_root(cfg, case_id):
    return study_root(cfg) / 'results' / case_id


def ext_root(cfg, key, case_id):
    base = {'p3': cfg['study_root'], 'cpu_deploy_v2': cfg['cpu_deploy_v2_root'], 'p2c': cfg['p2c_study_root'],
            'source_study': cfg['source_study_root']}[key]
    return Path(base) / 'results' / case_id


# ---------------------------------------------------------------- dependencies
def upstream(cfg, protocol, case):
    """[(root key, case id, stage)] receipts that must exist and verify when the case starts (hashed into identity)."""
    kind = case['kind']
    deps = []
    if kind in ('ref', 'qinit', 'grid', 'select', 'time'):
        deps.append(('p2c', 'prep', 'holdout'))
    if kind == 'ref':
        net = network(protocol, case)
        deps.append(('cpu_deploy_v2', net['calibration_case'], 'calibration'))
        if net['ptq_source'] == 'cpu_deploy_v2':
            rc = net['reference_case']
            deps += [('cpu_deploy_v2', rc, s) for s in ('prepare', 'convert', 'quantize-mixed', 'accuracy.ov-fp32.4',
                                                        'accuracy.ov-int8-mixed.4')]
        else:
            st = net['start']
            deps += [('p2c', st['case'], st['checkpoint_stage']), ('p2c', st['case'], st['graph_stage']),
                     ('p2c', st['case'], st['accuracy_stage'])]
    elif kind == 'qinit':
        deps += [('p3', f"ref-{case['network']}", s) for s in stage_sequence(protocol, {'kind': 'ref'})]
    elif kind == 'grid':
        deps += [('p3', f"ref-{case['network']}", 'source'), ('p3', f"ref-{case['network']}", 'ptq-ir'),
                 ('p3', f"qinit-{case['network']}", 'quantize'), ('p3', f"qinit-{case['network']}", 'export')]
    elif kind == 'select':
        net = case['network']
        deps += [('p3', f'ref-{net}', s) for s in ('ptq-ir', 'fp32-ir', 'accuracy-fp32', 'accuracy-ptq', 'holdout-fp32', 'holdout-ptq')]
        deps += [('p3', f'qinit-{net}', s) for s in ('export', 'holdout', 'accuracy')]
        for arm in arms(protocol):
            for g in protocol['grid']:
                deps += [('p3', grid_case(net, arm, g['id']), s) for s in ('train', 'export', 'holdout')]
    elif kind == 'time':
        net = network(protocol, case)
        ts = net['timing_source']
        deps += [('p3', f"select-{case['network']}", 'gate'), ('p3', f"ref-{case['network']}", 'fp32-ir'),
                 ('p3', f"ref-{case['network']}", 'ptq-ir'),
                 (ts['root'], ts['case'], 'export'), (ts['root'], ts['case'], ts['accuracy'])]
    return deps


def optional_upstream(cfg, protocol, case):
    """Receipts hashed into the identity only if they exist when the case starts (report: whatever has finished)."""
    out = []
    if case['kind'] == 'report':
        for c in protocol['cases']:
            if c['kind'] in ('ref', 'qinit', 'select', 'time'):
                for s in stage_sequence(protocol, c):
                    if not s.startswith('timing.'):
                        out.append((c['id'], s))
    if case['kind'] == 'time':
        for c in protocol['cases']:
            if c['kind'] == 'grid' and c['network'] == case['network']:
                out.append((c['id'], 'export'))
    return out


def weights_for(cfg, protocol, case):
    names = set()
    if case['kind'] in ('ref', 'qinit', 'grid', 'select', 'time'):
        net = network(protocol, case)
        if net['start']['kind'] == 'weights':
            names.add(net['start']['name'])
        if case['kind'] == 'grid' and protocol['arms'][case['arm']]['kd']:
            names.add(net['teacher'])
    if case['kind'] == 'env':
        names.add('yolo26n')
    return {n: Path(cfg['weights'][n]) for n in sorted(names)}


def overlay_files(cfg):
    root = Path(cfg['pruning_overlay'])
    files = [root / 'wheel-sha256.txt', root / 'overlay-receipt.json']
    files += sorted(p for p in (root / 'site').rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    return [p for p in files if p.exists()] if cfg.get('local_test') else files


def search_path(cfg):
    site = str(Path(cfg['pruning_overlay']) / 'site')
    return [p for p in sys.path if Path(p).resolve() != Path(site).resolve()] + [site]


def runtime_files():
    return sorted(p for p in RUNTIME.rglob('*') if p.is_file() and p.suffix in ('.py', '.json', '.sh')
                  and '__pycache__' not in p.parts)


def package_versions(cfg):
    versions = {}
    for d in importlib.metadata.distributions(path=search_path(cfg)):
        versions.setdefault(d.metadata['Name'].lower(), d.version)
    return versions


def identity(cfg, case):
    """Frozen inputs of one case: whole runtime copy (.py/.json/.sh), protocols, settings, P2a data receipt, weights,
    Torch-Pruning overlay, environment freeze files, upstream receipts and package versions."""
    protocol = load_protocol(cfg)
    receipt = p2_data.verify_receipt(cfg)
    ddir = p2_data.data_dir(cfg)
    paths = [protocol_path(cfg), p2a_protocol_path(cfg), ddir / p2_data.INDEX, ddir / p2_data.YAML, ddir / p2_data.RECEIPT]
    paths += [Path(p) for p in cfg.get('environment_files', [])]
    for name, path in weights_for(cfg, protocol, case).items():
        paths.append(path)
        if cfg.get('weight_receipts', {}).get(name):
            paths.append(Path(cfg['weight_receipts'][name]))
    paths += overlay_files(cfg)
    for key, dep_case, dep_stage in upstream(cfg, protocol, case):
        root = ext_root(cfg, key, dep_case)
        require(root, dep_stage)
        paths.append(root / 'completed' / f'{dep_stage}.json')
    for dep_case, dep_stage in optional_upstream(cfg, protocol, case):
        path = case_root(cfg, dep_case) / 'completed' / f'{dep_stage}.json'
        if path.exists():
            paths.append(path)
    paths += runtime_files()
    versions = package_versions(cfg)
    for name, expected in cfg['expected_packages'].items():
        if versions.get(name) != expected:
            raise ValueError(f'Pinned package differs: {name}: {versions.get(name)} != {expected}')
    seen, files = set(), {}
    for p in paths:
        key = str(Path(p).resolve())
        if key not in seen:
            seen.add(key)
            files[key] = sha(p)
    return {'case': case, 'settings': cfg, 'protocol_sha256': sha(protocol_path(cfg)),
            'p2a_protocol_sha256': sha(p2a_protocol_path(cfg)), 'data_counts': receipt['counts'],
            'files': files, 'packages': versions, 'python': sys.version, 'executable': sys.executable}


# ---------------------------------------------------------------- decision rules (pure; unit-tested)
def select_rule(rows, rule):
    """rows: [{'id', 'lr0', 'epochs', 'AP', 'APsmall'}] holdout500 of one arm -> (chosen row, tied ids)."""
    best = max(r['AP'] for r in rows)
    tied = [r for r in rows if 100 * (best - r['AP']) <= rule['tie_points'] + 1e-12]
    chosen = sorted(tied, key=lambda r: (r['epochs'], r['lr0']))[0]
    return chosen, [r['id'] for r in tied]


def closure(fp32, ptq, qat, metric, min_gap):
    """Fraction of the PTQ gap closed by QAT for one metric (values 0..1 from the scorer). None = no gap."""
    gap = 100 * (fp32[metric] - ptq[metric])
    if gap <= min_gap or gap == 0:
        return None, gap
    return 100 * (qat[metric] - ptq[metric]) / gap, gap


def usefulness(fp32, ptq, qat, rule):
    out = {'closure': {}, 'gap_points': {}, 'delta_vs_ptq_points': {}, 'delta_vs_fp32_points': {}}
    useful = False
    for m in rule['metrics']:
        c, gap = closure(fp32, ptq, qat, m, rule['min_gap_points'])
        out['closure'][m], out['gap_points'][m] = c, gap
        out['delta_vs_ptq_points'][m] = 100 * (qat[m] - ptq[m])
        out['delta_vs_fp32_points'][m] = 100 * (qat[m] - fp32[m])
        useful = useful or (c is not None and c >= rule['closure_min'])
    if rule.get('force_useful_for_tests'):  # local test protocol only (test_p3 asserts the Eden protocol has no such key)
        useful = True
    out['useful'] = useful
    return out


def timing_arm_choice(gate):
    """The useful arm with the higher development AP (KD-A on ties); None if no arm is useful."""
    useful = [(a, v) for a, v in gate['arms'].items() if v['usefulness']['useful']]
    if not useful:
        return None
    return sorted(useful, key=lambda av: (-av[1]['accuracy']['AP'], av[0] != 'qatkd'))[0][0]


# ---------------------------------------------------------------- plan
def plan_text(protocol, verbose=False, jobs=False):
    lines = []
    for case in protocol['cases']:
        stages = stage_sequence(protocol, case)
        flag = ' (conditional)' if case.get('conditional') else ''
        lines.append(f"{case['id']} [{case['kind']}] {len(stages)} stages{flag}")
        if verbose:
            lines += [f'  - {s}' for s in stages]
    lines.append(f"{len(protocol['cases'])} cases, {sum(len(stage_sequence(protocol, c)) for c in protocol['cases'])} stages")
    if jobs:
        lines.append('')
        lines.append('Job list (submission order; afterok dependencies; max 2 concurrent GPU jobs; one training case per job):')
        for j in protocol['jobs']:
            dep = ', '.join(j.get('after', [])) or '-'
            cond = ' (conditional)' if j.get('conditional') else ''
            lines.append(f"{j['id']}{cond} [{j['script']} --time={j['time']}] after: {dep} | est. {j['estimate']} | "
                         + ' '.join(j['cases']))
        lines.append('')
        b = protocol['gpu_budget_estimate']
        lines.append(f"GPU estimate: {b['total_gpu_hours']} GPU-h; wall {b['wall_hours_with_2_concurrent']} h; "
                     f"stud-3 timing {b['stud3_cpu_hours_if_all_useful']} h if every network is useful (ESTIMATES)")
    return '\n'.join(lines)
