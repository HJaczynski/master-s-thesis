"""Study contracts for p2c-pruning-small-20261026. Standard library only (safe on the Eden login node).

Reuses by import (sys.path insertion of sibling package directories, the pattern of cpu_int8_mixed_20261022):
  p2b_pruning_20261024/p2b_common   receipts (read/write/sha/require/passed/allocation_gate/hardware/ap_gate via
                                    p2_training_20261023/p2_common), overlay file list, distribution search path,
                                    P2a protocol loader; it also puts p2_training_20261023, small_detectors_20261018,
                                    cpu_runtimes_20261021 and the runtime root on sys.path
  p2_training_20261023/p2_data      label index + adaptation-holdout500 receipt
Torch-side modules (p2b_prune, p2b_yolo, p2b_run, p2_trainer, p2_kd, p2_eval, prune_latency_probe_20261024/probe,
ov_backend) are imported only inside stage workers (p2c_run.py / p2c_gradual.py).
"""
from __future__ import annotations
import importlib.metadata
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
RUNTIME = HERE.parent
P2B = RUNTIME / 'p2b_pruning_20261024'
PROBE = RUNTIME / 'prune_latency_probe_20261024'
for entry in (str(P2B), str(HERE)):
    if entry not in sys.path:
        sys.path.insert(0, entry)
import p2b_common as BC  # noqa: E402  (sets sys.path for P2a, small_detectors, cpu_runtimes)
from p2b_common import read, write, sha, require, passed, allocation_gate, hardware, ap_gate  # noqa: E402,F401
import p2_data  # noqa: E402

STUDY = 'p2c-pruning-small-20261026'


# ---------------------------------------------------------------- protocol
def protocol_path(cfg):
    return Path(cfg['protocol']) if cfg.get('protocol') else HERE / 'protocol.json'


def load_protocol(cfg):
    return read(protocol_path(cfg))


def load_p2a_protocol(cfg):
    return BC.load_p2a_protocol(cfg)


def case_by_id(protocol, case_id):
    for case in protocol['cases']:
        if case['id'] == case_id:
            return case
    raise KeyError(f'Unknown case {case_id}')


def network(protocol, case_or_name):
    name = case_or_name if isinstance(case_or_name, str) else case_or_name['network']
    return protocol['networks'][name]


def steps(protocol):
    return int(protocol['pruning']['gradual']['steps'])


def trajectory_stages(protocol):
    k = steps(protocol)
    out = []
    for i in range(1, k):
        out += [f'step.{i}', f'ft.{i}']
    return out + [f'step.{k}']


def step_targets(protocol, level):
    """Linear schedule: step i of k removes (i/k) * L of the dense-v2 MACs (cumulative target)."""
    total, k = protocol['levels'][level], steps(protocol)
    return [total * i / k for i in range(1, k + 1)]


def level_of(protocol, case):
    if case['kind'] == 'rqual-arm':
        return protocol['recovery']['qualification']['level']
    return case.get('level')


def eval_tail(protocol, case):
    tail = ['export', 'accuracy-native-4', 'accuracy-onnx-4']
    if network(protocol, case).get('end2end'):
        tail.append('accuracy-o2o-native-4')
    return tail


def stage_sequence(protocol, case):
    kind = case['kind']
    if kind == 'prep':
        return ['holdout', 'overlay']
    if kind == 'sensitivity':
        return (['convert', 'importance', 'holdout-dense'] + [f"stage.{s}" for s in network(protocol, case)['sensitivity_stages']]
                + ['caps'])
    if kind == 'rqual-arm':
        return ['integrity'] + trajectory_stages(protocol) + ['post', 'holdout']
    if kind == 'rqual':
        return ['decide']
    if kind == 'trajectory':
        extra = ['ablation-r16'] if case.get('ablation') else []
        return ['integrity'] + trajectory_stages(protocol) + ['export'] + extra
    if kind == 'latency':
        return ['export-raw', 'latency', 'gate']
    if kind in ('evaluate', 'resolution'):
        return eval_tail(protocol, case)
    if kind in ('recover', 'recover-kd'):
        return ['train'] + eval_tail(protocol, case) + ['holdout', 'collapse']
    if kind == 'select':
        return ['select']
    if kind == 'compare':
        return ['table']
    raise ValueError(f'Unknown case kind {kind}')


def stage_threads(protocol, stage):
    if stage.startswith(('accuracy', 'holdout')):
        return protocol['evaluation']['threads']
    if stage == 'latency':
        return max(protocol['pruning']['latency']['threads'])
    return protocol['training_threads']


# ---------------------------------------------------------------- case naming
def study_root(cfg):
    return Path(cfg['study_root'])


def case_root(cfg, case_id):
    return study_root(cfg) / 'results' / case_id


def p2a_root(cfg, case_id):
    return Path(cfg['p2a_study_root']) / 'results' / case_id


def sens_case(net):
    return f'sens-{net}'


def traj_case(net, level):
    return f'traj-{net}-{level.lower()}'


def ablation_for(protocol, net, levels):
    """The round-to ablation spec if the trajectory case of (net, ablation level) actually runs it, else None.
    Fix 2026-10-28: the ablation is a per-case flag (only traj-yolo26s-p30), so lat-<net> must not require it
    for networks whose trajectory case does not run it."""
    ab = protocol['pruning'].get('ablation')
    if not ab or ab['level'] not in levels:
        return None
    try:
        tc = case_by_id(protocol, traj_case(net, ab['level']))
    except KeyError:
        return None
    return ab if tc.get('ablation') else None


def lat_case(net):
    return f'lat-{net}'


def dense_v2_case(net):
    return f'dense-v2-{net}'


def nano_case(protocol, net):
    return f"dense-{protocol['networks'][net]['nano_reference']}"


def rqual_case(protocol, net):
    return f"rqual-{protocol['networks'][net]['recipe_from']}"


def rq_arm_case(net, gid):
    return f'rq-{net}-{gid}'


def select_case(net):
    return f'select-{net}'


def pair_cases(protocol, net, level, seed=42, epochs_tag=''):
    """(FT case id, KD-A dense-teacher case id) for one level/seed; level is 'Pxx' or 'best'."""
    teacher = protocol['networks'][net]['teachers']['dense']
    lv = level.lower()
    return f'rec-{net}-{lv}{epochs_tag}-s{seed}', f'reckd-{net}-{lv}-{teacher}{epochs_tag}-s{seed}'


# ---------------------------------------------------------------- sensitivity rule (pure, login-safe, tested)
def relative_caps(table, rule, default_cap):
    """Per-stage caps from single-stage sensitivity with a RELATIVE rule (replaces P2b's absolute 2-point rule).

    table: [{'stage', 'drop_points', 'mac_reduction', 'noop'}]. sigma = AP points lost per 1% of dense-v2 MACs removed
    (if rule['per_mac']); r = sigma / median(sigma over non-noop stages). Tiers (highest first) map r >= min_ratio to a
    reduced cap, but only for stages whose absolute drop exceeds rule['min_drop_points'], and at most
    floor(max_capped_fraction * n_non_noop) stages (highest r first) receive a reduced cap; all others keep default_cap.
    Returns (caps, details)."""
    rows = []
    for r in table:
        if r.get('noop') or not r.get('mac_reduction'):
            sigma = None
        else:
            drop = max(0.0, float(r['drop_points']))
            sigma = drop / (100.0 * float(r['mac_reduction'])) if rule.get('per_mac', True) else drop
        rows.append({'stage': r['stage'], 'drop_points': r['drop_points'], 'mac_reduction': r.get('mac_reduction'),
                     'noop': bool(r.get('noop')), 'sigma': sigma})
    sigmas = sorted(x['sigma'] for x in rows if x['sigma'] is not None)
    if sigmas:
        n = len(sigmas)
        median = sigmas[n // 2] if n % 2 else 0.5 * (sigmas[n // 2 - 1] + sigmas[n // 2])
    else:
        median = 0.0
    tiers = sorted(rule['tiers'], key=lambda t: -t['min_ratio'])
    candidates = []
    for x in rows:
        x['ratio_to_median'] = (x['sigma'] / median) if (x['sigma'] is not None and median > 0) else None
        x['cap'], x['tier'] = default_cap, None
        if x['ratio_to_median'] is None or float(x['drop_points']) <= rule['min_drop_points']:
            continue
        for t in tiers:
            if x['ratio_to_median'] >= t['min_ratio']:
                candidates.append((x, t))
                break
    budget = int(math.floor(rule['max_capped_fraction'] * len(sigmas)))
    candidates.sort(key=lambda xt: (-xt[0]['ratio_to_median'], -float(xt[0]['drop_points']), xt[0]['stage']))
    for rank, (x, t) in enumerate(candidates):
        if rank < budget:
            x['cap'], x['tier'] = t['cap'], t['min_ratio']
        else:
            x['tier_not_applied_budget'] = t['min_ratio']
    caps = {x['stage']: x['cap'] for x in rows}
    return caps, {'rows': rows, 'median_sigma': median, 'budget': budget, 'candidates': len(candidates)}


# ---------------------------------------------------------------- dependencies
def _passing_levels(cfg, net):
    root = case_root(cfg, lat_case(net))
    return require(root, 'gate')['levels_passing'] if (root / 'completed' / 'gate.json').exists() else []


def upstream(cfg, protocol, case):
    """[(root key, case id, stage)] required receipts (hashed into the identity, required at suite start)."""
    kind, net = case['kind'], case.get('network')
    k = steps(protocol)
    deps = []
    if kind == 'sensitivity':
        deps = [('p2c', 'prep', 'holdout'), ('p2c', 'prep', 'overlay')]
    elif kind == 'rqual-arm':
        deps = [('p2c', 'prep', 'holdout'), ('p2c', sens_case(net), 'convert'), ('p2c', sens_case(net), 'caps')]
    elif kind == 'rqual':
        deps = [('p2c', rq_arm_case(net, g['id']), 'holdout') for g in protocol['recovery']['qualification']['grid']]
    elif kind == 'trajectory':
        deps = [('p2c', 'prep', 'holdout'), ('p2c', sens_case(net), 'convert'), ('p2c', sens_case(net), 'caps'),
                ('p2c', rqual_case(protocol, net), 'decide')]
    elif kind == 'latency':
        deps = [('p2c', 'prep', 'holdout'), ('p2c', sens_case(net), 'convert')]
        for lv in network(protocol, case)['levels']:
            deps += [('p2c', traj_case(net, lv), f'step.{k}'), ('p2c', traj_case(net, lv), 'export')]
        ab = ablation_for(protocol, net, network(protocol, case)['levels'])
        if ab:
            deps.append(('p2c', traj_case(net, ab['level']), 'ablation-r16'))
    elif kind == 'evaluate':
        deps = [('p2c', 'prep', 'holdout'), ('p2c', sens_case(net), 'convert')]
    elif kind == 'resolution':
        deps = [('p2c', 'prep', 'holdout')]
    elif kind in ('recover', 'recover-kd'):
        deps = [('p2c', lat_case(net), 'gate'), ('p2c', rqual_case(protocol, net), 'decide'),
                ('p2c', dense_v2_case(net), 'accuracy-native-4')]
        if case['level'] == 'best':
            deps.append(('p2c', select_case(net), 'select'))
        else:
            deps.append(('p2c', traj_case(net, case['level']), f'step.{k}'))
    elif kind == 'select':
        deps = [('p2c', lat_case(net), 'gate'), ('p2c', dense_v2_case(net), 'accuracy-native-4'),
                ('p2c', nano_case(protocol, net), 'accuracy-native-4')]
        optional = set(network(protocol, case).get('optional_recovery_levels', []))
        for lv in _passing_levels(cfg, net):
            if lv in optional:
                continue
            for cid in pair_cases(protocol, net, lv):
                deps += [('p2c', cid, 'train'), ('p2c', cid, 'accuracy-native-4')]
    elif kind == 'compare':
        for n in case['networks']:
            deps += [('p2c', lat_case(n), 'gate'), ('p2c', dense_v2_case(n), 'accuracy-native-4'),
                     ('p2c', nano_case(protocol, n), 'accuracy-native-4')]
            if case.get('final'):
                deps.append(('p2c', select_case(n), 'select'))
    return deps


def optional_upstream(cfg, protocol, case):
    """Receipts hashed into the identity only if they exist when the case starts (collapse results, optional arms)."""
    out = []
    if case['kind'] == 'select':
        for lv in network(protocol, case)['levels']:
            for cid in pair_cases(protocol, case['network'], lv):
                out += [(cid, 'collapse'), (cid, 'train'), (cid, 'accuracy-native-4')]
    if case['kind'] == 'compare':
        for c in protocol['cases']:
            if c['kind'] in ('recover', 'recover-kd') and c['network'] in case['networks']:
                out += [(c['id'], s) for s in ('train', 'accuracy-native-4', 'accuracy-onnx-4', 'collapse')]
        for n in case['networks']:
            out.append((select_case(n), 'select'))
    return out


def dep_root(cfg, key, case_id):
    return case_root(cfg, case_id) if key == 'p2c' else p2a_root(cfg, case_id)


def weights_for(cfg, protocol, case):
    names = set()
    if case['kind'] in ('sensitivity', 'rqual-arm', 'trajectory', 'evaluate', 'resolution', 'recover', 'recover-kd'):
        names.add(network(protocol, case)['weights'])
    if case['kind'] == 'latency':
        net = network(protocol, case)
        names |= {net['weights'], protocol['networks'][net['nano_reference']]['weights']}
    if case['kind'] == 'recover-kd':
        names.add(protocol['kd']['teachers'][case['teacher']])
    return {n: Path(cfg['weights'][n]) for n in sorted(names)}


def identity(cfg, case):
    """Frozen inputs of one case: whole runtime copy (.py/.json/.sh, i.e. this package and every imported sibling
    package), protocols, settings, P2a data receipt, weights (+ download receipts), Torch-Pruning overlay, upstream
    receipts and package versions. Any change requires a new study root."""
    protocol = load_protocol(cfg)
    receipt = p2_data.verify_receipt(cfg)
    ddir = p2_data.data_dir(cfg)
    paths = [protocol_path(cfg), BC.p2a_protocol_path(cfg), ddir / p2_data.INDEX, ddir / p2_data.YAML, ddir / p2_data.RECEIPT]
    for key in ('environment_lock', 'openvino_freeze'):
        if cfg.get(key):
            paths.append(Path(cfg[key]))
    for name, path in weights_for(cfg, protocol, case).items():
        paths.append(path)
        source = cfg.get('weight_receipts', {}).get(name)
        if source:
            paths.append(Path(source))
    paths += BC.overlay_files(cfg)
    for key, dep_case, dep_stage in upstream(cfg, protocol, case):
        root = dep_root(cfg, key, dep_case)
        require(root, dep_stage)
        paths.append(root / 'completed' / f'{dep_stage}.json')
    for dep_case, dep_stage in optional_upstream(cfg, protocol, case):
        path = case_root(cfg, dep_case) / 'completed' / f'{dep_stage}.json'
        if path.exists():
            paths.append(path)
    paths += sorted(p for p in RUNTIME.rglob('*') if p.is_file() and p.suffix in ('.py', '.json', '.sh')
                    and '__pycache__' not in p.parts)
    versions = {}
    for d in importlib.metadata.distributions(path=BC.search_path(cfg)):
        versions.setdefault(d.metadata['Name'].lower(), d.version)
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
            'p2a_protocol_sha256': sha(BC.p2a_protocol_path(cfg)), 'data_counts': receipt['counts'],
            'files': files, 'packages': versions, 'python': sys.version, 'executable': sys.executable}


def plan_text(protocol, verbose=False, jobs=False):
    lines = []
    for case in protocol['cases']:
        stages = stage_sequence(protocol, case)
        flag = ' (optional)' if case.get('optional') else ''
        job = f" {case['job']}" if case.get('job') else ''
        lines.append(f"{case['id']} [{case['kind']}] {len(stages)} stages{flag}{job}")
        if verbose:
            lines += [f'  - {s}' for s in stages]
    if jobs:
        lines.append('')
        lines.append('Job list (submission order; afterok dependencies; max 2 concurrent GPU jobs):')
        for j in protocol['jobs']:
            dep = ', '.join(j.get('after', [])) or '-'
            opt = ' (optional)' if j.get('optional') else ''
            lines.append(f"{j['id']}{opt} [{j['script']} --time={j['time']}] after: {dep} | est. {j['estimate']} | "
                         + ' '.join(j['cases']))
    return '\n'.join(lines)
