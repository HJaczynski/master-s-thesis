"""Study contracts for p2b-pruning-20261024. Standard library only (safe on the Eden login node).

Reuses by import (sys.path insertion of the sibling package directories, as cpu_int8_mixed_20261022/cpu_mixed.py does
with cpu_runtimes_20261021/cpu_study.py):
  p2_training_20261023/p2_common   read/write/sha/require/passed/allocation_gate/hardware/ap_gate (+ frozen helpers of
                                   small_detectors_20261018.study_common on sys.path)
  p2_training_20261023/p2_data     label index + adaptation-holdout500 receipt (verify_receipt/load_index)
The torch-side modules (p2_dataset, p2_trainer, p2_kd, p2_eval, models, run, cpu_runtimes_20261021/ov_backend) are
imported only inside stage workers.
"""
from __future__ import annotations
import importlib.metadata
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
RUNTIME = HERE.parent
P2A = RUNTIME / 'p2_training_20261023'
CPU = RUNTIME / 'cpu_runtimes_20261021'
for entry in (str(CPU), str(P2A), str(HERE)):
    if entry not in sys.path:
        sys.path.insert(0, entry)
import p2_common  # noqa: E402  (also puts small_detectors_20261018, conference_2026 and the runtime root on sys.path)
from p2_common import read, write, sha, require, passed, allocation_gate, hardware, ap_gate  # noqa: E402,F401
import p2_data  # noqa: E402

PRUNE_KINDS = ('sensitivity', 'prune')


# ---------------------------------------------------------------- protocol
def protocol_path(cfg):
    return Path(cfg['protocol']) if cfg.get('protocol') else HERE / 'protocol.json'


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


def network(protocol, case):
    return protocol['networks'][case['network']]


def family(protocol, case):
    return network(protocol, case)['family'] if case.get('network') else None


def grid_ids(protocol, net):
    q = protocol['recovery']['qualification'][net]
    return [g['id'] for g in q['grid']]


def stage_sequence(protocol, case):
    kind = case['kind']
    if kind == 'prep':
        return ['holdout', 'overlay']
    if kind == 'sensitivity':
        stages = network(protocol, case)['sensitivity_stages']
        return ['convert', 'importance', 'holdout-dense'] + [f'stage.{s}' for s in stages] + ['caps']
    if kind == 'prune':
        levels = network(protocol, case)['levels']
        return ([f'level.{lv}' for lv in levels] + ['export.dense', 'export.dense-v2']
                + [f'export.{lv}' for lv in levels] + ['latency', 'gate'])
    if kind == 'rqual':
        stages = []
        for gid in grid_ids(protocol, case['network']):
            stages += [f'train.{gid}', f'holdout.{gid}']
        return stages + ['decide']
    tail = ['export', 'accuracy-native-4', 'accuracy-onnx-4']
    if family(protocol, case) == 'yolo' and network(protocol, case).get('end2end'):
        tail.append('accuracy-o2o-native-4')
    if kind in ('recover', 'recover-kd', 'control-r', 'ssd-control'):
        return ['train'] + tail + ['holdout']
    if kind in ('evaluate', 'resolution'):
        return tail
    raise ValueError(f'Unknown case kind {kind}')


def stage_threads(protocol, stage):
    if stage.startswith(('accuracy', 'holdout')):
        return protocol['evaluation']['threads']
    if stage == 'latency':
        return protocol['pruning']['latency']['threads']
    return protocol['training_threads']


# ---------------------------------------------------------------- paths
def study_root(cfg):
    return Path(cfg['study_root'])


def case_root(cfg, case_id):
    return study_root(cfg) / 'results' / case_id


def p2a_root(cfg, case_id):
    return Path(cfg['p2a_study_root']) / 'results' / case_id


def sens_case(net):
    return f'sens-{net}'


def prune_case(net):
    return f'prune-{net}'


def rqual_case(protocol, net):
    return f"rqual-{protocol['networks'][net]['recipe_from']}"


def upstream(protocol, case):
    """(root key, case id, stage) receipts a case depends on; hashed into its identity and required at suite start."""
    kind, net = case['kind'], case.get('network')
    deps = []
    if kind == 'sensitivity':
        deps = [('p2b', 'prep', 'holdout'), ('p2b', 'prep', 'overlay')]
    elif kind == 'prune':
        deps = [('p2b', sens_case(net), 'convert'), ('p2b', sens_case(net), 'importance'), ('p2b', sens_case(net), 'caps')]
    elif kind == 'rqual':
        deps = [('p2b', prune_case(net), 'gate')]
        if network(protocol, case)['family'] == 'yolo':
            deps.append(('p2a', protocol['p2a']['recipe_case'], protocol['p2a']['recipe_stage']))
    elif kind in ('recover', 'recover-kd'):
        deps = [('p2b', prune_case(net), 'gate'), ('p2b', rqual_case(protocol, net), 'decide')]
    elif kind in ('control-r', 'ssd-control'):
        deps = [('p2b', 'prep', 'holdout'), ('p2b', rqual_case(protocol, net), 'decide')]
    elif kind == 'evaluate':
        deps = [('p2b', sens_case(net), 'convert')]
    elif kind == 'resolution':
        deps = [('p2b', 'prep', 'holdout')]
    return deps


def dep_root(cfg, key, case_id):
    return case_root(cfg, case_id) if key == 'p2b' else p2a_root(cfg, case_id)


def weights_for(cfg, protocol, case):
    net = case.get('network')
    if not net:
        return {}
    names = {network(protocol, case)['weights']}
    if case['kind'] == 'recover-kd':
        names.add(protocol['kd']['teachers'][case['teacher']])
    return {n: Path(cfg['weights'][n]) for n in sorted(names)}


def overlay_files(cfg):
    root = Path(cfg['pruning_overlay'])
    files = [root / 'wheel-sha256.txt', root / 'overlay-receipt.json']
    files += sorted(p for p in (root / 'site').rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    return [p for p in files if p.exists()] if cfg.get('local_test') else files


def search_path(cfg):
    """Distribution search path of the worker: the pruning overlay is on PYTHONPATH for every stage."""
    site = str(Path(cfg['pruning_overlay']) / 'site')
    return [p for p in sys.path if Path(p).resolve() != Path(site).resolve()] + [site]


def identity(cfg, case):
    """Frozen inputs of one case: runtime sources (this package AND every imported sibling package, because the
    whole runtime copy is hashed), protocols, settings, P2a data receipt, weights, overlay, upstream receipts and
    package versions. Any change requires a new study root."""
    protocol = load_protocol(cfg)
    receipt = p2_data.verify_receipt(cfg)
    ddir = p2_data.data_dir(cfg)
    paths = [protocol_path(cfg), p2a_protocol_path(cfg), ddir / p2_data.INDEX, ddir / p2_data.YAML, ddir / p2_data.RECEIPT]
    for key in ('environment_lock', 'openvino_freeze'):
        if cfg.get(key):
            paths.append(Path(cfg[key]))
    paths += list(weights_for(cfg, protocol, case).values())
    paths += overlay_files(cfg)
    for key, dep_case, dep_stage in upstream(protocol, case):
        root = dep_root(cfg, key, dep_case)
        require(root, dep_stage)
        paths.append(root / 'completed' / f'{dep_stage}.json')
    paths += sorted(p for p in RUNTIME.rglob('*') if p.is_file() and p.suffix in ('.py', '.json', '.sh')
                    and '__pycache__' not in p.parts)
    versions = {}
    for d in importlib.metadata.distributions(path=search_path(cfg)):
        versions.setdefault(d.metadata['Name'].lower(), d.version)
    for name, expected in cfg['expected_packages'].items():
        if versions.get(name) != expected:
            raise ValueError(f'Pinned package differs: {name}: {versions.get(name)} != {expected}')
    return {'case': case, 'settings': cfg, 'protocol_sha256': sha(protocol_path(cfg)),
            'p2a_protocol_sha256': sha(p2a_protocol_path(cfg)), 'data_counts': receipt['counts'],
            'files': {str(p.resolve()): sha(p) for p in paths}, 'packages': versions, 'python': sys.version,
            'executable': sys.executable}


def plan_text(protocol, verbose=False):
    lines = []
    for case in protocol['cases']:
        stages = stage_sequence(protocol, case)
        flag = ' (optional)' if case.get('optional') else ''
        job = f" {case['job']}" if case.get('job') else ''
        lines.append(f"{case['id']} [{case['kind']}] {len(stages)} stages{flag}{job}")
        if verbose:
            lines += [f'  - {s}' for s in stages]
    return '\n'.join(lines)
