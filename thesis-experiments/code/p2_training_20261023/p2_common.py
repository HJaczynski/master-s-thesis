"""Shared P2 study contracts. Standard library only (safe on the login node).

Re-exports the frozen helpers of small_detectors_20261018.study_common (read/write/sha/hardware/ap_gate) and adds
receipt handling identical to cpu_runtimes_20261021 / gpu_pipeline_20261022 (require/passed).
"""
from __future__ import annotations
import json
import math
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
RUNTIME = HERE.parent
BASE = RUNTIME / 'small_detectors_20261018'
for entry in (str(RUNTIME / 'conference_2026'), str(RUNTIME), str(BASE), str(HERE)):
    if entry not in sys.path:
        sys.path.insert(0, entry)
from study_common import read, sha, canonical, hardware, cpu_signature, ap_gate  # noqa: E402,F401


def clean(value):
    """Strict-JSON copy: non-finite floats become strings so receipts never contain NaN/Infinity."""
    if isinstance(value, float) and not math.isfinite(value):
        return repr(value)
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    return value


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(clean(value), indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temp.replace(path)


def require(root, stage):
    value = read(Path(root) / 'completed' / f'{stage}.json')
    if value['status'] != 'passed':
        raise ValueError(f'Failed prerequisite: {stage}')
    for path, expected in value['outputs'].items():
        if sha(path) != expected:
            raise ValueError(f'Changed completed artifact: {path}')
    return value


def passed(root, stage):
    try:
        require(root, stage)
        return True
    except Exception:
        return False


def allocation_gate(min_cpus):
    if not os.getenv('SLURM_JOB_ID'):
        raise RuntimeError('Production work requires a Slurm compute-node allocation')
    if int(os.getenv('SLURM_CPUS_PER_TASK', '0')) < min_cpus:
        raise RuntimeError(f'Requires at least {min_cpus} allocated CPUs')


def protocol_path(cfg):
    return Path(cfg['protocol']) if cfg.get('protocol') else HERE / 'protocol.json'


def load_protocol(cfg):
    return read(protocol_path(cfg))
