"""Shared contracts of grape-train-20261104. Standard library only (safe on the login node).

Re-uses the frozen receipt helpers of p2_training_20261023.p2_common (read/write/sha/require/passed/allocation_gate)
and adds this package's protocol loader. RUNTIME = <study_root>/runtime (copy of the frozen P2c runtime tree plus
this package), so the frozen modules (p2_trainer, p2_kd, p2_dataset, paper_diagnostics, test_trt_simplified) are
imported unchanged from their own runtime sub-directories.
"""
from __future__ import annotations
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
RUNTIME = HERE.parent
for entry in (str(RUNTIME / 'p2_training_20261023'), str(HERE)):
    if entry not in sys.path:
        sys.path.insert(0, entry)
import p2_common  # noqa: E402  (adds conference_2026, runtime root, small_detectors_20261018 to sys.path)
from p2_common import read, write, sha, require, passed, allocation_gate, hardware, clean  # noqa: E402,F401


def protocol_path(cfg):
    return Path(cfg['protocol']) if cfg.get('protocol') else HERE / 'protocol.json'


def load_protocol(cfg):
    return read(protocol_path(cfg))


def study_root(cfg):
    return Path(cfg['study_root'])


def case_root(cfg, case_id):
    return study_root(cfg) / 'results' / case_id


def data_dir(cfg):
    """Study-local derived data (label index, COCO ground truth); the frozen grape data is only read."""
    return study_root(cfg) / 'p-data'


def case_by_id(protocol, case_id):
    for case in protocol['cases']:
        if case['id'] == case_id:
            return case
    raise KeyError(f'Unknown case {case_id}')
