"""WGISD D-FINE study contracts; standard library only at module level. ROOT is <study>/dfine."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def read(p):
    return json.loads(Path(p).read_text())


def write(p, value):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    os.replace(tmp, p)


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def config():
    return read(HERE / 'config.json')


def verify_package():
    for name, digest in read(HERE / 'manifest.json').items():
        if sha(HERE / name) != digest: raise ValueError(f'Package changed: {name}')
    for path, digest in config()['identity'].items():
        if sha(path) != digest: raise ValueError(f'Frozen prerequisite changed: {path}')


def tmp_root():
    base = os.environ.get('WGISD_TMP')
    if not base: raise ValueError('WGISD_TMP must point to the job node-local directory')
    return Path(base)


def allocation():
    if not os.environ.get('SLURM_JOB_ID'): raise ValueError('Requires Slurm allocation')
    verify_package()
    return {'job_id': os.environ['SLURM_JOB_ID'], 'host': os.uname().nodename, 'affinity': sorted(os.sched_getaffinity(0)), 'at': now()}


def arch(arm):
    """Architecture key that shares one epoch budget: dfine-n-coco -> dfine-n; dfine-s-coco and dfine-s-obj2coco -> dfine-s."""
    return '-'.join(arm.split('-')[:2])


def budget(arm):
    b = read(ROOT / 'budget' / f'{arch(arm)}.json')
    if b['status'] != 'passed': raise ValueError('Budget not chosen')
    return int(b['epochs'])


def run_tag(arm, epochs, inner=False, smoke=False):
    if smoke: return f'smoke-{arm}'
    return f'inner-{arm}-e{epochs}' if inner else f'{arm}-e{epochs}-s{config()["seed"]}'


def run_dir(arm, fold, epochs, inner=False, smoke=False):
    tag = run_tag(arm, epochs, inner, smoke)
    return ROOT / ('smoke' if smoke else 'inner' if inner else f'f{fold}') / 'training' / tag
