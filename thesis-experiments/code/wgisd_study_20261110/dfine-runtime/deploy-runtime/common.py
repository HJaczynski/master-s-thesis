"""WGISD D-FINE deployment contracts; standard library only at module level. ROOT is <study>/dfine."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RUNTIME = ROOT / 'runtime'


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


def the_set(name):
    sets = config()['sets']
    if name not in sets: raise ValueError(f'Undeclared set: {name}')
    return sets[name]


def out_root(name):
    return ROOT / the_set(name)['out']


def cv_fold(fold):
    return Path(config()['cv_root']) / f'f{fold}'


def index(fold):
    """Train and held-out rows of one CV fold, read from the YOLO26 CV study so both families see the same images."""
    idx = read(cv_fold(fold) / 'data' / 'index.json'); n = config()['index_counts'][str(fold)]
    if set(idx) != {'train', 'val'} or len(idx['train']) != n['train'] or len(idx['val']) != n['val']: raise ValueError('Index contract differs')
    if any(r['split'] not in ('train', 'val') for rows in idx.values() for r in rows): raise ValueError('Test rows must not be present')
    return idx


def gt_val(fold):
    return read(cv_fold(fold) / 'data' / 'gt-val.json')


def configs(name):
    """(export entry, shape key) for every declared export of a set, in declared order."""
    return [(e, s) for e in the_set(name)['exports'] for s in e['shapes']]


def train_dir(name, e):
    """Training result folder of an export entry: explicit for smoke sets, otherwise the fold run at the chosen budget."""
    if e.get('train'): return ROOT / e['train']
    b = read(ROOT / 'budget' / ('-'.join(e['arm'].split('-')[:2]) + '.json'))
    if b['status'] != 'passed': raise ValueError('Budget not chosen')
    seed = read(RUNTIME / 'config.json')['seed']
    return ROOT / f"f{the_set(name)['fold']}" / 'training' / f"{e['arm']}-e{int(b['epochs'])}-s{seed}"


def allocation():
    if not os.environ.get('SLURM_JOB_ID'): raise ValueError('Requires Slurm allocation')
    verify_package()
    sys.path.insert(0, str(Path(config()['ov_runtime']) / 'cpu_runtimes_20261021'))
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '': raise ValueError('CPU process must hide CUDA')
    if any(os.environ.get(k) for k in ('ONEDNN_MAX_CPU_ISA', 'OV_CPU_MAX_ISA', 'DNNL_MAX_CPU_ISA')): raise ValueError('Unexpected ISA cap')
    cpus = []; cores = set()
    for c in sorted(os.sched_getaffinity(0)):
        p = Path(f'/sys/devices/system/cpu/cpu{c}/topology')
        key = (p.joinpath('physical_package_id').read_text(), p.joinpath('core_id').read_text())
        if key not in cores: cpus.append(c); cores.add(key)
        if len(cpus) == 4: break
    if len(cpus) != 4: raise ValueError('Need four distinct CPU cores')
    os.sched_setaffinity(0, cpus)
    return {'job_id': os.environ['SLURM_JOB_ID'], 'host': os.uname().nodename, 'affinity': sorted(os.sched_getaffinity(0)), 'at': now()}
