"""WGISD full-train contracts (secondary run; derived from the CV fold root) and node-local data preparation; standard library only.

FULL-TRAIN NOTE: fold-manifest.json marks all 242 official training images as 'train' and duplicates the 49 former
study-val images as 'val' (logged only, never used for selection). Official test images are absent.

One copy of this package lives in each fold root cv/f<k>/runtime. ROOT is the fold root. The fold manifest
(fold-manifest.json, generated from the frozen study manifest and wgisd-cv-folds.json) marks the held-out fold as
'val' and the other four folds as 'train'. Official test images are absent from it."""
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil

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


def best_epoch(rows):
    if not rows or any(not math.isfinite(r['val_AP']) for r in rows):
        raise ValueError('Missing/nonfinite validation scores')
    return max(rows, key=lambda r: (r['val_AP'], -r['epoch']))


def split_rows(split, manifest=None):
    rows = sorted((r for r in read(manifest or HERE / 'fold-manifest.json') if r['split'] == split), key=lambda r: r['stem'])
    if len({r['stem'] for r in rows}) != len(rows): raise ValueError('Duplicate stem')
    return rows


def smoke_subset(rows, count=14, seed=42):
    rows = list(rows); random.Random(seed).shuffle(rows)
    return sorted(rows[:count], key=lambda r: r['stem'])


def tmp_root():
    base = os.environ.get('WGISD_TMP')
    if not base: raise ValueError('WGISD_TMP must point to the job node-local directory')
    return Path(base)


def dataset_copy(tag, smoke=False, source=None, manifest=None):
    """Copy train and val (never test) to node-local storage, verifying sha256 at both ends."""
    source = Path(source or config()['source'])
    dest = tmp_root() / f'data-{tag}'
    dest.mkdir(parents=True, exist_ok=False)
    counts = {}
    for split in ('train', 'val'):
        rows = split_rows(split, manifest)
        if smoke: rows = smoke_subset(rows)
        for sub in ('images', 'labels'): (dest / sub / split).mkdir(parents=True)
        for r in rows:
            if r['split'] != split or r['split'] == 'test': raise ValueError('Split contract violated')
            for sub, suffix, digest in [('images', '.jpg', r['image_sha256']), ('labels', '.txt', r['label_sha256'])]:
                src = source / sub / 'wgisd' / (r['stem'] + suffix); out = dest / sub / split / (r['stem'] + suffix)
                if sha(src) != digest: raise ValueError(f'Frozen file differs: {src}')
                shutil.copyfile(src, out)
                if sha(out) != digest: raise ValueError('Node-local copy differs')
        counts[split] = len(rows)
    yaml = dest / 'data.yaml'
    yaml.write_text(f'path: {dest}\ntrain: images/train\nval: images/val\nnames:\n  0: grape\n')
    return yaml, counts


def allocation():
    if not os.environ.get('SLURM_JOB_ID'): raise ValueError('Requires Slurm allocation')
    verify_package()
    return {'job_id': os.environ['SLURM_JOB_ID'], 'host': os.uname().nodename, 'affinity': sorted(os.sched_getaffinity(0)), 'at': now()}


def smoke_root():
    """Smoke receipts of the dense trainer live in fold 0; pruning and dense-KD smokes run in every fold root."""
    return Path(config()['smoke_root'])
