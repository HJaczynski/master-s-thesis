"""Study contracts. Standard library only: safe on Eden's login node."""
from __future__ import annotations
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import re
import sys

HERE = Path(__file__).resolve().parent
LEGACY = HERE.parent

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    temp.replace(path)

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()

def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()

def checkpoint(cfg, model):
    if model == 'yolo26s':
        return Path(cfg['reference_checkpoint'])
    return Path(cfg['study_root'])/'weights'/('ssdlite320.pth' if model == 'ssdlite320' else model+'.pt')

def validate_splits(cfg):
    data = Path(cfg['data'])
    values = {}
    for split, path, count in (
        ('training', data/'training-manifest.json', 12000),
        ('development', data/'development-manifest.json', 1000),
        ('calibration', Path(cfg['calibration_manifest']), 500)):
        manifest = read(path)
        rows = manifest['images']
        ids = [r['id'] for r in rows]
        if manifest.get('source') != 'train2017' or manifest.get('split') != split:
            raise ValueError(f'Wrong dataset/split: {split}')
        if len(ids) != count or len(set(ids)) != count:
            raise ValueError(f'Wrong count/duplicates: {split}')
        if any(r['file_name'] != f"{r['id']:012d}.jpg" for r in rows):
            raise ValueError('Unexpected or unsafe COCO filename')
        values[split] = ids
    if any(set(values[a]) & set(values[b]) for a,b in
           [('training','development'),('training','calibration'),('development','calibration')]):
        raise ValueError('Calibration, development and adaptation overlap')
    ann = read(data/'annotations/development.json')
    if set(values['development']) != {r['id'] for r in ann['images']}:
        raise ValueError('Annotation membership mismatch')
    if len(ann['categories']) != 80 or len({v['id'] for v in ann['categories']}) != 80:
        raise ValueError('Expected 80 distinct COCO categories')
    return values

def identity(cfg, case):
    splits = validate_splits(cfg)
    data = Path(cfg['data'])
    paths = [checkpoint(cfg,case['model']), Path(cfg['environment'])/'uv.lock',
             Path(cfg['calibration_manifest']), Path(cfg['image_report']),
             data/'training-manifest.json', data/'development-manifest.json',
             data/'development-images.json', data/'annotations/development.json']
    # Freeze imported helper sources as well as the new entry points.
    paths += [p for p in LEGACY.rglob('*') if p.is_file() and p.suffix in ('.py','.json') and '__pycache__' not in p.parts]
    versions = {d.metadata['Name'].lower(): d.version for d in importlib.metadata.distributions()}
    for name, expected in cfg['expected_packages'].items():
        if versions.get(name) != expected:
            raise ValueError(f'Pinned package differs: {name}: {versions.get(name)} != {expected}')
    return {'case':case, 'settings':cfg, 'splits':splits,
            'files':{str(p.resolve()):sha(p) for p in paths}, 'packages':versions,
            'python':sys.version, 'executable':sys.executable}

def verify_identity(record):
    for path, expected in record['files'].items():
        if sha(path) != expected:
            raise ValueError(f'Frozen input/source changed: {path}')

def require(root, stage):
    value = read(Path(root)/'completed'/f'{stage}.json')
    if value['status'] != 'passed':
        raise ValueError(f'Failed prerequisite: {stage}')
    for path, expected in value['outputs'].items():
        if sha(path) != expected:
            raise ValueError(f'Changed completed artifact: {path}')
    return value

def allocation_gate(target):
    if not os.getenv('SLURM_JOB_ID'):
        raise RuntimeError('Production work requires a Slurm compute-node allocation')
    if target == 'cpu' and os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise RuntimeError('CPU workers require CUDA_VISIBLE_DEVICES to be explicitly empty')
    if int(os.getenv('SLURM_CPUS_PER_TASK','0')) < 4:
        raise RuntimeError('Requires four allocated CPUs')

def hardware():
    info = {'host':platform.node(), 'platform':platform.platform(),
            'processor':platform.processor(), 'affinity':sorted(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else None}
    if Path('/proc/cpuinfo').exists():
        content = Path('/proc/cpuinfo').read_text()
        for field in ('model name','flags'):
            found = re.search(r'^'+field+r'\s*:\s*(.+)$',content,re.M)
            info[field] = found.group(1) if found else None
    return info

def cpu_signature(info):
    return {k:info.get(k) for k in ('host','model name','flags','processor')}

def ap_gate(reference, candidate, ap_limit, small_limit):
    if abs(100*(candidate['AP']-reference['AP'])) > ap_limit or abs(100*(candidate['APsmall']-reference['APsmall'])) > small_limit:
        raise ValueError('Full-development floating export accuracy parity failed')

def decision(reference, candidate):
    delta = 100*(candidate['accuracy']['AP']-reference['accuracy']['AP'])
    small = 100*(candidate['accuracy']['APsmall']-reference['accuracy']['APsmall'])
    ratio = candidate['median_ms']/reference['median_ms']
    return {'delta_AP_points':delta, 'delta_APsmall_points':small,
            'latency_ratio':ratio, 'size_ratio':candidate['bytes']/reference['bytes'],
            'meets_practical_speed_target':ratio <= .90 and delta >= -.5 and small >= -.5}
