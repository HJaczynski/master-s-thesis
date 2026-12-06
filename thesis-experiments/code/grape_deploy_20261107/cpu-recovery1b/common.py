"""Study contracts and data preparation; standard library only."""
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys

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


def balanced(rows, count, seed=42):
    groups = defaultdict(list)
    for r in rows: groups[r['video']].append(r)
    rng = random.Random(seed)
    for g in sorted(groups): rng.shuffle(groups[g])
    chosen = []
    while len(chosen) < min(count, len(rows)):
        for g in sorted(groups):
            if groups[g] and len(chosen) < count: chosen.append(groups[g].pop())
    return chosen


def best_epoch(rows):
    if not rows or any(not math.isfinite(r['val_AP']) for r in rows):
        raise ValueError('Missing/nonfinite validation scores')
    return max(rows, key=lambda r: (r['val_AP'], -r['epoch']))


def prepare():
    verify_package()
    cfg = config(); yolo = Path(cfg['grape_data']) / 'yolo'
    records = read(yolo / 'build-index.json')['files'] + read(yolo / 'build-index-train_all.json')['files']
    all_rows = {}; ground_truth = {}
    for split, count in [('train_all', 2829), ('val', 158), ('test', 262)]:
        rows = sorted((r for r in records if r['split'] == split), key=lambda r: r['stem'])
        if len(rows) != count: raise ValueError(f'Unexpected {split} count {len(rows)}')
        seen = set(); items = []; images = []; annotations = []
        for image_id, r in enumerate(rows, 1):
            stem = r['stem']; image = yolo / 'images' / split / (stem + '.jpg'); label = yolo / 'labels' / split / (stem + '.txt')
            if stem in seen: raise ValueError('Duplicate frame')
            seen.add(stem)
            if sha(label) != r['label_sha256']: raise ValueError(f'Label hash differs: {label}')
            labels = []
            for line in label.read_text().splitlines():
                v = [float(x) for x in line.split()]
                if len(v) != 5 or v[0] != 0 or not all(math.isfinite(x) and 0 <= x <= 1 for x in v):
                    raise ValueError(f'Invalid label: {label}')
                if v not in labels: labels.append(v)
            w, h = r['size']; video = stem.split('__', 1)[0]
            item = dict(r, id=image_id, file_name=stem+'.jpg', path=str(image), label_path=str(label), video=video,
                        width=w, height=h)
            items.append(item)
            images.append({'id': image_id, 'file_name': stem+'.jpg', 'width': w, 'height': h, 'video': video})
            for _, xc, yc, bw, bh in labels:
                box = [(xc-bw/2)*w, (yc-bh/2)*h, bw*w, bh*h]
                annotations.append({'id':len(annotations)+1,'image_id':image_id,'category_id':1,'bbox':box,'area':box[2]*box[3],'iscrowd':0})
        all_rows[split] = items
        gt = {'info':{'description':f'Original GrapeMOTS {split}; no resplit'},'images':images,'annotations':annotations,'categories':[{'id':1,'name':'grape'}]}
        ground_truth[split] = gt
        if split != 'train_all': write(ROOT / 'data' / f'gt-{split}.json', gt)
    sets = [{r['video'] for r in all_rows[s]} for s in ('train_all', 'val', 'test')]
    if any(sets[i] & sets[j] for i in range(3) for j in range(i+1,3)): raise ValueError('Video leakage')
    all_rows['calibration'] = balanced(all_rows['train_all'],256)
    all_rows['timing'] = balanced(all_rows['val'],128)
    all_rows['examples'] = {s:[r['id'] for r in balanced(all_rows[s],4)] for s in ('val','test')}
    write(ROOT / 'data' / 'index.json', all_rows)
    caches = {str(p):sha(p) for p in yolo.rglob('*.cache')}
    write(ROOT / 'data' / 'frozen-caches-before.json', caches)
    write(ROOT / 'data' / 'receipt.json', {'status':'passed','at':now(),'splits':{s:{'images':len(all_rows[s]),'videos':sorted({r['video'] for r in all_rows[s]})} for s in ('train_all','val','test')},'calibration_images':256,'index_sha256':sha(ROOT/'data/index.json')})


def dataset_copy(tag, smoke=False):
    cfg=config(); index=read(ROOT/'data/index.json')
    dest=Path(os.environ.get('SLURM_TMPDIR','/tmp')) / f'grape-deploy-20261107-{os.environ["SLURM_JOB_ID"]}-{tag}'
    dest.mkdir(parents=True,exist_ok=False)
    counts={}
    for split in ('train_all','val'):
        rows=balanced(index[split],14) if smoke else index[split]
        for sub in ('images','labels'): (dest/sub/split).mkdir(parents=True)
        for r in rows:
            for key,sub,suffix,digest in [('path','images','.jpg',r['image_sha256']),('label_path','labels','.txt',r['label_sha256'])]:
                source=Path(r[key]); out=dest/sub/split/(r['stem']+suffix)
                if sha(source)!=digest: raise ValueError(f'Frozen file differs: {source}')
                shutil.copyfile(source,out)
                if sha(out)!=digest: raise ValueError('Node-local copy differs')
        counts[split]=len(rows)
    yaml=dest/'data.yaml'
    yaml.write_text(f'path: {dest}\ntrain: images/train_all\nval: images/val\nnames:\n  0: grape\n')
    return yaml,counts


def allocation(gpu=False):
    if not os.environ.get('SLURM_JOB_ID'): raise ValueError('Requires Slurm allocation')
    verify_package()
    cfg=config()
    for p in [cfg['legacy_runtime'],str(Path(cfg['ov_runtime'])/'cpu_runtimes_20261021')]:
        sys.path.insert(0,p)
    if not gpu:
        if os.environ.get('CUDA_VISIBLE_DEVICES')!='': raise ValueError('CPU process must hide CUDA')
        cpus=[]; cores=set()
        for c in sorted(os.sched_getaffinity(0)):
            p=Path(f'/sys/devices/system/cpu/cpu{c}/topology')
            key=(p.joinpath('physical_package_id').read_text(),p.joinpath('core_id').read_text())
            if key not in cores: cpus.append(c); cores.add(key)
            if len(cpus)==4: break
        if len(cpus)!=4: raise ValueError('Need four distinct CPU cores')
        os.sched_setaffinity(0,cpus)
    return {'job_id':os.environ['SLURM_JOB_ID'],'host':os.uname().nodename,'affinity':sorted(os.sched_getaffinity(0)),'at':now()}
