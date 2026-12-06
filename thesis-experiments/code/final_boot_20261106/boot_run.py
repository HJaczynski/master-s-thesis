"""final-boot-20261106: paired image-level bootstrap CIs for the frozen 49-arm COCO shortlist on val2017 'final'.

Read-only inputs: final-val-20261103/results/<arm>/predictions-final.tsv.gz (+ result.json), and the frozen GT
coco-sustained-20261002/annotations/final.json. Writes only under the study root (this file's parent's parent) and a
node-local temporary cache directory (--tmp).

Phase 1 (extract, per arm, one process): sha256 of the TSV == result.json; COCOeval bbox with the frozen scorer's
settings (default Params; imgIds = the 5,000 final images); cache per-image/per-category detection scores and TP/FP
flags at the 10 IoU thresholds for area all + small and the non-crowd GT counts; numpy AP/AP50/AP-small with the
identity resample. GATE: |numpy - pycocotools| < 0.01 AP points for all three metrics and every arm, else stop.
Phase 2 (boot): B resamples of the 5,000 images with replacement from one seed, identical for every arm.
"""
from __future__ import annotations

import argparse
import contextlib
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time
from multiprocessing import get_context

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import bootcore as bc  # noqa: E402

VAL = Path('/home2/faculty/hjaczynski/final-val-20261103')
GT = Path('/mnt/evafs/faculty/home/hjaczynski/coco-sustained-20261002/annotations/final.json')
SEED, B, GATE = 20261106, 1000, 0.01
_GT = None


def sha(path, block=1 << 20):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(block), b''):
            h.update(chunk)
    return h.hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(value, f, indent=1, allow_nan=False)
    os.replace(tmp, path)


def arms():
    table = json.load(open(VAL / 'runtime/final_val_20261103/arms.json'))
    return [a['id'] for a in table['arms']]


def gt():
    global _GT
    if _GT is None:
        from pycocotools.coco import COCO
        ann = json.load(open(GT))
        with contextlib.redirect_stdout(io.StringIO()):
            coco = COCO()
            coco.dataset = dict(ann, info=ann.get('info', {}))
            coco.createIndex()
        _GT = (coco, sorted(im['id'] for im in ann['images']))
    return _GT


def extract(job):
    arm, tmp = job
    from pycocotools.cocoeval import COCOeval
    t0 = time.time()
    d = VAL / 'results' / arm.replace('/', '__')
    frozen = json.load(open(d / 'result.json'))
    tsv = d / 'predictions-final.tsv.gz'
    rec = {'arm': arm, 'tsv_sha256_ok': sha(tsv) == frozen['final']['predictions_sha256']}
    if not rec['tsv_sha256_ok']:
        return dict(rec, passed=False, error='TSV sha256 differs from result.json')
    coco, ids = gt()
    preds = []
    with gzip.open(tsv, 'rt', encoding='utf-8') as f:
        for line in f:
            i, c, x, y, w, h, s = line.rstrip('\n').split('\t')
            preds.append({'image_id': int(i), 'category_id': int(c), 'bbox': [float(x), float(y), float(w), float(h)],
                          'score': float(s)})
    rec['detections'] = len(preds)
    with contextlib.redirect_stdout(io.StringIO()):
        res = coco.loadRes(preds)
        E = COCOeval(coco, res, 'bbox')
        E.params.imgIds = ids
        E.evaluate()
        E.accumulate()
        E.summarize()
    assert len(E.params.imgIds) == 5000
    rec['pycocotools'] = {'AP': 100 * E.stats[0], 'AP50': 100 * E.stats[1], 'APsmall': 100 * E.stats[3]}
    fa = frozen['final']['accuracy']
    rec['frozen_result_json'] = {'AP': 100 * fa['AP'], 'AP50': 100 * fa['AP50'], 'APsmall': 100 * fa['APsmall']}
    cache = bc.extract(E)
    del E, res, preds
    np.savez_compressed(Path(tmp) / (arm.replace('/', '__') + '.npz'), **cache)
    mine = bc.ap_metrics(bc.prepare(cache), np.ones(len(cache['imgIds'])))
    rec['numpy_identity'] = mine
    rec['abs_diff_vs_pycocotools'] = {k: abs(mine[k] - rec['pycocotools'][k]) for k in mine}
    rec['abs_diff_vs_frozen'] = {k: abs(mine[k] - rec['frozen_result_json'][k]) for k in mine}
    rec['kept_detections'] = int(len(cache['score']))
    rec['passed'] = bool(all(v < GATE for v in rec['abs_diff_vs_pycocotools'].values()))
    rec['seconds'] = time.time() - t0
    print('extract', arm, rec['passed'], {k: round(v, 5) for k, v in rec['abs_diff_vs_pycocotools'].items()},
          f"{rec['seconds']:.0f}s", flush=True)
    return rec


def boot(job):
    arm, tmp, counts_path = job
    t0 = time.time()
    with np.load(Path(tmp) / (arm.replace('/', '__') + '.npz')) as z:
        cache = {k: z[k] for k in z.files}
    prep = bc.prepare(cache)
    counts = np.load(counts_path)
    out = np.empty((counts.shape[0], 3))
    for b in range(counts.shape[0]):
        m = bc.ap_metrics(prep, counts[b])
        out[b] = (m['AP'], m['AP50'], m['APsmall'])
    np.save(ROOT / 'replicates' / (arm.replace('/', '__') + '.npy'), out)
    print('boot', arm, f'{time.time() - t0:.0f}s', flush=True)
    return arm, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tmp', required=True)
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--arms', nargs='*')
    ap.add_argument('--B', type=int, default=B)
    a = ap.parse_args()
    import pycocotools
    t_start = time.time()
    ids = arms() if not a.arms else a.arms
    env = {'python': sys.version, 'numpy': np.__version__, 'pycocotools': __import__('importlib.metadata').metadata.version('pycocotools'),
           'job_id': os.environ.get('SLURM_JOB_ID'), 'host': os.uname().nodename, 'arms': len(ids), 'B': a.B,
           'seed': SEED, 'gate_points': GATE, 'gt_sha256': sha(GT)}
    print(env, flush=True)
    gt()  # load once in the parent; forked workers share it
    ctx = get_context('fork')
    with ctx.Pool(a.workers, maxtasksperchild=4) as pool:
        recs = pool.map(extract, [(x, a.tmp) for x in ids], chunksize=1)
    cache_bytes = sum(p.stat().st_size for p in Path(a.tmp).glob('*.npz'))
    gate = {'env': env, 'passed': all(r['passed'] for r in recs), 'arms': recs, 'cache_bytes_total': cache_bytes,
            'extract_seconds': time.time() - t_start}
    write(ROOT / ('gate.json' if not a.arms else 'gate-smoke.json'), gate)
    print('GATE', gate['passed'], 'cache MB', cache_bytes / 1e6, flush=True)
    if not gate['passed']:
        sys.exit(3)
    # identical resample indices for all arms
    _, counts = bc.resample_counts(SEED, a.B, 5000)
    idx = np.random.default_rng(SEED).integers(0, 5000, size=(a.B, 5000))
    assert np.array_equal(np.stack([np.bincount(r, minlength=5000) for r in idx]), counts)
    (ROOT / 'replicates').mkdir(exist_ok=True)
    np.save(ROOT / 'resample-indices.npy', idx.astype(np.uint16))  # row b = image positions (sorted val image ids)
    counts_path = Path(a.tmp) / 'counts.npy'
    np.save(counts_path, counts)
    t1 = time.time()
    with ctx.Pool(a.workers) as pool:
        times = pool.map(boot, [(x, a.tmp, counts_path) for x in ids], chunksize=1)
    np.save(ROOT / 'image-ids-sorted.npy', np.asarray(gt()[1], np.int64))
    write(ROOT / ('boot-run.json' if not a.arms else 'boot-run-smoke.json'),
          {'env': env, 'resample_indices_sha256': hashlib.sha256(idx.astype(np.uint16).tobytes()).hexdigest(),
           'boot_seconds': time.time() - t1, 'total_seconds': time.time() - t_start,
           'per_arm_boot_seconds': dict(times)})
    print('DONE', time.time() - t_start, flush=True)


if __name__ == '__main__':
    main()
