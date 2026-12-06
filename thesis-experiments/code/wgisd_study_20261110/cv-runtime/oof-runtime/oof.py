"""WGISD 5-fold CV out-of-fold evaluation.
  predict (GPU job, training env): every arm x shape x fold -> native FP32 predictions of the held-out fold (never the official test set).
  analyze (CPU job, OpenVINO env with numpy + pycocotools): pooled out-of-fold AP over all 242 images, per-fold AP, F1 at a threshold
          chosen on the other four folds, paired fold differences and a pooled paired image bootstrap for the declared contrasts.
"""
import argparse, csv, gzip, hashlib, json, os, time
from datetime import datetime, timezone
from pathlib import Path
HERE = Path(__file__).resolve().parent
import sys; sys.path.insert(0, str(HERE))
def read(p): return json.loads(Path(p).read_text())
def write(p, v):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True); t = p.with_suffix(p.suffix + '.tmp'); t.write_text(json.dumps(v, indent=2, allow_nan=False) + '\n'); os.replace(t, p)
def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()
def now(): return datetime.now(timezone.utc).isoformat()
def config(): return read(HERE / 'config.json')
def verify():
    for n, d in read(HERE / 'manifest.json').items():
        if sha(HERE / n) != d: raise ValueError(f'Package changed: {n}')
CFG = config(); CV = Path(CFG['cv_root']); OUT = CV / 'oof'
def gt_all():
    g = read(CV / 'gt-cv-all.json')
    e = CFG.get('expect', {'images': 242, 'boxes': 3581})
    if len(g['images']) != e['images'] or len(g['annotations']) != e['boxes']: raise ValueError('OOF ground-truth contract differs')
    return g
def fold_rows(k):
    rows = [r for r in read(CV / 'wgisd-cv-folds.json')['rows'] if r['fold'] == k]
    held = {r['stem'] for r in read(CV / f'f{k}' / 'runtime' / 'fold-manifest.json') if r['split'] == 'val'}
    if {r['stem'] for r in rows} != held: raise ValueError(f'Fold {k} rows differ from its training manifest')
    return rows
def selected(k, tag):
    r = read(CV / f'f{k}' / 'training' / tag / 'receipt.json'); s = r['selected']
    if r['status'] != 'passed' or r.get('smoke') or r['epochs'] != 100 or sha(s['checkpoint']) != s['checkpoint_sha256']: raise ValueError(f'Invalid checkpoint f{k} {tag}')
    if s['epoch'] != r['last']['epoch']: raise ValueError(f'Not a final-epoch checkpoint: f{k} {tag}')
    return s
def predict():
    verify()
    if not os.environ.get('SLURM_JOB_ID'): raise ValueError('Requires Slurm allocation')
    import numpy as np, torch
    from PIL import Image
    from ultralytics import YOLO
    import p2b_modules  # noqa: F401  pruned checkpoints pickle C2fV2
    torch.backends.cudnn.allow_tf32 = False; torch.backends.cuda.matmul.allow_tf32 = False   # exact FP32 inference
    pc = CFG['predict']; ids = {im['file_name']: im['id'] for im in gt_all()['images']}
    for k in range(CFG['folds']):
        rows = fold_rows(k); images = []
        for r in rows:
            if sha(r['path']) != r['image_sha256']: raise ValueError('Image changed')
            with Image.open(r['path']) as src: images.append((r, np.ascontiguousarray(np.asarray(src.convert('RGB'))[:, :, ::-1])))
        for tag in CFG['arms']:
            s = selected(k, tag); model = None
            for shape, hw in CFG['shapes'].items():
                out = OUT / 'predictions' / f'f{k}' / f'{tag}--{shape}.json.gz'
                if out.exists(): continue
                if model is None: model = YOLO(s['checkpoint'])
                preds = []; t0 = time.time()
                for r, bgr in images:
                    res = model.predict(bgr, imgsz=tuple(hw), rect=False, batch=1, device=CFG.get('device', '0'), verbose=False, save=False, quantize=32, **pc)[0]
                    for x1, y1, x2, y2, score, label in res.boxes.data.cpu().tolist():
                        if label != 0 or not np.isfinite([x1, y1, x2, y2, score]).all(): raise ValueError('Invalid detection')
                        if x2 > x1 and y2 > y1: preds.append({'image_id': ids[r['file_name']], 'category_id': 1, 'bbox': [x1, y1, x2 - x1, y2 - y1], 'score': score})
                out.parent.mkdir(parents=True, exist_ok=True); tmp = out.with_suffix('.tmp')
                with gzip.open(tmp, 'wt') as f: json.dump(preds, f, allow_nan=False)
                os.replace(tmp, out)
                print(f'{now()} f{k} {tag} {shape} {len(preds)} dets {time.time() - t0:.1f}s', flush=True)
            del model
    write(OUT / 'predict-receipt.json', {'status': 'passed', 'files': {str(p.relative_to(OUT)): sha(p) for p in sorted((OUT / 'predictions').rglob('*.json.gz'))}, 'finished_at': now()})
def analyze():
    verify()
    import numpy as np
    from metrics import ap, visibility
    import fastap
    rec = read(OUT / 'predict-receipt.json')
    if rec['status'] != 'passed': raise ValueError('Predictions incomplete')
    for rel, d in rec['files'].items():
        if sha(OUT / rel) != d: raise ValueError(f'Prediction file changed: {rel}')
    gt = gt_all(); fold_of = {im['id']: im['fold'] for im in gt['images']}; ids = [im['id'] for im in gt['images']]
    sub = lambda keep: {**gt, 'images': [im for im in gt['images'] if im['id'] in keep], 'annotations': [a for a in gt['annotations'] if a['image_id'] in keep]}
    rows, tables, perfold = [], {}, {}
    for tag in CFG['arms']:
        for shape, hw in CFG['shapes'].items():
            pk_ = {}
            for k in range(CFG['folds']):
                with gzip.open(OUT / 'predictions' / f'f{k}' / f'{tag}--{shape}.json.gz', 'rt') as f: pk_[k] = json.load(f)
            pooled = [p for k in pk_ for p in pk_[k]]
            m = ap(gt, pooled); tab = fastap.image_tables(gt, pooled); fa = fastap.ap_from(tab, ids)
            if abs(fa - m['AP']) > 1e-6: raise ValueError(f'Fast AP differs from pycocotools {tag} {shape}')
            tables[(tag, shape)] = tab
            fold_ap = []; tp = fp = fn = 0; confs = []
            for k in range(CFG['folds']):
                keep = {i for i in ids if fold_of[i] == k}; other = {i for i in ids if fold_of[i] != k}
                fold_ap.append(ap(sub(keep), pk_[k])['AP'])
                g_o = sub(other); p_o = [p for j in pk_ if j != k for p in pk_[j]]; best = None
                for c in CFG['conf_grid']:
                    v = visibility(g_o, p_o, max(hw), conf=c, threshold=CFG['match_iou']); P, R = v['precision'] or 0, v['recall'] or 0; F = 2 * P * R / (P + R) if P + R else 0
                    if best is None or F > best[0] + 1e-12: best = (F, c)
                v = visibility(sub(keep), pk_[k], max(hw), conf=best[1], threshold=CFG['match_iou']); tp += v['tp']; fp += v['fp']; fn += v['fn']; confs.append(best[1])
            P = tp / (tp + fp) if tp + fp else 0; R = tp / (tp + fn) if tp + fn else 0
            perfold[(tag, shape)] = [100 * x for x in fold_ap]
            rows.append({'arm': tag, 'shape': shape, 'input_hw': 'x'.join(map(str, hw)), 'oof_AP': 100 * m['AP'], 'oof_AP50': 100 * m['AP50'], 'oof_AP75': 100 * m['AP75'],
                         'fold_AP_mean': float(np.mean(perfold[(tag, shape)])), 'fold_AP_sd': float(np.std(perfold[(tag, shape)], ddof=1)),
                         **{f'f{k}_AP': perfold[(tag, shape)][k] for k in range(CFG['folds'])}, 'P': 100 * P, 'R': 100 * R, 'F1': 100 * (2 * P * R / (P + R) if P + R else 0),
                         'confs': ' '.join(map(str, confs)), 'detections': len(pooled)})
            print(f"{now()} {tag} {shape} OOF AP {rows[-1]['oof_AP']:.2f} folds {rows[-1]['fold_AP_mean']:.2f}+-{rows[-1]['fold_AP_sd']:.2f}", flush=True)
    with (OUT / 'oof-results.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    bs = CFG['bootstrap']; rng = np.random.default_rng(bs['seed']); keys = list(tables)
    samples = np.zeros((bs['B'], len(keys)))
    for b in range(bs['B']):
        s = [ids[j] for j in rng.integers(0, len(ids), len(ids))]
        samples[b] = [100 * fastap.ap_from(tables[key], s) for key in keys]
    with (OUT / 'bootstrap-oof-AP.csv').open('w', newline='') as f:
        w = csv.writer(f); w.writerow(['b', *[f'{a}--{s}' for a, s in keys]]); w.writerows([[b, *map(lambda x: round(x, 5), samples[b])] for b in range(bs['B'])])
    point = {(r['arm'], r['shape']): r['oof_AP'] for r in rows}; out = []
    for label, a, sa, b_, sb in CFG['contrasts']:
        d = samples[:, keys.index((a, sa))] - samples[:, keys.index((b_, sb))]; fd = np.array(perfold[(a, sa)]) - np.array(perfold[(b_, sb)])
        lo, hi = np.percentile(d, [2.5, 97.5])
        out.append({'contrast': label, 'estimate': point[(a, sa)] - point[(b_, sb)], 'ci_lo': lo, 'ci_hi': hi, 'p_le_0': float((d <= 0).mean()),
                    'fold_diff_mean': float(fd.mean()), 'fold_diff_sd': float(fd.std(ddof=1)), 'folds_positive': int((fd > 0).sum()), 'fold_diffs': ' '.join(f'{x:+.2f}' for x in fd)})
    with (OUT / 'oof-contrasts.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    write(OUT / 'analyze-receipt.json', {'status': 'passed', 'files': {n: sha(OUT / n) for n in ('oof-results.csv', 'bootstrap-oof-AP.csv', 'oof-contrasts.csv')}, 'finished_at': now()})
if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('mode', choices=['predict', 'analyze']); a = p.parse_args()
    predict() if a.mode == 'predict' else analyze()
