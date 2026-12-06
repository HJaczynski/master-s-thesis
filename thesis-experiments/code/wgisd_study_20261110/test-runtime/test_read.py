"""WGISD single test read (step 6). Two modes:
  freeze (login node, stdlib): fixes arms, IR hashes and validation-chosen confidence thresholds in freeze.json; test files untouched.
  read   (stud-1 CPU job, OpenVINO env): verifies freeze.json, takes an exclusive one-time lock, evaluates every arm on the 58 official
         test images, writes test-results.csv / test-results.json and paired image-bootstrap AP samples (B = 1000).
"""
import argparse
import csv
import gzip
import json
import os
from pathlib import Path
from common import ROOT, HERE, allocation, read, sha, write, now, config, verify_package
FREEZE = ROOT / 'test-read' / 'freeze.json'; LOCK = ROOT / 'test-read' / 'READ.lock'; OUT = ROOT / 'test-read'


def ir_name(precision):
    return 'int8' if precision == 'int8' else 'fp32'


def f1_at(gt, predictions, size, conf, iou):
    from metrics import visibility
    v = visibility(gt, predictions, size, conf=conf, threshold=iou)
    p, r = v['precision'] or 0.0, v['recall'] or 0.0
    return (2 * p * r / (p + r) if p + r else 0.0), v


def freeze():
    verify_package(); cfg = config()
    if FREEZE.exists(): raise SystemExit('freeze.json exists; the freeze is final')
    if LOCK.exists(): raise SystemExit('Test set already read')
    gt_val = read(ROOT / 'data' / 'gt-val.json'); arms = []
    for spec in cfg['arms']:
        folder = ROOT / 'deployment' / spec['tag'] / str(spec['size']); receipt = read(folder / 'receipt.json')
        if receipt['status'] != 'passed': raise ValueError(f"Deployment not passed: {spec['tag']}")
        train = read(ROOT / 'training' / spec['tag'] / 'receipt.json')
        if train['status'] != 'passed' or train.get('smoke'): raise ValueError(f"Training not passed: {spec['tag']}")
        for precision in cfg['precisions']:
            ev = read(folder / precision / 'receipt.json')
            if ev['status'] != 'passed' or ev['split'] != 'val': raise ValueError('Validation evaluation missing')
            name = ir_name(precision)
            if ev['xml_sha256'] != receipt['files'][name + '.xml']['sha256'] or sha(folder / f'{name}.xml') != ev['xml_sha256']: raise ValueError('IR changed since validation')
            with gzip.open(folder / precision / 'val-predictions.json.gz', 'rt') as f: preds = json.load(f)
            best = None
            for conf in cfg['conf_grid']:
                f1, v = f1_at(gt_val, preds, spec['size'], conf, cfg['match_iou'])
                if best is None or f1 > best[0] + 1e-12: best = (f1, conf, v)
            arms.append(dict(spec, precision=precision, id=f"{spec['tag']}-{spec['size']}-{precision}", xml=str(folder / f'{name}.xml'),
                             xml_sha256=ev['xml_sha256'], bin_sha256=receipt['files'][name + '.bin']['sha256'], hint='bf16' if precision == 'bf16' else 'f32',
                             val_AP=ev['report']['metrics']['AP'], val_AP50=ev['report']['metrics']['AP50'],
                             conf=best[1], val_F1_at_conf=best[0], val_P_at_conf=best[2]['precision'], val_R_at_conf=best[2]['recall'],
                             training_selected_epoch=train['selected']['epoch']))
        print(f"{now()} froze {spec['tag']} {spec['size']}", flush=True)
    value = {'status': 'frozen', 'arms': arms, 'config_sha256': sha(HERE / 'config.json'), 'protocol': {k: cfg[k] for k in ('bootstrap', 'match_iou', 'conf_grid', 'primary_precision', 'contrasts')},
             'note': 'Thresholds chosen on validation (max F1 at IoU 0.5, lowest confidence on ties). No test file was opened.', 'frozen_at': now()}
    write(FREEZE, value); (OUT / 'freeze.sha256').write_text(sha(FREEZE) + '\n')
    print(f'{len(arms)} arms frozen; freeze sha256 {sha(FREEZE)}')


def test_data():
    idx = read(ROOT / 'data' / 'index-test.json')['test']; gt = read(ROOT / 'data' / 'gt-test.json')
    if len(idx) != 58 or len(gt['images']) != 58 or len(gt['annotations']) != 850: raise ValueError('Test contract differs')
    for r in idx:
        if r['split'] != 'test' or sha(r['path']) != r['image_sha256']: raise ValueError('Test image changed')
    return idx, gt


def read_once():
    hardware = allocation()
    if (OUT / 'freeze.sha256').read_text().strip() != sha(FREEZE): raise ValueError('freeze.json changed after the freeze')
    frozen = read(FREEZE)
    if frozen['config_sha256'] != sha(HERE / 'config.json'): raise ValueError('Config changed after the freeze')
    fd = os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)   # one read only: fails if the lock exists
    os.write(fd, json.dumps({'job': hardware['job_id'], 'at': now(), 'freeze_sha256': sha(FREEZE)}).encode()); os.close(fd)
    import numpy as np, cv2, ov_backend, adapter
    from metrics import report
    import fastap
    from PIL import Image
    cv2.setNumThreads(1)
    idx, gt = test_data(); ids = [im['id'] for im in gt['images']]
    rows = []; tables = {}
    for arm in frozen['arms']:
        for path, digest in ((arm['xml'], arm['xml_sha256']), (arm['xml'][:-4] + '.bin', arm['bin_sha256'])):
            if sha(path) != digest: raise ValueError(f"IR hash differs: {arm['id']}")
        runner = ov_backend.Runner(arm['xml'], 4, arm['hint']); rt = runner.evidence['runtime']
        if arm['precision'] == 'int8' and not rt['compute_int8_layers']: raise ValueError('No INT8 execution')
        if arm['precision'] == 'bf16' and not rt['compute_bf16_layers']: raise ValueError('No BF16 execution')
        predictions = []
        for row in idx:
            with Image.open(row['path']) as src: image = src.convert('RGB')
            try: predictions.extend(adapter.prediction_rows(runner(adapter.preprocess(image, arm['model'], arm['size'])), arm['model'], arm['size'], image, row['id'], [1]))
            finally: image.close()
        del runner
        folder = OUT / 'arms' / arm['id']; folder.mkdir(parents=True, exist_ok=False)
        with gzip.open(folder / 'test-predictions.json.gz', 'wt') as f: json.dump(predictions, f, allow_nan=False)
        rep = report(gt, predictions, arm['size']); write(folder / 'test.json', rep)
        f1, v = f1_at(gt, predictions, arm['size'], arm['conf'], frozen['protocol']['match_iou'])
        tab = fastap.image_tables(gt, predictions); fa = fastap.ap_from(tab, ids)
        if abs(fa - rep['metrics']['AP']) > 1e-6: raise ValueError(f"Fast AP differs from pycocotools: {arm['id']} {fa} {rep['metrics']['AP']}")
        tables[arm['id']] = tab
        rows.append({'id': arm['id'], 'tag': arm['tag'], 'model': arm['model'], 'size': arm['size'], 'precision': arm['precision'], 'conf': arm['conf'],
                     'test_AP': 100 * rep['metrics']['AP'], 'test_AP50': 100 * rep['metrics']['AP50'], 'test_AP75': 100 * rep['metrics']['AP75'],
                     'test_P': 100 * (v['precision'] or 0), 'test_R': 100 * (v['recall'] or 0), 'test_F1': 100 * f1, 'test_tp': v['tp'], 'test_fp': v['fp'], 'test_fn': v['fn'],
                     'val_AP': 100 * arm['val_AP'], 'val_F1_at_conf': 100 * arm['val_F1_at_conf'], 'detections': len(predictions)})
        print(f"{now()} test {arm['id']} AP {rows[-1]['test_AP']:.2f} F1 {rows[-1]['test_F1']:.2f}", flush=True)
    with (OUT / 'test-results.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    bs = frozen['protocol']['bootstrap']; rng = np.random.default_rng(bs['seed']); order = [a['id'] for a in frozen['arms']]
    with (OUT / 'bootstrap-AP.csv').open('w', newline='') as f:
        w = csv.writer(f); w.writerow(['b', *order])
        for b in range(bs['B']):
            sample = [ids[k] for k in rng.integers(0, len(ids), len(ids))]
            w.writerow([b, *(round(100 * fastap.ap_from(tables[a], sample), 5) for a in order)])
    write(OUT / 'test-results.json', {'status': 'passed', 'rows': rows, 'freeze_sha256': sha(FREEZE), 'bootstrap': bs, 'hardware': hardware, 'finished_at': now(),
                                      'files': {n: sha(OUT / n) for n in ('test-results.csv', 'bootstrap-AP.csv')}})


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('mode', choices=['freeze', 'read']); a = p.parse_args()
    freeze() if a.mode == 'freeze' else read_once()
