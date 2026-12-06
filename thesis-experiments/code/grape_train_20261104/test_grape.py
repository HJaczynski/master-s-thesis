"""Local end-to-end test of grape_train_20261104 on tiny synthetic data (CPU, random-init COCO-shaped weights).

Usage: python test_grape.py <runtime_dir> <work_dir>
  runtime_dir = a copy of the frozen runtime tree (p2_training_20261023, small_detectors_20261018, conference_2026,
                paper_diagnostics.py, test_trt_simplified.py, compare_trt_streams.py, run_baselines.py, run_tensorrt.py)
                with this package at <runtime_dir>/grape_train_20261104.
Builds a fake frozen grape tree (same layout and build-index/receipt format as grape-data-20261102), random-init
yolo26n/s and yolo11n/s checkpoints with the COCO 80-class head, a scaled-down protocol (imgsz 128, batch 4,
2 epochs), and runs every case of the real runner in `all` mode. Checks: frozen tree byte-identical afterwards,
label-index/COCO-GT counts, stock-vs-manifest dataset equivalence (p2_dataset.equivalence_gate), nc=1 transfer audit,
recipe decision, per-video AP present, ONNX contract [1,3,S,S] -> [1,300,6], ORT check, KD-vs-control matching
(identical initial student and batch hashes), summary table written.
"""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys


def tree_hash(root):
    h = hashlib.sha256()
    for p in sorted(Path(root).rglob('*')):
        if p.is_file():
            h.update(str(p.relative_to(root)).encode())
            h.update(hashlib.sha256(p.read_bytes()).digest())
    return h.hexdigest()


def fake_grape(root, rng):
    import numpy as np
    import cv2
    yolo = root / 'yolo'
    plan = {'train': [('NoPathPlanning_3', 6), ('PathPlanning_4', 6)], 'val': [('PathPlanning_1', 3), ('PathPlanning_2', 3)],
            'test': [('NoPathPlanning_1', 3), ('PathPlanning_5', 3)], 'btg': [('row_4.2_1', 3), ('row_5.1_2', 3)],
            'wgisd': [('wgisd', 3)], 'train_all': [('NoPathPlanning_3', 9), ('PathPlanning_4', 9)]}
    index, index_all, counts, counts_all = [], [], {}, {}
    for split, videos in plan.items():
        (yolo / 'images' / split).mkdir(parents=True)
        (yolo / 'labels' / split).mkdir(parents=True)
        n_img = n_box = 0
        for video, frames in videos:
            for f in range(frames):
                stem = f'{video}__frame_{f:06d}'
                w, h = 192, 108
                img = (rng.random((h, w, 3)) * 60 + 40).astype('uint8')
                rows = []
                for _ in range(int(rng.integers(1, 6))):
                    bw, bh = int(rng.integers(8, 30)), int(rng.integers(8, 30))
                    x, y = int(rng.integers(0, w - bw)), int(rng.integers(0, h - bh))
                    cv2.ellipse(img, (x + bw // 2, y + bh // 2), (bw // 2, bh // 2), 0, 0, 360, (40, 30, 160), -1)
                    rows.append(f'0 {(x + bw / 2) / w:.6f} {(y + bh / 2) / h:.6f} {bw / w:.6f} {bh / h:.6f}')
                ip, lp = yolo / 'images' / split / f'{stem}.jpg', yolo / 'labels' / split / f'{stem}.txt'
                cv2.imwrite(str(ip), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
                lp.write_text('\n'.join(rows) + '\n', encoding='utf-8')
                rec = {'split': split, 'stem': stem, 'image_sha256': hashlib.sha256(ip.read_bytes()).hexdigest(),
                       'size': [w, h], 'label_sha256': hashlib.sha256(lp.read_bytes()).hexdigest(), 'boxes': len(rows)}
                (index_all if split == 'train_all' else index).append(rec)
                n_img, n_box = n_img + 1, n_box + len(rows)
        (counts_all if split == 'train_all' else counts)[split] = {'images': n_img, 'boxes': n_box, 'videos': len(videos)}
    (yolo / 'build-index.json').write_text(json.dumps({'long_side': 192, 'files': index}), encoding='utf-8')
    (yolo / 'build-index-train_all.json').write_text(json.dumps({'long_side': 192, 'files': index_all}), encoding='utf-8')
    (root / 'data-receipt.json').write_text(json.dumps({'status': 'passed', 'counts': counts}), encoding='utf-8')
    (root / 'data-receipt-train_all.json').write_text(json.dumps({'status': 'passed', 'counts': counts_all}), encoding='utf-8')
    (root / 'manifests').mkdir()
    (root / 'manifests' / 'splits.json').write_text('{}', encoding='utf-8')
    (root / 'manifests' / 'splits-train_all.json').write_text('{}', encoding='utf-8')
    return counts, counts_all


def fake_weights(out):
    import torch
    import ultralytics
    from ultralytics import YOLO
    paths = {}
    for name in ('yolo26n', 'yolo26s', 'yolo11n', 'yolo11s'):
        model = YOLO(f'{name}.yaml').model.float()
        path = out / f'{name}.pt'
        torch.save({'model': model, 'ema': None, 'train_args': {}, 'epoch': -1, 'version': ultralytics.__version__}, path)
        paths[name] = str(path)
    return paths


def test_protocol(package, out):
    p = json.loads((package / 'protocol.json').read_text(encoding='utf-8'))
    p['recipe']['epochs'] = 2
    p['recipe']['ultralytics'].update(imgsz=128, batch=4, nbs=4, workers=0, close_mosaic=1)
    p['recipe_check']['epochs'] = 2
    p['recipe_check']['eval_size'] = 128
    p['recipe_check']['min_AP'] = -1.0  # random-init weights
    p['evaluation']['sizes'] = [128, 96, 64]
    p['export']['sizes'] = [128, 64]
    p['export']['onnx_check'].update(size=128, threads=2, max_abs_AP_points=100.0)
    p['slurm']['min_cpus'] = 1
    path = out / 'protocol-test.json'
    path.write_text(json.dumps(p, indent=1), encoding='utf-8')
    return path, p


def main():
    import numpy as np
    runtime, work = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
    package = runtime / 'grape_train_20261104'
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    rng = np.random.default_rng(0)
    random.seed(0)
    grape = work / 'grape-data'
    counts, counts_all = fake_grape(grape, rng)
    before = tree_hash(grape)
    weights = fake_weights(work)
    protocol_path, protocol = test_protocol(package, work)
    study = runtime.parent
    cfg = {'study_root': str(study), 'grape_data': str(grape), 'protocol': str(protocol_path), 'weights': weights,
           'python': sys.executable, 'device': 'cpu', 'expected_packages': {}}
    settings = study / 'settings.json'
    settings.write_text(json.dumps(cfg, indent=1), encoding='utf-8')
    for d in ('results', 'p-data'):
        shutil.rmtree(study / d, ignore_errors=True)
    env = dict(os.environ, SLURM_JOB_ID='local-test', SLURM_CPUS_PER_TASK='1')
    runner = [sys.executable, '-u', str(package / 'grape_train.py'), '--settings', str(settings)]
    assert subprocess.run(runner + ['--mode', 'plan'], env=env).returncode == 0
    order = ['prep', 'prep-train_all', 'recipe-yolo26n', 'dense-yolo26n-s42', 'dense-yolo26s-s42', 'dense-yolo11n-s42',
             'dense-yolo11s-s42', 'dense-yolo26n-s43', 'kd-yolo26n-s42', 'kd-yolo11n-s42']
    args = [a for c in order for a in ('--case', c)]
    code = subprocess.run(runner + ['--mode', 'all'] + args, env=env).returncode
    results = study / 'results'
    status = json.loads((results / 'status-local-test.json').read_text())
    failures = []

    def check(name, ok, detail=''):
        print(('PASS ' if ok else 'FAIL ') + name + (f' ({detail})' if detail else ''), flush=True)
        if not ok:
            failures.append(name)

    def receipt(case, stage):
        return json.loads((results / case / 'completed' / f'{stage}.json').read_text())

    check('runner exit code 0 and every case passed', code == 0 and all(v == 'passed' for v in status.values()), status)
    check('frozen grape tree unchanged', tree_hash(grape) == before)
    prep = receipt('prep', 'data')['splits']
    check('label index counts', all(prep[s]['counts']['images'] == counts[s]['images'] and
                                    prep[s]['counts']['boxes'] == counts[s]['boxes'] for s in counts), prep['val']['counts'])
    ta = receipt('prep-train_all', 'data')['splits']['train_all']['counts']
    check('train_all counts', ta['images'] == counts_all['train_all']['images'], ta)
    # stock YOLODataset (.txt) vs ManifestYOLODataset (index): identical labels and augmented batches
    sys.path[:0] = [str(package), str(runtime / 'p2_training_20261023')]
    import grape_common  # noqa: F401
    from p2_dataset import equivalence_gate
    if os.name == 'nt':  # local Windows sandbox forbids the named pipe of multiprocessing.ThreadPool (Linux unaffected)
        import ultralytics.data.dataset as _ds

        class _SerialPool:
            def __init__(self, *a, **k):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def imap(self, func, iterable):
                return map(func, iterable)
        _ds.ThreadPool = _SerialPool
    from ultralytics.cfg import get_cfg
    index = json.loads((study / 'p-data' / 'labels-index-train_all.json').read_text())
    hyp = get_cfg(overrides={k: v for k, v in protocol['recipe']['ultralytics'].items()})
    names = sorted(index['splits']['train_all'])[:8]
    gate = equivalence_gate(index, {'names': {0: 'grape'}, 'nc': 1, 'channels': 3}, grape / 'yolo' / 'images', hyp, names,
                            work / 'equivalence', batches=2, batch_size=4, seed=42, split='train_all')
    check('stock vs manifest dataset equivalence', gate['status'] == 'passed', gate['note'])
    check('frozen grape tree unchanged after equivalence gate', tree_hash(grape) == before)
    decide = receipt('recipe-yolo26n', 'decide')
    check('recipe decision', decide['chosen'] in [g['id'] for g in protocol['recipe_check']['grid']], decide['chosen'])
    tr = receipt('dense-yolo26n-s42', 'train')
    check('transfer audit (only Detect-head tensors re-initialised)', tr['transfer']['reinitialised_count'] > 0 and
          not tr['transfer']['shape_matched_but_different'], {k: tr['transfer'][k] for k in ('tensors', 'transferred', 'reinitialised_count')})
    check('budget incl. warm-up', tr['budget']['warmup_iterations'] == tr['budget']['steps_per_epoch'], tr['budget'])
    check('recipe applied', tr['optimizer'] == decide['recipe']['optimizer'] and tr['lr0'] == decide['recipe']['lr0'])
    ev = receipt('dense-yolo26n-s42', 'eval')['results']
    check('eval splits x sizes', set(ev) == {'val', 'test', 'btg', 'wgisd'} and all(set(v) == {'128', '96', '64'} for v in ev.values()))
    check('per-video AP on test and btg', len(ev['test']['128']['per_video']) == 2 and len(ev['btg']['128']['per_video']) == 2
          and 'per_video' not in ev['val']['128'])
    ex = receipt('dense-yolo11s-s42', 'export')['graphs']
    check('ONNX contract', set(ex) == {'128', '64'} and all(g['output_shape'] == [1, 300, 6] and g['opset'] == 18 for g in ex.values()),
          {k: g['output_shape'] for k, g in ex.items()})
    oc = receipt('dense-yolo26n-s42', 'onnx-check')
    check('ONNX vs native check ran', 'diff_points' in oc, oc['diff_points'])
    check('seed-43 case has no export', not (results / 'dense-yolo26n-s43' / 'completed' / 'export.json').exists())
    for kd in ('kd-yolo26n-s42', 'kd-yolo11n-s42'):
        cmp = receipt(kd, 'compare')
        check(f'{kd} matched to control', cmp['matching']['initial_student_identical'] and
              cmp['matching']['batch_hash_list_identical'], cmp['matching'])
        kt = receipt(kd, 'train')
        check(f'{kd} KD config', kt['kd_config']['method'] == 'dhkd' and kt['teacher_initial_sha256'] is not None)
    check('study table', (results / 'study-table.csv').exists() and (results / 'study-table.md').exists())
    leftovers = [p for p in results.rglob('*.pt') if p.name not in ('student.pt',)]
    check('no last.pt/best.pt/exported checkpoint copies kept', not leftovers, [str(p) for p in leftovers][:3])
    print(f"\n{len(failures)} failed checks" if failures else '\nALL CHECKS PASSED', flush=True)
    raise SystemExit(1 if failures else 0)


if __name__ == '__main__':
    main()
