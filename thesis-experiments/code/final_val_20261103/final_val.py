"""final-val-20261103: one-shot val2017 'final' evaluation of the frozen COCO shortlist (docs/final-shortlist.md).

Reuses the frozen scorer chain read-only from the study runtime trees (no copies, no edits):
  CPU (OpenVINO): P3 OVPredictor pattern = ov_backend.Runner(xml, 4, hint) + models.preprocess / prediction_rows
                  + paper_diagnostics.coco_accuracy; ISA caps set per arm in a fresh process (P3 edge_modes env).
  GPU (TensorRT): gpu_pipeline_20261022 'optimized' path = fast_pipeline.FastPipeline (batch 1), same scorer.
Per arm, fail closed, in this order:
  1. graph / engine sha256 == arms.json (frozen shortlist);
  2. ISA-cap environment == declared mode; capped arms pass deploy_ov.isa_gate on the compiled graph;
  3. development1000 reproduction: AP / AP-small within 0.05 / 0.10 points of the source-study receipt;
  4. only then val2017 'final' (5,000 images, manifest order, every JPEG sha256-checked) is read and scored ONCE.
A passed final receipt is never recomputed (re-submission skips it). Predictions are stored as gzipped TSV
(image_id, category_id, x, y, w, h, score; bbox as produced, score rounded to 6 decimals).
Modes: check (login node, stdlib only), run --arms (Slurm job), worker --arm (spawned by run), summarize (stdlib).
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent  # <study root>/runtime/final_val_20261103 -> <study root>
CPU_RUNTIME = Path('/home2/faculty/hjaczynski/p3-pipeline-cpu-20261029/runtime')
GPU_RUNTIME = Path('/home2/faculty/hjaczynski/gpu-energy-20261026/runtime')
DATA = Path('/mnt/evafs/faculty/home/hjaczynski/coco-sustained-20261002')
P3_PROTOCOL = CPU_RUNTIME / 'p3_pipeline_cpu_20261029' / 'protocol.json'
CAP_VARS = ('ONEDNN_MAX_CPU_ISA', 'OV_CPU_MAX_ISA', 'DNNL_MAX_CPU_ISA')
DEV_GATE = {'AP': 0.05, 'APsmall': 0.10}  # points
SCORER_FILES = ['small_detectors_20261018/models.py', 'small_detectors_20261018/run.py',
                'small_detectors_20261018/study_common.py', 'paper_diagnostics.py',
                'cpu_runtimes_20261021/ov_backend.py', 'cpu_deploy_v2_20261026/deploy_ov.py',
                'p3_pipeline_cpu_20261029/protocol.json']
GPU_SCORER_FILES = ['small_detectors_20261018/models.py', 'small_detectors_20261018/run.py', 'paper_diagnostics.py',
                    'gpu_pipeline_20261022/fast_pipeline.py']


def read(path):
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(value, f, indent=1, allow_nan=False)
    os.replace(tmp, path)


def sha(path, block=1 << 20):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(block), b''):
            h.update(chunk)
    return h.hexdigest()


def arms_table():
    return read(HERE / 'arms.json')


def arm_by_id(arm_id):
    for a in arms_table()['arms']:
        if a['id'] == arm_id:
            return a
    raise KeyError(arm_id)


def result_dir(arm_id):
    return ROOT / 'results' / arm_id.replace('/', '__')


def files_of(arm):
    if arm['runtime'] == 'openvino':
        return {arm['xml']: arm['xml_sha256'], arm['xml'][:-4] + '.bin': arm['bin_sha256']}
    return {arm['engine']: arm['engine_sha256']}


def scorer_identity(arm):
    base, names = (CPU_RUNTIME, SCORER_FILES) if arm['runtime'] == 'openvino' else (GPU_RUNTIME, GPU_SCORER_FILES)
    return {n: sha(base / n) for n in names}


# ---------------------------------------------------------------- data
def final_rows():
    manifest = read(DATA / 'final-manifest.json')
    report = read(DATA / 'final-images.json')
    if manifest.get('source') != 'val2017' or manifest.get('split') != 'final' or manifest.get('count') != 5000:
        raise ValueError('final manifest is not val2017/final/5000')
    rows = manifest['images']
    ids = [r['id'] for r in rows]
    if len(ids) != 5000 or len(set(ids)) != 5000:
        raise ValueError('final manifest count/duplicates')
    if not report.get('complete') or len(report['images']) != 5000:
        raise ValueError('incomplete final image report')
    records = {r['id']: r for r in report['images']}
    if set(records) != set(ids) or any(records[r['id']]['file_name'] != r['file_name'] for r in rows):
        raise ValueError('final report membership/filenames differ from manifest')
    return rows, records


def iter_final_images(rows, records):
    from PIL import Image
    for row in rows:
        path = DATA / 'final' / row['file_name']
        if sha(path) != records[row['id']]['sha256']:
            raise ValueError(f'final image content changed: {path}')
        with Image.open(path) as im:
            yield row, im.convert('RGB')


def write_predictions(path, predictions):
    with gzip.open(path, 'wt', encoding='utf-8', compresslevel=9) as f:
        for p in predictions:
            x, y, w, h = (float(v) for v in p['bbox'])
            f.write(f"{int(p['image_id'])}\t{int(p['category_id'])}\t{x!r}\t{y!r}\t{w!r}\t{h!r}\t{float(p['score']):.6f}\n")


def gate(reference, metrics, limits):
    d = {k: 100 * (metrics[k] - reference[k]) for k in limits}
    failures = [f'{k} differs by {d[k]:+.3f} points (limit {limits[k]})' for k in limits if abs(d[k]) > limits[k]]
    return {'delta_points': d, 'limits': limits, 'passed': not failures, 'failures': failures}


# ---------------------------------------------------------------- predictors
class OVArm:
    def __init__(self, arm, categories):
        import ov_backend
        self.arm, self.categories = arm, categories
        self.runner = ov_backend.Runner(arm['xml'], arm['threads'], arm['hint'])
        self.evidence, self.layers = self.runner.evidence, self.runner.layers

    def __call__(self, image, image_id):
        from models import preprocess, prediction_rows
        out = self.runner(preprocess(image, self.arm['model'], self.arm['size']))
        return prediction_rows(out, self.arm['model'], self.arm['size'], image, image_id, self.categories)


class TRTArm:
    def __init__(self, arm, categories):
        from fast_pipeline import FastPipeline
        self.arm = arm
        self.fast = FastPipeline(Path(arm['engine']), arm['size'], categories)
        self.evidence, self.layers = None, None
        self.reset()

    def reset(self):
        self.parity = {'images': 0, 'identical_inputs': 0, 'resized_images': 0, 'max_abs_input_difference': 0.0}

    def __call__(self, image, image_id):
        import numpy as np
        from models import preprocess
        fast = self.fast
        height, width = fast.upload(image)
        resized = fast.preprocess_gpu(height, width)
        difference = float(np.abs(fast.input_numpy() - preprocess(image, self.arm['model'], self.arm['size'])).max())
        p = self.parity
        p['images'] += 1
        p['identical_inputs'] += int(difference == 0.0)
        p['resized_images'] += int(resized)
        p['max_abs_input_difference'] = max(p['max_abs_input_difference'], difference)
        fast.infer()
        return fast.rows(fast.detections(fast.download(), width, height), image_id)


# ---------------------------------------------------------------- worker (one arm, one process)
def worker(arm_id):
    arm = arm_by_id(arm_id)
    runtime = CPU_RUNTIME if arm['runtime'] == 'openvino' else GPU_RUNTIME
    for entry in (runtime / 'small_detectors_20261018', runtime, runtime / 'cpu_runtimes_20261021',
                  runtime / 'cpu_deploy_v2_20261026', runtime / 'gpu_pipeline_20261022', runtime / 'conference_2026'):
        if entry.exists() and str(entry) not in sys.path:
            sys.path.insert(0, str(entry))
    out = result_dir(arm_id)
    if (out / 'result.json').exists() and read(out / 'result.json').get('status') == 'passed':
        print('Already passed (final is read once):', arm_id, flush=True)
        return
    out.mkdir(parents=True, exist_ok=True)
    report = {'status': 'running', 'arm': arm, 'started': datetime.now(timezone.utc).isoformat(),
              'job_id': os.environ.get('SLURM_JOB_ID'), 'host': os.uname().nodename}
    write(out / 'status.json', report)
    try:
        import run as base_run
        from paper_diagnostics import coco_accuracy
        # 1. frozen files
        report['file_sha256'] = {p: sha(p) for p in files_of(arm)}
        bad = [p for p, h in files_of(arm).items() if report['file_sha256'][p] != h]
        if bad:
            raise ValueError(f'frozen graph/engine hash differs: {bad}')
        report['scorer_sha256'] = scorer_identity(arm)
        # 2. environment
        report['isa_cap_environment'] = {k: os.environ.get(k) for k in CAP_VARS}
        hw_case = {'target': 'cpu' if arm['runtime'] == 'openvino' else 'gpu'}
        report['hardware'] = base_run.configure_worker(hw_case, arm['threads'])
        cfg = {'data': str(DATA)}
        dev_ann = read(DATA / 'annotations/development.json')
        categories = sorted(r['id'] for r in dev_ann['categories'])
        if arm['runtime'] == 'openvino':
            import deploy_ov
            protocol = read(P3_PROTOCOL)
            mode = arm['isa_mode']
            deploy_ov.check_cap_environment(protocol, mode)
            predictor = OVArm(arm, categories)
            report['openvino'] = predictor.evidence
            rt = predictor.evidence['runtime']
            if arm['precision'] == 'int8' and rt['compute_int8_layers'] == 0:
                raise ValueError('INT8 arm has no INT8 compute layers')
            if arm['precision'] == 'bf16' and rt['compute_bf16_layers'] == 0:
                raise ValueError('BF16 arm has no BF16 compute layers')
            if mode:
                verdict = deploy_ov.isa_gate(predictor.layers, protocol['edge_modes'][mode],
                                             protocol['forbidden_runtime_precisions'], None)
                report['isa_gate'] = verdict
                if not verdict['passed']:
                    raise ValueError(f'ISA-cap gate failed: {verdict["failures"]}')
        else:
            import torch
            if torch.cuda.get_device_name(0) != arm['gpu']:
                raise ValueError(f"GPU {torch.cuda.get_device_name(0)} differs from engine build GPU {arm['gpu']}")
            predictor = TRTArm(arm, categories)
        # 3. development1000 reproduction gate
        t0 = time.time()
        rows, loaded = base_run.images(cfg, 'development', 1000)
        predictions = []
        for row, image in zip(rows, loaded):
            predictions.extend(predictor(image, row['id']))
        del loaded
        dev = coco_accuracy(dev_ann, predictions, [r['id'] for r in rows])
        report['development'] = {'accuracy': dev, 'seconds': time.time() - t0, 'detections': len(predictions),
                                 'gate': gate(arm['dev_accuracy'], dev, DEV_GATE)}
        if arm['runtime'] != 'openvino':
            report['development']['input_parity'] = dict(predictor.parity)
            predictor.reset()
        write(out / 'status.json', report)
        if not report['development']['gate']['passed']:
            raise ValueError(f"development reproduction gate failed: {report['development']['gate']['failures']}")
        del predictions
        # 4. val2017 'final', read once
        final_ann = read(DATA / 'annotations/final.json')
        if sorted(r['id'] for r in final_ann['categories']) != categories:
            raise ValueError('final categories differ from development categories')
        frows, records = final_rows()
        if {r['id'] for r in final_ann['images']} != {r['id'] for r in frows}:
            raise ValueError('final annotation images differ from the manifest')
        t0 = time.time()
        predictions = []
        for i, (row, image) in enumerate(iter_final_images(frows, records), 1):
            predictions.extend(predictor(image, row['id']))
            if i % 1000 == 0:
                print(f'final {arm_id} {i}/5000 {time.time() - t0:.0f}s', flush=True)
        if not predictions:
            raise ValueError('No detections')
        write_predictions(out / 'predictions-final.tsv.gz', predictions)
        metrics = coco_accuracy(final_ann, predictions, [r['id'] for r in frows])
        report['final'] = {'accuracy': metrics, 'seconds': time.time() - t0, 'images': len(frows),
                           'detections': len(predictions),
                           'predictions_sha256': sha(out / 'predictions-final.tsv.gz')}
        if arm['runtime'] != 'openvino':
            report['final']['input_parity'] = dict(predictor.parity)
        report['dev_to_final_points'] = {k: 100 * (metrics[k] - arm['dev_accuracy'][k]) for k in ('AP', 'AP50', 'APsmall')}
        report['status'] = 'passed'
        report['finished'] = datetime.now(timezone.utc).isoformat()
        write(out / 'status.json', report)
        write(out / 'result.json', report)
    except Exception as error:
        report.update(status='failed', error=str(error), traceback=traceback.format_exc())
        write(out / 'status.json', report)
        raise


# ---------------------------------------------------------------- run (inside the Slurm job)
def run(arm_ids):
    protocol = read(P3_PROTOCOL)
    codes = {}
    for arm_id in arm_ids:
        arm = arm_by_id(arm_id)
        threads = str(arm['threads'])
        env = {k: v for k, v in os.environ.items() if k not in CAP_VARS}
        env.update(OMP_NUM_THREADS=threads, MKL_NUM_THREADS=threads, OPENBLAS_NUM_THREADS=threads,
                   NUMEXPR_NUM_THREADS=threads, YOLO_AUTOINSTALL='false', YOLO_OFFLINE='1')
        if arm['runtime'] == 'openvino':
            env['CUDA_VISIBLE_DEVICES'] = ''
            if arm['isa_mode']:
                env.update(protocol['edge_modes'][arm['isa_mode']]['env'])
        log = ROOT / 'logs' / (arm_id.replace('/', '__') + '-' + os.environ.get('SLURM_JOB_ID', 'local') + '.log')
        log.parent.mkdir(exist_ok=True)
        started = time.time()
        with log.open('w', encoding='utf-8') as output:
            code = subprocess.run([sys.executable, '-u', str(Path(__file__).resolve()), '--mode', 'worker', '--arm', arm_id],
                                  env=env, stdout=output, stderr=subprocess.STDOUT).returncode
        codes[arm_id] = code
        print(f"{'PASS' if code == 0 else 'FAILED'} {arm_id} {time.time() - started:.0f}s log: {log}", flush=True)
    return 0 if all(c == 0 for c in codes.values()) else 1


# ---------------------------------------------------------------- check / summarize (stdlib, login node)
def check():
    table = arms_table()
    problems = []
    for arm in table['arms']:
        for p, h in files_of(arm).items():
            if not Path(p).exists():
                problems.append(f"{arm['id']}: missing {p}")
            elif sha(p) != h:
                problems.append(f"{arm['id']}: sha256 differs {p}")
    for name in ('final-manifest.json', 'final-images.json', 'annotations/final.json', 'annotations/development.json'):
        if not (DATA / name).exists():
            problems.append(f'missing {DATA / name}')
    n = sum(1 for _ in (DATA / 'final').iterdir()) if (DATA / 'final').is_dir() else 0
    if n != 5000:
        problems.append(f'final directory has {n} files, expected 5000')
    ids = [a['id'] for a in table['arms']]
    if len(ids) != len(set(ids)):
        problems.append('duplicate arm ids')
    print(f"{len(table['arms'])} arms; final images {n}; problems: {len(problems)}")
    for p in problems:
        print('  ', p)
    return 1 if problems else 0


def summarize():
    rows = []
    for arm in arms_table()['arms']:
        d = result_dir(arm['id'])
        st = read(d / 'status.json') if (d / 'status.json').exists() else {'status': 'not run'}
        f = (st.get('final') or {}).get('accuracy') or {}
        dv = arm['dev_accuracy']
        rows.append({'id': arm['id'], 'group': arm['group'], 'model': arm['model'], 'precision': arm['precision'],
                     'device_mode': arm.get('isa_mode') or ('gpu' if arm['runtime'] == 'tensorrt' else 'none'),
                     'status': st.get('status'), 'job_id': st.get('job_id'),
                     'dev_AP': 100 * dv['AP'], 'dev_AP50': 100 * dv['AP50'], 'dev_APsmall': 100 * dv['APsmall'],
                     'dev_repro_dAP': ((st.get('development') or {}).get('gate') or {}).get('delta_points', {}).get('AP'),
                     'final_AP': 100 * f['AP'] if f else None, 'final_AP50': 100 * f['AP50'] if f else None,
                     'final_APsmall': 100 * f['APsmall'] if f else None,
                     'gap_AP': 100 * (f['AP'] - dv['AP']) if f else None,
                     'gap_AP50': 100 * (f['AP50'] - dv['AP50']) if f else None,
                     'gap_APsmall': 100 * (f['APsmall'] - dv['APsmall']) if f else None,
                     'error': (st.get('error') or '')[:200]})
    write(ROOT / 'results' / 'final-val-summary.json', rows)
    keys = list(rows[0])
    with open(ROOT / 'results' / 'final-val-summary.csv', 'w', encoding='utf-8') as fh:
        fh.write(','.join(keys) + '\n')
        for r in rows:
            fh.write(','.join('' if r[k] is None else (f'{r[k]:.4f}' if isinstance(r[k], float) else str(r[k]).replace(',', ';'))
                              for k in keys) + '\n')
    done = sum(r['status'] == 'passed' for r in rows)
    print(f'{done}/{len(rows)} arms passed')
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', required=True, choices=['check', 'run', 'worker', 'summarize'])
    ap.add_argument('--arms', default='')
    ap.add_argument('--arm', default='')
    a = ap.parse_args()
    if a.mode == 'check':
        sys.exit(check())
    if a.mode == 'summarize':
        sys.exit(summarize())
    if a.mode == 'worker':
        worker(a.arm)
        return
    ids = [x for x in a.arms.split(',') if x]
    if not ids:
        raise SystemExit('--arms required')
    sys.exit(run(ids))


if __name__ == '__main__':
    main()
