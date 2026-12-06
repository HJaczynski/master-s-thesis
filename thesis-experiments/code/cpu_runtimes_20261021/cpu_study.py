"""CPU runtime and precision study for small detectors (cpu-runtimes-20261021).

Matched ONNX Runtime FP32 control versus OpenVINO FP32, BF16 and NNCF INT8 on one CPU
allocation, using the frozen splits, preprocessing, output conversion, COCO scorer and timing
protocol of small_detectors_20261018. Every stage runs in a fresh process and writes a hashed
receipt; failures are preserved and independent arms continue.

Requires a Slurm CPU allocation for every mode except `plan`. No downloads, training or val2017.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import importlib.metadata
import os
from pathlib import Path
import random
import re
import statistics
import subprocess
import sys
import time
import traceback
import uuid

HERE = Path(__file__).resolve().parent
RUNTIME = HERE.parent
BASE = RUNTIME / 'small_detectors_20261018'
for entry in (str(RUNTIME / 'conference_2026'), str(RUNTIME), str(BASE)):
    if entry not in sys.path:
        sys.path.insert(0, entry)
from study_common import read, write, sha, validate_splits, allocation_gate, cpu_signature, ap_gate, decision  # noqa: E402

PROTOCOL = read(HERE / 'protocol.json')
ARMS = PROTOCOL['arms']
GRAPH_STAGE = {'fp32-ir': 'convert', 'int8-head-ir': 'quantize-head', 'int8-all-ir': 'quantize-all'}


# ---------------------------------------------------------------- contracts
def case_by_id(case_id):
    return next(c for c in PROTOCOL['cases'] if c['id'] == case_id)


def case_arms(case):
    return PROTOCOL['case_arms'][case['family']]


def source_root(cfg, case):
    return Path(cfg['source_study_root']) / 'results' / case['source_case']


def require(root, stage):
    value = read(Path(root) / 'completed' / f'{stage}.json')
    if value['status'] != 'passed':
        raise ValueError(f'Failed prerequisite: {stage}')
    for path, expected in value['outputs'].items():
        if sha(path) != expected:
            raise ValueError(f'Changed completed artifact: {path}')
    return value


def passed(root, stage):
    try:
        require(root, stage)
        return True
    except Exception:
        return False


def identity(cfg, case):
    splits = validate_splits(cfg)
    data = Path(cfg['data'])
    src = source_root(cfg, case)
    paths = [Path(read(src / 'completed' / 'export.json')['graph']), src / 'completed' / 'export.json',
             src / 'completed' / f"{case['source_accuracy']}.json",
             Path(cfg['locked_environment']) / 'uv.lock',
             Path(cfg['overlay_environment']) / 'overlay-freeze.txt',
             Path(cfg['overlay_environment']) / 'locked-constraints.txt',
             Path(cfg['nncf_environment']) / 'freeze.txt',
             Path(cfg['calibration_manifest']), Path(cfg['image_report']),
             data / 'training-manifest.json', data / 'development-manifest.json',
             data / 'development-images.json', data / 'annotations/development.json']
    paths += sorted(p for p in RUNTIME.rglob('*')
                    if p.is_file() and p.suffix in ('.py', '.json', '.sh') and '__pycache__' not in p.parts)
    versions = {d.metadata['Name'].lower(): d.version for d in importlib.metadata.distributions()}
    for name, expected in cfg['expected_packages'].items():
        if versions.get(name) != expected:
            raise ValueError(f'Pinned package differs: {name}: {versions.get(name)} != {expected}')
    return {'case': case, 'settings': cfg, 'splits': splits,
            'files': {str(p.resolve()): sha(p) for p in paths}, 'packages': versions,
            'python': sys.version, 'executable': sys.executable}


def stage_sequence(case):
    stages = ['prepare', 'convert', 'calibration']
    if case['family'] == 'yolo':
        stages.append('quantize-head')
    stages.append('quantize-all')
    arms = case_arms(case)
    for threads in (4, 1):
        stages += [f'accuracy.{arm}.{threads}' for arm in arms]
    pairs = [(arm, threads) for arm in arms for threads in PROTOCOL['cpu_threads']]
    for r in range(PROTOCOL['timing_rounds']):
        order = list(pairs)
        random.Random(PROTOCOL['seed'] + r).shuffle(order)
        stages += [f'timing.{arm}.{threads}.{r}' for arm, threads in order]
    return stages


def graph_path(root, arm):
    graph = ARMS[arm]['graph']
    if graph == 'source':
        return Path(require(root, 'prepare')['onnx'])
    return Path(require(root, GRAPH_STAGE[graph])['xml'])


def graph_digest(path):
    path = Path(path)
    if path.suffix == '.xml':
        return {'xml_sha256': sha(path), 'bin_sha256': sha(path.with_suffix('.bin')),
                'bytes': path.stat().st_size + path.with_suffix('.bin').stat().st_size}
    return {'onnx_sha256': sha(path), 'bytes': path.stat().st_size}


# ---------------------------------------------------------------- execution
class Predictor:
    def __init__(self, case, root, arm, threads, categories):
        self.case, self.arm, self.categories = case, arm, categories
        self.path = graph_path(root, arm)
        spec = ARMS[arm]
        self.evidence, self.layers = None, None
        if spec['runtime'] == 'onnxruntime':
            from models import ort_session
            session = ort_session(self.path, threads)
            name = session.get_inputs()[0].name
            self.infer = lambda tensor: session.run(None, {name: tensor})
        else:
            import ov_backend
            runner = ov_backend.Runner(self.path, threads, spec['precision_hint'])
            self.evidence, self.layers = runner.evidence, runner.layers
            self.infer = runner

    def prepare(self, image):
        from models import preprocess
        return preprocess(image, self.case['model'], self.case['size'])

    def rows(self, outputs, image, image_id):
        from models import prediction_rows
        return prediction_rows(outputs, self.case['model'], self.case['size'], image, image_id, self.categories)

    def __call__(self, image, image_id):
        return self.rows(self.infer(self.prepare(image)), image, image_id)


def categories(cfg):
    return sorted(r['id'] for r in read(Path(cfg['data']) / 'annotations/development.json')['categories'])


def stage_prepare(cfg, case, work):
    import shutil
    src = source_root(cfg, case)
    export = require(src, 'export')
    accuracy = require(src, case['source_accuracy'])
    onnx = work / 'source.onnx'
    shutil.copy2(export['graph'], onnx)
    if sha(onnx) != sha(export['graph']):
        raise ValueError('Copied source graph differs')
    return {'onnx': str(onnx), 'source_graph': export['graph'], 'source_graph_sha256': sha(onnx),
            'source_accuracy_stage': case['source_accuracy'], 'source_accuracy': accuracy['accuracy'],
            'source_image_ids': accuracy['image_ids'], 'source_host': accuracy.get('hardware', {}).get('host')}


def head_index(onnx_path):
    import onnx
    graph = onnx.load(str(onnx_path), load_external_data=False).graph
    found = [int(m.group(1)) for n in graph.node for m in [re.search(r'/model\.(\d+)/', n.name)] if m]
    if not found:
        raise ValueError('No /model.<k>/ node names found for the YOLO head scope')
    return max(found)


def stage_convert(root, work):
    import ov_backend
    onnx = Path(require(root, 'prepare')['onnx'])
    return ov_backend.convert(onnx, work / 'fp32.xml')


def stage_calibration(cfg, case, work):
    import numpy as np
    import run as base_run
    from models import preprocess
    items, loaded = base_run.images(cfg, 'calibration', PROTOCOL['calibration_images'])
    tensors = np.concatenate([preprocess(im, case['model'], case['size']) for im in loaded], axis=0)
    if tensors.dtype != np.float32:
        raise ValueError('Preprocessing did not return float32')
    encoded = np.rint(tensors * 255.).clip(0, 255).astype(np.uint8)
    if np.array_equal(encoded.astype(np.float32) / 255., tensors):
        path, encoding = work / 'calibration-u8.npy', 'uint8/255'
        np.save(path, encoded)
    else:
        path, encoding = work / 'calibration-f32.npy', 'float32'
        np.save(path, tensors)
    return {'tensors': str(path), 'encoding': encoding, 'shape': list(tensors.shape),
            'tensors_sha256': sha(path), 'calibration_ids': [r['id'] for r in items]}


def stage_quantize(cfg, case, root, work, mode):
    import json
    import ov_backend
    calibration = require(root, 'calibration')
    fp32 = require(root, 'convert')['xml']
    command = [cfg['nncf_python'], str(HERE / 'quantize_nncf.py'), '--xml', fp32,
               '--calibration', calibration['tensors'], '--encoding', calibration['encoding'],
               '--calibration-sha256', calibration['tensors_sha256'], '--output', str(work / 'int8.xml'),
               '--mode', mode, '--subset-size', str(PROTOCOL['nncf']['subset_size']),
               '--receipt', str(work / 'nncf.json'), '--expected', json.dumps(cfg['expected_nncf_packages'])]
    if mode == 'head':
        command += ['--head-index', str(head_index(require(root, 'prepare')['onnx']))]
    result = subprocess.run(command, capture_output=True, text=True)
    (work / 'nncf.log').write_text(result.stdout + '\n--- stderr ---\n' + result.stderr, encoding='utf-8')
    if result.returncode != 0:
        raise RuntimeError(f'NNCF quantisation failed ({result.returncode}): {result.stderr[-2000:]}')
    receipt = read(work / 'nncf.json')
    _, evidence, layers = ov_backend.compile_cpu(work / 'int8.xml', 4, 'f32')
    write(work / 'runtime-layers-f32-4.json', layers)
    if evidence['runtime']['compute_int8_layers'] == 0:
        raise ValueError('No INT8 compute layers in the compiled runtime graph')
    return {'xml': str(work / 'int8.xml'), 'nncf': receipt, 'runtime_evidence_f32_4': evidence,
            'bytes': ov_backend.ir_bytes(work / 'int8.xml')}


def stage_accuracy(cfg, case, root, work, arm, threads):
    import run as base_run
    from paper_diagnostics import coco_accuracy
    annotations = read(Path(cfg['data']) / 'annotations/development.json')
    predictor = Predictor(case, root, arm, threads, categories(cfg))
    rows, loaded = base_run.images(cfg, 'development', PROTOCOL['accuracy_images'])
    predictions = []
    for i, (row, image) in enumerate(zip(rows, loaded), 1):
        predictions.extend(predictor(image, row['id']))
        if i % 200 == 0:
            print(f'Accuracy {arm} {threads}t {i}/{len(rows)}', flush=True)
    if not predictions:
        raise ValueError('No detections')
    write(work / 'predictions.json', predictions)
    if predictor.layers is not None:
        write(work / 'runtime-layers.json', predictor.layers)
    metrics = coco_accuracy(annotations, predictions, [r['id'] for r in rows])
    value = {'accuracy': metrics, 'image_ids': [r['id'] for r in rows], 'graph': str(predictor.path),
             **graph_digest(predictor.path), 'openvino': predictor.evidence}
    if arm == 'ort-fp32':
        source = require(root, 'prepare')
        if source['source_image_ids'] != value['image_ids']:
            raise ValueError('Development image order differs from the source study')
        value['reproduction_gate'] = 'source study ORT FP32 accuracy'
        ap_gate(source['source_accuracy'], metrics, PROTOCOL['reproduction_max_ap_difference_points'],
                PROTOCOL['reproduction_max_apsmall_difference_points'])
    elif arm == 'ov-fp32':
        reference = require(root, f'accuracy.ort-fp32.{threads}')['accuracy']
        value['runtime_gate'] = 'ov-fp32 versus ort-fp32 at the same thread count'
        ap_gate(reference, metrics, PROTOCOL['runtime_max_ap_difference_points'],
                PROTOCOL['runtime_max_apsmall_difference_points'])
    return value


def stage_timing(cfg, case, root, work, arm, threads, round_index):
    import numpy as np
    import run as base_run
    measured = require(root, f'accuracy.{arm}.{threads}')
    reference = require(root, f'accuracy.ort-fp32.{threads}')
    if ARMS[arm]['runtime'] == 'openvino':
        require(root, 'accuracy.ov-fp32.4')
    loss = 100 * (reference['accuracy']['AP'] - measured['accuracy']['AP'])
    if loss > PROTOCOL['timing_max_ap_loss_points']:
        raise ValueError('Accuracy loss exceeds declared timing gate; retain AP but do not present speed as useful')
    predictor = Predictor(case, root, arm, threads, categories(cfg))
    rows, loaded = base_run.images(cfg, 'development', PROTOCOL['timing_images'])
    for i in range(PROTOCOL['warmup']):
        predictor(loaded[i], rows[i]['id'])
    clock = time.perf_counter_ns
    e2e = []
    for rep in range(PROTOCOL['timing_passes']):
        for row, image in zip(rows, loaded):
            t0 = clock()
            tensor = predictor.prepare(image)
            t1 = clock()
            outputs = predictor.infer(tensor)
            t2 = clock()
            predictor.rows(outputs, image, row['id'])
            t3 = clock()
            e2e.append(dict(repeat=rep, image_id=row['id'], ms=(t3 - t0) / 1e6, preprocess_ms=(t1 - t0) / 1e6,
                            network_ms=(t2 - t1) / 1e6, postprocess_ms=(t3 - t2) / 1e6))
    prepared = [predictor.prepare(im) for im in loaded]
    for tensor in prepared[:PROTOCOL['warmup']]:
        predictor.infer(tensor)
    direct = []
    for rep in range(PROTOCOL['timing_passes']):
        for row, tensor in zip(rows, prepared):
            t0 = clock()
            outputs = predictor.infer(tensor)
            elapsed = (clock() - t0) / 1e6
            if not all(np.isfinite(v).all() for v in outputs if np.issubdtype(np.asarray(v).dtype, np.floating)):
                raise ValueError('Nonfinite direct output')
            direct.append(dict(repeat=rep, image_id=row['id'], ms=elapsed))
    write(work / 'timings.json', dict(end_to_end=e2e, direct=direct))
    import resource

    def med(key):
        return statistics.median(r[key] for r in e2e)
    return {'image_ids': [r['id'] for r in rows], 'round': round_index, 'graph': str(predictor.path),
            **graph_digest(predictor.path), 'openvino': predictor.evidence,
            'median_ms': med('ms'), 'p95_ms': float(np.percentile([r['ms'] for r in e2e], 95)),
            'median_preprocess_ms': med('preprocess_ms'), 'median_network_ms': med('network_ms'),
            'median_postprocess_ms': med('postprocess_ms'),
            'direct_median_ms': statistics.median(r['ms'] for r in direct),
            'process_peak_rss_KiB': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            'memory_scope': 'process lifetime high-water RSS including decoded images; not isolated inference memory'}


def worker(cfg, case, root, stage):
    import run as base_run
    allocation_gate(case['target'])
    if identity(cfg, case) != read(root / 'identity.json'):
        raise ValueError('Inputs, runtime or settings changed')
    if (root / 'completed' / f'{stage}.json').exists():
        require(root, stage)
        print('Already passed:', stage, flush=True)
        return
    pieces = stage.split('.')
    threads = int(pieces[2]) if pieces[0] in ('accuracy', 'timing') else 4
    work = root / 'attempts' / stage / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-' + uuid.uuid4().hex[:8])
    work.mkdir(parents=True, exist_ok=False)
    report = {'status': 'running', 'stage': stage, 'work': str(work)}
    write(work / 'status.json', report)
    try:
        report['hardware'] = base_run.configure_worker(case, threads)
        if stage == 'prepare':
            value = stage_prepare(cfg, case, work)
        elif stage == 'convert':
            value = stage_convert(root, work)
        elif stage == 'calibration':
            value = stage_calibration(cfg, case, work)
        elif stage in ('quantize-head', 'quantize-all'):
            value = stage_quantize(cfg, case, root, work, stage.split('-')[1])
        elif pieces[0] == 'accuracy':
            value = stage_accuracy(cfg, case, root, work, pieces[1], threads)
        elif pieces[0] == 'timing':
            value = stage_timing(cfg, case, root, work, pieces[1], threads, int(pieces[3]))
        else:
            raise ValueError('Unknown stage')
        report.update(value, status='passed')
        report['outputs'] = {str(p): sha(p) for p in work.rglob('*') if p.is_file() and p.name != 'status.json'}
        write(work / 'status.json', report)
        write(root / 'completed' / f'{stage}.json', report)
    except Exception as error:
        report.update(status='failed', error=str(error), traceback=traceback.format_exc())
        write(work / 'status.json', report)
        raise


# ---------------------------------------------------------------- summaries
def summarize(cfg, case, root):
    results = []
    arms = case_arms(case)
    for threads in PROTOCOL['cpu_threads']:
        for arm in arms:
            row = dict(arm=arm, threads=threads, runtime=ARMS[arm]['runtime'], hint=ARMS[arm]['precision_hint'],
                       status='incomplete')
            try:
                acc = require(root, f'accuracy.{arm}.{threads}')
                row['accuracy'] = acc['accuracy']
                row['bytes'] = acc['bytes']
                if acc.get('openvino'):
                    row['runtime_evidence'] = acc['openvino']['runtime']
                    row['compiled'] = acc['openvino']['compiled']
                workers = [require(root, f'timing.{arm}.{threads}.{i}') for i in range(PROTOCOL['timing_rounds'])]
                if any(w['image_ids'] != acc['image_ids'][:PROTOCOL['timing_images']] for w in workers):
                    raise ValueError('Worker image order differs')
                digest = [k for k in ('onnx_sha256', 'xml_sha256', 'bin_sha256') if k in acc]
                if any(w.get(k) != acc[k] for w in workers for k in digest):
                    raise ValueError('Accuracy/timing graphs differ')
                signatures = [cpu_signature(w['hardware']) for w in workers]
                if any(s != signatures[0] for s in signatures):
                    raise ValueError('CPU host/model/ISA differs between rounds')
                pick = lambda key: statistics.median(w[key] for w in workers)  # noqa: E731
                row.update(status='passed', median_ms=pick('median_ms'), median_round_p95_ms=pick('p95_ms'),
                           round_medians_ms=[w['median_ms'] for w in workers], direct_median_ms=pick('direct_median_ms'),
                           median_preprocess_ms=pick('median_preprocess_ms'), median_network_ms=pick('median_network_ms'),
                           median_postprocess_ms=pick('median_postprocess_ms'), hardware=workers[0]['hardware'])
            except Exception as error:
                row['reason'] = str(error)
            results.append(row)
    for row in results:
        for reference_arm in ('ort-fp32', 'ov-fp32'):
            ref = next((r for r in results if r['arm'] == reference_arm and r['threads'] == row['threads']
                        and r['status'] == 'passed'), None)
            if ref and row['status'] == 'passed' and row is not ref:
                row['comparison_to_' + reference_arm] = decision(ref, row)
    summary = {'status': 'passed' if all(r['status'] == 'passed' for r in results) else 'partial',
               'case': case, 'results': results, 'AP_units': 'accuracy 0-1; deltas in AP points',
               'timing_scope': PROTOCOL['timing_scope'], 'direct_scope': PROTOCOL['direct_timing_scope'],
               'selection': 'Exploratory development comparison; no final val2017, no training, no guaranteed positive result'}
    write(root / 'summary.json', summary)
    return summary


def study_table(cfg):
    lines = ['| Case | Arm | Threads | Status | AP | AP-small | E2E ms | Pre ms | Net ms | Post ms | Direct ms | INT8/BF16/AMX compute layers | vs ORT FP32 |',
             '|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---|']
    for case in PROTOCOL['cases']:
        path = Path(cfg['study_root']) / 'results' / case['id'] / 'summary.json'
        if not path.exists():
            lines.append(f"| {case['id']} | - | - | not run | | | | | | | | | |")
            continue
        for r in read(path)['results']:
            acc = r.get('accuracy') or {}
            ev = r.get('runtime_evidence') or {}
            cmp_ = r.get('comparison_to_ort-fp32') or {}
            fmt = lambda v, s=2: '' if v is None else f'{v:.{s}f}'  # noqa: E731
            layers = f"{ev.get('compute_int8_layers')}/{ev.get('compute_bf16_layers')}/{ev.get('compute_amx_primitives')} of {ev.get('compute_layers')}" if ev else ''
            verdict = '' if not cmp_ else f"{cmp_['latency_ratio']:.3f}x, {cmp_['delta_AP_points']:+.2f} AP" + (' (meets target)' if cmp_['meets_practical_speed_target'] else '')
            lines.append(f"| {case['id']} | {r['arm']} | {r['threads']} | {r['status']} | "
                         f"{fmt(acc.get('AP') and 100 * acc['AP'])} | {fmt(acc.get('APsmall') and 100 * acc['APsmall'])} | "
                         f"{fmt(r.get('median_ms'), 3)} | {fmt(r.get('median_preprocess_ms'), 3)} | {fmt(r.get('median_network_ms'), 3)} | "
                         f"{fmt(r.get('median_postprocess_ms'), 3)} | {fmt(r.get('direct_median_ms'), 3)} | {layers} | {verdict} |")
    text = '# cpu-runtimes-20261021 development results\n\nAP on train2017 development1000; timing on its first 128 images, median of five round medians.\n\n' + '\n'.join(lines) + '\n'
    out = Path(cfg['study_root']) / 'results' / 'study-summary.md'
    out.write_text(text, encoding='utf-8')
    return out


# ---------------------------------------------------------------- orchestration
def suite(cfg, case, settings_path):
    allocation_gate(case['target'])
    root = Path(cfg['study_root']) / 'results' / case['id']
    root.mkdir(parents=True, exist_ok=True)
    frozen = identity(cfg, case)
    if (root / 'identity.json').exists():
        if read(root / 'identity.json') != frozen:
            raise ValueError('Case identity changed; use a new study root')
    else:
        write(root / 'identity.json', frozen)
    descriptor = os.open(root / 'running.lock', os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.write(descriptor, str(os.getpid()).encode())
    os.close(descriptor)
    try:
        for stage in stage_sequence(case):
            pieces = stage.split('.')
            threads = pieces[2] if pieces[0] in ('accuracy', 'timing') else '4'
            env = dict(os.environ, OMP_NUM_THREADS=threads, MKL_NUM_THREADS=threads, OPENBLAS_NUM_THREADS=threads,
                       NUMEXPR_NUM_THREADS=threads, YOLO_AUTOINSTALL='false', CUDA_VISIBLE_DEVICES='')
            command = [sys.executable, '-u', str(Path(__file__).resolve()), '--settings', str(settings_path),
                       '--case', case['id'], '--mode', 'worker', '--stage', stage]
            log = root / 'logs' / (stage + '-' + uuid.uuid4().hex[:8] + '.log')
            log.parent.mkdir(exist_ok=True)
            started = time.time()
            with log.open('w', encoding='utf-8') as output:
                code = subprocess.run(command, env=env, stdout=output, stderr=subprocess.STDOUT).returncode
            print(f"{'PASS' if code == 0 else 'FAILED'} {case['id']} {stage} {time.time() - started:.0f}s log: {log}", flush=True)
        return summarize(cfg, case, root)
    finally:
        (root / 'running.lock').unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--settings', type=Path, required=True)
    parser.add_argument('--case', choices=[c['id'] for c in PROTOCOL['cases']])
    parser.add_argument('--mode', choices=['all', 'suite', 'worker', 'summarize', 'plan'], default='all')
    parser.add_argument('--stage')
    args = parser.parse_args()
    cfg = read(args.settings)
    if args.mode == 'plan':
        for case in PROTOCOL['cases']:
            print(case['id'], len(stage_sequence(case)), 'stages')
        return
    if args.mode == 'all':
        statuses = {}
        for case in PROTOCOL['cases']:
            try:
                statuses[case['id']] = suite(cfg, case, args.settings.resolve())['status']
            except Exception as error:
                statuses[case['id']] = f'error: {error}'
                traceback.print_exc()
            print('CASE', case['id'], statuses[case['id']], flush=True)
            study_table(cfg)
        write(Path(cfg['study_root']) / 'results' / 'study-status.json', statuses)
        print('STUDY', statuses, flush=True)
        return
    case = case_by_id(args.case)
    root = Path(cfg['study_root']) / 'results' / case['id']
    if args.mode == 'suite':
        print(suite(cfg, case, args.settings.resolve())['status'])
    elif args.mode == 'summarize':
        print(summarize(cfg, case, root)['status'])
        study_table(cfg)
    else:
        if args.stage not in stage_sequence(case):
            parser.error('Stage does not belong to selected case')
        worker(cfg, case, root, args.stage)


if __name__ == '__main__':
    main()
