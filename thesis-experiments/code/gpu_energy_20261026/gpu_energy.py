"""GPU energy / throughput study (gpu-energy-20261026).

For YOLO26n, YOLO11n, YOLO26s and YOLO11s at 640 on one RTX PRO 6000 (Eden stud-3 by default):
  1. TensorRT FP32/FP16/INT8 batch-1 engines rebuilt on the measurement node with the frozen build
     functions of small-detectors-20261018 from its frozen ONNX/Q-DQ graphs (YOLO11s: graphs produced
     in-study by small_detectors_20261018 run.worker), parity-gated on development1000;
  2. batch-1 optimised-pipeline and engine-only latency with gpu_pipeline_20261022.stage_timing
     (unchanged), checked against gpu-pipeline-20261022;
  3. static batch 8/16 FP16/INT8 engines (batched export, INT8 Q/DQ transplanted from batch 1);
  4. NVML energy per image for engine-only and optimised-pipeline arms (>= 20 s windows, 10 ms power
     sampling in a separate process, idle baselines in the same job, co-tenant checks);
  5. optional CUDA Graphs for the batch-1 engine call (bit-exact output gate).
One fresh process per stage, hashed receipts in results/<case>/completed/<stage>.json, fail-closed gates.
Modes: plan / check (stdlib, login-node safe) | all / suite / worker (Slurm GPU allocation) | summarize (stdlib).
No training, no downloads, no val2017.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import random
import shutil
import statistics
import subprocess
import sys
import time
import traceback
from types import SimpleNamespace
import uuid

HERE = Path(__file__).resolve().parent
RUNTIME = HERE.parent
BASE = RUNTIME / 'small_detectors_20261018'
PIPELINE = RUNTIME / 'gpu_pipeline_20261022'
for entry in (str(RUNTIME / 'conference_2026'), str(RUNTIME), str(BASE), str(PIPELINE), str(HERE)):
    if entry not in sys.path:
        sys.path.insert(0, entry)
from study_common import read, write, sha, validate_splits, allocation_gate, ap_gate  # noqa: E402

PROTOCOL = read(HERE / 'protocol.json')
ENERGY = PROTOCOL['energy']
REQUIRED_RUNTIME = ['small_detectors_20261018/run.py', 'small_detectors_20261018/models.py',
                    'small_detectors_20261018/study_common.py', 'small_detectors_20261018/protocol.json',
                    'conference_2026/zip_images.py', 'gpu_pipeline_20261022/gpu_pipeline.py',
                    'gpu_pipeline_20261022/fast_pipeline.py', 'gpu_pipeline_20261022/protocol.json',
                    'compare_trt_streams.py', 'int8_quantization.py', 'cross_family_device_latency.py',
                    'run_baselines.py', 'run_tensorrt.py', 'test_trt_simplified.py', 'paper_diagnostics.py']


# ---------------------------------------------------------------- layout
def case_by_id(case_id):
    return next(c for c in PROTOCOL['cases'] if c['id'] == case_id)


def case_root(cfg, case):
    return Path(cfg['study_root']) / 'results' / case['id']


def source_root(cfg, case):
    base = cfg['source_study_root'] if case['source'] == 'frozen' else cfg['study_root']
    return Path(base) / 'results' / case['source_case']


def source_case(case):
    """Case dict in small_detectors_20261018 format (used by its run.worker for in-study sources)."""
    return {'id': case['source_case'], 'model': case['model'], 'target': 'gpu', 'size': case['size']}


def model_case(case):
    return {'id': case['id'], 'model': case['model'], 'target': 'gpu', 'size': case['size']}


def require(root, stage):
    value = read(Path(root) / 'completed' / f'{stage}.json')
    if value['status'] != 'passed':
        raise ValueError(f'Failed prerequisite: {stage}')
    for path, expected in value['outputs'].items():
        if sha(path) != expected:
            raise ValueError(f'Changed completed artifact: {path}')
    return value


def arms(case):
    """(mode, batch, precision) energy arms."""
    out = []
    for precision in PROTOCOL['precisions']:
        for batch in PROTOCOL['batches'][precision]:
            out += [('engine', batch, precision), ('pipeline', batch, precision)]
    return out


def stage_sequence(case):
    stages = []
    if case['source'] == 'in-study':
        stages += [f'source.{s}' for s in PROTOCOL['source_stages_in_study']]
    stages.append('prepare')
    big = sorted({b for p in PROTOCOL['precisions'] for b in PROTOCOL['batches'][p] if b > 1})
    stages += [f'export.b{b}' for b in big]
    if any(b > 1 for b in PROTOCOL['batches']['int8']):
        stages += [f'quantize.b{b}' for b in big if b in PROTOCOL['batches']['int8']]
    for batch in [1] + big:
        stages += [f'build.b{batch}.{p}' for p in PROTOCOL['precisions'] if batch in PROTOCOL['batches'][p]]
    stages += [f'accuracy.reference.{p}' for p in PROTOCOL['precisions']]
    stages += [f'accuracy.optimized.{p}' for p in PROTOCOL['precisions']]
    for batch in big:
        stages += [f'accuracy.b{batch}.{p}' for p in PROTOCOL['precisions'] if batch in PROTOCOL['batches'][p]]
    for r in range(PROTOCOL['timing_rounds']):
        order = list(PROTOCOL['precisions'])
        random.Random(PROTOCOL['seed'] + r).shuffle(order)
        stages += [f'timing.optimized.{p}.{r}' for p in order]
    for r in range(PROTOCOL['graph_rounds']):
        order = list(PROTOCOL['precisions'])
        random.Random(PROTOCOL['seed'] + 100 + r).shuffle(order)
        stages += [f'graph.{p}.{r}' for p in order]
    for r in range(PROTOCOL['energy_rounds']):
        stages.append(f'energy.idle.{r}')
        order = arms(case)
        random.Random(PROTOCOL['seed'] + 200 + r).shuffle(order)
        stages += [f'energy.{mode}.b{batch}.{p}.{r}' for mode, batch, p in order]
    stages.append(f"energy.idle.{PROTOCOL['energy_rounds']}")
    return stages


def estimate_minutes(case):
    """Rough wall-time estimate (minutes) per stage family; used by `plan` and the README."""
    cost = {'source.export': 2, 'source.accuracy-native-4': 3, 'source.accuracy-onnx-4': 4, 'source.quantize': 20,
            'prepare': 0.5, 'export': 1.5, 'quantize': 1.5, 'build': 3, 'accuracy': 1.5, 'timing': 0.6, 'graph': 0.8,
            'energy': ENERGY['warmup_s'] / 60 + ENERGY['duration_s'] / 60 + 0.4}
    total = 0.0
    for stage in stage_sequence(case):
        key = stage if stage.startswith('source.') or stage == 'prepare' else stage.split('.')[0]
        if stage.startswith('energy.idle'):
            total += (ENERGY['idle_settle_s'] + ENERGY['idle_duration_s']) / 60 + 0.3
        else:
            total += cost[key]
    return total


# ---------------------------------------------------------------- inputs
def weights_path(cfg, model):
    return Path(cfg['study_root']) / 'weights' / f'{model}.pt'


def prepare_weights(cfg):
    """Stdlib-only: copy NEW weights (yolo11s) into <study_root>/weights with the P2 fetch receipt's sha256."""
    done = {}
    for model, spec in cfg.get('new_weights', {}).items():
        receipt = read(spec['receipt'])
        source, target = Path(spec['source']), weights_path(cfg, model)
        if receipt.get('name') != model or not str(receipt.get('url', '')).startswith(
                'https://github.com/ultralytics/assets/releases/download/'):
            raise ValueError(f'{model}: receipt is not an official Ultralytics release receipt')
        if sha(source) != receipt['sha256']:
            raise ValueError(f'{model}: source checkpoint sha256 differs from its fetch receipt')
        if target.exists():
            if sha(target) != receipt['sha256']:
                raise ValueError(f'{model}: existing study copy differs from the receipt (frozen input changed)')
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            part = target.with_suffix('.pt.part')
            shutil.copy2(source, part)
            if sha(part) != receipt['sha256']:
                part.unlink()
                raise ValueError(f'{model}: copy sha256 mismatch')
            part.replace(target)
        record = target.with_name(f'{model}-receipt.json')
        value = {'model': model, 'path': str(target), 'sha256': receipt['sha256'], 'source': str(source),
                 'fetch_receipt': spec['receipt'], 'fetch_receipt_sha256': sha(spec['receipt']), 'url': receipt['url']}
        if record.exists() and read(record) != value:
            raise ValueError(f'{model}: weights receipt changed')
        write(record, value)
        done[model] = value
    return done


def frozen_source_files(cfg, case):
    src = source_root(cfg, case)
    paths = []
    for stage in ['export', 'quantize', 'accuracy-native-4'] + [f'accuracy-{p}-4' for p in PROTOCOL['precisions']] + \
            [f'build-{p}' for p in PROTOCOL['precisions']]:
        paths.append(src / 'completed' / f'{stage}.json')
    export, quant = read(paths[0]), read(paths[1])
    paths += [Path(export['graph']), Path(quant['graph'])]
    return paths


def reproduction_summary(cfg, case):
    if not case.get('reproduction_case'):
        return None
    return Path(cfg['reproduction_study_root']) / 'results' / case['reproduction_case'] / 'summary.json'


def identity(cfg, case):
    splits = validate_splits(cfg)
    data = Path(cfg['data'])
    paths = [Path(cfg['environment']) / 'uv.lock', data / 'training-manifest.json', data / 'development-manifest.json',
             data / 'development-images.json', data / 'annotations/development.json', Path(cfg['calibration_manifest']),
             Path(cfg['image_report'])]
    if case['source'] == 'frozen':
        paths += frozen_source_files(cfg, case)
    else:
        paths += [weights_path(cfg, case['model']), Path(cfg['new_weights'][case['model']]['receipt'])]
    if reproduction_summary(cfg, case):
        paths.append(reproduction_summary(cfg, case))
    paths += sorted(p for p in RUNTIME.rglob('*')
                    if p.is_file() and p.suffix in ('.py', '.json', '.sh') and '__pycache__' not in p.parts)
    versions = {d.metadata['Name'].lower(): d.version for d in importlib.metadata.distributions()}
    for name, expected in cfg['expected_packages'].items():
        if versions.get(name) != expected:
            raise ValueError(f'Pinned package differs: {name}: {versions.get(name)} != {expected}')
    return {'case': case, 'settings': cfg, 'splits': splits, 'protocol': PROTOCOL,
            'files': {str(p.resolve()): sha(p) for p in paths}, 'packages': versions,
            'python': sys.version, 'executable': sys.executable}


def categories(cfg):
    return sorted(r['id'] for r in read(Path(cfg['data']) / 'annotations/development.json')['categories'])


def engine_of(root, batch, precision):
    return Path(require(root, f'build.b{batch}.{precision}')['engine'])


def check_gpu(root, batch, precision, hardware):
    built = require(root, f'build.b{batch}.{precision}')['gpu']
    if built != hardware.get('gpu'):
        raise ValueError(f'Engine build GPU {built} differs from execution GPU {hardware.get("gpu")}')


def calibration_tensors(cfg, case, count):
    """Letterboxed calibration500 images (labels never read) for ORT graph checks."""
    import run as base_run
    from models import preprocess
    _, loaded = base_run.images(cfg, 'calibration', count)
    return [preprocess(im, case['model'], case['size']) for im in loaded]


# ---------------------------------------------------------------- preparation and builds
def stage_prepare(cfg, case, root, work):
    src = source_root(cfg, case)
    export, quant = require(src, 'export'), require(src, 'quantize')
    graphs = {}
    for key, source in (('float', Path(export['graph'])), ('int8', Path(quant['graph']))):
        target = work / f'{key}-b1.onnx'
        shutil.copy2(source, target)
        if sha(target) != sha(source) or export['outputs'].get(str(source), quant['outputs'].get(str(source))) != sha(target):
            raise ValueError(f'Copied {key} graph differs from the source receipt')
        graphs[key] = str(target)
    scheme = Path(quant['graph']).with_name('quantization.json')
    if scheme.exists():
        shutil.copy2(scheme, work / 'int8-b1-quantization.json')
    checkpoints = [p for p in export['outputs'] if Path(p).name == f"{case['model']}.pt"]
    if len(checkpoints) != 1:
        raise ValueError('Expected exactly one checkpoint copy in the source export stage')
    checkpoint = work / f"{case['model']}.pt"
    shutil.copy2(checkpoints[0], checkpoint)
    if sha(checkpoint) != export['outputs'][checkpoints[0]]:
        raise ValueError('Checkpoint copy differs from the source export receipt')
    value = {'graphs': graphs, 'checkpoint': str(checkpoint), 'checkpoint_sha256': sha(checkpoint),
             'source_root': str(src), 'source_kind': case['source']}
    if case['source'] == 'frozen':
        value['source_accuracy'] = {p: require(src, f'accuracy-{p}-4')['accuracy'] for p in PROTOCOL['precisions']}
        builds = {}
        for p in PROTOCOL['precisions']:
            receipt = require(src, f'build-{p}')
            info = Path(receipt['engine']).with_name('build.json')
            builds[p] = {'gpu': receipt['hardware'].get('gpu'), 'host': receipt['hardware'].get('host'),
                         'tensorrt': read(info).get('tensorrt') if info.exists() else None,
                         'engine_sha256': sha(receipt['engine'])}
        value['source_builds'] = builds
    value['native_accuracy'] = require(src, 'accuracy-native-4')['accuracy']
    if case['source'] == 'in-study':
        value['onnx_accuracy'] = require(src, 'accuracy-onnx-4')['accuracy']
    summary = reproduction_summary(cfg, case)
    if summary:
        rows = read(summary)['results']
        value['reproduction'] = {r['precision']: {'median_ms': r['median_ms'], 'direct_median_ms': r['direct_median_ms'],
                                                  'host': r['hardware'].get('host'), 'gpu': r['hardware'].get('gpu')}
                                 for r in rows if r['pipeline'] == 'optimized' and r['status'] == 'passed'}
        value['reproduction_summary_sha256'] = sha(summary)
    return value


def stage_export(cfg, case, root, work, batch):
    from batch_engines import export_batched, ort_equivalence
    prep = require(root, 'prepare')
    value = export_batched(case, prep['checkpoint'], work, batch)
    tensors = calibration_tensors(cfg, case, batch)
    value['ort_check'] = ort_equivalence(prep['graphs']['float'], value['graph'], tensors,
                                         PROTOCOL['ort_float_batch_min_fraction'], threads=4)
    value['ort_check_images'] = 'first B calibration500 images (no labels read)'
    return value


def stage_quantize(cfg, case, root, work, batch):
    import onnx
    from batch_engines import transplant_qdq, self_transplant_check, ort_equivalence
    prep = require(root, 'prepare')
    floatb = require(root, f'export.b{batch}')['graph']
    tensors = calibration_tensors(cfg, case, batch)
    self_check = self_transplant_check(prep['graphs']['float'], prep['graphs']['int8'], tensors[:2])
    model, report = transplant_qdq(onnx.load(prep['graphs']['float']), onnx.load(prep['graphs']['int8']), onnx.load(floatb))
    path = work / 'quantized.onnx'
    onnx.save(model, str(path))
    diagnostic = ort_equivalence(prep['graphs']['int8'], path, tensors, None, threads=4, gate=False, iou=0.9, score_tol=0.02)
    return {'graph': str(path), 'transplant': report, 'self_transplant_check': self_check,
            'ort_diagnostic_not_gated': diagnostic, 'source_qdq_sha256': sha(prep['graphs']['int8']),
            'batch_float_sha256': sha(floatb)}


def stage_build(cfg, case, root, work, batch, precision):
    import tensorrt
    if not tensorrt.__version__.startswith(cfg['expected_tensorrt_prefix']):
        raise ValueError(f"TensorRT {tensorrt.__version__} does not match {cfg['expected_tensorrt_prefix']}")
    prep = require(root, 'prepare')
    if batch == 1:
        source = Path(prep['graphs']['int8' if precision == 'int8' else 'float'])
    else:
        source = Path(require(root, f'quantize.b{batch}' if precision == 'int8' else f'export.b{batch}')['graph'])
    out = work / 'engine'
    if precision == 'int8':
        from int8_quantization import build_qdq
        build_qdq(source, out)
        evidence = read(out / 'precision-evidence.json')
        int8_layers = len(evidence['int8_compute_layer_candidates'])
    else:
        from compare_trt_streams import build
        build(SimpleNamespace(onnx=source, output=out, precision=int(precision[2:]), mode='default'))
        int8_layers = None
    info = read(out / 'build.json')
    engine = out / 'yolo26s.engine'
    io = info['io']
    inputs = [t for t in io if len(t['shape']) == 4]
    if len(inputs) != 1 or inputs[0]['shape'] != [batch, 3, case['size'], case['size']]:
        raise ValueError(f'Engine input shape differs from batch {batch}: {io}')
    return {'engine': str(engine), 'engine_sha256': sha(engine), 'batch': batch, 'precision': precision,
            'tensorrt': info['tensorrt'], 'gpu': info['gpu'], 'io': io, 'source_graph': str(source),
            'source_graph_sha256': sha(source), 'int8_compute_layer_candidates': int8_layers,
            'build_recipe': PROTOCOL['engine_build']['int8' if precision == 'int8' else 'fp32/fp16'],
            'note': 'Engine filename is the legacy container name used by the frozen build functions'}


# ---------------------------------------------------------------- accuracy
def score(cfg, predictions, rows):
    from paper_diagnostics import coco_accuracy
    annotations = read(Path(cfg['data']) / 'annotations/development.json')
    if not predictions:
        raise ValueError('No detections')
    return coco_accuracy(annotations, predictions, [r['id'] for r in rows])


def stage_accuracy_reference(cfg, case, root, work, precision):
    import run as base_run
    from models import Predictor
    path = engine_of(root, 1, precision)
    rows, loaded = base_run.images(cfg, 'development', PROTOCOL['accuracy_images'])
    predictor = Predictor(model_case(case), path, 'tensorrt', 4, categories(cfg))
    predictions = []
    for row, image in zip(rows, loaded):
        predictions.extend(predictor(image, row['id']))
    write(work / 'predictions.json', predictions)
    metrics = score(cfg, predictions, rows)
    prep = require(root, 'prepare')
    value = {'accuracy': metrics, 'image_ids': [r['id'] for r in rows], 'engine': str(path), 'engine_sha256': sha(path)}
    if case['source'] == 'frozen':
        reference = prep['source_accuracy'][precision]
        value['gate'] = f'rebuilt engine vs source study {precision}: 0.1 AP / 0.5 AP-small'
        ap_gate(reference, metrics, PROTOCOL['max_rebuilt_ap_difference_points'], PROTOCOL['max_rebuilt_apsmall_difference_points'])
    elif precision == 'fp32':
        value['gate'] = 'new fp32 engine vs native checkpoint: 0.2 AP / 0.5 AP-small (frozen small-detectors gate)'
        ap_gate(prep['native_accuracy'], metrics, PROTOCOL['new_engine_fp32_vs_native_ap_points'],
                PROTOCOL['new_engine_fp32_vs_native_apsmall_points'])
    else:
        fp32 = require(root, 'accuracy.reference.fp32')['accuracy']
        value['gate'] = 'new reduced-precision engine loses <= 5 AP vs in-study fp32 engine (frozen timing gate)'
        if 100 * (fp32['AP'] - metrics['AP']) > PROTOCOL['timing_max_ap_loss_points']:
            raise ValueError('Accuracy loss exceeds the declared timing gate')
    value['delta_vs_gate_reference_AP_points'] = 100 * (metrics['AP'] - (
        prep['source_accuracy'][precision] if case['source'] == 'frozen' else
        prep['native_accuracy'] if precision == 'fp32' else require(root, 'accuracy.reference.fp32')['accuracy'])['AP'])
    return value


def stage_accuracy_batch(cfg, case, root, work, batch, precision):
    import run as base_run
    from batch_pipeline import BatchPipeline
    from fast_pipeline import FastPipeline
    path = engine_of(root, batch, precision)
    rows, loaded = base_run.images(cfg, 'development', PROTOCOL['accuracy_images'])
    pipe = BatchPipeline(path, case['size'], categories(cfg), batch)
    predictions, partial = [], 0
    for start in range(0, len(rows), batch):
        chunk_rows, chunk = rows[start:start + batch], loaded[start:start + batch]
        partial += int(len(chunk) < batch)
        for row, detections in zip(chunk_rows, pipe(chunk)):
            predictions.extend(FastPipeline.rows(detections, row['id']))
    write(work / 'predictions.json', predictions)
    metrics = score(cfg, predictions, rows)
    reference = require(root, f'accuracy.optimized.{precision}')['accuracy']
    ap_gate(reference, metrics, PROTOCOL['max_rebuilt_ap_difference_points'], PROTOCOL['max_rebuilt_apsmall_difference_points'])
    return {'accuracy': metrics, 'image_ids': [r['id'] for r in rows], 'engine': str(path), 'engine_sha256': sha(path),
            'batch': batch, 'partial_batches': partial,
            'gate': f'batch-{batch} engine (batched optimised pipeline) vs batch-1 optimised pipeline: 0.1 AP / 0.5 AP-small',
            'delta_AP_points': 100 * (metrics['AP'] - reference['AP']),
            'delta_APsmall_points': 100 * (metrics['APsmall'] - reference['APsmall'])}


# ---------------------------------------------------------------- CUDA Graphs
def stage_graph(cfg, case, root, work, precision, round_index):
    import numpy as np
    import torch
    import run as base_run
    from models import preprocess
    from fast_pipeline import FastPipeline
    from batch_pipeline import GraphedEngine
    require(root, f'accuracy.optimized.{precision}')
    path = engine_of(root, 1, precision)
    rows, loaded = base_run.images(cfg, 'development', ENERGY['timing_images'])
    fast = FastPipeline(path, case['size'], categories(cfg))
    engine, stream, buffer, output = fast.engine, fast.stream, fast.input, fast.output
    prepared = [preprocess(im, case['model'], case['size']) for im in loaded]

    def load(tensor):
        with torch.cuda.stream(stream):
            buffer.copy_(torch.from_numpy(tensor).to(device='cuda', dtype=buffer.dtype))
        stream.synchronize()
    try:
        graphed = GraphedEngine(engine, stream)
    except Exception as error:
        raise RuntimeError(f'CUDA Graph capture of execute_async_v3 unsupported for this engine: {error}')
    mismatches, plain_nondeterministic = 0, 0
    for tensor in prepared:
        load(tensor)
        engine.execute(stream); stream.synchronize()
        first = output.clone()
        engine.execute(stream); stream.synchronize()
        plain_nondeterministic += int(not torch.equal(first, output))
        graphed.execute(stream); stream.synchronize()
        mismatches += int(not torch.equal(first, output))
    if mismatches:
        raise ValueError(f'CUDA Graph replay differs from plain execution on {mismatches}/128 inputs '
                         f'(plain run-to-run differences: {plain_nondeterministic})')

    def direct(runner):
        times = []
        for tensor in prepared:
            load(tensor)
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(stream); runner.execute(stream); b.record(stream); b.synchronize()
            times.append(a.elapsed_time(b))
        return times

    def e2e(runner):
        fast.engine = runner
        times = []
        for image in loaded:
            torch.cuda.synchronize(); t0 = time.perf_counter_ns()
            fast(image)
            torch.cuda.synchronize(); times.append((time.perf_counter_ns() - t0) / 1e6)
        fast.engine = engine
        return times
    for runner in (engine, graphed):
        for tensor in prepared[:20]:
            load(tensor); runner.execute(stream)
        stream.synchronize()
        fast.engine = runner
        for image in loaded[:20]:
            fast(image)
        fast.engine = engine
    result = {'plain': {'direct': [], 'e2e': []}, 'graph': {'direct': [], 'e2e': []}}
    for rep in range(PROTOCOL['graph_passes']):
        order = [('plain', engine), ('graph', graphed)] if rep % 2 == 0 else [('graph', graphed), ('plain', engine)]
        for name, runner in order:
            result[name]['direct'] += direct(runner)
            result[name]['e2e'] += e2e(runner)
    write(work / 'timings.json', result)
    med = {k: {m: statistics.median(v[m]) for m in v} for k, v in result.items()}
    return {'round': round_index, 'engine_sha256': sha(path), 'exact_outputs': True, 'inputs_checked': len(prepared),
            'plain_run_to_run_differences': plain_nondeterministic,
            'direct_median_ms': med['plain']['direct'], 'graph_direct_median_ms': med['graph']['direct'],
            'e2e_median_ms': med['plain']['e2e'], 'graph_e2e_median_ms': med['graph']['e2e'],
            'direct_speedup': med['plain']['direct'] / med['graph']['direct'],
            'e2e_speedup': med['plain']['e2e'] / med['graph']['e2e'],
            'p95_ms': {k: {m: float(np.percentile(v[m], 95)) for m in v} for k, v in result.items()},
            'capture': 'torch.cuda.graph(stream=pipeline stream, capture_error_mode=thread_local) around one execute_async_v3'}


# ---------------------------------------------------------------- energy
def gpu_uuid():
    import torch
    return 'GPU-' + str(torch.cuda.get_device_properties(0).uuid)


def measured_window(cfg, step, work, label, duration, warmup, gpu):
    import torch
    import nvml_energy as ne
    nv = ne.NVML(cfg.get('nvml_backend', 'auto'))
    try:
        h = nv.handle(gpu['uuid'])  # the UUID of CUDA device 0 pins the NVML device
        nvml_name = nv.name(h)
        own = {os.getpid()}
        end = time.monotonic() + warmup
        while time.monotonic() < end:
            step()
        torch.cuda.synchronize()
        checks = [ne.cotenants(gpu['uuid'], own)]
        before = ne.snapshot(nv, h)
        step_ns = []
        with ne.Sampler(gpu['uuid'], work, label, ENERGY['sample_interval_s'], cfg.get('nvml_backend', 'auto')) as sampler:
            time.sleep(0.2)
            torch.cuda.synchronize()
            e0, t0 = nv.energy_mj(h), time.monotonic_ns()
            images, mid = 0, None
            while True:
                a = time.perf_counter_ns()
                images += step()
                step_ns.append(time.perf_counter_ns() - a)
                now = time.monotonic_ns()
                if mid is None and now - t0 >= duration * 5e8:
                    mid = ne.cotenants_start()
                if now - t0 >= duration * 1e9:
                    break
            torch.cuda.synchronize()
            t1, e1 = time.monotonic_ns(), nv.energy_mj(h)
            time.sleep(0.2)
        checks.append(ne.cotenants_finish(mid, gpu['uuid'], own))
        checks.append(ne.cotenants(gpu['uuid'], own))
        samples = sampler.samples()
        after = ne.snapshot(nv, h)
        value = ne.window_metrics(t0, t1, e0, e1, images, samples, ENERGY, own, checks)
        value.update(cotenant_checks=checks, snapshot_before=before, snapshot_after=after,
                     power_limit_W=nv.power_limit_mw(h) / 1000.0, driver=nv.driver(), gpu_uuid=gpu['uuid'],
                     nvml_device_name=nvml_name, cuda_device_name=gpu['name'],
                     step_ms_median=statistics.median(step_ns) / 1e6 if step_ns else None, steps=len(step_ns),
                     loadavg=list(os.getloadavg()) if hasattr(os, 'getloadavg') else None)
        return value
    finally:
        nv.shutdown()


def finish_energy(work, value):
    write(work / 'energy.json', value)
    if not value['valid']:
        failed = [k for k, ok in value['gates'].items() if not ok]
        raise ValueError(f'Energy window invalid; failed gates: {failed} (measurement kept in energy.json)')
    return value


def stage_idle(cfg, case, root, work, index, hardware):
    import torch
    torch.zeros(1, device='cuda'); torch.cuda.synchronize()  # same context state as the arms
    time.sleep(ENERGY['idle_settle_s'])
    gpu = {'uuid': gpu_uuid(), 'name': hardware['gpu']}
    value = measured_window(cfg, lambda: (time.sleep(0.05), 0)[1], work, f'idle{index}', ENERGY['idle_duration_s'], 0.0, gpu)
    util = value['utilization_gpu_pct_mean']
    value['gates']['idle_utilization_low'] = util is not None and util <= ENERGY['idle_max_utilization_pct']
    value['valid'] = all(value['gates'].values())
    value['index'] = index
    return finish_energy(work, value)


def stage_energy(cfg, case, root, work, mode, batch, precision, round_index, hardware):
    import numpy as np
    import torch
    import run as base_run
    from models import preprocess
    if batch == 1:
        require(root, f'accuracy.reference.{precision}')
        require(root, f'accuracy.optimized.{precision}')
    else:
        require(root, f'accuracy.b{batch}.{precision}')
    path = engine_of(root, batch, precision)
    rows, loaded = base_run.images(cfg, 'development', ENERGY['timing_images'])
    cats = categories(cfg)
    extra = {}
    if mode == 'engine':
        from cross_family_device_latency import Engine
        engine, stream = Engine(path, 'yolo11'), torch.cuda.Stream()
        buffer = engine.buffers[engine.inputs[0]]
        if tuple(buffer.shape) != (batch, 3, case['size'], case['size']):
            raise ValueError(f'Engine input shape {tuple(buffer.shape)} != batch {batch}')
        tensor = np.concatenate([preprocess(im, case['model'], case['size']) for im in loaded[:batch]], axis=0)
        with torch.cuda.stream(stream):
            buffer.copy_(torch.from_numpy(tensor).to(device='cuda', dtype=buffer.dtype))
        stream.synchronize()
        k = ENERGY['engine_iterations_per_step']

        def step():
            for _ in range(k):
                engine.execute(stream)
            stream.synchronize()
            return k * batch
        for _ in range(20):
            engine.execute(stream)
        stream.synchronize()
        latency = []
        for _ in range(ENERGY['engine_latency_iterations']):
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(stream); engine.execute(stream); b.record(stream); b.synchronize()
            latency.append(a.elapsed_time(b))
        extra = {'engine_batch_latency_ms_median': statistics.median(latency),
                 'engine_batch_latency_ms_p95': float(np.percentile(latency, 95)),
                 'engine_per_image_latency_ms_median': statistics.median(latency) / batch,
                 'input': f'first {batch} timing images, reference CPU letterbox'}
    elif batch == 1:
        from fast_pipeline import FastPipeline
        fast = FastPipeline(path, case['size'], cats)
        position = [0]

        def step():
            fast(loaded[position[0] % len(loaded)])
            position[0] += 1
            return 1
    else:
        from batch_pipeline import BatchPipeline
        pipe = BatchPipeline(path, case['size'], cats, batch)
        if len(loaded) % batch:
            raise ValueError('Timing image count must be a multiple of the batch')
        groups = [loaded[i:i + batch] for i in range(0, len(loaded), batch)]
        position = [0]

        def step():
            pipe(groups[position[0] % len(groups)])
            position[0] += 1
            return batch
    gpu = {'uuid': gpu_uuid(), 'name': hardware['gpu']}
    label = f'{mode}-b{batch}-{precision}-{round_index}'
    value = measured_window(cfg, step, work, label, ENERGY['duration_s'], ENERGY['warmup_s'], gpu)
    value.update(extra, mode=mode, batch=batch, precision=precision, round=round_index, engine=str(path),
                 engine_sha256=sha(path), image_ids=[r['id'] for r in rows])
    if mode == 'pipeline' and value['step_ms_median'] is not None:
        value['pipeline_call_ms_median'] = value['step_ms_median']
        value['pipeline_per_image_ms_median'] = value['step_ms_median'] / batch
    elif value['step_ms_median'] is not None:
        value['engine_step_per_image_ms_median'] = value['step_ms_median'] / (ENERGY['engine_iterations_per_step'] * batch)
    return finish_energy(work, value)


# ---------------------------------------------------------------- worker
def worker(cfg, case, root, stage):
    import run as base_run
    allocation_gate('gpu')
    pieces = stage.split('.')
    if pieces[0] == 'source':
        src = source_root(cfg, case)
        base_run.worker(cfg, source_case(case), src, pieces[1])  # frozen small-detectors stage, own receipts/gates
        return
    if identity(cfg, case) != read(root / 'identity.json'):
        raise ValueError('Inputs, runtime or settings changed')
    if (root / 'completed' / f'{stage}.json').exists():
        require(root, stage)
        print('Already passed:', stage, flush=True)
        return
    import gpu_pipeline as gp
    gp.engine_path = lambda r, precision: engine_of(r, 1, precision)  # reuse gp stages on in-study batch-1 engines
    work = root / 'attempts' / stage / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-' + uuid.uuid4().hex[:8])
    work.mkdir(parents=True, exist_ok=False)
    report = {'status': 'running', 'stage': stage, 'work': str(work)}
    write(work / 'status.json', report)
    try:
        report['hardware'] = hw = base_run.configure_worker(model_case(case), 4)
        if stage == 'prepare':
            value = stage_prepare(cfg, case, root, work)
        elif pieces[0] == 'export':
            value = stage_export(cfg, case, root, work, int(pieces[1][1:]))
        elif pieces[0] == 'quantize':
            value = stage_quantize(cfg, case, root, work, int(pieces[1][1:]))
        elif pieces[0] == 'build':
            value = stage_build(cfg, case, root, work, int(pieces[1][1:]), pieces[2])
        elif pieces[0] == 'accuracy':
            batch = 1 if pieces[1] in ('reference', 'optimized') else int(pieces[1][1:])
            check_gpu(root, batch, pieces[2], hw)
            if pieces[1] == 'reference':
                value = stage_accuracy_reference(cfg, case, root, work, pieces[2])
            elif pieces[1] == 'optimized':
                value = gp.stage_accuracy(cfg, case, root, work, 'optimized', pieces[2])
            else:
                value = stage_accuracy_batch(cfg, case, root, work, batch, pieces[2])
        elif pieces[0] == 'timing':
            check_gpu(root, 1, pieces[2], hw)
            value = gp.stage_timing(cfg, case, root, work, 'optimized', pieces[2], int(pieces[3]))
        elif pieces[0] == 'graph':
            check_gpu(root, 1, pieces[1], hw)
            value = stage_graph(cfg, case, root, work, pieces[1], int(pieces[2]))
        elif pieces[0] == 'energy' and pieces[1] == 'idle':
            value = stage_idle(cfg, case, root, work, int(pieces[2]), hw)
        elif pieces[0] == 'energy':
            batch = int(pieces[2][1:])
            check_gpu(root, batch, pieces[3], hw)
            value = stage_energy(cfg, case, root, work, pieces[1], batch, pieces[3], int(pieces[4]), hw)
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


# ---------------------------------------------------------------- summaries (standard library only)
def _median(values):
    values = [v for v in values if v is not None]
    return statistics.median(values) if values else None


def _passed(root, stage):
    path = Path(root) / 'completed' / f'{stage}.json'
    if not path.exists():
        return None
    value = read(path)
    return value if value.get('status') == 'passed' else None


def _last_failure(root, stage):
    attempts = sorted((Path(root) / 'attempts' / stage).glob('*/status.json'))
    if not attempts:
        return 'not run'
    value = read(attempts[-1])
    return value.get('error') or value.get('status')


def summarize(cfg, case, root):
    root = Path(root)
    out = {'case': case, 'builds': {}, 'accuracy': {}, 'timing': {}, 'reproduction': {}, 'graph': {}, 'energy': [],
           'idle': [], 'failures': {}}
    for stage in stage_sequence(case):
        if stage.startswith('source.'):
            continue
        if not _passed(root, stage):
            out['failures'][stage] = _last_failure(root, stage)
    prep = _passed(root, 'prepare') or {}
    for p in PROTOCOL['precisions']:
        for b in PROTOCOL['batches'][p]:
            build = _passed(root, f'build.b{b}.{p}')
            if build:
                out['builds'][f'b{b}.{p}'] = {k: build[k] for k in ('engine_sha256', 'tensorrt', 'gpu', 'int8_compute_layer_candidates')}
        for name in ['reference', 'optimized'] + [f'b{b}' for b in PROTOCOL['batches'][p] if b > 1]:
            acc = _passed(root, f'accuracy.{name}.{p}')
            if acc:
                out['accuracy'][f'{name}.{p}'] = {'AP': acc['accuracy']['AP'], 'APsmall': acc['accuracy']['APsmall'],
                                                   'gate': acc.get('gate'), 'input_parity': acc.get('input_parity')}
        rounds = [_passed(root, f'timing.optimized.{p}.{r}') for r in range(PROTOCOL['timing_rounds'])]
        if all(rounds):
            hosts = {(w['hardware']['host'], w['hardware']['gpu']) for w in rounds}
            row = {'median_ms': _median([w['median_ms'] for w in rounds]),
                   'median_round_p95_ms': _median([w['p95_ms'] for w in rounds]),
                   'round_medians_ms': [w['median_ms'] for w in rounds],
                   'median_coco_rows_ms': _median([w['median_coco_rows_ms'] for w in rounds]),
                   'direct_median_ms': _median([w['direct_median_ms'] for w in rounds]),
                   'stage_medians_ms': {k: _median([w['stage_medians_ms'][k] for w in rounds]) for k in rounds[0]['stage_medians_ms']},
                   'hosts': sorted(map(list, hosts))}
            spread = (max(row['round_medians_ms']) - min(row['round_medians_ms'])) / row['median_ms']
            row['round_spread_ratio'] = spread
            out['timing'][p] = row
            ref = (prep.get('reproduction') or {}).get(p)
            if ref:
                tol = PROTOCOL['reproduction_tolerance_ratio']
                e2e, direct = row['median_ms'] / ref['median_ms'], row['direct_median_ms'] / ref['direct_median_ms']
                out['reproduction'][p] = {'e2e_ratio': e2e, 'direct_ratio': direct, 'reference': ref,
                                          'reproduced': abs(e2e - 1) <= tol and abs(direct - 1) <= tol, 'tolerance': tol}
        graphs = [_passed(root, f'graph.{p}.{r}') for r in range(PROTOCOL['graph_rounds'])]
        graphs = [g for g in graphs if g]
        if graphs:
            out['graph'][p] = {k: _median([g[k] for g in graphs]) for k in
                               ('direct_median_ms', 'graph_direct_median_ms', 'e2e_median_ms', 'graph_e2e_median_ms',
                                'direct_speedup', 'e2e_speedup')}
            out['graph'][p]['rounds'] = len(graphs)
    idle = [_passed(root, f'energy.idle.{i}') for i in range(PROTOCOL['energy_rounds'] + 1)]
    out['idle'] = [{'index': i, 'mean_power_W_counter': v['mean_power_W_counter'], 'pstates': v['pstates'],
                    'sm_clock_MHz_median': v['sm_clock_MHz_median']} for i, v in enumerate(idle) if v]
    idle_w = statistics.fmean(v['mean_power_W_counter'] for v in idle if v) if any(idle) else None
    out['idle_power_W'] = idle_w
    for mode, b, p in arms(case):
        rounds = [_passed(root, f'energy.{mode}.b{b}.{p}.{r}') for r in range(PROTOCOL['energy_rounds'])]
        valid = [v for v in rounds if v]
        accuracy_key = (('reference' if mode == 'engine' else 'optimized') if b == 1 else f'b{b}') + f'.{p}'
        row = {'mode': mode, 'batch': b, 'precision': p, 'rounds_valid': len(valid), 'rounds_total': len(rounds),
               'AP': (out['accuracy'].get(accuracy_key) or {}).get('AP')}
        if valid:
            def net(v):
                return (v['energy_J_counter'] - idle_w * v['duration_s']) / v['images'] if idle_w is not None else None
            row.update(images_per_s=_median([v['images_per_s'] for v in valid]),
                       J_per_image_gross=_median([v['J_per_image_gross'] for v in valid]),
                       J_per_image_idle_subtracted=_median([net(v) for v in valid]),
                       mean_power_W=_median([v['mean_power_W_counter'] for v in valid]),
                       mean_power_W_sampled=_median([v['mean_power_W_sampled'] for v in valid]),
                       counter_vs_sampled_rel_diff=_median([v['counter_vs_sampled_rel_diff'] for v in valid]),
                       sm_clock_MHz=_median([v['sm_clock_MHz_median'] for v in valid]),
                       mem_clock_MHz=_median([v['mem_clock_MHz_median'] for v in valid]),
                       temperature_C_max=max(v['temperature_C_first_last_max'][2] for v in valid),
                       utilization_gpu_pct=_median([v['utilization_gpu_pct_mean'] for v in valid]),
                       duration_s=_median([v['duration_s'] for v in valid]),
                       engine_batch_latency_ms=_median([v.get('engine_batch_latency_ms_median') for v in valid]),
                       per_image_ms=_median([v.get('pipeline_per_image_ms_median', v.get('engine_step_per_image_ms_median')) for v in valid]),
                       flags=sorted({f for v in valid for f in v.get('flags', [])}))
        row['invalid_reasons'] = [_last_failure(root, f'energy.{mode}.b{b}.{p}.{r}') for r, v in enumerate(rounds) if not v]
        out['energy'].append(row)
    out['status'] = 'passed' if not out['failures'] else 'partial'
    out['scopes'] = {'energy': PROTOCOL['energy_scope'], 'arms': PROTOCOL['arms'], 'reproduction': PROTOCOL['reproduction_scope']}
    write(root / 'summary.json', out)
    return out


ENERGY_COLUMNS = ['case', 'model', 'mode', 'batch', 'precision', 'rounds_valid', 'rounds_total', 'AP', 'images_per_s',
                  'J_per_image_gross', 'J_per_image_idle_subtracted', 'idle_power_W', 'mean_power_W', 'mean_power_W_sampled',
                  'counter_vs_sampled_rel_diff', 'sm_clock_MHz', 'mem_clock_MHz', 'temperature_C_max', 'utilization_gpu_pct',
                  'duration_s', 'engine_batch_latency_ms', 'per_image_ms', 'flags', 'invalid_reasons']
LATENCY_COLUMNS = ['case', 'model', 'precision', 'AP_reference', 'AP_optimized', 'e2e_median_ms', 'e2e_round_spread_ratio',
                   'direct_median_ms', 'reproduction_e2e_ratio', 'reproduction_direct_ratio', 'reproduced',
                   'graph_direct_speedup', 'graph_e2e_speedup', 'graph_direct_median_ms', 'graph_e2e_median_ms']


def study_table(cfg):
    import csv
    results = Path(cfg['study_root']) / 'results'
    energy_rows, latency_rows, statuses = [], [], {}
    for case in PROTOCOL['cases']:
        path = results / case['id'] / 'summary.json'
        if not path.exists():
            statuses[case['id']] = 'not run'
            continue
        s = read(path)
        statuses[case['id']] = s['status']
        for row in s['energy']:
            energy_rows.append({'case': case['id'], 'model': case['model'], 'idle_power_W': s['idle_power_W'], **row})
        for p in PROTOCOL['precisions']:
            t, r, g = s['timing'].get(p, {}), s['reproduction'].get(p, {}), s['graph'].get(p, {})
            latency_rows.append({'case': case['id'], 'model': case['model'], 'precision': p,
                                 'AP_reference': (s['accuracy'].get(f'reference.{p}') or {}).get('AP'),
                                 'AP_optimized': (s['accuracy'].get(f'optimized.{p}') or {}).get('AP'),
                                 'e2e_median_ms': t.get('median_ms'), 'e2e_round_spread_ratio': t.get('round_spread_ratio'),
                                 'direct_median_ms': t.get('direct_median_ms'),
                                 'reproduction_e2e_ratio': r.get('e2e_ratio'), 'reproduction_direct_ratio': r.get('direct_ratio'),
                                 'reproduced': r.get('reproduced'), 'graph_direct_speedup': g.get('direct_speedup'),
                                 'graph_e2e_speedup': g.get('e2e_speedup'), 'graph_direct_median_ms': g.get('graph_direct_median_ms'),
                                 'graph_e2e_median_ms': g.get('graph_e2e_median_ms')})
    results.mkdir(parents=True, exist_ok=True)
    for name, rows, columns in (('energy-throughput.csv', energy_rows, ENERGY_COLUMNS), ('latency.csv', latency_rows, LATENCY_COLUMNS)):
        with (results / name).open('w', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=columns, extrasaction='ignore')
            writer.writeheader()
            for row in rows:
                writer.writerow({k: (';'.join(map(str, row[k])) if isinstance(row.get(k), list) else row.get(k)) for k in columns})
    write(results / 'study-summary.json', {'statuses': statuses, 'energy': energy_rows, 'latency': latency_rows,
                                           'protocol': PROTOCOL})
    f = lambda v, d=3: '' if v is None else (f'{v:.{d}f}' if isinstance(v, float) else str(v))  # noqa: E731
    lines = ['# gpu-energy-20261026 development results', '',
             'AP x100 on train2017 development1000; timing/energy on its first 128 images. Energy = NVML board energy of the '
             'measured GPU only (no CPU/node). "Net" subtracts the mean idle power of the same case/job. Medians over rounds.', '',
             f'Case status: {statuses}', '', '## Batch-1 latency (optimised pipeline, gpu_pipeline_20261022.stage_timing)', '',
             '| Case | Prec | AP ref | AP opt | E2E ms | round spread | engine ms | E2E vs P1b | engine vs P1b | reproduced | Graph engine x | Graph E2E x |',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|']
    for r in latency_rows:
        lines.append(f"| {r['case']} | {r['precision']} | {f(r['AP_reference'] and 100 * r['AP_reference'], 2)} | "
                     f"{f(r['AP_optimized'] and 100 * r['AP_optimized'], 2)} | {f(r['e2e_median_ms'])} | {f(r['e2e_round_spread_ratio'], 2)} | "
                     f"{f(r['direct_median_ms'])} | {f(r['reproduction_e2e_ratio'])} | {f(r['reproduction_direct_ratio'])} | "
                     f"{f(r['reproduced'])} | {f(r['graph_direct_speedup'])} | {f(r['graph_e2e_speedup'])} |")
    lines += ['', '## Energy and throughput', '',
              '| Case | Mode | B | Prec | valid | AP | img/s | J/img gross | J/img net | mean W | idle W | SM MHz | T max C | per-image ms | flags / invalid |',
              '|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|']
    for r in energy_rows:
        note = '; '.join(list(r.get('flags') or []) + [str(x)[:80] for x in r.get('invalid_reasons') or []])
        lines.append(f"| {r['case']} | {r['mode']} | {r['batch']} | {r['precision']} | {r['rounds_valid']}/{r['rounds_total']} | "
                     f"{f(r['AP'] and 100 * r['AP'], 2)} | {f(r.get('images_per_s'), 1)} | {f(r.get('J_per_image_gross'), 4)} | "
                     f"{f(r.get('J_per_image_idle_subtracted'), 4)} | {f(r.get('mean_power_W'), 1)} | {f(r['idle_power_W'], 1)} | "
                     f"{f(r.get('sm_clock_MHz'), 0)} | {f(r.get('temperature_C_max'), 0)} | {f(r.get('per_image_ms'))} | {note} |")
    out = results / 'study-summary.md'
    out.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return out


# ---------------------------------------------------------------- orchestration
def check(cfg):
    """Stdlib-only pre-submission check of every external input (login-node safe)."""
    problems = []
    for key in ('environment', 'data', 'calibration_manifest', 'calibration_images', 'image_report', 'reference_checkpoint',
                'source_study_root', 'reproduction_study_root', 'python'):
        if not Path(cfg[key]).exists():
            problems.append(f'missing {key}: {cfg[key]}')
    if not (Path(cfg['environment']) / 'uv.lock').exists():
        problems.append('missing uv.lock in environment')
    for module in REQUIRED_RUNTIME:
        if not (RUNTIME / module).is_file():
            problems.append(f'runtime tree lacks {module}')
    for case in PROTOCOL['cases']:
        try:
            if case['source'] == 'frozen':
                src = source_root(cfg, case)
                for stage in ['export', 'quantize', 'accuracy-native-4'] + [f'accuracy-{p}-4' for p in PROTOCOL['precisions']] + \
                        [f'build-{p}' for p in PROTOCOL['precisions']]:
                    require(src, stage)
            else:
                spec = cfg['new_weights'][case['model']]
                if sha(spec['source']) != read(spec['receipt'])['sha256']:
                    problems.append(f"{case['id']}: weights sha256 differs from receipt")
            summary = reproduction_summary(cfg, case)
            if summary and not summary.exists():
                problems.append(f"{case['id']}: missing reproduction summary {summary}")
        except Exception as error:
            problems.append(f"{case['id']}: {error}")
    for problem in problems:
        print('PROBLEM', problem)
    print('CHECK', 'ok' if not problems else f'{len(problems)} problem(s)')
    return not problems


def suite(cfg, case, settings_path):
    allocation_gate('gpu')
    root = case_root(cfg, case)
    root.mkdir(parents=True, exist_ok=True)
    if case['source'] == 'in-study':
        import study_common
        prepare_weights(cfg)
        src = source_root(cfg, case)
        src.mkdir(parents=True, exist_ok=True)
        frozen_src = study_common.identity(cfg, source_case(case))
        if (src / 'identity.json').exists():
            if read(src / 'identity.json') != frozen_src:
                raise ValueError('Source-chain identity changed; use a new study root')
        else:
            write(src / 'identity.json', frozen_src)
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
            if stage.startswith('source.') and (source_root(cfg, case) / 'completed' / f"{stage.split('.', 1)[1]}.json").exists():
                print('Already passed:', stage, flush=True)
                continue
            env = dict(os.environ, OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4',
                       NUMEXPR_NUM_THREADS='4', YOLO_AUTOINSTALL='false', YOLO_OFFLINE='true')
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
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--settings', type=Path, required=True)
    parser.add_argument('--case', choices=[c['id'] for c in PROTOCOL['cases']])
    parser.add_argument('--mode', choices=['plan', 'check', 'all', 'suite', 'worker', 'summarize'], default='plan')
    parser.add_argument('--stage')
    args = parser.parse_args()
    cfg = read(args.settings)
    if args.mode == 'plan':
        for case in PROTOCOL['cases']:
            print(case['id'], len(stage_sequence(case)), 'stages', f'~{estimate_minutes(case):.0f} min')
        return
    if args.mode == 'check':
        raise SystemExit(0 if check(cfg) else 1)
    if args.mode == 'summarize':
        for case in PROTOCOL['cases'] if not args.case else [case_by_id(args.case)]:
            if case_root(cfg, case).exists():
                print(case['id'], summarize(cfg, case, case_root(cfg, case))['status'])
        print(study_table(cfg))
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
    if not args.case:
        parser.error('--case is required for suite/worker')
    case = case_by_id(args.case)
    if args.mode == 'suite':
        print(suite(cfg, case, args.settings.resolve())['status'])
        study_table(cfg)
    else:
        if args.stage not in stage_sequence(case):
            parser.error('Stage does not belong to selected case')
        worker(cfg, case, case_root(cfg, case), args.stage)


if __name__ == '__main__':
    main()
