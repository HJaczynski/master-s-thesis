"""GPU pipeline study (gpu-pipeline-20261022): where batch-one end-to-end latency goes.

For the frozen TensorRT engines of small-detectors-20261018, measure (a) the frozen reference
pipeline unchanged and with per-stage stamps (CPU letterbox / H2D / engine / D2H / COCO rows),
and (b) an optimised pipeline (pinned uint8 upload, GPU letterbox+normalise into the engine
buffer, vectorised output conversion). Same development images, warm-up, passes, rounds and
fresh-process stages as the source study. Requires a Slurm GPU allocation; no training, no val2017.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import importlib.metadata
import os
from pathlib import Path
import random
import shutil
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
from study_common import read, write, sha, validate_splits, allocation_gate, ap_gate  # noqa: E402

PROTOCOL = read(HERE / 'protocol.json')
PIPELINES = PROTOCOL['pipelines']


def case_by_id(case_id):
    return next(c for c in PROTOCOL['cases'] if c['id'] == case_id)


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


def identity(cfg, case):
    splits = validate_splits(cfg)
    data = Path(cfg['data'])
    src = source_root(cfg, case)
    paths = [Path(cfg['environment']) / 'uv.lock', data / 'training-manifest.json',
             data / 'development-manifest.json', data / 'development-images.json',
             data / 'annotations/development.json', Path(cfg['calibration_manifest'])]
    for precision in case['precisions']:
        receipt = src / 'completed' / f'build-{precision}.json'
        paths += [receipt, Path(read(receipt)['engine']), src / 'completed' / f'accuracy-{precision}-4.json']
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
    stages = ['prepare']
    for pipeline in PIPELINES:
        stages += [f'accuracy.{pipeline}.{p}' for p in case['precisions']]
    pairs = [(pipeline, p) for pipeline in PIPELINES for p in case['precisions']]
    for r in range(PROTOCOL['timing_rounds']):
        order = list(pairs)
        random.Random(PROTOCOL['seed'] + r).shuffle(order)
        stages += [f'timing.{pipeline}.{p}.{r}' for pipeline, p in order]
    return stages


def categories(cfg):
    return sorted(r['id'] for r in read(Path(cfg['data']) / 'annotations/development.json')['categories'])


def engine_path(root, precision):
    return Path(require(root, 'prepare')['engines'][precision])


def model_case(case):
    return {'id': case['id'], 'model': case['model'], 'target': 'gpu', 'size': case['size']}


# ---------------------------------------------------------------- stages
def stage_prepare(cfg, case, work):
    src = source_root(cfg, case)
    engines, accuracy, builds = {}, {}, {}
    for precision in case['precisions']:
        build = require(src, f'build-{precision}')
        target = work / f'{precision}.engine'
        shutil.copy2(build['engine'], target)
        if sha(target) != sha(build['engine']):
            raise ValueError('Copied engine differs')
        engines[precision] = str(target)
        builds[precision] = {'source_engine': build['engine'], 'sha256': sha(target),
                             'build_gpu': build['hardware'].get('gpu'), 'build_host': build['hardware'].get('host')}
        acc = require(src, f'accuracy-{precision}-4')
        accuracy[precision] = {'accuracy': acc['accuracy'], 'image_ids': acc['image_ids'],
                               'host': acc['hardware'].get('host')}
    return {'engines': engines, 'builds': builds, 'source_accuracy': accuracy}


def check_gpu(root, precision, hardware):
    built = require(root, 'prepare')['builds'][precision]['build_gpu']
    if built != hardware.get('gpu'):
        raise ValueError(f'Engine build GPU {built} differs from execution GPU {hardware.get("gpu")}')


def stage_accuracy(cfg, case, root, work, pipeline, precision):
    import numpy as np
    import run as base_run
    from paper_diagnostics import coco_accuracy
    from models import Predictor, preprocess
    annotations = read(Path(cfg['data']) / 'annotations/development.json')
    cats = categories(cfg)
    path = engine_path(root, precision)
    rows, loaded = base_run.images(cfg, 'development', PROTOCOL['accuracy_images'])
    predictions, parity = [], {'images': 0, 'identical_inputs': 0, 'resized_images': 0, 'max_abs_input_difference': 0.0}
    if pipeline == 'reference':
        predictor = Predictor(model_case(case), path, 'tensorrt', 4, cats)
        for row, image in zip(rows, loaded):
            predictions.extend(predictor(image, row['id']))
    else:
        from fast_pipeline import FastPipeline
        fast = FastPipeline(path, case['size'], cats)
        for row, image in zip(rows, loaded):
            height, width = fast.upload(image)
            resized = fast.preprocess_gpu(height, width)
            gpu_input = fast.input_numpy()
            reference_input = preprocess(image, case['model'], case['size'])
            difference = float(np.abs(gpu_input - reference_input).max())
            parity['images'] += 1
            parity['identical_inputs'] += int(difference == 0.0)
            parity['resized_images'] += int(resized)
            parity['max_abs_input_difference'] = max(parity['max_abs_input_difference'], difference)
            fast.infer()
            predictions.extend(fast.rows(fast.detections(fast.download(), width, height), row['id']))
    if not predictions:
        raise ValueError('No detections')
    write(work / 'predictions.json', predictions)
    metrics = coco_accuracy(annotations, predictions, [r['id'] for r in rows])
    value = {'accuracy': metrics, 'image_ids': [r['id'] for r in rows], 'engine': str(path),
             'engine_sha256': sha(path), 'input_parity': parity if pipeline == 'optimized' else None}
    if pipeline == 'reference':
        source = require(root, 'prepare')['source_accuracy'][precision]
        if source['image_ids'] != value['image_ids']:
            raise ValueError('Development image order differs from the source study')
        value['gate'] = 'reproduces source study accuracy'
        ap_gate(source['accuracy'], metrics, PROTOCOL['max_ap_difference_points'], PROTOCOL['max_apsmall_difference_points'])
    else:
        reference = require(root, f'accuracy.reference.{precision}')['accuracy']
        value['gate'] = 'optimized pipeline versus in-study reference, same engine'
        ap_gate(reference, metrics, PROTOCOL['max_ap_difference_points'], PROTOCOL['max_apsmall_difference_points'])
    return value


def stage_timing(cfg, case, root, work, pipeline, precision, round_index):
    import numpy as np
    import torch
    import run as base_run
    from models import Predictor, preprocess, prediction_rows
    require(root, f'accuracy.reference.{precision}')
    require(root, f'accuracy.{pipeline}.{precision}')
    cats = categories(cfg)
    path = engine_path(root, precision)
    rows, loaded = base_run.images(cfg, 'development', PROTOCOL['timing_images'])
    clock, sync = time.perf_counter_ns, torch.cuda.synchronize
    ms = lambda a, b: (b - a) / 1e6  # noqa: E731
    e2e, e2e_rows, stages = [], [], []
    if pipeline == 'reference':
        predictor = Predictor(model_case(case), path, 'tensorrt', 4, cats)
        engine, stream = predictor.model, predictor.stream
        buffer = engine.buffers[engine.inputs[0]]
        for i in range(PROTOCOL['warmup']):
            predictor(loaded[i], rows[i]['id'])
        for rep in range(PROTOCOL['timing_passes']):  # frozen protocol, unchanged
            for row, image in zip(rows, loaded):
                sync(); t0 = clock()
                predictor(image, row['id'])
                sync(); e2e.append(dict(repeat=rep, image_id=row['id'], ms=ms(t0, clock())))
        for rep in range(PROTOCOL['timing_passes']):  # same operations with a host sync at each stage boundary
            for row, image in zip(rows, loaded):
                start_event, stop_event = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                sync(); t0 = clock()
                tensor = preprocess(image, case['model'], case['size'])
                t1 = clock()
                with torch.cuda.stream(stream):
                    buffer.copy_(torch.from_numpy(tensor).to(device='cuda', dtype=buffer.dtype))
                stream.synchronize(); t2 = clock()
                start_event.record(stream)
                engine.execute(stream)
                stop_event.record(stream)
                stream.synchronize(); t3 = clock()
                outputs = [engine.buffers[name].cpu().numpy() for name in engine.outputs]
                t4 = clock()
                prediction_rows(outputs, case['model'], case['size'], image, row['id'], cats)
                t5 = clock()
                stages.append(dict(repeat=rep, image_id=row['id'], total_ms=ms(t0, t5), cpu_preprocess_ms=ms(t0, t1),
                                   h2d_ms=ms(t1, t2), engine_wall_ms=ms(t2, t3), engine_event_ms=start_event.elapsed_time(stop_event),
                                   d2h_ms=ms(t3, t4), postprocess_ms=ms(t4, t5)))
        prepared = [preprocess(im, case['model'], case['size']) for im in loaded]
    else:
        from fast_pipeline import FastPipeline
        fast = FastPipeline(path, case['size'], cats)
        engine, stream, buffer = fast.engine, fast.stream, fast.input
        for i in range(PROTOCOL['warmup']):
            fast(loaded[i])
        for rep in range(PROTOCOL['timing_passes']):  # deployment output: detection arrays
            for row, image in zip(rows, loaded):
                sync(); t0 = clock()
                fast(image)
                sync(); e2e.append(dict(repeat=rep, image_id=row['id'], ms=ms(t0, clock())))
        for rep in range(PROTOCOL['timing_passes']):  # same output format as the reference: COCO dicts
            for row, image in zip(rows, loaded):
                sync(); t0 = clock()
                fast.rows(fast(image), row['id'])
                sync(); e2e_rows.append(dict(repeat=rep, image_id=row['id'], ms=ms(t0, clock())))
        for rep in range(PROTOCOL['timing_passes']):
            for row, image in zip(rows, loaded):
                start_event, stop_event = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                sync(); t0 = clock()
                height, width = fast.upload(image)
                t1 = clock()
                fast.preprocess_gpu(height, width)
                stream.synchronize(); t2 = clock()
                start_event.record(stream)
                fast.infer()
                stop_event.record(stream)
                stream.synchronize(); t3 = clock()
                outputs = fast.download()
                t4 = clock()
                detections = fast.detections(outputs, width, height)
                t5 = clock()
                fast.rows(detections, row['id'])
                t6 = clock()
                stages.append(dict(repeat=rep, image_id=row['id'], total_ms=ms(t0, t5), cpu_preprocess_ms=ms(t0, t1),
                                   h2d_ms=ms(t1, t2), engine_wall_ms=ms(t2, t3), engine_event_ms=start_event.elapsed_time(stop_event),
                                   d2h_ms=ms(t3, t4), postprocess_ms=ms(t4, t5), coco_rows_ms=ms(t5, t6)))
        prepared = [preprocess(im, case['model'], case['size']) for im in loaded]
    direct = []

    def execute_direct(tensor):
        with torch.cuda.stream(stream):
            buffer.copy_(torch.from_numpy(tensor).to(device='cuda', dtype=buffer.dtype))
        stream.synchronize()
        start_event, stop_event = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start_event.record(stream)
        engine.execute(stream)
        stop_event.record(stream)
        stop_event.synchronize()
        return start_event.elapsed_time(stop_event)
    for tensor in prepared[:PROTOCOL['warmup']]:
        execute_direct(tensor)
    for rep in range(PROTOCOL['timing_passes']):
        for row, tensor in zip(rows, prepared):
            direct.append(dict(repeat=rep, image_id=row['id'], ms=execute_direct(tensor)))
    write(work / 'timings.json', dict(end_to_end=e2e, end_to_end_coco_rows=e2e_rows, stages=stages, direct=direct))

    def med(values, key):
        return statistics.median(v[key] for v in values) if values else None
    value = {'image_ids': [r['id'] for r in rows], 'round': round_index, 'engine_sha256': sha(path),
             'median_ms': med(e2e, 'ms'), 'p95_ms': float(np.percentile([v['ms'] for v in e2e], 95)),
             'median_coco_rows_ms': med(e2e_rows, 'ms'), 'direct_median_ms': med(direct, 'ms'),
             'stage_medians_ms': {k: med(stages, k) for k in stages[0] if k.endswith('_ms')}}
    return value


def worker(cfg, case, root, stage):
    import run as base_run
    allocation_gate('gpu')
    if identity(cfg, case) != read(root / 'identity.json'):
        raise ValueError('Inputs, runtime or settings changed')
    if (root / 'completed' / f'{stage}.json').exists():
        require(root, stage)
        print('Already passed:', stage, flush=True)
        return
    pieces = stage.split('.')
    work = root / 'attempts' / stage / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-' + uuid.uuid4().hex[:8])
    work.mkdir(parents=True, exist_ok=False)
    report = {'status': 'running', 'stage': stage, 'work': str(work)}
    write(work / 'status.json', report)
    try:
        report['hardware'] = base_run.configure_worker(model_case(case), 4)
        if stage == 'prepare':
            value = stage_prepare(cfg, case, work)
        elif pieces[0] == 'accuracy':
            check_gpu(root, pieces[2], report['hardware'])
            value = stage_accuracy(cfg, case, root, work, pieces[1], pieces[2])
        elif pieces[0] == 'timing':
            check_gpu(root, pieces[2], report['hardware'])
            value = stage_timing(cfg, case, root, work, pieces[1], pieces[2], int(pieces[3]))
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
    for pipeline in PIPELINES:
        for precision in case['precisions']:
            row = dict(pipeline=pipeline, precision=precision, status='incomplete')
            try:
                acc = require(root, f'accuracy.{pipeline}.{precision}')
                row['accuracy'], row['input_parity'] = acc['accuracy'], acc.get('input_parity')
                workers = [require(root, f'timing.{pipeline}.{precision}.{i}') for i in range(PROTOCOL['timing_rounds'])]
                if any(w['engine_sha256'] != acc['engine_sha256'] for w in workers):
                    raise ValueError('Accuracy/timing engines differ')
                hosts = {(w['hardware']['host'], w['hardware'].get('gpu')) for w in workers}
                if len(hosts) != 1:
                    raise ValueError('Host/GPU differs between rounds')
                pick = lambda key: statistics.median(w[key] for w in workers) if workers[0][key] is not None else None  # noqa: E731
                stage_keys = workers[0]['stage_medians_ms'].keys()
                row.update(status='passed', median_ms=pick('median_ms'), median_round_p95_ms=pick('p95_ms'),
                           round_medians_ms=[w['median_ms'] for w in workers], median_coco_rows_ms=pick('median_coco_rows_ms'),
                           direct_median_ms=pick('direct_median_ms'),
                           stage_medians_ms={k: statistics.median(w['stage_medians_ms'][k] for w in workers) for k in stage_keys},
                           hardware=workers[0]['hardware'])
                row['engine_share_of_e2e'] = row['stage_medians_ms']['engine_event_ms'] / row['stage_medians_ms']['total_ms']
            except Exception as error:
                row['reason'] = str(error)
            results.append(row)
    for row in results:
        ref = next((r for r in results if r['pipeline'] == 'reference' and r['precision'] == row['precision']
                    and r['status'] == 'passed'), None)
        if ref and row is not ref and row['status'] == 'passed':
            row['comparison_to_reference'] = {
                'latency_ratio': row['median_ms'] / ref['median_ms'],
                'latency_ratio_same_output_format': row['median_coco_rows_ms'] / ref['median_ms'],
                'delta_AP_points': 100 * (row['accuracy']['AP'] - ref['accuracy']['AP']),
                'delta_APsmall_points': 100 * (row['accuracy']['APsmall'] - ref['accuracy']['APsmall'])}
    summary = {'status': 'passed' if all(r['status'] == 'passed' for r in results) else 'partial', 'case': case,
               'results': results, 'AP_units': 'accuracy 0-1; deltas in AP points', 'timing_scope': PROTOCOL['timing_scope']}
    write(root / 'summary.json', summary)
    return summary


def study_table(cfg):
    lines = ['| Case | Pipeline | Precision | Status | AP | AP-small | E2E ms | E2E COCO-rows ms | CPU pre | H2D | Engine | D2H | Post | Engine share | vs reference |',
             '|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|']
    fmt = lambda v, s=3: '' if v is None else f'{v:.{s}f}'  # noqa: E731
    for case in PROTOCOL['cases']:
        path = Path(cfg['study_root']) / 'results' / case['id'] / 'summary.json'
        if not path.exists():
            lines.append(f"| {case['id']} | - | - | not run |" + ' |' * 11)
            continue
        for r in read(path)['results']:
            acc, st, cmp_ = r.get('accuracy') or {}, r.get('stage_medians_ms') or {}, r.get('comparison_to_reference') or {}
            verdict = '' if not cmp_ else f"{cmp_['latency_ratio']:.3f}x ({cmp_['latency_ratio_same_output_format']:.3f}x same format), {cmp_['delta_AP_points']:+.2f} AP"
            lines.append(f"| {case['id']} | {r['pipeline']} | {r['precision']} | {r['status']} | "
                         f"{fmt(acc.get('AP') and 100 * acc['AP'], 2)} | {fmt(acc.get('APsmall') and 100 * acc['APsmall'], 2)} | "
                         f"{fmt(r.get('median_ms'))} | {fmt(r.get('median_coco_rows_ms'))} | {fmt(st.get('cpu_preprocess_ms'))} | "
                         f"{fmt(st.get('h2d_ms'))} | {fmt(st.get('engine_event_ms'))} | {fmt(st.get('d2h_ms'))} | "
                         f"{fmt(st.get('postprocess_ms'))} | {fmt(r.get('engine_share_of_e2e'), 2)} | {verdict} |")
    text = ('# gpu-pipeline-20261022 development results\n\nAP on train2017 development1000; timing on its first 128 images, '
            'median of five round medians. Stage columns come from a separate instrumented pass with a host sync at each '
            'stage boundary; E2E columns are uninstrumented.\n\n' + '\n'.join(lines) + '\n')
    out = Path(cfg['study_root']) / 'results' / 'study-summary.md'
    out.write_text(text, encoding='utf-8')
    return out


# ---------------------------------------------------------------- orchestration
def suite(cfg, case, settings_path):
    allocation_gate('gpu')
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
            env = dict(os.environ, OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4',
                       NUMEXPR_NUM_THREADS='4', YOLO_AUTOINSTALL='false')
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
