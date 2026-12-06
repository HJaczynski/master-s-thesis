"""Bounded streaming-memory study. Heavy imports only in Slurm child workers.

The parent and check/summary modes use stdlib only. Frozen sources/models/data
are read-only. Each measured child handles one model in one fresh process.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CAPS = ('ONEDNN_MAX_CPU_ISA', 'OV_CPU_MAX_ISA', 'DNNL_MAX_CPU_ISA')


def read(path):
    return json.loads(Path(path).read_text())


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    os.replace(temp, path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def fields(text):
    result = {}
    for line in text.splitlines():
        key, sep, value = line.partition(':')
        if sep and value.strip().endswith('kB'):
            result[key] = int(value.strip().split()[0])
    return result


def proc_memory(pid, pss=False):
    try:
        status = fields(Path(f'/proc/{pid}/status').read_text())
    except (FileNotFoundError, ProcessLookupError):
        return None
    result = {k: status.get(k) for k in ('VmRSS', 'VmHWM', 'VmSize')}
    if pss:
        try:
            smaps = fields(Path(f'/proc/{pid}/smaps_rollup').read_text())
            result.update(Pss=smaps.get('Pss'), Rss_smaps=smaps.get('Rss'))
        except (OSError, ValueError) as exc:
            result['Pss_unavailable'] = str(exc)
    return result


def arm_id(arm):
    return arm['id'].replace('/', '__')


def load_config():
    return read(HERE / 'config.json')


def checked_inputs(cfg):
    for rel, expected in read(HERE / 'package-manifest.json').items():
        if sha(HERE / rel) != expected:
            raise ValueError(f'Package file changed: {rel}')
    for path, expected in cfg['source_sha256'].items():
        if sha(path) != expected:
            raise ValueError(f'Frozen source changed: {path}')
    for arm in cfg['arms']:
        for path, digest in ((arm['xml'], arm['xml_sha256']),
                             (arm['xml'][:-4] + '.bin', arm['bin_sha256'])):
            if sha(path) != digest:
                raise ValueError(f'Model hash mismatch: {path}')
    data = Path(cfg['data'])
    manifest = read(data / 'development-manifest.json')
    report = read(data / 'development-images.json')
    if manifest['source'] != 'train2017' or manifest['count'] != 1000 or not report['complete']:
        raise ValueError('Invalid development inputs')
    rows = manifest['images'][:cfg['frames']]
    records = {r['id']: r for r in report['images']}
    if len(rows) != 128 or len({r['id'] for r in rows}) != 128:
        raise ValueError('Expected 128 unique development images')
    for row in rows:
        rec = records[row['id']]
        if row['file_name'] != rec['file_name'] or sha(data / 'development' / row['file_name']) != rec['sha256']:
            raise ValueError(f'Development image differs: {row["id"]}')
    categories = sorted(r['id'] for r in read(data / 'annotations/development.json')['categories'])
    return rows, categories


def setup(cfg):
    if not os.environ.get('SLURM_JOB_ID'):
        raise ValueError('ML workers require Slurm')
    if any(os.environ.get(k) for k in CAPS):
        raise ValueError('Unexpected ISA cap')
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('CPU-only worker must hide CUDA')
    chosen = []
    seen = set()
    for cpu in sorted(os.sched_getaffinity(0)):
        p = Path(f'/sys/devices/system/cpu/cpu{cpu}/topology')
        key = (p.joinpath('physical_package_id').read_text(), p.joinpath('core_id').read_text())
        if key not in seen:
            seen.add(key)
            chosen.append(cpu)
        if len(chosen) == cfg['threads']:
            break
    if len(chosen) != cfg['threads']:
        raise ValueError('Need four distinct allocated physical CPU cores')
    os.sched_setaffinity(0, chosen)
    sys.path.insert(0, str(Path(cfg['runtime']) / 'cpu_runtimes_20261021'))
    return {'affinity': chosen, 'host': os.uname().nodename,
            'cpu': next(s.split(':', 1)[1].strip() for s in Path('/proc/cpuinfo').read_text().splitlines() if s.startswith('model name')),
            'job_id': os.environ['SLURM_JOB_ID'], 'python': sys.version, 'started_at': now()}


def compile_runner(cfg, arm):
    import ov_backend
    runner = ov_backend.Runner(arm['xml'], cfg['threads'], arm['hint'])
    rt = runner.evidence['runtime']
    if arm['precision'] == 'int8' and rt['compute_int8_layers'] == 0:
        raise ValueError('No executed INT8 compute layers')
    if arm['precision'] == 'fp32' and (rt['compute_int8_layers'] or rt['compute_bf16_layers']):
        raise ValueError('Unexpected lower-precision FP32 execution')
    return runner


def parity(cfg):
    """Heavy reference runs in its own process and exits before memory workers."""
    hardware = setup(cfg)
    rows, categories = checked_inputs(cfg)
    for p in ('small_detectors_20261018', '', 'conference_2026'):
        sys.path.insert(0, str(Path(cfg['runtime']) / p))
    import numpy as np
    import cv2
    import torch
    from PIL import Image
    import models
    import adapter
    cv2.setNumThreads(1)
    torch.set_num_threads(cfg['threads'])
    torch.set_num_interop_threads(1)
    results = []
    for arm in cfg['arms']:
        runner = compile_runner(cfg, arm)
        tensors_equal = decoded_equal = 0
        for row in rows:
            with Image.open(Path(cfg['data']) / 'development' / row['file_name']) as src:
                image = src.convert('RGB')
            try:
                if image.size != (row['width'], row['height']):
                    raise ValueError('Decoded image size differs')
                old = models.preprocess(image, arm['model'], arm['size'])
                new = adapter.preprocess(image, arm['model'], arm['size'])
                if old.dtype != new.dtype or old.shape != new.shape or not np.array_equal(old, new):
                    raise ValueError(f'Input parity failed: {arm["id"]} / {row["id"]}')
                outputs = runner(new)
                if not all(np.isfinite(o).all() for o in outputs):
                    raise ValueError('Nonfinite outputs')
                old_rows = models.prediction_rows(outputs, arm['model'], arm['size'], image, row['id'], categories)
                new_rows = adapter.prediction_rows(outputs, arm['model'], arm['size'], image, row['id'], categories)
                if old_rows != new_rows:
                    raise ValueError(f'Output decoding parity failed: {arm["id"]} / {row["id"]}')
                tensors_equal += 1
                decoded_equal += 1
                del old, new, outputs, old_rows, new_rows
            finally:
                image.close()
        results.append({'arm': arm['id'], 'identical_inputs': tensors_equal, 'identical_decoded_rows': decoded_equal})
        del runner
    return {'status': 'passed', 'hardware': hardware, 'results': results, 'images': [r['id'] for r in rows]}


def growth_problem(pass_rss):
    delta = pass_rss[-1] - pass_rss[0]
    return delta > 32 * 1024 and delta > .1 * pass_rss[0]


def repetition_gate(receipts):
    grouped = defaultdict(list)
    failures = []
    for r in receipts:
        if r.get('status') != 'passed':
            failures.append('failed worker')
        grouped[r['arm']].append(r)
    for arm, rows in grouped.items():
        if len(rows) != 3 or {r['round'] for r in rows} != {0, 1, 2}:
            failures.append(f'{arm}: need three distinct rounds')
            continue
        for name in ('lifetime_peak_rss_KiB', 'streaming_peak_rss_KiB'):
            values = [r[name] for r in rows]
            if (max(values) - min(values)) / statistics.median(values) > .1:
                failures.append(f'{arm}: {name} spread above 10 percent')
        if any(r['growth_flag'] for r in rows):
            failures.append(f'{arm}: retained growth above gate')
    if not grouped:
        failures.append('no measurements')
    return {'passed': not failures, 'failures': failures}


def worker(cfg, arm, round_index, work):
    import resource
    hardware = setup(cfg)
    phases = []

    def phase(name):
        rec = {'phase': name, 'monotonic': time.monotonic(), 'memory_KiB': proc_memory(os.getpid(), pss=True)}
        phases.append(rec)
        write(work / 'phase.json', {'phase': name, 'monotonic': rec['monotonic']})
        return rec

    phase('before_imports')
    import numpy as np
    import cv2
    import openvino
    from PIL import Image
    import adapter
    import ov_backend
    cv2.setNumThreads(1)
    phase('after_imports')
    # Read only the compact, already validated input manifest here.
    inp = read(ROOT / 'inputs.json')
    rows, categories = inp['rows'], inp['categories']
    t0 = time.perf_counter()
    runner = compile_runner(cfg, arm)
    compile_s = time.perf_counter() - t0
    phase('after_compile')

    def frame(row):
        start = time.perf_counter_ns()
        with Image.open(Path(cfg['data']) / 'development' / row['file_name']) as src:
            image = src.convert('RGB')
        try:
            decoded = time.perf_counter_ns()
            tensor = adapter.preprocess(image, arm['model'], arm['size'])
            outputs = runner(tensor)
            detections = adapter.prediction_rows(outputs, arm['model'], arm['size'], image, row['id'], categories)
            end = time.perf_counter_ns()
            # Integrity checking is outside the timed prediction path but within memory scope.
            if not all(np.isfinite(o).all() for o in outputs):
                raise ValueError('Nonfinite output')
            count = len(detections)
            return (end-start)/1e6, (end-decoded)/1e6, count
        finally:
            image.close()

    first = frame(rows[0])
    phase('after_first_frame')
    for row in rows[:cfg['warmup']]:
        frame(row)
    phase('after_warmup')
    totals = []
    no_decode = []
    counts = 0
    pass_rss = []
    phase('streaming')
    for rep in range(cfg['passes']):
        for row in rows:
            total, predicted, count = frame(row)
            totals.append(total)
            no_decode.append(predicted)
            counts += count
        rec = phase(f'pass_{rep + 1}_end')
        pass_rss.append(rec['memory_KiB']['VmRSS'])
        if rep + 1 < cfg['passes']:
            phase('streaming')
    phase('finished')
    forbidden = sorted(k for k in sys.modules if k == 'torch' or k.startswith('torch.') or k == 'ultralytics' or k.startswith('ultralytics.'))
    if forbidden:
        raise ValueError(f'Heavy worker imports: {forbidden[:10]}')
    return {'status': 'passed', 'arm': arm['id'], 'round': round_index, 'hardware': hardware,
            'versions': {'openvino': openvino.__version__, 'numpy': np.__version__, 'opencv': cv2.__version__},
            'openvino': runner.evidence, 'phases': phases, 'compile_s': compile_s,
            'first_frame_ms': first[0], 'samples': len(totals), 'detection_count': counts,
            'image_ids': [r['id'] for r in rows],
            'median_decode_inclusive_ms': statistics.median(totals),
            'median_decode_excluded_ms': statistics.median(no_decode),
            'lifetime_peak_rss_KiB': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            'pass_end_rss_KiB': pass_rss, 'growth_flag': growth_problem(pass_rss),
            'forbidden_imports': forbidden, 'finished_at': now()}


def sampled_run(cfg, arm, round_index):
    work = ROOT / 'workers' / arm_id(arm) / str(round_index)
    work.mkdir(parents=True, exist_ok=False)
    cmd = [sys.executable, '-u', str(HERE / 'memory_probe.py'), 'worker', '--arm', arm['id'], '--round', str(round_index), '--work', str(work)]
    samples = []
    with (work / 'worker.log').open('w') as log:
        p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        while p.poll() is None:
            try:
                phase = read(work / 'phase.json')['phase']
            except FileNotFoundError:
                phase = 'startup'
            m = proc_memory(p.pid)
            if m and m['VmRSS'] is not None:
                samples.append({'time': time.monotonic(), 'phase': phase, 'rss_KiB': m['VmRSS'], 'hwm_KiB': m['VmHWM']})
            time.sleep(cfg['sample_interval_s'])
    # Keep raw scalar memory samples, never images or model predictions.
    write(work / 'samples.json', samples)
    if p.returncode:
        raise RuntimeError(f'Worker failed ({p.returncode}): {work / "worker.log"}')
    rec = read(work / 'result.json')
    stream = [s['rss_KiB'] for s in samples if s['phase'] == 'streaming']
    if len(stream) < 10:
        raise ValueError('Too few streaming memory samples')
    intervals = [b['time'] - a['time'] for a, b in zip(samples, samples[1:])]
    rec.update(streaming_peak_rss_KiB=max(stream), streaming_min_rss_KiB=min(stream),
               streaming_median_rss_KiB=statistics.median(stream), streaming_samples=len(stream),
               sample_interval_requested_s=cfg['sample_interval_s'],
               sample_interval_median_s=statistics.median(intervals), sample_interval_max_s=max(intervals),
               sampler_peak_rss_KiB=max(s['rss_KiB'] for s in samples))
    rec['model_files'] = {p: {'bytes': Path(p).stat().st_size, 'sha256': sha(p)}
                          for p in (arm['xml'], arm['xml'][:-4] + '.bin')}
    if rec['model_files'][arm['xml']]['sha256'] != arm['xml_sha256'] or rec['model_files'][arm['xml'][:-4]+'.bin']['sha256'] != arm['bin_sha256']:
        raise ValueError('Model changed during worker')
    write(work / 'receipt.json', rec)
    return rec


def summarize():
    cfg = load_config()
    receipts = [read(p) for p in sorted((ROOT / 'workers').glob('*/*/receipt.json'))]
    grouped = defaultdict(list)
    for r in receipts:
        grouped[r['arm']].append(r)
    rows = []
    for arm, recs in grouped.items():
        row = {'arm': arm, 'completed_rounds': len(recs)}
        for key in ('lifetime_peak_rss_KiB', 'streaming_peak_rss_KiB', 'streaming_median_rss_KiB',
                    'median_decode_inclusive_ms', 'median_decode_excluded_ms', 'compile_s', 'first_frame_ms'):
            vals = [r[key] for r in recs]
            row[key] = {'median': statistics.median(vals), 'min': min(vals), 'max': max(vals)}
        row['growth_flags'] = [r['growth_flag'] for r in recs]
        rows.append(row)
    gate = repetition_gate(receipts)
    complete = len(receipts) == len(cfg['arms']) * cfg['rounds'] and set(grouped) == {a['id'] for a in cfg['arms']}
    result = {'status': 'passed' if complete and gate['passed'] else 'incomplete_or_flagged',
              'completed_workers': len(receipts), 'expected_workers': 21, 'gate': gate,
              'rows': rows, 'updated_at': now(),
              'scope': 'Xeon/OpenVINO application RSS. Streaming maxima are sampled; includes runtime, compile and imports in lifetime peak. Not Raspberry Pi memory.'}
    write(ROOT / 'summary.json', result)
    return result


def run(cfg):
    setup(cfg)
    rows, categories = checked_inputs(cfg)
    write(ROOT / 'inputs.json', {'rows': rows, 'categories': categories})
    with (ROOT / 'parity.log').open('w') as log:
        subprocess.run([sys.executable, '-u', str(HERE / 'memory_probe.py'), 'parity'],
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    if read(ROOT / 'parity.json')['status'] != 'passed':
        raise ValueError('Parity gate not passed')
    pilot = cfg['pilot']
    completed = []
    for group, arm_ids in [('pilot', pilot), ('remaining', [a['id'] for a in cfg['arms'] if a['id'] not in pilot])]:
        for rep in range(cfg['rounds']):
            order = [a for a in cfg['arms'] if a['id'] in arm_ids]
            random.Random(cfg['seed'] + rep).shuffle(order)
            for arm in order:
                print(f'{now()} {group} round={rep} arm={arm["id"]}', flush=True)
                rec = sampled_run(cfg, arm, rep)
                completed.append(rec)
                summarize()
                if rec['growth_flag']:
                    raise ValueError(f'Memory growth gate: {arm["id"]}')
        gate = repetition_gate([r for r in completed if r['arm'] in arm_ids])
        write(ROOT / f'{group}-gate.json', gate)
        if not gate['passed']:
            raise ValueError(f'{group} repeatability gate: {gate["failures"]}')
    result = summarize()
    if result['status'] != 'passed':
        raise ValueError('Study incomplete')
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['check', 'run', 'parity', 'worker', 'summarize'])
    parser.add_argument('--arm')
    parser.add_argument('--round', type=int)
    parser.add_argument('--work', type=Path)
    args = parser.parse_args()
    cfg = load_config()
    try:
        if args.mode == 'check':
            rows, _ = checked_inputs(cfg)
            print(json.dumps({'status': 'passed', 'arms': len(cfg['arms']), 'images': len(rows)}))
        elif args.mode == 'parity':
            write(ROOT / 'parity.json', parity(cfg))
        elif args.mode == 'worker':
            arm = next(a for a in cfg['arms'] if a['id'] == args.arm)
            write(args.work / 'result.json', worker(cfg, arm, args.round, args.work))
        elif args.mode == 'run':
            result = run(cfg)
            write(ROOT / 'run-status.json', {'status': 'passed', 'job_id': os.environ.get('SLURM_JOB_ID'), 'finished_at': now(), 'workers': result['completed_workers']})
        else:
            print(json.dumps(summarize(), indent=2))
    except Exception as exc:
        if args.mode == 'run':
            write(ROOT / 'run-status.json', {'status': 'failed', 'job_id': os.environ.get('SLURM_JOB_ID'), 'finished_at': now(), 'error': str(exc), 'traceback': traceback.format_exc()})
            summarize()
        raise


if __name__ == '__main__':
    main()
