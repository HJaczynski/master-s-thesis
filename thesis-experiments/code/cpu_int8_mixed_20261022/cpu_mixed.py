"""CPU INT8 follow-up (cpu-int8-mixed-20261022): why INT8 trails BF16, and mixed INT8/BF16.

Reuses the verified cpu_runtimes_20261021.cpu_study implementation (preparation, conversion,
calibration, accuracy with gates, timing, summaries) with this study's protocol, and adds:
  * validation: 500 adaptation12000 images (never development1000) for accuracy-aware quantisation;
  * quantize-headfloat / quantize-aac: INT8 with the head kept floating, and NNCF accuracy control;
  * profile.<arm>.<threads>: OpenVINO PERF_COUNT per-layer times on the 128 timing images.
Requires a Slurm CPU allocation for every mode except `plan`. No downloads, training or val2017.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys
import time
import traceback
import uuid

HERE = Path(__file__).resolve().parent
RUNTIME = HERE.parent
BASE = RUNTIME / 'small_detectors_20261018'
PREVIOUS = RUNTIME / 'cpu_runtimes_20261021'
if str(PREVIOUS) not in sys.path:
    sys.path.insert(0, str(PREVIOUS))
import cpu_study as base  # noqa: E402  (also puts small_detectors_20261018 and runtime on sys.path)
from study_common import read, write, sha, allocation_gate, decision  # noqa: E402

PROTOCOL = read(HERE / 'protocol.json')
base.PROTOCOL, base.ARMS, base.GRAPH_STAGE = PROTOCOL, PROTOCOL['arms'], PROTOCOL['graph_stages']
ARMS = PROTOCOL['arms']
OPENVINO_ARMS = [a for a in PROTOCOL['case_arms']['yolo'] if ARMS[a]['runtime'] == 'openvino']


def identity(cfg, case):
    value = base.identity(cfg, case)
    data = Path(cfg['data'])
    extra = [Path(cfg['nncf_environment']) / 'freeze-with-pycocotools.txt', data / 'training-images.json',
             data / 'annotations/training.json']
    value['files'].update({str(p.resolve()): sha(p) for p in extra})
    return value


def stage_sequence(case):
    stages = ['prepare', 'convert', 'calibration', 'validation', 'quantize-all', 'quantize-headfloat', 'quantize-aac']
    arms = base.case_arms(case)
    for threads in (4, 1):
        stages += [f'accuracy.{arm}.{threads}' for arm in arms]
    for threads in (4, 1):
        stages += [f'profile.{arm}.{threads}' for arm in arms if ARMS[arm]['runtime'] == 'openvino']
    pairs = [(arm, threads) for arm in arms for threads in PROTOCOL['cpu_threads']]
    for r in range(PROTOCOL['timing_rounds']):
        order = list(pairs)
        random.Random(PROTOCOL['seed'] + r).shuffle(order)
        stages += [f'timing.{arm}.{threads}.{r}' for arm, threads in order]
    return stages


# ---------------------------------------------------------------- new stages
def stage_validation(cfg, case, work):
    import numpy as np
    from PIL import Image
    from models import preprocess
    data = Path(cfg['data'])
    manifest = read(data / 'training-manifest.json')
    report = read(data / 'training-images.json')
    if not report.get('complete') or report.get('storage') not in (None, {}):
        raise ValueError('Training image report incomplete or not stored as files')
    records = {v['id']: v for v in report['images']}
    ids = sorted(r['id'] for r in manifest['images'])
    if set(ids) - set(records):
        raise ValueError('Training report misses manifest images')
    chosen = sorted(random.Random(PROTOCOL['seed']).sample(ids, PROTOCOL['validation_images']))
    development = {r['id'] for r in read(data / 'development-manifest.json')['images']}
    calibration = {r['id'] for r in read(cfg['calibration_manifest'])['images']}
    if set(chosen) & (development | calibration):
        raise ValueError('Validation subset overlaps development or calibration')
    tensors, meta = [], []
    for image_id in chosen:
        record = records[image_id]
        path = data / 'training' / record['file_name']
        if sha(path) != record['sha256']:
            raise ValueError(f'Training image changed: {path}')
        with Image.open(path) as im:
            rgb = im.convert('RGB')
        meta.append({'id': image_id, 'width': rgb.size[0], 'height': rgb.size[1], 'file_name': record['file_name']})
        tensors.append(preprocess(rgb, case['model'], case['size']))
    stacked = np.concatenate(tensors, axis=0)
    encoded = np.rint(stacked * 255.).clip(0, 255).astype(np.uint8)
    if not np.array_equal(encoded.astype(np.float32) / 255., stacked):
        raise ValueError('Validation tensors are not exactly uint8/255')
    tensor_path = work / 'validation-u8.npy'
    np.save(tensor_path, encoded)
    annotations = read(data / 'annotations/training.json')
    keep = set(chosen)
    subset = {'images': [im for im in annotations['images'] if im['id'] in keep],
              'annotations': [a for a in annotations['annotations'] if a['image_id'] in keep],
              'categories': annotations['categories']}
    if len(subset['images']) != len(chosen):
        raise ValueError('Training annotations miss validation images')
    annotation_path = work / 'validation-annotations.json'
    write(annotation_path, subset)
    return {'split': 'adaptation12000', 'seed': PROTOCOL['seed'], 'images': meta, 'tensors': str(tensor_path),
            'encoding': 'uint8/255', 'tensors_sha256': sha(tensor_path), 'annotations': str(annotation_path),
            'annotation_count': len(subset['annotations'])}


def stage_quantize(cfg, case, root, work, mode):
    import ov_backend
    calibration = base.require(root, 'calibration')
    fp32 = base.require(root, 'convert')['xml']
    command = [cfg['nncf_python'], str(HERE / 'quantize_mixed.py'), '--xml', fp32,
               '--calibration', calibration['tensors'], '--calibration-encoding', calibration['encoding'],
               '--calibration-sha256', calibration['tensors_sha256'], '--output', str(work / 'int8.xml'),
               '--mode', mode, '--subset-size', str(PROTOCOL['nncf']['subset_size']),
               '--receipt', str(work / 'nncf.json'), '--expected', json.dumps(cfg['expected_nncf_packages'])]
    if mode == 'headfloat':
        command += ['--head-index', str(base.head_index(base.require(root, 'prepare')['onnx']))]
    if mode == 'aac':
        validation = base.require(root, 'validation')
        write(work / 'validation.json', {k: validation[k] for k in ('tensors', 'encoding', 'tensors_sha256', 'images', 'annotations')})
        command += ['--validation', str(work / 'validation.json'), '--base', str(BASE), '--model', case['model'],
                    '--size', str(case['size']), '--max-drop', str(PROTOCOL['aac_max_drop'])]
    result = subprocess.run(command, capture_output=True, text=True)
    (work / 'nncf.log').write_text(result.stdout + '\n--- stderr ---\n' + result.stderr, encoding='utf-8')
    if result.returncode != 0:
        raise RuntimeError(f'NNCF quantisation failed ({result.returncode}): {result.stderr[-2500:]}')
    receipt = read(work / 'nncf.json')
    evidence = {}
    for hint in ('f32', 'bf16'):
        _, evidence[hint], layers = ov_backend.compile_cpu(work / 'int8.xml', 4, hint)
        write(work / f'runtime-layers-{hint}-4.json', layers)
    if evidence['f32']['runtime']['compute_int8_layers'] == 0:
        raise ValueError('No INT8 compute layers in the compiled runtime graph')
    return {'xml': str(work / 'int8.xml'), 'nncf': receipt, 'runtime_evidence_4': evidence,
            'bytes': ov_backend.ir_bytes(work / 'int8.xml')}


def stage_profile(cfg, case, root, work, arm, threads):
    import run as base_run
    import ov_profile
    from models import preprocess
    rows, loaded = base_run.images(cfg, 'development', PROTOCOL['timing_images'])
    tensors = [preprocess(im, case['model'], case['size']) for im in loaded]
    xml = base.graph_path(root, arm)
    summary, nodes = ov_profile.profile(xml, threads, ARMS[arm]['precision_hint'], tensors, PROTOCOL['warmup'])
    write(work / 'profile-nodes.json', nodes)
    return {'profile': summary, 'graph': str(xml), **base.graph_digest(xml)}


# ---------------------------------------------------------------- worker / orchestration
def worker(cfg, case, root, stage):
    import run as base_run
    allocation_gate(case['target'])
    if identity(cfg, case) != read(root / 'identity.json'):
        raise ValueError('Inputs, runtime or settings changed')
    if (root / 'completed' / f'{stage}.json').exists():
        base.require(root, stage)
        print('Already passed:', stage, flush=True)
        return
    pieces = stage.split('.')
    threads = int(pieces[2]) if pieces[0] in ('accuracy', 'timing', 'profile') else 4
    work = root / 'attempts' / stage / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-' + uuid.uuid4().hex[:8])
    work.mkdir(parents=True, exist_ok=False)
    report = {'status': 'running', 'stage': stage, 'work': str(work)}
    write(work / 'status.json', report)
    try:
        report['hardware'] = base_run.configure_worker(case, threads)
        if stage == 'prepare':
            value = base.stage_prepare(cfg, case, work)
        elif stage == 'convert':
            value = base.stage_convert(root, work)
        elif stage == 'calibration':
            value = base.stage_calibration(cfg, case, work)
        elif stage == 'validation':
            value = stage_validation(cfg, case, work)
        elif stage.startswith('quantize-'):
            value = stage_quantize(cfg, case, root, work, stage.split('-', 1)[1])
        elif pieces[0] == 'accuracy':
            value = base.stage_accuracy(cfg, case, root, work, pieces[1], threads)
        elif pieces[0] == 'profile':
            value = stage_profile(cfg, case, root, work, pieces[1], threads)
        elif pieces[0] == 'timing':
            value = base.stage_timing(cfg, case, root, work, pieces[1], threads, int(pieces[3]))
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


def summarize(cfg, case, root):
    summary = base.summarize(cfg, case, root)
    results = summary['results']
    for row in results:
        ref = next((r for r in results if r['arm'] == 'ov-bf16' and r['threads'] == row['threads']
                    and r['status'] == 'passed'), None)
        if ref and row is not ref and row['status'] == 'passed':
            row['comparison_to_ov-bf16'] = decision(ref, row)
        if ARMS[row['arm']]['runtime'] == 'openvino':
            try:
                p = base.require(root, f"profile.{row['arm']}.{row['threads']}")['profile']
                row['profile'] = {'sum_of_layer_means_ms': p['sum_of_layer_means_ms'],
                                  'by_node_type_top': dict(list(p['by_node_type'].items())[:8]),
                                  'by_exec_type_top': dict(list(p['by_exec_type'].items())[:8])}
            except Exception as error:
                row['profile'] = {'status': f'missing: {error}'}
    quantization = {}
    for stage in ('quantize-all', 'quantize-headfloat', 'quantize-aac'):
        try:
            q = base.require(root, stage)
            quantization[stage] = {'nncf': {k: v for k, v in q['nncf'].items() if k != 'validation_evaluations'},
                                   'validation_evaluations': q['nncf'].get('validation_evaluations'),
                                   'runtime_f32_4': q['runtime_evidence_4']['f32']['runtime'],
                                   'runtime_bf16_4': q['runtime_evidence_4']['bf16']['runtime'], 'bytes': q['bytes']}
        except Exception as error:
            quantization[stage] = {'status': f'missing: {error}'}
    summary['quantization'] = quantization
    write(root / 'summary.json', summary)
    return summary


def study_table(cfg):
    fmt = lambda v, s=2: '' if v is None else f'{v:.{s}f}'  # noqa: E731
    lines = ['| Case | Arm | Threads | Status | AP | AP-small | E2E ms | Net ms | INT8/BF16/AMX of compute | vs ORT FP32 | vs OV BF16 | Profile sum ms |',
             '|---|---|---:|---|---:|---:|---:|---:|---|---|---|---:|']
    for case in PROTOCOL['cases']:
        path = Path(cfg['study_root']) / 'results' / case['id'] / 'summary.json'
        if not path.exists():
            lines.append(f"| {case['id']} | - | - | not run |" + ' |' * 8)
            continue
        for r in read(path)['results']:
            acc, ev = r.get('accuracy') or {}, r.get('runtime_evidence') or {}
            layers = f"{ev.get('compute_int8_layers')}/{ev.get('compute_bf16_layers')}/{ev.get('compute_amx_primitives')} of {ev.get('compute_layers')}" if ev else ''

            def verdict(key):
                c = r.get(key)
                return '' if not c else f"{c['latency_ratio']:.3f}x, {c['delta_AP_points']:+.2f} AP, {c['delta_APsmall_points']:+.2f} APs"
            prof = (r.get('profile') or {}).get('sum_of_layer_means_ms')
            lines.append(f"| {case['id']} | {r['arm']} | {r['threads']} | {r['status']} | {fmt(acc.get('AP') and 100 * acc['AP'])} | "
                         f"{fmt(acc.get('APsmall') and 100 * acc['APsmall'])} | {fmt(r.get('median_ms'), 3)} | {fmt(r.get('median_network_ms'), 3)} | "
                         f"{layers} | {verdict('comparison_to_ort-fp32')} | {verdict('comparison_to_ov-bf16')} | {fmt(prof, 3)} |")
    text = ('# cpu-int8-mixed-20261022 development results\n\nAP on train2017 development1000; timing on its first 128 images, '
            'median of five round medians. Profile sums are PERF_COUNT diagnostics, not wall time.\n\n' + '\n'.join(lines) + '\n')
    out = Path(cfg['study_root']) / 'results' / 'study-summary.md'
    out.write_text(text, encoding='utf-8')
    return out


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
            threads = pieces[2] if pieces[0] in ('accuracy', 'timing', 'profile') else '4'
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
    case = base.case_by_id(args.case)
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
