"""CPU deployment study v2 (cpu-deploy-v2-20261026) on stud-3: INT8 presets, calibration sweep, ISA-capped edge modes,
YOLO26 NMS-free deployment and resolution baselines for YOLO26n/YOLO11n/YOLO26s/YOLO11s at 640.

Reuses cpu_runtimes_20261021/cpu_study.py by import, exactly as cpu_int8_mixed_20261022 and p2_eval_cpu_20261024 do:
stage_prepare (copy + hash of the source ONNX graph and its accuracy receipt), stage_convert (OpenVINO FP32 IR),
stage_accuracy (frozen loader / preprocess / output rows / frozen scorer, ORT reproduction gate, OV-FP32 runtime gate)
and stage_timing (20 warm-ups, 3 passes x 128 development images, per-stage stamps, >5 AP loss blocks timing) are the
verified P1a implementations, unchanged. This study's protocol, arm table and graph resolution are bound into that
module per process (base.PROTOCOL / base.ARMS / base.graph_path / base.source_root).

New here: streaming calibration supersets (calibration500 + seeded adaptation12000), NNCF MIXED vs PERFORMANCE
(quantize_v2.py in the NNCF venv) with a FakeQuantize symmetry audit, a predeclared preset decision, the calibration
sweep, ISA-capped stages (ONEDNN_MAX_CPU_ISA + OV_CPU_MAX_ISA) with a fail-closed execution-graph gate, YOLO26 end2end
and resolution exports with export gates against native Ultralytics, per-class AP, P1a reproduction gates, PERF_COUNT
profiles (cpu_int8_mixed_20261022/ov_profile.py) and accuracy-latency tables.

Every mode except `plan` requires a Slurm CPU allocation (CUDA hidden). No downloads, no training, no val2017.
"""
from __future__ import annotations
import argparse
import csv
from collections import Counter
from datetime import datetime, timezone
import importlib.metadata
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
for entry in (RUNTIME / 'cpu_runtimes_20261021', RUNTIME / 'cpu_int8_mixed_20261022', HERE):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))
import cpu_study as base  # noqa: E402  (also puts small_detectors_20261018, conference_2026 and the runtime root on sys.path)
from study_common import read, write, sha, allocation_gate, cpu_signature, decision  # noqa: E402
import deploy_ov  # noqa: E402

PROTOCOL = read(HERE / 'protocol.json')
ARMS = {}
STAGE_THREADS = ('accuracy', 'timing', 'profile')


# ---------------------------------------------------------------- protocol binding
def protocol_path(cfg):
    return Path(cfg['protocol']) if cfg.get('protocol') else HERE / 'protocol.json'


def configure(cfg):
    """Load this study's protocol (settings['protocol'] overrides the packaged file, e.g. for local tests)."""
    global PROTOCOL
    PROTOCOL = read(protocol_path(cfg))
    base.PROTOCOL = PROTOCOL
    base.source_root = source_root
    base.graph_path = graph_path
    return PROTOCOL


def bind_case(case):
    """Bind this case's arm table into the reused module (Predictor / stage_timing read base.ARMS[arm])."""
    global ARMS
    ARMS = arm_table(case)
    base.ARMS = ARMS
    return ARMS


def case_by_id(case_id):
    return next(c for c in PROTOCOL['cases'] if c['id'] == case_id)


def case_root(cfg, case):
    return Path(cfg['study_root']) / 'results' / case['id']


def source_root(cfg, case):
    """Source of the 640 o2m ONNX graph: the previous study, or this case's own export stage (YOLO11s)."""
    if case.get('graph_source') == 'export':
        return case_root(cfg, case)
    return Path(cfg['source_study_root']) / 'results' / case['source_case']


def p1a_root(cfg, case):
    return Path(cfg['p1a_study_root']) / 'results' / case['p1a_case']


def arm_table(case):
    P = PROTOCOL
    bf16 = P.get('bf16_hint', 'bf16')
    arms = {}
    for name, spec in P['main_arms'].items():
        arms[name] = dict(spec, group='main', threads=[4, 1])
    base_n = P['calibration']['base_images']
    for n in P['calibration']['sweep_sizes']:
        if n != base_n:
            arms[f'ov-int8-best-c{n}'] = {'runtime': 'openvino', 'graph': f'int8-best-c{n}-ir', 'precision_hint': 'f32',
                                          'timed': False, 'group': 'sweep', 'calibration_images': n, 'preset': 'best',
                                          'threads': [4]}
    if case.get('e2e'):
        arms['ort-fp32-e2e'] = {'runtime': 'onnxruntime', 'graph': 'e2e-onnx', 'precision_hint': None, 'timed': False,
                                'group': 'e2e', 'threads': [4]}
        arms['ov-fp32-e2e'] = {'runtime': 'openvino', 'graph': 'e2e-ir', 'precision_hint': 'f32', 'timed': False,
                               'group': 'e2e', 'threads': [4]}
        arms['ov-bf16-e2e'] = {'runtime': 'openvino', 'graph': 'e2e-ir', 'precision_hint': bf16, 'timed': True,
                               'group': 'e2e', 'threads': [4, 1]}
    for s in case.get('resolutions', []):
        arms[f'ort-fp32-r{s}'] = {'runtime': 'onnxruntime', 'graph': f'r{s}-onnx', 'precision_hint': None, 'size': s,
                                  'timed': False, 'group': 'resolution', 'threads': [4]}
        arms[f'ov-bf16-r{s}'] = {'runtime': 'openvino', 'graph': f'r{s}-ir', 'precision_hint': bf16, 'size': s,
                                 'timed': True, 'group': 'resolution', 'threads': [4, 1]}
    for mode in P['edge_modes']:
        for kind, k in P['edge_arm_kinds'].items():
            arms[f'edge-{mode}-ov-{kind}'] = dict({'runtime': 'openvino', 'graph': k['graph'], 'precision_hint': 'f32',
                                                   'timed': True, 'group': 'edge', 'isa_mode': mode, 'kind': kind,
                                                   'unrestricted': k['unrestricted'], 'threads': [4, 1]},
                                                  **({'preset': k['preset'], 'calibration_images': base_n} if 'preset' in k else {}))
    return arms


def native_stages(case):
    out = []
    if case.get('graph_source') == 'export':
        out.append(('accuracy.native.4', case['size'], 'native'))
    if case.get('e2e'):
        out.append(('accuracy.native-o2o.4', case['size'], 'o2o'))
    out += [(f'accuracy.native-r{s}.4', s, 'native') for s in case.get('resolutions', [])]
    return out


def stage_sequence(case):
    P = PROTOCOL
    arms = arm_table(case)
    stages = []
    if case.get('graph_source') == 'export':
        stages += ['export', 'accuracy.native.4']
    stages += ['prepare', 'convert', 'calibration'] + [f'quantize-{p}' for p in P['presets']]
    main = [a for a, v in arms.items() if v['group'] == 'main']
    for threads in (4, 1):
        stages += [f'accuracy.{a}.{threads}' for a in main]
    stages.append('decide-preset')
    for a, v in arms.items():
        if v['group'] == 'sweep':
            stages += [f"quantize-best-c{v['calibration_images']}", f'accuracy.{a}.4']
    if case.get('e2e'):
        stages += ['export-e2e', 'accuracy.native-o2o.4', 'accuracy.ort-fp32-e2e.4', 'convert-e2e',
                   'accuracy.ov-fp32-e2e.4', 'accuracy.ov-bf16-e2e.4', 'accuracy.ov-bf16-e2e.1']
    for s in case.get('resolutions', []):
        stages += [f'export-r{s}', f'accuracy.native-r{s}.4', f'accuracy.ort-fp32-r{s}.4', f'convert-r{s}',
                   f'accuracy.ov-bf16-r{s}.4', f'accuracy.ov-bf16-r{s}.1']
    for threads in (4, 1):
        stages += [f'profile.{a}.{threads}' for a in P['profile_arms']]
    for mode in P['edge_modes']:
        stages.append(f'isa-probe.{mode}')
        stages += [f'accuracy.edge-{mode}-ov-{k}.{t}' for k in P['edge_arm_kinds'] for t in (4, 1)]
    pairs = [(a, t) for a, v in arms.items() if v['timed'] for t in P['cpu_threads']]
    for r in range(P['timing_rounds']):
        order = list(pairs)
        random.Random(P['seed'] + r).shuffle(order)
        stages += [f'timing.{a}.{t}.{r}' for a, t in order]
    return stages


def case_for_arm(case, arm):
    return dict(case, size=ARMS[arm].get('size', case['size']))


def chosen_preset(root):
    return base.require(root, 'decide-preset')['chosen']


def resolve_arm(root, arm):
    """'ov-int8-best' -> 'ov-int8-<chosen preset>' (the unrestricted reference of the capped INT8 arms)."""
    return f'ov-int8-{chosen_preset(root)}' if arm == 'ov-int8-best' else arm


GRAPHS = {'source': ('prepare', 'onnx'), 'fp32-ir': ('convert', 'xml'), 'int8-mixed-ir': ('quantize-mixed', 'xml'),
          'int8-perf-ir': ('quantize-perf', 'xml'), 'e2e-onnx': ('export-e2e', 'graph'), 'e2e-ir': ('convert-e2e', 'xml')}


def graph_stage(root, graph):
    if graph == 'int8-best-ir':
        return f'quantize-{chosen_preset(root)}', 'xml'
    if graph.startswith('int8-best-c'):
        return 'quantize-best-c' + graph[len('int8-best-c'):-len('-ir')], 'xml'
    if graph.startswith('r') and graph.endswith('-onnx'):
        return 'export-' + graph[:-len('-onnx')], 'graph'
    if graph.startswith('r') and graph.endswith('-ir'):
        return 'convert-' + graph[:-len('-ir')], 'xml'
    return GRAPHS[graph]


def graph_path(root, arm):
    stage, key = graph_stage(root, ARMS[arm]['graph'])
    return Path(base.require(root, stage)[key])


# ---------------------------------------------------------------- identity
def validate_splits(cfg):
    """study_common.validate_splits with the split counts taken from the protocol (tests use small splits)."""
    import hashlib
    data = Path(cfg['data'])
    counts = PROTOCOL['data_counts']
    values = {}
    for split, path in (('training', data / 'training-manifest.json'), ('development', data / 'development-manifest.json'),
                        ('calibration', Path(cfg['calibration_manifest']))):
        manifest = read(path)
        ids = [r['id'] for r in manifest['images']]
        if manifest.get('source') != 'train2017' or manifest.get('split') != split:
            raise ValueError(f'Wrong dataset/split: {split}')
        if len(ids) != counts[split] or len(set(ids)) != counts[split]:
            raise ValueError(f'Wrong count/duplicates: {split}')
        if any(r['file_name'] != f"{r['id']:012d}.jpg" for r in manifest['images']):
            raise ValueError('Unexpected or unsafe COCO filename')
        values[split] = ids
    if any(set(values[a]) & set(values[b]) for a, b in [('training', 'development'), ('training', 'calibration'),
                                                        ('development', 'calibration')]):
        raise ValueError('Calibration, development and adaptation overlap')
    ann = read(data / 'annotations/development.json')
    if set(values['development']) != {r['id'] for r in ann['images']}:
        raise ValueError('Annotation membership mismatch')
    return {'development': values['development'], 'counts': {k: len(v) for k, v in values.items()},
            'id_list_sha256': {k: hashlib.sha256(json.dumps(v).encode()).hexdigest() for k, v in values.items()}}


def identity_paths(cfg, case):
    data = Path(cfg['data'])
    paths = []
    if case.get('graph_source') == 'study':
        src = source_root(cfg, case)
        paths += [Path(read(src / 'completed' / 'export.json')['graph']), src / 'completed' / 'export.json',
                  src / 'completed' / f"{case['source_accuracy']}.json"]
    paths.append(Path(cfg['weights'][case['model']]))
    receipt = (cfg.get('weight_receipts') or {}).get(case['model'])
    if receipt:
        paths.append(Path(receipt))
    if case.get('p1a_case'):
        p1 = p1a_root(cfg, case)
        for arm in sorted(set(PROTOCOL['p1a_reproduction']['arms'].values())):
            paths += [p1 / 'completed' / f'accuracy.{arm}.{t}.json' for t in PROTOCOL['cpu_threads']]
        paths += [p1 / 'completed' / 'calibration.json', p1 / 'completed' / 'quantize-all.json', p1 / 'summary.json']
    paths += [Path(p) for p in cfg['environment_files']]
    paths += [Path(cfg['calibration_manifest']), Path(cfg['image_report']), data / 'training-manifest.json',
              data / 'training-images.json', data / 'development-manifest.json', data / 'development-images.json',
              data / 'annotations/development.json', protocol_path(cfg)]
    paths += sorted(p for p in RUNTIME.rglob('*') if p.is_file() and p.suffix in ('.py', '.json', '.sh')
                    and '__pycache__' not in p.parts)
    return paths


def identity(cfg, case):
    splits = validate_splits(cfg)
    versions = {d.metadata['Name'].lower(): d.version for d in importlib.metadata.distributions()}
    for name, expected in cfg['expected_packages'].items():
        if versions.get(name) != expected:
            raise ValueError(f'Pinned package differs: {name}: {versions.get(name)} != {expected}')
    return {'case': case, 'arms': arm_table(case), 'settings': cfg, 'splits': splits,
            'files': {str(p.resolve()): sha(p) for p in identity_paths(cfg, case)}, 'packages': versions,
            'python': sys.version, 'executable': sys.executable}


# ---------------------------------------------------------------- gates
def parity(name, reference, candidate, limits):
    d_ap = 100 * (candidate['AP'] - reference['AP'])
    d_small = 100 * (candidate['APsmall'] - reference['APsmall'])
    record = {'gate': name, 'reference_AP': reference['AP'], 'candidate_AP': candidate['AP'],
              'reference_APsmall': reference['APsmall'], 'candidate_APsmall': candidate['APsmall'],
              'delta_AP_points': d_ap, 'delta_APsmall_points': d_small,
              'max_ap': limits['max_ap'], 'max_apsmall': limits['max_apsmall']}
    if abs(d_ap) > limits['max_ap'] or abs(d_small) > limits['max_apsmall']:
        raise ValueError(f'Gate {name} failed: {json.dumps(record)}')
    return dict(record, passed=True)


def decide_rule(mixed, perf, rule):
    """Predeclared preset choice from development AP / AP-small at 4 threads and 500 calibration images."""
    d_ap = 100 * (perf['AP'] - mixed['AP'])
    d_small = 100 * (perf['APsmall'] - mixed['APsmall'])
    if abs(d_ap) > rule['ap_tie_points']:
        return ('perf' if d_ap > 0 else 'mixed'), 'AP', d_ap, d_small
    if abs(d_small) > rule['apsmall_tie_points']:
        return ('perf' if d_small > 0 else 'mixed'), 'AP-small', d_ap, d_small
    return rule['default'], 'tie -> default', d_ap, d_small


def runtime_layers(receipt):
    paths = [p for p in receipt['outputs'] if Path(p).name == 'runtime-layers.json']
    if len(paths) != 1:
        raise ValueError('Receipt has no unique runtime-layers.json')
    return read(paths[0])


def unrestricted_layers(root, arm, threads):
    return runtime_layers(base.require(root, f'accuracy.{resolve_arm(root, arm)}.{threads}'))


# ---------------------------------------------------------------- calibration
def subset_indices(sizes, base_n, total, seed):
    """Nested index sets: sizes < base are seeded samples of 0..base-1 (each nested in the next larger one);
    sizes >= base are prefixes (calibration500 first, then the seeded adaptation12000 extension)."""
    out = {}
    pool = list(range(base_n))
    for k, size in enumerate(sorted((s for s in sizes if s < base_n), reverse=True)):
        pool = sorted(random.Random(seed + 1 + k).sample(pool, size))
        out[str(size)] = pool
    for size in sizes:
        if size >= base_n:
            if size > total:
                raise ValueError(f'Sweep size {size} exceeds the superset ({total})')
            out[str(size)] = list(range(size))
    return out


def calibration_plan(cfg):
    P = PROTOCOL['calibration']
    data = Path(cfg['data'])
    cal_rows = read(cfg['calibration_manifest'])['images'][:P['base_images']]
    if len(cal_rows) != P['base_images']:
        raise ValueError('calibration500 manifest is smaller than the base calibration size')
    train_rows = {r['id']: r for r in read(data / 'training-manifest.json')['images']}
    extra = random.Random(P['seed']).sample(sorted(train_rows), P['superset_images'] - P['base_images'])
    development = {r['id'] for r in read(data / 'development-manifest.json')['images']}
    calibration = {r['id'] for r in cal_rows}
    if set(extra) & (development | calibration) or len(set(extra)) != len(extra):
        raise ValueError('Calibration extension overlaps development/calibration or repeats an image')
    entries = [('calibration500', r) for r in cal_rows] + [('adaptation12000', train_rows[i]) for i in extra]
    return entries, subset_indices(P['sweep_sizes'], P['base_images'], P['superset_images'], P['seed'])


def stage_calibration(cfg, case, work):
    import hashlib
    import numpy as np
    from PIL import Image
    from models import preprocess
    data = Path(cfg['data'])
    entries, subsets = calibration_plan(cfg)
    cal_records = {v['id']: v for v in read(cfg['image_report'])['images']}
    report = read(data / 'training-images.json')
    if not report.get('complete') or report.get('storage') not in (None, {}):
        raise ValueError('Training image report incomplete or not stored as files')
    train_records = {v['id']: v for v in report['images']}
    size = case['size']
    path = work / 'calibration-u8.npy'
    out = np.lib.format.open_memmap(path, mode='w+', dtype=np.uint8, shape=(len(entries), 3, size, size))
    meta = []
    for i, (split, row) in enumerate(entries):
        if split == 'calibration500':
            record, file = cal_records[row['id']], Path(cfg['calibration_images']) / row['file_name']
        else:
            record = train_records[row['id']]
            file = data / 'training' / record['file_name']
        if sha(file) != record['sha256']:
            raise ValueError(f'Calibration image changed: {file}')
        with Image.open(file) as im:
            rgb = im.convert('RGB')
        if 'width' in row and rgb.size != (row['width'], row['height']):
            raise ValueError(f'Decoded size differs from the manifest: {file}')
        tensor = preprocess(rgb, case['model'], size)
        encoded = np.rint(tensor * 255.).clip(0, 255).astype(np.uint8)
        if tensor.dtype != np.float32 or not np.array_equal(encoded.astype(np.float32) / 255., tensor):
            raise ValueError('Calibration tensor is not exactly uint8/255')
        out[i] = encoded[0]
        meta.append({'index': i, 'split': split, 'id': row['id']})
        if (i + 1) % 250 == 0:
            print(f'Calibration {i + 1}/{len(entries)}', flush=True)
    out.flush()
    base_n = PROTOCOL['calibration']['base_images']
    header = io_header(np, (base_n, 3, size, size))
    first = hashlib.sha256(header + np.ascontiguousarray(out[:base_n]).tobytes()).hexdigest()
    del out
    value = {'tensors': str(path), 'encoding': 'uint8/255', 'shape': [len(entries), 3, size, size],
             'tensors_sha256': sha(path), 'images': meta, 'subsets': subsets,
             'calibration_ids': [m['id'] for m in meta[:base_n]], 'base_block_as_npy_sha256': first,
             'policy': PROTOCOL['calibration']['policy']}
    if case.get('p1a_case'):
        p1a = base.require(p1a_root(cfg, case), 'calibration')
        if p1a['calibration_ids'] != value['calibration_ids']:
            raise ValueError('Calibration500 order differs from the P1a calibration receipt')
        value['p1a_calibration_ids_match'] = True
        value['p1a_tensor_file_sha_match'] = p1a.get('tensors_sha256') == first
    return value


def io_header(np, shape):
    import io
    buffer = io.BytesIO()
    np.lib.format.write_array_header_1_0(buffer, {'descr': np.lib.format.dtype_to_descr(np.dtype(np.uint8)),
                                                  'fortran_order': False, 'shape': tuple(shape)})
    return buffer.getvalue()


# ---------------------------------------------------------------- quantisation
def stage_quantize(cfg, case, root, work, preset, count):
    import ov_backend
    calibration = base.require(root, 'calibration')
    fp32 = base.require(root, 'convert')['xml']
    indices = calibration['subsets'][str(count)]
    write(work / 'indices.json', indices)
    command = [cfg['nncf_python'], str(HERE / 'quantize_v2.py'), '--xml', fp32, '--calibration', calibration['tensors'],
               '--encoding', calibration['encoding'], '--calibration-sha256', calibration['tensors_sha256'],
               '--indices', str(work / 'indices.json'), '--preset', PROTOCOL['presets'][preset],
               '--output', str(work / 'int8.xml'), '--receipt', str(work / 'nncf.json'),
               '--expected', json.dumps(cfg['expected_nncf_packages'])]
    result = subprocess.run(command, capture_output=True, text=True)
    (work / 'nncf.log').write_text(result.stdout + '\n--- stderr ---\n' + result.stderr, encoding='utf-8')
    if result.returncode != 0:
        raise RuntimeError(f'NNCF quantisation failed ({result.returncode}): {result.stderr[-2500:]}')
    receipt = read(work / 'nncf.json')
    _, evidence, layers = ov_backend.compile_cpu(work / 'int8.xml', 4, 'f32')
    write(work / 'runtime-layers-f32-4.json', layers)
    if evidence['runtime']['compute_int8_layers'] == 0:
        raise ValueError('No INT8 compute layers in the compiled runtime graph')
    audit = deploy_ov.fq_audit(work / 'int8.xml')
    if preset == 'perf' and audit['activation_fq'].get('asymmetric', 0):
        raise ValueError(f'PERFORMANCE preset produced asymmetric activation quantisers: {audit}')
    value = {'xml': str(work / 'int8.xml'), 'preset': preset, 'nncf_preset': PROTOCOL['presets'][preset],
             'calibration_images': count, 'nncf': receipt, 'runtime_evidence_f32_4': evidence, 'fq_audit': audit,
             'bytes': ov_backend.ir_bytes(work / 'int8.xml')}
    if case.get('p1a_case') and preset == 'mixed' and count == PROTOCOL['calibration']['base_images']:
        p1a = base.require(p1a_root(cfg, case), 'quantize-all')['nncf']
        value['p1a_quantize_all_identical_ir'] = (p1a.get('xml_sha256') == receipt['xml_sha256']
                                                  and p1a.get('bin_sha256') == receipt['bin_sha256'])
    return value


def stage_decide(root):
    mixed = base.require(root, 'accuracy.ov-int8-mixed.4')['accuracy']
    perf = base.require(root, 'accuracy.ov-int8-perf.4')['accuracy']
    chosen, reason, d_ap, d_small = decide_rule(mixed, perf, PROTOCOL['decide_preset'])
    return {'chosen': chosen, 'reason': reason, 'delta_AP_perf_minus_mixed': d_ap,
            'delta_APsmall_perf_minus_mixed': d_small, 'rule': PROTOCOL['decide_preset']['rule'],
            'mixed': {k: mixed[k] for k in ('AP', 'APsmall')}, 'perf': {k: perf[k] for k in ('AP', 'APsmall')}}


# ---------------------------------------------------------------- accuracy / timing / profile wrappers
def stage_accuracy(cfg, case, root, work, arm, threads):
    import deploy_export
    spec = ARMS[arm]
    mode = spec.get('isa_mode')
    if mode:
        base.require(root, f'isa-probe.{mode}')
    value = base.stage_accuracy(cfg, case_for_arm(case, arm), root, work, arm, threads)
    annotations = read(Path(cfg['data']) / 'annotations/development.json')
    # value['accuracy'] is the frozen scorer's result (computed inside base.stage_accuracy); the per-class COCOeval
    # must reproduce its 12 statistics exactly.
    stats, per_class = deploy_export.coco_with_classes(annotations, read(work / 'predictions.json'), value['image_ids'])
    if stats != value['accuracy']:
        raise ValueError(f"Per-class scoring disagrees with the frozen scorer: {stats} != {value['accuracy']}")
    metrics = value['accuracy']
    value.update(per_class=per_class, arm_spec=spec, size=case_for_arm(case, arm)['size'], gates={})
    gates = value['gates']
    P = PROTOCOL
    p1a_arm = P['p1a_reproduction']['arms'].get(arm)
    if case.get('p1a_case') and p1a_arm:
        reference = base.require(p1a_root(cfg, case), f'accuracy.{p1a_arm}.{threads}')
        if reference['image_ids'] != value['image_ids']:
            raise ValueError('Development image order differs from P1a')
        gates['p1a_reproduction'] = dict(parity(f'P1a {p1a_arm} reproduction', reference['accuracy'], metrics,
                                                P['p1a_reproduction']), p1a_arm=p1a_arm)
    if arm.startswith('ort-fp32-r'):
        gates['export'] = parity('export (ORT vs native)', base.require(root, f"accuracy.native-r{spec['size']}.4")['accuracy'],
                                 metrics, P['export_gate'])
    if arm == 'ort-fp32-e2e':
        gates['export'] = parity('end2end export (ORT vs native o2o)', base.require(root, 'accuracy.native-o2o.4')['accuracy'],
                                 metrics, P['export_gate'])
    if arm == 'ov-fp32-e2e':
        gates['runtime'] = parity('end2end runtime (OV FP32 vs ORT FP32)', base.require(root, 'accuracy.ort-fp32-e2e.4')['accuracy'],
                                  metrics, P['e2e_runtime_gate'])
    if mode:
        deploy_ov.check_cap_environment(P, mode)
        reference_arm = resolve_arm(root, spec['unrestricted'])
        verdict = deploy_ov.isa_gate(read(work / 'runtime-layers.json'), P['edge_modes'][mode],
                                     P['forbidden_runtime_precisions'], unrestricted_layers(root, reference_arm, threads))
        gates['isa'] = verdict
        if not verdict['passed']:
            raise ValueError(f'ISA-cap gate failed (arm not supported): {verdict["failures"]}')
        kind = 'fp32' if spec['graph'] == 'fp32-ir' else 'int8'  # parity limits
        reference = base.require(root, f'accuracy.{reference_arm}.{threads}')['accuracy']
        gates['edge_parity'] = dict(parity(f'capped {kind} vs unrestricted {reference_arm}', reference, metrics,
                                           P['edge_parity'][kind]), unrestricted_arm=reference_arm)
        value['unrestricted_arm'] = reference_arm
    if spec.get('preset') == 'best':
        value['preset_resolved'] = chosen_preset(root)
    return value


def pooled(timings):
    import numpy as np
    e2e = np.array([r['ms'] for r in timings['end_to_end']])
    net = np.array([r['network_ms'] for r in timings['end_to_end']])
    direct = np.array([r['ms'] for r in timings['direct']])
    return {'e2e_p50_ms': float(np.percentile(e2e, 50)), 'e2e_p95_ms': float(np.percentile(e2e, 95)),
            'e2e_mean_ms': float(e2e.mean()), 'network_median_ms': float(np.median(net)), 'network_mean_ms': float(net.mean()),
            'direct_median_ms': float(np.median(direct)), 'direct_mean_ms': float(direct.mean()), 'samples': int(e2e.size)}


def stage_timing(cfg, case, root, work, arm, threads, round_index):
    import ov_backend
    spec = ARMS[arm]
    mode = spec.get('isa_mode')
    pre = None
    if mode:
        base.require(root, f'isa-probe.{mode}')
        deploy_ov.check_cap_environment(PROTOCOL, mode)
        _, evidence, layers = ov_backend.compile_cpu(graph_path(root, arm), threads, spec['precision_hint'])
        reference = unrestricted_layers(root, spec['unrestricted'], threads)
        pre = deploy_ov.isa_gate(layers, PROTOCOL['edge_modes'][mode], PROTOCOL['forbidden_runtime_precisions'], reference)
        if not pre['passed']:
            raise ValueError(f'ISA-cap gate failed before timing: {pre["failures"]}')
        pre['device'] = evidence['device']
    value = base.stage_timing(cfg, case_for_arm(case, arm), root, work, arm, threads, round_index)
    if mode:
        deploy_ov.primitive_tokens_ok(value['openvino']['runtime']['compute_primitives'], PROTOCOL['edge_modes'][mode])
        value['isa_gate'] = pre
    value['pooled'] = pooled(read(work / 'timings.json'))
    value['size'] = case_for_arm(case, arm)['size']
    return value


def stage_profile(cfg, case, root, work, arm, threads):
    import run as base_run
    import ov_profile  # cpu_int8_mixed_20261022 (PERF_COUNT with the same checked compile settings)
    from models import preprocess
    c = case_for_arm(case, arm)
    rows, loaded = base_run.images(cfg, 'development', PROTOCOL['timing_images'])
    tensors = [preprocess(im, c['model'], c['size']) for im in loaded]
    xml = graph_path(root, arm)
    summary, nodes = ov_profile.profile(xml, threads, ARMS[arm]['precision_hint'], tensors, PROTOCOL['warmup'])
    write(work / 'profile-nodes.json', nodes)
    return {'profile': summary, 'graph': str(xml), **base.graph_digest(xml)}


def stage_isa_probe(cfg, case, root, work, mode):
    import ov_backend
    P = PROTOCOL
    spec = P['edge_modes'][mode]
    environment = deploy_ov.check_cap_environment(P, mode)
    chosen = chosen_preset(root)
    targets = {'fp32': (base.require(root, 'convert')['xml'], 'ov-fp32')}
    targets.update({f'int8-{p}': (base.require(root, f'quantize-{p}')['xml'], f'ov-int8-{p}') for p in P['presets']})
    results, failures, effective = {}, [], False
    for key, (xml, reference_arm) in targets.items():
        _, evidence, layers = ov_backend.compile_cpu(xml, 4, 'f32')
        write(work / f'runtime-layers-{key}.json', layers)
        reference = unrestricted_layers(root, reference_arm, 4)
        verdict = deploy_ov.isa_gate(layers, spec, P['forbidden_runtime_precisions'], reference)
        active = deploy_ov.cap_effective(layers, reference, spec['forbidden_primitive_tokens'])
        effective = effective or active
        unrestricted = Counter(str(r.get('primitive')) for r in reference if r.get('layer') in deploy_ov.COMPUTE_LAYERS)
        results[key] = {'xml': xml, 'unrestricted_arm': reference_arm, 'verdict': verdict, 'cap_effective': active,
                        'unrestricted_compute_primitives': dict(sorted(unrestricted.items())),
                        'device': evidence['device'], 'compiled': evidence['compiled']}
        failures += [f'{key}: {f}' for f in verdict['failures']]
    if spec['require_effective_cap'] and not effective:
        failures.append('cap not demonstrably effective: no unrestricted graph used a forbidden kernel that the capped '
                        'graph avoids (cap ignored, or nothing to restrict on this host)')
    value = {'mode': mode, 'environment': environment, 'spec': spec, 'chosen_int8_preset': chosen, 'graphs': results,
             'cap_effective_any': effective, 'onednn_verbose': deploy_ov.onednn_verbose(targets['fp32'][0], os.environ)}
    write(work / 'probe.json', dict(value, failures=failures))
    if failures:
        raise ValueError('ISA-cap gate failed; arm reported as not supported: ' + '; '.join(failures))
    return value


def stage_native(cfg, case, work, size, route):
    import deploy_export
    c = dict(case, size=size)
    return deploy_export.native_accuracy(cfg, c, cfg['weights'][case['model']], work, 4, PROTOCOL['accuracy_images'], route)


# ---------------------------------------------------------------- worker / orchestration
def stage_mode(stage):
    """ISA-cap mode of a stage (None = unrestricted)."""
    pieces = stage.split('.')
    if pieces[0] == 'isa-probe':
        return pieces[1]
    if pieces[0] in ('accuracy', 'timing') and pieces[1] in ARMS:
        return ARMS[pieces[1]].get('isa_mode')
    return None


def run_stage(cfg, case, root, stage, work):
    import ov_backend
    import deploy_export
    pieces = stage.split('.')
    threads = int(pieces[2]) if pieces[0] in STAGE_THREADS else 4
    weights = cfg['weights'][case['model']]
    if stage == 'export':
        return deploy_export.export_o2m(case, weights, work)
    if stage.startswith('export-r'):
        return deploy_export.export_o2m(dict(case, size=int(stage[len('export-r'):])), weights, work)
    if stage == 'export-e2e':
        return deploy_export.export_e2e(case, weights, work)
    if stage == 'prepare':
        return base.stage_prepare(cfg, case, work)
    if stage == 'convert':
        return base.stage_convert(root, work)
    if stage == 'convert-e2e':
        return ov_backend.convert(base.require(root, 'export-e2e')['graph'], work / 'fp32.xml')
    if stage.startswith('convert-r'):
        return ov_backend.convert(base.require(root, 'export-' + stage[len('convert-'):])['graph'], work / 'fp32.xml')
    if stage == 'calibration':
        return stage_calibration(cfg, case, work)
    if stage.startswith('quantize-best-c'):
        return stage_quantize(cfg, case, root, work, chosen_preset(root), int(stage[len('quantize-best-c'):]))
    if stage.startswith('quantize-'):
        return stage_quantize(cfg, case, root, work, stage[len('quantize-'):], PROTOCOL['calibration']['base_images'])
    if stage == 'decide-preset':
        return stage_decide(root)
    if pieces[0] == 'isa-probe':
        return stage_isa_probe(cfg, case, root, work, pieces[1])
    if pieces[0] == 'accuracy' and pieces[1].startswith('native'):
        native = {s: (size, route) for s, size, route in native_stages(case)}
        return stage_native(cfg, case, work, *native[stage])
    if pieces[0] == 'accuracy':
        return stage_accuracy(cfg, case, root, work, pieces[1], threads)
    if pieces[0] == 'profile':
        return stage_profile(cfg, case, root, work, pieces[1], threads)
    if pieces[0] == 'timing':
        return stage_timing(cfg, case, root, work, pieces[1], threads, int(pieces[3]))
    raise ValueError(f'Unknown stage {stage}')


def worker(cfg, case, root, stage):
    import run as base_run
    allocation_gate(case['target'])
    bind_case(case)
    deploy_ov.check_cap_environment(PROTOCOL, stage_mode(stage))  # unrestricted stages refuse any cap variable
    if identity(cfg, case) != read(root / 'identity.json'):
        raise ValueError('Inputs, runtime or settings changed')
    if (root / 'completed' / f'{stage}.json').exists():
        base.require(root, stage)
        print('Already passed:', stage, flush=True)
        return
    pieces = stage.split('.')
    threads = int(pieces[2]) if pieces[0] in STAGE_THREADS else 4
    work = root / 'attempts' / stage / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-' + uuid.uuid4().hex[:8])
    work.mkdir(parents=True, exist_ok=False)
    report = {'status': 'running', 'stage': stage, 'work': str(work), 'isa_mode': stage_mode(stage)}
    write(work / 'status.json', report)
    try:
        report['hardware'] = base_run.configure_worker(case, threads)
        report['isa_cap_environment'] = {k: os.environ.get(k) for k in PROTOCOL['isa_cap_env_vars']}
        value = run_stage(cfg, case, root, stage, work)
        report.update(value, status='passed')
        report['outputs'] = {str(p): sha(p) for p in work.rglob('*') if p.is_file() and p.name != 'status.json'}
        write(work / 'status.json', report)
        write(root / 'completed' / f'{stage}.json', report)
    except Exception as error:
        report.update(status='failed', error=str(error), traceback=traceback.format_exc())
        write(work / 'status.json', report)
        raise


def suite(cfg, case, settings_path):
    allocation_gate(case['target'])
    bind_case(case)
    root = case_root(cfg, case)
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
            threads = pieces[2] if pieces[0] in STAGE_THREADS else '4'
            env = dict(os.environ, OMP_NUM_THREADS=threads, MKL_NUM_THREADS=threads, OPENBLAS_NUM_THREADS=threads,
                       NUMEXPR_NUM_THREADS=threads, YOLO_AUTOINSTALL='false', YOLO_OFFLINE='1', CUDA_VISIBLE_DEVICES='')
            env = deploy_ov.stage_environment(PROTOCOL, env, stage_mode(stage))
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


# ---------------------------------------------------------------- summaries
def latest_failure(root, stage):
    attempts = sorted((root / 'attempts' / stage).glob('*/status.json')) if (root / 'attempts' / stage).exists() else []
    if not attempts:
        return 'not run'
    status = read(attempts[-1])
    return status.get('error', status.get('status', 'unknown'))[:400]


def try_require(root, stage):
    try:
        return base.require(root, stage), None
    except Exception as error:
        why = latest_failure(root, stage) if (root / 'attempts' / stage).exists() else f'not run ({error})'
        return None, f'{stage}: {why}'


def p1a_rows(cfg, case):
    if not case.get('p1a_case'):
        return {}
    try:
        return {(r['arm'], r['threads']): r for r in read(p1a_root(cfg, case) / 'summary.json')['results']}
    except Exception:
        return {}


def arm_row(cfg, case, root, arm, spec, threads, p1a):
    row = {'case': case['id'], 'model': case['model'], 'arm': arm, 'group': spec['group'], 'threads': threads,
           'size': spec.get('size', case['size']), 'runtime': spec['runtime'], 'hint': spec['precision_hint'],
           'isa_mode': spec.get('isa_mode'), 'preset': spec.get('preset'),
           'calibration_images': spec.get('calibration_images'), 'timed': spec['timed'], 'status': 'incomplete'}
    acc, reason = try_require(root, f'accuracy.{arm}.{threads}')
    if acc is None:
        row['reason'] = reason
        return row
    row.update(accuracy=acc['accuracy'], bytes=acc['bytes'], gates=acc.get('gates', {}),
               preset_resolved=acc.get('preset_resolved'), unrestricted_arm=acc.get('unrestricted_arm'))
    if acc.get('openvino'):
        row['runtime_evidence'] = acc['openvino']['runtime']
        row['compiled_precision'] = acc['openvino']['compiled'].get('INFERENCE_PRECISION_HINT')
    if not spec['timed']:
        row['status'] = 'accuracy-only'
        return row
    workers = []
    for i in range(PROTOCOL['timing_rounds']):
        w, reason = try_require(root, f'timing.{arm}.{threads}.{i}')
        if w is None:
            row['reason'] = reason
            return row
        workers.append(w)
    try:
        if any(w['image_ids'] != acc['image_ids'][:PROTOCOL['timing_images']] for w in workers):
            raise ValueError('Worker image order differs')
        digest = [k for k in ('onnx_sha256', 'xml_sha256', 'bin_sha256') if k in acc]
        if any(w.get(k) != acc[k] for w in workers for k in digest):
            raise ValueError('Accuracy/timing graphs differ')
        signatures = [cpu_signature(w['hardware']) for w in workers]
        if any(s != signatures[0] for s in signatures):
            raise ValueError('CPU host/model/ISA differs between rounds')
    except Exception as error:
        row['reason'] = str(error)
        return row
    pick = lambda key: statistics.median(w[key] for w in workers)  # noqa: E731
    pooled_all = [read(next(p for p in w['outputs'] if Path(p).name == 'timings.json')) for w in workers]
    merged = {'end_to_end': [r for t in pooled_all for r in t['end_to_end']], 'direct': [r for t in pooled_all for r in t['direct']]}
    row.update(status='passed', median_ms=pick('median_ms'), median_round_p95_ms=pick('p95_ms'),
               round_medians_ms=[w['median_ms'] for w in workers], direct_median_ms=pick('direct_median_ms'),
               median_preprocess_ms=pick('median_preprocess_ms'), median_network_ms=pick('median_network_ms'),
               median_postprocess_ms=pick('median_postprocess_ms'), pooled=pooled(merged),
               round_spread=(max(w['median_ms'] for w in workers) - min(w['median_ms'] for w in workers)) / pick('median_ms'),
               host=workers[0]['hardware'].get('host'), peak_rss_KiB=max(w.get('process_peak_rss_KiB') or 0 for w in workers))
    if spec.get('isa_mode'):
        row['isa_gate_timed'] = [w.get('isa_gate', {}).get('passed') for w in workers]
    p1a_arm = PROTOCOL['p1a_reproduction']['arms'].get(arm)
    ref = p1a.get((p1a_arm, threads)) if p1a_arm else None
    if ref and ref.get('status') == 'passed':
        ratio = row['median_ms'] / ref['median_ms']
        row['p1a'] = {'arm': p1a_arm, 'AP': ref['accuracy']['AP'], 'median_ms': ref['median_ms'], 'latency_ratio': ratio,
                      'flag': abs(ratio - 1) > PROTOCOL['p1a_reproduction']['latency_flag_ratio']}
    return row


def summarize(cfg, case, root):
    configure(cfg)
    arms = bind_case(case)
    p1a = p1a_rows(cfg, case)
    rows = [arm_row(cfg, case, root, arm, spec, t, p1a) for arm, spec in arms.items() for t in spec['threads']]
    for stage, size, route in native_stages(case):
        acc, reason = try_require(root, stage)
        rows.append({'case': case['id'], 'model': case['model'], 'arm': stage.split('.')[1], 'group': 'reference',
                     'threads': 4, 'size': size, 'runtime': f'pytorch-{route}', 'timed': False,
                     'status': 'accuracy-only' if acc else 'incomplete', 'reason': reason,
                     **({'accuracy': acc['accuracy'], 'bytes': acc['bytes']} if acc else {})})
    index = {(r['arm'], r['threads']): r for r in rows}
    for r in rows:
        if r['status'] != 'passed':
            continue
        for ref_arm in ('ort-fp32', 'ov-bf16', 'ov-fp32'):
            ref = index.get((ref_arm, r['threads']))
            if ref and ref['status'] == 'passed' and ref is not r:
                r['vs_' + ref_arm] = decision(ref, r)
        if r['group'] == 'edge':
            fp32 = index.get((f"edge-{r['isa_mode']}-ov-fp32", r['threads']))
            if fp32 and fp32 is not r and fp32['status'] == 'passed':
                r['vs_capped_fp32'] = decision(fp32, r)
            unrestricted = index.get((r.get('unrestricted_arm'), r['threads']))
            if unrestricted and unrestricted['status'] == 'passed':
                r['vs_unrestricted'] = decision(unrestricted, r)
        if r['arm'].startswith('ov-int8-'):
            ref = index.get(('ov-int8-mixed', r['threads']))
            if ref and ref is not r and ref['status'] == 'passed':
                r['vs_ov-int8-mixed'] = decision(ref, r)
    extras = {}
    for stage in [s for s in stage_sequence(case) if s.startswith(('quantize-', 'decide-preset', 'isa-probe', 'calibration',
                                                                    'export', 'profile.'))]:
        value, reason = try_require(root, stage)
        if value is None:
            extras[stage] = {'status': 'missing', 'reason': reason}
        elif stage.startswith('quantize-'):
            extras[stage] = {'preset': value['preset'], 'calibration_images': value['calibration_images'], 'bytes': value['bytes'],
                             'fq_audit': value['fq_audit'], 'runtime_f32_4': value['runtime_evidence_f32_4']['runtime'],
                             'nncf_seconds': value['nncf']['seconds'],
                             'p1a_quantize_all_identical_ir': value.get('p1a_quantize_all_identical_ir')}
        elif stage == 'decide-preset':
            extras[stage] = {k: value[k] for k in ('chosen', 'reason', 'delta_AP_perf_minus_mixed', 'delta_APsmall_perf_minus_mixed')}
        elif stage.startswith('isa-probe'):
            extras[stage] = {'cap_effective_any': value['cap_effective_any'], 'environment': value['environment'],
                             'graphs': {k: {'passed': g['verdict']['passed'], 'cap_effective': g['cap_effective'],
                                            'compute_primitives': g['verdict']['compute_primitives'],
                                            'unrestricted_compute_primitives': g['unrestricted_compute_primitives'],
                                            'optimization_capabilities': g['device'].get('OPTIMIZATION_CAPABILITIES')}
                                        for k, g in value['graphs'].items()},
                             'onednn_isa_lines': value['onednn_verbose'].get('isa_lines')}
        elif stage.startswith('profile.'):
            p = value['profile']
            extras[stage] = {'sum_of_layer_means_ms': p['sum_of_layer_means_ms'],
                             'by_node_type_top': dict(list(p['by_node_type'].items())[:8]),
                             'by_exec_type_top': dict(list(p['by_exec_type'].items())[:8])}
        elif stage == 'calibration':
            extras[stage] = {k: value.get(k) for k in ('shape', 'tensors_sha256', 'p1a_calibration_ids_match',
                                                        'p1a_tensor_file_sha_match')}
        else:
            extras[stage] = {k: value.get(k) for k in ('graph', 'graph_sha256', 'size', 'output_shape', 'checkpoint_sha256')}
    failed = {}
    for stage in stage_sequence(case):
        if not (root / 'completed' / f'{stage}.json').exists() and (root / 'attempts' / stage).exists():
            failed[stage] = latest_failure(root, stage)
    timed = [r for r in rows if r.get('timed')]
    summary = {'status': 'passed' if all(r['status'] == 'passed' for r in timed) and not failed else 'partial',
               'case': case, 'results': rows, 'extras': extras, 'failed_stages': failed,
               'AP_units': 'accuracy 0-1; deltas in AP points', 'timing_scope': PROTOCOL['timing_scope'],
               'direct_scope': PROTOCOL['direct_timing_scope'],
               'selection': 'Exploratory development comparison (development1000); no val2017, no training'}
    write(root / 'summary.json', summary)
    return summary


CSV_FIELDS = ['case', 'model', 'group', 'arm', 'size', 'threads', 'runtime', 'hint', 'isa_mode', 'preset', 'preset_resolved',
              'calibration_images', 'status', 'AP', 'AP50', 'AP75', 'APsmall', 'APmedium', 'APlarge', 'median_ms',
              'median_round_p95_ms', 'pooled_p50_ms', 'pooled_p95_ms', 'pooled_mean_ms', 'median_network_ms',
              'pooled_network_mean_ms', 'direct_median_ms', 'pooled_direct_mean_ms', 'median_preprocess_ms',
              'median_postprocess_ms', 'round_spread', 'ir_MB', 'compiled_precision', 'compute_layers', 'int8_layers',
              'bf16_layers', 'amx_primitives', 'ratio_vs_ort_fp32', 'dAP_vs_ort_fp32', 'ratio_vs_ov_bf16', 'dAP_vs_ov_bf16',
              'ratio_vs_capped_fp32', 'ratio_vs_unrestricted', 'dAP_vs_unrestricted', 'p1a_median_ms', 'p1a_latency_ratio',
              'p1a_latency_flag', 'host', 'reason']


def flat(row):
    acc = row.get('accuracy') or {}
    ev = row.get('runtime_evidence') or {}
    pool = row.get('pooled') or {}
    out = {k: row.get(k) for k in CSV_FIELDS if k in row}
    out.update({k: 100 * acc[k] for k in ('AP', 'AP50', 'AP75', 'APsmall', 'APmedium', 'APlarge') if k in acc})
    out.update(pooled_p50_ms=pool.get('e2e_p50_ms'), pooled_p95_ms=pool.get('e2e_p95_ms'), pooled_mean_ms=pool.get('e2e_mean_ms'),
               pooled_network_mean_ms=pool.get('network_mean_ms'), pooled_direct_mean_ms=pool.get('direct_mean_ms'),
               ir_MB=row['bytes'] / 1e6 if row.get('bytes') else None, compute_layers=ev.get('compute_layers'),
               int8_layers=ev.get('compute_int8_layers'), bf16_layers=ev.get('compute_bf16_layers'),
               amx_primitives=ev.get('compute_amx_primitives'))
    for key, label in (('vs_ort-fp32', 'ort_fp32'), ('vs_ov-bf16', 'ov_bf16')):
        if row.get(key):
            out[f'ratio_vs_{label}'], out[f'dAP_vs_{label}'] = row[key]['latency_ratio'], row[key]['delta_AP_points']
    if row.get('vs_capped_fp32'):
        out['ratio_vs_capped_fp32'] = row['vs_capped_fp32']['latency_ratio']
    if row.get('vs_unrestricted'):
        out['ratio_vs_unrestricted'], out['dAP_vs_unrestricted'] = row['vs_unrestricted']['latency_ratio'], row['vs_unrestricted']['delta_AP_points']
    if row.get('p1a'):
        out.update(p1a_median_ms=row['p1a']['median_ms'], p1a_latency_ratio=row['p1a']['latency_ratio'], p1a_latency_flag=row['p1a']['flag'])
    if out.get('reason'):
        out['reason'] = str(out['reason'])[:300]
    if out.get('compiled_precision'):
        out['compiled_precision'] = str(out['compiled_precision']).replace("<Type: '", '').replace("'>", '')
    return out


def study_table(cfg):
    configure(cfg)
    results = Path(cfg['study_root']) / 'results'
    results.mkdir(parents=True, exist_ok=True)
    summaries = {c['id']: read(results / c['id'] / 'summary.json') for c in PROTOCOL['cases']
                 if (results / c['id'] / 'summary.json').exists()}
    rows = [flat(r) for s in summaries.values() for r in s['results']]
    with (results / 'accuracy-latency.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    write(results / 'accuracy-latency.json', {'rows': rows, 'units': 'AP points; ms; IR MB = 1e6 bytes',
                                              'timing_scope': PROTOCOL['timing_scope'],
                                              'median_ms': 'median of the per-round medians (P1a primary statistic)',
                                              'pooled': 'percentiles/mean over all rounds x passes x images'})
    with (results / 'per-class-ap.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['case', 'arm', 'threads', 'category_id', 'name', 'AP', 'AP50', 'gt_instances'])
        for cid, s in summaries.items():
            root = results / cid
            for r in s['results']:
                stage = f"accuracy.{r['arm']}.{r['threads']}"
                if (root / 'completed' / f'{stage}.json').exists():
                    per = read(root / 'completed' / f'{stage}.json').get('per_class') or {}
                    for cat, v in per.items():
                        writer.writerow([cid, r['arm'], r['threads'], cat, v.get('name'),
                                         None if v.get('AP') is None else 100 * v['AP'],
                                         None if v.get('AP50') is None else 100 * v['AP50'], v.get('gt_instances')])
    (results / 'study-summary.md').write_text(markdown(summaries, rows), encoding='utf-8')
    return results / 'study-summary.md'


def markdown(summaries, rows):
    def f(v, d=2):
        return '' if v is None or v == '' else (f'{v:.{d}f}' if isinstance(v, (int, float)) and not isinstance(v, bool) else str(v))

    def table(head, body):
        return ['| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)] + ['| ' + ' | '.join(map(str, b)) + ' |' for b in body]
    out = ['# cpu-deploy-v2-20261026: CPU deployment study v2 (stud-3)', '',
           'AP (x100) on train2017 development1000 with the frozen scorer; timing on its first 128 images, median of five '
           'round medians (P1a statistic), pooled p50/p95/mean over all rounds. Ratios are latency vs the reference at '
           'the same thread count. Development numbers only (no val2017). Files: accuracy-latency.csv/.json, per-class-ap.csv.', '']
    by = {}
    for r in rows:
        by.setdefault(r['group'], []).append(r)
    head = ['Case', 'Arm', 'Thr', 'Status', 'AP', 'APs', 'p50 ms', 'p95 ms', 'mean ms', 'net ms', 'IR MB', 'prec', 'INT8/BF16/AMX',
            'x ORT', 'x BF16', 'x P1a']
    for group, title in (('main', 'Main arms (640)'), ('edge', 'ISA-capped edge modes'), ('e2e', 'YOLO26 one-to-one (NMS-free) deployment'),
                         ('resolution', 'Input resolution (ov-bf16)'), ('sweep', 'Calibration-size sweep (best preset, accuracy only)'),
                         ('reference', 'Native PyTorch references (export gates)')):
        body = []
        for r in by.get(group, []):
            layers = '' if r.get('int8_layers') is None else f"{r.get('int8_layers')}/{r.get('bf16_layers')}/{r.get('amx_primitives')} of {r.get('compute_layers')}"
            name = r['arm'] + (f" [{r.get('preset_resolved')}]" if r.get('preset_resolved') else '') + (f" @{r['size']}" if r.get('size') not in (None, 640) else '')
            body.append([r['case'], name, r['threads'], r['status'], f(r.get('AP')), f(r.get('APsmall')), f(r.get('median_ms'), 3),
                         f(r.get('pooled_p95_ms'), 3), f(r.get('pooled_mean_ms'), 3), f(r.get('median_network_ms'), 3), f(r.get('ir_MB')),
                         r.get('compiled_precision') or '', layers, f(r.get('ratio_vs_ort_fp32'), 3), f(r.get('ratio_vs_ov_bf16'), 3),
                         f(r.get('p1a_latency_ratio'), 3) + (' (!)' if r.get('p1a_latency_flag') else '')])
        if body:
            out += [f'## {title}', ''] + table(head, body) + ['']
    body = []
    for cid, s in summaries.items():
        ex = s['extras']
        d = ex.get('decide-preset', {})
        for p in ('mixed', 'perf'):
            q = ex.get(f'quantize-{p}', {})
            fq = (q.get('fq_audit') or {}).get('activation_fq', {})
            prof = ex.get('profile.ov-int8-' + p + '.4', {}).get('by_node_type_top', {})
            conv = (prof.get('Convolution') or {}).get('mean_ms')
            body.append([cid, p, f"{fq.get('asymmetric', 0)}/{fq.get('symmetric', 0)}/{fq.get('unsigned', 0)}", f(conv, 3),
                         q.get('p1a_quantize_all_identical_ir', ''), d.get('chosen', ''), d.get('reason', '')])
    if body:
        out += ['## INT8 presets (activation FQ asym/sym/unsigned; PERF_COUNT Convolution ms at 4 threads)', '']
        out += table(['Case', 'Preset', 'act FQ a/s/u', 'Conv ms (4t)', 'IR = P1a', 'chosen', 'rule'], body) + ['']
    body = []
    for cid, s in summaries.items():
        for stage, v in s['extras'].items():
            if stage.startswith('isa-probe'):
                g = v.get('graphs', {})
                body.append([cid, stage.split('.', 1)[1], v.get('status', 'passed'), v.get('cap_effective_any', ''),
                             '; '.join(f"{k}: {sorted((x.get('compute_primitives') or {}).keys())[:4]}" for k, x in g.items()),
                             (v.get('reason') or '')[:160]])
    if body:
        out += ['## ISA-cap probes', ''] + table(['Case', 'Mode', 'Status', 'Cap effective', 'Capped compute kernels', 'Reason'], body) + ['']
    failed = [[cid, st, str(why)[:200].replace('|', '/')] for cid, s in summaries.items() for st, why in s['failed_stages'].items()]
    out += ['## Failed / blocked stages (gates fail closed)', '']
    out += table(['Case', 'Stage', 'Reason'], failed) if failed else ['None.']
    return '\n'.join(out) + '\n'


# ---------------------------------------------------------------- plan / estimate
ESTIMATE = {  # seconds per stage on stud-3 at 640, nano / small: P1a job 1919035 where measured; capped modes scaled from P1a
    # by the network-only ratios of the Eden prereq probe (YOLO26n, 4 threads: FP32 16.0 ms; VNNI INT8 10.76; AVX2_VNNI FP32
    # 23.3 / INT8 13.45; AVX2 FP32 23.2 / INT8 16.0; AMX INT8 12.36), assumed equal at 1 thread and for the s models
    'accuracy': {'ort-fp32': ((65, 72), (70, 176)), 'ov-fp32': ((34, 59), (55, 145)), 'ov-bf16': ((25, 35), (28, 54)),
                 'int8': ((30, 40), (33, 58)), 'edge-avx2-fp32': ((45, 85), (80, 210)), 'edge-avx2-int8': ((35, 50), (40, 75)),
                 'edge-avx2vnni-fp32': ((45, 85), (80, 210)), 'edge-avx2vnni-int8': ((32, 45), (36, 65)),
                 'edge-vnni-fp32': ((34, 59), (55, 145)), 'edge-vnni-int8': ((28, 36), (30, 52))},
    'timing': {'ort-fp32': ((22, 51), (45, 136)), 'ov-fp32': ((18, 41), (38, 111)), 'ov-bf16': ((11, 22), (16, 37)),
               'int8': ((15, 26), (20, 40)), 'edge-avx2-fp32': ((26, 60), (55, 160)), 'edge-avx2-int8': ((19, 34), (26, 52)),
               'edge-avx2vnni-fp32': ((26, 60), (55, 160)), 'edge-avx2vnni-int8': ((16, 28), (22, 44)),
               'edge-vnni-fp32': ((18, 41), (38, 111)), 'edge-vnni-int8': ((14, 23), (18, 35))},
}


def estimate_seconds(case, stage):
    small = case['model'].endswith('s')
    pieces = stage.split('.')
    if pieces[0] in ('accuracy', 'timing'):
        arm, threads = pieces[1], int(pieces[2])
        if arm.startswith('native'):
            return 300 if small else 150
        spec = ARMS[arm]
        scale = (spec.get('size', 640) / 640) ** 2
        if spec.get('isa_mode'):
            key = f"edge-{spec['isa_mode']}-{'fp32' if spec['graph'] == 'fp32-ir' else 'int8'}"
        elif arm.startswith('ov-int8'):
            key = 'int8'
        else:
            key = next((k for k in ('ort-fp32', 'ov-fp32', 'ov-bf16') if arm.startswith(k)), 'ov-bf16')
        table = ESTIMATE[pieces[0]].get(key, ESTIMATE[pieces[0]]['ov-bf16'])
        seconds = table[1 if small else 0][0 if threads == 4 else 1]
        return seconds * (0.5 + 0.5 * scale) + (15 if pieces[0] == 'accuracy' else 0)
    if pieces[0] == 'profile':
        return 40 if small else 25
    if stage.startswith('quantize-'):
        count = int(stage.split('-c')[-1]) if '-c' in stage else PROTOCOL['calibration']['base_images']
        return 20 + (0.11 if small else 0.07) * count
    return {'calibration': 300, 'export': 120, 'export-e2e': 120, 'prepare': 15, 'convert': 15, 'decide-preset': 8}.get(
        stage, 120 if stage.startswith('export') else 30)


def plan_text():
    lines = [f"{PROTOCOL['study']}: arms timed at threads {PROTOCOL['cpu_threads']}, {PROTOCOL['timing_rounds']} shuffled rounds"]
    total = 0
    for case in PROTOCOL['cases']:
        bind_case(case)
        stages = stage_sequence(case)
        kinds = Counter(s.split('.')[0] if '.' in s else s.split('-')[0] for s in stages)
        seconds = sum(estimate_seconds(case, s) for s in stages)
        total += seconds
        timed = sorted(a for a, v in ARMS.items() if v['timed'])
        lines.append(f"{case['id']}: {len(stages)} stages {dict(sorted(kinds.items()))}; timed arms {timed}; est. {seconds / 3600:.1f} h")
    lines.append(f'Estimated total: {total / 3600:.1f} h of stud-3 wall time (4 CPUs); estimates, not measurements')
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--settings', type=Path, required=True)
    parser.add_argument('--case', action='append', default=[])
    parser.add_argument('--mode', choices=['plan', 'check', 'all', 'suite', 'worker', 'summarize'], default='plan')
    parser.add_argument('--stage')
    args = parser.parse_args()
    cfg = read(args.settings)
    configure(cfg)
    ids = [c['id'] for c in PROTOCOL['cases']]
    if any(c not in ids for c in args.case):
        parser.error(f'Unknown case; choose from {ids}')
    if args.mode == 'plan':
        print(plan_text())
        return
    if args.mode == 'check':  # standard library only (login node): every frozen input of every case must exist
        missing = []
        for case in PROTOCOL['cases']:
            try:
                paths = identity_paths(cfg, case)
            except Exception as error:
                missing.append(f"{case['id']}: cannot resolve inputs: {error}")
                continue
            missing += [f"{case['id']}: {p}" for p in paths if not Path(p).is_file()]
            print(case['id'], len(paths), 'identity inputs')
        for key in ('nncf_python', 'calibration_images'):
            if not Path(cfg[key]).exists():
                missing.append(f'settings {key}: {cfg[key]}')
        print('\n'.join(missing) if missing else 'All inputs present')
        raise SystemExit(1 if missing else 0)
    if args.mode == 'worker':
        case = case_by_id(args.case[0])
        bind_case(case)
        if args.stage not in stage_sequence(case):
            parser.error('Stage does not belong to the case')
        worker(cfg, case, case_root(cfg, case), args.stage)
        return
    if args.mode == 'summarize':
        for case in PROTOCOL['cases']:
            if case_root(cfg, case).exists() and (not args.case or case['id'] in args.case):
                print(case['id'], summarize(cfg, case, case_root(cfg, case))['status'])
        print(study_table(cfg))
        return
    statuses = {}
    for case in [c for c in PROTOCOL['cases'] if not args.case or c['id'] in args.case]:
        try:
            statuses[case['id']] = suite(cfg, case, args.settings.resolve())['status']
        except Exception as error:
            statuses[case['id']] = f'error: {error}'
            traceback.print_exc()
        print('CASE', case['id'], statuses[case['id']], flush=True)
        study_table(cfg)
        if args.mode == 'suite':
            break
    write(Path(cfg['study_root']) / 'results' / f"study-status-{os.environ.get('SLURM_JOB_ID', 'local')}.json", statuses)
    print('STUDY', statuses, flush=True)


if __name__ == '__main__':
    main()
