"""p3-pipeline-cpu-20261029: pruning -> distillation -> quantisation pipeline on the CPU (stud-3 Xeon 6520P).

Models: the KD-A-recovered pruned YOLO26s / YOLO11s graphs of p2c-pruning-small-20261026, their dense-v2 s
references and the dense nano models, all exported by the same frozen p2c export call. Each is re-measured here under
OpenVINO FP32 / BF16 / NNCF INT8 MIXED (calibration500) and under three ISA-capped edge modes (AVX-512 VNNI,
AVX2 + VNNI, AVX2; FP32 and INT8), with development1000 accuracy and interleaved 1/4-thread timing. The main output is
the gap of every pruned(+INT8) variant to the straight line between the dense nano and the dense s model of its family
at its latency, per ISA mode and thread count.

Reuse by import (no sibling file is modified):
  cpu_runtimes_20261021/cpu_study   stage_calibration (P1a calibration tensors), require, graph_digest, categories
  cpu_runtimes_20261021/ov_backend  convert, checked compile, Runner, per-layer runtime evidence
  cpu_int8_mixed_20261022/ov_profile  PERF_COUNT per-layer profile
  cpu_deploy_v2_20261026/deploy_ov  ISA-cap environment, execution-graph ISA gate, cap_effective, FQ audit, oneDNN verbose
  cpu_deploy_v2_20261026/quantize_v2.py  NNCF MIXED call (subprocess in the NNCF venv)
  cpu_deploy_v2_20261026/cpu_deploy  parity gate, runtime_layers
  small_detectors_20261018  loader (run.images), preprocess / prediction_rows, configure_worker, study_common
  paper_diagnostics.coco_accuracy   the frozen scorer

Modes: plan (stdlib), check (stdlib, login node), all / suite (whole study in one allocation; --part a|b|all),
worker (one stage in a fresh process), summarize (stdlib). No training, no export, no downloads, no val2017.
"""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime, timezone
import gzip
import importlib.metadata
import json
import os
from pathlib import Path
import platform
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
for entry in (RUNTIME / 'cpu_runtimes_20261021', RUNTIME / 'cpu_int8_mixed_20261022', RUNTIME / 'cpu_deploy_v2_20261026', HERE):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))
import cpu_study as base  # noqa: E402  (also puts small_detectors_20261018, conference_2026 and the runtime root on sys.path)
from study_common import read, write, sha, allocation_gate, cpu_signature  # noqa: E402
import deploy_ov  # noqa: E402
import p3_lines as LN  # noqa: E402

PROTOCOL = read(HERE / 'protocol.json')
COMPUTE_LAYERS = deploy_ov.COMPUTE_LAYERS


# ---------------------------------------------------------------- protocol / naming
def protocol_path(cfg):
    return Path(cfg['protocol']) if cfg.get('protocol') else HERE / 'protocol.json'


def configure(cfg):
    global PROTOCOL
    PROTOCOL = read(protocol_path(cfg))
    # cpu_study.stage_calibration reads PROTOCOL['calibration_images'] of its own module: bind this study's count
    base.PROTOCOL = dict(base.PROTOCOL, calibration_images=PROTOCOL['calibration']['images'])
    return PROTOCOL


def results_root(cfg):
    return Path(cfg['study_root']) / 'results'


def models_file(cfg):
    return results_root(cfg) / 'models.json'


def model_spec(model_id):
    return next(m for m in PROTOCOL['models'] if m['id'] == model_id)


def split_arm(arm):
    mode, variant = arm.split('-', 1)
    if mode not in PROTOCOL['modes'] or variant not in PROTOCOL['mode_variants'][mode]:
        raise ValueError(f'Unknown arm {arm}')
    return mode, variant


def arms(mode):
    return [f'{mode}-{v}' for v in PROTOCOL['mode_variants'][mode]]


def cap_of(mode):
    return None if mode == 'none' else mode


def p2c_completed(cfg, case):
    return Path(cfg['p2c_study_root']) / 'results' / case / 'completed'


def p1a_calibration(cfg):
    return Path(cfg['p1a_study_root']) / 'results' / PROTOCOL['calibration']['reproduction_gate']['p1a_case'] / 'completed' / 'calibration.json'


# ---------------------------------------------------------------- model resolution (stdlib)
def resolve_model(cfg, m, hash_files=True):
    """Resolve one model from its p2c receipts; raise on any inconsistency, FileNotFoundError if absent."""
    root = p2c_completed(cfg, m['p2c_case'])
    export_path = root / 'export.json'
    if not export_path.is_file():
        raise FileNotFoundError(f"{m['id']}: no p2c export receipt {export_path}")
    ex = read(export_path)
    if ex.get('status') != 'passed':
        raise ValueError(f"{m['id']}: export receipt not passed")
    if ex.get('model') != m['model'] or int(ex.get('size', -1)) != PROTOCOL['calibration']['size']:
        raise ValueError(f"{m['id']}: export model/size {ex.get('model')}/{ex.get('size')} != {m['model']}/{PROTOCOL['calibration']['size']}")
    graph = Path(ex['graph'])
    if not graph.is_file():
        raise FileNotFoundError(f"{m['id']}: exported graph missing: {graph}")
    if ex['outputs'].get(str(graph)) != ex['graph_sha256']:
        raise ValueError(f"{m['id']}: export receipt outputs do not list the graph with its sha")
    if hash_files and sha(graph) != ex['graph_sha256']:
        raise ValueError(f"{m['id']}: exported graph changed since its receipt: {graph}")
    onnx_path = root / 'accuracy-onnx-4.json'
    acc = read(onnx_path)
    if acc.get('status') != 'passed' or acc.get('route') != 'onnx':
        raise ValueError(f"{m['id']}: accuracy-onnx-4 not passed / not the ORT route")
    if acc.get('artifact') != ex['graph'] or acc.get('artifact_sha256') != ex['graph_sha256']:
        raise ValueError(f"{m['id']}: accuracy-onnx-4 was not measured on the exported graph")
    if len(acc['image_ids']) != PROTOCOL['accuracy']['images']:
        raise ValueError(f"{m['id']}: accuracy-onnx-4 used {len(acc['image_ids'])} images")
    receipts = [export_path, onnx_path]
    rec = {'id': m['id'], 'family': m['family'], 'role': m['role'], 'model': m['model'], 'level': m.get('level'),
           'p2c_case': m['p2c_case'], 'graph': str(graph), 'graph_sha256': ex['graph_sha256'],
           'graph_bytes': graph.stat().st_size, 'macs': ex.get('macs'), 'params': ex.get('params'),
           'checkpoint': ex.get('checkpoint'), 'checkpoint_sha256': ex.get('checkpoint_sha256'),
           'reference_ort_fp32': {k: acc['accuracy'][k] for k in ('AP', 'AP50', 'AP75', 'APsmall', 'APmedium', 'APlarge')},
           'reference_ort_receipt': str(onnx_path)}
    native = root / 'accuracy-native-4.json'
    if native.is_file():
        rec['native_AP'] = read(native)['accuracy']['AP']
        receipts.append(native)
    if m['role'] == 'pruned-kd':
        train, collapse = read(root / 'train.json'), read(root / 'collapse.json')
        if train.get('status') != 'passed' or train.get('checkpoint') != ex.get('checkpoint'):
            raise ValueError(f"{m['id']}: export checkpoint is not the passed train.json checkpoint")
        listed = train.get('outputs', {}).get(train['checkpoint'])
        if listed is not None and listed != ex.get('checkpoint_sha256'):
            raise ValueError(f"{m['id']}: exported checkpoint sha differs from the train receipt")
        if collapse.get('status') != 'passed' or collapse.get('collapsed') is not False:
            raise ValueError(f"{m['id']}: collapse gate not passed or collapsed")
        rec['collapse'] = {k: collapse.get(k) for k in ('collapsed', 'drop_points', 'reference_AP', 'AP') if k in collapse}
        receipts += [root / 'train.json', root / 'collapse.json']
    rec['receipts'] = [str(p) for p in receipts]
    return rec


def resolve_models(cfg, hash_files=True):
    models, absent = {}, []
    for m in PROTOCOL['models']:
        try:
            models[m['id']] = resolve_model(cfg, m, hash_files)
        except FileNotFoundError as error:
            if not m.get('optional'):
                raise
            absent.append({'id': m['id'], 'p2c_case': m['p2c_case'], 'reason': str(error)})
    for fam, roles in PROTOCOL['families'].items():
        for key in ('nano', 'dense_s'):
            if roles[key] not in models:
                raise ValueError(f'Family {fam} lacks its {key} reference {roles[key]}')
    return {'models': models, 'absent': absent, 'order': [m['id'] for m in PROTOCOL['models'] if m['id'] in models],
            'resolved_utc': datetime.now(timezone.utc).isoformat(), 'policy': PROTOCOL['model_policy']}


def frozen_models(cfg):
    path = models_file(cfg)
    return read(path) if path.is_file() else None


def present_ids(cfg):
    frozen = frozen_models(cfg)
    return frozen['order'] if frozen else [m['id'] for m in PROTOCOL['models']]


# ---------------------------------------------------------------- stage plan
def timing_stages():
    return [f'timing.{s}' for s in PROTOCOL['timing']['stage_order']]


def stage_sequence(ids):
    P = PROTOCOL
    seq = ['calibration'] + [f'convert.{m}' for m in ids] + [f'quantize.{m}' for m in ids]
    seq += [f'accuracy.{m}.{a}' for m in ids for a in arms('none')]
    seq += [f'profile.{m}' for m in ids]
    for mode in P['modes'][1:]:
        seq += [f'isa-probe.{mode}.{m}' for m in ids]
        seq += [f'accuracy.{m}.{a}' for m in ids for a in arms(mode)]
    return seq + timing_stages()


def in_part(stage, part):
    one_thread = stage.startswith('timing.') and stage.endswith('.1')
    return part == 'all' or (part == 'a' and not one_thread) or (part == 'b' and one_thread)


def stage_mode(stage):
    p = stage.split('.')
    if p[0] == 'accuracy':
        return cap_of(split_arm(p[2])[0])
    if p[0] in ('isa-probe', 'timing'):
        return cap_of(p[1])
    return None


def stage_threads(stage):
    p = stage.split('.')
    return int(p[2]) if p[0] == 'timing' else PROTOCOL['accuracy']['threads']


# ---------------------------------------------------------------- identity
def validate_splits(cfg):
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
    return {'counts': {k: len(v) for k, v in values.items()},
            'id_list_sha256': {k: hashlib.sha256(json.dumps(v).encode()).hexdigest() for k, v in values.items()}}


def identity_paths(cfg, frozen):
    data = Path(cfg['data'])
    paths = []
    for mid in frozen['order']:
        rec = frozen['models'][mid]
        paths += [Path(rec['graph'])] + [Path(p) for p in rec['receipts']]
    paths.append(p1a_calibration(cfg))
    paths += [Path(p) for p in cfg['environment_files']]
    paths += [Path(cfg['calibration_manifest']), Path(cfg['image_report']), data / 'training-manifest.json',
              data / 'development-manifest.json', data / 'development-images.json', data / 'annotations/development.json',
              protocol_path(cfg), models_file(cfg)]
    paths += sorted(p for p in RUNTIME.rglob('*') if p.is_file() and p.suffix in ('.py', '.json', '.sh')
                    and '__pycache__' not in p.parts)
    return paths


def identity(cfg):
    frozen = frozen_models(cfg)
    if frozen is None:
        raise ValueError('results/models.json missing (the suite freezes it before the first stage)')
    versions = {d.metadata['Name'].lower(): d.version for d in importlib.metadata.distributions()}
    for name, expected in cfg['expected_packages'].items():
        if versions.get(name) != expected:
            raise ValueError(f'Pinned package differs: {name}: {versions.get(name)} != {expected}')
    return {'settings': cfg, 'models': frozen['order'], 'absent': frozen['absent'], 'splits': validate_splits(cfg),
            'files': {str(p.resolve()): sha(p) for p in identity_paths(cfg, frozen)}, 'packages': versions,
            'python': sys.version, 'executable': sys.executable}


# ---------------------------------------------------------------- small helpers
def model_rec(cfg, mid):
    return frozen_models(cfg)['models'][mid]


def graph_xml(root, mid, variant):
    stage = f'quantize.{mid}' if PROTOCOL['variants'][variant]['graph'] == 'int8-ir' else f'convert.{mid}'
    return Path(base.require(root, stage)['xml'])


def unrestricted_layers(root, mid, variant):
    import cpu_deploy
    return cpu_deploy.runtime_layers(base.require(root, f'accuracy.{mid}.none-{variant}'))


def parity(name, reference, candidate, limits):
    import cpu_deploy
    return cpu_deploy.parity(name, reference, candidate, limits)


def write_gz(path, value):
    with open(path, 'wb') as raw, gzip.GzipFile(fileobj=raw, mode='wb', mtime=0) as f:
        f.write(json.dumps(value, separators=(',', ':')).encode())


def perf_count_gate(nodes, spec):
    """PERF_COUNT evidence: executed exec types under the cap must avoid the forbidden tokens, and the executed
    compute nodes must mostly name the required ISA family."""
    tokens = [t.lower() for t in spec['forbidden_primitive_tokens']]
    bad = sorted({str(n['exec_type']) for n in nodes if any(t in str(n['exec_type']).lower() for t in tokens)})
    compute = [n for n in nodes if n['node_type'] in COMPUTE_LAYERS]
    token = spec['required_compute_token'].lower()
    hit = sum(token in str(n['exec_type']).lower() for n in compute)
    fraction = hit / len(compute) if compute else 0.0
    failures = []
    if bad:
        failures.append(f'PERF_COUNT executed forbidden kernels: {bad[:6]}')
    if fraction < spec['required_fraction']:
        failures.append(f'PERF_COUNT: only {hit}/{len(compute)} executed compute nodes use {token!r} kernels')
    return {'passed': not failures, 'failures': failures, 'executed_nodes': len(nodes), 'executed_compute_nodes': len(compute),
            'compute_with_required_token': hit, 'fraction': fraction,
            'executed_compute_exec_types': dict(sorted(Counter(str(n['exec_type']) for n in compute).items())),
            'forbidden_exec_types': bad}


def profile_tensors(cfg, model_name, count):
    import run as base_run
    from models import preprocess
    rows, loaded = base_run.images(cfg, 'development', count)
    return [preprocess(im, model_name, PROTOCOL['calibration']['size']) for im in loaded], [r['id'] for r in rows]


# ---------------------------------------------------------------- stages
def stage_calibration(cfg, work):
    case = {'model': PROTOCOL['calibration']['preprocess_model'], 'size': PROTOCOL['calibration']['size'], 'target': 'cpu'}
    value = base.stage_calibration(cfg, case, work)  # P1a code: calibration500 in manifest order, uint8/255 if exact
    if value['encoding'] != 'uint8/255' or value['shape'][0] != PROTOCOL['calibration']['images']:
        raise ValueError(f"Calibration tensors not uint8/255 x {PROTOCOL['calibration']['images']}: {value['encoding']} {value['shape']}")
    p1 = read(p1a_calibration(cfg))
    gate = {'p1a_receipt': str(p1a_calibration(cfg)), 'p1a_tensors_sha256': p1.get('tensors_sha256'),
            'ids_equal': p1.get('calibration_ids') == value['calibration_ids'],
            'tensors_equal': p1.get('tensors_sha256') == value['tensors_sha256'], 'rule': PROTOCOL['calibration']['reproduction_gate']['rule']}
    if p1.get('status') != 'passed' or not gate['ids_equal'] or not gate['tensors_equal']:
        raise ValueError(f'Calibration reproduction gate failed: {json.dumps(gate)}')
    value['p1a_reproduction'] = dict(gate, passed=True)
    return value


def stage_convert(cfg, mid, work):
    import ov_backend
    rec = model_rec(cfg, mid)
    if sha(rec['graph']) != rec['graph_sha256']:
        raise ValueError('Source graph changed')
    value = ov_backend.convert(rec['graph'], work / 'fp32.xml')
    value.update(source_graph=rec['graph'], source_graph_sha256=rec['graph_sha256'], p2c_case=rec['p2c_case'])
    return value


def stage_quantize(cfg, root, mid, work):
    import ov_backend
    calibration = base.require(root, 'calibration')
    fp32 = base.require(root, f'convert.{mid}')['xml']
    n = PROTOCOL['nncf']['calibration_images']
    write(work / 'indices.json', list(range(n)))
    command = [cfg['nncf_python'], str(RUNTIME / 'cpu_deploy_v2_20261026' / 'quantize_v2.py'), '--xml', fp32,
               '--calibration', calibration['tensors'], '--encoding', calibration['encoding'],
               '--calibration-sha256', calibration['tensors_sha256'], '--indices', str(work / 'indices.json'),
               '--preset', PROTOCOL['nncf']['preset'], '--output', str(work / 'int8.xml'), '--receipt', str(work / 'nncf.json'),
               '--expected', json.dumps(cfg['expected_nncf_packages'])]
    env = {k: v for k, v in os.environ.items() if k != 'PYTHONPATH'}  # the NNCF venv must not see the runtime overlay
    result = subprocess.run(command, capture_output=True, text=True, env=env)
    (work / 'nncf.log').write_text(result.stdout + '\n--- stderr ---\n' + result.stderr, encoding='utf-8')
    if result.returncode != 0:
        raise RuntimeError(f'NNCF quantisation failed ({result.returncode}): {result.stderr[-2500:]}')
    receipt = read(work / 'nncf.json')
    if receipt['calibration_count'] != n or receipt['preset'] != PROTOCOL['nncf']['preset']:
        raise ValueError('NNCF receipt differs from the protocol')
    _, evidence, layers = ov_backend.compile_cpu(work / 'int8.xml', 4, 'f32')
    write(work / 'runtime-layers-f32-4.json', layers)
    if evidence['runtime']['compute_int8_layers'] == 0:
        raise ValueError('No INT8 compute layers in the compiled runtime graph')
    return {'xml': str(work / 'int8.xml'), 'preset': PROTOCOL['nncf']['preset'], 'calibration_images': n, 'nncf': receipt,
            'runtime_evidence_f32_4': evidence, 'fq_audit': deploy_ov.fq_audit(work / 'int8.xml'),
            'bytes': ov_backend.ir_bytes(work / 'int8.xml')}


class OVPredictor:
    def __init__(self, model_name, xml, threads, hint, categories):
        import ov_backend
        self.model, self.categories, self.size = model_name, categories, PROTOCOL['calibration']['size']
        self.runner = ov_backend.Runner(xml, threads, hint)
        self.evidence, self.layers = self.runner.evidence, self.runner.layers

    def prepare(self, image):
        from models import preprocess
        return preprocess(image, self.model, self.size)

    def rows(self, outputs, image, image_id):
        from models import prediction_rows
        return prediction_rows(outputs, self.model, self.size, image, image_id, self.categories)

    def __call__(self, image, image_id):
        return self.rows(self.runner(self.prepare(image)), image, image_id)


def stage_accuracy(cfg, root, mid, arm, work):
    import run as base_run
    from paper_diagnostics import coco_accuracy
    P = PROTOCOL
    mode, variant = split_arm(arm)
    rec = model_rec(cfg, mid)
    if mode != 'none':
        base.require(root, f'isa-probe.{mode}.{mid}')
    deploy_ov.check_cap_environment(P, cap_of(mode))
    xml = graph_xml(root, mid, variant)
    predictor = OVPredictor(rec['model'], xml, P['accuracy']['threads'], P['variants'][variant]['hint'], base.categories(cfg))
    annotations = read(Path(cfg['data']) / 'annotations/development.json')
    rows, loaded = base_run.images(cfg, 'development', P['accuracy']['images'])
    predictions = []
    for i, (row, image) in enumerate(zip(rows, loaded), 1):
        predictions.extend(predictor(image, row['id']))
        if i % 250 == 0:
            print(f'Accuracy {mid} {arm} {i}/{len(rows)}', flush=True)
    if not predictions:
        raise ValueError('No detections')
    write_gz(work / 'predictions.json.gz', predictions)
    write(work / 'runtime-layers.json', predictor.layers)
    ids = [r['id'] for r in rows]
    metrics = coco_accuracy(annotations, predictions, ids)
    value = {'accuracy': metrics, 'image_ids': ids, 'model': mid, 'arm': arm, 'mode': mode, 'variant': variant,
             'graph': str(xml), **base.graph_digest(xml), 'openvino': predictor.evidence, 'gates': {}}
    gates = value['gates']
    if variant == 'int8' and predictor.evidence['runtime']['compute_int8_layers'] == 0:
        raise ValueError('INT8 arm has no INT8 compute layers')
    if arm == 'none-fp32':
        reference = read(rec['reference_ort_receipt'])
        if reference['image_ids'] != ids:
            raise ValueError('Development image order differs from the p2c ORT receipt')
        gates['runtime_parity'] = dict(parity('OV FP32 vs p2c ORT FP32 (same graph)', reference['accuracy'], metrics,
                                              P['gates']['runtime_parity']), reference=rec['reference_ort_receipt'])
    if mode != 'none':
        spec = P['edge_modes'][mode]
        verdict = deploy_ov.isa_gate(predictor.layers, spec, P['forbidden_runtime_precisions'],
                                     unrestricted_layers(root, mid, variant))
        gates['isa'] = verdict
        if not verdict['passed']:
            raise ValueError(f'ISA-cap gate failed (arm not supported): {verdict["failures"]}')
        reference = base.require(root, f'accuracy.{mid}.none-{variant}')['accuracy']
        kind = 'fp32' if variant == 'fp32' else 'int8'
        gates['edge_parity'] = dict(parity(f'capped {kind} vs unrestricted none-{variant}', reference, metrics,
                                           P['gates']['edge_parity'][kind]), unrestricted_arm=f'none-{variant}')
    return value


def stage_profile(cfg, root, mid, work):
    import ov_profile
    rec = model_rec(cfg, mid)
    pc = PROTOCOL['gates']['perf_count']
    tensors, ids = profile_tensors(cfg, rec['model'], pc['images'])
    out = {}
    for variant in PROTOCOL['mode_variants']['none']:
        xml = graph_xml(root, mid, variant)
        summary, nodes = ov_profile.profile(xml, 4, PROTOCOL['variants'][variant]['hint'], tensors, pc['warmup'])
        write(work / f'perf-count-{variant}.json', nodes)
        compute = Counter(str(n['exec_type']) for n in nodes if n['node_type'] in COMPUTE_LAYERS)
        out[variant] = {'sum_of_layer_means_ms': summary['sum_of_layer_means_ms'],
                        'executed_compute_exec_types': dict(sorted(compute.items())),
                        'by_exec_type_top': dict(list(summary['by_exec_type'].items())[:10]), 'runtime': summary['runtime']}
    return {'profiles': out, 'image_ids': ids, 'scope': 'unrestricted PERF_COUNT evidence (AMX/BF16 kernels) for contrast'}


def stage_isa_probe(cfg, root, mode, mid, work):
    import ov_backend
    import ov_profile
    P = PROTOCOL
    spec = P['edge_modes'][mode]
    environment = deploy_ov.check_cap_environment(P, mode)
    rec = model_rec(cfg, mid)
    pc = P['gates']['perf_count']
    tensors, _ = profile_tensors(cfg, rec['model'], pc['images'])
    results, failures, effective = {}, [], False
    for variant in P['mode_variants'][mode]:
        xml = graph_xml(root, mid, variant)
        hint = P['variants'][variant]['hint']
        _, evidence, layers = ov_backend.compile_cpu(xml, 4, hint)
        write(work / f'runtime-layers-{variant}.json', layers)
        reference = unrestricted_layers(root, mid, variant)
        verdict = deploy_ov.isa_gate(layers, spec, P['forbidden_runtime_precisions'], reference)
        active = deploy_ov.cap_effective(layers, reference, spec['forbidden_primitive_tokens'])
        effective = effective or active
        summary, nodes = ov_profile.profile(xml, 4, hint, tensors, pc['warmup'])
        write(work / f'perf-count-{variant}.json', nodes)
        perf = perf_count_gate(nodes, spec)
        unrestricted = Counter(str(r.get('primitive')) for r in reference if r.get('layer') in COMPUTE_LAYERS)
        results[variant] = {'xml': str(xml), 'verdict': verdict, 'cap_effective': active, 'perf_count': perf,
                            'unrestricted_compute_primitives': dict(sorted(unrestricted.items())),
                            'device': evidence['device'], 'compiled': evidence['compiled'],
                            'perf_count_sum_ms': summary['sum_of_layer_means_ms']}
        failures += [f'{variant}: {f}' for f in verdict['failures'] + perf['failures']]
    if spec['require_effective_cap'] and not effective:
        failures.append('cap not demonstrably effective: no unrestricted graph used a forbidden kernel that the capped '
                        'graph avoids (cap ignored, or nothing to restrict on this host)')
    value = {'mode': mode, 'model': mid, 'environment': environment, 'spec': spec, 'graphs': results,
             'cap_effective_any': effective,
             'onednn_verbose': deploy_ov.onednn_verbose(graph_xml(root, mid, 'fp32'), os.environ)}
    write(work / 'probe.json', dict(value, failures=failures))
    if failures:
        raise ValueError('ISA-cap gate failed; arms reported as not supported: ' + '; '.join(failures))
    return value


def co_tenants():
    if not shutil.which('squeue'):
        return {'status': 'squeue not available'}
    try:
        r = subprocess.run(['squeue', '-w', platform.node().split('.')[0], '-h', '-o', '%i %u %C %b %M'],
                           capture_output=True, text=True, timeout=30)
        return {'utc': datetime.now(timezone.utc).isoformat(), 'lines': r.stdout.strip().splitlines()[:50]}
    except Exception as error:  # evidence only
        return {'status': f'failed: {error}'}


def load_average():
    return list(os.getloadavg()) if hasattr(os, 'getloadavg') else None


def summarize_samples(rounds):
    """rounds: list of dicts with e2e/net/pre/post lists (ms). Median of round medians + pooled statistics."""
    def q(values, p):
        values = sorted(values)
        k = (len(values) - 1) * p / 100
        lo, hi = int(k), min(int(k) + 1, len(values) - 1)
        return values[lo] + (values[hi] - values[lo]) * (k - lo)
    out = {}
    for key in ('e2e', 'net', 'pre', 'post'):
        meds = [statistics.median(r[key]) for r in rounds]
        pooled = [x for r in rounds for x in r[key]]
        out[key] = {'median_of_round_medians': statistics.median(meds), 'round_medians': meds,
                    'round_min': min(meds), 'round_max': max(meds),
                    'spread': (max(meds) - min(meds)) / statistics.median(meds) if statistics.median(meds) else None,
                    'pooled_p50': q(pooled, 50), 'pooled_p95': q(pooled, 95), 'pooled_mean': statistics.fmean(pooled),
                    'samples': len(pooled)}
    return out


def stage_timing(cfg, root, mode, threads, work):
    import ov_backend
    import run as base_run
    from models import preprocess, prediction_rows
    P, T = PROTOCOL, PROTOCOL['timing']
    cap = cap_of(mode)
    deploy_ov.check_cap_environment(P, cap)
    size = P['calibration']['size']
    cats = base.categories(cfg)
    rows, loaded = base_run.images(cfg, 'development', T['images'])
    ids = [r['id'] for r in rows]
    before = co_tenants()
    variants, blocked = {}, {}
    for mid in frozen_models(cfg)['order']:
        rec = model_rec(cfg, mid)
        for variant in P['mode_variants'][mode]:
            key, arm = f'{mid}:{variant}', f'{mode}-{variant}'
            try:
                acc = base.require(root, f'accuracy.{mid}.{arm}')
                ref = base.require(root, f'accuracy.{mid}.none-fp32')
                loss = 100 * (ref['accuracy']['AP'] - acc['accuracy']['AP'])
                if loss > P['gates']['timing_max_ap_loss_points']:
                    raise ValueError(f'AP loss {loss:.2f} vs none-fp32 exceeds the timing gate')
                if acc['image_ids'][:len(ids)] != ids:
                    raise ValueError('Timing image order differs from the accuracy receipt')
                if cap:
                    base.require(root, f'isa-probe.{mode}.{mid}')
                xml = graph_xml(root, mid, variant)
                digest = base.graph_digest(xml)
                if any(digest[k] != acc[k] for k in ('xml_sha256', 'bin_sha256')):
                    raise ValueError('Timed IR differs from the accuracy IR')
                runner = ov_backend.Runner(xml, threads, P['variants'][variant]['hint'])
                gate = None
                if cap:
                    gate = deploy_ov.isa_gate(runner.layers, P['edge_modes'][mode], P['forbidden_runtime_precisions'],
                                              unrestricted_layers(root, mid, variant))
                    if not gate['passed']:
                        raise ValueError(f'ISA-cap gate failed in the timing process: {gate["failures"]}')
                    deploy_ov.primitive_tokens_ok(runner.evidence['runtime']['compute_primitives'], P['edge_modes'][mode])
                variants[key] = {'model': mid, 'variant': variant, 'arm': arm, 'model_name': rec['model'], 'runner': runner,
                                 'digest': digest, 'evidence': runner.evidence, 'isa_gate': gate, 'AP': acc['accuracy']['AP']}
            except Exception as error:
                blocked[key] = str(error)[:600]
    if not variants:
        raise ValueError('No variant of this mode can be timed: ' + json.dumps(blocked)[:3000])
    clock = time.perf_counter_ns

    def once(var, image, image_id):
        t0 = clock()
        tensor = preprocess(image, var['model_name'], size)
        t1 = clock()
        outputs = var['runner'](tensor)
        t2 = clock()
        prediction_rows(outputs, var['model_name'], size, image, image_id, cats)
        t3 = clock()
        return (t3 - t0) / 1e6, (t2 - t1) / 1e6, (t1 - t0) / 1e6, (t3 - t2) / 1e6

    n = len(loaded)
    for key in sorted(variants):
        for i in range(T['warmup']):
            once(variants[key], loaded[i % n], ids[i % n])
    mode_index = P['modes'].index(mode)
    samples = {key: [] for key in variants}
    failed, orders, loads = {}, [], []
    for r in range(T['rounds']):
        order = sorted(variants)
        random.Random(T['seed'] + 1000 * threads + 100 * mode_index + r).shuffle(order)
        orders.append(order)
        loads.append(load_average())
        for key in order:
            if key in failed:
                continue
            var = variants[key]
            try:
                for i in range(T['slot_warmup']):
                    once(var, loaded[i % n], ids[i % n])
                cur = {'e2e': [], 'net': [], 'pre': [], 'post': []}
                for _ in range(T['passes']):
                    for row, image in zip(rows, loaded):
                        e2e, net, pre, post = once(var, image, row['id'])
                        cur['e2e'].append(round(e2e, 4))
                        cur['net'].append(round(net, 4))
                        cur['pre'].append(round(pre, 4))
                        cur['post'].append(round(post, 4))
                samples[key].append(cur)
            except Exception as error:
                failed[key] = f'round {r}: {error}'[:600]
        print(f'timing {mode} {threads}t round {r + 1}/{T["rounds"]} done', flush=True)
    write_gz(work / 'timings.json.gz', samples)
    out = {}
    for key, var in variants.items():
        entry = {'model': var['model'], 'variant': var['variant'], 'arm': var['arm'], 'AP': var['AP'], **var['digest'],
                 'compiled': var['evidence']['compiled'], 'runtime': var['evidence']['runtime'],
                 'isa_gate_passed': None if var['isa_gate'] is None else var['isa_gate']['passed']}
        if key in failed:
            entry.update(status='failed', reason=failed[key])
        else:
            entry.update(status='passed', **summarize_samples(samples[key]))
        out[key] = entry
    import openvino
    return {'mode': mode, 'threads': threads, 'image_ids': ids, 'variants': out, 'blocked': blocked, 'orders': orders,
            'load_average_per_round': loads, 'co_tenants_before': before, 'co_tenants_after': co_tenants(),
            'device': ov_backend.device_info(), 'openvino': openvino.__version__,
            'isa_cap_environment': {k: os.environ.get(k) for k in P['isa_cap_env_vars']},
            'scope': P['timing_scope'], 'order_rule': T['order']}


# ---------------------------------------------------------------- worker / orchestration
def run_stage(cfg, root, stage, work):
    p = stage.split('.')
    if stage == 'calibration':
        return stage_calibration(cfg, work)
    if p[0] == 'convert':
        return stage_convert(cfg, p[1], work)
    if p[0] == 'quantize':
        return stage_quantize(cfg, root, p[1], work)
    if p[0] == 'accuracy':
        return stage_accuracy(cfg, root, p[1], p[2], work)
    if p[0] == 'profile':
        return stage_profile(cfg, root, p[1], work)
    if p[0] == 'isa-probe':
        return stage_isa_probe(cfg, root, p[1], p[2], work)
    if p[0] == 'timing':
        return stage_timing(cfg, root, p[1], int(p[2]), work)
    raise ValueError(f'Unknown stage {stage}')


def worker(cfg, stage):
    import run as base_run
    allocation_gate('cpu')
    deploy_ov.check_cap_environment(PROTOCOL, stage_mode(stage))  # unrestricted stages refuse any cap variable
    root = results_root(cfg)
    if identity(cfg) != read(root / 'identity.json'):
        raise ValueError('Inputs, runtime or settings changed')
    if (root / 'completed' / f'{stage}.json').exists():
        base.require(root, stage)
        print('Already passed:', stage, flush=True)
        return
    threads = stage_threads(stage)
    work = root / 'attempts' / stage / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-' + uuid.uuid4().hex[:8])
    work.mkdir(parents=True, exist_ok=False)
    report = {'status': 'running', 'stage': stage, 'work': str(work), 'isa_mode': stage_mode(stage), 'threads': threads}
    write(work / 'status.json', report)
    started = time.time()
    try:
        report['hardware'] = base_run.configure_worker({'target': 'cpu'}, threads)  # pins to the first <threads> CPUs
        report['isa_cap_environment'] = {k: os.environ.get(k) for k in PROTOCOL['isa_cap_env_vars']}
        value = run_stage(cfg, root, stage, work)
        report.update(value, status='passed', seconds=time.time() - started)
        report['outputs'] = {str(p): sha(p) for p in work.rglob('*') if p.is_file() and p.name != 'status.json'}
        write(work / 'status.json', report)
        write(root / 'completed' / f'{stage}.json', report)
    except Exception as error:
        report.update(status='failed', error=str(error), traceback=traceback.format_exc(), seconds=time.time() - started)
        write(work / 'status.json', report)
        raise


def freeze_models(cfg):
    path = models_file(cfg)
    if path.is_file():
        return read(path)
    value = resolve_models(cfg, hash_files=True)
    write(path, value)
    return value


def suite(cfg, settings_path, part='all'):
    allocation_gate('cpu')
    root = results_root(cfg)
    root.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(root / 'running.lock', os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.write(descriptor, str(os.getpid()).encode())
    os.close(descriptor)
    try:
        frozen = freeze_models(cfg)
        print('Models:', frozen['order'], 'absent:', [a['id'] for a in frozen['absent']], flush=True)
        current = identity(cfg)
        if (root / 'identity.json').exists():
            if read(root / 'identity.json') != current:
                raise ValueError('Study identity changed; use a new study root')
        else:
            write(root / 'identity.json', current)
        for stage in [s for s in stage_sequence(frozen['order']) if in_part(s, part)]:
            threads = str(stage_threads(stage))
            env = dict(os.environ, OMP_NUM_THREADS=threads, MKL_NUM_THREADS=threads, OPENBLAS_NUM_THREADS=threads,
                       NUMEXPR_NUM_THREADS=threads, YOLO_AUTOINSTALL='false', YOLO_OFFLINE='1', CUDA_VISIBLE_DEVICES='')
            env = deploy_ov.stage_environment(PROTOCOL, env, stage_mode(stage))
            command = [sys.executable, '-u', str(Path(__file__).resolve()), '--settings', str(settings_path),
                       '--mode', 'worker', '--stage', stage]
            log = root / 'logs' / (stage + '-' + uuid.uuid4().hex[:8] + '.log')
            log.parent.mkdir(exist_ok=True)
            started = time.time()
            with log.open('w', encoding='utf-8') as output:
                code = subprocess.run(command, env=env, stdout=output, stderr=subprocess.STDOUT).returncode
            print(f"{'PASS' if code == 0 else 'FAILED'} {stage} {time.time() - started:.0f}s log: {log}", flush=True)
        return summarize(cfg)
    finally:
        (root / 'running.lock').unlink()


# ---------------------------------------------------------------- summaries (stdlib)
def try_require(root, stage):
    try:
        return base.require(root, stage), None
    except Exception as error:
        attempts = sorted((root / 'attempts' / stage).glob('*/status.json')) if (root / 'attempts' / stage).exists() else []
        if attempts:
            status = read(attempts[-1])
            return None, f"{stage}: {status.get('error', status.get('status'))}"[:500]
        return None, f'{stage}: not run ({error})'[:300]


def reference_rows(cfg):
    """cpu-deploy-v2 rows (informational cross-study drift check); {} if unavailable."""
    path = Path(cfg.get('reference_study_root', '')) / 'results' / 'accuracy-latency.json'
    try:
        return {(r['case'], r['arm'], int(r['threads'])): r for r in read(path)['rows']}
    except Exception:
        return {}


V2_CASE = {'yolo26n': 'cpu-yolo26n-640', 'yolo11n': 'cpu-yolo11n-640', 'yolo26s-v2': 'cpu-yolo26s-640', 'yolo11s-v2': 'cpu-yolo11s-640'}


def v2_arm(mode, variant):
    kind = 'fp32' if variant == 'fp32' else ('bf16' if variant == 'bf16' else 'int8-mixed')
    return f'ov-{kind}' if mode == 'none' else f'edge-{mode}-ov-{kind}'


def build_rows(cfg):
    root = results_root(cfg)
    frozen = frozen_models(cfg) or {'order': [], 'models': {}}
    refs = reference_rows(cfg)
    rows = []
    for tstage in timing_stages():
        _, mode, threads = tstage.split('.')
        threads = int(threads)
        timing, treason = try_require(root, tstage)
        for mid in frozen['order']:
            rec = frozen['models'][mid]
            for variant in PROTOCOL['mode_variants'][mode]:
                arm = f'{mode}-{variant}'
                row = {'mode': mode, 'threads': threads, 'model': mid, 'family': rec['family'], 'role': rec['role'],
                       'level': rec.get('level'), 'variant': variant, 'arm': arm, 'macs': rec.get('macs'),
                       'params': rec.get('params'), 'status': 'incomplete'}
                acc, reason = try_require(root, f'accuracy.{mid}.{arm}')
                if acc is None:
                    row['reason'] = reason
                    rows.append(row)
                    continue
                ev = (acc.get('openvino') or {}).get('runtime') or {}
                row.update({k: 100 * acc['accuracy'][k] for k in ('AP', 'AP50', 'AP75', 'APsmall', 'APmedium', 'APlarge')})
                row.update(ir_MB=acc['bytes'] / 1e6, compute_layers=ev.get('compute_layers'), int8_layers=ev.get('compute_int8_layers'),
                           bf16_layers=ev.get('compute_bf16_layers'), amx_primitives=ev.get('compute_amx_primitives'),
                           compiled_precision=str((acc.get('openvino') or {}).get('compiled', {}).get('INFERENCE_PRECISION_HINT')),
                           status='accuracy-only')
                if timing is None:
                    row['reason'] = treason
                else:
                    entry = timing['variants'].get(f'{mid}:{variant}')
                    if entry is None:
                        row['reason'] = 'blocked: ' + timing['blocked'].get(f'{mid}:{variant}', 'not in timing receipt')
                    elif entry['status'] != 'passed':
                        row['reason'] = entry.get('reason')
                    elif entry.get('xml_sha256') != acc.get('xml_sha256'):
                        row['reason'] = 'accuracy/timing IR differ'
                    else:
                        row.update(status='passed', e2e_ms=entry['e2e']['median_of_round_medians'],
                                   network_ms=entry['net']['median_of_round_medians'],
                                   preprocess_ms=entry['pre']['median_of_round_medians'],
                                   postprocess_ms=entry['post']['median_of_round_medians'],
                                   e2e_round_min=entry['e2e']['round_min'], e2e_round_max=entry['e2e']['round_max'],
                                   network_round_min=entry['net']['round_min'], network_round_max=entry['net']['round_max'],
                                   e2e_spread=entry['e2e']['spread'], network_spread=entry['net']['spread'],
                                   pooled_e2e_p50=entry['e2e']['pooled_p50'], pooled_e2e_p95=entry['e2e']['pooled_p95'],
                                   pooled_e2e_mean=entry['e2e']['pooled_mean'], samples=entry['e2e']['samples'],
                                   host=(timing.get('hardware') or {}).get('host'))
                ref = refs.get((V2_CASE.get(mid), v2_arm(mode, variant), threads))
                if ref and ref.get('median_ms') and row.get('e2e_ms'):
                    row.update(v2_AP=ref.get('AP'), v2_e2e_ms=ref['median_ms'], ratio_vs_v2=row['e2e_ms'] / ref['median_ms'])
                rows.append(row)
    index = {(r['mode'], r['threads'], r['model'], r['variant']): r for r in rows}
    for r in rows:
        if r['status'] != 'passed':
            continue
        fam = PROTOCOL['families'][r['family']]
        for label, mid in (('nano', fam['nano']), ('dense_s', fam['dense_s'])):
            ref = index.get((r['mode'], r['threads'], mid, r['variant']))
            if ref and ref['status'] == 'passed':
                r[f'e2e_ratio_vs_{label}'] = r['e2e_ms'] / ref['e2e_ms']
                r[f'dAP_vs_{label}'] = r['AP'] - ref['AP']
    return rows


def build_gaps(rows):
    margin = PROTOCOL['dense_line']['margin_points']
    out = []
    groups = {}
    for r in rows:
        if r['status'] == 'passed':
            groups.setdefault((r['mode'], r['threads'], r['family']), []).append(r)
    for (mode, threads, family), members in groups.items():
        fam = PROTOCOL['families'][family]
        dense = {(r['model'], r['variant']): r for r in members if r['model'] in (fam['nano'], fam['dense_s'])}
        for metric in PROTOCOL['dense_line']['metrics']:
            lat = 'e2e_ms' if metric == 'e2e' else 'network_ms'
            points = [(r[lat], r['AP'], f"{r['model']}:{r['variant']}") for r in dense.values()]
            frontier = LN.pareto(points) if points else []
            for c in [r for r in members if r['role'] == 'pruned-kd']:
                rec = {'mode': mode, 'threads': threads, 'family': family, 'metric': metric, 'candidate': c['model'],
                       'variant': c['variant'], 'level': c['level'], 'AP': c['AP'], 'latency_ms': c[lat]}
                rng = (c[f'{metric}_round_min'], c[f'{metric}_round_max'])
                nano, ds = dense.get((fam['nano'], c['variant'])), dense.get((fam['dense_s'], c['variant']))
                if nano and ds:
                    env, degenerate = LN.line_envelope((nano[lat], nano['AP']), (ds[lat], ds['AP']))
                    g = LN.gap_record((c[lat], c['AP']), env, margin, rng)
                    rec.update({f'line_{k}': v for k, v in g.items()}, line_degenerate=degenerate,
                               nano_latency_ms=nano[lat], nano_AP=nano['AP'], dense_s_latency_ms=ds[lat], dense_s_AP=ds['AP'])
                else:
                    rec['line_reason'] = 'dense nano or dense s of the same variant missing'
                if frontier:
                    g = LN.gap_record((c[lat], c['AP']), frontier, margin, rng)
                    rec.update({f'frontier_{k}': v for k, v in g.items()}, frontier_points=[p[2] for p in frontier])
                out.append(rec)
    return out


def answer_table(gaps):
    """Per mode / threads / metric / family: the best pruned-KD variant by frontier gap and the verdict counts."""
    out = []
    keys = sorted({(g['mode'], g['threads'], g['metric'], g['family']) for g in gaps},
                  key=lambda k: (PROTOCOL['modes'].index(k[0]), -k[1], k[2], k[3]))
    for k in keys:
        members = [g for g in gaps if (g['mode'], g['threads'], g['metric'], g['family']) == k and 'frontier_gap_points' in g]
        if not members:
            continue
        best = max(members, key=lambda g: g['frontier_gap_points'])
        out.append({'mode': k[0], 'threads': k[1], 'metric': k[2], 'family': k[3],
                    'best_candidate': f"{best['candidate']}:{best['variant']}", 'best_frontier_gap': best['frontier_gap_points'],
                    'best_verdict': best['frontier_verdict'], 'best_position': best['frontier_position'],
                    'above': sum(g['frontier_verdict'] == 'above' for g in members),
                    'on': sum(g['frontier_verdict'] == 'on' for g in members),
                    'below': sum(g['frontier_verdict'] == 'below' for g in members)})
    return out


def isa_evidence(cfg):
    root = results_root(cfg)
    out = []
    for mid in present_ids(cfg):
        prof, _ = try_require(root, f'profile.{mid}')
        for mode in PROTOCOL['modes'][1:]:
            probe, reason = try_require(root, f'isa-probe.{mode}.{mid}')
            row = {'mode': mode, 'model': mid, 'status': 'passed' if probe else 'failed/missing', 'reason': reason}
            if probe:
                row['cap_effective'] = probe['cap_effective_any']
                for v, g in probe['graphs'].items():
                    row[f'{v}_capped_exec_graph'] = sorted(g['verdict']['compute_primitives'])
                    row[f'{v}_capped_perf_count'] = sorted(g['perf_count']['executed_compute_exec_types'])
                    row[f'{v}_unrestricted_exec_graph'] = sorted(g['unrestricted_compute_primitives'])
            if prof:
                for v, p in prof['profiles'].items():
                    row[f'{v}_unrestricted_perf_count'] = sorted(p['executed_compute_exec_types'])
            out.append(row)
    return out


CSV_FIELDS = ['mode', 'threads', 'model', 'family', 'role', 'level', 'variant', 'arm', 'status', 'AP', 'AP50', 'AP75', 'APsmall',
              'APmedium', 'APlarge', 'e2e_ms', 'network_ms', 'preprocess_ms', 'postprocess_ms', 'e2e_round_min', 'e2e_round_max',
              'e2e_spread', 'network_spread', 'pooled_e2e_p50', 'pooled_e2e_p95', 'pooled_e2e_mean', 'samples', 'e2e_ratio_vs_nano',
              'dAP_vs_nano', 'e2e_ratio_vs_dense_s', 'dAP_vs_dense_s', 'macs', 'params', 'ir_MB', 'compiled_precision',
              'compute_layers', 'int8_layers', 'bf16_layers', 'amx_primitives', 'v2_AP', 'v2_e2e_ms', 'ratio_vs_v2', 'host', 'reason']
GAP_FIELDS = ['mode', 'threads', 'family', 'metric', 'candidate', 'variant', 'level', 'AP', 'latency_ms',
              'line_gap_points', 'line_verdict', 'line_position', 'line_gap_lo', 'line_gap_hi', 'line_gap_vs_linear_extrapolation',
              'line_reference_AP', 'line_degenerate', 'nano_latency_ms', 'nano_AP', 'dense_s_latency_ms', 'dense_s_AP',
              'frontier_gap_points', 'frontier_verdict', 'frontier_position', 'frontier_gap_lo', 'frontier_gap_hi',
              'frontier_reference_AP', 'frontier_points', 'line_reason']


def write_csv(path, fields, rows):
    import csv
    with Path(path).open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        for r in rows:
            writer.writerow({k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in r.items()})


def summarize(cfg):
    configure(cfg)
    root = results_root(cfg)
    root.mkdir(parents=True, exist_ok=True)
    rows = build_rows(cfg)
    gaps = build_gaps(rows)
    answer = answer_table(gaps)
    evidence = isa_evidence(cfg)
    frozen = frozen_models(cfg) or {'order': [], 'absent': []}
    failed = {}
    for stage in stage_sequence(frozen['order']):
        if not (root / 'completed' / f'{stage}.json').exists() and (root / 'attempts' / stage).exists():
            failed[stage] = try_require(root, stage)[1]
    timing_meta = {}
    for tstage in timing_stages():
        value, _ = try_require(root, tstage)
        if value:
            timing_meta[tstage] = {'blocked': value['blocked'], 'co_tenants_before': value['co_tenants_before'],
                                   'co_tenants_after': value['co_tenants_after'], 'load_average_per_round': value['load_average_per_round'],
                                   'host': (value.get('hardware') or {}).get('host'), 'seconds': value.get('seconds')}
    status = 'passed' if rows and all(r['status'] == 'passed' for r in rows) and not failed else 'partial'
    summary = {'status': status, 'models': frozen['order'], 'absent': frozen['absent'], 'rows': rows, 'gaps': gaps,
               'answer': answer, 'isa_evidence': evidence, 'failed_stages': failed, 'timing': timing_meta,
               'units': 'AP points (x100); ms', 'timing_scope': PROTOCOL['timing_scope'], 'dense_line_rule': PROTOCOL['dense_line']['rule'],
               'selection': 'development1000 only (exploratory); no val2017, no training'}
    write(root / 'summary.json', summary)
    write_csv(root / 'accuracy-latency.csv', CSV_FIELDS, rows)
    write(root / 'accuracy-latency.json', {'rows': rows, 'units': 'AP points; ms; IR MB = 1e6 bytes',
                                           'timing_scope': PROTOCOL['timing_scope']})
    write_csv(root / 'dense-line-gaps.csv', GAP_FIELDS, gaps)
    (root / 'study-summary.md').write_text(markdown(summary), encoding='utf-8')
    return summary


def markdown(s):
    def f(v, d=2):
        return '' if v is None or v == '' else (f'{v:.{d}f}' if isinstance(v, float) else str(v))

    def table(head, body):
        return ['| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)] + ['| ' + ' | '.join(map(str, b)) + ' |' for b in body]
    out = [f"# {PROTOCOL['study']}: pruning -> KD -> INT8 on the CPU", '',
           f"AP x100 on train2017 development1000 (frozen scorer, 4 threads). Latency = median of {PROTOCOL['timing']['rounds']} round medians; each round runs "
           'every variant of one ISA mode in a seeded shuffled order inside one pinned process. e2e = PIL RGB -> COCO rows; '
           'net = OpenVINO infer call (graph incl. embedded NMS). Development numbers only; no val2017.', '',
           f"Models: {', '.join(s['models'])}. Absent optional: {', '.join(a['id'] for a in s['absent']) or 'none'}.", '']
    out += ['## Thesis question: best pruned-KD variant vs the best-dense frontier (gap in AP points at its latency)', '']
    out += table(['Mode', 'Thr', 'Metric', 'Family', 'Best candidate', 'Gap', 'Verdict', 'Position', 'above/on/below'],
                 [[a['mode'], a['threads'], a['metric'], a['family'], a['best_candidate'], f(a['best_frontier_gap']),
                   a['best_verdict'], a['best_position'], f"{a['above']}/{a['on']}/{a['below']}"] for a in s['answer']] or [['-'] * 9])
    out.append('')
    for mode in PROTOCOL['modes']:
        for threads in PROTOCOL['timing']['threads']:
            body = [[r['model'], r['variant'], r['status'], f(r.get('AP')), f(r.get('APsmall')), f(r.get('e2e_ms'), 3),
                     f(r.get('network_ms'), 3), f(r.get('e2e_spread'), 3), f(r.get('e2e_ratio_vs_nano'), 3),
                     f(r.get('e2e_ratio_vs_dense_s'), 3), f(r.get('ir_MB')),
                     '' if r.get('int8_layers') is None else f"{r['int8_layers']}/{r['bf16_layers']}/{r['amx_primitives']} of {r['compute_layers']}",
                     f(r.get('ratio_vs_v2'), 3), str(r.get('reason') or '')[:80].replace('|', '/')]
                    for r in s['rows'] if r['mode'] == mode and r['threads'] == threads]
            if body:
                out += [f'## Mode {mode}, {threads} thread(s)', '']
                out += table(['Model', 'Var', 'Status', 'AP', 'APs', 'e2e ms', 'net ms', 'spread', 'x nano', 'x dense s', 'IR MB',
                              'INT8/BF16/AMX', 'x v2', 'Reason'], body) + ['']
            gaps = [g for g in s['gaps'] if g['mode'] == mode and g['threads'] == threads]
            if gaps:
                out += [f'### Gaps to the dense line / frontier (mode {mode}, {threads} t)', '']
                out += table(['Metric', 'Candidate', 'Var', 'AP', 'ms', 'line gap', 'line verdict', 'line pos', 'frontier gap',
                              'frontier verdict', 'frontier pos', 'gap range (frontier)'],
                             [[g['metric'], g['candidate'], g['variant'], f(g['AP']), f(g['latency_ms'], 3), f(g.get('line_gap_points')),
                               g.get('line_verdict', ''), g.get('line_position', ''), f(g.get('frontier_gap_points')),
                               g.get('frontier_verdict', ''), g.get('frontier_position', ''),
                               f"{f(g.get('frontier_gap_lo'))}..{f(g.get('frontier_gap_hi'))}"] for g in gaps]) + ['']
    out += ['## ISA-cap evidence (execution graph and PERF_COUNT executed compute kernels)', '']
    out += table(['Mode', 'Model', 'Status', 'Effective', 'INT8 capped (exec graph)', 'INT8 capped (PERF_COUNT)',
                  'INT8 unrestricted (PERF_COUNT)', 'FP32 capped (PERF_COUNT)'],
                 [[e['mode'], e['model'], e['status'], e.get('cap_effective', ''), ', '.join(e.get('int8_capped_exec_graph', [])[:3]),
                   ', '.join(e.get('int8_capped_perf_count', [])[:3]), ', '.join(e.get('int8_unrestricted_perf_count', [])[:3]),
                   ', '.join(e.get('fp32_capped_perf_count', [])[:3])] for e in s['isa_evidence']] or [['-'] * 8])
    out += ['', '## Timing co-tenants (squeue -w <host> before/after each timing stage)', '']
    out += table(['Stage', 'Before', 'After', 'Blocked variants'],
                 [[k, '; '.join((v['co_tenants_before'] or {}).get('lines', []))[:150], '; '.join((v['co_tenants_after'] or {}).get('lines', []))[:150],
                   ', '.join(v['blocked'])[:150]] for k, v in s['timing'].items()] or [['-'] * 4])
    failed = [[st, str(why)[:220].replace('|', '/')] for st, why in s['failed_stages'].items()]
    out += ['', '## Failed / blocked stages (gates fail closed)', '']
    out += table(['Stage', 'Reason'], failed) if failed else ['None.']
    return '\n'.join(out) + '\n'


# ---------------------------------------------------------------- plan / estimate (stdlib)
def estimate_seconds(stage):
    E = PROTOCOL['estimate']
    fixed = E['fixed_s']
    p = stage.split('.')
    if stage == 'calibration':
        return fixed['calibration']
    if p[0] in ('convert', 'quantize', 'profile'):
        return fixed[p[0]]
    if p[0] == 'isa-probe':
        return fixed['isa_probe']
    if p[0] == 'accuracy':
        m = model_spec(p[1])
        return E['accuracy_stage_s'][m['estimate_base']][p[2]] * m['estimate_factor'] + fixed['process_overhead'] / 2
    if p[0] == 'timing':
        mode, threads = p[1], p[2]
        T = PROTOCOL['timing']
        per_variant = T['warmup'] + T['rounds'] * (T['slot_warmup'] + T['passes'] * T['images'])
        total = fixed['process_overhead']
        for mid in current_plan_ids:
            m = model_spec(mid)
            for v in PROTOCOL['mode_variants'][mode]:
                total += E['e2e_ms'][m['estimate_base']][f'{mode}-{v}'][threads] * m['estimate_factor'] * per_variant / 1000 + 3
        return total
    raise ValueError(stage)


current_plan_ids = []


def plan_text(ids):
    global current_plan_ids
    current_plan_ids = list(ids)
    stages = stage_sequence(ids)
    kinds = Counter(s.split('.')[0] for s in stages)
    lines = [f"{PROTOCOL['study']}: {len(ids)} models {ids}",
             f"{len(stages)} stages {dict(sorted(kinds.items()))}; timed variants per mode: "
             + ', '.join(f"{m}={len(ids) * len(PROTOCOL['mode_variants'][m])}" for m in PROTOCOL['modes'])]
    by_kind = Counter()
    for s in stages:
        by_kind[s.split('.')[0] if not s.startswith('timing') else s] += estimate_seconds(s)
    for k, v in sorted(by_kind.items()):
        lines.append(f'  {k}: {v / 3600:.2f} h')
    total = sum(by_kind.values())
    part_b = sum(v for k, v in by_kind.items() if k.startswith('timing') and k.endswith('.1'))
    lines.append(f'Estimated total: {total / 3600:.1f} h (part a {(total - part_b) / 3600:.1f} h, part b {part_b / 3600:.1f} h) '
                 'of stud-3 wall time with 4 CPUs; estimates from cpu-deploy-v2 run 1933776, not measurements')
    return '\n'.join(lines)


def check(cfg):
    """Login node, standard library only, no hashing of large files."""
    missing = []
    try:
        resolved = resolve_models(cfg, hash_files=False)
    except Exception as error:
        print('Model resolution failed:', error)
        raise SystemExit(1)
    print('Resolved models:', resolved['order'])
    for a in resolved['absent']:
        print('Absent optional model (its stages will be omitted):', a['id'], '-', a['reason'])
    frozen = frozen_models(cfg)
    if frozen and frozen['order'] != resolved['order']:
        print('NOTE: frozen results/models.json differs from the current receipts:', frozen['order'], '-> a new study root is needed to change the model set')
    paths = identity_paths(cfg, frozen or resolved)
    missing += [str(p) for p in paths if not Path(p).is_file() and p != models_file(cfg)]
    for key in ('nncf_python', 'calibration_images'):
        if not Path(cfg[key]).exists():
            missing.append(f'settings {key}: {cfg[key]}')
    for v in PROTOCOL['isa_cap_env_vars']:
        if os.environ.get(v):
            missing.append(f'ISA cap variable set in the submitting shell: {v}')
    print(len(paths), 'identity inputs')
    print('\n'.join(missing) if missing else 'All inputs present')
    raise SystemExit(1 if missing else 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--settings', type=Path, required=True)
    parser.add_argument('--mode', choices=['plan', 'check', 'all', 'suite', 'worker', 'summarize'], default='plan')
    parser.add_argument('--part', choices=['all', 'a', 'b'], default='all',
                        help="a = everything except the 1-thread timing; b = the 1-thread timing only")
    parser.add_argument('--stage')
    args = parser.parse_args()
    cfg = read(args.settings)
    configure(cfg)
    if args.mode == 'plan':
        print(plan_text(present_ids(cfg)))
        return
    if args.mode == 'check':
        check(cfg)
    if args.mode == 'worker':
        frozen = frozen_models(cfg)
        if frozen is None or args.stage not in stage_sequence(frozen['order']):
            parser.error('Stage does not belong to the frozen study plan')
        worker(cfg, args.stage)
        return
    if args.mode == 'summarize':
        print(summarize(cfg)['status'], results_root(cfg) / 'study-summary.md')
        return
    try:
        status = suite(cfg, args.settings.resolve(), args.part)['status']
    except Exception as error:
        status = f'error: {error}'
        traceback.print_exc()
    write(results_root(cfg) / f"study-status-{os.environ.get('SLURM_JOB_ID', 'local')}-{args.part}.json", {'status': status})
    print('STUDY', status, flush=True)


if __name__ == '__main__':
    main()
