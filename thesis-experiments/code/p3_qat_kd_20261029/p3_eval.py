"""OpenVINO evaluation, PTQ MIXED for the pruned model, export parity and the stud-3 timing binding.

Reuse by import (unchanged): small_detectors_20261018 run.images (sha-verified development loader) and models
(preprocess / prediction_rows), paper_diagnostics.coco_accuracy via cpu_deploy_v2_20261026/deploy_export.score
(frozen scorer + per-class table, statistics must agree), cpu_runtimes_20261021 ov_backend (Runner / convert /
compile_cpu) and cpu_study (stage_prepare / stage_accuracy / stage_timing, bound per process exactly as
cpu_deploy_v2 binds them), cpu_deploy_v2_20261026 deploy_ov (ISA-cap environment + execution-graph gate, FQ audit)
and quantize_v2.py (NNCF OV PTQ, run in the thesis-nncf venv). Worker processes only.
"""
from __future__ import annotations
import json
import os
from pathlib import Path
import subprocess
import sys

from p2_common import read, write, sha, require

HERE = Path(__file__).resolve().parent
RUNTIME = HERE.parent
for entry in (RUNTIME / 'cpu_runtimes_20261021', RUNTIME / 'cpu_int8_mixed_20261022', RUNTIME / 'cpu_deploy_v2_20261026',
              RUNTIME / 'p2b_pruning_20261024'):
    if str(entry) not in sys.path:
        sys.path.append(str(entry))


def categories(cfg):
    return sorted(r['id'] for r in read(Path(cfg['data']) / 'annotations/development.json')['categories'])


def holdout_receipt(cfg):
    return require(Path(cfg['p2c_study_root']) / 'results' / 'prep', 'holdout')


def split_images(cfg, split, count=None):
    """(rows, PIL images, annotations) for 'development' (frozen loader) or 'holdout' (receipt order, sha-checked)."""
    if split == 'development':
        import run as base_run
        rows, loaded = base_run.images(cfg, 'development', count or 1000)
        return rows, loaded, read(Path(cfg['data']) / 'annotations/development.json')
    if split == 'holdout':
        import p2b_yolo as Y
        hold = holdout_receipt(cfg)
        rows, loaded = Y.holdout_images(cfg, hold)
        if count:
            rows, loaded = rows[:count], loaded[:count]
        return rows, loaded, read(hold['annotations'])
    raise ValueError(f'Unknown split {split} (val2017 is never read)')


def score_predictions(predict, rows, loaded, annotations, cfg, model, size, work, name='predictions.json'):
    import deploy_export
    from models import preprocess, prediction_rows
    cats = categories(cfg)
    predictions = []
    for i, (row, image) in enumerate(zip(rows, loaded), 1):
        predictions.extend(prediction_rows(predict(preprocess(image, model, size)), model, size, image, row['id'], cats))
        if i % 250 == 0:
            print(f'scored {i}/{len(rows)}', flush=True)
    if not predictions:
        raise ValueError('No detections')
    write(Path(work) / name, predictions)
    frozen, per_class = deploy_export.score(annotations, predictions, [r['id'] for r in rows])
    return frozen, per_class


def ov_accuracy(cfg, xml, model, size, split, work, threads, hint='f32', count=None):
    import ov_backend
    runner = ov_backend.Runner(xml, threads, hint)
    rows, loaded, annotations = split_images(cfg, split, count)
    frozen, per_class = score_predictions(runner, rows, loaded, annotations, cfg, model, size, work)
    write(Path(work) / 'runtime-layers.json', runner.layers)
    return {'accuracy': frozen, 'per_class': per_class, 'split': split, 'images': len(rows),
            'image_ids': [r['id'] for r in rows], 'graph': str(xml), 'xml_sha256': sha(xml),
            'bin_sha256': sha(Path(xml).with_suffix('.bin')), 'threads': threads, 'hint': hint,
            'openvino': runner.evidence}


def parity_gate(reference, candidate, max_ap, max_small, name):
    d_ap = 100 * (candidate['AP'] - reference['AP'])
    d_small = 100 * (candidate['APsmall'] - reference['APsmall'])
    record = {'gate': name, 'delta_AP_points': d_ap, 'delta_APsmall_points': d_small, 'max_ap': max_ap, 'max_apsmall': max_small,
              'reference': {k: reference[k] for k in ('AP', 'APsmall')}, 'candidate': {k: candidate[k] for k in ('AP', 'APsmall')}}
    if abs(d_ap) > max_ap or abs(d_small) > max_small:
        raise ValueError(f'Gate {name} failed: {json.dumps(record)}')
    return dict(record, passed=True)


def export_parity(cfg, protocol, model, xml, model_name, size, work):
    """Eager fake-quant PyTorch (+ the same NMS module) vs the OpenVINO INT8 IR on the first N holdout images."""
    import ov_backend
    import p3_qat as Q
    ep = protocol['export_parity']
    rows, loaded, annotations = split_images(cfg, 'holdout', ep['images'])
    eager, _ = score_predictions(Q.nms_predictor(model, size), rows, loaded, annotations, cfg, model_name, size, work,
                                 'parity-eager-predictions.json')
    runner = ov_backend.Runner(xml, protocol['evaluation']['threads'], 'f32')
    ovr, _ = score_predictions(runner, rows, loaded, annotations, cfg, model_name, size, work, 'parity-ov-predictions.json')
    return parity_gate(eager, ovr, ep['max_ap_points'], ep['max_apsmall_points'], 'export parity (eager fake-quant vs OV IR)')


def run_ptq(cfg, protocol, fp32_xml, calibration, work):
    """NNCF OV PTQ MIXED with calibration500 = cpu-deploy-v2 stage_quantize call (quantize_v2.py, thesis-nncf venv)."""
    import deploy_ov
    import ov_backend
    indices = calibration['subsets'][str(protocol['ptq']['calibration_images'])]
    write(work / 'indices.json', indices)
    command = [cfg['nncf_python'], str(RUNTIME / 'cpu_deploy_v2_20261026' / 'quantize_v2.py'), '--xml', str(fp32_xml),
               '--calibration', calibration['tensors'], '--encoding', calibration['encoding'],
               '--calibration-sha256', calibration['tensors_sha256'], '--indices', str(work / 'indices.json'),
               '--preset', protocol['ptq']['preset'], '--output', str(work / 'int8.xml'), '--receipt', str(work / 'nncf.json'),
               '--expected', json.dumps(cfg['expected_nncf_packages'])]
    env = {k: v for k, v in os.environ.items() if k != 'PYTHONPATH'}
    result = subprocess.run(command, capture_output=True, text=True, env=env)
    (work / 'nncf.log').write_text(result.stdout + '\n--- stderr ---\n' + result.stderr, encoding='utf-8')
    if result.returncode != 0:
        raise RuntimeError(f'NNCF PTQ failed ({result.returncode}): {result.stderr[-2500:]}')
    _, evidence, layers = ov_backend.compile_cpu(work / 'int8.xml', protocol['evaluation']['threads'], 'f32')
    write(work / 'runtime-layers-f32-4.json', layers)
    if evidence['runtime']['compute_int8_layers'] == 0:
        raise ValueError('No INT8 compute layers in the compiled PTQ graph')
    return {'xml': str(work / 'int8.xml'), 'nncf': read(work / 'nncf.json'), 'runtime_evidence_f32_4': evidence,
            'fq_audit': deploy_ov.fq_audit(work / 'int8.xml'), 'calibration_images': len(indices), 'source': 'this study'}


# ---------------------------------------------------------------- stud-3 timing (cpu_study bound per process)
def bind_cpu_study(protocol, graph_resolver, source_resolver):
    """Bind this study's arm table, graph resolution and timing protocol into cpu_study, as cpu_deploy_v2 does."""
    import cpu_study as base
    bound = dict(protocol['cpu_study_bound'])
    base.PROTOCOL = bound
    base.ARMS = protocol['timing']['arms']
    base.graph_path = graph_resolver
    base.source_root = source_resolver
    return base


def co_tenants():
    import platform
    node = os.environ.get('SLURMD_NODENAME') or platform.node()
    try:
        out = subprocess.run(['squeue', '-h', '-w', str(node), '-o', '%i|%u|%C|%b|%j'], capture_output=True, text=True, timeout=30)
        rows = [r for r in out.stdout.splitlines() if r.strip()]
        own = os.environ.get('SLURM_JOB_ID')
        return {'node': node, 'jobs': rows, 'other_jobs': [r for r in rows if not r.startswith(f'{own}|')], 'returncode': out.returncode}
    except Exception as error:  # recorded, never a gate
        return {'node': node, 'error': str(error)}
