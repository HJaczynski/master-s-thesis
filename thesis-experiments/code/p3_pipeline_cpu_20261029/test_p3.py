"""Local tests for p3_pipeline_cpu_20261029 (CPU only; no Eden, no Slurm; plumbing evidence, no meaningful AP/latency).

  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=<overlay with openvino 2026.4.1> \
  P3_NNCF_PYTHON=<python of a uv venv with nncf 3.4.0 + openvino 2026.4.1 + numpy<2.5> \
  P3_TEST_WEIGHTS=<dir with yolo26n.pt, yolo11n.pt, yolo26s.pt> P3_TEST_ROOT=<scratch dir> \
  python -m pytest -q test_p3.py

Local-only substitutions (declared in the README): 64 px exports of the official yolo26n / yolo26s / yolo11n weights stand
in for the p2c graphs (yolo26s weights for dense-v2-yolo26s and the pruned YOLO26s case, yolo11n weights for the YOLO11s
cases), fixture p2c receipts (export / accuracy-onnx-4 on 40 images / train / collapse), a fixture P1a calibration receipt
produced by the same cpu_study.stage_calibration, synthetic COCO-format data (1000 tiny development images), 8 calibration
images, 40 accuracy images, timing 4 images x 1 pass x 2 rounds, PERF_COUNT on 4 images, OpenVINO 'f32' in place of
'bf16' (no AMX-BF16 here), ISA modes 'sse41' (demonstrable cap on the AVX2 test CPU) and 'bogus' (ignored cap value: must
fail closed) instead of vnni/avx2vnni/avx2, and a Windows `resource` shim. The runner runs from a frozen snapshot copy of
the reused packages (identity hashes the runtime tree).
"""
from __future__ import annotations
import copy
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import uuid

import pytest

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p3_run as D  # noqa: E402
import p3_lines as LN  # noqa: E402

EDEN_PROTOCOL = json.loads((HERE / 'protocol.json').read_text(encoding='utf-8'))
EDEN_SETTINGS = json.loads((HERE / 'settings.json').read_text(encoding='utf-8'))
V2_PROTOCOL = json.loads((HERE.parent / 'cpu_deploy_v2_20261026' / 'protocol.json').read_text(encoding='utf-8'))
COCO_IDS = [i for i in range(1, 91) if i not in {12, 26, 29, 30, 45, 66, 68, 69, 71, 83}]
N_TRAIN, N_DEV, N_CAL, N_ACC = 24, 1000, 8, 40
RESOURCE_SHIM = "import types\nRUSAGE_SELF = 0\ndef getrusage(who):\n    return types.SimpleNamespace(ru_maxrss=0)\n"
REUSED = ['cpu_runtimes_20261021', 'cpu_int8_mixed_20261022', 'cpu_deploy_v2_20261026', 'small_detectors_20261018',
          'conference_2026', 'p3_pipeline_cpu_20261029']


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=1), encoding='utf-8')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def scratch(name):
    out = Path(os.environ.get('P3_TEST_ROOT') or tempfile.gettempdir()) / f'{name}-{uuid.uuid4().hex[:8]}'
    out.mkdir(parents=True)
    return out


# ---------------------------------------------------------------- 1. Eden protocol / plan
def test_eden_protocol_and_plan_invariants():
    D.PROTOCOL = EDEN_PROTOCOL
    P = EDEN_PROTOCOL
    ids = [m['id'] for m in P['models']]
    assert len(ids) == 10 and len(set(ids)) == 10
    assert [m['id'] for m in P['models'] if m.get('optional')] == ['yolo11s-p10-kd']
    assert {m['p2c_case'] for m in P['models'] if m['role'] == 'pruned-kd'} == {
        'reckd-yolo26s-p10-yolo26s-s42', 'reckd-yolo26s-p20-yolo26s-s42', 'reckd-yolo26s-p30-yolo26s-s42',
        'reckd-yolo11s-p10-yolo11s-s42', 'reckd-yolo11s-p20-yolo11s-s42', 'reckd-yolo11s-p30-yolo11s-s42'}
    assert P['families'] == {'yolo26': {'nano': 'yolo26n', 'dense_s': 'yolo26s-v2'}, 'yolo11': {'nano': 'yolo11n', 'dense_s': 'yolo11s-v2'}}
    assert P['edge_modes'] == V2_PROTOCOL['edge_modes'] and P['isa_cap_env_vars'] == V2_PROTOCOL['isa_cap_env_vars']
    assert P['modes'] == ['none', 'vnni', 'avx2vnni', 'avx2'] and P['mode_variants']['none'] == ['fp32', 'bf16', 'int8']
    assert all(P['mode_variants'][m] == ['fp32', 'int8'] for m in P['modes'][1:])  # no BF16, no PERFORMANCE capped arm
    assert P['nncf']['preset'] == 'MIXED' and P['nncf']['calibration_images'] == 500 and P['calibration']['images'] == 500
    assert P['timing']['threads'] == [4, 1] and P['timing']['rounds'] == 5 and P['timing']['passes'] == 3
    seq = D.stage_sequence(ids)
    pos = {s: i for i, s in enumerate(seq)}
    assert len(seq) == len(set(seq)) == 159
    assert seq[-8:] == [f'timing.{s}' for s in P['timing']['stage_order']]
    for mid in ids:
        assert pos['calibration'] < pos[f'quantize.{mid}'] and pos[f'convert.{mid}'] < pos[f'quantize.{mid}']
        for mode in P['modes'][1:]:
            probe = pos[f'isa-probe.{mode}.{mid}']
            assert probe > max(pos[f'accuracy.{mid}.none-{v}'] for v in P['mode_variants']['none'])
            assert all(pos[f'accuracy.{mid}.{mode}-{v}'] > probe for v in P['mode_variants'][mode])
    assert D.stage_mode('accuracy.yolo26n.avx2-int8') == 'avx2' and D.stage_mode('accuracy.yolo26n.none-bf16') is None
    assert D.stage_mode('timing.vnni.1') == 'vnni' and D.stage_mode('timing.none.4') is None and D.stage_threads('timing.avx2.1') == 1
    assert [s for s in seq if D.in_part(s, 'b')] == [s for s in seq if s.startswith('timing.') and s.endswith('.1')]
    text = json.dumps(EDEN_SETTINGS) + json.dumps(P['models']) + json.dumps(seq)
    assert 'val2017' not in text and 'final' not in text
    assert EDEN_SETTINGS['study_root'] == '/home2/faculty/hjaczynski/p3-pipeline-cpu-20261029'


def test_plan_mode_is_stdlib_only_and_fits_one_job():
    code = ("import sys, runpy; sys.argv=['p3_run.py','--settings',sys.argv[1],'--mode','plan']; "
            "runpy.run_path(%r, run_name='__main__'); "
            "print('HEAVY', [m for m in ('numpy','torch','openvino','onnx','PIL') if m in sys.modules])" % str(HERE / 'p3_run.py'))
    r = subprocess.run([sys.executable, '-B', '-c', code, str(HERE / 'settings.json')], capture_output=True, text=True, check=True)
    assert 'HEAVY []' in r.stdout and '159 stages' in r.stdout
    hours = float(r.stdout.split('Estimated total: ')[1].split(' h')[0])
    assert hours <= 14.0, r.stdout


# ---------------------------------------------------------------- 2. pure rules
def test_dense_line_math():
    nano, dense_s = (10.0, 40.0), (20.0, 50.0)
    env, degenerate = LN.line_envelope(nano, dense_s)
    assert not degenerate
    g = LN.gap_record((15.0, 46.0), env, 0.5, (14.0, 16.0))
    assert abs(g['reference_AP'] - 45.0) < 1e-9 and abs(g['gap_points'] - 1.0) < 1e-9 and g['verdict'] == 'above'
    assert g['position'] == 'bracketed' and abs(g['gap_lo'] - 0.0) < 1e-9 and abs(g['gap_hi'] - 2.0) < 1e-9
    g = LN.gap_record((25.0, 49.0), env, 0.5)  # slower than the dense s and less accurate: dominated
    assert g['position'] == 'slower-than-all-dense' and g['verdict'] == 'below' and abs(g['gap_vs_linear_extrapolation'] + 6.0) < 1e-9
    g = LN.gap_record((8.0, 40.2), env, 0.5)   # faster than the nano at nano AP: on the line (dominance reading)
    assert g['position'] == 'faster-than-all-dense' and g['verdict'] == 'on'
    # frontier: a dominated dense point (slower and worse) is dropped; ties on latency keep the better AP
    front = LN.pareto([(10, 40, 'n-fp32'), (8, 39.5, 'n-int8'), (20, 50, 's-fp32'), (12, 39, 'n-bad'), (20, 49, 's-tie')])
    assert [p[2] for p in front] == ['n-int8', 'n-fp32', 's-fp32']
    assert abs(LN.reference_ap(front, 9)[0] - 39.75) < 1e-9
    env, degenerate = LN.line_envelope((10, 40), (9, 50))  # dense s faster than nano: degenerate, Pareto of both
    assert degenerate and [p[:2] for p in env] == [(9, 50)]


def test_perf_count_gate():
    spec = EDEN_PROTOCOL['edge_modes']['avx2']
    ok = [{'node_type': 'Convolution', 'exec_type': 'jit_avx2_I8'}] * 6 + [{'node_type': 'Subgraph', 'exec_type': 'jit_avx2_f32'}]
    assert D.perf_count_gate(ok, spec)['passed']
    amx = ok + [{'node_type': 'Convolution', 'exec_type': 'brgconv_avx512_amx_I8'}]
    v = D.perf_count_gate(amx, spec)
    assert not v['passed'] and v['forbidden_exec_types'] == ['brgconv_avx512_amx_I8']
    ref = [{'node_type': 'Convolution', 'exec_type': 'ref_any_I8'}] * 6
    assert not D.perf_count_gate(ref, spec)['passed']


# ---------------------------------------------------------------- 3. model resolution (fixture p2c receipts)
def fake_p2c(root, protocol, skip=(), mutate=None):
    """Minimal p2c receipts with tiny fake graphs (resolution logic only)."""
    for m in protocol['models']:
        if m['id'] in skip:
            continue
        comp = root / 'p2c' / 'results' / m['p2c_case'] / 'completed'
        graph = root / 'p2c' / 'results' / m['p2c_case'] / 'attempts' / 'export' / 'x' / 'model.onnx'
        graph.parent.mkdir(parents=True, exist_ok=True)
        graph.write_bytes(m['id'].encode())
        g = sha(graph)
        ex = {'status': 'passed', 'graph': str(graph), 'graph_sha256': g, 'outputs': {str(graph): g}, 'model': m['model'],
              'size': protocol['calibration']['size'], 'macs': 1, 'params': 1, 'checkpoint': str(graph.parent / 'student.pt'),
              'checkpoint_sha256': 'c' * 64}
        acc = {'status': 'passed', 'route': 'onnx', 'artifact': str(graph), 'artifact_sha256': g,
               'image_ids': list(range(protocol['accuracy']['images'])),
               'accuracy': {k: 0.5 for k in ('AP', 'AP50', 'AP75', 'APsmall', 'APmedium', 'APlarge')}}
        files = {'export.json': ex, 'accuracy-onnx-4.json': acc}
        if m['role'] == 'pruned-kd':
            files['train.json'] = {'status': 'passed', 'checkpoint': ex['checkpoint'], 'outputs': {ex['checkpoint']: 'c' * 64}}
            files['collapse.json'] = {'status': 'passed', 'collapsed': False}
        if mutate:
            mutate(m, files)
        for name, value in files.items():
            write(comp / name, value)


def test_resolve_models_fail_closed():
    root = scratch('p3-resolve')
    P = copy.deepcopy(EDEN_PROTOCOL)
    D.PROTOCOL = P
    cfg = {'p2c_study_root': str(root / 'p2c')}
    fake_p2c(root, P, skip={'yolo11s-p10-kd'})
    r = D.resolve_models(cfg)
    assert r['order'] == [m['id'] for m in P['models'] if m['id'] != 'yolo11s-p10-kd']
    assert [a['id'] for a in r['absent']] == ['yolo11s-p10-kd']
    assert r['models']['yolo26s-p20-kd']['collapse'] == {'collapsed': False}
    graph = Path(r['models']['yolo26n']['graph'])
    graph.write_bytes(b'changed')
    with pytest.raises(ValueError, match='changed since its receipt'):
        D.resolve_models(cfg)
    assert D.resolve_models(cfg, hash_files=False)['order'] == r['order']  # check mode does not hash
    for name, mutate, err in (
            ('mandatory absent', None, FileNotFoundError),
            ('collapsed', lambda m, f: f.get('collapse.json', {}).update(collapsed=True), ValueError),
            ('other graph scored', lambda m, f: f['accuracy-onnx-4.json'].update(artifact_sha256='0' * 64), ValueError),
            ('wrong checkpoint', lambda m, f: f.get('train.json', {}).update(checkpoint='/elsewhere/student.pt'), ValueError),
            ('wrong size', lambda m, f: f['export.json'].update(size=320), ValueError)):
        sub = scratch('p3-resolve-' + name.replace(' ', '-'))
        fake_p2c(sub, P, skip={'yolo26s-p20-kd'} if mutate is None else set(), mutate=mutate)
        with pytest.raises(err):
            D.resolve_models({'p2c_study_root': str(sub / 'p2c')})


# ---------------------------------------------------------------- 4. end-to-end runner on synthetic data
def _jpeg(path, w, h, rng):
    from PIL import Image
    a = (rng.random((h, w, 3)) * 255).astype('uint8')
    a[h // 4:h // 2, w // 4:w // 2] = rng.integers(0, 255, 3)
    Image.fromarray(a).save(path, 'JPEG', quality=90)


def make_data(root):
    import numpy as np
    rng = np.random.default_rng(0)
    data = root / 'data'
    (data / 'annotations').mkdir(parents=True)
    cats = [{'id': i, 'name': f'class{i}', 'supercategory': 'x'} for i in COCO_IDS]
    for split, start, n, (w, h) in (('training', 100001, N_TRAIN, (96, 72)), ('development', 200001, N_DEV, (40, 32))):
        (data / split).mkdir()
        images, anns, records = [], [], []
        for k in range(n):
            iid, name = start + k, f'{start + k:012d}.jpg'
            _jpeg(data / split / name, w, h, rng)
            images.append({'id': iid, 'file_name': name, 'width': w, 'height': h})
            records.append({'id': iid, 'file_name': name, 'width': w, 'height': h, 'sha256': sha(data / split / name)})
            bw, bh = float(rng.uniform(6, w / 2)), float(rng.uniform(6, h / 2))
            x, y = float(rng.uniform(0, w - bw)), float(rng.uniform(0, h - bh))
            anns.append({'id': len(anns) + 1, 'image_id': iid, 'category_id': int(rng.choice(COCO_IDS)),
                         'bbox': [x, y, bw, bh], 'area': bw * bh, 'iscrowd': 0})
        write(data / f'{split}-manifest.json', {'source': 'train2017', 'split': split, 'images': images})
        write(data / f'{split}-images.json', {'complete': True, 'images': records, 'failures': []})
        write(data / 'annotations' / f'{split}.json', {'images': images, 'annotations': anns, 'categories': cats})
    cal = root / 'calib' / 'images'
    cal.mkdir(parents=True)
    rows, records = [], []
    for k in range(N_CAL):
        iid, name = 300001 + k, f'{300001 + k:012d}.jpg'
        _jpeg(cal / name, 80, 60, rng)
        rows.append({'id': iid, 'file_name': name, 'width': 80, 'height': 60})
        records.append({'id': iid, 'file_name': name, 'sha256': sha(cal / name)})
    write(root / 'calib' / 'calibration-500.json', {'source': 'train2017', 'split': 'calibration', 'images': rows})
    write(root / 'calib' / 'image-report.json', {'complete': True, 'images': records})
    return data


def make_protocol(root):
    p = copy.deepcopy(EDEN_PROTOCOL)
    keep = ['yolo26n', 'yolo26s-v2', 'yolo26s-p20-kd', 'yolo11n', 'yolo11s-v2', 'yolo11s-p10-kd', 'yolo11s-p20-kd']
    p['models'] = [m for m in p['models'] if m['id'] in keep]
    sse = {'forbidden_primitive_tokens': ['avx2', 'avx512', 'amx', 'vnni', 'bf16', 'fp16'], 'required_compute_token': 'sse42',
           'required_fraction': 0.5, 'require_effective_cap': True}
    p['edge_modes'] = {'sse41': dict(sse, env={'ONEDNN_MAX_CPU_ISA': 'SSE41', 'OV_CPU_MAX_ISA': 'SSE41'}),
                       'bogus': dict(sse, env={'ONEDNN_MAX_CPU_ISA': 'BOGUS', 'OV_CPU_MAX_ISA': 'BOGUS'})}
    p['modes'] = ['none', 'sse41', 'bogus']
    p['mode_variants'] = {'none': ['fp32', 'bf16', 'int8'], 'sse41': ['fp32', 'int8'], 'bogus': ['fp32', 'int8']}
    p['variants']['bf16']['hint'] = 'f32'  # no AMX-BF16 on the test CPU
    p['calibration'].update(images=N_CAL, size=64)
    p['nncf']['calibration_images'] = N_CAL
    p['accuracy']['images'] = N_ACC
    p['gates']['perf_count'].update(images=4, warmup=1)
    p['timing'].update(images=4, rounds=2, passes=1, warmup=1, slot_warmup=1,
                       stage_order=['none.4', 'sse41.4', 'bogus.4', 'none.1', 'sse41.1', 'bogus.1'])
    p['data_counts'] = {'training': N_TRAIN, 'development': N_DEV, 'calibration': N_CAL}
    for base_model in ('yolo26n', 'yolo26s', 'yolo11n', 'yolo11s'):  # estimate tables for the test modes (plan only)
        for k in ('e2e_ms', 'accuracy_stage_s'):
            t = p['estimate'][k][base_model]
            t.update({f'{m}-{v}': t[f'none-{v}'] for m in ('sse41', 'bogus') for v in ('fp32', 'int8')})
    write(root / 'protocol-test.json', p)
    return p


GRAPH_WEIGHTS = {'yolo26n': ('yolo26n', 'yolo26n.pt'), 'yolo26s-v2': ('yolo26s', 'yolo26s.pt'), 'yolo26s-p20-kd': ('yolo26s', 'yolo26s.pt'),
                 'yolo11n': ('yolo11n', 'yolo11n.pt'), 'yolo11s-v2': ('yolo11n', 'yolo11n.pt'), 'yolo11s-p20-kd': ('yolo11n', 'yolo11n.pt')}


def make_p2c_fixture(root, cfg, protocol, weights):
    """Real 64 px frozen exports + ORT accuracy receipts standing in for the p2c study (yolo11s-p10-kd left absent)."""
    sys.path.insert(0, str(HERE.parent / 'cpu_runtimes_20261021'))
    import cpu_study  # noqa: F401  (paths)
    import run as base_run
    from models import Predictor, export_model
    from paper_diagnostics import coco_accuracy
    annotations = read(Path(cfg['data']) / 'annotations/development.json')
    cats = sorted(c['id'] for c in annotations['categories'])
    rows, loaded = base_run.images(cfg, 'development', N_ACC)
    graphs = {}
    for m in protocol['models']:
        if m['id'] not in GRAPH_WEIGHTS:
            continue
        arch, wfile = GRAPH_WEIGHTS[m['id']]
        if (arch, wfile) not in graphs:
            work = root / 'exports' / arch
            work.mkdir(parents=True)
            ex = export_model({'model': arch, 'size': 64, 'target': 'cpu'}, weights / wfile, work)
            graphs[(arch, wfile)] = ex['graph']
        graph = graphs[(arch, wfile)]
        g = sha(graph)
        comp = root / 'p2c' / 'results' / m['p2c_case'] / 'completed'
        ckpt = str(weights / wfile)
        write(comp / 'export.json', {'status': 'passed', 'graph': str(graph), 'graph_sha256': g, 'outputs': {str(graph): g},
                                     'model': m['model'], 'size': 64, 'macs': 1000 if m['role'] == 'dense-nano' else 3000,
                                     'params': 1, 'checkpoint': ckpt, 'checkpoint_sha256': sha(ckpt)})
        predictor = Predictor({'model': m['model'], 'size': 64, 'target': 'cpu'}, graph, 'onnx', 4, cats)
        preds = [p for row, im in zip(rows, loaded) for p in predictor(im, row['id'])]
        acc = coco_accuracy(annotations, preds, [r['id'] for r in rows])
        write(comp / 'accuracy-onnx-4.json', {'status': 'passed', 'route': 'onnx', 'artifact': str(graph), 'artifact_sha256': g,
                                              'image_ids': [r['id'] for r in rows], 'accuracy': acc, 'outputs': {}})
        if m['role'] == 'pruned-kd':
            write(comp / 'train.json', {'status': 'passed', 'checkpoint': ckpt, 'outputs': {ckpt: sha(ckpt)}})
            write(comp / 'collapse.json', {'status': 'passed', 'collapsed': False})


def make_p1a_calibration(root, cfg):
    """P1a calibration receipt fixture: the same cpu_study.stage_calibration call as P1a (and as this study)."""
    import cpu_study
    cpu_study.PROTOCOL = dict(cpu_study.PROTOCOL, calibration_images=N_CAL)
    work = root / 'p1a' / 'results' / 'cpu-yolo26n-640' / 'attempts' / 'calibration' / 'x'
    work.mkdir(parents=True)
    value = cpu_study.stage_calibration(cfg, {'model': 'yolo26n', 'size': 64, 'target': 'cpu'}, work)
    write(root / 'p1a' / 'results' / 'cpu-yolo26n-640' / 'completed' / 'calibration.json', dict(value, status='passed'))


def snapshot_runtime(root):
    """Frozen copy of the reused packages + runtime-root modules (as the Eden runtime copy is)."""
    rt = root / 'runtime'
    rt.mkdir()
    for d in REUSED:
        shutil.copytree(HERE.parent / d, rt / d, ignore=shutil.ignore_patterns('__pycache__', '.pytest_cache'))
    for p in HERE.parent.glob('*.py'):
        shutil.copy2(p, rt / p.name)
    return rt


@pytest.fixture(scope='module')
def study():
    import importlib.metadata as md
    nncf_python, weights = os.environ.get('P3_NNCF_PYTHON'), Path(os.environ.get('P3_TEST_WEIGHTS', ''))
    if not nncf_python or not all((weights / w).is_file() for w in ('yolo26n.pt', 'yolo26s.pt', 'yolo11n.pt')):
        pytest.skip('P3_NNCF_PYTHON and P3_TEST_WEIGHTS (yolo26n/yolo26s/yolo11n) are required')
    root = scratch('p3-test')
    if os.name == 'nt':
        (root / 'shim').mkdir()
        (root / 'shim' / 'resource.py').write_text(RESOURCE_SHIM)
        os.environ['PYTHONPATH'] = os.environ.get('PYTHONPATH', '') + os.pathsep + str(root / 'shim')
    os.environ.update(SLURM_JOB_ID='local-test', SLURM_CPUS_PER_TASK='4', CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1')
    for k in EDEN_PROTOCOL['isa_cap_env_vars']:
        os.environ.pop(k, None)
    data = make_data(root)
    protocol = make_protocol(root)
    (root / 'env-lock.txt').write_text('fixture lock\n')
    cfg = {'study_root': str(root / 'study'), 'p2c_study_root': str(root / 'p2c'), 'p1a_study_root': str(root / 'p1a'),
           'reference_study_root': str(root / 'no-reference'), 'nncf_python': nncf_python,
           'environment_files': [str(root / 'env-lock.txt')], 'data': str(data),
           'calibration_manifest': str(root / 'calib' / 'calibration-500.json'), 'calibration_images': str(root / 'calib' / 'images'),
           'image_report': str(root / 'calib' / 'image-report.json'), 'protocol': str(root / 'protocol-test.json'),
           'expected_packages': {k: md.version(k) for k in ('torch', 'ultralytics', 'onnxruntime', 'onnx', 'openvino')},
           'expected_nncf_packages': {'openvino': '2026.4.1', 'nncf': '3.4.0'}}
    write(root / 'settings-test.json', cfg)
    make_p2c_fixture(root, cfg, protocol, weights)
    make_p1a_calibration(root, cfg)
    rt = snapshot_runtime(root)
    runner = rt / 'p3_pipeline_cpu_20261029' / 'p3_run.py'
    check = subprocess.run([sys.executable, '-B', str(runner), '--settings', str(root / 'settings-test.json'), '--mode', 'check'],
                           capture_output=True, text=True, env=dict(os.environ))
    r = subprocess.run([sys.executable, '-B', str(runner), '--settings', str(root / 'settings-test.json'), '--mode', 'all'],
                       capture_output=True, text=True, env=dict(os.environ))
    (root / 'run-stdout.log').write_text(r.stdout + '\n--- stderr ---\n' + r.stderr, encoding='utf-8')
    return {'root': root, 'cfg': cfg, 'protocol': protocol, 'run': r, 'check': check, 'runner': runner,
            'results': root / 'study' / 'results'}


def _completed(study, stage):
    return read(study['results'] / 'completed' / f'{stage}.json')


def test_e2e_check_models_and_gates(study):
    assert study['check'].returncode == 0 and 'All inputs present' in study['check'].stdout, study['check'].stdout + study['check'].stderr
    assert 'Absent optional model' in study['check'].stdout and 'yolo11s-p10-kd' in study['check'].stdout
    models = read(study['results'] / 'models.json')
    assert models['order'] == ['yolo26n', 'yolo26s-v2', 'yolo26s-p20-kd', 'yolo11n', 'yolo11s-v2', 'yolo11s-p20-kd']
    assert [a['id'] for a in models['absent']] == ['yolo11s-p10-kd']
    summary = read(study['results'] / 'summary.json')
    unexpected = {s: w for s, w in summary['failed_stages'].items() if 'bogus' not in s}
    assert not unexpected, (unexpected, study['run'].stdout[-4000:])
    assert all('bogus' in s for s in summary['failed_stages']) and any(s.startswith('isa-probe.bogus') for s in summary['failed_stages'])
    cal = _completed(study, 'calibration')
    assert cal['p1a_reproduction']['passed'] and cal['shape'][0] == N_CAL and cal['encoding'] == 'uint8/255'
    for mid in models['order']:
        fp32 = _completed(study, f'accuracy.{mid}.none-fp32')
        assert fp32['gates']['runtime_parity']['passed'] and len(fp32['image_ids']) == N_ACC
        q = _completed(study, f'quantize.{mid}')
        assert q['nncf']['calibration_count'] == N_CAL and q['preset'] == 'MIXED'
        assert q['fq_audit']['activation_fq'].get('asymmetric', 0) > 0  # MIXED = asymmetric activations
        int8 = _completed(study, f'accuracy.{mid}.none-int8')
        assert int8['openvino']['runtime']['compute_int8_layers'] > 0
        for v in ('fp32', 'int8'):
            capped = _completed(study, f'accuracy.{mid}.sse41-{v}')
            assert capped['gates']['isa']['passed'] and capped['gates']['edge_parity']['passed']
        with gzip.open(next(p for p in fp32['outputs'] if p.endswith('predictions.json.gz')), 'rt') as f:
            assert isinstance(json.load(f), list)


def test_e2e_isa_probe_and_perf_count(study):
    for mid in read(study['results'] / 'models.json')['order']:
        probe = _completed(study, f'isa-probe.sse41.{mid}')
        assert probe['cap_effective_any'] and probe['environment']['OV_CPU_MAX_ISA'] == 'SSE41'
        for v in ('fp32', 'int8'):
            g = probe['graphs'][v]
            assert g['verdict']['passed'] and g['perf_count']['passed']
            executed = g['perf_count']['executed_compute_exec_types']
            assert not any('avx' in k for k in executed) and g['perf_count']['fraction'] >= 0.9  # e.g. jit_sse42_I8 (+ jit_gemm_f32)
            assert executed == g['verdict']['compute_primitives']  # PERF_COUNT agrees with the execution graph
            assert any('avx2' in k for k in g['unrestricted_compute_primitives'])
        prof = _completed(study, f'profile.{mid}')
        assert any('avx2' in k for k in prof['profiles']['int8']['executed_compute_exec_types'])
        failed = read(sorted((study['results'] / 'attempts' / f'isa-probe.bogus.{mid}').glob('*/status.json'))[-1])
        assert failed['status'] == 'failed' and 'not demonstrably effective' in failed['error']
        assert not (study['results'] / 'completed' / f'accuracy.{mid}.bogus-int8.json').exists()


def test_e2e_interleaved_timing(study):
    order = read(study['results'] / 'models.json')['order']
    for stage, variants in (('timing.none.4', ('fp32', 'bf16', 'int8')), ('timing.sse41.1', ('fp32', 'int8'))):
        t = _completed(study, stage)
        keys = sorted(f'{m}:{v}' for m in order for v in variants)
        assert len(t['orders']) == 2 and all(sorted(o) == keys for o in t['orders'])  # every variant, every round
        assert t['orders'][0] != t['orders'][1]
        assert not t['blocked'] and all(v['status'] == 'passed' for v in t['variants'].values())
        for v in t['variants'].values():
            assert v['e2e']['samples'] == 2 * 4 and len(v['e2e']['round_medians']) == 2
            assert v['net']['median_of_round_medians'] <= v['e2e']['median_of_round_medians']
        assert all(int(v['compiled']['INFERENCE_NUM_THREADS']) == int(stage.split('.')[2]) for v in t['variants'].values())
        if 'sse41' in stage:
            assert all(v['isa_gate_passed'] for v in t['variants'].values())
            assert t['isa_cap_environment']['ONEDNN_MAX_CPU_ISA'] == 'SSE41'
    failed = read(sorted((study['results'] / 'attempts' / 'timing.bogus.4').glob('*/status.json'))[-1])
    assert failed['status'] == 'failed' and 'No variant of this mode can be timed' in failed['error']


def test_e2e_tables_and_dense_line(study):
    out = study['results']
    rows = list(csv.DictReader((out / 'accuracy-latency.csv').open(encoding='utf-8')))
    passed = [r for r in rows if r['status'] == 'passed']
    assert len(passed) == 6 * (3 + 2) * 2  # 6 models x (none 3 + sse41 2 variants) x 2 thread counts
    assert all(r[k] for r in passed for k in ('AP', 'APsmall', 'e2e_ms', 'network_ms', 'pooled_e2e_p95', 'ir_MB', 'e2e_ratio_vs_nano'))
    assert {r['status'] for r in rows if r['mode'] == 'bogus'} == {'incomplete'}
    gaps = list(csv.DictReader((out / 'dense-line-gaps.csv').open(encoding='utf-8')))
    assert len(gaps) == 2 * (3 + 2) * 2 * 2  # 2 pruned candidates x 5 variants x 2 threads x 2 metrics
    for g in gaps:
        assert g['frontier_gap_points'] and g['frontier_verdict'] in ('above', 'on', 'below')
        assert g['line_gap_points'] and g['line_verdict'] in ('above', 'on', 'below') and g['frontier_gap_lo'] and g['frontier_gap_hi']
        assert float(g['frontier_gap_lo']) <= float(g['frontier_gap_points']) + 1e-9 <= float(g['frontier_gap_hi']) + 2e-9
    md = (out / 'study-summary.md').read_text(encoding='utf-8')
    for section in ('## Thesis question', '## Mode none, 4 thread(s)', '### Gaps to the dense line', '## ISA-cap evidence',
                    '## Timing co-tenants', '## Failed / blocked stages'):
        assert section in md
    summary = read(out / 'summary.json')
    assert {(a['mode'], a['threads'], a['metric'], a['family']) for a in summary['answer']} == {
        (m, t, k, f) for m in ('none', 'sse41') for t in (4, 1) for k in ('e2e', 'network') for f in ('yolo26', 'yolo11')}


def test_identity_is_frozen(study):
    cfg = dict(study['cfg'], note='changed')
    path = study['root'] / 'settings-changed.json'
    write(path, cfg)
    r = subprocess.run([sys.executable, '-B', str(study['runner']), '--settings', str(path), '--mode', 'all', '--part', 'b'],
                       capture_output=True, text=True, env=dict(os.environ))
    assert 'Study identity changed' in r.stdout + r.stderr


def test_calibration_gate_fails_closed(study):
    """A P1a calibration receipt with another tensor hash blocks the calibration stage (and so every INT8 stage)."""
    cfg = dict(study['cfg'], p1a_study_root=str(study['root'] / 'p1a-wrong'))
    p1 = read(study['root'] / 'p1a' / 'results' / 'cpu-yolo26n-640' / 'completed' / 'calibration.json')
    write(study['root'] / 'p1a-wrong' / 'results' / 'cpu-yolo26n-640' / 'completed' / 'calibration.json', dict(p1, tensors_sha256='0' * 64))
    sys.path.insert(0, str(study['runner'].parent))
    D.configure(cfg)
    work = scratch('p3-cal-gate')
    with pytest.raises(ValueError, match='Calibration reproduction gate failed'):
        D.stage_calibration(cfg, work)
    D.configure({})
