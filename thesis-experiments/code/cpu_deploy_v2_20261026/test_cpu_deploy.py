"""Local tests for cpu_deploy_v2_20261026 (CPU only; no Eden, no Slurm; plumbing evidence, no meaningful AP).

  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=<overlay with openvino 2026.4.1> \
  CPU_DEPLOY_NNCF_PYTHON=<python of a uv venv with nncf 3.4.0 + openvino 2026.4.1 + numpy<2.5> \
  CPU_DEPLOY_TEST_WEIGHTS=<dir with yolo26n.pt, yolo11n.pt> CPU_DEPLOY_TEST_ROOT=<scratch dir> \
  python -m pytest -q test_cpu_deploy.py

Local-only substitutions (declared in the README): 64 px inputs (resolution arm 32 px), 40 accuracy images, 1 timing
round of 4 images, calibration 8 (+8 adaptation) images with sweep 4/8/16, OpenVINO 'f32' instead of 'bf16' (the
test CPU has no AMX-BF16), YOLO11n weights standing in for YOLO11s, synthetic COCO-format data, fake P1a receipts
(ort-fp32 only), a Windows-only `resource` shim, and test ISA modes 'sse41' (a cap that is demonstrable on the AVX2
test CPU) and 'bogus' (an ignored cap value: must fail closed). The Eden 'avx2'/'vnni' specs are checked by unit
tests with real OpenVINO compiles of a small INT8 IR.
"""
from __future__ import annotations
import copy
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import uuid

import pytest

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cpu_deploy as D  # noqa: E402
import deploy_ov as V  # noqa: E402

EDEN_PROTOCOL = json.loads((HERE / 'protocol.json').read_text(encoding='utf-8'))
EDEN_SETTINGS = json.loads((HERE / 'settings.json').read_text(encoding='utf-8'))
COCO_IDS = [i for i in range(1, 91) if i not in {12, 26, 29, 30, 45, 66, 68, 69, 71, 83}]
N_TRAIN, N_DEV, N_CAL, N_EXTRA = 24, 1000, 8, 8
RESOURCE_SHIM = "import types\nRUSAGE_SELF = 0\ndef getrusage(who):\n    return types.SimpleNamespace(ru_maxrss=0)\n"


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=1), encoding='utf-8')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---------------------------------------------------------------- 1. protocol / stage plan (Eden protocol)
def test_eden_stage_plan_invariants():
    D.PROTOCOL = EDEN_PROTOCOL
    assert [c['id'] for c in EDEN_PROTOCOL['cases']] == ['cpu-yolo26n-640', 'cpu-yolo11n-640', 'cpu-yolo26s-640', 'cpu-yolo11s-640']
    for case in EDEN_PROTOCOL['cases']:
        arms = D.bind_case(case)
        stages = D.stage_sequence(case)
        assert len(stages) == len(set(stages))
        pos = {s: i for i, s in enumerate(stages)}
        first_timing = min(i for s, i in pos.items() if s.startswith('timing.'))
        assert all(not s.startswith('timing.') for s in stages[:first_timing]) and stages[-1].startswith('timing.')
        for arm, spec in arms.items():
            for t in spec['threads']:
                assert pos[f'accuracy.{arm}.{t}'] < first_timing
            if spec['timed']:
                assert sorted(spec['threads']) == [1, 4]
                assert sum(s.startswith(f'timing.{arm}.') for s in stages) == 2 * EDEN_PROTOCOL['timing_rounds']
        assert pos['decide-preset'] > max(pos['accuracy.ov-int8-mixed.4'], pos['accuracy.ov-int8-perf.4'])
        assert all(pos[s] > pos['decide-preset'] for s in stages if s.startswith(('quantize-best-c', 'isa-probe')))
        for mode in EDEN_PROTOCOL['edge_modes']:
            assert all(pos[f'isa-probe.{mode}'] < pos[s] for s in stages if f'edge-{mode}-' in s)
        assert ('export-e2e' in pos) == (case['model'].startswith('yolo26'))
        assert bool(case['resolutions']) == case['model'].endswith('n')
        assert ('export' in pos) == (case['model'] == 'yolo11s') and pos.get('export', -1) < pos['prepare']
        assert not any('final' in s or 'val2017' in s for s in stages)
        # sweep: 128/256/1000/2000 (500 = the main arm), accuracy only
        assert sorted(a['calibration_images'] for a in arms.values() if a['group'] == 'sweep') == [128, 256, 1000, 2000]
        assert not any(arms[a]['timed'] for a in arms if arms[a]['group'] == 'sweep')
    assert EDEN_PROTOCOL['p1a_reproduction']['arms']['ov-int8-mixed'] == 'ov-int8-all'
    assert list(EDEN_PROTOCOL['edge_modes']) == ['vnni', 'avx2vnni', 'avx2']
    edge = [a for a, v in D.bind_case(EDEN_PROTOCOL['cases'][0]).items() if v['group'] == 'edge']
    assert len(edge) == 9 and all(D.ARMS[a]['precision_hint'] == 'f32' and 'bf16' not in a for a in edge)  # no BF16 capped arm
    assert {D.ARMS[a]['unrestricted'] for a in edge} == {'ov-fp32', 'ov-int8-mixed', 'ov-int8-perf'}
    for mode in EDEN_PROTOCOL['edge_modes'].values():
        assert set(mode['env']) == {'ONEDNN_MAX_CPU_ISA', 'OV_CPU_MAX_ISA'} and len(set(mode['env'].values())) == 1
        assert 'amx' in mode['forbidden_primitive_tokens'] and 'bf16' in mode['forbidden_primitive_tokens']
    text = json.dumps(EDEN_SETTINGS) + json.dumps(EDEN_PROTOCOL['cases'])
    assert 'final' not in text and 'val2017' not in text
    assert EDEN_SETTINGS['weight_receipts']['yolo11s'].endswith('yolo11s-source.json')
    assert set(EDEN_SETTINGS['weights']) == {c['model'] for c in EDEN_PROTOCOL['cases']}


def test_plan_mode_is_stdlib_only():
    code = ("import sys, runpy; sys.argv=['cpu_deploy.py','--settings',sys.argv[1],'--mode','plan']; "
            "runpy.run_path(sys.argv[0] if False else %r, run_name='__main__'); "
            "print('HEAVY', [m for m in ('numpy','torch','openvino','onnx','PIL') if m in sys.modules])" % str(HERE / 'cpu_deploy.py'))
    r = subprocess.run([sys.executable, '-B', '-c', code, str(HERE / 'settings.json')], capture_output=True, text=True, check=True)
    assert 'HEAVY []' in r.stdout and 'Estimated total' in r.stdout


# ---------------------------------------------------------------- 2. pure rules
def test_decide_rule():
    rule = EDEN_PROTOCOL['decide_preset']
    m = {'AP': .4759, 'APsmall': .2136}
    assert D.decide_rule(m, {'AP': .4800, 'APsmall': .2000}, rule)[:2] == ('perf', 'AP')
    assert D.decide_rule(m, {'AP': .4700, 'APsmall': .2500}, rule)[:2] == ('mixed', 'AP')
    assert D.decide_rule(m, {'AP': .4765, 'APsmall': .2200}, rule)[:2] == ('perf', 'AP-small')
    assert D.decide_rule(m, {'AP': .4765, 'APsmall': .2140}, rule)[:2] == ('mixed', 'tie -> default')


def test_subset_indices_nested():
    s = D.subset_indices([128, 256, 500, 1000, 2000], 500, 2000, 20261026)
    assert [len(s[k]) for k in ('128', '256', '500', '1000', '2000')] == [128, 256, 500, 1000, 2000]
    assert set(s['128']) <= set(s['256']) <= set(s['500']) and s['500'] == list(range(500)) and s['1000'][:500] == s['500']
    assert s == D.subset_indices([128, 256, 500, 1000, 2000], 500, 2000, 20261026)  # deterministic
    with pytest.raises(ValueError):
        D.subset_indices([3000], 500, 2000, 1)


def test_parity_gate():
    ref = {'AP': .48, 'APsmall': .22}
    assert D.parity('x', ref, {'AP': .4815, 'APsmall': .224}, {'max_ap': .2, 'max_apsmall': .5})['passed']
    with pytest.raises(ValueError, match='Gate x failed'):
        D.parity('x', ref, {'AP': .4775, 'APsmall': .22}, {'max_ap': .2, 'max_apsmall': .5})


def test_fq_range_classification():
    assert V.classify_range(0.0, 6.5) == 'unsigned'
    assert V.classify_range(-52.813393, 52.400787) == 'symmetric'   # NNCF signed int8 (-128/127 ratio), PERFORMANCE
    assert V.classify_range(-4.0, 4.0) == 'symmetric'
    assert V.classify_range(-0.2784645, 70.72998) == 'asymmetric'   # SiLU output under MIXED (zero point)


def test_isa_gate_synthetic():
    spec = EDEN_PROTOCOL['edge_modes']['avx2']
    forb = EDEN_PROTOCOL['forbidden_runtime_precisions']
    ok = [{'name': f'c{i}', 'layer': 'Convolution', 'precision': 'u8', 'primitive': 'jit_avx2_I8', 'output_precisions': 'f32'} for i in range(9)]
    ok += [{'name': 's', 'layer': 'Subgraph', 'precision': 'f32', 'primitive': 'jit_avx2_f32', 'output_precisions': 'f32'}]
    amx = [dict(r, primitive='brgconv_avx512_amx_I8') for r in ok]
    assert V.isa_gate(ok, spec, forb, reference=amx)['passed'] and V.cap_effective(ok, amx, spec['forbidden_primitive_tokens'])
    bad = copy.deepcopy(ok)
    bad[-1]['primitive'] = 'jit_avx512_f32'   # a non-compute OV kernel above the cap (OV/oneDNN caps disagree)
    v = V.isa_gate(bad, spec, forb)
    assert not v['passed'] and 'forbidden kernels' in v['failures'][0]
    bf = copy.deepcopy(ok)
    bf[0]['precision'] = 'bf16'
    assert not V.isa_gate(bf, spec, forb)['passed']
    bf = copy.deepcopy(ok)
    bf[0]['output_precisions'] = "['bf16']"
    assert not V.isa_gate(bf, spec, forb)['passed']
    ref = [dict(r, primitive='ref_any_f32') if r['layer'] == 'Convolution' else r for r in ok]
    v = V.isa_gate(ref, spec, forb, reference=ok)
    assert not v['passed'] and any('ref' in f for f in v['failures']) and any('compute layers use' in f for f in v['failures'])
    assert not V.cap_effective(ok, ok, spec['forbidden_primitive_tokens'])
    with pytest.raises(ValueError):
        V.primitive_tokens_ok({'brgconv_avx512_amx_I8': 3}, spec)


def test_cap_environment():
    p = EDEN_PROTOCOL
    env = V.stage_environment(p, {'PATH': 'x', 'ONEDNN_MAX_CPU_ISA': 'SSE41'}, None)
    assert 'ONEDNN_MAX_CPU_ISA' not in env and env['PATH'] == 'x'
    V.check_cap_environment(p, None, env)
    capped = V.stage_environment(p, env, 'vnni')
    assert capped['ONEDNN_MAX_CPU_ISA'] == capped['OV_CPU_MAX_ISA'] == 'AVX512_CORE_VNNI'
    V.check_cap_environment(p, 'vnni', capped)
    with pytest.raises(ValueError):
        V.check_cap_environment(p, None, capped)       # unrestricted stage refuses a capped environment
    with pytest.raises(ValueError):
        V.check_cap_environment(p, 'avx2', capped)
    half = dict(env, ONEDNN_MAX_CPU_ISA='AVX2')        # oneDNN-only cap: rejected
    with pytest.raises(ValueError):
        V.check_cap_environment(p, 'avx2', half)


def test_per_class_scorer_matches_frozen():
    import numpy as np
    sys.path.insert(0, str(HERE.parent))
    import deploy_export
    from paper_diagnostics import coco_accuracy
    rng = np.random.default_rng(1)
    images = [{'id': i, 'width': 100, 'height': 80, 'file_name': f'{i:012d}.jpg'} for i in range(1, 21)]
    anns, preds = [], []
    for i in range(1, 21):
        for k in range(3):
            x, y, w, h = map(float, rng.uniform(0, 40, 4) + [0, 0, 5, 5])
            cat = int(rng.choice(COCO_IDS[:6]))
            anns.append({'id': len(anns) + 1, 'image_id': i, 'category_id': cat, 'bbox': [x, y, w, h], 'area': w * h, 'iscrowd': 0})
            preds.append({'image_id': i, 'category_id': cat, 'bbox': [x + rng.uniform(-2, 2), y, w, h], 'score': float(rng.uniform(.1, 1))})
    annotations = {'images': images, 'annotations': anns, 'categories': [{'id': c, 'name': f'c{c}'} for c in COCO_IDS]}
    stats, per_class = deploy_export.coco_with_classes(annotations, preds, list(range(1, 21)))
    assert stats == coco_accuracy(annotations, preds, list(range(1, 21)))
    present = [v for v in per_class.values() if v['gt_instances']]
    assert len(per_class) == 80 and present and all(0 <= v['AP'] <= 1 for v in present)
    assert abs(np.mean([v['AP'] for v in per_class.values() if v['AP'] is not None and v['AP'] >= 0]) - stats['AP']) < 1e-9


# ---------------------------------------------------------------- 3. real OpenVINO compiles under ISA caps (tiny INT8 IR)
TINY = r'''
import sys, numpy as np, openvino as ov, nncf
from openvino import opset13 as ops
rng = np.random.default_rng(0)
x = ops.parameter([1, 16, 32, 32], np.float32, name='x')
c = ops.convolution(x, ops.constant(rng.standard_normal((32, 16, 3, 3)).astype(np.float32)), [1, 1], [1, 1], [1, 1], [1, 1])
c2 = ops.convolution(ops.swish(c), ops.constant(rng.standard_normal((32, 32, 3, 3)).astype(np.float32)), [1, 1], [1, 1], [1, 1], [1, 1])
m = ov.Model([c2], [x])
ov.save_model(m, sys.argv[1] + '/fp32.xml', compress_to_fp16=False)
for preset in ('MIXED', 'PERFORMANCE'):
    q = nncf.quantize(m, nncf.Dataset([rng.standard_normal((1, 16, 32, 32)).astype(np.float32) for _ in range(8)]),
                      preset=getattr(nncf.QuantizationPreset, preset), target_device=nncf.TargetDevice.CPU, subset_size=8)
    ov.save_model(q, sys.argv[1] + f'/int8-{preset}.xml', compress_to_fp16=False)
'''
LAYERS = r'''
import sys, json
sys.path.insert(0, sys.argv[2])
import ov_backend
_, ev, layers = ov_backend.compile_cpu(sys.argv[1], 2, 'f32')
print(json.dumps(layers))
'''


def scratch(name):
    """Scratch directory under CPU_DEPLOY_TEST_ROOT (pytest's 0o700 tmp dirs are unreadable in the Windows sandbox)."""
    out = Path(os.environ.get('CPU_DEPLOY_TEST_ROOT') or tempfile.gettempdir()) / f'{name}-{uuid.uuid4().hex[:8]}'
    out.mkdir(parents=True)
    return out


@pytest.fixture(scope='module')
def tiny_ir():
    nncf_python = os.environ.get('CPU_DEPLOY_NNCF_PYTHON')
    if not nncf_python:
        pytest.skip('CPU_DEPLOY_NNCF_PYTHON not set')
    out = scratch('tiny')
    (out / 'tiny.py').write_text(TINY)
    subprocess.run([nncf_python, str(out / 'tiny.py'), str(out)], check=True, capture_output=True,
                   env={k: v for k, v in os.environ.items() if k != 'PYTHONPATH'})
    return out


def _layers(xml, caps):
    env = {k: v for k, v in os.environ.items() if k not in EDEN_PROTOCOL['isa_cap_env_vars']}
    env.update(caps)
    (Path(xml).parent / 'layers.py').write_text(LAYERS)
    r = subprocess.run([sys.executable, str(Path(xml).parent / 'layers.py'), str(xml), str(HERE.parent / 'cpu_runtimes_20261021')],
                       capture_output=True, text=True, env=env, check=True)
    return json.loads(r.stdout.strip().splitlines()[-1])


def test_isa_gate_real_compiles(tiny_ir):
    forb = EDEN_PROTOCOL['forbidden_runtime_precisions']
    sse = {'forbidden_primitive_tokens': ['avx2', 'avx512', 'amx', 'bf16', 'fp16'], 'required_compute_token': 'sse42',
           'required_fraction': 0.5}
    for ir in ('int8-MIXED.xml', 'int8-PERFORMANCE.xml', 'fp32.xml'):
        free = _layers(tiny_ir / ir, {})
        both = _layers(tiny_ir / ir, {'ONEDNN_MAX_CPU_ISA': 'SSE41', 'OV_CPU_MAX_ISA': 'SSE41'})
        v = V.isa_gate(both, sse, forb, reference=free)
        assert v['passed'], v and V.cap_effective(both, free, sse['forbidden_primitive_tokens'])
        bogus = _layers(tiny_ir / ir, {'ONEDNN_MAX_CPU_ISA': 'BOGUS', 'OV_CPU_MAX_ISA': 'BOGUS'})
        assert not V.isa_gate(bogus, sse, forb, reference=free)['passed']      # ignored cap value is caught
        if ir.startswith('int8'):
            onednn_only = _layers(tiny_ir / ir, {'ONEDNN_MAX_CPU_ISA': 'SSE41'})
            assert not V.isa_gate(onednn_only, sse, forb, reference=free)['passed']  # OV JIT kernel above the cap
        for mode in ('avx2', 'avx2vnni'):  # Eden specs; this AVX2/AVX-VNNI test CPU has nothing above them to cap
            capped = _layers(tiny_ir / ir, EDEN_PROTOCOL['edge_modes'][mode]['env'])
            assert V.isa_gate(capped, EDEN_PROTOCOL['edge_modes'][mode], forb, reference=free)['passed'], mode
    audit = {}
    for preset in ('MIXED', 'PERFORMANCE'):
        r = subprocess.run([sys.executable, '-c', f"import sys, json; sys.path.insert(0, {str(HERE)!r}); import deploy_ov; "
                            f"print(json.dumps(deploy_ov.fq_audit({str(tiny_ir / f'int8-{preset}.xml')!r})))"],
                           capture_output=True, text=True, check=True)
        audit[preset] = json.loads(r.stdout)['activation_fq']
    assert audit['MIXED'].get('asymmetric', 0) >= 1 and audit['PERFORMANCE'].get('asymmetric', 0) == 0


# ---------------------------------------------------------------- 4. end-to-end runner on synthetic data (fresh process per stage)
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
            for _ in range(1 if split == 'development' else 2):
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
    p['cases'] = [dict(p['cases'][0], size=64, resolutions=[32]),
                  dict(p['cases'][3], size=64)]
    p['main_arms']['ov-bf16']['precision_hint'] = 'f32'
    p['bf16_hint'] = 'f32'
    p['calibration'].update(base_images=N_CAL, superset_images=N_CAL + N_EXTRA, sweep_sizes=[4, N_CAL, N_CAL + N_EXTRA])
    p['main_arms']['ov-int8-mixed']['calibration_images'] = p['main_arms']['ov-int8-perf']['calibration_images'] = N_CAL
    p['p1a_reproduction']['arms'] = {'ort-fp32': 'ort-fp32'}
    sse = {'forbidden_primitive_tokens': ['avx2', 'avx512', 'amx', 'vnni', 'bf16', 'fp16'], 'required_compute_token': 'sse42',
           'required_fraction': 0.5, 'require_effective_cap': True}
    p['edge_modes'] = {'sse41': dict(sse, env={'ONEDNN_MAX_CPU_ISA': 'SSE41', 'OV_CPU_MAX_ISA': 'SSE41'}),
                       'bogus': dict(sse, env={'ONEDNN_MAX_CPU_ISA': 'BOGUS', 'OV_CPU_MAX_ISA': 'BOGUS'})}
    p.update(accuracy_images=40, timing_images=4, timing_rounds=1, timing_passes=1, warmup=1,
             data_counts={'training': N_TRAIN, 'development': N_DEV, 'calibration': N_CAL})
    write(root / 'protocol-test.json', p)
    return p


def make_source_studies(root, cfg, protocol):
    """Fixture standing in for small-detectors-20261018 (export + ORT accuracy) and cpu-runtimes-20261021 (P1a)."""
    sys.path.insert(0, str(HERE.parent))
    import cpu_study  # noqa: F401  (paths)
    import deploy_export
    import run as base_run
    from models import Predictor
    from paper_diagnostics import coco_accuracy
    case = protocol['cases'][0]
    src = root / 'sd' / 'results' / case['source_case']
    work = src / 'attempts' / 'export' / 'x'
    work.mkdir(parents=True)
    export = deploy_export.export_o2m(case, cfg['weights']['yolo26n'], work)
    write(src / 'completed' / 'export.json', dict(export, status='passed', outputs={export['graph']: sha(export['graph'])}))
    annotations = read(Path(cfg['data']) / 'annotations/development.json')
    cats = sorted(c['id'] for c in annotations['categories'])
    predictor = Predictor(case, export['graph'], 'onnx', 4, cats)
    rows, loaded = base_run.images(cfg, 'development', protocol['accuracy_images'])
    preds = [p for row, im in zip(rows, loaded) for p in predictor(im, row['id'])]
    acc = coco_accuracy(annotations, preds, [r['id'] for r in rows])
    receipt = {'status': 'passed', 'accuracy': acc, 'image_ids': [r['id'] for r in rows], 'outputs': {},
               'hardware': {'host': 'fixture'}}
    write(src / 'completed' / 'accuracy-fp32-4.json', receipt)
    p1 = root / 'p1a' / 'results' / case['p1a_case']
    for t in (1, 4):
        write(p1 / 'completed' / f'accuracy.ort-fp32.{t}.json', receipt)
    cal_ids = [r['id'] for r in read(cfg['calibration_manifest'])['images']]
    write(p1 / 'completed' / 'calibration.json', {'status': 'passed', 'calibration_ids': cal_ids, 'outputs': {}})
    write(p1 / 'completed' / 'quantize-all.json', {'status': 'passed', 'nncf': {}, 'outputs': {}})
    write(p1 / 'summary.json', {'results': []})


@pytest.fixture(scope='module')
def study():
    import importlib.metadata as md
    nncf_python, weights = os.environ.get('CPU_DEPLOY_NNCF_PYTHON'), Path(os.environ.get('CPU_DEPLOY_TEST_WEIGHTS', ''))
    if not nncf_python or not (weights / 'yolo26n.pt').is_file():
        pytest.skip('CPU_DEPLOY_NNCF_PYTHON and CPU_DEPLOY_TEST_WEIGHTS are required')
    root = scratch('cpu-deploy-test')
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
    cfg = {'study_root': str(root / 'study'), 'source_study_root': str(root / 'sd'), 'p1a_study_root': str(root / 'p1a'),
           'nncf_python': nncf_python, 'environment_files': [str(root / 'env-lock.txt')], 'data': str(data),
           'calibration_manifest': str(root / 'calib' / 'calibration-500.json'), 'calibration_images': str(root / 'calib' / 'images'),
           'image_report': str(root / 'calib' / 'image-report.json'), 'protocol': str(root / 'protocol-test.json'),
           'weights': {'yolo26n': str(weights / 'yolo26n.pt'), 'yolo11s': str(weights / 'yolo11n.pt')}, 'weight_receipts': {},
           'expected_packages': {k: md.version(k) for k in ('torch', 'ultralytics', 'onnxruntime', 'onnx', 'openvino')},
           'expected_nncf_packages': {'openvino': '2026.4.1', 'nncf': '3.4.0'}}
    write(root / 'settings-test.json', cfg)
    make_source_studies(root, cfg, protocol)
    r = subprocess.run([sys.executable, '-B', str(HERE / 'cpu_deploy.py'), '--settings', str(root / 'settings-test.json'),
                        '--mode', 'all'], capture_output=True, text=True, env=dict(os.environ))
    (root / 'run-stdout.log').write_text(r.stdout + '\n--- stderr ---\n' + r.stderr, encoding='utf-8')
    return {'root': root, 'cfg': cfg, 'protocol': protocol, 'run': r, 'results': root / 'study' / 'results'}


def _summary(study, cid):
    return read(study['results'] / cid / 'summary.json')


def _rows(summary):
    return {(r['arm'], r['threads']): r for r in summary['results']}


def test_e2e_main_arms_and_gates(study):
    log = study['run'].stdout[-6000:]
    for cid in ('cpu-yolo26n-640', 'cpu-yolo11s-640'):
        s = _summary(study, cid)
        rows = _rows(s)
        bad = {k: v.get('reason') for k, v in rows.items() if v['status'] not in ('passed', 'accuracy-only') and 'bogus' not in k[0]}
        assert not bad, (cid, bad, log)
        assert set(s['failed_stages']) == {st for st in D_stages(study, cid) if 'bogus' in st}, s['failed_stages']
        for t in (1, 4):
            for arm in ('ort-fp32', 'ov-fp32', 'ov-bf16', 'ov-int8-mixed', 'ov-int8-perf'):
                assert rows[(arm, t)]['status'] == 'passed' and rows[(arm, t)]['pooled']['samples'] == 4
        root = study['results'] / cid / 'completed'
        acc = read(root / 'accuracy.ort-fp32.4.json')
        assert len(acc['per_class']) == 80 and acc['accuracy']['AP'] >= 0
        if cid == 'cpu-yolo26n-640':
            assert acc['gates']['p1a_reproduction']['passed']
        else:
            assert read(root / 'prepare.json')['source_accuracy_stage'] == 'accuracy.native.4'
            assert read(root / 'export.json')['size'] == 64
        cal = read(root / 'calibration.json')
        manifest_ids = [r['id'] for r in read(study['cfg']['calibration_manifest'])['images']]
        assert cal['calibration_ids'] == manifest_ids and cal['shape'][0] == N_CAL + N_EXTRA
        assert [m['split'] for m in cal['images']].count('adaptation12000') == N_EXTRA
        dev = {r['id'] for r in read(Path(study['cfg']['data']) / 'development-manifest.json')['images']}
        assert not dev & {m['id'] for m in cal['images']}
        mixed, perf = read(root / 'quantize-mixed.json'), read(root / 'quantize-perf.json')
        assert perf['fq_audit']['activation_fq'].get('asymmetric', 0) == 0 and mixed['fq_audit']['activation_fq'].get('asymmetric', 0) > 0
        assert mixed['nncf']['calibration_count'] == perf['nncf']['calibration_count'] == N_CAL
        decide = read(root / 'decide-preset.json')
        assert decide['chosen'] in ('mixed', 'perf')
        for n in (4, N_CAL + N_EXTRA):
            q = read(root / f'quantize-best-c{n}.json')
            assert q['preset'] == decide['chosen'] and q['nncf']['calibration_count'] == n
            assert rows[(f'ov-int8-best-c{n}', 4)]['status'] == 'accuracy-only'
        for t in (4, 1):
            assert read(root / f'profile.ov-int8-perf.{t}.json')['profile']['images'] == 4


def D_stages(study, cid):
    D.configure(study['cfg'])
    case = D.case_by_id(cid)
    D.bind_case(case)
    return D.stage_sequence(case)


def test_e2e_isa_modes(study):
    for cid in ('cpu-yolo26n-640', 'cpu-yolo11s-640'):
        root = study['results'] / cid
        probe = read(root / 'completed' / 'isa-probe.sse41.json')
        assert probe['cap_effective_any'] and probe['environment']['OV_CPU_MAX_ISA'] == 'SSE41'
        assert all(g['verdict']['passed'] for g in probe['graphs'].values())
        assert set(probe['graphs']) == {'fp32', 'int8-mixed', 'int8-perf'}
        for g in ('int8-mixed', 'int8-perf'):
            assert any('sse42' in p for p in probe['graphs'][g]['verdict']['compute_primitives'])
            assert any('avx2' in p for p in probe['graphs'][g]['unrestricted_compute_primitives'])
        rows = _rows(_summary(study, cid))
        for kind in ('fp32', 'int8-mixed', 'int8-perf'):
            for t in (4, 1):
                r = rows[(f'edge-sse41-ov-{kind}', t)]
                assert r['status'] == 'passed' and r['gates']['isa']['passed'] and r['gates']['edge_parity']['passed']
                assert r['isa_gate_timed'] == [True] and 'vs_unrestricted' in r
                b = rows[(f'edge-bogus-ov-{kind}', t)]
                assert b['status'] == 'incomplete' and 'isa-probe.bogus' in b['reason']
        failed = read(sorted((root / 'attempts' / 'isa-probe.bogus').glob('*/status.json'))[-1])
        assert failed['status'] == 'failed' and 'not demonstrably effective' in failed['error']
        assert not (root / 'completed' / 'isa-probe.bogus.json').exists()


def test_e2e_end2end_resolution_and_tables(study):
    root = study['results'] / 'cpu-yolo26n-640' / 'completed'
    e2e = read(root / 'export-e2e.json')
    assert e2e['output_shape'][2] == 6 and e2e['contract']['end2end'] is True and e2e['has_topk']
    assert read(root / 'accuracy.ort-fp32-e2e.4.json')['gates']['export']['passed']
    assert read(root / 'accuracy.ov-fp32-e2e.4.json')['gates']['runtime']['passed']
    assert read(root / 'accuracy.native-o2o.4.json')['route'] == 'o2o'
    assert read(root / 'export-r32.json')['size'] == 32 and read(root / 'accuracy.ort-fp32-r32.4.json')['gates']['export']['passed']
    rows = _rows(_summary(study, 'cpu-yolo26n-640'))
    assert rows[('ov-bf16-e2e', 1)]['status'] == rows[('ov-bf16-r32', 4)]['status'] == 'passed'
    assert rows[('ov-bf16-r32', 4)]['size'] == 32 and 'vs_ov-bf16' in rows[('ov-bf16-r32', 4)]
    out = study['results']
    table = list(csv.DictReader((out / 'accuracy-latency.csv').open(encoding='utf-8')))
    assert {r['case'] for r in table} == {'cpu-yolo26n-640', 'cpu-yolo11s-640'}
    assert all(r[k] for r in table if r['status'] == 'passed' for k in ('AP', 'AP50', 'AP75', 'APsmall', 'APmedium', 'APlarge',
                                                                        'median_ms', 'pooled_p95_ms', 'pooled_mean_ms',
                                                                        'median_network_ms', 'ir_MB'))
    per_class = list(csv.reader((out / 'per-class-ap.csv').open(encoding='utf-8')))
    assert len(per_class) > 80 * 10
    md = (out / 'study-summary.md').read_text(encoding='utf-8')
    assert '## ISA-cap probes' in md and 'isa-probe.bogus' in md and '## INT8 presets' in md


def test_identity_is_frozen(study):
    cfg = dict(study['cfg'], note='changed')
    path = study['root'] / 'settings-changed.json'
    write(path, cfg)
    r = subprocess.run([sys.executable, '-B', str(HERE / 'cpu_deploy.py'), '--settings', str(path), '--mode', 'suite',
                        '--case', 'cpu-yolo11s-640'], capture_output=True, text=True, env=dict(os.environ))
    assert 'Case identity changed' in r.stdout + r.stderr
