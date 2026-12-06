"""Local tests for p3_qat_kd_20261029 (CPU, synthetic COCO-format data; no Eden, no Slurm). Plumbing evidence only:
no AP or latency number produced here means anything.

Run (uv venv with torch 2.13.0 CPU, ultralytics 8.4.152, nncf 3.4.0, numpy 2.4.6, openvino 2026.4.1, onnx 1.22.0,
onnxruntime 1.23.2, onnxslim 0.1.96, pycocotools 2.0.11, pytest; Torch-Pruning 1.6.1 in a --target overlay):
  P3_TEST_WEIGHTS=<dir with yolo26n.pt yolo11n.pt yolo26s.pt> P3_TEST_OVERLAY=<dir containing site/torch_pruning> \
  python -m pytest -q -p no:cacheprovider test_p3.py
The end-to-end test copies scripts/eden-experiments to a frozen snapshot first (the identity hashes the whole runtime
tree, and other packages may be written into the live tree while the test runs).
"""
from __future__ import annotations
import copy
import hashlib
import importlib.metadata as md
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import uuid

import pytest

HERE = Path(__file__).resolve().parent
RT = HERE.parent
sys.path.insert(0, str(HERE))
import p3_common as C  # noqa: E402

EDEN = json.loads((HERE / 'protocol.json').read_text(encoding='utf-8'))
SETTINGS = json.loads((HERE / 'settings.json').read_text(encoding='utf-8'))
WEIGHTS = Path(os.environ.get('P3_TEST_WEIGHTS', ''))
OVERLAY = Path(os.environ.get('P3_TEST_OVERLAY', ''))
RESOURCE_SHIM = "import types\nRUSAGE_SELF = 0\ndef getrusage(who):\n    return types.SimpleNamespace(ru_maxrss=0)\n"
SIZE = 64


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def write(p, v):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(v, indent=1), encoding='utf-8')


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def scratch(name):
    root = Path(os.environ.get('P3_TEST_ROOT') or tempfile.gettempdir()) / f'{name}-{uuid.uuid4().hex[:8]}'
    root.mkdir(parents=True)
    return root


def need_weights(*names):
    if not all((WEIGHTS / f'{n}.pt').is_file() for n in names):
        pytest.skip(f'P3_TEST_WEIGHTS with {names} required')


# ================================================================ 1. contracts (stdlib)
def test_eden_protocol_invariants():
    p = EDEN
    ids = [c['id'] for c in p['cases']]
    assert len(ids) == len(set(ids))
    grid = [c for c in p['cases'] if c['kind'] == 'grid']
    assert len(grid) == len(p['networks']) * len(p['arms']) * len(p['grid']) == 24
    assert {g['lr0'] for g in p['grid']} == {1e-5, 1e-4} and {g['epochs'] for g in p['grid']} == {3, 10}
    assert set(p['networks']) == {'yolo26n', 'yolo11n', 'yolo26s-p20'}
    assert p['quantization']['preset'] == 'MIXED' and p['quantization']['subset_size'] == 500
    assert p['arms']['qat']['kd'] is None and p['arms']['qatkd']['kd'] == 'KD-A'
    assert p['usefulness']['closure_min'] == 0.5 and 'force_useful_for_tests' not in p['usefulness']
    assert 'local_max_steps' not in p
    for j in p['jobs']:
        for cid in j['cases']:
            assert cid in ids
        if any(cid.startswith('g-') for cid in j['cases']):
            assert len(j['cases']) == 1, 'one training case per job'
    covered = [cid for j in p['jobs'] for cid in j['cases']]
    assert sorted(covered) == sorted(ids)
    assert p['slurm']['max_concurrent_gpu_jobs'] == 2
    assert set(p['timing']['arms']) >= {'ov-int8-ptq', 'ov-int8-qat', 'edge-avx2vnni-ov-int8-qat'}
    assert list(p['edge_modes']) == ['avx2vnni']
    text = json.dumps(SETTINGS) + json.dumps(p)
    assert 'val2017' not in json.dumps(SETTINGS) and 'final-manifest' not in text


def test_stage_sequences_and_timing_order():
    p = EDEN
    t = C.stage_sequence(p, {'kind': 'time'})
    assert t[:2] == ['useful', 'prepare'] and 'isa-probe.avx2vnni' in t
    timed = [a for a, v in p['timing']['arms'].items() if v['timed']]
    assert len([s for s in t if s.startswith('timing.')]) == len(timed) * 2 * p['timing']['rounds']
    assert C.timing_stages(p) == C.timing_stages(copy.deepcopy(p))  # seeded
    assert t.index('isa-probe.avx2vnni') > t.index('accuracy.ov-int8-qat.1')
    assert C.stage_sequence(p, {'kind': 'select'}) == ['decide', 'accuracy.qat', 'accuracy.qatkd', 'gate']


def test_plan_mode_is_stdlib_only():
    r = subprocess.run([sys.executable, '-S', str(HERE / 'p3_run.py'), '--settings', str(HERE / 'settings.json'),
                        '--mode', 'plan', '--jobs'], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert '38 cases' in r.stdout and 'G24' in r.stdout and 'T03 (conditional)' in r.stdout


def test_selection_and_usefulness_rules():
    rule = EDEN['selection']
    rows = [{'id': 'a', 'lr0': 1e-4, 'epochs': 10, 'AP': 0.4800}, {'id': 'b', 'lr0': 1e-5, 'epochs': 3, 'AP': 0.4795},
            {'id': 'c', 'lr0': 1e-4, 'epochs': 3, 'AP': 0.4750}]
    chosen, tied = C.select_rule(rows, rule)
    assert chosen['id'] == 'b' and tied == ['a', 'b']  # within 0.1 AP -> fewer epochs wins
    u = EDEN['usefulness']
    fp32, ptq = {'AP': 0.4840, 'APsmall': 0.2247}, {'AP': 0.4759, 'APsmall': 0.2136}
    half = {'AP': 0.4759 + 0.0081 * 0.5, 'APsmall': 0.2136}
    assert C.usefulness(fp32, ptq, half, u)['useful']
    small_only = {'AP': 0.4760, 'APsmall': 0.2136 + 0.0111 * 0.6}
    r = C.usefulness(fp32, ptq, small_only, u)
    assert r['useful'] and r['closure']['AP'] < 0.5
    assert not C.usefulness(fp32, ptq, {'AP': 0.4770, 'APsmall': 0.2140}, u)['useful']
    assert C.closure({'AP': 0.5}, {'AP': 0.5}, {'AP': 0.6}, 'AP', 0.05)[0] is None  # no gap -> not applicable
    gate = {'arms': {'qat': {'accuracy': {'AP': 0.47}, 'usefulness': {'useful': True}},
                     'qatkd': {'accuracy': {'AP': 0.47}, 'usefulness': {'useful': True}}}}
    assert C.timing_arm_choice(gate) == 'qatkd'
    gate['arms']['qatkd']['usefulness']['useful'] = False
    assert C.timing_arm_choice(gate) == 'qat'
    gate['arms']['qat']['usefulness']['useful'] = False
    assert C.timing_arm_choice(gate) is None


def test_overlay_requirements_pinned_and_hashed():
    lines = [l for l in (HERE / 'env' / 'overlay-requirements.txt').read_text().splitlines() if l and not l.startswith('#')]
    pins = dict(l.split(' ')[0].split('==') for l in lines)
    assert pins['nncf'] == '3.4.0' and pins['numpy'] == '2.4.6'
    assert all('--hash=sha256:' in l for l in lines)
    assert 'torch' not in pins and 'openvino' not in pins and 'ultralytics' not in pins
    build = (HERE / 'env' / 'build_qat_env.sh').read_text()
    assert '--require-hashes' in build and '--no-deps' in build and 'python3.12 -m venv --without-pip' in build


def test_check_env_on_local_venv(tmp_path_factory):
    import site
    own = [p for p in site.getsitepackages() if p.endswith('site-packages')][0]
    pth_dir = Path(own)
    expected = {k: md.version(k) for k in ('nncf', 'numpy', 'openvino', 'torch')}
    root = scratch('p3-envcheck')
    fake_site = root / 'site'
    fake_site.mkdir()
    (fake_site / 'zz_qat_base.pth').write_text('local test\n')
    r = subprocess.run([sys.executable, str(HERE / 'env' / 'check_env.py'), '--freeze', str(root / 'freeze.txt'),
                        '--receipt', str(root / 'receipt.json'), '--requirements', str(HERE / 'env' / 'overlay-requirements.txt'),
                        '--site', str(pth_dir), '--expected', json.dumps(expected)], capture_output=True, text=True)
    receipt = read(root / 'receipt.json')
    assert (root / 'freeze.txt').read_text().count('==') > 20
    assert 'nncf==3.4.0' in (root / 'freeze.txt').read_text()
    # numpy resolves from the venv's own site-packages; the locally resolved set must not violate nncf's numpy<2.5
    assert not [u for u in receipt['unmet_requirements'] if u['dist'] == 'nncf'], receipt['unmet_requirements']
    assert r.returncode in (0, 1)
    assert receipt['status'] == ('passed' if not receipt['problems'] else 'failed')


# ================================================================ 2. NNCF engine (real weights, small input)
def _ptq_reference(name, weights, root, size, calib):
    import nncf
    import openvino as ov
    from models import export_model
    work = root / f'ptq-{name}'
    work.mkdir()
    v = export_model({'id': name, 'model': name, 'size': size, 'target': 'cpu'}, Path(weights), work)
    ov.save_model(ov.convert_model(v['graph']), str(work / 'fp32.xml'), compress_to_fp16=False)
    q = nncf.quantize(ov.Core().read_model(str(work / 'fp32.xml')), nncf.Dataset([c.numpy() for c in calib]),
                      preset=nncf.QuantizationPreset.MIXED, target_device=nncf.TargetDevice.CPU, subset_size=len(calib),
                      fast_bias_correction=True)
    ov.save_model(q, str(work / 'int8.xml'), compress_to_fp16=False)
    return work / 'int8.xml'


@pytest.mark.parametrize('name', ['yolo26n', 'yolo11n'])
def test_qat_engine_structure_matches_ptq(name):
    """quantize -> save/load roundtrip -> train/eval key gate -> 2 SGD steps -> export -> IR == PTQ MIXED structure."""
    need_weights(name)
    import torch
    sys.path.insert(0, str(RT / 'cpu_runtimes_20261021'))
    import p3_common  # noqa: F401
    import p3_qat as Q
    import ov_backend
    Q.use_reference_kernels()
    root = scratch(f'p3-engine-{name}')
    size = 160
    g = torch.Generator().manual_seed(0)
    calib = [torch.rand(1, 3, size, size, generator=g) for _ in range(4)]
    start = WEIGHTS / f'{name}.pt'
    model, info = Q.prepare_student(start)
    assert info['bn_modules_after'] == 0 and info['head'] == 'one2many'

    class Calib:
        indices = list(range(4))

        def __call__(self, i):
            return calib[i]
    q, qinfo = Q.quantize_student(model, Calib(), EDEN['quantization'], torch.device('cpu'))
    assert qinfo['quantizers'] > 100 and qinfo['ignored_scope']
    rec = Q.save_qat(q, start, root, {'t': 1})
    r = Q.load_qat(rec, 'cpu')
    assert Q.state_hash(r) == rec['state_sha256']
    gate, _ = Q.train_eval_key_gate(r, torch.zeros(1, 3, size, size))
    assert gate['equal']
    # two plain SGD steps through the DictBypass-free tensor path: quantizer parameters receive gradients
    r.train()
    opt = torch.optim.SGD([p for p in r.parameters() if p.requires_grad], lr=1e-4)
    for _ in range(2):
        out = r(torch.rand(2, 3, size, size, generator=g))
        loss = sum(v.float().square().mean() for v in out.values() if torch.is_tensor(v))
        opt.zero_grad()
        loss.backward()
        qgrads = [p.grad for p in Q.hook_storage(r).parameters() if p.requires_grad]
        have = [gr for gr in qgrads if gr is not None]
        assert have and all(torch.isfinite(gr).all() for gr in have)
        assert len(qgrads) - len(have) <= 2 * len(gate['eval_only_keys'])  # only eval-only DFL quantizers get no gradient
        opt.step()
    r.eval()
    exported = Q.export_qat(r, start, root / 'qat', size, EDEN['export'])
    assert exported['onnx_fake_quantize_nodes'] > 100 and exported['export_model_runs'] >= 1
    ov_backend.convert(exported['graph'], root / 'qat' / 'int8.xml')
    ptq = _ptq_reference(name, start, root, size, calib)
    value, _ = Q.structure_gate(root / 'qat' / 'int8.xml', ptq, 4, 'f32')
    assert value['passed'] and all(value['checks'].values())
    assert value['runtime']['compute_int8_layers'] == value['reference_runtime']['compute_int8_layers'] > 0


# ================================================================ 3. end-to-end runner on a frozen snapshot
def _jpeg(path, w, h, rng):
    from PIL import Image
    a = (rng.random((h, w, 3)) * 255).astype('uint8')
    Image.fromarray(a).save(path, 'JPEG', quality=90)


def make_protocol(root):
    p = copy.deepcopy(EDEN)
    nets = {k: dict(v, size=SIZE) for k, v in p['networks'].items() if k in ('yolo26n', 'yolo26s-p20')}
    p['networks'] = nets
    p['grid'] = [{'id': 'lr1e-5-e1', 'lr0': 1e-5, 'epochs': 1}, {'id': 'lr1e-4-e1', 'lr0': 1e-4, 'epochs': 1}]
    p['quantization'] = dict(p['quantization'], subset_size=4)
    p['ptq'] = dict(p['ptq'], calibration_images=4)
    p['export_parity'] = dict(p['export_parity'], images=4)
    p['evaluation'] = dict(p['evaluation'], threads=2)
    p['training_threads'] = 2
    p['env_smoke'] = {'size': SIZE, 'images': 2}
    p['env_imports'] = [m for m in p['env_imports'] if m != 'pandas']  # pandas is not in the local venv
    p['local_max_steps'] = 2
    p['slurm'] = dict(p['slurm'], min_cpus=1)
    p['usefulness'] = dict(p['usefulness'], force_useful_for_tests=True)
    sse = {'forbidden_primitive_tokens': ['avx2', 'avx512', 'amx', 'vnni', 'bf16', 'fp16'], 'required_compute_token': 'sse42',
           'required_fraction': 0.5, 'require_effective_cap': True, 'env': {'ONEDNN_MAX_CPU_ISA': 'SSE41', 'OV_CPU_MAX_ISA': 'SSE41'}}
    p['edge_modes'] = {'sse41': sse}
    arms = {}
    for a, v in p['timing']['arms'].items():
        v = dict(v)
        if v.get('precision_hint') == 'bf16':
            v['precision_hint'] = 'f32'  # no AMX-BF16 on the test CPU
        if v.get('isa_mode'):
            v['isa_mode'] = 'sse41'
            a = a.replace('avx2vnni', 'sse41')
        arms[a] = v
    p['timing'] = dict(p['timing'], arms=arms, rounds=1, threads=[1])
    p['cpu_study_bound'] = dict(p['cpu_study_bound'], timing_images=4, warmup=1, timing_passes=1)
    g = [x['id'] for x in p['grid']]
    p['cases'] = ([{'id': 'env-check', 'kind': 'env', 'target': 'gpu'}]
                  + [{'id': f'ref-{n}', 'kind': 'ref', 'network': n, 'target': 'gpu'} for n in nets]
                  + [{'id': f'qinit-{n}', 'kind': 'qinit', 'network': n, 'target': 'gpu'} for n in nets]
                  + [{'id': f'g-yolo26n-{a}-{x}', 'kind': 'grid', 'network': 'yolo26n', 'arm': a, 'grid': x, 'target': 'gpu'}
                     for a in ('qat', 'qatkd') for x in g]
                  + [{'id': f'g-yolo26s-p20-qatkd-{g[0]}', 'kind': 'grid', 'network': 'yolo26s-p20', 'arm': 'qatkd', 'grid': g[0], 'target': 'gpu'},
                     {'id': 'select-yolo26n', 'kind': 'select', 'network': 'yolo26n', 'target': 'gpu'},
                     {'id': 'time-yolo26n', 'kind': 'time', 'network': 'yolo26n', 'target': 'cpu'},
                     {'id': 'report', 'kind': 'report', 'target': 'gpu'}])
    p['jobs'] = []
    write(root / 'p3-protocol-test.json', p)
    return p


def receipt(root, case, stage, outputs=(), **value):
    write(Path(root) / 'results' / case / 'completed' / f'{stage}.json',
          dict(value, status='passed', outputs={str(o): sha(o) for o in outputs}))


def make_fixtures(root, cfg, protocol):
    """Stand-ins for cpu-deploy-v2 (nano + yolo26s calibration), p2c (prep/holdout + 'pruned' yolo26s receipts) and
    small-detectors (timing source), built with the frozen export / convert / NNCF OV PTQ / scorer at SIZE px."""
    import numpy as np
    import nncf
    import openvino as ov
    from PIL import Image
    import ov_backend
    import p3_eval as E
    from models import export_model, preprocess
    import p2_data
    index, rec = p2_data.load_index(cfg)
    hold = rec['holdout']['ids']
    ann = read(Path(cfg['data']) / 'annotations/training.json')
    sub = {'images': [i for i in ann['images'] if i['id'] in set(hold)],
           'annotations': [a for a in ann['annotations'] if a['image_id'] in set(hold)], 'categories': ann['categories']}
    hpath = root / 'p2c' / 'results' / 'prep' / 'attempts' / 'holdout' / 'x' / 'holdout-annotations.json'
    write(hpath, sub)
    receipt(root / 'p2c', 'prep', 'holdout', [hpath], annotations=str(hpath), ids=hold)
    # calibration images + memmap (calibration500 stand-in: the 4 manifest images, uint8/255)
    rng = np.random.default_rng(1)
    man = read(cfg['calibration_manifest'])['images']
    cimg = Path(cfg['calibration_images'])
    cimg.mkdir(parents=True, exist_ok=True)
    for r in man:
        _jpeg(cimg / r['file_name'], 48, 40, rng)
    for case, model in (('cpu-yolo26n-640', 'yolo26n'), ('cpu-yolo26s-640', 'yolo26s')):
        work = root / 'cdv2' / 'results' / case / 'attempts' / 'calibration' / 'x'
        work.mkdir(parents=True)
        arr = np.lib.format.open_memmap(work / 'calibration-u8.npy', mode='w+', dtype=np.uint8, shape=(len(man), 3, SIZE, SIZE))
        for i, r in enumerate(man):
            with Image.open(cimg / r['file_name']) as im:
                arr[i] = np.rint(preprocess(im.convert('RGB'), model, SIZE) * 255.).astype(np.uint8)[0]
        arr.flush()
        del arr
        t = work / 'calibration-u8.npy'
        receipt(root / 'cdv2', case, 'calibration', [t], tensors=str(t), tensors_sha256=sha(t), encoding='uint8/255',
                subsets={str(len(man)): list(range(len(man)))}, calibration_ids=[r['id'] for r in man], shape=[len(man), 3, SIZE, SIZE])
    # cpu-deploy-v2 nano receipts
    case = 'cpu-yolo26n-640'
    base = root / 'cdv2' / 'results' / case / 'attempts'
    (base / 'prepare').mkdir(parents=True)
    exp = export_model({'id': 'yolo26n', 'model': 'yolo26n', 'size': SIZE, 'target': 'cpu'}, Path(cfg['weights']['yolo26n']), base / 'prepare')
    onnx = Path(exp['graph'])
    receipt(root / 'cdv2', case, 'prepare', [onnx], onnx=str(onnx))
    (base / 'convert').mkdir()
    ov_backend.convert(onnx, base / 'convert' / 'fp32.xml')
    receipt(root / 'cdv2', case, 'convert', [base / 'convert' / 'fp32.xml', base / 'convert' / 'fp32.bin'], xml=str(base / 'convert' / 'fp32.xml'))
    cal = np.load(root / 'cdv2' / 'results' / case / 'attempts' / 'calibration' / 'x' / 'calibration-u8.npy')
    q = nncf.quantize(ov.Core().read_model(str(base / 'convert' / 'fp32.xml')),
                      nncf.Dataset([cal[i:i + 1].astype(np.float32) / 255. for i in range(len(cal))]),
                      preset=nncf.QuantizationPreset.MIXED, target_device=nncf.TargetDevice.CPU, subset_size=len(cal), fast_bias_correction=True)
    (base / 'quantize-mixed').mkdir()
    ov.save_model(q, str(base / 'quantize-mixed' / 'int8.xml'), compress_to_fp16=False)
    receipt(root / 'cdv2', case, 'quantize-mixed', [base / 'quantize-mixed' / 'int8.xml', base / 'quantize-mixed' / 'int8.bin'],
            xml=str(base / 'quantize-mixed' / 'int8.xml'), preset='mixed', calibration_images=len(cal))
    for stage, xml in (('accuracy.ov-fp32.4', base / 'convert' / 'fp32.xml'), ('accuracy.ov-int8-mixed.4', base / 'quantize-mixed' / 'int8.xml')):
        w = base / stage / 'x'
        w.mkdir(parents=True)
        v = E.ov_accuracy(cfg, xml, 'yolo26n', SIZE, 'development', w, protocol['evaluation']['threads'])
        receipt(root / 'cdv2', case, stage, accuracy=v['accuracy'], image_ids=v['image_ids'])
    # small-detectors timing source (ORT FP32 accuracy of the same ONNX)
    from models import Predictor
    import run as base_run
    from paper_diagnostics import coco_accuracy
    cats = E.categories(cfg)
    pred = Predictor({'id': 'yolo26n', 'model': 'yolo26n', 'size': SIZE, 'target': 'cpu'}, onnx, 'onnx', 2, cats)
    rows, loaded = base_run.images(cfg, 'development', 1000)
    preds = [p for r, im in zip(rows, loaded) for p in pred(im, r['id'])]
    acc = coco_accuracy(read(Path(cfg['data']) / 'annotations/development.json'), preds, [r['id'] for r in rows])
    receipt(root / 'sd', case, 'export', [onnx], graph=str(onnx))
    receipt(root / 'sd', case, 'accuracy-fp32-4', accuracy=acc, image_ids=[r['id'] for r in rows], hardware={'host': 'fixture'})
    # p2c "pruned" yolo26s stand-in (the official yolo26s weights; no pruned checkpoint exists locally)
    pc = 'reckd-yolo26s-p20-yolo26s-s42'
    pb = root / 'p2c' / 'results' / pc / 'attempts'
    (pb / 'train').mkdir(parents=True)
    ck = pb / 'train' / 'student.pt'
    shutil.copy2(cfg['weights']['yolo26s'], ck)
    receipt(root / 'p2c', pc, 'train', [ck], checkpoint=str(ck))
    (pb / 'export').mkdir()
    e2 = export_model({'id': 'yolo26s', 'model': 'yolo26s', 'size': SIZE, 'target': 'cpu'}, ck, pb / 'export')
    receipt(root / 'p2c', pc, 'export', [e2['graph']], graph=e2['graph'], checkpoint=str(ck))
    pred = Predictor({'id': 'yolo26s', 'model': 'yolo26s', 'size': SIZE, 'target': 'cpu'}, e2['graph'], 'onnx', 2, cats)
    preds = [p for r, im in zip(rows, loaded) for p in pred(im, r['id'])]
    acc = coco_accuracy(read(Path(cfg['data']) / 'annotations/development.json'), preds, [r['id'] for r in rows])
    receipt(root / 'p2c', pc, 'accuracy-onnx-4', accuracy=acc, image_ids=[r['id'] for r in rows])


@pytest.fixture(scope='module')
def study():
    need_weights('yolo26n', 'yolo26s')
    if not (OVERLAY / 'site' / 'torch_pruning').is_dir():
        pytest.skip('P3_TEST_OVERLAY with site/torch_pruning required')
    root = scratch('p3-e2e')
    snap = root / 'runtime'
    shutil.copytree(RT, snap, ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '.pytest_cache'))
    sys.path.insert(0, str(snap / 'p2_training_20261023'))
    import test_p2  # noqa: E402  (synthetic data + Windows ThreadPool shim, reused by import)
    shim = test_p2.install_shim(root)
    if os.name == 'nt':
        (root / 'shim').mkdir(exist_ok=True)
        (root / 'shim' / 'resource.py').write_text(RESOURCE_SHIM)
        os.environ['PYTHONPATH'] = str(root / 'shim') + os.pathsep + os.environ.get('PYTHONPATH', '')
    os.environ['PYTHONPATH'] = str(OVERLAY / 'site') + os.pathsep + os.environ.get('PYTHONPATH', '')
    for entry in (OVERLAY / 'site', snap / 'cpu_runtimes_20261021', snap / 'p2b_pruning_20261024', snap / 'small_detectors_20261018',
                  snap / 'conference_2026', snap, snap / 'cpu_deploy_v2_20261026'):
        sys.path.insert(0, str(entry))
    os.environ.update(SLURM_JOB_ID='local-test', SLURM_CPUS_PER_TASK='4', PYTHONDONTWRITEBYTECODE='1',
                      YOLO_OFFLINE='true', YOLO_AUTOINSTALL='false')
    for k in EDEN['isa_cap_env_vars']:
        os.environ.pop(k, None)
    data, _ = test_p2.make_dataset(root)
    p2a_path, _ = test_p2.make_test_protocol(root)
    protocol = make_protocol(root)
    (root / 'env-lock.txt').write_text('fixture lock\n')
    expected = {k: md.version(k) for k in ('torch', 'ultralytics', 'nncf', 'numpy', 'openvino', 'onnx', 'onnxruntime', 'onnxslim')}
    cfg = {'study_root': str(root / 'study'), 'p2a_study_root': str(root / 'p2a'), 'label_index_dir': str(root / 'p2a' / 'p2-data'),
           'p2c_study_root': str(root / 'p2c'), 'cpu_deploy_v2_root': str(root / 'cdv2'), 'source_study_root': str(root / 'sd'),
           'data': str(data), 'calibration_manifest': str(root / 'calibration-500.json'), 'calibration_images': str(root / 'calib-images'),
           'image_report': str(root / 'env-lock.txt'), 'python': sys.executable, 'nncf_python': sys.executable,
           'pruning_overlay': str(OVERLAY), 'environment_files': [str(root / 'env-lock.txt')],
           'weights': {n: str(WEIGHTS / f'{n}.pt') for n in ('yolo26n', 'yolo11n', 'yolo26s')}, 'weight_receipts': {},
           'device': 'cpu', 'local_test': True, 'protocol': str(p2a_path), 'p3_protocol': str(root / 'p3-protocol-test.json'), 'p2a_protocol': str(p2a_path),
           'expected_packages': expected, 'expected_nncf_packages': {'openvino': '2026.4.1', 'nncf': '3.4.0'},
           'stop_after_failed_case': False}
    write(root / 'settings-test.json', cfg)
    import p2_data
    p2_data.build(cfg)
    make_fixtures(root, cfg, protocol)
    runner = snap / 'p3_qat_kd_20261029' / 'p3_run.py'
    check = subprocess.run([sys.executable, str(runner), '--settings', str(root / 'settings-test.json'), '--mode', 'check'],
                           capture_output=True, text=True, env=dict(os.environ))
    args = [a for c in protocol['cases'] for a in ('--case', c['id'])]
    r = subprocess.run([sys.executable, '-B', str(runner), '--settings', str(root / 'settings-test.json'), '--mode', 'all'] + args,
                       capture_output=True, text=True, env=dict(os.environ))
    (root / 'run-stdout.log').write_text(r.stdout + '\n--- stderr ---\n' + r.stderr, encoding='utf-8')
    return {'root': root, 'cfg': cfg, 'protocol': protocol, 'run': r, 'check': check, 'results': root / 'study' / 'results',
            'runner': runner, 'shim': shim}


def _summary(study, cid):
    path = study['results'] / cid / 'summary.json'
    assert path.exists(), f'{cid} produced no summary; see {study["root"] / "run-stdout.log"}'
    return read(path)


def _failed(study, cid):
    s = _summary(study, cid)
    return [(r['stage'], r.get('last_attempt_error') or r.get('reason')) for r in s['stages'] if r['status'] != 'passed']


def test_e2e_check_mode(study):
    assert study['check'].returncode == 0, study['check'].stdout + study['check'].stderr
    assert 'All inputs present' in study['check'].stdout


@pytest.mark.parametrize('cid', ['env-check', 'ref-yolo26n', 'ref-yolo26s-p20', 'qinit-yolo26n', 'qinit-yolo26s-p20',
                                 'g-yolo26n-qat-lr1e-5-e1', 'g-yolo26n-qat-lr1e-4-e1', 'g-yolo26n-qatkd-lr1e-5-e1',
                                 'g-yolo26n-qatkd-lr1e-4-e1', 'g-yolo26s-p20-qatkd-lr1e-5-e1', 'select-yolo26n',
                                 'time-yolo26n', 'report'])
def test_e2e_case_passed(study, cid):
    assert _failed(study, cid) == [], _failed(study, cid)


def test_e2e_contents(study):
    res = study['results']
    q = read(res / 'qinit-yolo26n' / 'completed' / 'export.json')
    assert q['structure_gate']['passed'] and q['export_parity']['passed']
    t = read(res / 'g-yolo26n-qatkd-lr1e-4-e1' / 'completed' / 'train.json')
    assert t['train']['steps'] == 2 and t['kd_config']['method'] == 'dhkd' and t['teacher']
    assert t['train']['qat_audit']['quantizer_param_group']['weight_decay'] == 0.0
    assert 'ThesisKDModel' in t['train']['qat_audit']['wrapper_forward_attribute_removed']  # KD loss really used
    assert all('kd_loss' in e['mean_losses'] for e in t['epochs_log'])
    assert t['train']['qat_audit']['first_step_quantizer_executions'] > 100
    c = read(res / 'g-yolo26n-qat-lr1e-4-e1' / 'completed' / 'train.json')
    assert c['kd_config'] is None and c['teacher'] is None
    assert c['train']['batch_hash_list_sha256'] == t['train']['batch_hash_list_sha256'], 'control and KD see identical batches'
    ptq = read(res / 'ref-yolo26s-p20' / 'completed' / 'ptq-ir.json')
    assert ptq['source'] == 'this study' and ptq['nncf']['preset'] == 'MIXED'
    gate = read(res / 'select-yolo26n' / 'completed' / 'gate.json')
    assert set(gate['arms']) == {'qat', 'qatkd'} and gate['timing_arm'] in ('qat', 'qatkd')
    tm = [p for p in (res / 'time-yolo26n' / 'completed').glob('timing.*.json')]
    assert len(tm) == 7
    edge = read(res / 'time-yolo26n' / 'completed' / 'timing.edge-sse41-ov-int8-qat.1.0.json')
    assert edge['isa_gate']['passed'] and 'co_tenants_before' in edge
    assert (study['root'] / 'study' / 'results' / 'study-summary.md').exists()


def test_identity_is_frozen(study):
    """A changed setting must be refused (new study root required)."""
    cfg = dict(study['cfg'], note='changed')
    path = study['root'] / 'settings-changed.json'
    write(path, cfg)
    r = subprocess.run([sys.executable, '-B', str(study['runner']), '--settings', str(path), '--mode', 'suite', '--case', 'ref-yolo26n'],
                       capture_output=True, text=True, env=dict(os.environ))
    assert r.returncode != 0 and 'Case identity changed' in (r.stdout + r.stderr)
