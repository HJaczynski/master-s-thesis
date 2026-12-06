"""Local tests for p2_training_20261023 on a tiny synthetic COCO-format dataset (CPU; no Eden, no Slurm).

Run:  P2_TEST_WEIGHTS=<dir with yolo26n.pt yolo26s.pt yolo11n.pt yolo11s.pt> python -m pytest -q test_p2.py
Optional: P2_TEST_OVERLAY=<dir with site/ torch_pruning 1.6.1> enables the prune-smoke integration case.
Weights fall back to randomly initialised models built from the Ultralytics YAMLs if the directory is absent.
"""
from __future__ import annotations
import ast
import copy
import importlib.metadata
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p2_common  # noqa: E402,F401
import p2_data  # noqa: E402

COCO_IDS = [i for i in range(1, 91) if i not in {12, 26, 29, 30, 45, 66, 68, 69, 71, 83}]
N_TRAIN, N_DEV, N_CAL, N_FINAL = 16, 1000, 4, 3


# ---------------------------------------------------------------- Windows-sandbox shim (tests only)
SHIM = """
# Test-only: multiprocessing.pool.ThreadPool needs a Windows named pipe that the local sandbox blocks.
# Ultralytics only uses it for order-preserving imap over label files; a serial map is equivalent.
import multiprocessing.pool as _mp_pool


class SerialPool:
    def __init__(self, *args, **kwargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def imap(self, func, iterable, chunksize=1):
        return map(func, iterable)

    def map(self, func, iterable, chunksize=None):
        return list(map(func, iterable))

    def close(self):
        pass

    def join(self):
        pass


_mp_pool.ThreadPool = SerialPool
"""


def install_shim(root):
    """On Windows only: patch ThreadPool in this process and (via sitecustomize) in stage subprocesses."""
    if os.name != 'nt':
        return None
    exec(SHIM, {})
    for name in ('ultralytics.data.dataset', 'ultralytics.data.base'):
        __import__(name)
        sys.modules[name].ThreadPool = sys.modules['multiprocessing.pool'].ThreadPool
    site = root / 'shim'
    site.mkdir()
    (site / 'sitecustomize.py').write_text(SHIM, encoding='utf-8')
    os.environ['PYTHONPATH'] = str(site) + (os.pathsep + os.environ['PYTHONPATH'] if os.environ.get('PYTHONPATH') else '')
    return str(site)


# ---------------------------------------------------------------- synthetic data
def _jpeg(path, w, h, rng, exif_rotation=None):
    import numpy as np
    from PIL import Image
    a = (rng.random((h, w, 3)) * 255).astype('uint8')
    x0, y0 = rng.integers(0, w // 2), rng.integers(0, h // 2)
    a[y0:y0 + h // 3, x0:x0 + w // 3] = rng.integers(0, 255, 3)
    im = Image.fromarray(a)
    if exif_rotation:
        exif = Image.Exif()
        exif[274] = exif_rotation
        im.save(path, 'JPEG', quality=90, exif=exif.tobytes())
    else:
        im.save(path, 'JPEG', quality=90)


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def make_dataset(root):
    import numpy as np
    rng = np.random.default_rng(0)
    data = root / 'data'
    (data / 'annotations').mkdir(parents=True)
    cats = [{'id': i, 'name': f'class{i}', 'supercategory': 'x'} for i in COCO_IDS]
    ann_id = 1
    specials = {}
    for split, base, n, size in (('training', 100001, N_TRAIN, (96, 72)), ('development', 200001, N_DEV, (40, 32))):
        (data / split).mkdir()
        images, anns, records = [], [], []
        for k in range(n):
            iid = base + k
            w, h = (size[0] + 8 * (k % 3), size[1] + 8 * (k % 2)) if split == 'training' else size
            name = f'{iid:012d}.jpg'
            _jpeg(data / split / name, w, h, rng, exif_rotation=6 if (split == 'training' and k == 3) else None)
            im = {'id': iid, 'file_name': name, 'width': w, 'height': h}
            images.append(im)
            records.append({**im, 'sha256': _sha(data / split / name), 'bytes': (data / split / name).stat().st_size, 'encoding': 'jpeg'})
            count = int(rng.integers(0, 5)) if split == 'training' else 1
            for _ in range(count):
                bw, bh = float(rng.uniform(4, w / 2)), float(rng.uniform(4, h / 2))
                x, y = float(rng.uniform(0, w - bw)), float(rng.uniform(0, h - bh))
                anns.append({'id': ann_id, 'image_id': iid, 'category_id': int(rng.choice(COCO_IDS)),
                             'bbox': [x, y, bw, bh], 'area': bw * bh, 'iscrowd': 0})
                ann_id += 1
            if split == 'training' and k == 0:  # policy edge cases on image 0
                specials = {'crowd': ann_id, 'clip': ann_id + 1, 'degenerate': ann_id + 2, 'duplicate': ann_id + 3}
                anns += [{'id': ann_id, 'image_id': iid, 'category_id': 1, 'bbox': [1, 1, 10, 10], 'area': 100, 'iscrowd': 1},
                         {'id': ann_id + 1, 'image_id': iid, 'category_id': 90, 'bbox': [w - 10, h - 8, 30, 30], 'area': 900, 'iscrowd': 0},
                         {'id': ann_id + 2, 'image_id': iid, 'category_id': 5, 'bbox': [5, 5, 0, 7], 'area': 0, 'iscrowd': 0},
                         {'id': ann_id + 3, 'image_id': iid, 'category_id': 90, 'bbox': [w - 10, h - 8, 30, 30], 'area': 900, 'iscrowd': 0}]
                ann_id += 4
        manifest = {'source': 'train2017', 'split': split, 'seed': 0, 'count': n, 'images': images}
        (data / f'{split}-manifest.json').write_text(json.dumps(manifest))
        (data / f'{split}-images.json').write_text(json.dumps({'complete': True, 'images': records, 'failures': []}))
        (data / 'annotations' / f'{split}.json').write_text(json.dumps({'images': images, 'annotations': anns, 'categories': cats}))
    finals = [{'id': 300001 + k, 'file_name': f'{300001 + k:012d}.jpg', 'width': 10, 'height': 10} for k in range(N_FINAL)]
    (data / 'final-manifest.json').write_text(json.dumps({'source': 'val2017', 'split': 'final', 'images': finals}))
    cal = [{'id': 400001 + k, 'file_name': f'{400001 + k:012d}.jpg', 'width': 10, 'height': 10} for k in range(N_CAL)]
    (root / 'calibration-500.json').write_text(json.dumps({'source': 'train2017', 'split': 'calibration', 'images': cal}))
    return data, specials


def make_test_protocol(root):
    protocol = json.loads((HERE / 'protocol.json').read_text())
    p = copy.deepcopy(protocol)
    p['data']['counts'] = {'training': N_TRAIN, 'development': N_DEV, 'calibration': N_CAL, 'final': N_FINAL}
    p['data']['holdout'].update(count=4)
    p['recipe']['epochs'] = 1
    p['recipe']['train_threads'] = 2
    p['recipe']['ultralytics'].update(imgsz=64, batch=4, nbs=4, workers=0, close_mosaic=0)
    p['qualification']['epochs'] = 1
    p['preflight'].update(gate_batches=2, scale_batches=2, profile_steps=3, profile_skip_steps=1,
                          equivalence={'images': 8, 'batches': 3, 'batch': 2, 'seed': 7})
    p['evaluation'].update(size=64, threads=2)
    p['slurm']['min_cpus'] = 1
    path = root / 'protocol-test.json'
    path.write_text(json.dumps(p, indent=2))
    return path, p


def weights(root):
    source = Path(os.environ.get('P2_TEST_WEIGHTS', ''))
    out = {}
    for name in ('yolo26n', 'yolo26s', 'yolo11n', 'yolo11s'):
        if (source / f'{name}.pt').is_file():
            out[name] = str(source / f'{name}.pt')
        else:  # random initialisation from the Ultralytics YAML (no download)
            import torch
            from ultralytics.nn.tasks import DetectionModel
            path = root / f'{name}-random.pt'
            if not path.exists():
                torch.manual_seed(0)
                model = DetectionModel(f'{name}.yaml', nc=80, verbose=False)
                torch.save({'model': model, 'train_args': {}}, path)
            out[name] = str(path)
    return out


@pytest.fixture(scope='session')
def env():
    import tempfile
    import uuid
    import torch
    import ultralytics
    # plain mkdir: Python >= 3.12.4 gives mode-0o700 directories (pytest tmp_path, mkdtemp) a restrictive Windows ACL
    root = Path(os.environ.get('P2_TEST_ROOT') or tempfile.gettempdir()) / f'p2-test-{uuid.uuid4().hex[:8]}'
    root.mkdir(parents=True)
    shim = install_shim(root)
    data, specials = make_dataset(root)
    protocol_path, protocol = make_test_protocol(root)
    cfg = {'study_root': str(root / 'study'), 'label_index_dir': str(root / 'study' / 'p2-data'), 'data': str(data),
           'calibration_manifest': str(root / 'calibration-500.json'), 'protocol': str(protocol_path),
           'weights': weights(root), 'device': 'cpu', 'pruning_overlay': os.environ.get('P2_TEST_OVERLAY', str(root / 'no-overlay')),
           'expected_packages': {'ultralytics': ultralytics.__version__,
                                                         'torch': importlib.metadata.version('torch')}}
    settings = root / 'settings-test.json'
    settings.write_text(json.dumps(cfg, indent=2))
    receipt, status = p2_data.build(cfg)
    os.environ.setdefault('SLURM_JOB_ID', 'local-test')
    os.environ.setdefault('SLURM_CPUS_PER_TASK', '4')
    return {'root': root, 'cfg': cfg, 'settings': settings, 'protocol': protocol, 'receipt': receipt,
            'status': status, 'specials': specials, 'shim': shim}


# ---------------------------------------------------------------- 1. label index
def _old_labels_for():
    """Executes the original run_training_pilot.labels_for source (policy reference) without its heavy imports."""
    source = (HERE.parent / 'run_training_pilot.py').read_text(encoding='utf-8')
    tree = ast.parse(source)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'labels_for')
    scope = {'math': math}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), 'run_training_pilot.py', 'exec'), scope)
    return scope['labels_for']


def test_label_index_matches_coco(env):
    cfg = env['cfg']
    index, receipt = p2_data.load_index(cfg)
    data = Path(cfg['data'])
    assert set(env['status'].values()) == {'written'}
    assert receipt['counts'] == {'training': N_TRAIN, 'development': N_DEV, 'calibration': N_CAL, 'final': N_FINAL}
    assert not any(receipt['overlaps'].values())
    old = _old_labels_for()
    for split in ('training', 'development'):
        coco = json.loads((data / 'annotations' / f'{split}.json').read_text())
        text = old(coco)
        images = {im['id']: im for im in coco['images']}
        entries = index['splits'][split]
        assert len(entries) == len(images)
        for name, rec in entries.items():
            im = images[rec['id']]
            assert name == im['file_name'] and (rec['w'], rec['h']) == (im['width'], im['height'])
            assert p2_data.label_text(rec['labels']) == text[rec['id']]  # identical to the earlier .txt policy
            # independent check against the raw COCO boxes
            for cls, cx, cy, w, h in rec['labels']:
                assert 0 <= cls < 80 and 0 < w <= 1 and 0 < h <= 1 and 0 <= cx <= 1 and 0 <= cy <= 1
    first = index['splits']['training'][f'{100001:012d}.jpg']
    coco = json.loads((data / 'annotations/training.json').read_text())
    raw = [a for a in coco['annotations'] if a['image_id'] == 100001]
    kept = [a for a in raw if not a['iscrowd'] and a['bbox'][2] > 0 and a['bbox'][3] > 0]
    assert len(first['labels']) == len(kept) - 1  # crowd and degenerate dropped, exact duplicate removed
    clipped = [r for r in first['labels'] if r[0] == COCO_IDS.index(90)]
    im = next(i for i in coco['images'] if i['id'] == 100001)
    x1, y1 = im['width'] - 10, im['height'] - 8
    assert clipped and math.isclose(clipped[0][3], (im['width'] - x1) / im['width'], abs_tol=1e-9)
    assert math.isclose(clipped[0][4], (im['height'] - y1) / im['height'], abs_tol=1e-9)
    hold = receipt['holdout']['ids']
    assert len(hold) == 4 and set(hold) <= {r['id'] for r in entries.values()} | {v['id'] for v in index['splits']['training'].values()}
    assert set(hold) <= {v['id'] for v in index['splits']['training'].values()}
    again, status = p2_data.build(cfg)
    assert set(status.values()) == {'unchanged'} and again['holdout']['ids'] == hold
    assert sorted(p.name for p in Path(cfg['label_index_dir']).iterdir()) == ['data-receipt.json', 'dataset.yaml', 'labels-index.json']


# ---------------------------------------------------------------- 2. dataset adapter
def test_dataset_adapter_shapes(env):
    import numpy as np
    from ultralytics.data.utils import check_det_dataset
    from p2_dataset import ManifestYOLODataset, dataset_kwargs
    from p2_train import hyp_namespace, train_overrides
    cfg, protocol = env['cfg'], env['protocol']
    index, _ = p2_data.load_index(cfg)
    overrides = train_overrides(cfg, protocol, 'yolo26n', 'C', 42, 1e-5, 1, env['root'] / 'unused')
    hyp = hyp_namespace(overrides)
    data = check_det_dataset(overrides['data'])
    ds = ManifestYOLODataset(img_path=str(Path(cfg['data']) / 'training'), index=index,
                             **dataset_kwargs(hyp, data, 'train', 4, 32))
    assert len(ds) == N_TRAIN and ds.exif_rotated == 1
    for lb in ds.labels:
        assert lb['cls'].dtype == np.float32 and lb['cls'].ndim == 2 and lb['cls'].shape[1] == 1
        assert lb['bboxes'].shape == (len(lb['cls']), 4)
    item = ds[0]
    assert tuple(item['img'].shape) == (3, 64, 64) and str(item['img'].dtype) == 'torch.uint8'
    batch = ManifestYOLODataset.collate_fn([ds[i] for i in range(4)])
    assert tuple(batch['img'].shape) == (4, 3, 64, 64)
    assert batch['bboxes'].shape[1] == 4 and batch['cls'].shape[0] == batch['batch_idx'].shape[0]
    assert not any(Path(cfg['data']).rglob('*.cache')) and not any(Path(cfg['data']).rglob('*.txt'))


def test_equivalence_gate(env):
    from ultralytics.data.utils import check_det_dataset
    from p2_dataset import equivalence_gate
    from p2_train import hyp_namespace, train_overrides
    cfg, protocol = env['cfg'], env['protocol']
    index, _ = p2_data.load_index(cfg)
    overrides = train_overrides(cfg, protocol, 'yolo26n', 'C', 42, 1e-5, 1, env['root'] / 'unused')
    names = sorted(index['splits']['training'])[:8]
    out = equivalence_gate(index, check_det_dataset(overrides['data']), cfg['data'], hyp_namespace(overrides), names,
                           env['root'] / 'equivalence' / 'stock', 3, 2, 7)
    assert out['status'] == 'passed' and out['batches'] == 3


# ---------------------------------------------------------------- 3. one/two optimiser steps per arm
ARMS = [('yolo26n', 'C'), ('yolo26n', 'KD-A'), ('yolo26n', 'KD-B'),
        ('yolo11n', 'C'), ('yolo11n', 'KD-A'), ('yolo11n', 'KD-B'), ('yolo11n', 'KD-A-LD')]
RUNS = {}


@pytest.mark.parametrize('student,arm', ARMS)
def test_arm_steps(env, student, arm):
    import torch
    from ultralytics import YOLO
    from p2_train import budget, kd_config, train_overrides
    from p2_trainer import run_training, state_hash
    cfg, protocol = env['cfg'], env['protocol']
    index, _ = p2_data.load_index(cfg)
    work = env['root'] / 'arms' / f'{student}-{arm}'
    overrides = train_overrides(cfg, protocol, student, arm, 42, 1e-4, 1, work)
    summary, trainer, batches = run_training(overrides=overrides, work=work, budget=budget(protocol, 1), freeze_bn=True,
                                             label_index=index, kd_config=kd_config(protocol, arm, 42), max_steps=2,
                                             meta={'test': True})
    checks = trainer.audit['gradient_checks']
    assert summary['status'] == 'passed' and len(checks) == 2 and len(batches) == 2
    assert all(math.isfinite(c['student_grad_norm']) and c['student_grad_norm'] > 0 for c in checks)
    assert trainer.audit['wrapper'] == ('DetectionModel' if arm == 'C' else 'ThesisKDModel')
    if arm != 'C':
        assert all(c['losses']['kd_loss'] > 0 and math.isfinite(c['losses']['kd_loss']) for c in checks)
        assert trainer.audit['teacher_final_sha256'] == trainer.audit['teacher_initial_sha256']
        if arm == 'KD-B':
            assert all(c.get('kd_module_grad_norm', 0) > 0 for c in checks)
            assert summary['kd_modules']['parameters'] > 0
        if arm == 'KD-A-LD':
            assert all(c['losses']['kd_ld'] > 0 for c in checks)
    assert trainer.audit['frozen_bn_verified'] is True
    # checkpoint save/reload equality and compactness
    reloaded = YOLO(str(work / 'student.pt')).model.float()
    assert state_hash(reloaded) == summary['student']['state_sha256']
    assert summary['student']['shapes_preserved'] and not (trainer.wdir / 'last.pt').exists()
    ckpt = torch.load(work / 'student.pt', map_location='cpu', weights_only=False)
    assert ckpt['ema'] is None and 'optimizer' not in ckpt
    assert not any(k.startswith(('teacher_model', 'projector')) for k in reloaded.state_dict())
    RUNS[(student, arm)] = [b['sha256'] for b in batches]


def test_arm_matching(env):
    for student in ('yolo26n', 'yolo11n'):
        lists = [RUNS[(s, a)] for s, a in ARMS if s == student and (s, a) in RUNS]
        assert len(lists) >= 3 and all(x == lists[0] for x in lists)


# ---------------------------------------------------------------- 4. KD loss sanity and MGD verification
def test_dhkd_zero_gradient_for_identical_teacher(env):
    import torch
    from ultralytics.nn.tasks import load_checkpoint
    from p2_kd import ThesisKDModel, install_kd
    from p2_train import _gate_batches, hyp_namespace, kd_config, train_overrides
    from ultralytics.data.utils import check_det_dataset
    cfg, protocol = env['cfg'], env['protocol']
    overrides = train_overrides(cfg, protocol, 'yolo26n', 'KD-A', 42, 1e-4, 1, env['root'] / 'unused')
    hyp = hyp_namespace(overrides)
    index, _ = p2_data.load_index(cfg)
    batch = _gate_batches(cfg, protocol, index, hyp, check_det_dataset(overrides['data']), 1, 4, 0, torch.device('cpu'))[0]
    install_kd(kd_config(protocol, 'KD-A', 42))
    student = load_checkpoint(cfg['weights']['yolo26n'])[0].float()
    student.args = hyp
    for name, p in student.named_parameters():
        p.requires_grad_('.dfl' not in name)
    model = ThesisKDModel(cfg['weights']['yolo26n'], student)
    model.train()
    for m in model.student_model.modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            m.eval()  # identical BN behaviour to the eval-mode teacher
    loss, items = model.loss(batch)
    params = [p for n, p in model.student_model.named_parameters() if '.dfl' not in n]
    grads = torch.autograd.grad(loss[-1], params, allow_unused=True)
    assert float(items['kd_box']) < 1e-5
    assert max(float(g.abs().max()) for g in grads if g is not None) < 1e-5


def test_mgd_verified_configuration(env):
    import torch
    from ultralytics.nn.tasks import load_checkpoint
    from p2_kd import ThesisKDModel, install_kd
    from p2_train import hyp_namespace, kd_config, train_overrides
    protocol, cfg = env['protocol'], env['cfg']
    spec = protocol['arms']['KD-B']['kd']
    assert spec['alpha'] == 2e-05 and spec['lambda_mask'] == 0.65 and spec['taps'] == [16, 19, 22]
    install_kd(kd_config(protocol, 'KD-B', 42))
    student = load_checkpoint(cfg['weights']['yolo26n'])[0].float()
    student.args = hyp_namespace(train_overrides(cfg, protocol, 'yolo26n', 'KD-B', 42, 1e-4, 1, env['root'] / 'unused'))
    model = ThesisKDModel(cfg['weights']['yolo26s'], student)
    assert model.kd_dims == [(64, 128), (128, 256), (256, 512)]  # YOLO26n -> YOLO26s neck widths
    for level, (cs, ct) in zip(model.projector, model.kd_dims):
        a, g = level['align'], level['generation']
        assert (a.in_channels, a.out_channels, a.kernel_size) == (cs, ct, (1, 1))
        assert [type(m).__name__ for m in g] == ['Conv2d', 'ReLU', 'Conv2d']
        assert g[0].kernel_size == (3, 3) and g[0].padding == (1, 1) and g[2].out_channels == ct
    gen = torch.Generator().manual_seed(0)
    noise = torch.rand((64, 1, 40, 40), generator=gen)
    masked = float((torch.where(noise > 1 - spec['lambda_mask'], 0.0, 1.0) == 0).float().mean())
    assert abs(masked - 0.65) < 0.01


# ---------------------------------------------------------------- 5. export and plan mode
def test_export_tiny_model(env):
    import numpy as np
    import onnx
    import onnxruntime as ort
    from p2_eval import export
    work = env['root'] / 'export-tiny'
    work.mkdir()
    student = env['root'] / 'arms' / 'yolo26n-KD-B' / 'student.pt'
    value = export(env['cfg'], env['protocol'], 'yolo26n', student, work)
    graph = onnx.load(value['graph'])
    assert graph.opset_import[0].version == 18
    assert [d.dim_value for d in graph.graph.input[0].type.tensor_type.shape.dim] == [1, 3, 64, 64]
    session = ort.InferenceSession(value['graph'], providers=['CPUExecutionProvider'])
    out = session.run(None, {session.get_inputs()[0].name: np.zeros((1, 3, 64, 64), np.float32)})
    assert out[0].shape[0] == 1 and out[0].shape[-1] == 6 and np.isfinite(out[0]).all()
    assert (work / 'simplification.json').exists()


def test_plan_mode_lists_stages():
    result = subprocess.run([sys.executable, str(HERE / 'p2_train.py'), '--settings', str(HERE / 'settings.json'),
                             '--mode', 'plan', '--verbose'], capture_output=True, text=True, check=True)
    lines = result.stdout.splitlines()
    assert lines[0] == 'preflight [preflight] 6 stages'
    for expected in ('  - kd-gates.yolo26n', '  - matched-profile.yolo11n', '  - decide', '  - accuracy-o2o-native-4',
                     'yolo26n-kdb-s43 [train] 5 stages', 'yolo11n-kdald-s42 [train] 4 stages (optional)'):
        assert expected in lines
    probe = subprocess.run([sys.executable, '-c', 'import sys; sys.path.insert(0, %r); import p2_train, p2_data; '
                            'print("torch" in sys.modules, "numpy" in sys.modules)' % str(HERE)],
                           capture_output=True, text=True, check=True)
    assert probe.stdout.strip() == 'False False'  # login-node safe


# ---------------------------------------------------------------- 6. stage runner end to end (fresh process per stage)
def _run(env, *cases):
    command = [sys.executable, str(HERE / 'p2_train.py'), '--settings', str(env['settings']), '--mode', 'all']
    for c in cases:
        command += ['--case', c]
    return subprocess.run(command, capture_output=True, text=True, env=dict(os.environ))


def _summary(env, case):
    return json.loads((Path(env['cfg']['study_root']) / 'results' / case / 'summary.json').read_text())


def test_stage_runner_end_to_end(env):
    result = _run(env, 'preflight', 'qualify-yolo26n', 'u-yolo26n', 'yolo26n-c-s42', 'yolo26n-kdb-s42')
    report = result.stdout[-4000:] + result.stderr[-4000:]
    for case in ('preflight', 'qualify-yolo26n', 'u-yolo26n', 'yolo26n-c-s42', 'yolo26n-kdb-s42'):
        assert (Path(env['cfg']['study_root']) / 'results' / case / 'summary.json').exists(), report
        s = _summary(env, case)
        assert s['status'] == 'passed', (case, [r for r in s['stages'] if r['status'] != 'passed'], report)
    root = Path(env['cfg']['study_root']) / 'results'
    gates = json.loads((root / 'preflight/completed/kd-gates.yolo26n.json').read_text())
    assert gates['arms']['KD-B']['alpha_verified'] == 2e-05 and 'alpha_used' in gates['arms']['KD-B']
    profile = json.loads((root / 'preflight/completed/matched-profile.yolo26n.json').read_text())
    assert all(profile['arm_matching'].values())
    decide = json.loads((root / 'qualify-yolo26n/completed/decide.json').read_text())
    assert decide['recipe']['lr0'] in (1e-4, 1e-5) and isinstance(decide['recipe']['freeze_bn'], bool)
    c = json.loads((root / 'yolo26n-c-s42/completed/train.json').read_text())
    k = json.loads((root / 'yolo26n-kdb-s42/completed/train.json').read_text())
    assert c['train']['batch_hash_list_sha256'] == k['train']['batch_hash_list_sha256']  # matched arms
    assert (c['lr0'], c['freeze_bn']) == (decide['recipe']['lr0'], decide['recipe']['freeze_bn'])
    assert k['kd_config']['alpha'] == gates['arms']['KD-B']['alpha_used']
    for case in ('u-yolo26n', 'yolo26n-c-s42'):
        assert (root / case / 'completed' / 'accuracy-o2o-native-4.json').exists()
    # completed stages are not re-run (receipt reused, no new attempt directory)
    again = _run(env, 'yolo26n-c-s42')
    assert again.returncode == 0 and 'PASS yolo26n-c-s42 train' in again.stdout
    assert len(list((root / 'yolo26n-c-s42' / 'attempts' / 'train').iterdir())) == 1
    assert (root / 'study-summary.md').exists() and (root / 'p2a-comparison.json').exists()


def test_prune_smoke_stage(env):
    overlay = Path(env['cfg']['pruning_overlay'])
    if not (overlay / 'site' / 'torch_pruning').is_dir():
        pytest.skip('P2_TEST_OVERLAY with torch_pruning 1.6.1 not provided')
    result = _run(env, 'prune-smoke')
    assert (Path(env['cfg']['study_root']) / 'results' / 'prune-smoke' / 'summary.json').exists(), result.stdout[-3000:] + result.stderr[-3000:]
    s = _summary(env, 'prune-smoke')
    assert s['status'] == 'passed', result.stdout[-3000:] + result.stderr[-3000:]
