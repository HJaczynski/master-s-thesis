"""Local CPU tests for p2b_pruning_20261024 (and the P2b -> p2_eval_cpu_20261024 receipt interface).

Run (uv venv with torch 2.13 CPU, ultralytics 8.4.152, onnx/onnxruntime, Torch-Pruning 1.6.1 and OpenVINO 2026.4.1
on PYTHONPATH, e.g. a --target overlay):
  P2B_TEST_WEIGHTS=<dir with yolo26n.pt yolo11n.pt yolo26s.pt ssdlite320.pth> P2B_TEST_OVERLAY=<dir with site/> \
      python -m pytest -q test_p2b.py
Synthetic COCO-format data come from p2_training_20261023/test_p2.py (imported, unchanged). Weights fall back to
random initialisation if the directory is absent. Tiny resolutions (YOLO 64 px; SSDLite keeps its fixed 320 px).
Local-only substitutions (declared): OpenVINO 'f32' instead of 'bf16' (no AMX-BF16 on the test CPU), latency gate
ratio relaxed (timing noise on 4 images), Windows-only ThreadPool/resource shims (test_p2.install_shim + below).
"""
from __future__ import annotations
import copy
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import pytest

HERE = Path(__file__).resolve().parent
RUNTIME = HERE.parent
sys.path.insert(0, str(HERE))
import p2b_common as C  # noqa: E402  (puts P2a, small_detectors, cpu_runtimes on sys.path)
sys.path.insert(0, str(C.P2A))
import test_p2 as T  # noqa: E402  (P2a synthetic dataset/protocol fixtures, reused by import)
import p2_data  # noqa: E402
from p2b_common import read, write  # noqa: E402

EVAL = RUNTIME / 'p2_eval_cpu_20261024'
RESOURCE_SHIM = """
# Test-only (Windows): cpu_study.stage_timing imports the Unix-only `resource` module for peak RSS.
import types
RUSAGE_SELF = 0
def getrusage(who):
    return types.SimpleNamespace(ru_maxrss=0)
"""


# ---------------------------------------------------------------- fixtures
def _weights(root):
    source = Path(os.environ.get('P2B_TEST_WEIGHTS', ''))
    out = {}
    for name in ('yolo26n', 'yolo11n', 'yolo26s'):
        if (source / f'{name}.pt').is_file():
            out[name] = str(source / f'{name}.pt')
        else:
            import torch
            from ultralytics.nn.tasks import DetectionModel
            path = root / f'{name}-random.pt'
            torch.manual_seed(0)
            torch.save({'model': DetectionModel(f'{name}.yaml', nc=80, verbose=False), 'train_args': {}}, path)
            out[name] = str(path)
    if (source / 'ssdlite320.pth').is_file():
        out['ssdlite320'] = str(source / 'ssdlite320.pth')
    else:
        import torch
        from models import ssdlite
        torch.manual_seed(0)
        path = root / 'ssdlite320-random.pth'
        torch.save(ssdlite().state_dict(), path)
        out['ssdlite320'] = str(path)
    return out


def make_p2b_protocol(root):
    p = copy.deepcopy(read(HERE / 'protocol.json'))
    p['data']['holdout'].update(count=4)
    for net in ('yolo26n', 'yolo11n'):
        p['networks'][net]['size'] = 64
    pz = p['pruning']
    pz.update(importance_batches=2, importance_batch=2, bisection_iterations=8)
    pz['bn_recalibration'].update(batches=2, batch=2)
    pz['latency'].update(hint='f32', images=4, rounds=1, warmup=1, max_ratio_for_recovery=10.0)
    for net in ('yolo26n', 'ssdlite'):
        q = p['recovery']['qualification'][net]
        q.update(epochs=1, grid=[q['grid'][0], q['grid'][3]])
    p['ssd'].update(batch=2, workers=0, epochs=1)
    p['evaluation'].update(threads=2)
    p['training_threads'] = 2
    p['slurm']['min_cpus'] = 1
    for case in p['cases']:
        if case['kind'] == 'resolution':
            case['size'] = 96 if case['size'] == 512 else 80
    path = root / 'p2b-protocol-test.json'
    write(path, p)
    return path, p


@pytest.fixture(scope='session')
def env():
    import tempfile
    import uuid
    import torch
    import ultralytics
    import importlib.metadata as md
    root = Path(os.environ.get('P2_TEST_ROOT') or tempfile.gettempdir()) / f'p2b-test-{uuid.uuid4().hex[:8]}'
    root.mkdir(parents=True)
    shim = T.install_shim(root)
    if os.name == 'nt':
        (root / 'shim' / 'resource.py').write_text(RESOURCE_SHIM, encoding='utf-8')
        sys.path.insert(0, str(root / 'shim'))
    overlay = Path(os.environ.get('P2B_TEST_OVERLAY', ''))
    if not (overlay / 'site' / 'torch_pruning').is_dir():
        pytest.skip('P2B_TEST_OVERLAY with site/torch_pruning (1.6.1) and openvino is required')
    os.environ['PYTHONPATH'] = str(overlay / 'site') + os.pathsep + os.environ.get('PYTHONPATH', '')
    data, _ = T.make_dataset(root)
    p2a_path, p2a = T.make_test_protocol(root)
    cfg_p2a = {'study_root': str(root / 'p2a'), 'label_index_dir': str(root / 'p2a' / 'p2-data'), 'data': str(data),
               'calibration_manifest': str(root / 'calibration-500.json'), 'protocol': str(p2a_path)}
    p2_data.build(cfg_p2a)
    # Test fixture standing in for the frozen P2a J05 receipt (lr0 1e-5, frozen BN, as on Eden).
    write(root / 'p2a' / 'results' / 'qualify-yolo26n' / 'completed' / 'decide.json',
          {'status': 'passed', 'outputs': {}, 'recipe': {'lr0': 1e-05, 'freeze_bn': True}, 'note': 'local test fixture'})
    protocol_path, protocol = make_p2b_protocol(root)
    cfg = {'study_root': str(root / 'p2b'), 'p2a_study_root': str(root / 'p2a'), 'label_index_dir': cfg_p2a['label_index_dir'],
           'data': str(data), 'calibration_manifest': cfg_p2a['calibration_manifest'], 'protocol': str(protocol_path),
           'p2a_protocol': str(p2a_path), 'pruning_overlay': str(overlay), 'weights': _weights(root), 'device': 'cpu',
           'local_test': True,
           'expected_packages': {'torch': md.version('torch'), 'ultralytics': md.version('ultralytics'),
                                 'torch-pruning': '1.6.1', 'openvino': md.version('openvino')}}
    settings = root / 'settings-test.json'
    write(settings, cfg)
    os.environ.setdefault('SLURM_JOB_ID', 'local-test')
    os.environ.setdefault('SLURM_CPUS_PER_TASK', '4')
    return {'root': root, 'cfg': cfg, 'settings': settings, 'protocol': protocol, 'p2a': p2a, 'shim': shim}


def _yolo(env, name='yolo26n'):
    import p2b_yolo as Y
    model, ckpt = Y.load_model(env['cfg']['weights'][name])
    return model, ckpt


def _yolo_batch(env, n=2, seed=0, augment=True):
    import torch
    import p2b_yolo as Y
    index, _ = p2_data.load_index(env['cfg'])
    names = Y.sample_names(index, env['cfg'], 2 * n, seed)
    return Y.batches(env['cfg'], env['p2a'], index, names, 2, n, seed, augment, torch.device('cpu'))


# ---------------------------------------------------------------- 1. conversion and grouping
@pytest.mark.parametrize('name', ['yolo26n', 'yolo11n'])
def test_conversion_and_groups(env, name):
    from copy import deepcopy
    import p2b_prune as P
    model, _ = _yolo(env, name)
    original = deepcopy(model)
    converted = P.convert_c2f_to_v2(model)
    assert len(converted) == 8 and not any('C2f' == type(m).__name__ or 'C3k2' == type(m).__name__ for m in model.modules())
    gate = P.conversion_gate(original, model, 64, 'cpu', 1e-5)
    assert gate['max_abs_difference'] <= 1e-5
    graph = P.build_graph(model, 64, 'cpu')
    specs, skipped = P.enumerate_groups(model, graph)
    net = env['protocol']['networks'][name]
    assert {s for sp in specs for s in sp.stages} == set(net['sensitivity_stages'])
    protected, reasons = P.protection(model)
    pids = {id(m) for m in protected}
    names = {n: m for n, m in model.named_modules()}
    for sp in specs:
        assert not any(id(names[n]) in pids for n in sp.out_members), sp.root
    assert any(k.startswith('model.10') for k in reasons) and 'model.0' in reasons
    assert not any(p.requires_grad for p in original.parameters())  # checkpoint flags untouched by tracing


# ---------------------------------------------------------------- 2. sensitivity / levels / masked equivalence
PRUNED = {}


def test_taylor_levels_and_masked_equivalence(env):
    import torch
    import p2b_prune as P
    import p2b_yolo as Y
    model, ckpt = _yolo(env)
    P.convert_c2f_to_v2(model)
    model.args = Y.hyp(env['cfg'], env['p2a'])
    Y.trainable(model)
    acc = P.accumulate_taylor(model, Y.loss_fn, _yolo_batch(env))
    assert math.isfinite(acc['loss_sum']) and acc['batches'] == 2
    graph = P.build_graph(model, 128, 'cpu')
    specs, _ = P.enumerate_groups(model, graph)
    taylor = P.group_importance(model, graph, specs, 'taylor')
    assert all(torch.isfinite(v).all() and len(v) == s.channels for s, v in zip(specs, taylor.values()))
    caps = {'model.2': 0.1, 'model.4': 0.1}
    previous = None
    for level, target in (('P25', .25), ('P40', .40), ('P55', .55)):
        plan, info = P.plan_for_mac_target_relaxed(model, specs, taylor, target, caps, 0.5, 16, 128, 'cpu', iterations=8)
        assert info['reachable'] and info['achieved_reduction'] >= target
        assert info['relaxed'] == (level == 'P55')  # 49.5% is the maximum at caps 0.1/0.5 (see protocol cap_relaxation)
        caps_used = info['caps_used']
        rows, _ = P.plan_summary(specs, plan, caps_used, info['non_sensitive_cap_used'])
        assert all(r['removed_fraction'] <= r['cap'] + 1e-9 for r in rows)
        assert all(r['removed_fraction'] <= 0.1 + 1e-9 for r in rows if set(r['stages']) & {'model.2', 'model.4'})
        assert all(r['kept'] % 16 == 0 or r['removed'] == 0 for r in rows)
        assert previous is None or info['macs'] < previous
        previous = info['macs']
        pruned, eq = P.masked_equivalence(model, plan, 128, 'cpu', 1e-4)
        assert eq['max_abs_difference'] <= 1e-4
        y = P.final_outputs(pruned, P.example_input('yolo', 64, 'cpu'))
        assert [tuple(t.shape)[1:] for t in y] == [(84, 84), (4, 84), (80, 84), (4, 84), (80, 84)]  # both head branches
        PRUNED[level] = (pruned, ckpt)
    # sensitivity mode: 25% of every group touching one stage, other stages untouched
    plan = P.allocate(specs, taylor, None, {}, 1.0, 16, only_stages=['model.8'], fixed_ratio=0.25)
    assert plan and all('model.8' in next(s for s in specs if s.root == r).stages for r in plan)


def test_bn_recalibration(env):
    import torch
    import p2b_prune as P
    import p2b_yolo as Y
    pruned, _ = PRUNED['P40']
    before = P.bn_state(pruned)
    momenta = [m.momentum for m in pruned.modules() if isinstance(m, P.BN)]
    out = P.bn_recalibrate(pruned, _yolo_batch(env, 2, 1, augment=False), Y.forward_fn)
    after = P.bn_state(pruned)
    assert out['batches'] == 2 and any(not torch.equal(before[k][0], after[k][0]) for k in before)
    assert momenta == [m.momentum for m in pruned.modules() if isinstance(m, P.BN)] and not pruned.training


def test_pruned_export_contract(env):
    import numpy as np
    from PIL import Image
    import p2b_yolo as Y
    from p2_eval import export
    from models import ort_session, preprocess, prediction_rows
    pruned, ckpt = PRUNED['P40']
    work = env['root'] / 'export-p40'
    work.mkdir()
    saved = Y.save_checkpoint(pruned, env['root'] / 'p40-export-source.pt', ckpt, {'test': True})
    value = export(env['cfg'], {'evaluation': dict(env['protocol']['evaluation'], size=640)}, 'yolo26n', Path(saved['path']), work)
    session = ort_session(value['graph'], 2)
    image = Image.fromarray((np.random.default_rng(0).random((480, 640, 3)) * 255).astype('uint8'))
    out = session.run(None, {session.get_inputs()[0].name: preprocess(image, 'yolo26n', 640)})
    assert np.asarray(out[0]).ndim == 3 and np.asarray(out[0]).shape[0] == 1 and np.asarray(out[0]).shape[2] == 6
    prediction_rows(out, 'yolo26n', 640, image, 1, list(range(1, 91)))  # frozen row contract accepts the graph
    assert value['checkpoint_parameters'] == saved['parameters'] < 2_572_280


# ---------------------------------------------------------------- 3. recovery and KD-A
def _pruned_checkpoint(env):
    import p2b_yolo as Y
    path = env['root'] / 'p40-recal.pt'
    if not path.exists():
        pruned, ckpt = PRUNED['P40']
        Y.save_checkpoint(pruned, path, ckpt, {'test': True})
    return path


def test_recovery_steps_matched_to_dense(env):
    import p2b_yolo as Y
    from p2_trainer import state_hash
    cfg, p2a = env['cfg'], env['p2a']
    index, _ = p2_data.load_index(cfg)
    runs = {}
    for name, ckpt in (('dense', cfg['weights']['yolo26n']), ('pruned', _pruned_checkpoint(env))):
        work = env['root'] / 'recovery' / name
        summary, trainer, batches = Y.run_recovery(cfg, p2a, checkpoint=ckpt, seed=42, lr0=1e-4, freeze_bn=True, epochs=1,
                                                   work=work, index=index, max_steps=2, meta={'test': name})
        checks = trainer.audit['gradient_checks']
        assert summary['status'] == 'passed' and len(checks) == 2
        assert all(math.isfinite(c['student_grad_norm']) and c['student_grad_norm'] > 0 for c in checks)
        assert summary['student']['shapes_preserved'] and trainer.audit['frozen_bn_verified']
        assert type(trainer).__name__ == 'PrunedMatchedTrainer' and trainer.preserve_graph
        runs[name] = ([b['sha256'] for b in batches], summary['student']['parameters'])
    assert runs['dense'][0] == runs['pruned'][0]  # matched batches: pruning changes nothing in the data path
    assert runs['pruned'][1] < runs['dense'][1]
    reloaded, _ = Y.load_model(env['root'] / 'recovery' / 'pruned' / 'student.pt')
    assert state_hash(reloaded)


def test_kd_a_dense_teacher(env):
    import p2b_yolo as Y
    cfg, p2a = env['cfg'], env['p2a']
    index, _ = p2_data.load_index(cfg)
    work = env['root'] / 'recovery' / 'kd'
    summary, trainer, _ = Y.run_recovery(cfg, p2a, checkpoint=_pruned_checkpoint(env), seed=42, lr0=1e-4, freeze_bn=True,
                                         epochs=1, work=work, index=index, kd_cfg=Y.kd_a_config(p2a, 42),
                                         teacher=cfg['weights']['yolo26n'], max_steps=2, meta={'test': 'kd'})
    checks = trainer.audit['gradient_checks']
    assert trainer.audit['wrapper'] == 'ThesisKDModel' and trainer.audit['kd_config']['method'] == 'dhkd'
    assert all(c['losses']['kd_loss'] > 0 and math.isfinite(c['losses']['kd_loss']) for c in checks)
    assert trainer.audit['teacher_final_sha256'] == trainer.audit['teacher_initial_sha256']
    assert summary['student']['shapes_preserved']


# ---------------------------------------------------------------- 4. SSDLite
def test_ssdlite_prune_export_train(env):
    import numpy as np
    import torch
    from PIL import Image
    import p2b_prune as P
    import p2b_ssd as D
    from models import ort_session, preprocess, prediction_rows
    cfg = env['cfg']
    index, _ = p2_data.load_index(cfg)
    annotations = read(Path(cfg['data']) / 'annotations/training.json')
    dense = D.load_dense(cfg['weights']['ssdlite320'])
    graph = P.build_graph(dense, 320, 'cpu')
    specs, _ = P.enumerate_groups(dense, graph)
    net = env['protocol']['networks']['ssdlite']
    assert {s for sp in specs for s in sp.stages} == set(net['sensitivity_stages']) | set(net['sensitivity_excluded'])
    batches = D.importance_batches(cfg, index, annotations, 320, 1, 2, 0, 'cpu')
    for p in dense.parameters():
        p.requires_grad_(True)
    P.accumulate_taylor(dense, D.ssd_loss_fn, batches)
    taylor = P.group_importance(dense, graph, specs, 'taylor')
    plan, info = P.plan_for_mac_target(dense, specs, taylor, 0.40, {}, 0.5, 16, 320, 'cpu', iterations=6)
    assert info['reachable'] and info['achieved_reduction'] >= 0.40
    pruned, eq = P.masked_equivalence(dense, plan, 320, 'cpu', 1e-4)
    assert eq['max_abs_difference'] <= 1e-4
    P.bn_recalibrate(pruned, D.recal_batches(cfg, index, annotations, 320, 1, 2, 0, 'cpu'), D.ssd_forward_fn)
    work = env['root'] / 'ssd'
    work.mkdir()
    value = D.export_ssd(pruned, work, 320)
    session = ort_session(value['graph'], 2)
    image = Image.fromarray((np.random.default_rng(1).random((300, 400, 3)) * 255).astype('uint8'))
    out = session.run(None, {session.get_inputs()[0].name: preprocess(image, 'ssdlite320', 320)})
    prediction_rows(out, 'ssdlite320', 320, image, 1, sorted(T.COCO_IDS))
    assert value['checkpoint_parameters'] < sum(p.numel() for p in D.load_dense(cfg['weights']['ssdlite320']).parameters())
    targets = D.coco_targets(annotations)
    records = D.pool_records(cfg, index, False)
    recipe = dict(env['protocol']['ssd'], size=320)
    hashes = {}
    for name, model in (('dense', D.load_dense(cfg['weights']['ssdlite320'])), ('pruned', pruned)):
        trained, summary = D.train(cfg, model=model, records=records, targets=targets, recipe=recipe, lr0=1e-3,
                                   freeze_bn=True, epochs=1, seed=42, work=work / name, device='cpu', max_steps=2)
        assert summary['steps'] == 2 and summary['frozen_bn_verified']
        hashes[name] = summary['batch_hash_list_sha256']
        saved = D.save_model(trained, work / name / 'student.pt', {'test': True})
        assert D.state_hash(D.load_any(saved['path'])) == saved['state_sha256']
    assert hashes['dense'] == hashes['pruned']  # matched SSDLite control and recovery batches


# ---------------------------------------------------------------- 5. plan modes (login-node safe)
def test_plan_modes():
    r = subprocess.run([sys.executable, str(HERE / 'p2b_run.py'), '--settings', str(HERE / 'settings.json'), '--mode', 'plan',
                        '--verbose'], capture_output=True, text=True, check=True)
    lines = r.stdout.splitlines()
    assert lines[0] == 'prep [prep] 2 stages J17a'
    for expected in ('sens-yolo26n [sensitivity] 20 stages J18', '  - stage.model.4', '  - caps', '  - level.P55',
                     '  - latency', '  - gate', 'rqual-yolo26n [rqual] 13 stages J19b', '  - accuracy-o2o-native-4',
                     'rec-ssdlite-p40-s43 [recover] 5 stages S5', 'reckd-yolo26n-p40-yolo26s-s43 [recover-kd] 6 stages (optional) opt (second teacher)'):
        assert expected in lines, expected
    r = subprocess.run([sys.executable, str(EVAL / 'p2_eval_cpu.py'), '--settings', str(EVAL / 'settings.json'), '--mode', 'plan'],
                       capture_output=True, text=True, check=True)
    out = r.stdout.splitlines()
    assert out[0].startswith('p2-eval-cpu-20261024: 28 stages per case')
    assert any(l.startswith('rec-yolo26n-p40-s42 [yolo26n/Rec(P40)] (unresolved) p2b:rec-yolo26n-p40-s42') for l in out)
    probe = subprocess.run([sys.executable, '-c', 'import sys; sys.path[:0]=[%r, %r]; import p2b_run, p2b_common, p2_eval_cpu; '
                            'print("torch" in sys.modules, "numpy" in sys.modules)' % (str(HERE), str(EVAL))],
                           capture_output=True, text=True, check=True)
    assert probe.stdout.strip() == 'False False'


# ---------------------------------------------------------------- 6. end-to-end stage runner (fresh process per stage)
E2E = ['prep', 'sens-yolo26n', 'prune-yolo26n', 'dense-v2-yolo26n', 'rqual-yolo26n', 'res-yolo26n-512',
       'rec-yolo26n-p40-s42', 'reckd-yolo26n-p40-dense-s42']


def _run(env, *cases):
    command = [sys.executable, str(HERE / 'p2b_run.py'), '--settings', str(env['settings']), '--mode', 'all']
    for c in cases:
        command += ['--case', c]
    return subprocess.run(command, capture_output=True, text=True, env=dict(os.environ))


def test_stage_runner_end_to_end(env):
    result = _run(env, *E2E)
    report = result.stdout[-5000:] + result.stderr[-3000:]
    root = Path(env['cfg']['study_root']) / 'results'
    for case in E2E:
        assert (root / case / 'summary.json').exists(), report
        s = read(root / case / 'summary.json')
        assert s['status'] == 'passed', (case, [r for r in s['stages'] if r['status'] != 'passed'], report)
    conv = read(root / 'sens-yolo26n/completed/convert.json')
    assert conv['conversion_gate']['max_abs_difference'] <= 1e-5 and conv['groups'] > 50
    caps = read(root / 'sens-yolo26n/completed/caps.json')
    assert set(caps['caps']) == set(env['protocol']['networks']['yolo26n']['sensitivity_stages'])
    gate = read(root / 'prune-yolo26n/completed/gate.json')
    macs = [r['macs'] for r in gate['table']]
    assert macs == sorted(macs, reverse=True) and all(r['achieved_mac_reduction'] >= t for r, t in zip(gate['table'], (.25, .40, .55)))
    decide = read(root / 'rqual-yolo26n/completed/decide.json')
    assert decide['chosen'] in [g['id'] for g in env['protocol']['recovery']['qualification']['yolo26n']['grid']]
    rec = read(root / 'rec-yolo26n-p40-s42/completed/train.json')
    kd = read(root / 'reckd-yolo26n-p40-dense-s42/completed/train.json')
    assert rec['train']['batch_hash_list_sha256'] == kd['train']['batch_hash_list_sha256']  # matched Rec vs Rec+KD
    assert (rec['lr0'], rec['freeze_bn']) == (decide['recipe']['lr0'], decide['recipe']['freeze_bn'])
    assert kd['kd_config']['method'] == 'dhkd' and kd['teacher'] == env['cfg']['weights']['yolo26n']
    level = read(root / 'prune-yolo26n/completed/level.P40.json')
    assert rec['start_sha256'] == level['checkpoint_record']['sha256']
    exp = read(root / 'rec-yolo26n-p40-s42/completed/export.json')
    assert exp['params'] == level['params'] and exp['contract_check']['output_shapes'][0][-1] == 6
    assert (root / 'rec-yolo26n-p40-s42/completed/accuracy-onnx-4.json').exists()
    assert read(root / 'res-yolo26n-512/completed/export.json')['size'] == 96
    again = _run(env, 'rec-yolo26n-p40-s42')
    assert again.returncode == 0 and len(list((root / 'rec-yolo26n-p40-s42' / 'attempts' / 'train').iterdir())) == 1
    assert (root / 'study-summary.md').exists() and read(root / 'p2b-curve.json')['rows']


# ---------------------------------------------------------------- 7. CPU evaluation study on the P2b receipts
def test_cpu_eval_end_to_end(env):
    root = env['root']
    p = read(EVAL / 'protocol.json')
    p['arms']['ov-bf16']['precision_hint'] = 'f32'  # local CPU has no AMX-BF16; stud-3 runs bf16
    p.update(timing_rounds=1, timing_images=4, warmup=1, timing_passes=1,
             data_counts={'training': T.N_TRAIN, 'development': T.N_DEV, 'calibration': T.N_CAL})
    write(root / 'eval-protocol-test.json', p)
    spec = {'cases': [
        {'id': 'dense-v2-yolo26n', 'study': 'p2b', 'source_case': 'dense-v2-yolo26n', 'source_accuracy': 'accuracy-onnx-4',
         'model': 'yolo26n', 'size': 64, 'group': 'yolo26n', 'role': 'dense-v2', 'control': None},
        {'id': 'rec-yolo26n-p40-s42', 'study': 'p2b', 'source_case': 'rec-yolo26n-p40-s42', 'source_accuracy': 'accuracy-onnx-4',
         'model': 'yolo26n', 'size': 64, 'group': 'yolo26n', 'role': 'Rec(P40)', 'control': 'dense-v2-yolo26n'},
        {'id': 'rec-yolo26n-p25-s42', 'study': 'p2b', 'source_case': 'rec-yolo26n-p25-s42', 'source_accuracy': 'accuracy-onnx-4',
         'model': 'yolo26n', 'size': 64, 'group': 'yolo26n', 'role': 'Rec(P25)', 'control': 'dense-v2-yolo26n'}]}
    write(root / 'eval-spec.json', spec)
    import ultralytics
    import onnxruntime
    import importlib.metadata as md
    cfg = {'study_root': str(root / 'eval'), 'source_roots': {'p2b': env['cfg']['study_root'], 'p2a': str(root / 'p2a'), 'sd': str(root / 'sd')},
           'data': env['cfg']['data'], 'calibration_manifest': env['cfg']['calibration_manifest'],
           'protocol': str(root / 'eval-protocol-test.json'),
           'expected_packages': {'ultralytics': md.version('ultralytics'), 'onnxruntime': md.version('onnxruntime'),
                                 'openvino': md.version('openvino')}}
    settings = root / 'eval-settings.json'
    write(settings, cfg)
    base = [sys.executable, str(EVAL / 'p2_eval_cpu.py'), '--settings', str(settings)]
    r = subprocess.run(base + ['--mode', 'resolve', '--spec', str(root / 'eval-spec.json')], capture_output=True, text=True)
    assert r.returncode != 0 and 'missing' in (r.stdout + r.stderr)  # rec-yolo26n-p25-s42 was not trained here
    r = subprocess.run(base + ['--mode', 'resolve', '--allow-missing', '--spec', str(root / 'eval-spec.json')], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    cases = read(root / 'eval' / 'cases.json')
    assert [c['id'] for c in cases['cases']] == ['dense-v2-yolo26n', 'rec-yolo26n-p40-s42'] and len(cases['missing']) == 1
    env_vars = dict(os.environ, CUDA_VISIBLE_DEVICES='')
    r = subprocess.run(base + ['--mode', 'all'], capture_output=True, text=True, env=env_vars)
    out = root / 'eval' / 'results'
    for cid in ('dense-v2-yolo26n', 'rec-yolo26n-p40-s42'):
        s = read(out / cid / 'summary.json')
        assert s['status'] == 'passed', (cid, [x for x in s['results'] if x['status'] != 'passed'], r.stdout[-3000:], r.stderr[-2000:])
        acc = read(out / cid / 'completed' / 'accuracy.ort-fp32.4.json')
        assert 'accuracy-onnx-4' in acc['reproduction_gate']
    import csv
    rows = list(csv.DictReader((out / 'accuracy-latency.csv').open(encoding='utf-8')))
    assert len(rows) == 8 and all(x['status'] == 'passed' for x in rows)
    rec = [x for x in rows if x['case'] == 'rec-yolo26n-p40-s42']
    assert all(x['latency_ratio_vs_control'] not in ('', None) for x in rec)
    stats = {cid: read(out / cid / 'completed' / 'graph-stats.json')['onnx_macs'] for cid in ('dense-v2-yolo26n', 'rec-yolo26n-p40-s42')}
    assert 0 < stats['rec-yolo26n-p40-s42'] < stats['dense-v2-yolo26n']
    assert (out / 'study-summary.md').exists() and (out / 'accuracy-latency.json').exists()
