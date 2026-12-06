"""Local CPU tests for p2c_pruning_small_20261026 (plumbing evidence only; no AP or latency number is meaningful).

Run with the read-only p2-local uv venv (torch 2.13.0+cpu, ultralytics 8.4.152, onnx 1.22.0, onnxruntime 1.23.2) and a
--target overlay with torch-pruning 1.6.1 + openvino 2026.4.1:
  P2C_TEST_OVERLAY=<dir with site/> P2C_TEST_WEIGHTS=<dir with yolo26n.pt yolo11n.pt [yolo26s.pt]> \
      PYTHONPATH=<overlay>/site python -m pytest -q test_p2c.py
Synthetic COCO-format data and the P2a test protocol come from p2_training_20261023/test_p2.py (imported, unchanged).
Weights not in P2C_TEST_WEIGHTS (yolo11s, yolo26m, yolo11m; yolo26s if absent) are random initialisations from the
Ultralytics YAML (no download). Local-only substitutions (declared in the README): YOLO at 64 px, 2 prune steps instead
of 4, 2 grid items instead of 5, 1-epoch runs on 12 pool images, OpenVINO 'f32' at 1 thread instead of 'bf16' at 4/1
(no AMX-BF16 here), latency gate ratio relaxed, 40 development images in the accuracy stages, Windows-only
ThreadPool/resource shims.
"""
from __future__ import annotations
import copy
import math
import os
from pathlib import Path
import subprocess
import sys

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p2c_common as C  # noqa: E402  (puts p2b, P2a, small_detectors, cpu_runtimes on sys.path)
sys.path.insert(0, str(C.BC.P2A))
import test_p2 as T  # noqa: E402  (P2a synthetic dataset/protocol fixtures, reused by import)
import p2_data  # noqa: E402
from p2c_common import read, write  # noqa: E402

RESOURCE_SHIM = """
import types
RUSAGE_SELF = 0
def getrusage(who):
    return types.SimpleNamespace(ru_maxrss=0)
"""


# ---------------------------------------------------------------- fixtures
def _weights(root):
    source = Path(os.environ.get('P2C_TEST_WEIGHTS', ''))
    out = {}
    for name in ('yolo26n', 'yolo11n', 'yolo26s', 'yolo11s', 'yolo26m', 'yolo11m'):
        if (source / f'{name}.pt').is_file():
            out[name] = str(source / f'{name}.pt')
        else:
            import torch
            from ultralytics.nn.tasks import DetectionModel
            path = root / f'{name}-random.pt'
            torch.manual_seed(0)
            torch.save({'model': DetectionModel(f'{name}.yaml', nc=80, verbose=False), 'train_args': {}}, path)
            out[name] = str(path)
    return out


def make_protocol(root):
    p = copy.deepcopy(read(HERE / 'protocol.json'))
    p['data']['holdout'].update(count=4)
    for net in p['networks'].values():
        net['size'] = 64
    p['networks']['yolo26s'].update(levels=['P10', 'P30'], optional_recovery_levels=['P10'])
    pz = p['pruning']
    pz.update(importance_batches=2, importance_batch=2, bisection_iterations=6)
    pz['bn_recalibration'].update(batches=2, batch=2)
    pz['gradual'].update(steps=2)
    pz['latency'].update(hint='f32', threads=[1], gate_threads=1, images=4, rounds=1, warmup=1, max_ratio_vs_dense_v2=10.0)
    q = p['recovery']['qualification']
    q.update(post_epochs=1, grid=[q['grid'][0], q['grid'][2]])
    p['evaluation'].update(threads=2, images=40)
    p['training_threads'] = 2
    p['slurm']['min_cpus'] = 1
    keep = {g['id'] for g in q['grid']}
    p['cases'] = [c for c in p['cases'] if c['kind'] != 'rqual-arm' or c['grid'] in keep]
    for c in p['cases']:
        if c['kind'] == 'compare':
            c['networks'] = ['yolo26s']
    path = root / 'p2c-protocol-test.json'
    write(path, p)
    return path, p


@pytest.fixture(scope='session')
def env():
    import importlib.metadata as md
    import tempfile
    import uuid
    root = Path(os.environ.get('P2_TEST_ROOT') or tempfile.gettempdir()) / f'p2c-test-{uuid.uuid4().hex[:8]}'
    root.mkdir(parents=True)
    shim = T.install_shim(root)
    if os.name == 'nt':
        (root / 'shim' / 'resource.py').write_text(RESOURCE_SHIM, encoding='utf-8')
        sys.path.insert(0, str(root / 'shim'))
    overlay = Path(os.environ.get('P2C_TEST_OVERLAY', ''))
    if not (overlay / 'site' / 'torch_pruning').is_dir():
        pytest.skip('P2C_TEST_OVERLAY with site/torch_pruning (1.6.1) and openvino is required')
    os.environ['PYTHONPATH'] = str(overlay / 'site') + os.pathsep + os.environ.get('PYTHONPATH', '')
    data, _ = T.make_dataset(root)
    p2a_path, p2a = T.make_test_protocol(root)
    cfg_p2a = {'study_root': str(root / 'p2a'), 'label_index_dir': str(root / 'p2a' / 'p2-data'), 'data': str(data),
               'calibration_manifest': str(root / 'calibration-500.json'), 'protocol': str(p2a_path)}
    p2_data.build(cfg_p2a)
    write(root / 'p2a' / 'results' / 'qualify-yolo26n' / 'completed' / 'decide.json',
          {'status': 'passed', 'outputs': {}, 'recipe': {'lr0': 1e-05, 'freeze_bn': True}, 'note': 'local test fixture'})
    protocol_path, protocol = make_protocol(root)
    cfg = {'study_root': str(root / 'p2c'), 'p2a_study_root': str(root / 'p2a'), 'label_index_dir': cfg_p2a['label_index_dir'],
           'data': str(data), 'calibration_manifest': cfg_p2a['calibration_manifest'], 'protocol': str(protocol_path),
           'p2a_protocol': str(p2a_path), 'pruning_overlay': str(overlay), 'weights': _weights(root), 'device': 'cpu',
           'local_test': True, 'stop_after_failed_case': False,
           'expected_packages': {'torch': md.version('torch'), 'ultralytics': md.version('ultralytics'),
                                 'torch-pruning': '1.6.1', 'openvino': md.version('openvino')}}
    settings = root / 'settings-test.json'
    write(settings, cfg)
    os.environ.setdefault('SLURM_JOB_ID', 'local-test')
    os.environ.setdefault('SLURM_CPUS_PER_TASK', '4')
    return {'root': root, 'cfg': cfg, 'settings': settings, 'protocol': protocol, 'p2a': p2a, 'shim': shim}


# ---------------------------------------------------------------- 1. relative sensitivity rule (pure)
def _table(drops, macs=None):
    return [{'stage': f'model.{i}', 'drop_points': d, 'mac_reduction': (macs[i] if macs else 0.02), 'noop': False}
            for i, d in enumerate(drops)]


def test_relative_caps_rule():
    rule = read(HERE / 'protocol.json')['pruning']['relative_rule']
    # P2b-like situation: 11/16 stages lose > 2 points (the absolute rule capped all of them)
    drops = [3, 5, 2.5, 30, 4, 3.5, 2.2, 5.5, 3, 1.0, 0.5, 2.5, 3.1, 0.2, 10, 0.8]
    caps, d = C.relative_caps(_table(drops), rule, 0.5)
    capped = {s: c for s, c in caps.items() if c < 0.5}
    assert sum(x > 2 for x in drops) == 12 and d['budget'] == 4
    assert capped == {'model.3': 0.1, 'model.14': 0.25}  # only the outliers vs the median (3.0) are capped
    # per-MAC normalisation: a large drop on a stage that removed many MACs is not an outlier
    macs = [0.02] * 16
    macs[3] = 0.30
    caps, _ = C.relative_caps(_table(drops, macs), rule, 0.5)
    assert caps['model.3'] == 0.5 and caps['model.14'] == 0.25
    # absolute floor: tiny drops are never capped even if they are relative outliers
    caps, _ = C.relative_caps(_table([0.01] * 15 + [0.9]), rule, 0.5)
    assert set(caps.values()) == {0.5}
    # budget: when many stages are outliers only the top 25% get reduced caps
    caps, d = C.relative_caps(_table([1.5] * 10 + [40] * 6), rule, 0.5)
    assert d['candidates'] == 6 and sum(c < 0.5 for c in caps.values()) == 4
    # noop stages are excluded from the median and keep the default cap
    t = _table([3.0] * 15 + [0.0])
    t[-1].update(noop=True, mac_reduction=None)
    caps, d = C.relative_caps(t, rule, 0.5)
    assert caps['model.15'] == 0.5 and d['median_sigma'] == pytest.approx(3.0 / 2.0)


# ---------------------------------------------------------------- 2. plan mode (login-node safe)
def test_plan_mode():
    r = subprocess.run([sys.executable, str(HERE / 'p2c_run.py'), '--settings', str(HERE / 'settings.json'), '--mode', 'plan',
                        '--verbose', '--jobs'], capture_output=True, text=True, check=True)
    lines = r.stdout.splitlines()
    assert lines[0] == 'prep [prep] 2 stages J01'
    for expected in ('sens-yolo26s [sensitivity] 20 stages J01', 'rq-yolo26s-lr1e-3-update [rqual-arm] 10 stages J03/J04',
                     'traj-yolo26s-p30 [trajectory] 10 stages J06/J07', 'traj-yolo11s-p40 [trajectory] 9 stages J08/J09',
                     'lat-yolo26s [latency] 3 stages J10', '  - ft.3', '  - step.4', '  - ablation-r16', '  - collapse',
                     'reckd-yolo26s-p40-yolo26s-s42 [recover-kd] 7 stages R (one case per job)',
                     'rec-yolo11s-p40-s42 [recover] 6 stages R (one case per job)',
                     'rec-yolo26s-p50-s42 [recover] 7 stages (optional) R (one case per job)',
                     'reckd-yolo26s-best-yolo26m-s42 [recover-kd] 7 stages (optional) O (larger teacher)',
                     'compare-final [compare] 1 stages J-F'):
        assert expected in lines, expected
    assert any(l.startswith('J10 [job_stud3.sh --time=03:00:00] after: J06, J07') for l in lines)
    probe = subprocess.run([sys.executable, '-c', 'import sys; sys.path.insert(0, %r); import p2c_run, p2c_common; '
                            'print("torch" in sys.modules, "numpy" in sys.modules)' % str(HERE)],
                           capture_output=True, text=True, check=True)
    assert probe.stdout.strip() == 'False False'


# ---------------------------------------------------------------- 3. collapse gate and selection (receipt logic)
def _receipt(root, case, stage, **value):
    write(Path(root) / 'results' / case / 'completed' / f'{stage}.json', dict(value, status='passed', outputs={}))


def test_collapse_and_select_logic():
    import tempfile
    import uuid
    import p2c_run as R
    root = Path(tempfile.gettempdir()) / f'p2c-logic-{uuid.uuid4().hex[:8]}'
    root.mkdir()
    protocol = read(HERE / 'protocol.json')
    cfg = {'study_root': str(root)}
    acc = (lambda ap, aps=0.3: {'AP': ap, 'APsmall': aps})
    _receipt(root, 'dense-v2-yolo26s', 'accuracy-native-4', accuracy=acc(0.56))
    _receipt(root, 'dense-yolo26n', 'accuracy-native-4', accuracy=acc(0.484))
    # collapse gate: -12 points fails closed, -3 points passes
    _receipt(root, 'rec-yolo26s-p40-s42', 'accuracy-native-4', accuracy=acc(0.44))
    with pytest.raises(ValueError, match='Collapse gate'):
        R.stage_collapse(cfg, protocol, C.case_by_id(protocol, 'rec-yolo26s-p40-s42'))
    _receipt(root, 'rec-yolo26s-p30-s42', 'accuracy-native-4', accuracy=acc(0.53))
    v = R.stage_collapse(cfg, protocol, C.case_by_id(protocol, 'rec-yolo26s-p30-s42'))
    assert not v['collapsed'] and v['loss_points_vs_dense_v2'] == pytest.approx(3.0)
    # selection: P10..P40 pass the latency gate; P40 collapsed in both arms; P30 beats nano; P20 too but is slower
    table = [{'level': lv, 'latency_ms': {'t4': ms}} for lv, ms in (('P10', 12.0), ('P20', 11.0), ('P30', 10.0), ('P40', 9.0))]
    _receipt(root, 'lat-yolo26s', 'gate', levels_passing=['P10', 'P20', 'P30', 'P40'], gate_threads=4, table=table)
    aps = {'P10': (0.555, 0.556), 'P20': (0.54, 0.545), 'P30': (0.53, 0.528), 'P40': (0.44, 0.445)}
    for lv, (ft, kd) in aps.items():
        for cid, ap in zip(C.pair_cases(protocol, 'yolo26s', lv), (ft, kd)):
            _receipt(root, cid, 'accuracy-native-4', accuracy=acc(ap))
            _receipt(root, cid, 'train', train={'batch_hash_list_sha256': f'hash-{lv}'})
            if lv != 'P40':
                _receipt(root, cid, 'collapse', collapsed=False)
    s = R.stage_select(cfg, protocol, C.case_by_id(protocol, 'select-yolo26s'))
    assert s['best_level'] == 'P30' and s['nano_AP'] == 0.484
    assert next(r for r in s['table'] if r['level'] == 'P40')['best_arm_AP'] is None
    # mismatched batches between FT and KD-A fail closed
    _receipt(root, C.pair_cases(protocol, 'yolo26s', 'P20')[1], 'train', train={'batch_hash_list_sha256': 'other'})
    with pytest.raises(ValueError, match='identical batches'):
        R.stage_select(cfg, protocol, C.case_by_id(protocol, 'select-yolo26s'))


# ---------------------------------------------------------------- 4. gradual engine on YOLO26s / YOLO11s graphs
def test_gradual_engine(env):
    from copy import deepcopy
    import torch
    import p2b_prune as P
    import p2b_yolo as Y
    import p2c_gradual as G
    stages = set(env['protocol']['networks']['yolo26s']['sensitivity_stages'])
    for name in ('yolo11s', 'yolo26s'):
        model, _ = Y.load_model(env['cfg']['weights'][name])
        original = deepcopy(model)
        P.convert_c2f_to_v2(model)
        assert P.conversion_gate(original, model, 64, 'cpu', 1e-5)['max_abs_difference'] <= 1e-5
        graph = P.build_graph(model, 64, 'cpu')
        specs, _ = P.enumerate_groups(model, graph)
        assert {s for sp in specs for s in sp.stages} == stages, name
    dense = G.dense_channels(model, 128, 'cpu')
    dense_macs, _ = P.macs_params(model, 128, 'cpu')
    caps = {'model.2': 0.1, 'model.4': 0.25}
    current, previous = model, dense_macs
    for i, target in enumerate((0.15, 0.30), 1):
        graph = P.build_graph(current, 128, 'cpu')
        specs, _ = P.enumerate_groups(current, graph)
        G.check_roots(specs, dense)
        imp = P.group_importance(current, graph, specs, 'magnitude')
        plan, info = G.plan_to_target_relaxed(current, specs, imp, dense, dense_macs, target, caps, 0.5, 32, 128, 'cpu', 6)
        assert info['reachable'] and info['achieved_reduction'] >= target and not info['relaxed']
        rows, widths = G.width_summary(specs, plan, dense, 32)
        for r in rows:
            cap = P.cap_for(next(s for s in specs if s.root == r['root']), caps, 0.5)
            assert r['removed_total_fraction'] <= cap + 1e-9  # cumulative cap vs the DENSE width
            assert r['kept'] == r['dense'] or r['kept'] % 32 == 0
        pruned, eq = P.masked_equivalence(current, plan, 128, 'cpu', 1e-4)
        assert eq['max_abs_difference'] <= 1e-4
        macs, _ = P.macs_params(pruned, 128, 'cpu')
        assert macs < previous and 1 - macs / dense_macs == pytest.approx(info['achieved_reduction'])
        current, previous = pruned, macs
    assert all(r['removed_total_fraction'] <= 0.1 + 1e-9 for r in rows if 'model.2' in r['stages'])
    y = P.final_outputs(current, P.example_input('yolo', 64, 'cpu'))
    assert [tuple(t.shape)[1:] for t in y] == [(84, 84), (4, 84), (80, 84), (4, 84), (80, 84)]


def test_kd_a_larger_teacher(env):
    """KD-A with a YOLO26m-architecture teacher on a pruned YOLO26s student (anchors/strides must correspond)."""
    import torch
    import p2b_prune as P
    import p2b_yolo as Y
    cfg, p2a = env['cfg'], env['p2a']
    model, ckpt = Y.load_model(cfg['weights']['yolo26s'])
    P.convert_c2f_to_v2(model)
    graph = P.build_graph(model, 64, 'cpu')
    specs, _ = P.enumerate_groups(model, graph)
    imp = P.group_importance(model, graph, specs, 'magnitude')
    plan = P.allocate(specs, imp, None, {}, 1.0, 32, fixed_ratio=0.5)
    pruned = P.apply_plan(model, plan, 64, 'cpu')
    path = env['root'] / 'kd-student.pt'
    Y.save_checkpoint(pruned, path, ckpt, {'test': True})
    index, _ = p2_data.load_index(cfg)
    summary, trainer, _ = Y.run_recovery(cfg, p2a, checkpoint=path, seed=42, lr0=1e-4, freeze_bn=False, epochs=1,
                                         work=env['root'] / 'kd-large', index=index, kd_cfg=Y.kd_a_config(p2a, 42),
                                         teacher=cfg['weights']['yolo26m'], max_steps=2, meta={'test': 'kd-large'})
    assert trainer.audit['wrapper'] == 'ThesisKDModel' and summary['student']['shapes_preserved']
    assert all(c['losses']['kd_loss'] > 0 and math.isfinite(c['losses']['kd_loss']) for c in trainer.audit['gradient_checks'])
    assert trainer.audit['teacher_final_sha256'] == trainer.audit['teacher_initial_sha256']


# ---------------------------------------------------------------- 5. end-to-end stage runner (fresh process per stage)
E2E = ['prep', 'sens-yolo26s', 'rq-yolo26s-lr1e-5-frozen', 'rq-yolo26s-lr1e-4-update', 'rqual-yolo26s',
       'traj-yolo26s-p10', 'traj-yolo26s-p30', 'dense-v2-yolo26s', 'dense-yolo26n', 'lat-yolo26s',
       'rec-yolo26s-p30-s42', 'reckd-yolo26s-p30-yolo26s-s42', 'select-yolo26s', 'compare-s42', 'rec-yolo26s-best-s43']


def _run(env, *cases):
    command = [sys.executable, str(HERE / 'p2c_run.py'), '--settings', str(env['settings']), '--mode', 'all']
    for c in cases:
        command += ['--case', c]
    return subprocess.run(command, capture_output=True, text=True, env=dict(os.environ))


def test_stage_runner_end_to_end(env):
    result = _run(env, *E2E)
    report = result.stdout[-6000:] + result.stderr[-3000:]
    root = Path(env['cfg']['study_root']) / 'results'
    for case in E2E:
        assert (root / case / 'summary.json').exists(), (case, report)
        s = read(root / case / 'summary.json')
        assert s['status'] == 'passed', (case, [r for r in s['stages'] if r['status'] != 'passed'], report)
    caps = read(root / 'sens-yolo26s/completed/caps.json')
    assert set(caps['caps']) == set(env['protocol']['networks']['yolo26s']['sensitivity_stages'])
    assert len(caps['capped']) <= 4
    decide = read(root / 'rqual-yolo26s/completed/decide.json')
    assert decide['chosen'] in ('lr1e-5-frozen', 'lr1e-4-update') and 'yolo11s' in decide['applies_to']
    # gradual trajectory: cumulative targets, round 32, BN recal + holdout every step, FT between steps on the pool
    s1 = read(root / 'traj-yolo26s-p30/completed/step.1.json')
    s2 = read(root / 'traj-yolo26s-p30/completed/step.2.json')
    ft = read(root / 'traj-yolo26s-p30/completed/ft.1.json')
    assert s1['target_mac_reduction'] == pytest.approx(0.15) and s2['target_mac_reduction'] == pytest.approx(0.30)
    assert s2['mac_reduction'] >= 0.30 and s2['macs'] < s1['macs'] and s2['round_to'] == 32
    assert s2['start'] == ft['checkpoint'] and ft['start'] == s1['checkpoint']
    assert ft['train']['budget']['images'] == T.N_TRAIN - 4 and (ft['lr0'], ft['freeze_bn']) == (decide['recipe']['lr0'], decide['recipe']['freeze_bn'])
    assert 'holdout_before_recal' in s2 and 'holdout_before_recal' not in s1
    ab = read(root / 'traj-yolo26s-p30/completed/ablation-r16.json')
    assert ab['round_to'] == 16 and ab['start'] == s2['start']
    # latency + gate (network-only, raw head), dense nano in the same process
    lat = read(root / 'lat-yolo26s/completed/latency.json')
    assert {'dense', 'dense-v2', 'yolo26n', 'P10', 'P30', 'P30-r16'} == set(lat['timing'])
    raw = read(root / 'lat-yolo26s/completed/export-raw.json')
    assert raw['variants']['P30']['macs'] < raw['variants']['dense-v2']['macs']
    gate = read(root / 'lat-yolo26s/completed/gate.json')
    assert gate['levels_passing'] and all('trajectory' in r for r in gate['table'])
    # recovery: start = final trajectory checkpoint, qualified recipe, FT/KD-A matched batches, collapse after recovery
    rec = read(root / 'rec-yolo26s-p30-s42/completed/train.json')
    kd = read(root / 'reckd-yolo26s-p30-yolo26s-s42/completed/train.json')
    assert rec['start_sha256'] == s2['checkpoint_record']['sha256'] == kd['start_sha256']
    assert rec['train']['batch_hash_list_sha256'] == kd['train']['batch_hash_list_sha256']
    assert kd['kd_config']['method'] == 'dhkd' and kd['teacher'] == env['cfg']['weights']['yolo26s']
    assert (rec['lr0'], rec['freeze_bn']) == (decide['recipe']['lr0'], decide['recipe']['freeze_bn'])
    assert read(root / 'rec-yolo26s-p30-s42/completed/collapse.json')['threshold_points'] == 10.0
    exp = read(root / 'rec-yolo26s-p30-s42/completed/export.json')
    assert exp['params'] == s2['params'] and exp['contract_check']['output_shapes'][0][-1] == 6
    # selection and the best-level seed-43 run
    sel = read(root / 'select-yolo26s/completed/select.json')
    assert sel['best_level'] == 'P30'  # P10 is optional in the test protocol and was not recovered
    best = read(root / 'rec-yolo26s-best-s43/completed/train.json')
    assert best['seed'] == 43 and best['start_sha256'] == s2['checkpoint_record']['sha256']
    table = read(root / 'compare-s42/completed/table.json')
    assert 'yolo26s' in table['analysis'] and (Path(table['table_md'])).exists()
    # completed stages are never re-run
    again = _run(env, 'rec-yolo26s-p30-s42')
    assert again.returncode == 0 and len(list((root / 'rec-yolo26s-p30-s42' / 'attempts' / 'train').iterdir())) == 1
    assert (root / 'study-summary.md').exists()
