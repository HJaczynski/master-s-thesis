"""Local unit tests for p2_eval_cpu_20261024 (CPU only; no Eden, no Slurm).

  python -m pytest -q test_p2_eval_cpu.py
The full stage-runner path (prepare/convert/accuracy gates/timing/summary/CSV) is exercised end to end on real P2b
receipts in p2b_pruning_20261024/test_p2b.py::test_cpu_eval_end_to_end.
"""
from __future__ import annotations
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p2_eval_cpu as E  # noqa: E402


def test_plan_and_stage_list():
    stages = E.stage_sequence({})
    assert stages[:3] == ['prepare', 'graph-stats', 'convert']
    acc = [s for s in stages if s.startswith('accuracy.')]
    assert acc == ['accuracy.ort-fp32.4', 'accuracy.ort-fp32.1', 'accuracy.ov-fp32.4', 'accuracy.ov-bf16.4', 'accuracy.ov-bf16.1']
    timing = [s for s in stages if s.startswith('timing.')]
    assert len(timing) == 4 * 5 and {s.split('.')[1] for s in timing} == {'ort-fp32', 'ov-bf16'}
    assert E.PROTOCOL['arms']['ov-bf16']['precision_hint'] == 'bf16'
    r = subprocess.run([sys.executable, str(HERE / 'p2_eval_cpu.py'), '--settings', str(HERE / 'settings.json'), '--mode', 'plan'],
                       capture_output=True, text=True, check=True)
    assert 'u-yolo26n [yolo26n/untouched] (unresolved) p2a:u-yolo26n' in r.stdout
    spec = json.loads((HERE / 'cases-spec.json').read_text())
    ids = [c['id'] for c in spec['cases']]
    assert len(ids) == len(set(ids)) and all(c['control'] in (None, *ids) for c in spec['cases'])


def _tiny_onnx(path):
    import torch
    net = torch.nn.Sequential(torch.nn.Conv2d(3, 16, 3, padding=1), torch.nn.ReLU(), torch.nn.Conv2d(16, 16, 3, padding=1, groups=16),
                              torch.nn.Conv2d(16, 8, 1), torch.nn.Flatten(), torch.nn.Linear(8 * 32 * 32, 10)).eval()
    torch.onnx.export(net, torch.zeros(1, 3, 32, 32), str(path), opset_version=18, dynamo=False)
    expected = 16 * 3 * 9 * 32 * 32 + 16 * 1 * 9 * 32 * 32 + 8 * 16 * 32 * 32 + 10 * 8 * 32 * 32
    return expected, sum(p.numel() for p in net.parameters())


def test_graph_stats_macs(tmp_path_factory):
    root = Path(os.environ.get('P2_TEST_ROOT') or tmp_path_factory.getbasetemp()) / 'eval-unit'
    (root / 'case' / 'completed').mkdir(parents=True, exist_ok=True)
    graph = root / 'tiny.onnx'
    expected, params = _tiny_onnx(graph)
    receipt = {'status': 'passed', 'onnx': str(graph), 'outputs': {str(graph): E.sha(graph)}}
    (root / 'case' / 'completed' / 'prepare.json').write_text(json.dumps(receipt))
    stats = E.stage_graph_stats({'params': params, 'torch_pruning_macs': None}, root / 'case')
    assert stats['onnx_macs'] == expected and stats['onnx_initializer_elements'] == params and stats['nodes_without_shape'] == 0


def test_resolve_freezes_available_sources(tmp_path_factory):
    root = Path(os.environ.get('P2_TEST_ROOT') or tmp_path_factory.getbasetemp()) / 'eval-resolve'
    src = root / 'src' / 'results' / 'a' / 'completed'
    src.mkdir(parents=True, exist_ok=True)
    graph = root / 'a.onnx'
    _tiny_onnx(graph)
    E.write(src / 'export.json', {'status': 'passed', 'graph': str(graph), 'graph_sha256': E.sha(graph), 'outputs': {str(graph): E.sha(graph)},
                                  'checkpoint_parameters': 123, 'macs': 456})
    E.write(src / 'accuracy-onnx-4.json', {'status': 'passed', 'accuracy': {'AP': 0.5, 'APsmall': 0.2}, 'image_ids': [1], 'outputs': {}})
    spec = root / 'spec.json'
    E.write(spec, {'cases': [
        {'id': 'a', 'study': 's', 'source_case': 'a', 'source_accuracy': 'accuracy-onnx-4', 'model': 'yolo26n', 'size': 32,
         'group': 'g', 'role': 'x', 'control': None},
        {'id': 'b', 'study': 's', 'source_case': 'b', 'source_accuracy': 'accuracy-onnx-4', 'model': 'yolo26n', 'size': 32,
         'group': 'g', 'role': 'y', 'control': 'a'}]})
    cfg = {'study_root': str(root / 'study'), 'source_roots': {'s': str(root / 'src')}}
    value = E.resolve(cfg, spec)
    assert [c['id'] for c in value['cases']] == ['a'] and value['missing'][0]['id'] == 'b'
    c = value['cases'][0]
    assert c['graph_sha256'] == E.sha(graph) and c['params'] == 123 and c['torch_pruning_macs'] == 456
    graph.write_bytes(graph.read_bytes() + b'0')  # a changed graph must be rejected
    assert E.resolve(cfg, spec)['missing'][0]['id'] == 'a'
