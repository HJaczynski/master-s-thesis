"""OpenVINO per-layer profiling (PERF_COUNT) with the same checked compile settings as ov_backend."""
from __future__ import annotations
from collections import defaultdict


def profile(xml, threads, hint, tensors, warmup):
    import openvino as ov
    import ov_backend  # cpu_runtimes_20261021 helpers (checked properties, runtime summary)
    core = ov.Core()
    config = {'PERFORMANCE_HINT': 'LATENCY', 'NUM_STREAMS': '1', 'INFERENCE_NUM_THREADS': str(threads),
              'INFERENCE_PRECISION_HINT': hint, 'PERF_COUNT': 'YES'}
    compiled = core.compile_model(str(xml), 'CPU', config)
    precision = ov_backend._text(compiled.get_property('INFERENCE_PRECISION_HINT')).lower()
    if not any(name in precision for name in ov_backend.HINT_NAMES[hint]):
        raise ValueError(f'Compiled inference precision {precision!r} differs from requested {hint}')
    if int(ov_backend._text(compiled.get_property('INFERENCE_NUM_THREADS'))) != threads:
        raise ValueError('Compiled thread count differs')
    summary, _ = ov_backend.runtime_summary(compiled)
    request = compiled.create_infer_request()
    for tensor in tensors[:warmup]:
        request.infer({0: tensor})
    per_node = defaultdict(lambda: {'ms': 0.0, 'node_type': None, 'exec_type': None, 'executed': 0})
    for tensor in tensors:
        request.infer({0: tensor})
        for info in request.get_profiling_info():
            if str(info.status).split('.')[-1] != 'EXECUTED':
                continue
            row = per_node[info.node_name]
            row['ms'] += info.real_time.total_seconds() * 1e3
            row['node_type'], row['exec_type'] = info.node_type, info.exec_type
            row['executed'] += 1
    count = len(tensors)
    nodes = [{'node': name, 'node_type': v['node_type'], 'exec_type': v['exec_type'],
              'mean_ms': v['ms'] / count, 'executed_per_image': v['executed'] / count} for name, v in per_node.items()]
    nodes.sort(key=lambda r: -r['mean_ms'])

    def group(key):
        out = defaultdict(lambda: {'mean_ms': 0.0, 'nodes': 0})
        for r in nodes:
            out[r[key]]['mean_ms'] += r['mean_ms']
            out[r[key]]['nodes'] += 1
        return dict(sorted(out.items(), key=lambda kv: -kv[1]['mean_ms']))
    return {'images': count, 'threads': threads, 'hint': hint,
            'sum_of_layer_means_ms': sum(r['mean_ms'] for r in nodes),
            'by_node_type': group('node_type'), 'by_exec_type': group('exec_type'),
            'top_nodes': nodes[:25], 'runtime': summary,
            'note': 'PERF_COUNT per-layer times are diagnostic; their sum is not wall-clock latency'}, nodes
