"""Static-batch ONNX graphs for the gpu-energy-20261026 throughput arms.

* export_batched: models.export_model (small_detectors_20261018) with batch=B instead of 1 -- same
  Ultralytics call (opset 18, embedded NMS, end2end=False, conf 0.001, IoU 0.7, max_det 100, FP32),
  same OnnxSlim simplification (test_trt_simplified.simplify), same contract checks.
* transplant_qdq: copy the Q/DQ nodes of the frozen batch-1 INT8 graph (int8_quantization.quantize,
  percentile 99.99 on calibration500) onto the batch-B float graph, edge by edge, so that the batch-B
  INT8 engine uses exactly the batch-1 scales (no re-calibration). Fails closed on any structural
  mismatch.
* ort_equivalence: per-image agreement of batch-B and batch-1 graphs on ONNX Runtime CPU.
Heavy imports are deferred; nothing here touches a GPU.
"""
from __future__ import annotations
from pathlib import Path

QDQ_OPS = ('QuantizeLinear', 'DequantizeLinear')


def export_batched(case, checkpoint, work, batch):
    import shutil
    import onnx
    from ultralytics import YOLO
    from ultralytics.cfg import DEFAULT_CFG_DICT
    from test_trt_simplified import simplify
    if case['model'] == 'ssdlite320' or batch < 2:
        raise ValueError('Batched export is for YOLO cases with batch >= 2')
    work = Path(work)
    local = work / Path(checkpoint).name
    shutil.copy2(checkpoint, local)
    model = YOLO(str(local))
    precision = {'quantize': 32} if 'quantize' in DEFAULT_CFG_DICT else {'half': False}
    original = Path(model.export(format='onnx', device='cpu', imgsz=case['size'], batch=batch, dynamic=False,
                                 simplify=False, opset=18, nms=True, end2end=False, conf=.001, iou=.7,
                                 max_det=100, **precision))
    path = work / 'model.onnx'
    simplify(original, path)
    graph = onnx.load(str(path))
    onnx.checker.check_model(graph)
    shape_in = [d.dim_value for d in graph.graph.input[0].type.tensor_type.shape.dim]
    shape_out = [d.dim_value for d in graph.graph.output[0].type.tensor_type.shape.dim]
    if len(graph.graph.input) != 1 or shape_in != [batch, 3, case['size'], case['size']]:
        raise ValueError(f'Batched export input contract failed: {shape_in}')
    if len(graph.graph.output) != 1 or shape_out != [batch, 100, 6]:
        raise ValueError(f'Batched export output contract failed: {shape_out}')
    return {'graph': str(path), 'bytes': path.stat().st_size, 'input_shape': shape_in, 'output_shape': shape_out,
            'export_call': 'YOLO.export(format=onnx, device=cpu, imgsz=size, batch=B, dynamic=False, simplify=False, '
                           'opset=18, nms=True, end2end=False, conf=0.001, iou=0.7, max_det=100, quantize=32) + OnnxSlim'}


def _bytes(init):
    return init.SerializeToString()


def _default_opset(model):
    return {(o.domain or 'ai.onnx'): o.version for o in model.opset_import}.get('ai.onnx')


def transplant_qdq(float1, quant1, floatb):
    """Return (batch-B Q/DQ ModelProto, report) carrying the batch-1 quantised graph's Q/DQ nodes and scales.

    float1: batch-1 float graph the quantised graph was made from; quant1: its Q/DQ graph;
    floatb: batch-B float graph of the same checkpoint. Every non-Q/DQ node of quant1 must exist
    unchanged in float1; every Q/DQ chain must sit on an edge (consumer, input slot) that exists with
    the same source tensor in floatb; weight initializers feeding Q/DQ must be byte-identical.
    """
    import copy
    import onnx
    for graph, label in ((float1, 'batch-1 float'), (floatb, 'batch-B float')):
        if any(n.op_type in QDQ_OPS for n in graph.graph.node):
            raise ValueError(f'{label} graph already contains Q/DQ nodes')
    f1 = {n.name: n for n in float1.graph.node}
    fb = {n.name: n for n in floatb.graph.node}
    if len(f1) != len(float1.graph.node) or len(fb) != len(floatb.graph.node) or '' in f1 or '' in fb:
        raise ValueError('Float graphs need unique, non-empty node names')
    q_nodes = [n for n in quant1.graph.node if n.op_type in QDQ_OPS]
    rest = [n for n in quant1.graph.node if n.op_type not in QDQ_OPS]
    if not q_nodes:
        raise ValueError('Quantised graph has no Q/DQ nodes')
    if {n.name for n in rest} != set(f1) or len(rest) != len(f1):
        raise ValueError('Non-Q/DQ nodes of the quantised graph differ from the batch-1 float graph')
    for n in rest:
        if n.op_type != f1[n.name].op_type or list(n.output) != list(f1[n.name].output):
            raise ValueError(f'Quantised node changed beyond Q/DQ insertion: {n.name}')
    if _default_opset(quant1) != _default_opset(floatb):
        raise ValueError('Default-domain opset differs between quantised and batch-B graphs')
    producers = {o: n for n in q_nodes for o in n.output}
    q_init = {i.name: i for i in quant1.graph.initializer}
    f1_init = {i.name: i for i in float1.graph.initializer}
    fb_init = {i.name: i for i in floatb.graph.initializer}

    def chain(tensor):
        nodes = []
        while tensor in producers:
            node = producers[tensor]
            nodes.append(node)
            tensor = node.input[0]
        return tensor, nodes

    rewires, needed, roots = [], {}, set()
    for n in rest:
        for slot, tensor in enumerate(n.input):
            if tensor not in producers:
                if tensor != f1[n.name].input[slot]:
                    raise ValueError(f'Unexplained input rewrite: {n.name}[{slot}]')
                continue
            root, nodes = chain(tensor)
            if f1[n.name].input[slot] != root:
                raise ValueError(f'Q/DQ chain is not on the original edge: {n.name}[{slot}]')
            target = fb.get(n.name)
            if target is None or target.op_type != n.op_type or slot >= len(target.input) or target.input[slot] != root:
                raise ValueError(f'Edge {n.name}[{slot}] <- {root} does not exist identically in the batch graph')
            rewires.append((n.name, slot, tensor))
            roots.add(root)
            for node in nodes:
                needed[node.name] = node
    if set(needed) != {n.name for n in q_nodes}:
        raise ValueError('Some Q/DQ nodes do not feed a quantised edge')
    new_inits = {}
    for node in needed.values():
        for slot, tensor in enumerate(node.input):
            if slot == 0 and tensor in producers:
                continue
            if tensor in f1_init:  # float weight entering a Q node
                if tensor not in fb_init or _bytes(fb_init[tensor]) != _bytes(f1_init[tensor]):
                    raise ValueError(f'Weight initializer differs between batch-1 and batch-B graphs: {tensor}')
            elif tensor in q_init:  # scale / zero point / pre-quantised weight
                if tensor in fb_init and _bytes(fb_init[tensor]) != _bytes(q_init[tensor]):
                    raise ValueError(f'Initializer name clash with different content: {tensor}')
                if tensor not in fb_init:
                    new_inits[tensor] = q_init[tensor]
            elif slot == 0:
                if tensor not in roots:
                    raise ValueError(f'Q/DQ activation input not traced: {tensor}')
            else:
                raise ValueError(f'Q/DQ parameter is not an initializer: {node.name}[{slot}]')
    produced_b = {o for n in floatb.graph.node for o in n.output} | {i.name for i in floatb.graph.input} | set(fb_init)
    for node in needed.values():
        for out in node.output:
            if out in produced_b:
                raise ValueError(f'Q/DQ output name collides with batch graph tensor: {out}')

    model = copy.deepcopy(floatb)
    by_name = {n.name: n for n in model.graph.node}
    for name, slot, tensor in rewires:
        by_name[name].input[slot] = tensor
    nodes = list(model.graph.node) + [copy.deepcopy(n) for n in q_nodes]
    available = {i.name for i in model.graph.input} | set(fb_init) | set(new_inits) | {''}
    ordered, pending = [], nodes
    while pending:
        progress, remaining = [], []
        for node in pending:
            (progress if all(t in available for t in node.input) else remaining).append(node)
        if not progress:
            raise ValueError('Transplanted graph is not a DAG over available tensors')
        for node in progress:
            ordered.append(node)
            available.update(node.output)
        pending = remaining
    ordered = [copy.deepcopy(n) for n in ordered]
    del model.graph.node[:]
    model.graph.node.extend(ordered)
    model.graph.initializer.extend(copy.deepcopy(v) for v in new_inits.values())
    onnx.checker.check_model(model)
    report = {'qdq_nodes': len(q_nodes), 'quantised_edges': len(rewires),
              'quantised_conv_nodes': len({name for name, _, _ in rewires}),
              'copied_initializers': len(new_inits), 'batch_graph_nodes': len(floatb.graph.node),
              'result_nodes': len(model.graph.node)}
    return model, report


def compare_detections(reference, candidate, min_score=0.05, iou=0.99, score_tol=2e-3):
    """Fraction of reference rows (score >= min_score) matched by a candidate row of the same class.

    Rows are [x1, y1, x2, y2, score, class] (embedded-NMS output of one image)."""
    import numpy as np
    ref = np.asarray(reference, dtype=np.float64)
    cand = np.asarray(candidate, dtype=np.float64)
    ref = ref[ref[:, 4] >= min_score]
    if len(ref) == 0:
        return {'reference_rows': 0, 'matched': 0, 'fraction': 1.0}
    cand = cand[cand[:, 4] >= min_score - score_tol]
    if len(cand) == 0:
        return {'reference_rows': int(len(ref)), 'matched': 0, 'fraction': 0.0}
    x1 = np.maximum(ref[:, None, 0], cand[None, :, 0])
    y1 = np.maximum(ref[:, None, 1], cand[None, :, 1])
    x2 = np.minimum(ref[:, None, 2], cand[None, :, 2])
    y2 = np.minimum(ref[:, None, 3], cand[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)

    def area(b):
        return np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)
    union = area(ref)[:, None] + area(cand)[None, :] - inter
    overlap = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
    ok = (overlap >= iou) & (ref[:, None, 5] == cand[None, :, 5]) & (np.abs(ref[:, None, 4] - cand[None, :, 4]) <= score_tol)
    matched = int(ok.any(axis=1).sum())
    return {'reference_rows': int(len(ref)), 'matched': matched, 'fraction': matched / len(ref)}


def self_transplant_check(float1_path, quant1_path, tensors, threads=4):
    """Gate for the transplant procedure itself: transplanting the frozen Q/DQ graph back onto its own
    batch-1 float graph must reproduce the frozen INT8 graph's ORT CPU outputs bit-exactly."""
    import numpy as np
    import onnx
    from models import ort_session
    rebuilt, report = transplant_qdq(onnx.load(str(float1_path)), onnx.load(str(quant1_path)), onnx.load(str(float1_path)))
    path = Path(quant1_path).parent / '_self_transplant_check.onnx'
    onnx.save(rebuilt, str(path))
    try:
        a, b = ort_session(quant1_path, threads), ort_session(path, threads)
        name = a.get_inputs()[0].name
        worst = max(float(np.abs(a.run(None, {name: t})[0] - b.run(None, {name: t})[0]).max()) for t in tensors)
    finally:
        path.unlink()
    if worst != 0.0:
        raise ValueError(f'Self-transplant does not reproduce the frozen Q/DQ graph exactly (max |diff| {worst})')
    return {'images': len(tensors), 'max_abs_difference': worst, 'report': report}


def ort_equivalence(graph1, graphb, tensors, min_fraction, threads=4, gate=True, **match):
    """Run graph1 per image and graphb once on the stacked batch (ORT CPU); per-image agreement.

    gate=False records the agreement without failing (used for INT8: ORT's float accumulation order
    changes with batch size and flips individual INT8 rounding boundaries, so batch-B and batch-1 Q/DQ
    graphs are not expected to agree row-for-row even with identical scales)."""
    import numpy as np
    from models import ort_session
    s1, sb = ort_session(graph1, threads), ort_session(graphb, threads)
    name1, nameb = s1.get_inputs()[0].name, sb.get_inputs()[0].name
    batch = np.concatenate(tensors, axis=0)
    outb = sb.run(None, {nameb: batch})[0]
    if outb.shape != (len(tensors), 100, 6) or not np.isfinite(outb).all():
        raise ValueError(f'Batched ORT output invalid: {outb.shape}')
    rows, worst = [], 1.0
    for i, tensor in enumerate(tensors):
        out1 = s1.run(None, {name1: tensor})[0]
        if out1.shape != (1, 100, 6) or not np.isfinite(out1).all():
            raise ValueError('Batch-1 ORT output invalid')
        result = compare_detections(out1[0], outb[i], **match)
        result['max_abs_difference'] = float(np.abs(out1[0] - outb[i]).max())
        rows.append(result)
        worst = min(worst, result['fraction'])
    value = {'images': len(tensors), 'per_image': rows, 'min_fraction': worst, 'gated': gate,
             'required_min_fraction': min_fraction if gate else None, 'match_criteria': match or 'default'}
    if gate and worst < min_fraction:
        raise ValueError(f'Batch-{len(tensors)} graph disagrees with batch-1 graph on ORT CPU: {worst:.4f} < {min_fraction}')
    return value
