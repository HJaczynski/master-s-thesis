"""prune-latency-probe-20261024: latency ceiling of structured channel pruning on the CPU deployment target.

Question: how much OpenVINO BF16 CPU latency (stud-3 Xeon 6520P, AMX) can channel pruning buy for YOLO26n / YOLO11n /
YOLO26s at all, independent of accuracy? p2b-pruning-20261024 found 16.6% (YOLO26n) / 24.4% (YOLO11n) MAC cuts give
1.006x / 0.954x latency; this probe measures the curve up to ~55% MACs and the effect of width rounding.

Variants per network (all from the official weights; ACCURACY IS NOT MEASURED - weights are not recalibrated):
  dense-640           official model, raw head
  dense-v2-640        C2f/C3k2 chunk -> two 1x1 convs (p2b_modules.C2fV2), the graph all pruned variants start from
  u<L>-r<R>-640       UNIFORM pruning of every prunable DepGraph group (P2b engine: same protection - stem, C2PSA,
                      attention, final prediction convs, DFL), lowest group-L2 channels first, the same fraction r per
                      group, kept width rounded up to a multiple of R in {16, 32, 64}; r found by bisection so the MAC
                      reduction vs dense-v2 is >= L in {25, 40, 55}% (unreachable -> max plan, flagged).
  dense-512, dense-480  resolution scaling of the official model (comparison lever)
  dense-640-nms       official model WITH the embedded NMS used in all accuracy studies (pipeline reference)
Graphs are exported with the raw head (nms=False, end2end=False) so the timed network work is data-independent; the
dense-640-nms variant shows the NMS share.

Timing: one process per network; per thread count (4, then 1) all variants are compiled with OpenVINO hint bf16,
warmed up, then timed for `rounds` rounds in a seeded shuffled order on the same preprocessed holdout500 images
(network call only, ov_backend.Runner). Process pinned to the first 4 allocated CPUs. Reported: median of per-round
medians, all round medians, compiled precision/threads read back, MACs/params (tp.utils.count_ops_and_params).
Reuses p2b_pruning_20261024 (p2b_prune, p2b_yolo, p2b_run helpers), small_detectors_20261018.models, cpu_runtimes
ov_backend by import; nothing is modified. No training, no development1000, no val2017.
"""
from __future__ import annotations
import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import statistics
import sys
import time

HERE = Path(__file__).resolve().parent
P2B = HERE.parent / 'p2b_pruning_20261024'
sys.path.insert(0, str(P2B))
import p2b_common as C  # noqa: E402,F401  (puts P2a, small_detectors, cpu_runtimes on sys.path)

PROTOCOL = {
    'networks': {'yolo26n': 640, 'yolo11n': 640, 'yolo26s': 640},
    'levels': [0.25, 0.40, 0.55],
    'round_to': [16, 32, 64],
    'resolutions': [512, 480],
    'threads': [4, 1],
    'hint': 'bf16',
    'images': 64,
    'warmup': 20,
    'rounds': 5,
    'seed': 20261024,
    'bisection_iterations': 12,
    'r_max': 0.95,
    'synthetic_images': False,
}


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, default=str))
    os.replace(tmp, path)


def export_raw(checkpoint, size, work, nms=False):
    """Ultralytics ONNX export as models.export_model, but nms selectable; simplified like the P2b graphs."""
    import shutil
    import onnx
    from ultralytics import YOLO
    from ultralytics.cfg import DEFAULT_CFG_DICT
    from test_trt_simplified import simplify
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    local = work / Path(checkpoint).name
    shutil.copy2(checkpoint, local)
    model = YOLO(str(local))
    precision = {'quantize': 32} if 'quantize' in DEFAULT_CFG_DICT else {'half': False}
    kw = dict(conf=.001, iou=.7, max_det=100) if nms else {}
    original = Path(model.export(format='onnx', device='cpu', imgsz=size, batch=1, dynamic=False, simplify=False,
                                 opset=18, nms=nms, end2end=False, **kw, **precision))
    path = work / 'model.onnx'
    if nms:
        simplify(original, path)  # the shared simplifier validates embedded-NMS metadata (P2b graph pipeline)
    else:
        shutil.copy2(original, path)  # raw head: plain Ultralytics graph; OpenVINO folds constants itself
    graph = onnx.load(str(path))
    onnx.checker.check_model(graph)
    dims = [d.dim_value for d in graph.graph.input[0].type.tensor_type.shape.dim]
    if dims != [1, 3, size, size]:
        raise ValueError(f'Export input contract failed: {dims}')
    local.unlink()
    if original.exists() and original.resolve() != path.resolve():
        original.unlink()
    return {'graph': str(path), 'graph_sha256': sha(path),
            'outputs': [[d.dim_value for d in o.type.tensor_type.shape.dim] for o in graph.graph.output]}


def uniform_plan(P, model, specs, importance, target, round_to, size, dev, iterations, r_max):
    """Smallest uniform fraction r whose rounded plan removes >= target of the MACs (bisection)."""
    base, _ = P.macs_params(model, size, dev)

    def reduction(r):
        plan = P.allocate(specs, importance, None, {}, 1.0, round_to, fixed_ratio=r)
        pruned = P.apply_plan(deepcopy(model), plan, size, dev)
        macs, params = P.macs_params(pruned, size, dev)
        return 1 - macs / base, plan, pruned, macs, params
    hi = reduction(r_max)
    trace = [{'r': r_max, 'reduction': hi[0]}]
    if hi[0] < target:
        return hi, {'reachable': False, 'r': r_max, 'trace': trace}
    lo_r, hi_r, best, best_r = 0.0, r_max, hi, r_max
    for _ in range(iterations):
        mid = (lo_r + hi_r) / 2
        cur = reduction(mid)
        trace.append({'r': mid, 'reduction': cur[0]})
        if cur[0] >= target:
            hi_r, best, best_r = mid, cur, mid
        else:
            lo_r = mid
    return best, {'reachable': True, 'r': best_r, 'trace': trace}


def build(cfg, net, work, dev):
    """Create checkpoints + raw-head ONNX graphs for every variant of one network. Returns the variant table."""
    import p2b_prune as P
    import p2b_yolo as Y
    size = PROTOCOL['networks'][net]
    weights = cfg['weights'][net]
    original, ckpt = Y.load_model(weights)
    variants = {}

    def add(name, model, ckpt_path, export_size, nms=False, extra=None):
        t0 = time.monotonic()
        value = export_raw(ckpt_path, export_size, work / 'graphs' / name, nms=nms)
        macs, params = P.macs_params(model, export_size, dev)
        value.update(macs=macs, params=params, size=export_size, nms=nms, checkpoint=str(ckpt_path),
                     export_seconds=time.monotonic() - t0, **(extra or {}))
        variants[name] = value
        print('variant', name, f'MACs {macs / 1e9:.3f} G params {params / 1e6:.3f} M', flush=True)

    add('dense-640', original, weights, size)
    add('dense-640-nms', original, weights, size, nms=True)
    for res in PROTOCOL['resolutions']:
        add(f'dense-{res}', original, weights, res)
    model = deepcopy(original)
    converted = P.convert_c2f_to_v2(model)
    gate = P.conversion_gate(original, model, size, dev, 1e-5)
    v2 = work / 'ckpt' / 'dense-v2.pt'
    v2.parent.mkdir(parents=True, exist_ok=True)
    Y.save_checkpoint(model, v2, ckpt, {'role': 'dense-v2', 'converted': converted})
    add('dense-v2-640', model, v2, size, extra={'conversion_gate': gate})
    graph = P.build_graph(model, size, dev)
    specs, skipped = P.enumerate_groups(model, graph)
    importance = P.group_importance(model, graph, specs, method='magnitude')
    dense_v2_macs = variants['dense-v2-640']['macs']
    for level in PROTOCOL['levels']:
        for rt in PROTOCOL['round_to']:
            name = f'u{int(round(level * 100))}-r{rt}-640'
            (red, plan, pruned, macs, params), info = uniform_plan(
                P, model, specs, importance, level, rt, size, dev, PROTOCOL['bisection_iterations'], PROTOCOL['r_max'])
            path = work / 'ckpt' / f'{name}.pt'
            Y.save_checkpoint(pruned, path, ckpt, {'role': name, 'plan_groups': len(plan)})
            widths = {s.root: s.channels - len(plan.get(s.root, [])) for s in specs}
            add(name, pruned, path, size, extra={
                'target_mac_reduction': level, 'round_to': rt, 'achieved_mac_reduction': 1 - macs / dense_v2_macs,
                'search': info, 'groups_pruned': len(plan), 'groups_total': len(specs),
                'kept_widths_multiple_of_32': sum(1 for w in widths.values() if w % 32 == 0),
                'kept_widths_multiple_of_64': sum(1 for w in widths.values() if w % 64 == 0)})
    for p in (work / 'ckpt').glob('*.pt'):
        p.unlink()  # checkpoints are re-derivable from the protocol; keep the hashed graphs only
    return variants, {'groups': len(specs), 'skipped_groups': len(skipped), 'converted_modules': len(converted),
                      'group_channels': sorted(s.channels for s in specs)}


def pin(threads):
    if hasattr(os, 'sched_getaffinity'):
        cpus = sorted(os.sched_getaffinity(0))
        if len(cpus) < threads:
            raise ValueError(f'Need {threads} CPUs, have {len(cpus)}')
        os.sched_setaffinity(0, cpus[:threads])
        return cpus[:threads]
    return None


def time_variants(variants, net, images, work):
    import ov_backend
    from models import preprocess
    tensors = {}
    for v in variants.values():
        if v['size'] not in tensors:
            tensors[v['size']] = [preprocess(im, net, v['size']) for im in images]
    xmls = {}
    for name, v in variants.items():
        xml = Path(work) / 'ir' / f'{name}.xml'
        xml.parent.mkdir(parents=True, exist_ok=True)
        v['ir_convert'] = ov_backend.convert(v['graph'], xml)
        xmls[name] = xml
    clock = time.perf_counter_ns
    results = {name: {} for name in variants}
    orders = {}
    for threads in PROTOCOL['threads']:
        runners = {}
        for name, xml in xmls.items():
            runner = ov_backend.Runner(xml, threads, PROTOCOL['hint'])
            runners[name] = runner
            results[name][f't{threads}'] = {'compiled': runner.evidence['compiled'],
                                            'runtime': runner.evidence['runtime'], 'round_medians_ms': []}
        for name, runner in runners.items():
            for t in tensors[variants[name]['size']][:PROTOCOL['warmup']]:
                runner(t)
        orders[f't{threads}'] = []
        for r in range(PROTOCOL['rounds']):
            order = list(runners)
            random.Random(PROTOCOL['seed'] + 1000 * threads + r).shuffle(order)
            orders[f't{threads}'].append(order)
            for name in order:
                runner, ts = runners[name], tensors[variants[name]['size']]
                times = []
                for t in ts:
                    t0 = clock()
                    runner(t)
                    times.append((clock() - t0) / 1e6)
                results[name][f't{threads}']['round_medians_ms'].append(statistics.median(times))
        for name in runners:
            rec = results[name][f't{threads}']
            rec['median_ms'] = statistics.median(rec['round_medians_ms'])
            rec['spread'] = (max(rec['round_medians_ms']) - min(rec['round_medians_ms'])) / rec['median_ms']
        del runners
    for f in (Path(work) / 'ir').glob('*.bin'):
        f.unlink()
    return results, orders


def load_images(cfg):
    if PROTOCOL['synthetic_images']:
        import numpy as np
        from PIL import Image
        rng = np.random.default_rng(0)
        return [Image.fromarray(rng.integers(0, 255, (480, 640, 3), dtype=np.uint8)) for _ in range(PROTOCOL['images'])], \
            list(range(PROTOCOL['images']))
    import p2b_run
    import p2b_yolo as Y
    rows, images = Y.holdout_images(cfg, p2b_run.holdout(cfg))
    return images[:PROTOCOL['images']], [r['id'] for r in rows[:PROTOCOL['images']]]


def run_net(cfg, net, root):
    import torch
    import cv2
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count()
    torch.set_num_threads(max(1, cpus))
    cv2.setNumThreads(1)
    dev = torch.device('cpu')
    work = root / 'results' / net
    if (work / 'result.json').exists():
        print('already done', net)
        return
    started = time.monotonic()
    images, ids = load_images(cfg)
    variants, graph_info = build(cfg, net, work, dev)
    pinned = pin(max(PROTOCOL['threads']))
    timing, orders = time_variants(variants, net, images, work)
    import openvino
    result = {'network': net, 'protocol': PROTOCOL, 'variants': variants, 'timing': timing, 'orders': orders,
              'graph': graph_info, 'images': ids, 'pinned_cpus': pinned, 'host': platform.node(),
              'job': os.environ.get('SLURM_JOB_ID'), 'openvino': openvino.__version__, 'torch': torch.__version__,
              'seconds': time.monotonic() - started, 'probe_sha256': sha(__file__),
              'note': 'accuracy not measured; latency-only probe'}
    write(work / 'result.json', result)
    print('done', net, f'{result["seconds"]:.0f}s', flush=True)


def summarize(root):
    th = PROTOCOL['threads']
    lines = ['# prune-latency-probe-20261024', '',
             'OpenVINO BF16 network-call latency (median of round medians, ms), stud-3. Ratios vs dense-v2-640.',
             'Uniform channel pruning from the official weights; accuracy NOT measured.', '',
             '| Network | Variant | MAC red. vs dense-v2 | GMACs | Params (M) | ' + ' | '.join(f'{t}t ms | {t}t ratio' for t in th)
             + ' | round spread |', '|---|---|---:|---:|---:|' + '---:|---:|' * len(th) + '---|']
    table = []
    for net in PROTOCOL['networks']:
        path = root / 'results' / net / 'result.json'
        if not path.exists():
            lines.append(f'| {net} | not run |')
            continue
        res = json.loads(path.read_text())
        ref = res['variants']['dense-v2-640']['macs']
        t = res['timing']
        base = {k: t['dense-v2-640'][f't{k}']['median_ms'] for k in th}
        for name, v in res['variants'].items():
            red = 1 - v['macs'] / ref
            flag = '' if v.get('search', {}).get('reachable', True) else ' (unreachable)'
            cells, row = [], {'network': net, 'variant': name, 'mac_reduction': red, 'macs': v['macs'],
                              'params': v['params'], 'round_to': v.get('round_to'), 'size': v['size'],
                              'reachable': v.get('search', {}).get('reachable', True)}
            for k in th:
                m = t[name][f't{k}']['median_ms']
                cells.append(f'{m:.2f} | {m / base[k]:.3f}')
                row.update({f'ms_{k}t': m, f'ratio_{k}t': m / base[k], f'compiled_{k}t': t[name][f't{k}']['compiled']})
            spread = '/'.join(f"{100 * t[name][f't{k}']['spread']:.1f}%" for k in th)
            lines.append(f"| {net} | {name}{flag} | {100 * red:.1f}% | {v['macs'] / 1e9:.3f} | {v['params'] / 1e6:.3f} | "
                         + ' | '.join(cells) + f' | {spread} |')
            table.append(row)
    (root / 'results').mkdir(parents=True, exist_ok=True)
    (root / 'results' / 'probe-summary.md').write_text('\n'.join(lines) + '\n')
    write(root / 'results' / 'probe-table.json', table)
    print('\n'.join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--settings', type=Path, required=True, help='p2b-pruning-20261024 settings.json (read only)')
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--net')
    ap.add_argument('--mode', choices=['net', 'summarize', 'plan'], default='plan')
    ap.add_argument('--quick', action='store_true', help='local smoke test: tiny protocol, f32, synthetic images')
    args = ap.parse_args()
    if args.quick:
        PROTOCOL.update(levels=[0.40], round_to=[16, 64], resolutions=[480], threads=[1], images=3, warmup=1, rounds=1,
                        bisection_iterations=3, hint='f32', synthetic_images=True)
    cfg = json.loads(args.settings.read_text())
    if args.mode == 'plan':
        print(json.dumps(PROTOCOL, indent=1))
    elif args.mode == 'net':
        run_net(cfg, args.net, args.root)
    else:
        summarize(args.root)


if __name__ == '__main__':
    main()
