"""P2b stage runner (p2b-pruning-20261024): structured pruning + matched recovery, pruning + KD-A, for YOLO26n,
YOLO11n and SSDLite320-MobileNetV3. Design: docs/p2-distillation-pruning-design-2026-10-22.md sections 4, 5, 7a.

Frozen-study conventions of p2_training_20261023/p2_train.py: per-case identity.json (runtime sources incl. every
imported sibling package, protocols, settings, P2a data receipt, weights, Torch-Pruning overlay, upstream receipts,
package versions), one fresh process per stage, hashed completed/<stage>.json receipts, preserved
attempts/<stage>/<timestamp-uuid>/, prerequisite gates, per-case summary.json, results/study-summary.md and
results/p2b-curve.json. `plan` needs no Slurm, torch or data (login-node safe).

Cases (protocol.json):
  prep                 holdout (adaptation-holdout500 annotation subset from the P2a receipt), overlay (TP import)
  sens-<net>           convert (C2f->v2 + gate, dense-v2), importance (group Taylor), holdout-dense,
                       stage.<s> (25% of every group touching stage s + BN recalibration -> holdout AP), caps
  prune-<net>          level.<Pxx> (MAC-targeted global pruning with caps, masked-equivalence, BN recalibration,
                       holdout AP), export.{dense,dense-v2,Pxx}, latency (OV, one process), gate (D4 + collapse)
  rqual-<net>          5-epoch recovery-recipe qualification on the P40 graph (pool = adaptation12000 - holdout500),
                       holdout500 AP, decide (rule of P2a J05, applied to every recovery run of that family)
  rec-/reckd-/c2-/ssd-c-<...>   train (30 epochs, full adaptation12000, P2a recipe), export, accuracy-native-4,
                       accuracy-onnx-4 [, accuracy-o2o-native-4], holdout
  dense-v2-<net>, res-<net>-<size>   export + development accuracies (controls / resolution baselines, no training)
Requires a Slurm allocation for every mode except plan/summarize. No downloads, no val2017.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time
import traceback
import uuid

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import p2b_common as C  # noqa: E402  (sets sys.path for P2a, small_detectors, cpu_runtimes)
from p2b_common import read, write, sha, require, allocation_gate, hardware, ap_gate  # noqa: E402
import p2_data  # noqa: E402


# ---------------------------------------------------------------- shared helpers
def configure_worker(cfg, protocol, threads):
    allocation_gate(protocol['slurm']['min_cpus'])
    import torch
    import cv2
    torch.set_num_threads(threads)
    cv2.setNumThreads(1)
    torch.backends.cudnn.benchmark = False
    info = hardware()
    info.update(threads=threads, job_id=os.environ.get('SLURM_JOB_ID'), torch=torch.__version__,
                cuda_visible=os.environ.get('CUDA_VISIBLE_DEVICES'), device=str(cfg['device']))
    if str(cfg['device']) != 'cpu':
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError('Requires exactly one allocated CUDA GPU')
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        info['gpu'] = torch.cuda.get_device_name(0)
    return info


def device(cfg):
    import torch
    return torch.device('cpu' if str(cfg['device']) == 'cpu' else 'cuda:0')


def net_of(protocol, case):
    return protocol['networks'][case['network']]


def size_of(protocol, case):
    return int(case.get('size') or net_of(protocol, case)['size'])


def eval_protocol(protocol, size):
    """Protocol view for the reused P2a p2_eval functions (they read protocol['evaluation'] only)."""
    return {'evaluation': dict(protocol['evaluation'], size=size)}


def holdout(cfg):
    return require(C.case_root(cfg, 'prep'), 'holdout')


def sens(cfg, net, stage):
    return require(C.case_root(cfg, C.sens_case(net)), stage)


def pr(cfg, net, stage):
    return require(C.case_root(cfg, C.prune_case(net)), stage)


def pruning_caps(protocol, cfg, net):
    return sens(cfg, net, 'caps')['caps']


def is_yolo(protocol, case):
    return net_of(protocol, case)['family'] == 'yolo'


def load_start(protocol, case, path):
    if is_yolo(protocol, case):
        from p2b_yolo import load_model
        return load_model(path)
    from p2b_ssd import load_any
    return load_any(path), None


def specs_and_importance(protocol, cfg, net_name, model, size, dev):
    import torch
    import p2b_prune as P
    graph = P.build_graph(model, size, dev)
    specs, _ = P.enumerate_groups(model, graph)
    saved = torch.load(sens(cfg, net_name, 'importance')['importance_file'], map_location='cpu', weights_only=False)
    if sorted(saved['taylor']) != sorted(s.root for s in specs):
        raise ValueError('Group set differs from the importance receipt')
    return specs, saved['taylor']


def recal_and_forward(cfg, protocol, p2a, case, dev):
    """(batches, forward_fn) for BN recalibration: fixed pool images, plain letterbox/resize, no augmentation."""
    pz = protocol['pruning']['bn_recalibration']
    net = net_of(protocol, case)
    index, _ = p2_data.load_index(cfg)
    if net['family'] == 'yolo':
        import p2b_yolo as Y
        names = Y.sample_names(index, cfg, pz['batches'] * pz['batch'], pz['seed'])
        return Y.batches(cfg, p2a, index, names, pz['batch'], pz['batches'], pz['seed'], False, dev), Y.forward_fn
    import p2b_ssd as D
    annotations = read(Path(cfg['data']) / 'annotations/training.json')
    return D.recal_batches(cfg, index, annotations, net['size'], pz['batches'], pz['batch'], pz['seed'], dev), D.ssd_forward_fn


def holdout_ap(cfg, protocol, case, model_or_path, work, dev):
    """Frozen-scorer AP on adaptation-holdout500. YOLO scores a saved checkpoint, SSD an in-memory module."""
    net = net_of(protocol, case)
    if net['family'] == 'yolo':
        import p2b_yolo as Y
        predictor = Y.native_predictor(cfg, net, size_of(protocol, case), model_or_path)
        return Y.holdout_accuracy(cfg, predictor, holdout(cfg), work)
    import p2b_ssd as D
    import p2b_yolo as Y
    model = model_or_path if not isinstance(model_or_path, (str, Path)) else D.load_any(model_or_path)
    return Y.holdout_accuracy(cfg, D.NativePredictor(model, dev, Y.categories(cfg), net['size']), holdout(cfg), work)


def save_net(protocol, case, model, path, source_ckpt, meta):
    if is_yolo(protocol, case):
        from p2b_yolo import save_checkpoint
        return save_checkpoint(model, path, source_ckpt, meta)
    from p2b_ssd import save_model
    return save_model(model, path, meta)


def points(a, b, key='AP'):
    return 100 * (a[key] - b[key])


# ---------------------------------------------------------------- prep
def stage_holdout(cfg, protocol, work):
    receipt = p2_data.verify_receipt(cfg)
    ids = list(receipt['holdout']['ids'])
    spec = protocol['data']['holdout']
    if receipt['holdout']['seed'] != spec['seed'] or len(ids) != spec['count'] or receipt['holdout']['name'] != spec['name']:
        raise ValueError(f"Holdout receipt differs from the protocol: {receipt['holdout']['name']} {len(ids)}")
    annotations = read(Path(cfg['data']) / 'annotations/training.json')
    keep = set(ids)
    subset = {'images': [im for im in annotations['images'] if im['id'] in keep],
              'annotations': [a for a in annotations['annotations'] if a['image_id'] in keep],
              'categories': annotations['categories']}
    if len(subset['images']) != len(ids):
        raise ValueError('Training annotations miss holdout images')
    index, _ = p2_data.load_index(cfg)
    by_id = {r['id']: (n, r) for n, r in index['splits']['training'].items()}
    bad = [i for i in ids if sha(Path(cfg['data']) / 'training' / by_id[i][0]) != by_id[i][1]['sha256']]
    if bad:
        raise ValueError(f'{len(bad)} holdout image sha256 mismatches')
    path = work / 'holdout-annotations.json'
    write(path, subset)
    return {'ids': ids, 'annotations': str(path), 'annotation_count': len(subset['annotations']),
            'seed': spec['seed'], 'name': spec['name'], 'pool_images': receipt['counts']['training'] - len(ids),
            'use': spec['use']}


def stage_overlay(cfg, protocol, work):
    from p2_train import stage_torch_pruning_import
    value = stage_torch_pruning_import(cfg, protocol, work)
    value['scope'] = 'Torch-Pruning 1.6.1 import from the --target overlay + DependencyGraph smoke (P2b prerequisite)'
    return value


# ---------------------------------------------------------------- sensitivity
def stage_convert(cfg, protocol, case, work, dev):
    import p2b_prune as P
    from copy import deepcopy
    net = net_of(protocol, case)
    size = net['size']
    pz = protocol['pruning']
    if net['family'] == 'yolo':
        import p2b_yolo as Y
        from models import preprocess
        original, ckpt = Y.load_model(cfg['weights'][net['weights']])
        original = original.to(dev)
        model = deepcopy(original)
        converted = P.convert_c2f_to_v2(model)
        rows, images = Y.holdout_images(cfg, holdout(cfg))
        import torch
        real = [torch.from_numpy(preprocess(im, net['weights'], size)).to(dev) for im in images[:2]]
        gate = P.conversion_gate(original, model, size, dev, pz['conversion_tolerance'], real)
    else:
        import p2b_ssd as D
        original, ckpt = D.load_dense(cfg['weights'][net['weights']]).to(dev), None
        model, converted = original, []
        gate = {'not_applicable': 'SSDLite has no chunk-based blocks; dense-v2 = dense module'}
    graph = P.build_graph(model, size, dev)
    specs, skipped = P.enumerate_groups(model, graph)
    stages = {s for sp in specs for s in sp.stages}
    expected = set(net['sensitivity_stages']) | set(net.get('sensitivity_excluded', []))
    if stages != expected:
        raise ValueError(f'Prunable stage set differs from the protocol: missing {sorted(expected - stages)}, '
                         f'extra {sorted(stages - expected)}')
    _, reasons = P.protection(model)
    macs, params = P.macs_params(model, size, dev)
    dmacs, dparams = P.macs_params(original, size, dev)
    saved = save_net(protocol, case, model, work / 'dense-v2.pt', ckpt, {'role': 'dense-v2', 'converted': converted})
    write(work / 'groups.json', [vars(s) for s in specs])
    return {'checkpoint': saved['path'], 'checkpoint_record': saved, 'converted_modules': converted,
            'conversion_gate': gate, 'groups': len(specs), 'prunable_channels': sum(s.channels for s in specs),
            'skipped_groups': skipped, 'protected': reasons, 'stages': sorted(stages), 'dense_macs': dmacs,
            'dense_params': dparams, 'dense_v2_macs': macs, 'dense_v2_params': params, 'size': size,
            'graph_mode': 'eval-mode DepGraph trace (both YOLO26 head branches coupled)'}


def stage_importance(cfg, protocol, p2a, case, work, dev):
    import torch
    import p2b_prune as P
    net = net_of(protocol, case)
    pz = protocol['pruning']
    model, _ = load_start(protocol, case, sens(cfg, case['network'], 'convert')['checkpoint'])
    model = model.to(dev)
    index, _ = p2_data.load_index(cfg)
    if net['family'] == 'yolo':
        import p2b_yolo as Y
        model.args = Y.hyp(cfg, p2a)
        Y.trainable(model)
        names = Y.sample_names(index, cfg, pz['importance_batches'] * pz['importance_batch'], pz['importance_seed'])
        data = Y.batches(cfg, p2a, index, names, pz['importance_batch'], pz['importance_batches'], pz['importance_seed'],
                         True, dev)
        loss = Y.loss_fn
    else:
        import p2b_ssd as D
        for p in model.parameters():
            p.requires_grad_(True)
        annotations = read(Path(cfg['data']) / 'annotations/training.json')
        data = D.importance_batches(cfg, index, annotations, net['size'], pz['importance_batches'],
                                    pz['importance_batch'], pz['importance_seed'], dev)
        loss = D.ssd_loss_fn
    acc = P.accumulate_taylor(model, loss, data)
    graph = P.build_graph(model, net['size'], dev)
    specs, _ = P.enumerate_groups(model, graph)
    fallbacks = []
    taylor = P.group_importance(model, graph, specs, 'taylor', fallbacks)
    magnitude = P.group_importance(model, graph, specs, 'magnitude')
    path = work / 'importance.pt'
    torch.save({'taylor': taylor, 'magnitude': magnitude, 'specs': [vars(s) for s in specs]}, path)

    def spearman(a, b):
        ra, rb = a.argsort().argsort().float(), b.argsort().argsort().float()
        return float(torch.corrcoef(torch.stack([ra, rb]))[0, 1]) if len(a) > 1 else 1.0
    per_group = {s.root: {'channels': s.channels, 'taylor_vs_l2_spearman': spearman(taylor[s.root], magnitude[s.root])}
                 for s in specs}
    return {'importance_file': str(path), 'accumulation': acc, 'batches': len(data), 'method': pz['importance'],
            'taylor_fallback_to_l2': fallbacks,
            'diagnostic': pz['diagnostic_importance'], 'per_group': per_group}


def stage_holdout_dense(cfg, protocol, p2a, case, work, dev):
    import p2b_prune as P
    net = net_of(protocol, case)
    dense_v2 = sens(cfg, case['network'], 'convert')['checkpoint']
    out = {'untouched': holdout_ap(cfg, protocol, case, cfg['weights'][net['weights']], work / 'u', dev),
           'dense_v2': holdout_ap(cfg, protocol, case, dense_v2, work / 'v2', dev)}
    model, ckpt = load_start(protocol, case, dense_v2)
    model = model.to(dev)
    data, fwd = recal_and_forward(cfg, protocol, p2a, case, dev)
    out['recalibration'] = P.bn_recalibrate(model, data, fwd)
    target = work / 'dense-v2-recal.pt'
    save_net(protocol, case, model, target, ckpt, {'role': 'dense-v2 + BN recalibration (diagnostic)'})
    out['dense_v2_recal'] = holdout_ap(cfg, protocol, case, target if is_yolo(protocol, case) else model, work / 'v2r', dev)
    target.unlink()
    d = points(out['dense_v2']['accuracy'], out['untouched']['accuracy'])
    out['conversion_parity_points'] = d
    if abs(d) > protocol['evaluation']['export_max_ap_difference_points']:
        raise ValueError(f'dense-v2 holdout AP differs from the untouched model by {d:.3f} points')
    return out


def prune_once(cfg, protocol, p2a, case, plan, work, dev, base_path, meta, keep=True):
    """masked-equivalence -> physical prune -> BN recalibration -> save -> holdout AP (before/after recalibration)."""
    import p2b_prune as P
    pz = protocol['pruning']
    size = net_of(protocol, case)['size']
    model, ckpt = load_start(protocol, case, base_path)
    model = model.to(dev)
    pruned, eq = P.masked_equivalence(model, plan, size, dev, pz['masked_equivalence_tolerance'])
    macs, params = P.macs_params(pruned, size, dev)
    out = {'masked_equivalence': eq, 'macs': macs, 'params': params}
    raw = work / 'pruned-raw.pt'
    save_net(protocol, case, pruned, raw, ckpt, dict(meta, bn='not recalibrated'))
    out['holdout_before_recal'] = holdout_ap(cfg, protocol, case, raw if is_yolo(protocol, case) else pruned, work / 'raw', dev)
    raw.unlink()
    data, fwd = recal_and_forward(cfg, protocol, p2a, case, dev)
    out['recalibration'] = P.bn_recalibrate(pruned, data, fwd)
    path = work / 'pruned.pt'
    out['checkpoint_record'] = save_net(protocol, case, pruned, path, ckpt, dict(meta, bn='recalibrated'))
    out['holdout'] = holdout_ap(cfg, protocol, case, path if is_yolo(protocol, case) else pruned, work / 'recal', dev)
    if keep:
        out['checkpoint'] = str(path)
    else:
        path.unlink()
    return out


def stage_sensitivity(cfg, protocol, p2a, case, stage_name, work, dev):
    import p2b_prune as P
    pz = protocol['pruning']
    net = case['network']
    base = sens(cfg, net, 'convert')['checkpoint']
    model, _ = load_start(protocol, case, base)
    specs, imp = specs_and_importance(protocol, cfg, net, model.to(dev), net_of(protocol, case)['size'], dev)
    plan = P.allocate(specs, imp, None, {}, 1.0, pz['round_to'], only_stages=[stage_name],
                      fixed_ratio=pz['sensitivity_ratio'])
    rows, by_stage = P.plan_summary(specs, plan, {}, 1.0)
    reference = sens(cfg, net, 'holdout-dense')
    out = {'stage': stage_name, 'ratio': pz['sensitivity_ratio'], 'groups_pruned': len(plan),
           'channels_removed': sum(len(v) for v in plan.values()), 'plan': plan,
           'groups': [r for r in rows if stage_name in r['stages']]}
    if not plan:
        out.update(noop=True, drop_points=0.0, note=f"no group touching {stage_name} can lose 25% at round_to={pz['round_to']}")
        return out
    res = prune_once(cfg, protocol, p2a, case, plan, work, dev, base, {'role': f'sensitivity {stage_name}'}, keep=False)
    dense_macs = sens(cfg, net, 'convert')['dense_v2_macs']
    out.update(res, noop=False, mac_reduction=1 - res['macs'] / dense_macs,
               drop_points=points(reference['dense_v2_recal']['accuracy'], res['holdout']['accuracy']),
               drop_small_points=points(reference['dense_v2_recal']['accuracy'], res['holdout']['accuracy'], 'APsmall'),
               reference='dense-v2 + BN recalibration (holdout-dense)')
    return out


def stage_caps(cfg, protocol, case):
    pz = protocol['pruning']
    root = C.case_root(cfg, case['id'])
    table, caps = [], {}
    for s in net_of(protocol, case)['sensitivity_stages']:
        r = require(root, f'stage.{s}')
        sensitive = r['drop_points'] > pz['sensitivity_drop_points']
        caps[s] = pz['sensitive_cap'] if sensitive else pz['default_cap']
        table.append({'stage': s, 'drop_points': r['drop_points'], 'noop': r['noop'], 'channels_removed': r['channels_removed'],
                      'mac_reduction': r.get('mac_reduction'), 'cap': caps[s], 'sensitive': sensitive})
    return {'caps': caps, 'default_cap': pz['default_cap'], 'table': table,
            'rule': f"stage loses > {pz['sensitivity_drop_points']} AP points at {pz['sensitivity_ratio']:.0%} -> cap "
                    f"{pz['sensitive_cap']}, else {pz['default_cap']} (replaces the YOLO26s prior, design 4.2)"}


# ---------------------------------------------------------------- prune
def stage_level(cfg, protocol, p2a, case, level, work, dev):
    import p2b_prune as P
    pz = protocol['pruning']
    net = case['network']
    size = net_of(protocol, case)['size']
    base = sens(cfg, net, 'convert')['checkpoint']
    caps_receipt = sens(cfg, net, 'caps')
    model, _ = load_start(protocol, case, base)
    model = model.to(dev)
    specs, imp = specs_and_importance(protocol, cfg, net, model, size, dev)
    target = protocol['levels'][level]
    rx = pz['cap_relaxation']
    plan, info = P.plan_for_mac_target_relaxed(model, specs, imp, target, caps_receipt['caps'], caps_receipt['default_cap'],
                                               pz['round_to'], size, dev, pz['bisection_iterations'], rx['step'], rx['max'])
    rows, by_stage = P.plan_summary(specs, plan, info['caps_used'], info['non_sensitive_cap_used'])
    write(work / 'plan.json', {'plan': plan, 'groups': rows, 'by_stage': by_stage})
    res = prune_once(cfg, protocol, p2a, case, plan, work, dev, base, {'role': f'{net} {level}', 'target_mac_reduction': target})
    reference = sens(cfg, net, 'holdout-dense')
    res.update(level=level, target_mac_reduction=target, search=info, by_stage=by_stage, reachable=info['reachable'],
               params_reduction=1 - res['params'] / info['dense_params'],
               drop_points_vs_dense_v2=points(reference['dense_v2']['accuracy'], res['holdout']['accuracy']),
               drop_small_points_vs_dense_v2=points(reference['dense_v2']['accuracy'], res['holdout']['accuracy'], 'APsmall'))
    return res


def export_net(cfg, protocol, case, checkpoint, work, dev, size=None):
    """Export + output-contract check on one holdout image (ORT CPU, models.prediction_rows)."""
    import numpy as np
    import p2b_prune as P
    from models import ort_session, preprocess, prediction_rows
    net = net_of(protocol, case)
    size = size or size_of(protocol, case)
    name = net['weights'] if net['family'] == 'yolo' else 'ssdlite320'
    model, _ = load_start(protocol, case, checkpoint)
    macs, params = P.macs_params(model.to(dev), size, dev)
    if net['family'] == 'yolo':
        from p2_eval import export
        value = export(cfg, eval_protocol(protocol, size), net['weights'], Path(checkpoint), work)
    else:
        import p2b_ssd as D
        value = D.export_ssd(model, work, size)
        value.update(graph_sha256=sha(value['graph']), checkpoint=str(checkpoint), checkpoint_sha256=sha(checkpoint),
                     contract={'opset': 18, 'outputs': ['boxes', 'scores', 'labels'], 'nms': 'torchvision postprocess'})
    import p2b_yolo as Y
    rows, images = Y.holdout_images(cfg, holdout(cfg))
    session = ort_session(value['graph'], 4)
    out = session.run(None, {session.get_inputs()[0].name: preprocess(images[0], name, size)})
    if net['family'] == 'yolo' and (np.asarray(out[0]).ndim != 3 or np.asarray(out[0]).shape[-1] != 6):
        raise ValueError(f'Exported graph is not embedded-NMS [1,N,6]: {np.asarray(out[0]).shape}')
    detections = prediction_rows(out, name, size, images[0], rows[0]['id'], Y.categories(cfg))
    value.update(macs=macs, params=params, size=size, model=name,
                 contract_check={'output_shapes': [list(np.asarray(o).shape) for o in out],
                                 'prediction_rows_on_holdout_image': len(detections)})
    return value


def stage_prune_export(cfg, protocol, case, which, work, dev):
    net = net_of(protocol, case)
    if which == 'dense':
        path = cfg['weights'][net['weights']]
    elif which == 'dense-v2':
        path = sens(cfg, case['network'], 'convert')['checkpoint']
    else:
        path = require(C.case_root(cfg, case['id']), f'level.{which}')['checkpoint']
    value = export_net(cfg, protocol, case, path, work, dev)
    value['variant'] = which
    return value


def stage_latency(cfg, protocol, case, work):
    import p2b_latency as L
    import p2b_yolo as Y
    lz = protocol['pruning']['latency']
    net = net_of(protocol, case)
    root = C.case_root(cfg, case['id'])
    variants = {v: require(root, f'export.{v}')['graph'] for v in ['dense', 'dense-v2'] + net['levels']}
    rows, images = Y.holdout_images(cfg, holdout(cfg))
    pinned = L.pin_threads(lz['threads'])
    name = net['weights'] if net['family'] == 'yolo' else 'ssdlite320'
    result, order = L.measure(variants, name, net['size'], images[:lz['images']], [r['id'] for r in rows[:lz['images']]],
                              Y.categories(cfg), lz['threads'], lz['hint'], lz['rounds'], lz['warmup'], lz['seed'], work)
    ref = result['dense-v2']['median_ms']
    for v in result.values():
        v['ratio_vs_dense_v2'] = v['median_ms'] / ref
    for f in work.glob('*.bin'):
        f.unlink()  # IR weights are re-derivable from the hashed ONNX graphs; keep only the XML (inode/space light)
    return {'variants': result, 'round_orders': order, 'pinned_cpus': pinned, 'hint': lz['hint'],
            'threads': lz['threads'], 'images': lz['images'], 'scope': 'quick estimate for gate D4 (holdout images)'}


def stage_gate(cfg, protocol, case):
    pz, lz = protocol['pruning'], protocol['pruning']['latency']
    net_name = case['network']
    root = C.case_root(cfg, case['id'])
    lat = require(root, 'latency')['variants']
    rows, passing = [], []
    for lv in net_of(protocol, case)['levels']:
        r = require(root, f'level.{lv}')
        ratio = lat[lv]['ratio_vs_dense_v2']
        row = {'level': lv, 'achieved_mac_reduction': r['search']['achieved_reduction'], 'params': r['params'],
               'macs': r['macs'], 'holdout_AP_before_recal': r['holdout_before_recal']['accuracy']['AP'],
               'holdout_AP': r['holdout']['accuracy']['AP'], 'drop_points_vs_dense_v2': r['drop_points_vs_dense_v2'],
               'latency_ms': lat[lv]['median_ms'], 'latency_ratio_vs_dense_v2': ratio,
               'meets_advisory_ratio': ratio <= lz['advisory_ratio'], 'faster_than_dense_v2': ratio < lz['max_ratio_for_recovery'],
               'reachable': r['reachable'], 'non_sensitive_cap_used': r['search']['non_sensitive_cap_used']}
        if row['faster_than_dense_v2'] and row['reachable']:
            passing.append(lv)
        rows.append(row)
    collapse = next(r for r in rows if r['level'] == pz['collapse_level'])
    value = {'table': rows, 'levels_passing': passing, 'dense_v2_ms': lat['dense-v2']['median_ms'],
             'dense_ms': lat['dense']['median_ms'], 'conversion_latency_ratio': lat['dense-v2']['median_ms'] / lat['dense']['median_ms'],
             'rules': {'collapse': f"{pz['collapse_level']} after BN recalibration loses > {pz['collapse_gate_points']} holdout AP points vs dense-v2 -> stop P2b",
                       'reachability': 'a level whose MAC target is unreachable even after the predeclared cap relaxation is a curve point only (no recovery)',
                       'latency': f"recovery only for levels with OV {lz['hint']} {lz['threads']}-thread median < {lz['max_ratio_for_recovery']}x dense-v2; "
                                  f"the design's <= {lz['advisory_ratio']}x bar is reported, not required (decision Q7)"}}
    if collapse['drop_points_vs_dense_v2'] > pz['collapse_gate_points']:
        raise ValueError(f"Collapse gate: {pz['collapse_level']} loses {collapse['drop_points_vs_dense_v2']:.2f} points; inspect caps before recovery")
    if not passing:
        raise ValueError('Latency gate: no pruning level is faster than dense-v2')
    return value


# ---------------------------------------------------------------- recipe qualification and training
def grid_item(protocol, net, gid):
    return next(g for g in protocol['recovery']['qualification'][net]['grid'] if g['id'] == gid)


def start_checkpoint(cfg, protocol, case):
    kind, net = case['kind'], case['network']
    if kind == 'rqual':
        level = protocol['recovery']['qualification'][net]['level']
    elif kind in ('recover', 'recover-kd'):
        level = case['level']
    else:
        return cfg['weights'][net_of(protocol, case)['weights']]
    gate = pr(cfg, net, 'gate')
    if level not in gate['levels_passing']:
        raise ValueError(f'{net} {level} did not pass gate D4/collapse (passing: {gate["levels_passing"]})')
    return pr(cfg, net, f'level.{level}')['checkpoint']


def recipe(cfg, protocol, case):
    if case['kind'] == 'rqual':
        return None
    return require(C.case_root(cfg, C.rqual_case(protocol, case['network'])), 'decide')['recipe']


def stage_train(cfg, protocol, p2a, case, work, dev, gid=None):
    net = net_of(protocol, case)
    index, _ = p2_data.load_index(cfg)
    start = start_checkpoint(cfg, protocol, case)
    if case['kind'] == 'rqual':
        q = protocol['recovery']['qualification'][case['network']]
        g = grid_item(protocol, case['network'], gid)
        lr0, freeze_bn, epochs, seed, pool = g['lr0'], g['freeze_bn'], q['epochs'], q['seed'], True
    else:
        r = recipe(cfg, protocol, case)
        lr0, freeze_bn, seed, pool = r['lr0'], r['freeze_bn'], case['seed'], False
        epochs = p2a['recipe']['epochs'] if net['family'] == 'yolo' else protocol['ssd']['epochs']
    meta = {'case': case['id'], 'start': str(start), 'start_sha256': sha(start), 'lr0': lr0, 'freeze_bn': freeze_bn,
            'epochs': epochs, 'seed': seed, 'pool_without_holdout': pool}
    if net['family'] == 'yolo':
        import p2b_yolo as Y
        from p2_train import compact_batches, verify_images
        integrity = verify_images(cfg, index)
        train_index = Y.pool_index(index, cfg) if pool else index
        kd_cfg, teacher = None, None
        if case['kind'] == 'recover-kd':
            kd_cfg = Y.kd_a_config(p2a, seed)
            teacher = cfg['weights'][protocol['kd']['teachers'][case['teacher']]]
        summary, trainer, batches = Y.run_recovery(cfg, p2a, checkpoint=start, seed=seed, lr0=lr0, freeze_bn=freeze_bn,
                                                   epochs=epochs, work=work, index=train_index, kd_cfg=kd_cfg,
                                                   teacher=teacher, meta=meta)
        write(work / 'batches.json', compact_batches(batches))
        audit = trainer.audit
        return dict(meta, integrity=integrity, train=summary, checkpoint=str(work / 'student.pt'), kd_config=audit.get('kd_config'),
                    teacher=str(teacher) if teacher else None, epochs_log=audit['epochs'],
                    initial_student_sha256=audit['initial_student_sha256'], frozen_bn_verified=audit.get('frozen_bn_verified', False),
                    initial_parameter_count=audit.get('initial_parameter_count'),
                    clipped_steps=sum(rw['student_grad_norm'] > 10.0 for rw in audit['gradient_checks']))
    import p2b_ssd as D
    annotations = read(Path(cfg['data']) / 'annotations/training.json')
    records = D.pool_records(cfg, index, pool)
    model, _ = load_start(protocol, case, start)
    rec = dict(protocol['ssd'], size=net['size'])
    model, summary = D.train(cfg, model=model, records=records, targets=D.coco_targets(annotations), recipe=rec, lr0=lr0,
                             freeze_bn=freeze_bn, epochs=epochs, seed=seed, work=work, device=dev)
    saved = D.save_model(model, work / 'student.pt', meta)
    return dict(meta, train=summary, checkpoint=saved['path'], checkpoint_record=saved)


def stage_rqual_holdout(cfg, protocol, case, gid, work, dev):
    path = require(C.case_root(cfg, case['id']), f'train.{gid}')['checkpoint']
    value = holdout_ap(cfg, protocol, case, path, work, dev)
    value['checkpoint'] = path
    return value


def stage_decide(cfg, protocol, case):
    q = protocol['recovery']['qualification'][case['network']]
    root = C.case_root(cfg, case['id'])
    table = []
    for g in q['grid']:
        acc = require(root, f"holdout.{g['id']}")['accuracy']
        table.append({'id': g['id'], 'lr0': g['lr0'], 'freeze_bn': g['freeze_bn'], 'AP': acc['AP'], 'APsmall': acc['APsmall']})
    best = max(r['AP'] for r in table)
    near = [r for r in table if 100 * (best - r['AP']) <= q['tie_points']]
    chosen = sorted(near, key=lambda r: (not r['freeze_bn'], r['lr0']))[0]
    value = {'table': table, 'best_AP': best, 'tie_candidates': [r['id'] for r in near], 'chosen': chosen['id'],
             'recipe': {'lr0': chosen['lr0'], 'freeze_bn': chosen['freeze_bn']}, 'rule': q['rule'],
             'metric': 'holdout500 native AP (frozen scorer); development1000 not used'}
    if case['network'] != 'ssdlite':
        dense = read(C.p2a_root(cfg, protocol['p2a']['recipe_case']) / 'completed' / f"{protocol['p2a']['recipe_stage']}.json")['recipe']
        value['dense_control_recipe'] = dense
        value['matches_dense_control_recipe'] = dense == value['recipe']
        value['note'] = ('If the recovery recipe differs from the dense control recipe, run the optional c2-<net>-s<seed> '
                         'cases (dense model, recovery recipe) to separate recipe and pruning effects.')
    return value


def trained_checkpoint(cfg, protocol, case):
    root = C.case_root(cfg, case['id'])
    if case['kind'] == 'evaluate':
        return sens(cfg, case['network'], 'convert')['checkpoint']
    if case['kind'] == 'resolution':
        return cfg['weights'][net_of(protocol, case)['weights']]
    return require(root, 'train')['checkpoint']


def stage_accuracy(cfg, protocol, case, stage, work, dev):
    net = net_of(protocol, case)
    root = C.case_root(cfg, case['id'])
    size = size_of(protocol, case)
    ev = protocol['evaluation']
    if net['family'] == 'yolo':
        from p2_eval import accuracy
        ep = eval_protocol(protocol, size)
        if stage == 'accuracy-onnx-4':
            native = require(root, 'accuracy-native-4')
            value = accuracy(cfg, ep, net['weights'], Path(require(root, 'export')['graph']), 'onnx', work)
        else:
            route = 'o2o-native' if stage == 'accuracy-o2o-native-4' else 'native'
            value = accuracy(cfg, ep, net['weights'], Path(trained_checkpoint(cfg, protocol, case)), route, work)
            if route == 'o2o-native':
                value['scope'] = 'NMS-free one-to-one head, accuracy only (decision Q5); not a deployment format'
    else:
        import p2b_ssd as D
        import p2b_yolo as Y
        if stage == 'accuracy-onnx-4':
            from models import Predictor
            native = require(root, 'accuracy-native-4')
            graph = require(root, 'export')['graph']
            predictor = Predictor({'id': case['id'], 'model': 'ssdlite320', 'target': 'cpu', 'size': size}, Path(graph),
                                  'onnx', ev['threads'], Y.categories(cfg))
            value = D.dev_accuracy(cfg, predictor, work, ev['images'])
            value.update(route='onnx', backend='onnx', artifact=graph, artifact_sha256=sha(graph), bytes=Path(graph).stat().st_size)
        else:
            path = trained_checkpoint(cfg, protocol, case)
            predictor = D.NativePredictor(D.load_any(path), dev, Y.categories(cfg), size)
            value = D.dev_accuracy(cfg, predictor, work, ev['images'])
            value.update(route='native', backend='native', artifact=str(path), artifact_sha256=sha(path),
                         bytes=Path(path).stat().st_size)
    if stage == 'accuracy-onnx-4':
        value['gate'] = 'ORT FP32 export parity versus native PyTorch (candidate rejected if outside the limits)'
        ap_gate(native['accuracy'], value['accuracy'], ev['export_max_ap_difference_points'],
                ev['export_max_apsmall_difference_points'])
    return value


def stage_trained_holdout(cfg, protocol, case, work, dev):
    path = trained_checkpoint(cfg, protocol, case)
    value = holdout_ap(cfg, protocol, case, path, work, dev)
    value['scope'] = 'diagnostic only (holdout500 images are part of adaptation12000, i.e. seen in this training run)'
    return value


# ---------------------------------------------------------------- worker
def dispatch(cfg, protocol, p2a, case, stage, work):
    kind = case['kind']
    name, _, arg = stage.partition('.')
    if stage == 'holdout' and kind == 'prep':
        return stage_holdout(cfg, protocol, work)
    if stage == 'overlay':
        return stage_overlay(cfg, protocol, work)
    if stage == 'gate':
        return stage_gate(cfg, protocol, case)
    if stage == 'caps':
        return stage_caps(cfg, protocol, case)
    if stage == 'decide':
        return stage_decide(cfg, protocol, case)
    if stage == 'latency':
        return stage_latency(cfg, protocol, case, work)
    dev = device(cfg)
    if stage == 'convert':
        return stage_convert(cfg, protocol, case, work, dev)
    if stage == 'importance':
        return stage_importance(cfg, protocol, p2a, case, work, dev)
    if stage == 'holdout-dense':
        return stage_holdout_dense(cfg, protocol, p2a, case, work, dev)
    if name == 'stage':
        return stage_sensitivity(cfg, protocol, p2a, case, arg, work, dev)
    if name == 'level':
        return stage_level(cfg, protocol, p2a, case, arg, work, dev)
    if name == 'export' and kind == 'prune':
        return stage_prune_export(cfg, protocol, case, arg, work, dev)
    if name == 'train':
        return stage_train(cfg, protocol, p2a, case, work, dev, arg or None)
    if name == 'holdout' and kind == 'rqual':
        return stage_rqual_holdout(cfg, protocol, case, arg, work, dev)
    if stage == 'holdout':
        return stage_trained_holdout(cfg, protocol, case, work, dev)
    if stage == 'export':
        value = export_net(cfg, protocol, case, trained_checkpoint(cfg, protocol, case), work, dev)
        value['source'] = case['kind']
        return value
    if name.startswith('accuracy'):
        return stage_accuracy(cfg, protocol, case, stage, work, dev)
    raise ValueError(f'Unknown stage {stage}')


def worker(cfg, case, root, stage):
    protocol = C.load_protocol(cfg)
    p2a = C.load_p2a_protocol(cfg)
    if stage not in C.stage_sequence(protocol, case):
        raise ValueError('Stage does not belong to the case')
    allocation_gate(protocol['slurm']['min_cpus'])
    if C.identity(cfg, case) != read(root / 'identity.json'):
        raise ValueError('Inputs, runtime or settings changed')
    if (root / 'completed' / f'{stage}.json').exists():
        require(root, stage)
        print('Already passed:', stage, flush=True)
        return
    work = root / 'attempts' / stage / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-' + uuid.uuid4().hex[:8])
    work.mkdir(parents=True, exist_ok=False)
    report = {'status': 'running', 'stage': stage, 'case': case['id'], 'work': str(work)}
    write(work / 'status.json', report)
    started = time.monotonic()
    try:
        import p2b_modules  # noqa: F401  (pickled pruned YOLO checkpoints reference p2b_modules.C2fV2)
        report['hardware'] = configure_worker(cfg, protocol, C.stage_threads(protocol, stage))
        value = dispatch(cfg, protocol, p2a, case, stage, work)
        report.update(value, status='passed', seconds=time.monotonic() - started)
        report['outputs'] = {str(p): sha(p) for p in work.rglob('*') if p.is_file() and p.name != 'status.json'}
        write(work / 'status.json', report)
        write(root / 'completed' / f'{stage}.json', report)
    except Exception as error:
        report.update(status='failed', error=str(error), traceback=traceback.format_exc(), seconds=time.monotonic() - started)
        write(work / 'status.json', report)
        raise


# ---------------------------------------------------------------- summaries
SUMMARY_KEYS = ('accuracy', 'recipe', 'chosen', 'caps', 'levels_passing', 'graph', 'checkpoint', 'macs', 'params',
                'drop_points', 'drop_points_vs_dense_v2', 'target_mac_reduction', 'conversion_parity_points')


def summarize(cfg, case, root):
    protocol = C.load_protocol(cfg)
    rows = []
    for stage in C.stage_sequence(protocol, case):
        row = {'stage': stage, 'status': 'incomplete'}
        try:
            value = require(root, stage)
            row['status'] = 'passed'
            for key in SUMMARY_KEYS:
                if key in value:
                    row[key] = value[key]
            if stage.startswith('level.'):
                row['achieved_mac_reduction'] = value['search']['achieved_reduction']
                row['holdout'] = value['holdout']['accuracy']
                row['holdout_before_recal'] = value['holdout_before_recal']['accuracy']
            if stage == 'latency':
                row['latency'] = {k: {'median_ms': v['median_ms'], 'ratio': v['ratio_vs_dense_v2']} for k, v in value['variants'].items()}
            if stage == 'train':
                row['batch_hash_list_sha256'] = value['train']['batch_hash_list_sha256']
                row['wall_seconds'] = value['train']['wall_seconds']
            if stage in ('holdout',) or stage.startswith('holdout.'):
                row['holdout'] = value['accuracy']
        except Exception as error:
            row['reason'] = str(error)
        rows.append(row)
    summary = {'status': 'passed' if all(r['status'] == 'passed' for r in rows) else 'partial', 'case': case,
               'stages': rows, 'AP_units': 'accuracy 0-1; deltas in AP points',
               'selection': 'development1000 only through the frozen scorer on final-epoch checkpoints; holdout500 for '
                            'sensitivity, pre-recovery screening and recipe qualification; CPU timing in p2_eval_cpu_20261024'}
    write(root / 'summary.json', summary)
    return summary


def study_table(cfg):
    protocol = C.load_protocol(cfg)
    fmt = (lambda v: '' if v is None else f'{100 * v:.2f}')
    lines = ['| Case | Stage | Status | AP | AP-small | Note |', '|---|---|---|---:|---:|---|']
    curve = []
    for case in protocol['cases']:
        path = C.case_root(cfg, case['id']) / 'summary.json'
        if not path.exists():
            lines.append(f"| {case['id']} | - | not run | | | |")
            continue
        for r in read(path)['stages']:
            a = r.get('accuracy') or r.get('holdout') or {}
            note = r.get('reason', '')[:120] if r['status'] != 'passed' else ''
            if r['status'] == 'passed':
                if 'caps' in r:
                    note = 'sensitive: ' + ', '.join(s for s, c in r['caps'].items() if c < protocol['pruning']['default_cap'])
                elif 'levels_passing' in r:
                    note = f"levels passing: {r['levels_passing']}"
                elif 'recipe' in r:
                    note = f"recipe {r['recipe']}"
                elif 'achieved_mac_reduction' in r:
                    note = f"MACs -{100 * r['achieved_mac_reduction']:.1f}%, holdout AP before recal {fmt(r['holdout_before_recal']['AP'])}"
                    curve.append({'network': case.get('network'), 'level': r['stage'].split('.', 1)[1], 'macs': r.get('macs'),
                                  'params': r.get('params'), 'mac_reduction': r['achieved_mac_reduction'],
                                  'holdout_AP_recal': r['holdout']['AP'], 'holdout_AP_raw': r['holdout_before_recal']['AP']})
                elif 'drop_points' in r:
                    note = f"drop {r['drop_points']:+.2f} pts (holdout)"
                elif r['stage'].startswith(('holdout', 'holdout.')):
                    note = 'holdout500'
            lines.append(f"| {case['id']} | {r['stage']} | {r['status']} | {fmt(a.get('AP'))} | {fmt(a.get('APsmall'))} | {note} |")
    write(C.study_root(cfg) / 'results' / 'p2b-curve.json',
          {'rows': curve, 'scope': 'pre-recovery holdout500 points; recovered development AP and CPU latency come from the summaries and p2_eval_cpu_20261024'})
    text = ('# p2b-pruning-20261024 results\n\nAP rows: development1000 (frozen scorer) for accuracy-* stages, '
            'adaptation-holdout500 for holdout/sensitivity/level stages. CPU deployment latency is measured in '
            'p2_eval_cpu_20261024 (stud-3).\n\n' + '\n'.join(lines) + '\n')
    out = C.study_root(cfg) / 'results' / 'study-summary.md'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding='utf-8')
    return out


# ---------------------------------------------------------------- orchestration
def stage_env(cfg, protocol, stage):
    threads = str(C.stage_threads(protocol, stage))
    env = dict(os.environ, OMP_NUM_THREADS=threads, MKL_NUM_THREADS=threads, OPENBLAS_NUM_THREADS=threads,
               NUMEXPR_NUM_THREADS=threads, YOLO_AUTOINSTALL='false', YOLO_OFFLINE='true', PYTHONHASHSEED='0')
    site = str(Path(cfg['pruning_overlay']) / 'site')
    env['PYTHONPATH'] = site + (os.pathsep + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
    return env


def suite(cfg, case, settings_path):
    protocol = C.load_protocol(cfg)
    allocation_gate(protocol['slurm']['min_cpus'])
    root = C.case_root(cfg, case['id'])
    root.mkdir(parents=True, exist_ok=True)
    frozen = C.identity(cfg, case)
    if (root / 'identity.json').exists():
        if read(root / 'identity.json') != frozen:
            raise ValueError('Case identity changed; use a new study root')
    else:
        write(root / 'identity.json', frozen)
    descriptor = os.open(root / 'running.lock', os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.write(descriptor, str(os.getpid()).encode())
    os.close(descriptor)
    try:
        for stage in C.stage_sequence(protocol, case):
            command = [sys.executable, '-u', str(Path(__file__).resolve()), '--settings', str(settings_path),
                       '--case', case['id'], '--mode', 'worker', '--stage', stage]
            log = root / 'logs' / (stage + '-' + uuid.uuid4().hex[:8] + '.log')
            log.parent.mkdir(exist_ok=True)
            started = time.time()
            with log.open('w', encoding='utf-8') as output:
                code = subprocess.run(command, env=stage_env(cfg, protocol, stage), stdout=output,
                                      stderr=subprocess.STDOUT).returncode
            print(f"{'PASS' if code == 0 else 'FAILED'} {case['id']} {stage} {time.time() - started:.0f}s log: {log}", flush=True)
            if code != 0 and stage in protocol.get('stop_on_failure', []):
                break
        return summarize(cfg, case, root)
    finally:
        (root / 'running.lock').unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--settings', type=Path, required=True)
    parser.add_argument('--case', action='append', default=[])
    parser.add_argument('--mode', choices=['plan', 'suite', 'all', 'worker', 'summarize'], default='plan')
    parser.add_argument('--stage')
    parser.add_argument('--verbose', action='store_true')
    args = parser.parse_args()
    cfg = read(args.settings)
    protocol = C.load_protocol(cfg)
    if args.mode == 'plan':
        print(C.plan_text(protocol, args.verbose))
        return
    if args.mode == 'summarize':
        for cid in args.case or [c['id'] for c in protocol['cases']]:
            root = C.case_root(cfg, cid)
            if root.exists():
                print(cid, summarize(cfg, C.case_by_id(protocol, cid), root)['status'])
        print(study_table(cfg))
        return
    if not args.case:
        parser.error('--case is required for suite/all/worker')
    if args.mode == 'worker':
        if len(args.case) != 1 or not args.stage:
            parser.error('worker needs exactly one --case and --stage')
        case = C.case_by_id(protocol, args.case[0])
        worker(cfg, case, C.case_root(cfg, case['id']), args.stage)
        return
    statuses = {}
    for cid in args.case:
        case = C.case_by_id(protocol, cid)
        try:
            statuses[cid] = suite(cfg, case, args.settings.resolve())['status']
        except Exception as error:
            statuses[cid] = f'error: {error}'
            traceback.print_exc()
        print('CASE', cid, statuses[cid], flush=True)
        if args.mode == 'suite' or (statuses[cid] != 'passed' and cfg.get('stop_after_failed_case', True)):
            break
    study_table(cfg)
    write(C.study_root(cfg) / 'results' / f"status-{os.environ.get('SLURM_JOB_ID', 'local')}.json", statuses)
    print('STUDY', statuses, flush=True)
    if any(v != 'passed' for v in statuses.values()):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
