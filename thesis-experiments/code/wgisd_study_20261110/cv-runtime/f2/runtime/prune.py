"""WGISD 5-fold CV variant of the gradual structured pruning and KD runtime (prune-runtime-dkd), one copy per fold root.

CV changes: (1) sensitivity caps are not re-measured on the held-out fold; config pruning.caps_override fixes them to the
step-5 values; (2) recovery and dense-KD keep the final-epoch EMA (config selection); (3) KD teachers per arm come from
config (networks.<net>.kd_teachers; dense_kd.students.<arm>.teacher_tag), so the YOLO26m teacher arms get distinct tags.

Original description:

Stages (one process per network lane):
  prune    dense seed-42 WGISD checkpoint -> C2f->v2 conversion gate -> single-stage sensitivity on validation -> relative caps
           -> 4-step trajectory (Taylor importance on training images, cumulative-capped MAC targets, widths rounded to 32,
           masked-equivalence gate, BN recalibration, fine-tuning between steps) -> pruning/<net>/pruned.pt + receipt.
  recover  100-epoch recovery of the pruned checkpoint: arm ft (plain fine-tuning) or kd (KD-A, dense seed-42 teacher);
           arm ctl is the extra-training control: the unpruned dense seed-42 checkpoint trained with the same recipe and seeds.
  smoke    every code path at reduced scale; gates the full runs.
  densekd  dense-KD control (prune-runtime-dkd only): an unpruned dense seed-42 checkpoint trained with KD-A from a dense seed-42
           teacher (s from itself; nano from s of its family), same recipe and batches as every other arm; dkdsmoke gates it.
  summary  stdlib table of recovered arms with the collapse verdict and KD-minus-FT differences (login node).
The official test images are never read: only the train and val rows of the split manifest are copied.
"""
import argparse
from copy import deepcopy
import math
from pathlib import Path
import shutil
import sys
from common import ROOT, allocation, config, dataset_copy, now, read, sha, tmp_root, write


class exact_fp32:
    """Strict FP32 (no TF32) for the equivalence gates only. The gates test that two graphs compute the same function;
    cuDNN's default TF32 convolutions pick different algorithms for different channel layouts and add ~1e-3 relative error,
    so they cannot resolve the 1e-5 / 1e-4 tolerances (the COCO runtimes disabled TF32 for the whole process).
    Training and validation keep the PyTorch defaults used for the dense WGISD models, so the recovery recipe is unchanged."""
    def __enter__(self):
        import torch
        self.saved = (torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32)
        torch.backends.cudnn.allow_tf32 = False; torch.backends.cuda.matmul.allow_tf32 = False
        return self
    def __exit__(self, *exc):
        import torch
        torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = self.saved
        return False


def relative_caps(table, rule, default_cap):
    """Verbatim logic of p2c_common.relative_caps (that module cannot be imported without the COCO runtime tree)."""
    rows = []
    for r in table:
        if r.get('noop') or not r.get('mac_reduction'):
            sigma = None
        else:
            drop = max(0.0, float(r['drop_points']))
            sigma = drop / (100.0 * float(r['mac_reduction'])) if rule.get('per_mac', True) else drop
        rows.append({'stage': r['stage'], 'drop_points': r['drop_points'], 'mac_reduction': r.get('mac_reduction'),
                     'noop': bool(r.get('noop')), 'sigma': sigma})
    sigmas = sorted(x['sigma'] for x in rows if x['sigma'] is not None)
    if sigmas:
        n = len(sigmas)
        median = sigmas[n // 2] if n % 2 else 0.5 * (sigmas[n // 2 - 1] + sigmas[n // 2])
    else:
        median = 0.0
    tiers = sorted(rule['tiers'], key=lambda t: -t['min_ratio'])
    candidates = []
    for x in rows:
        x['ratio_to_median'] = (x['sigma'] / median) if (x['sigma'] is not None and median > 0) else None
        x['cap'], x['tier'] = default_cap, None
        if x['ratio_to_median'] is None or float(x['drop_points']) <= rule['min_drop_points']:
            continue
        for t in tiers:
            if x['ratio_to_median'] >= t['min_ratio']:
                candidates.append((x, t))
                break
    budget = int(math.floor(rule['max_capped_fraction'] * len(sigmas)))
    candidates.sort(key=lambda xt: (-xt[0]['ratio_to_median'], -float(xt[0]['drop_points']), xt[0]['stage']))
    for rank, (x, t) in enumerate(candidates):
        if rank < budget:
            x['cap'], x['tier'] = t['cap'], t['min_ratio']
        else:
            x['tier_not_applied_budget'] = t['min_ratio']
    caps = {x['stage']: x['cap'] for x in rows}
    return caps, {'rows': rows, 'median_sigma': median, 'budget': budget, 'candidates': len(candidates)}


def dense_receipt(tag):
    r = read(ROOT / 'training' / tag / 'receipt.json'); s = r['selected']
    if r['status'] != 'passed' or r.get('smoke') or sha(s['checkpoint']) != s['checkpoint_sha256']: raise ValueError(f'Invalid dense checkpoint: {tag}')
    return r


def level_tag(net, cfg):
    return cfg['networks'][net]['level'].lower()


def recover_tag(net, arm, seed, cfg):
    return f"{net}-{'p0' if arm == 'ctl' else level_tag(net, cfg)}-{arm}-i{cfg['size']}-s{seed}"


def passed(folder):
    folder = Path(folder)
    if not folder.exists(): return False
    receipt = folder / 'receipt.json'
    if not receipt.exists(): raise ValueError(f'Unfinished folder without receipt, inspect before recovery: {folder}')
    if read(receipt).get('status') != 'passed': raise ValueError(f'Receipt not passed: {folder}')
    print(f'{now()} skip verified {folder}', flush=True)
    return True


def hyp_namespace(recipe, yaml, device):
    from ultralytics.cfg import get_cfg
    return get_cfg(overrides=dict(recipe, data=str(yaml), model='unused.pt', device=device))


def trainable(model):
    for name, p in model.named_parameters():
        p.requires_grad_('.dfl' not in name)
    return model


def batches(h, yaml, batch_size, count, seed, augment, device):
    """Fixed, seeded batches (workers=0) of TRAINING images. augment=True: training augmentation (mosaic etc.) for the
    importance estimate; augment=False: plain square letterbox for BN recalibration (as p2b_yolo.batches)."""
    import random
    import numpy as np
    import torch
    from ultralytics.data.build import build_dataloader, build_yolo_dataset
    from ultralytics.data.utils import check_det_dataset
    data = check_det_dataset(str(yaml))
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    dataset = build_yolo_dataset(h, data['train'], batch_size, data, mode='train' if augment else 'val', rect=False, stride=32)
    loader = build_dataloader(dataset, batch=batch_size, workers=0, shuffle=bool(augment), rank=-1)
    out = []
    while len(out) < count:
        for batch in loader:
            moved = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
            moved['img'] = moved['img'].float() / 255
            out.append(moved)
            if len(out) == count: break
    return out


def loss_fn(model, batch):
    loss, _ = model.loss(batch)
    return loss.sum()


def forward_fn(model, batch):
    model(batch['img'])


def save_checkpoint(model, path, source_ckpt, meta):
    """Whole-model FP32 checkpoint loadable by YOLO()/load_checkpoint (pruned widths cannot be rebuilt from YAML)."""
    import torch
    from ultralytics import __version__
    from wtrain import load_model, state_hash
    model = deepcopy(model).float().cpu().eval()
    for p in model.parameters(): p.grad = None
    model.criterion = None
    digest = state_hash(model)
    torch.save({'model': model, 'ema': None, 'train_args': dict((source_ckpt or {}).get('train_args') or {}), 'epoch': -1,
                'version': __version__, 'wgisd_prune': meta}, path)
    if state_hash(load_model(path)[0]) != digest: raise ValueError('Checkpoint reload changed the state')
    return {'path': str(path), 'sha256': sha(path), 'state_sha256': digest, 'bytes': Path(path).stat().st_size,
            'parameters': sum(p.numel() for p in model.parameters())}


def val_ap(path, yaml, size, device, work, name):
    """Stock Ultralytics validation mAP on the validation split (the selection metric of the dense runs)."""
    import p2b_modules  # noqa: F401
    from ultralytics import YOLO
    m = YOLO(str(path)).val(data=str(yaml), imgsz=size, batch=16, split='val', device=device, plots=False, verbose=False,
                            workers=0, project=str(Path(work) / 'val'), name=name, exist_ok=True, save_json=False)
    return {'mAP50_95': float(m.box.map), 'mAP50': float(m.box.map50)}


def prune(net, smoke=False):
    hardware = allocation()
    import torch
    import torch_pruning as tp
    import p2b_prune as P
    import p2c_gradual as G
    from wtrain import load_model, train_run
    cfg = config(); pz = dict(cfg['pruning']); spec = cfg['networks'][net]; size = cfg['size']; device = cfg['device']
    if smoke: pz.update(cfg['smoke']['pruning'])
    else:
        for n in cfg['networks']:
            if read(ROOT / 'pruning' / f'smoke-{n}' / 'smoke-receipt.json')['status'] != 'passed': raise ValueError('All smoke runs must pass first')
    out = ROOT / 'pruning' / (('smoke-' if smoke else '') + net)
    if passed(out): return read(out / 'receipt.json')
    dev = torch.device('cpu' if device == 'cpu' else f'cuda:{device}')
    if dev.type == 'cuda' and (not torch.cuda.is_available() or torch.cuda.device_count() != 1): raise ValueError('Need exactly one visible GPU')
    hardware['device'] = torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'cpu'
    out.mkdir(parents=True, exist_ok=False)
    work = tmp_root() / f'prune-{out.name}'; work.mkdir(parents=True, exist_ok=False)
    yaml, counts = dataset_copy(f'prune-{out.name}', smoke)
    recipe = dict(cfg['train'], imgsz=size, device=device)
    if smoke: recipe.update(cfg['smoke']['train'])
    h = hyp_namespace(recipe, yaml, device)
    dense = dense_receipt(spec['dense_tag']); start = dense['selected']['checkpoint']
    fraction = pz.get('level_fraction_override') or spec['fraction']; k = pz['steps']
    targets = [fraction * i / k for i in range(1, k + 1)]
    recal_n = min(pz['recalibration_batches'], max(1, counts['train'] // pz['recalibration_batch']))
    meta = {'network': net, 'level': spec['level'], 'smoke': smoke, 'torch_pruning': tp.__version__, 'equivalence_gates': 'strict FP32 (TF32 off)',
            'tf32_default': {'cudnn': torch.backends.cudnn.allow_tf32, 'matmul': torch.backends.cuda.matmul.allow_tf32}}

    # 1. conversion
    model, ckpt = load_model(start); original = deepcopy(model).to(dev); model = model.to(dev)
    converted = P.convert_c2f_to_v2(model)
    with exact_fp32(): gate = P.conversion_gate(original, model, size, dev, pz['conversion_tolerance'])
    del original
    dense_macs, dense_params = P.macs_params(model, size, dev)
    widths0 = G.dense_channels(model, size, dev)
    dense_v2 = work / 'dense-v2.pt'; rec0 = save_checkpoint(model, dense_v2, ckpt, dict(meta, role='dense-v2'))
    recal = batches(h, yaml, pz['recalibration_batch'], recal_n, pz['recalibration_seed'], False, dev)
    reference = deepcopy(model); P.bn_recalibrate(reference, recal, forward_fn)
    ref_path = work / 'dense-v2-recal.pt'; save_checkpoint(reference, ref_path, ckpt, dict(meta, role='dense-v2 + BN recalibration')); del reference
    ap_dense = val_ap(dense_v2, yaml, size, device, work, 'dense-v2'); ap_ref = val_ap(ref_path, yaml, size, device, work, 'dense-v2-recal')
    write(out / 'convert.json', {'status': 'passed', 'numerics': {k: meta[k] for k in ('equivalence_gates', 'tf32_default')}, 'start': start, 'start_sha256': sha(start), 'converted_modules': converted, 'gate': gate,
                                 'dense_v2_macs': dense_macs, 'dense_v2_params': dense_params, 'groups': len(widths0), 'dense_v2': rec0,
                                 'val_dense_v2': ap_dense, 'val_dense_v2_recalibrated': ap_ref, 'recalibration_batches': recal_n})

    # 2. caps: fixed (CV, no measurement on the held-out fold) or single-stage sensitivity with relative caps
    if pz.get('caps_override') is not None:
        caps = {stage: float(pz['caps_override'].get(stage, pz['default_cap'])) for stage in spec['sensitivity_stages']}
        write(out / 'caps.json', {'status': 'passed', 'caps': caps, 'default_cap': pz['default_cap'], 'capped': {s: c for s, c in caps.items() if c < pz['default_cap']},
                                  'source': pz.get('caps_source', 'caps_override'), 'measured': False})
        del model
        stages = []
    else:
        stages = None
    if stages is None:
        model.args = h; trainable(model)
        data = batches(h, yaml, pz['importance_batch'], pz['importance_batches'], pz['importance_seed'], True, dev)
        acc = P.accumulate_taylor(model, loss_fn, data); del data
        graph = P.build_graph(model, size, dev); specs, skipped = P.enumerate_groups(model, graph); fallbacks = []
        taylor = P.group_importance(model, graph, specs, 'taylor', fallbacks); del graph
        for p in model.parameters(): p.grad = None
        model.criterion = None
        stages = spec['sensitivity_stages'][:pz['sensitivity_stage_limit']] if pz.get('sensitivity_stage_limit') else spec['sensitivity_stages']
        table = []
        for stage in stages:
            plan = P.allocate(specs, taylor, None, {}, 1.0, pz['sensitivity_round_to'], only_stages=[stage], fixed_ratio=pz['sensitivity_ratio'])
            if not plan:
                table.append({'stage': stage, 'noop': True, 'drop_points': 0.0, 'mac_reduction': None, 'channels_removed': 0}); continue
            with exact_fp32(): pruned, eq = P.masked_equivalence(model, plan, size, dev, pz['masked_equivalence_tolerance'])
            P.bn_recalibrate(pruned, recal, forward_fn); macs, _ = P.macs_params(pruned, size, dev)
            path = work / 'sens.pt'; save_checkpoint(pruned, path, ckpt, dict(meta, role=f'sensitivity {stage}')); del pruned
            ap = val_ap(path, yaml, size, device, work, 'sens'); path.unlink()
            table.append({'stage': stage, 'noop': False, 'drop_points': 100 * (ap_ref['mAP50_95'] - ap['mAP50_95']), 'mac_reduction': 1 - macs / dense_macs,
                          'channels_removed': sum(len(v) for v in plan.values()), 'val': ap, 'masked_equivalence': eq})
            print(f'{now()} sensitivity {stage} drop {table[-1]["drop_points"]:.2f} mac {table[-1]["mac_reduction"]:.4f}', flush=True)
        caps, details = relative_caps(table, pz['relative_rule'], pz['default_cap'])
        write(out / 'caps.json', {'status': 'passed', 'caps': caps, 'default_cap': pz['default_cap'], 'table': table, 'details': details,
                                  'capped': {s: c for s, c in caps.items() if c < pz['default_cap']}, 'importance': {'accumulation': acc, 'fallbacks': fallbacks},
                                  'reference': 'dense-v2 + BN recalibration, WGISD validation mAP50-95', 'skipped_groups': len(skipped)})
        del model, taylor, specs

    # 3. gradual trajectory
    current = dense_v2; steps = []; rx = pz['cap_relaxation']
    for i in range(1, k + 1):
        model, src = load_model(current); model = model.to(dev); model.args = h; trainable(model)
        seed = pz['importance_seed'] + i
        data = batches(h, yaml, pz['importance_batch'], pz['importance_batches'], seed, True, dev)
        acc = P.accumulate_taylor(model, loss_fn, data); del data
        graph = P.build_graph(model, size, dev); specs, skipped = P.enumerate_groups(model, graph); G.check_roots(specs, widths0); fallbacks = []
        taylor = P.group_importance(model, graph, specs, 'taylor', fallbacks); magnitude = P.group_importance(model, graph, specs, 'magnitude')
        rho = sorted(v for v in (G.spearman(taylor[s.root], magnitude[s.root]) for s in specs) if v == v)
        for p in model.parameters(): p.grad = None
        model.criterion = None; del graph
        plan, info = G.plan_to_target_relaxed(model, specs, taylor, widths0, dense_macs, targets[i - 1], caps, pz['default_cap'], pz['plan_round_to'],
                                              size, dev, pz['bisection_iterations'], rx['step'], rx['max'])
        if not info['reachable']: raise ValueError(f'Step {i}: cumulative MAC target {targets[i - 1]} unreachable under the caps')
        rows, widths = G.width_summary(specs, plan, widths0, pz['plan_round_to'])
        with exact_fp32(): pruned, eq = P.masked_equivalence(model, plan, size, dev, pz['masked_equivalence_tolerance'])
        macs, params = P.macs_params(pruned, size, dev)
        for r in rows:
            if r['removed_total_fraction'] > P.cap_for(next(s for s in specs if s.root == r['root']), info['caps_used'], info['non_sensitive_cap_used']) + 1e-9:
                raise ValueError(f"Cumulative cap exceeded for {r['root']}")
        recalibration = P.bn_recalibrate(pruned, recal, forward_fn)
        path = work / f'step-{i}.pt'; record = save_checkpoint(pruned, path, src, dict(meta, role=f'step {i}/{k}', target_mac_reduction=targets[i - 1]))
        ap = val_ap(path, yaml, size, device, work, f'step-{i}')
        step = {'status': 'passed', 'step': i, 'steps': k, 'target_mac_reduction': targets[i - 1], 'mac_reduction': 1 - macs / dense_macs, 'macs': macs, 'params': params,
                'start_sha256': sha(current), 'importance': {'accumulation': acc, 'seed': seed, 'taylor_fallback_to_l2': fallbacks,
                                                             'median_taylor_vs_l2_spearman': rho[len(rho) // 2] if rho else None},
                'search': {x: info[x] for x in info if x != 'trace'}, 'widths': widths, 'groups': rows, 'groups_in_plan': len(plan), 'masked_equivalence': eq,
                'recalibration': recalibration, 'checkpoint_record': record, 'val': ap, 'drop_points_vs_dense_v2_recal': 100 * (ap_ref['mAP50_95'] - ap['mAP50_95'])}
        del model, pruned, taylor, magnitude, specs
        if dev.type == 'cuda': torch.cuda.empty_cache()
        if i < k:
            g = pz['gradual']
            ft_recipe = dict(recipe, epochs=g['ft_epochs'], lr0=g['ft_lr0'], seed=g['ft_seed'] + i, close_mosaic=0)
            ft = train_run(tag=f'{out.name}-ft{i}', start=path, teacher=None, recipe=ft_recipe, yaml=yaml, counts=counts, result=out / f'ft.{i}',
                           selection='last', kd_config=None, hardware=hardware, extra={'role': f'fine-tuning between steps after step {i}', 'smoke': smoke})
            kept = work / f'ft-{i}.pt'; shutil.move(str(out / f'ft.{i}' / 'selected.pt'), kept)  # intermediate checkpoints stay node-local
            if sha(kept) != ft['selected']['checkpoint_sha256']: raise ValueError('Intermediate checkpoint changed')
            step['fine_tune'] = {'epochs': g['ft_epochs'], 'lr0': g['ft_lr0'], 'seed': g['ft_seed'] + i, 'val_AP_last': ft['last']['val_AP'], 'checkpoint_sha256': ft['selected']['checkpoint_sha256']}
            current = kept
        else:
            final = path
        write(out / f'step.{i}.json', step); steps.append(step)
        print(f'{now()} step {i}/{k} mac_reduction {step["mac_reduction"]:.4f} val {ap["mAP50_95"]:.4f}', flush=True)
    target = out / 'pruned.pt'; shutil.copyfile(final, target)
    if sha(target) != steps[-1]['checkpoint_record']['sha256']: raise ValueError('Pruned checkpoint copy differs')
    receipt = {'status': 'passed', 'network': net, 'level': spec['level'], 'fraction': fraction, 'smoke': smoke, 'checkpoint': str(target), 'checkpoint_sha256': sha(target),
               'state_sha256': steps[-1]['checkpoint_record']['state_sha256'], 'dense_tag': spec['dense_tag'], 'dense_checkpoint_sha256': dense['selected']['checkpoint_sha256'],
               'dense_v2_macs': dense_macs, 'dense_v2_params': dense_params, 'macs': steps[-1]['macs'], 'params': steps[-1]['params'], 'mac_reduction': steps[-1]['mac_reduction'],
               'val_dense_v2': ap_dense, 'val_dense_v2_recalibrated': ap_ref, 'val_pruned_before_recovery': steps[-1]['val'],
               'trajectory': [{'step': s['step'], 'mac_reduction': s['mac_reduction'], 'val_mAP50_95': s['val']['mAP50_95']} for s in steps],
               'caps_reduced': {s: c for s, c in caps.items() if c < pz['default_cap']}, 'hardware': hardware, 'finished_at': now()}
    write(out / 'receipt.json', receipt)
    shutil.rmtree(work, ignore_errors=True); shutil.rmtree(Path(yaml).parent, ignore_errors=True)
    return receipt


def recover(net, arm, seed, smoke=False):
    hardware = allocation()
    import torch
    from wtrain import train_run
    cfg = config(); spec = cfg['networks'][net]; size = cfg['size']; device = cfg['device']
    if arm not in ('ft', 'ctl', *spec['kd_teachers']): raise ValueError('Unknown arm')
    if not smoke and [net, arm, seed] not in cfg['recover_runs']: raise ValueError('Run is not in the declared run list')
    pruned = read(ROOT / 'pruning' / (('smoke-' if smoke else '') + net) / 'receipt.json')
    if pruned['status'] != 'passed' or sha(pruned['checkpoint']) != pruned['checkpoint_sha256']: raise ValueError('Pruned checkpoint not verified')
    dense = dense_receipt(spec['dense_tag'])
    if arm == 'ctl':  # extra-training control: same recipe, seeds and code path, but no channel is removed
        begin, level, reduction = dense['selected']['checkpoint'], 'P0', 0.0
    else:
        begin, level, reduction = pruned['checkpoint'], spec['level'], pruned['mac_reduction']
    tag = (f'smoke-{net}-{arm}' if smoke else recover_tag(net, arm, seed, cfg))
    result = ROOT / 'training' / tag
    if passed(result): return read(result / 'receipt.json')
    if device != 'cpu':
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1: raise ValueError('Need exactly one visible GPU')
        hardware['device'] = torch.cuda.get_device_name(0)
    torch.set_num_threads(4)
    yaml, counts = dataset_copy(tag, smoke)
    recipe = dict(cfg['train'], imgsz=size, device=device, seed=seed)
    if smoke: recipe.update(cfg['smoke']['train'])
    teacher = dense_receipt(spec['kd_teachers'][arm])['selected']['checkpoint'] if arm in spec['kd_teachers'] else None
    kd = dict(cfg['kd']['config'], init_seed=seed, mask_seed=seed + cfg['kd']['mask_seed_offset']) if teacher else None
    try:
        return train_run(tag=tag, start=begin, teacher=teacher, recipe=recipe, yaml=yaml, counts=counts, result=result, selection=cfg['selection'],
                         kd_config=kd, hardware=hardware, extra={'model': net, 'network': net, 'level': level, 'arm': arm, 'smoke': smoke,
                                                                  'teacher_tag': spec['kd_teachers'].get(arm),
                                                                  'start_checkpoint_sha256': sha(begin), 'mac_reduction': reduction})
    finally:
        shutil.rmtree(Path(yaml).parent, ignore_errors=True)


def export_check(net):
    """Smoke only: a recovered pruned model must unpickle through YOLO(), export with embedded NMS and run in ONNX Runtime."""
    import numpy as np
    import onnxruntime as ort
    import p2b_modules  # noqa: F401
    from ultralytics import YOLO
    cfg = config(); size = cfg['size']
    r = read(ROOT / 'training' / f'smoke-{net}-kd' / 'receipt.json')
    work = tmp_root() / f'export-smoke-{net}'; work.mkdir(parents=True, exist_ok=False)
    ckpt = work / 'selected.pt'; shutil.copyfile(r['selected']['checkpoint'], ckpt)
    onnx_path = YOLO(str(ckpt)).export(format='onnx', device='cpu', imgsz=size, batch=1, dynamic=False, simplify=False, opset=18, nms=True,
                                       end2end=False, conf=.001, iou=.7, max_det=300, quantize=32)
    out = ort.InferenceSession(str(onnx_path), providers=['CPUExecutionProvider']).run(None, {'images': np.random.default_rng(0).random((1, 3, size, size), dtype=np.float32)})
    if out[0].shape != (1, 300, 6) or not np.isfinite(out[0]).all(): raise ValueError(f'Unexpected ONNX output {out[0].shape}')
    shutil.rmtree(work, ignore_errors=True)
    return {'onnx_output_shape': list(out[0].shape)}


def smoke(net):
    done = ROOT / 'pruning' / f'smoke-{net}' / 'smoke-receipt.json'
    if done.exists() and read(done)['status'] == 'passed': return
    p = prune(net, smoke=True)
    cfg = config(); seed = cfg['smoke']['seed']
    ft = recover(net, 'ft', seed, smoke=True); kd = recover(net, 'kd', seed, smoke=True); ctl = recover(net, 'ctl', seed, smoke=True)
    others = {arm: recover(net, arm, seed, smoke=True) for arm in config()['networks'][net]['kd_teachers'] if arm != 'kd'}
    if any(not r['kd_loss_mean'] or r['kd_loss_mean'] <= 0 for r in others.values()): raise ValueError('KD loss missing in a smoke KD arm')
    if ctl['mac_reduction'] != 0.0 or ctl['start_checkpoint_sha256'] != p['dense_checkpoint_sha256']: raise ValueError('Control arm does not start from the dense checkpoint')
    if ft['initial_state_sha256'] != kd['initial_state_sha256'] or ft['initial_state_sha256'] != p['state_sha256']: raise ValueError('Arms do not start from the pruned checkpoint')
    if not kd['kd_loss_mean'] or kd['kd_loss_mean'] <= 0: raise ValueError('KD loss missing in smoke run')
    exported = export_check(net)
    write(done, {'status': 'passed', 'network': net, 'mac_reduction': p['mac_reduction'], 'ft_val_AP': ft['selected']['val_AP'], 'kd_val_AP': kd['selected']['val_AP'],
                 'ctl_val_AP': ctl['selected']['val_AP'], 'kd_loss_mean': kd['kd_loss_mean'],
                 'same_batches': ft['batch_sequence_sha256'] == kd['batch_sequence_sha256'] == ctl['batch_sequence_sha256'], 'export': exported, 'finished_at': now()})


def densekd_tag(arm, seed):
    """arm ids such as yolo26n-kds (teacher dense s) or yolo26n-kdm (teacher dense m)."""
    return f"{arm}-i{config()['size']}-s{seed}"


def densekd(student, seed, smoke=False):
    hardware = allocation()
    import torch
    from wtrain import train_run
    cfg = config(); spec = cfg['dense_kd']['students'][student]; size = cfg['size']; device = cfg['device']
    if not smoke:
        if [student, seed] not in cfg['dense_kd']['runs']: raise ValueError('Run is not in the declared dense-KD run list')
        for s in cfg['dense_kd']['students']:
            if read(ROOT / 'pruning' / f'smoke-dkd-{s}.json')['status'] != 'passed': raise ValueError('All dense-KD smoke runs must pass first')
    tag = f'smoke-{student}-dkd' if smoke else densekd_tag(student, seed)
    result = ROOT / 'training' / tag
    if passed(result): return read(result / 'receipt.json')
    if device != 'cpu':
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1: raise ValueError('Need exactly one visible GPU')
        hardware['device'] = torch.cuda.get_device_name(0)
    torch.set_num_threads(4)
    yaml, counts = dataset_copy(tag, smoke)
    recipe = dict(cfg['train'], imgsz=size, device=device, seed=seed)
    if smoke: recipe.update(cfg['smoke']['train'])
    start = dense_receipt(spec['dense_tag'])['selected']['checkpoint']; teacher = dense_receipt(spec['teacher_tag'])['selected']['checkpoint']
    kd = dict(cfg['kd']['config'], init_seed=seed, mask_seed=seed + cfg['kd']['mask_seed_offset'])
    try:
        return train_run(tag=tag, start=start, teacher=teacher, recipe=recipe, yaml=yaml, counts=counts, result=result, selection=cfg['selection'],
                         kd_config=kd, hardware=hardware, extra={'model': spec['student'], 'network': spec['student'], 'densekd_arm': student, 'level': 'P0', 'arm': 'densekd', 'smoke': smoke,
                                                                  'start_checkpoint_sha256': sha(start), 'teacher_tag': spec['teacher_tag'], 'mac_reduction': 0.0})
    finally:
        shutil.rmtree(Path(yaml).parent, ignore_errors=True)


def densekd_smoke():
    cfg = config()
    for student in cfg['dense_kd']['students']:
        done = ROOT / 'pruning' / f'smoke-dkd-{student}.json'
        if done.exists() and read(done)['status'] == 'passed': continue
        r = densekd(student, cfg['smoke']['seed'], smoke=True)
        if not r['kd_loss_mean'] or r['kd_loss_mean'] <= 0: raise ValueError('KD loss missing in dense-KD smoke run')
        write(done, {'status': 'passed', 'student': student, 'teacher_tag': r['teacher_tag'], 'val_AP': r['selected']['val_AP'], 'kd_loss_mean': r['kd_loss_mean'], 'finished_at': now()})


def summarize_densekd():
    import csv
    cfg = config(); rows = []
    for student, seed in cfg['dense_kd']['runs']:
        spec = cfg['dense_kd']['students'][student]; tag = densekd_tag(student, seed); path = ROOT / 'training' / tag / 'receipt.json'
        if not path.exists(): rows.append({'tag': tag, 'student': student, 'seed': seed, 'status': 'missing'}); continue
        r = read(path); dense = dense_receipt(spec['dense_tag'])
        rows.append({'tag': tag, 'student': student, 'teacher_tag': spec['teacher_tag'], 'seed': seed, 'status': r['status'], 'selected_epoch': r['selected']['epoch'],
                     'val_mAP50_95': 100 * r['selected']['val_AP'], 'val_mAP50': 100 * r['selected']['val']['mAP50'], 'dense_seed42_val_mAP50_95': 100 * dense['selected']['val_AP'],
                     'kd_minus_dense_points': 100 * (r['selected']['val_AP'] - dense['selected']['val_AP']), 'kd_loss_mean': r['kd_loss_mean'], 'batch_sequence_sha256': r['batch_sequence_sha256']})
    write(ROOT / 'pruning' / 'summary-densekd.json', {'status': 'passed' if all(r['status'] == 'passed' for r in rows) else 'incomplete', 'rows': rows, 'at': now()})
    with (ROOT / 'pruning' / 'summary-densekd.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=sorted({k for r in rows for k in r})); w.writeheader(); w.writerows(rows)
    print(f'{len(rows)} dense-KD rows, {sum(r["status"] == "passed" for r in rows)} passed')


def summarize():
    import csv
    cfg = config(); rows = []
    for net, spec in cfg['networks'].items():
        dense = dense_receipt(spec['dense_tag']); p = read(ROOT / 'pruning' / net / 'receipt.json')
        for n, arm, seed in cfg['recover_runs']:
            if n != net: continue
            tag = recover_tag(net, arm, seed, cfg); path = ROOT / 'training' / tag / 'receipt.json'
            if not path.exists(): rows.append({'tag': tag, 'network': net, 'arm': arm, 'seed': seed, 'status': 'missing'}); continue
            r = read(path); drop = 100 * (dense['selected']['val_AP'] - r['selected']['val_AP'])
            rows.append({'tag': tag, 'network': net, 'level': r['level'], 'arm': arm, 'seed': seed, 'status': r['status'], 'selected_epoch': r['selected']['epoch'],
                         'val_mAP50_95': 100 * r['selected']['val_AP'], 'val_mAP50': 100 * r['selected']['val']['mAP50'], 'val_F1': 100 * r['selected']['val']['F1'],
                         'dense_seed42_val_mAP50_95': 100 * dense['selected']['val_AP'], 'drop_points_vs_dense': drop, 'collapsed': drop > cfg['collapse_points'],
                         'mac_reduction': r['mac_reduction'], 'kd_loss_mean': r.get('kd_loss_mean'), 'batch_sequence_sha256': r.get('batch_sequence_sha256')})
    pairs = []
    for net in cfg['networks']:
        for seed in sorted({s for n, _, s in cfg['recover_runs'] if n == net}):
            a = {r['arm']: r for r in rows if r['network'] == net and r['seed'] == seed and r.get('status') == 'passed'}
            if {'ft', 'kd'} <= set(a):
                pairs.append({'network': net, 'seed': seed, 'kd_minus_ft_points': a['kd']['val_mAP50_95'] - a['ft']['val_mAP50_95'],
                              'ft_minus_ctl_points': a['ft']['val_mAP50_95'] - a['ctl']['val_mAP50_95'] if 'ctl' in a else None,
                              'kd_minus_ctl_points': a['kd']['val_mAP50_95'] - a['ctl']['val_mAP50_95'] if 'ctl' in a else None,
                              'ctl_minus_dense_points': a['ctl']['val_mAP50_95'] - a['ctl']['dense_seed42_val_mAP50_95'] if 'ctl' in a else None,
                              'same_batches': len({a[x]['batch_sequence_sha256'] for x in a}) == 1})
    write(ROOT / 'pruning' / 'summary.json', {'status': 'passed' if all(r.get('status') == 'passed' for r in rows) else 'incomplete', 'rows': rows, 'kd_minus_ft': pairs,
                                              'collapse_rule': f"validation mAP50-95 more than {cfg['collapse_points']} points below the dense seed-42 model", 'at': now()})
    fields = sorted({k for r in rows for k in r})
    with (ROOT / 'pruning' / 'summary.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
    print(f'{len(rows)} rows, {sum(bool(r.get("collapsed")) for r in rows)} collapsed, {len(pairs)} KD/FT pairs')


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('mode', choices=['prune', 'recover', 'smoke', 'summary', 'densekd', 'dkdsmoke', 'dkdsummary']); p.add_argument('--net'); p.add_argument('--arm'); p.add_argument('--seed', type=int)
    a = p.parse_args()
    if a.mode == 'prune': prune(a.net)
    elif a.mode == 'recover': recover(a.net, a.arm, a.seed)
    elif a.mode == 'smoke': smoke(a.net)
    elif a.mode == 'densekd': densekd(a.net, a.seed)
    elif a.mode == 'dkdsmoke': densekd_smoke()
    elif a.mode == 'dkdsummary': summarize_densekd()
    else: summarize()
