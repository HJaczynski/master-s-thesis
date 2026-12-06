"""P2a stage runner (p2-training-20261023): matched fine-tuning control (C) and knowledge distillation (KD-A, KD-B).

Frozen-study conventions of cpu_runtimes_20261021 / gpu_pipeline_20261022: per-case identity.json (runtime sources,
protocol, settings, data receipt, weights, upstream receipts, package versions), one fresh process per stage,
hashed completed/<stage>.json receipts, preserved attempts/<stage>/<timestamp-uuid>/, prerequisite gates, per-case
summary.json and a study table. `plan` mode needs no Slurm, torch or data.

Cases (protocol.json):
  preflight        data-integrity, data-equivalence, kd-gates.<student>, matched-profile.<student>
  prune-smoke      torch-pruning-import (Torch-Pruning 1.6.1 --target overlay on PYTHONPATH)
  qualify-yolo26n  train.<cfg> + accuracy-native-4.<cfg> for LR {1e-4,1e-5} x BN {frozen,update}, then decide
  u-<student>      untouched pretrained student: export, accuracy-native-4, accuracy-onnx-4 [, accuracy-o2o-native-4]
  <student>-<arm>-s<seed>  train, export, accuracy-native-4, accuracy-onnx-4 [, accuracy-o2o-native-4]
Requires a Slurm GPU allocation for every mode except plan/summarize. No downloads, no val2017.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import importlib.metadata
import math
import os
from pathlib import Path
import random
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import traceback
import uuid

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import p2_common  # noqa: E402  (sets sys.path for the frozen helpers)
from p2_common import (RUNTIME, read, write, sha, require, passed, allocation_gate, hardware, ap_gate,  # noqa: E402
                       load_protocol, protocol_path)
import p2_data  # noqa: E402


# ---------------------------------------------------------------- protocol helpers
def case_by_id(protocol, case_id):
    for case in protocol['cases']:
        if case['id'] == case_id:
            return case
    raise KeyError(f'Unknown case {case_id}')


def stage_sequence(protocol, case):
    kind = case['kind']
    if kind == 'preflight':
        pf = protocol['preflight']
        return (['data-integrity', 'data-equivalence'] + [f'kd-gates.{s}' for s in pf['gate_students']]
                + [f'matched-profile.{s}' for s in pf['profile_students']])
    if kind == 'prune-smoke':
        return ['torch-pruning-import']
    if kind == 'qualify':
        q = protocol['qualification']
        stages = []
        for g in q['grid']:
            stages += [f"train.{g['id']}", f"accuracy-native-4.{g['id']}"]
        return stages + ['decide']
    tail = ['export', 'accuracy-native-4', 'accuracy-onnx-4']
    if protocol['students'][case['student']]['end2end']:
        tail.append('accuracy-o2o-native-4')
    return (['train'] if kind == 'train' else []) + tail


def study_root(cfg):
    return Path(cfg['study_root'])


def case_root(cfg, case_id):
    return study_root(cfg) / 'results' / case_id


def weights_for(cfg, protocol, case):
    kind = case['kind']
    if kind == 'preflight':
        names = set(protocol['preflight']['gate_students']) | set(protocol['preflight']['profile_students'])
        names |= {protocol['students'][s]['teacher'] for s in list(names)}
    elif kind == 'qualify':
        names = {protocol['qualification']['student']}
    elif kind == 'untouched':
        names = {case['student']}
    elif kind == 'train':
        names = {case['student']}
        if protocol['arms'][case['arm']]['kd']:
            names.add(protocol['students'][case['student']]['teacher'])
    else:
        names = set()
    return {n: Path(cfg['weights'][n]) for n in sorted(names)}


def upstream(protocol, case):
    """(case id, stage) receipts a case depends on; part of its frozen identity."""
    kind = case['kind']
    pf = 'preflight'
    if kind == 'qualify':
        s = protocol['qualification']['student']
        return [(pf, 'data-integrity'), (pf, 'data-equivalence'), (pf, f'kd-gates.{s}'), (pf, f'matched-profile.{s}')]
    if kind == 'train':
        s = case['student']
        deps = [(pf, 'data-equivalence'), (pf, f'kd-gates.{s}'), (protocol['qualification']['case'], 'decide')]
        if s in protocol['preflight']['profile_students']:
            deps.append((pf, f'matched-profile.{s}'))
        return deps
    return []


def overlay_files(cfg):
    root = Path(cfg['pruning_overlay'])
    files = [root / 'wheel-sha256.txt', root / 'overlay-receipt.json']
    files += sorted(p for p in (root / 'site').rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    return files


def identity(cfg, case):
    protocol = load_protocol(cfg)
    receipt = p2_data.verify_receipt(cfg)
    ddir = p2_data.data_dir(cfg)
    paths = [protocol_path(cfg), ddir / p2_data.INDEX, ddir / p2_data.YAML, ddir / p2_data.RECEIPT]
    if cfg.get('environment'):
        paths.append(Path(cfg['environment']) / 'uv.lock')
    paths += list(weights_for(cfg, protocol, case).values())
    for name in weights_for(cfg, protocol, case):
        source = cfg.get('weight_receipts', {}).get(name)
        if source:
            paths.append(Path(source))
    for dep_case, dep_stage in upstream(protocol, case):
        require(case_root(cfg, dep_case), dep_stage)
        paths.append(case_root(cfg, dep_case) / 'completed' / f'{dep_stage}.json')
    if case['kind'] == 'prune-smoke':
        paths += overlay_files(cfg)
    paths += sorted(p for p in RUNTIME.rglob('*') if p.is_file() and p.suffix in ('.py', '.json', '.sh')
                    and '__pycache__' not in p.parts)
    search = list(sys.path)
    if case['kind'] == 'prune-smoke':  # the worker runs with the overlay on PYTHONPATH; the suite must see it too
        site = str(Path(cfg['pruning_overlay']) / 'site')
        search = [p for p in search if Path(p).resolve() != Path(site).resolve()] + [site]
    versions = {}
    for d in importlib.metadata.distributions(path=search):
        versions.setdefault(d.metadata['Name'].lower(), d.version)
    for name, expected in cfg['expected_packages'].items():
        if versions.get(name) != expected:
            raise ValueError(f'Pinned package differs: {name}: {versions.get(name)} != {expected}')
    return {'case': case, 'settings': cfg, 'protocol_sha256': sha(protocol_path(cfg)),
            'data_counts': receipt['counts'], 'files': {str(p.resolve()): sha(p) for p in paths},
            'packages': versions, 'python': sys.version, 'executable': sys.executable}


# ---------------------------------------------------------------- worker setup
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


def torch_device(cfg):
    import torch
    return torch.device('cpu' if str(cfg['device']) == 'cpu' else 'cuda:0')


def students_info(protocol, student):
    info = protocol['students'][student]
    return info, info['teacher']


def budget(protocol, epochs):
    n, b = protocol['data']['counts']['training'], protocol['recipe']['ultralytics']['batch']
    return {'images': n, 'batch': b, 'steps_per_epoch': math.ceil(n / b), 'epochs': epochs}


def kd_config(protocol, arm, seed, alpha=None):
    spec = protocol['arms'][arm]['kd']
    if not spec:
        return None
    value = dict(spec, init_seed=seed, mask_seed=seed + protocol['recipe']['mask_seed_offset'])
    if value['method'] == 'mgd' and alpha is not None:
        value['alpha'] = alpha
    return value


def train_overrides(cfg, protocol, student, arm, seed, lr0, epochs, work):
    _, teacher = students_info(protocol, student)
    values = dict(protocol['recipe']['ultralytics'])
    values.update(model=str(cfg['weights'][student]), data=str(p2_data.data_dir(cfg) / p2_data.YAML),
                  project=str(work), name='train', exist_ok=False, seed=seed, epochs=epochs, lr0=lr0,
                  device=str(cfg['device']),
                  distill_model=str(cfg['weights'][teacher]) if protocol['arms'][arm]['kd'] else None)
    return values


def hyp_namespace(overrides):
    from ultralytics.cfg import get_cfg
    return get_cfg(overrides={k: v for k, v in overrides.items() if k not in ('project', 'name', 'exist_ok')})


def verify_images(cfg, index):
    started = time.monotonic()
    data = Path(cfg['data'])
    jobs = [(data / split / name, rec['sha256']) for split in ('training', 'development')
            for name, rec in index['splits'][split].items()]
    with ThreadPoolExecutor(max_workers=8) as pool:
        ok = list(pool.map(lambda job: sha(job[0]) == job[1], jobs))
    bad = [str(job[0]) for job, good in zip(jobs, ok) if not good]
    if bad:
        raise ValueError(f'{len(bad)} image sha256 mismatches, e.g. {bad[:3]}')
    return {'images_verified': len(jobs), 'seconds': time.monotonic() - started}


def mgd_alpha(cfg, student):
    gates = require(case_root(cfg, 'preflight'), f'kd-gates.{student}')
    return gates['arms']['KD-B']['alpha_used']


def compact_batches(batches):
    def ident(name):
        stem = Path(name).stem
        return int(stem) if stem.isdigit() else name
    return [{'ids': [ident(n) for n in b['files']], 'sha256': b['sha256']} for b in batches]


# ---------------------------------------------------------------- preflight stages
def stage_data_integrity(cfg, protocol, work):
    index, receipt = p2_data.load_index(cfg)
    value = verify_images(cfg, index)
    value.update(receipt_outputs=receipt['outputs'], counts=receipt['counts'])
    return value


def stage_data_equivalence(cfg, protocol, work):
    from ultralytics.data.utils import check_det_dataset
    from p2_dataset import equivalence_gate
    index, _ = p2_data.load_index(cfg)
    eq = protocol['preflight']['equivalence']
    names = sorted(random.Random(eq['seed']).sample(sorted(index['splits']['training']), eq['images']))
    overrides = train_overrides(cfg, protocol, protocol['qualification']['student'], 'C', eq['seed'],
                                protocol['preflight']['lr0'], protocol['recipe']['epochs'], work)
    hyp = hyp_namespace(overrides)
    data = check_det_dataset(overrides['data'])
    base = Path(os.environ.get('SLURM_TMPDIR') or os.environ.get('TMPDIR') or tempfile.gettempdir())
    scratch = base / f'p2-equivalence-{uuid.uuid4().hex}'  # node-local, removed afterwards
    scratch.mkdir(parents=True)
    try:
        value = equivalence_gate(index, data, cfg['data'], hyp, names, scratch / 'stock', eq['batches'], eq['batch'], eq['seed'])
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    value['image_names'] = names
    return value


def _fresh_student(cfg, student, hyp, device, freeze_bn):
    from ultralytics.nn.tasks import load_checkpoint
    model, _ = load_checkpoint(cfg['weights'][student])
    model = model.float().to(device)
    model.args = hyp
    for name, p in model.named_parameters():
        p.requires_grad_('.dfl' not in name)
    model.train()
    _bn_policy(model, freeze_bn)
    return model


def _bn_policy(model, freeze_bn):
    from p2_trainer import BN
    if freeze_bn:
        for m in model.modules():
            if isinstance(m, BN):
                m.eval()


def _kd_model(cfg, protocol, student, hyp, device, kd_cfg, freeze_bn):
    from p2_kd import ThesisKDModel, install_kd
    install_kd(kd_cfg)
    _, teacher = students_info(protocol, student)
    model = ThesisKDModel(str(cfg['weights'][teacher]), _fresh_student(cfg, student, hyp, device, freeze_bn))
    model.train()
    _bn_policy(model.student_model, freeze_bn)
    return model


def _gate_batches(cfg, protocol, index, hyp, data, count, batch_size, seed, device):
    import torch
    from ultralytics.data.build import build_dataloader
    from p2_dataset import ManifestYOLODataset, dataset_kwargs
    random.seed(seed)
    import numpy as np
    np.random.seed(seed)
    torch.manual_seed(seed)
    dataset = ManifestYOLODataset(img_path=str(Path(cfg['data']) / 'training'), index=index,
                                  **dataset_kwargs(hyp, data, 'train', batch_size, 32))
    loader = build_dataloader(dataset, batch=batch_size, workers=0, shuffle=True, rank=-1)
    out = []
    for batch in loader:
        out.append(batch)
        if len(out) == count:
            break
    loader.close() if hasattr(loader, 'close') else None

    def prepare(batch):
        moved = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
        moved['img'] = moved['img'].float() / 255
        return moved
    return [prepare(b) for b in out]


def _grads(loss, params):
    import torch
    grads = torch.autograd.grad(loss, params, allow_unused=True)
    return [torch.zeros_like(p) if g is None else g for p, g in zip(params, grads)]


def _max_diff(a, b):
    return max(float((x - y).abs().max()) for x, y in zip(a, b)) if a else 0.0


def stage_kd_gates(cfg, protocol, student, work):
    import torch
    from ultralytics.data.utils import check_det_dataset
    from p2_kd import decoded_o2m, gradient_split
    from p2_trainer import state_hash
    pf = protocol['preflight']
    device = torch_device(cfg)
    index, _ = p2_data.load_index(cfg)
    overrides = train_overrides(cfg, protocol, student, 'C', pf['seed'], pf['lr0'], protocol['recipe']['epochs'], work)
    hyp = hyp_namespace(overrides)
    data = check_det_dataset(overrides['data'])
    batch_size = protocol['recipe']['ultralytics']['batch']  # the training batch: the KD-B ratio depends on B
    n = max(pf['gate_batches'], pf['scale_batches'])
    batches = _gate_batches(cfg, protocol, index, hyp, data, n, batch_size, pf['seed'], device)
    arms = [a for a in protocol['students'][student]['arms'] if protocol['arms'][a]['kd']]
    result = {'student': student, 'teacher': students_info(protocol, student)[1], 'batch_size': batch_size,
              'freeze_bn': pf['freeze_bn'], 'arms': {}}
    # Gate 1: zero-weight equivalence (and the same-device repeat bound of the control itself).
    zero = []
    for i, batch in enumerate(batches[:pf['gate_batches']]):
        runs = []
        for _ in range(2):
            torch.manual_seed(pf['seed'] + i)
            s = _fresh_student(cfg, student, hyp, device, pf['freeze_bn'])
            params = [p for p in s.parameters() if p.requires_grad]
            loss, _ = s.loss(batch)
            runs.append((float(loss.sum()), _grads(loss.sum(), params)))
            del s
        repeat = max(abs(runs[0][0] - runs[1][0]), _max_diff(runs[0][1], runs[1][1]))
        scale = max(abs(runs[0][0]), max(float(g.abs().max()) for g in runs[0][1]))
        row = {'batch': i, 'control_loss': runs[0][0], 'repeat_bound': repeat}
        for arm in arms:
            zcfg = kd_config(protocol, arm, pf['seed'])
            zcfg['beta' if zcfg['method'] == 'dhkd' else 'alpha'] = 0.0
            torch.manual_seed(pf['seed'] + i)
            kd = _kd_model(cfg, protocol, student, hyp, device, zcfg, pf['freeze_bn'])
            params = [p for p in kd.student_model.parameters() if p.requires_grad]
            loss, _ = kd.loss(batch)
            d = max(abs(float(loss.sum()) - runs[0][0]), _max_diff(_grads(loss.sum(), params), runs[0][1]))
            tol = max(repeat, pf['zero_weight_relative_tolerance'] * scale)
            row[arm] = {'max_abs_difference': d, 'tolerance': tol, 'passed': d <= tol}
            if d > tol:
                raise ValueError(f'Zero-weight equivalence failed for {arm}: {d} > {tol}')
            del kd
        zero.append(row)
    result['zero_weight_equivalence'] = zero
    # Gates 2-3 and the gradient-ratio scale rule, per KD arm.
    bounds = pf['ratio_bounds']
    for arm in arms:
        acfg = kd_config(protocol, arm, pf['seed'])
        kd = _kd_model(cfg, protocol, student, hyp, device, acfg, pf['freeze_bn'])
        teacher_before = state_hash(kd.teacher_model)
        params = [p for p in kd.student_model.parameters() if p.requires_grad]
        with torch.no_grad():
            kd.eval()
            t_out = kd.teacher_model(batches[0]['img'])
        kd.train()
        _bn_policy(kd.student_model, pf['freeze_bn'])
        s_out = kd.student_model(batches[0]['img'])
        zs, _, _, st_s, _ = decoded_o2m(kd.student_head, s_out)
        zt, _, _, st_t, _ = decoded_o2m(kd.teacher_head, t_out)
        size = protocol['recipe']['ultralytics']['imgsz']
        expected_anchors = sum((size // int(s)) ** 2 for s in kd.student_head.stride.tolist())
        anchor = {'student_shape': list(zs.shape), 'teacher_shape': list(zt.shape), 'expected_anchors': expected_anchors,
                  'student_strides': kd.student_head.stride.tolist(), 'teacher_strides': kd.teacher_head.stride.tolist()}
        if (zs.shape != zt.shape or zs.shape[-1] != expected_anchors or not torch.equal(st_s, st_t)
                or anchor['student_strides'] != anchor['teacher_strides']):
            raise ValueError(f'Anchor contract failed: {anchor}')
        del s_out, t_out
        splits = [gradient_split(kd, b, params) for b in batches[:pf['scale_batches']]]
        for row in splits:
            if not (row['kd_grads_finite'] and row['det_grads_finite'] and row['kd_nonzero_tensors'] > 0
                    and math.isfinite(row['kd_loss']) and row['kd_loss'] > 0):
                raise ValueError(f'KD-only gradient gate failed for {arm}: {row}')
        if any(p.grad is not None for p in kd.teacher_model.parameters()) or state_hash(kd.teacher_model) != teacher_before:
            raise ValueError('Teacher received gradients or changed')
        module_params = [p for p in kd.projector.parameters()]
        module_grad = None
        if module_params:
            loss, _ = kd.loss(batches[0])
            g = torch.autograd.grad(loss[-1], module_params, allow_unused=True)
            valid = [x for x in g if x is not None]
            module_grad = {'tensors': len(module_params), 'with_grad': len(valid),
                           'finite': all(bool(torch.isfinite(x).all()) for x in valid),
                           'norm': float(torch.nn.utils.get_total_norm(valid, 2.0)) if valid else 0.0}
            if not valid or not module_grad['finite'] or module_grad['norm'] <= 0:
                raise ValueError(f'KD-module gradient gate failed: {module_grad}')
        ratios = [r['ratio'] for r in splits]
        ratio = statistics.median(ratios)
        entry = {'config': acfg, 'anchor_contract': anchor, 'kd_only_gradient': 'finite and non-zero on student',
                 'teacher_unchanged': True, 'kd_module_gradient': module_grad, 'per_batch': splits,
                 'ratio_statistic': pf['ratio_statistic'], 'gradient_ratio': ratio, 'ratio_bounds': bounds,
                 'mean_det_loss': statistics.mean(r['det_loss'] for r in splits),
                 'mean_kd_loss': statistics.mean(r['kd_loss'] for r in splits)}
        if acfg['method'] == 'mgd':
            verified = acfg['alpha']
            rescale = not (bounds[0] <= ratio <= bounds[1])
            entry.update(alpha_verified=verified, rescaled=rescale,
                         alpha_used=verified / ratio if rescale else verified,
                         rule='one-time: alpha <- alpha/ratio if the ratio is outside the bounds (design 3.3, Q12)')
        else:
            entry['note'] = 'beta fixed at 1 (not rescaled); ratio logged only'
        result['arms'][arm] = entry
        del kd
        if device.type == 'cuda':
            torch.cuda.empty_cache()
    return result


def stage_matched_profile(cfg, protocol, student, work):
    import torch
    from p2_eval import export
    from p2_trainer import run_training
    import onnxruntime as ort
    import numpy as np
    pf = protocol['preflight']
    index, _ = p2_data.load_index(cfg)
    alpha = mgd_alpha(cfg, student)
    arms = [a for a in pf['matched_arms'] if a in protocol['students'][student]['arms']]
    plan = budget(protocol, protocol['recipe']['epochs'])
    out = {'student': student, 'arms': {}, 'steps': pf['profile_steps'], 'seed': pf['seed'], 'lr0': pf['lr0'],
           'freeze_bn': pf['freeze_bn']}
    hashes = {}
    for arm in arms:
        if torch.cuda.is_available() and str(cfg['device']) != 'cpu':
            torch.cuda.reset_peak_memory_stats()
        arm_work = work / arm
        overrides = train_overrides(cfg, protocol, student, arm, pf['seed'], pf['lr0'], protocol['recipe']['epochs'], arm_work)
        summary, trainer, batches = run_training(
            overrides=overrides, work=arm_work, budget=plan, freeze_bn=pf['freeze_bn'], label_index=index,
            kd_config=kd_config(protocol, arm, pf['seed'], alpha), max_steps=pf['profile_steps'], record_timing=True,
            meta={'stage': f'matched-profile.{student}', 'arm': arm})
        write(arm_work / 'batches.json', compact_batches(batches))
        hashes[arm] = [b['sha256'] for b in batches]
        timing = trainer.audit['timing'][pf['profile_skip_steps']:] or trainer.audit['timing']
        step = statistics.median(t['step_s'] for t in timing)
        wait = statistics.median(t['loader_wait_s'] for t in timing)
        peak = torch.cuda.max_memory_allocated() / 2 ** 30 if torch.cuda.is_available() and str(cfg['device']) != 'cpu' else None
        total_steps = plan['epochs'] * plan['steps_per_epoch']
        # Gate 5: student-only reload is exact (checked in save_student_checkpoint); export through models.export_model.
        (arm_work / 'export').mkdir()
        exported = export(cfg, protocol, student, arm_work / 'student.pt', arm_work / 'export')
        session = ort.InferenceSession(exported['graph'], providers=['CPUExecutionProvider'])
        size = protocol['evaluation']['size']
        y = session.run(None, {session.get_inputs()[0].name: np.random.default_rng(0).random((1, 3, size, size), dtype=np.float32)})
        if not all(np.isfinite(v).all() for v in y) or tuple(y[0].shape)[-1] != 6:
            raise ValueError('Exported graph output is non-finite or not [1,N,6]')
        out['arms'][arm] = {'train': summary, 'median_step_s': step, 'median_loader_wait_s': wait,
                            'loader_wait_fraction': wait / step if step else None, 'peak_gpu_memory_GiB': peak,
                            'estimated_training_hours': step * total_steps / 3600, 'export': exported,
                            'kd_loss_first_last': [trainer.audit['gradient_checks'][0]['losses'].get('kd_loss'),
                                                   trainer.audit['gradient_checks'][-1]['losses'].get('kd_loss')]}
        del trainer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    reference = hashes[arms[0]]
    out['arm_matching'] = {arm: hashes[arm] == reference for arm in arms}
    if not all(out['arm_matching'].values()):
        raise ValueError(f"Batch hash lists differ between arms: {out['arm_matching']}")
    worst = max(v['estimated_training_hours'] for v in out['arms'].values())
    out['recommended_train_time_hours'] = math.ceil(worst * pf['time_safety_factor'] + 0.5)
    return out


def stage_torch_pruning_import(cfg, protocol, work):
    site = (Path(cfg['pruning_overlay']) / 'site').resolve()
    import torch
    import torch_pruning as tp
    location = Path(tp.__file__).resolve()
    if site not in location.parents:
        raise ValueError(f'torch_pruning imported from {location}, not from the overlay {site}')
    # Distribution metadata in the overlay is authoritative: the 1.6.1 wheel's module attribute reads '1.6.0'.
    dists = [d for d in importlib.metadata.distributions(path=[str(site)]) if d.metadata['Name'].lower() == 'torch-pruning']
    if len(dists) != 1:
        raise ValueError('Expected exactly one torch-pruning distribution in the overlay')
    version, module_version = dists[0].version, getattr(tp, '__version__', None)
    if version != protocol['pruning']['torch_pruning_version']:
        raise ValueError(f'torch_pruning version {version} != {protocol["pruning"]["torch_pruning_version"]}')
    model = torch.nn.Sequential(torch.nn.Conv2d(3, 16, 3, padding=1), torch.nn.BatchNorm2d(16), torch.nn.ReLU(),
                                torch.nn.Conv2d(16, 8, 1)).eval()
    graph = tp.DependencyGraph().build_dependency(model, example_inputs=torch.zeros(1, 3, 16, 16))
    group = graph.get_pruning_group(model[0], tp.prune_conv_out_channels, idxs=[0, 1, 2, 3])
    group.prune()
    shapes = [list(model[0].weight.shape), list(model[1].weight.shape), list(model[3].weight.shape)]
    if shapes != [[12, 3, 3, 3], [12], [8, 12, 1, 1]]:
        raise ValueError(f'Unexpected pruned shapes {shapes}')
    return {'torch_pruning_version': version, 'module___version__': module_version, 'module_path': str(location), 'overlay_site': str(site),
            'smoke_pruned_shapes': shapes, 'scope': 'import + DependencyGraph smoke only; no P2b pruning stages yet'}


# ---------------------------------------------------------------- qualification / training stages
def grid_item(protocol, gid):
    return next(g for g in protocol['qualification']['grid'] if g['id'] == gid)


def stage_train(cfg, protocol, root, work, student, arm, seed, lr0, freeze_bn, epochs, alpha):
    from p2_trainer import run_training
    index, _ = p2_data.load_index(cfg)
    integrity = verify_images(cfg, index)
    overrides = train_overrides(cfg, protocol, student, arm, seed, lr0, epochs, work)
    plan = budget(protocol, epochs)
    summary, trainer, batches = run_training(
        overrides=overrides, work=work, budget=plan, freeze_bn=freeze_bn, label_index=index,
        kd_config=kd_config(protocol, arm, seed, alpha),
        meta={'student': student, 'arm': arm, 'seed': seed, 'lr0': lr0, 'freeze_bn': freeze_bn, 'epochs': epochs})
    write(work / 'batches.json', compact_batches(batches))
    audit = trainer.audit
    return {'student': student, 'arm': arm, 'seed': seed, 'lr0': lr0, 'freeze_bn': freeze_bn, 'epochs': epochs,
            'budget': plan, 'integrity': integrity, 'train': summary, 'checkpoint': str(work / 'student.pt'),
            'kd_config': audit.get('kd_config'), 'epochs_log': audit['epochs'],
            'initial_student_sha256': audit['initial_student_sha256'],
            'teacher_initial_sha256': audit.get('teacher_initial_sha256'),
            'frozen_bn_verified': audit.get('frozen_bn_verified', False),
            'clipped_steps': sum(r['student_grad_norm'] > 10.0 for r in audit['gradient_checks'])}


def stage_decide(cfg, protocol, root):
    q = protocol['qualification']
    table = []
    for g in q['grid']:
        acc = require(root, f"accuracy-native-4.{g['id']}")['accuracy']
        table.append({'id': g['id'], 'lr0': g['lr0'], 'freeze_bn': g['freeze_bn'], 'AP': acc['AP'], 'APsmall': acc['APsmall']})
    best = max(r['AP'] for r in table)
    near = [r for r in table if 100 * (best - r['AP']) <= q['tie_points']]
    chosen = sorted(near, key=lambda r: (not r['freeze_bn'], r['lr0']))[0]
    return {'table': table, 'best_AP': best, 'tie_candidates': [r['id'] for r in near], 'chosen': chosen['id'],
            'recipe': {'lr0': chosen['lr0'], 'freeze_bn': chosen['freeze_bn']}, 'rule': q['rule']}


def recipe_choice(cfg, protocol):
    return require(case_root(cfg, protocol['qualification']['case']), 'decide')['recipe']


def checkpoint_for(cfg, case, root):
    if case['kind'] == 'untouched':
        return Path(cfg['weights'][case['student']])
    return Path(require(root, 'train')['checkpoint'])


def student_of(protocol, case):
    return protocol['qualification']['student'] if case['kind'] == 'qualify' else case['student']


def stage_accuracy(cfg, protocol, case, root, work, stage):
    from p2_eval import accuracy
    name, _, gid = stage.partition('.')
    student = student_of(protocol, case)
    ev = protocol['evaluation']
    if case['kind'] == 'qualify':
        path = Path(require(root, f'train.{gid}')['checkpoint'])
        return accuracy(cfg, protocol, student, path, 'native', work)
    if name == 'accuracy-onnx-4':
        native = require(root, 'accuracy-native-4')
        value = accuracy(cfg, protocol, student, Path(require(root, 'export')['graph']), 'onnx', work)
        value['gate'] = 'ORT FP32 export parity versus native PyTorch (candidate rejected if outside the limits)'
        ap_gate(native['accuracy'], value['accuracy'], ev['export_max_ap_difference_points'],
                ev['export_max_apsmall_difference_points'])
        return value
    route = 'o2o-native' if name == 'accuracy-o2o-native-4' else 'native'
    value = accuracy(cfg, protocol, student, checkpoint_for(cfg, case, root), route, work)
    if route == 'o2o-native':
        value['scope'] = 'NMS-free one-to-one head, accuracy only (decision Q5); not a deployment format'
    return value


def worker(cfg, case, root, stage):
    protocol = load_protocol(cfg)
    if stage not in stage_sequence(protocol, case):
        raise ValueError('Stage does not belong to the case')
    allocation_gate(protocol['slurm']['min_cpus'])
    if identity(cfg, case) != read(root / 'identity.json'):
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
        threads = protocol['evaluation']['threads'] if stage.startswith('accuracy') else protocol['recipe']['train_threads']
        report['hardware'] = configure_worker(cfg, protocol, threads)
        kind, name, _, gid = case['kind'], *stage.partition('.')
        if stage == 'data-integrity':
            value = stage_data_integrity(cfg, protocol, work)
        elif stage == 'data-equivalence':
            value = stage_data_equivalence(cfg, protocol, work)
        elif name == 'kd-gates':
            value = stage_kd_gates(cfg, protocol, gid, work)
        elif name == 'matched-profile':
            value = stage_matched_profile(cfg, protocol, gid, work)
        elif stage == 'torch-pruning-import':
            value = stage_torch_pruning_import(cfg, protocol, work)
        elif kind == 'qualify' and name == 'train':
            q, g = protocol['qualification'], grid_item(protocol, gid)
            value = stage_train(cfg, protocol, root, work, q['student'], q['arm'], q['seed'], g['lr0'],
                                g['freeze_bn'], q['epochs'], None)
        elif stage == 'decide':
            value = stage_decide(cfg, protocol, root)
        elif stage == 'train':
            recipe = recipe_choice(cfg, protocol)
            alpha = mgd_alpha(cfg, case['student']) if protocol['arms'][case['arm']]['kd'] else None
            value = stage_train(cfg, protocol, root, work, case['student'], case['arm'], case['seed'], recipe['lr0'],
                                recipe['freeze_bn'], protocol['recipe']['epochs'], alpha)
            value['recipe_source'] = f"{protocol['qualification']['case']}/completed/decide.json"
        elif stage == 'export':
            from p2_eval import export
            value = export(cfg, protocol, case['student'], checkpoint_for(cfg, case, root), work)
        elif name.startswith('accuracy'):
            value = stage_accuracy(cfg, protocol, case, root, work, stage)
        else:
            raise ValueError('Unknown stage')
        report.update(value, status='passed', seconds=time.monotonic() - started)
        report['outputs'] = {str(p): sha(p) for p in work.rglob('*') if p.is_file() and p.name != 'status.json'}
        write(work / 'status.json', report)
        write(root / 'completed' / f'{stage}.json', report)
    except Exception as error:
        report.update(status='failed', error=str(error), traceback=traceback.format_exc(), seconds=time.monotonic() - started)
        write(work / 'status.json', report)
        raise


# ---------------------------------------------------------------- summaries
def summarize(cfg, case, root):
    protocol = load_protocol(cfg)
    rows = []
    for stage in stage_sequence(protocol, case):
        row = {'stage': stage, 'status': 'incomplete'}
        try:
            value = require(root, stage)
            row['status'] = 'passed'
            for key in ('accuracy', 'recipe', 'chosen', 'recommended_train_time_hours', 'arm_matching', 'graph', 'checkpoint'):
                if key in value:
                    row[key] = value[key]
            if stage == 'train':
                row['batch_hash_list_sha256'] = value['train']['batch_hash_list_sha256']
                row['wall_seconds'] = value['train']['wall_seconds']
            if stage.startswith('kd-gates'):
                row['arms'] = {a: {k: v[k] for k in ('gradient_ratio', 'alpha_used', 'rescaled') if k in v}
                               for a, v in value['arms'].items()}
        except Exception as error:
            row['reason'] = str(error)
        rows.append(row)
    summary = {'status': 'passed' if all(r['status'] == 'passed' for r in rows) else 'partial', 'case': case,
               'stages': rows, 'AP_units': 'accuracy 0-1; deltas in AP points',
               'selection': 'Exploratory development1000 comparison; the frozen P2 decision uses OV BF16 4-thread AP in a later evaluation study'}
    write(root / 'summary.json', summary)
    return summary


def study_table(cfg):
    protocol = load_protocol(cfg)
    acc = {}
    lines = ['| Case | Stage | Status | AP | AP-small | Note |', '|---|---|---|---:|---:|---|']
    for case in protocol['cases']:
        path = case_root(cfg, case['id']) / 'summary.json'
        if not path.exists():
            lines.append(f"| {case['id']} | - | not run | | | |")
            continue
        for r in read(path)['stages']:
            a = r.get('accuracy') or {}
            if a:
                acc[(case['id'], r['stage'])] = a
            fmt = (lambda v: '' if v is None else f'{100 * v:.2f}')
            note = r.get('reason', '') if r['status'] != 'passed' else (f"recipe {r['recipe']}" if 'recipe' in r else '')
            lines.append(f"| {case['id']} | {r['stage']} | {r['status']} | {fmt(a.get('AP'))} | {fmt(a.get('APsmall'))} | {note[:120]} |")
    comparison = []
    for case in protocol['cases']:
        if case['kind'] != 'train' or case['arm'] == 'C':
            continue
        control = next(c['id'] for c in protocol['cases'] if c['kind'] == 'train' and c['student'] == case['student']
                       and c['seed'] == case['seed'] and c['arm'] == 'C')
        for stage in ('accuracy-native-4', 'accuracy-onnx-4'):
            k, c, u = acc.get((case['id'], stage)), acc.get((control, stage)), acc.get((f"u-{case['student']}", stage))
            if k and c:
                comparison.append({'case': case['id'], 'control': control, 'stage': stage,
                                   'delta_AP_vs_C': 100 * (k['AP'] - c['AP']), 'delta_APsmall_vs_C': 100 * (k['APsmall'] - c['APsmall']),
                                   'delta_AP_vs_U': 100 * (k['AP'] - u['AP']) if u else None})
    write(study_root(cfg) / 'results' / 'p2a-comparison.json',
          {'rows': comparison, 'scope': 'provisional native/ORT deltas; frozen selection uses OV BF16 in the evaluation study'})
    text = ('# p2-training-20261023 development results\n\nAP on train2017 development1000 (frozen scorer). '
            'KD-vs-C deltas are in results/p2a-comparison.json and are provisional until the OV BF16 evaluation study.\n\n'
            + '\n'.join(lines) + '\n')
    out = study_root(cfg) / 'results' / 'study-summary.md'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding='utf-8')
    return out


# ---------------------------------------------------------------- orchestration
def stage_env(cfg, protocol, case, stage):
    threads = str(protocol['evaluation']['threads'] if stage.startswith('accuracy') else protocol['recipe']['train_threads'])
    env = dict(os.environ, OMP_NUM_THREADS=threads, MKL_NUM_THREADS=threads, OPENBLAS_NUM_THREADS=threads,
               NUMEXPR_NUM_THREADS=threads, YOLO_AUTOINSTALL='false', YOLO_OFFLINE='true', PYTHONHASHSEED='0')
    if case['kind'] == 'prune-smoke':
        site = str(Path(cfg['pruning_overlay']) / 'site')
        env['PYTHONPATH'] = site + (os.pathsep + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
    return env


def suite(cfg, case, settings_path):
    protocol = load_protocol(cfg)
    allocation_gate(protocol['slurm']['min_cpus'])
    root = case_root(cfg, case['id'])
    root.mkdir(parents=True, exist_ok=True)
    frozen = identity(cfg, case)
    if (root / 'identity.json').exists():
        if read(root / 'identity.json') != frozen:
            raise ValueError('Case identity changed; use a new study root')
    else:
        write(root / 'identity.json', frozen)
    descriptor = os.open(root / 'running.lock', os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.write(descriptor, str(os.getpid()).encode())
    os.close(descriptor)
    try:
        for stage in stage_sequence(protocol, case):
            command = [sys.executable, '-u', str(Path(__file__).resolve()), '--settings', str(settings_path),
                       '--case', case['id'], '--mode', 'worker', '--stage', stage]
            log = root / 'logs' / (stage + '-' + uuid.uuid4().hex[:8] + '.log')
            log.parent.mkdir(exist_ok=True)
            started = time.time()
            with log.open('w', encoding='utf-8') as output:
                code = subprocess.run(command, env=stage_env(cfg, protocol, case, stage), stdout=output,
                                      stderr=subprocess.STDOUT).returncode
            print(f"{'PASS' if code == 0 else 'FAILED'} {case['id']} {stage} {time.time() - started:.0f}s log: {log}", flush=True)
        return summarize(cfg, case, root)
    finally:
        (root / 'running.lock').unlink()


def plan_text(protocol, verbose=False):
    lines = []
    for case in protocol['cases']:
        stages = stage_sequence(protocol, case)
        flag = ' (optional)' if case.get('optional') else ''
        lines.append(f"{case['id']} [{case['kind']}] {len(stages)} stages{flag}")
        if verbose:
            lines += [f'  - {s}' for s in stages]
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--settings', type=Path, required=True)
    parser.add_argument('--case', action='append', default=[])
    parser.add_argument('--mode', choices=['plan', 'suite', 'all', 'worker', 'summarize'], default='plan')
    parser.add_argument('--stage')
    parser.add_argument('--verbose', action='store_true')
    args = parser.parse_args()
    cfg = read(args.settings)
    protocol = load_protocol(cfg)
    if args.mode == 'plan':
        print(plan_text(protocol, args.verbose))
        return
    if args.mode == 'summarize':
        for cid in args.case or [c['id'] for c in protocol['cases']]:
            root = case_root(cfg, cid)
            if root.exists():
                print(cid, summarize(cfg, case_by_id(protocol, cid), root)['status'])
        print(study_table(cfg))
        return
    if not args.case:
        parser.error('--case is required for suite/all/worker')
    if args.mode == 'worker':
        if len(args.case) != 1 or not args.stage:
            parser.error('worker needs exactly one --case and --stage')
        case = case_by_id(protocol, args.case[0])
        worker(cfg, case, case_root(cfg, case['id']), args.stage)
        return
    statuses = {}
    for cid in args.case:
        case = case_by_id(protocol, cid)
        try:
            statuses[cid] = suite(cfg, case, args.settings.resolve())['status']
        except Exception as error:
            statuses[cid] = f'error: {error}'
            traceback.print_exc()
        print('CASE', cid, statuses[cid], flush=True)
        if args.mode == 'suite':
            break
    study_table(cfg)
    write(study_root(cfg) / 'results' / f"status-{os.environ.get('SLURM_JOB_ID', 'local')}.json", statuses)
    print('STUDY', statuses, flush=True)
    if any(v != 'passed' for v in statuses.values()):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
