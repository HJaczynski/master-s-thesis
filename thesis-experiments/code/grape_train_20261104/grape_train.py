"""grape-train-20261104 stage runner: dense grape baselines and the dense KD-A control (frozen-study conventions).

Conventions of p2_training_20261023 / p2c_pruning_small_20261026: per-case identity.json (runtime sources, protocol,
settings, frozen data receipts, weights, upstream receipts, package versions), one fresh process per stage, hashed
completed/<stage>.json receipts, preserved attempts/<stage>/<timestamp-uuid>/, prerequisite gates, per-case
summary.json and a study table (results/study-table.md + .csv). `plan` and `check` need no Slurm, torch or numpy.

Cases (protocol.json):
  prep               data: verify + index base splits (train, val, test, btg, wgisd) -> p-data/
  prep-train_all     data: same for train_all (needs the frozen data-receipt-train_all.json, status passed)
  recipe-yolo26n     train.<arm>, eval.<arm> (val @1280) for the predeclared LR/optimizer grid, then decide
  dense-<m>-s<seed>  train (COCO weights -> nc=1, train_all, chosen recipe), eval (4 splits x 3 sizes, per-video)
                     [, export (ONNX 1280/960/640), onnx-check] for seed 42
  kd-<m>-s42         train with KD-A from dense-<teacher>-s42, eval, export, onnx-check, compare (vs dense control)
"""
from __future__ import annotations
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import importlib.metadata
import io
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
import uuid

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from grape_common import (RUNTIME, read, write, sha, require, passed, allocation_gate, hardware,  # noqa: E402
                          load_protocol, protocol_path, study_root, case_root, data_dir, case_by_id)
import grape_data  # noqa: E402


# ---------------------------------------------------------------- protocol helpers
def train_split(cfg, protocol):
    """Production train split; settings may override it (declared deviation) only to the stride-7 'train'."""
    split = cfg.get('train_split_override') or protocol['data']['train_split']
    if split not in ('train_all', 'train'):
        raise ValueError('Train split must be train_all or train')
    return split


def stage_sequence(protocol, case):
    kind = case['kind']
    if kind == 'prep':
        return ['data']
    if kind == 'recipe':
        stages = []
        for g in protocol['recipe_check']['grid']:
            stages += [f"train.{g['id']}", f"eval.{g['id']}"]
        return stages + ['decide']
    tail = ['export', 'onnx-check'] if case['seed'] == 42 else []
    return ['train', 'eval'] + tail + (['compare'] if kind == 'kd' else [])


def upstream(cfg, protocol, case):
    kind = case['kind']
    if kind == 'prep':
        return []
    if kind == 'recipe':
        deps = [('prep', 'data')]
        if protocol['recipe_check']['train_split'] == 'train_all':  # recipe check v2 (DEVIATION-20261106)
            deps.append(('prep-train_all', 'data'))
        return deps
    deps = [('prep', 'data'), (protocol['recipe_check']['case'], 'decide')]
    if train_split(cfg, protocol) == 'train_all':
        deps.insert(1, ('prep-train_all', 'data'))
    if kind == 'kd':
        deps.append((case['teacher_case'], 'train'))
    return deps


def weights_for(cfg, protocol, case):
    if case['kind'] == 'prep':
        return {}
    model = protocol['recipe_check']['model'] if case['kind'] == 'recipe' else case['model']
    return {model: Path(cfg['weights'][model])}


def frozen_data_files(cfg, case, protocol):
    g = Path(cfg['grape_data'])
    files = [g / 'data-receipt.json', g / 'yolo' / 'build-index.json', g / 'manifests' / 'splits.json']
    splits = case.get('splits') or []
    if 'train_all' in splits or (case['kind'] in ('dense', 'kd') and train_split(cfg, protocol) == 'train_all') or (
            case['kind'] == 'recipe' and protocol['recipe_check']['train_split'] == 'train_all'):
        files += [g / 'data-receipt-train_all.json', g / 'yolo' / 'build-index-train_all.json',
                  g / 'manifests' / 'splits-train_all.json']
    return files


def runtime_files():
    return sorted(p for p in RUNTIME.rglob('*') if p.is_file() and p.suffix in ('.py', '.json', '.sh')
                  and '__pycache__' not in p.parts)


def package_versions(cfg):
    versions = {}
    for d in importlib.metadata.distributions(path=list(sys.path)):
        versions.setdefault(d.metadata['Name'].lower(), d.version)
    for name, expected in cfg.get('expected_packages', {}).items():
        if versions.get(name) != expected:
            raise ValueError(f'Pinned package differs: {name}: {versions.get(name)} != {expected}')
    return {k: versions[k] for k in sorted(versions)}


def identity(cfg, case):
    protocol = load_protocol(cfg)
    paths = [protocol_path(cfg)] + frozen_data_files(cfg, case, protocol)
    paths += list(weights_for(cfg, protocol, case).values())
    for dep_case, dep_stage in upstream(cfg, protocol, case):
        require(case_root(cfg, dep_case), dep_stage)
        paths.append(case_root(cfg, dep_case) / 'completed' / f'{dep_stage}.json')
    paths += runtime_files()
    return {'case': case, 'settings': cfg, 'protocol_sha256': sha(protocol_path(cfg)),
            'train_split': train_split(cfg, protocol) if case['kind'] in ('dense', 'kd') else None,
            'files': {str(p.resolve()): sha(p) for p in paths}, 'packages': package_versions(cfg),
            'python': sys.version, 'executable': sys.executable}


# ---------------------------------------------------------------- worker setup
def configure_worker(cfg, protocol, threads, need_gpu):
    allocation_gate(protocol['slurm']['min_cpus'])
    import torch
    import cv2
    torch.set_num_threads(threads)
    cv2.setNumThreads(1)
    torch.backends.cudnn.benchmark = False
    info = hardware()
    info.update(threads=threads, job_id=os.environ.get('SLURM_JOB_ID'), torch=torch.__version__,
                cuda_visible=os.environ.get('CUDA_VISIBLE_DEVICES'), device=str(cfg['device']))
    if need_gpu and str(cfg['device']) != 'cpu':
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError('Requires exactly one allocated CUDA GPU')
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        info['gpu'] = torch.cuda.get_device_name(0)
    return info


def device_string(cfg):
    return 'cpu' if str(cfg['device']) == 'cpu' else 'cuda:0'


def warmup_iterations(protocol, steps_per_epoch, epochs):
    """Ultralytics 8.4.152 BaseTrainer._get_warmup_iterations (no 100-iteration floor in this version)."""
    w = min(protocol['recipe']['ultralytics']['warmup_epochs'], max(epochs - 1, 0))
    return round(w * steps_per_epoch) if w > 0 else 0


def budget(protocol, images, epochs):
    b = protocol['recipe']['ultralytics']['batch']
    steps = math.ceil(images / b)
    return {'images': images, 'batch': b, 'steps_per_epoch': steps, 'epochs': epochs,
            'warmup_iterations': warmup_iterations(protocol, steps, epochs)}


def verify_split_images(cfg, index, split):
    root = Path(cfg['grape_data']) / 'yolo' / 'images' / split
    jobs = [(root / name, rec['sha256']) for name, rec in index['splits'][split].items()]
    with ThreadPoolExecutor(max_workers=8) as pool:
        ok = list(pool.map(lambda job: sha(job[0]) == job[1], jobs))
    bad = [str(job[0]) for job, good in zip(jobs, ok) if not good]
    if bad:
        raise ValueError(f'{len(bad)} changed images, e.g. {bad[:3]}')
    return {'split': split, 'images_verified': len(jobs)}


def compact_batches(batches):
    return {'count': len(batches), 'first': batches[:3], 'last': batches[-3:],
            'sha256_list': [b['sha256'][:16] for b in batches]}


def kd_config(protocol, seed):
    return dict(protocol['kd']['config'], init_seed=seed, mask_seed=seed + protocol['recipe']['mask_seed_offset'])


def recipe_choice(cfg, protocol):
    return require(case_root(cfg, protocol['recipe_check']['case']), 'decide')['recipe']


def checkpoint_of(cfg, case_id):
    return Path(require(case_root(cfg, case_id), 'train')['checkpoint'])


# ---------------------------------------------------------------- stages
def stage_data(cfg, protocol, case, work):
    out = {'splits': {}}
    for split in case['splits']:
        out['splits'][split] = grape_data.prepare_split(cfg, split)
    out['written_to'] = str(data_dir(cfg))
    out['frozen_data_written'] = False
    return out


def stage_train(cfg, protocol, work, model, seed, optimizer, lr0, epochs, split, kd_teacher=None, overrides=None):
    from grape_trainer import run_grape_training
    index = grape_data.load_index(cfg, [split, protocol['data']['val_split']])
    integrity = verify_split_images(cfg, index, split)
    yaml = grape_data.write_yaml(cfg, split, protocol['data']['val_split'], Path(work) / 'data.yaml')
    values = dict(protocol['recipe']['ultralytics'])
    overrides = dict(overrides or {})
    allowed = {'hsv_h', 'hsv_s', 'hsv_v', 'scale', 'translate', 'mixup', 'degrees'}  # augmentation only (DEVIATION-20261106)
    if set(overrides) - allowed:
        raise ValueError(f'Override outside the augmentation set: {sorted(set(overrides) - allowed)}')
    values.update(overrides)
    values.update(model=str(cfg['weights'][model]), data=str(yaml), project=str(work), name='train', exist_ok=False,
                  seed=seed, epochs=epochs, lr0=lr0, optimizer=optimizer, device=str(cfg['device']),
                  distill_model=str(kd_teacher) if kd_teacher else None)
    plan = budget(protocol, len(index['splits'][split]), epochs)
    kd = kd_config(protocol, seed) if kd_teacher else None
    meta = {'model': model, 'seed': seed, 'optimizer': optimizer, 'lr0': lr0, 'epochs': epochs, 'train_split': split,
            'augmentation_overrides': overrides,
            'kd': kd, 'teacher': str(kd_teacher) if kd_teacher else None}
    summary, trainer, batches = run_grape_training(
        overrides=values, work=work, budget=plan, freeze_bn=protocol['recipe']['freeze_bn'], label_index=index,
        kd_config=kd, source_checkpoint=cfg['weights'][model], meta=meta)
    write(Path(work) / 'batches.json', compact_batches(batches))
    audit = trainer.audit
    return {**meta, 'budget': plan, 'integrity': integrity, 'train': summary, 'checkpoint': str(Path(work) / 'student.pt'),
            'source_checkpoint': str(cfg['weights'][model]), 'source_checkpoint_sha256': sha(cfg['weights'][model]),
            'transfer': {k: v for k, v in audit['transfer'].items() if k != 'reinitialised'} | {
                'reinitialised_count': len(audit['transfer']['reinitialised'])},
            'kd_config': audit.get('kd_config'), 'epochs_log': audit['epochs'], 'optimizer_audit': audit['optimizer'],
            'teacher_initial_sha256': audit.get('teacher_initial_sha256'),
            'clipped_steps': sum(r['student_grad_norm'] > 10.0 for r in audit['gradient_checks'])}


def stage_eval(cfg, protocol, checkpoint, work, splits=None, sizes=None, per_video=None):
    from grape_eval import evaluate
    ev = protocol['evaluation']
    return evaluate(cfg, protocol, checkpoint, splits or ev['splits'], sizes or ev['sizes'], work,
                    device_string(cfg), per_video=per_video)


def stage_decide(cfg, protocol, root):
    q = protocol['recipe_check']
    table = []
    for g in q['grid']:
        res = require(root, f"eval.{g['id']}")['results'][q['eval_split']][str(q['eval_size'])]['metrics']
        tr = require(root, f"train.{g['id']}")['train']
        table.append({'id': g['id'], 'optimizer': g['optimizer'], 'lr0': g['lr0'], 'overrides': g.get('overrides', {}), 'AP': res['AP'], 'AP50': res['AP50'],
                      'APsmall': res['APsmall'], 'train_wall_seconds': tr['wall_seconds'], 'median_step_s': tr['median_step_s']})
    best = max(r['AP'] for r in table)
    near = [r for r in table if 100 * (best - r['AP']) <= q['tie_points']]
    chosen = near[0]  # grid order = tie-break order
    if chosen['AP'] < q['min_AP']:
        raise ValueError(f"Chosen arm {chosen['id']} below min_AP: {chosen['AP']}")
    return {'table': table, 'best_AP': best, 'tie_candidates': [r['id'] for r in near], 'chosen': chosen['id'],
            'recipe': {'optimizer': chosen['optimizer'], 'lr0': chosen['lr0'], 'overrides': chosen['overrides'],
                       'freeze_bn': protocol['recipe']['freeze_bn']},
            'rule': q['rule'], 'selection_split': q['eval_split']}


def stage_export(cfg, protocol, case, work):
    from grape_eval import export
    return export(protocol, checkpoint_of(cfg, case['id']), protocol['export']['sizes'], work)


def stage_onnx_check(cfg, protocol, case, root, work):
    from grape_eval import evaluate, OnnxPredictor
    oc = protocol['export']['onnx_check']
    graph = require(root, 'export')['graphs'][str(oc['size'])]
    native = require(root, 'eval')['results'][oc['split']][str(oc['size'])]['metrics']
    value = evaluate(cfg, protocol, graph['graph'], [oc['split']], [oc['size']], work, 'cpu',
                     predictor_factory=lambda s: OnnxPredictor(graph['graph'], s, oc['threads'], protocol['evaluation']),
                     per_video=[])
    onnx_m = value['results'][oc['split']][str(oc['size'])]['metrics']
    diff = {k: 100 * (onnx_m[k] - native[k]) for k in ('AP', 'AP50', 'APsmall')}
    if abs(diff['AP']) > oc['max_abs_AP_points']:
        raise ValueError(f"ONNX AP differs from native by {diff['AP']:.2f} points")
    return {'graph': graph['graph'], 'graph_sha256': graph['graph_sha256'], 'onnx': onnx_m, 'native': native,
            'diff_points': diff, 'prediction_files': value['prediction_files'], 'gate_points': oc['max_abs_AP_points']}


def stage_compare(cfg, protocol, case, root):
    control = case_root(cfg, case['control_case'])
    ct, ce = require(control, 'train'), require(control, 'eval')
    kt, ke = require(root, 'train'), require(root, 'eval')
    matching = {
        'initial_student_identical': ct['train']['initial_student_sha256'] == kt['train']['initial_student_sha256'],
        'batch_hash_list_identical': ct['train']['batch_hash_list_sha256'] == kt['train']['batch_hash_list_sha256'],
        'same_recipe': all(ct.get(k) == kt.get(k) for k in ('optimizer', 'lr0', 'epochs', 'seed', 'train_split',
                                                             'augmentation_overrides')),
        'same_budget': ct['budget'] == kt['budget']}
    if not matching['same_recipe'] or not matching['same_budget']:
        raise ValueError(f'KD and control are not matched: {matching}')
    deltas = {}
    for split, by_size in ke['results'].items():
        for size, entry in by_size.items():
            c = ce['results'][split][size]['metrics']
            deltas[f'{split}@{size}'] = {k: 100 * (entry['metrics'][k] - c[k]) for k in ('AP', 'AP50', 'APsmall')}
    return {'control_case': case['control_case'], 'teacher_case': case['teacher_case'], 'matching': matching,
            'delta_points_kd_minus_control': deltas}


# ---------------------------------------------------------------- worker / suite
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
        name, _, gid = stage.partition('.')
        threads = protocol['recipe']['train_threads'] if name == 'train' else 8
        report['hardware'] = configure_worker(cfg, protocol, threads, need_gpu=name in ('train', 'eval'))
        q = protocol['recipe_check']
        if stage == 'data':
            value = stage_data(cfg, protocol, case, work)
        elif case['kind'] == 'recipe' and name == 'train':
            g = next(x for x in q['grid'] if x['id'] == gid)
            value = stage_train(cfg, protocol, work, q['model'], q['seed'], g['optimizer'], g['lr0'], q['epochs'],
                                q['train_split'], overrides=g.get('overrides'))
        elif case['kind'] == 'recipe' and name == 'eval':
            ckpt = Path(require(root, f'train.{gid}')['checkpoint'])
            value = stage_eval(cfg, protocol, ckpt, work, [q['eval_split']], [q['eval_size']], per_video=[])
        elif stage == 'decide':
            value = stage_decide(cfg, protocol, root)
        elif stage == 'train':
            recipe = recipe_choice(cfg, protocol)
            teacher = checkpoint_of(cfg, case['teacher_case']) if case['kind'] == 'kd' else None
            value = stage_train(cfg, protocol, work, case['model'], case['seed'], recipe['optimizer'], recipe['lr0'],
                                protocol['recipe']['epochs'], train_split(cfg, protocol), kd_teacher=teacher,
                                overrides=recipe.get('overrides'))
            value['recipe_source'] = f"{q['case']}/completed/decide.json"
        elif stage == 'eval':
            value = stage_eval(cfg, protocol, checkpoint_of(cfg, case['id']), work)
        elif stage == 'export':
            value = stage_export(cfg, protocol, case, work)
        elif stage == 'onnx-check':
            value = stage_onnx_check(cfg, protocol, case, root, work)
        elif stage == 'compare':
            value = stage_compare(cfg, protocol, case, root)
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


def stage_env(protocol, stage):
    env = dict(os.environ)
    threads = str(protocol['recipe']['train_threads'] if stage.startswith('train') else 8)
    env.update(OMP_NUM_THREADS=threads, MKL_NUM_THREADS=threads, OPENBLAS_NUM_THREADS=threads,
               CUBLAS_WORKSPACE_CONFIG=':4096:8', YOLO_AUTOINSTALL='false', YOLO_OFFLINE='true',
               PYTHONDONTWRITEBYTECODE='1')
    return env


def suite(cfg, case, settings_path):
    protocol = load_protocol(cfg)
    allocation_gate(protocol['slurm']['min_cpus'])
    root = case_root(cfg, case['id'])
    root.mkdir(parents=True, exist_ok=True)
    frozen = identity(cfg, case)
    if (root / 'identity.json').exists():
        if read(root / 'identity.json') != frozen:
            raise ValueError('Case identity changed; use a new study root or a new case id')
    else:
        write(root / 'identity.json', frozen)
    descriptor = os.open(root / 'running.lock', os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.write(descriptor, f"{os.environ.get('SLURM_JOB_ID', 'local')}:{os.getpid()}\n".encode())  # job.sh trap removes its own locks
    os.close(descriptor)
    try:
        for stage in stage_sequence(protocol, case):
            if passed(root, stage):
                print(f"SKIP {case['id']} {stage} (already passed)", flush=True)
                continue
            command = [sys.executable, '-u', str(Path(__file__).resolve()), '--settings', str(settings_path),
                       '--case', case['id'], '--mode', 'worker', '--stage', stage]
            log = root / 'logs' / (stage + '-' + uuid.uuid4().hex[:8] + '.log')
            log.parent.mkdir(exist_ok=True)
            started = time.time()
            with log.open('w', encoding='utf-8') as output:
                code = subprocess.run(command, env=stage_env(protocol, stage), stdout=output,
                                      stderr=subprocess.STDOUT).returncode
            print(f"{'PASS' if code == 0 else 'FAILED'} {case['id']} {stage} {time.time() - started:.0f}s log: {log}", flush=True)
            if code != 0:
                break  # later stages depend on this one; fail closed
        return summarize(cfg, case, root)
    finally:
        (root / 'running.lock').unlink()


# ---------------------------------------------------------------- summaries
def summarize(cfg, case, root):
    protocol = load_protocol(cfg)
    rows = []
    for stage in stage_sequence(protocol, case):
        row = {'stage': stage, 'status': 'incomplete'}
        try:
            value = require(root, stage)
            row['status'] = 'passed'
            for key in ('recipe', 'chosen', 'table', 'checkpoint', 'graphs', 'diff_points', 'matching',
                        'delta_points_kd_minus_control'):
                if key in value:
                    row[key] = value[key]
            if 'results' in value:
                row['results'] = {s: {z: e['metrics'] | ({'per_video': e['per_video']} if 'per_video' in e else {})
                                      for z, e in by.items()} for s, by in value['results'].items()}
            if stage.startswith('train'):
                row['train'] = {k: value['train'][k] for k in ('wall_seconds', 'median_step_s', 'batch_hash_list_sha256',
                                                               'initial_student_sha256', 'peak_gpu_memory_gb')}
                row['budget'] = value['budget']
        except Exception as error:
            row['reason'] = str(error)
        rows.append(row)
    summary = {'status': 'passed' if all(r['status'] == 'passed' for r in rows) else 'partial', 'case': case,
               'stages': rows, 'AP_units': 'accuracy 0-1 in results; deltas in AP points'}
    write(root / 'summary.json', summary)
    return summary


def study_table(cfg):
    protocol = load_protocol(cfg)
    ev = protocol['evaluation']
    rows = []
    for case in protocol['cases']:
        if case['kind'] not in ('dense', 'kd'):
            continue
        root = case_root(cfg, case['id'])
        if not passed(root, 'eval'):
            continue
        value = require(root, 'eval')
        for split in ev['splits']:
            for size in ev['sizes']:
                m = value['results'][split][str(size)]['metrics']
                rows.append({'case': case['id'], 'model': case['model'], 'arm': 'KD-A' if case['kind'] == 'kd' else 'dense',
                             'seed': case['seed'], 'split': split, 'size': size, 'AP': round(100 * m['AP'], 2),
                             'AP50': round(100 * m['AP50'], 2), 'AP75': round(100 * m['AP75'], 2),
                             'APsmall': round(100 * m['APsmall'], 2), 'APmedium': round(100 * m['APmedium'], 2),
                             'AR100': round(100 * m['AR100'], 2)})
    out = study_root(cfg) / 'results'
    out.mkdir(parents=True, exist_ok=True)
    if rows:
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        (out / 'study-table.csv').write_text(buf.getvalue(), encoding='utf-8')
    lines = ['| case | split | size | AP | AP50 | AP-small |', '|---|---|---|---|---|---|']
    lines += [f"| {r['case']} | {r['split']} | {r['size']} | {r['AP']:.2f} | {r['AP50']:.2f} | {r['APsmall']:.2f} |" for r in rows]
    (out / 'study-table.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return '\n'.join(lines)


def plan_text(cfg, protocol):
    lines = [f"{protocol['study']}: {len(protocol['cases'])} cases"]
    for case in protocol['cases']:
        lines.append(f"  {case['id']:<20} {', '.join(stage_sequence(protocol, case))}")
    q = protocol['recipe_check']
    lines.append(f"recipe check: {q['model']} {q['epochs']} ep on '{q['train_split']}', arms {[g['id'] for g in q['grid']]}")
    lines.append(f"production: {protocol['recipe']['epochs']} ep on '{train_split(cfg, protocol)}'")
    return '\n'.join(lines)


def check(cfg, protocol):
    """Login-node static check (stdlib only): inputs present, runtime modules present, case ids consistent."""
    problems = []
    g = Path(cfg['grape_data'])
    for p in [g / 'data-receipt.json', g / 'yolo' / 'build-index.json', Path(cfg['python'])] + \
             [Path(v) for v in cfg['weights'].values()]:
        if not p.exists():
            problems.append(f'missing {p}')
    if read(g / 'data-receipt.json').get('status') != 'passed':
        problems.append('frozen data receipt not passed')
    ta = g / 'data-receipt-train_all.json'
    train_all = ta.exists() and read(ta).get('status') == 'passed'
    for module in ('p2_training_20261023/p2_trainer.py', 'p2_training_20261023/p2_kd.py', 'p2_training_20261023/p2_dataset.py',
                   'p2_training_20261023/p2_common.py', 'paper_diagnostics.py', 'test_trt_simplified.py',
                   'small_detectors_20261018/study_common.py'):
        if not (RUNTIME / module).exists():
            problems.append(f'runtime module missing: {module}')
    ids = [c['id'] for c in protocol['cases']]
    if len(ids) != len(set(ids)):
        problems.append('duplicate case ids')
    for c in protocol['cases']:
        for key in ('teacher_case', 'control_case'):
            if key in c and c[key] not in ids:
                problems.append(f"{c['id']}: unknown {key}")
        if c['kind'] in ('dense', 'kd') and c['model'] not in cfg['weights']:
            problems.append(f"{c['id']}: no weights")
    try:  # importlib.metadata only (no numpy/torch import): safe on the login node
        versions = package_versions(cfg)
        pins = {k: versions.get(k) for k in cfg.get('expected_packages', {})}
    except ValueError as error:
        problems.append(str(error))
        pins = None
    return {'problems': problems, 'train_all_ready': train_all, 'pins': pins,
            'train_split': train_split(cfg, protocol)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--settings', type=Path, required=True)
    parser.add_argument('--case', action='append', default=[])
    parser.add_argument('--mode', choices=['plan', 'check', 'all', 'worker', 'summarize'], default='plan')
    parser.add_argument('--stage')
    args = parser.parse_args()
    cfg = read(args.settings)
    protocol = load_protocol(cfg)
    if args.mode == 'plan':
        print(plan_text(cfg, protocol))
        return
    if args.mode == 'check':
        result = check(cfg, protocol)
        print(result)
        raise SystemExit(1 if result['problems'] else 0)
    if args.mode == 'summarize':
        for cid in args.case or [c['id'] for c in protocol['cases']]:
            root = case_root(cfg, cid)
            if root.exists():
                print(cid, summarize(cfg, case_by_id(protocol, cid), root)['status'])
        print(study_table(cfg))
        return
    if not args.case:
        parser.error('--case is required for all/worker')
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
    study_table(cfg)
    write(study_root(cfg) / 'results' / f"status-{os.environ.get('SLURM_JOB_ID', 'local')}.json", statuses)
    print('STUDY', statuses, flush=True)
    if any(v != 'passed' for v in statuses.values()):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
