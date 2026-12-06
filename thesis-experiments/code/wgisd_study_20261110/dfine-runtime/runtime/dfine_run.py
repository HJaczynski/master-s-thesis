"""D-FINE fine-tuning on one WGISD CV fold with a FIXED epoch budget and final-epoch EMA weights.

Pre-registered in ../dfine-protocol.json. Differences from the stock D-FINE loop (src/solver/det_solver.py):
the best-on-validation stage-1 checkpoint is NOT reloaded when augmentation stops, the EMA decay is NOT searched on validation,
and no 'best' checkpoint is kept. The validation loader (held-out fold, or the inner fold for budget runs) is evaluated for
logging only. The model, criterion, data pipeline, optimiser, EMA, AMP and train_one_epoch/evaluate are the repository's own.

Modes:
  train  --arm A --fold K            fold run at the chosen budget (ROOT/budget/<arch>.json)
  train  --arm A --inner --epochs E  budget run on the inner split (train folds 2-4, validate fold 1)
  train  --arm A --smoke             2-epoch, 10-image smoke (CPU or GPU)
  budget --arm A                     choose the budget from the inner receipts (stdlib; login node)
"""
import argparse
import os
from pathlib import Path
import shutil
import sys
import time
import traceback
from common import HERE, ROOT, allocation, arch, budget, config, now, read, run_dir, run_tag, sha, tmp_root, write


def yaml_text(spec, recipe, train_json, val_json, epochs, out_dir, smoke, cuda):
    import yaml
    cfg = config(); stop = max(1, round(recipe['aug_stop_fraction'] * epochs)); batch = 2 if smoke else recipe['batch']
    lr, blr = recipe['lr'], recipe['backbone_lr']
    doc = {'__include__': [str(Path(cfg['repo']) / spec['config'])], 'output_dir': str(out_dir), 'num_classes': 1, 'remap_mscoco_category': False,
           'epochs': epochs, 'use_amp': bool(recipe['amp'] and cuda), 'checkpoint_freq': 1000000, 'print_freq': 50, 'HGNetv2': {'pretrained': False},
           'train_dataloader': {'total_batch_size': batch, 'num_workers': 2 if smoke else recipe['workers'],
                                'dataset': {'img_folder': cfg['images'], 'ann_file': str(train_json), 'transforms': {'policy': {'epoch': stop}}}, 'collate_fn': {'stop_epoch': stop}},
           'val_dataloader': {'total_batch_size': batch, 'num_workers': 2 if smoke else recipe['workers'], 'dataset': {'img_folder': cfg['images'], 'ann_file': str(val_json)}},
           'optimizer': {'type': 'AdamW', 'lr': lr, 'betas': [0.9, 0.999], 'weight_decay': recipe['weight_decay'],
                         'params': [{'params': '^(?=.*backbone)(?!.*norm|bn).*$', 'lr': blr},
                                    {'params': '^(?=.*backbone)(?=.*norm|bn).*$', 'lr': blr, 'weight_decay': 0.0},
                                    {'params': '^(?=.*(?:encoder|decoder))(?=.*(?:norm|bn|bias)).*$', 'weight_decay': 0.0}]},
           'lr_warmup_scheduler': {'type': 'LinearWarmup', 'warmup_duration': 4 if smoke else recipe['warmup_iterations']}}
    return yaml.safe_dump(doc, sort_keys=False), stop, batch


def train(arm, fold, epochs, inner, smoke):
    started = time.time(); hardware = allocation(); cfg = config(); spec = cfg['arms'][arm]; recipe = cfg['recipe']; seed = cfg['seed']
    if smoke: epochs = 2
    elif inner:
        if epochs not in cfg['budget_candidates']: raise ValueError('Undeclared budget candidate')
        if arm not in cfg['budget_arms']: raise ValueError('Budget runs are declared only for ' + str(cfg['budget_arms']))
    else:
        if fold not in range(5): raise ValueError('Fold must be 0-4')
        if epochs is not None: raise ValueError('Fold runs take the budget from ROOT/budget')
        epochs = budget(arm)
        if read(ROOT / 'smoke' / 'training' / f'smoke-{arm}' / 'receipt.json')['status'] != 'passed': raise ValueError('Smoke run must pass first')
    result = run_dir(arm, fold, epochs, inner, smoke); tag = run_tag(arm, epochs, inner, smoke)
    result.mkdir(parents=True, exist_ok=False)
    data = HERE / 'data'; names = ('smoke-train.json', 'smoke-val.json') if smoke else ('inner-train.json', 'inner-val.json') if inner else (f'f{fold}-train.json', f'f{fold}-val.json')
    work = tmp_root() / f'run-{tag}-f{fold}'; work.mkdir(parents=True, exist_ok=False)
    try:
        sys.path[:0] = [cfg['repo'], str(HERE / 'shims')]
        import torch
        cuda = torch.cuda.is_available()
        if not smoke and (not cuda or torch.cuda.device_count() != 1): raise ValueError('Need exactly one visible GPU')
        hardware['device'] = torch.cuda.get_device_name(0) if cuda else 'cpu'
        torch.set_num_threads(4)
        text, stop, batch = yaml_text(spec, recipe, data / names[0], data / names[1], epochs, work / 'out', smoke, cuda)
        (result / 'run.yml').write_text(text)
        from src.core import YAMLConfig
        from src.misc import dist_utils
        from src.solver.det_engine import evaluate, train_one_epoch
        from src.solver.det_solver import DetSolver
        dist_utils.setup_distributed(0, 'builtin', seed=seed)
        weights = str(Path(cfg['weights_dir']) / spec['weights'])
        ycfg = YAMLConfig(str(result / 'run.yml'), tuning=weights, seed=seed)
        solver = DetSolver(ycfg); solver.train()
        counts = {'train': len(solver.train_dataloader.dataset), 'val': len(solver.val_dataloader.dataset), 'iterations_per_epoch': len(solver.train_dataloader)}
        expected = cfg['data'][names[0]]['images'], cfg['data'][names[1]]['images']
        if (counts['train'], counts['val']) != expected: raise ValueError(f'Dataset length differs: {counts} vs {expected}')
        if solver.train_dataloader.collate_fn.stop_epoch != stop or solver.ema is None or ycfg.epochs != epochs: raise ValueError('Effective schedule differs')
        if solver.train_dataloader.batch_size != batch: raise ValueError('Effective batch differs')
        lrs = sorted({round(g['initial_lr'] if 'initial_lr' in g else g['lr'], 12) for g in solver.optimizer.param_groups})
        if not smoke and lrs != sorted({recipe['lr'], recipe['backbone_lr']}): raise ValueError(f'Effective learning rates differ: {lrs}')
        n_params = sum(p.numel() for p in dist_utils.de_parallel(solver.model).parameters())
        write(result / 'setup.json', {'status': 'passed', 'tag': tag, 'arm': arm, 'fold': fold, 'inner': inner, 'smoke': smoke, 'epochs': epochs, 'aug_stop_epoch': stop, 'batch': batch,
                                      'counts': counts, 'learning_rates': lrs, 'parameters': n_params, 'amp': solver.scaler is not None, 'weights': weights, 'weights_sha256': sha(weights),
                                      'torch': torch.__version__, 'hardware': hardware})
        log = []; every = 1 if smoke else cfg['eval_every']
        for epoch in range(epochs):
            solver.train_dataloader.set_epoch(epoch)
            stats = train_one_epoch(solver.model, solver.criterion, solver.train_dataloader, solver.optimizer, solver.device, epoch, use_wandb=False,
                                    max_norm=ycfg.clip_max_norm, epochs=epochs, print_freq=ycfg.print_freq, ema=solver.ema, scaler=solver.scaler,
                                    lr_warmup_scheduler=solver.lr_warmup_scheduler, writer=None, output_dir=None)
            if solver.lr_warmup_scheduler is None or solver.lr_warmup_scheduler.finished(): solver.lr_scheduler.step()
            solver.last_epoch += 1
            row = {'epoch': epoch + 1, 'loss': float(stats['loss']), 'lr': float(stats['lr'])}
            if (epoch + 1) % every == 0 or epoch + 1 == epochs:
                test, _ = evaluate(solver.ema.module, solver.criterion, solver.postprocessor, solver.val_dataloader, solver.evaluator, solver.device, epoch, False)
                row.update(val_AP=float(test['coco_eval_bbox'][0]), val_AP50=float(test['coco_eval_bbox'][1]))
            log.append(row); write(result / 'epochs.json', log)
        if len(log) != epochs or 'val_AP' not in log[-1]: raise ValueError('Training ended before the declared budget')
        state = {k: v.detach().float().cpu() if v.dtype.is_floating_point else v.detach().cpu() for k, v in solver.ema.module.state_dict().items()}
        # 'anchors' is a constant buffer in which D-FINE marks out-of-range anchors with +inf by design (stride-8 border cells); everything else must be finite.
        bad = sorted(k for k, v in state.items() if v.dtype.is_floating_point and not torch.isfinite(v).all().item()
                     and not (k.split('.')[-1] == 'anchors' and not torch.isnan(v).any().item() and not torch.isneginf(v).any().item()))
        if bad: raise ValueError(f'Nonfinite EMA weights: {bad[:10]}')
        out = result / 'selected.pth'
        torch.save({'model': state, 'wgisd': {'tag': tag, 'arm': arm, 'fold': fold, 'epochs': epochs, 'selection': 'final-epoch EMA'}}, out)
        check = torch.load(out, map_location='cpu')['model']
        if set(check) != set(state) or not all(torch.equal(check[k], state[k]) for k in state): raise ValueError('Checkpoint reload identity failed')
        write(result / 'receipt.json', {'status': 'passed', 'tag': tag, 'arm': arm, 'arch': arch(arm), 'fold': fold, 'inner': inner, 'smoke': smoke, 'epochs': epochs, 'budget': epochs,
                                        'aug_stop_epoch': stop, 'selection': 'final-epoch EMA', 'val_split': names[1], 'final': log[-1], 'parameters': n_params,
                                        'selected': {'checkpoint': str(out), 'checkpoint_sha256': sha(out), 'epoch': epochs, 'val_AP': log[-1]['val_AP'], 'val_AP50': log[-1]['val_AP50']},
                                        'run_yml_sha256': sha(result / 'run.yml'), 'weights_sha256': sha(weights), 'hardware': hardware, 'elapsed_s': round(time.time() - started, 1), 'finished_at': now()})
    except BaseException as exc:
        write(result / 'failure.json', {'status': 'failed', 'error': repr(exc), 'traceback': traceback.format_exc(), 'at': now()})
        raise
    finally:
        shutil.rmtree(work, ignore_errors=True)


def choose_budget(arm):
    cfg = config(); a = arch(arm); out = ROOT / 'budget' / f'{a}.json'
    if out.exists(): raise SystemExit('Budget already chosen; it is final')
    rows = []
    for e in cfg['budget_candidates']:
        r = read(run_dir(arm, 0, e, inner=True) / 'receipt.json')
        if r['status'] != 'passed' or r['epochs'] != e: raise ValueError('Inner run not passed')
        rows.append({'epochs': e, 'inner_val_AP': 100 * r['final']['val_AP'], 'inner_val_AP50': 100 * r['final']['val_AP50'], 'checkpoint_sha256': r['selected']['checkpoint_sha256']})
    best = max(r['inner_val_AP'] for r in rows)
    chosen = min((r for r in rows if r['inner_val_AP'] >= best - cfg['budget_tolerance_points']), key=lambda r: r['epochs'])
    write(out, {'status': 'passed', 'arch': a, 'arm': arm, 'epochs': chosen['epochs'], 'rule': f"highest inner-validation mAP50-95; smaller budget if within {cfg['budget_tolerance_points']} points",
                'candidates': rows, 'split': 'train folds 2-4, validate fold 1 (fold 0 untouched)', 'chosen_at': now()})
    print(f"budget {a}: {chosen['epochs']} epochs; candidates {[(r['epochs'], round(r['inner_val_AP'], 2)) for r in rows]}")


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('mode', choices=['train', 'budget']); p.add_argument('--arm', required=True); p.add_argument('--fold', type=int, default=0)
    p.add_argument('--epochs', type=int); p.add_argument('--inner', action='store_true'); p.add_argument('--smoke', action='store_true'); a = p.parse_args()
    if a.mode == 'budget': choose_budget(a.arm)
    else: train(a.arm, a.fold, a.epochs, a.inner, a.smoke)
