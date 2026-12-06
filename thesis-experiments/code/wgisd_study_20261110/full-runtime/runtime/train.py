"""WGISD full-train (secondary protocol-matched run) dense training, derived from the CV fold runtime: audited transfer and gradients, FP32 EMA checkpoints, FINAL-EPOCH selection, no silent recovery.

CV deviation from runtime/train.py: the held-out fold is only logged during training; the selected checkpoint is the
final-epoch EMA (no selection on the evaluation fold). Dense smoke receipts are read from the fold-0 root.

Adapted from grape_deploy_20261107/train.py. Differences: WGISD split manifest, run tags model-i<imgsz>-s<seed>,
runs restricted to config['runs'], per-epoch checkpoints kept node-local with only the selected one copied to the study root.
"""
import argparse
from copy import deepcopy
import hashlib
import math
import os
from pathlib import Path
import shutil
import time
import traceback
from common import ROOT, allocation, config, dataset_copy, now, read, sha, smoke_root, tmp_root, write

KEYS = {'P': 'metrics/precision(B)', 'R': 'metrics/recall(B)', 'mAP50': 'metrics/mAP50(B)', 'mAP50_95': 'metrics/mAP50-95(B)'}


def state_hash(model):
    import torch
    h = hashlib.sha256()
    for k, v in sorted(model.state_dict().items()):
        x = v.detach().cpu().contiguous()
        h.update(k.encode()); h.update(str((x.dtype, tuple(x.shape))).encode()); h.update(x.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def summary(metrics):
    out = {k: float(metrics[v]) for k, v in KEYS.items()}
    p, r = out['P'], out['R']
    out['F1'] = 2 * p * r / (p + r) if p + r > 0 else 0.0
    return out


def run(model_name, imgsz, seed, smoke):
    started = time.time()
    hardware = allocation()
    import torch
    import ultralytics
    from ultralytics.models.yolo.detect import DetectionTrainer
    from ultralytics.nn.tasks import load_checkpoint
    from ultralytics.utils.torch_utils import unwrap_model
    cfg = config(); recipe = dict(cfg['train'])
    if model_name not in cfg['weights']: raise ValueError('Unknown model')
    if smoke:
        if (imgsz, seed) != (640, 42): raise ValueError('Smoke runs use imgsz 640, seed 42')
    else:
        if [model_name, imgsz, seed] not in cfg['runs']: raise ValueError('Run is not in the declared run list')
        for name in cfg['weights']:
            receipt = read(smoke_root() / 'training' / ('smoke-' + name) / 'receipt.json')
            if receipt['status'] != 'passed' or not receipt['smoke']: raise ValueError('All smoke runs must pass first')
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1: raise ValueError('Need exactly one visible GPU')
    hardware['gpu'] = torch.cuda.get_device_name(0)
    torch.set_num_threads(4); torch.set_num_interop_threads(1)
    tag = ('smoke-' + model_name) if smoke else f'{model_name}-i{imgsz}-s{seed}'
    result = ROOT / 'training' / tag
    result.mkdir(parents=True, exist_ok=False)
    yaml, counts = dataset_copy(tag, smoke)
    ckpt_dir = tmp_root() / f'ckpt-{tag}'; ckpt_dir.mkdir(parents=True, exist_ok=False)
    recipe.update(seed=seed, imgsz=imgsz)
    if smoke: recipe.update(epochs=2, batch=2, nbs=2, workers=2, close_mosaic=0)
    recipe.update(model=cfg['weights'][model_name], data=str(yaml), project=str(result), name='run', exist_ok=False, device='0')
    source, _ = load_checkpoint(cfg['weights'][model_name]); source = source.float()
    source_state = {k: v.detach().cpu().clone() for k, v in source.state_dict().items()}; del source

    class AuditedTrainer(DetectionTrainer):
        def _setup_train(self):
            super()._setup_train()
            self.records = []; self.selected = None; self.steps_checked = 0
            model = unwrap_model(self.model)
            if model.model[-1].nc != 1: raise ValueError('Wrong class count')
            head = f'model.{len(model.model)-1}.'; transferred = []; reinitialised = []
            for k, v in model.state_dict().items():
                ref = source_state.get(k)
                if ref is not None and ref.shape == v.shape:
                    if not torch.equal(ref.to(v.dtype), v.detach().cpu()): raise ValueError(f'Transfer differs: {k}')
                    transferred.append(k)
                else:
                    if not k.startswith(head): raise ValueError(f'Reinitialised outside head: {k}')
                    reinitialised.append(k)
            if not transferred or not reinitialised: raise ValueError('Invalid transfer pattern')
            for k, expected in recipe.items():
                if k in ('model', 'data', 'project', 'name', 'exist_ok', 'device'): continue
                actual = getattr(self.args, k)
                if actual != expected: raise ValueError(f'Effective argument differs {k}: {actual} != {expected}')
            if type(self.optimizer).__name__ != 'SGD' or self.accumulate != 1: raise ValueError('Optimizer/accumulation differs')
            if len(self.train_loader.dataset) != counts['train'] or len(self.test_loader.dataset) != counts['val']: raise ValueError('Dataset length differs')
            self.initial_hash = state_hash(model)
            write(result / 'setup.json', {'status': 'passed', 'hardware': hardware, 'effective_args': vars(self.args),
                                          'transfer': {'transferred': len(transferred), 'reinitialised': reinitialised},
                                          'initial_state_sha256': self.initial_hash, 'counts': counts, 'ultralytics': ultralytics.__version__, 'torch': torch.__version__})

        def optimizer_step(self):
            if self.batch_size != recipe['batch'] or self.accumulate != 1: raise ValueError('Batch changed, possibly automatic OOM recovery')
            grads = [p.grad for p in self.model.parameters() if p.grad is not None]
            if not grads or not all(torch.isfinite(g).all().item() for g in grads) or not any(torch.count_nonzero(g).item() for g in grads):
                raise ValueError('Missing, zero or nonfinite gradients')
            self.steps_checked += 1
            super().optimizer_step()

        def _handle_nan_recovery(self, epoch):
            if self.loss is not None and not torch.isfinite(self.loss).all(): raise ValueError('Nonfinite training loss; no automatic recovery')
            return False

        def save_model(self):
            score = float(self.metrics[KEYS['mAP50_95']]); epoch = int(self.epoch) + 1
            if not math.isfinite(score): raise ValueError('Nonfinite validation AP')
            ema = deepcopy(self.ema.ema).float().cpu().eval()
            if hasattr(ema, 'criterion'): ema.criterion = None
            if not all(torch.isfinite(v).all().item() for v in ema.state_dict().values()): raise ValueError('Nonfinite EMA; no sanitisation')
            digest = state_hash(ema)
            if digest == self.initial_hash: raise ValueError('Model did not change')
            record = {'epoch': epoch, 'val_AP': score, 'val': summary(self.metrics), 'metrics': dict(self.metrics), 'state_sha256': digest, 'steps_checked': self.steps_checked}
            path = ckpt_dir / f'epoch-{epoch:03d}.pt'
            if path.exists(): raise ValueError('Duplicate epoch checkpoint')
            torch.save({'model': ema, 'ema': None, 'optimizer': None, 'epoch': epoch - 1, 'train_args': vars(self.args),
                        'train_metrics': dict(self.metrics), 'version': ultralytics.__version__, 'date': now(),
                        'wgisd_study': {'tag': tag, 'epoch_one_based': epoch, 'val_AP': score, 'state_sha256': digest}}, path)
            check, raw = load_checkpoint(path)
            if raw['epoch'] != epoch - 1 or state_hash(check.float()) != digest: raise ValueError('Checkpoint reload identity failed')
            record.update(checkpoint_sha256=sha(path))
            self.records.append(record)
            chosen = self.records[-1]   # final-epoch EMA
            self.selected = chosen
            keep = {f'epoch-{chosen["epoch"]:03d}.pt', path.name}
            for old in ckpt_dir.glob('epoch-*.pt'):
                if old.name not in keep: old.unlink()
            self.best = ckpt_dir / f'epoch-{chosen["epoch"]:03d}.pt'; self.last = path
            write(result / 'epochs.json', self.records)
            write(result / 'selected.json', dict(chosen, selection='final-epoch EMA', split='logged-only images (inside the training set)', status='provisional'))
            return True

        def final_eval(self):
            # Do not strip, recast, overwrite metadata, or add another validation row.
            if len(self.records) != recipe['epochs']: raise ValueError('Training ended before the declared cap')
            chosen = self.records[-1]
            if chosen != self.selected: raise ValueError('Selection mismatch')
            src = ckpt_dir / f'epoch-{chosen["epoch"]:03d}.pt'; out = result / 'selected.pt'
            if sha(src) != chosen['checkpoint_sha256']: raise ValueError('Selected checkpoint changed on node-local storage')
            shutil.copyfile(src, out)
            if sha(out) != chosen['checkpoint_sha256']: raise ValueError('Selected checkpoint copy differs')
            check, raw = load_checkpoint(out)
            if raw['epoch'] != chosen['epoch'] - 1 or state_hash(check.float()) != chosen['state_sha256']: raise ValueError('Selected checkpoint reload identity failed')
            write(result / 'selected.json', dict(chosen, checkpoint=str(out), selection='final-epoch EMA', split='logged-only images (inside the training set)', status='passed'))

    trainer = AuditedTrainer(overrides=recipe)
    try:
        trainer.train()
        selected = read(result / 'selected.json')
        if selected['status'] != 'passed': raise ValueError('No passed selected checkpoint')
        write(result / 'receipt.json', {'status': 'passed', 'tag': tag, 'model': model_name, 'imgsz': imgsz, 'seed': seed, 'smoke': smoke, 'epochs': recipe['epochs'],
                                        'selected': {k: selected[k] for k in ('epoch', 'val_AP', 'val', 'state_sha256', 'checkpoint_sha256', 'checkpoint')},
                                        'last': {k: trainer.records[-1][k] for k in ('epoch', 'val_AP', 'val')},
                                        'source_sha256': sha(cfg['weights'][model_name]), 'hardware': hardware, 'elapsed_s': round(time.time() - started, 1), 'finished_at': now()})
    except Exception as exc:
        write(result / 'failure.json', {'status': 'failed', 'error': str(exc), 'traceback': traceback.format_exc(), 'at': now()})
        raise
    finally:
        shutil.rmtree(ckpt_dir, ignore_errors=True); shutil.rmtree(Path(yaml).parent, ignore_errors=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--model', required=True); p.add_argument('--imgsz', type=int, default=640)
    p.add_argument('--seed', type=int, default=42); p.add_argument('--smoke', action='store_true')
    a = p.parse_args(); run(a.model, a.imgsz, a.seed, a.smoke)
