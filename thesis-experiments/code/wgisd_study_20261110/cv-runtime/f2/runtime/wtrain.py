"""Graph-preserving audited training of pruned WGISD models: plain fine-tuning or KD-A (p2_kd.py, unchanged).

Adapted from runtime/train.py (audits, validation-based selection, node-local checkpoints) and from
p2_training_20261023/p2_trainer.py (preserve_graph get_model, KD wrapper checks, student extraction from the EMA).
"""
from copy import deepcopy
import hashlib
import math
from pathlib import Path
import shutil
import time
import traceback
from common import best_epoch, now, sha, tmp_root, write

KEYS = {'P': 'metrics/precision(B)', 'R': 'metrics/recall(B)', 'mAP50': 'metrics/mAP50(B)', 'mAP50_95': 'metrics/mAP50-95(B)'}
SKIP = ('model', 'data', 'project', 'name', 'exist_ok', 'device')


def state_hash(model):
    import torch
    h = hashlib.sha256()
    for k, v in sorted(model.state_dict().items()):
        x = v.detach().cpu().contiguous()
        h.update(k.encode()); h.update(str((x.dtype, tuple(x.shape))).encode()); h.update(x.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def load_model(path):
    import p2b_modules  # noqa: F401  (pruned checkpoints pickle p2b_modules.C2fV2)
    from ultralytics.nn.tasks import load_checkpoint
    model, ckpt = load_checkpoint(str(path))
    return model.float().eval(), ckpt


def checkpoint_state_hash(path):
    return state_hash(load_model(path)[0])


def summary(metrics):
    out = {k: float(metrics[v]) for k, v in KEYS.items()}
    p, r = out['P'], out['R']
    out['F1'] = 2 * p * r / (p + r) if p + r > 0 else 0.0
    return out


def student_of(wrapped):
    return getattr(wrapped, 'student_model', wrapped)


def clean_student(wrapped):
    """FP32 CPU copy of the (EMA) student without distillation hooks or criterion."""
    from ultralytics.nn.distill_model import DistillationModel
    student = deepcopy(student_of(wrapped)).float().cpu().eval()
    for module in student.modules():
        DistillationModel._clear_feature_hooks(module)
    student.criterion = None
    return student


def train_run(*, tag, start, teacher, recipe, yaml, counts, result, selection, kd_config, hardware, extra=None):
    """One audited run. selection: 'best' (maximum validation mAP50-95, earliest tie) or 'last' (final-epoch EMA).
    Writes setup.json, epochs.json, selected.json, selected.pt and receipt.json into `result`; returns the receipt."""
    import torch
    import ultralytics
    import ultralytics.engine.trainer as trainer_module
    from ultralytics.models.yolo.detect import DetectionTrainer
    from ultralytics.nn.distill_model import DistillationModel
    from ultralytics.utils.torch_utils import init_seeds, unwrap_model
    import p2b_modules  # noqa: F401
    from p2_kd import ThesisKDModel, install_kd
    if selection not in ('best', 'last'): raise ValueError('Unknown selection rule')
    if (teacher is None) != (kd_config is None): raise ValueError('KD configuration and teacher disagree')
    started = time.time()
    result = Path(result); result.mkdir(parents=True, exist_ok=False)
    ckpt_dir = tmp_root() / f'ckpt-{tag}'; ckpt_dir.mkdir(parents=True, exist_ok=False)
    recipe = dict(recipe)
    recipe.update(model=str(start), data=str(yaml), project=str(result), name='run', exist_ok=False,
                  distill_model=str(teacher) if teacher else None)
    start_hash = checkpoint_state_hash(start)
    teacher_hash = checkpoint_state_hash(teacher) if teacher else None
    install_kd(kd_config)
    if trainer_module.DistillationModel is not ThesisKDModel: raise ValueError('KD binding failed')

    class RecoverTrainer(DetectionTrainer):
        def get_model(self, cfg=None, weights=None, verbose=True):
            if weights is None or self.resume: raise ValueError('Graph-preserving training requires a checkpoint and no resume')
            model = deepcopy(weights).float()  # keeps the pruned topology; never rebuilt from YAML
            if model.model[-1].nc != self.data['nc']: raise ValueError('Checkpoint and dataset class counts differ')
            model.criterion = None
            return model

        def _setup_train(self):
            super()._setup_train()
            self.records = []; self.selected = None; self.steps_checked = 0; self.kd_values = []; self.batch_digest = hashlib.sha256(); self.batches_seen = 0
            wrapped = unwrap_model(self.model)
            if teacher is not None and type(wrapped) is not ThesisKDModel: raise TypeError(f'Expected ThesisKDModel wrapper, got {type(wrapped).__name__}')
            if teacher is None and isinstance(wrapped, DistillationModel): raise TypeError('Fine-tuning arm must not be wrapped in a distillation model')
            self.student = student_of(wrapped); self.teacher_net = getattr(wrapped, 'teacher_model', None)
            if self.student.model[-1].nc != 1: raise ValueError('Wrong class count')
            self.initial_hash = state_hash(self.student)
            if self.initial_hash != start_hash: raise ValueError('Training setup changed the student initialisation')
            self.initial_shapes = {k: list(v.shape) for k, v in self.student.state_dict().items()}
            teacher_info = None
            if teacher is not None:
                if state_hash(self.teacher_net) != teacher_hash: raise ValueError('Teacher differs from its checkpoint')
                if self.teacher_net.training or any(p.requires_grad for p in self.teacher_net.parameters()): raise ValueError('Teacher is not frozen in evaluation mode')
                teacher_info = {'checkpoint': str(teacher), 'state_sha256': teacher_hash, 'kd_config': dict(wrapped.kd_config),
                                'kd_module_parameters': sum(p.numel() for p in wrapped.projector.parameters())}
            for k, expected in recipe.items():
                if k in SKIP: continue
                actual = getattr(self.args, k)
                if actual != expected: raise ValueError(f'Effective argument differs {k}: {actual} != {expected}')
            if type(self.optimizer).__name__ != 'SGD' or self.accumulate != 1: raise ValueError('Optimizer/accumulation differs')
            if len(self.train_loader.dataset) != counts['train'] or len(self.test_loader.dataset) != counts['val']: raise ValueError('Dataset length differs')
            write(result / 'setup.json', {'status': 'passed', 'hardware': hardware, 'effective_args': vars(self.args), 'start': str(start), 'start_sha256': sha(start),
                                          'initial_state_sha256': self.initial_hash, 'parameters': sum(p.numel() for p in self.student.parameters()),
                                          'wrapper': type(wrapped).__name__, 'teacher': teacher_info, 'counts': counts,
                                          'ultralytics': ultralytics.__version__, 'torch': torch.__version__})
            init_seeds(self.args.seed, deterministic=self.args.deterministic)  # matched re-seeding: both arms draw the same batches

        def preprocess_batch(self, batch):
            if self.model.training:
                self.batch_digest.update('|'.join(Path(p).name for p in batch['im_file']).encode()); self.batches_seen += 1
            return super().preprocess_batch(batch)

        def optimizer_step(self):
            if self.batch_size != recipe['batch'] or self.accumulate != 1: raise ValueError('Batch changed, possibly automatic OOM recovery')
            grads = [p.grad for p in self.student.parameters() if p.grad is not None]
            if not grads or not all(torch.isfinite(g).all().item() for g in grads) or not any(torch.count_nonzero(g).item() for g in grads):
                raise ValueError('Missing, zero or nonfinite student gradients')
            if teacher is not None:
                if self.teacher_net.training or any(p.requires_grad or p.grad is not None for p in self.teacher_net.parameters()):
                    raise ValueError('Teacher freeze/gradient invariant failed')
                kd = self.loss_items.get('kd_loss')
                if kd is None or not torch.isfinite(kd).all() or float(kd) <= 0: raise ValueError('Missing, nonfinite or zero distillation loss')
                self.kd_values.append(float(kd))
            elif 'kd_loss' in self.loss_items: raise ValueError('Fine-tuning arm reports a distillation loss')
            self.steps_checked += 1
            super().optimizer_step()

        def validate(self):
            # In evaluation mode the KD wrapper returns the stock 'dis_loss' item, which the validator does not know from the
            # training loss items; register a zero entry for the duration of the call. Validation metrics are unaffected.
            if teacher is None: return super().validate()
            saved = self.loss_items
            self.loss_items = dict(saved, dis_loss=torch.zeros(1, device=self.device))
            try: return super().validate()
            finally: self.loss_items = saved

        def _handle_nan_recovery(self, epoch):
            if self.loss is not None and not torch.isfinite(self.loss).all(): raise ValueError('Nonfinite training loss; no automatic recovery')
            return False

        def save_model(self):
            score = float(self.metrics[KEYS['mAP50_95']]); epoch = int(self.epoch) + 1
            if not math.isfinite(score): raise ValueError('Nonfinite validation AP')
            ema = clean_student(self.ema.ema)
            if not all(torch.isfinite(v).all().item() for v in ema.state_dict().values()): raise ValueError('Nonfinite EMA; no sanitisation')
            if {k: list(v.shape) for k, v in ema.state_dict().items()} != self.initial_shapes: raise ValueError('Student shapes changed during training')
            digest = state_hash(ema)
            if digest == self.initial_hash: raise ValueError('Model did not change')
            record = {'epoch': epoch, 'val_AP': score, 'val': summary(self.metrics), 'metrics': dict(self.metrics), 'state_sha256': digest, 'steps_checked': self.steps_checked}
            path = ckpt_dir / f'epoch-{epoch:03d}.pt'
            if path.exists(): raise ValueError('Duplicate epoch checkpoint')
            torch.save({'model': ema, 'ema': None, 'optimizer': None, 'epoch': epoch - 1, 'train_args': vars(self.args),
                        'train_metrics': dict(self.metrics), 'version': ultralytics.__version__, 'date': now(),
                        'wgisd_study': {'tag': tag, 'epoch_one_based': epoch, 'val_AP': score, 'state_sha256': digest}}, path)
            check, raw = load_model(path)
            if raw['epoch'] != epoch - 1 or state_hash(check) != digest: raise ValueError('Checkpoint reload identity failed')
            record.update(checkpoint_sha256=sha(path))
            self.records.append(record)
            chosen = best_epoch(self.records) if selection == 'best' else self.records[-1]
            self.selected = chosen
            keep = {f'epoch-{chosen["epoch"]:03d}.pt', path.name}
            for old in ckpt_dir.glob('epoch-*.pt'):
                if old.name not in keep: old.unlink()
            self.best = ckpt_dir / f'epoch-{chosen["epoch"]:03d}.pt'; self.last = path
            write(result / 'epochs.json', self.records)
            write(result / 'selected.json', dict(chosen, selection=selection, split='val carved from official train', status='provisional'))
            return True

        def final_eval(self):
            if len(self.records) != recipe['epochs']: raise ValueError('Training ended before the declared cap')
            chosen = best_epoch(self.records) if selection == 'best' else self.records[-1]
            if chosen != self.selected: raise ValueError('Selection mismatch')
            src = ckpt_dir / f'epoch-{chosen["epoch"]:03d}.pt'; out = result / 'selected.pt'
            if sha(src) != chosen['checkpoint_sha256']: raise ValueError('Selected checkpoint changed on node-local storage')
            shutil.copyfile(src, out)
            if sha(out) != chosen['checkpoint_sha256']: raise ValueError('Selected checkpoint copy differs')
            check, raw = load_model(out)
            if raw['epoch'] != chosen['epoch'] - 1 or state_hash(check) != chosen['state_sha256']: raise ValueError('Selected checkpoint reload identity failed')
            write(result / 'selected.json', dict(chosen, checkpoint=str(out), selection=selection, split='val carved from official train', status='passed'))

    trainer = RecoverTrainer(overrides=recipe)
    try:
        trainer.train()
        selected = Path(result / 'selected.json').read_text()
        import json
        selected = json.loads(selected)
        if selected['status'] != 'passed': raise ValueError('No passed selected checkpoint')
        if teacher is not None and (len(trainer.kd_values) != trainer.steps_checked or not trainer.kd_values): raise ValueError('Distillation loss was not applied on every step')
        receipt = {'status': 'passed', 'tag': tag, 'smoke': False, 'epochs': recipe['epochs'], 'imgsz': recipe['imgsz'], 'seed': recipe['seed'],
                   'selected': {k: selected[k] for k in ('epoch', 'val_AP', 'val', 'state_sha256', 'checkpoint_sha256', 'checkpoint')},
                   'last': {k: trainer.records[-1][k] for k in ('epoch', 'val_AP', 'val')}, 'selection': selection,
                   'start': str(start), 'start_sha256': sha(start), 'initial_state_sha256': trainer.initial_hash,
                   'teacher': str(teacher) if teacher else None, 'teacher_state_sha256': teacher_hash, 'kd_config': kd_config,
                   'kd_loss_mean': sum(trainer.kd_values) / len(trainer.kd_values) if trainer.kd_values else None, 'steps': trainer.steps_checked,
                   'batch_sequence_sha256': trainer.batch_digest.hexdigest(), 'batches_seen': trainer.batches_seen,
                   'hardware': hardware, 'elapsed_s': round(time.time() - started, 1), 'finished_at': now()}
        receipt.update(extra or {})
        write(result / 'receipt.json', receipt)
        return receipt
    except Exception as exc:
        write(result / 'failure.json', {'status': 'failed', 'error': str(exc), 'traceback': traceback.format_exc(), 'at': now()})
        raise
    finally:
        install_kd(None)
        shutil.rmtree(ckpt_dir, ignore_errors=True)
