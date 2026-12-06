"""MatchedTrainer: audited Ultralytics 8.4.152 DetectionTrainer used identically by C, KD-A and KD-B.

All arms share this class; the only difference is args.distill_model (teacher path or None) plus
ThesisKDModel.CONFIG. Audits: initial student = checkpoint, teacher frozen/eval/unchanged, budget (images, batch,
steps, no accumulation, no warm-up), per-batch sha256 of (img uint8, cls, bboxes, batch_idx) before the device
transfer (hashed in a background thread), finite non-zero student gradients every step, KD loss finite, BN policy,
E2E o2m weight per epoch. Ultralytics validation is skipped (development1000 is touched only by the frozen scorer),
best.pt is not kept, and the final EMA student is saved student-only in FP32 (save_student_checkpoint).
"""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
from copy import copy, deepcopy
import math
from pathlib import Path
import time

import torch
from torch import nn

from ultralytics import YOLO, __version__
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.nn.distill_model import DistillationModel
from ultralytics.nn.tasks import load_checkpoint
from ultralytics.utils.torch_utils import init_seeds, unwrap_model

from p2_dataset import ManifestYOLODataset, dataset_kwargs, tensor_hash
from p2_kd import ThesisKDModel

BN = nn.modules.batchnorm._BatchNorm


def state_hash(model):
    return tensor_hash(sorted(model.state_dict().items()))


def bn_buffers(model):
    return {f'{name}.{key}': value.detach().cpu().clone() for name, module in model.named_modules()
            if isinstance(module, BN) for key, value in module.named_buffers(recurse=False)}


def checkpoint_state_hash(path):
    return state_hash(load_checkpoint(str(path))[0].float())


class MatchedTrainer(DetectionTrainer):
    def __init__(self, *, overrides, audit_dir, budget, freeze_bn, label_index, preserve_graph=False,
                 max_steps=None, record_timing=False):
        self.p2_index = label_index
        self.budget = dict(budget)
        self.freeze_bn = bool(freeze_bn)
        self.preserve_graph = preserve_graph
        self.max_steps = max_steps
        self.record_timing = record_timing
        self.audit_dir = Path(audit_dir)
        self.audit_dir.mkdir(parents=True, exist_ok=False)
        self.audit = {'steps': 0, 'gradient_checks': [], 'epochs': [], 'timing': []}
        self.active_audit = False
        self._hash_pool = ThreadPoolExecutor(max_workers=1)
        self._hash_futures = []
        self._t_end = None
        super().__init__(overrides=overrides)
        self.add_callback('on_train_batch_start', type(self)._on_batch_start)
        self.add_callback('on_train_batch_end', type(self)._on_batch_end)
        self.add_callback('on_train_epoch_end', type(self)._on_epoch_end)

    # ------------------------------------------------------------ model / data
    def get_model(self, cfg=None, weights=None, verbose=True):
        if not self.preserve_graph:
            return super().get_model(cfg=cfg, weights=weights, verbose=verbose)
        if weights is None or self.resume:
            raise ValueError('Graph-preserving training requires pretrained weights and no resume')
        model = deepcopy(weights).float()  # keeps a pruned topology; KD is allowed (lifts the old restriction)
        if model.model[-1].nc != self.data['nc']:
            raise ValueError('Checkpoint and dataset class counts differ')
        model.criterion = None
        return model

    def build_dataset(self, img_path, mode='train', batch=None):
        gs = max(int(unwrap_model(self.model).stride.max()), 32)
        return ManifestYOLODataset(img_path=img_path, index=self.p2_index,
                                   **dataset_kwargs(self.args, self.data, mode, batch, gs))

    def _students(self):
        wrapped = unwrap_model(self.model)
        return getattr(wrapped, 'student_model', wrapped), getattr(wrapped, 'teacher_model', None)

    def _model_train(self):
        super()._model_train()
        if self.freeze_bn:
            student, _ = self._students()
            for module in student.modules():
                if isinstance(module, BN):
                    module.eval()  # running statistics frozen; affine parameters stay trainable

    def _setup_train(self):
        super()._setup_train()
        wrapped = unwrap_model(self.model)
        if self.args.distill_model is not None and type(wrapped) is not ThesisKDModel:
            raise TypeError(f'Expected ThesisKDModel wrapper, got {type(wrapped).__name__}')
        if self.args.distill_model is None and isinstance(wrapped, DistillationModel):
            raise TypeError('Control arm must not be wrapped in a distillation model')
        self.student, self.teacher = self._students()
        a = self.audit
        a['wrapper'] = type(wrapped).__name__
        a['kd_config'] = getattr(wrapped, 'kd_config', None)
        a['initial_student_sha256'] = state_hash(self.student)
        a['checkpoint_state_sha256'] = checkpoint_state_hash(self.args.model)
        if a['initial_student_sha256'] != a['checkpoint_state_sha256']:
            raise ValueError('Training setup changed the student initialisation')
        self.initial_shapes = {k: list(v.shape) for k, v in self.student.state_dict().items()}
        a['initial_parameter_count'] = sum(p.numel() for p in self.student.parameters())
        a['trainable_student_tensors'] = sum(p.requires_grad for p in self.student.parameters())
        self.initial_bn = bn_buffers(self.student)
        a['freeze_bn_statistics'] = self.freeze_bn
        a['initial_bn_sha256'] = tensor_hash(sorted(self.initial_bn.items()))
        if self.teacher is not None:
            a['teacher_initial_sha256'] = state_hash(self.teacher)
            a['teacher_checkpoint_sha256'] = checkpoint_state_hash(self.args.distill_model)
            if a['teacher_initial_sha256'] != a['teacher_checkpoint_sha256']:
                raise ValueError('Teacher differs from its checkpoint')
            if self.teacher.training or any(p.requires_grad for p in self.teacher.parameters()):
                raise ValueError('Teacher is not frozen in evaluation mode')
            a['kd_module_parameters'] = sum(p.numel() for p in wrapped.projector.parameters())
        b = self.budget
        observed = {'images': len(self.train_loader.dataset), 'batch': self.batch_size, 'accumulate': self.accumulate,
                    'steps_per_epoch': len(self.train_loader), 'epochs': self.epochs,
                    'warmup_iterations': self._get_warmup_iterations(len(self.train_loader))}
        a['budget_observed'] = observed
        for key in ('images', 'batch', 'steps_per_epoch', 'epochs'):
            if observed[key] != b[key]:
                raise ValueError(f'Training budget differs: {key} {observed[key]} != {b[key]}')
        if observed['accumulate'] != 1 or observed['warmup_iterations'] != 0:
            raise ValueError('Gradient accumulation or warm-up is active')
        groups = self.optimizer.param_groups
        a['optimizer'] = {'type': type(self.optimizer).__name__,
                          'groups': [{k: v for k, v in g.items() if k != 'params'} | {'tensors': len(g['params'])}
                                     for g in groups]}
        if type(self.optimizer).__name__ != self.args.optimizer or any(
                not math.isclose(g['lr'], self.args.lr0) for g in groups):
            raise ValueError('Optimizer type or learning rate differs from the recipe')
        a['lr_by_epoch'] = [self.args.lr0 * self.lf(e) for e in range(self.epochs)]
        a['e2e_head'] = getattr(self.student.model[-1], 'one2one_cv2', None) is not None
        # Teacher/KD-module construction must not shift the subsequent data or augmentation RNG.
        init_seeds(self.args.seed, deterministic=self.args.deterministic)
        self.active_audit = True
        self._t_end = time.perf_counter()

    def preprocess_batch(self, batch):
        if self.active_audit and self.model.training:
            if self.freeze_bn and any(m.training for m in self.student.modules() if isinstance(m, BN)):
                raise ValueError('Frozen BatchNorm unexpectedly entered training mode')
            if self.teacher is not None and self.teacher.training:
                raise ValueError('Teacher entered training mode')
            items = [(k, batch[k]) for k in ('img', 'cls', 'bboxes', 'batch_idx')]
            names = [Path(p).name for p in batch['im_file']]
            self._hash_futures.append((names, self._hash_pool.submit(tensor_hash, items)))
        return super().preprocess_batch(batch)

    # ------------------------------------------------------------ step audits
    def optimizer_step(self):
        if self.batch_size != self.budget['batch'] or self.accumulate != 1:
            raise ValueError('Automatic batch/accumulation changes invalidate matched training')
        grads = [p.grad for p in self.student.parameters() if p.requires_grad and p.grad is not None]
        if not grads:
            raise ValueError('Missing student gradients')
        norm = float(torch.nn.utils.get_total_norm(grads, 2.0))
        if not math.isfinite(norm) or norm <= 0:
            raise ValueError(f'Non-finite or zero student gradient norm: {norm}')
        record = {'step': self.audit['steps'], 'student_grad_norm': norm}
        if self.teacher is not None:
            if self.teacher.training or any(p.requires_grad or p.grad is not None for p in self.teacher.parameters()):
                raise ValueError('Teacher freeze/gradient invariant failed')
            kd = self.loss_items.get('kd_loss')
            if kd is None or not torch.isfinite(kd).all():
                raise ValueError('Missing/non-finite distillation loss')
            kd_grads = [p.grad for p in unwrap_model(self.model).projector.parameters() if p.grad is not None]
            if kd_grads:
                kn = float(torch.nn.utils.get_total_norm(kd_grads, 2.0))
                if not math.isfinite(kn):
                    raise ValueError('Non-finite KD-module gradient')
                record['kd_module_grad_norm'] = kn
        record['losses'] = {k: float(v) for k, v in self.loss_items.items()}
        if not all(math.isfinite(v) for v in record['losses'].values()):
            raise ValueError('Non-finite loss item')
        self.audit['gradient_checks'].append(record)
        super().optimizer_step()
        self.audit['steps'] += 1

    def _on_batch_start(self):
        if self.record_timing and self.active_audit:
            self._t_start = time.perf_counter()

    def _on_batch_end(self):
        if self.record_timing and self.active_audit:
            if self.device.type == 'cuda':
                torch.cuda.synchronize()
            now = time.perf_counter()
            self.audit['timing'].append({'loader_wait_s': self._t_start - self._t_end, 'step_s': now - self._t_end})
            self._t_end = now
        if self.max_steps is not None and self.audit['steps'] >= self.max_steps:
            self.stop = True

    def _on_epoch_end(self):
        criterion = getattr(self.student, 'criterion', None)
        self.audit['epochs'].append({'epoch': self.epoch, 'steps_done': self.audit['steps'],
                                     'mean_losses': {k: float(v) for k, v in (self.tloss or {}).items()},
                                     'lr': [g['lr'] for g in self.optimizer.param_groups],
                                     'e2e_o2m_weight_next_epoch': getattr(criterion, 'o2m', None),
                                     'e2e_o2o_weight_next_epoch': getattr(criterion, 'o2o', None)})

    # ------------------------------------------------------------ validation / saving
    def validate(self):
        """No Ultralytics validation: selection uses the frozen scorer on the final EMA checkpoint only."""
        return dict(self.metrics or {}), None

    def save_model(self):
        for model in (self.model, self.ema.ema):
            if not all(torch.isfinite(t).all() for t in model.state_dict().values() if t.is_floating_point()):
                raise ValueError('Non-finite live or EMA checkpoint state')
        saved = super().save_model()
        if self.best.exists():
            self.best.unlink()  # no best.pt: final-epoch EMA is the only selected checkpoint
        return saved

    def batch_records(self):
        return [{'files': names, 'sha256': future.result()} for names, future in self._hash_futures]

    def close(self):
        self._hash_pool.shutdown(wait=True)


def student_from_ema(trainer):
    wrapped = trainer.ema.ema
    student = deepcopy(getattr(wrapped, 'student_model', wrapped)).float().cpu().eval()
    for module in student.modules():
        DistillationModel._clear_feature_hooks(module)
    student.criterion = None
    return student


def save_student_checkpoint(trainer, artifact, meta):
    """Student-only FP32 EMA weights loadable by YOLO(); reload must reproduce the state hash exactly."""
    student = student_from_ema(trainer)
    torch.save({'model': student, 'ema': None, 'train_args': dict(vars(trainer.args)), 'epoch': trainer.epoch,
                'version': __version__, 'p2': meta}, artifact)
    loaded = YOLO(str(artifact)).model.float()
    expected, actual = state_hash(student), state_hash(loaded)
    if expected != actual:
        raise ValueError('Student checkpoint reload changed state')
    shapes = {k: list(v.shape) for k, v in loaded.state_dict().items()}
    return {'state_sha256': actual, 'shapes_preserved': shapes == trainer.initial_shapes,
            'parameters': sum(p.numel() for p in loaded.parameters()), 'bytes': Path(artifact).stat().st_size}


def save_kd_modules(trainer, artifact):
    wrapped = trainer.ema.ema
    projector = getattr(wrapped, 'projector', None)
    if projector is None or not len(list(projector.parameters())):
        return None
    torch.save({k: v.detach().cpu() for k, v in projector.state_dict().items()}, artifact)
    return {'parameters': sum(p.numel() for p in projector.parameters()), 'bytes': Path(artifact).stat().st_size}


def run_training(*, overrides, work, budget, freeze_bn, label_index, kd_config, max_steps=None,
                 record_timing=False, keep_resume_checkpoint=False, save_checkpoint=True, meta=None):
    """One audited training run. Returns (summary, trainer). Raises on any failed audit."""
    from p2_kd import install_kd
    install_kd(kd_config)
    if (kd_config is None) != (overrides.get('distill_model') is None):
        raise ValueError('KD configuration and distill_model disagree')
    work = Path(work)
    trainer = MatchedTrainer(overrides=overrides, audit_dir=work / 'audit', budget=budget, freeze_bn=freeze_bn,
                             label_index=label_index, max_steps=max_steps, record_timing=record_timing)
    started = time.monotonic()
    summary = {'status': 'running'}
    try:
        trainer.train()
        audit = trainer.audit
        batches = trainer.batch_records()
        expected_steps = max_steps if max_steps is not None else budget['epochs'] * budget['steps_per_epoch']
        if audit['steps'] != expected_steps or len(batches) != expected_steps:
            raise ValueError(f"Optimizer steps {audit['steps']} / batches {len(batches)} != {expected_steps}")
        audit['final_bn_sha256'] = tensor_hash(sorted(bn_buffers(trainer.student).items()))
        if freeze_bn:
            if audit['final_bn_sha256'] != audit['initial_bn_sha256']:
                raise ValueError('Frozen BatchNorm buffers changed during training')
            ema_student = student_from_ema(trainer)
            ema_bn = bn_buffers(ema_student)
            if ema_bn.keys() != trainer.initial_bn.keys() or any(
                    not torch.allclose(ema_bn[k].float(), v.float(), rtol=1e-5, atol=1e-5)
                    for k, v in trainer.initial_bn.items()):
                raise ValueError('EMA BatchNorm buffers drifted beyond rounding tolerance')
            audit['frozen_bn_verified'] = True
        audit['final_student_sha256'] = state_hash(trainer.student)
        if audit['final_student_sha256'] == audit['initial_student_sha256']:
            raise ValueError('Student weights did not change')
        if trainer.teacher is not None:
            audit['teacher_final_sha256'] = state_hash(trainer.teacher)
            if audit['teacher_final_sha256'] != audit['teacher_initial_sha256']:
                raise ValueError('Teacher weights/buffers changed')
        summary.update(status='passed', steps=audit['steps'], wall_seconds=time.monotonic() - started,
                       batch_hash_list_sha256=tensor_hash([('hashes', torch.tensor(
                           [int(b['sha256'][:15], 16) for b in batches], dtype=torch.int64))]))
        if save_checkpoint:
            summary['student'] = save_student_checkpoint(trainer, work / 'student.pt', meta or {})
            if not summary['student']['shapes_preserved']:
                raise ValueError('Training or serialisation changed architecture shapes')
            summary['kd_modules'] = save_kd_modules(trainer, work / 'kd-modules.pt')
        if not keep_resume_checkpoint:
            for name in ('last.pt', 'best.pt'):
                path = trainer.wdir / name
                if path.exists():
                    path.unlink()
        return summary, trainer, batches
    finally:
        trainer.close()
        from p2_common import write
        write(work / 'audit' / 'audit.json', trainer.audit)
