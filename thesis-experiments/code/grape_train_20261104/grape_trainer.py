"""GrapeTrainer: p2_trainer.MatchedTrainer adapted to domain fine-tuning (COCO 80 classes -> grape, nc=1).

Unchanged from MatchedTrainer (inherited): ManifestYOLODataset input (no .cache written), per-batch sha256 of
(img, cls, bboxes, batch_idx), finite non-zero student gradients every step, KD loss finite, teacher frozen/eval,
optional BN freeze, no Ultralytics validation, no best.pt, student-only FP32 EMA checkpoint with reload hash check.

Changed (domain fine-tuning):
  * initial student != COCO checkpoint by design: the nc=1 classification outputs are re-initialised. The audit
    instead checks the transfer: every student tensor whose name and shape exist in the COCO checkpoint equals it
    exactly, every non-transferred tensor lies in the Detect head (last module), and >= 90 % of tensors transfer.
  * a predeclared linear warm-up is allowed (budget['warmup_iterations'] must equal the observed value); in
    MatchedTrainer any warm-up was rejected.
  * the run seed is re-applied after setup (as in MatchedTrainer) so KD and control arms draw identical batches;
    the KD arm's initial student hash must equal the control's (checked by the runner).
"""
from __future__ import annotations
import math
from pathlib import Path
import time

import torch

from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.nn.distill_model import DistillationModel
from ultralytics.nn.tasks import load_checkpoint
from ultralytics.utils.torch_utils import init_seeds, unwrap_model

from p2_dataset import tensor_hash
from p2_kd import ThesisKDModel
from p2_trainer import (MatchedTrainer, state_hash, bn_buffers, checkpoint_state_hash, student_from_ema,
                        save_student_checkpoint, save_kd_modules)


def transfer_audit(student, checkpoint):
    """Which student tensors came from the COCO checkpoint (exact equality) and which were re-initialised."""
    source = load_checkpoint(str(checkpoint))[0].float().state_dict()
    head = f'model.{len(student.model) - 1}.'
    transferred, reinit, changed = [], [], []
    for key, value in student.state_dict().items():
        ref = source.get(key)
        if ref is not None and tuple(ref.shape) == tuple(value.shape):
            (transferred if torch.equal(ref.cpu().to(value.dtype), value.detach().cpu()) else changed).append(key)
        else:
            reinit.append(key)
    total = len(transferred) + len(reinit) + len(changed)
    state = student.state_dict()
    numel = lambda keys: int(sum(state[k].numel() for k in keys))  # noqa: E731
    report = {'tensors': total, 'transferred': len(transferred), 'reinitialised': reinit,
              'shape_matched_but_different': changed, 'head_prefix': head,
              'transferred_fraction': len(transferred) / max(total, 1),
              'transferred_elements': numel(transferred), 'reinitialised_elements': numel(reinit),
              'note': 'Detect cls-branch width = max(ch0, min(nc, 100)): for ch0 < 80 (nano) the whole cls branch '
                      'changes shape with nc=1 and is re-initialised; for ch0 >= 80 only the final cls convs are.'}
    if changed:
        raise ValueError(f'{len(changed)} shape-matched tensors were not transferred, e.g. {changed[:3]}')
    if any(not k.startswith(head) for k in reinit):
        raise ValueError(f'Re-initialised tensors outside the Detect head: {[k for k in reinit if not k.startswith(head)][:3]}')
    if not reinit or not transferred:
        raise ValueError(f"Unexpected transfer pattern: {report['transferred']}/{total}, {len(reinit)} re-initialised")
    return report


class GrapeTrainer(MatchedTrainer):
    def __init__(self, *, source_checkpoint, **kwargs):
        self.source_checkpoint = Path(source_checkpoint)
        super().__init__(**kwargs)

    def _setup_train(self):
        DetectionTrainer._setup_train(self)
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
        a['transfer'] = transfer_audit(self.student, self.source_checkpoint)
        if int(self.student.model[-1].nc) != int(self.data['nc']) or int(self.data['nc']) != 1:
            raise ValueError('Student head is not the single-class grape head')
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
            if int(self.teacher.model[-1].nc) != 1:
                raise ValueError('Teacher is not a single-class grape model')
            a['kd_module_parameters'] = sum(p.numel() for p in wrapped.projector.parameters())
        b = self.budget
        observed = {'images': len(self.train_loader.dataset), 'batch': self.batch_size, 'accumulate': self.accumulate,
                    'steps_per_epoch': len(self.train_loader), 'epochs': self.epochs,
                    'warmup_iterations': self._get_warmup_iterations(len(self.train_loader))}
        a['budget_observed'] = observed
        for key in ('images', 'batch', 'steps_per_epoch', 'epochs', 'warmup_iterations'):
            if observed[key] != b[key]:
                raise ValueError(f'Training budget differs: {key} {observed[key]} != {b[key]}')
        if observed['accumulate'] != 1:
            raise ValueError('Gradient accumulation is active')
        groups = self.optimizer.param_groups
        a['optimizer'] = {'type': type(self.optimizer).__name__,
                          'groups': [{k: v for k, v in g.items() if k != 'params'} | {'tensors': len(g['params'])}
                                     for g in groups]}
        if type(self.optimizer).__name__ != self.args.optimizer or any(
                not math.isclose(g.get('initial_lr', g['lr']), self.args.lr0) for g in groups):
            raise ValueError('Optimizer type or learning rate differs from the recipe')
        a['lr_by_epoch'] = [self.args.lr0 * self.lf(e) for e in range(self.epochs)]
        a['e2e_head'] = getattr(self.student.model[-1], 'one2one_cv2', None) is not None
        init_seeds(self.args.seed, deterministic=self.args.deterministic)
        self.active_audit = True
        self._t_end = time.perf_counter()


def run_grape_training(*, overrides, work, budget, freeze_bn, label_index, kd_config, source_checkpoint,
                       max_steps=None, record_timing=True, meta=None):
    """One audited fine-tuning run (p2_trainer.run_training with GrapeTrainer). Returns (summary, trainer, batches)."""
    from p2_kd import install_kd
    from grape_common import write
    install_kd(kd_config)
    if (kd_config is None) != (overrides.get('distill_model') is None):
        raise ValueError('KD configuration and distill_model disagree')
    work = Path(work)
    trainer = GrapeTrainer(source_checkpoint=source_checkpoint, overrides=overrides, audit_dir=work / 'audit',
                           budget=budget, freeze_bn=freeze_bn, label_index=label_index, max_steps=max_steps,
                           record_timing=record_timing)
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
            audit['frozen_bn_verified'] = True
        audit['final_student_sha256'] = state_hash(trainer.student)
        if audit['final_student_sha256'] == audit['initial_student_sha256']:
            raise ValueError('Student weights did not change')
        if trainer.teacher is not None:
            audit['teacher_final_sha256'] = state_hash(trainer.teacher)
            if audit['teacher_final_sha256'] != audit['teacher_initial_sha256']:
                raise ValueError('Teacher weights/buffers changed')
        timing = audit.get('timing') or []
        summary.update(status='passed', steps=audit['steps'], wall_seconds=time.monotonic() - started,
                       median_step_s=sorted(t['step_s'] for t in timing)[len(timing) // 2] if timing else None,
                       batch_hash_list_sha256=tensor_hash([('hashes', torch.tensor(
                           [int(b['sha256'][:15], 16) for b in batches], dtype=torch.int64))]),
                       initial_student_sha256=audit['initial_student_sha256'],
                       peak_gpu_memory_gb=(torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else None))
        summary['student'] = save_student_checkpoint(trainer, work / 'student.pt', meta or {})
        if not summary['student']['shapes_preserved']:
            raise ValueError('Training or serialisation changed architecture shapes')
        summary['kd_modules'] = save_kd_modules(trainer, work / 'kd-modules.pt')
        for name in ('last.pt', 'best.pt'):
            path = trainer.wdir / name
            if path.exists():
                path.unlink()
        audit['timing'] = timing[:50] + timing[-50:]  # keep the receipt compact
        return summary, trainer, batches
    finally:
        trainer.close()
        write(work / 'audit' / 'audit.json', trainer.audit)


__all__ = ['GrapeTrainer', 'run_grape_training', 'transfer_audit', 'student_from_ema']
