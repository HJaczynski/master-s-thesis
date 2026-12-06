"""P2 knowledge-distillation model for Ultralytics 8.4.152 (KD-A = DHKD [+ optional LD], KD-B = MGD).

ThesisKDModel subclasses ultralytics.nn.distill_model.DistillationModel and is bound into the trainer module's
global name by install_kd(), so BaseTrainer._setup_train wraps the student with it when args.distill_model is set
(trainer.py:417-419); optimiser and EMA are built afterwards, so the KD modules in `self.projector` are optimised
and EMA-tracked, stay out of the exported student (fuse() returns the student) and keep the resume path valid.

KD-A (design section 3.3), on the one-to-many branch only (the deployed branch; the YOLO26 o2o branch sees detached
neck features, head.py:185):
  w      = max_c sigmoid(z_T)                      [B, A], detached
  L_cls  = sum_{b,a,c} w * BCE(sigmoid(z_S/tau), sigmoid(z_T/tau)) * tau^2 / sum_{b,a} w
  L_box  = sum_{b,a} w * [(1 - CIoU(b_S, b_T)) * hyp.box + |d_S - d_T|_1 / 4 * hyp.dfl] / sum w
  L_KD-A = beta * B * (hyp.cls * L_cls + L_box [+ hyp.dfl * ld_ratio * L_LD])
  b = decoded xyxy boxes in pixels through each model's own decoder dfl()->dist2bbox()*stride (works for reg_max 1
  and 16); d = ltrb * stride normalised by image width/height exactly as loss.py BboxLoss.
  Optional L_LD (YOLO11 only, same-family DFL teacher): sum w * mean_sides mean_bins KL(softmax(t/T) || softmax(s/T)) * T^2
  / sum w (mmdetection KnowledgeDistillationKLDivLoss form).
KD-B (MGD, Yang et al. ECCV 2022; official yzd-v/MGD det/mmdet/distillation/losses/mgd.py), taps [16, 19, 22]:
  per level: align (1x1 conv C_s->C_t) -> spatial mask M (N,1,H,W), masked where U(0,1) > 1 - lambda ->
  G = Conv3x3 -> ReLU -> Conv3x3 (C_t->C_t) -> L_l = sum (G(M * align(F_S)) - F_T)^2 / N;  L_KD-B = alpha * sum_l L_l
  (design formula; set batch_multiplier=true to multiply by B like the Ultralytics losses).
The mask uses a dedicated torch.Generator seeded from the run seed, so the data RNG is untouched.
"""
from __future__ import annotations
import math

import torch
import torch.nn.functional as F
from torch import nn

import ultralytics.engine.trainer as _trainer_module
from ultralytics.nn.distill_model import DistillationModel
from ultralytics.utils.metrics import bbox_iou
from ultralytics.utils.tal import dist2bbox, make_anchors


def head_dict(output):
    """Detect output in train mode is a dict; in eval mode it is (y, dict)."""
    if isinstance(output, tuple):
        output = output[1]
    if not isinstance(output, dict):
        raise TypeError('Unexpected Detect output type')
    return output


def o2m_branch(output):
    out = head_dict(output)
    return out['one2many'] if 'one2many' in out else out


def decoded_o2m(head, output):
    """(score logits [B,nc,A], boxes xyxy px [B,A,4], ltrb normalised [B,A,4], strides [A,1], raw box channels)."""
    p = o2m_branch(output)
    feats = p['feats']
    anchors, strides = make_anchors(feats, head.stride, 0.5)
    dist = head.dfl(p['boxes']).permute(0, 2, 1)  # [B, A, 4] in grid units (identity for reg_max=1)
    boxes = dist2bbox(dist, anchors, xywh=False, dim=-1) * strides
    s0 = float(head.stride[0])
    h, w = feats[0].shape[2] * s0, feats[0].shape[3] * s0  # loss.py: imgsz = feats[0].shape[2:] * stride[0]
    scale = dist.new_tensor([1 / w, 1 / h, 1 / w, 1 / h])
    ltrb = dist * strides * scale
    return p['scores'], boxes, ltrb, strides, p['boxes']


class ThesisKDModel(DistillationModel):
    """DistillationModel with P2 losses; the configuration lives on the class (Ultralytics args cannot carry it)."""

    CONFIG: dict = {}

    def __init__(self, teacher_model, student_model):
        if not self.CONFIG or self.CONFIG.get('method') not in ('dhkd', 'mgd'):
            raise ValueError('install_kd() must set ThesisKDModel.CONFIG before the trainer wraps the student')
        super().__init__(teacher_model, student_model)
        self.kd_config = dict(self.CONFIG)
        self.teacher_model.float()
        self._freeze_teacher()
        self._mask_gen = None
        cfg = self.kd_config
        device = next(student_model.parameters()).device
        modules = []
        if cfg['method'] == 'mgd':
            if not set(cfg['taps']) <= set(self.feats_idx[:-1]):
                raise ValueError(f"MGD taps {cfg['taps']} are not Detect inputs {self.feats_idx[:-1]}")
            # Channel widths from the dummy forward pass of DistillationModel.__init__ (hooks still hold it).
            dims = [(self._student_feats[i].shape[1], self._teacher_feats[i].shape[1]) for i in cfg['taps']]
            with torch.random.fork_rng(devices=[]):  # deterministic KD-module init, global RNG restored
                torch.manual_seed(int(cfg['init_seed']))
                for cs, ct in dims:
                    modules.append(nn.ModuleDict({
                        'align': nn.Conv2d(cs, ct, 1, 1, 0) if cs != ct else nn.Identity(),
                        'generation': nn.Sequential(nn.Conv2d(ct, ct, 3, padding=1), nn.ReLU(inplace=False),
                                                    nn.Conv2d(ct, ct, 3, padding=1))}))
            self.kd_dims = dims
        self.projector = nn.ModuleList(modules).to(device)  # replaces the built-in MLP projector (unused by P2)
        self._teacher_feats.clear()
        self._student_feats.clear()

    def __getstate__(self):
        state = super().__getstate__()
        state['_mask_gen'] = None  # torch.Generator is not picklable; recreated lazily from the seed
        return state

    @property
    def student_head(self):
        return self.student_model.model[-1]

    @property
    def teacher_head(self):
        return self.teacher_model.model[-1]

    def _mask_generator(self, device):
        if self._mask_gen is None or self._mask_gen.device != device:
            self._mask_gen = torch.Generator(device=device)
            self._mask_gen.manual_seed(int(self.kd_config['mask_seed']))
        return self._mask_gen

    # ------------------------------------------------------------ losses
    def dhkd_loss(self, t_out, s_out):
        cfg, hyp = self.kd_config, self.student_model.args
        z_s, b_s, d_s, st_s, bins_s = decoded_o2m(self.student_head, s_out)
        with torch.no_grad():
            z_t, b_t, d_t, st_t, bins_t = decoded_o2m(self.teacher_head, t_out)
        if z_s.shape != z_t.shape or b_s.shape != b_t.shape or not torch.equal(st_s, st_t):
            raise ValueError(f'Anchor contract failed: student {tuple(z_s.shape)} vs teacher {tuple(z_t.shape)}')
        tau = float(cfg['tau'])
        batch, _, anchors = z_s.shape
        w = z_t.sigmoid().amax(1).detach()  # [B, A]
        wsum = w.sum().clamp_min(1e-9)
        bce = F.binary_cross_entropy_with_logits(z_s / tau, (z_t / tau).sigmoid(), reduction='none').sum(1)
        l_cls = (w * bce).sum() / wsum * tau * tau
        iou = bbox_iou(b_s.reshape(-1, 4), b_t.reshape(-1, 4), xywh=False, CIoU=True).view(batch, anchors)
        l1 = (d_s - d_t).abs().mean(-1)
        l_box = (w * ((1.0 - iou) * hyp.box + l1 * hyp.dfl)).sum() / wsum
        terms = {'kd_cls': hyp.cls * l_cls, 'kd_box': l_box}
        if float(cfg.get('ld_ratio', 0.0)) > 0:
            rs, rt = self.student_head.reg_max, self.teacher_head.reg_max
            if rs <= 1 or rs != rt:
                raise ValueError('Bin-level LD needs a DFL student and teacher with equal reg_max')
            T = float(cfg['ld_tau'])
            s_bins = bins_s.view(batch, 4, rs, anchors)
            t_bins = bins_t.view(batch, 4, rt, anchors)
            target = F.softmax(t_bins / T, dim=2)
            kl = F.kl_div(F.log_softmax(s_bins / T, dim=2), target, reduction='none').mean(2).mean(1) * T * T
            terms['kd_ld'] = hyp.dfl * float(cfg['ld_ratio']) * (w * kl).sum() / wsum
        total = sum(terms.values()) * float(cfg['beta']) * (batch if cfg.get('batch_multiplier', True) else 1)
        return total, terms

    def mgd_loss(self, s_feats, t_feats):
        cfg = self.kd_config
        lam, total = float(cfg['lambda_mask']), 0.0
        terms = {}
        for i, (s, t) in enumerate(zip(s_feats, t_feats)):
            if s.shape[-2:] != t.shape[-2:] or s.shape[0] != t.shape[0]:
                raise ValueError('MGD feature shapes differ')
            aligned = self.projector[i]['align'](s)
            n, _, h, w = t.shape
            noise = torch.rand((n, 1, h, w), generator=self._mask_generator(aligned.device), device=aligned.device)
            mask = torch.where(noise > 1 - lam, 0.0, 1.0).to(aligned.dtype)
            generated = self.projector[i]['generation'](aligned * mask)
            level = F.mse_loss(generated, t, reduction='sum') / n
            terms[f"kd_mgd_{cfg['taps'][i]}"] = level
            total = total + level
        scale = float(cfg['alpha']) * (s_feats[0].shape[0] if cfg.get('batch_multiplier', False) else 1)
        return total * scale, {k: v * scale for k, v in terms.items()}

    def loss(self, batch, preds=None):
        if not self.training:
            return super().loss(batch, preds)
        self._teacher_feats.clear()
        self._student_feats.clear()
        with torch.no_grad():
            t_out = self.teacher_model(batch['img'])
        preds = self.student_model(batch['img'])
        regular, items = self.student_model.loss(batch, preds)
        if self.kd_config['method'] == 'dhkd':
            kd, terms = self.dhkd_loss(t_out, preds)
        else:
            taps = self.kd_config['taps']
            kd, terms = self.mgd_loss([self._student_feats[i] for i in taps], [self._teacher_feats[i] for i in taps])
        items = dict(items)
        items.update({k: v.detach() for k, v in terms.items()})
        items['kd_loss'] = kd.detach()
        return torch.cat([regular, kd.reshape(1)]), items


def install_kd(method_cfg: dict | None):
    """Set ThesisKDModel.CONFIG and bind the trainer module's DistillationModel to ThesisKDModel (or reset)."""
    ThesisKDModel.CONFIG = dict(method_cfg) if method_cfg else {}
    _trainer_module.DistillationModel = ThesisKDModel
    return ThesisKDModel


def gradient_split(model, batch, params):
    """Separate gradient norms of the detection part and the KD part of ThesisKDModel.loss for `params`."""
    loss, items = model.loss(batch)
    det, kd = loss[:-1].sum(), loss[-1]
    g_det = torch.autograd.grad(det, params, retain_graph=True, allow_unused=True)
    g_kd = torch.autograd.grad(kd, params, retain_graph=False, allow_unused=True)

    def norm(grads):
        valid = [g for g in grads if g is not None]
        if not valid:
            return 0.0, 0, False
        total = float(torch.nn.utils.get_total_norm(valid, 2.0))
        return total, sum(int(g.abs().sum() > 0) for g in valid), all(bool(torch.isfinite(g).all()) for g in valid)
    nd, nzd, fd = norm(g_det)
    nk, nzk, fk = norm(g_kd)
    return {'det_loss': float(det), 'kd_loss': float(kd), 'det_grad_norm': nd, 'kd_grad_norm': nk,
            'det_nonzero_tensors': nzd, 'kd_nonzero_tensors': nzk, 'det_grads_finite': fd, 'kd_grads_finite': fk,
            'ratio': nk / nd if nd > 0 else math.inf, 'items': {k: float(v) for k, v in items.items()}}
