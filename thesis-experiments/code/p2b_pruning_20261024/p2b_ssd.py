"""SSDLite320-MobileNetV3 (torchvision) side of P2b: data, matched training loop, scoring and export.

Frozen pieces reused by import from small_detectors_20261018.models: ssdlite() (score_thresh .001, nms .55, 100 dets,
topk 300, strict state-dict load), ssd_wrapper(), preprocess(..., 'ssdlite320', 320) and prediction_rows(); the
scorer is paper_diagnostics.coco_accuracy. Pruned models are saved as whole pickled torchvision modules because their
widths differ from the constructor; export_ssd() is models.export_model's SSD branch applied to a given module
(same opset 18, input/output names, 320 input, dynamo=False).

Training loop (identical for the dense control and every pruned recovery run; differences only in the start model):
  data      adaptation12000 (or the holdout-free pool) through annotations/training.json; crowd boxes dropped,
            boxes clipped to the image, degenerate boxes dropped (same policy as p2_data.labels_for); labels are COCO
            category IDs (torchvision 91-slot convention, as the pretrained SSDLite).
  augment   torchvision reference 'ssdlite' policy: RandomIoUCrop (only for images with boxes) + RandomHorizontalFlip(.5),
            then a fixed 320x320 resize (the model's own transform is then a no-op resize + normalisation).
  optimiser SGD momentum 0.9, weight decay 4e-5 (torchvision ssdlite recipe), no warm-up, cosine to lrf per epoch
            (Ultralytics one-cycle formula, as in the YOLO arms), gradient clip 10 (as Ultralytics), FP32, batch 64.
  BN        'frozen' = running statistics fixed (BN modules in eval mode, affine trainable) or 'update'.
  audit     per-batch sha256 of images/targets (arm matching), finite non-zero gradients, final weights changed,
            frozen-BN buffers unchanged, final-epoch weights only (no EMA, no best checkpoint).
"""
from __future__ import annotations
import hashlib
import math
from pathlib import Path
import random
import time

import torch
from torch import nn

from p2b_common import read, write, sha
import p2_data

BN = nn.modules.batchnorm._BatchNorm


# ---------------------------------------------------------------- model io
def load_dense(path):
    from models import ssdlite
    return ssdlite(path)


def load_any(path):
    obj = torch.load(str(path), map_location='cpu', weights_only=False)
    if isinstance(obj, dict) and 'model' in obj and isinstance(obj['model'], nn.Module):
        return obj['model'].float().eval()
    if isinstance(obj, dict):  # dense state dict (small_detectors weights/ssdlite320.pth)
        return load_dense(path)
    raise ValueError(f'Unrecognised SSD checkpoint {path}')


def state_hash(model):
    h = hashlib.sha256()
    for k, v in sorted(model.state_dict().items()):
        t = v.detach().cpu().contiguous()
        h.update(str((k, str(t.dtype), list(t.shape))).encode())
        if t.numel():
            h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def save_model(model, path, meta):
    model = model.float().cpu().eval()
    torch.save({'model': model, 'p2b': meta}, path)
    again = load_any(path)
    if state_hash(again) != state_hash(model):
        raise ValueError('SSD checkpoint reload changed the state')
    return {'path': str(path), 'sha256': sha(path), 'state_sha256': state_hash(model), 'bytes': Path(path).stat().st_size,
            'parameters': sum(p.numel() for p in model.parameters())}


# ---------------------------------------------------------------- data
def coco_targets(annotations):
    """{image_id: (boxes xyxy float [n,4], labels int64 [n])} with the p2_data label policy (crowd/clip/degenerate)."""
    images = {im['id']: im for im in annotations['images']}
    out = {i: ([], []) for i in images}
    for a in annotations['annotations']:
        if a.get('iscrowd', 0):
            continue
        im = images[a['image_id']]
        x, y, w, h = map(float, a['bbox'])
        x1, y1, x2, y2 = max(0., x), max(0., y), min(im['width'], x + w), min(im['height'], y + h)
        if x2 <= x1 or y2 <= y1:
            continue
        out[a['image_id']][0].append([x1, y1, x2, y2])
        out[a['image_id']][1].append(int(a['category_id']))
    return out


class TrainSet(torch.utils.data.Dataset):
    def __init__(self, data_root, records, targets, size, augment):
        self.root, self.records, self.targets, self.size, self.augment = Path(data_root), records, targets, size, augment
        from torchvision.transforms import v2
        self.v2 = v2
        self.crop = v2.RandomIoUCrop()
        self.flip = v2.RandomHorizontalFlip(0.5)
        self.resize = v2.Resize((size, size), antialias=False)
        self.sanitize = v2.SanitizeBoundingBoxes()

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        from PIL import Image
        from torchvision import tv_tensors
        from torchvision.transforms.v2 import functional as F
        rec = self.records[i]
        with Image.open(self.root / 'training' / rec['file_name']) as im:
            image = F.to_image(im.convert('RGB'))
        boxes, labels = self.targets[rec['id']]
        h, w = image.shape[-2:]
        target = {'boxes': tv_tensors.BoundingBoxes(torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
                                                    format='XYXY', canvas_size=(h, w)),
                  'labels': torch.tensor(labels, dtype=torch.int64)}
        if self.augment:
            if len(labels):
                image, target = self.crop(image, target)
            image, target = self.flip(image, target)
        image, target = self.resize(image, target)
        image, target = self.sanitize(image, target)
        return F.to_dtype(image, torch.float32, scale=True), {'boxes': target['boxes'].as_subclass(torch.Tensor),
                                                              'labels': target['labels'], 'image_id': rec['id']}


def collate(items):
    return tuple(zip(*items))


def batch_hash(images, targets):
    h = hashlib.sha256()
    for img, t in zip(images, targets):
        for name, v in (('img', img), ('boxes', t['boxes']), ('labels', t['labels'])):
            v = v.detach().cpu().contiguous()
            h.update(str((name, str(v.dtype), list(v.shape))).encode())
            if v.numel():
                h.update(v.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def pool_records(cfg, index, exclude_holdout):
    hold = set(p2_data.verify_receipt(cfg)['holdout']['ids']) if exclude_holdout else set()
    return [{'id': r['id'], 'file_name': n, 'sha256': r['sha256']} for n, r in sorted(index['splits']['training'].items())
            if r['id'] not in hold]


def loader(cfg, records, targets, size, batch, seed, augment, workers, shuffle=True):
    g = torch.Generator().manual_seed(seed)
    ds = TrainSet(cfg['data'], records, targets, size, augment)
    return torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=shuffle, generator=g, num_workers=workers,
                                       collate_fn=collate, drop_last=False, persistent_workers=False)


# ---------------------------------------------------------------- losses, BN
def set_bn_frozen(model, frozen):
    if frozen:
        for m in model.modules():
            if isinstance(m, BN):
                m.eval()


def detection_loss(model, images, targets):
    losses = model(list(images), [{'boxes': t['boxes'], 'labels': t['labels']} for t in targets])
    return sum(losses.values()), {k: float(v.detach()) for k, v in losses.items()}


def importance_batches(cfg, index, annotations, size, count, batch, seed, device):
    records = pool_records(cfg, index, True)
    targets = coco_targets(annotations)
    out = []
    for images, tg in loader(cfg, records, targets, size, batch, seed, True, 0):
        out.append(([i.to(device) for i in images], [{k: (v.to(device) if torch.is_tensor(v) else v) for k, v in t.items()}
                                                     for t in tg]))
        if len(out) == count:
            break
    return out


def recal_batches(cfg, index, annotations, size, count, batch, seed, device):
    records = pool_records(cfg, index, True)
    rng = random.Random(seed)
    chosen = sorted(rng.sample(records, min(len(records), count * batch)), key=lambda r: r['file_name'])
    targets = coco_targets(annotations)
    out = []
    for images, _ in loader(cfg, chosen, targets, size, batch, seed, False, 0, shuffle=False):
        out.append(torch.stack(images).to(device))
        if len(out) == count:
            break
    return out


def ssd_loss_fn(model, batch):
    images, targets = batch
    loss, _ = detection_loss(model, images, targets)
    return loss


def ssd_forward_fn(model, batch):
    from p2b_prune import SSDCore
    SSDCore(model)(batch)


# ---------------------------------------------------------------- training loop
def train(cfg, *, model, records, targets, recipe, lr0, freeze_bn, epochs, seed, work, device, max_steps=None):
    import numpy as np
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = model.to(device)
    for p in model.parameters():
        p.requires_grad_(True)
    initial = state_hash(model)
    bn0 = {n: (m.running_mean.clone(), m.running_var.clone()) for n, m in model.named_modules() if isinstance(m, BN)}
    opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=lr0, momentum=recipe['momentum'],
                          weight_decay=recipe['weight_decay'], nesterov=bool(recipe.get('nesterov', False)))
    lrf = recipe['lrf']

    def lf(e):
        return ((1 - math.cos(e * math.pi / epochs)) / 2) * (lrf - 1) + 1
    data = loader(cfg, records, targets, recipe['size'], recipe['batch'], seed, True, recipe['workers'])
    steps_per_epoch = len(data)
    audit = {'epochs': [], 'gradient_checks': 0, 'max_grad_norm': 0.0, 'batches': [], 'steps': 0,
             'budget': {'images': len(records), 'batch': recipe['batch'], 'steps_per_epoch': steps_per_epoch,
                        'epochs': epochs}}
    started = time.monotonic()
    for epoch in range(epochs):
        for g in opt.param_groups:
            g['lr'] = lr0 * lf(epoch)
        model.train()
        set_bn_frozen(model, freeze_bn)
        sums = {}
        for images, tg in data:
            audit['batches'].append(batch_hash(images, tg))
            images = [i.to(device) for i in images]
            tg = [{k: (v.to(device) if torch.is_tensor(v) else v) for k, v in t.items()} for t in tg]
            loss, items = detection_loss(model, images, tg)
            if not torch.isfinite(loss):
                raise ValueError('Non-finite SSD loss')
            opt.zero_grad(set_to_none=True)
            loss.backward()
            grads = [p.grad for p in model.parameters() if p.grad is not None]
            norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), recipe['clip_grad_norm']))
            if not grads or not math.isfinite(norm) or norm <= 0:
                raise ValueError(f'Non-finite or zero SSD gradient norm {norm}')
            audit['max_grad_norm'] = max(audit['max_grad_norm'], norm)
            audit['gradient_checks'] += 1
            opt.step()
            audit['steps'] += 1
            for k, v in items.items():
                sums[k] = sums.get(k, 0.0) + v
            if max_steps is not None and audit['steps'] >= max_steps:
                break
        audit['epochs'].append({'epoch': epoch, 'lr': lr0 * lf(epoch), 'mean_losses': {k: v / max(1, steps_per_epoch)
                                                                                       for k, v in sums.items()}})
        if max_steps is not None and audit['steps'] >= max_steps:
            break
    model.eval()
    final = state_hash(model)
    if final == initial:
        raise ValueError('SSD weights did not change')
    if freeze_bn:
        for n, m in model.named_modules():
            if isinstance(m, BN) and not (torch.equal(m.running_mean, bn0[n][0]) and torch.equal(m.running_var, bn0[n][1])):
                raise ValueError(f'Frozen BN statistics changed in {n}')
    expected = max_steps if max_steps is not None else epochs * steps_per_epoch
    if audit['steps'] != expected:
        raise ValueError(f"SSD steps {audit['steps']} != {expected}")
    batch_list = hashlib.sha256('\n'.join(audit['batches']).encode()).hexdigest()
    write(work / 'batches.json', audit['batches'])
    summary = {'status': 'passed', 'steps': audit['steps'], 'wall_seconds': time.monotonic() - started,
               'batch_hash_list_sha256': batch_list, 'initial_state_sha256': initial, 'final_state_sha256': final,
               'frozen_bn_verified': bool(freeze_bn), 'budget': audit['budget'], 'epochs_log': audit['epochs'],
               'max_grad_norm': audit['max_grad_norm']}
    return model, summary


# ---------------------------------------------------------------- scoring and export
class NativePredictor:
    """Same geometry/rows as models.Predictor's SSD branch, for an in-memory (possibly pruned) module."""

    def __init__(self, model, device, categories, size):
        from models import ssd_wrapper
        self.model = ssd_wrapper(model).to(device).eval()
        self.device, self.categories, self.size = device, categories, size

    def __call__(self, image, image_id):
        from models import preprocess, prediction_rows
        tensor = preprocess(image, 'ssdlite320', self.size)
        with torch.inference_mode():
            outputs = [v.cpu().numpy() for v in self.model(torch.from_numpy(tensor).to(self.device))]
        return prediction_rows(outputs, 'ssdlite320', self.size, image, image_id, self.categories)


def export_ssd(model, work, size):
    """models.export_model SSD branch for a given module (pruned widths)."""
    import onnx
    from onnx import numpy_helper
    from models import ssd_wrapper
    path = Path(work) / 'model.onnx'
    wrapped = ssd_wrapper(model.float().cpu().eval())
    with torch.inference_mode():
        torch.onnx.export(wrapped, torch.zeros(1, 3, size, size), str(path), opset_version=18, input_names=['images'],
                          output_names=['boxes', 'scores', 'labels'], dynamo=False)
    graph = onnx.load(str(path))
    onnx.checker.check_model(graph)
    if len(graph.graph.input) != 1 or [d.dim_value for d in graph.graph.input[0].type.tensor_type.shape.dim] != [1, 3, size, size]:
        raise ValueError('Export input contract failed')
    return {'graph': str(path), 'checkpoint_parameters': sum(p.numel() for p in wrapped.parameters()),
            'onnx_initializer_elements': sum(numpy_helper.to_array(v).size for v in graph.graph.initializer),
            'bytes': path.stat().st_size, 'shape': [1, 3, size, size]}


def dev_accuracy(cfg, predictor, work, images=1000):
    import run as base_run
    from paper_diagnostics import coco_accuracy
    annotations = read(Path(cfg['data']) / 'annotations/development.json')
    rows, loaded = base_run.images(cfg, 'development', images)
    predictions = []
    for row, image in zip(rows, loaded):
        predictions.extend(predictor(image, row['id']))
    if not predictions:
        raise ValueError('No detections')
    write(Path(work) / 'predictions.json', predictions)
    return {'accuracy': coco_accuracy(annotations, predictions, [r['id'] for r in rows]),
            'image_ids': [r['id'] for r in rows]}
