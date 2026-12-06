"""YOLO-side P2b helpers (worker processes only: imports torch/ultralytics). Reuses P2a code by import.

  data:      P2a labels-index.json + data-receipt holdout500 (p2_data), ManifestYOLODataset/dataset_kwargs (p2_dataset)
  loss:      Ultralytics DetectionModel.loss with the P2a recipe hyper-parameters (p2_train.hyp_namespace)
  training:  p2_trainer.run_training with p2_trainer.MatchedTrainer rebound to PrunedMatchedTrainer
             (preserve_graph=True: deepcopy of the pruned checkpoint, never rebuilt from YAML; KD allowed)
  KD-A:      p2_kd (install_kd/ThesisKDModel) with the P2a protocol's KD-A configuration, teacher = dense YOLO26n
  export:    p2_eval.export -> small_detectors_20261018.models.export_model (embedded-NMS [1,N,6] ONNX)
  scoring:   models.Predictor ('native'), paper_diagnostics.coco_accuracy (frozen scorer)
"""
from __future__ import annotations
from copy import deepcopy
import math
from pathlib import Path
import random

import torch

import p2b_modules  # noqa: F401  (pruned checkpoints pickle p2b_modules.C2fV2)
import p2b_prune as P
from p2b_common import read, write, sha
import p2_data


# ---------------------------------------------------------------- checkpoints
def load_model(path):
    from ultralytics.nn.tasks import load_checkpoint
    model, ckpt = load_checkpoint(str(path))
    return model.float().eval(), ckpt


def save_checkpoint(model, path, source_ckpt, meta):
    """Whole-model FP32 checkpoint loadable by YOLO()/load_checkpoint (pruned widths are not rebuildable from YAML)."""
    from ultralytics import __version__
    model = deepcopy(model).float().cpu().eval()
    for p in model.parameters():
        p.grad = None
    model.criterion = None
    torch.save({'model': model, 'ema': None, 'train_args': dict((source_ckpt or {}).get('train_args') or {}),
                'epoch': -1, 'version': __version__, 'p2b': meta}, path)
    reloaded, _ = load_model(path)
    from p2_trainer import state_hash
    if state_hash(reloaded) != state_hash(model):
        raise ValueError('Checkpoint reload changed the state')
    return {'path': str(path), 'sha256': sha(path), 'state_sha256': state_hash(model), 'bytes': Path(path).stat().st_size,
            'parameters': sum(p.numel() for p in model.parameters())}


def hyp(cfg, p2a_protocol):
    from p2_train import hyp_namespace
    values = dict(p2a_protocol['recipe']['ultralytics'])
    values.update(data=str(p2_data.data_dir(cfg) / p2_data.YAML), device=str(cfg['device']), model='unused.pt')
    return hyp_namespace(values)


def trainable(model):
    for name, p in model.named_parameters():
        p.requires_grad_('.dfl' not in name)
    return model


# ---------------------------------------------------------------- data
def holdout_ids(cfg):
    return list(p2_data.verify_receipt(cfg)['holdout']['ids'])


def pool_index(index, cfg, names=None):
    """Label index whose training split is adaptation12000 minus holdout500 (or `names`); development kept for the
    Ultralytics val loader that BaseTrainer builds (never evaluated: MatchedTrainer.validate is a no-op)."""
    hold = set(holdout_ids(cfg))
    train = {n: r for n, r in index['splits']['training'].items() if r['id'] not in hold}
    if names is not None:
        train = {n: train[n] for n in names}
    return {**index, 'splits': {'training': train, 'development': index['splits']['development']}}


def sample_names(index, cfg, count, seed):
    pool = sorted(pool_index(index, cfg)['splits']['training'])
    if count > len(pool):
        raise ValueError(f'Requested {count} pool images, only {len(pool)} available')
    return sorted(random.Random(seed).sample(pool, count))


def batches(cfg, p2a_protocol, index, names, batch_size, count, seed, augment, device):
    """Fixed, seeded batches (workers=0) from the given pool images. augment=True: P2a training augmentation
    (mosaic etc.); augment=False: plain square letterbox at the recipe size (deployment-like) for BN recalibration."""
    import numpy as np
    from ultralytics.data.build import build_dataloader
    from ultralytics.data.utils import check_det_dataset
    from p2_dataset import ManifestYOLODataset, dataset_kwargs
    h = hyp(cfg, p2a_protocol)
    data = check_det_dataset(str(p2_data.data_dir(cfg) / p2_data.YAML))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    kwargs = dataset_kwargs(h, data, 'train', batch_size, 32)
    kwargs.update(augment=bool(augment), rect=False)
    dataset = ManifestYOLODataset(img_path=str(Path(cfg['data']) / 'training'), index=pool_index(index, cfg, names),
                                  **kwargs)
    loader = build_dataloader(dataset, batch=batch_size, workers=0, shuffle=bool(augment), rank=-1)
    out = []
    while len(out) < count:
        for batch in loader:
            moved = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
            moved['img'] = moved['img'].float() / 255
            out.append(moved)
            if len(out) == count:
                break
    return out


def loss_fn(model, batch):
    loss, _ = model.loss(batch)
    return loss.sum()


def forward_fn(model, batch):
    model(batch['img'])


def holdout_images(cfg, holdout):
    """(rows, PIL images) for holdout500 in receipt order; sha256 checked against the label index."""
    from PIL import Image
    index, _ = p2_data.load_index(cfg)
    by_id = {r['id']: (n, r) for n, r in index['splits']['training'].items()}
    rows, loaded = [], []
    for image_id in holdout['ids']:
        name, rec = by_id[image_id]
        path = Path(cfg['data']) / 'training' / name
        if sha(path) != rec['sha256']:
            raise ValueError(f'Holdout image changed: {path}')
        with Image.open(path) as im:
            loaded.append(im.convert('RGB'))
        rows.append({'id': image_id, 'file_name': name, 'width': rec['w'], 'height': rec['h']})
    return rows, loaded


def categories(cfg):
    return sorted(r['id'] for r in read(Path(cfg['data']) / 'annotations/development.json')['categories'])


def holdout_accuracy(cfg, predictor, holdout, work):
    """Frozen scorer on adaptation-holdout500 (annotation subset written by prep/holdout)."""
    from paper_diagnostics import coco_accuracy
    annotations = read(holdout['annotations'])
    rows, loaded = holdout_images(cfg, holdout)
    predictions = []
    for row, image in zip(rows, loaded):
        predictions.extend(predictor(image, row['id']))
    if not predictions:
        raise ValueError('No holdout detections')
    write(Path(work) / 'holdout-predictions.json', predictions)
    return {'accuracy': coco_accuracy(annotations, predictions, [r['id'] for r in rows]),
            'images': len(rows), 'split': 'adaptation-holdout500'}


def native_predictor(cfg, net, size, checkpoint):
    from models import Predictor
    case = {'id': net['weights'], 'model': net['weights'], 'size': size,
            'target': 'cpu' if str(cfg['device']) == 'cpu' else 'gpu'}
    return Predictor(case, Path(checkpoint), 'native', 4, categories(cfg))


# ---------------------------------------------------------------- recovery training
def pruned_trainer_class():
    import p2_trainer

    class PrunedMatchedTrainer(p2_trainer.MatchedTrainer):
        """MatchedTrainer with preserve_graph=True: the pruned topology is kept (deepcopy of the checkpoint model)."""

        def __init__(self, **kwargs):
            kwargs['preserve_graph'] = True
            super().__init__(**kwargs)
    return PrunedMatchedTrainer


def recovery_overrides(cfg, p2a_protocol, checkpoint, seed, lr0, epochs, work, teacher=None):
    values = dict(p2a_protocol['recipe']['ultralytics'])
    values.update(model=str(checkpoint), data=str(p2_data.data_dir(cfg) / p2_data.YAML), project=str(work), name='train',
                  exist_ok=False, seed=seed, epochs=epochs, lr0=lr0, device=str(cfg['device']),
                  distill_model=str(teacher) if teacher else None)
    return values


def run_recovery(cfg, p2a_protocol, *, checkpoint, seed, lr0, freeze_bn, epochs, work, index, kd_cfg=None,
                 teacher=None, max_steps=None, meta=None):
    """One audited P2a-matched training run of a (pruned) graph. Returns (summary, trainer, batches)."""
    import p2_trainer
    p2_trainer.MatchedTrainer = pruned_trainer_class()  # rebinding inside this fresh worker process only
    overrides = recovery_overrides(cfg, p2a_protocol, checkpoint, seed, lr0, epochs, work, teacher)
    n, b = len(index['splits']['training']), overrides['batch']
    plan = {'images': n, 'batch': b, 'steps_per_epoch': math.ceil(n / b), 'epochs': epochs}
    summary, trainer, records = p2_trainer.run_training(
        overrides=overrides, work=work, budget=plan, freeze_bn=freeze_bn, label_index=index, kd_config=kd_cfg,
        max_steps=max_steps, meta=meta or {})
    summary['budget'] = plan
    return summary, trainer, records


def kd_a_config(p2a_protocol, seed):
    from p2_train import kd_config
    return kd_config(p2a_protocol, 'KD-A', seed)
