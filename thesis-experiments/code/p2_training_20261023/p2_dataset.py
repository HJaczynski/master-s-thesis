"""ManifestYOLODataset: Ultralytics 8.4.152 YOLODataset fed from labels-index.json (no .txt, .cache or symlinks).

get_img_files() returns exactly the manifest file names under <data>/<split> (sorted, as the stock glob would);
get_labels() rebuilds the per-image label arrays with the same text->float32 parsing, range checks and duplicate
removal as ultralytics.data.utils.verify_image_label, and the same EXIF-corrected (h, w) shape as check_image().
Everything else (mosaic, augmentation, collate) is the unmodified YOLODataset code path.
"""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
import copy
import hashlib
import os
from pathlib import Path
import random
import shutil

import numpy as np
import torch
from PIL import Image

from ultralytics.data.dataset import YOLODataset
from ultralytics.data.utils import exif_size


def tensor_hash(items):
    """sha256 over (name, dtype, shape, raw bytes) of CPU tensors/arrays, without copying contiguous buffers."""
    h = hashlib.sha256()
    for name, value in items:
        t = torch.as_tensor(value).detach().cpu().contiguous()
        h.update(str((name, str(t.dtype), list(t.shape))).encode())
        if t.numel():
            h.update(memoryview(t.reshape(-1).view(torch.uint8).numpy()))
    return h.hexdigest()


def image_shape(path):
    """Exactly ultralytics.data.utils.check_image's shape: PIL verify, EXIF-corrected, (h, w)."""
    with Image.open(path) as im:
        im.verify()
        w, h = exif_size(im)
    return h, w


def label_array(rows, nc):
    """Same parsing/validation/dedupe as verify_image_label on the text the earlier pipeline wrote."""
    if not rows:
        return np.zeros((0, 5), dtype=np.float32)
    tokens = [[str(int(r[0]))] + [f'{v:.10f}' for v in r[1:]] for r in rows]
    lb = np.array(tokens, dtype=np.float32)
    if lb.shape[1] != 5:
        raise ValueError('labels require 5 columns')
    if lb[:, 1:].max() > 1.01 or lb.min() < -0.01:
        raise ValueError('non-normalised or negative label values')
    if lb[:, 0].max() >= nc:
        raise ValueError('label class exceeds dataset class count')
    _, i = np.unique(lb, axis=0, return_index=True)
    if len(i) < len(lb):
        lb = lb[i]
    return lb[:, :5]


class ManifestYOLODataset(YOLODataset):
    def __init__(self, *args, index: dict, **kwargs):
        self.p2_index = index
        self.p2_split = None
        self.exif_rotated = 0
        super().__init__(*args, **kwargs)

    def get_img_files(self, img_path):
        if isinstance(img_path, (list, tuple)):
            raise ValueError('ManifestYOLODataset expects one split directory')
        root = Path(img_path)
        split = root.name
        if split not in self.p2_index['splits']:
            raise ValueError(f'Split {split!r} is not in labels-index.json')
        if self.fraction != 1.0:
            raise ValueError('P2 always uses the full manifest split (fraction=1.0)')
        names = sorted(self.p2_index['splits'][split])
        files = [str(root / n) for n in names]  # not resolved: symlinked entries keep the manifest path
        missing = [f for f in files if not os.path.isfile(f)]
        if missing:
            raise FileNotFoundError(f'{len(missing)} manifest images missing under {root}, e.g. {missing[:3]}')
        if {Path(f).name for f in files} != set(self.p2_index['splits'][split]):
            raise ValueError('Image list differs from the manifest index')
        self.p2_split = split
        return files

    def get_labels(self):
        records = self.p2_index['splits'][self.p2_split]
        nc = len(self.data['names'])
        with ThreadPoolExecutor(max_workers=min(16, os.cpu_count() or 4)) as pool:
            shapes = list(pool.map(image_shape, self.im_files))
        labels = []
        for path, shape in zip(self.im_files, shapes):
            rec = records[Path(path).name]
            if (rec['h'], rec['w']) != shape:
                self.exif_rotated += int((rec['w'], rec['h']) == shape)
            lb = label_array(rec['labels'], nc)
            labels.append({'im_file': path, 'shape': shape, 'cls': lb[:, 0:1], 'bboxes': lb[:, 1:],
                           'segments': [], 'keypoints': None, 'normalized': True, 'bbox_format': 'xywh'})
        self.label_files = []
        self.im_files = [lb['im_file'] for lb in labels]
        self.verify_labels(labels, Path('labels-index.json'))
        return labels


def dataset_kwargs(cfg, data, mode, batch, stride):
    """Mirror of ultralytics.data.build.build_yolo_dataset arguments (detect task)."""
    from ultralytics.utils import colorstr
    if cfg.fraction != 1.0:
        raise ValueError('fraction must be 1.0')
    return dict(imgsz=cfg.imgsz, batch_size=batch, augment=mode == 'train', hyp=copy.copy(cfg),
                rect=cfg.rect or mode == 'val', cache=cfg.cache or None, single_cls=cfg.single_cls or False,
                stride=stride, pad=0.0 if mode == 'train' else 0.5, prefix=colorstr(f'{mode}: '), task=cfg.task,
                classes=cfg.classes, data=data, fraction=1.0)


# ---------------------------------------------------------------- equivalence gate (design section 2.2)
def subset_index(index, split, names):
    return {**index, 'splits': {split: {n: index['splits'][split][n] for n in names}}}


def stock_subset(index, data_root, split, names, work):
    """Write the old .txt layout for `names` (symlinks to the images; copies where symlinks are unavailable)."""
    from p2_data import label_text
    images, labels = work / 'images' / split, work / 'labels' / split
    images.mkdir(parents=True)
    labels.mkdir(parents=True)
    linked = 0
    for name in names:
        source = Path(data_root) / split / name
        try:
            (images / name).symlink_to(source)
            linked += 1
        except OSError:
            shutil.copy2(source, images / name)
        (labels / (Path(name).stem + '.txt')).write_text(label_text(index['splits'][split][name]['labels']),
                                                         encoding='utf-8')
    return images, linked


def augmented_batch_hashes(dataset, batches, batch_size, seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    order = []
    while len(order) < batches * batch_size:
        order += torch.randperm(len(dataset), generator=generator).tolist()
    out = []
    for b in range(batches):
        items = [dataset[i] for i in order[b * batch_size:(b + 1) * batch_size]]
        merged = YOLODataset.collate_fn(items)
        out.append({'files': [Path(p).name for p in merged['im_file']],
                    'sha256': tensor_hash((k, merged[k]) for k in ('img', 'cls', 'bboxes', 'batch_idx'))})
    return out


def equivalence_gate(index, data, data_root, hyp, names, work, batches, batch_size, seed, split='training'):
    """Stock YOLODataset on .txt files vs ManifestYOLODataset on the index, same images, same augmentation RNG."""
    images, linked = stock_subset(index, data_root, split, names, Path(work))
    kwargs = dataset_kwargs(hyp, data, 'train', batch_size, 32)
    stock = YOLODataset(img_path=str(images), **copy.deepcopy(kwargs))
    ours = ManifestYOLODataset(img_path=str(Path(data_root) / split), index=subset_index(index, split, names),
                               **copy.deepcopy(kwargs))
    a = {Path(lb['im_file']).name: lb for lb in stock.labels}
    b = {Path(lb['im_file']).name: lb for lb in ours.labels}
    if list(a) != list(b) or set(a) != set(names):
        raise ValueError('Image order/membership differs between stock and manifest datasets')
    label_diffs = [n for n in names if not (a[n]['cls'].dtype == b[n]['cls'].dtype and np.array_equal(a[n]['cls'], b[n]['cls'])
                                            and a[n]['bboxes'].dtype == b[n]['bboxes'].dtype
                                            and np.array_equal(a[n]['bboxes'], b[n]['bboxes'])
                                            and tuple(a[n]['shape']) == tuple(b[n]['shape']))]
    if label_diffs:
        raise ValueError(f'Label arrays differ for {len(label_diffs)} images, e.g. {label_diffs[:3]}')
    ha = augmented_batch_hashes(stock, batches, batch_size, seed)
    hb = augmented_batch_hashes(ours, batches, batch_size, seed)
    if ha != hb:
        raise ValueError('Augmented batch hashes differ between stock and manifest datasets')
    return {'status': 'passed', 'images': len(names), 'boxes': int(sum(len(lb['cls']) for lb in ours.labels)),
            'batches': len(ha), 'batch_size': batch_size, 'seed': seed, 'batch_hashes': [x['sha256'] for x in ha],
            'image_symlinks': linked, 'stock_layout': str(work),
            'note': 'identical cls/bboxes/shape arrays and identical augmented batch tensors (img, cls, bboxes, batch_idx)'}
