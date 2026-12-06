"""Derived, study-local views of the frozen grape dataset (grape-data-20261102). The frozen tree is only read.

For each split: every image and label file is sha256-checked against the frozen build index, the YOLO label text is
parsed, and two files are written under <study_root>/p-data:
  labels-index-<split>.json  {'splits': {split: {<stem>.jpg: {'h','w','labels','sha256','video'}}}} for
                             p2_dataset.ManifestYOLODataset (no .txt/.cache/symlink is written next to the frozen data)
  gt-<split>.json            COCO ground truth in the pixels of the stored images (1280 long side), category 1 'grape',
                             image ids 1..N in sorted file-name order, plus 'video' per image for per-video AP.
Stock-parsing equivalence: for every label file, numpy float32 parsing of the text (as ultralytics
verify_image_label does) must equal p2_dataset.label_array of the indexed rows.
"""
from __future__ import annotations
from pathlib import Path

from grape_common import read, write, sha, data_dir

INDEX_FILES = {'train_all': 'build-index-train_all.json'}  # every other split is in build-index.json
RECEIPTS = {'train_all': 'data-receipt-train_all.json'}


def video_of(stem):
    return stem.split('__', 1)[0]


def build_records(cfg, split):
    """Frozen build-index entries of one split: stem -> {image_sha256, label_sha256, size [W,H], boxes}."""
    yolo = Path(cfg['grape_data']) / 'yolo'
    index = read(yolo / INDEX_FILES.get(split, 'build-index.json'))
    rows = {f['stem']: f for f in index['files'] if f['split'] == split}
    if not rows:
        raise ValueError(f'Split {split} not in the frozen build index')
    return rows


def receipt_counts(cfg, split):
    receipt = read(Path(cfg['grape_data']) / RECEIPTS.get(split, 'data-receipt.json'))
    if receipt.get('status') != 'passed':
        raise ValueError(f'Frozen data receipt for {split} is not passed')
    counts = receipt.get('counts', {})
    return counts.get(split), receipt


def parse_label_text(text):
    rows = []
    for line in text.splitlines():
        if line.strip():
            values = line.split()
            if len(values) != 5:
                raise ValueError('YOLO label rows need 5 columns')
            rows.append([int(values[0])] + [float(v) for v in values[1:]])
    return rows


def coco_box(row, w, h):
    _, xc, yc, bw, bh = row
    return [(xc - bw / 2) * w, (yc - bh / 2) * h, bw * w, bh * h]


def prepare_split(cfg, split, work=None):
    """Verify and index one split; returns a receipt dict. Requires numpy (stock-parsing equivalence)."""
    import numpy as np
    from p2_dataset import label_array
    yolo = Path(cfg['grape_data']) / 'yolo'
    records = build_records(cfg, split)
    expected, _ = receipt_counts(cfg, split)
    index, images, annotations, problems = {}, [], [], []
    duplicates = 0
    for image_id, stem in enumerate(sorted(records), 1):
        rec = records[stem]
        image, label = yolo / 'images' / split / f'{stem}.jpg', yolo / 'labels' / split / f'{stem}.txt'
        if sha(image) != rec['image_sha256']:
            problems.append(f'image sha256 {stem}')
        if sha(label) != rec['label_sha256']:
            problems.append(f'label sha256 {stem}')
        text = label.read_text(encoding='utf-8')
        rows = parse_label_text(text)
        if any(r[0] != 0 for r in rows):
            problems.append(f'non-grape class {stem}')
        stock = np.array([x.split() for x in text.splitlines() if x.strip()], dtype=np.float32).reshape(-1, 5)
        _, keep = np.unique(stock, axis=0, return_index=True)
        stock = stock[np.sort(keep)] if len(keep) < len(stock) else stock
        ours = label_array(rows, 1)
        if not (np.array_equal(np.unique(stock, axis=0), np.unique(ours, axis=0)) and len(stock) == len(ours)):
            problems.append(f'stock parsing differs {stem}')
        unique_rows = [list(r) for r in dict.fromkeys(tuple(r) for r in rows)]
        duplicates += len(rows) - len(unique_rows)
        w, h = rec['size']
        name = f'{stem}.jpg'
        index[name] = {'h': h, 'w': w, 'labels': unique_rows, 'sha256': rec['image_sha256'], 'video': video_of(stem)}
        images.append({'id': image_id, 'file_name': name, 'width': w, 'height': h, 'video': video_of(stem)})
        for row in unique_rows:
            box = coco_box(row, w, h)
            if box[2] <= 0 or box[3] <= 0:
                problems.append(f'degenerate box {stem}')
            annotations.append({'id': len(annotations) + 1, 'image_id': image_id, 'category_id': 1, 'bbox': box,
                                'area': box[2] * box[3], 'iscrowd': 0})
    counts = {'images': len(images), 'boxes': len(annotations), 'videos': len({i['video'] for i in images}),
              'duplicate_rows_dropped': duplicates}
    if expected is not None:
        for key in ('images', 'boxes'):
            if key in expected and expected[key] != counts[key] + (duplicates if key == 'boxes' else 0):
                problems.append(f'{key} {counts[key]} != frozen receipt {expected[key]}')
    if problems:
        raise ValueError(f'{len(problems)} data problems in {split}, e.g. {problems[:5]}')
    out = Path(work) if work else data_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    gt = {'info': {'description': f'grape-data-20261102 split {split} (study-local COCO view)'}, 'images': images,
          'annotations': annotations, 'categories': [{'id': 1, 'name': 'grape'}]}
    write(out / f'labels-index-{split}.json', {'splits': {split: index}})
    write(out / f'gt-{split}.json', gt)
    small = sum(a['area'] < 32 ** 2 for a in annotations)
    return {'split': split, 'counts': counts, 'frozen_counts': expected, 'small_boxes_lt_32px': small,
            'labels_index': str(out / f'labels-index-{split}.json'), 'gt': str(out / f'gt-{split}.json')}


def load_index(cfg, splits):
    """Merged label index for ManifestYOLODataset (split key = images/<split> directory name)."""
    merged = {'splits': {}}
    for split in splits:
        merged['splits'].update(read(data_dir(cfg) / f'labels-index-{split}.json')['splits'])
    return merged


def write_yaml(cfg, train_split, val_split, path):
    yolo = Path(cfg['grape_data']) / 'yolo'
    text = (f"# study-local view of grape-data-20261102 (frozen, read-only)\npath: {yolo.as_posix()}\n"
            f"train: images/{train_split}\nval: images/{val_split}\nnames:\n  0: grape\n")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(text, encoding='utf-8')
    return path
