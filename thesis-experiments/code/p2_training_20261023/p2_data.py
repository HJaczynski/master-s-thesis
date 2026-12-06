"""In-memory YOLO label index for P2 training (p2-training-20261023).

Standard library only: safe on Eden's login node (no torch/numpy import, no image decoding).

Builds, from the frozen coco-sustained-20261002 COCO JSON, exactly three files:
  labels-index.json  {"splits": {split: {file_name: {id, w, h, sha256, labels: [[cls,cx,cy,w,h], ...]}}}}
                     for split in (training = adaptation12000, development = development1000)
  dataset.yaml       JSON (valid YAML): path = data root, train: training, val: development, 80 names
  data-receipt.json  sha256 of every input read, of the two outputs, counts, label policy,
                     disjointness proof (training/development/calibration500/final by ID) and the
                     seeded adaptation-holdout500 IDs.
No per-image label files, symlinks or caches are written. final/ annotations are never opened:
final-manifest.json is read for image IDs only (disjointness proof).

Commands:
  python p2_data.py build  --settings settings.json     # login node, ~1-3 min (115 MB JSON)
  python p2_data.py verify --settings settings.json     # re-hash inputs and outputs against the receipt
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
INDEX, YAML, RECEIPT = 'labels-index.json', 'dataset.yaml', 'data-receipt.json'
LABEL_POLICY = ('COCO sparse category IDs mapped to 0..79 by sorted ID; iscrowd omitted; boxes clipped to the image; '
                'degenerate boxes dropped; normalised cx,cy,w,h rounded to 10 decimals (the %.10f text of the earlier '
                '.txt pipeline); exact duplicate rows removed in first-seen order (run_training_pilot.labels_for).')


# ---------------------------------------------------------------- helpers (stdlib copies; hashed by identity)
def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def canonical_bytes(value):
    return (json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode('utf-8')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_bytes_frozen(path, payload):
    """Write once; an existing file must be byte-identical (frozen-input semantics)."""
    path = Path(path)
    if path.exists():
        if path.read_bytes() != payload:
            raise ValueError(f'Frozen P2 data file differs from a fresh build: {path}; use a new data directory')
        return 'unchanged'
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_bytes(payload)
    temp.replace(path)
    return 'written'


def labels_for(coco):
    """Copy of run_training_pilot.labels_for (same policy), returning numeric rows instead of text.

    Values are round(v, 10): '%.10f' % round(v, 10) == '%.10f' % v, so the dataset adapter can regenerate the exact
    text tokens the stock .txt parser would have read.
    """
    categories = {c['id']: i for i, c in enumerate(sorted(coco['categories'], key=lambda c: c['id']))}
    images = {im['id']: im for im in coco['images']}
    labels = {i: [] for i in images}
    for ann in coco['annotations']:
        if ann.get('iscrowd', 0):
            continue
        im = images[ann['image_id']]
        x, y, w, h = map(float, ann['bbox'])
        if not all(math.isfinite(v) for v in (x, y, w, h)):
            raise ValueError('Nonfinite training box')
        x1, y1 = max(0., x), max(0., y)
        x2, y2 = min(im['width'], x + w), min(im['height'], y + h)
        if x2 <= x1 or y2 <= y1:
            continue
        values = [(x1 + x2) / (2 * im['width']), (y1 + y2) / (2 * im['height']),
                  (x2 - x1) / im['width'], (y2 - y1) / im['height']]
        labels[im['id']].append((categories[ann['category_id']], *(round(v, 10) for v in values)))
    out = {}
    for i, rows in labels.items():
        seen = {}
        for row in rows:  # dedupe on the exact text the earlier pipeline wrote
            seen.setdefault(str(row[0]) + ' ' + ' '.join(f'{v:.10f}' for v in row[1:]), row)
        out[i] = [list(r) for r in seen.values()]
    return out


def label_text(rows):
    """The .txt content the earlier pipeline (run_training_pilot.labels_for) would write; used by the equivalence gate."""
    lines = [str(int(r[0])) + ' ' + ' '.join(f'{v:.10f}' for v in r[1:]) for r in rows]
    return '\n'.join(lines) + ('\n' if lines else '')


# ---------------------------------------------------------------- contracts
def protocol_for(cfg):
    return read(Path(cfg['protocol']) if cfg.get('protocol') else HERE / 'protocol.json')


def data_dir(cfg):
    return Path(cfg['label_index_dir'])


def input_paths(cfg):
    data = Path(cfg['data'])
    return {'training_manifest': data / 'training-manifest.json', 'training_images': data / 'training-images.json',
            'training_annotations': data / 'annotations/training.json',
            'development_manifest': data / 'development-manifest.json',
            'development_images': data / 'development-images.json',
            'development_annotations': data / 'annotations/development.json',
            'final_manifest': data / 'final-manifest.json', 'calibration_manifest': Path(cfg['calibration_manifest'])}


def checked_split(manifest, report, annotations, split, count):
    rows = manifest['images']
    ids = [r['id'] for r in rows]
    if manifest.get('source') != 'train2017' or manifest.get('split') != split:
        raise ValueError(f'Wrong dataset/split in manifest: {split}')
    if len(ids) != count or len(set(ids)) != count:
        raise ValueError(f'Wrong count/duplicates: {split}: {len(ids)} != {count}')
    if any(r['file_name'] != f"{r['id']:012d}.jpg" for r in rows):
        raise ValueError(f'Unexpected or unsafe COCO filename in {split}')
    if not report.get('complete') or report.get('failures'):
        raise ValueError(f'Incomplete image report: {split}')
    records = {r['id']: r for r in report['images']}
    if set(records) != set(ids) or len(report['images']) != count:
        raise ValueError(f'Image report membership differs: {split}')
    if any(records[r['id']]['file_name'] != r['file_name'] for r in rows):
        raise ValueError(f'Image report filenames differ: {split}')
    if any(not isinstance(records[i].get('sha256'), str) or len(records[i]['sha256']) != 64 for i in ids):
        raise ValueError(f'Missing image sha256: {split}')
    if {im['id'] for im in annotations['images']} != set(ids):
        raise ValueError(f'Annotation image membership differs from manifest: {split}')
    meta = {im['id']: im for im in annotations['images']}
    if any((meta[r['id']]['width'], meta[r['id']]['height'], meta[r['id']]['file_name'])
           != (r['width'], r['height'], r['file_name']) for r in rows):
        raise ValueError(f'Annotation image size/name differs from manifest: {split}')
    if len(annotations['categories']) != 80 or len({c['id'] for c in annotations['categories']}) != 80:
        raise ValueError('Expected 80 distinct COCO categories')
    return rows, records


def build(cfg, write=True):
    protocol = protocol_for(cfg)
    counts = protocol['data']['counts']
    paths = input_paths(cfg)
    loaded = {k: read(p) for k, p in paths.items()}
    splits, label_stats = {}, {}
    categories = None
    for split in ('training', 'development'):
        rows, records = checked_split(loaded[f'{split}_manifest'], loaded[f'{split}_images'],
                                      loaded[f'{split}_annotations'], split, counts[split])
        cats = sorted(loaded[f'{split}_annotations']['categories'], key=lambda c: c['id'])
        if categories is None:
            categories = cats
        elif [(c['id'], c['name']) for c in cats] != [(c['id'], c['name']) for c in categories]:
            raise ValueError('Training and development category lists differ')
        labels = labels_for(loaded[f'{split}_annotations'])
        splits[split] = {r['file_name']: {'id': r['id'], 'w': r['width'], 'h': r['height'],
                                          'sha256': records[r['id']]['sha256'], 'labels': labels[r['id']]}
                         for r in sorted(rows, key=lambda r: r['file_name'])}
        label_stats[split] = {'images': len(rows), 'boxes': sum(len(v) for v in labels.values()),
                              'empty_images': sum(not v for v in labels.values()),
                              'annotations_in_json': len(loaded[f'{split}_annotations']['annotations']),
                              'crowd_annotations': sum(bool(a.get('iscrowd', 0)) for a in loaded[f'{split}_annotations']['annotations'])}
    ids = {'training': {v['id'] for v in splits['training'].values()},
           'development': {v['id'] for v in splits['development'].values()},
           'calibration': {r['id'] for r in loaded['calibration_manifest']['images']},
           'final': {r['id'] for r in loaded['final_manifest']['images']}}
    if len(ids['calibration']) != counts['calibration'] or len(loaded['calibration_manifest']['images']) != counts['calibration']:
        raise ValueError('Calibration manifest count differs')
    if len(ids['final']) != counts['final']:
        raise ValueError('Final manifest count differs')
    overlaps = {f'{a}&{b}': len(ids[a] & ids[b]) for a, b in
                [('training', 'development'), ('training', 'calibration'), ('development', 'calibration'),
                 ('training', 'final'), ('development', 'final'), ('calibration', 'final')]}
    if any(overlaps.values()):
        raise ValueError(f'Splits overlap: {overlaps}')
    holdout_spec = protocol['data']['holdout']
    holdout = sorted(random.Random(holdout_spec['seed']).sample(sorted(ids['training']), holdout_spec['count']))
    if set(holdout) & (ids['development'] | ids['calibration'] | ids['final']) or len(set(holdout)) != holdout_spec['count']:
        raise ValueError('Holdout is not a disjoint subset of adaptation12000')
    index = {'study': protocol['study'], 'label_policy': LABEL_POLICY, 'names': [c['name'] for c in categories],
             'coco_category_ids': [c['id'] for c in categories], 'splits': splits}
    index_bytes = canonical_bytes(index)
    yaml_value = {'path': str(Path(cfg['data'])), 'train': 'training', 'val': 'development',
                  'names': [c['name'] for c in categories], 'nc': 80, 'channels': 3}
    yaml_bytes = canonical_bytes(yaml_value)
    receipt = {'status': 'passed', 'study': protocol['study'], 'builder': str(Path(__file__).resolve()),
               'builder_sha256': sha(Path(__file__)),
               'inputs': {k: {'path': str(p), 'sha256': sha(p)} for k, p in paths.items()},
               'outputs': {INDEX: hashlib.sha256(index_bytes).hexdigest(), YAML: hashlib.sha256(yaml_bytes).hexdigest()},
               'counts': {k: len(v) for k, v in ids.items()}, 'labels': label_stats, 'overlaps': overlaps,
               'holdout': {'name': holdout_spec['name'], 'seed': holdout_spec['seed'], 'count': len(holdout),
                           'source': 'adaptation12000 (training split)', 'ids': holdout,
                           'use': holdout_spec['use']},
               'final_policy': 'final-manifest.json read for image IDs only; final annotations and images never opened',
               'label_policy': LABEL_POLICY}
    if write:
        out = data_dir(cfg)
        status = {INDEX: write_bytes_frozen(out / INDEX, index_bytes), YAML: write_bytes_frozen(out / YAML, yaml_bytes)}
        receipt_bytes = canonical_bytes(receipt)
        status[RECEIPT] = write_bytes_frozen(out / RECEIPT, receipt_bytes)
        return receipt, status
    return receipt, index


def verify_receipt(cfg):
    """Re-hash the inputs and outputs named in data-receipt.json. Returns the receipt."""
    out = data_dir(cfg)
    receipt = read(out / RECEIPT)
    if receipt.get('status') != 'passed':
        raise ValueError('Data receipt is not passed')
    for key, item in receipt['inputs'].items():
        if str(input_paths(cfg)[key]) != item['path'] or sha(item['path']) != item['sha256']:
            raise ValueError(f'P2 data input changed: {key}')
    for name, expected in receipt['outputs'].items():
        if sha(out / name) != expected:
            raise ValueError(f'P2 data output changed: {name}')
    return receipt


def load_index(cfg):
    receipt = verify_receipt(cfg)
    return read(data_dir(cfg) / INDEX), receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('mode', choices=['build', 'verify'])
    parser.add_argument('--settings', type=Path, required=True)
    args = parser.parse_args()
    cfg = read(args.settings)
    if args.mode == 'build':
        receipt, status = build(cfg)
        verify_receipt(cfg)
        print(json.dumps({'status': status, 'counts': receipt['counts'], 'labels': receipt['labels'],
                          'overlaps': receipt['overlaps'], 'holdout_count': receipt['holdout']['count'],
                          'outputs': receipt['outputs'], 'directory': str(data_dir(cfg))}, indent=2))
    else:
        receipt = verify_receipt(cfg)
        print('VERIFIED', data_dir(cfg), receipt['outputs'])


if __name__ == '__main__':
    main()
