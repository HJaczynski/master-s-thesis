"""Freeze and download sustained-study training data and the final validation set.

Standard library only; safe on Eden login/CPU nodes. Decode verification is a
separate GPU-allocation step, before either training or final evaluation.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import shutil
import time
import urllib.request

from prepare_training_pilot import choose_training
from prepare_manifest_images import selections
from run_baselines import digest, write_json


def freeze(path, value):
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise ValueError(f'Frozen input differs: {path}')
    else:
        write_json(path, value)


def image_record(path):
    # Some official COCO files have .jpg names but contain PNG bytes. Preserve
    # the downloaded bytes; format detection must not rely on the extension.
    raw = path.read_bytes()
    if raw.startswith(b'\xff\xd8\xff') and raw.endswith(b'\xff\xd9'):
        encoding = 'jpeg'
    elif raw.startswith(b'\x89PNG\r\n\x1a\n') and raw.endswith(bytes.fromhex('0000000049454e44ae426082')):
        encoding = 'png'
    else:
        raise ValueError(f'Unrecognized or incomplete image framing: {path}')
    return {'bytes': len(raw), 'sha256': digest(path), 'encoding': encoding}


def materialize(item, split, destination, caches):
    name = item['file_name']
    if name != f"{item['id']:012d}.jpg":
        raise ValueError('Unsafe image filename')
    path = destination / name
    if not path.exists():
        source = next((p / name for p in caches if (p / name).is_file()), None)
        if source:
            path.symlink_to(source.resolve())
        else:
            temporary = path.with_suffix('.part')
            for attempt in range(5):
                try:
                    url = f'https://s3.amazonaws.com/images.cocodataset.org/{split}/{name}'
                    with urllib.request.urlopen(url, timeout=90) as response, temporary.open('wb') as out:
                        shutil.copyfileobj(response, out)
                    image_record(temporary)
                    temporary.replace(path)
                    break
                except Exception:
                    temporary.unlink(missing_ok=True)
                    if attempt == 4:
                        raise
                    time.sleep(2 ** attempt)
    return {**item, **image_record(path)}


def run(args):
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    data, selected, verification = selections(args.manifests, args.annotations)
    val = json.loads(args.validation_annotations.read_text())
    if digest(args.validation_annotations) != verification['validation_annotations_sha256']:
        raise ValueError('Validation annotation identity changed')
    excluded = {im['id'] for group in selected.values() for im in group}
    pool, training = choose_training(data, excluded, size=12000, seed=20261002)
    development = selected['development']
    final = sorted(val['images'], key=lambda x: x['id'])
    ids = [{im['id'] for im in group} for group in (training, development, final)]
    if len(pool) != 116787 or len(final) != 5000 or any(ids[i] & ids[j] for i in range(3) for j in range(i)):
        raise ValueError('Unexpected sizes or overlapping splits')
    (root / 'annotations').mkdir(exist_ok=True)
    groups = [('training', training, data, 'train2017'),
              ('development', development, data, 'train2017'), ('final', final, val, 'val2017')]
    for label, images, source, split in groups:
        chosen = {im['id'] for im in images}
        subset = {'images': images, 'categories': source['categories'],
                  'annotations': [a for a in source['annotations'] if a['image_id'] in chosen]}
        freeze(root / f'{label}-manifest.json', {'source': split, 'split': label,
               'seed': 20261002, 'count': len(images), 'images': images})
        freeze(root / f'annotations/{label}.json', subset)
        folder = root / label
        folder.mkdir(exist_ok=True)
        records, failures = [], []
        with ThreadPoolExecutor(max_workers=8) as executor:
            futures = {executor.submit(materialize, im, split, folder, args.cache): im for im in images}
            for index, future in enumerate(as_completed(futures), 1):
                try:
                    records.append(future.result())
                except Exception as error:
                    failures.append({'id': futures[future]['id'], 'error': str(error)})
                    print('IMAGE FAILURE', failures[-1], flush=True)
                if index % 250 == 0:
                    print(label, index, '/', len(images), 'failures', len(failures), flush=True)
        write_json(root / f'{label}-images.json', {'complete': not failures,
                   'images': sorted(records, key=lambda x: x['id']), 'failures': failures})
        if failures:
            raise RuntimeError(f'{label}: {len(failures)} missing images; rerun to resume')
    # The native COCO loader calls its development slot "val2017". It points
    # ONLY at the frozen train2017 development images, never at final/.
    for target, source in [('train2017', 'training'), ('val2017', 'development'),
                           ('annotations/instances_train2017.json', 'annotations/training.json'),
                           ('annotations/instances_val2017.json', 'annotations/development.json')]:
        link = root / target
        if not link.exists():
            link.symlink_to((root / source).resolve())
        if link.resolve() != (root / source).resolve():
            raise ValueError(f'Wrong dataset link: {link}')
    freeze(root / 'provenance.json', {'training_count': 12000, 'development_count': 1000,
        'final_count': 5000, 'calibration_overlap': 0, 'seed': 20261002,
        'train_annotations_sha256': digest(args.annotations),
        'val_annotations_sha256': digest(args.validation_annotations),
        'frozen_verification_sha256': digest(args.manifests / 'verification.json'),
        'files': {str(p.relative_to(root)): digest(p) for p in sorted(root.glob('*manifest.json'))},
        'policy': 'Training adaptation subset excludes calibration/development. Final images never used for training or selection. Original pretrained model already used COCO train2017.'})
    print('DATA READY', root, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('annotations', 'validation-annotations', 'manifests', 'output'):
        p.add_argument('--' + key, type=Path, required=True)
    p.add_argument('--cache', type=Path, nargs='*', default=[])
    run(p.parse_args())
