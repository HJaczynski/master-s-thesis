"""Freeze a train2017 training pool and materialize a 1024-image integration pilot."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import random

from prepare_data_manifests import sha256
from prepare_manifest_images import selections, jpeg_record, download, write_json


def choose_training(data, excluded, size=1024, seed=20260917):
    pool = sorted((im for im in data['images'] if im['id'] not in excluded), key=lambda im: im['id'])
    if size > len(pool) or size <= 0:
        raise ValueError('Invalid pilot size')
    labels = defaultdict(set)
    for ann in data['annotations']:
        if not ann.get('iscrowd', 0) and ann['bbox'][2] > 0 and ann['bbox'][3] > 0:
            labels[ann['image_id']].add(ann['category_id'])
    order = pool.copy()
    random.Random(seed).shuffle(order)
    selected, used = [], set()
    for category in sorted(c['id'] for c in data['categories']):
        if any(category in labels[im['id']] for im in selected):
            continue
        image = next((im for im in order if im['id'] not in used and category in labels[im['id']]), None)
        if image is None:
            raise ValueError(f'No usable training annotation for category {category}')
        selected.append(image)
        used.add(image['id'])
    if len(selected) > size:
        raise ValueError('Pilot too small for category coverage')
    selected.extend(im for im in order if im['id'] not in used and len(selected) < size)
    return pool, sorted(selected, key=lambda im: im['id'])


def prepare(args):
    data, frozen, verification = selections(args.manifests, args.annotations)
    if sha256(args.validation_annotations) != verification['validation_annotations_sha256']:
        raise ValueError('Validation annotation hash differs from frozen verification')
    validation_ids = {im['id'] for im in json.loads(args.validation_annotations.read_text())['images']}
    if validation_ids & {im['id'] for im in data['images']}:
        raise ValueError('Train/validation source overlap')
    excluded = {im['id'] for images in frozen.values() for im in images}
    pool, pilot = choose_training(data, excluded)
    if len(pool) != 116787:
        raise ValueError('Expected COCO training pool of 118287 - 1500 images')
    args.output.mkdir(parents=True, exist_ok=True)
    args.images.mkdir(parents=True, exist_ok=True)
    provenance = {'seed': 20260917, 'source_sha256': sha256(args.annotations),
                  'validation_sha256': sha256(args.validation_annotations),
                  'excluded_calibration_sha256': sha256(args.manifests / 'calibration-500.json'),
                  'excluded_development_sha256': sha256(args.manifests / 'development-1000.json')}
    pilot_ids = {im['id'] for im in pilot}
    artifacts = {
        'training-pool.json': {**provenance, 'source': 'train2017', 'split': 'training', 'count': len(pool), 'images': pool},
        'training-pilot-1024.json': {**provenance, 'source': 'train2017', 'split': 'training-pilot', 'count': len(pilot), 'images': pilot},
        'instances_training_pilot.json': {'images': pilot, 'categories': data['categories'],
            'annotations': [a for a in data['annotations'] if a['image_id'] in pilot_ids]}}
    for name, value in artifacts.items():
        path = args.output / name
        if path.exists():
            if json.loads(path.read_text()) != value:
                raise ValueError(f'Existing frozen file differs: {path}')
        else:
            write_json(path, value)
    records, failures = [], []
    for index, image in enumerate(pilot, 1):
        try:
            if image['file_name'] != f"{image['id']:012d}.jpg":
                raise ValueError('Invalid COCO filename')
            destination = args.images / image['file_name']
            if not destination.exists() and args.download_missing:
                download(image, destination)
            records.append({**image, **jpeg_record(destination)})
        except Exception as exc:
            failures.append({'image_id': image['id'], 'error': str(exc)})
        if index % 100 == 0 or index == len(pilot):
            print(f'Training images {index}/{len(pilot)}; failures={len(failures)}', flush=True)
    report = {'complete': not failures, **provenance, 'images': records, 'failures': failures,
              'files': {name: sha256(args.output / name) for name in artifacts},
              'policy': 'Pilot subset of full training pool; calibration/development/val2017 excluded; no training yet.'}
    prior = args.output / 'training-preparation.json'
    if prior.exists() and json.loads(prior.read_text()).get('complete'):
        if json.loads(prior.read_text()) != report:
            raise ValueError('Completed training preparation changed; refusing overwrite')
    else:
        write_json(prior, report)
    if failures:
        raise SystemExit('Incomplete training images; rerun the same command to resume missing downloads')
    print('READY:', args.output, '(full decoding still required in GPU preflight)')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('annotations', 'validation-annotations', 'manifests', 'images', 'output'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--download-missing', action='store_true')
    prepare(p.parse_args())
