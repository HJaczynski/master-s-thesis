"""Materialize frozen train2017 selections using only the Python standard library.

Checks JPEG framing, records content hashes, and exports COCO annotation subsets.
Full image decoding remains a GPU-job preflight; no ML imports run here.
"""
from __future__ import annotations

import argparse
import json
import shutil
import tempfile
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from prepare_data_manifests import load, sha256


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')


def jpeg_record(path):
    size = path.stat().st_size
    with path.open('rb') as stream:
        start = stream.read(3)
        stream.seek(max(0, size - 2))
        end = stream.read()
    if size < 4 or start != b'\xff\xd8\xff' or end != b'\xff\xd9':
        raise ValueError(f'Invalid JPEG framing: {path}')
    return {'bytes': size, 'sha256': sha256(path)}


def download(image, destination):
    # Construct the URL from a validated filename, never follow manifest URLs.
    url = f"https://s3.amazonaws.com/images.cocodataset.org/train2017/{image['file_name']}"
    for attempt in range(3):
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=destination.parent, suffix='.part', delete=False) as output:
                temporary = Path(output.name)
                with urllib.request.urlopen(url, timeout=60) as response:
                    shutil.copyfileobj(response, output)
            record = jpeg_record(temporary)
            temporary.replace(destination)
            return record
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)


def selections(manifest_dir, source):
    verification = json.loads((manifest_dir / 'verification.json').read_text(encoding='utf-8'))
    source_hash = sha256(source)
    if verification['source_annotations_sha256'] != source_hash:
        raise ValueError('Source annotations differ from the verified source')
    if not verification['disjoint'] or verification['validation_overlap'] != 0:
        raise ValueError('Manifest verification did not establish disjoint splits')
    data = load(source)
    available = {image['id']: image for image in data['images']}
    selected, used = {}, set()
    for split, count in (('calibration', 500), ('development', 1000)):
        path = manifest_dir / f'{split}-{count}.json'
        if sha256(path) != verification['splits'][split]['sha256']:
            raise ValueError(f'Frozen {split} manifest hash mismatch')
        manifest = json.loads(path.read_text(encoding='utf-8'))
        images = manifest['images']
        ids = {image['id'] for image in images}
        if (len(ids) != count or len(images) != count or manifest['count'] != count
                or manifest['source'] != 'train2017' or manifest['split'] != split
                or manifest['source_sha256'] != source_hash or used & ids):
            raise ValueError(f'Invalid {split} selection')
        for image in images:
            name = image['file_name']
            if name != f"{image['id']:012d}.jpg" or image != available.get(image['id']):
                raise ValueError(f'Invalid train2017 image: {name}')
        selected[split] = images
        used.update(ids)
    return data, selected, verification


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifests', type=Path, required=True)
    parser.add_argument('--annotations', type=Path, required=True)
    parser.add_argument('--images', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='Fresh report/subset directory')
    parser.add_argument('--download-missing', action='store_true')
    args = parser.parse_args()
    data, selected, verification = selections(args.manifests, args.annotations)
    args.output.mkdir(parents=True, exist_ok=False)
    args.images.mkdir(parents=True, exist_ok=True)
    report = {'created_utc': datetime.now(timezone.utc).isoformat(),
              'source_annotations_sha256': sha256(args.annotations),
              'verification_sha256': sha256(args.manifests / 'verification.json'),
              'script_sha256': sha256(Path(__file__)),
              'images_root': str(args.images.resolve()), 'splits': verification['splits'],
              'image_check': 'JPEG framing and SHA-256; full decode still required',
              'images': [], 'failures': [], 'subsets': {}}
    all_images = selected['calibration'] + selected['development']
    for index, image in enumerate(all_images, 1):
        path = args.images / image['file_name']
        try:
            if path.exists():
                record, action = jpeg_record(path), 'existing'
            elif args.download_missing:
                record, action = download(image, path), 'downloaded'
            else:
                raise FileNotFoundError(f'Missing image: {path}')
            report['images'].append({'id': image['id'], 'file_name': image['file_name'],
                                     'action': action, **record})
        except Exception as exc:
            report['failures'].append({'id': image['id'], 'file_name': image['file_name'],
                                       'error': str(exc)})
            print(f"FAILED {image['file_name']}: {exc}", flush=True)
        if index % 50 == 0 or index == len(all_images):
            print(f"Checked {index}/{len(all_images)}; failures={len(report['failures'])}", flush=True)
            write_json(args.output / 'image-report.json', report)
    for split, images in selected.items():
        ids = {image['id'] for image in images}
        subset = {key: data[key] for key in ('info', 'licenses', 'categories') if key in data}
        subset.update(images=images, annotations=[a for a in data['annotations'] if a['image_id'] in ids])
        destination = args.output / f'instances_{split}.json'
        write_json(destination, subset)
        report['subsets'][split] = {'file': destination.name, 'sha256': sha256(destination),
                                    'images': len(images), 'annotations': len(subset['annotations'])}
    report['complete'] = not report['failures']
    report['checked_count'] = len(report['images'])
    write_json(args.output / 'image-report.json', report)
    print(f"Report: {args.output / 'image-report.json'}", flush=True)
    if not report['complete']:
        raise SystemExit('Image preparation incomplete; inspect failures in image-report.json')
    print('PASS: 1500 selected images available; COCO subsets written. Full decode is still required.')


if __name__ == '__main__':
    main()
