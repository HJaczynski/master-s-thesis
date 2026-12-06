"""Verify frozen train2017 manifests against train/val annotations (stdlib only)."""
import argparse
import json
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

from prepare_data_manifests import load, sha256


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--annotations', type=Path, required=True)
    p.add_argument('--validation-annotations', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    train, val = load(args.annotations), load(args.validation_annotations)
    available = {x['id']: x for x in train['images']}
    val_ids = {x['id'] for x in val['images']}
    val_names = {x['file_name'] for x in val['images']}
    categories = {c['id'] for c in train['categories']}
    report = {'source_annotations_sha256': sha256(args.annotations),
              'validation_annotations_sha256': sha256(args.validation_annotations),
              'train_image_count': len(available), 'validation_image_count': len(val_ids),
              'splits': {}}
    selections, counts, seeds = [], [], set()
    paths = []
    for split in ('calibration', 'development'):
        matches = list(args.output.glob(f'{split}-*.json'))
        if len(matches) != 1:
            raise ValueError(f'Expected exactly one {split} manifest')
        path = matches[0]
        data = json.loads(path.read_text(encoding='utf-8'))
        ids = {x['id'] for x in data['images']}
        assert len(ids) == len(data['images']) == data['count'] > 0
        assert data['split'] == split and data['source'] == 'train2017'
        assert data['source_sha256'] == report['source_annotations_sha256']
        assert all(x == available[x['id']] for x in data['images'])
        assert not ids & val_ids
        assert not {x['file_name'] for x in data['images']} & val_names
        pairs = {(a['image_id'], a['category_id']) for a in train['annotations']
                 if a['image_id'] in ids}
        histogram = Counter(c for _, c in pairs)
        assert {str(k): v for k, v in histogram.items()} == data['category_histogram']
        assert set(histogram) == categories, f'{split} does not cover all categories'
        report['splits'][split] = {'file': path.name, 'count': len(ids),
                                   'categories_covered': len(histogram), 'sha256': sha256(path)}
        selections.append(ids)
        counts.append(len(ids))
        seeds.add(data['seed'])
        paths.append(path)
    assert not selections[0] & selections[1]
    assert len(seeds) == 1
    seed = seeds.pop()
    generator = Path(__file__).with_name('prepare_data_manifests.py')
    with tempfile.TemporaryDirectory() as temporary:
        subprocess.run([sys.executable, str(generator), '--annotations', str(args.annotations),
                        '--output', temporary, '--calibration-size', str(counts[0]),
                        '--development-size', str(counts[1]), '--seed', str(seed)], check=True)
        for path in paths + [args.output / 'split-report.json']:
            assert sha256(path) == sha256(Path(temporary) / path.name), path.name
    report.update(seed=seed, disjoint=True, validation_overlap=0,
                  reproducible_byte_for_byte=True, generator_sha256=sha256(generator),
                  split_report_sha256=sha256(args.output / 'split-report.json'))
    text = json.dumps(report, indent=2) + '\n'
    (args.output / 'verification.json').write_text(text, encoding='utf-8')
    print(text)


if __name__ == '__main__':
    main()
