"""Stdlib + pycocotools contract tests for the deployment runtime (login node: stdlib parts only)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common, metrics
idx = common.index()
assert [len(idx[k]) for k in ('train', 'val')] == [193, 49]
cfgs = common.configs()
assert len(cfgs) == 22 and len(set(cfgs)) == 22 and all(s == 640 for _, _, s in cfgs)
tags = {t for t, _, _ in cfgs}
assert len(tags) == 22 and sum('-p20-' in t or '-p30-' in t for t in tags) == 12 and sum('-p0-ctl-' in t for t in tags) == 6 and all((common.ROOT / 'training' / t).name == t for t in tags)
gt = common.read(common.ROOT / 'data' / 'gt-val.json')
assert len(gt['images']) == 49 and len(gt['annotations']) == 729 and {i['id'] for i in gt['images']} == {r['id'] for r in idx['val']}
perfect = [dict(image_id=a['image_id'], category_id=1, bbox=a['bbox'], score=0.9) for a in gt['annotations']]
v = metrics.visibility(gt, perfect, 640)
assert v['tp'] == 729 and v['fp'] == 0 and v['fn'] == 0 and sum(b['gt'] for b in v['size_bins'].values()) == 729
assert metrics.visibility(gt, [], 640)['recall'] == 0
try:
    import pycocotools  # noqa
    r = metrics.report(gt, perfect, 640)
    assert abs(r['metrics']['AP'] - 1) < 1e-9 and len(r['per_video']) == 5, r['metrics']
    print('AP check passed')
except ImportError:
    print('pycocotools unavailable; AP check skipped')
res = common.config()['resource']
assert set(res['tags']) <= tags and all(any(t == tag and s == size for t, _, s in cfgs) for tag in res['tags'] for size in res['sizes'])
out = common.config()['outputs']
assert out['memory'] != 'memory' and out['results'] != 'resource-results.csv' and out['summary'] != 'resource-summary.json'
assert not (common.ROOT / out['memory']).exists(), 'resource output folder already exists'
assert len(res['tags']) == 8 and res['sizes'] == [640]
print('pruned-arm deployment contracts passed')
