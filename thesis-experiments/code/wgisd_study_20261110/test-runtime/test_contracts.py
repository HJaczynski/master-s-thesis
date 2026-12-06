"""Stdlib contract tests for the test-read runtime (login node); never opens a test image."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common
common.verify_package(); cfg = common.config()
assert len(cfg['arms']) == 44 and len({a['tag'] for a in cfg['arms']}) == 44
assert sum('-p0-kd-' in a['tag'] for a in cfg['arms']) == 12 and sum('-p0-ctl-' in a['tag'] for a in cfg['arms']) == 6
assert sum(('-p20-' in a['tag'] or '-p30-' in a['tag']) for a in cfg['arms']) == 12
idx = common.read(common.ROOT / 'data' / 'index-test.json')['test']; gt = common.read(common.ROOT / 'data' / 'gt-test.json')
assert len(idx) == 58 and len(gt['images']) == 58 and len(gt['annotations']) == 850 and {r['split'] for r in idx} == {'test'}
val = common.index()['val']; assert not {r['stem'] for r in idx} & {r['stem'] for r in val}
assert cfg['bootstrap']['B'] == 1000 and cfg['primary_precision'] == 'fp32'
assert not (common.ROOT / 'test-read' / 'READ.lock').exists(), 'test set already read'
print('test-read contracts passed')
