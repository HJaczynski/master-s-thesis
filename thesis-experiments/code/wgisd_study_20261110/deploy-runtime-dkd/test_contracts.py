"""Stdlib contract tests for the dense-KD deployment runtime (login node)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common
common.verify_package()
idx = common.index()
assert [len(idx[k]) for k in ('train', 'val')] == [193, 49]
cfgs = common.configs()
assert len(cfgs) == 12 and len(set(cfgs)) == 12 and all(s == 640 for _, _, s in cfgs)
assert all('-p0-kd-' in t and m == t[:7] for t, m, _ in cfgs)
assert not any((common.ROOT / 'exports' / t).exists() for t, _, _ in cfgs), 'dense-KD exports already exist'
assert (common.ROOT / 'calibration' / '640.json').exists(), 'the 640 px calibration array of the dense study must be reused'
print('dense-KD deployment contracts passed')
