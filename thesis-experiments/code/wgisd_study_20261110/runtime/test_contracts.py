"""Stdlib contract tests; run on the Eden login node or locally (TEST_SOURCE / TEST_MANIFEST override the frozen paths)."""
import os
from pathlib import Path
import shutil
import sys
import tempfile
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common

source = os.environ.get('TEST_SOURCE'); manifest = os.environ.get('TEST_MANIFEST')
rows = [{'epoch': 1, 'val_AP': 0.2}, {'epoch': 2, 'val_AP': 0.5}, {'epoch': 3, 'val_AP': 0.5}, {'epoch': 4, 'val_AP': 0.1}]
assert common.best_epoch(rows)['epoch'] == 2, 'ties must resolve to the earliest epoch'
try:
    common.best_epoch([{'epoch': 1, 'val_AP': float('nan')}]); raise SystemExit('nonfinite score accepted')
except ValueError:
    pass
n = {s: len(common.split_rows(s, manifest)) for s in ('train', 'val', 'test')}
assert n == {'train': 193, 'val': 49, 'test': 58}, n
stems = [{r['stem'] for r in common.split_rows(s, manifest)} for s in ('train', 'val', 'test')]
assert not (stems[0] & stems[1]) and not (stems[0] & stems[2]) and not (stems[1] & stems[2]), 'split overlap'
cfg = common.config()
assert len(cfg['runs']) == 14 and len({tuple(r) for r in cfg['runs']}) == 14 and all(r[0] in cfg['weights'] for r in cfg['runs'])
assert cfg['train']['epochs'] == 100 and cfg['train']['val'] is True and cfg['train']['amp'] is False
tmp = tempfile.mkdtemp(prefix='wgisd-test-'); os.environ['WGISD_TMP'] = tmp
try:
    yaml, counts = common.dataset_copy('contract', smoke=True, source=source, manifest=manifest)
    assert counts == {'train': 14, 'val': 14}, counts
    d = Path(yaml).parent
    assert len(list((d / 'images' / 'train').iterdir())) == 14 and len(list((d / 'labels' / 'val').iterdir())) == 14
    assert not (d / 'images' / 'test').exists(), 'test images must never be copied'
    assert {p.stem for p in (d / 'images' / 'val').iterdir()} <= stems[1]
    try:
        common.dataset_copy('contract', smoke=True, source=source, manifest=manifest); raise SystemExit('existing destination accepted')
    except FileExistsError:
        pass
finally:
    shutil.rmtree(tmp, ignore_errors=True)
print('contracts passed')
