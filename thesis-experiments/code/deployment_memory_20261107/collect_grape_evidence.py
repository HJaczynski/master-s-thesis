"""Read-only stdlib collector for existing grape diagnostics; no checkpoint loads."""
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import sys

root = Path('/home2/faculty/hjaczynski/grape-train-20261104')
out = {'collected_at': datetime.now(timezone.utc).isoformat(), 'curves': {}, 'sources': {}, 'logs': {}}
for p in sorted((root / 'diag').glob('*/results.csv')):
    text = p.read_text()
    rows = [{k.strip(): v.strip() for k, v in r.items()} for r in csv.DictReader(io.StringIO(text))]
    key = next(k for k in rows[0] if 'mAP50-95' in k)
    k50 = next(k for k in rows[0] if 'mAP50(' in k)
    best = max(rows, key=lambda r: float(r[key]))
    out['curves'][p.parent.name] = {'path': str(p), 'sha256': hashlib.sha256(p.read_bytes()).hexdigest(),
        'csv': text, 'epochs': len(rows), 'best_epoch': best['epoch'],
        'best_val_AP': 100 * float(best[key]), 'best_val_AP50': 100 * float(best[k50]),
        'last_val_AP': 100 * float(rows[-1][key])}
    args = p.parent / 'args.yaml'
    if args.exists():
        out['curves'][p.parent.name]['args_yaml'] = args.read_text()
for name in ['epochval.py', 'resplitA.py', 'resplitX.py', 'lovo.py', 'btgdiag.py', 'DEVIATION-20261106.md']:
    p = root / name
    out['sources'][name] = {'sha256': hashlib.sha256(p.read_bytes()).hexdigest(), 'text': p.read_text()}
for pattern in ['epochval-*.out', 'resplit*.out', 'lovo-*.out', 'btgdiag-*.out']:
    for p in (root / 'logs').glob(pattern):
        raw = p.read_text(errors='replace')
        lines = [s for s in raw.splitlines() if s.startswith(('RES ', 'best_epoch ', 'counts ', 'DONE', 'TEST ', 'EVAL '))]
        out['logs'][p.name] = {'path': str(p), 'sha256': hashlib.sha256(p.read_bytes()).hexdigest(), 'selected_lines': lines}
json.dump(out, sys.stdout, allow_nan=False)
