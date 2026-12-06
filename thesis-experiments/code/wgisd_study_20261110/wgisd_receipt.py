#!/usr/bin/env python3
"""WGISD study data receipt: verify the frozen source files against the study manifest. Stdlib only; read-only on the source tree."""
import json, hashlib, sys, os, datetime, collections
STUDY = '/home2/faculty/hjaczynski/wgisd-study-20261110'
SRC = '/home2/faculty/hjaczynski/grape-data-20261102/yolo'
def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()
man = json.load(open(STUDY + '/manifests/wgisd-manifest.json'))
spl = json.load(open(STUDY + '/manifests/wgisd-splits.json'))
errors = []; counts = collections.Counter(); boxes = collections.Counter()
listed = {s: k for k, v in spl['lists'].items() for s in v}
if len(listed) != sum(len(v) for v in spl['lists'].values()): errors.append('a stem appears in more than one split list')
for it in man:
    ip = f"{SRC}/images/wgisd/{it['stem']}.jpg"; lp = f"{SRC}/labels/wgisd/{it['stem']}.txt"
    if not (os.path.isfile(ip) and os.path.isfile(lp)): errors.append('missing ' + it['stem']); continue
    if sha(ip) != it['image_sha256']: errors.append('image hash ' + it['stem'])
    if sha(lp) != it['label_sha256']: errors.append('label hash ' + it['stem'])
    if listed.get(it['stem']) != it['split']: errors.append('split mismatch ' + it['stem'])
    n = sum(1 for l in open(lp) if l.strip())
    if n != it['n_boxes']: errors.append('box count ' + it['stem'])
    counts[it['split']] += 1; boxes[it['split']] += n
on_disk = sorted(f[:-4] for f in os.listdir(SRC + '/images/wgisd') if f.endswith('.jpg'))
if on_disk != sorted(i['stem'] for i in man): errors.append('source image set differs from manifest')
expect = {k: v['images'] for k, v in spl['counts'].items()}
if dict(counts) != expect: errors.append(f'counts {dict(counts)} != {expect}')
rec = {'status': 'passed' if not errors else 'failed', 'checked': datetime.datetime.now().isoformat(timespec='seconds'),
       'images': dict(counts), 'boxes': dict(boxes), 'n_files_hashed': 2 * len(man), 'errors': errors[:50],
       'manifest_sha256': sha(STUDY + '/manifests/wgisd-manifest.json'), 'splits_sha256': sha(STUDY + '/manifests/wgisd-splits.json'),
       'receipt_script_sha256': sha(os.path.abspath(__file__))}
json.dump(rec, open(STUDY + '/manifests/data-receipt.json', 'w'), indent=1)
print(json.dumps(rec)); sys.exit(0 if not errors else 1)
