"""Read-only Eden collector; stdlib only, safe on login node; JSON on stdout.

Run via SSH stdin. Does not import ML packages, write remote files, or submit jobs.
"""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import socket
import sys

HOME = Path('/home2/faculty/hjaczynski')


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    vr = HOME / 'final-val-20261103'
    tr = HOME / 'final-timing-20261104'
    va = vr / 'runtime/final_val_20261103/arms.json'
    ta = tr / 'runtime/final_timing_20261104/arms.json'
    arms = read(va)
    files, dev = {}, {}
    for arm in arms['arms']:
        pairs = [(arm['xml'], arm['xml_sha256']),
                 (str(Path(arm['xml']).with_suffix('.bin')), arm['bin_sha256'])] if arm['runtime'] == 'openvino' else [(arm['engine'], arm['engine_sha256'])]
        for name, expected in pairs:
            if name not in files:
                p = Path(name)
                files[name] = {'path': name, 'exists': p.is_file()}
                if p.is_file():
                    st = p.stat()
                    files[name].update(bytes=st.st_size, sha256=sha(p), mtime_ns=st.st_mtime_ns)
            files[name].setdefault('expected_sha256', []).append(expected)
        name = arm.get('dev_receipt')
        if name and name not in dev:
            p = Path(name)
            dev[name] = {'exists': p.is_file()}
            if p.is_file():
                dev[name].update(sha256=sha(p), receipt=read(p))
    receipts = []
    for p in sorted((tr / 'results/completed').glob('*.json')):
        d = read(p)
        if d.get('stage', '').split('|')[0] not in ('cpu', 'gpu'):
            continue
        receipts.append({'path': str(p), 'sha256': sha(p), 'receipt': d})
    sources = {}
    for p in [tr / 'runtime/final_timing_20261104/final_timing.py',
              HOME / 'p3-pipeline-cpu-20261029/runtime/small_detectors_20261018/models.py',
              HOME / 'p3-pipeline-cpu-20261029/runtime/small_detectors_20261018/run.py',
              HOME / 'p3-pipeline-cpu-20261029/runtime/cpu_runtimes_20261021/ov_backend.py']:
        sources[str(p)] = {'sha256': sha(p), 'text': p.read_text()}
    result = {
        'collected_at_utc': datetime.now(timezone.utc).isoformat(), 'host': socket.gethostname(),
        'scope': 'Read-only file metadata, hashes, saved receipts and source code; no inference or job submission.',
        'arms_path': str(va), 'arms_sha256': sha(va), 'arms': arms,
        'timing_arms_path': str(ta), 'timing_arms_sha256': sha(ta), 'timing_arms': read(ta),
        'model_files': files, 'dev_receipts': dev, 'timing_receipts': receipts,
        'final_val_summary': read(vr / 'results/final-val-summary.json'),
        'final_timing_summary': read(tr / 'results/final-timing-summary.json'),
        'sources': sources,
    }
    json.dump(result, sys.stdout, allow_nan=False)


if __name__ == '__main__':
    main()
