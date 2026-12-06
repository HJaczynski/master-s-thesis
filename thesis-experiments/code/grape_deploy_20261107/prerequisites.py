"""Run with stdlib Python on login node; emits frozen input hashes only."""
import hashlib
import json
from pathlib import Path

H=Path('/home2/faculty/hjaczynski')
paths=[H/'grape-data-20261102/yolo/build-index.json',H/'grape-data-20261102/yolo/build-index-train_all.json',
       H/'small-detectors-20261018/weights/yolo26n.pt',
       Path('/mnt/evafs/faculty/home/hjaczynski/thesis-blackwell.viPqCw/results/calibration-sweep-1809353/source/inputs/yolo26s.pt'),
       H/'p3-pipeline-cpu-20261029/runtime/cpu_runtimes_20261021/ov_backend.py',
       H/'thesis-int8.XvHDaz/.venv/lib/python3.12/site-packages/ultralytics/engine/trainer.py']
print(json.dumps({str(p):hashlib.file_digest(p.open('rb'),'sha256').hexdigest() for p in paths},indent=2))
