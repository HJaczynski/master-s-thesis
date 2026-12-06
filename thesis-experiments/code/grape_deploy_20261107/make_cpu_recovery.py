"""Create a separate deployment runtime; preserve the failed package unchanged."""
import hashlib,json,tarfile
from pathlib import Path

HERE=Path(__file__).resolve().parent
DEST=HERE/'cpu-recovery1b'
DEST.mkdir(exist_ok=False)
manifest=json.loads((HERE/'deployment-manifest.json').read_text())
for name in manifest: (DEST/name).write_bytes((HERE/name).read_bytes())
path=DEST/'deploy.py'; source=path.read_text()
marker='def quantize(model,size):'
calibration='''def calibrate(size):
    allocation()
    import cv2,numpy as np,adapter
    cv2.setNumThreads(1)
    folder=ROOT/'calibration'; folder.mkdir(exist_ok=True)
    target=folder/f'{size}.npy'
    if target.exists(): raise ValueError('Calibration file exists; inspect before recovery')
    rows=read(ROOT/'data/index.json')['calibration']
    if len(rows)!=256: raise ValueError('Calibration count differs')
    stored=np.lib.format.open_memmap(target,mode='w+',dtype=np.uint8,shape=(len(rows),3,size,size))
    for i,row in enumerate(rows):
        image=load_image(row)
        try:
            tensor=adapter.preprocess(image,'yolo26n',size)
            encoded=np.rint(tensor*255).astype(np.uint8)
            if not np.array_equal(encoded.astype(np.float32)/255.,tensor): raise ValueError('Calibration encoding parity failed')
            stored[i]=encoded[0]
        finally: image.close()
    stored.flush(); del stored
    write(folder/f'{size}.json',dict(status='passed',path=str(target),sha256=sha(target),images=rows,encoding='uint8/255',exact_parity_frames=len(rows)))


'''
source=source.replace(marker,calibration+marker)
source=source.replace('import cv2,openvino as ov,nncf','import numpy as np,openvino as ov,nncf')
source=source.replace('    import adapter,ov_backend\n    cv2.setNumThreads(1)','    import ov_backend')
old='''    def transform(row):
        image=load_image(row)
        try: return adapter.preprocess(image,model,size)
        finally: image.close()
'''
new='''    calibration_receipt=read(ROOT/'calibration'/f'{size}.json')
    if calibration_receipt['status']!='passed' or calibration_receipt['images']!=calibration or sha(calibration_receipt['path'])!=calibration_receipt['sha256']:
        raise ValueError('Calibration identity differs')
    stored=np.load(calibration_receipt['path'],mmap_mode='r')
    if stored.dtype!=np.uint8 or stored.shape!=(256,3,size,size): raise ValueError('Calibration shape/encoding differs')
    def transform(i):
        return np.ascontiguousarray(stored[i:i+1]).astype(np.float32)/255.
'''
if old not in source: raise ValueError('Unexpected quantizer source')
source=source.replace(old,new).replace('nncf.Dataset(calibration,transform)','nncf.Dataset(list(range(len(calibration))),transform)')
source=source.replace("choices=['export','quantize','evaluate']","choices=['export','calibrate','quantize','evaluate']")
source=source.replace("p.add_argument('--model',required=True,choices=","p.add_argument('--model',choices=")
source=source.replace("    elif a.mode=='quantize':", "    elif a.mode=='calibrate': calibrate(a.size)\n    elif a.mode=='quantize':")
path.write_text(source)
job=DEST/'job-cpu.sh'; source=job.read_text().replace('/deploy-runtime/','/deploy-runtime-recovery1b/')
source=source.replace('for model in yolo26n yolo26s; do','for size in 640 1280; do\n  "$ov" -u "$root/deploy-runtime-recovery1b/deploy.py" calibrate --size "$size"\ndone\nfor model in yolo26n yolo26s; do')
job.write_bytes(source.encode())
(DEST/'DEVIATION-CPU-RECOVERY.md').write_text('''# CPU recovery 1, 9 November 2026

Job 1939502 failed at import before creating deployment artifacts: the isolated NNCF environment has no cv2. This is a launcher/environment integration error, not a model failure. Training and all four exports passed and are reused unchanged.

Prepare calibration tensors in the existing OpenVINO environment (which has OpenCV/Pillow), preserving exact float32 inputs through uint8/255 with frame-by-frame bitwise checks. The NNCF environment reads a checked uint8 memmap and casts one frame at a time; no packages are installed or modified. All 256 predeclared training IDs and quantization settings are unchanged. Stored calibration buffers total about 1.57 GB. The failed deployment runtime and log remain intact; this version runs in deploy-runtime-recovery1b. Package recovery1 had Windows shell line endings, caught by bash -n before submission; it is preserved and recovery1b uses LF.
''')
import ast
for f in DEST.glob('*.py'): ast.parse(f.read_text())
hashes={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in DEST.iterdir() if f.is_file()}
(DEST/'manifest.json').write_text(json.dumps(hashes,indent=2)+'\n')
archive=HERE.parents[2]/'artifacts/grape-cpu-recovery1b-20261109.tar.gz'
if archive.exists(): raise ValueError('Archive exists')
with tarfile.open(archive,'w:gz') as tar:
    for f in DEST.iterdir(): tar.add(f,arcname='deploy-runtime-recovery1b/'+f.name)
print(archive)
