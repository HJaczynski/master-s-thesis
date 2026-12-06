"""Separate GPU export and CPU conversion/evaluation processes; immutable inputs."""
import argparse
import gzip
import json
from pathlib import Path
import shutil
from common import ROOT,allocation,config,read,sha,write,now


def selected(model):
    receipt=read(ROOT/'training'/model/'receipt.json')
    r=receipt['selected']
    if receipt['status']!='passed' or receipt['epochs']!=10 or receipt['smoke'] or sha(r['checkpoint'])!=r['checkpoint_sha256']:
        raise ValueError('Invalid selected checkpoint')
    return r


def load_image(row):
    from PIL import Image
    if sha(row['path'])!=row['image_sha256']: raise ValueError('Image changed')
    with Image.open(row['path']) as src: image=src.convert('RGB')
    if image.size!=(row['width'],row['height']): raise ValueError('Image dimensions differ')
    return image


def save_predictions(path,predictions):
    with gzip.open(path,'wt') as f: json.dump(predictions,f,allow_nan=False)


def export(model):
    hardware=allocation(gpu=True)
    import cv2,numpy as np,torch,onnx,onnxslim
    from ultralytics import YOLO
    from ultralytics.data.augment import LetterBox
    from ultralytics.utils import ops
    import adapter
    from metrics import report
    torch.set_num_threads(4); cv2.setNumThreads(1)
    record=selected(model); index=read(ROOT/'data/index.json'); gt=read(ROOT/'data/gt-val.json')
    for size in (640,1280):
        folder=ROOT/'exports'/model/str(size); folder.mkdir(parents=True,exist_ok=False)
        checkpoint=folder/'selected.pt'; shutil.copyfile(record['checkpoint'],checkpoint)
        predictor=YOLO(str(checkpoint)); predictions=[]; input_checks=decoder_checks=0
        for row in index['val']:
            image=load_image(row)
            try:
                bgr=np.ascontiguousarray(np.asarray(image)[:,:,::-1])
                boxed=LetterBox((size,size),auto=False,stride=32)(image=bgr)
                reference=np.ascontiguousarray(boxed[:,:,::-1].transpose(2,0,1)[None],dtype=np.float32)/255.
                if not np.array_equal(reference,adapter.preprocess(image,model,size)): raise ValueError('Input adapter parity failed')
                input_checks+=1
                with torch.inference_mode():
                    result=predictor.predict(bgr,imgsz=size,batch=1,rect=False,device='0',conf=.001,iou=.7,max_det=300,
                                             nms=True,end2end=False,verbose=False,save=False,quantize=32)[0]
                for x1,y1,x2,y2,score,label in result.boxes.data.cpu().tolist():
                    if label!=0 or not np.isfinite([x1,y1,x2,y2,score]).all(): raise ValueError('Invalid native detection')
                    if x2>x1 and y2>y1: predictions.append(dict(image_id=row['id'],category_id=1,bbox=[x1,y1,x2-x1,y2-y1],score=score))
                # Independent geometric contract including a synthetic edge box.
                out=np.array([[[0.,0.,size,size,.9,0],[size/4,size/4,size/2,size/2,.5,0]]],dtype=np.float32)
                boxes=ops.scale_boxes((size,size),torch.from_numpy(out[0,:,:4].copy()),bgr.shape[:2]).numpy()
                decoded=adapter.prediction_rows([out],model,size,image,row['id'],[1])
                ref=[]
                for box,score in zip(boxes,out[0,:,4]):
                    x1,y1,x2,y2=map(float,box)
                    if x2>x1 and y2>y1: ref.append(dict(image_id=row['id'],category_id=1,bbox=[x1,y1,x2-x1,y2-y1],score=float(score)))
                if decoded!=ref: raise ValueError('Decoder geometry parity failed')
                decoder_checks+=1
            finally: image.close()
        save_predictions(folder/'native-val.json.gz',predictions)
        native=report(gt,predictions,size); write(folder/'native-val.json',native)
        del predictor
        original=Path(YOLO(str(checkpoint)).export(format='onnx',device='cpu',imgsz=size,batch=1,dynamic=False,
                        simplify=False,opset=18,nms=True,end2end=False,conf=.001,iou=.7,max_det=300,quantize=32))
        graph=onnx.load(str(original)); slim=onnxslim.slim(graph)
        for old,new in zip(graph.graph.input,slim.graph.input):
            if old.SerializeToString()!=new.SerializeToString(): raise ValueError('Slim input changed')
        for old,new in zip(graph.graph.output,slim.graph.output):
            if old.SerializeToString()!=new.SerializeToString(): raise ValueError('Slim output changed')
        onnx.checker.check_model(slim); target=folder/'model.onnx'; onnx.save(slim,str(target))
        dims=lambda x:[d.dim_value for d in x.type.tensor_type.shape.dim]
        if len(slim.graph.input)!=1 or dims(slim.graph.input[0])!=[1,3,size,size] or dims(slim.graph.output[0])!=[1,300,6]:
            raise ValueError('ONNX shape contract failed')
        # Execute the actual exported graph with the independent reference decoder.
        import onnxruntime as ort
        options=ort.SessionOptions(); options.intra_op_num_threads=4; options.inter_op_num_threads=1
        session=ort.InferenceSession(str(target),options,providers=['CPUExecutionProvider']); ort_predictions=[]
        for row in index['val']:
            image=load_image(row)
            try:
                out=session.run(None,{session.get_inputs()[0].name:adapter.preprocess(image,model,size)})
                actual=adapter.prediction_rows(out,model,size,image,row['id'],[1])
                values=out[0][0]; values=values[values[:,4]>=.001]
                boxes=ops.scale_boxes((size,size),torch.from_numpy(values[:,:4].copy()),(row['height'],row['width'])).numpy()
                reference=[]
                for box,v in zip(boxes,values):
                    x1,y1,x2,y2=map(float,box)
                    if x2>x1 and y2>y1: reference.append(dict(image_id=row['id'],category_id=1,bbox=[x1,y1,x2-x1,y2-y1],score=float(v[4])))
                reference.sort(key=lambda x:-x['score'])
                if actual!=reference: raise ValueError('Actual ONNX decoder parity failed')
                ort_predictions.extend(actual)
            finally: image.close()
        ort_report=report(gt,ort_predictions,size); delta=100*abs(ort_report['metrics']['AP']-native['metrics']['AP'])
        save_predictions(folder/'onnx-val.json.gz',ort_predictions); write(folder/'onnx-val.json',ort_report)
        if delta>1: raise ValueError(f'Native/ONNX AP difference {delta} exceeds 1 point')
        write(folder/'receipt.json',dict(status='passed',checkpoint=record,onnx=str(target),onnx_sha256=sha(target),
              input_parity_frames=input_checks,synthetic_decoder_parity_frames=decoder_checks,actual_decoder_parity_frames=len(index['val']),
              native_onnx_abs_AP_points=delta,hardware=hardware,finished_at=now()))
        del session


def calibrate(size):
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


def quantize(model,size):
    hardware=allocation()
    import numpy as np,openvino as ov,nncf
    from collections import Counter
    import ov_backend
    source=ROOT/'exports'/model/str(size); receipt=read(source/'receipt.json')
    if receipt['status']!='passed' or sha(receipt['onnx'])!=receipt['onnx_sha256']: raise ValueError('Export identity differs')
    folder=ROOT/'deployment'/model/str(size); folder.mkdir(parents=True,exist_ok=False)
    converted=ov_backend.convert(receipt['onnx'],folder/'fp32.xml')
    index=read(ROOT/'data/index.json'); calibration=index['calibration']
    if len(calibration)!=256 or not {r['stem'] for r in calibration}<={r['stem'] for r in index['train_all']}: raise ValueError('Calibration split differs')
    write(folder/'calibration.json',calibration)
    calibration_receipt=read(ROOT/'calibration'/f'{size}.json')
    if calibration_receipt['status']!='passed' or calibration_receipt['images']!=calibration or sha(calibration_receipt['path'])!=calibration_receipt['sha256']:
        raise ValueError('Calibration identity differs')
    stored=np.load(calibration_receipt['path'],mmap_mode='r')
    if stored.dtype!=np.uint8 or stored.shape!=(256,3,size,size): raise ValueError('Calibration shape/encoding differs')
    def transform(i):
        return np.ascontiguousarray(stored[i:i+1]).astype(np.float32)/255.
    ovmodel=ov.Core().read_model(str(folder/'fp32.xml'))
    quantized=nncf.quantize(ovmodel,nncf.Dataset(list(range(len(calibration))),transform),preset=nncf.QuantizationPreset.MIXED,
                          target_device=nncf.TargetDevice.CPU,subset_size=len(calibration),fast_bias_correction=True)
    ov.save_model(quantized,str(folder/'int8.xml'),compress_to_fp16=False)
    operations=Counter(op.get_type_name() for op in ov.Core().read_model(str(folder/'int8.xml')).get_ops())
    if not operations['FakeQuantize']: raise ValueError('No quantization nodes')
    evidence={}
    for precision in ('fp32','int8'):
        runner=ov_backend.Runner(str(folder/f'{precision}.xml'),4,'f32'); rt=runner.evidence['runtime']
        if precision=='int8' and not rt['compute_int8_layers']: raise ValueError('No INT8 execution')
        if precision=='fp32' and (rt['compute_int8_layers'] or rt['compute_bf16_layers']): raise ValueError('FP32 fallback to lower precision')
        evidence[precision]=dict(compiled=runner.evidence,layers=runner.layers); del runner
    write(folder/'receipt.json',dict(status='passed',model=model,size=size,hardware=hardware,conversion=converted,
          quantization='NNCF MIXED, CPU, 256 train-only frames, fast bias correction, no ignored scope',
          versions=dict(openvino=ov.__version__,nncf=nncf.__version__),operations=dict(operations),execution=evidence,
          files={p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in folder.iterdir() if p.suffix in ('.xml','.bin')},finished_at=now()))


def evaluate(model,size,precision):
    hardware=allocation()
    import cv2,ov_backend,adapter
    from metrics import report
    from PIL import ImageDraw
    cv2.setNumThreads(1)
    folder=ROOT/'deployment'/model/str(size); receipt=read(folder/'receipt.json')
    if receipt['status']!='passed': raise ValueError('Quantization not passed')
    for suffix in ('.xml','.bin'):
        p=folder/(precision+suffix)
        if sha(p)!=receipt['files'][p.name]['sha256']: raise ValueError('IR identity differs')
    runner=ov_backend.Runner(str(folder/f'{precision}.xml'),4,'f32')
    index=read(ROOT/'data/index.json'); output=folder/precision; output.mkdir(exist_ok=False)
    reports={}
    for split in ('val','test'):
        predictions=[]
        for row in index[split]:
            image=load_image(row)
            try:
                rows=adapter.prediction_rows(runner(adapter.preprocess(image,model,size)),model,size,image,row['id'],[1])
                predictions.extend(rows)
                if row['id'] in index['examples'][split]:
                    draw=ImageDraw.Draw(image)
                    for p in rows:
                        if p['score']>=.25:
                            x,y,w,h=p['bbox']; draw.rectangle((x,y,x+w,y+h),outline='red',width=2)
                    # Ground truth and predictions use distinct colors in predeclared frames.
                    gt=read(ROOT/'data'/f'gt-{split}.json')
                    for a in gt['annotations']:
                        if a['image_id']==row['id']:
                            x,y,w,h=a['bbox']; draw.rectangle((x,y,x+w,y+h),outline='lime',width=1)
                    image.save(output/f'example-{split}-{row["stem"]}.jpg',quality=90)
            finally: image.close()
        reports[split]=report(read(ROOT/'data'/f'gt-{split}.json'),predictions,size)
        save_predictions(output/f'{split}-predictions.json.gz',predictions)
        write(output/f'{split}.json',reports[split])
        if split=='val' and precision=='fp32':
            native=read(ROOT/'exports'/model/str(size)/'native-val.json')
            delta=100*abs(reports['val']['metrics']['AP']-native['metrics']['AP'])
            if delta>1: raise ValueError(f'Native/OpenVINO AP difference exceeds 1 point: {delta}')
    write(output/'receipt.json',dict(status='passed',model=model,size=size,precision=precision,hardware=hardware,
          reports=reports,execution=runner.evidence,xml_sha256=sha(folder/f'{precision}.xml'),finished_at=now()))


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('mode',choices=['export','calibrate','quantize','evaluate']); p.add_argument('--model',choices=['yolo26n','yolo26s'])
    p.add_argument('--size',type=int,choices=[640,1280]); p.add_argument('--precision',choices=['fp32','int8']); a=p.parse_args()
    if a.mode=='export': export(a.model)
    elif a.mode=='calibrate': calibrate(a.size)
    elif a.mode=='quantize': quantize(a.model,a.size)
    else: evaluate(a.model,a.size,a.precision)
