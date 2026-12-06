"""Preprocessing, native/ONNX/TRT adapters. Heavy imports happen in workers only."""
from pathlib import Path
import sys
from types import SimpleNamespace
from study_common import LEGACY, read, sha, write

def preprocess(image, model, size):
    import numpy as np
    if model == 'ssdlite320':
        import torch
        x = torch.from_numpy(np.asarray(image).copy()).permute(2,0,1).float()[None]/255.
        # Match GeneralizedRCNNTransform fixed-size bilinear resize, no antialias.
        return torch.nn.functional.interpolate(x,size=(size,size),mode='bilinear',align_corners=False).numpy()
    from ultralytics.data.augment import LetterBox
    bgr = np.ascontiguousarray(np.asarray(image)[:,:,::-1])
    padded = LetterBox(new_shape=(size,size),auto=False,scale_fill=False,scaleup=True)(image=bgr)
    return np.ascontiguousarray(padded[:,:,::-1].transpose(2,0,1)[None],dtype=np.float32)/255.

def prediction_rows(outputs, model, size, image, image_id, categories):
    import numpy as np
    width,height = image.size
    if model == 'ssdlite320':
        boxes,scores,labels = outputs
        boxes = np.asarray(boxes,dtype=np.float32).reshape(-1,4).copy()
        scores,labels = np.asarray(scores).reshape(-1),np.asarray(labels).reshape(-1)
        if len(boxes)!=len(scores) or len(scores)!=len(labels):
            raise ValueError('SSDLite output lengths differ')
        boxes[:,[0,2]] *= width/size
        boxes[:,[1,3]] *= height/size
    else:
        value = np.asarray(outputs[0])
        if value.ndim != 3 or value.shape[0]!=1 or value.shape[2]!=6:
            raise ValueError(f'Expected embedded-NMS [1,N,6] output, got {value.shape}')
        boxes,scores,labels = value[0,:,:4].astype(np.float32,copy=True),value[0,:,4],value[0,:,5]
        gain = min(size/width,size/height)
        # Same integer padding used by Ultralytics scale_boxes/LetterBox.
        px = round((size-round(width*gain))/2-.1)
        py = round((size-round(height*gain))/2-.1)
        boxes[:,[0,2]] = (boxes[:,[0,2]]-px)/gain
        boxes[:,[1,3]] = (boxes[:,[1,3]]-py)/gain
    if not all(np.isfinite(v).all() for v in (boxes,scores,labels)):
        raise ValueError('Nonfinite detections')
    if np.any(scores<0) or np.any(scores>1) or np.any(labels!=labels.astype(int)):
        raise ValueError('Invalid scores/classes')
    rows=[]
    for i in np.argsort(-scores,kind='stable'):
        if scores[i]<.001:
            continue
        label=int(labels[i])
        if model == 'ssdlite320':
            if not 0 <= label < 91:
                raise ValueError('Invalid sparse COCO label')
            if label not in categories:  # TorchVision 91-slot classifier includes COCO gaps.
                continue
            category=label
        else:
            if not 0 <= label < 80:
                raise ValueError('Invalid contiguous YOLO label')
            category=categories[label]
        x1,y1,x2,y2=boxes[i]
        x1,x2=max(0.,min(width,float(x1))),max(0.,min(width,float(x2)))
        y1,y2=max(0.,min(height,float(y1))),max(0.,min(height,float(y2)))
        if x2>x1 and y2>y1:
            rows.append(dict(image_id=image_id,category_id=category,bbox=[x1,y1,x2-x1,y2-y1],score=float(scores[i])))
        if len(rows)==100:
            break
    return rows

def ssdlite(checkpoint=None):
    import torch
    from torchvision.models.detection import ssdlite320_mobilenet_v3_large
    model=ssdlite320_mobilenet_v3_large(weights=None,weights_backbone=None,
        num_classes=91,score_thresh=.001,nms_thresh=.55,detections_per_img=100,topk_candidates=300)
    if checkpoint is not None:
        model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True),strict=True)
    return model.eval()

def ssd_wrapper(model):
    import torch
    class Wrapper(torch.nn.Module):
        def __init__(self,detector):
            super().__init__()
            self.detector=detector
        def forward(self,images):
            result=self.detector([images[0]])[0]
            return result['boxes'],result['scores'],result['labels']
    return Wrapper(model).eval()

def ort_session(path,threads=4,optimized=None):
    import onnxruntime as ort
    options=ort.SessionOptions()
    options.intra_op_num_threads=threads
    options.inter_op_num_threads=1
    options.execution_mode=ort.ExecutionMode.ORT_SEQUENTIAL
    if optimized:
        options.optimized_model_filepath=str(optimized)
    session=ort.InferenceSession(str(path),sess_options=options,providers=['CPUExecutionProvider'])
    if session.get_providers()!=['CPUExecutionProvider']:
        raise ValueError('CPU inference provider differs')
    return session

class Predictor:
    def __init__(self,case,path,backend,threads,categories):
        import torch
        self.case,self.backend,self.categories=case,backend,categories
        self.device='cuda:0' if case['target']=='gpu' and backend!='onnx' else 'cpu'
        self.model=None
        if backend=='native':
            if case['model']=='ssdlite320':
                self.model=ssd_wrapper(ssdlite(path)).to(self.device)
            else:
                from ultralytics import YOLO
                self.model=YOLO(str(path))
        elif backend=='onnx':
            self.model=ort_session(path,threads)
        else:
            from cross_family_device_latency import Engine
            self.model=Engine(Path(path),'yolo11')  # Container format only; no YOLO11 graph assumptions.
            self.stream=torch.cuda.Stream()
            if len(self.model.inputs)!=1 or len(self.model.outputs)!=1:
                raise ValueError('Expected one image input and one NMS output')
            shape=tuple(self.model.buffers[self.model.inputs[0]].shape)
            if shape!=(1,3,case['size'],case['size']):
                raise ValueError('TensorRT input shape differs')

    def __call__(self,image,image_id):
        import numpy as np
        import torch
        case=self.case
        if self.backend=='native' and case['model']!='ssdlite320':
            from ultralytics.cfg import DEFAULT_CFG_DICT
            precision={'quantize':32} if 'quantize' in DEFAULT_CFG_DICT else {'half':False}
            with torch.inference_mode():
                result=self.model.predict(image,imgsz=case['size'],batch=1,rect=False,
                    device=self.device,conf=.001,iou=.7,max_det=100,nms=True,end2end=False,verbose=False,save=False,**precision)[0]
            # Native boxes are already in original coordinates; use identity geometry.
            rows=[]
            for x1,y1,x2,y2,score,label in result.boxes.data.cpu().tolist():
                if not np.isfinite([x1,y1,x2,y2,score,label]).all() or label!=int(label) or not 0<=label<80 or not 0<=score<=1:
                    raise ValueError('Invalid native YOLO output')
                if x2>x1 and y2>y1:
                    rows.append(dict(image_id=image_id,category_id=self.categories[int(label)],bbox=[x1,y1,x2-x1,y2-y1],score=score))
            return rows
        tensor=preprocess(image,case['model'],case['size'])
        if self.backend=='native':
            with torch.inference_mode():
                outputs=[v.cpu().numpy() for v in self.model(torch.from_numpy(tensor).to(self.device))]
        elif self.backend=='onnx':
            outputs=self.model.run(None,{self.model.get_inputs()[0].name:tensor})
        else:
            with torch.cuda.stream(self.stream):
                buf=self.model.buffers[self.model.inputs[0]]
                buf.copy_(torch.from_numpy(tensor).to(device='cuda',dtype=buf.dtype))
                self.model.execute(self.stream)
            self.stream.synchronize()
            outputs=[self.model.buffers[name].cpu().numpy() for name in self.model.outputs]
        return prediction_rows(outputs,case['model'],case['size'],image,image_id,self.categories)

def export_model(case,checkpoint,work):
    import shutil
    import onnx
    import torch
    if case['model']=='ssdlite320':
        path=work/'model.onnx'
        model=ssd_wrapper(ssdlite(checkpoint))
        with torch.inference_mode():
            torch.onnx.export(model,torch.zeros(1,3,320,320),str(path),opset_version=18,
                input_names=['images'],output_names=['boxes','scores','labels'],dynamo=False)
        count=sum(p.numel() for p in model.parameters())
    else:
        from ultralytics import YOLO
        from ultralytics.cfg import DEFAULT_CFG_DICT
        local=work/Path(checkpoint).name
        shutil.copy2(checkpoint,local)
        model=YOLO(str(local))
        count=sum(p.numel() for p in model.model.parameters())
        precision={'quantize':32} if 'quantize' in DEFAULT_CFG_DICT else {'half':False}
        original=Path(model.export(format='onnx',device='cpu',imgsz=case['size'],batch=1,
            dynamic=False,simplify=False,opset=18,nms=True,end2end=False,conf=.001,iou=.7,max_det=100,**precision))
        from test_trt_simplified import simplify
        path=work/'model.onnx'
        simplify(original,path)
    graph=onnx.load(str(path))
    onnx.checker.check_model(graph)
    if len(graph.graph.input)!=1 or [d.dim_value for d in graph.graph.input[0].type.tensor_type.shape.dim] != [1,3,case['size'],case['size']]:
        raise ValueError('Export input contract failed')
    # Exported inference initializer counts are distinct from full training checkpoint counts.
    from onnx import numpy_helper
    return {'graph':str(path),'checkpoint_parameters':count,
            'onnx_initializer_elements':sum(numpy_helper.to_array(v).size for v in graph.graph.initializer),
            'bytes':path.stat().st_size,'shape':[1,3,case['size'],case['size']]}

def quantize_cpu(source,destination,case,images,items):
    import numpy as np
    import onnx
    import onnxruntime as ort
    from onnxruntime.quantization import CalibrationDataReader,CalibrationMethod,QuantFormat,QuantType,quantize_static
    from onnxruntime.quantization.calibrate import CalibraterBase
    graph=onnx.load(str(source))
    inits={v.name for v in graph.graph.initializer}
    eligible=[v.name for v in graph.graph.node if v.op_type=='Conv' and v.input[1] in inits]
    if not eligible or len(set(eligible))!=len(eligible) or '' in eligible:
        raise ValueError('Expected named constant-weight Conv nodes')
    class Reader(CalibrationDataReader):
        def __init__(self): self.position,self.stop,self.seen=0,len(items),[]
        def __len__(self): return len(items)
        def set_range(self,start_index,end_index): self.position,self.stop=start_index,end_index
        def get_next(self):
            if self.position>=self.stop: return None
            i=self.position
            self.position+=1
            self.seen.append(items[i]['id'])
            return {graph.graph.input[0].name:preprocess(images[i],case['model'],case['size'])}
    reader=Reader()
    original=CalibraterBase.create_inference_session
    def create(calibrator):
        options=ort.SessionOptions()
        options.intra_op_num_threads=4
        options.inter_op_num_threads=1
        options.graph_optimization_level=ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        calibrator.infer_session=ort.InferenceSession(str(calibrator.augmented_model_path),options,providers=['CPUExecutionProvider'])
    try:
        CalibraterBase.create_inference_session=create
        quantize_static(str(source),str(destination),reader,quant_format=QuantFormat.QDQ,
            op_types_to_quantize=['Conv'],nodes_to_quantize=eligible,per_channel=True,
            activation_type=QuantType.QInt8,weight_type=QuantType.QInt8,
            calibrate_method=CalibrationMethod.MinMax,calibration_providers=['CPUExecutionProvider'],
            extra_options={'ActivationSymmetric':True,'WeightSymmetric':True,'CalibTensorRangeSymmetric':True,
                'CalibStridedMinMax':25,'QuantizeBias':False,'AddQDQPairToWeight':True,
                'QDQOpTypePerChannelSupportToAxis':{'Conv':0}})
    finally:
        CalibraterBase.create_inference_session=original
    if reader.seen != [r['id'] for r in items]:
        raise ValueError('Calibration consumption differs')
    from int8_quantization import audit_qdq
    quantized=onnx.load(str(destination))
    onnx.checker.check_model(quantized)
    audit=audit_qdq(quantized,eligible)
    optimized=destination.with_name('optimized-cpu.onnx')
    ort_session(destination,4,optimized)
    optimized_graph=onnx.load(str(optimized))
    integer_nodes=[{'name':n.name,'op':n.op_type,'domain':n.domain} for n in optimized_graph.graph.node
                   if n.op_type in ('QLinearConv','ConvInteger')]
    if not integer_nodes:
        raise ValueError('No optimized CPU integer convolution evidence; investigate backend before timing')
    return {'graph':str(destination),'calibration_ids':reader.seen,'qdq_audit':audit,
            'optimized_integer_convs':integer_nodes,'bytes':destination.stat().st_size}
