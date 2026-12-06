"""Optimised batch-one GPU pipeline for embedded-NMS YOLO TensorRT engines.

Differences from the frozen reference pipeline (small_detectors_20261018.models.Predictor):
  * decoded RGB uint8 is copied once into a contiguous pinned host buffer and uploaded
    asynchronously as uint8 (1.23 MB at 640) instead of a pageable FP32 tensor (4.92 MB);
  * letterbox (Ultralytics 8.4.152 semantics: bilinear resize only when needed, rounded to
    integers like cv2 uint8 output, centred padding value 114) and /255 run on the GPU and
    write straight into the engine input buffer;
  * the [1, N, 6] output is copied into pinned memory and converted with a vectorised
    equivalent of models.prediction_rows; `rows()` additionally builds COCO dicts.
Imports torch/numpy lazily; never use on the Eden login node.
"""
from __future__ import annotations
from pathlib import Path


def letterbox_params(height, width, size):
    """Ultralytics LetterBox(auto=False, scale_fill=False, scaleup=True, center=True) geometry."""
    r = min(size / height, size / width)
    new_w, new_h = round(width * r), round(height * r)
    dw, dh = (size - new_w) / 2, (size - new_h) / 2
    return r, new_w, new_h, round(dh - 0.1), round(dw - 0.1)


class FastPipeline:
    MAX_SIDE = 2048

    def __init__(self, engine_path, size, categories):
        import numpy as np
        import torch
        from cross_family_device_latency import Engine
        self.np, self.torch, self.size = np, torch, size
        self.engine = Engine(Path(engine_path), 'yolo11')  # container format only; holds Ultralytics metadata header
        if len(self.engine.inputs) != 1 or len(self.engine.outputs) != 1:
            raise ValueError('Expected one image input and one embedded-NMS output')
        self.input = self.engine.buffers[self.engine.inputs[0]]
        if tuple(self.input.shape) != (1, 3, size, size):
            raise ValueError(f'TensorRT input shape differs: {tuple(self.input.shape)}')
        self.output = self.engine.buffers[self.engine.outputs[0]]
        if self.output.ndim != 3 or self.output.shape[0] != 1 or self.output.shape[2] != 6:
            raise ValueError(f'Expected [1,N,6] output, got {tuple(self.output.shape)}')
        self.stream = torch.cuda.Stream()
        count = self.MAX_SIDE * self.MAX_SIDE * 3
        self.host_flat = torch.empty(count, dtype=torch.uint8).pin_memory()
        self.device_flat = torch.empty(count, dtype=torch.uint8, device='cuda:0')
        self.host_out = torch.empty(tuple(self.output.shape), dtype=self.output.dtype).pin_memory()
        self.categories = np.asarray(categories)
        self.pad = 114.0 / 255.0
        self.geometry = None

    # ---- stages -------------------------------------------------------------
    def upload(self, image):
        """CPU stage: PIL RGB -> contiguous pinned uint8 buffer. Returns (height, width)."""
        array = self.np.asarray(image)
        if array.dtype != self.np.uint8 or array.ndim != 3 or array.shape[2] != 3:
            raise ValueError('Expected decoded RGB uint8 image')
        height, width = array.shape[:2]
        if height > self.MAX_SIDE or width > self.MAX_SIDE:
            raise ValueError('Image exceeds pinned buffer')
        self.host_flat[:height * width * 3].numpy().reshape(height, width, 3)[...] = array
        return height, width

    def preprocess_gpu(self, height, width):
        """Enqueue H2D copy, letterbox and normalisation on the pipeline stream (no host sync)."""
        torch = self.torch
        r, new_w, new_h, top, left = letterbox_params(height, width, self.size)
        n = height * width * 3
        with torch.cuda.stream(self.stream):
            device = self.device_flat[:n].view(height, width, 3)
            device.copy_(self.host_flat[:n].view(height, width, 3), non_blocking=True)
            x = device.permute(2, 0, 1).unsqueeze(0).float()
            if (new_h, new_w) != (height, width):
                x = torch.nn.functional.interpolate(x, size=(new_h, new_w), mode='bilinear',
                                                    align_corners=False, antialias=False).round_().clamp_(0, 255)
            self.input.fill_(self.pad)
            self.input[:, :, top:top + new_h, left:left + new_w].copy_(x / 255.)
        self.geometry = (height, width, new_h, new_w, top, left)
        return (new_h, new_w) != (height, width)

    def infer(self):
        self.engine.execute(self.stream)

    def download(self):
        with self.torch.cuda.stream(self.stream):
            self.host_out.copy_(self.output, non_blocking=True)
        self.stream.synchronize()
        return self.host_out.numpy()

    def detections(self, outputs, width, height):
        """Vectorised models.prediction_rows (YOLO branch); returns arrays in COCO xywh."""
        np, size = self.np, self.size
        value = np.asarray(outputs)
        boxes = value[0, :, :4].astype(np.float32, copy=True)
        scores, labels = value[0, :, 4], value[0, :, 5]
        gain = min(size / width, size / height)
        px = round((size - round(width * gain)) / 2 - .1)
        py = round((size - round(height * gain)) / 2 - .1)
        boxes[:, [0, 2]] = (boxes[:, [0, 2]] - px) / gain
        boxes[:, [1, 3]] = (boxes[:, [1, 3]] - py) / gain
        if not (np.isfinite(boxes).all() and np.isfinite(scores).all() and np.isfinite(labels).all()):
            raise ValueError('Nonfinite detections')
        if np.any(scores < 0) or np.any(scores > 1) or np.any(labels != labels.astype(int)):
            raise ValueError('Invalid scores/classes')
        order = np.argsort(-scores, kind='stable')
        boxes, scores, labels = boxes[order].astype(np.float64), scores[order], labels[order]
        keep = scores >= .001
        if np.any((labels[keep] < 0) | (labels[keep] >= 80)):
            raise ValueError('Invalid contiguous YOLO label')
        x1, x2 = np.clip(boxes[:, 0], 0., width), np.clip(boxes[:, 2], 0., width)
        y1, y2 = np.clip(boxes[:, 1], 0., height), np.clip(boxes[:, 3], 0., height)
        index = np.flatnonzero(keep & (x2 > x1) & (y2 > y1))[:100]
        return {'xywh': np.stack([x1[index], y1[index], x2[index] - x1[index], y2[index] - y1[index]], axis=1),
                'score': scores[index].astype(np.float64), 'category': self.categories[labels[index].astype(int)]}

    @staticmethod
    def rows(detections, image_id):
        return [dict(image_id=image_id, category_id=int(c), bbox=[float(v) for v in b], score=float(s))
                for b, s, c in zip(detections['xywh'], detections['score'], detections['category'])]

    # ---- full call ------------------------------------------------------------
    def __call__(self, image):
        height, width = self.upload(image)
        self.preprocess_gpu(height, width)
        self.infer()
        return self.detections(self.download(), width, height)

    def input_numpy(self):
        self.stream.synchronize()
        return self.input.float().cpu().numpy()
