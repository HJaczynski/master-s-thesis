"""Batched optimised pipeline and CUDA-Graph engine call (gpu-energy-20261026).

BatchPipeline = gpu_pipeline_20261022.fast_pipeline.FastPipeline generalised to a static batch B:
  * the B decoded RGB uint8 images are packed into one pinned host buffer and uploaded with ONE async
    uint8 H2D copy;
  * per image, the same GPU letterbox (fast_pipeline.letterbox_params geometry, bilinear only when
    resizing, rounded, pad 114, /255) is written into slot i of the [B,3,S,S] engine input;
  * one execute_async_v3, one pinned D2H of [B,100,6], and FastPipeline.detections (imported, unchanged)
    per image. A partial final batch leaves unused slots as pure padding; their outputs are discarded.
  * synchronous per batch (no double buffering): throughput is a single-stream deployment loop.
GraphedEngine captures one execute_async_v3 into a torch.cuda.CUDAGraph (thread-local capture mode) and
replays it on the pipeline stream. Imports torch lazily; never use on the Eden login node.
"""
from __future__ import annotations
from pathlib import Path


class BatchPipeline:
    def __init__(self, engine_path, size, categories, batch, max_side=None):
        import numpy as np
        import torch
        from cross_family_device_latency import Engine
        from fast_pipeline import FastPipeline
        self.np, self.torch, self.size, self.batch = np, torch, size, batch
        self.max_side = max_side or FastPipeline.MAX_SIDE
        self.engine = Engine(Path(engine_path), 'yolo11')
        if len(self.engine.inputs) != 1 or len(self.engine.outputs) != 1:
            raise ValueError('Expected one image input and one embedded-NMS output')
        self.input = self.engine.buffers[self.engine.inputs[0]]
        if tuple(self.input.shape) != (batch, 3, size, size):
            raise ValueError(f'TensorRT input shape differs: {tuple(self.input.shape)} != {(batch, 3, size, size)}')
        self.output = self.engine.buffers[self.engine.outputs[0]]
        if tuple(self.output.shape) != (batch, 100, 6):
            raise ValueError(f'Expected [{batch},100,6] output, got {tuple(self.output.shape)}')
        self.stream = torch.cuda.Stream()
        count = batch * self.max_side * self.max_side * 3
        self.host_flat = torch.empty(count, dtype=torch.uint8).pin_memory()
        self.device_flat = torch.empty(count, dtype=torch.uint8, device='cuda:0')
        self.host_out = torch.empty(tuple(self.output.shape), dtype=self.output.dtype).pin_memory()
        self.categories = np.asarray(categories)
        self.pad = 114.0 / 255.0
        self.layout = []

    def upload(self, images):
        if not 1 <= len(images) <= self.batch:
            raise ValueError('Image count must be 1..batch')
        offset, layout = 0, []
        host = self.host_flat.numpy()
        for image in images:
            array = self.np.asarray(image)
            if array.dtype != self.np.uint8 or array.ndim != 3 or array.shape[2] != 3:
                raise ValueError('Expected decoded RGB uint8 image')
            height, width = array.shape[:2]
            if height > self.max_side or width > self.max_side:
                raise ValueError('Image exceeds pinned buffer')
            n = height * width * 3
            host[offset:offset + n].reshape(height, width, 3)[...] = array
            layout.append((offset, height, width))
            offset += n
        self.layout = layout
        return layout

    def preprocess_gpu(self):
        from fast_pipeline import letterbox_params
        torch = self.torch
        total = sum(h * w * 3 for _, h, w in self.layout)
        resized = []
        with torch.cuda.stream(self.stream):
            self.device_flat[:total].copy_(self.host_flat[:total], non_blocking=True)
            self.input.fill_(self.pad)
            for slot, (offset, height, width) in enumerate(self.layout):
                r, new_w, new_h, top, left = letterbox_params(height, width, self.size)
                x = self.device_flat[offset:offset + height * width * 3].view(height, width, 3)
                x = x.permute(2, 0, 1).unsqueeze(0).float()
                if (new_h, new_w) != (height, width):
                    x = torch.nn.functional.interpolate(x, size=(new_h, new_w), mode='bilinear',
                                                        align_corners=False, antialias=False).round_().clamp_(0, 255)
                self.input[slot:slot + 1, :, top:top + new_h, left:left + new_w].copy_(x / 255.)
                resized.append((new_h, new_w) != (height, width))
        return resized

    def infer(self):
        self.engine.execute(self.stream)

    def download(self):
        with self.torch.cuda.stream(self.stream):
            self.host_out.copy_(self.output, non_blocking=True)
        self.stream.synchronize()
        return self.host_out.numpy()

    def __call__(self, images):
        from fast_pipeline import FastPipeline
        self.upload(images)
        self.preprocess_gpu()
        self.infer()
        out = self.download()
        # FastPipeline.detections only uses np/size/categories from `self`: reuse it unchanged per slot.
        return [FastPipeline.detections(self, out[slot:slot + 1], width, height)
                for slot, (_, height, width) in enumerate(self.layout)]

    def input_numpy(self):
        self.stream.synchronize()
        return self.input.float().cpu().numpy()


class GraphedEngine:
    """One captured execute_async_v3; `execute(stream)` replays it on `stream` (drop-in for Engine.execute)."""

    def __init__(self, engine, stream):
        import torch
        self.torch, self.engine = torch, engine
        engine.execute(stream)  # TensorRT requires one enqueue before capture (deferred allocations)
        stream.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream, capture_error_mode='thread_local'):
            engine.execute(stream)
        stream.synchronize()
        self.inputs, self.outputs, self.buffers = engine.inputs, engine.outputs, engine.buffers

    def execute(self, stream):
        with self.torch.cuda.stream(stream):
            self.graph.replay()
