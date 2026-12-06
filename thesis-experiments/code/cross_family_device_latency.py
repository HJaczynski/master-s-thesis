"""Compare FP16/INT8 TensorRT execution with inputs and outputs on the GPU."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import traceback

from run_baselines import digest, write_json


class Engine:
    def __init__(self, path, family):
        import numpy as np
        import tensorrt as trt
        import torch

        raw = path.read_bytes()
        if family == "yolo11":
            header_size = int.from_bytes(raw[:4], "little", signed=True)
            if not 0 < header_size < len(raw) - 4:
                raise ValueError("YOLO11 engine metadata header is invalid")
            json.loads(raw[4:4 + header_size])
            raw = raw[4 + header_size:]
        logger = trt.Logger(trt.Logger.WARNING)
        trt.init_libnvinfer_plugins(logger, "")
        self.runtime = trt.Runtime(logger)
        self.engine = self.runtime.deserialize_cuda_engine(raw)
        if self.engine is None:
            raise RuntimeError(f"Cannot deserialize {path}")
        self.context = self.engine.create_execution_context()
        if self.context is None:
            raise RuntimeError(f"Cannot create TensorRT context for {path}")
        self.buffers = {}
        self.inputs = []
        self.outputs = []
        for index in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(index)
            mode = self.engine.get_tensor_mode(name)
            if mode == trt.TensorIOMode.INPUT:
                shape = tuple(self.engine.get_tensor_shape(name))
                if any(d <= 0 for d in shape):
                    raise ValueError(f"Expected static batch-one input {name}: {shape}")
                if not self.context.set_input_shape(name, shape):
                    raise RuntimeError(f"Cannot set shape for {name}")
                self.inputs.append(name)
            else:
                self.outputs.append(name)
        for index in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(index)
            shape = tuple(self.context.get_tensor_shape(name))
            if any(d <= 0 for d in shape):
                raise ValueError(f"Unresolved engine tensor {name}: {shape}")
            if self.engine.get_tensor_location(name) != trt.TensorLocation.DEVICE:
                raise ValueError(f"Expected device tensor: {name}")
            dtype = torch.from_numpy(np.empty((), dtype=trt.nptype(self.engine.get_tensor_dtype(name)))).dtype
            value = torch.empty(shape, dtype=dtype, device="cuda:0")
            if not self.context.set_tensor_address(name, value.data_ptr()):
                raise RuntimeError(f"Cannot bind TensorRT tensor {name}")
            self.buffers[name] = value
        if family == "yolo11" and len(self.inputs) != 1:
            raise ValueError("YOLO11 engine must have one image input")
        if family == "rtdetr" and set(self.inputs) != {"images", "orig_target_sizes"}:
            raise ValueError(f"Unexpected RT-DETR inputs: {self.inputs}")

    def load(self, tensor, size):
        import torch

        source = {"images": tensor, "orig_target_sizes": size}
        for name in self.inputs:
            value = self.buffers[name]
            if tuple(value.shape) != tuple(source[name].shape):
                raise ValueError(f"Input shape mismatch for {name}")
            value.copy_(torch.as_tensor(source[name], device="cuda:0", dtype=value.dtype))

    def execute(self, stream):
        if not self.context.execute_async_v3(stream.cuda_stream):
            raise RuntimeError("TensorRT execution failed")


def load_images(args, items):
    import numpy as np

    prepared = []
    if args.family == "rtdetr":
        from PIL import Image
        import torchvision.transforms as T

        transform = T.Compose([T.Resize((640, 640)), T.ToTensor()])
        for item in items:
            with Image.open(args.images / item["file_name"]) as image:
                if image.size != (item["width"], item["height"]):
                    raise ValueError("RT-DETR image dimensions differ from manifest")
                prepared.append((transform(image.convert("RGB"))[None].numpy(),
                                 np.array([[image.width, image.height]], dtype=np.int64)))
    else:
        import cv2
        from int8_quantization import preprocess

        cv2.setNumThreads(1)
        for item in items:
            image = cv2.imread(str(args.images / item["file_name"]))
            if image is None or image.shape[:2] != (item["height"], item["width"]):
                raise ValueError("YOLO11 image dimensions differ from manifest")
            prepared.append((preprocess(image), None))
    return prepared


def run(args):
    if not os.getenv("SLURM_JOB_ID"):
        raise RuntimeError("Run inside a Slurm GPU allocation")
    args.output.mkdir(parents=True, exist_ok=False)
    summary = {"status": "running", "family": args.family,
               "scope": "TensorRT device execution only; real dev images, batch one, CUDA events; excludes preprocessing, H2D and D2H",
               "script_sha256": digest(__file__), "manifest_sha256": digest(args.manifest),
               "fp16_engine_sha256": digest(args.fp16_engine),
               "int8_engine_sha256": digest(args.int8_engine),
               "repeats": args.repeats, "warmup_per_engine": args.warmup}
    write_json(args.output / "summary.json", summary)
    try:
        import numpy as np
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")
        torch.set_num_threads(int(os.getenv("SLURM_CPUS_PER_TASK", "4")))
        manifest = json.loads(args.manifest.read_text())
        if (manifest.get("source"), manifest.get("split")) != ("train2017", "development"):
            raise ValueError("Expected train2017 development manifest")
        items = manifest["images"][:args.count]
        if len(items) != args.count or len({item["id"] for item in items}) != args.count:
            raise ValueError("Development count/uniqueness mismatch")
        data = load_images(args, items)
        engines = {"fp16": Engine(args.fp16_engine, args.family),
                   "int8": Engine(args.int8_engine, args.family)}
        for label, engine in engines.items():
            if len(engine.outputs) == 0:
                raise ValueError(f"No output tensors for {label}")
        stream = torch.cuda.Stream()
        torch.cuda.set_stream(stream)
        for label, engine in engines.items():
            for index in range(args.warmup):
                engine.load(*data[index % len(data)])
                engine.execute(stream)
            stream.synchronize()
            for name in engine.outputs:
                if not torch.isfinite(engine.buffers[name].float()).all().item():
                    raise ValueError(f"Non-finite {label} output {name}")
        rows = []
        for repeat in range(args.repeats):
            for index, (item, (tensor, size)) in enumerate(zip(items, data)):
                for engine in engines.values():
                    engine.load(tensor, size)
                stream.synchronize()
                order = ("fp16", "int8") if (repeat + index) % 2 == 0 else ("int8", "fp16")
                for position, label in enumerate(order):
                    start = torch.cuda.Event(enable_timing=True)
                    end = torch.cuda.Event(enable_timing=True)
                    start.record(stream)
                    engines[label].execute(stream)
                    end.record(stream)
                    end.synchronize()
                    rows.append({"repeat": repeat, "image_id": item["id"],
                                 "order_position": position, "precision": label,
                                 "milliseconds": start.elapsed_time(end)})
            print(f"Device repeat {repeat + 1}/{args.repeats}", flush=True)
        write_json(args.output / "timings.json", rows)
        per_image = {label: np.array([
            np.median([row["milliseconds"] for row in rows
                       if row["precision"] == label and row["image_id"] == item["id"]])
            for item in items]) for label in ("fp16", "int8")}
        rng = np.random.default_rng(20260925)
        speedups = []
        for _ in range(2000):
            sample = rng.integers(0, len(items), len(items))
            speedups.append(float(np.median(per_image["fp16"][sample]) /
                                  np.median(per_image["int8"][sample])))
        summary.update({"status": "passed", "gpu": torch.cuda.get_device_name(0),
                        "cuda_stream": "dedicated non-default stream",
                        "image_count": len(items),
                        "fp16_median_ms": float(np.median(per_image["fp16"])),
                        "int8_median_ms": float(np.median(per_image["int8"])),
                        "median_speedup_fp16_over_int8": float(np.median(per_image["fp16"]) /
                                                              np.median(per_image["int8"])),
                        "paired_bootstrap_speedup_95pct": [float(x) for x in np.percentile(speedups, [2.5, 97.5])],
                        "bootstrap_unit": "image-level medians from one GPU run; not run-to-run variation"})
    except Exception as exc:
        summary.update({"status": "failed", "error": str(exc)})
        traceback.print_exc()
        raise
    finally:
        write_json(args.output / "summary.json", summary)
        print("RESULTS:", args.output, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--family", choices=("rtdetr", "yolo11"), required=True)
    p.add_argument("--fp16-engine", type=Path, required=True)
    p.add_argument("--int8-engine", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--images", type=Path, required=True)
    p.add_argument("--count", type=int, default=128)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.count < 2 or a.repeats < 2 or a.warmup < 1:
        p.error("Expected at least two images/repeats and one warmup")
    run(a)
