"""COCO baseline runner. Execute only inside a Slurm GPU allocation.

Each precision runs in a fresh process to avoid predictor/allocator state leakage.
No package installation, dataset downloads, or training is performed here.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def validate_selection(selected, available):
    ids = [item["id"] for item in selected]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("Selection must contain unique image IDs and cannot be empty")
    for item in selected:
        if item["id"] not in available:
            raise ValueError(f"Unknown validation image: {item['id']}")
        if available[item["id"]]["file_name"] != item["file_name"]:
            raise ValueError("Manifest image filename disagrees with annotations")
    return ids


def capabilities(output):
    report = {"python": sys.version, "host": platform.node(), "packages": {}}
    for name in ("torch", "torchvision", "ultralytics", "numpy", "onnx",
                 "onnxslim", "tensorrt", "nvidia-modelopt", "rfdetr", "torch-pruning"):
        try:
            report["packages"][name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            report["packages"][name] = None
    from ultralytics.cfg import DEFAULT_CFG_DICT
    report["ultralytics_options"] = {
        key: DEFAULT_CFG_DICT.get(key) for key in
        ("quantize", "half", "distill_model", "dis", "nms")
    }
    report["ultralytics_option_presence"] = {
        key: key in DEFAULT_CFG_DICT for key in report["ultralytics_options"]
    }
    try:
        result = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=30)
        report["nvidia_smi"] = result.stdout + result.stderr
    except (OSError, subprocess.TimeoutExpired) as exc:
        report["nvidia_smi"] = str(exc)
    write_json(output / "capabilities.json", report)


def evaluate(args):
    import cv2
    import numpy as np
    import torch
    import ultralytics
    from ultralytics import YOLO
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    root = Path(args.root)
    dataset = root / "data/coco-mini"
    manifest = Path(args.manifest) if getattr(args, "manifest", None) else dataset / "selected-images.json"
    annotation = Path(args.annotations) if getattr(args, "annotations", None) else dataset / "instances_val2017.json"
    images_dir = Path(args.images_dir) if getattr(args, "images_dir", None) else dataset / "images"
    weights = Path(args.artifact) if args.artifact else root / "yolo26s.pt"
    assert weights.is_file(), "Model weights missing; no automatic download permitted"
    assert torch.cuda.is_available(), "CUDA unavailable"
    assert torch.cuda.device_count() == 1, "Expected exactly one allocated GPU"
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    cv2.setNumThreads(1)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False

    coco = COCO(str(annotation))
    selected = json.loads(manifest.read_text())
    if isinstance(selected, dict):
        if selected.get("split") != "development" or selected.get("source") != "train2017":
            raise ValueError("Custom evaluation requires a train2017 development manifest")
        selected = selected["images"]
    ids = validate_selection(selected, coco.imgs)
    expected_count = getattr(args, "expected_count", 100)
    if len(ids) != expected_count:
        raise ValueError(f"Expected {expected_count} evaluation images, found {len(ids)}")
    model = YOLO(str(weights), task="detect")
    cats = sorted(coco.loadCats(coco.getCatIds()), key=lambda c: c["id"])
    assert [model.names[i] for i in range(len(cats))] == [c["name"] for c in cats]
    images = []
    for item in selected:
        image = cv2.imread(str(images_dir / item["file_name"]))
        assert image is not None, item["file_name"]
        assert image.shape[:2] == (item["height"], item["width"])
        images.append(image)

    settings = dict(device=0, imgsz=640, rect=False, quantize=32 if args.precision in (4, 8) else args.precision,
                    nms=getattr(args, "nms_mode", "embedded") == "embedded",
                    conf=0.001, iou=0.7, max_det=100,
                    verbose=False, save=False)
    attention_calibration = getattr(args, "attention_fp4_calibration", None)
    if attention_calibration:
        from probe_nvfp4_detector_ste import install_adapter
        calibration = json.loads(Path(attention_calibration).read_text())
        # Ultralytics creates a fused AutoBackend on first predict. Patch that
        # backend, not the original checkpoint object held by YOLO.model.
        model.predict(images[0], **settings)
        mapping = install_adapter(model.predictor.model.model, calibration)
        if set(mapping) != {"10", "22"}:
            raise ValueError("Expected two mapped attention modules")
    metadata = {
        "model": getattr(args, "model_name", "yolo26s"), "runtime": args.runtime, "requested_precision": args.precision,
        "settings": settings, "batch_size": 1, "tf32": False,
        "host": platform.node(), "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__, "ultralytics": ultralytics.__version__,
        "cuda_runtime": torch.version.cuda,
        "weights_sha256": digest(weights), "uv_lock_sha256": digest(args.environment_lock or root / "uv.lock"),
        "manifest_sha256": digest(manifest), "annotations_sha256": digest(annotation),
        "runner_sha256": digest(__file__), "image_ids": ids,
        "latency_scope": "synchronized predict call on decoded images; includes preprocessing, transfers, model and postprocessing; excludes disk IO, decoding, JSON conversion",
        "warmup": 20, "rewarmup": 10, "timing_passes": 3,
    }
    if attention_calibration:
        metadata["attention_fake_fp4"] = True
        metadata["attention_calibration_sha256"] = digest(attention_calibration)
    write_json(output / "metadata.json", metadata)
    label = "FP4 attention / FP32 remainder" if args.precision == 4 else ("INT8" if args.precision == 8 else f"FP{args.precision}")
    print(f"Starting {label}: {len(images)} images", flush=True)
    for i in range(20):
        result = model.predict(images[i % len(images)], **settings)[0]
    torch.cuda.synchronize()
    backend = model.predictor.model
    assert torch.device(backend.device).type == "cuda"
    assert result.boxes.data.is_cuda

    # Check the actual input to the active backend, not the outer YOLO wrapper.
    original_forward = backend.forward
    observed = []
    def capture_forward(image, *positional, **keywords):
        observed.append({"dtype": str(image.dtype), "shape": list(image.shape),
                         "device": str(image.device)})
        return original_forward(image, *positional, **keywords)
    backend.forward = capture_forward
    try:
        model.predict(images[0], **settings)
    finally:
        backend.forward = original_forward
    # Engine I/O types are fixed at build time, independent of internal precision.
    expected = "torch.float16" if (backend.fp16 if args.runtime == "tensorrt" else args.precision == 16) else "torch.float32"
    assert observed and all(x["dtype"] == expected for x in observed), observed
    assert all(x["shape"] == [1, 3, 640, 640] for x in observed), observed
    metadata["observed_backend_inputs"] = observed
    if args.runtime == "tensorrt":
        import tensorrt as trt
        metadata["tensorrt"] = trt.__version__
        metadata["precision_note"] = "Requested engine build mode; actual layer formats recorded in engine inspection. Input dtype alone does not prove internal precision."
    write_json(output / "metadata.json", metadata)

    predictions = []
    for index, (item, image) in enumerate(zip(selected, images), 1):
        result = model.predict(image, **settings)[0]
        assert torch.isfinite(result.boxes.data).all().item()
        rows = result.boxes.data.cpu().tolist()
        if len(rows) and any(not (0 <= int(row[5]) < len(cats)) for row in rows):
            raise RuntimeError(f"Invalid class IDs from backend: {rows[:2]}")
        for x1, y1, x2, y2, score, cls in rows:
            predictions.append({"image_id": item["id"], "category_id": cats[int(cls)]["id"],
                                "bbox": [x1, y1, x2-x1, y2-y1], "score": score})
        if index % 20 == 0:
            print(f"Accuracy: {index}/{len(images)}", flush=True)
    assert predictions, "No detections; refusing to report an empty evaluation as successful"
    write_json(output / "predictions.json", predictions)
    evaluator = COCOeval(coco, coco.loadRes(predictions), "bbox")
    evaluator.params.imgIds = ids
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    metric_names = ("AP", "AP50", "AP75", "APsmall", "APmedium", "APlarge",
                    "AR1", "AR10", "AR100", "ARsmall", "ARmedium", "ARlarge")
    accuracy = dict(zip(metric_names, map(float, evaluator.stats)))
    write_json(output / "accuracy.json", accuracy)

    del result
    for image in images[:10]:
        model.predict(image, **settings)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    samples = []
    for repeat in range(3):
        for item, image in zip(selected, images):
            torch.cuda.synchronize()
            start = time.perf_counter()
            result = model.predict(image, **settings)[0]
            torch.cuda.synchronize()
            samples.append({"pass": repeat, "image_id": item["id"],
                            "milliseconds": (time.perf_counter() - start) * 1000})
            del result
    values = [sample["milliseconds"] for sample in samples]
    write_json(output / "latency.json", samples)
    summary = {
        "status": "passed", "runtime": args.runtime, "precision": args.precision, **accuracy,
        "precision_scope": ("PyTorch fake FP4 attention / FP32 remainder; not native TensorRT"
                            if attention_calibration else
                            "FP4 attention / FP32 remainder" if args.precision == 4 else
                            "See engine inspection for actual layer precision"),
        "latency_median_ms": float(np.median(values)),
        "latency_p95_ms": float(np.percentile(values, 95)),
        "latency_iqr_ms": float(np.percentile(values, 75) - np.percentile(values, 25)),
        "peak_torch_allocated_MiB": torch.cuda.max_memory_allocated() / 2**20,
        "peak_torch_reserved_MiB": torch.cuda.max_memory_reserved() / 2**20,
        "checkpoint_bytes": weights.stat().st_size,
        "memory_scope": "PyTorch allocator only; excludes TensorRT-owned allocations",
    }
    write_json(output / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--precision", type=int, choices=(4, 8, 16, 32))
    parser.add_argument("--runtime", choices=("pytorch", "tensorrt"), default="pytorch")
    parser.add_argument("--artifact")
    parser.add_argument("--model-name", default="yolo26s")
    parser.add_argument("--nms-mode", choices=("embedded", "free"), default="embedded")
    parser.add_argument("--environment-lock")
    parser.add_argument("--manifest")
    parser.add_argument("--annotations")
    parser.add_argument("--images-dir")
    parser.add_argument("--expected-count", type=int, default=100)
    parser.add_argument("--attention-fp4-calibration")
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Submit via Slurm; do not run on the login node")
    if args.precision in (4, 8) and (args.runtime != "tensorrt" or not args.artifact):
        parser.error("INT8 evaluation requires a prebuilt TensorRT artifact")
    if args.attention_fp4_calibration and (args.runtime != "pytorch" or args.precision != 32):
        parser.error("Attention fake-FP4 evaluation requires PyTorch FP32 mode")
    if any((args.manifest, args.annotations, args.images_dir)) and not all((args.manifest, args.annotations, args.images_dir)):
        parser.error("Custom data requires --manifest, --annotations and --images-dir together")
    if args.precision:
        evaluate(args)
        return
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Submit via Slurm; do not run on the login node")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    capabilities(output)
    summaries = []
    failed = False
    for precision in (32, 16):
        destination = output / f"pytorch-fp{precision}"
        with (output / f"fp{precision}.log").open("w", encoding="utf-8") as log:
            process = subprocess.run([
                sys.executable, "-u", str(Path(__file__).resolve()),
                "--root", args.root, "--output", str(destination),
                "--precision", str(precision),
            ], stdout=log, stderr=subprocess.STDOUT)
        if process.returncode:
            failed = True
            print(f"FP{precision} FAILED; see {output / f'fp{precision}.log'}", flush=True)
            summaries.append({"precision": precision, "status": "failed"})
        else:
            summary = json.loads((destination / "summary.json").read_text())
            summaries.append(summary)
            print(json.dumps(summary, indent=2), flush=True)
    write_json(output / "comparison.json", summaries)
    fields = list(dict.fromkeys(key for row in summaries for key in row))
    with (output / "comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summaries)
    print("Results:", output.resolve(), flush=True)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
