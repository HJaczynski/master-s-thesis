"""Build explicit, inspectable TensorRT 10 engines and run matched controls.

FP32: TF32 disabled. FP16: FP16 tactics enabled, FP32 fallback permitted.
Use nms=True consistently with the existing PyTorch controls.
"""
from __future__ import annotations

import argparse
import ast
import csv
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from run_baselines import digest, write_json

EXPORT_NMS = True


def validate_export_metadata(metadata):
    if "names" not in metadata or not isinstance(metadata.get("args"), dict):
        raise RuntimeError("Missing Ultralytics metadata; cannot safely load exported detector")
    actual = metadata["args"].get("nms")
    if actual is not EXPORT_NMS:
        raise RuntimeError(f"Export NMS mismatch: requested {EXPORT_NMS!r}, got {actual!r}")


def decode_metadata(properties):
    result = {}
    for key, value in properties.items():
        try:
            result[key] = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            result[key] = value
    return result


def export_onnx(root, output):
    import onnx
    import torch
    from ultralytics import YOLO

    assert torch.cuda.is_available()
    for key in ("torch", "torchvision", "ultralytics", "numpy"):
        print(key, importlib.metadata.version(key), flush=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    output.mkdir(parents=True, exist_ok=False)
    source = root / "yolo26s.pt"
    assert source.is_file()
    checkpoint = output / "yolo26s.pt"
    shutil.copy2(source, checkpoint)
    model = YOLO(str(checkpoint))
    path = Path(model.export(
        format="onnx", device=0, imgsz=640, batch=1, dynamic=False,
        simplify=False, opset=18, quantize=32,
        nms=EXPORT_NMS, conf=0.001, iou=0.7, max_det=100,
    ))
    # Use the same explicit simplification step that passed job 1807854.
    from test_trt_simplified import simplify
    simplified_path = output / "simplified.onnx"
    simplify(path, simplified_path)
    path = simplified_path
    graph = onnx.load(str(path))
    onnx.checker.check_model(graph)
    metadata = decode_metadata({item.key: item.value for item in graph.metadata_props})
    validate_export_metadata(metadata)
    metadata["batch"] = 1
    metadata["imgsz"] = [640, 640]
    metadata["task"] = "detect"
    write_json(output / "metadata.json", metadata)
    write_json(output / "export.json", {
        "onnx_path": str(path.resolve()), "onnx_sha256": digest(path),
        "checkpoint_sha256": digest(source),
        "postprocessing": "Export with nms=True; conf=0.001, IoU=0.7, max_det=100",
        "opset": 18, "simplified": True, "shape": [1, 3, 640, 640],
    })


def build_engine(onnx_dir, output, precision):
    """Build the checked simplified graph directly, as verified in job 1807854."""
    from types import SimpleNamespace
    from compare_trt_streams import build

    graph_path = onnx_dir / "simplified.onnx"
    if not graph_path.is_file():
        raise RuntimeError("Simplified ONNX graph is missing")
    build(SimpleNamespace(onnx=graph_path, output=output, mode="default", precision=precision))


def run_stage(command, log_path):
    print("START:", log_path.name, flush=True)
    with log_path.open("w", encoding="utf-8") as stream:
        result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
    print("PASS:" if result.returncode == 0 else "FAIL:", log_path.name, flush=True)
    if result.returncode:
        print(f"Exit code: {result.returncode}; log: {log_path.resolve()}", flush=True)
        print("\n".join(log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-60:]), flush=True)
    return result.returncode == 0


def blocked_stage(log_path, reason):
    log_path.write_text(f"BLOCKED: {reason}\n", encoding="utf-8")
    print(f"BLOCKED: {log_path.name}: {reason}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--environment-lock", required=True, type=Path)
    parser.add_argument("--stage", choices=("suite", "onnx", "build"), default="suite")
    parser.add_argument("--onnx-dir", type=Path)
    parser.add_argument("--precision", type=int, choices=(16, 32))
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Run through submit_tensorrt.sh inside a GPU allocation")
    if args.stage == "onnx":
        export_onnx(args.root, args.output)
        return
    if args.stage == "build":
        build_engine(args.onnx_dir, args.output, args.precision)
        return
    args.output.mkdir(parents=True, exist_ok=False)
    suite_dir = Path(__file__).resolve().parent
    write_json(args.output / "environment.json", {
        "python": sys.version, "executable": sys.executable,
        "lock_sha256": digest(args.environment_lock),
        "runner_sha256": digest(Path(__file__)), "export_nms": EXPORT_NMS,
        "packages": {dist.metadata["Name"]: dist.version for dist in importlib.metadata.distributions()},
    })
    common = [sys.executable, "-u", str(Path(__file__).resolve()), "--root", str(args.root),
              "--environment-lock", str(args.environment_lock)]
    rows = []
    # Re-run controls in this new environment to detect dependency-related changes.
    for precision in (32, 16):
        label = f"pytorch-fp{precision}"
        destination = args.output / label
        passed = run_stage([
            sys.executable, "-u", str(suite_dir / "run_baselines.py"),
            "--root", str(args.root), "--output", str(destination),
            "--environment-lock", str(args.environment_lock), "--precision", str(precision),
        ], args.output / f"{label}.log")
        rows.append(json.loads((destination / "summary.json").read_text()) if passed else
                    {"runtime": "pytorch", "precision": precision, "status": "failed"})
    onnx_dir = args.output / "onnx"
    exported = run_stage(common + ["--stage", "onnx", "--output", str(onnx_dir)],
                         args.output / "export-onnx.log")
    for precision in (32, 16):
        label = f"tensorrt-fp{precision}"
        engine_dir = args.output / f"engine-fp{precision}"
        blocked_reason = None
        if not exported:
            blocked_reason = "ONNX export failed; see export-onnx.log"
            blocked_stage(args.output / f"build-fp{precision}.log", blocked_reason)
        passed = exported and run_stage(common + ["--stage", "build", "--onnx-dir", str(onnx_dir),
                            "--precision", str(precision), "--output", str(engine_dir)],
                            args.output / f"build-fp{precision}.log")
        destination = args.output / label
        if not passed:
            blocked_reason = blocked_reason or f"Engine build failed; see build-fp{precision}.log"
            blocked_stage(args.output / f"{label}.log", blocked_reason)
        if passed:
            passed = run_stage([
                sys.executable, "-u", str(suite_dir / "run_baselines.py"),
                "--root", str(args.root), "--output", str(destination),
                "--environment-lock", str(args.environment_lock), "--runtime", "tensorrt",
                "--precision", str(precision), "--artifact", str(engine_dir / "yolo26s.engine"),
            ], args.output / f"{label}.log")
        rows.append(json.loads((destination / "summary.json").read_text()) if passed else
                    {"runtime": "tensorrt", "precision": precision,
                     "status": "blocked" if blocked_reason else "failed",
                     "reason": blocked_reason or f"Inference failed; see {label}.log"})
        write_json(args.output / "comparison.json", rows)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (args.output / "comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(rows, indent=2), flush=True)
    print("RESULTS:", args.output, flush=True)
    if any(row["status"] != "passed" for row in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
