"""Build identical saved ONNX graphs with default and zero auxiliary streams."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from run_baselines import digest, write_json
from run_tensorrt import decode_metadata, validate_export_metadata


def configure(config, trt, mode, precision=32):
    if precision not in (16, 32):
        raise ValueError("Precision must be 16 or 32")
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
    config.clear_flag(trt.BuilderFlag.TF32)
    config.clear_flag(trt.BuilderFlag.FP16)
    if precision == 16:
        config.set_flag(trt.BuilderFlag.FP16)
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    if mode == "single":
        config.max_aux_streams = 0


def build(args):
    import onnx
    import torch
    import tensorrt as trt

    torch.cuda.set_device(0)
    args.output.mkdir(parents=True, exist_ok=False)
    graph = onnx.load(str(args.onnx))
    onnx.checker.check_model(graph)
    metadata = decode_metadata({p.key: p.value for p in graph.metadata_props})
    validate_export_metadata(metadata)
    # Metadata describes this diagnostic build, not a previously saved engine.
    precision = getattr(args, "precision", 32)
    metadata.setdefault("args", {})["quantize"] = precision
    metadata["diagnostic_stream_mode"] = args.mode
    logger = trt.Logger(trt.Logger.INFO)
    trt.init_libnvinfer_plugins(logger, "")
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(args.onnx)):
        raise RuntimeError("\n".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    config = builder.create_builder_config()
    configure(config, trt, args.mode, precision)
    report = {"mode": args.mode, "onnx_sha256": digest(args.onnx),
              "tensorrt": trt.__version__, "gpu": torch.cuda.get_device_name(0),
              "max_aux_streams": config.max_aux_streams, "builder_flags": config.flags,
              "opsets": [{"domain": p.domain, "version": p.version} for p in graph.opset_import],
              "precision": "FP32; FP16 and TF32 flags disabled" if precision == 32 else "FP16 tactics enabled with FP32 fallback; TF32 disabled"}
    write_json(args.output / "build-request.json", report)
    payload = builder.build_serialized_network(network, config)
    if payload is None:
        raise RuntimeError("TensorRT engine build failed")
    header = json.dumps(metadata).encode()
    engine_path = args.output / "yolo26s.engine"
    engine_path.write_bytes(len(header).to_bytes(4, "little", signed=True) + header + bytes(payload))
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(payload)
    if engine is None:
        raise RuntimeError("Built engine cannot deserialize")
    report.update({"actual_aux_streams": engine.num_aux_streams, "engine_sha256": digest(engine_path)})
    report["io"] = [{"name": engine.get_tensor_name(i),
                     "shape": list(engine.get_tensor_shape(engine.get_tensor_name(i))),
                     "dtype": str(engine.get_tensor_dtype(engine.get_tensor_name(i))),
                     "mode": str(engine.get_tensor_mode(engine.get_tensor_name(i)))}
                    for i in range(engine.num_io_tensors)]
    write_json(args.output / "build.json", report)
    (args.output / "inspection.json").write_text(engine.create_engine_inspector().get_engine_information(
        trt.LayerInformationFormat.JSON))
    print(json.dumps(report, indent=2), flush=True)


def stage(command, log, timeout):
    print("START:", log.name, flush=True)
    with log.open("w") as stream:
        try:
            code = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, timeout=timeout).returncode
        except subprocess.TimeoutExpired:
            code = 124
    print("\n".join(log.read_text(errors="replace").splitlines()[-50:]), flush=True)
    print(f"FINISH: {log.name}; exit code {code}", flush=True)
    return code


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--onnx", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--mode", choices=("default", "single"))
    p.add_argument("--precision", type=int, choices=(16, 32), default=32)
    args = p.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Use submit_trt_streams.sh inside Slurm")
    if args.mode:
        build(args)
        return
    args.output.mkdir(parents=True, exist_ok=False)
    # Both builds read one immutable copy; no re-export or graph transformations.
    snapshot = args.output / "source.onnx"
    shutil.copy2(args.onnx, snapshot)
    suite = Path(__file__).resolve().parent
    results = []
    for mode in ("default", "single"):
        destination = args.output / mode
        code = stage([sys.executable, "-u", str(Path(__file__).resolve()),
                      "--root", str(args.root), "--onnx", str(snapshot), "--output", str(destination),
                      "--mode", mode, "--precision", str(args.precision)], args.output / f"build-{mode}.log", 900)
        row = {"mode": mode, "build_exit_code": code}
        if code == 0:
            row["probe_exit_code"] = stage([sys.executable, "-u", str(suite / "probe_tensorrt.py"),
                "--root", str(args.root), "--engine", str(destination / "yolo26s.engine"),
                "--output", str(destination / "probe"), "--mode", "v3"],
                args.output / f"probe-{mode}.log", 180)
        else:
            row["probe_status"] = "blocked by engine build failure"
        results.append(row)
        write_json(args.output / "summary.json", results)
    print(json.dumps(results, indent=2), flush=True)
    print("RESULTS:", args.output, flush=True)
    if any(row["build_exit_code"] or row.get("probe_exit_code", 1) for row in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
