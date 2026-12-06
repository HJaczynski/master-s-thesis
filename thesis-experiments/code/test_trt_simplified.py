"""Simplify a saved ONNX graph, build once, probe, then conditionally evaluate."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import shutil
import sys

from compare_trt_streams import stage
from run_baselines import digest, write_json
from run_tensorrt import decode_metadata, validate_export_metadata


def simplify(source, destination):
    import onnx
    import onnxslim

    model = onnx.load(str(source))
    onnx.checker.check_model(model)
    validate_export_metadata(decode_metadata({p.key: p.value for p in model.metadata_props}))
    before = Counter(n.op_type for n in model.graph.node)
    metadata = {p.key: p.value for p in model.metadata_props}
    inputs = [p.SerializeToString() for p in model.graph.input]
    outputs = [p.SerializeToString() for p in model.graph.output]
    slimmed = onnxslim.slim(model)
    if slimmed is None:
        raise RuntimeError("OnnxSlim returned no graph")
    if inputs != [p.SerializeToString() for p in slimmed.graph.input] or outputs != [p.SerializeToString() for p in slimmed.graph.output]:
        raise RuntimeError("Simplification changed graph I/O declarations; review before proceeding")
    onnx.helper.set_model_props(slimmed, metadata)
    onnx.checker.check_model(slimmed)
    onnx.save(slimmed, str(destination))
    report = {"source_sha256": digest(source), "simplified_sha256": digest(destination),
              "nodes_before": dict(before), "nodes_after": dict(Counter(n.op_type for n in slimmed.graph.node)),
              "note": "Structural checks only; numerical equivalence has not yet been established"}
    write_json(destination.parent / "simplification.json", report)
    print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--onnx", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--environment-lock", type=Path, required=True)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Use submit_trt_simplified.sh")
    if args.prepare_only:
        simplify(args.onnx, args.output / "simplified.onnx")
        return
    args.output.mkdir(parents=True, exist_ok=False)
    snapshot = args.output / "source.onnx"
    shutil.copy2(args.onnx, snapshot)
    suite = Path(__file__).resolve().parent
    engine = args.output / "engine"
    commands = [
        ("simplify", [sys.executable, "-u", str(Path(__file__).resolve()), "--root", str(args.root),
                      "--onnx", str(snapshot), "--output", str(args.output),
                      "--environment-lock", str(args.environment_lock), "--prepare-only"], 300),
        ("build", [sys.executable, "-u", str(suite / "compare_trt_streams.py"), "--root", str(args.root),
                   "--onnx", str(args.output / "simplified.onnx"), "--output", str(engine), "--mode", "default"], 900),
        ("probe", [sys.executable, "-u", str(suite / "probe_tensorrt.py"), "--root", str(args.root),
                   "--engine", str(engine / "yolo26s.engine"), "--output", str(args.output / "probe")], 420),
        ("evaluate", [sys.executable, "-u", str(suite / "run_baselines.py"), "--root", str(args.root),
                      "--output", str(args.output / "evaluation"), "--environment-lock", str(args.environment_lock),
                      "--runtime", "tensorrt", "--precision", "32", "--artifact", str(engine / "yolo26s.engine")], 600),
    ]
    results, failed = [], False
    for name, command, timeout in commands:
        log = args.output / f"{name}.log"
        if failed:
            log.write_text("BLOCKED by prior stage failure\n")
            results.append({"stage": name, "status": "blocked"})
            print("BLOCKED:", name, flush=True)
        else:
            code = stage(command, log, timeout)
            failed = code != 0
            results.append({"stage": name, "status": "failed" if failed else "passed", "exit_code": code})
        write_json(args.output / "summary.json", results)
    print(json.dumps(results, indent=2), flush=True)
    print("RESULTS:", args.output, flush=True)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
