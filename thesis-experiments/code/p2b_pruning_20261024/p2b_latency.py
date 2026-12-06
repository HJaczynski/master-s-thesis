"""Quick pre-recovery latency estimate (design 4.3, gate D4): ONNX -> OpenVINO IR -> CPU, explicit precision hint.

Reuses cpu_runtimes_20261021/ov_backend.py (convert, compile_cpu with read-back of the compiled precision/threads,
Runner) and small_detectors_20261018/models.py (preprocess, prediction_rows) by import. All variants of one network
are compiled in ONE process and timed in `rounds` rounds with a seeded shuffled order, end to end (preprocess ->
infer -> COCO rows) on the first `images` holdout500 images (development1000 is not touched before selection).
This is an estimate for the gate; the reportable CPU numbers come from p2_eval_cpu_20261024 on stud-3.
"""
from __future__ import annotations
import os
from pathlib import Path
import random
import statistics
import time


def pin_threads(threads):
    if hasattr(os, 'sched_getaffinity'):
        cpus = sorted(os.sched_getaffinity(0))
        if len(cpus) < threads:
            raise ValueError('Insufficient CPU affinity for the latency estimate')
        os.sched_setaffinity(0, cpus[:threads])
        return cpus[:threads]
    return None


def measure(variants, model_name, size, images, ids, categories, threads, hint, rounds, warmup, seed, work):
    """variants: {name: onnx path}. Returns per-variant medians and IR/compile evidence."""
    import ov_backend
    from models import preprocess, prediction_rows
    work = Path(work)
    runners, evidence = {}, {}
    for name, onnx in variants.items():
        xml = work / f'{name}.xml'
        evidence[name] = {'convert': ov_backend.convert(onnx, xml)}
        runner = ov_backend.Runner(xml, threads, hint)
        runners[name] = runner
        evidence[name]['compiled'] = runner.evidence['compiled']
        evidence[name]['runtime'] = runner.evidence['runtime']
    tensors = [preprocess(im, model_name, size) for im in images]
    for name, runner in runners.items():
        for t in tensors[:warmup]:
            runner(t)
    clock = time.perf_counter_ns
    per = {name: [] for name in variants}
    net = {name: [] for name in variants}
    order_log = []
    for r in range(rounds):
        order = list(variants)
        random.Random(seed + r).shuffle(order)
        order_log.append(order)
        for name in order:
            runner = runners[name]
            times, nets = [], []
            for image, image_id in zip(images, ids):
                t0 = clock()
                tensor = preprocess(image, model_name, size)
                t1 = clock()
                out = runner(tensor)
                t2 = clock()
                prediction_rows(out, model_name, size, image, image_id, categories)
                t3 = clock()
                times.append((t3 - t0) / 1e6)
                nets.append((t2 - t1) / 1e6)
            per[name].append(statistics.median(times))
            net[name].append(statistics.median(nets))
    return {name: {'median_ms': statistics.median(per[name]), 'round_medians_ms': per[name],
                   'median_network_ms': statistics.median(net[name]), 'evidence': evidence[name]}
            for name in variants}, order_log
