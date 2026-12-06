"""final-timing-20261104: one consistent timing run of the frozen 49-arm COCO shortlist.
CPU part: exclusive stud-1 (job_cpu.sh); GPU part: one shared RTX PRO 6000 on stud-2/3 (job_gpu.sh). The original
exclusive stud-3 plan (job.sh, Slurm 1937887) was cancelled before it started (queue starvation; user decision 2026-11-04).

CPU (45 OpenVINO arms, threads 4 and 1): the cpu-deploy-v2 / cpu_study.stage_timing measurement, unchanged:
  20 warm-up images, then 3 passes over the first 128 development1000 images timed end-to-end
  (prepare -> infer -> prediction rows; image decode excluded), network = the infer call, then 20 warm-up + 3 passes of
  direct infer on prepared tensors. 5 rounds; the (arm, threads) order of every round is shuffled with
  random.Random(SEED + round); every stage is a fresh process pinned to the CPU v2 cores ([0,2,4,6] / [0]).
  ISA-capped arms: ONEDNN_MAX_CPU_ISA = OV_CPU_MAX_ISA = mode, execution-graph gate (deploy_ov.isa_gate vs an
  unrestricted compile of the same IR at the same thread count, stage 'probe') before timing and
  deploy_ov.primitive_tokens_ok on the timed model after timing.
GPU (4 TensorRT FP16 engines): gpu_pipeline_20261022.stage_timing('optimized'), i.e. the gpu-energy batch-1
  FastPipeline end-to-end, COCO-rows end-to-end, instrumented stages and engine-only (CUDA events) timing, called on the
  frozen gpu-energy case roots (read-only prerequisites); 5 shuffled rounds, fresh process each, pinned to the
  gpu-energy cores [0,2,...,14].
The measurement code is imported from the frozen runtimes; only the CPU loop is reproduced here (cpu_study.stage_timing
needs per-study accuracy receipts that P3/QAT arms do not have) and it is line-for-line the same loop.
Statistic (P1a): per stage the median over 384 samples; per arm the median of the 5 round medians; spread =
(max - min) / median of the round medians.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import json
import os
from pathlib import Path
import random
import re
import statistics
import subprocess
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent  # <study root>/runtime/final_timing_20261104
H = Path('/home2/faculty/hjaczynski')
CPU_RUNTIME = H / 'p3-pipeline-cpu-20261029' / 'runtime'
GPU_RUNTIME = H / 'gpu-energy-20261026' / 'runtime'
GPU_SETTINGS = H / 'gpu-energy-20261026' / 'settings.json'
DATA = Path('/mnt/evafs/faculty/home/hjaczynski/coco-sustained-20261002')
P3_PROTOCOL = CPU_RUNTIME / 'p3_pipeline_cpu_20261029' / 'protocol.json'
V2_PROTOCOL = CPU_RUNTIME / 'cpu_deploy_v2_20261026' / 'protocol.json'
CAP_VARS = ('ONEDNN_MAX_CPU_ISA', 'OV_CPU_MAX_ISA', 'DNNL_MAX_CPU_ISA')
SEED = 20261104
ROUNDS = 5
THREADS = (4, 1)
PIN = {4: [0, 2, 4, 6], 1: [0], 'gpu': [0, 2, 4, 6, 8, 10, 12, 14]}  # = cpu-deploy-v2 / gpu-energy receipts on stud-3
GPU_CASE = {'yolo26n': 'gpu-yolo26n-640', 'yolo11n': 'gpu-yolo11n-640', 'yolo26s': 'gpu-yolo26s-640', 'yolo11s': 'gpu-yolo11s-640'}
PILOT = [('cpu/yolo26n/bf16/none', 4), ('cpu/yolo26n/bf16/none', 1), ('cpu/yolo26n/int8-mixed/avx2vnni', 4)]


def read(path):
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(value, f, indent=1, allow_nan=False)
    os.replace(tmp, path)


def write_gz(path, value):
    with gzip.open(path, 'wt', encoding='utf-8', compresslevel=9) as f:
        json.dump(value, f, allow_nan=False)


def sha(path, block=1 << 20):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(block), b''):
            h.update(chunk)
    return h.hexdigest()


def arms():
    return read(HERE / 'arms.json')['arms']


def arm_by_id(arm_id):
    return next(a for a in arms() if a['id'] == arm_id)


def files_of(arm):
    if arm['runtime'] == 'openvino':
        return {arm['xml']: arm['xml_sha256'], arm['xml'][:-4] + '.bin': arm['bin_sha256']}
    return {arm['engine']: arm['engine_sha256']}


def safe(name):
    return name.replace('/', '__')


def receipt_path(stage):
    return ROOT / 'results' / 'completed' / (safe(stage) + '.json')


def passed(stage):
    p = receipt_path(stage)
    return p.exists() and read(p).get('status') == 'passed'


# ---------------------------------------------------------------- stage plan
def probe_stages():
    xmls = sorted({a['xml'] for a in arms() if a['runtime'] == 'openvino' and a['isa_mode']})
    return [f'probe|{x}|{t}' for x in xmls for t in THREADS]


def cpu_timing_stages():
    pairs = [(a['id'], t) for a in arms() if a['runtime'] == 'openvino' for t in THREADS]
    stages = []
    for r in range(ROUNDS):
        order = list(pairs)
        random.Random(SEED + r).shuffle(order)
        stages += [f'cpu|{a}|{t}|{r}' for a, t in order]
    return stages


def gpu_timing_stages():
    ids = [a['id'] for a in arms() if a['runtime'] == 'tensorrt']
    stages = []
    for r in range(ROUNDS):
        order = list(ids)
        random.Random(SEED + 100 + r).shuffle(order)
        stages += [f'gpu|{a}|4|{r}' for a in order]
    return stages


def pilot_stages():
    return [f'cpu|{a}|{t}|pilot' for a, t in PILOT]


# ---------------------------------------------------------------- host evidence (stdlib)
def sysread(path):
    try:
        return Path(path).read_text().strip()
    except Exception as error:
        return f'unreadable: {type(error).__name__}'


def proc_cpu_sample(window=0.5):
    """Other users' processes with >= 1 % CPU over a short window, from /proc (numeric UID; our own UID and root are
    excluded, which also excludes this job's process tree). Returns [[uid, user, pid, cpu_percent, comm], ...]."""
    import pwd
    tck, me = os.sysconf('SC_CLK_TCK'), os.getuid()

    def snap():
        d = {}
        for name in os.listdir('/proc'):
            if not name.isdigit():
                continue
            try:
                with open(f'/proc/{name}/stat') as f:
                    st = f.read()
                r = st.rfind(')')
                fields = st[r + 2:].split()
                with open(f'/proc/{name}/status') as f:
                    uid = int(next(l.split()[1] for l in f if l.startswith('Uid:')))
                d[int(name)] = (uid, st[st.find('(') + 1:r], int(fields[11]) + int(fields[12]))
            except Exception:
                continue
        return d
    a = snap()
    t0 = time.time()
    time.sleep(window)
    b = snap()
    dt = time.time() - t0
    out = []
    for pid, (uid, comm, total) in b.items():
        if uid in (me, 0) or pid not in a:
            continue
        pct = 100.0 * (total - a[pid][2]) / tck / dt
        if pct >= 1.0:
            try:
                user = pwd.getpwuid(uid).pw_name
            except KeyError:
                user = str(uid)
            out.append([uid, user, pid, round(pct, 1), comm])
    return out


def host_snapshot(cpus):
    try:
        others = proc_cpu_sample()
    except Exception as error:
        others = [f'proc sampling failed: {error}']
    squeue = subprocess.run('command -v squeue >/dev/null && squeue -w "$(hostname -s)" -h -o "%i %u %C %b" || echo "squeue not available on this node"',
                            shell=True, capture_output=True, text=True).stdout.strip()
    return {'time': datetime.now(timezone.utc).isoformat(), 'loadavg': sysread('/proc/loadavg'),
            'other_user_processes_ge_1pct': others, 'squeue_node': squeue,
            'governor': {c: sysread(f'/sys/devices/system/cpu/cpu{c}/cpufreq/scaling_governor') for c in cpus},
            'cur_freq_khz': {c: sysread(f'/sys/devices/system/cpu/cpu{c}/cpufreq/scaling_cur_freq') for c in cpus},
            'no_turbo': sysread('/sys/devices/system/cpu/intel_pstate/no_turbo'),
            'boost': sysread('/sys/devices/system/cpu/cpufreq/boost'),
            'energy_perf_bias': sysread('/sys/devices/system/cpu/cpu0/power/energy_perf_bias')}


def topology(cpus):
    return {c: {'package': sysread(f'/sys/devices/system/cpu/cpu{c}/topology/physical_package_id'),
                'core': sysread(f'/sys/devices/system/cpu/cpu{c}/topology/core_id'),
                'siblings': sysread(f'/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list')} for c in cpus}


# ---------------------------------------------------------------- workers (one stage per process)
def setup_path(runtime):
    for entry in (runtime / 'small_detectors_20261018', runtime, runtime / 'cpu_runtimes_20261021',
                  runtime / 'cpu_deploy_v2_20261026', runtime / 'gpu_pipeline_20261022', runtime / 'conference_2026',
                  runtime / 'gpu_energy_20261026'):
        if entry.exists() and str(entry) not in sys.path:
            sys.path.insert(0, str(entry))


def worker_probe(xml, threads, work):
    setup_path(CPU_RUNTIME)
    import run as base_run
    import ov_backend
    os.sched_setaffinity(0, PIN[threads])
    hw = base_run.configure_worker({'target': 'cpu'}, threads)
    if any(os.environ.get(k) for k in CAP_VARS):
        raise ValueError('probe must run unrestricted')
    _, evidence, layers = ov_backend.compile_cpu(xml, threads, 'f32')
    write_gz(work / 'layers.json.gz', layers)
    return {'hardware': hw, 'xml': xml, 'xml_sha256': sha(xml), 'runtime': evidence['runtime'], 'layers_file': str(work / 'layers.json.gz')}


def worker_cpu(arm, threads, round_index, work):
    setup_path(CPU_RUNTIME)
    import numpy as np
    import run as base_run
    import ov_backend
    import deploy_ov
    from models import preprocess, prediction_rows
    protocol = read(P3_PROTOCOL)  # edge-mode specs identical to cpu-deploy-v2 (checked in check mode)
    v2 = read(V2_PROTOCOL)
    os.sched_setaffinity(0, PIN[threads])
    hw = base_run.configure_worker({'target': 'cpu'}, threads)
    if sorted(os.sched_getaffinity(0)) != PIN[threads]:
        raise ValueError(f'affinity {sorted(os.sched_getaffinity(0))} != {PIN[threads]}')
    digests = {p: sha(p) for p in files_of(arm)}
    if any(digests[p] != h for p, h in files_of(arm).items()):
        raise ValueError('frozen IR hash differs')
    mode = arm['isa_mode']
    deploy_ov.check_cap_environment(protocol, mode)
    categories = sorted(r['id'] for r in read(DATA / 'annotations/development.json')['categories'])
    runner = ov_backend.Runner(arm['xml'], threads, arm['hint'])
    pre = None
    if mode:
        probe = read(receipt_path(f"probe|{arm['xml']}|{threads}"))
        with gzip.open(probe['layers_file'], 'rt', encoding='utf-8') as f:
            reference = json.load(f)
        pre = deploy_ov.isa_gate(runner.layers, protocol['edge_modes'][mode], protocol['forbidden_runtime_precisions'], reference)
        if not pre['passed']:
            raise ValueError(f'ISA-cap gate failed before timing: {pre["failures"]}')
    if arm['precision'] == 'int8' and runner.evidence['runtime']['compute_int8_layers'] == 0:
        raise ValueError('INT8 arm without INT8 compute layers')
    if arm['precision'] == 'bf16' and runner.evidence['runtime']['compute_bf16_layers'] == 0:
        raise ValueError('BF16 arm without BF16 compute layers')
    model, size = arm['model'], arm['size']
    prepare = lambda image: preprocess(image, model, size)  # noqa: E731
    to_rows = lambda outputs, image, image_id: prediction_rows(outputs, model, size, image, image_id, categories)  # noqa: E731
    rows, loaded = base_run.images({'data': str(DATA)}, 'development', v2['timing_images'])
    # ---- cpu_study.stage_timing loop (unchanged)
    for i in range(v2['warmup']):
        to_rows(runner(prepare(loaded[i])), loaded[i], rows[i]['id'])
    clock = time.perf_counter_ns
    e2e = []
    for rep in range(v2['timing_passes']):
        for row, image in zip(rows, loaded):
            t0 = clock()
            tensor = prepare(image)
            t1 = clock()
            outputs = runner(tensor)
            t2 = clock()
            to_rows(outputs, image, row['id'])
            t3 = clock()
            e2e.append(dict(repeat=rep, image_id=row['id'], ms=(t3 - t0) / 1e6, preprocess_ms=(t1 - t0) / 1e6,
                            network_ms=(t2 - t1) / 1e6, postprocess_ms=(t3 - t2) / 1e6))
    prepared = [prepare(im) for im in loaded]
    for tensor in prepared[:v2['warmup']]:
        runner(tensor)
    direct = []
    for rep in range(v2['timing_passes']):
        for row, tensor in zip(rows, prepared):
            t0 = clock()
            outputs = runner(tensor)
            elapsed = (clock() - t0) / 1e6
            if not all(np.isfinite(v).all() for v in outputs if np.issubdtype(np.asarray(v).dtype, np.floating)):
                raise ValueError('Nonfinite direct output')
            direct.append(dict(repeat=rep, image_id=row['id'], ms=elapsed))
    # ----
    if mode:
        deploy_ov.primitive_tokens_ok(runner.evidence['runtime']['compute_primitives'], protocol['edge_modes'][mode])
    write_gz(work / 'timings.json.gz', dict(end_to_end=e2e, direct=direct))
    import resource
    med = lambda key: statistics.median(r[key] for r in e2e)  # noqa: E731
    return {'hardware': hw, 'arm': arm['id'], 'threads': threads, 'round': round_index, 'image_ids': [r['id'] for r in rows],
            'file_sha256': digests, 'openvino': runner.evidence, 'isa_gate': pre,
            'isa_cap_environment': {k: os.environ.get(k) for k in CAP_VARS},
            'median_ms': med('ms'), 'p95_ms': float(np.percentile([r['ms'] for r in e2e], 95)),
            'median_preprocess_ms': med('preprocess_ms'), 'median_network_ms': med('network_ms'),
            'median_postprocess_ms': med('postprocess_ms'), 'direct_median_ms': statistics.median(r['ms'] for r in direct),
            'samples': len(e2e), 'process_peak_rss_KiB': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


def gpu_cpus():
    allowed = sorted(os.sched_getaffinity(0))
    return PIN['gpu'] if set(PIN['gpu']) <= set(allowed) else allowed[:8]  # shared GPU job: first 8 allocated CPUs


def worker_gpu(arm, round_index, work):
    setup_path(GPU_RUNTIME)
    os.sched_setaffinity(0, gpu_cpus())
    import gpu_energy as GE  # binds the frozen gpu-energy protocol, require(), engine_of(), check_gpu()
    import gpu_pipeline as gp
    import run as base_run
    gp.engine_path = lambda r, precision: GE.engine_of(r, 1, precision)  # exactly as gpu_energy.worker
    cfg = read(GPU_SETTINGS)
    case = GE.case_by_id(GPU_CASE[arm['network']])
    root = GE.case_root(cfg, case)
    if str(GE.engine_of(root, 1, 'fp16')) != arm['engine']:
        raise ValueError('gpu-energy build receipt points to a different engine than the frozen shortlist')
    if sha(arm['engine']) != arm['engine_sha256']:
        raise ValueError('frozen engine hash differs')
    hw = base_run.configure_worker(GE.model_case(case), 4)
    GE.check_gpu(root, 1, 'fp16', hw)
    value = gp.stage_timing(cfg, case, root, work, 'optimized', 'fp16', round_index)
    t = work / 'timings.json'
    with open(t, 'rb') as src, gzip.open(str(t) + '.gz', 'wb', compresslevel=9) as dst:
        dst.write(src.read())
    t.unlink()
    import torch
    value.update(hardware=hw, arm=arm['id'], threads=4, gpu=torch.cuda.get_device_name(0), affinity=sorted(os.sched_getaffinity(0)))
    return value


def worker(stage):
    kind, *rest = stage.split('|')
    work = ROOT / 'results' / 'attempts' / safe(stage) / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
    work.mkdir(parents=True, exist_ok=False)
    report = {'status': 'running', 'stage': stage, 'work': str(work), 'job_id': os.environ.get('SLURM_JOB_ID')}
    try:
        if kind == 'probe':
            value = worker_probe(rest[0], int(rest[1]), work)
        elif kind == 'cpu':
            value = worker_cpu(arm_by_id(rest[0]), int(rest[1]), rest[2], work)
        elif kind == 'gpu':
            value = worker_gpu(arm_by_id(rest[0]), int(rest[2]), work)
        else:
            raise ValueError(stage)
        report.update(value, status='passed')
        write(receipt_path(stage), report)
    except Exception as error:
        report.update(status='failed', error=str(error), traceback=traceback.format_exc())
        write(work / 'status.json', report)
        raise


# ---------------------------------------------------------------- driver (inside the exclusive job)
def spawn(stage, log_dir):
    kind, *rest = stage.split('|')
    if kind == 'probe':
        threads, mode, gpu = int(rest[1]), None, False
    elif kind == 'cpu':
        arm = arm_by_id(rest[0])
        threads, mode, gpu = int(rest[1]), arm['isa_mode'], False
    else:
        threads, mode, gpu = 4, None, True
    env = {k: v for k, v in os.environ.items() if k not in CAP_VARS}
    t = str(threads)
    env.update(OMP_NUM_THREADS=t, MKL_NUM_THREADS=t, OPENBLAS_NUM_THREADS=t, NUMEXPR_NUM_THREADS=t,
               YOLO_AUTOINSTALL='false', YOLO_OFFLINE='1', SLURM_CPUS_PER_TASK=os.environ.get('SLURM_CPUS_PER_TASK', '4'))
    if not gpu:
        env['CUDA_VISIBLE_DEVICES'] = ''
    elif ',' in env.get('CUDA_VISIBLE_DEVICES', ''):
        env['CUDA_VISIBLE_DEVICES'] = env['CUDA_VISIBLE_DEVICES'].split(',')[0]  # one GPU, as in gpu-energy
    if mode:
        env.update(read(P3_PROTOCOL)['edge_modes'][mode]['env'])
    cpus = gpu_cpus() if gpu else PIN[threads]
    before = host_snapshot(cpus)
    log = log_dir / (safe(stage) + '.log')
    started = time.time()
    with log.open('w', encoding='utf-8') as out:
        code = subprocess.run([sys.executable, '-u', str(Path(__file__).resolve()), '--mode', 'worker', '--stage', stage],
                              env=env, stdout=out, stderr=subprocess.STDOUT).returncode
    after = host_snapshot(cpus)
    seconds = time.time() - started
    if code == 0:
        rec = read(receipt_path(stage))
        rec.update(host_before=before, host_after=after, wall_s=seconds)
        write(receipt_path(stage), rec)
    with (ROOT / 'results' / 'host-snapshots.jsonl').open('a', encoding='utf-8') as f:
        f.write(json.dumps({'stage': stage, 'code': code, 'wall_s': seconds, 'before': before, 'after': after}) + '\n')
    print(f"{'PASS' if code == 0 else 'FAILED'} {stage} {seconds:.0f}s", flush=True)
    return code


def exclusivity_gate(part):
    total = os.cpu_count()
    aff = sorted(os.sched_getaffinity(0))
    cpus = PIN['gpu'] if part != 'gpu' else gpu_cpus()
    snap = host_snapshot(cpus)
    topo = topology(sorted(set(cpus) | set(PIN[4])))
    lscpu = subprocess.run(['lscpu'], capture_output=True, text=True).stdout
    problems = []
    if len(aff) != total:
        problems.append(f'job affinity covers {len(aff)} of {total} CPUs (not exclusive?)')
    busy = [p for p in snap['other_user_processes_ge_1pct'] if isinstance(p, list) and float(p[3]) >= 5.0]
    if busy:
        problems.append(f"other users' processes using >= 5% CPU: {busy[:5]}")
    if part != 'gpu' and len({topo[c]['package'] for c in PIN[4]}) != 1:
        problems.append(f'pinned 4-thread CPUs span packages: {topo}')
    if part == 'gpu':  # user-approved: the GPU part runs non-exclusive; co-tenants are recorded, not gated
        problems = [p for p in problems if p.startswith('pinned')]
    value = {'part': part, 'cpu_count': total, 'affinity': aff, 'snapshot': snap, 'topology': topo, 'lscpu': lscpu,
             'model_name': next((l.split(':', 1)[1].strip() for l in sysread('/proc/cpuinfo').splitlines()
                                 if l.startswith('model name')), None), 'problems': problems,
             'slurm': {k: os.environ.get(k) for k in ('SLURM_JOB_ID', 'SLURM_JOB_NODELIST', 'SLURM_CPUS_ON_NODE',
                                                       'SLURM_JOB_CPUS_PER_NODE', 'CUDA_VISIBLE_DEVICES')}}
    write(ROOT / 'results' / f"exclusivity-{part}-{os.environ.get('SLURM_JOB_ID', 'local')}.json", value)
    return problems


def run_all(part):
    log_dir = ROOT / 'logs' / os.environ.get('SLURM_JOB_ID', 'local')
    log_dir.mkdir(parents=True, exist_ok=True)
    problems = exclusivity_gate(part)
    if problems:
        print('EXCLUSIVITY GATE FAILED:', problems, flush=True)
        return 3
    plan = []
    if part in ('all', 'cpu'):
        plan += [s for s in probe_stages()]
        plan += pilot_stages()
        plan += cpu_timing_stages()
    if part in ('all', 'gpu'):
        plan += gpu_timing_stages()
    failures = 0
    for stage in plan:
        if passed(stage):
            print('already passed', stage, flush=True)
            continue
        code = spawn(stage, log_dir)
        if code != 0:
            failures += 1
            if stage.startswith('probe') or stage.endswith('|pilot'):
                print('FAIL-FAST: pilot/probe stage failed, stopping before the main run', flush=True)
                return 2
            if failures > 5:
                print('Too many failures, stopping', flush=True)
                return 2
    return 0 if failures == 0 else 1


# ---------------------------------------------------------------- check / summarize (stdlib, login node)
def check():
    problems = []
    doc = (HERE / 'final-shortlist.md').read_text(encoding='utf-8')
    sec = doc.split('# Frozen COCO shortlist for the val2017')[1]
    table = {m.group(1): m.group(2) for m in re.finditer(r'^\| `([^`]+)` \|[^\n]*?\| `([0-9a-f]{64})` \|', sec, re.M)}
    for a in arms():
        key = a.get('xml_sha256') or a.get('engine_sha256')
        if table.get(a['id']) != key:
            problems.append(f"{a['id']}: arms.json hash != docs/final-shortlist.md ({table.get(a['id'])})")
        for p, h in files_of(a).items():
            if not Path(p).exists():
                problems.append(f'missing {p}')
            elif sha(p) != h:
                problems.append(f"{a['id']}: file sha256 differs {p}")
    p3, v2 = read(P3_PROTOCOL), read(V2_PROTOCOL)
    for m in ('vnni', 'avx2vnni', 'avx2'):
        if p3['edge_modes'][m]['env'] != v2['edge_modes'][m]['env'] or \
           p3['edge_modes'][m]['forbidden_primitive_tokens'] != v2['edge_modes'][m]['forbidden_primitive_tokens']:
            problems.append(f'edge mode {m} differs between P3 and cpu-deploy-v2 protocols')
    n = {'probe': len(probe_stages()), 'pilot': len(pilot_stages()), 'cpu': len(cpu_timing_stages()), 'gpu': len(gpu_timing_stages())}
    print(f'{len(arms())} arms ({len(table)} rows in the shortlist doc); stages {n}; problems {len(problems)}')
    for p in problems:
        print('  ', p)
    return 1 if problems else 0


def summarize():
    rows = []
    for a in arms():
        ths = (4,) if a['runtime'] == 'tensorrt' else THREADS
        for t in ths:
            kind = 'gpu' if a['runtime'] == 'tensorrt' else 'cpu'
            recs = [read(receipt_path(f'{kind}|{a["id"]}|{t}|{r}')) for r in range(ROUNDS) if passed(f'{kind}|{a["id"]}|{t}|{r}')]
            row = {'arm': a['id'], 'threads': t, 'rounds': len(recs)}
            if len(recs) == ROUNDS:
                med = lambda k: statistics.median(r[k] for r in recs)  # noqa: E731
                rm = [r['median_ms'] for r in recs]
                row.update(e2e_ms=med('median_ms'), e2e_spread=(max(rm) - min(rm)) / med('median_ms'),
                           e2e_round_medians=rm, direct_ms=med('direct_median_ms'),
                           p95_ms=med('p95_ms'))
                if kind == 'cpu':
                    nm = [r['median_network_ms'] for r in recs]
                    row.update(network_ms=med('median_network_ms'), network_spread=(max(nm) - min(nm)) / med('median_network_ms'),
                               preprocess_ms=med('median_preprocess_ms'), postprocess_ms=med('median_postprocess_ms'),
                               isa_gate_passed=[(r.get('isa_gate') or {}).get('passed') for r in recs] if a['isa_mode'] else None,
                               compute_primitives=recs[0]['openvino']['runtime']['compute_primitives'],
                               amx_primitives=recs[0]['openvino']['runtime']['compute_amx_primitives'])
                else:
                    em = [r['direct_median_ms'] for r in recs]
                    row.update(engine_ms=med('direct_median_ms'), engine_spread=(max(em) - min(em)) / med('direct_median_ms'),
                               coco_rows_e2e_ms=med('median_coco_rows_ms'),
                               stage_medians_ms={k: statistics.median(r['stage_medians_ms'][k] for r in recs)
                                                 for k in recs[0]['stage_medians_ms']})
                others = [s for r in recs for s in (r['host_before']['other_user_processes_ge_1pct'] + r['host_after']['other_user_processes_ge_1pct'])]
                row.update(other_user_processes=len(others), governor=recs[0]['host_before']['governor'],
                           no_turbo=recs[0]['host_before']['no_turbo'], hosts=sorted({r['hardware']['host'] for r in recs}),
                           job_ids=sorted({str(r['job_id']) for r in recs}))
            rows.append(row)
    write(ROOT / 'results' / 'final-timing-summary.json', rows)
    print(f"{sum(r['rounds'] == ROUNDS for r in rows)}/{len(rows)} arm x thread rows complete")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', required=True, choices=['check', 'plan', 'run', 'worker', 'summarize'])
    ap.add_argument('--stage', default='')
    ap.add_argument('--part', default='all', choices=['all', 'cpu', 'gpu'])
    a = ap.parse_args()
    if a.mode == 'check':
        sys.exit(check())
    if a.mode == 'plan':
        for s in probe_stages() + pilot_stages() + cpu_timing_stages() + gpu_timing_stages():
            print(s)
        return
    if a.mode == 'summarize':
        sys.exit(summarize())
    if a.mode == 'worker':
        worker(a.stage)
        return
    sys.exit(run_all(a.part))


if __name__ == '__main__':
    main()
