"""p3-qat-kd-20261029 runner: NNCF INT8 QAT with and without KD-A (YOLO26n, YOLO11n, reckd-yolo26s-p20).

Modes: plan (stdlib, login node) | check (stdlib, login node: every input path exists) | suite | all | worker |
summarize. Every mode except plan/check/summarize requires a Slurm allocation. One fresh process per stage, hashed
completed/<stage>.json receipts, preserved attempts/<stage>/<timestamp-uuid>/, per-case identity.json (any changed
runtime file, setting, input or upstream receipt -> "use a new study root"). No downloads, no val2017.

Cases (protocol.json; `--mode plan --verbose --jobs`):
  env-check         versions (numpy 2.4.6 shadowing, package set), cuda (GPU + NNCF reference fake-quant CPU==CUDA),
                    nncf-smoke (real YOLO26n at a small size: quantize -> key gates -> export -> INT8 IR)
  ref-<net>         source, calibration (cpu-deploy-v2 calibration500 rows), fp32-ir, ptq-ir (cpu-deploy-v2 IR for the
                    nano models; NNCF OV MIXED here for the pruned model), holdout/accuracy of FP32 and PTQ (reproduction gates)
  qinit-<net>       quantize (nncf.quantize on the torch model, MIXED, calibration500), export (+ structure gate vs the PTQ
                    IR + export parity), holdout, accuracy   -> common starting point of every grid run of the network
  g-<net>-<arm>-<grid>   train (QAT, pool = adaptation12000 - holdout500; arm qat | qatkd), export (+ gates), holdout
  select-<net>      decide (per arm, holdout500), accuracy.<arm> (development1000 of the chosen run), gate (usefulness)
  time-<net>        (stud-3, only if an arm is useful) cpu_study timing of FP32/BF16/PTQ/QAT IRs, AMX + avx2vnni modes
  report            study table
"""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import traceback
import uuid

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import p3_common as C  # noqa: E402  (sets sys.path for P2a, small_detectors, conference_2026)
from p3_common import read, write, sha, require  # noqa: E402
import p2_data  # noqa: E402


# ---------------------------------------------------------------- helpers
def croot(cfg, case_id):
    return C.case_root(cfg, case_id)


def has(cfg, case_id, stage):
    return (croot(cfg, case_id) / 'completed' / f'{stage}.json').exists()


def ref(cfg, net, stage):
    return require(croot(cfg, f'ref-{net}'), stage)


def ext(cfg, key, case_id, stage):
    return require(C.ext_root(cfg, key, case_id), stage)


def checked_ir(record, key='xml'):
    xml = Path(record[key])
    if sha(xml) != record['xml_sha256'] or sha(xml.with_suffix('.bin')) != record['bin_sha256']:
        raise ValueError(f'IR changed: {xml}')
    return xml


def ir_record(xml):
    xml = Path(xml)
    return {'xml': str(xml), 'xml_sha256': sha(xml), 'bin_sha256': sha(xml.with_suffix('.bin')),
            'bytes': xml.stat().st_size + xml.with_suffix('.bin').stat().st_size}


def device(cfg, protocol, stage):
    import torch
    gpu_stages = {'cuda', 'nncf-smoke', 'quantize', 'train'}
    if str(cfg['device']) == 'cpu' or stage not in gpu_stages:
        return torch.device('cpu')
    return torch.device('cuda:0')


def start_checkpoint(cfg, protocol, net_name):
    net = C.network(protocol, net_name)
    st = net['start']
    if st['kind'] == 'weights':
        return Path(cfg['weights'][st['name']])
    return Path(ext(cfg, 'p2c', st['case'], st['checkpoint_stage'])['checkpoint'])


def configure_worker(cfg, protocol, case, stage):
    """Threads, pinning (CPU stages), TF32 off, NNCF reference kernels, hardware record."""
    threads = C.stage_threads(protocol, stage)
    min_cpus = 4 if case['target'] == 'cpu' else protocol['slurm']['min_cpus']
    C.allocation_gate(min_cpus)
    if case['target'] == 'cpu' and hasattr(os, 'sched_getaffinity'):
        available = sorted(os.sched_getaffinity(0))
        if len(available) < threads:
            raise ValueError('Insufficient allocated CPU affinity')
        os.sched_setaffinity(0, available[:threads])
    import torch
    import cv2
    torch.set_num_threads(threads)
    cv2.setNumThreads(1)
    torch.backends.cudnn.benchmark = False
    info = C.hardware()
    info.update(threads=threads, job_id=os.environ.get('SLURM_JOB_ID'), torch=torch.__version__,
                cuda_visible=os.environ.get('CUDA_VISIBLE_DEVICES'), device=str(cfg['device']))
    if case['target'] == 'gpu' and str(cfg['device']) != 'cpu':
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError('Requires exactly one allocated CUDA GPU')
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        info['gpu'] = torch.cuda.get_device_name(0)
    if case['kind'] != 'time':
        import p3_qat as Q
        info['nncf_kernels'] = Q.use_reference_kernels()
    return info


# ---------------------------------------------------------------- env-check
def stage_versions(cfg, protocol, work):
    import importlib
    import importlib.metadata
    import numpy
    expected = cfg['expected_packages']
    versions = C.package_versions(cfg)
    bad = {k: (versions.get(k), v) for k, v in expected.items() if versions.get(k) != v}
    if bad:
        raise ValueError(f'Package versions differ: {bad}')
    if numpy.__version__ != expected['numpy']:
        raise ValueError(f'numpy {numpy.__version__} imported instead of {expected["numpy"]} (shadowing failed)')
    locations = {}
    for name in protocol['env_imports']:
        module = importlib.import_module(name)
        locations[name] = str(Path(module.__file__).resolve().parent)
    import cv2
    import scipy.linalg
    import torch
    import onnxruntime
    smoke = {'cv2_resize': list(cv2.resize(numpy.zeros((8, 8, 3), numpy.uint8), (4, 4)).shape),
             'scipy_det': float(scipy.linalg.det(numpy.eye(3))),
             'torch_from_numpy': float(torch.from_numpy(numpy.ones(3, numpy.float32)).sum()),
             'ort_providers': onnxruntime.get_available_providers()}
    if 'pandas' in protocol['env_imports']:
        import pandas
        smoke['pandas_sum'] = int(pandas.DataFrame({'a': [1, 2]})['a'].sum())
    dists = sorted((d.metadata['Name'].lower(), d.version, str(Path(str(d.locate_file(''))).resolve()))
                   for d in importlib.metadata.distributions(path=C.search_path(cfg)))
    write(work / 'distributions.json', dists)
    return {'versions': {k: versions.get(k) for k in sorted(expected)}, 'numpy_location': locations['numpy'],
            'locations': locations, 'sys_path': sys.path, 'smoke': smoke, 'executable': sys.executable}


def stage_cuda(cfg, protocol, work, dev):
    import torch
    import nncf
    import p3_qat as Q
    if dev.type != 'cuda':
        if cfg.get('local_test'):
            return {'skipped': 'local CPU-only test (no GPU); on Eden this stage requires CUDA'}
        raise ValueError('env-check/cuda needs the GPU device (settings device != cpu)')
    torch.manual_seed(0)
    # Fix 2026-10-30 (DEVIATION-20261030.md): NNCF 3.4 function_hook registers a HookStorage child module, and
    # nn.Sequential.forward would call it; an explicit forward only calls the named layers.
    class _Smoke(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.c1, self.act, self.c2 = torch.nn.Conv2d(3, 8, 3, padding=1), torch.nn.SiLU(), torch.nn.Conv2d(8, 4, 3, padding=1)

        def forward(self, x):
            return self.c2(self.act(self.c1(x)))
    net = _Smoke().eval()
    data = [torch.rand(1, 3, 16, 16) for _ in range(4)]
    q = nncf.quantize(net, nncf.Dataset(data), preset=nncf.QuantizationPreset.MIXED, target_device=nncf.TargetDevice.CPU, subset_size=4)
    x = torch.rand(2, 3, 16, 16)
    cpu_out = q(x)
    qg = q.to(dev)
    gpu_out = qg(x.to(dev))
    diff = float((cpu_out.detach() - gpu_out.detach().cpu()).abs().max())
    qg.train()
    loss = qg(x.to(dev)).square().mean()
    loss.backward()
    grads = [p.grad for p in qg.parameters() if p.requires_grad and p.grad is not None]
    finite = all(bool(torch.isfinite(g).all()) for g in grads)
    if diff > 1e-4 or not grads or not finite:
        raise ValueError(f'NNCF reference fake-quant CPU/CUDA mismatch {diff} or bad gradients')
    return {'gpu': torch.cuda.get_device_name(0), 'capability': list(torch.cuda.get_device_capability(0)),
            'cuda': torch.version.cuda, 'cudnn': torch.backends.cudnn.version(), 'cpu_vs_cuda_max_abs': diff,
            'gradient_tensors': len(grads), **Q.quantizer_summary(q)}


def stage_nncf_smoke(cfg, protocol, work, dev):
    import torch
    import ov_backend
    import p3_qat as Q
    size = protocol['env_smoke']['size']
    start = Path(cfg['weights']['yolo26n'])
    model, info = Q.prepare_student(start)
    g = torch.Generator().manual_seed(0)
    tensors = [torch.rand(1, 3, size, size, generator=g) for _ in range(protocol['env_smoke']['images'])]

    class Calib:
        indices = list(range(len(tensors)))

        def __call__(self, i):
            return tensors[i].to(dev)
    q, qinfo = Q.quantize_student(model, Calib(), protocol['quantization'], dev)
    gate, _ = Q.train_eval_key_gate(q, torch.zeros(1, 3, size, size, device=dev))
    rec = Q.save_qat(q, start, work, {'role': 'env smoke'})
    exported = Q.export_qat(Q.load_qat(rec, 'cpu'), start, work, size, protocol['export'])
    conv = ov_backend.convert(exported['graph'], work / 'int8.xml')
    _, ev, _ = ov_backend.compile_cpu(work / 'int8.xml', 4, 'f32')
    if ev['runtime']['compute_int8_layers'] == 0:
        raise ValueError('Smoke IR has no INT8 compute layers')
    return {'student': info, 'quantize': {k: v for k, v in qinfo.items() if k != 'ignored_scope'}, 'key_gate': gate,
            'export': exported, 'ir_ops': conv['op_types'], 'runtime': ev['runtime'], 'size': size}


# ---------------------------------------------------------------- ref-<net>
def stage_source(cfg, protocol, case):
    net = C.network(protocol, case)
    start = start_checkpoint(cfg, protocol, case['network'])
    value = {'start': str(start), 'start_sha256': sha(start), 'model': net['model'], 'size': net['size']}
    if net['ptq_source'] == 'cpu_deploy_v2':
        rc = net['reference_case']
        prep = ext(cfg, 'cpu_deploy_v2', rc, 'prepare')
        value.update(onnx=prep['onnx'], onnx_sha256=sha(prep['onnx']),
                     reference_accuracy={'fp32': ext(cfg, 'cpu_deploy_v2', rc, 'accuracy.ov-fp32.4')['accuracy'],
                                         'ptq': ext(cfg, 'cpu_deploy_v2', rc, 'accuracy.ov-int8-mixed.4')['accuracy']},
                     reference='cpu-deploy-v2 ' + rc)
    else:
        st = net['start']
        exp = ext(cfg, 'p2c', st['case'], st['graph_stage'])
        acc = ext(cfg, 'p2c', st['case'], st['accuracy_stage'])
        if Path(exp['checkpoint']) != start:
            raise ValueError('P2c export was not made from the recovered checkpoint')
        value.update(onnx=exp['graph'], onnx_sha256=sha(exp['graph']), reference_accuracy={'fp32_ort': acc['accuracy']},
                     reference='p2c ' + st['case'])
    return value


def stage_calibration_ref(cfg, protocol, case):
    import numpy as np
    from PIL import Image
    from models import preprocess
    net = C.network(protocol, case)
    cal = ext(cfg, 'cpu_deploy_v2', net['calibration_case'], 'calibration')
    n = protocol['quantization']['subset_size']
    indices = cal['subsets'][str(n)]
    if indices != list(range(n)) or cal['encoding'] != 'uint8/255':
        raise ValueError('calibration500 must be rows 0..499 of the uint8/255 calibration tensors')
    arr = np.load(cal['tensors'], mmap_mode='r')
    rows = read(cfg['calibration_manifest'])['images'][:2]
    checks = []
    for i, row in enumerate(rows):
        if cal['calibration_ids'][i] != row['id']:
            raise ValueError('Calibration order differs from the calibration500 manifest')
        with Image.open(Path(cfg['calibration_images']) / row['file_name']) as im:
            t = preprocess(im.convert('RGB'), net['model'], net['size'])
        same = bool(np.array_equal(np.rint(t * 255.).astype(np.uint8)[0], np.asarray(arr[i])))
        checks.append({'index': i, 'id': row['id'], 'recomputed_equal': same})
        if not same:
            raise ValueError(f'Calibration row {i} differs from a fresh preprocess of the image')
    return {'tensors': cal['tensors'], 'tensors_sha256': cal['tensors_sha256'], 'encoding': cal['encoding'],
            'indices': indices, 'subsets': {str(n): indices}, 'source_case': net['calibration_case'],
            'shape': cal['shape'], 'recompute_checks': checks}


def stage_fp32_ir(cfg, protocol, case, work):
    import ov_backend
    net = C.network(protocol, case)
    if net['ptq_source'] == 'cpu_deploy_v2':
        rec = ext(cfg, 'cpu_deploy_v2', net['reference_case'], 'convert')
        return dict(ir_record(rec['xml']), source='cpu-deploy-v2 convert (not copied)')
    src = ref(cfg, case['network'], 'source')
    value = ov_backend.convert(src['onnx'], work / 'fp32.xml')
    return dict(value, **ir_record(work / 'fp32.xml'), source='this study (P2c export graph)')


def stage_ptq_ir(cfg, protocol, case, work):
    import p3_eval as E
    net = C.network(protocol, case)
    if net['ptq_source'] == 'cpu_deploy_v2':
        rec = ext(cfg, 'cpu_deploy_v2', net['reference_case'], 'quantize-mixed')
        if rec['preset'] != 'mixed' or rec['calibration_images'] != protocol['ptq']['calibration_images']:
            raise ValueError('cpu-deploy-v2 PTQ receipt is not MIXED@500')
        return dict(ir_record(rec['xml']), source='cpu-deploy-v2 quantize-mixed (not copied)', fq_audit=rec.get('fq_audit'))
    fp32 = checked_ir(ref(cfg, case['network'], 'fp32-ir'))
    calibration = ref(cfg, case['network'], 'calibration')
    value = E.run_ptq(cfg, protocol, fp32, calibration, work)
    return dict(value, **ir_record(work / 'int8.xml'))


def stage_ref_eval(cfg, protocol, case, stage, work):
    import p3_eval as E
    net = C.network(protocol, case)
    which = stage.split('-', 1)[1]
    split = 'holdout' if stage.startswith('holdout') else 'development'
    xml = checked_ir(ref(cfg, case['network'], 'fp32-ir' if which == 'fp32' else 'ptq-ir'))
    value = E.ov_accuracy(cfg, xml, net['model'], net['size'], split, work, protocol['evaluation']['threads'])
    if split == 'development':
        ev = protocol['evaluation']
        src = ref(cfg, case['network'], 'source')['reference_accuracy']
        if 'fp32' in src or 'ptq' in src:
            value['reproduction'] = E.parity_gate(src[which], value['accuracy'], ev['reproduction_max_ap_points'],
                                                  ev['reproduction_max_apsmall_points'], f'cpu-deploy-v2 {which} reproduction')
        elif which == 'fp32':
            value['runtime_parity'] = E.parity_gate(src['fp32_ort'], value['accuracy'], ev['reproduction_max_ap_points'],
                                                    ev['reproduction_max_apsmall_points'], 'OV FP32 vs P2c ORT FP32')
    return value


# ---------------------------------------------------------------- qinit / grid
def stage_quantize(cfg, protocol, case, work, dev):
    import p3_qat as Q
    calibration = ref(cfg, case['network'], 'calibration')
    if sha(calibration['tensors']) != calibration['tensors_sha256']:
        raise ValueError('Calibration tensors changed')
    start = start_checkpoint(cfg, protocol, case['network'])
    model, info = Q.prepare_student(start)
    calib = Q.CalibrationTensors(calibration['tensors'], calibration['indices'], dev)
    q, qinfo = Q.quantize_student(model, calib, protocol['quantization'], dev)
    write(work / 'ignored-scope.json', qinfo.pop('ignored_scope'))
    record = Q.save_qat(q, start, work, {'case': case['id'], 'role': 'QAT initialisation (zero epochs)'})
    return {'student': info, 'quantize': qinfo, 'checkpoint': record, 'calibration_tensors_sha256': calibration['tensors_sha256'],
            'calibration_source': calibration['source_case'], 'device': str(dev)}


def trained_record(cfg, protocol, case):
    if case['kind'] == 'qinit':
        return require(croot(cfg, case['id']), 'quantize')['checkpoint']
    return require(croot(cfg, case['id']), 'train')['checkpoint']


def stage_export(cfg, protocol, case, work):
    import ov_backend
    import p3_eval as E
    import p3_qat as Q
    net = C.network(protocol, case)
    record = trained_record(cfg, protocol, case)
    model = Q.load_qat(record, 'cpu')
    exported = Q.export_qat(model, record['start'], work, net['size'], protocol['export'])
    conv = ov_backend.convert(exported['graph'], work / 'int8.xml')
    sg = protocol['structure_gate']
    gate, layers = Q.structure_gate(work / 'int8.xml', checked_ir(ref(cfg, case['network'], 'ptq-ir')), sg['threads'], sg['hint'])
    write(work / 'runtime-layers-f32-4.json', layers)
    parity = E.export_parity(cfg, protocol, Q.load_qat(record, 'cpu'), work / 'int8.xml', net['model'], net['size'], work)
    return dict(ir_record(work / 'int8.xml'), export=exported, ir_ops=conv['op_types'], structure_gate=gate, export_parity=parity)


def stage_qat_eval(cfg, protocol, case, stage, work):
    import p3_eval as E
    net = C.network(protocol, case)
    xml = checked_ir(require(croot(cfg, case['id']), 'export'))
    split = 'holdout' if stage == 'holdout' else 'development'
    return E.ov_accuracy(cfg, xml, net['model'], net['size'], split, work, protocol['evaluation']['threads'])


def train_overrides(cfg, p2a, start, seed, lr0, epochs, work, teacher):
    values = dict(p2a['recipe']['ultralytics'])
    values.update(model=str(start), data=str(p2_data.data_dir(cfg) / p2_data.YAML), project=str(work), name='train',
                  exist_ok=False, seed=seed, epochs=epochs, lr0=lr0, device=str(cfg['device']), close_mosaic=epochs,
                  distill_model=str(teacher) if teacher else None)
    return values


def stage_train(cfg, protocol, case, work, dev):
    import p2b_yolo as Y
    import p3_qat as Q
    from p2_train import compact_batches, kd_config, verify_images
    p2a = C.load_p2a_protocol(cfg)
    net = C.network(protocol, case)
    g = C.grid_item(protocol, case['grid'])
    seed = protocol['recipe']['seed']
    index, _ = p2_data.load_index(cfg)
    integrity = verify_images(cfg, index)
    pool = Y.pool_index(index, cfg)
    init = require(croot(cfg, f"qinit-{case['network']}"), 'quantize')['checkpoint']
    start = Path(init['start'])
    arm = protocol['arms'][case['arm']]
    teacher = Path(cfg['weights'][net['teacher']]) if arm['kd'] else None
    kd_cfg = kd_config(p2a, arm['kd'], seed) if arm['kd'] else None
    overrides = train_overrides(cfg, p2a, start, seed, g['lr0'], g['epochs'], work, teacher)
    n, b = len(pool['splits']['training']), int(overrides['batch'])
    budget = {'images': n, 'batch': b, 'steps_per_epoch': math.ceil(n / b), 'epochs': g['epochs']}
    meta = {'case': case['id'], 'arm': case['arm'], 'grid': g, 'start': str(start), 'qinit_state_sha256': init['state_sha256'],
            'teacher': str(teacher) if teacher else None}
    summary, trainer, batches = Q.run_qat_training(init_record=init, start=start, overrides=overrides, work=work, budget=budget,
                                                   label_index=pool, kd_config=kd_cfg, device=dev,
                                                   max_steps=protocol.get('local_max_steps'), meta=meta)
    write(work / 'batches.json', compact_batches(batches))
    audit = trainer.audit
    return dict(meta, integrity=integrity, train={k: v for k, v in summary.items() if k != 'student'}, checkpoint=summary['student'],
                kd_config=audit.get('kd_config'), epochs_log=audit['epochs'], budget=budget, lr0=g['lr0'], epochs=g['epochs'],
                data='pool = adaptation12000 - holdout500', teacher_sha256=sha(teacher) if teacher else None,
                clipped_steps=sum(r['student_grad_norm'] > 10.0 for r in audit['gradient_checks']))


# ---------------------------------------------------------------- select
def stage_decide(cfg, protocol, case):
    net = case['network']
    out = {'arms': {}, 'rule': protocol['selection']['rule'], 'metric': 'holdout500 AP of the OV INT8 IR; development1000 not used'}
    for arm in C.arms(protocol):
        rows = []
        for g in protocol['grid']:
            cid = C.grid_case(net, arm, g['id'])
            acc = require(croot(cfg, cid), 'holdout')['accuracy']
            rows.append({'id': g['id'], 'case': cid, 'lr0': g['lr0'], 'epochs': g['epochs'], 'AP': acc['AP'], 'APsmall': acc['APsmall']})
        chosen, tied = C.select_rule(rows, protocol['selection'])
        out['arms'][arm] = {'table': rows, 'chosen': chosen, 'tied': tied}
    out['context'] = {'qinit': require(croot(cfg, f'qinit-{net}'), 'holdout')['accuracy'],
                      'ptq': ref(cfg, net, 'holdout-ptq')['accuracy'], 'fp32': ref(cfg, net, 'holdout-fp32')['accuracy']}
    return out


def stage_select_accuracy(cfg, protocol, case, arm, work):
    import p3_eval as E
    netcfg = C.network(protocol, case)
    chosen = require(croot(cfg, case['id']), 'decide')['arms'][arm]['chosen']
    export = require(croot(cfg, chosen['case']), 'export')
    value = E.ov_accuracy(cfg, checked_ir(export), netcfg['model'], netcfg['size'], 'development', work,
                          protocol['evaluation']['threads'])
    value.update(chosen=chosen, export_case=chosen['case'])
    return value


def stage_gate(cfg, protocol, case, work):
    net = case['network']
    fp32 = ref(cfg, net, 'accuracy-fp32')['accuracy']
    ptq = ref(cfg, net, 'accuracy-ptq')['accuracy']
    qinit = require(croot(cfg, f'qinit-{net}'), 'accuracy')['accuracy']
    out = {'fp32': fp32, 'ptq': ptq, 'qinit': qinit, 'arms': {}, 'rule': protocol['usefulness']['definition']}
    for arm in C.arms(protocol):
        acc = require(croot(cfg, case['id']), f'accuracy.{arm}')
        out['arms'][arm] = {'accuracy': acc['accuracy'], 'chosen': acc['chosen'],
                            'usefulness': C.usefulness(fp32, ptq, acc['accuracy'], protocol['usefulness'])}
    if 'qat' in out['arms'] and 'qatkd' in out['arms']:
        a, b = out['arms']['qatkd']['accuracy'], out['arms']['qat']['accuracy']
        out['kd_effect_points'] = {m: 100 * (a[m] - b[m]) for m in ('AP', 'APsmall')}
    out['qinit_vs_ptq_points'] = {m: 100 * (qinit[m] - ptq[m]) for m in ('AP', 'APsmall')}
    out['useful_arms'] = [a for a, v in out['arms'].items() if v['usefulness']['useful']]
    out['timing_arm'] = C.timing_arm_choice(out)
    lines = [f'# {net}: QAT gate (development1000, OV CPU f32 hint, 4 threads)', '',
             '| Row | AP | AP-small | closure AP | closure AP-small | useful |', '|---|---:|---:|---:|---:|---|']
    fmt = (lambda v: '' if v is None else f'{v:.2f}')
    for name, acc in (('FP32 (OV)', fp32), ('PTQ MIXED', ptq), ('qinit (torch NNCF, 0 epochs)', qinit)):
        lines.append(f'| {name} | {100 * acc["AP"]:.2f} | {100 * acc["APsmall"]:.2f} | | | |')
    for arm, v in out['arms'].items():
        u = v['usefulness']
        lines.append(f"| {arm} ({v['chosen']['id']}) | {100 * v['accuracy']['AP']:.2f} | {100 * v['accuracy']['APsmall']:.2f} | "
                     f"{fmt(u['closure']['AP'])} | {fmt(u['closure']['APsmall'])} | {u['useful']} |")
    (work / 'gate.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return out


# ---------------------------------------------------------------- time-<net> (stud-3)
def time_case_view(protocol, case):
    net = C.network(protocol, case)
    ts = net['timing_source']
    return {'id': case['id'], 'model': net['model'], 'size': net['size'], 'target': 'cpu', 'source_case': ts['case'],
            'source_accuracy': ts['accuracy'], 'source_root_key': ts['root']}


def bind_time(cfg, protocol, case):
    import p3_eval as E
    net = case['network']
    view = time_case_view(protocol, case)

    def graph_path(root, arm):
        graph = protocol['timing']['arms'][arm]['graph']
        if graph == 'source':
            return Path(require(root, 'prepare')['onnx'])
        if graph == 'fp32-ir':
            return checked_ir(ref(cfg, net, 'fp32-ir'))
        if graph == 'ptq-ir':
            return checked_ir(ref(cfg, net, 'ptq-ir'))
        if graph == 'qat-ir':
            return checked_ir(require(root, 'useful'))
        raise ValueError(graph)

    def source_root(cfg_, case_):
        return C.ext_root(cfg_, view['source_root_key'], view['source_case'])
    return E.bind_cpu_study(protocol, graph_path, source_root), view


def stage_useful(cfg, protocol, case):
    gate = require(croot(cfg, f"select-{case['network']}"), 'gate')
    arm = gate['timing_arm']
    if arm is None:
        raise ValueError('No useful QAT arm for this network: timing is not run (by protocol)')
    chosen = gate['arms'][arm]['chosen']
    export = require(croot(cfg, chosen['case']), 'export')
    return dict(ir_record(checked_ir(export)), arm=arm, chosen=chosen, development_accuracy=gate['arms'][arm]['accuracy'])


def stage_time_accuracy(cfg, protocol, case, root, work, arm, threads):
    import deploy_ov
    import p3_eval as E
    base, view = bind_time(cfg, protocol, case)
    spec = protocol['timing']['arms'][arm]
    mode = spec.get('isa_mode')
    if mode:
        require(root, f'isa-probe.{mode}')
    value = base.stage_accuracy(cfg, view, root, work, arm, threads)
    if arm == 'ov-int8-qat' and threads == 4:
        dev = require(root, 'useful')['development_accuracy']
        value['select_consistency'] = E.parity_gate(dev, value['accuracy'], protocol['timing']['accuracy_consistency_points'],
                                                    protocol['timing']['accuracy_consistency_points'] * 2, 'time vs select accuracy')
    if mode:
        deploy_ov.check_cap_environment(protocol, mode)
        unrestricted = require(root, f"accuracy.{spec['unrestricted']}.{threads}")
        reference_layers = read(next(p for p in unrestricted['outputs'] if Path(p).name == 'runtime-layers.json'))
        verdict = deploy_ov.isa_gate(read(work / 'runtime-layers.json'), protocol['edge_modes'][mode],
                                     protocol['forbidden_runtime_precisions'], reference_layers)
        value['isa_gate'] = verdict
        if not verdict['passed']:
            raise ValueError(f'ISA-cap gate failed (arm not supported): {verdict["failures"]}')
        lim = protocol['edge_parity'][spec['kind']]
        value['edge_parity'] = E.parity_gate(unrestricted['accuracy'], value['accuracy'], lim['max_ap'], lim['max_apsmall'],
                                             f"capped vs unrestricted {spec['unrestricted']}")
    return value


def stage_isa_probe(cfg, protocol, case, root, work, mode):
    import deploy_ov
    import ov_backend
    spec = protocol['edge_modes'][mode]
    environment = deploy_ov.check_cap_environment(protocol, mode)
    base, _ = bind_time(cfg, protocol, case)
    results, failures, effective = {}, [], False
    for arm, a in protocol['timing']['arms'].items():
        if a.get('isa_mode') != mode:
            continue
        xml = base.graph_path(root, arm)
        _, evidence, layers = ov_backend.compile_cpu(xml, 4, 'f32')
        write(work / f'runtime-layers-{arm}.json', layers)
        unrestricted = require(root, f"accuracy.{a['unrestricted']}.4")
        reference = read(next(p for p in unrestricted['outputs'] if Path(p).name == 'runtime-layers.json'))
        verdict = deploy_ov.isa_gate(layers, spec, protocol['forbidden_runtime_precisions'], reference)
        active = deploy_ov.cap_effective(layers, reference, spec['forbidden_primitive_tokens'])
        effective = effective or active
        results[arm] = {'xml': str(xml), 'verdict': verdict, 'cap_effective': active, 'runtime': evidence['runtime']}
        failures += [f'{arm}: {f}' for f in verdict['failures']]
    if spec['require_effective_cap'] and not effective:
        failures.append('cap not demonstrably effective')
    value = {'mode': mode, 'environment': environment, 'graphs': results, 'cap_effective_any': effective}
    if failures:
        raise ValueError('ISA-cap gate failed: ' + '; '.join(failures))
    return value


def stage_time_timing(cfg, protocol, case, root, work, arm, threads, round_index):
    import deploy_ov
    import ov_backend
    import p3_eval as E
    base, view = bind_time(cfg, protocol, case)
    spec = protocol['timing']['arms'][arm]
    mode = spec.get('isa_mode')
    pre = None
    others = E.co_tenants()
    if mode:
        require(root, f'isa-probe.{mode}')
        deploy_ov.check_cap_environment(protocol, mode)
        _, evidence, layers = ov_backend.compile_cpu(base.graph_path(root, arm), threads, spec['precision_hint'])
        unrestricted = require(root, f"accuracy.{spec['unrestricted']}.{threads}")
        reference = read(next(p for p in unrestricted['outputs'] if Path(p).name == 'runtime-layers.json'))
        pre = deploy_ov.isa_gate(layers, protocol['edge_modes'][mode], protocol['forbidden_runtime_precisions'], reference)
        if not pre['passed']:
            raise ValueError(f'ISA-cap gate failed before timing: {pre["failures"]}')
    value = base.stage_timing(cfg, view, root, work, arm, threads, round_index)
    if mode:
        deploy_ov.primitive_tokens_ok(value['openvino']['runtime']['compute_primitives'], protocol['edge_modes'][mode])
        value['isa_gate'] = pre
    import cpu_deploy  # noqa: F401  (pooled statistics helper; importing binds nothing at module level)
    value['pooled'] = cpu_deploy.pooled(read(work / 'timings.json'))
    value['co_tenants_before'] = others
    value['co_tenants_after'] = E.co_tenants()
    return value


# ---------------------------------------------------------------- report
def stage_table(cfg, protocol, work):
    rows, lines = [], ['| Network | Row | AP | AP-small | closure AP | closure AP-small | useful | 4t ms (AMX) | 4t ms (avx2vnni) |',
                       '|---|---|---:|---:|---:|---:|---|---:|---:|']
    for net in protocol['networks']:
        gate_path = croot(cfg, f'select-{net}') / 'completed' / 'gate.json'
        if not gate_path.exists():
            lines.append(f'| {net} | not complete | | | | | | | |')
            continue
        gate = require(croot(cfg, f'select-{net}'), 'gate')
        timing = {}
        troot = croot(cfg, f'time-{net}')
        if troot.exists():
            for arm in protocol['timing']['arms']:
                vals = [require(troot, f'timing.{arm}.4.{r}')['median_network_ms'] for r in range(protocol['timing']['rounds'])
                        if (troot / 'completed' / f'timing.{arm}.4.{r}.json').exists()]
                if vals:
                    timing[arm] = sorted(vals)[len(vals) // 2]
        fmt = (lambda v: '' if v is None else f'{v:.2f}')
        for name, acc, tkey in (('FP32', gate['fp32'], 'fp32'), ('PTQ MIXED', gate['ptq'], 'int8-ptq'), ('qinit', gate['qinit'], None)):
            lines.append(f"| {net} | {name} | {100 * acc['AP']:.2f} | {100 * acc['APsmall']:.2f} | | | | "
                         f"{fmt(timing.get('ov-' + tkey)) if tkey else ''} | {fmt(timing.get('edge-avx2vnni-ov-' + tkey)) if tkey else ''} |")
        for arm, v in gate['arms'].items():
            u = v['usefulness']
            t_amx = timing.get('ov-int8-qat') if gate.get('timing_arm') == arm else None
            t_edge = timing.get('edge-avx2vnni-ov-int8-qat') if gate.get('timing_arm') == arm else None
            lines.append(f"| {net} | {arm} ({v['chosen']['id']}) | {100 * v['accuracy']['AP']:.2f} | {100 * v['accuracy']['APsmall']:.2f} | "
                         f"{fmt(u['closure']['AP'])} | {fmt(u['closure']['APsmall'])} | {u['useful']} | {fmt(t_amx)} | {fmt(t_edge)} |")
        rows.append({'network': net, 'gate': gate, 'timing_median_of_round_medians_ms_4t': timing})
    text = (f'# {C.STUDY} results\n\nAP on development1000 (frozen scorer), OpenVINO CPU f32 hint, 4 threads. closure = share of the '
            'PTQ MIXED gap (FP32 - PTQ) closed by QAT; useful if >= 0.5 for AP or AP-small. Timing: network-only median of round '
            'medians, stud-3, only for useful networks.\n\n' + '\n'.join(lines) + '\n')
    out = C.study_root(cfg) / 'results' / 'study-summary.md'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding='utf-8')
    write(work / 'table.json', rows)
    (work / 'table.md').write_text(text, encoding='utf-8')
    return {'rows': len(rows), 'table_md': str(out)}


# ---------------------------------------------------------------- dispatch / worker
def dispatch(cfg, protocol, case, stage, root, work):
    kind = case['kind']
    pieces = stage.split('.')
    if kind == 'env':
        dev = device(cfg, protocol, stage)
        return {'versions': lambda: stage_versions(cfg, protocol, work), 'cuda': lambda: stage_cuda(cfg, protocol, work, dev),
                'nncf-smoke': lambda: stage_nncf_smoke(cfg, protocol, work, dev)}[stage]()
    if kind == 'ref':
        if stage == 'source':
            return stage_source(cfg, protocol, case)
        if stage == 'calibration':
            return stage_calibration_ref(cfg, protocol, case)
        if stage == 'fp32-ir':
            return stage_fp32_ir(cfg, protocol, case, work)
        if stage == 'ptq-ir':
            return stage_ptq_ir(cfg, protocol, case, work)
        return stage_ref_eval(cfg, protocol, case, stage, work)
    if kind in ('qinit', 'grid'):
        if stage == 'quantize':
            return stage_quantize(cfg, protocol, case, work, device(cfg, protocol, stage))
        if stage == 'train':
            return stage_train(cfg, protocol, case, work, device(cfg, protocol, stage))
        if stage == 'export':
            return stage_export(cfg, protocol, case, work)
        return stage_qat_eval(cfg, protocol, case, stage, work)
    if kind == 'select':
        if stage == 'decide':
            return stage_decide(cfg, protocol, case)
        if stage == 'gate':
            return stage_gate(cfg, protocol, case, work)
        return stage_select_accuracy(cfg, protocol, case, pieces[1], work)
    if kind == 'time':
        if stage == 'useful':
            return stage_useful(cfg, protocol, case)
        if stage == 'prepare':
            base, view = bind_time(cfg, protocol, case)
            return base.stage_prepare(cfg, view, work)
        if pieces[0] == 'isa-probe':
            return stage_isa_probe(cfg, protocol, case, root, work, pieces[1])
        if pieces[0] == 'accuracy':
            return stage_time_accuracy(cfg, protocol, case, root, work, pieces[1], int(pieces[2]))
        if pieces[0] == 'timing':
            return stage_time_timing(cfg, protocol, case, root, work, pieces[1], int(pieces[2]), int(pieces[3]))
    if kind == 'report':
        return stage_table(cfg, protocol, work)
    raise ValueError(f'Unknown stage {stage} for {kind}')


def worker(cfg, case, root, stage):
    protocol = C.load_protocol(cfg)
    if stage not in C.stage_sequence(protocol, case):
        raise ValueError('Stage does not belong to the case')
    if case['kind'] == 'time':
        import deploy_ov
        deploy_ov.check_cap_environment(protocol, C.stage_mode(protocol, stage))
    if C.identity(cfg, case) != read(root / 'identity.json'):
        raise ValueError('Inputs, runtime or settings changed')
    if (root / 'completed' / f'{stage}.json').exists():
        require(root, stage)
        print('Already passed:', stage, flush=True)
        return
    work = root / 'attempts' / stage / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-' + uuid.uuid4().hex[:8])
    work.mkdir(parents=True, exist_ok=False)
    report = {'status': 'running', 'stage': stage, 'case': case['id'], 'work': str(work)}
    write(work / 'status.json', report)
    started = time.monotonic()
    try:
        report['hardware'] = configure_worker(cfg, protocol, case, stage)
        if case['kind'] == 'time':
            report['isa_cap_environment'] = {k: os.environ.get(k) for k in protocol['isa_cap_env_vars']}
        value = dispatch(cfg, protocol, case, stage, root, work)
        report.update(value, status='passed', seconds=time.monotonic() - started)
        report['outputs'] = {str(p): sha(p) for p in work.rglob('*') if p.is_file() and p.name != 'status.json'}
        write(work / 'status.json', report)
        write(root / 'completed' / f'{stage}.json', report)
    except Exception as error:
        report.update(status='failed', error=str(error), traceback=traceback.format_exc(), seconds=time.monotonic() - started)
        write(work / 'status.json', report)
        raise


# ---------------------------------------------------------------- summaries
SUMMARY_KEYS = ('accuracy', 'chosen', 'useful_arms', 'timing_arm', 'kd_effect_points', 'structure_gate', 'median_network_ms', 'arm')


def summarize(cfg, case, root):
    protocol = C.load_protocol(cfg)
    rows = []
    for stage in C.stage_sequence(protocol, case):
        row = {'stage': stage, 'status': 'incomplete'}
        try:
            value = require(root, stage)
            row['status'] = 'passed'
            for key in SUMMARY_KEYS:
                if key in value:
                    row[key] = value[key] if key != 'structure_gate' else value[key]['checks']
            if stage == 'train':
                row['wall_seconds'] = value['train']['wall_seconds']
                row['batch_hash_list_sha256'] = value['train']['batch_hash_list_sha256']
        except Exception as error:
            row['reason'] = str(error)[:300]
            attempts = sorted((root / 'attempts' / stage).glob('*/status.json')) if (root / 'attempts' / stage).exists() else []
            if attempts:
                row['last_attempt_error'] = (read(attempts[-1]).get('error') or '')[:300]
        rows.append(row)
    summary = {'status': 'passed' if all(r['status'] == 'passed' for r in rows) else 'partial', 'case': case, 'stages': rows,
               'AP_units': 'accuracy 0-1; deltas and closures in AP points / fractions'}
    write(root / 'summary.json', summary)
    return summary


def study_table(cfg):
    protocol = C.load_protocol(cfg)
    fmt = (lambda v: '' if v is None else f'{100 * v:.2f}')
    lines = ['| Case | Stage | Status | AP | AP-small | Note |', '|---|---|---|---:|---:|---|']
    for case in protocol['cases']:
        path = croot(cfg, case['id']) / 'summary.json'
        if not path.exists():
            lines.append(f"| {case['id']} | - | not run | | | |")
            continue
        for r in read(path)['stages']:
            if r['stage'].startswith('timing.') and r['status'] == 'passed':
                continue
            a = r.get('accuracy') or {}
            note = (r.get('last_attempt_error') or r.get('reason') or '')[:140] if r['status'] != 'passed' else ''
            if r['status'] == 'passed' and 'useful_arms' in r:
                note = f"useful: {r['useful_arms']}; timing arm: {r.get('timing_arm')}; KD effect {r.get('kd_effect_points')}"
            lines.append(f"| {case['id']} | {r['stage']} | {r['status']} | {fmt(a.get('AP'))} | {fmt(a.get('APsmall'))} | {note} |")
    text = f'# {C.STUDY} stage table\n\n' + '\n'.join(lines) + '\n'
    out = C.study_root(cfg) / 'results' / 'stage-table.md'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding='utf-8')
    return out


# ---------------------------------------------------------------- orchestration
def stage_env(cfg, protocol, case, stage):
    import deploy_ov  # stdlib-only module of cpu_deploy_v2
    threads = str(C.stage_threads(protocol, stage))
    env = dict(os.environ, OMP_NUM_THREADS=threads, MKL_NUM_THREADS=threads, OPENBLAS_NUM_THREADS=threads,
               NUMEXPR_NUM_THREADS=threads, YOLO_AUTOINSTALL='false', YOLO_OFFLINE='true', PYTHONHASHSEED='0',
               PYTHONDONTWRITEBYTECODE='1')
    site = str(Path(cfg['pruning_overlay']) / 'site')
    env['PYTHONPATH'] = site + (os.pathsep + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
    tmp = Path(os.environ.get('TMPDIR') or '/tmp') / f"p3-{os.environ.get('SLURM_JOB_ID', 'local')}"
    env['TORCH_EXTENSIONS_DIR'] = str(tmp / 'torch_extensions')  # never ~/.cache (inode quota); reference kernels need none
    if case['kind'] == 'time':
        env['CUDA_VISIBLE_DEVICES'] = ''
        env = deploy_ov.stage_environment(protocol, env, C.stage_mode(protocol, stage))
    else:
        for k in protocol['isa_cap_env_vars']:
            env.pop(k, None)
    return env


def suite(cfg, case, settings_path):
    protocol = C.load_protocol(cfg)
    C.allocation_gate(4 if case['target'] == 'cpu' else protocol['slurm']['min_cpus'])
    if str(C.CPU_V2) not in sys.path:
        sys.path.append(str(C.CPU_V2))
    root = croot(cfg, case['id'])
    root.mkdir(parents=True, exist_ok=True)
    frozen = C.identity(cfg, case)
    if (root / 'identity.json').exists():
        if read(root / 'identity.json') != frozen:
            raise ValueError('Case identity changed; use a new study root')
    else:
        write(root / 'identity.json', frozen)
    descriptor = os.open(root / 'running.lock', os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.write(descriptor, str(os.getpid()).encode())
    os.close(descriptor)
    try:
        for stage in C.stage_sequence(protocol, case):
            command = [sys.executable, '-u', str(Path(__file__).resolve()), '--settings', str(settings_path),
                       '--case', case['id'], '--mode', 'worker', '--stage', stage]
            log = root / 'logs' / (stage + '-' + uuid.uuid4().hex[:8] + '.log')
            log.parent.mkdir(exist_ok=True)
            started = time.time()
            with log.open('w', encoding='utf-8') as output:
                code = subprocess.run(command, env=stage_env(cfg, protocol, case, stage), stdout=output,
                                      stderr=subprocess.STDOUT).returncode
            print(f"{'PASS' if code == 0 else 'FAILED'} {case['id']} {stage} {time.time() - started:.0f}s log: {log}", flush=True)
            if code != 0 and not stage.startswith('timing.'):
                break  # later stages depend on earlier ones (fail closed); timing rounds are independent
        return summarize(cfg, case, root)
    finally:
        (root / 'running.lock').unlink()


def check_inputs(cfg, protocol):
    """Login-node check (stdlib only, no hashing of large files): every path the study reads exists."""
    missing = []

    def need(path, what):
        if not Path(path).exists():
            missing.append(f'{what}: {path}')
    for key in ('python', 'nncf_python', 'data', 'calibration_manifest', 'calibration_images', 'image_report'):
        need(cfg[key], key)
    for p in cfg.get('environment_files', []):
        need(p, 'environment file')
    for name, p in cfg['weights'].items():
        need(p, f'weights {name}')
    need(Path(cfg['pruning_overlay']) / 'site' / 'torch_pruning', 'Torch-Pruning overlay')
    ddir = p2_data.data_dir(cfg)
    for name in (p2_data.INDEX, p2_data.YAML, p2_data.RECEIPT):
        need(ddir / name, 'P2a data')
    need(C.p2a_protocol_path(cfg), 'P2a protocol (runtime copy)')
    need(C.CPU_V2 / 'quantize_v2.py', 'cpu_deploy_v2 package in the runtime copy')
    need(C.P2B / 'p2b_modules.py', 'p2b package in the runtime copy')
    seen = set()
    for case in protocol['cases']:
        for key, cid, stage in C.upstream(cfg, protocol, case):
            if key == 'p3':
                continue
            path = C.ext_root(cfg, key, cid) / 'completed' / f'{stage}.json'
            if path in seen:
                continue
            seen.add(path)
            need(path, f'upstream receipt {key}/{cid}')
            if path.exists():
                value = read(path)
                if value.get('status') != 'passed':
                    missing.append(f'upstream receipt not passed: {path}')
                for k in ('checkpoint', 'graph', 'xml', 'onnx', 'tensors', 'annotations'):
                    if isinstance(value.get(k), str):
                        need(value[k], f'{cid}/{stage} {k}')
    return missing


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--settings', type=Path, required=True)
    parser.add_argument('--case', action='append', default=[])
    parser.add_argument('--mode', choices=['plan', 'check', 'suite', 'all', 'worker', 'summarize'], default='plan')
    parser.add_argument('--stage')
    parser.add_argument('--verbose', action='store_true')
    parser.add_argument('--jobs', action='store_true', help='plan: also print the job list with dependencies')
    args = parser.parse_args()
    cfg = read(args.settings)
    protocol = C.load_protocol(cfg)
    if args.mode == 'plan':
        print(C.plan_text(protocol, args.verbose, args.jobs))
        return
    if args.mode == 'check':
        missing = check_inputs(cfg, protocol)
        if missing:
            print('\n'.join(['MISSING:'] + missing))
            raise SystemExit(1)
        print('All inputs present')
        return
    if args.mode == 'summarize':
        for cid in args.case or [c['id'] for c in protocol['cases']]:
            root = croot(cfg, cid)
            if root.exists():
                print(cid, summarize(cfg, C.case_by_id(protocol, cid), root)['status'])
        print(study_table(cfg))
        return
    if not args.case:
        parser.error('--case is required for suite/all/worker')
    if str(C.CPU_V2) not in sys.path:
        sys.path.append(str(C.CPU_V2))
    if args.mode == 'worker':
        if len(args.case) != 1 or not args.stage:
            parser.error('worker needs exactly one --case and --stage')
        case = C.case_by_id(protocol, args.case[0])
        worker(cfg, case, croot(cfg, case['id']), args.stage)
        return
    statuses = {}
    for cid in args.case:
        case = C.case_by_id(protocol, cid)
        try:
            statuses[cid] = suite(cfg, case, args.settings.resolve())['status']
        except Exception as error:
            statuses[cid] = f'error: {error}'
            traceback.print_exc()
        print('CASE', cid, statuses[cid], flush=True)
        if args.mode == 'suite' or (statuses[cid] != 'passed' and cfg.get('stop_after_failed_case', True)):
            break
    study_table(cfg)
    write(C.study_root(cfg) / 'results' / f"status-{os.environ.get('SLURM_JOB_ID', 'local')}.json", statuses)
    print('STUDY', statuses, flush=True)
    if any(v != 'passed' for v in statuses.values()):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
