"""D-FINE deployment on WGISD: export with a native reference, CPU calibration, NNCF quantisation, held-out evaluation.

Adapted from cv/f0/deploy-runtime/deploy.py (YOLO26 CV study). Differences:
- the model is built from the run.yml of the training run with eval_spatial_size set to the export shape, loaded with the
  final-epoch EMA weights, and exported through a wrapper with fixed-size post-processing ([1, 300, 6], one input);
- the native reference is the PyTorch model behind the STOCK validation preprocessing (PIL bilinear resize, [0, 1]) and the
  stock post-processor; the deployed path uses OpenCV bilinear resize (adapter.py). The difference between the two is recorded
  and judged in the go/no-go summary; this script stops only when a stage cannot be completed at all;
- two INT8 graphs are built (int8: the study's standard NNCF call; int8t: the same with model_type=TRANSFORMER); a failure of
  either is recorded and does not stop the job; BF16 execution is recorded, not asserted;
- each export runs in its own process (D-FINE's configuration registry is process-global);
- every stage takes --set (declared in config.json) and reads the fold's rows from the YOLO26 CV study index. No test image.
"""
import argparse
import gzip
import json
from pathlib import Path
import shutil
import sys
import traceback
from common import RUNTIME, allocation, config, configs, gt_val, index, now, out_root, read, sha, the_set, tmp_root, train_dir, write

XML = {'fp32': 'fp32', 'bf16': 'fp32', 'int8': 'int8', 'int8t': 'int8t'}


def HW(key):
    return tuple(config()['shapes'][key])


def selected(name, e):
    folder = train_dir(name, e); receipt = read(folder / 'receipt.json'); r = receipt['selected']
    if receipt['status'] != 'passed' or receipt['arm'] != e['arm'] or receipt['selection'] != 'final-epoch EMA': raise ValueError(f'Invalid training receipt: {folder}')
    if sha(r['checkpoint']) != r['checkpoint_sha256'] or sha(folder / 'run.yml') != receipt['run_yml_sha256']: raise ValueError(f'Training outputs changed: {folder}')
    if not e.get('train') and (receipt['smoke'] or receipt['inner'] or receipt['fold'] != the_set(name)['fold']): raise ValueError('Not a fold run of this set')
    return folder, receipt


def load_image(row):
    from PIL import Image
    if sha(row['path']) != row['image_sha256']: raise ValueError('Image changed')
    with Image.open(row['path']) as src: image = src.convert('RGB')
    if image.size != (row['width'], row['height']): raise ValueError('Image dimensions differ')
    return image


def save_predictions(path, predictions):
    with gzip.open(path, 'wt') as f: json.dump(predictions, f, allow_nan=False)


def passed(folder, check):
    """True if the folder holds a passed receipt that still verifies; an unfinished folder is an error."""
    folder = Path(folder)
    if not folder.exists(): return False
    receipt = folder / 'receipt.json'
    if not receipt.exists(): raise ValueError(f'Unfinished folder without receipt, inspect before recovery: {folder}')
    r = read(receipt)
    if r.get('status') != 'passed' or not check(r): raise ValueError(f'Receipt does not verify: {folder}')
    print(f'{now()} skip verified {folder}', flush=True)
    return True


def export(name, only=None):
    """One process per (arm, shape): D-FINE keeps its configuration in a process-global dictionary, so a second model built in
    the same process would inherit keys of the first (seen as a state-dict shape mismatch for D-FINE-S built after D-FINE-N)."""
    if only is None:
        import subprocess
        allocation()
        for e, shape in configs(name):
            folder = out_root(name) / 'exports' / e['arm'] / shape
            if passed(folder, lambda r: sha(r['onnx']) == r['onnx_sha256']): continue
            subprocess.run([sys.executable, '-u', str(Path(__file__).resolve()), 'export', '--set', name, '--only', f"{e['arm']}:{shape}"], check=True)
        return
    hardware = allocation(); cfg = config(); s = the_set(name)
    sys.path[:0] = [cfg['repo'], str(RUNTIME / 'shims')]
    import copy
    import cv2, numpy as np, onnx, torch, yaml
    import onnxruntime as ort
    from torchvision.transforms.v2 import functional as TF
    from src.core import YAMLConfig
    import adapter
    from metrics import report
    torch.set_num_threads(4); cv2.setNumThreads(1)
    val = index(s['fold'])['val']; gt = gt_val(s['fold'])

    class Wrapper(torch.nn.Module):
        """Deployed D-FINE with fixed-size post-processing: [1, 300, 6] rows of x1, y1, x2, y2 (input pixels), score, label 0."""

        def __init__(self, model, h, w):
            super().__init__(); self.model = model
            self.register_buffer('scale', torch.tensor([w, h, w, h], dtype=torch.float32))

        def forward(self, images):
            out = self.model(images)
            logits, boxes = out['pred_logits'], out['pred_boxes']
            cx, cy, bw, bh = boxes.unbind(-1)
            xyxy = torch.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], dim=-1) * self.scale
            scores, order = torch.topk(logits.sigmoid().flatten(1), 300, dim=-1)   # one class: flat index = query index
            xyxy = xyxy.gather(1, order.unsqueeze(-1).repeat(1, 1, 4))
            return torch.cat([xyxy, scores.unsqueeze(-1), torch.zeros_like(scores).unsqueeze(-1)], dim=-1)

    def stock_input(image, hw):   # the repository's validation transform: Resize (PIL bilinear) + ConvertPILImage(scale=True)
        return TF.pil_to_tensor(TF.resize(image, list(hw))).float().div(255.)[None]

    todo = [(e, k) for e, k in configs(name) if f"{e['arm']}:{k}" == only]
    if len(todo) != 1: raise ValueError(f'Undeclared export: {only}')
    for e, shape in todo:
        H, W = HW(shape); folder = out_root(name) / 'exports' / e['arm'] / shape
        print(f'{now()} export {e["arm"]} {shape}', flush=True)
        tdir, receipt = selected(name, e); record = receipt['selected']
        folder.mkdir(parents=True, exist_ok=False)
        work = tmp_root() / f'export-{name}-{e["arm"]}-{shape}'; work.mkdir(parents=True, exist_ok=False)
        doc = yaml.safe_load((tdir / 'run.yml').read_text()); doc['eval_spatial_size'] = [H, W]; doc['output_dir'] = str(work / 'out')
        (work / 'export.yml').write_text(yaml.safe_dump(doc, sort_keys=False))
        ycfg = YAMLConfig(str(work / 'export.yml')); model = ycfg.model; post = ycfg.postprocessor.eval()
        state = torch.load(record['checkpoint'], map_location='cpu')['model']; own = model.state_dict()
        dropped = sorted(k for k in state if k in own and state[k].shape != own[k].shape)   # shape-dependent buffers, rebuilt for the export shape
        if any(k.split('.')[-1] not in ('anchors', 'valid_mask') for k in dropped) or (dropped and (H, W) == (640, 640)): raise ValueError(f'Unexpected shape mismatch: {dropped}')
        missing, unexpected = model.load_state_dict({k: v for k, v in state.items() if k not in dropped}, strict=False)
        if sorted(missing) != dropped or unexpected: raise ValueError(f'State dict differs: missing {missing}, unexpected {unexpected}')
        model.eval()
        if post.num_classes != 1 or post.num_top_queries != 300 or model.decoder.num_queries != 300 or tuple(model.decoder.eval_spatial_size) != (H, W): raise ValueError('Model contract differs')
        parameters = sum(p.numel() for p in model.parameters())
        # 1. native reference: PyTorch model, stock preprocessing, stock post-processor (all 300 rows, no clipping)
        predictions = []
        for row in val:
            image = load_image(row)
            try:
                with torch.inference_mode():
                    res = post(model(stock_input(image, (H, W))), torch.tensor([[row['width'], row['height']]]))[0]
                for (x1, y1, x2, y2), score, label in zip(res['boxes'].tolist(), res['scores'].tolist(), res['labels'].tolist()):
                    if label != 0 or not np.isfinite([x1, y1, x2, y2, score]).all(): raise ValueError('Invalid native detection')
                    if x2 > x1 and y2 > y1: predictions.append(dict(image_id=row['id'], category_id=1, bbox=[x1, y1, x2 - x1, y2 - y1], score=score))
            finally: image.close()
        save_predictions(folder / 'native-val.json.gz', predictions)
        native = report(gt, predictions, max(H, W)); write(folder / 'native-val.json', native)
        # 2. export the deployed form
        wrapper = Wrapper(copy.deepcopy(model).deploy(), H, W).eval()
        image = load_image(val[0])
        try: dummy = torch.from_numpy(adapter.preprocess(image, e['model'], [H, W]))
        finally: image.close()
        if tuple(dummy.shape) != (1, 3, H, W): raise ValueError('Adapter shape differs')
        with torch.inference_mode(): reference_out = wrapper(dummy).numpy()
        if reference_out.shape != (1, 300, 6): raise ValueError(f'Wrapper output shape {reference_out.shape}')
        target = folder / 'model.onnx'; kw = dict(input_names=['images'], output_names=['detections'], opset_version=cfg['opset'], do_constant_folding=True)
        try:
            torch.onnx.export(wrapper, (dummy,), str(target), dynamo=False, **kw); exporter = 'torchscript'; first_error = None
        except Exception as exc:   # recorded; the second exporter is the only alternative torch offers
            first_error = repr(exc); print(f'{now()} torchscript exporter failed: {first_error}', flush=True)
            if target.exists(): target.unlink()
            torch.onnx.export(wrapper, (dummy,), str(target), dynamo=True, **kw); exporter = 'dynamo'
        onnx.checker.check_model(str(target))
        options = ort.SessionOptions(); options.intra_op_num_threads = 4; options.inter_op_num_threads = 1
        session = ort.InferenceSession(str(target), options, providers=['CPUExecutionProvider']); feed = session.get_inputs()[0]
        if len(session.get_inputs()) != 1 or len(session.get_outputs()) != 1 or list(feed.shape) != [1, 3, H, W]: raise ValueError('ONNX input/output contract failed')
        first = session.run(None, {feed.name: dummy.numpy()})[0]
        if first.shape != (1, 300, 6): raise ValueError(f'ONNX output shape {first.shape}')
        score_diff = float(np.abs(np.sort(first[0, :, 4]) - np.sort(reference_out[0, :, 4])).max())
        box_diff = float(np.abs(first[0, :20, :4] - reference_out[0, :20, :4]).max())   # 20 highest-scoring rows, input pixels
        # 3. ONNX Runtime through the deployed adapter, and (diagnostic) with the stock input tensor
        ort_predictions = []; pil_predictions = []
        for row in val:
            image = load_image(row)
            try:
                out = session.run(None, {feed.name: adapter.preprocess(image, e['model'], [H, W])})
                ort_predictions.extend(adapter.prediction_rows(out, e['model'], [H, W], image, row['id'], [1]))
                out = session.run(None, {feed.name: stock_input(image, (H, W)).numpy()})
                pil_predictions.extend(adapter.prediction_rows(out, e['model'], [H, W], image, row['id'], [1]))
            finally: image.close()
        ort_report = report(gt, ort_predictions, max(H, W)); pil_report = report(gt, pil_predictions, max(H, W))
        save_predictions(folder / 'onnx-val.json.gz', ort_predictions); write(folder / 'onnx-val.json', ort_report); write(folder / 'onnx-stock-input-val.json', pil_report)
        del session; shutil.rmtree(work)
        ap = lambda r: 100 * r['metrics']['AP']
        training_ap = None if e.get('train') or (H, W) != (640, 640) else 100 * receipt['final']['val_AP']
        write(folder / 'receipt.json', dict(status='passed', set=name, arm=e['arm'], model=e['model'], shape=shape, input_hw=[H, W], checkpoint=record, training=str(tdir),
              onnx=str(target), onnx_sha256=sha(target), onnx_bytes=target.stat().st_size, exporter=exporter, torchscript_error=first_error, opset=cfg['opset'], parameters=parameters,
              rebuilt_buffers=dropped, native_val_AP=ap(native), onnx_val_AP=ap(ort_report), onnx_stock_input_val_AP=ap(pil_report),
              native_onnx_abs_AP_points=abs(ap(ort_report) - ap(native)), resize_effect_AP_points=ap(ort_report) - ap(pil_report), export_effect_AP_points=ap(pil_report) - ap(native),
              training_final_val_AP=training_ap, native_minus_training_AP_points=None if training_ap is None else ap(native) - training_ap,
              torch_onnx_max_abs_score_diff=score_diff, torch_onnx_max_abs_box_diff_top20_px=box_diff,
              versions=dict(torch=torch.__version__, onnx=onnx.__version__, onnxruntime=ort.__version__), hardware=hardware, finished_at=now()))
        print(f'{now()} exported {e["arm"]} {shape} via {exporter}: native {ap(native):.2f} onnx {ap(ort_report):.2f} stock-input {ap(pil_report):.2f}', flush=True)


def calibration_path(shape):
    return tmp_root() / 'calibration' / f'{shape}.npy'


def calibrate(name):
    allocation()
    import cv2, numpy as np, adapter
    cv2.setNumThreads(1)
    s = the_set(name); rows = index(s['fold'])['train']
    for shape in sorted({k for _, k in configs(name)}):
        target = calibration_path(shape); target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists(): raise ValueError('Calibration file exists in this job directory')
        stored = np.lib.format.open_memmap(target, mode='w+', dtype=np.uint8, shape=(len(rows), 3, *HW(shape)))
        for i, row in enumerate(rows):
            image = load_image(row)
            try:
                tensor = adapter.preprocess(image, 'dfine', list(HW(shape)))
                encoded = np.rint(tensor * 255).astype(np.uint8)
                if not np.array_equal(encoded.astype(np.float32) / 255., tensor): raise ValueError('Calibration encoding parity failed')
                stored[i] = encoded[0]
            finally: image.close()
        stored.flush(); del stored
        digest = sha(target); receipt = out_root(name) / 'calibration' / f'{shape}.json'
        if receipt.exists() and read(receipt)['sha256'] != digest: raise ValueError('Regenerated calibration buffer differs from the recorded one')
        write(receipt, dict(status='passed', shape=shape, sha256=digest, images=[r['stem'] for r in rows], split=f"fold-{s['fold']} training images only ({len(rows)})",
                            preprocessing='D-FINE adapter: direct OpenCV bilinear resize', encoding='uint8/255', exact_parity_frames=len(rows), storage='node-local, regenerated per job'))
        print(f'{now()} calibration {shape} {digest[:12]}', flush=True)


def quantize(name):
    hardware = allocation()
    import numpy as np, openvino as ov, nncf
    from collections import Counter
    import ov_backend
    s = the_set(name); train = index(s['fold'])['train']; stems = [r['stem'] for r in train]
    for e, shape in configs(name):
        folder = out_root(name) / 'deployment' / e['arm'] / shape
        if passed(folder, lambda r: all(sha(folder / n) == v['sha256'] for n, v in r['files'].items())): continue
        print(f'{now()} quantize {e["arm"]} {shape}', flush=True)
        receipt = read(out_root(name) / 'exports' / e['arm'] / shape / 'receipt.json')
        if receipt['status'] != 'passed' or sha(receipt['onnx']) != receipt['onnx_sha256']: raise ValueError('Export identity differs')
        cal = read(out_root(name) / 'calibration' / f'{shape}.json'); path = calibration_path(shape)
        if cal['status'] != 'passed' or cal['images'] != stems or sha(path) != cal['sha256']: raise ValueError('Calibration identity differs')
        stored = np.load(path, mmap_mode='r')
        if stored.dtype != np.uint8 or stored.shape != (len(train), 3, *HW(shape)): raise ValueError('Calibration shape/encoding differs')
        folder.mkdir(parents=True, exist_ok=False)
        converted = ov_backend.convert(receipt['onnx'], folder / 'fp32.xml')

        def transform(i):
            return np.ascontiguousarray(stored[i:i + 1]).astype(np.float32) / 255.
        variants = {}
        for variant, extra in (('int8', {}), ('int8t', {'model_type': nncf.ModelType.TRANSFORMER})):
            try:
                quantized = nncf.quantize(ov.Core().read_model(str(folder / 'fp32.xml')), nncf.Dataset(list(range(len(train))), transform), preset=nncf.QuantizationPreset.MIXED,
                                          target_device=nncf.TargetDevice.CPU, subset_size=len(train), fast_bias_correction=True, **extra)
                ov.save_model(quantized, str(folder / f'{variant}.xml'), compress_to_fp16=False)
                operations = Counter(op.get_type_name() for op in ov.Core().read_model(str(folder / f'{variant}.xml')).get_ops())
                if not operations['FakeQuantize']: raise ValueError('No quantization nodes')
                variants[variant] = dict(status='passed', operations=dict(operations))
            except Exception as exc:   # INT8 is reported, not gating: record and continue
                for suffix in ('.xml', '.bin'): (folder / f'{variant}{suffix}').unlink(missing_ok=True)
                variants[variant] = dict(status='failed', error=repr(exc), traceback=traceback.format_exc())
                print(f'{now()} {variant} failed: {exc!r}', flush=True)
        precisions = {}
        for precision in cfg_precisions():
            if precision in variants and variants[precision]['status'] != 'passed':
                precisions[precision] = dict(ok=False, reason='quantization failed'); continue
            try:
                runner = ov_backend.Runner(str(folder / f'{XML[precision]}.xml'), 4, 'bf16' if precision == 'bf16' else 'f32'); rt = runner.evidence['runtime']
                if precision == 'fp32': ok = not (rt['compute_int8_layers'] or rt['compute_bf16_layers'])
                elif precision == 'bf16': ok = bool(rt['compute_bf16_layers'])
                else: ok = bool(rt['compute_int8_layers'])
                precisions[precision] = dict(ok=ok, reason=None if ok else 'requested precision not executed', compiled=runner.evidence); del runner
            except Exception as exc:
                precisions[precision] = dict(ok=False, reason='compile failed', error=repr(exc), traceback=traceback.format_exc())
        if not precisions['fp32']['ok']: raise ValueError(f"FP32 graph does not compile or falls back: {precisions['fp32'].get('reason')}")
        del stored
        write(folder / 'receipt.json', dict(status='passed', set=name, arm=e['arm'], model=e['model'], shape=shape, hardware=hardware, conversion=converted,
              quantization=config()['quantization'], calibration_images=len(train), variants=variants, precisions=precisions,
              versions=dict(openvino=ov.__version__, nncf=nncf.__version__),
              files={p.name: dict(bytes=p.stat().st_size, sha256=sha(p)) for p in sorted(folder.iterdir()) if p.suffix in ('.xml', '.bin')}, finished_at=now()))
        print(f"{now()} quantized {e['arm']} {shape}: " + ', '.join(f"{k}={'ok' if v['ok'] else v['reason']}" for k, v in precisions.items()), flush=True)


def cfg_precisions():
    return config()['precisions']


def evaluate(name):
    hardware = allocation()
    import cv2, ov_backend, adapter
    from metrics import report
    cv2.setNumThreads(1)
    limit = config()['parity_max_AP_points']; s = the_set(name)
    val = index(s['fold'])['val']; gt = gt_val(s['fold'])
    for e, shape in configs(name):
        H, W = HW(shape); folder = out_root(name) / 'deployment' / e['arm'] / shape; receipt = read(folder / 'receipt.json')
        if receipt['status'] != 'passed': raise ValueError('Quantization stage not passed')
        native = read(out_root(name) / 'exports' / e['arm'] / shape / 'native-val.json')
        for precision in cfg_precisions():
            if not receipt['precisions'][precision]['ok']:
                print(f"{now()} skip {e['arm']} {shape} {precision}: {receipt['precisions'][precision]['reason']}", flush=True); continue
            output = folder / precision; xml = XML[precision] + '.xml'
            if passed(output, lambda r: r['xml_sha256'] == receipt['files'][xml]['sha256']): continue
            for suffix in ('.xml', '.bin'):
                if sha(folder / (XML[precision] + suffix)) != receipt['files'][XML[precision] + suffix]['sha256']: raise ValueError('IR identity differs')
            runner = ov_backend.Runner(str(folder / xml), 4, 'bf16' if precision == 'bf16' else 'f32')
            output.mkdir(exist_ok=False); predictions = []
            for row in val:
                image = load_image(row)
                try: predictions.extend(adapter.prediction_rows(runner(adapter.preprocess(image, e['model'], [H, W])), e['model'], [H, W], image, row['id'], [1]))
                finally: image.close()
            rep = report(gt, predictions, max(H, W))
            save_predictions(output / 'val-predictions.json.gz', predictions); write(output / 'val.json', rep)
            delta = 100 * (rep['metrics']['AP'] - native['metrics']['AP'])
            write(output / 'receipt.json', dict(status='passed', set=name, arm=e['arm'], model=e['model'], shape=shape, precision=precision, split='val', hardware=hardware,
                  report=rep, AP_points_vs_native=delta, parity_limit_AP_points=limit, parity_ok=abs(delta) <= limit if precision == 'fp32' else None,
                  execution=runner.evidence, xml_sha256=sha(folder / xml), finished_at=now()))
            print(f'{now()} evaluate {e["arm"]} {shape} {precision} AP {100 * rep["metrics"]["AP"]:.2f} ({delta:+.2f} vs native)', flush=True)
            del runner


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('mode', choices=['export', 'calibrate', 'quantize', 'evaluate']); p.add_argument('--set', required=True); p.add_argument('--only'); a = p.parse_args()
    if a.mode == 'export': export(a.set, a.only)
    else: {'calibrate': calibrate, 'quantize': quantize, 'evaluate': evaluate}[a.mode](a.set)
