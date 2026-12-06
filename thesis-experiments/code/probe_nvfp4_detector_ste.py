"""Check trainable attention-only FP4 adapter against saved native detector engines on eight dev images."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import types

from probe_nvfp4_ste import fake_fp4_dequant
from run_baselines import digest, write_json


def install_adapter(model, calibration):
    from ultralytics.nn.modules.block import Attention

    selected = [(name, module) for name, module in model.named_modules()
                if isinstance(module, Attention)]
    if len(selected) != 2 or len(calibration['scales']) != 4:
        raise ValueError(f'Expected exactly two attention modules / four MatMuls, found {selected}')
    mapping = {}
    for name, module in selected:
        block = '10' if name.startswith('model.10.') else '22' if name.startswith('model.22.') else None
        if block is None or block in mapping:
            raise ValueError('Unexpected attention module location: ' + name)
        keys = [key for key in calibration['scales'] if key.startswith('/model/model.' + block + '/')]
        if len(keys) != 2:
            raise ValueError('Could not uniquely map module ' + name)
        first = next(key for key in keys if key.endswith('/MatMul'))
        second = next(key for key in keys if key.endswith('/MatMul_1'))
        module.fp4_scales = (calibration['scales'][first], calibration['scales'][second])
        module.fp4_forward_calls = 0

        def forward(self, x):
            self.fp4_forward_calls += 1
            batch, channels, height, width = x.shape
            positions = height * width
            qkv = self.qkv(x)
            q, k, v = qkv.view(batch, self.num_heads,
                               self.key_dim * 2 + self.head_dim, positions).split(
                                   [self.key_dim, self.key_dim, self.head_dim], dim=2)
            first_scales, second_scales = self.fp4_scales
            left = fake_fp4_dequant((q * self.scale).transpose(-2, -1), first_scales[0], -1)
            right = fake_fp4_dequant(k, first_scales[1], -2)
            attention = (left @ right).softmax(dim=-1)
            left = fake_fp4_dequant(v, second_scales[0], -1)
            right = fake_fp4_dequant(attention.transpose(-2, -1), second_scales[1], -2)
            result = (left @ right).view(batch, channels, height, width)
            result = result + self.pe(v.reshape(batch, channels, height, width))
            return self.proj(result)

        module.forward = types.MethodType(forward, module)
        mapping[block] = {'module': name, 'matmuls': [first, second],
                          'scales': module.fp4_scales, 'object': module}
    return mapping


def overlap(reference, candidate, threshold=.9):
    """Greedy same-class IoU match of high-confidence decoded detections."""
    import torch

    ref = reference[reference[:, 4] >= .25]
    other = candidate[candidate[:, 4] >= .25]
    available = set(range(len(other)))
    matched = []
    for row in ref:
        best_index, best_iou = None, 0.
        for index in available:
            rival = other[index]
            if int(row[5]) != int(rival[5]):
                continue
            x1 = max(float(row[0]), float(rival[0]))
            y1 = max(float(row[1]), float(rival[1]))
            x2 = min(float(row[2]), float(rival[2]))
            y2 = min(float(row[3]), float(rival[3]))
            intersection = max(0., x2 - x1) * max(0., y2 - y1)
            area_a = max(0., float(row[2] - row[0])) * max(0., float(row[3] - row[1]))
            area_b = max(0., float(rival[2] - rival[0])) * max(0., float(rival[3] - rival[1]))
            iou = intersection / max(area_a + area_b - intersection, 1e-12)
            if iou > best_iou:
                best_index, best_iou = index, iou
        if best_index is not None and best_iou >= threshold:
            available.remove(best_index)
            matched.append(best_iou)
    return {'reference': len(ref), 'candidate': len(other), 'matched': len(matched),
            'mean_matched_iou': sum(matched) / len(matched) if matched else None}


def run(args):
    import cv2
    import torch
    from ultralytics import YOLO
    from int8_quantization import preprocess

    if not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError('Run in a one-GPU Slurm allocation')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    cv2.setNumThreads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    calibration = json.loads(args.calibration.read_text())
    manifest = json.loads(args.manifest.read_text())
    image_report = json.loads(args.image_report.read_text())
    if manifest['source'] != 'train2017' or manifest['split'] != 'development' or len(manifest['images']) != 1000:
        raise ValueError('Expected frozen train2017 development-1000 manifest')
    records = {row['id']: row for row in image_report['images']}
    items = manifest['images'][:8]
    if len({row['id'] for row in items}) != 8 or set(calibration['image_ids']) & {row['id'] for row in items}:
        raise ValueError('Selected images overlap calibration or have duplicate IDs')
    report = {'status': 'running', 'scope': __doc__, 'selected_ids': [x['id'] for x in items],
              'weights_sha256': digest(args.weights), 'calibration_sha256': digest(args.calibration),
              'fp4_engine_sha256': digest(args.fp4_engine), 'fp32_engine_sha256': digest(args.fp32_engine),
              'manifest_sha256': digest(args.manifest), 'script_sha256': digest(__file__), 'images': []}
    write_json(args.output / 'summary.json', report)
    try:
        fake = YOLO(str(args.weights), task='detect')
        control = YOLO(str(args.fp32_engine), task='detect')
        native = YOLO(str(args.fp4_engine), task='detect')
        settings = dict(device=0, imgsz=640, rect=False, quantize=32, nms=True,
                        conf=.001, iou=.7, max_det=100, verbose=False, save=False)
        # YOLO.predict builds a separate fused AutoBackend. Patch that exact
        # object rather than the original checkpoint object on fake.model.
        first_path = args.images / items[0]['file_name']
        if digest(first_path) != records[items[0]['id']]['sha256']:
            raise ValueError('First image hash mismatch')
        first_image = cv2.imread(str(first_path))
        fake.predict(first_image, **settings)
        detector = fake.predictor.model.model
        mapping = install_adapter(detector, calibration)
        report['mapping'] = {key: {k: v for k, v in row.items() if k != 'object'}
                             for key, row in mapping.items()}
        for item in items:
            path = args.images / item['file_name']
            if digest(path) != records[item['id']]['sha256']:
                raise ValueError('Image hash mismatch: ' + item['file_name'])
            image = cv2.imread(str(path))
            if image is None or list(image.shape[:2]) != [item['height'], item['width']]:
                raise ValueError('Image decode failure')
            fp4_boxes = native.predict(image, **settings)[0].boxes.data.cpu()
            fp32_boxes = control.predict(image, **settings)[0].boxes.data.cpu()
            fake_boxes = fake.predict(image, **settings)[0].boxes.data.cpu()
            if not all(torch.isfinite(x).all() for x in (fp4_boxes, fp32_boxes, fake_boxes)):
                raise ValueError('Nonfinite decoded detections')
            row = {'image_id': item['id'], 'sha256': digest(path),
                   'native_vs_fake': overlap(fp4_boxes, fake_boxes),
                   'fp32_vs_fake': overlap(fp32_boxes, fake_boxes),
                   'native_vs_fp32': overlap(fp4_boxes, fp32_boxes)}
            report['images'].append(row)
            write_json(args.output / 'summary.json', report)
            print(f'IMAGE {len(report["images"])}/8: {json.dumps(row)}', flush=True)
        counts = {key: sum(row[key]['matched'] for row in report['images']) /
                  max(1, sum(row[key]['reference'] for row in report['images']))
                  for key in ('native_vs_fake', 'native_vs_fp32')}
        report['match_fraction'] = counts
        report['native_minus_control_match_delta'] = counts['native_vs_fake'] - counts['native_vs_fp32']
        if sum(row['native_vs_fake']['reference'] for row in report['images']) == 0:
            raise ValueError('No high-confidence native detections for comparison')
        report['inference_forward_calls'] = {key: row['object'].fp4_forward_calls
                                             for key, row in mapping.items()}
        if not all(calls >= 8 for calls in report['inference_forward_calls'].values()):
            raise ValueError('Predictor did not invoke the patched attention modules')
        # Use a fresh checkpoint for gradients: predictor warmup creates
        # inference-mode anchor tensors that cannot participate in backward.
        trainable = YOLO(str(args.weights), task='detect').model.to('cuda').eval()
        training_mapping = install_adapter(trainable, calibration)
        trainable.zero_grad(set_to_none=True)
        # Ultralytics loads inference checkpoints with frozen parameters.
        # Enable only the two mapped attention QKV weights for this probe.
        for row in training_mapping.values():
            row['object'].qkv.conv.weight.requires_grad_(True)
        sample = cv2.imread(str(args.images / items[0]['file_name']))
        tensor = torch.from_numpy(preprocess(sample)).to('cuda')
        activations = []
        handles = [row['object'].register_forward_hook(
            lambda _module, _inputs, output: activations.append(output))
            for row in training_mapping.values()]
        try:
            with torch.enable_grad():
                trainable(tensor)
                if len(activations) != 2 or not all(value.requires_grad for value in activations):
                    raise ValueError('Expected two differentiable attention outputs: '
                                     + str((len(activations), [x.requires_grad for x in activations])))
                sum(value.float().square().mean() for value in activations).backward()
        finally:
            for handle in handles:
                handle.remove()
        report['gradients'] = {}
        for key, row in training_mapping.items():
            grad = row['object'].qkv.conv.weight.grad
            report['gradients'][key] = {'finite': grad is not None and bool(torch.isfinite(grad).all()),
                                         'nonzero': grad is not None and bool(torch.count_nonzero(grad) > 0),
                                         'forward_calls': row['object'].fp4_forward_calls}
        if not all(x['finite'] and x['nonzero'] and x['forward_calls'] >= 1
                   for x in report['gradients'].values()):
            raise ValueError('Attention mapping/gradient gate failed')
        report['decoded_parity_gate'] = 'passed' if report['native_minus_control_match_delta'] >= -.05 else 'failed'
        report['status'] = 'passed' if report['decoded_parity_gate'] == 'passed' else 'failed'
        report['note'] = 'Eight-image decoded-output and gradient probe only; no optimizer steps, export, AP or latency claim.'
    except Exception as exc:
        report.update(status='failed', error=str(exc))
        raise
    finally:
        write_json(args.output / 'summary.json', report)
        print(json.dumps(report, indent=2), flush=True)
        print('RESULTS:', args.output, flush=True)
    if report['status'] != 'passed':
        raise SystemExit('Decoded native-FP4 versus fake-FP4 screen failed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('calibration', 'weights', 'fp4_engine', 'fp32_engine', 'manifest',
                'image_report', 'images', 'output'):
        parser.add_argument('--' + key.replace('_', '-'), type=Path, required=True)
    run(parser.parse_args())
