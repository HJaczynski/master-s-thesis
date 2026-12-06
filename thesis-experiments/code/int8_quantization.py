"""Explicit Conv-only INT8 Q/DQ PTQ helpers; heavy imports are deferred."""
import json
import os
import re
from pathlib import Path

from run_baselines import digest, write_json

OPTIONS = {
    'ActivationSymmetric': True, 'WeightSymmetric': True,
    'CalibTensorRangeSymmetric': True, 'CalibMovingAverage': False,
    'CalibStridedMinMax': 25, 'QuantizeBias': False,
    'AddQDQPairToWeight': True, 'QDQOpTypePerChannelSupportToAxis': {'Conv': 0},
}


def preprocess(image):
    import numpy as np
    from ultralytics.data.augment import LetterBox
    image = LetterBox(new_shape=(640, 640), auto=False, scale_fill=False, scaleup=True)(image=image)
    return np.ascontiguousarray(image[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255.0


def audit_qdq(model, eligible):
    import numpy as np
    from onnx import numpy_helper
    initializers = {item.name: numpy_helper.to_array(item) for item in model.graph.initializer}
    producers = {output: node for node in model.graph.node for output in node.output}
    nodes = {node.name: node for node in model.graph.node}
    scales = []
    for node in model.graph.node:
        if node.op_type not in ('QuantizeLinear', 'DequantizeLinear'):
            continue
        scale = initializers[node.input[1]]
        zero = initializers[node.input[2]]
        if not np.isfinite(scale).all() or not (scale > 0).all() or zero.dtype != np.int8 or np.any(zero):
            raise ValueError(f'Invalid symmetric INT8 parameters: {node.name}')
        scales.append({'node': node.name, 'op': node.op_type, 'scale': scale.tolist(),
                       'zero_point': zero.tolist(),
                       'axis': next((a.i for a in node.attribute if a.name == 'axis'), None)})
    if not scales:
        raise ValueError('Quantization produced no Q/DQ nodes')
    for name in eligible:
        node = nodes[name]
        for index in (0, 1):
            dq = producers.get(node.input[index])
            if dq is None or dq.op_type != 'DequantizeLinear':
                raise ValueError(f'Missing Q/DQ for Conv {name} input {index}')
            scale = initializers[dq.input[1]]
            if index == 0 and scale.size != 1:
                raise ValueError('Activations must use per-tensor scales')
            if index == 1:
                axis = next((a.i for a in dq.attribute if a.name == 'axis'), None)
                if scale.ndim != 1 or axis != 0:
                    raise ValueError('Convolution weights must use per-channel axis 0')
    return {'eligible_conv_nodes': eligible, 'qdq_nodes': scales}


def collect_histograms_bounded(calibrator, reader, original_collect):
    """Merge one image at a time into ORT's histogram collector to bound RAM."""
    class SingleImage:
        def __init__(self, batch):
            self.batch = batch
        def get_next(self):
            batch, self.batch = self.batch, None
            return batch
    count = 0
    while True:
        batch = reader.get_next()
        if batch is None:
            break
        original_collect(calibrator, SingleImage(batch))
        count += 1
    if count == 0:
        raise ValueError('No histogram calibration images')


def quantize(source, output, manifest_path, images_dir, image_report, excluded_conv_nodes=(), calibration_method='minmax', percentile=99.99, calibration_count=500):
    import cv2
    import numpy as np
    import onnx
    import onnxruntime as ort
    from onnxruntime.quantization import CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType, quantize_static

    methods = {'minmax': CalibrationMethod.MinMax, 'entropy': CalibrationMethod.Entropy, 'percentile': CalibrationMethod.Percentile}
    if calibration_method not in methods or not 0 < percentile < 100:
        raise ValueError('Invalid calibration method or percentile')
    options = dict(OPTIONS)
    if calibration_method != 'minmax':
        options.pop('CalibStridedMinMax')
        options.pop('CalibMovingAverage')
    if calibration_method == 'percentile':
        options['CalibPercentile'] = percentile
    output.mkdir(parents=True, exist_ok=False)
    manifest = json.loads(manifest_path.read_text())
    if manifest.get('split') != 'calibration' or manifest.get('source') != 'train2017' or manifest.get('count') != 500:
        raise ValueError('PTQ requires the frozen 500-image train2017 calibration split')
    selected = manifest['images']
    if len(selected) != 500 or len({x['id'] for x in selected}) != 500:
        raise ValueError('Calibration manifest size/uniqueness mismatch')
    if not 1 <= calibration_count <= 500:
        raise ValueError('Calibration count must be between 1 and 500')
    selected = selected[:calibration_count]
    image_hashes = {x['id']: x['sha256'] for x in json.loads(image_report.read_text())['images']}
    graph = onnx.load(str(source))
    inits = {x.name for x in graph.graph.initializer}
    eligible = [n.name for n in graph.graph.node if n.op_type == 'Conv' and n.input[1] in inits]
    if not eligible or len(set(eligible)) != len(eligible) or '' in eligible:
        raise ValueError('Expected uniquely named constant-weight Conv nodes')
    all_eligible = list(eligible)
    excluded = set(excluded_conv_nodes)
    if not excluded <= set(eligible):
        raise ValueError(f'Excluded nodes are not eligible Conv nodes: {sorted(excluded - set(eligible))}')
    eligible = [name for name in eligible if name not in excluded]
    if not eligible:
        raise ValueError('A mixed-precision candidate must retain INT8 Conv nodes')
    inputs = [x for x in graph.graph.input if x.name not in inits]
    if len(inputs) != 1 or [d.dim_value for d in inputs[0].type.tensor_type.shape.dim] != [1, 3, 640, 640]:
        raise ValueError('Expected static batch-1 640-square input')

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.position = 0
            self.stop = len(selected)
            self.seen = []

        def __len__(self):
            return len(selected)

        def set_range(self, start_index, end_index):
            self.position, self.stop = start_index, end_index

        def get_next(self):
            if self.position == self.stop:
                return None
            item = selected[self.position]
            path = images_dir / item['file_name']
            if digest(path) != image_hashes[item['id']]:
                raise ValueError(f'Image changed after preparation: {path}')
            image = cv2.imread(str(path))
            if image is None or image.shape[:2] != (item['height'], item['width']):
                raise ValueError(f'Cannot decode calibration image: {path}')
            tensor = preprocess(image)
            if tensor.shape != (1, 3, 640, 640) or not np.isfinite(tensor).all():
                raise ValueError('Invalid calibration tensor')
            self.position += 1
            self.seen.append(item['id'])
            if self.position % 25 == 0 or self.position == len(selected):
                print(f'Calibration {self.position}/{len(selected)}', flush=True)
            return {inputs[0].name: tensor}

    reader = Reader()
    # Bound ORT threads to the allocation, including its augmented calibration session.
    from onnxruntime.quantization.calibrate import CalibraterBase, HistogramCalibrater
    original_create = CalibraterBase.create_inference_session
    original_collect = HistogramCalibrater.collect_data

    def create_session(calibrator):
        options = ort.SessionOptions()
        options.intra_op_num_threads = int(os.environ.get('SLURM_CPUS_PER_TASK', '4'))
        options.inter_op_num_threads = 1
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        calibrator.infer_session = ort.InferenceSession(
            str(calibrator.augmented_model_path), sess_options=options,
            providers=calibrator.execution_providers)

    destination = output / 'quantized.onnx'
    scheme = {'method': 'symmetric ' + methods[calibration_method].name, 'operators': ['Conv'], 'activation': 'signed INT8 per tensor',
              'weights': 'signed INT8 per output channel, axis 0', 'bias': 'FP32',
              'fallback': 'FP32; no FP16 tactics requested', 'extra_options': options,
              'histogram_collection': 'one image per merge, frozen manifest order' if calibration_method != 'minmax' else None,
              'preprocessing': 'Ultralytics LetterBox 640 auto=False; BGR to RGB; NCHW FP32 /255',
              'onnxruntime': ort.__version__, 'source_sha256': digest(source),
              'manifest_sha256': digest(manifest_path), 'calibration_image_count': len(selected),
              'eligible_conv_nodes': eligible,
              'all_eligible_conv_nodes': all_eligible, 'excluded_conv_nodes': sorted(excluded)}
    write_json(output / 'scheme.json', scheme)
    CalibraterBase.create_inference_session = create_session
    if calibration_method != 'minmax':
        HistogramCalibrater.collect_data = lambda calibrator, data: collect_histograms_bounded(calibrator, data, original_collect)
    try:
        quantize_static(str(source), str(destination), reader, quant_format=QuantFormat.QDQ,
                        op_types_to_quantize=['Conv'], nodes_to_quantize=eligible,
                        nodes_to_exclude=sorted(excluded), per_channel=True,
                        activation_type=QuantType.QInt8, weight_type=QuantType.QInt8,
                        calibrate_method=methods[calibration_method], calibration_providers=['CPUExecutionProvider'],
                        extra_options=options)
    finally:
        CalibraterBase.create_inference_session = original_create
        HistogramCalibrater.collect_data = original_collect
    if reader.seen != [x['id'] for x in selected]:
        raise ValueError('Calibrator did not consume exactly the frozen calibration images')
    quantized = onnx.load(str(destination))
    # Preserve the original detector metadata for the TensorRT wrapper.
    del quantized.metadata_props[:]
    quantized.metadata_props.extend(graph.metadata_props)
    onnx.checker.check_model(quantized)
    audit = audit_qdq(quantized, eligible)
    # Excluded operations must retain their original floating-point weights.
    original_nodes = {n.name: n for n in graph.graph.node}
    original_weights = {w.name: w for w in graph.graph.initializer}
    new_nodes = {n.name: n for n in quantized.graph.node}
    new_weights = {w.name: w for w in quantized.graph.initializer}
    for name in excluded:
        weight = original_nodes[name].input[1]
        if (new_nodes[name].input[1] != weight or weight not in new_weights
                or new_weights[weight].SerializeToString() != original_weights[weight].SerializeToString()):
            raise ValueError(f'Excluded Conv did not retain its FP32 weights: {name}')
    onnx.save(quantized, str(destination))
    write_json(output / 'quantization.json', {**audit, 'image_ids': reader.seen,
                                             'quantized_sha256': digest(destination), **scheme})


def precision_evidence(inspection, eligible_conv_nodes=()):
    """Tensor format evidence, not a claim of kernel arithmetic or FLOP coverage."""
    layers = inspection.get('Layers', [])
    eligible = set(eligible_conv_nodes)
    evidence = []
    compute = []
    mapped = []
    for layer in layers:
        formats = [str(t.get('Format/Datatype', '')) for key in ('Inputs', 'Outputs')
                   for t in layer.get(key, []) if isinstance(t, dict)]
        # UInt8 scratch/cache buffers must never count as signed INT8 tensors.
        signed = [f for f in formats if re.search(r'\bint8\b', f, flags=re.IGNORECASE)]
        lineage = set(re.findall(r'\[ONNX Layer: ([^\]]+)\]', str(layer.get('Metadata', ''))))
        matched = sorted(eligible & lineage)
        row = {'name': layer.get('Name'), 'type': layer.get('LayerType'),
               'formats': sorted(set(formats)), 'signed_int8_formats': sorted(set(signed)),
               'matched_conv_nodes': matched}
        if matched:
            mapped.append(row)
        if signed:
            evidence.append(row)
            layer_type = str(layer.get('LayerType', '')).lower()
            signed_input = any(re.search(r'\bint8\b', str(t.get('Format/Datatype', '')), re.IGNORECASE)
                               for t in layer.get('Inputs', []) if isinstance(t, dict))
            direct_compute = any(t in layer_type for t in ('convolution', 'matrixmultiply', 'gemm'))
            # The compiler reports these Conv operations as correlation layers.
            # Require exact source-Conv provenance as well as signed INT8 inputs.
            # Generic kgen nodes can be quantizers or moves with Conv metadata;
            # their provenance alone does not establish convolution arithmetic.
            compiler_compute = layer_type == 'correlation' and bool(matched)
            if signed_input and (direct_compute or compiler_compute):
                compute.append(row)
    return {'total_inspected_layers': len(layers), 'int8_tensor_layers': evidence,
            'int8_compute_layer_candidates': compute,
            'conv_mapped_layers': mapped,
            'note': 'Layer I/O format evidence; not an arithmetic/FLOP coverage percentage'}


def build_qdq(source, output, engine_name='yolo26s.engine'):
    import onnx
    import torch
    import tensorrt as trt
    from run_tensorrt import decode_metadata, validate_export_metadata
    if Path(engine_name).name != engine_name or not engine_name.endswith('.engine'):
        raise ValueError('Expected a plain .engine output file name')
    output.mkdir(parents=True, exist_ok=False)
    torch.cuda.set_device(0)
    graph = onnx.load(str(source))
    metadata = decode_metadata({x.key: x.value for x in graph.metadata_props})
    validate_export_metadata(metadata)
    metadata['args']['quantize'] = 8
    logger = trt.Logger(trt.Logger.INFO)
    trt.init_libnvinfer_plugins(logger, '')
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(source)):
        raise RuntimeError('\n'.join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
    config.clear_flag(trt.BuilderFlag.TF32)
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    # Q/DQ specifies precision. Do not set INT8/FP16 builder flags or calibrators.
    request = {'onnx_sha256': digest(source), 'tensorrt': trt.__version__,
               'gpu': torch.cuda.get_device_name(0), 'strongly_typed': True,
               'builder_flags': config.flags, 'precision': 'explicit INT8 Q/DQ with FP32 fallback', 'tf32': False}
    write_json(output / 'build-request.json', request)
    payload = builder.build_serialized_network(network, config)
    if payload is None:
        raise RuntimeError('TensorRT Q/DQ build failed')
    header = json.dumps(metadata).encode()
    engine_path = output / engine_name
    engine_path.write_bytes(len(header).to_bytes(4, 'little', signed=True) + header + bytes(payload))
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(payload)
    if engine is None:
        raise RuntimeError('Cannot deserialize Q/DQ engine')
    raw = engine.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON)
    (output / 'inspection.json').write_text(raw, encoding='utf-8')
    evidence = precision_evidence(json.loads(raw), [node.name for node in graph.graph.node if node.op_type == 'Conv'])
    write_json(output / 'precision-evidence.json', evidence)
    write_json(output / 'build.json', {**request, 'engine_sha256': digest(engine_path),
               'io': [{'name': engine.get_tensor_name(i),
                       'shape': list(engine.get_tensor_shape(engine.get_tensor_name(i))),
                       'dtype': str(engine.get_tensor_dtype(engine.get_tensor_name(i)))}
                      for i in range(engine.num_io_tensors)]})
    if not evidence['int8_compute_layer_candidates']:
        raise RuntimeError('No INT8 compute-layer format evidence; inspect inspection.json before claiming INT8')
