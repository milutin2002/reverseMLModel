import os

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.transformers.float16 import convert_float_to_float16

from info_model import load_feeds, random_feeds


def count_types(model):
    counts = {}
    for t in model.graph.initializer:
        name = onnx.TensorProto.DataType.Name(t.data_type).lower()
        counts[name] = counts.get(name, 0) + 1
    return counts


def convert_fp16(src_path, dst_path):
    """Save an fp16 copy of an ONNX model; its float inputs, weights and outputs become fp16."""
    model = onnx.load(src_path)
    before = count_types(model)
    model = convert_float_to_float16(model, keep_io_types=False)
    onnx.save(model, dst_path)
    print(f"  weights: {before} -> {count_types(model)}")
    print(f"  size: {os.path.getsize(src_path) / 1e6:.1f} MB -> {os.path.getsize(dst_path) / 1e6:.1f} MB")


def run(model_path, input_path):
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = ort.InferenceSession(model_path, opts, providers=["CPUExecutionProvider"])
    feeds = load_feeds(input_path, session) if input_path else random_feeds(session)
    return session.run(None, feeds)


def compare(src_path, dst_path, input_path=None):
    """Print how far the fp16 outputs are from the fp32 ones."""
    for i, (a, b) in enumerate(zip(run(src_path, input_path), run(dst_path, input_path))):
        if not np.issubdtype(a.dtype, np.floating):
            continue
        a, b = a.astype(np.float64), b.astype(np.float64)
        if not np.isfinite(b).all():
            print(f"  output {i} {list(b.shape)}: NaN or inf in fp16, values overflow")
            continue
        diff, rel = np.abs(a - b).max(), np.linalg.norm(a - b) / max(np.linalg.norm(a), 1e-12)
        print(f"  output {i} {list(b.shape)}: max diff vs fp32 {diff:.2e}, relative error {rel:.2%}")
