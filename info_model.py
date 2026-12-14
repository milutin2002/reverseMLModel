import ast
import os

import numpy as np
import cv2 as cv

import onnx
import onnxruntime as ort
from onnx import helper, numpy_helper, shape_inference

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def attr_value(a):
    v = helper.get_attribute_value(a)
    if isinstance(v, onnx.TensorProto):  # describe it, without its raw bytes
        return {"shape": list(v.dims), "dtype": dtype_name(v.data_type)}
    return v.decode() if isinstance(v, bytes) else v


def dims(shape_proto):
    return [d.dim_value or d.dim_param or "?" for d in shape_proto.dim]


def dtype_name(elem_type):
    return onnx.TensorProto.DataType.Name(elem_type).lower() if elem_type else None


def safe_name(name):
    return name.replace("/", "_").replace(":", "_")


def load_model(path):
    model = shape_inference.infer_shapes(onnx.load(path))
    return model.graph


def load_constants(g):
    constants = {}
    for n in g.node:
        if n.op_type == "Constant":
            for a in n.attribute:
                if a.name == "value":
                    arr = numpy_helper.to_array(a.t)
                    constants[n.output[0]] = {
                        "shape": list(a.t.dims),
                        "dtype": dtype_name(a.t.data_type),
                        "value": arr.ravel().tolist() if arr.size <= 8 else None,
                    }
    return constants


def get_weights(g):
    return ({t.name: numpy_helper.to_array(t) for t in g.initializer},
            {t.name: dtype_name(t.data_type) for t in g.initializer})


def operand(name, weights, weight_dtypes, dim_info, constants, graph_inputs):
    if name in weights:
        w = weights[name]
        return {"name": name, "kind": "weight", "shape": list(w.shape), "dtype": weight_dtypes.get(name),
                "value": w.ravel().tolist() if w.size <= 8 else None}
    if name in constants:
        c = constants[name]
        return {"name": name, "kind": "constant", "shape": c["shape"], "dtype": c["dtype"],
                "value": c["value"]}
    shape, dtype = dim_info.get(name, (None, None))
    kind = "input" if name in graph_inputs else "activation"
    return {"name": name, "kind": kind, "shape": shape, "dtype": dtype, "value": None}


def module_path(n):
    for p in n.metadata_props:
        if p.key == "pkg.torch.onnx.name_scopes":
            scopes = ast.literal_eval(p.value)
            parts, prev = [], ""
            for s in scopes[1:-1]:
                parts.append(s[len(prev) + 1:] if prev else s)
                prev = s
            return "/" + "/".join(parts + [scopes[-1]])
    return n.name


def module_name(n):
    """Dotted PyTorch module of a node: /model.22/cv2.0/cv2.0.0/conv/Conv -> model.22.cv2.0.0.conv"""
    scopes = module_path(n).strip("/").split("/")[:-1]
    names = []
    for prev, s in zip([None] + scopes, scopes):
        # children of a Sequential repeat the parent's name (cv2.0/cv2.0.0)
        if prev is not None and s.startswith(prev + "."):
            names.pop()
        names.append(s)
    return ".".join(names)


def in_part(n, part):
    return (module_name(n) + ".").startswith(part + ".")


def load_tensor_info(g):
    dim_info = {}
    for vi in [*g.input, *g.value_info, *g.output]:
        tt = vi.type.tensor_type
        dim_info[vi.name] = (dims(tt.shape), dtype_name(tt.elem_type))

    weights, weight_dtypes = get_weights(g)
    constants = load_constants(g)
    graph_inputs = {i.name for i in g.input if i.name not in weights}

    def op(x):
        return operand(x, weights, weight_dtypes, dim_info, constants, graph_inputs)

    records = []
    for i, n in enumerate(g.node):
        records.append({
            "index": i,
            "name": n.name,
            "op_type": n.op_type,
            "path": module_path(n),
            "attrs": {a.name: attr_value(a) for a in n.attribute},
            "inputs": [op(x) for x in n.input if x],
            "outputs": [op(x) for x in n.output if x],
        })
    return records


def save_weights(g, path):
    """Save every weight to one .npz."""
    np.savez(path, **{safe_name(w.name): numpy_helper.to_array(w) for w in g.initializer})


# ---------------------------------------------------------------- inputs

NP_DTYPES = {
    "tensor(float)": np.float32, "tensor(float16)": np.float16, "tensor(double)": np.float64,
    "tensor(int64)": np.int64, "tensor(int32)": np.int32, "tensor(int8)": np.int8,
    "tensor(uint8)": np.uint8, "tensor(bool)": np.bool_,
}


def concrete_shape(shape):
    # dynamic dims (None / "batch") -> 1
    return [d if isinstance(d, int) and d > 0 else 1 for d in shape]


def load_image(path, inp):
    shape = concrete_shape(inp.shape)
    nchw = len(shape) == 4 and shape[1] in (1, 3)
    c, h, w = (shape[1], shape[2], shape[3]) if nchw else (shape[3], shape[1], shape[2])
    img = cv.imread(path, cv.IMREAD_GRAYSCALE if c == 1 else cv.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"cannot read image {path}")
    img = cv.resize(img, (w, h))
    if c == 1:
        img = img[:, :, None]
    else:
        img = img[:, :, ::-1]  # BGR -> RGB
    x = img.astype(np.float32) / 255.0
    if nchw:
        x = x.transpose(2, 0, 1)
    return x[None].astype(NP_DTYPES.get(inp.type, np.float32))


def load_feeds(path, session):
    """Build an input feed dict for one input file (.npy, .npz or image)."""
    inputs = session.get_inputs()
    ext = os.path.splitext(path)[1].lower()
    if ext == ".npz":
        data = np.load(path)
        # cast, so inputs saved for an fp32 model also work with its fp16 copy
        return {i.name: data[i.name].astype(NP_DTYPES.get(i.type, data[i.name].dtype)) for i in inputs}
    if len(inputs) != 1:
        raise ValueError(f"{path}: model has {len(inputs)} inputs, use an .npz with keys "
                         f"{[i.name for i in inputs]}")
    inp = inputs[0]
    if ext == ".npy":
        return {inp.name: np.load(path).astype(NP_DTYPES.get(inp.type, np.float32))}
    if ext in IMAGE_EXTS:
        return {inp.name: load_image(path, inp)}
    raise ValueError(f"unsupported input file {path}")


def random_feeds(session, seed=0):
    rng = np.random.default_rng(seed)
    feeds = {}
    for i in session.get_inputs():
        dt = NP_DTYPES.get(i.type, np.float32)
        shape = concrete_shape(i.shape)
        if np.issubdtype(dt, np.floating):
            feeds[i.name] = rng.random(shape).astype(dt)
        else:
            feeds[i.name] = np.zeros(shape, dtype=dt)
    return feeds


def capture_session(model_path, part=None):
    """Session that exposes every node output (or only those inside `part`) as a graph output."""
    model = onnx.load(model_path)
    out_names = [o.name for o in model.graph.output]
    all_outs = [(node, out) for node in model.graph.node for out in node.output if out]
    # keep the whole-model index, so a part's files are numbered like a full capture
    node_outs = [(i, node.op_type, out) for i, (node, out) in enumerate(all_outs)
                 if part is None or in_part(node, part)]
    if not node_outs:
        raise SystemExit(f"{model_path}: no nodes in part '{part}', see `make parts` for names")

    existing = set(out_names)
    for _, _, name in node_outs:
        if name not in existing:
            model.graph.output.append(onnx.ValueInfoProto(name=name))
            existing.add(name)

    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = ort.InferenceSession(model.SerializeToString(), opts, providers=["CPUExecutionProvider"])
    return session, node_outs, out_names


def save_intermediates(session, node_outs, out_names, feeds, inter_dir, output_dir):
    """Pass output_dir=None to skip saving the model outputs."""
    os.makedirs(inter_dir, exist_ok=True)

    names = [n for _, _, n in node_outs]
    results = dict(zip(names, session.run(names, feeds)))

    np.savez(os.path.join(inter_dir, "intermediates.npz"),
             **{f"{i:05d}_{op}_{safe_name(name)}": results[name] for i, op, name in node_outs})

    if output_dir is None:
        return
    os.makedirs(output_dir, exist_ok=True)
    missing = [n for n in out_names if n not in results]
    if missing:  # graph outputs that are also graph inputs/initializers
        results.update(zip(missing, session.run(missing, feeds)))
    for name in out_names:
        np.save(os.path.join(output_dir, f"{safe_name(name)}.npy"), results[name])
