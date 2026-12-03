import ast

import onnx
from onnx import helper,numpy_helper, shape_inference


def attr_value(a):
    v = helper.get_attribute_value(a)
    return v.decode() if isinstance(v, bytes) else v

def dims(shape_proto):
    return [d.dim_value or d.dim_param or "?" for d in shape_proto.dim]

def dtype_name(elem_type):
    return onnx.TensorProto.DataType.Name(elem_type).lower() if elem_type else None

def load_model(name):
    model = shape_inference.infer_shapes(onnx.load("yolov8n.onnx"))
    g = model.graph
    return g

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



def operand(name,weights,shapes,weight_dtypes,dim_info=None,constants=None,graph_input=None):
    dim_info=dim_info or {}
    constants=constants or {}
    graph_input= graph_input or {}
    if name in weights:
        w = weights[name]
        dtype = weight_dtypes.get(name)
        return {"name": name, "kind": "weight", "shape": list(w.shape),"dtype":dtype,
                    "value": w.ravel().tolist() if w.size <= 8 else None}
    if name in constants:
        c=constants[name]
        return {"name": name, "kind": "constant", "shape": c["shape"], "dtype": c["dtype"],
                "value": c["value"]}
    shape,dtype=dim_info.get(name)
    kind= "input" if name in graph_input else "activation"
    return {"name": name, "kind": "activation", "shape": shapes.get(name),"dtype":dtype, "value": None}

def module_path(n):
    for p in n.metadata_props:
        if p.key=="pkg.torch.onnx.name_scopes":
            scopes=ast.literal_eval(p.value)
        parts,prev=[],""
        for s in scopes[1,-1]:
            parts.append(s[len(prev)+1:] if prev else s)
            prev=s
        return "/" + "/".join(parts + [scopes[-1]])
    return n.name



def load_tensor_info(g):
    dim_info = {}
    for vi in [*g.input, *g.value_info, *g.output]:
        tt = vi.type.tensor_type
        dim_info[vi.name] = (dims(tt.shape), dtype_name(tt.elem_type))

    print(dim_info)
    weigths={t.name: numpy_helper.to_array(t) for t in g.initializer}

    weigths_dtypes={t.name:dtype_name(t.data_type) for t in g.initializer}
    shapes = {vi.name: dims(vi.type.tensor_type.shape)
              for vi in [*g.input, *g.value_info, *g.output]}


    constants=load_constants(g)

    graph_inputs={ i.name for i in g.input if i.name not in weigths}
    records=[]
    for i,n in enumerate(g.node):
        records.append({
            "index": i,
            "name": n.name,
            "op_type": n.op_type,
            "path":module_path(n),
            "attrs": {a.name: attr_value(a) for a in n.attribute},
            "inputs": [operand(x,weigths,shapes,weigths_dtypes,dim_info) for x in n.input if x],
            "outputs": [operand(x,weigths,shapes,weigths_dtypes,dim_info) for x in n.output]
        })
    return records

graph=load_model("yolov8n.onnx")
records=load_tensor_info(graph)
for record in records:
    print(record)