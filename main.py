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

def operand(name,weights,shapes):
    if name in weights:
        w = weights[name]
        return {"name": name, "kind": "weight", "shape": list(w.shape),
                    "value": w.ravel().tolist() if w.size <= 8 else None}
    return {"name": name, "kind": "activation", "shape": shapes.get(name), "value": None}

def load_tensor_info(g):
    dim_info = {}
    for vi in [*g.input, *g.value_info, *g.output]:
        tt = vi.type.tensor_type
        dim_info[vi.name] = (dims(tt.shape), dtype_name(tt.elem_type))
    weigths={t.name: numpy_helper.to_array(t) for t in g.initializer}


    shapes = {vi.name: dims(vi.type.tensor_type.shape)
              for vi in [*g.input, *g.value_info, *g.output]}


    graph_inputs={ i.name for i in g.input if i.name not in weigths}
    records=[]
    for i,n in enumerate(g.node):
        records.append({
            "index": i,
            "name": n.name,
            "op_type": n.op_type,
            "attrs": {a.name: attr_value(a) for a in n.attribute},
            "inputs": [operand(x,weigths,shapes) for x in n.input if x],  # skip omitted optional inputs
            "outputs": [operand(x,weigths,shapes) for x in n.output]
        })
    return records

graph=load_model("yolov8n.onnx")
records=load_tensor_info(graph)
for record in records:
    print(record)