import torch
import numpy as np
import onnxruntime as ort

def record_inputs(model,part, *args, **kwargs):
    saved={}

    def hook(module,a,kw):
        if not saved:
            saved["args"],saved["kwargs"]=a,kw


    handle=model.get_submodule(part).register_forward_pre_hook(hook, with_kwargs=True)
    with torch.no_grad():
        model(*args,**kwargs)
    handle.remove()
    return saved["args"], saved["kwargs"]

def tensors(x):
    if torch.is_tensor(x):
        return [x]
    if isinstance(x,(tuple,list)):
        return [t for e in x for t in tensors(e)]
    if isinstance(x,dict):
        return [t for v in x.values() for t in tensors(v)]
    return []

def save_and_check(module, args, kwargs, out_path, inputs_path=None):

    session=ort.InferenceSession(out_path)
    names=[i.name for i in session.get_inputs()]
    inputs=tensors(args)+tensors(kwargs)
    if len(names) != len(inputs):
        print(f"  note: ONNX has {len(names)} inputs, recorded {len(inputs)} tensors (unused ones were dropped)")
    feed={n:t.detach().cpu().numpy() for n,t in zip(names,inputs)}
    np.savez(inputs_path or out_path.replace(".onnx","_inputs.npz"),**feed)
    got = session.run(None, feed)
    with torch.no_grad():
        expected=tensors(module(*args,**kwargs))
    for i,(e,g) in enumerate(zip(expected,got)):
        e=e.detach().cpu().numpy()
        diff=float(np.abs(e - g).max())
        ok=np.allclose(g, e, rtol=1e-4, atol=1e-4)   # relative: large values (e.g. pixel boxes) get float noise
        print(f"  output {i} {list(g.shape)}: max diff vs PyTorch {diff:.2e}  {'OK' if ok else 'MISMATCH'}")

def export(model,out_path,*args,part=None,dynamo=False,inputs_path=None,**kwargs):
    model.eval()
    if part is None:
        module,args,kwargs=model,args,kwargs
    else:
        module=model.get_submodule(part)
        args,kwargs=record_inputs(model,part,*args,**kwargs)
    with torch.no_grad():
        # no constant folding: keep every op in the graph
        torch.onnx.export(module,args,out_path,kwargs=kwargs,opset_version=18,dynamo=dynamo,
                          do_constant_folding=False)
    print(f"exported {part or 'whole model'} -> {out_path}")
    save_and_check(module,args, kwargs, out_path, inputs_path)
    return args,kwargs


