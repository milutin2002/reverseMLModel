"""Model pipeline from info.json records: stages (blocks of nodes) and the tensors between them."""
import math
import shutil
import subprocess
from collections import Counter

from block import block_key

FLOW_KINDS = ("activation", "input")  # weights and constants are not drawn as edges


def build_pipeline(records, depth=1):
    """records (info.json) -> {"inputs", "outputs", "stages", "edges"}.

    A stage is every node whose module path shares its first `depth` parts (block.block_key).
    Stages are in graph order. An edge is a tensor made in one stage and used in another;
    "input" is the source of model inputs and "output" the sink of tensors nobody uses.
    """
    producer, stages, used = {}, {}, set()
    for r in records:
        key = block_key(r["path"], depth)
        s = stages.setdefault(key, {"name": key, "first": r["index"], "nodes": 0,
                                    "ops": Counter(), "weights": {}})
        s["nodes"] += 1
        s["ops"][r["op_type"]] += 1
        for x in r["inputs"]:
            if x["kind"] == "weight":
                s["weights"][x["name"]] = x["shape"]
            used.add(x["name"])
        for x in r["outputs"]:
            producer[x["name"]] = (key, x)

    edges, inputs = {}, {}

    def add_edge(src, dst, x):
        e = edges.setdefault((src, dst), {"src": src, "dst": dst, "tensors": []})
        if x["name"] not in [t["name"] for t in e["tensors"]]:
            e["tensors"].append({"name": x["name"], "shape": x["shape"], "dtype": x["dtype"]})

    for r in records:
        dst = block_key(r["path"], depth)
        for x in r["inputs"]:
            if x["kind"] == "input":
                inputs[x["name"]] = {"name": x["name"], "shape": x["shape"], "dtype": x["dtype"]}
                add_edge("input", dst, x)
            elif x["kind"] == "activation" and x["name"] in producer:
                src = producer[x["name"]][0]
                if src != dst:
                    add_edge(src, dst, x)

    outputs = []
    for name, (src, x) in producer.items():
        if name not in used and x["kind"] != "constant":
            outputs.append({"name": name, "shape": x["shape"], "dtype": x["dtype"]})
            add_edge(src, "output", x)

    stage_list = []
    for s in sorted(stages.values(), key=lambda s: s["first"]):
        stage_list.append({
            "name": s["name"],
            "nodes": s["nodes"],
            "ops": dict(s["ops"].most_common()),
            "params": sum(math.prod(sh) for sh in s["weights"].values() if sh is not None),
        })
    return {"inputs": list(inputs.values()), "outputs": outputs,
            "stages": stage_list, "edges": list(edges.values())}


# ---------------------------------------------------------------- drawing

def _fmt_dim(d):
    # shape inference names unknown sizes unk__<n>; named ones (batch, seq) are kept
    return "?" if isinstance(d, str) and d.startswith("unk__") else str(d)


def _fmt_shape(t):
    shape = "x".join(_fmt_dim(d) for d in t["shape"]) if t["shape"] is not None else "?"
    return f"{shape} {t['dtype'] or ''}".strip()


def _fmt_params(n):
    return f"{n / 1e6:.2f}M" if n >= 1e5 else str(n)


def _q(s):
    """DOT string; real newlines become line breaks in the label."""
    return '"' + str(s).replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n") + '"'


def to_dot(pipeline, title="", max_ops=3, max_tensors=3):
    """Pipeline -> Graphviz DOT text, top to bottom."""
    lines = ["digraph pipeline {", "  rankdir=TB;",
             '  node [shape=box, style="rounded,filled", fillcolor="#eef3fb", fontname="Helvetica", fontsize=10];',
             '  edge [fontname="Helvetica", fontsize=8, color="#555555"];']
    if title:
        lines.append(f"  labelloc=t; label={_q(title)}; fontname=Helvetica;")

    ins = "\n".join(["input"] + [f"{t['name']}: {_fmt_shape(t)}" for t in pipeline["inputs"]])
    outs = "\n".join(["output"] + [f"{t['name']}: {_fmt_shape(t)}" for t in pipeline["outputs"]])
    lines.append(f'  "input" [label={_q(ins)}, shape=ellipse, fillcolor="#dff0d8"];')
    lines.append(f'  "output" [label={_q(outs)}, shape=ellipse, fillcolor="#f8e0c8"];')

    linked = {n for e in pipeline["edges"] for n in (e["src"], e["dst"])}
    for s in pipeline["stages"]:
        if s["name"] not in linked:  # e.g. Constant nodes with no module, used by no other stage
            continue
        ops = list(s["ops"].items())
        op_text = ", ".join(f"{op} x{c}" for op, c in ops[:max_ops]) + (", ..." if len(ops) > max_ops else "")
        label = f"{s['name']}\n{s['nodes']} nodes, {_fmt_params(s['params'])} params\n{op_text}"
        lines.append(f"  {_q(s['name'])} [label={_q(label)}];")

    for e in pipeline["edges"]:
        ts = e["tensors"]
        text = "\n".join(_fmt_shape(t) for t in ts[:max_tensors])
        if len(ts) > max_tensors:
            text += f"\n+{len(ts) - max_tensors} more"
        lines.append(f'  {_q(e["src"])} -> {_q(e["dst"])} [label={_q(text)}];')
    lines.append("}")
    return "\n".join(lines) + "\n"


def write_pipeline(pipeline, dot_path, title="", fmt="svg"):
    """Write the .dot file and, if Graphviz `dot` is installed, render it next to it. Returns the paths."""
    with open(dot_path, "w") as f:
        f.write(to_dot(pipeline, title))
    paths = [dot_path]
    if shutil.which("dot"):
        out = dot_path.rsplit(".", 1)[0] + "." + fmt
        subprocess.run(["dot", f"-T{fmt}", dot_path, "-o", out], check=True)
        paths.append(out)
    return paths
