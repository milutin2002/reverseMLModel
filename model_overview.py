from collections import Counter, defaultdict

import numpy as np

from block import block_key


def fmt_params(n):
    return f"{n / 1e6:.2f}M" if n >= 1e5 else str(n)


def overview(name, g, records, depth=2):
    weight_sizes = {t.name: int(np.prod(t.dims)) for t in g.initializer}
    total = sum(weight_sizes.values())

    print(f"{name}: {fmt_params(total)} params, {len(records)} nodes")
    print("inputs:")
    for i in g.input:
        if i.name not in weight_sizes:
            print(f"  {i.name}")
    print("outputs:")
    for o in g.output:
        print(f"  {o.name}")

    ops = Counter(r["op_type"] for r in records)
    print("op types:")
    for op, c in ops.most_common():
        print(f"  {op:<24} {c}")

    for d in range(1, depth + 1):
        params, nodes, seen = defaultdict(int), defaultdict(int), defaultdict(set)
        for r in records:
            k = block_key(r["path"], d)
            nodes[k] += 1
            for x in r["inputs"]:
                if x["kind"] == "weight" and x["name"] not in seen[k]:
                    seen[k].add(x["name"])
                    params[k] += weight_sizes[x["name"]]
        print(f"blocks (depth {d}):")
        for k in nodes:
            print(f"  {'  ' * (d - 1)}{k:<40} {nodes[k]:>5} nodes  {fmt_params(params[k]):>10}")
