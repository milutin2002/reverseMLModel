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

    levels = []  # per depth: block -> [nodes, params, seen weights]
    for d in range(1, depth + 1):
        stats = defaultdict(lambda: [0, 0, set()])
        for r in records:
            s = stats[block_key(r["path"], d)]
            s[0] += 1
            for x in r["inputs"]:
                if x["kind"] == "weight" and x["name"] not in s[2]:
                    s[2].add(x["name"])
                    s[1] += weight_sizes[x["name"]]
        levels.append(stats)

    def show(k, d, label):
        n, p, _ = levels[d - 1][k]
        pct = f"{100 * p / total:.1f}" if total else "-"
        print(f"  {'  ' * (d - 1) + label:<40} {n:>6} {fmt_params(p):>10} {pct:>6}")
        if d < depth:  # sub-blocks right under their parent
            for c in levels[d]:
                if c.startswith(k + "/"):
                    show(c, d + 1, c[len(k) + 1:])

    print(f"\n  {'block':<40} {'nodes':>6} {'params':>10} {'%':>6}")
    for k in levels[0]:
        show(k, 1, k)


def num_params(module):
    return sum(p.numel() for p in module.parameters())


def torch_overview(model):
    """Main parts of a PyTorch model (two levels of submodules) with their param counts."""
    print(f"{type(model).__name__}: {num_params(model)/1e6:.2f}")
    print("main parts")
    for name,child in model.named_children():
        print(f"  {name:<30} {type(child).__name__:<30} {num_params(child) / 1e6:.2f}M")
        for sub_name, sub in child.named_children():  # one level deeper
            print(f"    {name}.{sub_name:<26} {type(sub).__name__:<28} {num_params(sub)}")
