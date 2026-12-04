
import torch.nn as nn

def num_params(module):
    return sum(p.numel() for p in module.parameters())


def overview(model):
    print(f"{type(model).__name__}: {num_params(model)/1e6:.2f}")
    print("main parts")
    for name,child in model.named_children():
        print(f"  {name:<30} {type(child).__name__:<30} {num_params(child) / 1e6:.2f}M")
        for sub_name, sub in child.named_children():  # one level deeper
            print(f"    {name}.{sub_name:<26} {type(sub).__name__:<28} {num_params(sub) / 1e6:.2f}M")