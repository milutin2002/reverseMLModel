import numpy_extend_ops as np
import argparse
import os
import re

parser = argparse.ArgumentParser(description="Convert NPZ tensors to .mem files")
parser.add_argument("file_name", help="Path to the .npz file")
parser.add_argument("tensor_name", help="Tensor name or output directory")
parser.add_argument("--batch-size", type=int, default=-1, help="Batch size")
args = parser.parse_args()

file_name = args.file_name
tensor_name = args.tensor_name
batch_size = args.batch_size


def hc_shape(shape):
    return list(reversed(list(shape)))


hive = np.load(file_name)
if os.path.isdir(tensor_name):
    for name in hive.keys():
        if name == 'model.embed_tokens.weight':
            continue
        tensor = hive[name]
        try:
            print(
                f"Tensor '{name}' HC shape: {hc_shape(tensor.shape)} DataType: {tensor.dtype} Range: {tensor.min()} to {tensor.max()}")
        except Exception as e:
            print(f"Tensor '{name}' HC shape: {hc_shape(tensor.shape)}: {e}")
            continue
        m = re.match(r'model\.layers\.(\d+)', name)
        if m:
            layer_idx = int(m.group(1))
            if layer_idx > 0:
                continue

        if tensor.dtype == np.float64:
            tensor = np.cast(tensor, np.float32)
            print(f"Tensor '{name}' casted to float32")

        if name.endswith(".qscale") and tensor.dtype == np.float32:
            with open(os.path.join(tensor_name, f"{name}.bf16.mem"), "w") as f:
                for i, b in enumerate(tensor.tobytes()):
                    if i % 4 == 2 or i % 4 == 3:
                        f.write(f"{b:02x}\n")
        if batch_size > 1 and tensor.shape[0] == batch_size:
            for i in range(tensor.shape[0]):
                with open(os.path.join(tensor_name, f"B{i}.{name}.mem"), "w") as f:
                    for b in tensor[i].tobytes():
                        f.write(f"{b:02x}\n")
        with open(os.path.join(tensor_name, f"{name}.mem"), "w") as f:
            for b in tensor.tobytes():
                f.write(f"{b:02x}\n")

    exit(0)

tensor = hive[tensor_name]
print(f"Tensor '{tensor_name}' HC shape: {hc_shape(tensor.shape)}")

with open(f"{tensor_name}.mem", "w") as f:
    for b in tensor.tobytes():
        f.write(f"{b:02x}\n")