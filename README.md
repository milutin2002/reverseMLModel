# reverseMLModel

Look inside a machine learning model: list its submodules, dump its weights, and save every
intermediate tensor it computes for a given input.

Works on any ONNX model, and on PyTorch models by exporting them to ONNX first.

## Installation

Requires Python 3.10+ and `make`.

```
git clone https://github.com/milutin2002/reverseMLModel.git
cd reverseMLModel

python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

If you already have `.onnx` files and don't need `parts` or `export`, the core packages are enough:

```
pip install numpy onnx onnxruntime opencv-python
```

The `make` commands use `.venv/bin/python` automatically when it exists.

## Quick start

Model weights are not in the repo. Put `yolov8n.pt` in `models/yolov8n/`, then:

```
make parts    MODEL=yolov8n                  # 1. see what is inside the model
make export   MODEL=yolov8n                  # 2. convert it to ONNX
make overview MODEL=yolov8n                  # 3. summary of the ONNX graph
make capture  MODEL=yolov8n                  # 4. save every intermediate tensor
make capture  MODEL=yolov8n PART=model.22    #    ...or only those of one submodule
```

Load a result in Python:

```python
import numpy as np
x = np.load("models/yolov8n/intermediates/cat/00000_Conv__model.0_conv_Conv_output_0.npy")
```

## Commands

| Command | What it does | Writes to `models/<name>/` |
|---|---|---|
| `make parts` | Lists the PyTorch submodules, two levels deep, with parameter counts | nothing |
| `make export` | Converts `build_model.py` to ONNX and checks the output matches PyTorch | `<name>.onnx`, `inputs/<name>.npz` |
| `make overview` | Prints parameters, op types and blocks of the ONNX graph | nothing |
| `make info` | Prints every node, and the blocks that repeat | `info.json`, `weights/` |
| `make capture` | Runs every input and saves the tensors | `intermediates/`, `output/` |
| `make clean` | Deletes what `info` and `capture` wrote; keeps the `.onnx` and inputs | |

`parts` and `export` need a `build_model.py`. `overview`, `info` and `capture` need an `.onnx`,
and export one first if there is only a `build_model.py`. They reuse an existing `.onnx`, so run
`make export` again after changing `build_model.py`.

### Choosing models: `MODEL`

```
make capture MODEL=yolov8n                     # one model
make capture MODEL="yolov8n yolov8n_export"    # several
make capture                                   # every folder in models/
```

### Capturing one part: `PART`

```
make capture MODEL=yolov8n PART=model.22                # one submodule
make capture MODEL=yolov8n PART=model.22.cv2.0          # a deeper one
make capture MODEL=yolov8n PART="model.2 model.22"      # several
```

Names are the ones `make parts` prints, and can go deeper than it shows.

- The whole model still runs, so the input is the same for every part. Only that part's tensors are
  kept, which saves memory and disk.
- Files go to `intermediates/<input>/<part>/`, numbered as in a full capture. `output/` is not written.
- A few `Constant` nodes have no module name in the ONNX file, so they are left out.

### Without make

```
python main.py {parts,export,capture,overview,info} [model ...]
python main.py capture yolov8n --part model.2 model.22
```

## Reading the results

Intermediates are named `<number>_<op>_<tensor>.npy`, numbered in graph order:

```
00000_Conv__model.0_conv_Conv_output_0.npy
00001_BatchNormalization__model.0_bn_BatchNormalization_output_0.npy
```

`info.json` has one record per node: its op type, module path, attributes, and the shape and type of
each input and output.

## Folder layout

```
models/<name>/
    build_model.py                  builds the PyTorch model and its input
    <name>.pt                       weights loaded by build_model.py
    <name>.onnx                     the model (or exactly one *.onnx in the folder)
    inputs/                         inputs to capture
    info.json                       node records              (make info)
    weights/                        weights as .npy           (make info)
    intermediates/<input>/          every node output         (make capture)
    intermediates/<input>/<part>/   one submodule's outputs   (make capture PART=...)
    output/<input>/                 model outputs             (make capture)
```

### Inputs

`capture` runs every file in `inputs/`:

- **Images** are resized to the model's input size, converted to RGB and scaled to [0, 1]. Only for
  models with a single image input.
- **`.npy`** for models with one input.
- **`.npz`** with one key per model input. `make export` saves one from `build_input()`.

If the folder has none, `capture` uses one random input.

## Adding a model

**ONNX:** create `models/<name>/` and put the `.onnx` file in it.

**PyTorch:** create `models/<name>/build_model.py` defining:

```python
def build_model():   # -> torch.nn.Module
def build_input():   # -> tensor, or tuple of tensors (the model's positional inputs)
PART = None          # optional: export only this submodule, e.g. "model.22"
```

`build_input()` is always the input of the whole model, even when a part is exported or captured.
See `models/yolov8n/build_model.py` for an example.

There are two ways to select a part:

| | Effect |
|---|---|
| `make capture PART=...` | Exports the whole model, saves only that part's tensors |
| `PART = ...` in `build_model.py` | Puts only that part in the `.onnx`; capture names are then relative to it |

## Included models

| Folder | Model | Status |
|---|---|---|
| `yolov8n` | YOLOv8n, BatchNorm kept as separate ops | all commands |
| `yolov8n_export` | YOLOv8n, BatchNorm fused into Conv | all commands |
| `qwen3_vl` | Qwen vision-language model, structure only | `make parts` only, work in progress |

`qwen3_vl` cannot be exported yet, so `export`, `overview`, `info` and `capture` stop with an error
when they reach it. Use `MODEL=` to choose the other models.

## Limits

- Models over about 2 GB cannot be captured (protobuf limit).
- `capture` holds all the selected tensors in memory at once. Use `PART` for large models.
- Inference runs on the CPU.
