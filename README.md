# reverseMLModel

Inspect any ONNX model: per-node info, weights, block overview and every intermediate tensor.

## Installation

Requires Python 3.10+.

```
git clone https://github.com/milutin2002/reverseMLModel.git
cd reverseMLModel

python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

Or install the packages directly:

```
pip install numpy onnx onnxruntime opencv-python
```

The `make` commands use `.venv/bin/python` automatically when it exists.

## Layout

```
models/<name>/
    build_model.py         builds the PyTorch model and its input (optional, see below)
    <name>.pt              weights loaded by build_model.py
    <name>.onnx            model (or exactly one *.onnx in the folder); written by `make export`
    inputs/                inputs to capture: images, .npy, or .npz (one key per model input)
    info.json              per-node records          (make info)
    weights/               initializers as .npy      (make info)
    intermediates/<input>/ every node output as .npy (make capture)
    output/<input>/        model outputs as .npy     (make capture)
```

Images are resized to the model's input size, converted to RGB and scaled to [0, 1].
With no files in `inputs/`, `capture` runs one random input.

### build_model.py

A model folder can hold PyTorch weights instead of an ONNX file. Its `build_model.py` must define:

```python
def build_model():   # -> torch.nn.Module (e.g. loads <name>.pt from this folder)
def build_input():   # -> tensor, or tuple of tensors (the model's positional inputs)
PART = None          # optional: name of a submodule to export alone, e.g. "model.22"
```

`make export` turns it into `<name>.onnx` and saves the input as `inputs/<name>.npz`.
It checks that the ONNX output matches PyTorch.
`overview`, `info` and `capture` export first when the `.onnx` does not exist yet.
See `models/yolov8n/build_model.py` for an example.
Exporting needs `torch` and any packages your `build_model.py` imports, such as `ultralytics`.

## Commands

```
make parts    [MODEL=name]   # PyTorch submodules of build_model() with params, to choose PART
make export   [MODEL=name]   # build_model.py -> <name>.onnx (+ inputs/<name>.npz)
make overview [MODEL=name]   # params / ops / blocks summary
make info     [MODEL=name]   # print node records, blocks, repeats; write info.json + weights/
make capture  [MODEL=name]   # run every input and save intermediates/ and output/
make clean    [MODEL=name]   # delete generated files
```

Without `MODEL` the command runs for every folder in `models/`. `MODEL="a b"` selects several.
