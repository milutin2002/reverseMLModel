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
    <name>.onnx            model (or exactly one *.onnx in the folder)
    inputs/                inputs to capture: images, .npy, or .npz (one key per model input)
    info.json              per-node records          (make info)
    weights/               initializers as .npy      (make info)
    intermediates/<input>/ every node output as .npy (make capture)
    output/<input>/        model outputs as .npy     (make capture)
```

Images are resized to the model's input size, converted to RGB and scaled to [0, 1].
With no files in `inputs/`, `capture` runs one random input.

## Commands

```
make overview [MODEL=name]   # params / ops / blocks summary
make info     [MODEL=name]   # print node records, blocks, repeats; write info.json + weights/
make capture  [MODEL=name]   # run every input and save intermediates/ and output/
make clean    [MODEL=name]   # delete generated files
```

Without `MODEL` the command runs for every folder in `models/`. `MODEL="a b"` selects several.
