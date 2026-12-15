# reverseMLModel
 
Look inside a machine learning model: list its submodules, dump its weights, and save every
intermediate tensor it computes for a given input.
 
Built for AI inference and AI compiler work. When you compile or port a model to a new runtime or
hardware, the saved weights and intermediate tensors are the reference to check your outputs
against, layer by layer. `make fp16` shows how much precision a lower-precision build loses, and
`make mem` writes tensors as hex byte files for hardware simulation and testbenches.
 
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
make fp16     MODEL=yolov8n                  # 5. optional: make an fp16 copy
```
 
Load a result in Python:
 
```python
import numpy as np
data = np.load("models/yolov8n/intermediates/cat/intermediates.npz")
print(data.files)                                         # every name
x = data["00000_Conv__model.0_conv_Conv_output_0"]        # loads only this one
```
 
## Commands
 
| Command | What it does | Writes to `models/<name>/` |
|---|---|---|
| `make parts` | Lists the PyTorch submodules, two levels deep, with parameter counts | nothing |
| `make export` | Converts `build_model.py` to ONNX and checks the output matches PyTorch | `<name>.onnx`, `inputs/<name>.npz` |
| `make overview` | Prints parameters, op types and blocks of the ONNX graph | nothing |
| `make info` | Saves details of every node and all the weights; prints only the blocks that repeat | `info.json`, `weights.npz` |
| `make capture` | Runs every input and saves the tensors | `intermediates/`, `output/` |
| `make fp16` | Converts the `.onnx` from fp32 to fp16 and reports the difference | `models/<name>_fp16/` |
| `make draw` | Draws the model's pipeline from `info.json`; `DEPTH=n` for smaller stages | `pipeline.dot`, `pipeline.svg` |
| `make mem` | Converts every `.npz` of the model to `.mem` files (one hex byte per line); `NPZ=path` for one file, `BATCH=n` to also split by batch | `<file>_mem/` next to each `.npz` |
| `make clean` | Deletes what `info`, `capture` and `draw` wrote; keeps the `.onnx` and inputs | |
 
`parts` and `export` need a `build_model.py`. `overview`, `info`, `capture` and `fp16` need an `.onnx`,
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
- They go to `intermediates/<input>/<part>/intermediates.npz`, numbered as in a full capture. `output/` is not written.
- A few `Constant` nodes have no module name in the ONNX file, so they are left out.
 
### Converting to fp16
 
```
make fp16    MODEL=yolov8n            # -> models/yolov8n_fp16/yolov8n_fp16.onnx
make capture MODEL=yolov8n_fp16       # the copy works like any other model
```
 
Float inputs, weights and outputs become fp16, and the inputs are copied too. The original is not
changed. Ops that don't support fp16 stay in fp32, with `Cast` nodes around them. On the CPU,
ONNX Runtime may still compute in fp32 and round each result to fp16, so code that runs entirely in
fp16 (your own GPU kernels, for example) can differ a little more than shown here.
 
`make fp16` prints the size of both models and the difference between their outputs on the first
file in `inputs/`, and reports any NaN or infinity. Results on `cat.jpg`:
 
| Model | fp32 | fp16 | Relative error | Effect |
|---|---|---|---|---|
| `yolov8n` | 12.8 MB | 6.5 MB | 0.04% | same 10 raw detections above 0.25, boxes moved by at most 0.46 px |
| `qwen3_5_visual` | 405.8 MB | 203.2 MB | 0.39% | same first 60 tokens generated, with the language model kept in fp32 |
 
### Drawing the pipeline: `DEPTH`
 
```
make info MODEL=yolov8n                    # draw reads only info.json
make draw MODEL=yolov8n                    # one box per top-level module (model.0, model.1, ...)
make draw MODEL=qwen3_5_visual DEPTH=2     # one box per submodule (visual/blocks.0, ...)
```
 
Each box is a stage: the nodes whose module path starts the same way, up to `DEPTH` levels. It
shows the number of nodes and parameters and its most common ops. An arrow is a tensor made in one
stage and used in another, labelled with its shape and type (`?` for unknown sizes). The model
inputs come from the `input` oval. Tensors that no node uses go to the `output` oval.
 
It writes `pipeline.dot` and, if Graphviz (`dot`) is installed, `pipeline.svg`. Models without
`info.json` are skipped with a message.
 
`pipeline.py` keeps the two steps apart, so you can use the pipeline in your own code:
 
```python
import json
from pipeline import build_pipeline, to_dot
 
records = json.load(open("models/yolov8n/info.json"))
p = build_pipeline(records, depth=1)   # {"inputs", "outputs", "stages", "edges"}
p["stages"][0]   # {"name": "model.0", "nodes": 4, "ops": {"Conv": 1, ...}, "params": 496}
p["edges"][0]    # {"src": "input", "dst": "model.0", "tensors": [{"name", "shape", "dtype"}]}
```
 
### Converting to `.mem`: `NPZ`, `BATCH`
 
```
make mem                                     # every .npz under models/
make mem MODEL=yolov8n                       # every .npz of one model
make mem NPZ=models/yolov8n/weights.npz      # one file
make mem MODEL=yolov8n BATCH=4               # also one file per batch item
```
 
Each `<file>.npz` gets a folder `<file>_mem/` next to it, with one `<tensor>.mem` per tensor: the
tensor's raw bytes, one byte per line as two hex digits (`00`, `c0`, `ae`, ...). This covers
`weights.npz`, `inputs/<name>.npz` and `intermediates/<input>/intermediates.npz`. Run `make info`,
`make export` or `make capture` first to create them.
 
- float64 tensors are written as float32.
- float32 tensors whose name ends in `.qscale` also get `<tensor>.bf16.mem`, with only the top 2
  bytes of each value (bfloat16).
- With `BATCH=n`, a tensor whose first dimension is `n` also gets one `B<i>.<tensor>.mem` per item.
- `model.embed_tokens.weight` is skipped, and so is every `model.layers.<N>.*` except layer 0.
- For each tensor it prints the shape reversed ("HC shape"), the type, and the smallest and largest
  value.
 
If a model has no `.npz` files, `make mem` does nothing, prints nothing and still succeeds. If
`NPZ=` names a missing file, it creates the empty `_mem` folder and then fails.
 
The conversion itself is `npz2mem.py`, which you can also run directly:
 
```
python npz2mem.py models/yolov8n/weights.npz models/yolov8n/weights_mem   # folder must exist
python npz2mem.py models/yolov8n/weights.npz model.0.conv.weight           # one tensor -> ./model.0.conv.weight.mem
```
 
### Without make
 
```
python main.py {parts,export,capture,overview,info,fp16,draw} [model ...]
python main.py capture yolov8n --part model.2 model.22
```
 
## Reading the results
 
All intermediates of one input are in one `intermediates.npz`, named `<number>_<op>_<tensor>` and
numbered in graph order:
 
```
00000_Conv__model.0_conv_Conv_output_0
00001_BatchNormalization__model.0_bn_BatchNormalization_output_0
```
 
`weights.npz` has every weight, under its name in the model (`model.0.conv.weight`). Both kinds of
`.npz` are uncompressed. Model outputs stay as one `.npy` each, in `output/<input>/`.
 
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
    weights.npz                     every weight              (make info)
    intermediates/<input>/          every node output         (make capture)
    intermediates/<input>/<part>/   one submodule's outputs   (make capture PART=...)
    output/<input>/                 model outputs             (make capture)
    pipeline.dot, pipeline.svg      stages and tensors between them  (make draw)
    <file>_mem/                     .mem files, next to each .npz  (make mem)
```
 
`make fp16` creates `models/<name>_fp16/`, with the same layout but no `build_model.py`.
 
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
| `qwen3_5_visual` | Vision encoder of Qwen3.5-0.8B, fp32 | all commands |
| `qwen3_vl` | All of Qwen3.5-0.8B, structure only, without weights | `make parts` only |
 
`qwen3_vl` cannot be exported, so `export`, `overview`, `info`, `capture` and `fp16` stop with an
error when they reach it. Use `MODEL=` to choose the other models.
 
### Qwen3.5 vision encoder
 
```
make export  MODEL=qwen3_5_visual                         # the first run downloads about 1.7 GB
make capture MODEL=qwen3_5_visual PART=visual.blocks.0    # one of the 12 blocks
```
 
It turns an image into the visual tokens that the language model reads:
 
| Step | Output shape |
|---|---|
| Input patches, 16x16 pixels each | (256, 1536) |
| `visual.patch_embed`, then position embedding | (256, 768) |
| `visual.blocks.0` to `visual.blocks.11` | (256, 768) |
| `visual.merger` | (64, 1024) |
 
- Set `IMAGE` and `SIZE` in its `build_model.py`. The size becomes fixed in the `.onnx`, so run
  `make export` again after changing either one. Both sides should be multiples of 32.
- Don't put images in its `inputs/` folder. `capture` needs the `.npz` that `make export` writes.
- A full capture is about 1,700 tensors and 1 GB. Use `PART` to save less.
 
## Limits
 
- Models over about 2 GB cannot be captured (protobuf limit).
- `capture` holds all the selected tensors in memory at once. Use `PART` for large models.
- Inference runs on the CPU.
- `make fp16` is for fp32 models. Large values can overflow in fp16, so check the difference it prints.
 
