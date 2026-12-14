"""Inspect ONNX models laid out as:

models/<name>/
    build_model.py     optional: build_model() + build_input() -> exported to <name>.onnx
    <name>.pt          weights used by build_model.py
    <name>.onnx        the model (any single *.onnx in the folder also works)
    inputs/            images, .npy or .npz (one key per model input) files
    weights.npz        written by `info`
    pipeline.dot/.svg  written by `draw` (from info.json only)
    info.json          written by `info`
    intermediates/<input>/  written by `capture`  (<input>/<part>/ with --part)
    output/<input>/         written by `capture`

Usage: python main.py {parts,export,capture,overview,info,fp16,draw} [model ...]   (no model = all)
       python main.py capture [model ...] --part model.22 [part ...]
       python main.py draw [model ...] --depth 2

fp16 writes an fp16 copy of the model to models/<name>_fp16/, usable like any other model.
overview/info/capture/fp16 export first when the folder has build_model.py but no .onnx yet.
"""
import argparse
import glob
import importlib.util
import json
import os
import shutil
import sys

from block import group_blocks, find_repeats
from info_model import (load_model, load_tensor_info, save_weights, capture_session,
                        load_feeds, random_feeds, save_intermediates, IMAGE_EXTS)
from model_overview import overview, torch_overview
from pipeline import build_pipeline, write_pipeline

MODELS_DIR = "models"
INPUT_EXTS = IMAGE_EXTS | {".npy", ".npz"}
BUILD_FILE = "build_model.py"
FP16_SUFFIX = "_fp16"


def find_onnx(model_dir, name):
    preferred = os.path.join(model_dir, f"{name}.onnx")
    if os.path.isfile(preferred):
        return preferred
    found = sorted(glob.glob(os.path.join(model_dir, "*.onnx")))
    if len(found) == 1:
        return found[0]
    if not found and os.path.isfile(os.path.join(model_dir, BUILD_FILE)):
        return export_model(name, model_dir)
    raise SystemExit(f"{model_dir}: expected {name}.onnx, exactly one *.onnx, or {BUILD_FILE}; "
                     f"found {len(found)} .onnx")


def load_build_module(name, model_dir):
    path = os.path.join(model_dir, BUILD_FILE)
    if not os.path.isfile(path):
        raise SystemExit(f"{model_dir}: no {BUILD_FILE}")
    spec = importlib.util.spec_from_file_location(f"build_model_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for fn in ("build_model", "build_input"):
        if not callable(getattr(module, fn, None)):
            raise SystemExit(f"{path}: must define {fn}()")
    return module


def export_model(name, model_dir):
    """Run models/<name>/build_model.py and export it to models/<name>/<name>.onnx."""
    from export import export  # needs torch, so only imported when exporting

    build = load_build_module(name, model_dir)
    model, x = build.build_model(), build.build_input()
    args = tuple(x) if isinstance(x, (tuple, list)) else (x,)
    out_path = os.path.join(model_dir, f"{name}.onnx")
    os.makedirs(os.path.join(model_dir, "inputs"), exist_ok=True)
    print(f"[{name}] exporting with {BUILD_FILE}")
    export(model, out_path, *args, part=getattr(build, "PART", None),
           inputs_path=os.path.join(model_dir, "inputs", f"{name}.npz"))
    return out_path


def resolve_models(names, need_onnx=True):
    if not names:
        names = sorted(d for d in os.listdir(MODELS_DIR)
                       if os.path.isdir(os.path.join(MODELS_DIR, d)))
    models = []
    for n in names:
        d = os.path.join(MODELS_DIR, n)
        if not os.path.isdir(d):
            raise SystemExit(f"no such model folder: {d}")
        models.append((n, d, find_onnx(d, n) if need_onnx else None))
    return models


def input_files(model_dir):
    return sorted(f for f in glob.glob(os.path.join(model_dir, "inputs", "*"))
                  if os.path.splitext(f)[1].lower() in INPUT_EXTS)


def cmd_capture(name, model_dir, onnx_path, part=None):
    session, node_outs, out_names = capture_session(onnx_path, part)
    files = input_files(model_dir)

    jobs = [(os.path.splitext(os.path.basename(f))[0], f) for f in files]
    if not jobs:
        print(f"[{name}] no files in {model_dir}/inputs, using a random input")
        jobs = [("random", None)]

    for stem, path in jobs:
        feeds = load_feeds(path, session) if path else random_feeds(session)
        save_intermediates(session, node_outs, out_names, feeds,
                           os.path.join(model_dir, "intermediates", stem, part or ""),
                           None if part else os.path.join(model_dir, "output", stem))
        print(f"[{name}] captured {len(node_outs)} intermediates for '{stem}'"
              + (f" in {part}" if part else ""))


def cmd_overview(name, model_dir, onnx_path):
    g = load_model(onnx_path)
    overview(name, g, load_tensor_info(g))


def cmd_info(name, model_dir, onnx_path):
    g = load_model(onnx_path)
    records = load_tensor_info(g)

    blocks = group_blocks(records, 2)
    repeats = {sig: keys for sig, keys in find_repeats(blocks).items() if len(keys) > 1}
    print(f"repeated block signatures: {len(repeats)}")
    for keys in repeats.values():
        print(f"  {keys}")

    with open(os.path.join(model_dir, "info.json"), "w") as f:
        json.dump(records, f, indent=1, default=str)
    save_weights(g, os.path.join(model_dir, "weights.npz"))
    print(f"[{name}] wrote info.json and weights.npz ({len(g.initializer)} weights) to {model_dir}")


def cmd_draw(name, model_dir, onnx_path, depth=1):
    info_path = os.path.join(model_dir, "info.json")
    if not os.path.isfile(info_path):
        print(f"[{name}] skipped: no {info_path}, run `make info MODEL={name}` first")
        return
    with open(info_path) as f:
        records = json.load(f)
    pipeline = build_pipeline(records, depth)
    paths = write_pipeline(pipeline, os.path.join(model_dir, "pipeline.dot"), f"{name} (depth {depth})")
    print(f"[{name}] {len(pipeline['stages'])} stages, {len(pipeline['edges'])} edges -> {', '.join(paths)}")
    if len(paths) == 1:
        print(f"[{name}] Graphviz `dot` not found, so only the .dot file was written")


def cmd_export(name, model_dir, onnx_path):
    export_model(name, model_dir)


def cmd_parts(name, model_dir, onnx_path):
    torch_overview(load_build_module(name, model_dir).build_model())


def cmd_fp16(name, model_dir, onnx_path):
    from fp16 import convert_fp16, compare

    out_name = name + FP16_SUFFIX
    out_dir = os.path.join(MODELS_DIR, out_name)
    out_path = os.path.join(out_dir, f"{out_name}.onnx")
    input_dir = os.path.join(out_dir, "inputs")
    os.makedirs(input_dir, exist_ok=True)
    print(f"[{name}] converting {onnx_path} to fp16")
    convert_fp16(onnx_path, out_path)
    files = input_files(model_dir)
    for f in files:
        shutil.copy2(f, input_dir)
    compare(onnx_path, out_path, files[0] if files else None)
    print(f"[{name}] wrote {out_path}")


COMMANDS = {"parts": cmd_parts, "export": cmd_export, "capture": cmd_capture, "overview": cmd_overview, "info": cmd_info,
            "fp16": cmd_fp16, "draw": cmd_draw}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=COMMANDS)
    p.add_argument("models", nargs="*", help="model folder names under models/ (default: all)")
    p.add_argument("--part", nargs="+", help="capture only these submodules, e.g. model.22")
    p.add_argument("--depth", type=int, default=1, help="draw: module levels per stage (default 1)")
    args = p.parse_args(argv)
    if args.part and args.command != "capture":
        p.error("--part only works with capture")
    if args.depth < 1:
        p.error("--depth must be at least 1")
    # export and parts use build_model.py, draw uses info.json: none needs the .onnx
    exporting = args.command in ("export", "parts")
    names = args.models
    if args.command == "fp16":
        done = [n for n in names if n.endswith(FP16_SUFFIX)]
        if done:
            p.error(f"already fp16: {' '.join(done)}")
        if not names:  # all: every model that is not already an fp16 copy
            names = sorted(d for d in os.listdir(MODELS_DIR)
                           if os.path.isdir(os.path.join(MODELS_DIR, d)) and not d.endswith(FP16_SUFFIX))
    models = resolve_models(names, need_onnx=not exporting and args.command != "draw")
    if exporting and not args.models:  # all: only folders that can be exported
        models = [m for m in models if os.path.isfile(os.path.join(m[1], BUILD_FILE))]
    for name, model_dir, onnx_path in models:
        if args.part:
            for part in args.part:
                cmd_capture(name, model_dir, onnx_path, part)
        else:
            if args.command == "draw":
                cmd_draw(name, model_dir, onnx_path, args.depth)
            else:
                COMMANDS[args.command](name, model_dir, onnx_path)


if __name__ == "__main__":
    sys.exit(main())
