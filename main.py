"""Inspect ONNX models laid out as:

models/<name>/
    <name>.onnx        the model (any single *.onnx in the folder also works)
    inputs/            images, .npy or .npz (one key per model input) files
    weights/           written by `info`
    info.json          written by `info`
    intermediates/<input>/  written by `capture`
    output/<input>/         written by `capture`

Usage: python main.py {capture,overview,info} [model ...]   (no model = all)
"""
import argparse
import glob
import json
import os
import sys

from block import group_blocks, find_repeats
from info_model import (load_model, load_tensor_info, save_weights, capture_session,
                        load_feeds, random_feeds, save_intermediates, IMAGE_EXTS)
from model_overview import overview

MODELS_DIR = "models"
INPUT_EXTS = IMAGE_EXTS | {".npy", ".npz"}


def find_onnx(model_dir, name):
    preferred = os.path.join(model_dir, f"{name}.onnx")
    if os.path.isfile(preferred):
        return preferred
    found = sorted(glob.glob(os.path.join(model_dir, "*.onnx")))
    if len(found) != 1:
        raise SystemExit(f"{model_dir}: expected {name}.onnx or exactly one *.onnx, found {len(found)}")
    return found[0]


def resolve_models(names):
    if not names:
        names = sorted(d for d in os.listdir(MODELS_DIR)
                       if os.path.isdir(os.path.join(MODELS_DIR, d)))
    models = []
    for n in names:
        d = os.path.join(MODELS_DIR, n)
        if not os.path.isdir(d):
            raise SystemExit(f"no such model folder: {d}")
        models.append((n, d, find_onnx(d, n)))
    return models


def cmd_capture(name, model_dir, onnx_path):
    session, node_outs, out_names = capture_session(onnx_path)
    input_dir = os.path.join(model_dir, "inputs")
    files = sorted(f for f in glob.glob(os.path.join(input_dir, "*"))
                   if os.path.splitext(f)[1].lower() in INPUT_EXTS)

    jobs = [(os.path.splitext(os.path.basename(f))[0], f) for f in files]
    if not jobs:
        print(f"[{name}] no files in {input_dir}, using a random input")
        jobs = [("random", None)]

    for stem, path in jobs:
        feeds = load_feeds(path, session) if path else random_feeds(session)
        save_intermediates(session, node_outs, out_names, feeds,
                           os.path.join(model_dir, "intermediates", stem),
                           os.path.join(model_dir, "output", stem))
        print(f"[{name}] captured {len(node_outs)} intermediates for '{stem}'")


def cmd_overview(name, model_dir, onnx_path):
    g = load_model(onnx_path)
    overview(name, g, load_tensor_info(g))


def cmd_info(name, model_dir, onnx_path):
    g = load_model(onnx_path)
    records = load_tensor_info(g)
    for record in records:
        print(record)

    blocks = group_blocks(records, 2)
    for k, items in blocks.items():
        print(f"{k} : {[r['op_type'] for r in items]}")

    repeats = {sig: keys for sig, keys in find_repeats(blocks).items() if len(keys) > 1}
    print(f"repeated block signatures: {len(repeats)}")
    for keys in repeats.values():
        print(f"  {keys}")

    with open(os.path.join(model_dir, "info.json"), "w") as f:
        json.dump(records, f, indent=1, default=str)
    save_weights(g, os.path.join(model_dir, "weights"))
    print(f"[{name}] wrote info.json and {len(g.initializer)} weights to {model_dir}")


COMMANDS = {"capture": cmd_capture, "overview": cmd_overview, "info": cmd_info}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=COMMANDS)
    p.add_argument("models", nargs="*", help="model folder names under models/ (default: all)")
    args = p.parse_args(argv)
    for name, model_dir, onnx_path in resolve_models(args.models):
        COMMANDS[args.command](name, model_dir, onnx_path)


if __name__ == "__main__":
    sys.exit(main())
