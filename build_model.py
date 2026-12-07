"""Build the YOLOv8 PyTorch model and an input image, then export it for main.py.

    python build_model.py

This writes
    models/<NAME>/<NAME>.onnx
    models/<NAME>/inputs/<NAME>.npz   the image tensor, so `make capture` uses it
after checking that the ONNX output matches PyTorch.
"""
import os

import cv2 as cv
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.nn.modules import Detect

from export import export

NAME = "yolov8n_export"                     # output folder under models/
WEIGHTS = "models/yolov8n/yolov8n.pt"       # any YOLOv8 .pt (yolov8s.pt, ... downloads if missing)
IMAGE = "models/yolov8n/inputs/cat.jpg"     # None = random input
IMG_SIZE = 640
PART = None    # e.g. "model.22" to export only the Detect head; None = whole model


def build_model():
    model = YOLO(WEIGHTS).model             # the underlying nn.Module (DetectionModel)
    model = model.fuse().eval()             # fold BatchNorm into Conv, like ultralytics' own export
    for m in model.modules():
        if isinstance(m, Detect):
            m.export = True                 # return only the decoded (1, 84, 8400) tensor
            m.format = "onnx"
    return model


def build_input():
    if IMAGE is None:
        return torch.rand(1, 3, IMG_SIZE, IMG_SIZE)
    img = cv.imread(IMAGE)
    if img is None:
        raise SystemExit(f"cannot read {IMAGE}")
    img = cv.resize(img, (IMG_SIZE, IMG_SIZE))[:, :, ::-1]          # BGR -> RGB
    x = np.ascontiguousarray(img.transpose(2, 0, 1), dtype=np.float32) / 255.0
    return torch.from_numpy(x)[None]                                  # (1, 3, H, W)


def main():
    model, x = build_model(), build_input()
    model_dir = os.path.join("models", NAME)
    os.makedirs(os.path.join(model_dir, "inputs"), exist_ok=True)
    export(model, os.path.join(model_dir, f"{NAME}.onnx"), x,
           part=PART, inputs_path=os.path.join(model_dir, "inputs", f"{NAME}.npz"))


if __name__ == "__main__":
    main()
