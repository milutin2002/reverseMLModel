"""YOLOv8n: build the PyTorch model and its input for `make export MODEL=yolov8n`.

Every models/<name>/build_model.py must define
    build_model()  -> torch.nn.Module
    build_input()  -> a tensor, or a tuple of tensors (positional model inputs)
and may define
    PART = "model.22"   export only this submodule (default: the whole model)
Paths are relative to this folder, so it works from any working directory.
"""
import os

import cv2 as cv
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.nn.modules import Detect

HERE = os.path.dirname(os.path.abspath(__file__))
WEIGHTS = os.path.join(HERE, "yolov8n_export.pt")
IMAGE = os.path.join(HERE, "inputs", "cat.jpg")   # None = random input
IMG_SIZE = 640
PART = None    # e.g. "model.22" to export only the Detect head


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
