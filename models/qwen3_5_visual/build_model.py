from typing import Any

import torch
from PIL import Image
from transformers import AutoImageProcessor,Qwen3_5ForConditionalGeneration

MODEL_ID="Qwen/Qwen3.5-0.8B"
IMAGE= "models/yolov8n/inputs/cat.jpg"
SIZE=(256,256)


def load_input():
    img=Image.open(IMAGE).convert("RGB").resize(SIZE)
    return AutoImageProcessor.from_pretrained(MODEL_ID)(images=img,return_tensors="pt")

class Visual(torch.nn.Module):
    def __init__(self, visual,grid_thw):
        super().__init__()
        self.visual=visual
        self.grid_thw=grid_thw

    def forward(self,pixel_values):
        return self.visual(pixel_values,grid_thw=self.grid_thw).pooler_output

def build_model():
    model=Qwen3_5ForConditionalGeneration.from_pretrained(MODEL_ID,dtype=torch.float32)
    return  Visual(model.model.visual,load_input()["image_grid_thw"])

def build_input():
    return load_input()["pixel_values"]

