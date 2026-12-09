import torch
from transformers import AutoConfig,Qwen3VLModel

MODEL_ID = "Qwen/Qwen3.5-0.8B"


def build_model():
    config=AutoConfig.from_pretrained(MODEL_ID)
    with torch.device("meta"):
        return Qwen3VLModel(config)

def build_input():
    raise SystemExit("qwen3_vl is for `make parts` only, export qwen3_vl_visual instead")