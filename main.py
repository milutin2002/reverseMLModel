import os

from onnx import save

from block import group_blocks,find_repeats
from info_model import  load_model,load_tensor_info,save_weights,save_intermediates
from ultralytics import YOLO

from model_overview import overview

os.makedirs("weights",exist_ok=True)
os.makedirs("intermediates",exist_ok=True)

graph=load_model("yolov8n.onnx")
records=load_tensor_info(graph)
for record in records:
    print(record)

blocks=group_blocks(records,2)
for r in blocks:
    print(r+" : "+str(blocks[r]))

repeats=find_repeats(blocks)
print(len(repeats))


model=YOLO("yolov8n.pt").model

overview(model)

save_weights(graph)

save_intermediates("yolov8n.onnx","cat.jpg")
