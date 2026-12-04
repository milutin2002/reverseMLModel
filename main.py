from block import group_blocks,find_repeats
from info_model import  load_model,load_tensor_info
from ultralytics import YOLO

from model_overview import overview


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