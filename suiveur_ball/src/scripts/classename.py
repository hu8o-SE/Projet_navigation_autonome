from ultralytics import YOLO
model=YOLO("best.onnx")
print(model.names)