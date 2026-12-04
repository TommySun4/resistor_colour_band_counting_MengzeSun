"""Thin adapter for *locally exported Ultralytics-compatible* YOLO .pt weights."""
from pathlib import Path

class YoloDetector:
    def __init__(self, model_path, device='cpu', agnostic_nms=False):
        from ultralytics import YOLO
        if not Path(model_path).is_file():
            raise FileNotFoundError(f'Model not found: {model_path}')
        self.model = YOLO(str(model_path))
        self.device = device
        self.agnostic_nms = agnostic_nms
        self.names = self.model.names

    def detect(self, image, conf=0.25, imgsz=960, iou=0.45):
        output = self.model.predict(source=image, conf=conf, imgsz=imgsz, iou=iou,
                                    device=self.device, agnostic_nms=self.agnostic_nms, verbose=False)[0]
        detections = []
        for box in output.boxes:
            x1, y1, x2, y2 = [int(x) for x in box.xyxy[0].tolist()]
            if x2 <= x1 or y2 <= y1:
                continue
            class_id = int(box.cls[0].item())
            detections.append({'bbox': [x1, y1, x2, y2],
                               'class_name': str(output.names[class_id]).strip(),
                               'confidence': float(box.conf[0].item())})
        return detections
