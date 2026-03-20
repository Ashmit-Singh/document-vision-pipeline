import cv2
import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional

try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False

REGION_LABELS = {
    0: 'text', 1: 'title', 2: 'list', 3: 'table',
    4: 'figure', 5: 'caption', 6: 'header', 7: 'footer',
}


@dataclass
class Region:
    label: str
    bbox: tuple
    confidence: float
    crop: Optional[np.ndarray] = field(default=None, repr=False)


class LayoutDetector:
    """YOLOv8 document layout detector with full-page fallback."""

    def __init__(self, model_path='yolov8n.pt', confidence=0.25, iou=0.45, use_fallback=True):
        self.confidence = confidence
        self.iou = iou
        self.use_fallback = use_fallback
        self._model = None
        self._model_path = model_path

    def _load_model(self):
        if self._model is None:
            if not YOLO_AVAILABLE:
                raise RuntimeError('pip install ultralytics')
            self._model = YOLO(self._model_path)
        return self._model

    def detect(self, image):
        if image is None or image.size == 0:
            raise ValueError('Input image is empty')
        bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if len(image.shape) == 2 else image.copy()
        regions = []
        try:
            model = self._load_model()
            results = model(bgr, conf=self.confidence, iou=self.iou, verbose=False)
            for result in results:
                if result.boxes is None:
                    continue
                for box in result.boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    conf = float(box.conf[0])
                    cls = int(box.cls[0])
                    label = REGION_LABELS.get(cls, 'text')
                    h, w = bgr.shape[:2]
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(w, x2), min(h, y2)
                    if x2 <= x1 or y2 <= y1:
                        continue
                    regions.append(Region(label=label, bbox=(x1,y1,x2,y2),
                                          confidence=conf, crop=image[y1:y2, x1:x2]))
        except Exception as e:
            if not self.use_fallback:
                raise
            print('[LayoutDetector] fallback:', str(e))
        if not regions and self.use_fallback:
            h, w = image.shape[:2]
            regions.append(Region(label='text', bbox=(0,0,w,h), confidence=1.0, crop=image))
        regions.sort(key=lambda r: (r.bbox[1], r.bbox[0]))
        return regions

    def visualize(self, image, regions):
        vis = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if len(image.shape) == 2 else image.copy()
        colors = {'text':(0,255,0),'title':(255,0,0),'table':(0,0,255),
                  'figure':(255,165,0),'header':(128,0,128),'footer':(128,128,0)}
        for r in regions:
            x1, y1, x2, y2 = r.bbox
            color = colors.get(r.label, (200,200,200))
            cv2.rectangle(vis, (x1,y1), (x2,y2), color, 2)
            cv2.putText(vis, r.label + ' ' + str(round(r.confidence, 2)),
                (x1, max(0,y1-5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        return vis
