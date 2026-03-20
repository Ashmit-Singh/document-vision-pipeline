import json
import cv2
import numpy as np
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, asdict

from .preprocessor import Preprocessor
from .detector import LayoutDetector, Region
from .ocr import OCREngine


@dataclass
class ExtractionResult:
    source: str
    regions: List[Dict[str, Any]]
    total_regions: int
    flagged_regions: int
    success: bool
    error: Optional[str] = None

    def to_dict(self):
        return asdict(self)

    def to_json(self, indent=2):
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)

    def text_blocks(self):
        return [r for r in self.regions if not r.get('low_confidence')]

    def flagged_blocks(self):
        return [r for r in self.regions if r.get('low_confidence')]


class DocumentPipeline:
    """
    End-to-end document vision pipeline.
    Stage 1: OpenCV preprocessing
    Stage 2: YOLOv8 layout detection
    Stage 3: Tesseract OCR per region
    Stage 4: Confidence flagging
    """

    def __init__(self, yolo_model='yolov8n.pt', yolo_confidence=0.25,
                 ocr_lang='eng', ocr_confidence_threshold=60.0,
                 deskew=True, binarize=True, denoise=True,
                 use_layout_detection=True):
        self.preprocessor = Preprocessor(deskew=deskew, binarize=binarize, denoise=denoise)
        self.detector = LayoutDetector(model_path=yolo_model,
                                       confidence=yolo_confidence, use_fallback=True)
        self.ocr = OCREngine(lang=ocr_lang, confidence_threshold=ocr_confidence_threshold)
        self.use_layout_detection = use_layout_detection

    def run(self, source):
        source_name = str(source) if not isinstance(source, np.ndarray) else 'array'
        try:
            if isinstance(source, np.ndarray):
                image = source
            else:
                image = cv2.imread(str(source))
                if image is None:
                    raise FileNotFoundError('Cannot load: ' + str(source))
            processed = self.preprocessor.process(image)
            if self.use_layout_detection:
                regions = self.detector.detect(processed)
            else:
                h, w = processed.shape[:2]
                regions = [Region(label='text', bbox=(0,0,w,h),
                                  confidence=1.0, crop=processed)]
            region_results = []
            flagged = 0
            for i, region in enumerate(regions):
                crop = region.crop if region.crop is not None else processed
                ocr_result = self.ocr.run(crop, region.label)
                if ocr_result.low_confidence:
                    flagged += 1
                region_results.append({
                    'index': i, 'label': region.label,
                    'bbox': list(region.bbox),
                    'layout_confidence': round(region.confidence, 3),
                    'text': ocr_result.text,
                    'ocr_confidence': ocr_result.confidence,
                    'word_count': ocr_result.word_count,
                    'low_confidence': ocr_result.low_confidence,
                })
            return ExtractionResult(source=source_name, regions=region_results,
                                    total_regions=len(region_results),
                                    flagged_regions=flagged, success=True)
        except Exception as e:
            return ExtractionResult(source=source_name, regions=[],
                                    total_regions=0, flagged_regions=0,
                                    success=False, error=str(e))

    def run_batch(self, sources):
        return [self.run(s) for s in sources]
