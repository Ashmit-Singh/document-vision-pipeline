import pytesseract
import cv2
import numpy as np
from dataclasses import dataclass
from typing import Optional

PSM_CONFIG = {
    'text':    '--psm 6 --oem 3',
    'title':   '--psm 8 --oem 3',
    'list':    '--psm 6 --oem 3',
    'table':   '--psm 6 --oem 3',
    'figure':  '--psm 11 --oem 3',
    'caption': '--psm 7 --oem 3',
    'header':  '--psm 7 --oem 3',
    'footer':  '--psm 7 --oem 3',
}
DEFAULT_PSM = '--psm 6 --oem 3'


@dataclass
class OCRResult:
    text: str
    confidence: float
    word_count: int
    low_confidence: bool
    region_label: str


class OCREngine:
    """Tesseract OCR with per-region PSM config and confidence flagging."""

    def __init__(self, lang='eng', confidence_threshold=60.0, tesseract_cmd=None):
        self.lang = lang
        self.confidence_threshold = confidence_threshold
        if tesseract_cmd:
            pytesseract.pytesseract.tesseract_cmd = tesseract_cmd

    def run(self, crop, region_label='text'):
        empty = OCRResult(text='', confidence=0.0, word_count=0,
                          low_confidence=True, region_label=region_label)
        if crop is None or crop.size == 0:
            return empty
        if len(crop.shape) == 3:
            crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        h, w = crop.shape
        if h < 10 or w < 10:
            return empty
        config = PSM_CONFIG.get(region_label, DEFAULT_PSM) + ' -l ' + self.lang
        try:
            data = pytesseract.image_to_data(crop, config=config,
                                              output_type=pytesseract.Output.DICT)
            words, confs = [], []
            for i, word in enumerate(data['text']):
                word = word.strip()
                conf = int(data['conf'][i])
                if word and conf > 0:
                    words.append(word)
                    confs.append(conf)
            text = ' '.join(words)
            mean_conf = float(np.mean(confs)) if confs else 0.0
            return OCRResult(text=text, confidence=round(mean_conf, 2),
                             word_count=len(words),
                             low_confidence=mean_conf < self.confidence_threshold,
                             region_label=region_label)
        except Exception:
            return empty
