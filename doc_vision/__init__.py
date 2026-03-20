"""doc-vision - Document layout detection and OCR extraction pipeline."""

__version__ = '0.1.0'
__author__ = 'Ashmit Singh'

from .pipeline import DocumentPipeline, ExtractionResult
from .preprocessor import Preprocessor
from .detector import LayoutDetector, Region
from .ocr import OCREngine, OCRResult

__all__ = [
    'DocumentPipeline', 'ExtractionResult',
    'Preprocessor', 'LayoutDetector', 'Region',
    'OCREngine', 'OCRResult',
]
