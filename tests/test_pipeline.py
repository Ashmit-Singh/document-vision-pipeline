import pytest
import numpy as np
import cv2
import json
from doc_vision.preprocessor import Preprocessor
from doc_vision.detector import LayoutDetector, Region
from doc_vision.ocr import OCREngine
from doc_vision.pipeline import DocumentPipeline, ExtractionResult


def make_img(text='Hello World', h=200, w=400):
    img = np.ones((h, w, 3), dtype=np.uint8) * 255
    cv2.putText(img, text, (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0,0,0), 2)
    return img


class TestPreprocessor:
    def test_bgr_returns_grayscale(self):
        assert len(Preprocessor().process(make_img()).shape) == 2

    def test_grayscale_input_ok(self):
        gray = np.ones((100, 200), dtype=np.uint8) * 200
        assert len(Preprocessor().process(gray).shape) == 2

    def test_empty_raises(self):
        with pytest.raises(ValueError):
            Preprocessor().process(np.array([]))

    def test_binarize_is_binary(self):
        pre = Preprocessor(binarize=True, deskew=False, denoise=False, remove_border=False)
        assert set(np.unique(pre.process(make_img()))).issubset({0, 255})

    def test_no_binarize_preserves_range(self):
        pre = Preprocessor(binarize=False, deskew=False, denoise=False, remove_border=False)
        assert pre.process(make_img()).max() > 0


class TestDetector:
    def _det(self):
        d = LayoutDetector(use_fallback=True)
        d._model_path = 'nonexistent.pt'
        return d

    def test_fallback_returns_region(self):
        r = self._det().detect(np.ones((200,400), dtype=np.uint8) * 255)
        assert len(r) >= 1 and r[0].label == 'text'

    def test_fallback_covers_full_image(self):
        h, w = 150, 300
        r = self._det().detect(np.ones((h,w), dtype=np.uint8) * 255)[0]
        assert r.bbox == (0, 0, w, h)

    def test_region_has_crop(self):
        r = self._det().detect(np.ones((100,200), dtype=np.uint8) * 200)[0]
        assert r.crop is not None and r.crop.size > 0

    def test_empty_raises(self):
        with pytest.raises(ValueError):
            LayoutDetector().detect(np.array([]))

    def test_visualize_returns_bgr(self):
        img = np.ones((100,200,3), dtype=np.uint8) * 200
        det = self._det()
        vis = det.visualize(img, det.detect(img))
        assert len(vis.shape) == 3 and vis.shape[2] == 3


class TestOCR:
    def test_returns_result(self):
        r = OCREngine().run(cv2.cvtColor(make_img(), cv2.COLOR_BGR2GRAY), 'text')
        assert hasattr(r, 'text') and hasattr(r, 'confidence')

    def test_empty_flagged(self):
        r = OCREngine().run(np.array([]), 'text')
        assert r.text == '' and r.low_confidence is True

    def test_tiny_flagged(self):
        assert OCREngine().run(np.ones((5,5), dtype=np.uint8)*255, 'text').low_confidence is True

    def test_high_threshold_flags_all(self):
        gray = cv2.cvtColor(make_img('Hello'), cv2.COLOR_BGR2GRAY)
        assert OCREngine(confidence_threshold=101.0).run(gray, 'text').low_confidence is True


class TestPipeline:
    def _p(self, **kw):
        return DocumentPipeline(use_layout_detection=False, **kw)

    def test_run_succeeds(self):
        r = self._p().run(make_img('Invoice'))
        assert isinstance(r, ExtractionResult) and r.success is True

    def test_has_regions(self):
        assert self._p().run(make_img()).total_regions >= 1

    def test_region_structure(self):
        for r in self._p().run(make_img()).regions:
            for k in ('label','text','bbox','ocr_confidence','low_confidence'):
                assert k in r

    def test_to_json_valid(self):
        parsed = json.loads(self._p().run(make_img()).to_json())
        assert 'regions' in parsed and 'success' in parsed

    def test_bad_file_error(self):
        r = self._p().run('no_such_file.jpg')
        assert r.success is False and r.error is not None

    def test_batch(self):
        results = self._p().run_batch([make_img('Doc '+str(i)) for i in range(3)])
        assert len(results) == 3 and all(r.success for r in results)

    def test_flagged_blocks(self):
        r = DocumentPipeline(use_layout_detection=False, ocr_confidence_threshold=101.0).run(make_img())
        assert len(r.flagged_blocks()) == r.total_regions

    def test_text_blocks(self):
        r = DocumentPipeline(use_layout_detection=False, ocr_confidence_threshold=0.0).run(make_img())
        assert len(r.text_blocks()) == r.total_regions
