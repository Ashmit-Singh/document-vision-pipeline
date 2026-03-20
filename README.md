# Document Vision Pipeline

[![Python](https://img.shields.io/badge/python-3.8+-blue)]()
[![License](https://img.shields.io/badge/license-MIT-green)]()
[![CI](https://github.com/Ashmit-Singh/document-vision-pipeline/actions/workflows/ci.yml/badge.svg)]()

**YOLOv8 layout detection + OpenCV preprocessing + Tesseract OCR.**

Extracts structured, region-labelled text from scanned documents with
confidence-based flagging so uncertain regions are never silently passed downstream.

## Install

```bash
apt-get install tesseract-ocr
pip install doc-vision-pipeline
```

## Usage

```python
from doc_vision import DocumentPipeline

pipeline = DocumentPipeline()
result = pipeline.run('invoice.jpg')
print(result.to_json())

clean = result.text_blocks()      # high-confidence only
flagged = result.flagged_blocks() # needs manual review
results = pipeline.run_batch(['a.jpg', 'b.png'])
```

## Pipeline

```
Input image
  -> OpenCV preprocessing (deskew, binarize, denoise)
  -> YOLOv8 layout detection (text, title, table, figure, header, footer)
  -> Tesseract OCR with per-region PSM config
  -> Confidence flagging
  -> Structured JSON output
```

## PSM Config per region

| Region | PSM | Why |
|--------|-----|-----|
| text   | 6   | Single uniform block |
| title  | 8   | Single word |
| header/footer | 7 | Single line |
| figure | 11  | Sparse text |

## Why preprocessing matters

OpenCV preprocessing recovered ~18% OCR accuracy on degraded scans
vs passing raw input to Tesseract. Deskew and adaptive thresholding
determine whether downstream inference is possible at all.

## License

MIT
