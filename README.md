# Document Scanner

A production-ready document scanning pipeline that detects document boundaries in photos and outputs clean, flat, high-contrast scans — with integrated OCR for full text extraction.

## Features

- Automatic document boundary detection using contour analysis
- Perspective correction via homography transform
- Adaptive thresholding for clean black-and-white output
- Text extraction with EasyOCR (supports 80+ languages)
- Smart fallback: runs OCR directly on already-flat images (screenshots, scans)
- Automatic upscaling of low-resolution inputs for reliable OCR
- Web interface for drag-and-drop scanning

## Demo

![Demo](assets/demo.png)

The pipeline detects the tilted document, corrects its perspective, produces a clean black-and-white scan, and extracts the text.

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Image processing | OpenCV |
| OCR engine | EasyOCR |
| Web UI | Gradio |
| Deep learning | PyTorch |

## Installation

```bash
git clone https://github.com/FarzamFattahi/document-scanner.git
cd document-scanner
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

**Web interface** (recommended)
```bash
python src/app.py
```
Then open http://127.0.0.1:7860 and upload a document photo, or try the built-in examples.

**Command line**
```bash
python src/scanner.py data/samples/invoice.jpg
```

## How It Works

1. **Edge detection** — Canny edge detector finds sharp transitions in the image
2. **Contour finding** — Identifies the largest 4-point contour (the document)
3. **Perspective transform** — Homography matrix maps document corners to a flat rectangle
4. **Thresholding** — Adaptive threshold produces a clean, print-like output
5. **OCR** — EasyOCR extracts text from the corrected image

If no document boundary is found (e.g. the input is already a flat screenshot),
the pipeline skips perspective correction and runs OCR directly on the image,
upscaling it first if the resolution is too low for reliable text recognition.

## License

MIT
