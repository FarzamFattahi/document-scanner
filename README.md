# Document Scanner

A production-ready document scanning pipeline that detects document boundaries in photos and outputs clean, flat, high-contrast scans — with integrated OCR for full text extraction.

## Features

- Automatic document boundary detection using contour analysis
- Perspective correction via homography transform
- Adaptive thresholding for clean black-and-white output
- Text extraction with PaddleOCR (supports 80+ languages)
- Web interface for drag-and-drop scanning
- Batch processing mode for folders of images

## Demo

![Demo](assets/demo.gif)

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Image processing | OpenCV |
| OCR engine | PaddleOCR |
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

**Web interface**
```bash
python src/app.py
```

**Command line**
```bash
python src/scan.py --input photo.jpg --output scan.jpg
```

**Batch mode**
```bash
python src/scan.py --input ./photos/ --output ./scans/
```

## How It Works

1. **Edge detection** — Canny edge detector finds sharp transitions in the image
2. **Contour finding** — Identifies the largest 4-point contour (the document)
3. **Perspective transform** — Homography matrix maps document corners to a flat rectangle
4. **Thresholding** — Adaptive threshold produces a clean, print-like output
5. **OCR** — PaddleOCR extracts text from the corrected image

## License

MIT
