# Project 1: Smart Document Scanner

**Status:** 🔧 In progress  
**Difficulty:** Beginner-friendly  
**Estimated time:** 2–3 sessions  

---

## Purpose
Build a pipeline that takes a photo of a document (receipt, notebook page, whiteboard) and outputs a clean, flat, high-contrast scan — like Adobe Scan or CamScanner, but built from scratch. This teaches the geometric heart of computer vision.

## What You Will Learn
- How images are represented as NumPy arrays
- Contour detection and edge finding
- Perspective transform (homography) — the math behind "unwarping" a tilted document
- Adaptive thresholding for clean black-and-white output
- Integrating an OCR engine to extract text
- Packaging a CV pipeline into a usable app

## Key Technologies
- **OpenCV** — image processing backbone
- **PyTorch** (intro) — understand tensors vs NumPy arrays
- **PaddleOCR** — state-of-the-art OCR (better than Tesseract)
- **Gradio** — quick web UI to demo the scanner

## Steps (filled in as we go)
- [x] Step 1: Environment setup (Python venv, install deps)
- [x] Step 2: Load and display images with OpenCV
- [x] Step 3: Edge detection (Canny) and contour finding
- [x] Step 4: Identify document corners (largest 4-point contour)
- [x] Step 5: Apply perspective transform to flatten document
- [x] Step 6: Adaptive thresholding for scan-like output
- [x] Step 7: Integrate EasyOCR for text extraction
- [x] Step 8: Build Gradio UI (upload image → get scan + extracted text)
- [ ] Step 9: Test on a real phone photo of a document
- [ ] Step 10: Polish, push final version to GitHub

## Progress Notes
*(Updated each session)*

## GitHub Repo
https://github.com/FarzamFattahi/cv-document-scanner
