# Project 1: Smart Document Scanner

**Status:** 🔲 Not started  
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
- [ ] Step 1: Environment setup (Python venv, install deps)
- [ ] Step 2: Load and display images with OpenCV
- [ ] Step 3: Edge detection (Canny) and contour finding
- [ ] Step 4: Identify document corners (largest 4-point contour)
- [ ] Step 5: Apply perspective transform to flatten document
- [ ] Step 6: Adaptive thresholding for scan-like output
- [ ] Step 7: Integrate PaddleOCR for text extraction
- [ ] Step 8: Build Gradio UI (upload image → get scan + extracted text)
- [ ] Step 9: Polish, README, push to GitHub

## Progress Notes
*(Updated each session)*

## GitHub Repo
https://github.com/FarzamFattahi/cv-document-scanner
