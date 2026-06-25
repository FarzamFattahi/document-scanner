"""
OCR module — extracts text from a scanned document image using EasyOCR.
"""

import easyocr
import numpy as np
import cv2

# Reader is expensive to initialize (loads the neural net model).
# We create it once and reuse it for all calls.
_reader = None


def get_reader(languages: list[str] = ["en"]) -> easyocr.Reader:
    global _reader
    if _reader is None:
        print("Loading OCR model (first run only)...")
        _reader = easyocr.Reader(languages, gpu=False, verbose=False)
    return _reader


def upscale_if_small(image: np.ndarray, min_side: int = 1000) -> np.ndarray:
    """
    Small images (e.g. screenshots, UI cards) have too few pixels per
    character for OCR to read reliably. Upscale them so text is legible.
    """
    h, w = image.shape[:2]
    shortest = min(h, w)
    if shortest >= min_side:
        return image
    scale = min_side / shortest
    return cv2.resize(image, (int(w * scale), int(h * scale)),
                      interpolation=cv2.INTER_CUBIC)


def extract_text(image: np.ndarray) -> str:
    """
    Run OCR on a grayscale or BGR image.
    Returns a single string with newline-separated lines.
    """
    image = upscale_if_small(image)
    reader = get_reader()
    results = reader.readtext(image)

    # Each result is: (bounding_box, text, confidence)
    # Filter out low-confidence detections and join lines top-to-bottom
    lines = [text for (_, text, confidence) in results if confidence > 0.1]
    return "\n".join(lines)
