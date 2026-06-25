"""
OCR module — extracts text from a scanned document image using EasyOCR.
"""

import easyocr
import numpy as np

# Reader is expensive to initialize (loads the neural net model).
# We create it once and reuse it for all calls.
_reader = None


def get_reader(languages: list[str] = ["en"]) -> easyocr.Reader:
    global _reader
    if _reader is None:
        print("Loading OCR model (first run only)...")
        _reader = easyocr.Reader(languages, gpu=False, verbose=False)
    return _reader


def extract_text(image: np.ndarray) -> str:
    """
    Run OCR on a grayscale or BGR image.
    Returns a single string with newline-separated lines.
    """
    reader = get_reader()
    results = reader.readtext(image)

    # Each result is: (bounding_box, text, confidence)
    # Filter out low-confidence detections and join lines top-to-bottom
    lines = [text for (_, text, confidence) in results if confidence > 0.3]
    return "\n".join(lines)
