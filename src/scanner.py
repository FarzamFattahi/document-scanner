"""
Document Scanner Pipeline
Detects a document in a photo, corrects its perspective, and extracts text.
"""

import cv2
import numpy as np


# ──────────────────────────────────────────────
# STEP 1: Load & inspect an image
# ──────────────────────────────────────────────

def load_image(path: str) -> np.ndarray:
    image = cv2.imread(path)
    if image is None:
        raise FileNotFoundError(f"Could not load image: {path}")
    return image


def resize_for_display(image: np.ndarray, max_height: int = 800) -> np.ndarray:
    """Shrink large images so they fit on screen, preserving aspect ratio."""
    h, w = image.shape[:2]
    if h <= max_height:
        return image
    scale = max_height / h
    return cv2.resize(image, (int(w * scale), int(h * scale)))


# ──────────────────────────────────────────────
# STEP 2: Find document edges
# ──────────────────────────────────────────────

def find_document_contour(image: np.ndarray) -> np.ndarray | None:
    """
    Returns the 4 corner points of the document in the image,
    or None if no document is found.
    """
    # Convert to grayscale — edge detection works on intensity, not color
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Gaussian blur removes noise so edges are clean
    blurred = cv2.GaussianBlur(gray, ksize=(5, 5), sigmaX=0)

    # Canny finds pixels where intensity changes sharply (edges)
    edges = cv2.Canny(blurred, threshold1=75, threshold2=200)

    # Dilate edges slightly so gaps get closed
    kernel = np.ones((3, 3), np.uint8)
    edges = cv2.dilate(edges, kernel, iterations=1)

    # Find all contours in the edge image
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    # Sort contours by area, largest first
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:5]

    for contour in contours:
        # Approximate the contour to a polygon
        perimeter = cv2.arcLength(contour, closed=True)
        approx = cv2.approxPolyDP(contour, epsilon=0.02 * perimeter, closed=True)

        # A document has exactly 4 corners
        if len(approx) == 4:
            return approx.reshape(4, 2).astype(np.float32)

    return None


# ──────────────────────────────────────────────
# STEP 3: Perspective transform (warp to flat)
# ──────────────────────────────────────────────

def order_points(pts: np.ndarray) -> np.ndarray:
    """
    Sort 4 corner points into: [top-left, top-right, bottom-right, bottom-left].
    Required so the perspective transform maps to the right output corners.
    """
    rect = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]   # top-left: smallest x+y
    rect[2] = pts[np.argmax(s)]   # bottom-right: largest x+y
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]  # top-right: smallest x-y
    rect[3] = pts[np.argmax(diff)]  # bottom-left: largest x-y
    return rect


def warp_perspective(image: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """Warp the detected document region into a flat, upright rectangle."""
    rect = order_points(corners)
    tl, tr, br, bl = rect

    # Compute output width: longest of top and bottom edge
    width_top = np.linalg.norm(tr - tl)
    width_bot = np.linalg.norm(br - bl)
    out_width = int(max(width_top, width_bot))

    # Compute output height: longest of left and right edge
    height_left = np.linalg.norm(bl - tl)
    height_right = np.linalg.norm(br - tr)
    out_height = int(max(height_left, height_right))

    # Destination corners: a perfect rectangle
    dst = np.array([
        [0,          0],
        [out_width,  0],
        [out_width,  out_height],
        [0,          out_height],
    ], dtype=np.float32)

    # Compute and apply the homography matrix
    matrix = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(image, matrix, (out_width, out_height))
    return warped


# ──────────────────────────────────────────────
# STEP 4: Clean up — make it look like a scan
# ──────────────────────────────────────────────

def apply_scan_effect(image: np.ndarray) -> np.ndarray:
    """Convert warped image into a clean black-and-white scan."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    # Adaptive threshold handles uneven lighting across the page
    scanned = cv2.adaptiveThreshold(
        gray,
        maxValue=255,
        adaptiveMethod=cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        thresholdType=cv2.THRESH_BINARY,
        blockSize=21,
        C=10,
    )
    return scanned


# ──────────────────────────────────────────────
# Full pipeline
# ──────────────────────────────────────────────

def scan_document(image_path: str) -> tuple[np.ndarray, np.ndarray | None]:
    """
    Run the full scan pipeline on an image file.
    Returns (scanned_image, annotated_original).
    scanned_image: clean B&W scan
    annotated_original: original with detected corners drawn (for debugging)
    """
    original = load_image(image_path)
    image = resize_for_display(original)

    corners = find_document_contour(image)

    if corners is None:
        print("No document detected — returning grayscale fallback.")
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        _, fallback = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return fallback, image

    # Draw detected corners on a copy of the original (for visualization)
    annotated = image.copy()
    cv2.drawContours(annotated, [corners.astype(np.int32)], -1, (0, 255, 0), 3)

    warped = warp_perspective(image, corners)
    scanned = apply_scan_effect(warped)

    return scanned, annotated


# ──────────────────────────────────────────────
# Quick test — run this file directly to verify
# ──────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    path = sys.argv[1] if len(sys.argv) > 1 else "data/samples/test.jpg"
    scanned, annotated = scan_document(path)

    cv2.imshow("Detected document", annotated)
    cv2.imshow("Scanned output", scanned)
    print("Press any key to close.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    cv2.imwrite("data/samples/scanned_output.jpg", scanned)
    print("Saved → data/samples/scanned_output.jpg")
