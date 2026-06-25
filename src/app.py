"""
Document Scanner — Gradio web app.
Upload a photo of a document → get a clean scan + extracted text.
"""

import sys
import os
os.environ["PYTHONIOENCODING"] = "utf-8"
sys.path.insert(0, os.path.dirname(__file__))

import cv2
import numpy as np
import gradio as gr
from scanner import scan_document, load_image
from ocr import extract_text


def process(image_path: str) -> tuple[np.ndarray, str]:
    """
    Full pipeline: photo → scanned image + OCR text.
    Called by Gradio on every upload.
    """
    if image_path is None:
        return None, "Please upload an image first."
    scanned, annotated = scan_document(image_path)
    text = extract_text(scanned)
    return scanned, text


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="Document Scanner") as demo:
        gr.Markdown("# Document Scanner\nUpload a photo of any document to get a clean scan and extracted text.")

        with gr.Row():
            with gr.Column():
                input_image = gr.Image(label="Upload document photo", type="filepath")
                scan_btn = gr.Button("Scan", variant="primary")

            with gr.Column():
                output_scan = gr.Image(label="Scanned output")
                output_text = gr.Textbox(label="Extracted text", lines=12)

        scan_btn.click(
            fn=process,
            inputs=input_image,
            outputs=[output_scan, output_text],
        )

        gr.Examples(
            examples=[
                ["data/samples/invoice.jpg"],
                ["data/samples/meeting_notes.jpg"],
                ["data/samples/letter.jpg"],
            ],
            inputs=input_image,
        )

    return demo


if __name__ == "__main__":
    print("Warming up OCR model...")
    from ocr import get_reader
    get_reader()
    print("OCR ready.")
    app = build_ui()
    app.launch()
