"""Optional offline evidence from pre-cropped horizontal text lines."""
from __future__ import annotations

import math

import numpy as np
from PIL import Image

from setup_ocr import MODEL, verified_model


class Recognizer:
    def __init__(self):
        try:
            with MODEL.open("rb") as source:
                data = verified_model(source)
        except (OSError, ValueError) as exc:
            raise RuntimeError("OCR model missing or corrupt. Run python setup_ocr.py") from exc
        try:
            import onnxruntime as ort

            options = ort.SessionOptions()
            options.intra_op_num_threads = options.inter_op_num_threads = 1
            options.use_deterministic_compute = True
            self.session = ort.InferenceSession(data, options, providers=["CPUExecutionProvider"])
        except Exception as exc:
            raise RuntimeError("Cannot load the OCR runtime. Run uv sync --locked") from exc
        chars = self.session.get_modelmeta().custom_metadata_map["character"].splitlines()
        self.alphabet = ["", *chars, " "]

    def read(self, gray_image: np.ndarray) -> tuple[str, float]:
        """Return the transcript and weakest emitted CTC score. Skip oversized lines."""
        if gray_image.ndim != 2 or gray_image.dtype != np.uint8:
            raise ValueError("OCR requires a grayscale uint8 line")
        height, width = gray_image.shape
        if not height or not width or width * 48 > height * 2048:
            return "", 0.0
        w = math.ceil(48 * width / height)
        line = Image.fromarray(gray_image).resize((w, 48), Image.Resampling.BILINEAR)
        low, high = line.getextrema()
        if low == high:
            return "", 0.0

        # PP-OCRv4 expects three channels, height 48, and zero padding to width 320.
        tensor = np.zeros((1, 3, 48, max(w, 320)), dtype=np.float32)
        tensor[0, :, :, :w] = np.asarray(line, dtype=np.float32) / 127.5 - 1
        scores = self.session.run(None, {"x": tensor})[0][0]
        labels = scores.argmax(axis=1)
        # Collapse consecutive repeats before dropping blanks, preserving e.g. "00".
        keep = (labels != 0) & (labels != np.r_[-1, labels[:-1]])
        if not keep.any():
            return "", 0.0
        text = "".join(self.alphabet[i] for i in labels[keep])
        score = float(scores[keep, labels[keep]].min())
        return text, min(1.0, max(0.0, score))
