"""Install only the pinned PP-OCRv4 recognizer from the RapidOCR wheel."""
from __future__ import annotations

import hashlib
import io
import json
import tempfile
import urllib.request
import zipfile
from http.client import HTTPException
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / ".models" / "ch_PP-OCRv4_rec_infer.onnx"
MODEL_SIZE = 10_857_958
WHEEL = (
    "https://files.pythonhosted.org/packages/ba/12/"
    "1e5497183bdbe782dbb91bad1d0d2297dba4d2831b2652657f7517bfc6df/"
    "rapidocr_onnxruntime-1.4.4-py3-none-any.whl"
)
WHEEL_SIZE = 14_915_192
WHEEL_SHA256 = "971d7d5f223a7a808662229df1ef69893809d8457d834e6373d3854bc1782cbf"


def verified_model(stream) -> bytes:
    manifest = json.loads((ROOT / "docloop.impl.json").read_bytes())
    digest = manifest["requirements"]["models"][0]["sha256"]
    data = stream.read(MODEL_SIZE + 1)
    if len(data) != MODEL_SIZE or hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("OCR model size or SHA-256 mismatch")
    return data


def install():
    try:
        with MODEL.open("rb") as source:
            verified_model(source)
        return
    except (FileNotFoundError, ValueError):
        pass
    with urllib.request.urlopen(WHEEL, timeout=60) as response:
        wheel = response.read(WHEEL_SIZE + 1)
    if len(wheel) != WHEEL_SIZE or hashlib.sha256(wheel).hexdigest() != WHEEL_SHA256:
        raise ValueError("RapidOCR wheel size or SHA-256 mismatch")
    with (zipfile.ZipFile(io.BytesIO(wheel)) as archive,
          archive.open("rapidocr_onnxruntime/models/" + MODEL.name) as source):
        data = verified_model(source)
    MODEL.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=MODEL.parent) as directory:
        temp = Path(directory) / MODEL.name
        temp.write_bytes(data)
        temp.replace(MODEL)


if __name__ == "__main__":
    try:
        install()
    except (OSError, HTTPException, ValueError, zipfile.BadZipFile) as exc:
        raise SystemExit(f"OCR setup failed: {exc}") from exc
    print(f"Verified {MODEL.name}")
