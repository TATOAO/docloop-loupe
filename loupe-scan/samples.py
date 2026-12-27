"""Small invented PDF pages. No external fonts, scanner or network needed."""
from __future__ import annotations

import zlib
from contextlib import closing
from io import BytesIO

import numpy as np
import pypdfium2 as pdfium
from PIL import Image, ImageFilter

WIDTH, HEIGHT = 280, 240


def text(x, y, words, size=12):
    return f"BT /F {size} Tf {x} {HEIGHT-y} Td ({words}) Tj ET"


def receipt(amount="1358.00", size=12, extra=""):
    return "\n".join([
        text(20, 30, "Statement of account", 15), text(20, 55, "Period ending 30 June"),
        text(20, 80, "Invoice reference 26897"), text(20, 105, "Pay within 14 days"),
        text(20, 135, "Total due USD"), text(140, 135, amount, size),
        text(20, 165, "Account reference 4002"), text(20, 190, "Quote this number on payment"), extra,
    ])


def _stream(data, params=""):
    return f"<< /Length {len(data)} {params} >>\nstream\n".encode() + data + b"\nendstream"


def _two_glyphs():
    """A Type 3 test font with two Han characters, drawn here as rectangles."""
    frame = (b"600 0 0 0 600 700 d1 40 0 500 40 re 40 650 500 40 re "
             b"40 0 40 680 re 500 0 40 680 re ")
    return [
        (b"<< /Type /Font /Subtype /Type3 /FontBBox [0 0 600 700] /FontMatrix [.001 0 0 .001 0 0] "
        b"/CharProcs << /A 5 0 R /B 6 0 R >> /Encoding << /Type /Encoding /Differences [65 /A /B] >> "
        b"/FirstChar 65 /LastChar 66 /Widths [600 600] /Resources << >> /ToUnicode 7 0 R >>"),
        _stream(frame + b"40 320 460 40 re f"), _stream(frame + b"40 215 460 40 re 40 430 460 40 re f"),
        _stream(b"begincmap 1 begincodespacerange <00> <FF> endcodespacerange "
                b"2 beginbfchar <41> <65E5> <42> <76EE> endbfchar endcmap"),
    ]


def pdf(*pages, size=(WIDTH, HEIGHT)):
    """Each page is a content stream or a pair of image and additional PDF commands."""
    objects = [b"<< /Type /Catalog /Pages 2 0 R >>", None, b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    kids = []
    cjk = any(isinstance(p, str) and "/CJK" in p for p in pages)
    if cjk:
        objects.extend(_two_glyphs())
    for page in pages:
        resources = "/Font << /F 3 0 R /CJK 4 0 R >>" if cjk else "/Font << /F 3 0 R >>"
        if isinstance(page, tuple):
            image, extra = page
            pixels = zlib.compress(image.convert("RGB").tobytes())
            objects.append(_stream(pixels, f"/Type /XObject /Subtype /Image /ColorSpace /DeviceRGB "
                                   f"/Width {image.width} /Height {image.height} /BitsPerComponent 8 /Filter /FlateDecode"))
            resources += f" /XObject << /Scan {len(objects)} 0 R >>"
            page = f"q {size[0]} 0 0 {size[1]} 0 0 cm /Scan Do Q\n" + extra
        objects.append(_stream(page.encode()))
        objects.append((f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {size[0]} {size[1]}] "
                        f"/Contents {len(objects)} 0 R /Resources << {resources} >> >>").encode())
        kids.append(f"{len(objects)} 0 R")
    objects[1] = f"<< /Type /Pages /Count {len(kids)} /Kids [{' '.join(kids)}] >>".encode()
    data = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, obj in enumerate(objects, 1):
        offsets.append(len(data))
        data.extend(f"{i} 0 obj\n".encode() + obj + b"\nendobj\n")
    start = len(data)
    data.extend(f"xref\n0 {len(objects)+1}\n0000000000 65535 f \n".encode())
    for offset in offsets:
        data.extend(f"{offset:010d} 00000 n \n".encode())
    data.extend(f"trailer\n<< /Root 1 0 R /Size {len(objects)+1} >>\nstartxref\n{start}\n%%EOF\n".encode())
    return bytes(data)


def scan(content, *, dpi=216, noisy=False, overlay=""):
    """Create an image-only page, optionally with an untrusted OCR layer."""
    with pdfium.PdfDocument(pdf(content)) as doc, closing(doc[0]) as page, closing(page.render(scale=dpi/72)) as bm:
        image = bm.to_pil().convert("RGB")
    if noisy:
        image = image.rotate(.85, Image.Resampling.BICUBIC, translate=(4, -3), fillcolor="white")
        image = image.filter(ImageFilter.GaussianBlur(.45))
        grain = np.random.default_rng(18).integers(-5, 6, (image.height, image.width, 1), dtype=np.int16)
        image = Image.fromarray(np.uint8(10 + np.asarray(image) * .90 + grain))
        buf = BytesIO()
        image.save(buf, format="JPEG", quality=74)
        image = Image.open(buf).convert("RGB")
    return image, overlay

if __name__ == "__main__":
    from pathlib import Path

    dest = Path(__file__).resolve().parent / "test-output" / "sample"
    dest.mkdir(exist_ok=True, parents=True)
    (dest / "digital.pdf").write_bytes(pdf(receipt()))
    (dest / "scan.pdf").write_bytes(pdf(scan(receipt("1356.00"), dpi=200, noisy=True)))
