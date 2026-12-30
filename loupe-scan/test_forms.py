"""Scan detection through Form XObjects, using invented in-memory PDFs."""
import unittest
import zlib
from contextlib import closing

import pypdfium2 as pdfium
from PIL import Image

from documents import Limit, image_info, sheets
from evidence import Extras
from regions import per_page
from samples import HEIGHT, WIDTH, _stream, pdf, receipt, scan

IDENTITY = "1 0 0 1 0 0"
FULL = f"{WIDTH} 0 0 {HEIGHT} 0 0"
UNIT = (IDENTITY, IDENTITY, "0 0 1 1")
# The inner form maps the image to [3 5 5 7]. The outer form turns and
# translates it, with its own /Matrix restoring upright axes in [0 0 4 2].
NESTED = [
    ("2 0 0 1 2 1", "1 0 0 2 1 3", "2 1 4 2"),
    ("0 2 -1 0 7 -6", "0 -1 1 0 0 2", "0 0 2 4"),
]


def form_page(image, placement=FULL, forms=(UNIT,), *, overlay="", crop=False):
    """Wrap one image in forms, innermost first. Each level draws the last object."""
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Count 1 /Kids [3 0 R] >>",
        None,
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        _stream(zlib.compress(image.tobytes()), "/Type /XObject /Subtype /Image /ColorSpace /DeviceRGB "
                f"/Width {image.width} /Height {image.height} /BitsPerComponent 8 /Filter /FlateDecode"),
    ]

    def resources():
        return f"/Resources << /Font << /F 4 0 R >> /XObject << /X {len(objects)} 0 R >> >>"

    for cm, matrix, bbox in forms:
        objects.append(_stream(f"q {cm} cm /X Do Q".encode(),
                               f"/Type /XObject /Subtype /Form /BBox [{bbox}] /Matrix [{matrix}] {resources()}"))
    box = "[0 0 500 500] /Rotate 90 /CropBox [100 200 380 440]" if crop else f"[0 0 {WIDTH} {HEIGHT}]"
    objects[2] = (f"<< /Type /Page /Parent 2 0 R /MediaBox {box} "
                  f"/Contents {len(objects)+1} 0 R {resources()} >>").encode()
    objects.append(_stream(f"q {placement} cm /X Do Q\n{overlay}".encode()))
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


def measure(data):
    with pdfium.PdfDocument(data) as doc, closing(doc[0]) as page:
        return image_info(page)


class TestForms(unittest.TestCase):
    def test_scaled_and_nested_scans_both_orders(self):
        for amount, cm, forms in [("1358.00", FULL, [UNIT]), ("1356.00", "70 0 0 120 0 0", NESTED)]:
            image, _ = scan(receipt(amount), dpi=200, noisy=True)
            wrapped = form_page(image, cm, forms)
            with pdfium.PdfDocument(pdf(receipt())) as digital, pdfium.PdfDocument(wrapped) as paper:
                for a, b, ref, side in [(digital, paper, "left", "right"), (paper, digital, "right", "left")]:
                    with self.subTest(amount=amount, scan=side):
                        diffs = []
                        info = per_page(*sheets(a, b, 0, 0), diffs, Extras(None, None))
                        self.assertEqual(info["scans"], [side])
                        self.assertEqual(info["method"], "registered")
                        self.assertEqual(info["estimated_scan_dpi"], 200)
                        if amount == "1358.00":
                            self.assertEqual(diffs, [])
                        else:
                            (mark,) = diffs
                            self.assertEqual((mark["kind"], mark[ref]["text"]), ("visual.region", "8"))
                            self.assertLess(mark[side]["bbox"][2] - mark[side]["bbox"][0], 12)

    def test_nested_axes_and_offset_crop(self):
        for size, cm, expected in [
            ((720, 840), "0 60 -140 0 380 200", (True, 840)),
            ((840, 720), "-70 0 0 120 380 200", (True, 840)),
            ((840, 720), "70 0 0 120 360 200", (False, 840)),  # visible strip, same density
            ((840, 720), "70 0 0 120 370 200", (False, None)),
            ((840, 720), "0 0 0 120 100 200", (False, None)),  # zero width
        ]:
            with self.subTest(cm=cm):
                data = form_page(Image.new("RGB", size), cm, NESTED, crop=True)
                self.assertEqual(measure(data), expected)

    def test_lower_density_axis_triggers_review(self):
        image = scan(receipt())[0].resize((840, 360))  # 216 dpi across, 108 dpi down
        wrapped = form_page(image, "70 0 0 120 0 0", NESTED)
        with pdfium.PdfDocument(pdf(receipt())) as a, pdfium.PdfDocument(wrapped) as b:
            diffs = []
            info = per_page(*sheets(a, b, 0, 0), diffs, Extras(None, None))
            self.assertEqual((info.get("estimated_scan_dpi"), info.get("review")), (108, "resolution"))
            self.assertEqual(diffs[0]["kind"], "x-loupe-scan.review")

    def test_small_decorations_preserve_digital_text(self):
        for cm, form in [
            (".1 0 0 .1 200 40", (FULL, IDENTITY, "0 0 280 240")),
            ("190 190 -5 5 15 20", UNIT),  # a large bounding box around a thin diagonal
            (FULL, (IDENTITY, IDENTITY, "0 0 .1 .2")),  # clipped by the form
        ]:
            with self.subTest(cm=cm):
                data = form_page(Image.new("RGB", (28, 24)), cm, [form], overlay=receipt())
                self.assertEqual(measure(data), (False, None))
                with pdfium.PdfDocument(data) as a, pdfium.PdfDocument(pdf(receipt())) as b:
                    decorative, _ = sheets(a, b, 0, 0)
                    self.assertFalse(decorative.scan)
                    self.assertTrue(decorative.glyphs)

    def test_form_depth_limit(self):
        image = Image.new("RGB", (280, 240))
        self.assertEqual(measure(form_page(image, forms=[UNIT] * 14)), (True, 280))
        with self.assertRaisesRegex(Limit, "more than 14 nested PDF forms"):
            measure(form_page(image, forms=[UNIT] * 15))
