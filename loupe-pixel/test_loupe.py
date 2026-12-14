"""Black-box checks using small PDFs generated independently of any DOCX renderer."""
from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MANIFEST = json.loads((ROOT / "docloop.impl.json").read_bytes())
ENTRY = MANIFEST["entry"]["run"]
A = "BT /F 20 Tf 10 70 Td (A) Tj ET"
B = "BT /F 20 Tf 10 70 Td (B) Tj ET"


def pdf(*streams, size=(100, 100)):
    """Uncompressed PDF pages, with coordinates in pt from the bottom left."""
    pages = " ".join(f"{4 + i * 2} 0 R" for i in range(len(streams)))
    objects = ["<< /Type /Catalog /Pages 2 0 R >>",
               f"<< /Type /Pages /Kids [{pages}] /Count {len(streams)} >>",
               "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    for stream in streams:
        objects.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {size[0]} {size[1]}] "
                       f"/Resources << /Font << /F 3 0 R >> >> /Contents {len(objects) + 2} 0 R >>")
        objects.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")
    data = "%PDF-1.4\n"
    offsets = []
    for index, obj in enumerate(objects, start=1):
        offsets.append(len(data))
        data += f"{index} 0 obj\n{obj}\nendobj\n"
    start = len(data)
    data += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n"
    data += "".join(f"{offset:010d} 00000 n \n" for offset in offsets)
    return (data + f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{start}\n%%EOF\n").encode()


class BatchTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.work = Path(work.name)
        (self.work / "in").mkdir()
        self.request = {
            "schema": "docloop.request/1", "id": "test", "interface": "comparator", "method": "compare",
            "params": {"mode": "render", "outputs": ["report.json"],
                       "left": {"kind": "render_bundle", "pdf": {"path": "in\\left.pdf"}},
                       "right": {"kind": "render_bundle", "pdf": {"path": "in/right.pdf"},
                                 "view": {"revisions": "final", "comments": False}}}
        }

    def invoke(self, left, right, expected=0, out=None):
        out = out or Path(tempfile.mkdtemp(dir=self.work))
        (self.work / "in/left.pdf").write_bytes(left)
        (self.work / "in/right.pdf").write_bytes(right)
        path = self.work / "request.json"
        path.write_text(json.dumps(self.request), encoding="utf-8-sig")
        proc = subprocess.run([*ENTRY, "run", "--request", path, "--out", out], cwd=ROOT, timeout=20)
        response = json.loads((out / "response.json").read_bytes())
        self.assertEqual(proc.returncode, expected, response)
        self.assertEqual(response["id"], "test")
        if expected:
            self.assertEqual(response["status"], "error")
            self.assertFalse((out / "report.json").exists())
            return response["error"]["code"]
        self.assertEqual(response["status"], "ok")
        report = response["result"]["report"]
        data = (out / report["path"]).read_bytes()
        self.assertEqual(report["sha256"], hashlib.sha256(data).hexdigest())
        value = json.loads(data)
        for side, blob in [("left", left), ("right", right)]:
            digest = hashlib.sha256(blob).hexdigest()
            self.assertEqual(value[side]["sha256"], digest)
            self.assertEqual(response["provenance"]["inputs"][side], "sha256:" + digest)
        return value

    def test_describe(self):
        self.assertEqual(json.loads(subprocess.check_output([*ENTRY, "describe"], cwd=ROOT)), MANIFEST)

    def test_self_and_metadata_only_change(self):
        doc = pdf(A, B)
        for other in (doc, doc + b"% extra metadata\n"):
            report = self.invoke(doc, other)
            self.assertEqual(report["diffs"], [])
            self.assertIsNone(report["first_divergence"])
            self.assertEqual([m["value"] for m in report["metrics"].values()], [0, 0, 0])

    def test_visual_perturbations(self):
        image = "q 10 0 0 10 10 70 cm BI /W 1 /H 1 /CS /G /BPC 8 /F /AHx ID 00> EI Q"
        for name, left, right in [
            ("quarter point", pdf(A), pdf(A.replace("10 70", "10.25 70"))),
            ("five points", pdf(A), pdf(A.replace("10 70", "15 70"))),
            ("substitution", pdf(A), pdf(B)),
            ("line wrap", pdf(A + " " + B.replace("10 70", "30 70")), pdf(A + " " + B.replace("70", "40"))),
            ("page swap", pdf(A, B), pdf(B, A)),
            ("image removed", pdf(image), pdf("")),
            ("change bar recoloured", pdf("1 0 0 rg 10 70 2 10 re f"), pdf("0 0 1 rg 10 70 2 10 re f")),
        ]:
            with self.subTest(name=name):
                self.request["params"]["dpi"] = 288
                report = self.invoke(left, right)
                self.assertGreater(report["metrics"]["pixel_diff_ratio"]["value"], 0)
                self.assertEqual(report["metrics"]["visual_region_count"]["value"], len(report["diffs"]))
                first = report["diffs"][0]
                self.assertEqual(report["first_divergence"], first["id"])
                self.assertTrue(first["root_cause"])
                self.assertEqual(first["kind"], "visual.region")
                self.assertEqual(first["left"]["page"], 0)
                x0, y0, x1, y1 = first["left"]["bbox"]
                start = 30 if name == "line wrap" else 10
                self.assertTrue(start - 1 <= x0 < x1 <= start + 22, first)
                self.assertTrue(13 <= y0 < y1 <= 32, first)

    def test_pixel_ratio_dpi_threshold_and_repeat(self):
        a, b = pdf("", ""), pdf("10 70 20 10 re f", "")
        self.request["params"]["dpi"] = 72
        report = self.invoke(a, b, out=ROOT / "test-output")
        self.assertEqual(report["metrics"]["pixel_diff_ratio"], {"n": 20000, "value": .01, "per_page": [.02, 0]})
        self.assertEqual(report["diffs"][0]["right"]["bbox"], [10, 20, 30, 30])
        repeated = self.work / "repeat"
        repeated.mkdir()
        self.assertEqual(self.invoke(a, b, out=repeated), report)
        self.assertEqual((repeated / "report.json").read_bytes(), (ROOT / "test-output/report.json").read_bytes())
        self.request["params"]["options"] = {"x-loupe-pixel.threshold": 255}
        self.assertEqual(self.invoke(a, b)["diffs"], [])

    def test_page_delta_and_size(self):
        a, b = pdf(A), pdf(A, "")
        self.assertEqual(self.invoke(a, b)["metrics"]["page_count_delta"]["value"], 1)
        result = self.invoke(b, a)
        self.assertEqual(result["metrics"]["page_count_delta"]["value"], -1)
        self.assertEqual(result["diffs"][0]["kind"], "layout.page_count")
        self.assertIsNone(result["diffs"][0]["right"])
        self.assertEqual(self.invoke(pdf(""), pdf("", size=(120, 100)))["diffs"][0]["kind"], "layout.position")

    def test_invalid_inputs(self):
        a = pdf(A)
        self.assertEqual(self.invoke(a, b"broken", 2), "invalid_input")
        self.assertEqual(self.invoke(a, pdf("", size=(20000, 20000)), 3), "unsupported_feature")
        self.request["params"]["right"]["pdf"]["sha256"] = "0" * 64
        self.assertEqual(self.invoke(a, a, 2), "invalid_input")

    def test_request_errors(self):
        a = pdf(A)
        self.request["deadline_ms"] = 1
        self.assertEqual(self.invoke(a, a, 4), "timeout")
        del self.request["deadline_ms"]
        self.request["params"]["metrics"] = ["text_cer"]
        self.assertEqual(self.invoke(a, a, 3), "unsupported_feature")
        self.request["params"]["metrics"] = ["page_count_delta"]
        self.assertEqual(list(self.invoke(a, a)["metrics"]), ["page_count_delta"])
        self.request["params"]["right"]["view"]["revisions"] = "original"
        self.assertEqual(self.invoke(a, a, 2), "invalid_request")
        self.request["params"]["right"]["view"]["revisions"] = "markup"
        self.assertEqual(self.invoke(a, a, 2), "invalid_request")
