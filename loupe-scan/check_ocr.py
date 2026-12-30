"""Supplemental, offline checks after installing the pinned recognition weights."""
import json
import subprocess
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import recognize
import setup_ocr
from samples import pdf, receipt, scan

ROOT = Path(__file__).resolve().parent
ENTRY = json.loads((ROOT / "docloop.impl.json").read_bytes())["entry"]["run"]


class TestOCR(unittest.TestCase):
    def test_bad_weights_are_rejected(self):
        with self.assertRaises(ValueError):
            setup_ocr.verified_model(BytesIO(b"not the model"))
        with (tempfile.TemporaryDirectory() as temp, patch.object(recognize, "MODEL", Path(temp) / "absent"),
              self.assertRaisesRegex(RuntimeError, "setup_ocr")):
            recognize.Recognizer()

    def test_pinned_model_uses_visible_amount_in_either_order(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            digital = folder / "digital.pdf"
            paper = folder / "paper.pdf"
            digital.write_bytes(pdf(receipt()))
            stale = "BT /F 12 Tf 3 Tr 140 105 Td (1358.00) Tj ET"
            paper.write_bytes(pdf(scan(receipt("1356.00"), noisy=True, overlay=stale)))
            for side, left, right in [("left", paper, digital), ("right", digital, paper)]:
                for repeat in range(2):
                    out = folder / f"{side}-{repeat}"
                    subprocess.run([*ENTRY, "compare", left, right, "--out", out, "--ocr"], check=True,
                                   cwd=ROOT, capture_output=True, timeout=40)
                    data = (out / "report.json").read_bytes()
                    (change,) = json.loads(data)["diffs"]
                    self.assertEqual(change["kind"], "visual.region")
                    evidence = change["evidence"]["ocr"]
                    self.assertEqual(evidence["digital_context"], "1358.00")
                    self.assertEqual(evidence["text"], "1356.00")
                    self.assertEqual(evidence["side"], side)
                    self.assertGreaterEqual(evidence["min_score"], .75)
                self.assertEqual((folder / f"{side}-0" / "report.json").read_bytes(),
                                 (folder / f"{side}-1" / "report.json").read_bytes())
