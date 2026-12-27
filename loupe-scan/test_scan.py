"""End-to-end comparator/1 checks on known, synthetic changes."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw

from samples import HEIGHT, WIDTH, pdf, receipt, scan, text

ROOT = Path(__file__).resolve().parent
MANIFEST = json.loads((ROOT / "docloop.impl.json").read_bytes())
ENTRY = MANIFEST["entry"]["run"]
STD = pdf(receipt())


def sha(data):
    return hashlib.sha256(data).hexdigest()


class TestScan(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dir = Path(temp.name)
        self.left = self.dir / "input" / "a.pdf"
        self.left.parent.mkdir()
        self.right = self.dir / "b.pdf"
        self.params = {"mode": "render", "left": {"kind": "render_bundle", "pdf": {"path": "input\\a.pdf"}},
                       "right": {"kind": "render_bundle", "pdf": {"path": "b.pdf"},
                                 "view": {"revisions": "final", "comments": False}},
                       "outputs": ["report.json"], "options": {"x-loupe-pixel.threshold": 0}}
        self.request = {"schema": "docloop.request/1", "interface": "comparator", "id": "scan-test",
                        "method": "compare", "params": self.params}

    def command(self, *args, code=0):
        proc = subprocess.run([*ENTRY, *args], cwd=ROOT, capture_output=True,
                              env={**os.environ, "UV_OFFLINE": "1"}, timeout=40, check=False)
        self.assertEqual(proc.returncode, code, (proc.stdout, proc.stderr, args))
        return proc.stdout

    def run_pair(self, left, right, *, code=0, sample=False):
        self.left.write_bytes(left)
        self.right.write_bytes(right)
        path = self.dir / "request.json"
        path.write_text(json.dumps(self.request), encoding="utf-8-sig")
        out = Path(tempfile.mkdtemp(dir=self.dir))
        self.command("run", "--request", path, "--out", out, code=code)
        response = json.loads((out / "response.json").read_bytes())
        self.assertEqual(response["id"], "scan-test")
        self.response = response
        self.out = out
        if code:
            self.assertEqual(response["status"], "error")
            self.assertFalse((out / "report.json").exists())
            return response["error"]["code"]
        result = response["result"]["report"]
        data = (out / result["path"]).read_bytes()
        self.assertEqual(result["sha256"], sha(data))
        report = json.loads(data)
        for side, source in zip(("left", "right"), (left, right)):
            self.assertEqual(report[side]["sha256"], sha(source))
            self.assertEqual(response["provenance"]["inputs"][side], "sha256:" + sha(source))
        for i, diff in enumerate(report["diffs"]):
            self.assertEqual(diff["id"], f"d{i}")
            self.assertTrue(diff["root_cause"])
            for side in ("left", "right"):
                loc = diff.get(side)
                if loc:
                    self.assertLess(loc["page"], report[side]["page_count"])
                    if "bbox" in loc:
                        x, y, u, v = loc["bbox"]
                        self.assertTrue(0 <= x < u and 0 <= y < v, loc)
        if "visual_region_count" in report["metrics"]:
            self.assertEqual(report["metrics"]["visual_region_count"]["value"],
                             sum(d["kind"] == "visual.region" for d in report["diffs"]))
        if sample:
            target = ROOT / "test-output"
            target.mkdir(exist_ok=True)
            for name in ("report.json", "response.json"):
                (target / name).write_bytes((out / name).read_bytes())
        return report

    def test_manifest_and_self(self):
        self.assertEqual(json.loads(self.command("describe")), MANIFEST)
        for data in (STD, pdf(scan(receipt(), noisy=True))):
            result = self.run_pair(data, data)
            self.assertFalse(result["diffs"])
            self.assertIsNone(result["first_divergence"])
            self.assertEqual({m["value"] for m in result["metrics"].values()}, {0})

    def test_unchanged_scan_is_quiet_but_pixel_metric_is_raw(self):
        other = pdf(scan(receipt(), dpi=150, noisy=True))
        for a, b in ((STD, other), (other, STD)):
            result = self.run_pair(a, b)
            self.assertEqual(self.response["status"], "ok")
            self.assertEqual(result["x-loupe-scan.verdict"], "no_change_detected")
            self.assertEqual(result["diffs"], [])
            self.assertGreater(result["metrics"]["pixel_diff_ratio"]["value"], .8)
            self.assertEqual(result["metrics"]["pixel_diff_ratio"]["n"], WIDTH * HEIGHT * 4)

    def test_digit_both_orders_and_byte_reproducibility(self):
        other = pdf(scan(receipt("1356.00"), dpi=200, noisy=True))
        self.params["options"]["x-loupe-scan.crops"] = True
        original = self.run_pair(STD, other)
        data = (self.out / "report.json").read_bytes()
        preview = (self.out / "d0.png").read_bytes()
        self.assertEqual(original, self.run_pair(STD, other))
        self.assertEqual(data, (self.out / "report.json").read_bytes())
        self.assertEqual(preview, (self.out / "d0.png").read_bytes())
        self.assertEqual(original["first_divergence"], "d0")
        (mark,) = original["diffs"]
        self.assertEqual((mark["kind"], mark["left"]["text"]), ("visual.region", "8"))
        for side in ("left", "right"):
            x, y, u, v = mark[side]["bbox"]
            self.assertTrue(155 <= x < u < 172 and 120 < y < v < 139, mark)
        (reverse,) = self.run_pair(other, STD)["diffs"]
        self.assertEqual(reverse["left"], mark["right"])
        self.assertEqual(reverse["right"], mark["left"])

    def test_stale_ocr_cannot_hide_or_invent_changes(self):
        hidden = "BT /F 12 Tf 3 Tr 140 105 Td (1358.00) Tj ET"
        other = pdf(scan(receipt("1356.00"), overlay=hidden))
        (mark,) = self.run_pair(STD, other, sample=True)["diffs"]
        self.assertEqual(mark["left"]["text"], "8")
        self.assertNotIn("text", mark["right"])
        same = pdf(scan(receipt(), overlay=hidden.replace("1358", "9999")))
        self.assertEqual(self.run_pair(STD, same)["diffs"], [])

    def test_mark_in_scan_margin_is_retained(self):
        paper = scan(receipt())[0]
        shifted = Image.new("RGB", paper.size, "white")
        shifted.paste(paper, (42, 0))
        ImageDraw.Draw(shifted).rectangle((8, 80, 18, 145), fill="black")
        (mark,) = self.run_pair(STD, pdf((shifted, "")))["diffs"]
        self.assertIsNone(mark["left"])
        self.assertTrue(mark["right"]["bbox"][2] < 8, mark)

    def test_gentle_paper_distortion(self):
        for amount in ("1358.00", "1356.00"):
            paper = scan(receipt(amount))[0]
            y, x = np.indices((paper.height, paper.width), np.float32)
            pixels = cv.remap(np.array(paper), x + 1.4*np.cos(y/105), y + 1.4*np.sin(x/140),
                              cv.INTER_CUBIC, borderMode=cv.BORDER_REPLICATE)
            result = self.run_pair(STD, pdf((Image.fromarray(pixels), "")))
            self.assertTrue(result["x-loupe-scan.pages"][0]["local_correction"])
            self.assertEqual([d["left"]["text"] for d in result["diffs"]], [] if amount == "1358.00" else ["8"])

    def test_small_digit_and_decimal(self):
        for value, expected in (("1356.00", "8"), ("1358 00", ".")):
            result = self.run_pair(pdf(receipt(size=9)), pdf(scan(receipt(value, size=9))))
            (mark,) = result["diffs"]
            self.assertEqual(mark["left"]["text"], expected)
            self.assertLess(mark["left"]["bbox"][2] - mark["left"]["bbox"][0], 10)

    def test_one_stroke_in_a_han_character(self):
        def original(char):
            return receipt(extra=f"BT /CJK 18 Tf 35 20 Td ({char}) Tj ET")
        reference = pdf(original("A"))
        (change,) = self.run_pair(reference, pdf(scan(original("B"), noisy=True)))["diffs"]
        self.assertEqual(change["left"]["text"], "\u65e5")
        self.assertNotIn("text", change["right"])
        self.assertLess(change["left"]["bbox"][2], 48)

    def test_low_resolution_requires_review(self):
        result = self.run_pair(STD, pdf(scan(receipt(), dpi=96)))
        self.assertEqual(self.response["status"], "partial")
        self.assertEqual(result["x-loupe-scan.verdict"], "review")
        self.assertEqual(result["diffs"][0]["kind"], "x-loupe-scan.review")

    def test_bilevel_scan_reports_uncertainty_and_still_finds_amount(self):
        paper = scan(receipt("1356.00"), dpi=150, noisy=True)[0].convert("L").point(lambda p: 255 if p > 135 else 0)
        report = self.run_pair(STD, pdf((paper, "")))
        self.assertTrue(report["x-loupe-scan.pages"][0]["bilevel"])
        self.assertEqual(report["x-loupe-scan.verdict"], "review")
        self.assertTrue(any("8" in (d.get("left") or {}).get("text", "") for d in report["diffs"]))

    def test_stroke_edges_stay_in_review_evidence_beside_changed_digit(self):
        def ticks(offset):
            return " ".join(f"{22 + 15*i + (-1)**i*offset} 18 0.5 2 re f" for i in range(14))

        original = pdf(receipt(extra=ticks(0)))
        paper = pdf(scan(receipt("1356.00", extra=ticks(.5)), dpi=288))
        for a, b, native in ((original, paper, "left"), (paper, original, "right")):
            result = self.run_pair(a, b)
            self.assertEqual(self.response["status"], "partial")
            warning, mark = result["diffs"]
            self.assertEqual(warning["kind"], "x-loupe-scan.review")
            edges = warning["evidence"]["edge_marks"]
            self.assertEqual(len(edges), 14)
            for edge in edges:
                for side in ("left", "right"):
                    self.assertGreater(edge[side]["bbox"][1], 218)
            self.assertEqual(mark[native]["text"], "8")
            self.assertEqual(result["metrics"]["visual_region_count"]["value"], 1)

    def test_native_context_preserves_words(self):
        result = self.run_pair(STD, pdf(receipt().replace("Total due USD", "")))
        self.assertIn("Total due USD", [d["left"].get("text") for d in result["diffs"]])

    def test_multiple_edits_and_colour_change(self):
        red = "1 0 0 rg 12 35 3 70 re f"
        blue = "0 0 1 rg 12 35 3 70 re f"
        left = pdf(receipt(extra=red))
        right = pdf(scan(receipt("1356.00", extra=blue + " 0.6 g 40 20 90 3 re f")))
        result = self.run_pair(left, right)
        boxes = [d["left"]["bbox"] for d in result["diffs"]]
        self.assertEqual(len(boxes), 3, boxes)
        for x, y in ((13, 160), (163, 130), (70, 218)):
            self.assertTrue(any(l <= x <= u and t <= y <= b for l, t, u, b in boxes), boxes)

    def test_page_insert_and_delete_do_not_shift_the_tail(self):
        annex = text(40, 55, "ANNEX") + " 45 85 135 40 re f"
        digital = pdf(receipt(), annex)
        paper = pdf(scan(receipt()), scan(""), scan(annex))
        for a, b, present, missing, delta in ((digital, paper, "right", "left", 1),
                                               (paper, digital, "left", "right", -1)):
            result = self.run_pair(a, b)
            self.assertEqual(result["metrics"]["page_count_delta"]["value"], delta)
            (change,) = result["diffs"]
            self.assertEqual((change["kind"], change[present]["page"]), ("layout.page_count", 1))
            self.assertIsNone(change[missing])

    def test_insert_beside_a_rotated_scan(self):
        end = text(20, 80, "Total payable now 4900")
        upside_down = (scan(receipt())[0].rotate(180), "")
        paper = pdf(upside_down, scan(receipt("1356.00")), scan(end))
        result = self.run_pair(pdf(receipt(), end), paper)
        (change,) = result["diffs"]
        self.assertEqual((change["kind"], change["right"]["page"]), ("layout.page_count", 1))

    def test_alignment_cannot_silently_undo_a_large_move_or_page_swap(self):
        high, low = (text(20, y, "Service charge is approved") for y in (50, 145))
        result = self.run_pair(pdf(high, low), pdf(scan(low), scan(high)))
        self.assertEqual(result["x-loupe-scan.verdict"], "review")
        self.assertEqual(self.response["status"], "partial")
        self.assertEqual({d["left"]["page"] for d in result["diffs"]}, {0, 1})

    def test_unmatched_page_needs_manual_review(self):
        empty = pdf((Image.new("RGB", (560, 480), "white"), ""))
        result = self.run_pair(STD, empty)
        self.assertEqual(self.response["status"], "partial")
        self.assertTrue(self.response["warnings"])
        self.assertEqual(result["x-loupe-scan.verdict"], "review")
        self.assertEqual(result["diffs"][0]["kind"], "x-loupe-scan.review")

    def test_covered_text_is_not_quoted(self):
        covered = pdf(receipt(extra=text(40, 212, "HIDDEN") + " 35 18 100 25 re f"))
        result = self.run_pair(covered, pdf(scan(receipt())))
        self.assertTrue(result["diffs"])
        self.assertNotIn("HIDDEN", json.dumps(result))

    def test_digital_perturbations(self):
        mark = "1 0 0 rg 10 145 4 20 re f"
        inline = "q 16 0 0 12 10 145 cm BI /W 1 /H 1 /CS /G /BPC 8 /F /AHx ID 00> EI Q"
        original = text(10, 85, "A")
        for before, after in ((original, text(10.25, 85, "A")), (original, text(15, 85, "A")),
                              (original, text(10, 85, "B")), (original, text(10, 107, "A")),
                              (inline, ""), (mark, mark.replace("1 0 0", "0 0 1"))):
            result = self.run_pair(pdf(before), pdf(after))
            first = result["diffs"][0]
            self.assertEqual(first["left"]["page"], 0)
            self.assertTrue(8 <= first["left"]["bbox"][0] < 17)
        swapped = self.run_pair(pdf(mark, original), pdf(original, mark))
        self.assertEqual({d["left"]["page"] for d in swapped["diffs"]}, {0, 1})

    def test_direct_image_and_batch_boundary(self):
        image = self.dir / "scan.png"
        scan(receipt("1356.00"), noisy=True)[0].save(image)
        self.left.write_bytes(STD)
        out = self.dir / "out"
        self.command("compare", image, self.left, "--out", out)
        result = json.loads((out / "report.json").read_bytes())
        self.assertEqual(result["left"]["sha256"], sha(image.read_bytes()))
        self.assertEqual(result["diffs"][0]["right"]["text"], "8")
        self.assertTrue((out / "d0.png").is_file())
        self.command("compare", self.left, self.left, "--out", out, code=2)
        self.assertEqual(self.run_pair(STD, image.read_bytes(), code=2), "invalid_input")

    def test_sideways_jpeg_and_tiff(self):
        self.left.write_bytes(STD)
        image = scan(receipt("1356.00"), dpi=216, noisy=True)[0].rotate(90, expand=True)
        for ext in ("jpg", "tiff"):
            path = self.dir / f"input.{ext}"
            image.save(path, dpi=(216, 216))
            out = self.dir / ext
            self.command("compare", self.left, path, "--no-crops", "--out", out)
            (change,) = json.loads((out / "report.json").read_bytes())["diffs"]
            self.assertEqual(change["left"]["text"], "8")
            x, y, u, v = change["right"]["bbox"]
            self.assertTrue(117 < x < u < 141 and 105 < y < v < 128, change)
            self.assertFalse((out / "d0.png").exists())

    def test_invalid_inputs_and_limits(self):
        self.assertEqual(self.run_pair(STD, b"bad PDF", code=2), "invalid_input")
        self.assertEqual(self.run_pair(STD, pdf("", size=(20000, 20000)), code=3), "unsupported_feature")
        self.params["left"]["pdf"]["sha256"] = "0" * 64
        self.assertEqual(self.run_pair(STD, STD, code=2), "invalid_input")

    def test_metric_is_pixel_weighted_and_precedes_registration(self):
        self.params["dpi"] = 72
        result = self.run_pair(pdf("", "", size=(100, 100)), pdf("10 20 20 10 re f", "", size=(100, 100)))
        self.assertEqual(result["metrics"]["pixel_diff_ratio"], {"value": .01, "n": 20000, "per_page": [.02, 0.]})

    def test_requests_and_metrics(self):
        self.params["metrics"] = ["text_cer"]
        self.assertEqual(self.run_pair(STD, STD, code=3), "unsupported_feature")
        self.params["metrics"] = ["page_count_delta"]
        self.assertEqual(list(self.run_pair(STD, STD)["metrics"]), ["page_count_delta"])
        self.params["left"]["view"] = {"revisions": "original"}
        self.assertEqual(self.run_pair(STD, STD, code=2), "invalid_request")
        del self.params["left"]["view"]
        self.params["options"]["x-loupe-scan.ocr"] = "yes"
        self.assertEqual(self.run_pair(STD, STD, code=2), "invalid_request")
        self.params["options"] = {}
        self.request["deadline_ms"] = 1
        self.assertEqual(self.run_pair(STD, STD, code=4), "timeout")
