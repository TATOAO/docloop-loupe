"""Generated scans with independently varied cell colour, ink and edits."""
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np
import pypdfium2 as pdfium
from PIL import ImageDraw

from alignment import register, warp
from documents import sheets
from evidence import Extras
from regions import per_page
from samples import HEIGHT, pdf, receipt, scan, text

FILLS = ("1 1 1", "1 1 0", "1 .75 0", "0 1 0", "0 1 1",
         "1 .95 .2", ".57 .82 .31", "1 1 .6", ".74 .84 .93")
INKS = ("0 0 0", ".5 .5 .5", ".75 .75 .75")
ORIGINAL, EDITED = "1358.00", "1356.00"


def table(column, amount):
    # One fill per row and one ink per column. Change just one column so
    # the other two also serve as controls for the same scan and alignment.
    parts = [text(20, 18, "Quarterly payments     19 Mar 2025", 13)]
    for row, fill in enumerate(FILLS):
        for col, colour in enumerate(INKS):
            x, y = 18 + 91 * col, 39 + 21 * row
            parts.append(f"q {fill} rg {x-5} {HEIGHT-y-5} 70 18 re f {colour} rg "
                         + text(x, y, amount if col == column else ORIGINAL) + " Q")
    return "\n".join(parts)


def compare(before, after, dpi, noisy, reverse=False):
    paper, _ = scan(after, dpi=dpi, noisy=noisy)
    return compare_copy(before, paper, reverse)


def compare_copy(before, paper, reverse=False):
    with pdfium.PdfDocument(pdf(before)) as original, pdfium.PdfDocument(pdf((paper, ""))) as copy:
        pair = (copy, original) if reverse else (original, copy)
        diffs = []
        page = per_page(*sheets(*pair, 0, 0), diffs, Extras(None, None))
    return page, diffs


class TestContrast(unittest.TestCase):
    def test_fill_ink_and_edit_matrix(self):
        for dpi, noisy in ((300, False), (200, True)):
            for col, ink in enumerate(INKS):
                for old, new in ((ORIGINAL, EDITED), (ORIGINAL, ""), ("", ORIGINAL), ("", "")):
                    with self.subTest(dpi=dpi, ink=ink, before=old, after=new):
                        page, diffs = compare(table(col, old), table(col, new), dpi, noisy, reverse=noisy)
                        self.assertEqual(page["method"], "registered")
                        if old == new:
                            self.assertEqual(diffs, [])
                            continue
                        # Many small changes can trigger a noise warning.
                        # Each edit must still be a finding on both originals.
                        self.assertIn(page.get("review"), (None, "noise"))
                        marks = [d for d in diffs if d["kind"] == "visual.region"]
                        self.assertEqual(len(marks), len(FILLS), diffs)
                        for row, d in enumerate(marks):
                            with self.subTest(fill=FILLS[row]):
                                if new == EDITED:
                                    self.assertEqual(d["right" if noisy else "left"]["text"], "8")
                                for side in ("left", "right"):
                                    x, y, u, v = d[side]["bbox"]
                                    self.assertAlmostEqual((y + v) / 2, 35 + 21 * row, delta=4)
                                    self.assertAlmostEqual((x + u) / 2, 41 + 91 * col, delta=4)
                                    self.assertLess(u - x, 10 if new == EDITED else 52)
                                    self.assertLess(v - y, 13)
            self.assertEqual(compare(table(0, ORIGINAL), table(0, ORIGINAL), dpi, noisy)[1], [])

    def test_registration_and_digit_changes_on_a_grey_only_page(self):
        def grey(amount):
            return "\n".join(f"{level/100} g " + text(26, 29 + i*26, "Amount payable in USD    " + amount)
                             for i, level in enumerate(range(40, 76, 5)))

        for amount in (ORIGINAL, EDITED):
            page, diffs = compare(grey(ORIGINAL), grey(amount), 200, True)
            self.assertNotIn("review", page)
            self.assertEqual([d["left"]["text"] for d in diffs], [] if amount == ORIGINAL else ["8"] * 8)

    def test_light_ink_can_guide_registration_without_any_black(self):
        for after in (ORIGINAL, EDITED):
            page, diffs = compare(".65 g " + receipt(), ".65 g " + receipt(after), 200, True)
            self.assertNotIn("review", page)
            self.assertEqual([d["left"]["text"] for d in diffs], [] if after == ORIGINAL else ["8"])

    def test_rounding_a_rule_and_removing_it(self):
        # The frame fixes page alignment. PDFium can round a third of a
        # point of local drift to two pixels at 288 dpi.
        frame = "2 w 2.5 2.5 27 27 re S"

        def rule(y):
            return f"{frame} .4 g 7 {y} 18 1.25 re f"

        original = rule(15 + 2/3)
        self.assertEqual(compare(original, rule(15 + 1/3), 288, False)[1], [])
        page, diffs = compare(original, frame, 288, False)
        self.assertNotIn("review", page)
        self.assertEqual([d["kind"] for d in diffs], ["visual.region"])
        for side in ("left", "right"):
            x, y, u, v = diffs[0][side]["bbox"]
            self.assertLessEqual(x, 7)
            self.assertGreaterEqual(u, 25)
            self.assertAlmostEqual((y + v) / 2, HEIGHT - 16, delta=1)
            self.assertLess(v - y, 4)

    def test_short_stroke_in_a_seven_point_amount(self):
        # Generate a fresh scan for each direction. Swapping the arguments
        # would leave the same glyph on the lower-resolution side.
        for noisy in (False, True):
            for before in (ORIGINAL, EDITED):
                for after in (ORIGINAL, EDITED):
                    with self.subTest(noisy=noisy, before=before, after=after):
                        page, diffs = compare(receipt(before, 7), receipt(after, 7), 200, noisy)
                        self.assertNotIn("review", page)
                        if before == after:
                            self.assertEqual(diffs, [])
                            continue
                        self.assertEqual(len(diffs), 1, diffs)
                        self.assertEqual(diffs[0]["left"]["text"], before[3])
                        for side in ("left", "right"):
                            x, y, u, v = diffs[0][side]["bbox"]
                            self.assertAlmostEqual((x + u) / 2, 154, delta=3)
                            self.assertAlmostEqual((y + v) / 2, 133, delta=3)
                            self.assertLess(u - x, 6)

    def test_multiple_small_digits_keep_individual_findings(self):
        def amounts(value):
            parts = [text(13, 19, "Recent customer transactions", 13)]
            for i in range(12):
                row, col = divmod(i, 3)
                x, y = 19 + col * 90, 44 + row * 42
                parts.append(text(x, y, f"Ref {i:02d}", 8))
                parts.append(text(x + 26, y, value, 7 + row))
            return "\n".join(parts)

        for noisy in (False, True):
            for before in (ORIGINAL, EDITED):
                for after in (ORIGINAL, EDITED):
                    with self.subTest(noisy=noisy, before=before, after=after):
                        page, diffs = compare(amounts(before), amounts(after), 200, noisy)
                        if before == after:
                            self.assertEqual(diffs, [])
                            continue
                        self.assertIn(page.get("review"), (None, "noise"))
                        marks = [d for d in diffs if d["kind"] == "visual.region"]
                        self.assertEqual(len(marks), 12, diffs)
                        seen = set()
                        for mark in marks:
                            # One row can have slightly different stroke heights.
                            l, t, r, b = mark["left"]["bbox"]
                            col = round(((l + r) / 2 - 59) / 90)
                            row = round(((t + b) / 2 - 41) / 42)
                            seen.add((row, col))
                            self.assertEqual(mark["left"]["text"], before[3])
                            for side in ("left", "right"):
                                x, y, u, v = mark[side]["bbox"]
                                self.assertAlmostEqual((x + u) / 2, 59 + col * 90 + row * 2, delta=4)
                                self.assertAlmostEqual((y + v) / 2, 41 + row * 42, delta=4)
                                self.assertLess(u - x, 7)
                        self.assertEqual(seen, {divmod(i, 3) for i in range(12)})

    def test_jpeg_colour_loss_and_actual_decimal_deletion(self):
        # The first two pairs have nearly identical luminance. JPEG
        # subsampling blurs the period even on the unedited copy.
        def cell(fill, shade, amount):
            return receipt("", extra=f"{fill} rg 135 100 70 18 re f {shade} g " + text(140, 135, amount))

        for fill, shade in (("0 1 1", .7), ("0 0 1", .11), (".15 .15 .15", 1)):
            for after, expected in ((ORIGINAL, []), (EDITED, ["8"]), ("1358 00", ["."])):
                with self.subTest(fill=fill, shade=shade, after=after):
                    before = cell(fill, shade, ORIGINAL)
                    page, diffs = compare(before, cell(fill, shade, after), 200, True)
                    self.assertNotIn("review", page)
                    self.assertEqual([d["left"].get("text") for d in diffs], expected)

    def test_colour_stamp_does_not_flag_a_grey_header(self):
        source = receipt(extra=".89 g 20 18 240 12 re f")
        paper, _ = scan(source, dpi=288)
        # Uniform exposure change on the whole sheet. Only the stamp is new.
        paper = paper.point(lambda value: round(.92 * value))
        ImageDraw.Draw(paper).rectangle((904, 396, 993, 528), fill="red")
        _, diffs = compare_copy(source, paper)
        self.assertEqual(len(diffs), 1, diffs)
        for side in ("left", "right"):
            x, y, u, v = diffs[0][side]["bbox"]
            self.assertTrue(224 < x < 236 < u < 251 and 97 < y < 110 < v < 134, diffs)

    def test_highlight_lost_in_a_two_level_scan(self):
        for fill in ("1 1 1", "1 1 0"):
            source = receipt(extra=f"{fill} rg 20 15 80 10 re f")
            image, _ = scan(source, dpi=200)
            paper = image.convert("L").point(lambda v: 255 if v > 127 else 0)
            page, diffs = compare_copy(source, paper)
            self.assertTrue(page["bilevel"])
            self.assertEqual(len(diffs), int(fill == "1 1 0"), diffs)
            for mark in diffs:
                for side in ("left", "right"):
                    x, y, u, v = mark[side]["bbox"]
                    self.assertTrue(18 < x < 60 < u < 102 and 213 < y < 220 < v < 227, mark)

    def test_greyscale_copy_separates_lost_colour_from_digit_change(self):
        def cell(amount):
            return receipt("", extra="1 1 0 rg 135 100 70 18 re f 0 g " + text(140, 135, amount))

        for amount in (ORIGINAL, EDITED):
            paper, _ = scan(cell(amount), dpi=300, noisy=True)
            for reverse in (False, True):
                with self.subTest(amount=amount, reverse=reverse):
                    page, diffs = compare_copy(cell(ORIGINAL), paper.convert("L"), reverse)
                    self.assertNotIn("review", page)
                    self.assertTrue(all(d["kind"] == "visual.region" for d in diffs))
                    losses = [d for d in diffs if d["evidence"].get("colour_loss")]
                    self.assertEqual(len(losses), 1, diffs)
                    self.assertIn("Check the text", losses[0]["message"])
                    edits = [d for d in diffs if d not in losses]
                    self.assertEqual(len(edits), int(amount == EDITED), diffs)
                    for side in ("left", "right"):
                        x, y, u, v = losses[0][side]["bbox"]
                        self.assertTrue(132 < x < 140 and 200 < u < 209 and y < 130 < v)
                        if edits:
                            x, y, u, v = edits[0][side]["bbox"]
                            self.assertTrue(x < 164 < u and y < 130 < v and u - x < 9, edits)
                    if edits:
                        self.assertEqual(edits[0]["right" if reverse else "left"]["text"], "8")

    def test_bleached_fill_counts_once_when_brightness_also_changes(self):
        # The orange background turns white on a fax. Its colour and
        # brightness both change, even when the amount stays the same.
        def cell(amount):
            return receipt("", extra="1 .75 0 rg 135 100 70 18 re f 0 g " + text(140, 135, amount))

        for amount in (ORIGINAL, EDITED):
            image, _ = scan(cell(amount), dpi=300, noisy=True)
            paper = image.convert("L").point(lambda v: 255 if v > 127 else 0)
            page, diffs = compare_copy(cell(ORIGINAL), paper)
            self.assertTrue(page["bilevel"])
            self.assertEqual(len(diffs), 1 + int(amount == EDITED), diffs)
            self.assertTrue(diffs[0]["evidence"]["colour_loss"])
            if amount == EDITED:
                self.assertEqual(diffs[1]["left"]["text"], "8")

    def test_rounding_at_fill_corners_and_a_real_mark(self):
        for dpi, rect in ((150, "151.3 100 80.7 18"), (200, "150 100 90 22")):
            with self.subTest(dpi=dpi):
                box = receipt("", extra=f"{rect} re f")
                self.assertEqual(compare(box, box, dpi, False)[1], [])
                # Add a small square of ink next to the bottom left corner.
                page, diffs = compare(box, box + " 149 98 2 2 re f", dpi, False)
                self.assertNotIn("review", page)
                self.assertEqual(len(diffs), 1, diffs)
                for side in ("left", "right"):
                    x, y, u, v = diffs[0][side]["bbox"]
                    self.assertTrue(x < 150 < u and y < 141 < v and u - x < 5, diffs)

    def test_light_comma_inside_a_dark_fill(self):
        # Shared dark ink surrounds the tail. It is not an outer corner.
        def cell(amount):
            return receipt("", extra="0 0 .4 rg 134 98 90 22 re f 1 .75 .7 rg "
                           + text(140, 135, amount, 11))

        comma = cell("1358,00")
        self.assertEqual(compare(comma, comma, 200, True)[1], [])
        page, diffs = compare(comma, cell(ORIGINAL), 200, True)
        self.assertNotIn("review", page)
        self.assertEqual(len(diffs), 1, diffs)
        self.assertEqual(diffs[0]["left"]["text"], ",")
        for side in ("left", "right"):
            x, y, u, v = diffs[0][side]["bbox"]
            self.assertAlmostEqual((x + u) / 2, 166, delta=3)
            self.assertAlmostEqual((y + v) / 2, 135, delta=3)
            self.assertLess(u - x, 5)

    def test_soft_comma_tail_and_faint_noise(self):
        source = receipt(extra="100 24 1 1 re f 140 24 1 1 re f")
        paper, _ = scan(source, dpi=288)
        draw = ImageDraw.Draw(paper)
        # Two dots. The first has a small tail with a softened edge.
        # An equally sized faint patch under the second has no dark core.
        for x, top, bottom in ((401, 150, 181), (561, 183, 185)):
            draw.line((x, 866, x + 1, 866), fill=(top,) * 3)
            draw.line((x, 867, x + 1, 867), fill=(bottom,) * 3)
        _, diffs = compare_copy(source, paper)
        self.assertEqual(len(diffs), 1, diffs)
        (change,) = diffs
        for side in ("left", "right"):
            x, y, u, v = change[side]["bbox"]
            self.assertTrue(99 < x < 101 < u < 102 and 215 < y < 217 < v < 218, change)

    def test_scan_fringe_does_not_quote_the_next_character(self):
        source = receipt(extra="BT /CJK 20 Tf 35 20 Td (AA) Tj ET")
        paper, _ = scan(source, dpi=288)
        # A stroke on the first character reaches one pixel into the
        # second character's bounding box at x = 47 pt.
        ImageDraw.Draw(paper).rectangle((178, 847, 188, 849), fill="black")
        _, diffs = compare_copy(source, paper)
        self.assertEqual(len(diffs), 1, diffs)
        (change,) = diffs
        self.assertEqual(change["left"]["text"], "\u65e5")
        for side in ("left", "right"):
            self.assertAlmostEqual(change[side]["bbox"][2], 47.25, delta=.25)

    def test_exact_turns_when_registration_uses_a_thumbnail(self):
        # The translation of a quarter turn depends on the last pixel index.
        # Scaling that index up from the thumbnail shifts narrow strokes.
        ink = np.zeros((1477, 603), np.uint8)
        ink[244:250, 51:378] = 255
        ink[300:1151, 385:389] = 192
        for n in (1, 2, 3):
            rotated = np.rot90(ink, n).copy()
            matrix, score = register(ink, rotated)
            self.assertAlmostEqual(score, 1.)
            self.assertTrue(np.array_equal(warp(rotated, matrix, ink.shape), ink))

    def test_skew_with_a_repeated_row_match(self):
        page = np.zeros((750, 620), np.uint8)
        for i, y in enumerate(range(60, 692, 25)):
            for x in range(40, 470, 100):
                cv.putText(page, "000.00", (x, y), cv.FONT_HERSHEY_SIMPLEX, .54, 255, 1, cv.LINE_AA)
            cv.putText(page, f"{i:03}", (520, y), cv.FONT_HERSHEY_SIMPLEX, .54, 255, 1, cv.LINE_AA)
        expected = cv.getRotationMatrix2D((310, 375), -1, 1)
        expected[:, 2] += [-3, 1]
        copy = cv.warpAffine(page, expected, (620, 750))
        # Fix just the ambiguous feature match, two rows away. The global
        # alignment must recover the true row from the numbered column.
        wrong = expected.copy()
        wrong[:, 2] += wrong[:, :2] @ [0, 50]
        with patch("alignment._coarse", return_value=[wrong]):
            matrix, score = register(page, copy)
        self.assertGreater(score, .89)
        np.testing.assert_allclose(matrix, expected, atol=.2)

    def test_punctuation_with_jpeg_noise(self):
        for size in (7, 8, 9):
            period, comma = ORIGINAL, "1358,00"
            for a, b in ((period, period), (comma, comma), (period, comma), (comma, period)):
                with self.subTest(size=size, before=a, after=b):
                    page, diffs = compare(receipt(a, size), receipt(b, size), 200, True)
                    self.assertNotIn("review", page)
                    if a == b:
                        self.assertEqual(diffs, [])
                    else:
                        self.assertEqual(len(diffs), 1, diffs)
                        change = diffs[0]
                        self.assertEqual(change["kind"], "visual.region")
                        for side in ("left", "right"):
                            x, y, u, v = change[side]["bbox"]
                            self.assertAlmostEqual((x + u) / 2, 140 + 2.36 * size, delta=3)
                            self.assertAlmostEqual((y + v) / 2, 135, delta=3)
                            self.assertLess(u - x, 5)
