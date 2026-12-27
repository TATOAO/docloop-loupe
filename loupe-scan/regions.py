"""Find ink changes after registration and map each back to both original pages."""
from __future__ import annotations

import math

import cv2 as cv
import numpy as np

from alignment import ink, paper_map, project, register, warp
from documents import Limit, check_size
from evidence import context, excerpt, expand, union

SIDES = ("left", "right")
MIN_SUPPORT = 80
MIN_INK = 145
MIN_SCORE = .64
MAX_REGIONS = 500


def unmatched(a, b, binary=False, radius=1):
    # A strong stroke without even faint support within one pixel in
    # the other image. Bidirectional testing keeps added dots and deletions.
    neighbours = cv.dilate(b, cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * radius + 1,) * 2))
    # Binarising a scan moves the edge as the threshold crosses grey pixels.
    # Require stronger support at the centre of such a change.
    dark, light = (175, 53) if binary else (MIN_INK, MIN_SUPPORT)
    return cv.bitwise_and(cv.compare(a, dark, cv.CMP_GT), cv.compare(neighbours, light, cv.CMP_LT))


def support_for_binary(base, aligned):
    # Thresholding grey antialiasing to black can thicken almost every stroke.
    # Estimate the effect only near existing ink, excluding new text and stamps.
    # Allow at most half of one extra pixel on that side of the test.
    near = cv.dilate(cv.compare(base, 125, cv.CMP_GT), np.ones((7, 7), np.uint8))
    if cv.mean(aligned, mask=near)[0] > 1.2 * cv.mean(base, mask=near)[0]:
        expanded = cv.dilate(base, cv.getStructuringElement(cv.MORPH_CROSS, (3, 3)))
        return cv.addWeighted(base, .5, expanded, .5, 0.)
    return base


def faint(a, b, *, colour=False):
    # A second pass for pencil and highlights, safely away from edges where
    # a dark stroke is only lighter due to scanner blur.
    nearby = cv.dilate(b, np.ones((5, 5), np.uint8))
    strong = cv.bitwise_and(cv.compare(a, 66, cv.CMP_GT), cv.compare(nearby, 38, cv.CMP_LT))
    # A patch well inside a pale stroke can be useful even when its edges
    # are too noisy to distinguish from JPEG ringing.
    core = cv.erode(a, np.ones((3, 3), np.uint8))
    pale = cv.bitwise_and(cv.compare(core, 42, cv.CMP_GT), cv.compare(nearby, 30, cv.CMP_LT))
    if colour:
        strong |= cv.compare(cv.subtract(core, nearby), 85, cv.CMP_GT)
    return strong | pale


def chroma(rgb):
    # Independent of grey level. A red bar and a blue one can both have
    # exactly the same darkness. Ignore slight scanner colour casts.
    r, g, b = cv.split(rgb)
    grey = cv.min(cv.min(r, g), b)
    if cv.norm(cv.max(cv.max(r, g), b), grey, cv.NORM_INF) < 38:
        return None
    return cv.merge([cv.subtract(channel, grey) for channel in (r, g, b)])


def groups(residual, minimum):
    """Bridge gaps inside a word, then shrink each box back to the actual evidence."""
    if not cv.countNonZero(residual):
        return []
    kernel = np.ones((11, 25), np.uint8)
    joined = cv.dilate(residual, kernel)
    count, labels, stats, _ = cv.connectedComponentsWithStats(joined)
    if count > 10_000:
        raise Limit("too many candidate regions on a page")
    result = []
    for i, (x, y, w, h, _) in enumerate(stats[1:].tolist(), 1):
        patch = residual[y:y+h, x:x+w]
        pixels = cv.bitwise_and(patch, patch, mask=cv.compare(labels[y:y+h, x:x+w], i, cv.CMP_EQ))
        n = cv.countNonZero(pixels)
        if n < minimum:
            continue
        dx, dy, width, height = cv.boundingRect(pixels)
        result.append(((x + dx, y + dy, x + dx + width, y + dy + height), n))
    return sorted(result, key=lambda item: (item[0][1], item[0][0]))


def _canvas(ref, other, matrix):
    """Use the union, so a stamp in the scanner margin cannot be cropped out."""
    h, w = ref.shape
    a, b, c, d = project((0, 0, *other.shape[::-1]), cv.invertAffineTransform(matrix))
    x, y = min(0, math.floor(a)), min(0, math.floor(b))
    width, height = max(w, math.ceil(c)) - x, max(h, math.ceil(d)) - y
    check_size(width, height)
    a = cv.copyMakeBorder(ref, -y, height - h + y, -x, width - w + x, cv.BORDER_CONSTANT)
    transform = matrix.copy()
    transform[:, 2] += matrix[:, :2] @ [x, y]
    return a, warp(other, transform, a.shape), (x, y), transform


def _noisy(marks):
    return sum(n < 20 for _, n in marks) >= 8


def _scan(ref, other):
    a, b = ink(ref.rgb), ink(other.rgb)
    if max(a.max(), b.max()) < MIN_INK:
        m, score = np.eye(2, 3), 0.0
    else:
        m, score = register(a, b)
    base, aligned, (x, y), transform = _canvas(a, b, m)
    mapping = None
    if MIN_SCORE <= score < .95:
        mapping = paper_map(base, aligned)
        if mapping is not None:
            aligned = cv.remap(aligned, mapping, None, cv.INTER_LINEAR)
    binary = ref.bilevel or other.bilevel
    support = support_for_binary(base, aligned) if other.bilevel else base
    mask = cv.bitwise_or(unmatched(base, aligned, binary), unmatched(aligned, support, binary))
    pale = cv.bitwise_or(faint(base, aligned), faint(aligned, base))
    first, second = chroma(ref.rgb), chroma(other.rgb)
    if first is not None or second is not None:
        colour = np.zeros((*base.shape, 3), np.uint8)
        if first is not None:
            colour[-y:a.shape[0]-y, -x:a.shape[1]-x] = first
        other_colour = warp(second, transform, base.shape) if second is not None else np.zeros_like(colour)
        if mapping is not None:
            other_colour = cv.remap(other_colour, mapping, None, cv.INTER_LINEAR)
        for this, that in zip(cv.split(colour), cv.split(other_colour)):
            pale |= faint(this, that, colour=True) | faint(that, this, colour=True)
    if cv.countNonZero(pale):
        # Require coherent pale marks to avoid amplifying isolated JPEG noise.
        for (l, t, r, d), _ in groups(pale, 15):
            mask[t:d, l:r] |= pale[t:d, l:r]
    raw = groups(mask, 3)
    edges = set()
    if len(raw) <= MAX_REGIONS and _noisy(raw):
        # Rasterizers and substitute fonts can move many stroke edges by
        # a fraction of a point. Keep weak marks in the review evidence,
        # so a whole page of them does not bury a missing digit or a stamp.
        clear = unmatched(base, aligned, binary, 2) | unmatched(aligned, support, binary, 2) | pale
        for index, ((l, t, r, d), n) in enumerate(raw):
            if n < 50 and cv.countNonZero(clear[t:d, l:r]) < 3:
                edges.add(index)
    marks = [((l + x, t + y, r + x, d + y), n) for (l, t, r, d), n in raw]
    aligned = aligned[-y:a.shape[0]-y, -x:a.shape[1]-x]
    return m, score, aligned, marks, (mapping, x, y) if mapping is not None else None, edges


def _digital(ref, other):
    # No scan present. Keep exact differences, including a quarter-point
    # displacement or a hue change at unchanged luminance.
    h, w = np.maximum(ref.rgb.shape[:2], other.rgb.shape[:2]).tolist()
    check_size(w, h)
    def pad(im):
        return cv.copyMakeBorder(im, 0, h - im.shape[0], 0, w - im.shape[1], cv.BORDER_CONSTANT, value=(255,)*3)
    mask = cv.absdiff(pad(ref.rgb), pad(other.rgb)).max(axis=2)
    return np.eye(2, 3), 1., None, groups(mask, 1), None


def _scan_box(rect, matrix, local):
    if local:
        mapping, ox, oy = local
        x, y, u, v = rect
        patch = mapping[max(0, y-oy):max(0, v-oy), max(0, x-ox):max(0, u-ox)]
        if patch.size:
            l, t = patch.min(axis=(0, 1))
            r, b = patch.max(axis=(0, 1))
            rect = (l+ox, t+oy, r+ox+1, b+oy+1)
    return project(rect, matrix)


def _review(info, ref, other, score, m, marks):
    if score < MIN_SCORE or len(marks) > MAX_REGIONS:
        return "alignment", "The pages could not be matched reliably."
    if not other.scan:
        return None
    # Even a perfect fit can hide a large layout change on a sparse page.
    # Test the centre, since a quarter turn by itself moves the corners.
    h, w = ref.rgb.shape[:2]
    centre = np.array(other.rgb.shape[1::-1]) / 2
    drift = np.linalg.norm(m @ [w/2, h/2, 1] - centre)
    scale = np.sqrt(np.linalg.det(m[:, :2]))
    if drift > .08 * max(w, h) or not .85 <= scale <= 1.15:
        return "motion", "Large page motion could conceal a move, crop or page swap."
    minimum = 180 if ref.bilevel or other.bilevel else 125
    if info.get("estimated_scan_dpi", 300) < minimum:
        return "resolution", "The scan resolution may hide or distort characters."
    if _noisy(marks):
        return "noise", "Many small marks could be scanner noise or font differences."
    return None


def per_page(left, right, diffs, extras):
    """Compare in the digital page's coordinates, regardless of argument order."""
    swap = left.scan and not right.scan
    ref, other = (right, left) if swap else (left, right)
    info = {"left": left.index, "right": right.index, "scans": [s for s, p in zip(SIDES, (left, right)) if p.scan]}
    if left.size == right.size and np.array_equal(left.rgb, right.rgb):
        return {**info, "method": "equal_rasters"}
    edges = set()
    if other.scan:
        m, score, aligned, marks, local, edges = _scan(ref, other)
        info.update(method="registered", reference=SIDES[int(swap)], score=round(score, 5),
                    bilevel=ref.bilevel or other.bilevel,
                    reference_to_scan_px=m.round(6).tolist(), local_correction=bool(local))
    else:
        m, score, aligned, marks, local = _digital(ref, other)
        info["method"] = "exact"
        if left.size != right.size:
            extent = sum(abs(a - b) for a, b in zip(left.size, right.size))
            diffs.append({"kind": "layout.position", "level": 3, "severity": extent / (1 + extent),
                          "left": {"page": left.index}, "right": {"page": right.index}, "confidence": 1.,
                          "message": "Page extents differ"})
    densities = [s.source_px * 72 / max(ref.size) for s in (ref, other) if s.scan and s.source_px]
    if densities:
        info["estimated_scan_dpi"] = round(min(densities))
    review = _review(info, ref, other, score, m, marks)
    edge_marks = []
    if review:
        info["review"], reason = review
        diffs.append({"kind": "x-loupe-scan.review", "level": 4, "severity": 1., "confidence": 0.,
                      "left": {"page": left.index, "bbox": [0, 0, *left.size]},
                      "right": {"page": right.index, "bbox": [0, 0, *right.size]},
                      "message": "Review both pages in full. " + reason})
        if info["review"] == "alignment" and len(marks) > 30:
            info["unreliable_regions"] = len(marks)
            return info
        if edges:
            diffs[-1]["evidence"] = {"edge_marks": edge_marks}
            diffs[-1]["message"] += f" See evidence for {len(edges)} small marks along stroke edges."
    for index, (box, n) in enumerate(marks):
        touched = context(ref, box)
        rect = union([box, *(r for r, _ in touched)])
        if not touched:
            rect = expand(rect, 2)
        boxes = [rect, _scan_box(rect, m, local)]
        places = [ref.location(boxes[0]), other.location(boxes[1])]
        if places[0] and touched:
            places[0]["text"] = excerpt(touched)
        if review and index in edges:
            if swap:
                places.reverse()
            edge_marks.append({"left": places[0], "right": places[1], "residual_pixels": n})
            continue
        if places[1] and not other.scan:
            text = excerpt(context(other, boxes[1]))
            if text:
                places[1]["text"] = text
        evidence = {"residual_pixels": n}
        message = "Visible ink differs"
        if other.scan and not ref.scan and places[0] and info.get("review") not in ("alignment", "motion"):
            scan_side = SIDES[int(not swap)]
            suggestion = extras.reading(ref, aligned, rect, touched, scan_side)
            if suggestion:
                evidence["ocr"] = suggestion
                old, new = suggestion["digital_context"], suggestion["text"]
                if old and "".join(new.split()) != "".join(old.split()):
                    before, after = (new, old) if swap else (old, new)
                    message += f". Possible reading {before!r} -> {after!r}. Check the {scan_side} scan"
                else:
                    message += f". OCR on the {scan_side} scan reads {new!r}. Verify by eye"
        if swap:
            boxes.reverse()
            places.reverse()
        extras.crop(len(diffs), (left, right), boxes, evidence)
        ceiling = .5 if review else .95
        diffs.append({"kind": "visual.region", "level": 4, "severity": n / (n + 90.),
                      "confidence": min(ceiling, round(score, 4)) if other.scan else 1.,
                      "left": places[0], "right": places[1], "evidence": evidence, "message": message})
    return info
