"""Find ink changes after registration and map each back to both original pages."""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2 as cv
import numpy as np

from alignment import ink, paper_map, project, register, warp
from documents import Limit, check_size
from evidence import context, excerpt, expand, intersects, union

SIDES = ("left", "right")
MIN_SUPPORT = 80
MIN_INK = 145
MIN_ISOLATED = 66
MIN_CHROMA = 38
MIN_SCORE = .64
MIN_SCAN_DPI = 125
SMALL_MARK = 20
MANY_REGIONS = 30
MAX_REGIONS = 500


@dataclass
class Mark:
    box: tuple[int, int, int, int]
    pixels: int
    signal: str = "ink"


def unmatched(a, b, binary=False, radius=1):
    # A strong stroke without even faint support within one pixel in
    # the other image. Bidirectional testing keeps added dots and deletions.
    neighbours = cv.dilate(b, cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * radius + 1,) * 2))
    # Binarising a scan moves the edge as the threshold crosses grey pixels.
    # Require stronger support at the centre of such a change.
    dark, light = (175, 53) if binary else (MIN_INK, MIN_SUPPORT)
    mask = cv.bitwise_and(cv.compare(a, dark, cv.CMP_GT), cv.compare(neighbours, light, cv.CMP_LT))
    return mask if binary else mask & cv.subtract(a, neighbours)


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
    # JPEG subsampling can spread colour by several pixels and attenuate
    # a dot in just one channel. Require stronger evidence in that pass.
    nearby = cv.dilate(b, np.ones((9, 9) if colour else (5, 5), np.uint8))
    minimum = MIN_SUPPORT if colour else MIN_ISOLATED
    strong = cv.bitwise_and(cv.compare(a, minimum, cv.CMP_GT), cv.compare(nearby, 38, cv.CMP_LT))
    # A patch well inside a pale stroke can be useful even when its edges
    # are too noisy to distinguish from JPEG ringing.
    core = cv.erode(a, np.ones((5, 5) if colour else (3, 3), np.uint8))
    pale = cv.bitwise_and(cv.compare(core, 42, cv.CMP_GT), cv.compare(nearby, 30, cv.CMP_LT))
    if colour:
        strong |= cv.compare(cv.subtract(core, nearby), 85, cv.CMP_GT)
    return strong | pale


def _chroma(rgb):
    r, g, b = cv.split(rgb)
    return cv.subtract(cv.max(cv.max(r, g), b), cv.min(cv.min(r, g), b))


def _plane(rgb, index):
    channel = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY) if index is None else cv.extractChannel(rgb, index)
    return cv.bitwise_not(channel)


def _detail(channel, sigma):
    # Compare a stroke to its own surroundings. Centring the signed contrast
    # at 128 keeps the result in a byte and cancels a slow change of exposure.
    smooth = cv.GaussianBlur(channel, (7, 7), sigma)
    return cv.addWeighted(smooth, .5, cv.blur(smooth, (31, 31)), -.5, 128)


def _outside(a, b):
    """Distance outside the range of shades one pixel away on the other page."""
    cross = cv.getStructuringElement(cv.MORPH_CROSS, (3, 3))
    return cv.max(cv.subtract(a, cv.dilate(b, cross)), cv.subtract(cv.erode(b, cross), a))


def _details(ref, other, transform, mapping, origin, pale, strokes):
    """Look for local changes in contrast, including light text on a dark fill."""
    x, y = origin
    h, w = ref.rgb.shape[:2]

    def project_pair(left, right):
        a = np.zeros_like(pale)
        a[-y:h-y, -x:w-x] = left
        b = warp(right, transform, pale.shape)
        if mapping is not None:
            b = cv.remap(b, mapping, None, cv.INTER_LINEAR)
        return a, b

    # A coloured stamp must not turn exposure shifts elsewhere on grey
    # paper into colour changes. Check hue only where either side has colour.
    left, right = _chroma(ref.rgb), _chroma(other.rgb)
    left_peak, right_peak = left.max(), right.max()
    colour = None
    lost = []
    if not ref.scan and left_peak >= MIN_CHROMA and right_peak == 0:
        # A greyscale copy loses every coloured pixel, including the fill
        # behind the text. Group those pixels separately in reference
        # coordinates so they cannot swallow a smaller luminance change.
        lost = groups(cv.compare(left, MIN_CHROMA, cv.CMP_GE), 3, signal="colour_loss")
    elif max(left_peak, right_peak) >= MIN_CHROMA:
        colour = cv.compare(cv.max(*project_pair(left, right)), MIN_CHROMA, cv.CMP_GE)
    del left, right
    binary = ref.bilevel or other.bilevel
    if binary and colour is None:
        return np.zeros_like(pale), None, lost
    channels = (0, 1, 2) if colour is not None else (None,)
    energy = np.zeros(pale.shape, np.float32)
    residual = np.zeros_like(energy)
    patch = np.ones((15, 15), np.uint8)
    # Work one plane at a time. Pad inverted channels with paper, as for ink.
    for i in channels:
        a, b = project_pair(_plane(ref.rgb, i), _plane(other.rgb, i))
        if colour is not None:
            pale |= colour & (faint(a, b, colour=True) | faint(b, a, colour=True))
        # A mark changes the mean around it too. Require a real transition
        # in the underlying difference within two pixels. A uniform paper
        # tint plus this surrounding halo can otherwise enlarge the box.
        delta = cv.addWeighted(a, .5, b, -.5, 128)
        swing = cv.morphologyEx(delta, cv.MORPH_GRADIENT, np.ones((5, 5), np.uint8))
        changed = cv.compare(cv.absdiff(a, b), 10, cv.CMP_GT) & cv.compare(swing, 7, cv.CMP_GT)
        # A digital edge is sharper than its resampled copy.
        a, b = _detail(a, .75 if ref.scan else 1.25), _detail(b, .75)
        span = cv.subtract(cv.dilate(cv.max(a, b), patch), cv.erode(cv.min(a, b), patch))
        cv.accumulateSquare(span, energy)
        cv.accumulateSquare(cv.max(_outside(a, b), _outside(b, a)), residual, mask=changed)
    # Compare RGB distances, so a single blurred channel doesn't outweigh
    # two matching ones. Require half the local contrast and a noise floor
    # of 14 levels RMS before the signed contrast was scaled to fit a byte.
    cv.threshold(residual, 7**2 * len(channels), 0, cv.THRESH_TOZERO, dst=residual)
    energy *= .25
    mask = cv.compare(residual, energy, cv.CMP_GT)
    if binary:
        # Thresholding can change every grey edge. Still report lost colour,
        # such as a yellow highlight that becomes white on a fax.
        mask &= colour
    # A two-by-two core excludes isolated colour speckles and single-pixel
    # edges. Use opposite anchors so the opening doesn't shift the result.
    core = np.ones((2, 2), np.uint8)
    mask = cv.dilate(cv.erode(mask, core), core, anchor=(0, 0))
    fine = None
    if strokes is not None:
        # For an independently detected stroke, require a quarter of the
        # local contrast at its centre and an eighth along its soft edge.
        # These are squared distances. The noise floor still applies.
        energy *= .25
        centre = strokes & cv.compare(residual, energy, cv.CMP_GT)
        if cv.countNonZero(centre):
            energy *= .25
            fine = cv.dilate(centre, None) & cv.compare(residual, energy, cv.CMP_GT)
    return mask, fine, lost


def groups(residual, minimum, *, require_core=False, trim_fine=None, signal="ink"):
    """Group nearby signals and optionally trim the short-stroke mask in place."""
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
        component = cv.compare(labels[y:y+h, x:x+w], i, cv.CMP_EQ)
        pixels = cv.bitwise_and(patch, patch, mask=component)
        n = cv.countNonZero(pixels)
        if trim_fine is not None and n >= SMALL_MARK:
            # A long weak edge can come from rasterizing the same line
            # at another resolution. Keep its original support test.
            trim_fine[y:y+h, x:x+w] &= cv.bitwise_not(component)
        if n < minimum:
            continue
        # A long antialiased edge can move by a pixel on resampling. Require
        # two pixels exceeding twice the support threshold after subtraction.
        # Independent pale and local-contrast matches already carry 255.
        if require_core and cv.countNonZero(cv.compare(pixels, 2 * MIN_SUPPORT, cv.CMP_GT)) < 2:
            continue
        dx, dy, width, height = cv.boundingRect(pixels)
        result.append(Mark((x + dx, y + dy, x + dx + width, y + dy + height), n, signal))
    return sorted(result, key=lambda mark: mark.box[1::-1])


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
    return sum(mark.pixels < SMALL_MARK for mark in marks) >= 8


def _with_colour_loss(marks, lost):
    # A fill that also turned white (e.g. on a fax) can trigger both
    # passes. Count it once if all four edges agree to within two pixels.
    # Keep smaller marks inside it. Very busy pages go to full review.
    if max(len(marks), len(lost)) > MAX_REGIONS:
        return marks + lost
    result = list(lost)
    for mark in marks:
        if not any(all(abs(a - b) <= 2 for a, b in zip(mark.box, fill.box)) for fill in lost):
            result.append(mark)
    return sorted(result, key=lambda mark: mark.box[1::-1])


def _scan(ref, other, dpi):
    a, b = ink(ref.rgb), ink(other.rgb)
    if not cv.countNonZero(a) or not cv.countNonZero(b):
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
    mask = cv.max(unmatched(base, aligned, binary), unmatched(aligned, support, binary))
    strokes = None
    if not binary and dpi >= MIN_SCAN_DPI and score >= MIN_SCORE and cv.countNonZero(mask):
        # A shifted edge leaves an opposing edge nearby. An added or
        # missing stroke must also change the mean ink in a small patch
        # by about a tenth of the full intensity range.
        net = cv.absdiff(cv.blur(base, (7, 7)), cv.blur(aligned, (7, 7)))
        strokes = cv.compare(mask, 0, cv.CMP_GT) & cv.compare(net, 25, cv.CMP_GE)
        del net
        # A rounded corner can have support only on the diagonal. Look
        # one pixel beyond a shared 9x9 block. At an outer corner ink
        # covers at most a quarter of the local patch. Inside a dark
        # fill, keep testing light punctuation against the surrounding ink.
        shared = cv.compare(cv.min(base, aligned), MIN_SUPPORT, cv.CMP_GE)
        solid = cv.erode(shared, np.ones((9, 9), np.uint8))
        corner = cv.dilate(solid, np.ones((11, 11), np.uint8))
        corner &= cv.compare(cv.blur(shared, (9, 9)), 64, cv.CMP_LE)
        strokes &= cv.bitwise_not(corner)
        del shared, solid, corner
    pale = cv.bitwise_or(faint(base, aligned), faint(aligned, base))
    if not binary:
        # With two pixels of clear paper even a short, softened stroke
        # can stand on its own. Its faint edge counts towards area, but
        # only pixels above MIN_SUPPORT count towards the required core.
        isolated = pale & cv.max(base, aligned)
        mask = cv.max(mask, cv.add(isolated, isolated))
        del isolated
    details, fine, lost = _details(ref, other, transform, mapping, (x, y), pale, strokes)
    del strokes
    mask |= details
    if cv.countNonZero(pale):
        # Require coherent pale marks to avoid amplifying isolated JPEG noise.
        for mark in groups(pale, 15):
            l, t, r, d = mark.box
            mask[t:d, l:r] |= pale[t:d, l:r]
    raw = groups(mask, 3, require_core=True, trim_fine=fine)
    # Widespread weak edges can be a font substitution. Avoid promoting
    # more of them on a page already headed for whole-page review.
    crowded = len(raw) > MANY_REGIONS and _noisy(raw)
    if fine is not None and not crowded and cv.countNonZero(fine):
        details |= fine
        mask |= fine
        raw = groups(mask, 3, require_core=True)
    del fine
    if len(raw) <= MAX_REGIONS and _noisy(raw):
        # Rasterizers and substitute fonts can move many stroke edges by
        # a fraction of a point. Keep weak marks in the review evidence,
        # so a whole page of them does not bury a missing digit or a stamp.
        clear = unmatched(base, aligned, binary, 2) | unmatched(aligned, support, binary, 2) | pale
        clear |= details
        for mark in raw:
            l, t, r, d = mark.box
            if mark.pixels < 50 and cv.countNonZero(clear[t:d, l:r]) < 3:
                mark.signal = "edge"
    for mark in raw:
        l, t, r, d = mark.box
        mark.box = (l + x, t + y, r + x, d + y)
    marks = _with_colour_loss(raw, lost) if lost else raw
    aligned = aligned[-y:a.shape[0]-y, -x:a.shape[1]-x]
    return m, score, aligned, marks, (mapping, x, y) if mapping is not None else None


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
    minimum = 180 if ref.bilevel or other.bilevel else MIN_SCAN_DPI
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
    densities = [s.source_px * 72 / max(ref.size) for s in (ref, other) if s.scan and s.source_px]
    if densities:
        info["estimated_scan_dpi"] = round(min(densities))
    if other.scan:
        m, score, aligned, marks, local = _scan(ref, other, info.get("estimated_scan_dpi", 300))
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
    review = _review(info, ref, other, score, m, marks)
    edge_marks = []
    if review:
        info["review"], reason = review
        diffs.append({"kind": "x-loupe-scan.review", "level": 4, "severity": 1., "confidence": 0.,
                      "left": {"page": left.index, "bbox": [0, 0, *left.size]},
                      "right": {"page": right.index, "bbox": [0, 0, *right.size]},
                      "message": "Review both pages in full. " + reason})
        if info["review"] == "alignment" and len(marks) > MANY_REGIONS:
            info["unreliable_regions"] = len(marks)
            return info
        edges = sum(mark.signal == "edge" for mark in marks)
        if edges:
            diffs[-1]["evidence"] = {"edge_marks": edge_marks}
            diffs[-1]["message"] += f" See evidence for {edges} small marks along stroke edges."
    for mark in marks:
        box, n = mark.box, mark.pixels
        touched = context(ref, box)
        if other.scan and len(touched) > 1:
            # A one-pixel fringe can touch the next letter in tightly set
            # text. Keep the entire residual but expand to the letters
            # under its interior when possible.
            inside = expand(box, -1)
            if inside[0] < inside[2] and inside[1] < inside[3]:
                touched = [g for g in touched if intersects(g[0], inside)] or touched
        rect = union([box, *(r for r, _ in touched)])
        if not touched:
            rect = expand(rect, 2)
        boxes = [rect, _scan_box(rect, m, local)]
        places = [ref.location(boxes[0]), other.location(boxes[1])]
        if places[0] and touched:
            places[0]["text"] = excerpt(touched)
        if review and mark.signal == "edge":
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
        if mark.signal == "colour_loss":
            evidence["colour_loss"] = True
            message = "Colour is missing from the greyscale scan. Check the text here on both originals"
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
