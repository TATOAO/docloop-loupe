"""Register a scan to a PDF page without treating local edits as camera motion."""
from __future__ import annotations

import cv2 as cv
import numpy as np


def ink(rgb):
    """Darkness relative to nearby paper, for registration and grey strokes."""
    # A saturated highlight can share a zero channel with the text on it.
    # Use luminance for geometry. The comparison also checks RGB separately.
    grey = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY)
    paper = cv.dilate(grey, np.ones((35, 35), np.uint8))
    # Blank paper can occupy 99% of a page. Do not let small brightness
    # fluctuations swamp the registration score of a short receipt.
    relative = cv.subtract(np.maximum(paper, 195), grey)
    return cv.threshold(relative, 25, 255, cv.THRESH_TOZERO)[1]


def project(box, matrix):
    """Tight axis-aligned bounds of a transformed rectangle."""
    x, y, u, v = box
    corners = np.array([[x, y], [x, v], [u, y], [u, v]])
    points = corners @ matrix[:, :2].T + matrix[:, 2]
    return (*points.min(0), *points.max(0))


def _plausible(m):
    if m is None or not np.isfinite(m).all():
        return False
    # Both page rasters have the same long edge. Accept quarter turns but
    # reject reflections, extreme crops and shear fits to repeated text.
    axes = m[:, :2]
    major, minor = np.linalg.svd(axes, compute_uv=False)
    return (np.linalg.det(axes) > 0 and .65 < minor <= major < 1.5
            and major / minor < 1.18)


def _fits(p, q, error):
    """Candidate maps from reference points to corresponding scan points."""
    if len(p) < 6:
        return
    for estimate in (cv.estimateAffinePartial2D, cv.estimateAffine2D):
        m, keep = estimate(p, q, ransacReprojThreshold=error)
        if _plausible(m) and keep.sum() >= 6:
            yield m


def _coarse(a, b):
    # Use rotation-aware descriptors for pages fed through the scanner
    # sideways. A nearest neighbour alone is unsafe on repeated form rows.
    detector = cv.ORB_create(nfeatures=1800, fastThreshold=12)
    pa, da = detector.detectAndCompute(a, None)
    pb, db = detector.detectAndCompute(b, None)
    if da is None or db is None or len(db) < 2:
        return
    pairs = cv.BFMatcher(cv.NORM_HAMMING).knnMatch(da, db, k=2)
    hits = [m for m, n in pairs if m.distance < .8 * n.distance]
    p = np.float32([pa[m.queryIdx].pt for m in hits])
    q = np.float32([pb[m.trainIdx].pt for m in hits])
    yield from _fits(p, q, 3.0)


def warp(scan, matrix, shape):
    return cv.warpAffine(scan, matrix, shape[::-1], flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP)


def _refine(a, b, initial):
    # Track a distributed set of corners at the original resolution. Never
    # move individual words independently, even if they would fit better.
    p = cv.goodFeaturesToTrack(a, 600, .01, max(5, min(a.shape) / 50))
    if p is None or len(p) < 6:
        return
    aligned = warp(b, initial, a.shape)
    q, status, _ = cv.calcOpticalFlowPyrLK(a, aligned, p, None, winSize=(23, 23), maxLevel=2)
    valid = status.ravel() == 1
    for correction in _fits(p[valid], q[valid], 1.25):
        refined = initial @ np.vstack([correction, (0, 0, 1)])
        if _plausible(refined):
            yield refined


def _score(a, b, matrix):
    # Measure the whole ink overlap, not just the best matching keypoints.
    # Penalise ink mapped off the page as well as mismatching strokes.
    aligned = warp(b, matrix, a.shape)
    norm = cv.norm(a) * cv.norm(b) / np.sqrt(np.linalg.det(matrix[:, :2]))
    return float(min(1, cv.multiply(a, aligned, dtype=cv.CV_32F).sum(dtype=np.float64) / max(1, norm)))


def _turns(a, b):
    """Exact pixel-centre maps for scans rotated without resampling."""
    h, w = a.shape
    if b.shape == (h, w):
        yield np.float64([[-1, 0, w-1], [0, -1, h-1]])
    if b.shape == (w, h):
        yield np.float64([[0, 1, 0], [-1, 0, w-1]])
        yield np.float64([[0, -1, h-1], [1, 0, 0]])


def _shift(a, aligned, matrix):
    (x, y), score = cv.phaseCorrelate(np.float32(a), np.float32(aligned))
    if score > .1 and np.isfinite([x, y]).all():
        shifted = matrix.copy()
        shifted[:, 2] += matrix[:, :2] @ [x, y]
        yield shifted


def register(reference, scan):
    """Return the reference-to-scan affine map and a global agreement score."""
    factor = min(1, 1400 / max(reference.shape))
    def reduced(im):
        if factor >= 1:
            return im
        return cv.resize(im, tuple(max(1, round(d * factor)) for d in im.shape[::-1]),
                         interpolation=cv.INTER_AREA)

    a, b = reduced(reference), reduced(scan)
    candidates = [np.eye(2, 3)]
    if a.shape == b.shape:
        candidates.extend(_shift(a, b, candidates[0]))
    if _score(a, b, candidates[0]) < .96:
        candidates.extend(_turns(a, b))
        candidates.extend(_coarse(a, b))
    blurred = [cv.GaussianBlur(im, (7, 7), 1.5) for im in (a, b)]
    score, best = max(((_score(*blurred, m), m) for m in candidates), key=lambda pair: pair[0])
    # Repeated rows may agree on the skew but match a different row.
    # Check translation again on the deskewed thumbnail before tracking.
    if score < .96 and not np.array_equal(best[:, :2], np.eye(2)):
        for shifted in _shift(a, warp(b, best, a.shape), best):
            if _score(*blurred, shifted) > score:
                best = shifted
    best[:, 2] /= factor
    refined = [best, *_refine(reference, scan, best)]
    # Scaling a translation such as (width - 1) back from the thumbnail
    # can be off by a pixel or more. Score the exact turn at full size too.
    refined.extend(m for m in _turns(reference, scan) if np.array_equal(np.rint(best[:, :2]), m[:, :2]))
    return max(((m, _score(reference, scan, m)) for m in refined), key=lambda pair: pair[1])


def paper_map(a, aligned):
    """Correct small, widespread roller distortion. Leave isolated moves alone."""
    h, w = a.shape
    p = cv.goodFeaturesToTrack(a, 2500, .01, 12)
    if p is None or len(p) < 48:
        return None
    q, status, error = cv.calcOpticalFlowPyrLK(a, aligned, p, None, winSize=(31, 31), maxLevel=1)
    shifts = (q - p).reshape(-1, 2)
    distance = np.linalg.norm(shifts, axis=1)
    ok = (status.ravel() == 1) & (error.ravel() < 32) & (distance < 6)
    if ok.sum() < 48 or np.median(distance[ok]) < .55:
        return None

    # Average several nearby letters over a 12 pt radius. Away from dense
    # evidence the displacement tapers off, retaining the affine fit.
    grid = np.zeros(((h + 15) // 16, (w + 15) // 16, 3), np.float32)
    xs, ys = (p[ok, 0] / 16).astype(int).T
    np.add.at(grid, (ys, xs), np.column_stack((shifts[ok], np.ones(ok.sum()))))
    grid = cv.GaussianBlur(grid, (0, 0), 3, borderType=cv.BORDER_CONSTANT)
    offsets = grid[:, :, :2] / np.maximum(grid[:, :, 2:], .02)
    mapping = cv.resize(offsets, (w, h), interpolation=cv.INTER_LINEAR)
    mapping[:, :, 0] += np.arange(w, dtype=np.float32)
    mapping[:, :, 1] += np.arange(h, dtype=np.float32)[:, None]
    corrected = cv.remap(aligned, mapping, None, cv.INTER_LINEAR)
    if cv.norm(a, corrected, cv.NORM_L2) < .93 * cv.norm(a, aligned, cv.NORM_L2):
        return mapping
    return None
