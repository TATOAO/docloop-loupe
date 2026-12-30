"""Bounded PDF input, native locations, raw metrics and page correspondence."""
from __future__ import annotations

import hashlib
import math
from contextlib import closing
from ctypes import c_float, c_int
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import cv2 as cv
import numpy as np
import pypdfium2 as pdfium
from PIL import Image, ImageChops, ImageOps

raw = pdfium.raw
MAX_BYTES = 128 * 1024**2
MAX_PAGES = 500
MAX_PIXELS = 32_000_000
MAX_FORM_DEPTH = 14  # PDFium helper's default 15 levels include the page itself
ANALYSIS_SCALE = 4  # 288 dpi, independently of the raw pixel metric


class Limit(Exception):
    """A valid input outside the worker's resource limits."""


def _image(stack, data):
    """Wrap an oriented image in memory. Only the direct CLI accepts this input."""
    doc = stack.enter_context(pdfium.PdfDocument.new())
    try:
        with Image.open(BytesIO(data), formats=("JPEG", "PNG", "TIFF")) as source:
            check_size(*source.size)
            if getattr(source, "n_frames", 1) != 1:
                raise Limit("use a PDF for a multi-page scan")
            image = ImageOps.exif_transpose(source).convert("RGBA")
            image = Image.alpha_composite(Image.new("RGBA", image.size, "white"), image).convert("RGB")
            dpi = float(source.info.get("dpi", (300, 300))[0])
            if not 96 <= dpi <= 1200:
                dpi = 300
            size = [n * 72 / dpi for n in image.size]
            with closing(doc.new_page(*size)) as page, closing(pdfium.PdfBitmap.from_pil(image)) as bitmap:
                obj = pdfium.PdfImage.new(doc)
                obj.set_bitmap(bitmap)
                obj.set_matrix(pdfium.PdfMatrix().scale(*size))
                page.insert_obj(obj)
                page.gen_content()
            return doc, {"format": source.format, "dpi": dpi, "oriented_pixels": list(image.size)}
    except (Image.DecompressionBombError, OSError, TypeError, IndexError) as exc:
        raise ValueError("invalid or oversized scan image") from exc


def load(stack, ref):
    path = Path(ref["path"])
    if not path.is_file():
        raise ValueError("missing PDF input")
    with path.open("rb") as f:
        data = f.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise Limit("PDF exceeds 128 MiB")
    digest = hashlib.sha256(data).hexdigest()
    if digest != ref.get("sha256", digest):
        raise ValueError("PDF hash mismatch")
    if ref.get("allow_image") and data.startswith((b"\xff\xd8", b"\x89PNG", b"II*", b"MM\0*")):
        doc, metadata = _image(stack, data)
        return doc, {"sha256": digest, "page_count": 1}, metadata
    doc = stack.enter_context(pdfium.PdfDocument(data))
    if not len(doc):
        raise ValueError("PDF has no pages")
    if len(doc) > MAX_PAGES:
        raise Limit(f"PDF exceeds {MAX_PAGES} pages")
    doc.init_forms()
    return doc, {"sha256": digest, "page_count": len(doc)}, None


def check_size(width, height):
    if not all(math.isfinite(d) and d > 0 for d in (width, height)):
        raise ValueError("invalid PDF page dimensions")
    if max(width, height) > 32_000 or math.ceil(width) * math.ceil(height) > MAX_PIXELS:
        raise Limit("page raster too large")


def grey(page, scale):
    w, h = page.get_size()
    check_size(w * scale, h * scale)
    with closing(page.render(scale=scale)) as bitmap:
        return bitmap.to_pil().convert("L")


def pixel_ratio(left, right, dpi):
    """Standard, unregistered, index-paired metric, including missing pages."""
    changed = total = 0
    per_page = []
    for i in range(max(len(left), len(right))):
        rasters = []
        for doc in (left, right):
            if i < len(doc):
                with closing(doc[i]) as page:
                    rasters.append(grey(page, dpi / 72))
        size = tuple(map(max, zip(*(im.size for im in rasters))))
        check_size(*size)
        if len(rasters) == 1:
            n = size[0] * size[1] - rasters[0].histogram()[255]
        else:
            a, b = (padded(im, size) for im in rasters)
            n = size[0] * size[1] - ImageChops.difference(a, b).histogram()[0]
        per_page.append(n / (size[0] * size[1]))
        changed += n
        total += size[0] * size[1]
    return {"value": changed / total, "n": total, "per_page": per_page}


def padded(image, size):
    if image.size == size:
        return image
    canvas = Image.new("L", size, 255)
    canvas.paste(image)
    return canvas


def fingerprint(page):
    w, h = page.get_size()
    check_size(w, h)
    image = np.asarray(grey(page, min(1, 320 / max(w, h))))
    dark = cv.subtract(235, image)
    reduced = cv.resize(dark, (32, 32), interpolation=cv.INTER_AREA).astype(np.float32)
    reduced = cv.GaussianBlur(reduced, (3, 3), .7)
    if not reduced.any():
        return np.zeros(1024, np.float32)
    return cv.normalize(reduced, None).ravel()


def page_pairs(left, right):
    """When a page was added, avoid cascading one wrong pairing down the file."""
    if len(left) == len(right):
        return [(i, i) for i in range(len(left))]
    shorter, longer = sorted((left, right), key=len)
    n, m = len(shorter), len(longer)
    # Only allow gaps on the longer side. Otherwise a heavily edited page
    # could be mistaken for a deletion plus an insertion.
    def signatures(doc):
        values = []
        for i in range(len(doc)):
            with closing(doc[i]) as page:
                values.append(fingerprint(page))
        return np.array(values)

    a, b = signatures(shorter), signatures(longer)
    # A sideways page must compete on equal terms with upright pages,
    # otherwise the gap can move to the wrong side of an inserted sheet.
    thumbs = b.reshape(m, 32, 32)
    distance = 1 - np.maximum.reduce([a @ np.rot90(thumbs, k, axes=(1, 2)).reshape(m, -1).T
                                     for k in range(4)])
    distance[np.ix_(~a.any(1), ~b.any(1))] = 0
    cost = np.full((n + 1, m + 1), np.inf)
    cost[n, :] = 0
    for i in reversed(range(n)):
        for j in reversed(range(i, m - n + i + 1)):
            cost[i, j] = min(cost[i, j + 1], cost[i + 1, j + 1] + distance[i, j])
    pairs = []
    i = 0
    for j in range(m):
        match = i < n and cost[i + 1, j + 1] + distance[i, j] <= cost[i, j + 1]
        short = i if match else None
        pairs.append((short, j) if shorter is left else (j, short))
        i += int(match)
    return pairs


@dataclass
class Sheet:
    index: int
    size: tuple[float, float]
    rgb: np.ndarray
    scan: bool
    glyphs: list
    source_px: float | None = None
    bilevel: bool = False

    def location(self, box):
        """Clip a pixel-space rectangle to the original displayed PDF page."""
        h, w = self.rgb.shape[:2]
        x, y, u, v = box
        x, y, u, v = max(0, x), max(0, y), min(w, u), min(h, v)
        if x >= u or y >= v:
            return None
        pt = [round(float(coord * extent / pixels), 3)
              for coord, extent, pixels in zip((x, y, u, v), self.size * 2, (w, h, w, h))]
        return {"page": self.index, "bbox": pt}


def _polygon(matrix, points):
    polygon = np.float32([matrix.on_point(x, y) for x, y in points])
    if not np.isfinite(polygon).all():
        raise ValueError("invalid PDF image transform")
    return polygon


def _form_clip(obj, parent, clip):
    # PDFium exposes a restricting Form /BBox as a rectangular clipping
    # path on the enclosed object, in its parent's coordinates.
    path = raw.FPDFPageObj_GetClipPath(obj)
    if (not path or raw.FPDFClipPath_CountPaths(path) != 1
            or raw.FPDFClipPath_CountPathSegments(path, 0) != 5):
        return clip
    points = []
    x, y = c_float(), c_float()
    for i in range(5):
        segment = raw.FPDFClipPath_GetPathSegment(path, 0, i)
        kind = raw.FPDF_SEGMENT_LINETO if i else raw.FPDF_SEGMENT_MOVETO
        if (not segment or raw.FPDFPathSegment_GetType(segment) != kind
                or not raw.FPDFPathSegment_GetPoint(segment, x, y)):
            return clip
        points.append((x.value, y.value))
    box = _polygon(parent, points[:4])
    if points[0] != points[-1] or not cv.isContourConvex(box):
        return clip
    area, clipped = cv.intersectConvexConvex(clip, box)
    return clipped if area > 0 else None


def image_info(page):
    """Do not let a stale text layer certify the pixels of a scanned page."""
    w, h = page.get_size()
    area = largest = 0
    pixels = None
    x, y, u, v = page.get_bbox()
    page_box = np.float32([(0, 0), (u-x, 0), (u-x, v-y), (0, v-y)])
    frames = [(pdfium.PdfMatrix().translate(-x, -y), page_box)]
    kinds = [raw.FPDF_PAGEOBJ_IMAGE, raw.FPDF_PAGEOBJ_FORM]
    for obj in page.get_objects(filter=kinds, max_depth=MAX_FORM_DEPTH + 1):
        # PDFium includes the enclosing Form's /Matrix in child coordinates.
        # Compose each placement (cm) once, from local space out to the page.
        parent, clip = frames[obj.level]
        matrix = obj.get_matrix().multiply(parent)
        if clip is not None:
            clip = _form_clip(obj, parent, clip)
        if obj.type == raw.FPDF_PAGEOBJ_FORM:
            if obj.level == MAX_FORM_DEPTH and raw.FPDFFormObj_CountObjects(obj):
                raise Limit(f"more than {MAX_FORM_DEPTH} nested PDF forms")
            frames[obj.level+1:] = [(matrix, clip)]
            continue
        if clip is None:
            continue
        quad = _polygon(matrix, [(0, 0), (1, 0), (1, 1), (0, 1)])
        visible, _ = cv.intersectConvexConvex(clip, quad)
        if visible <= 0:
            continue
        area += visible
        if visible > largest:
            largest = visible
            # Density is set by the full image axes even when only part is visible.
            px, py = obj.get_px_size()
            density = min(px / math.hypot(matrix.a, matrix.b), py / math.hypot(matrix.c, matrix.d))
            pixels = density * max(w, h)
    # A small logo on an otherwise empty page is not a scan.
    return area >= .35 * w * h, pixels if area >= .05 * w * h else None


def bilevel(page):
    # Sample without interpolation. A two-colour fax gains artificial greys
    # along every edge once resampled onto the analysis canvas.
    scale = min(1, 720 / max(page.get_size()))
    with closing(page.render(scale=scale, grayscale=True, no_smoothimage=True)) as bitmap:
        image = bitmap.to_numpy()
        dark = np.count_nonzero(image < 15)
        return bool(dark and np.count_nonzero((image >= 15) & (image < 240)) < .01 * dark)


def letters(page, converter):
    # Use PDFium's own page-to-bitmap transform, including crop and rotation.
    with closing(page.get_textpage()) as text:
        if text.count_chars() > 50_000:
            raise Limit("more than 50000 characters on one page")
        space = False
        for i in range(text.count_chars()):
            code = raw.FPDFText_GetUnicode(text, i)
            if not 32 <= code <= 0x10ffff or 0xd800 <= code <= 0xdfff:
                continue
            if chr(code).isspace():
                space = True
                continue
            obj = raw.FPDFText_GetTextObject(text, i)
            if not obj or raw.FPDFTextObj_GetTextRenderMode(obj) in (3, 7):
                continue
            x, y, u, v = text.get_charbox(i)
            x, y = converter.to_bitmap(x, y)
            u, v = converter.to_bitmap(u, v)
            if x != u and y != v:
                # Spaces have no visible ink but separate the neighbouring words.
                yield (min(x, u), min(y, v), max(x, u), max(y, v)), (" " if space else "") + chr(code)
                space = False


def visible_letters(page, scale, rgb, glyphs):
    """Retain context only where text actually contributes to the rendered pixels."""
    if not glyphs:
        return []
    disabled = []
    try:
        for obj in page.get_objects(filter=[raw.FPDF_PAGEOBJ_TEXT]):
            active = c_int()
            if (raw.FPDFPageObj_GetIsActive(obj, active) and active.value
                    and raw.FPDFPageObj_SetIsActive(obj, False)):
                disabled.append(obj)
        with closing(page.render(scale=scale)) as bitmap:
            difference = cv.absdiff(rgb, np.asarray(bitmap.to_pil().convert("RGB")))
    finally:
        # Form XObjects can be shared between pages in one document.
        for obj in disabled:
            raw.FPDFPageObj_SetIsActive(obj, True)
    result = []
    for (x, y, u, v), c in glyphs:
        patch = difference[max(0, y):max(0, v), max(0, x):max(0, u)]
        if patch.size and patch.max() > 20:
            result.append(((x, y, u, v), c))
    return result


def sheets(a, b, i, j):
    """Keep scans and originals at comparable resolution, even with different paper sizes."""
    with closing(a[i]) as left, closing(b[j]) as right:
        pages = [left, right]
        for page in pages:
            check_size(*page.get_size())
        scans, pixels = zip(*(image_info(p) for p in pages))
        primary = int(scans[0] and not scans[1])
        long_side = max(pages[primary].get_size()) * ANALYSIS_SCALE
        result = []
        for page, index, scan, source_px in zip(pages, (i, j), scans, pixels):
            w, h = page.get_size()
            scale = long_side / max(w, h) if scan else ANALYSIS_SCALE
            check_size(w * scale, h * scale)
            if min(w, h) * scale < 8 or max(w, h) > min(w, h) * 100:
                raise Limit("page too narrow for comparison")
            with closing(page.render(scale=scale)) as bitmap:
                rgb = np.asarray(bitmap.to_pil().convert("RGB"))
                glyphs = [] if scan else list(letters(page, bitmap.get_posconv(page)))
            glyphs = visible_letters(page, scale, rgb, glyphs)
            scan = scan or (source_px is not None and not glyphs)
            result.append(Sheet(index, (w, h), rgb, scan, glyphs, source_px, scan and bilevel(page)))
    return result
