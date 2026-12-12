"""Raster measurements in a short-lived process so PDF decoding can time out."""
from __future__ import annotations

import hashlib
import json
import math
import sys
from contextlib import ExitStack, closing
from itertools import groupby
from pathlib import Path

import pypdfium2 as pdfium
from PIL import Image, ImageChops


class Limit(Exception):
    """The input exceeds the advertised resource budget."""


def load(stack, file):
    path = Path(file["path"])
    if not path.is_file():
        raise ValueError("missing PDF input")
    with path.open("rb") as stream:
        data = stream.read(128 * 1024**2 + 1)
    if len(data) > 128 * 1024**2:
        raise Limit("PDF exceeds 128 MiB")
    digest = hashlib.sha256(data).hexdigest()
    if file.get("sha256", digest) != digest:
        raise ValueError("PDF hash mismatch")
    doc = stack.enter_context(pdfium.PdfDocument(data))
    if not len(doc):
        raise ValueError("PDF has no pages")
    return doc, {"sha256": digest, "page_count": len(doc)}


def raster(doc, index, scale):
    if index >= len(doc):
        return None
    with closing(doc[index]) as page:
        width, height = (math.ceil(n * scale) for n in page.get_size())
        check_size(width, height)
        with closing(page.render(scale=scale)) as bitmap:
            return bitmap.to_pil().convert("RGB")


def check_size(width, height):
    if min(width, height) <= 0:
        raise ValueError("invalid page dimensions")
    if width * height > 32_000_000 or max(width, height) > 50_000:
        raise Limit("page raster too large, try a lower dpi")


def pad(image, size):
    if image and image.size == size:
        return image
    canvas = Image.new("RGB", size, "white")
    if image:
        canvas.paste(image)
    return canvas


def bands(mask):
    """Bound each uninterrupted vertical run of rows with changed pixels."""
    y = 0
    for changed, rows in groupby(mask.getprojection()[1]):
        height = sum(1 for _ in rows)
        if changed:
            strip = mask.crop((0, y, mask.width, y + height))
            x0, _, x1, _ = strip.getbbox()
            yield (x0, y, x1, y + height), strip.histogram()[255]
        y += height


def location(image, index, box, scale):
    if image is None:
        return None
    x, y, x1, y1 = box
    if x >= image.width or y >= image.height:
        return None
    return {"page": index, "bbox": [x / scale, y / scale,
                                    min(x1, image.width) / scale, min(y1, image.height) / scale]}


def measure(left, right, *, dpi, threshold):
    scale = dpi / 72
    delta = len(right) - len(left)
    diffs, ratios = [], []
    changed = total = regions = 0
    lut = [255 if i > threshold else 0 for i in range(256)]
    for index in range(max(len(left), len(right))):
        a, b = raster(left, index, scale), raster(right, index, scale)
        width = max(im.width for im in (a, b) if im)
        height = max(im.height for im in (a, b) if im)
        check_size(width, height)
        if index == min(len(left), len(right)):
            diffs.append({"kind": "layout.page_count", "level": 0,
                          "severity": abs(delta) / (1 + abs(delta)),
                          "left": {"page": index} if a else None,
                          "right": {"page": index} if b else None,
                          "message": f"Page count changed by {delta:+d}"})
        if a and b and a.size != b.size:
            extent = abs(a.width - b.width) + abs(a.height - b.height)
            diffs.append({"kind": "layout.position", "level": 3, "severity": extent / (scale + extent),
                          "left": location(a, index, (0, 0, *a.size), scale),
                          "right": location(b, index, (0, 0, *b.size), scale),
                          "message": "Page extents differ at the requested resolution"})

        x, y = pad(a, (width, height)), pad(b, (width, height))
        grey = ImageChops.difference(x.convert("L"), y.convert("L"))
        count = sum(grey.histogram()[threshold + 1:])
        changed += count
        total += width * height
        ratios.append(count / (width * height))

        # RGB also catches changes in hue that preserve the standard grey metric.
        red, green, blue = ImageChops.difference(x, y).split()
        mask = ImageChops.lighter(ImageChops.lighter(red, green), blue).point(lut)
        for box, pixels in bands(mask):
            regions += 1
            if regions > 10_000:
                raise Limit("more than 10000 visual regions")
            diffs.append({"kind": "visual.region", "level": 4,
                          "severity": pixels / (pixels + 1000 * scale**2),
                          "left": location(a, index, box, scale),
                          "right": location(b, index, box, scale),
                          "evidence": {"changed_pixels": pixels}})
    for i, diff in enumerate(diffs):
        diff.update(id=f"d{i}", confidence=1, root_cause=i == 0)
    metrics = {"page_count_delta": {"value": delta},
               "pixel_diff_ratio": {"value": changed / total, "n": total, "per_page": ratios},
               "visual_region_count": {"value": regions}}
    return metrics, diffs


def compare(left, right, dpi, threshold, metrics):
    with ExitStack() as stack:
        a, left_info = load(stack, left)
        b, right_info = load(stack, right)
        values, diffs = measure(a, b, dpi=dpi, threshold=threshold)
    return {"schema": "docloop.diff/1", "mode": "render", "left": left_info, "right": right_info,
            "metrics": {name: values[name] for name in metrics},
            "diffs": diffs, "first_divergence": "d0" if diffs else None,
            "x-loupe-pixel.dpi": dpi, "x-loupe-pixel.threshold": threshold}


if __name__ == "__main__":
    try:
        print(json.dumps(compare(**json.load(sys.stdin))))
    except Limit as exc:
        print(json.dumps({"code": "unsupported_feature", "message": str(exc)}))
    except (pdfium.PdfiumError, OSError, ValueError, OverflowError) as exc:
        print(json.dumps({"code": "invalid_input", "message": str(exc)}))
