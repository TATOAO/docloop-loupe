"""Native character context, optional OCR suggestions and local comparison crops."""
from __future__ import annotations

import math
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def union(boxes):
    x, y, u, v = zip(*boxes)
    return (min(x), min(y), max(u), max(v))


def intersects(a, b):
    return a[0] < b[2] and a[2] > b[0] and a[1] < b[3] and a[3] > b[1]


def expand(box, pad):
    x, y, u, v = box
    return x - pad, y - pad, u + pad, v + pad


def context(sheet, box):
    """Look up only the digital characters under the residual ink."""
    return [(r, c) for r, c in sheet.glyphs if intersects(r, box)]


def excerpt(glyphs):
    """Preserve obvious gaps. Two amounts in different cells are not one number."""
    parts = []
    previous = None
    for (x, y, u, v), char in glyphs:
        if previous:
            end, top, bottom = previous
            if y >= bottom or v <= top:
                parts.append("\n")
            elif char.startswith(" ") or x - end > max(v-y, bottom-top) * .65:
                parts.append(" ")
        parts.append(char.lstrip())
        previous = (u, y, v)
        if len(parts) >= 256:
            break
    return "".join(parts)[:256]


def _word(sheet, box, touched):
    """Include legible neighbours, not the price in the next table cell."""
    x, y, u, v = box
    if not touched:
        return box, ""
    heights = [r[3] - r[1] for r, _ in touched]
    h = max(heights)
    # A decimal point has little height. Estimate its line from neighbours.
    if v - y > 1.7 * h or u - x > 32 * h:
        return box, ""
    span = max(60, h * 12)
    line = sorted(context(sheet, (x - span, y, u + span, v)))
    if not line:
        return box, ""
    start, end = line.index(min(touched)), line.index(max(touched))
    for step in (-1, 1):
        while 0 <= start + step and end + step < len(line):
            i = start if step < 0 else end
            (a, _), (b, char) = sorted((line[i], line[i + step]))
            gap = b[0] - a[2]
            if char.startswith(" ") or gap > max(a[3] - a[1], b[3] - b[1]) * .55:
                break
            if step < 0:
                start -= 1
            else:
                end += 1
    group = line[start:end + 1]
    return union([box, *(r for r, _ in group)]), excerpt(group)


def suggest(reader, sheet, aligned, box, touched, side):
    """Attach a reading only as evidence. It never decides whether a region exists."""
    region, text = _word(sheet, box, touched)
    x, y, u, v = region
    h = v - y
    if not 6 <= h <= 160 or u - x > 35 * h:
        return None
    pad = max(3, round(.18 * h))
    crop = aligned[max(0, y - pad):max(0, v + pad), max(0, x - pad):max(0, u + pad)]
    if not crop.size or crop.max() < 90:
        return None
    result, score = reader.read(255 - crop)
    if not result or score < .75:
        return None
    return {"side": side, "text": result, "min_score": round(score, 4), "digital_context": text}


def preview(out, name, sheets, boxes):
    """Show both original rasters, including any tilt, with context around the mark."""
    panels = []
    for label, sheet, box, color in zip(("Left", "Right"), sheets, boxes, ("#B22E43", "#006958")):
        x, y, u, v = box
        h, w = sheet.rgb.shape[:2]
        margin_x = max(36, (390 - (u - x)) / 2)
        margin_y = max(28, (110 - (v - y)) / 2)
        left, top = max(0, math.floor(x - margin_x)), max(0, math.floor(y - margin_y))
        right, bottom = min(w, math.ceil(u + margin_x)), min(h, math.ceil(v + margin_y))
        panel = Image.new("RGB", (548, 264), "#F3F5F7")
        draw = ImageDraw.Draw(panel)
        draw.text((16, 10), f"{label}   /   Page {sheet.index + 1}", font=ImageFont.load_default(16), fill=color)
        if right > left and bottom > top:
            crop = Image.fromarray(sheet.rgb[top:bottom, left:right])
            scale = min(520 / crop.width, 208 / crop.height, 3)
            crop = crop.resize((max(1, round(crop.width * scale)), max(1, round(crop.height * scale))),
                               Image.Resampling.LANCZOS)
            dx, dy = (548 - crop.width) // 2, 42 + (208 - crop.height) // 2
            panel.paste(crop, (dx, dy))
            draw.rectangle((dx + (x - left) * scale - 3, dy + (y - top) * scale - 3,
                            dx + (u - left) * scale + 3, dy + (v - top) * scale + 3), outline=color, width=2)
        panels.append(panel)
    result = Image.new("RGB", (1098, 264), "#CED7DF")
    result.paste(panels[0])
    result.paste(panels[1], (550, 0))
    result.save(Path(out) / name)


class Extras:
    """Bound optional artifacts separately from the findings in the report."""

    LIMIT = 100

    def __init__(self, reader, directory):
        self.reader = reader
        self.directory = directory
        self.requested = Counter()

    def reading(self, sheet, aligned, rect, touched, side):
        if self.reader is not None:
            self.requested["ocr"] += 1
            if self.requested["ocr"] <= self.LIMIT:
                return suggest(self.reader, sheet, aligned, rect, touched, side)
        return None

    def crop(self, index, sheets, boxes, evidence):
        if self.directory:
            self.requested["crops"] += 1
            if self.requested["crops"] <= self.LIMIT:
                name = f"d{index}.png"
                preview(self.directory, name, sheets, boxes)
                evidence["preview"] = name

    def warnings(self):
        for key, n in self.requested.items():
            if n > self.LIMIT:
                yield {"code": "unsupported_feature", "feature": f"x-loupe-scan.{key}", "count": n-self.LIMIT,
                       "message": f"Only the first {self.LIMIT} eligible regions were processed for {key}."}
