"""Short-lived, deadline-limited PDF and image worker."""
from __future__ import annotations

import json
import os
import sys
from contextlib import ExitStack

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import cv2 as cv
import pypdfium2 as pdfium

from documents import Limit, load, page_pairs, pixel_ratio, sheets
from evidence import Extras
from regions import per_page

cv.setNumThreads(1)
cv.ocl.setUseOpenCL(False)


def compare(left, right, dpi, metrics, ocr, crops):
    cv.setRNGSeed(0)
    reader = None
    if ocr:
        from recognize import Recognizer
        reader = Recognizer()
    extras = Extras(reader, crops)
    diffs, pages, warnings = [], [], []
    with ExitStack() as stack:
        a, left_info, left_image = load(stack, left)
        b, right_info, right_image = load(stack, right)
        delta = len(b) - len(a)
        values = {"page_count_delta": {"value": delta}}
        if "pixel_diff_ratio" in metrics:
            values["pixel_diff_ratio"] = pixel_ratio(a, b, dpi)
        for i, j in page_pairs(a, b):
            if i is None or j is None:
                diffs.append({"kind": "layout.page_count", "level": 0, "confidence": 1.,
                              "severity": abs(delta) / (1 + abs(delta)),
                              "left": {"page": i} if i is not None else None,
                              "right": {"page": j} if j is not None else None,
                              "message": "Page present only on the " + ("right" if i is None else "left")})
                pages.append({"left": i, "right": j, "method": "unpaired"})
            else:
                info = per_page(*sheets(a, b, i, j), diffs, extras)
                pages.append(info)
                if info.get("review"):
                    warnings.append({"code": "unsupported_feature", "feature": "x-loupe-scan." + info["review"],
                                     "message": f"Check left page {i + 1} and right page {j + 1} in full."})
            if len(diffs) > 10_000:
                raise Limit("more than 10000 differences")
    warnings.extend(extras.warnings())
    for i, diff in enumerate(diffs):
        diff.update(id=f"d{i}", root_cause=True)
    values["visual_region_count"] = {"value": sum(d["kind"] == "visual.region" for d in diffs)}
    verdict = "review" if warnings else ("differences" if diffs else "no_change_detected")
    report = {"schema": "docloop.diff/1", "mode": "render", "left": left_info, "right": right_info,
              "metrics": {key: values[key] for key in metrics}, "diffs": diffs,
              "first_divergence": "d0" if diffs else None,
              "x-loupe-scan.verdict": verdict, "x-loupe-scan.pages": pages,
              "x-loupe-scan.dpi": dpi, "x-loupe-scan.ocr": ocr,
              "x-loupe-scan.notice": "Check amounts, dates and fine marks on both originals. A scan can conceal edits."}
    if left_image or right_image:
        report["x-loupe-scan.images"] = {"left": left_image, "right": right_image}
    return {"report": report, "warnings": warnings, "partial": bool(warnings)}


def run():
    if sys.platform == "linux":
        import resource
        _, hard = resource.getrlimit(resource.RLIMIT_AS)
        cap = 2 * 1024**3
        resource.setrlimit(resource.RLIMIT_AS, (min(cap, hard) if hard > 0 else cap, hard))
    try:
        return compare(**json.load(sys.stdin))
    except (Limit, MemoryError) as exc:
        code, message = "unsupported_feature", str(exc) or "worker memory limit exceeded"
    except (pdfium.PdfiumError, ValueError, OverflowError) as exc:
        code, message = "invalid_input", str(exc)
    except cv.error as exc:
        if exc.code != cv.Error.StsNoMem:
            raise
        code, message = "unsupported_feature", "image workspace exceeds the memory limit"
    except (OSError, RuntimeError) as exc:
        code, message = "environment", str(exc)
    return {"error": {"code": code, "message": message[:512]}}


if __name__ == "__main__":
    print(json.dumps(run(), allow_nan=False))
