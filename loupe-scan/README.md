# loupe-scan

Compare a scan against a digital PDF of the same pages, in either order.
The report gives a box on each original and the command line saves
side-by-side crops. Optional local OCR suggests a reading for a changed
amount or phrase. Documents stay on this machine.

This is an advisory [comparator/1](https://github.com/TATOAO/docloop-spec/blob/main/05-comparator.md)
candidate. Use it to find places to inspect. An empty report cannot
establish that two documents are identical. Check amounts, dates, signatures
and small marks on both originals.

## Try it

Use Python 3.11 or later and uv. Put docloop-spec beside docloop-loupe or
point `DOCLOOP_SPEC` to a local checkout. Run the following from `loupe-scan/`.

```sh
uv sync --locked
uv run --locked python -B samples.py
uv run --locked python -B loupe_scan.py compare test-output/sample/digital.pdf test-output/sample/scan.pdf --out test-output/example
```

Open `test-output/example/d0.png`. The sample changes one digit of a payment
from 1358.00 to 1356.00, then simulates a tilted, grey, noisy 200 dpi scan.
Use a fresh output directory for each comparison.

For your own documents, supply two PDFs or a PDF and a single JPEG, PNG or
TIFF image. If the digital original is a Word document, first export it to
PDF with the intended revision and comment settings. Include all pages,
in order. The comparator never calls a document renderer.

```sh
uv run --locked python -B loupe_scan.py compare original.pdf signed-scan.pdf --out review
```

The left input is the baseline. The terminal shows one-based page numbers.
`report.json` has zero-based pages and boxes in points from the top left.
`response.json` carries the status, warnings, input hashes and report hash.
The red panel is the left input and the green panel is the right input.
Both show the original orientation. Use `--no-crops` to omit the PNGs.

The direct command honours image EXIF orientation and composites transparency
on white. It uses the horizontal resolution when between 96 and 1200 dpi,
otherwise 300 dpi. `x-loupe-scan.images` records the chosen resolution and
oriented pixel size. Multiply point coordinates by this resolution divided
by 72 to locate a box in the image. The hash identifies the original file.

## Optional OCR

Run the installer once with access to PyPI, then compare locally. No input
file is needed for setup. The comparison itself works offline.

```sh
uv run --locked python -B setup_ocr.py
uv run --locked python -B loupe_scan.py compare original.pdf scan.jpg --ocr --out with-text
```

The installer verifies the wheel of
[RapidOCR ONNX Runtime 1.4.4](https://pypi.org/project/rapidocr-onnxruntime/1.4.4/)
and extracts only the PP-OCRv4 Chinese and English recognizer to `.models/`.
The model SHA-256 is pinned in `docloop.impl.json` and verified again before
CPU inference. The model is not committed. Missing or damaged weights give
an `environment` error when OCR is requested.

The visual pass locates changes independently of OCR. `evidence.ocr` can add
the scan side, a proposed reading, nearby native PDF text and the lowest
emitted character score. This score is not a probability that the suggested
edit is correct. Readings below 0.75, blank regions and very wide or tall
crops are omitted. There is no full-page transcription or handwriting
recognition. A shape, stamp or overprint can still look like a word to OCR.
The reports and crops can contain sensitive text. Protect them like the originals.

## Batch interface

```sh
uv run --locked python -B loupe_scan.py describe
uv run --locked python -B loupe_scan.py run --request request.json --out out
```

The protocol takes PDF render bundles only. Save a request beside the PDFs.
The two views must match. Optional `pdf.sha256` values are unprefixed hex.

```json
{
  "schema": "docloop.request/1",
  "id": "scan-1",
  "interface": "comparator",
  "method": "compare",
  "deadline_ms": 120000,
  "params": {
    "mode": "render",
    "left": {"kind": "render_bundle", "pdf": {"path": "original.pdf"}},
    "right": {"kind": "render_bundle", "pdf": {"path": "scan.pdf"}},
    "dpi": 144,
    "metrics": ["page_count_delta", "pixel_diff_ratio", "visual_region_count"],
    "outputs": ["report.json"],
    "options": {"x-loupe-scan.ocr": false, "x-loupe-scan.crops": true}
  }
}
```

Both options default to false in batch mode. Optional source documents,
layout IR and tolerance settings are ignored with warnings. The comparator
uses the supplied PDFs. It does not compare file metadata, hidden text,
unexported revisions or the validity of digital signatures.

## Budgeting time for long files

The 500-page limit applies to each input. The default 120 seconds cover
the **whole comparison**. For example, at 2.75 seconds per page, even
44 matched pages would exceed that deadline. Time a representative
sample on the same machine with the same options. Read
`provenance.duration_ms` in `response.json`. Allow extra time for dense
pages, alignment, crops and OCR.

For a ten-minute budget, use `--deadline-ms 600000` with `compare` or set
the top-level `deadline_ms` to `600000` in a batch request. The maximum
effective budget is 86,400,000 ms. On timeout the command exits with
code 4. In `response.json`, `status` is `error` and `error.code` is `timeout`.
There is no partial report for completed pages. Discard any leftover
previews and retry in a fresh output directory.

## Reading the findings

| Report field | Interpretation |
| --- | --- |
| `x-loupe-scan.verdict` | `differences` means at least the listed changes. `no_change_detected` means nothing exceeded the detector's limits. For `review`, inspect the warnings and all named pages, even when other findings are present. |
| `x-loupe-scan.pages` | Page correspondence, which sides look scanned, and the method. For registered pages, the reference-to-scan matrix acts on the analysis rasters before any small local correction. The score measures global ink overlap. |
| `visual.region` | Residual ink, with approximate native text where available. Severity is the residual pixel count divided by that count plus 90. Scan confidence is the page registration score capped at 0.95, or 0.5 on pages flagged for review. Verify both boxes. |
| `evidence.colour_loss` | The digital page has colour here and the scan is entirely greyscale. The box covers the missing colour. Check the text inside it on both originals, even if there is no separate text finding. |
| `layout.page_count` | An unpaired page. Severity is the absolute page count delta divided by itself plus one. |
| `layout.position` | A page extent change on two digital pages, with the same formula applied to the sum of absolute size changes in points. |
| `x-loupe-scan.review` | The page needs manual review. The response is `partial`. When many tiny marks occur, `evidence.edge_marks` lists the locations of weak stroke-edge signals on both originals. Poor alignment with over 30 candidate regions gives only a full-page warning. |

`first_divergence` names the first finding in page order. Findings are
independent roots. No edit history or causal relationship between them is
inferred. A single changed sentence, stamp or insertion can give several boxes.

For example, a yellow cell containing `1358.00` loses its colour in a
greyscale copy even when the amount stays the same. The comparator checks
brightness separately so a change to `1356.00` can give a second, smaller
box around the changed digit. The text quoted on the digital side comes
from the original PDF. Read the scan itself to verify the amount.

When the fill turns white or merges with the letters, one colour-loss
box can cover the whole cell even if the amount was also removed. A
colour cast or even a single coloured stamp on the scan keeps the page
in the RGB comparison path, where a fill and a text change can also
share one box.

The three standard metrics keep their definitions. `page_count_delta` is
right minus left. `visual_region_count` counts only `visual.region`.
`pixel_diff_ratio` compares raw PDFium renders by index at the requested
dpi, using Pillow L, threshold zero, top-left alignment, white padding and
pixel-count weighting. Even a slightly grey scan can have a ratio near 1
with no local findings. The raw ratio never decides the verdict.

## How it works and where it can miss

1. If counts differ, an ordered alignment of blurred page thumbnails places
   gaps on the longer side, checking all four quarter-turn orientations.
   Equal-length inputs are compared by index.
   Repeated forms, swapped pages, or both adding and removing pages can
   make page correspondence ambiguous.
2. PDFium draws both pages at 288 dpi on the digital page scale. A large
   image takes precedence over a stale OCR layer. The scan heuristic
   follows image placements through nested PDF forms and uses the lower
   resolution along the two axes of the largest visible image. Overlapping
   images and complex clip paths can overstate the visible image area.
   On the digital page a second draw with text disabled checks which
   glyphs contribute visible pixels. Character positions and extracted
   text can still be inaccurate for overlapping objects, unusual fonts
   and malformed PDFs.
3. The scanner fit uses luminance, page-wide phase correlation, exact
   quarter turns, oriented feature matches and tracked corners. A bounded
   smooth correction is considered only when many corners move coherently.
   The comparison includes margins outside the common frame. The boxes
   are mapped back to the originals.
   Paper motion and a genuine global layout move are difficult to distinguish.
4. Strong strokes are checked in both directions with a one-pixel search
   radius at the analysis resolution. On bilevel scans, unusually heavy
   strokes can add up to half a pixel to the support around reference ink.
   A second check compares each stroke with its surroundings, using
   all three colour channels on colour pages. This helps distinguish
   grey digits on white paper and dark text on saturated highlights.
   A short stroke can also qualify if it changes both the total ink in
   a small patch and the contrast at adjacent pixels. Long weak edges
   can come from rounding during rasterization, so only small groups of
   pixels get this extra check. It skips bilevel scans, low resolution,
   poor alignment and pages already crowded with weak marks. Isolated
   marks have a wider search for nearby ink. At a solid corner common to
   both pages, the short-stroke check also accepts diagonal support.
   This avoids promoting rounding at the two edges to a new mark.

   Low contrast, colour bleed, subtle opacity, fine strokes,
   punctuation, near-identical glyphs and changes beside a large mark
   can still defeat these checks. For example, a 7 pt digit substitution
   can disappear at 200 dpi. Digital-only pairs use exact RGB changes.
5. A scan below an estimated 125 dpi (180 dpi for a black-and-white
   two-level scan), poor registration, large page motion or many tiny
   residuals trigger review. On noisy pages, small marks supported by ink
   within two pixels are grouped under the review warning. Inspect them
   too. In particular, substituted fonts can change letter shapes even
   when the words match. Curved sheets, shadows, aggressive thresholding,
   phone perspective and severe crop or reflow can still hide edits or
   produce extra boxes. A flat scan around 300 dpi is preferable.

Limits per input are 128 MiB and 500 pages. Other bounds include 1 MiB per
request, 32 million pixels per raster or canvas, 32,000 pixels per axis,
14 nested levels of nonempty PDF Form XObjects, 50,000 characters per
page and 10,000 reported differences. Previews and OCR are limited to
the first 100 eligible regions each, with a warning at the limit.
PDF decoding and recognition run in a child process with a
[deadline](#budgeting-time-for-long-files) and a 2 GiB address space
limit on Linux. Use screened files and an isolated environment for
untrusted material. This process boundary is not a sandbox.

## Checks

From the repository root, with docloop-spec checked out beside it, run the
following. The OCR checks require the separate setup step. All document
fixtures are generated locally.

```sh
uv sync --project loupe-scan --locked
uv run --project loupe-scan --locked python -B -m unittest discover -s loupe-scan -v
(cd loupe-scan && uv run --locked python -B setup_ocr.py && uv run --locked python -B -m unittest -v check_ocr)
uv run --project ../docloop-spec python ../docloop-spec/tools/validate.py impl.schema.json loupe-scan/docloop.impl.json
uv run --project ../docloop-spec python ../docloop-spec/tools/validate.py 'diff.schema.json#/$defs/Report' loupe-scan/test-output/report.json
uv run --project ../docloop-spec python ../docloop-spec/tools/validate.py 'common.schema.json#/$defs/Response' loupe-scan/test-output/response.json
```

For an advisory noise measurement, run the batch command on two independent
exports of the same document from the same Word build and view. Record the
build, input hashes and all three metrics. No judge registration is implied.
