# loupe-pixel

A deterministic [comparator/1](https://github.com/TATOAO/docloop-spec/blob/main/05-comparator.md)
candidate for two PDF render bundles. It works at layout level 0 and never
renders the source DOCX. Measurements are advisory. Registration of a judge
requires independent conformance checks and a maintainer decision.

## Setup

Use Python 3.11 or newer with uv. Check out docloop-spec alongside
docloop-loupe or set `DOCLOOP_SPEC` to that checkout. The comparator uses the
published JSON schemas to validate incoming requests locally. Install the
locked dependencies once, from this directory.

```sh
uv sync --locked
uv run --locked python -B loupe.py describe
```

## Compare

Save this request next to the PDFs, naming the reference as the left side.
Use the same view on both sides. Paths are relative to the request file.
Supply the unprefixed SHA-256 of each PDF in its `pdf.sha256` field when known.

```json
{
  "schema": "docloop.request/1",
  "id": "compare-1",
  "interface": "comparator",
  "method": "compare",
  "deadline_ms": 120000,
  "params": {
    "mode": "render",
    "left": {"kind": "render_bundle", "pdf": {"path": "ref.pdf"}, "view": {"revisions": "final"}},
    "right": {"kind": "render_bundle", "pdf": {"path": "candidate.pdf"}, "view": {"revisions": "final"}},
    "dpi": 144,
    "metrics": ["page_count_delta", "pixel_diff_ratio", "visual_region_count"],
    "outputs": ["report.json"],
    "options": {"x-loupe-pixel.threshold": 0}
  }
}
```

```sh
mkdir out
uv run --locked python -B loupe.py run --request request.json --out out
```

`response.json` contains provenance and the hash of `report.json` on success.
The report records both PDF hashes, page counts, metrics and differences in
page order. The example shows the default view, metrics, resolution and
threshold. Set the integer threshold from 0 to 255. A higher threshold ignores
smaller colour changes. Unsupported output or metric requests fail explicitly.

## Reading the results

Pages are paired by zero-based index and rasterized with PDFium. Each pair is
aligned at the top left on a white canvas spanning the greater width and
height. Missing pages are white. There is no automatic rescaling or alignment.

| Metric | Computation |
| --- | --- |
| `page_count_delta` | Right page count minus left page count. A trailing blank page still produces a `layout.page_count` difference. |
| `pixel_diff_ratio` | Fraction of canvas pixels whose absolute Pillow L grey-level difference exceeds the threshold. The overall value is weighted by pixel count. `n` gives the total number of pixels and `per_page` gives individual ratios. |
| `visual_region_count` | Number of contiguous bands of rows with at least one pixel differing by more than the threshold in any RGB channel. This can detect a hue change even at constant luminance. |

Each `visual.region` encloses the changed pixels in its band. Locations are
clipped to the page raster, in pt from the top left. Multiple changes sharing
rows can appear in one box. Severity is the changed area in square points
divided by that area plus 1000. The first divergence marks the first observed
difference. PDF pixels alone cannot identify the responsible XML feature or
DocText anchor. Optional layout and source files are unused.

A page extent change at the selected resolution produces `layout.position`
even if both pages are white. Extent and page count severities are `d / (1 + d)`
for the sum of absolute extent changes in pt and the absolute page delta,
respectively. The reported differences are independent of the metrics selected.

The worker accepts up to 128 MiB per PDF, 32 million pixels per page pair,
50,000 pixels per axis and 10,000 visual regions per comparison. It runs in
a separate process with a default two-minute deadline. Use screened PDFs,
embedded fonts and a consistent platform for reproducibility. PDFium can
substitute local fonts for unembedded fonts. Custom PDF UserUnit scaling
is unsupported.

## Checks

Run from the repository root with docloop-spec checked out next to it.

```sh
uv sync --project loupe-pixel --locked
uv run --project loupe-pixel --locked python -B -m unittest discover -s loupe-pixel -v
uv run --project ../docloop-spec python ../docloop-spec/tools/validate.py impl.schema.json loupe-pixel/docloop.impl.json
uv run --project ../docloop-spec python ../docloop-spec/tools/validate.py 'diff.schema.json#/$defs/Report' loupe-pixel/test-output/report.json
uv run --project ../docloop-spec python ../docloop-spec/tools/validate.py 'common.schema.json#/$defs/Response' loupe-pixel/test-output/response.json
```

Tests generate small PDFs with known geometry and compare them through the
manifest entry. They check self-comparison, byte reproducibility, metadata-only
changes, glyph shifts, character replacement, line wrap, page order, image
removal, change bar colour, page counts, pixel ratios and protocol failures.
To measure a reference noise floor, run the example with two independent
exports of the same input from the pinned Word build under identical settings.
Record the build, input hashes, settings and metrics alongside the report.
