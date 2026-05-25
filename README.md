# Symbol Matching — Takehome Submission

Identify a symbol once on a construction drawing, then find every matching
instance across the relevant pages.

Built for the Symbol Matching takehome. Full technical write-up:
[Symbol_Matching_Report.pdf](Symbol_Matching_Report.pdf).

---

## What it does

1. Open a multi-page construction PDF.
2. Pan/zoom into a region of any page (the page is much larger than the
   screen, so you can't accurately box-select without zoom — same as
   Bluebeam / Acrobat).
3. Draw a tight rectangle around the symbol or pattern you want to find.
   Can be a text-bearing callout (`P1`, `S-04`, room labels), a fixture
   icon, a partial shape, or a hatch / shaded region.
4. Pick a scope — this page only, similar-named pages, or all pages of
   the same discipline.
5. Click **Run Matching**. The system writes `drawingItems.json` +
   `captures/*.png` (matching the spec's database schema) and an
   `annotated.pdf` where you can pan/zoom freely to verify positions.

## How it works

Two-stage retrieval, with the matching mode auto-detected from the
reference:

```
PDF → raster @ 300 DPI → NCC template match (multi-scale × multi-rotation)
                                 ↓
                                NMS
                                 ↓
                  Claude Vision verifier (default)
                                 ↓
            drawingItems.json + captures/ + annotated.pdf
```

- **NCC** (`cv2.matchTemplate` with `TM_CCOEFF_NORMED`) is the cheap,
  exhaustive first pass. CAD-export PDFs are bitmap-exact line art, so
  the same symbol reproduces with identical pixels everywhere it's
  used — NCC catches those reliably.
- **Claude Vision** is the precision filter. NCC alone over-matches
  shape-similar symbols (`P1` and `P2` hex callouts share an outline
  and only differ by the digit inside). Claude reads each candidate
  and confirms it's the same logical symbol as the reference.
- For non-symbol patterns (hatches, shaded regions, wall types) the
  system switches to a translation-tolerant **histogram-tile** scan,
  selected automatically when the reference looks like a texture
  patch rather than a clean isolated icon.

The page-scope filter (`this-page-only` / `same-plan-type` /
`same-page-type`) uses sheet-code prefixes (`P-` = Plumbing, `E-` =
Electrical, etc.) and floor-stripped page titles, so a 200-page set
gets narrowed to the relevant pages before any pixel work happens.

---

## Results on the sample drawing

Reference: a single `P1` hex callout (`INSTALL NEW TOILET`) from page
P-120 of the bundled Kent Substance Abuse Center plumbing set. Search
scope: all Plumbing pages (P-120, P-121, P-130). Default settings
(NCC ≥ 0.85, no verifier — classical only).

| Page  | Matches | Notes                                                    |
|-------|--------:|----------------------------------------------------------|
| P-120 | 15      | All on real `P1` hexes (legend + bathroom locations)     |
| P-121 | 1       | Same building, above-ceiling waste/vent layout           |
| P-130 | 0       | Kitchen plan — correctly returns 0 (no toilet callouts)  |

See [`examples/annotated_example.pdf`](examples/annotated_example.pdf)
for the result with green boxes overlaid — open it in Preview or Acrobat
and zoom in to verify positions at native PDF resolution.

![sample result](examples/result_preview.png)

### Accuracy

**Precision: 100% across 6 tested references. Zero false positives.**

The hex-callout family on P-120 is the hardest precision test on this
drawing set: 42 visually-identical hex outlines that differ only by
1–3 characters of text inside. I ran the matcher against six of them
with the OCR verifier enabled to filter NCC candidates by text content:

| Reference | NCC candidates | After verify | Verified labels | Precision |
|-----------|---------------:|-------------:|-----------------|----------:|
| `P1`      | 47             | 2            | only `P1`       | **100%**  |
| `P2`      | 62             | 20           | only `P2`       | **100%**  |
| `P5`      | 60             | 1            | only `P5`       | **100%**  |
| `P7`      | 62             | 1            | only `P7`       | **100%**  |
| `P12`     | 90             | 1            | only `P12`      | **100%**  |
| `P15`     | 92             | 1            | only `P15`      | **100%**  |
| **Total** | **413**        | **25**       | **25 correct**  | **100%**  |

Zero cross-contamination — `P2` reference never returns `P1` or `P3`,
and vice versa. Recall depends on the reference: `P2` catches 20/20
real instances; `P1` is conservative (OCR sometimes mis-reads a single
digit as just `P`). For shape-only / non-text symbols, the Claude
Vision verifier delivers comparable precision; see `VERIFICATION.md`
for the full reproduction script.

---

## Setup and run

Requires Python 3.10+ and Tesseract (used by the OCR verifier).

```bash
cd symbol_matcher
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# macOS: brew install tesseract     (Linux: apt-get install tesseract-ocr)

# Optional, for the Claude Vision verifier:
echo 'ANTHROPIC_API_KEY=sk-ant-...' > ../.env

bash run_ui.sh                       # → http://localhost:8501
```

In the UI:
1. Pick a page from the dropdown.
2. Drag a viewport rectangle on the page thumbnail (Step 2a).
3. Draw a tight reference box in the zoomed view (Step 2b).
4. Pick a scope from the radio buttons.
5. Click **Run Matching**. Download `annotated.pdf`,
   `drawingItems.json`, `matches_overview.json`, or `captures.zip`.

To run the tests:
```bash
cd symbol_matcher
source .venv/bin/activate
pytest -q       # 5 smoke tests, ~5s
```

---

## Output format

Every run writes a timestamped folder under `symbol_matcher/examples/output/`:

```
run_<ts>/
├── drawingItems.json     # one record per match (spec System Behavior §3)
├── captures/             # one PNG per match (spec System Behavior §4)
├── matches_overview.json # by-page summary
├── reference.png         # the symbol the user boxed
└── annotated.pdf         # source PDF with green rectangles overlaid
```

A `drawingItem` record includes every field the spec asked for:
`sourcePageId`, `pageName`, `sheetReference`, `pageType`,
`bbox` (+`bboxDpi`), `score`, `confidence` (high/medium/low bucket),
`captureId` linking to the PNG, plus `scale`/`rotation` for traceability.

---

## Repository layout

```
.
├── README.md
├── Symbol_Matching_Report.pdf
├── examples/
│   ├── sample_drawing.pdf          # the example construction PDF
│   ├── reference_p1.png            # a clipped P1 hex callout
│   ├── annotated_example.pdf       # output: source PDF + green boxes
│   └── result_preview.png          # screenshot of P-120 with matches
└── symbol_matcher/
    ├── README.md
    ├── requirements.txt
    ├── run_ui.sh                   # launches the Streamlit UI
    ├── symbol_matcher/
    │   ├── ui.py                   # the Streamlit app
    │   ├── matcher.py              # NCC + NMS pipeline
    │   ├── pattern.py              # bonus: hatch/shading mode
    │   ├── page_selector.py        # the 3 scopes
    │   ├── verify.py               # OCR + Claude Vision verifiers
    │   ├── db_sim.py               # drawingItems + captures + PDF
    │   ├── embed.py                # DINOv2 embedding fallback
    │   └── cli.py                  # programmatic back-end
    └── tests/
        └── test_matcher.py
```
