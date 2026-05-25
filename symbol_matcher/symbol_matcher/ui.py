"""Streamlit UI — the spec-faithful workflow.

Implements the User Flow from Symbol_Matching_Quick_Def.pdf exactly:

  1. User picks a page from the drawing set.
  2. User draws a box around a symbol or pattern on that page.
  3. A modal appears with the three scope options from the spec.
  4. User picks a scope; system runs the matching pipeline.
  5. System renders results: per-page annotated thumbnails + downloadable
     drawingItems + captures.

Run with:
    streamlit run symbol_matcher/ui.py
"""
from __future__ import annotations

import io
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

# Ensure local package import works regardless of how Streamlit launches us.
_PKG_DIR = Path(__file__).resolve().parent
_REPO_DIR = _PKG_DIR.parent
if str(_REPO_DIR) not in sys.path:
    sys.path.insert(0, str(_REPO_DIR))

# Load .env if present (project root takes priority).
try:
    from dotenv import load_dotenv
    load_dotenv(_REPO_DIR.parent / ".env")
    load_dotenv(_REPO_DIR / ".env")
except ImportError:
    pass

import numpy as np
import streamlit as st
from PIL import Image
from streamlit_drawable_canvas import st_canvas

from symbol_matcher.matcher import (
    DEFAULT_NCC_THRESHOLD,
    annotate,
    decide_mode,
    match_template_on_page,
    rasterize_pdf,
    _rotate as _rotate_template,
    _scale as _scale_template,
)
from symbol_matcher.page_selector import ScopeRequest, plan_family, select_pages
from symbol_matcher.pattern import match_pattern_on_page
from symbol_matcher.db_sim import write_run, write_annotated_pdf
from symbol_matcher.verify import ocr_verify, vlm_verify, _read_text


# --------------------------------------------------------------------------
# Config & defaults
# --------------------------------------------------------------------------

DEFAULT_PDF = _REPO_DIR.parent / "17180_-_FULL_100_CD_SET_-_With_ADDEND.pdf"
DISPLAY_DPI = 100          # what we render to the canvas (keeps it snappy)
PROCESS_DPI = 300          # full-resolution rasterization for matching
CANVAS_MAX_WIDTH = 1100    # px on screen

st.set_page_config(
    page_title="Symbol Matcher — Kent SAC",
    page_icon="🔎",
    layout="wide",
)


# --------------------------------------------------------------------------
# Cached PDF loading (one rasterization per DPI per file)
# --------------------------------------------------------------------------

@st.cache_resource(show_spinner="Rasterizing PDF...")
def load_pages(pdf_path: str, dpi: int):
    return rasterize_pdf(Path(pdf_path), dpi=dpi)


# --------------------------------------------------------------------------
# UI helpers
# --------------------------------------------------------------------------

def _pil_from_gray(arr: np.ndarray) -> Image.Image:
    return Image.fromarray(arr).convert("RGB")


def _downsample_for_canvas(arr: np.ndarray, max_w: int = CANVAS_MAX_WIDTH):
    """Return (display_pil, scale_factor) where scale = display_w / full_w."""
    h, w = arr.shape
    if w <= max_w:
        return _pil_from_gray(arr), 1.0
    pil = _pil_from_gray(arr)
    new_w = max_w
    new_h = int(h * (max_w / w))
    pil = pil.resize((new_w, new_h), Image.LANCZOS)
    return pil, max_w / w


def _scope_label(scope: str, anchor_type: str | None = None) -> str:
    if scope == "this-page-only":
        return "This page only"
    if scope == "same-plan-type":
        return "All pages with similar page name / plan type"
    if scope == "same-page-type":
        label = "All pages within the same pageType"
        if anchor_type:
            label += f" ({anchor_type})"
        return label
    return scope


# --------------------------------------------------------------------------
# Header
# --------------------------------------------------------------------------

st.title("🔎 Symbol Matcher")
st.caption(
    "Draw a box around a symbol on any page → pick a scope → "
    "the system finds matching instances across the drawing set."
)

with st.expander("About this demo", expanded=False):
    st.markdown(
        """
        This is the spec-faithful implementation of
        [Symbol_Matching_Quick_Def.pdf](Symbol_Matching_Quick_Def.pdf):
        - **User Flow** — page → draw box → modal with 3 scope options
        - **System Behavior** — generate `drawingItems` + `captures`,
          preserve page metadata (pageName, sheetReference, pageType,
          bbox, sourcePageId)
        - **Bonus** — pattern mode for hatches / shading / wall types

        Pipeline: classical NCC template matching (multi-scale × multi-rotation)
        → NMS → optional OCR text verification → optional Claude Vision
        semantic verification → write `drawingItems.json` + `captures/*.png`.

        Built for the Stan Lu (YC) takehome.
        """
    )

# --------------------------------------------------------------------------
# Step 1 — pick a page
# --------------------------------------------------------------------------

st.markdown("### Step 1 — Pick a page")

col_pdf, col_page = st.columns([2, 1])
with col_pdf:
    pdf_path = st.text_input(
        "PDF path",
        value=str(DEFAULT_PDF),
        help="Path to a multi-page construction drawing PDF.",
    )

pages = load_pages(pdf_path, PROCESS_DPI) if Path(pdf_path).exists() else None
if pages is None:
    st.error(f"PDF not found: {pdf_path}")
    st.stop()

with col_page:
    page_choice = st.selectbox(
        "Page",
        options=[p.page_id for p in pages],
        format_func=lambda pid: (
            f"{pid} — {next(p.page_name for p in pages if p.page_id == pid)} "
            f"({next(p.page_type for p in pages if p.page_id == pid)})"
        ),
    )

anchor_page = next(p for p in pages if p.page_id == page_choice)
st.markdown(
    f"**Selected**: `{anchor_page.page_id}` · type=`{anchor_page.page_type}` · "
    f"family=`{plan_family(anchor_page.page_name)}`"
)

# --------------------------------------------------------------------------
# Step 2 — pan/zoom then draw (two-stage selection)
#
# Drawing a tiny symbol on a 10800-px page squashed to 1100 px on screen is
# impossible; symbols become 5-10 px wide. So we do PDF-viewer-style zoom:
#   2a. User drags a rectangle on a small thumbnail of the whole page.
#       That rectangle defines the ZOOM REGION.
#   2b. The zoom region is shown at native (or near-native) resolution in a
#       second drawable canvas. User draws their precise REFERENCE BOX
#       there around any symbol/circle/box/pattern at full visual fidelity.
# --------------------------------------------------------------------------

st.markdown("### Step 2 — Zoom in, then box the symbol")

st.caption(
    "**Step 2a:** drag a rectangle on the thumbnail below to choose what to "
    "zoom into. Make it large enough to see the area; you'll draw the "
    "precise box in the next view."
)


def _last_rect(canvas_result):
    if canvas_result is None or canvas_result.json_data is None:
        return None
    objs = [o for o in canvas_result.json_data.get("objects", [])
            if o.get("type") == "rect"]
    if not objs:
        return None
    o = objs[-1]
    # fabric.js stores top-left + (width × scaleX) / (height × scaleY)
    return (
        float(o["left"]),
        float(o["top"]),
        float(o["width"]) * float(o.get("scaleX", 1)),
        float(o["height"]) * float(o.get("scaleY", 1)),
    )


# Thumbnail of the whole page for 2a.
@st.cache_resource(show_spinner=False)
def _thumbnail(pdf_path: str, page_index: int):
    """A small (~900px wide) PIL of the page for the viewport picker."""
    disp_pages = load_pages(pdf_path, DISPLAY_DPI)
    return _downsample_for_canvas(disp_pages[page_index].image, max_w=900)


thumb_pil, thumb_scale = _thumbnail(pdf_path, anchor_page.page_index)
# thumb_scale = thumb_w / full_w
full_w = anchor_page.image.shape[1]
full_h = anchor_page.image.shape[0]
thumb_to_full = full_w / thumb_pil.size[0]  # multiply thumb-px → full-px

viewport_canvas = st_canvas(
    fill_color="rgba(80, 140, 220, 0.18)",
    stroke_width=2,
    stroke_color="#1F4E79",
    background_image=thumb_pil,
    drawing_mode="rect",
    update_streamlit=True,
    height=thumb_pil.size[1],
    width=thumb_pil.size[0],
    key=f"viewport_{anchor_page.page_id}",
    display_toolbar=True,
)

viewport_rect = _last_rect(viewport_canvas)
if viewport_rect is None:
    st.info(
        "Draw a rectangle on the thumbnail above to choose the zoom region. "
        "It can be large — it's just the area you want to view at higher detail."
    )
    st.stop()

# Convert viewport from thumb coords → full-resolution coords.
vx, vy, vw, vh = viewport_rect
vfx = int(vx * thumb_to_full)
vfy = int(vy * thumb_to_full)
vfw = max(64, int(vw * thumb_to_full))
vfh = max(64, int(vh * thumb_to_full))
vfx = max(0, min(vfx, full_w - 64))
vfy = max(0, min(vfy, full_h - 64))
vfw = min(vfw, full_w - vfx)
vfh = min(vfh, full_h - vfy)

zoom_region = anchor_page.image[vfy:vfy + vfh, vfx:vfx + vfw]

# Render the zoom region at a usable on-screen size (≤ 1200 px wide).
# Crucially, we keep the region at *its native resolution* if it already
# fits — that way drawing on it is pixel-accurate against the full PDF.
ZOOM_CANVAS_MAX_W = 1200
zoom_pil = _pil_from_gray(zoom_region)
zoom_w, zoom_h = zoom_pil.size
zoom_scale = 1.0
if zoom_w > ZOOM_CANVAS_MAX_W:
    zoom_scale = ZOOM_CANVAS_MAX_W / zoom_w
    zoom_pil = zoom_pil.resize(
        (ZOOM_CANVAS_MAX_W, int(zoom_h * zoom_scale)), Image.LANCZOS,
    )
# zoom_scale = displayed_w / full_w  (within the zoom region)

st.caption(
    f"**Step 2b:** zoom region is **{vfw}×{vfh}px** of the full page "
    f"(rendered here at {zoom_pil.size[0]}×{zoom_pil.size[1]}). "
    "Draw a tight box around the exact symbol / shape / pattern you want to find."
)

ref_canvas = st_canvas(
    fill_color="rgba(255, 215, 0, 0.18)",
    stroke_width=2,
    stroke_color="#E63946",
    background_image=zoom_pil,
    drawing_mode="rect",
    update_streamlit=True,
    height=zoom_pil.size[1],
    width=zoom_pil.size[0],
    key=f"ref_{anchor_page.page_id}_{vfx}_{vfy}_{vfw}_{vfh}",
    display_toolbar=True,
)

ref_rect = _last_rect(ref_canvas)
if ref_rect is None:
    st.info(
        "Draw a tight rectangle in the zoomed view above around the symbol "
        "you want to match. It can be any shape — text, circle, fixture, "
        "hatch pattern, etc."
    )
    st.stop()

# Map the rect from displayed-zoom coords → full-page coords.
rdx, rdy, rdw, rdh = ref_rect
fx = vfx + int(rdx / zoom_scale)
fy = vfy + int(rdy / zoom_scale)
fw = max(8, int(rdw / zoom_scale))
fh = max(8, int(rdh / zoom_scale))
fw = min(fw, full_w - fx)
fh = min(fh, full_h - fy)
reference_crop = anchor_page.image[fy:fy + fh, fx:fx + fw]

# Auto-detect whether this reference is best handled as a Symbol (NCC
# template match) or a Pattern (texture / hatch — translation-tolerant).
auto_mode = decide_mode(reference_crop)

with st.container():
    st.markdown("#### Selected reference symbol")
    c1, c2 = st.columns([1, 3])
    with c1:
        st.image(
            _pil_from_gray(reference_crop),
            caption=f"{fw}×{fh}px @ {PROCESS_DPI} DPI",
            width=180,
        )
    with c2:
        # Quick text peek so user knows what they captured
        try:
            ocr_peek = _read_text(reference_crop)
        except Exception:
            ocr_peek = "(OCR unavailable)"
        st.markdown(
            f"- **Matching mode**: **`{auto_mode}`** "
            f"_(auto-detected from size + density; override in Advanced)_\n"
            f"- **Location on `{anchor_page.page_id}`**: x=`{fx}`, "
            f"y=`{fy}`, w=`{fw}`, h=`{fh}` (full-res pixels)\n"
            f"- **OCR peek inside the box**: "
            f"{'**`' + ocr_peek + '`**' if ocr_peek else '_(no text detected)_'}\n"
            f"- **Page**: `{anchor_page.page_name}`"
        )

# --------------------------------------------------------------------------
# Step 3 — modal: pick the scope + run
# --------------------------------------------------------------------------

st.markdown("### Step 3 — Where do you want to search? (`Identify` modal)")

scope_descriptions = {
    "this-page-only":  "Run symbol matching only on the current page.",
    "same-plan-type":  "Run across pages whose name matches the same plan family "
                       "(e.g. Plumbing Second Floor Plan ↔ Plumbing Third Floor Plan).",
    "same-page-type":  f"Run across all pages with discipline = "
                       f"**{anchor_page.page_type}**.",
}

# Show which pages each scope would cover (so the user can sanity-check).
preview = {
    s: [p.page_id for p in select_pages(pages,
        ScopeRequest(anchor_page_id=anchor_page.page_id, scope=s))]
    for s in scope_descriptions
}

scope = st.radio(
    "Scope",
    options=list(scope_descriptions.keys()),
    format_func=lambda s: _scope_label(s, anchor_page.page_type),
    index=2,    # default to same-page-type
)
st.caption(
    scope_descriptions[scope] +
    f"  →  will search `{', '.join(preview[scope])}`"
)

with st.expander("Advanced — pipeline knobs"):
    mode_override = st.selectbox(
        "Matching mode override",
        options=["auto", "symbol", "pattern"],
        index=0,
        help="'auto' uses the heuristic shown above the scope picker. "
             "Pick 'symbol' or 'pattern' to force a specific mode.",
    )
    ncc_threshold = st.slider(
        "NCC threshold (symbol mode)", 0.50, 0.99, DEFAULT_NCC_THRESHOLD, 0.01,
        help="Higher = stricter. Rotated templates use this minus 0.05 "
             "automatically since rotated NCC scores systematically lower.",
    )
    skip_vlm = st.checkbox(
        "Skip Claude Vision verification (faster, lower precision)",
        value=False,
        help="By default the system runs NCC → Claude Vision. "
             "Skipping uses NCC threshold only — faster but less accurate, "
             "especially for shape-similar symbols (P1 vs P2 etc.).",
    )
    multi_scale = st.checkbox("Multi-scale (5 scales)", value=False,
        help="Try 5 scale variants per template. Slower but catches scale drift.")
    multi_rotation = st.checkbox("Multi-rotation (4 rotations)", value=False,
        help="Try 0/90/180/270° rotations. Slower but catches sideways callouts.")

# Resolve the final mode (auto vs override)
mode = auto_mode if mode_override == "auto" else mode_override

# --------------------------------------------------------------------------
# Run button
# --------------------------------------------------------------------------

scales = (0.9, 0.95, 1.0, 1.05, 1.1) if multi_scale else (1.0,)
rotations = (0, 90, 180, 270) if multi_rotation else (0,)

# ── Template variants preview (visualizes scales × rotations) ──────────────
if mode == "symbol" and (multi_scale or multi_rotation):
    n_variants = len(scales) * len(rotations)
    with st.expander(
        f"Show template variants — {n_variants} variant(s) "
        f"({len(rotations)} rotations × {len(scales)} scales)",
        expanded=True,
    ):
        for rot in rotations:
            rot_ref = _rotate_template(reference_crop, rot)
            cols = st.columns(len(scales))
            for c, sc in zip(cols, scales):
                tmpl = _scale_template(rot_ref, sc)
                with c:
                    st.image(
                        _pil_from_gray(tmpl),
                        caption=f"rot={rot}°, scale={sc}",
                        width=110,
                    )

if st.button("▶️ Run Matching", type="primary", use_container_width=True):
    sel = select_pages(pages, ScopeRequest(
        anchor_page_id=anchor_page.page_id, scope=scope))

    all_matches = []
    aggregated_stats = {"per_variant": [], "raw_total": 0, "post_nms_total": 0,
                        "per_rotation": {}, "per_scale": {}}
    progress = st.progress(0, text="Searching pages...")
    for i, p in enumerate(sel):
        if mode == "symbol":
            page_stats: dict = {}
            ms = match_template_on_page(
                p, reference_crop,
                scales=scales, rotations=rotations,
                ncc_threshold=ncc_threshold,
                stats=page_stats,
            )
            # Aggregate
            for v in page_stats.get("per_variant", []):
                aggregated_stats["per_variant"].append({"page": p.page_id, **v})
            aggregated_stats["raw_total"] += page_stats.get("raw_total", 0)
            aggregated_stats["post_nms_total"] += page_stats.get("post_nms_total", 0)
            for k, n in page_stats.get("per_rotation", {}).items():
                aggregated_stats["per_rotation"][k] = (
                    aggregated_stats["per_rotation"].get(k, 0) + n)
            for k, n in page_stats.get("per_scale", {}).items():
                aggregated_stats["per_scale"][k] = (
                    aggregated_stats["per_scale"].get(k, 0) + n)
        else:
            ms = match_pattern_on_page(p, reference_crop)
        all_matches.extend(ms)
        progress.progress((i + 1) / len(sel),
                          text=f"Searched {p.page_id} — found {len(ms)} candidate(s)")
    progress.empty()

    pages_by_idx = {p.page_index: p for p in sel}

    pre_verify_count = len(all_matches)
    # Default behavior: NCC → Claude Vision. User can opt out via Advanced.
    if not skip_vlm and all_matches:
        try:
            with st.spinner(f"Claude Vision verifying {len(all_matches)} candidates "
                            f"(may take {len(all_matches) * 3}s)..."):
                all_matches = vlm_verify(reference_crop, pages_by_idx, all_matches)
            st.toast(f"Claude Vision kept {len(all_matches)} / {pre_verify_count}",
                     icon="🤖")
        except RuntimeError as e:
            st.error(f"Claude Vision verification failed: {e}")
            st.warning("Continuing with unverified NCC matches.")

    # Write drawingItems + captures
    out_dir = _REPO_DIR / "examples" / "output" / f"run_{int(time.time())}"
    summary = write_run(
        out_dir=out_dir,
        pdf_path=Path(pdf_path),
        reference=reference_crop,
        pages_by_idx=pages_by_idx,
        matches=all_matches,
        scope=scope,
        anchor_page_id=anchor_page.page_id,
        extras={
            "mode": mode,
            "ncc_threshold": ncc_threshold,
            "verifier": "none" if skip_vlm else "claude-vision",
            "multi_scale": multi_scale,
            "multi_rotation": multi_rotation,
        },
    )

    # Also emit a vector-quality annotated PDF — the original drawing with
    # green rectangles drawn at every match's bbox. The user can open this
    # in Preview/Acrobat and pan/zoom at native resolution.
    annotated_pdf_path = out_dir / "annotated.pdf"
    if all_matches:
        try:
            write_annotated_pdf(Path(pdf_path), annotated_pdf_path, all_matches)
            summary["annotatedPdfPath"] = str(annotated_pdf_path)
        except Exception as e:
            st.warning(f"Could not write annotated PDF: {e}")
            summary["annotatedPdfPath"] = None
    else:
        summary["annotatedPdfPath"] = None

    # Stash in session for the results panel below.
    st.session_state["last_run"] = {
        "summary": summary,
        "matches": all_matches,
        "selected_pages": sel,
        "scope": scope,
        "pre_verify": pre_verify_count,
        "verifier": "none" if skip_vlm else "claude-vision",
        "mode": mode,
        "stats": aggregated_stats,
        "used_multi_scale": multi_scale,
        "used_multi_rotation": multi_rotation,
    }

# --------------------------------------------------------------------------
# Step 4 — results
# --------------------------------------------------------------------------

last = st.session_state.get("last_run")
if last:
    st.markdown("---")
    st.markdown("### ✅ Results")

    total = last["summary"]["totalMatches"]
    by_conf = {}
    for it in last["summary"]["items"]:
        by_conf[it.confidence] = by_conf.get(it.confidence, 0) + 1

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Matches", total)
    c2.metric("High confidence", by_conf.get("high", 0))
    c3.metric("Medium", by_conf.get("medium", 0))
    c4.metric("Low", by_conf.get("low", 0))

    if last["verifier"] != "none":
        st.caption(
            f"Pipeline: NCC scan → "
            f"**{'OCR' if last['verifier'] == 'ocr' else 'Claude Vision'}** "
            f"verifier kept {total} of {last['pre_verify']} candidates."
        )
    else:
        st.caption(f"Pipeline: NCC scan only — {total} matches.")

    # ── Per-rotation / per-scale diagnostics (only when toggles on) ───────
    if (last.get("used_multi_scale") or last.get("used_multi_rotation")) \
            and last.get("stats", {}).get("per_variant"):
        with st.expander(
            "Diagnostic — per (rotation, scale) hit counts (raw NCC, pre-NMS)",
            expanded=False,
        ):
            st.caption(
                "Each row is one template variant. "
                "`raw_count` = NCC matches above threshold *before* NMS. "
                "Rotated templates use `threshold − 0.05` automatically since "
                "rotated NCC scores are systematically lower."
            )
            # Aggregate by (rotation, scale) across pages
            agg: dict[tuple[int, float], dict] = {}
            for v in last["stats"]["per_variant"]:
                key = (v["rotation"], v["scale"])
                d = agg.setdefault(key, {
                    "rotation": v["rotation"], "scale": v["scale"],
                    "threshold": v["threshold"], "raw_count": 0,
                })
                d["raw_count"] += v["raw_count"]
            rows = sorted(agg.values(),
                          key=lambda d: (d["rotation"], d["scale"]))
            # Print a compact markdown table
            header = "| rotation | scale | threshold | raw hits (pre-NMS) |\n|---|---|---|---|"
            body = "\n".join(
                f"| {r['rotation']}° | {r['scale']} | {r['threshold']:.2f} | {r['raw_count']} |"
                for r in rows
            )
            st.markdown(header + "\n" + body)
            # Per-rotation aggregate, for the eye
            per_rot = last["stats"].get("per_rotation", {})
            if per_rot:
                rot_summary = "  ·  ".join(
                    f"{r}°: **{n}**" for r, n in sorted(per_rot.items())
                )
                st.markdown(f"**Totals by rotation:**  {rot_summary}")

    # Per-page tabs
    per_page = {}
    for m in last["matches"]:
        per_page.setdefault(m.page_index, []).append(m)
    if not per_page:
        st.warning(
            "No matches found. Try lowering the NCC threshold, enabling "
            "multi-scale / multi-rotation, or checking 'Skip Claude Vision' "
            "in Advanced to see the unverified NCC candidates."
        )
    else:
        tabs = st.tabs([
            f"{p.page_id} — {len(per_page.get(p.page_index, []))} matches"
            for p in last["selected_pages"]
        ])
        for tab, p in zip(tabs, last["selected_pages"]):
            with tab:
                ms = per_page.get(p.page_index, [])
                st.caption(
                    f"**{p.page_name}** · type={p.page_type}"
                )
                if not ms:
                    st.info("No matches on this page.")
                    continue
                # Render annotated thumbnail
                annotated = annotate(p, ms, thickness=8)
                pil = Image.fromarray(annotated)
                pil.thumbnail((1800, 1800))
                st.image(pil, caption=f"All {len(ms)} matches outlined in green",
                         use_column_width=True)
                # Show a few capture thumbnails
                cols = st.columns(min(6, len(ms)))
                for i, m in enumerate(ms[:6]):
                    x, y, w, h = m.bbox
                    crop = p.image[y:y + h, x:x + w]
                    with cols[i]:
                        st.image(
                            _pil_from_gray(crop),
                            caption=f"score={m.score:.2f}",
                            use_column_width=True,
                        )

    # --------------------------------------------------------------------
    # Downloads — drawingItems + captures
    # --------------------------------------------------------------------
    st.markdown("---")
    st.markdown("### 📦 drawingItems + captures (the spec's required outputs)")

    di_path = Path(last["summary"]["drawingItemsPath"])
    overview_path = Path(last["summary"]["overviewPath"])
    captures_dir = Path(last["summary"]["capturesDir"])
    annotated_pdf_path = last["summary"].get("annotatedPdfPath")

    col_pdf, col_a, col_b, col_c = st.columns(4)
    with col_pdf:
        if annotated_pdf_path and Path(annotated_pdf_path).exists():
            pdf_bytes = Path(annotated_pdf_path).read_bytes()
            st.download_button(
                f"⬇ annotated.pdf ({len(pdf_bytes) // 1024} KB)",
                data=pdf_bytes,
                file_name="annotated.pdf",
                mime="application/pdf",
                help="Original PDF with green boxes on every match — "
                     "opens in Preview/Acrobat for native pan/zoom.",
            )
        else:
            st.caption("(no matches → no annotated PDF)")
    with col_a:
        st.download_button(
            "⬇ drawingItems.json",
            data=di_path.read_bytes(),
            file_name="drawingItems.json",
            mime="application/json",
        )
    with col_b:
        st.download_button(
            "⬇ matches_overview.json",
            data=overview_path.read_bytes(),
            file_name="matches_overview.json",
            mime="application/json",
        )
    with col_c:
        # Zip the captures directory on the fly
        buf = io.BytesIO()
        zip_path = Path(tempfile.mkdtemp()) / "captures.zip"
        shutil.make_archive(str(zip_path).removesuffix(".zip"), "zip", captures_dir)
        buf.write(zip_path.read_bytes())
        buf.seek(0)
        st.download_button(
            f"⬇ captures.zip ({total} PNG{'s' if total != 1 else ''})",
            data=buf.read(),
            file_name="captures.zip",
            mime="application/zip",
        )

    with st.expander("Preview drawingItems.json"):
        st.json(json.loads(di_path.read_text()))

    st.caption(
        f"All outputs persisted to `{last['summary']['outDir']}` so a "
        "downstream consumer (real DB write) can read them."
    )
