"""Database simulator.

The spec asks the system to "generate drawingItems in our database for
each matched instance" and "generate associated captures in our database
for each matched instance." We don't have the schema, so this module
writes the JSON + image files that a production DB write would
materialize.

Output layout:

    <out_dir>/
      drawingItems.json     # one record per match (logical hit)
      captures/             # one PNG per match (visual evidence)
        capture_001.png
        capture_002.png
        ...
      matches_overview.json # convenient summary keyed by page
      reference.png         # the symbol the user selected (for traceability)
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import fitz  # PyMuPDF
import numpy as np
from PIL import Image

from .matcher import Match, PageRaster


@dataclass
class DrawingItem:
    """The persisted record per spec §5."""
    id: str
    symbolReference: str       # sha1 of the reference image bytes
    sourcePageId: str          # 'P-120'
    pageName: str              # 'PLUMBING SECOND FLOOR CONSTRUCTION PLAN'
    pageType: str              # 'Plumbing'
    sheetReference: str        # 'P-120'  (same as sourcePageId here; can differ)
    bbox: list[int]            # [x, y, w, h]
    bboxDpi: int               # resolution the bbox is in
    score: float               # NCC score
    confidence: str            # 'high' / 'medium' / 'low'
    captureId: str
    verifierScore: float | None = None  # set if OCR/VLM verified
    scale: float = 1.0
    rotation: int = 0


def _confidence(score: float) -> str:
    if score >= 0.92:
        return "high"
    if score >= 0.85:
        return "medium"
    return "low"


def write_run(
    out_dir: Path,
    pdf_path: Path,
    reference: np.ndarray,
    pages_by_idx: dict[int, PageRaster],
    matches: list[Match],
    scope: str,
    anchor_page_id: str,
    extras: dict | None = None,
) -> dict:
    """Write the full run output. Returns a summary dict for callers
    (e.g. the Streamlit UI) to display."""
    out_dir = Path(out_dir)
    captures_dir = out_dir / "captures"
    captures_dir.mkdir(parents=True, exist_ok=True)

    # Save the reference so the output is self-contained.
    ref_path = out_dir / "reference.png"
    Image.fromarray(reference).save(ref_path)
    ref_sha = hashlib.sha1(reference.tobytes()).hexdigest()[:10]
    symbol_ref = f"ref_{ref_sha}"

    items: list[DrawingItem] = []
    for i, m in enumerate(matches, start=1):
        # Save capture (cropped PNG of the matched region).
        x, y, w, h = m.bbox
        page = pages_by_idx[m.page_index]
        crop = page.image[y:y + h, x:x + w]
        capture_id = f"capture_{i:03d}"
        Image.fromarray(crop).save(captures_dir / f"{capture_id}.png")

        items.append(DrawingItem(
            id=f"item_{i:03d}",
            symbolReference=symbol_ref,
            sourcePageId=page.page_id,
            pageName=page.page_name,
            pageType=page.page_type,
            sheetReference=page.page_id,
            bbox=[int(v) for v in m.bbox],
            bboxDpi=m.dpi,
            score=float(m.score),
            confidence=_confidence(m.score),
            captureId=capture_id,
            verifierScore=m.embed_score,
            scale=float(m.scale),
            rotation=int(m.rotation),
        ))

    # Write drawingItems.json
    di_path = out_dir / "drawingItems.json"
    di_path.write_text(json.dumps({
        "schemaVersion": 1,
        "scope": scope,
        "anchorPageId": anchor_page_id,
        "symbolReference": symbol_ref,
        "referenceImage": str(ref_path.name),
        "pdfPath": str(pdf_path),
        "extras": extras or {},
        "drawingItems": [vars(it) for it in items],
    }, indent=2))

    # Write a per-page overview for the UI.
    by_page: dict[str, dict] = {}
    for it in items:
        b = by_page.setdefault(it.sourcePageId, {
            "pageId": it.sourcePageId,
            "pageName": it.pageName,
            "pageType": it.pageType,
            "matchCount": 0,
            "items": [],
        })
        b["matchCount"] += 1
        b["items"].append(it.id)

    overview_path = out_dir / "matches_overview.json"
    overview_path.write_text(json.dumps({
        "totalMatches": len(items),
        "byConfidence": {
            "high": sum(1 for it in items if it.confidence == "high"),
            "medium": sum(1 for it in items if it.confidence == "medium"),
            "low": sum(1 for it in items if it.confidence == "low"),
        },
        "byPage": list(by_page.values()),
    }, indent=2))

    return {
        "outDir": str(out_dir),
        "drawingItemsPath": str(di_path),
        "overviewPath": str(overview_path),
        "capturesDir": str(captures_dir),
        "totalMatches": len(items),
        "items": items,
    }


def write_annotated_pdf(
    source_pdf: Path,
    out_pdf: Path,
    matches: Iterable[Match],
    box_color: tuple[float, float, float] = (0.0, 0.78, 0.0),
    border_width: float = 1.5,
) -> Path:
    """Copy `source_pdf` and overlay a green rectangle at every match's
    bbox. The output preserves the original PDF's vector content so the
    user can pan/zoom freely in Preview / Acrobat at native resolution.

    Coordinate conversion: each `Match.bbox` is in raster pixels at
    `Match.dpi`. PDF points are 1/72 inch, so `point = pixel * 72 / dpi`.
    """
    matches_by_page: dict[int, list[Match]] = {}
    for m in matches:
        matches_by_page.setdefault(m.page_index, []).append(m)

    doc = fitz.open(str(source_pdf))
    try:
        for page_idx, page_matches in matches_by_page.items():
            if page_idx >= len(doc):
                continue
            page = doc[page_idx]
            for m in page_matches:
                x, y, w, h = m.bbox
                scale = 72.0 / m.dpi
                rect = fitz.Rect(
                    x * scale, y * scale,
                    (x + w) * scale, (y + h) * scale,
                )
                page.draw_rect(
                    rect, color=box_color, width=border_width, overlay=True,
                )
        out_pdf.parent.mkdir(parents=True, exist_ok=True)
        doc.save(str(out_pdf), garbage=3, deflate=True)
    finally:
        doc.close()
    return out_pdf
