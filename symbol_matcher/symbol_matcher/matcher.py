"""Core symbol matching pipeline.

Pipeline:
  1. Rasterize PDF pages at a configurable DPI (default 300) via PyMuPDF.
  2. Slide a reference template across each page using
     cv2.matchTemplate(TM_CCOEFF_NORMED) at multiple scales and rotations.
  3. Threshold + non-max-suppression to dedupe overlapping detections.
  4. Return structured Match records carrying page metadata.

Designed to be called by cli.py — but every function here is importable
standalone for use in notebooks or a future service.
"""
from __future__ import annotations

import dataclasses
import io
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import cv2
import fitz  # PyMuPDF
import numpy as np
from PIL import Image


# Default knobs. Exposed via the CLI so the user can override per-run.
DEFAULT_DPI = 300
DEFAULT_SCALES = (0.9, 0.95, 1.0, 1.05, 1.1)
DEFAULT_ROTATIONS = (0, 90, 180, 270)
# For text-bearing symbols (the typical case in construction drawings —
# callouts, labels, room tags), 0.85 is the threshold at which the
# *text inside* the symbol must also correlate, not just the shape. At
# 0.70 the hex outline alone passes, which means "P1" and "P2" callouts
# are indistinguishable. The UI exposes the knob so non-text symbols
# (fixtures, valves) can be loosened to 0.70 for recall.
DEFAULT_NCC_THRESHOLD = 0.85
# IoU threshold above which two detections are considered the same instance
# and only the higher-scoring one is kept.
DEFAULT_NMS_IOU = 0.30


@dataclass
class PageRaster:
    """A rasterized page plus the metadata we'll need for scope filtering."""
    page_index: int            # 0-based index in the PDF
    page_id: str               # sheet code, e.g. "P-120"
    page_name: str             # title, e.g. "PLUMBING SECOND FLOOR CONSTRUCTION PLAN"
    page_type: str             # discipline, e.g. "Plumbing"
    dpi: int
    image: np.ndarray          # grayscale uint8, H x W


@dataclass
class Match:
    """A single detected instance of the reference symbol."""
    page_index: int
    page_id: str
    page_name: str
    page_type: str
    bbox: tuple[int, int, int, int]   # (x, y, w, h) in raster pixels @ self.dpi
    score: float                       # NCC score from template match
    scale: float                       # scale factor applied to the template
    rotation: int                      # rotation in degrees applied to template
    dpi: int                           # so callers can map back to PDF coords
    embed_score: float | None = None   # cosine sim from optional rerank

    def to_dict(self) -> dict:
        d = dataclasses.asdict(self)
        d["bbox"] = list(self.bbox)
        return d


# ---------------------------------------------------------------------------
# PDF rasterization + metadata
# ---------------------------------------------------------------------------

# Map sheet-code prefix → human-readable discipline. The construction-drawing
# industry uses these single-letter prefixes pretty consistently (see e.g.
# the National CAD Standard).
DISCIPLINE_MAP = {
    "A": "Architectural",
    "S": "Structural",
    "M": "Mechanical",
    "E": "Electrical",
    "P": "Plumbing",
    "FP": "Fire Protection",
    "T": "Telecommunications",
    "C": "Civil",
    "L": "Landscape",
    "G": "General",
    "I": "Interior",
}


def _extract_sheet_id(page: fitz.Page) -> str | None:
    """Find a sheet code like 'P-120' on the page. Construction drawings put
    this in the title block; we grab the largest-font text that matches the
    pattern, which is robust to the title block appearing anywhere on the
    sheet.
    """
    import re
    pat = re.compile(r"^([A-Z]{1,3})-?(\d{2,4}[A-Z]?)$")
    best = None  # (font_size, text)
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            for span in line.get("spans", []):
                t = span["text"].strip()
                m = pat.match(t)
                if m:
                    sz = span.get("size", 0)
                    if best is None or sz > best[0]:
                        # Normalize to "P-120" form
                        best = (sz, f"{m.group(1)}-{m.group(2)}")
    return best[1] if best else None


def _extract_page_title(page: fitz.Page) -> str:
    """Find the drawing title (e.g. 'PLUMBING SECOND FLOOR CONSTRUCTION
    PLAN'). Heuristic: the largest piece of all-caps text on the sheet that
    contains 'PLAN' or 'ELEVATION' or 'SECTION' or 'SCHEDULE' or 'DETAIL'.
    """
    keywords = ("PLAN", "ELEVATION", "SECTION", "SCHEDULE", "DETAIL",
                "DIAGRAM", "NOTES", "LEGEND")
    best = None  # (font_size, text)
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            for span in line.get("spans", []):
                t = span["text"].strip()
                if not t or t != t.upper():
                    continue
                if not any(k in t for k in keywords):
                    continue
                sz = span.get("size", 0)
                if best is None or sz > best[0]:
                    best = (sz, t)
    return best[1] if best else ""


def discipline_from_sheet(sheet_id: str | None) -> str:
    if not sheet_id:
        return "Unknown"
    prefix = sheet_id.split("-")[0]
    # Try longest prefix first (FP before F)
    for p in sorted(DISCIPLINE_MAP, key=len, reverse=True):
        if prefix == p:
            return DISCIPLINE_MAP[p]
    return "Unknown"


def rasterize_pdf(pdf_path: Path, dpi: int = DEFAULT_DPI) -> list[PageRaster]:
    """Load every page in the PDF, rasterize at `dpi`, return PageRaster list."""
    doc = fitz.open(str(pdf_path))
    pages: list[PageRaster] = []
    zoom = dpi / 72.0
    mat = fitz.Matrix(zoom, zoom)
    for idx in range(len(doc)):
        page = doc[idx]
        sheet_id = _extract_sheet_id(page) or f"page-{idx + 1}"
        title = _extract_page_title(page)
        ptype = discipline_from_sheet(sheet_id)
        pix = page.get_pixmap(matrix=mat, alpha=False)
        # PyMuPDF → PIL → numpy grayscale
        img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        gray = np.array(img.convert("L"), dtype=np.uint8)
        pages.append(PageRaster(
            page_index=idx,
            page_id=sheet_id,
            page_name=title,
            page_type=ptype,
            dpi=dpi,
            image=gray,
        ))
    doc.close()
    return pages


def load_reference(ref_path: Path) -> np.ndarray:
    """Load a reference symbol PNG/JPG as a grayscale uint8 array."""
    img = Image.open(ref_path).convert("L")
    return np.array(img, dtype=np.uint8)


def decide_mode(reference: np.ndarray) -> str:
    """Pick 'symbol' vs 'pattern' from the reference crop.

    Heuristic:
      - small + reasonable line density           → 'symbol'
      - large (>=250 px any side) OR very dense   → 'pattern'

    Symbols are isolated icons/callouts (NCC template match).
    Patterns are textures / hatches / shaded regions (translation-tolerant
    tile match — see `pattern.match_pattern_on_page`).
    """
    h, w = reference.shape[:2]
    long_side = max(h, w)
    # "dark fraction" — proportion of inky pixels in the reference
    dark = (reference < 200).sum() / max(1, reference.size)
    if long_side >= 250:
        return "pattern"
    if dark > 0.55:
        return "pattern"
    return "symbol"


# ---------------------------------------------------------------------------
# Template matching
# ---------------------------------------------------------------------------

def _rotate(img: np.ndarray, deg: int) -> np.ndarray:
    """Rotate a grayscale image by 0/90/180/270 with no resampling loss."""
    if deg % 360 == 0:
        return img
    if deg % 360 == 90:
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    if deg % 360 == 180:
        return cv2.rotate(img, cv2.ROTATE_180)
    if deg % 360 == 270:
        return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    # Arbitrary angle: warpAffine with white fill so empty corners don't bias
    # the NCC score downward.
    h, w = img.shape
    M = cv2.getRotationMatrix2D((w / 2, h / 2), deg, 1.0)
    return cv2.warpAffine(img, M, (w, h), borderValue=255)


def _scale(img: np.ndarray, factor: float) -> np.ndarray:
    if abs(factor - 1.0) < 1e-3:
        return img
    h, w = img.shape
    new_w, new_h = max(1, int(round(w * factor))), max(1, int(round(h * factor)))
    return cv2.resize(img, (new_w, new_h),
                      interpolation=cv2.INTER_AREA if factor < 1 else cv2.INTER_LINEAR)


def _nms(boxes: list[tuple[int, int, int, int]],
         scores: list[float],
         iou_thr: float) -> list[int]:
    """Plain numpy NMS. Returns indices of boxes to keep."""
    if not boxes:
        return []
    b = np.array(boxes, dtype=np.float32)
    s = np.array(scores, dtype=np.float32)
    x1 = b[:, 0]
    y1 = b[:, 1]
    x2 = b[:, 0] + b[:, 2]
    y2 = b[:, 1] + b[:, 3]
    areas = b[:, 2] * b[:, 3]
    order = s.argsort()[::-1]

    keep: list[int] = []
    while order.size:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
        order = order[1:][iou <= iou_thr]
    return keep


def match_template_on_page(
    page: PageRaster,
    reference: np.ndarray,
    scales: Iterable[float] = DEFAULT_SCALES,
    rotations: Iterable[int] = DEFAULT_ROTATIONS,
    ncc_threshold: float = DEFAULT_NCC_THRESHOLD,
    nms_iou: float = DEFAULT_NMS_IOU,
    stats: dict | None = None,
) -> list[Match]:
    """Run multi-scale, multi-rotation NCC matching over a single page raster.

    Returns Match objects with bboxes in *page raster pixels* at page.dpi.

    If `stats` is a dict, it is populated with diagnostic counters:
      - stats["per_variant"]   : list of {rotation, scale, threshold, raw_count}
      - stats["raw_total"]     : sum of raw_count
      - stats["post_nms_total"]: number of matches surviving NMS
      - stats["per_rotation"]  : aggregated raw_count by rotation
      - stats["per_scale"]     : aggregated raw_count by scale

    Adaptive threshold: rotated templates score systematically lower because
    surrounding linework doesn't rotate with the template. For
    `rotation != 0`, we drop the NCC threshold by 0.05 (floored at 0.60) to
    give rotated true positives a chance. The Claude Vision verifier in
    `verify.vlm_verify` cleans up any false positives this admits.
    """
    img = page.image
    raw_boxes: list[tuple[int, int, int, int]] = []
    raw_scores: list[float] = []
    raw_scales: list[float] = []
    raw_rotations: list[int] = []
    per_variant: list[dict] = []

    for rot in rotations:
        rot_ref = _rotate(reference, rot)
        # Lower the bar for rotated templates; NCC against axis-aligned
        # surroundings naturally scores lower.
        rot_thr = ncc_threshold if rot % 360 == 0 else max(0.60, ncc_threshold - 0.05)
        for sc in scales:
            tmpl = _scale(rot_ref, sc)
            th, tw = tmpl.shape
            if th >= img.shape[0] or tw >= img.shape[1]:
                per_variant.append({"rotation": int(rot), "scale": float(sc),
                                    "threshold": float(rot_thr),
                                    "raw_count": 0, "skipped": True})
                continue

            res = cv2.matchTemplate(img, tmpl, cv2.TM_CCOEFF_NORMED)
            ys, xs = np.where(res >= rot_thr)
            variant_count = 0
            for y, x in zip(ys, xs):
                raw_boxes.append((int(x), int(y), int(tw), int(th)))
                raw_scores.append(float(res[y, x]))
                raw_scales.append(float(sc))
                raw_rotations.append(int(rot))
                variant_count += 1
            per_variant.append({"rotation": int(rot), "scale": float(sc),
                                "threshold": float(rot_thr),
                                "raw_count": variant_count, "skipped": False})

    keep = _nms(raw_boxes, raw_scores, nms_iou)
    matches: list[Match] = []
    for i in keep:
        matches.append(Match(
            page_index=page.page_index,
            page_id=page.page_id,
            page_name=page.page_name,
            page_type=page.page_type,
            bbox=raw_boxes[i],
            score=raw_scores[i],
            scale=raw_scales[i],
            rotation=raw_rotations[i],
            dpi=page.dpi,
        ))

    if stats is not None:
        per_rot: dict[int, int] = {}
        per_sc: dict[float, int] = {}
        for v in per_variant:
            per_rot[v["rotation"]] = per_rot.get(v["rotation"], 0) + v["raw_count"]
            per_sc[v["scale"]] = per_sc.get(v["scale"], 0) + v["raw_count"]
        stats["per_variant"] = per_variant
        stats["raw_total"] = len(raw_boxes)
        stats["post_nms_total"] = len(matches)
        stats["per_rotation"] = per_rot
        stats["per_scale"] = per_sc

    return matches


def annotate(page: PageRaster, matches: list[Match],
             box_color: tuple[int, int, int] = (0, 200, 0),
             thickness: int = 3) -> np.ndarray:
    """Draw bounding boxes on a *copy* of the page raster, return RGB image."""
    rgb = cv2.cvtColor(page.image, cv2.COLOR_GRAY2BGR)
    for m in matches:
        if m.page_index != page.page_index:
            continue
        x, y, w, h = m.bbox
        cv2.rectangle(rgb, (x, y), (x + w, y + h), box_color, thickness)
        label = f"{m.score:.2f}"
        cv2.putText(rgb, label, (x, max(0, y - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, box_color, 2)
    return rgb
