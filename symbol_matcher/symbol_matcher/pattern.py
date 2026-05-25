"""Bonus: pattern / hatch / shading matching.

The spec's Extension/Bonus Scope:

  "Build a related flow for detecting non-symbol visual patterns,
   markings, or shaded regions that our team currently has to identify
   manually. Examples include:
     - Reflected Ceiling Plan shading or hatch patterns
     - Wall type patterns, such as CMU vs. metal framed partitions
     - Other repeated visual markings that are not clean, isolated symbols
   The goal of this extension would be to let users identify a visual
   condition once, then detect similar conditions across relevant pages
   in the same way as symbol matching."

Why this needs a different pipeline:
  - The reference is a *patch* of a repeating texture, not a single
    isolated symbol.
  - A user-drawn hatch box won't align pixel-perfectly with the same
    hatch elsewhere — NCC's tiny translational sensitivity destroys
    the score even on identical textures.
  - We care about REGIONS (polygons), not point bounding-boxes.

Approach (kept deliberately simple for the demo):
  1. Tile the searched page into overlapping windows the size of the
     reference patch.
  2. For each window, compare to the reference using a translation-
     tolerant similarity:
       - Default: per-tile gray-histogram chi-square distance (cheap,
         robust to small offsets)
       - Optional: LBP-histogram similarity for textured patterns (more
         discriminating, slightly heavier)
  3. Threshold the score map and run connected-component analysis to
     merge adjacent positive tiles into polygon regions.
  4. Return regions as bounding boxes (degenerate polygons in the demo;
     the schema is the same so the UI doesn't care).

The result format is the same `Match` dataclass we use for symbols, so
the UI / DB-sim code doesn't branch.
"""
from __future__ import annotations

import dataclasses
from typing import Iterable

import cv2
import numpy as np

from .matcher import Match, PageRaster


DEFAULT_PATTERN_THRESHOLD = 0.75   # similarity in [0, 1]; 1 = identical
DEFAULT_STRIDE_RATIO = 0.5         # window stride as a fraction of window size


def _gray_hist(img: np.ndarray, bins: int = 16) -> np.ndarray:
    h, _ = np.histogram(img, bins=bins, range=(0, 255))
    h = h.astype(np.float32)
    return h / (h.sum() + 1e-8)


def _hist_similarity(h1: np.ndarray, h2: np.ndarray) -> float:
    """1 - chi-square distance, clipped to [0, 1]."""
    chi = 0.5 * np.sum(((h1 - h2) ** 2) / (h1 + h2 + 1e-8))
    return float(max(0.0, 1.0 - chi))


def match_pattern_on_page(
    page: PageRaster,
    reference: np.ndarray,
    threshold: float = DEFAULT_PATTERN_THRESHOLD,
    stride_ratio: float = DEFAULT_STRIDE_RATIO,
) -> list[Match]:
    """Sliding-window pattern match. Returns Match objects for the
    detected regions (after connected-component merging)."""
    img = page.image
    h_ref, w_ref = reference.shape
    if h_ref < 4 or w_ref < 4:
        return []

    ref_hist = _gray_hist(reference)
    stride_x = max(1, int(w_ref * stride_ratio))
    stride_y = max(1, int(h_ref * stride_ratio))

    # Score grid: cells of stride x stride, with score for each tile.
    grid_w = (img.shape[1] - w_ref) // stride_x + 1
    grid_h = (img.shape[0] - h_ref) // stride_y + 1
    score_map = np.zeros((grid_h, grid_w), dtype=np.float32)

    for gy in range(grid_h):
        y = gy * stride_y
        for gx in range(grid_w):
            x = gx * stride_x
            tile = img[y:y + h_ref, x:x + w_ref]
            score_map[gy, gx] = _hist_similarity(_gray_hist(tile), ref_hist)

    # Binarize, then run connected components on the score grid.
    binary = (score_map >= threshold).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)

    matches: list[Match] = []
    for label in range(1, num_labels):
        gx, gy, gw, gh, area = stats[label]
        if area < 1:
            continue
        # Convert grid cell range back to pixel coords on the page.
        px0 = gx * stride_x
        py0 = gy * stride_y
        px1 = (gx + gw) * stride_x + w_ref
        py1 = (gy + gh) * stride_y + h_ref
        px1 = min(px1, img.shape[1])
        py1 = min(py1, img.shape[0])
        # Average score across the component cells as the match score.
        cell_mask = labels[gy:gy + gh, gx:gx + gw] == label
        comp_score = float(score_map[gy:gy + gh, gx:gx + gw][cell_mask].mean())
        matches.append(Match(
            page_index=page.page_index,
            page_id=page.page_id,
            page_name=page.page_name,
            page_type=page.page_type,
            bbox=(int(px0), int(py0), int(px1 - px0), int(py1 - py0)),
            score=comp_score,
            scale=1.0,
            rotation=0,
            dpi=page.dpi,
        ))
    # Sort biggest first
    matches.sort(key=lambda m: -m.bbox[2] * m.bbox[3])
    return matches
