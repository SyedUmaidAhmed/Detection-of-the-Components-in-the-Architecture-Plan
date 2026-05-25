"""Command-line entrypoint for the symbol matcher.

Usage:
  python -m symbol_matcher.cli \\
      --pdf path/to/drawings.pdf \\
      --ref path/to/reference_symbol.png \\
      --anchor P-120 \\
      --scope same-page-type \\
      --out out/

`--ref` is a pre-clipped PNG of the symbol the user drew a box around. In a
real product this comes straight from the UI (crop the user-drawn rect out
of the rendered page). The PNG path keeps the demo self-contained.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

from .matcher import (
    DEFAULT_DPI,
    DEFAULT_NCC_THRESHOLD,
    DEFAULT_NMS_IOU,
    DEFAULT_ROTATIONS,
    DEFAULT_SCALES,
    annotate,
    load_reference,
    match_template_on_page,
    rasterize_pdf,
)
from .page_selector import VALID_SCOPES, ScopeRequest, select_pages


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Find every instance of a reference symbol across a "
                    "construction-drawing PDF.",
    )
    p.add_argument("--pdf", required=True, type=Path,
                   help="Path to the multi-page drawing PDF.")
    p.add_argument("--ref", required=True, type=Path,
                   help="Path to a PNG of the reference symbol (pre-clipped).")
    p.add_argument("--anchor", required=True,
                   help="Sheet ID of the page the user drew the box on, "
                        "e.g. 'P-120'.")
    p.add_argument("--scope", default="same-page-type", choices=VALID_SCOPES,
                   help="Which pages to search (default: %(default)s).")
    p.add_argument("--out", type=Path, default=Path("examples/output"),
                   help="Where to write JSON + annotated PNGs.")
    p.add_argument("--dpi", type=int, default=DEFAULT_DPI,
                   help="Rasterization DPI (default: %(default)s).")
    p.add_argument("--ncc-threshold", type=float, default=DEFAULT_NCC_THRESHOLD,
                   help="Min normalized-cross-corr to count as a match "
                        "(default: %(default)s, high recall).")
    p.add_argument("--nms-iou", type=float, default=DEFAULT_NMS_IOU,
                   help="IoU threshold for non-max suppression.")
    p.add_argument("--scales", type=float, nargs="+", default=list(DEFAULT_SCALES),
                   help="Scale factors to try (default: %(default)s).")
    p.add_argument("--rotations", type=int, nargs="+", default=list(DEFAULT_ROTATIONS),
                   help="Rotations in degrees to try (default: %(default)s).")
    p.add_argument("--rerank", action="store_true",
                   help="Re-rank matches with DINOv2 cosine similarity "
                        "(requires torch).")
    p.add_argument("--embed-threshold", type=float, default=0.85,
                   help="Min cosine sim for --rerank survival (default: %(default)s).")
    p.add_argument("--no-annotate", action="store_true",
                   help="Skip writing annotated PNGs (JSON only).")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if not args.pdf.exists():
        print(f"ERROR: PDF not found: {args.pdf}", file=sys.stderr)
        return 2
    if not args.ref.exists():
        print(f"ERROR: reference PNG not found: {args.ref}", file=sys.stderr)
        return 2

    args.out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    print(f"[1/4] rasterizing {args.pdf.name} @ {args.dpi} DPI ...")
    pages = rasterize_pdf(args.pdf, dpi=args.dpi)
    print(f"      → {len(pages)} pages loaded "
          f"(IDs: {', '.join(p.page_id for p in pages)})")

    print(f"[2/4] scope={args.scope!r} anchored at {args.anchor!r} ...")
    selected = select_pages(pages, ScopeRequest(anchor_page_id=args.anchor,
                                                scope=args.scope))
    print(f"      → searching {len(selected)} of {len(pages)} pages "
          f"({', '.join(p.page_id for p in selected)})")

    print(f"[3/4] loading reference symbol from {args.ref.name} ...")
    reference = load_reference(args.ref)
    print(f"      → {reference.shape[1]}x{reference.shape[0]} (W x H) pixels")

    print(f"[4/4] matching "
          f"(scales={args.scales}, rotations={args.rotations}, "
          f"ncc>={args.ncc_threshold}) ...")
    all_matches = []
    for p in selected:
        ms = match_template_on_page(
            p, reference,
            scales=args.scales, rotations=args.rotations,
            ncc_threshold=args.ncc_threshold, nms_iou=args.nms_iou,
        )
        print(f"      • {p.page_id}: {len(ms)} candidates")
        all_matches.extend(ms)

    if args.rerank and all_matches:
        from .embed import rerank
        before = len(all_matches)
        print(f"[+]  DINOv2 re-ranking (threshold cosine>={args.embed_threshold}) ...")
        pages_by_idx = {p.page_index: p for p in selected}
        all_matches = rerank(reference, pages_by_idx, all_matches,
                             embed_threshold=args.embed_threshold)
        print(f"      → kept {len(all_matches)} / {before}")

    # Write JSON
    json_path = args.out / "matches.json"
    json_path.write_text(json.dumps({
        "pdf": str(args.pdf),
        "anchor_page_id": args.anchor,
        "scope": args.scope,
        "reference": str(args.ref),
        "dpi": args.dpi,
        "ncc_threshold": args.ncc_threshold,
        "rerank": args.rerank,
        "embed_threshold": args.embed_threshold if args.rerank else None,
        "matches": [m.to_dict() for m in all_matches],
    }, indent=2))
    print(f"\n→ wrote {len(all_matches)} matches to {json_path}")

    # Write annotated PNGs (one per page that had matches).
    if not args.no_annotate:
        page_matches: dict[int, list] = {}
        for m in all_matches:
            page_matches.setdefault(m.page_index, []).append(m)
        for idx, ms in page_matches.items():
            page = next(p for p in selected if p.page_index == idx)
            img = annotate(page, ms)
            out_png = args.out / f"{page.page_id}_annotated.png"
            # Downscale to <=2400px on long side so the PNG stays viewable.
            pil = Image.fromarray(img)
            pil.thumbnail((2400, 2400))
            pil.save(out_png)
            print(f"  • {page.page_id}: {len(ms)} matches → {out_png.name}")

    print(f"\n done in {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
