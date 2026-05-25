"""Optional DINOv2 embedding re-ranker.

This is the *second* stage of a two-stage retrieval pipeline:

  stage 1 (matcher.py)   →  cheap, exhaustive NCC template scan          → many candidates
  stage 2 (this file)    →  expensive, accurate semantic embedding cmp   → filter candidates

We embed the reference symbol once, embed every candidate crop, and drop any
whose cosine similarity falls below `embed_threshold`. This catches the
classic NCC failure mode where two visually-different things (a hex with
"P1" inside, a similarly-sized box of text) happen to score well on
intensity correlation but look nothing alike semantically.

Imports torch lazily so the rest of the CLI runs fine on a machine with no
GPU and no torch installed.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Iterable

import numpy as np

from .matcher import Match, PageRaster


def _check_torch_available() -> tuple[bool, str]:
    try:
        import torch  # noqa: F401
        return True, ""
    except ImportError as e:
        return False, str(e)


@lru_cache(maxsize=1)
def _load_dinov2():
    """Load DINOv2 ViT-S/14 via torch.hub. Cached so multiple calls = 1 load."""
    import torch
    # facebookresearch/dinov2 ships the model code + weights via torch.hub.
    # Models: dinov2_vits14 (21M params, 384-dim) — small, fast, good for sims.
    model = torch.hub.load(
        "facebookresearch/dinov2", "dinov2_vits14", trust_repo=True, verbose=False
    )
    model.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    return model, device


def _preprocess(crop_gray: np.ndarray, target: int = 98):
    """DINOv2 wants 3-channel float tensors with ImageNet normalization,
    sized to a multiple of the patch size (14)."""
    import torch
    import torch.nn.functional as F
    # Pad to square so the symbol isn't deformed, then resize.
    h, w = crop_gray.shape
    side = max(h, w)
    pad_h = (side - h) // 2
    pad_w = (side - w) // 2
    sq = np.pad(crop_gray, ((pad_h, side - h - pad_h), (pad_w, side - w - pad_w)),
                constant_values=255)
    # Repeat grayscale across 3 channels.
    rgb = np.stack([sq] * 3, axis=0).astype(np.float32) / 255.0
    t = torch.from_numpy(rgb).unsqueeze(0)  # [1, 3, H, W]
    t = F.interpolate(t, size=(target, target), mode="bilinear", align_corners=False)
    # ImageNet mean/std.
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    return (t - mean) / std


def _embed(images: list[np.ndarray]) -> np.ndarray:
    """Return an [N, 384] numpy array of L2-normalized embeddings."""
    import torch
    model, device = _load_dinov2()
    batch = torch.cat([_preprocess(im) for im in images], dim=0).to(device)
    with torch.no_grad():
        feats = model(batch)            # [N, 384]
    feats = feats / feats.norm(dim=1, keepdim=True).clamp_min(1e-8)
    return feats.cpu().numpy()


def rerank(
    reference: np.ndarray,
    pages_by_idx: dict[int, PageRaster],
    matches: list[Match],
    embed_threshold: float = 0.85,
) -> list[Match]:
    """Filter `matches` whose DINOv2 cosine sim to `reference` is < threshold.

    Sets `match.embed_score` on every surviving match for transparency.
    Returns a new list — does not mutate input.
    """
    ok, err = _check_torch_available()
    if not ok:
        raise RuntimeError(
            f"--rerank requires torch but it's not installed ({err}). "
            "Install with: pip install torch"
        )
    if not matches:
        return []

    # Embed reference + every candidate crop in one batched call.
    crops = [reference]
    for m in matches:
        x, y, w, h = m.bbox
        page = pages_by_idx[m.page_index]
        crops.append(page.image[y:y + h, x:x + w])
    embs = _embed(crops)
    ref_emb = embs[0]
    cand_embs = embs[1:]
    sims = cand_embs @ ref_emb  # already L2-normalized → dot = cosine sim

    out: list[Match] = []
    for m, s in zip(matches, sims):
        m_copy = Match(**{**m.__dict__})
        m_copy.embed_score = float(s)
        if s >= embed_threshold:
            out.append(m_copy)
    return out
