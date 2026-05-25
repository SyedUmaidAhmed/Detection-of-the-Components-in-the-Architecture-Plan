"""Verification stages — run *after* the NCC scan to drop false positives.

Two verifiers, both opt-in:

  - ocr_verify   : Tesseract reads the text inside each candidate, compares
                   to the text read from the reference. Drops mismatches.
                   Free, fast (~10 ms / candidate), perfect for text-bearing
                   callouts (P1 vs P2 problem). No-op if reference has no
                   detected text (returns all matches).

  - vlm_verify   : Claude Vision sees [ref, candidate] and answers
                   "yes/no — same symbol?". Slow (~2-5 s / candidate)
                   and costs ~$0.005-0.01 per call. The escape hatch when
                   OCR doesn't apply (fixtures, valves, hatches) and tight
                   NCC isn't enough.

Both write their score back to `match.embed_score` (we reuse that field
to keep the schema simple — the source of the score is implicit from the
verifier you ran).
"""
from __future__ import annotations

import base64
import io
import re
from dataclasses import dataclass

import numpy as np
from PIL import Image

from .matcher import Match, PageRaster


# ---------------------------------------------------------------------------
# OCR verifier
# ---------------------------------------------------------------------------

# Tesseract config tuned for tiny CAD callouts:
#   PSM 8       = treat as a single word
#   whitelist   = uppercase A-Z + digits only (lowercase and punctuation
#                 cause misreads on the hex outline)
_TESSERACT_CONFIG = (
    "--psm 8 -c tessedit_char_whitelist="
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
)


def _read_text(crop: np.ndarray) -> str:
    """OCR a small crop. Returns uppercase letters+digits with no whitespace.
    Empty string if Tesseract finds nothing legible."""
    import pytesseract
    # 4x upscale via Lanczos — Tesseract is much better on bigger inputs.
    pil = Image.fromarray(crop)
    pil = pil.resize((pil.width * 4, pil.height * 4), Image.LANCZOS)
    txt = pytesseract.image_to_string(pil, config=_TESSERACT_CONFIG)
    return re.sub(r"[^A-Z0-9]", "", txt.upper().strip())


def ocr_verify(
    reference: np.ndarray,
    pages_by_idx: dict[int, PageRaster],
    matches: list[Match],
) -> list[Match]:
    """Drop matches whose OCR text doesn't equal the reference's OCR text.

    If the reference itself has no detected text, this is a no-op — we
    can't filter by text we can't read, so we return all matches unchanged.
    """
    ref_text = _read_text(reference)
    if not ref_text:
        # No text in the reference — OCR can't help. Pass through.
        for m in matches:
            m.embed_score = None
        return matches

    out: list[Match] = []
    for m in matches:
        x, y, w, h = m.bbox
        crop = pages_by_idx[m.page_index].image[y:y + h, x:x + w]
        cand_text = _read_text(crop)
        m_copy = Match(**m.__dict__)
        # Store the OCR-text agreement as a 1.0 / 0.0 score on embed_score
        # (this is the verifier's contribution; the field name is generic).
        m_copy.embed_score = 1.0 if cand_text == ref_text else 0.0
        if cand_text == ref_text:
            out.append(m_copy)
    return out


# ---------------------------------------------------------------------------
# Claude Vision verifier
# ---------------------------------------------------------------------------

_CLAUDE_PROMPT = (
    "I'm building a symbol-matching system for construction drawings.\n"
    "Image 1 is the REFERENCE symbol the user drew a box around.\n"
    "Image 2 is a CANDIDATE region from another part of the drawing.\n\n"
    "Are these the SAME symbol — i.e. does the candidate region contain "
    "the same logical drawing symbol as the reference (allowing for minor "
    "rendering differences but NOT a different label or different symbol "
    "class)?\n\n"
    "Answer with exactly one word on the first line: YES or NO."
)


def _png_b64(arr: np.ndarray, max_dim: int = 512) -> str:
    """Return a base64-encoded PNG from a grayscale numpy array.

    Resizes so the long side is at most `max_dim` (aspect ratio preserved)
    before encoding. This keeps payloads well under Claude's 5 MB image
    limit — a native-DPI page crop can easily encode to 7+ MB otherwise.
    512 px is plenty of resolution for "is this the same symbol?" calls
    and for distinguishing hex digits like P1 vs P2.
    """
    pil = Image.fromarray(arr)
    if pil.mode != "RGB":
        pil = pil.convert("RGB")
    w, h = pil.size
    if max(w, h) > max_dim:
        if w >= h:
            new_size = (max_dim, max(1, round(h * max_dim / w)))
        else:
            new_size = (max(1, round(w * max_dim / h)), max_dim)
        pil = pil.resize(new_size, Image.LANCZOS)
    buf = io.BytesIO()
    pil.save(buf, format="PNG")
    return base64.standard_b64encode(buf.getvalue()).decode("ascii")


def vlm_verify(
    reference: np.ndarray,
    pages_by_idx: dict[int, PageRaster],
    matches: list[Match],
    model: str = "claude-haiku-4-5-20251001",
    progress_cb=None,
) -> list[Match]:
    """Verify each match with Claude Vision. Drops candidates the model
    judges to be a different symbol.

    Requires ANTHROPIC_API_KEY in env. Lazy-imports anthropic so the rest
    of the pipeline runs without it.
    """
    try:
        import anthropic
    except ImportError as e:
        raise RuntimeError(
            f"VLM verify needs the anthropic package: {e}. "
            "Install with: pip install anthropic"
        )

    # Pick up ANTHROPIC_API_KEY from .env if present (project root or CWD).
    try:
        from dotenv import load_dotenv
        load_dotenv()
        load_dotenv(dotenv_path="../.env")
    except ImportError:
        pass

    import os
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise RuntimeError(
            "ANTHROPIC_API_KEY is not set. Put it in your shell rc or in a "
            ".env file at the project root (CV_Stan/.env)."
        )

    client = anthropic.Anthropic()  # picks up ANTHROPIC_API_KEY
    ref_b64 = _png_b64(reference)
    out: list[Match] = []

    for i, m in enumerate(matches):
        if progress_cb is not None:
            progress_cb(i, len(matches))
        x, y, w, h = m.bbox
        crop = pages_by_idx[m.page_index].image[y:y + h, x:x + w]
        cand_b64 = _png_b64(crop)
        resp = client.messages.create(
            model=model,
            max_tokens=12,
            messages=[{
                "role": "user",
                "content": [
                    {"type": "text", "text": "Image 1 (REFERENCE):"},
                    {"type": "image", "source": {
                        "type": "base64",
                        "media_type": "image/png",
                        "data": ref_b64,
                    }},
                    {"type": "text", "text": "Image 2 (CANDIDATE):"},
                    {"type": "image", "source": {
                        "type": "base64",
                        "media_type": "image/png",
                        "data": cand_b64,
                    }},
                    {"type": "text", "text": _CLAUDE_PROMPT},
                ],
            }],
        )
        verdict_raw = resp.content[0].text.strip().upper().split()[0] if resp.content else "NO"
        is_match = verdict_raw.startswith("YES")

        m_copy = Match(**m.__dict__)
        m_copy.embed_score = 1.0 if is_match else 0.0
        if is_match:
            out.append(m_copy)
    return out
