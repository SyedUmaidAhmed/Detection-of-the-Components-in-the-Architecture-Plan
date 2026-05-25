"""Page-scope filter.

Implements the three scopes from the spec:

  1. this-page-only            → just the page the user drew the box on
  2. same-plan-type            → "All pages with similar page name / plan type"
                                  e.g. First Floor Power Plan ↔ Second Floor
                                  Power Plan ↔ Basement Power Plan
  3. same-page-type            → All pages with the same discipline,
                                  e.g. every Plumbing page

Inputs come straight from `matcher.PageRaster` (page_id like 'P-120',
page_name like 'PLUMBING SECOND FLOOR CONSTRUCTION PLAN', page_type like
'Plumbing'). No magic: a regex + a small normalizer is enough at this scale.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

from .matcher import PageRaster


# A "plan family" name is the title with the floor-specific words stripped out.
# e.g. "PLUMBING SECOND FLOOR CONSTRUCTION PLAN" → "PLUMBING * CONSTRUCTION PLAN"
# That way Second/Third/Basement/First all collapse into the same family.
FLOOR_WORDS = re.compile(
    r"\b(BASEMENT|GROUND|FIRST|SECOND|THIRD|FOURTH|FIFTH|SIXTH|SEVENTH|EIGHTH|"
    r"NINTH|TENTH|MEZZANINE|ROOF|PENTHOUSE|LOWER|UPPER|MAIN)\s+(FLOOR\s+)?",
    re.IGNORECASE,
)
EXTRA_WHITESPACE = re.compile(r"\s+")


def plan_family(page_name: str) -> str:
    """Strip floor-specific words → return a normalized family key.

    >>> plan_family('PLUMBING SECOND FLOOR CONSTRUCTION PLAN')
    'PLUMBING CONSTRUCTION PLAN'
    >>> plan_family('PLUMBING THIRD FLOOR CONSTRUCTION PLAN')
    'PLUMBING CONSTRUCTION PLAN'
    """
    if not page_name:
        return ""
    s = FLOOR_WORDS.sub("", page_name)
    return EXTRA_WHITESPACE.sub(" ", s).strip().upper()


@dataclass
class ScopeRequest:
    """The user-drawn anchor plus the scope they picked."""
    anchor_page_id: str          # 'P-120' — the page they drew the box on
    scope: str                   # one of: this-page-only, same-plan-type, same-page-type


VALID_SCOPES = ("this-page-only", "same-plan-type", "same-page-type")


def select_pages(pages: Iterable[PageRaster], req: ScopeRequest) -> list[PageRaster]:
    """Return only the pages that fall inside the requested scope."""
    if req.scope not in VALID_SCOPES:
        raise ValueError(f"Unknown scope {req.scope!r}; expected one of {VALID_SCOPES}")

    pages = list(pages)
    anchor = next((p for p in pages if p.page_id == req.anchor_page_id), None)
    if anchor is None:
        raise ValueError(f"Anchor page {req.anchor_page_id!r} not found in PDF")

    if req.scope == "this-page-only":
        return [anchor]

    if req.scope == "same-page-type":
        return [p for p in pages if p.page_type == anchor.page_type]

    # same-plan-type — both the plan family AND the discipline must match.
    # (Without the discipline check, a "Mechanical Second Floor Plan" would
    # collide with a "Plumbing Second Floor Plan" because both reduce to
    # "* CONSTRUCTION PLAN" once you strip the discipline word — but they
    # *don't* in our case because the discipline is at the front. Belt and
    # braces though.)
    target_family = plan_family(anchor.page_name)
    return [
        p for p in pages
        if p.page_type == anchor.page_type and plan_family(p.page_name) == target_family
    ]
