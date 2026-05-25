"""Smoke tests against the bundled example PDF.

These exist so a reviewer can `pytest -q` and see the whole pipeline run
end-to-end on the fixture. Not a thorough test suite — just enough to catch
regressions in the obvious shape of the output.
"""
from pathlib import Path

import pytest

from symbol_matcher.matcher import (
    load_reference,
    match_template_on_page,
    rasterize_pdf,
)
from symbol_matcher.page_selector import (
    ScopeRequest,
    plan_family,
    select_pages,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
PDF = REPO_ROOT / "17180_-_FULL_100_CD_SET_-_With_ADDEND.pdf"
REF = Path(__file__).resolve().parents[1] / "examples" / "reference_P1.png"


@pytest.fixture(scope="module")
def pages():
    assert PDF.exists(), f"fixture PDF missing: {PDF}"
    # The bundled reference_P1.png was clipped at 300 DPI, so tests must
    # rasterize at the same DPI for the template size to line up.
    return rasterize_pdf(PDF, dpi=300)


def test_metadata_extraction(pages):
    ids = {p.page_id for p in pages}
    assert ids == {"P-120", "P-121", "P-130"}
    assert all(p.page_type == "Plumbing" for p in pages)
    assert "PLUMBING" in pages[0].page_name


def test_plan_family_normalization():
    assert (plan_family("PLUMBING SECOND FLOOR CONSTRUCTION PLAN")
            == plan_family("PLUMBING THIRD FLOOR CONSTRUCTION PLAN"))
    assert (plan_family("PLUMBING SECOND FLOOR CONSTRUCTION PLAN")
            != plan_family(
                "PLUMBING SECOND FLOOR CONSTRUCTION PLAN ABOVE CEILING "
                "WASTE & VENT PIPING"))


def test_scope_filters(pages):
    sel1 = select_pages(pages, ScopeRequest("P-120", "this-page-only"))
    assert [p.page_id for p in sel1] == ["P-120"]

    sel2 = select_pages(pages, ScopeRequest("P-120", "same-plan-type"))
    assert {p.page_id for p in sel2} == {"P-120", "P-130"}

    sel3 = select_pages(pages, ScopeRequest("P-120", "same-page-type"))
    assert {p.page_id for p in sel3} == {"P-120", "P-121", "P-130"}


def test_match_finds_p1_callouts(pages):
    assert REF.exists(), f"reference PNG missing: {REF}"
    ref = load_reference(REF)
    p120 = next(p for p in pages if p.page_id == "P-120")
    # Use the *default* threshold (0.85) — at this band, the matcher finds
    # ~15 clean P1 hex callouts on P-120 (legend reference + ~14 in floor plan).
    matches = match_template_on_page(
        p120, ref, scales=(1.0,), rotations=(0,),
    )
    assert 8 <= len(matches) <= 30, (
        f"expected 8-30 P1 callouts on P-120 at default threshold, got {len(matches)}"
    )
    # The highest-scoring match should be ~1.0 (the reference itself in the legend).
    assert max(m.score for m in matches) > 0.95


def test_match_bbox_size_matches_reference(pages):
    ref = load_reference(REF)
    p120 = next(p for p in pages if p.page_id == "P-120")
    matches = match_template_on_page(
        p120, ref, scales=(1.0,), rotations=(0,), ncc_threshold=0.75,
    )
    rh, rw = ref.shape
    for m in matches:
        _, _, w, h = m.bbox
        assert w == rw and h == rh
