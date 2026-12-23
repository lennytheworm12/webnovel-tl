"""Tests for webnovel_tl.compare metrics, glossary checks, and Markdown reporting."""

from __future__ import annotations

from pathlib import Path

from webnovel_tl.compare import (
    check_glossary_adherence,
    compute_metrics,
    render_markdown_report,
)
from webnovel_tl.ir import (
    ComparisonDocument,
    ErrorTag,
    GlossaryEntry,
    SegmentPair,
    SourceLang,
    load_jsonl,
)


def _sample_doc() -> ComparisonDocument:
    return ComparisonDocument(
        case_id="compare_case",
        source_lang=SourceLang.KO,
        genre="fantasy",
        glossary=(
            GlossaryEntry(source="상태창", target="Status Window", category="system"),
            GlossaryEntry(source="각성자", target="Awakener", category="term"),
        ),
        prev_summary="Previous scene summary.",
        segments=(
            SegmentPair(
                index=0,
                raw="각성자가 상태창을 열었다.",
                mtl="The awakened person opened the status window.",
                candidate="The awakener opened the Status Window.",
                human="The Awakener pulled up his Status Window.",
                error_tags=(ErrorTag.GLOSSARY_CONSISTENCY,),
                notes="MTL missed Awakener.",
            ),
            SegmentPair(
                index=1,
                raw="아무 일도 없었다.",
                mtl="Nothing happened.",
                human="Nothing happened at all.",
            ),
        ),
    )


def test_check_glossary_adherence_and_case_insensitivity() -> None:
    doc = _sample_doc()
    mtl_res = check_glossary_adherence(doc, "mtl")
    assert mtl_res.total_hits == 2
    assert mtl_res.matched_hits == 1
    assert mtl_res.adherence_rate == 0.5
    assert len(mtl_res.missed) == 1
    assert mtl_res.missed[0].source == "각성자"
    assert mtl_res.missed[0].expected_target == "Awakener"

    cand_res = check_glossary_adherence(doc, "candidate")
    assert cand_res.total_hits == 2
    assert cand_res.matched_hits == 2
    assert cand_res.adherence_rate == 1.0
    assert cand_res.missed == ()


def test_check_glossary_adherence_empty_track() -> None:
    doc = ComparisonDocument(
        case_id="no_cand",
        source_lang=SourceLang.KO,
        glossary=(GlossaryEntry(source="상태창", target="Status Window"),),
        segments=(SegmentPair(index=0, raw="상태창", mtl="Status Window"),),
    )
    res = check_glossary_adherence(doc, "candidate")
    assert res.total_hits == 0
    assert res.matched_hits == 0
    assert res.adherence_rate is None


def test_compute_metrics_and_render_report() -> None:
    doc = _sample_doc()
    metrics = compute_metrics(doc)
    assert metrics.segment_count == 2
    assert metrics.mtl.present_count == 2
    assert metrics.candidate.present_count == 1
    assert metrics.human.present_count == 2
    assert metrics.error_tag_counts == {"glossary_consistency": 1}

    full_md = render_markdown_report(doc)
    assert "# Comparison Report: `compare_case`" in full_md
    assert "### Missed Glossary Terms" in full_md
    assert "`각성자` expected `Awakener`" in full_md
    assert "### Segment 0" in full_md
    assert "### Segment 1" in full_md

    truncated_md = render_markdown_report(doc, max_segments=1)
    assert "### Segment 0" in truncated_md
    assert "### Segment 1" not in truncated_md
    assert "1 additional segment(s) omitted" in truncated_md


def test_synthetic_demo_example_is_valid_and_renders() -> None:
    demo_path = Path(__file__).resolve().parents[1] / "examples" / "synthetic_ko_demo.jsonl"
    doc = load_jsonl(demo_path.read_text(encoding="utf-8"))
    assert doc.case_id == "synthetic_ko_demo"
    assert len(doc.segments) == 3
    report = render_markdown_report(doc)
    assert "Black Iron Guild" in report
    assert "Missed Glossary Terms" in report
