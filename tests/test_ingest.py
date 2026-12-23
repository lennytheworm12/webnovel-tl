"""Tests for webnovel_tl.ingest paragraph splitting, glossary parsing, and case loading."""

from __future__ import annotations

from pathlib import Path

import pytest

from webnovel_tl.ingest import (
    SplitMode,
    build_document_from_texts,
    load_case_dir,
    parse_glossary_json,
    split_paragraphs,
)
from webnovel_tl.ir import SourceLang


@pytest.mark.parametrize(
    ("mode", "text", "expected"),
    [
        (
            SplitMode.LINE,
            "  첫 번째 줄 \r\n\r\n  두 번째 줄\r세 번째 줄  \n",
            ["첫 번째 줄", "두 번째 줄", "세 번째 줄"],
        ),
        (
            SplitMode.BLANK_LINE,
            "첫 문장.\n이어지는 문장.\n\n  \n두 번째 문단.\r\n\r\n",
            ["첫 문장. 이어지는 문장.", "두 번째 문단."],
        ),
        (SplitMode.LINE, "\n  \r\n", []),
        (SplitMode.BLANK_LINE, "   \n\n  ", []),
    ],
)
def test_split_paragraphs(mode: SplitMode, text: str, expected: list[str]) -> None:
    assert split_paragraphs(text, mode=mode) == expected


def test_parse_glossary_json_valid_and_invalid() -> None:
    entries = parse_glossary_json(
        '[{"source": " 마법탑 ", "target": " Magic Tower ", "category": "place"}]'
    )
    assert len(entries) == 1
    assert entries[0].source == "마법탑"
    assert entries[0].target == "Magic Tower"
    assert entries[0].category == "place"

    with pytest.raises(ValueError, match="top-level array"):
        parse_glossary_json('{"source": "a", "target": "b"}')

    with pytest.raises(ValueError, match="requires non-empty string 'target'"):
        parse_glossary_json('[{"source": "마법탑", "target": "  "}]')


def test_build_document_from_texts_reports_line_mismatch_warnings() -> None:
    doc, warnings = build_document_from_texts(
        case_id="mismatch_case",
        source_lang=SourceLang.KO,
        raw_text="줄 하나\n줄 둘\n줄 셋\n",
        mtl_text="Line one\nLine two\n",
        human_text="First.\nSecond.\nThird.\nExtra.\n",
    )
    assert len(doc.segments) == 3
    assert doc.segments[2].mtl is None
    assert doc.segments[2].human == "Third."
    assert len(warnings) == 2
    assert "mtl line count (2) differs from raw line count (3)" in warnings[0]
    assert "human line count (4) differs from raw line count (3)" in warnings[1]


def test_build_document_rejects_empty_raw() -> None:
    with pytest.raises(ValueError, match="zero non-empty segments"):
        build_document_from_texts("empty", SourceLang.KO, "  \n\n ")


def test_load_case_dir_handles_utf8_bom_and_optional_files(tmp_path: Path) -> None:
    case_dir = tmp_path / "sample_01"
    case_dir.mkdir()
    (case_dir / "raw.txt").write_text("\ufeff흑철 길드에 들어갔다.\n문제가 생겼다.\n", encoding="utf-8")
    (case_dir / "mtl.txt").write_text("Entered the Iron Guild.\nTrouble happened.\n", encoding="utf-8")
    (case_dir / "human.txt").write_text(
        "He stepped into the Black Iron Guild.\nTrouble had begun.\n", encoding="utf-8"
    )
    (case_dir / "summary.txt").write_text("Arrived in town.", encoding="utf-8")
    (case_dir / "glossary.json").write_text(
        '[{"source": "흑철 길드", "target": "Black Iron Guild"}]', encoding="utf-8"
    )

    doc, warnings = load_case_dir(case_dir, genre="action")
    assert warnings == []
    assert doc.case_id == "sample_01"
    assert doc.genre == "action"
    assert doc.prev_summary == "Arrived in town."
    assert len(doc.segments) == 2
    assert doc.segments[0].raw == "흑철 길드에 들어갔다."
    assert doc.segments[0].candidate is None


def test_load_case_dir_missing_raw_raises(tmp_path: Path) -> None:
    case_dir = tmp_path / "missing_raw"
    case_dir.mkdir()
    with pytest.raises(FileNotFoundError, match="raw.txt"):
        load_case_dir(case_dir)
