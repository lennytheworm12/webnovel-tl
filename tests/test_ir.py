"""Tests for webnovel_tl.ir invariants and JSONL round-trip serialization."""

from __future__ import annotations

import pytest

from webnovel_tl.ir import (
    ComparisonDocument,
    ErrorTag,
    GlossaryEntry,
    IRVerificationError,
    SegmentPair,
    SourceLang,
    assert_valid_document,
    dump_jsonl,
    load_jsonl,
    verify_document,
)


def _valid_doc() -> ComparisonDocument:
    return ComparisonDocument(
        case_id="ko_demo-01",
        source_lang=SourceLang.KO,
        genre="murim",
        glossary=(
            GlossaryEntry(
                source="무림맹",
                target="Murim Alliance",
                category="organization",
                notes="Orthodox faction HQ",
            ),
        ),
        prev_summary="The protagonist arrived at the gate.",
        segments=(
            SegmentPair(
                index=0,
                raw="무림맹의 문이 열렸다.",
                mtl="The gate of Martial Forest League opened.",
                candidate="The gates of the Murim Alliance opened.",
                human="The Murim Alliance's gates swung open.",
                notes="Glossary term check",
                error_tags=(ErrorTag.GLOSSARY_CONSISTENCY,),
            ),
            SegmentPair(
                index=1,
                raw="\"어서 오십시오, 소협.\"",
                human="\"Welcome, young hero.\"",
            ),
        ),
    )


def test_jsonl_round_trip_preserves_hangul_and_fields() -> None:
    doc = _valid_doc()
    dumped = dump_jsonl(doc)
    assert dumped.endswith("\n")
    assert "무림맹의 문이 열렸다." in dumped
    reloaded = load_jsonl(dumped)
    assert reloaded == doc


@pytest.mark.parametrize(
    ("name", "doc", "expected_substring"),
    [
        (
            "empty_case_id",
            ComparisonDocument(case_id="", source_lang=SourceLang.KO),
            "case_id",
        ),
        (
            "invalid_case_id_chars",
            ComparisonDocument(case_id="bad/case id", source_lang=SourceLang.KO),
            "case_id",
        ),
        (
            "empty_glossary_source",
            ComparisonDocument(
                case_id="ok",
                source_lang=SourceLang.KO,
                glossary=(GlossaryEntry(source="  ", target="Guild"),),
            ),
            "glossary[0].source",
        ),
        (
            "empty_glossary_target",
            ComparisonDocument(
                case_id="ok",
                source_lang=SourceLang.KO,
                glossary=(GlossaryEntry(source="길드", target=""),),
            ),
            "glossary[0].target",
        ),
        (
            "duplicate_glossary_source",
            ComparisonDocument(
                case_id="ok",
                source_lang=SourceLang.KO,
                glossary=(
                    GlossaryEntry(source="길드", target="Guild"),
                    GlossaryEntry(source="길드", target="Clan"),
                ),
            ),
            "duplicate glossary source",
        ),
        (
            "non_contiguous_segment_index",
            ComparisonDocument(
                case_id="ok",
                source_lang=SourceLang.KO,
                segments=(SegmentPair(index=1, raw="안녕"),),
            ),
            "segments[0].index",
        ),
        (
            "empty_segment_raw",
            ComparisonDocument(
                case_id="ok",
                source_lang=SourceLang.KO,
                segments=(SegmentPair(index=0, raw="   \t"),),
            ),
            "segments[0].raw",
        ),
        (
            "duplicate_error_tags",
            ComparisonDocument(
                case_id="ok",
                source_lang=SourceLang.KO,
                segments=(
                    SegmentPair(
                        index=0,
                        raw="안녕",
                        error_tags=(ErrorTag.PROSE_STIFFNESS, ErrorTag.PROSE_STIFFNESS),
                    ),
                ),
            ),
            "duplicate",
        ),
    ],
)
def test_verify_document_invariants(
    name: str, doc: ComparisonDocument, expected_substring: str
) -> None:
    violations = verify_document(doc)
    assert violations, f"Expected violation for {name}"
    assert any(expected_substring in v for v in violations), violations
    with pytest.raises(IRVerificationError) as exc_info:
        assert_valid_document(doc)
    assert exc_info.value.violations == tuple(violations)


@pytest.mark.parametrize(
    ("name", "bad_jsonl", "expected_msg"),
    [
        ("empty", "   \n\n", "empty"),
        ("malformed_json", "{not-json}\n", "Line 1: malformed JSON"),
        ("non_object", "[]\n", "Line 1: JSONL record must be an object"),
        (
            "wrong_first_type",
            '{"type": "segment", "index": 0, "raw": "hi"}\n',
            "Line 1: expected record type 'meta'",
        ),
        (
            "bad_source_lang",
            '{"type": "meta", "case_id": "a", "source_lang": "jp"}\n',
            "Line 1: invalid source_lang",
        ),
        (
            "wrong_second_type",
            '{"type": "meta", "case_id": "a", "source_lang": "ko"}\n'
            '{"type": "meta", "case_id": "a", "source_lang": "ko"}\n',
            "Line 2: expected record type 'segment'",
        ),
        (
            "bad_error_tag",
            '{"type": "meta", "case_id": "a", "source_lang": "ko"}\n'
            '{"type": "segment", "index": 0, "raw": "안녕", "error_tags": ["unknown"]}\n',
            "Line 2: invalid error_tag",
        ),
        (
            "bool_index_rejected",
            '{"type": "meta", "case_id": "a", "source_lang": "ko"}\n'
            '{"type": "segment", "index": true, "raw": "안녕"}\n',
            "Line 2: field 'index' must be an integer",
        ),
    ],
)
def test_load_jsonl_rejects_malformed_input(
    name: str, bad_jsonl: str, expected_msg: str
) -> None:
    with pytest.raises(ValueError, match=expected_msg):
        load_jsonl(bad_jsonl)
