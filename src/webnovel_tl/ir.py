"""Intermediate representation and invariant verification for comparison cases."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from enum import Enum
from typing import Any

_CASE_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")


class SourceLang(str, Enum):
    """Supported source languages for webnovel translation."""

    KO = "ko"
    ZH = "zh"


class ErrorTag(str, Enum):
    """Taxonomy of translation failure modes tracked in Step 0."""

    PRONOUN_SUBJECT = "pronoun_subject"
    GLOSSARY_CONSISTENCY = "glossary_consistency"
    SPEECH_LEVEL = "speech_level"
    IDIOM_LITERAL = "idiom_literal"
    OMISSION_HALLUCINATION = "omission_hallucination"
    PROSE_STIFFNESS = "prose_stiffness"
    FORMATTING_SFX = "formatting_sfx"


@dataclass(frozen=True)
class GlossaryEntry:
    """Single term mapping expected to remain consistent across segments."""

    source: str
    target: str
    category: str = ""
    notes: str = ""


@dataclass(frozen=True)
class SegmentPair:
    """Aligned source segment with optional translation tracks and error annotations."""

    index: int
    raw: str
    human: str | None = None
    mtl: str | None = None
    candidate: str | None = None
    notes: str = ""
    error_tags: tuple[ErrorTag, ...] = ()


@dataclass(frozen=True)
class ComparisonDocument:
    """Self-contained comparison case bridging raw text, context, and translations."""

    case_id: str
    source_lang: SourceLang
    genre: str = ""
    glossary: tuple[GlossaryEntry, ...] = ()
    prev_summary: str = ""
    segments: tuple[SegmentPair, ...] = ()


class IRVerificationError(ValueError):
    """Raised when a ComparisonDocument violates one or more IR invariants."""

    def __init__(self, violations: list[str] | tuple[str, ...]) -> None:
        self.violations = tuple(violations)
        summary = "; ".join(self.violations)
        super().__init__(f"IR verification failed ({len(self.violations)} violation(s)): {summary}")


def verify_document(doc: ComparisonDocument) -> list[str]:
    """Check all structural and semantic invariants on a ComparisonDocument."""
    violations: list[str] = []

    if not doc.case_id or not _CASE_ID_RE.fullmatch(doc.case_id):
        violations.append(
            f"case_id {doc.case_id!r} must be non-empty and match ^[A-Za-z0-9._-]+$"
        )

    seen_sources: set[str] = set()
    for i, entry in enumerate(doc.glossary):
        if not entry.source.strip():
            violations.append(f"glossary[{i}].source must be non-empty")
        if not entry.target.strip():
            violations.append(f"glossary[{i}].target must be non-empty")
        if entry.source in seen_sources:
            violations.append(f"duplicate glossary source {entry.source!r}")
        seen_sources.add(entry.source)

    for expected_idx, seg in enumerate(doc.segments):
        if seg.index != expected_idx:
            violations.append(
                f"segments[{expected_idx}].index is {seg.index}, expected {expected_idx}"
            )
        if not seg.raw.strip():
            violations.append(f"segments[{expected_idx}].raw must be non-empty")
        if len(set(seg.error_tags)) != len(seg.error_tags):
            violations.append(f"segments[{expected_idx}].error_tags contains duplicates")

    return violations


def assert_valid_document(doc: ComparisonDocument) -> None:
    """Assert that a ComparisonDocument satisfies all IR invariants."""
    violations = verify_document(doc)
    if violations:
        raise IRVerificationError(violations)


def _glossary_to_dict(entry: GlossaryEntry) -> dict[str, str]:
    data: dict[str, str] = {"source": entry.source, "target": entry.target}
    if entry.category:
        data["category"] = entry.category
    if entry.notes:
        data["notes"] = entry.notes
    return data


def _segment_to_dict(seg: SegmentPair) -> dict[str, Any]:
    return {
        "type": "segment",
        "index": seg.index,
        "raw": seg.raw,
        "mtl": seg.mtl,
        "candidate": seg.candidate,
        "human": seg.human,
        "notes": seg.notes,
        "error_tags": [tag.value for tag in seg.error_tags],
    }


def dump_jsonl(doc: ComparisonDocument) -> str:
    """Serialize a verified ComparisonDocument to canonical UTF-8 JSONL text."""
    assert_valid_document(doc)
    meta_record = {
        "type": "meta",
        "case_id": doc.case_id,
        "source_lang": doc.source_lang.value,
        "genre": doc.genre,
        "prev_summary": doc.prev_summary,
        "glossary": [_glossary_to_dict(entry) for entry in doc.glossary],
    }
    lines = [json.dumps(meta_record, ensure_ascii=False, sort_keys=True)]
    for seg in doc.segments:
        lines.append(json.dumps(_segment_to_dict(seg), ensure_ascii=False, sort_keys=True))
    return "\n".join(lines) + "\n"


def _require_str(record: dict[str, Any], field: str, line_no: int) -> str:
    value = record.get(field)
    if not isinstance(value, str):
        raise ValueError(f"Line {line_no}: field {field!r} must be a string")
    return value


def _optional_str(record: dict[str, Any], field: str, line_no: int) -> str:
    value = record.get(field, "")
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ValueError(f"Line {line_no}: field {field!r} must be a string")
    return value


def _optional_nullable_str(record: dict[str, Any], field: str, line_no: int) -> str | None:
    if field not in record or record[field] is None:
        return None
    value = record[field]
    if not isinstance(value, str):
        raise ValueError(f"Line {line_no}: field {field!r} must be a string or null")
    return value


def _parse_meta(record: dict[str, Any], line_no: int) -> dict[str, Any]:
    if record.get("type") != "meta":
        raise ValueError(f"Line {line_no}: expected record type 'meta', got {record.get('type')!r}")

    case_id = _require_str(record, "case_id", line_no)
    lang_raw = _require_str(record, "source_lang", line_no)
    try:
        source_lang = SourceLang(lang_raw)
    except ValueError as exc:
        raise ValueError(f"Line {line_no}: invalid source_lang {lang_raw!r}") from exc

    genre = _optional_str(record, "genre", line_no)
    prev_summary = _optional_str(record, "prev_summary", line_no)

    raw_glossary = record.get("glossary", [])
    if not isinstance(raw_glossary, list):
        raise ValueError(f"Line {line_no}: field 'glossary' must be a list")

    glossary: list[GlossaryEntry] = []
    for idx, item in enumerate(raw_glossary):
        if not isinstance(item, dict):
            raise ValueError(f"Line {line_no}: glossary[{idx}] must be an object")
        source = item.get("source")
        target = item.get("target")
        if not isinstance(source, str) or not isinstance(target, str):
            raise ValueError(f"Line {line_no}: glossary[{idx}] requires string 'source' and 'target'")
        category = item.get("category", "")
        notes = item.get("notes", "")
        if not isinstance(category, str) or not isinstance(notes, str):
            raise ValueError(
                f"Line {line_no}: glossary[{idx}] 'category' and 'notes' must be strings"
            )
        glossary.append(
            GlossaryEntry(source=source, target=target, category=category, notes=notes)
        )

    return {
        "case_id": case_id,
        "source_lang": source_lang,
        "genre": genre,
        "prev_summary": prev_summary,
        "glossary": tuple(glossary),
    }


def _parse_segment(record: dict[str, Any], line_no: int) -> SegmentPair:
    if record.get("type") != "segment":
        raise ValueError(
            f"Line {line_no}: expected record type 'segment', got {record.get('type')!r}"
        )

    index = record.get("index")
    if isinstance(index, bool) or not isinstance(index, int):
        raise ValueError(f"Line {line_no}: field 'index' must be an integer")

    raw = _require_str(record, "raw", line_no)
    mtl = _optional_nullable_str(record, "mtl", line_no)
    candidate = _optional_nullable_str(record, "candidate", line_no)
    human = _optional_nullable_str(record, "human", line_no)
    notes = _optional_str(record, "notes", line_no)

    raw_tags = record.get("error_tags", [])
    if not isinstance(raw_tags, list):
        raise ValueError(f"Line {line_no}: field 'error_tags' must be a list")
    tags: list[ErrorTag] = []
    for tag_val in raw_tags:
        if not isinstance(tag_val, str):
            raise ValueError(f"Line {line_no}: error_tags entries must be strings")
        try:
            tags.append(ErrorTag(tag_val))
        except ValueError as exc:
            raise ValueError(f"Line {line_no}: invalid error_tag {tag_val!r}") from exc

    return SegmentPair(
        index=index,
        raw=raw,
        human=human,
        mtl=mtl,
        candidate=candidate,
        notes=notes,
        error_tags=tuple(tags),
    )


def load_jsonl(text: str) -> ComparisonDocument:
    """Parse JSONL text into a verified ComparisonDocument."""
    non_empty = [
        (line_no, line)
        for line_no, line in enumerate(text.splitlines(), start=1)
        if line.strip()
    ]
    if not non_empty:
        raise ValueError("JSONL input is empty")

    parsed_records: list[tuple[int, dict[str, Any]]] = []
    for line_no, raw_line in non_empty:
        try:
            obj = json.loads(raw_line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Line {line_no}: malformed JSON ({exc.msg})") from exc
        if not isinstance(obj, dict):
            raise ValueError(f"Line {line_no}: JSONL record must be an object")
        parsed_records.append((line_no, obj))

    meta_line_no, meta_obj = parsed_records[0]
    meta = _parse_meta(meta_obj, meta_line_no)

    segments = tuple(_parse_segment(obj, line_no) for line_no, obj in parsed_records[1:])

    doc = ComparisonDocument(
        case_id=meta["case_id"],
        source_lang=meta["source_lang"],
        genre=meta["genre"],
        glossary=meta["glossary"],
        prev_summary=meta["prev_summary"],
        segments=segments,
    )
    assert_valid_document(doc)
    return doc
