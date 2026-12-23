"""Ingest raw/translated text tracks and glossaries into ComparisonDocument IR."""

from __future__ import annotations

import json
import re
from enum import Enum
from pathlib import Path

from webnovel_tl.ir import (
    ComparisonDocument,
    GlossaryEntry,
    SegmentPair,
    SourceLang,
    assert_valid_document,
)

_BLANK_LINE_SPLIT_RE = re.compile(r"\n\s*\n")


class SplitMode(str, Enum):
    """Strategy for splitting chapter excerpts into comparable segments."""

    LINE = "line"
    BLANK_LINE = "blank_line"


def split_paragraphs(text: str, mode: SplitMode = SplitMode.LINE) -> list[str]:
    """Split text into cleaned non-empty segments according to the chosen SplitMode."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    if mode == SplitMode.LINE:
        return [line.strip() for line in normalized.split("\n") if line.strip()]
    if mode == SplitMode.BLANK_LINE:
        blocks = _BLANK_LINE_SPLIT_RE.split(normalized)
        cleaned: list[str] = []
        for block in blocks:
            lines = [ln.strip() for ln in block.split("\n") if ln.strip()]
            if lines:
                cleaned.append(" ".join(lines))
        return cleaned
    raise ValueError(f"Unsupported split mode: {mode!r}")


def parse_glossary_json(text: str) -> tuple[GlossaryEntry, ...]:
    """Parse a JSON array of glossary objects into validated GlossaryEntry tuples."""
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Malformed glossary JSON ({exc.msg})") from exc

    if not isinstance(payload, list):
        raise ValueError("Glossary JSON must be a top-level array of objects")

    entries: list[GlossaryEntry] = []
    for idx, item in enumerate(payload):
        if not isinstance(item, dict):
            raise ValueError(f"Glossary item at index {idx} must be an object")
        source = item.get("source")
        target = item.get("target")
        if not isinstance(source, str) or not source.strip():
            raise ValueError(f"Glossary item at index {idx} requires non-empty string 'source'")
        if not isinstance(target, str) or not target.strip():
            raise ValueError(f"Glossary item at index {idx} requires non-empty string 'target'")
        category = item.get("category", "")
        notes = item.get("notes", "")
        if not isinstance(category, str) or not isinstance(notes, str):
            raise ValueError(
                f"Glossary item at index {idx} 'category' and 'notes' must be strings"
            )
        entries.append(
            GlossaryEntry(
                source=source.strip(),
                target=target.strip(),
                category=category.strip(),
                notes=notes.strip(),
            )
        )
    return tuple(entries)


def build_document_from_texts(
    case_id: str,
    source_lang: SourceLang,
    raw_text: str,
    *,
    mtl_text: str | None = None,
    human_text: str | None = None,
    candidate_text: str | None = None,
    glossary: tuple[GlossaryEntry, ...] = (),
    prev_summary: str = "",
    genre: str = "",
    split_mode: SplitMode = SplitMode.LINE,
) -> tuple[ComparisonDocument, list[str]]:
    """Build and verify a ComparisonDocument from raw text and optional translation tracks."""
    raw_lines = split_paragraphs(raw_text, mode=split_mode)
    if not raw_lines:
        raise ValueError("raw_text produced zero non-empty segments")

    warnings: list[str] = []
    tracks: dict[str, list[str] | None] = {}
    for name, text in (("mtl", mtl_text), ("human", human_text), ("candidate", candidate_text)):
        if text is None:
            tracks[name] = None
            continue
        split_track = split_paragraphs(text, mode=split_mode)
        if len(split_track) != len(raw_lines):
            warnings.append(
                f"{name} line count ({len(split_track)}) differs from raw line count "
                f"({len(raw_lines)}); aligned by index up to raw length"
            )
        tracks[name] = split_track

    def _pick(track_name: str, index: int) -> str | None:
        items = tracks[track_name]
        if items is None or index >= len(items):
            return None
        return items[index]

    segments = tuple(
        SegmentPair(
            index=i,
            raw=raw_line,
            mtl=_pick("mtl", i),
            human=_pick("human", i),
            candidate=_pick("candidate", i),
        )
        for i, raw_line in enumerate(raw_lines)
    )

    doc = ComparisonDocument(
        case_id=case_id,
        source_lang=source_lang,
        genre=genre.strip(),
        glossary=glossary,
        prev_summary=prev_summary.strip(),
        segments=segments,
    )
    assert_valid_document(doc)
    return doc, warnings


def _read_optional_utf8(path: Path) -> str | None:
    if not path.is_file():
        return None
    return path.read_text(encoding="utf-8-sig")


def load_case_dir(
    case_dir: Path,
    *,
    case_id: str | None = None,
    source_lang: SourceLang = SourceLang.KO,
    genre: str = "",
    split_mode: SplitMode = SplitMode.LINE,
) -> tuple[ComparisonDocument, list[str]]:
    """Load raw and optional translation/context files from a case directory."""
    if not case_dir.is_dir():
        raise FileNotFoundError(f"Case directory does not exist: {case_dir}")

    raw_path = case_dir / "raw.txt"
    if not raw_path.is_file():
        raise FileNotFoundError(f"Required raw.txt missing in case directory: {case_dir}")

    raw_text = raw_path.read_text(encoding="utf-8-sig")
    mtl_text = _read_optional_utf8(case_dir / "mtl.txt")
    human_text = _read_optional_utf8(case_dir / "human.txt")
    candidate_text = _read_optional_utf8(case_dir / "candidate.txt")
    summary_text = _read_optional_utf8(case_dir / "summary.txt") or ""
    glossary_text = _read_optional_utf8(case_dir / "glossary.json")
    glossary = parse_glossary_json(glossary_text) if glossary_text is not None else ()

    resolved_case_id = case_id if case_id is not None else case_dir.name
    return build_document_from_texts(
        case_id=resolved_case_id,
        source_lang=source_lang,
        raw_text=raw_text,
        mtl_text=mtl_text,
        human_text=human_text,
        candidate_text=candidate_text,
        glossary=glossary,
        prev_summary=summary_text,
        genre=genre,
        split_mode=split_mode,
    )
