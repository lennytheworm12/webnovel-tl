"""Minimal-edit preference pair IR, diff-offset tracker, verifier, and prompt builder (Roadmap #4).

Each stage communicates strictly through verified UTF-8 JSONL records (`MinimalEditRecord`),
separating:
  1. Error-targeted minimal edit prompt construction (`build_minimal_edit_messages`),
  2. Structured response parsing + deterministic paragraph-scoped char-offset diffing
     (`parse_minimal_edit_response`, `compute_edit_char_spans`),
  3. Invariant verification (`verify_minimal_edit_record` / `assert_valid_minimal_edit_record`),
     including exact Korean source-evidence checking and edit-minimality bounds,
  4. Conversion into span-annotated DPO `PreferencePair` records (`minimal_edit_to_preference_pair`).
"""

from __future__ import annotations

import difflib
import json
import re
import unicodedata
from dataclasses import dataclass
from enum import Enum
from typing import Any, Sequence

from webnovel_tl.ir import GlossaryEntry
from webnovel_tl.rl_env import (
    ChunkContext,
    PreferencePair,
    assert_valid_preference_pair,
    format_numbered_chunk,
)
from webnovel_tl.translate import (
    build_translation_messages,
    parse_numbered_translation,
)

MAX_DEFAULT_CHANGED_CHAR_RATIO = 0.45
_WS_RE = re.compile(r"\s+")
_NUM_PREFIX_RE = re.compile(r"^\[(\d+)\]\s*")
_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*\n?(.*?)\n?```$", re.DOTALL | re.IGNORECASE)


class EditErrorCategory(str, Enum):
    """Supported source-grounded translation defect classes for Roadmap #4 minimal edits."""

    OMISSION = "omission"
    INVENTED_DETAIL = "invented_detail"
    SPEAKER = "speaker"
    REGISTER = "register"
    IDIOM = "idiom"
    VOICE = "voice"
    GLOSSARY = "glossary"
    PRONOUN_TENSE = "pronoun_tense"
    NONE = "none"


class EditOutcome(str, Enum):
    """Disposition of a minimal-edit review on a single student draft chunk."""

    EDITED = "edited"
    NO_CHANGE = "no_change"
    REVIEW = "review"


class MinimalEditVerificationError(ValueError):
    """Raised when a MinimalEditRecord fails structural, alignment, or evidence invariants."""

    def __init__(self, violations: Sequence[str]) -> None:
        self.violations = tuple(violations)
        summary = "; ".join(self.violations)
        super().__init__(
            f"Minimal-edit verification failed ({len(self.violations)} violation(s)): {summary}"
        )


@dataclass(frozen=True)
class CharSpan:
    """Half-open character span [start, end) inside a formatted chunk string.

    When start == end, encodes a zero-width boundary point (e.g., an omission point
    in the rejected draft with no deleted text, or a pure deletion point in chosen).
    """

    start: int
    end: int

    def to_list(self) -> list[int]:
        return [self.start, self.end]

    def to_tuple(self) -> tuple[int, int]:
        return (self.start, self.end)


@dataclass(frozen=True)
class ParagraphEdit:
    """One atomic, source-supported correction within a single numbered paragraph."""

    paragraph_index: int  # 1-based matching [1]..[N]
    error_category: EditErrorCategory
    source_evidence_ko: str
    draft_span: str
    edited_span: str
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "paragraph_index": self.paragraph_index,
            "error_category": self.error_category.value,
            "source_evidence_ko": self.source_evidence_ko,
            "draft_span": self.draft_span,
            "edited_span": self.edited_span,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class MinimalEditRecord:
    """Canonical IR record for Roadmap #4 minimal edits & Roadmap #9 no-change examples."""

    case_id: str
    chunk_index: int
    domain: str
    source_paragraphs: tuple[str, ...]
    draft: str
    corrected: str
    outcome: EditOutcome
    edits: tuple[ParagraphEdit, ...]
    chosen_edit_spans: tuple[CharSpan, ...]
    rejected_edit_spans: tuple[CharSpan, ...]
    changed_char_ratio: float
    changed_paragraph_count: int
    teacher_model: str = ""
    draft_reward: float | None = None
    corrected_reward: float | None = None
    full_rewrite_reward: float | None = None
    review_note: str = ""

    def to_dict(self) -> dict[str, Any]:
        rec: dict[str, Any] = {
            "case_id": self.case_id,
            "chunk_index": self.chunk_index,
            "domain": self.domain,
            "source_paragraphs": list(self.source_paragraphs),
            "draft": self.draft,
            "corrected": self.corrected,
            "outcome": self.outcome.value,
            "edits": [e.to_dict() for e in self.edits],
            "chosen_edit_spans": [s.to_list() for s in self.chosen_edit_spans],
            "rejected_edit_spans": [s.to_list() for s in self.rejected_edit_spans],
            "changed_char_ratio": self.changed_char_ratio,
            "changed_paragraph_count": self.changed_paragraph_count,
        }
        if self.teacher_model:
            rec["teacher_model"] = self.teacher_model
        if self.draft_reward is not None:
            rec["draft_reward"] = self.draft_reward
        if self.corrected_reward is not None:
            rec["corrected_reward"] = self.corrected_reward
        if self.full_rewrite_reward is not None:
            rec["full_rewrite_reward"] = self.full_rewrite_reward
        if self.review_note:
            rec["review_note"] = self.review_note
        return rec


@dataclass(frozen=True)
class DiffSpanSummary:
    """Paragraph-aligned diff summary between a numbered draft and corrected translation."""

    chosen_edit_spans: tuple[CharSpan, ...]
    rejected_edit_spans: tuple[CharSpan, ...]
    changed_char_ratio: float
    changed_paragraph_indices: tuple[int, ...]  # 1-based


def _norm_ko_text(text: str) -> str:
    return _WS_RE.sub(" ", unicodedata.normalize("NFKC", text)).strip()


def _source_evidence_matches(source_para: str, evidence_ko: str) -> bool:
    """Return True if evidence_ko is grounded in source_para (whitespace/NFKC tolerant)."""
    ev = _norm_ko_text(evidence_ko)
    if not ev:
        return False
    src = _norm_ko_text(source_para)
    if ev in src:
        return True
    # Also tolerate minor punctuation/spacing differences inside Korean clauses
    ev_compact = _WS_RE.sub("", ev)
    src_compact = _WS_RE.sub("", src)
    return bool(ev_compact) and ev_compact in src_compact


def _merge_adjacent_spans(spans: Sequence[CharSpan]) -> tuple[CharSpan, ...]:
    """Sort spans and merge overlapping non-empty spans while preserving zero-width points."""
    if not spans:
        return ()
    ordered = sorted(spans, key=lambda s: (s.start, s.end))
    merged: list[CharSpan] = []
    for sp in ordered:
        if not merged:
            merged.append(sp)
            continue
        prev = merged[-1]
        if prev.start == prev.end and sp.start == sp.end:
            if sp.start == prev.start:
                continue
            merged.append(sp)
        elif prev.start == prev.end:
            if sp.start <= prev.start <= sp.end:
                merged[-1] = sp
            else:
                merged.append(sp)
        elif sp.start == sp.end:
            if prev.start <= sp.start <= prev.end:
                continue
            merged.append(sp)
        elif sp.start <= prev.end:
            merged[-1] = CharSpan(prev.start, max(prev.end, sp.end))
        else:
            merged.append(sp)
    return tuple(merged)


def _locate_numbered_paragraph_offsets(
    text: str,
    expected_count: int,
) -> list[tuple[int, int, str]]:
    """Return (body_start_char, body_end_char, body_text) for each [1]..[N] line.

    Raises ValueError if lines are not strictly numbered [1]..[N] one paragraph per line.
    """
    lines = text.splitlines(keepends=True)
    results: list[tuple[int, int, str]] = []
    offset = 0
    for raw_line in lines:
        stripped_nl = raw_line.rstrip("\r\n")
        if not stripped_nl.strip():
            offset += len(raw_line)
            continue
        m = _NUM_PREFIX_RE.match(stripped_nl)
        if not m:
            raise ValueError(f"Expected numbered line '[i] ...', got: {stripped_nl[:40]!r}")
        idx = int(m.group(1))
        expected_idx = len(results) + 1
        if idx != expected_idx:
            raise ValueError(f"Expected paragraph [{expected_idx}], got [{idx}]")
        body_start = offset + m.end()
        body_end = offset + len(stripped_nl)
        results.append((body_start, body_end, text[body_start:body_end]))
        offset += len(raw_line)
    if len(results) != expected_count:
        raise ValueError(
            f"Expected {expected_count} numbered paragraphs, found {len(results)}"
        )
    return results


def compute_edit_char_spans(
    draft: str,
    corrected: str,
    expected_paragraphs: int,
) -> DiffSpanSummary:
    """Compute exact paragraph-scoped char diff spans between draft and corrected chunks.

    Diffing is performed independently inside each [i] paragraph body so edits never bleed
    across numbered headers and repeated phrases in other paragraphs cannot cross-match.
    - Replacements mark non-empty spans on both sides.
    - Pure insertions (omissions fixed) mark the inserted span in `corrected` AND a
      zero-width boundary `CharSpan(pos, pos)` in `draft`.
    - Pure deletions (hallucinations removed) mark the deleted span in `draft` AND a
      zero-width boundary `CharSpan(pos, pos)` in `corrected`.
    """
    draft_lines = _locate_numbered_paragraph_offsets(draft, expected_paragraphs)
    corr_lines = _locate_numbered_paragraph_offsets(corrected, expected_paragraphs)

    chosen_spans: list[CharSpan] = []
    rejected_spans: list[CharSpan] = []
    changed_indices: list[int] = []
    changed_chars = 0
    total_chars = 0

    for p_idx, ((d_start, _d_end, d_body), (c_start, _c_end, c_body)) in enumerate(
        zip(draft_lines, corr_lines), start=1
    ):
        total_chars += max(len(d_body), len(c_body))
        if d_body == c_body:
            continue
        changed_indices.append(p_idx)
        matcher = difflib.SequenceMatcher(a=d_body, b=c_body, autojunk=False)
        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag == "equal":
                continue
            elif tag == "replace":
                rejected_spans.append(CharSpan(d_start + i1, d_start + i2))
                chosen_spans.append(CharSpan(c_start + j1, c_start + j2))
                changed_chars += max(i2 - i1, j2 - j1)
            elif tag == "insert":
                # Pure omission fixed: non-empty span in chosen, zero-width boundary in rejected
                rejected_spans.append(CharSpan(d_start + i1, d_start + i1))
                chosen_spans.append(CharSpan(c_start + j1, c_start + j2))
                changed_chars += j2 - j1
            elif tag == "delete":
                # Pure hallucination deleted: non-empty span in rejected, zero-width boundary in chosen
                rejected_spans.append(CharSpan(d_start + i1, d_start + i2))
                chosen_spans.append(CharSpan(c_start + j1, c_start + j1))
                changed_chars += i2 - i1

    ratio = round(min(1.0, changed_chars / max(1, total_chars)), 4) if changed_indices else 0.0
    return DiffSpanSummary(
        chosen_edit_spans=_merge_adjacent_spans(chosen_spans),
        rejected_edit_spans=_merge_adjacent_spans(rejected_spans),
        changed_char_ratio=ratio,
        changed_paragraph_indices=tuple(changed_indices),
    )


def verify_minimal_edit_record(
    record: MinimalEditRecord,
    *,
    max_changed_char_ratio: float = MAX_DEFAULT_CHANGED_CHAR_RATIO,
    require_source_evidence: bool = True,
) -> list[str]:
    """Validate structural, alignment, diff-offset, and source-evidence invariants."""
    violations: list[str] = []
    if not record.case_id.strip():
        violations.append("case_id must be non-empty")
    if record.chunk_index < 0:
        violations.append(f"chunk_index must be >= 0, got {record.chunk_index}")
    if not record.domain.strip():
        violations.append("domain must be non-empty")
    if not record.source_paragraphs:
        violations.append("source_paragraphs must be non-empty")
        return violations

    n = len(record.source_paragraphs)
    draft_paras, draft_warns = parse_numbered_translation(record.draft, n)
    corr_paras, corr_warns = parse_numbered_translation(record.corrected, n)
    if draft_warns or len(draft_paras) != n:
        violations.append(f"draft failed alignment for {n} paragraphs: {draft_warns}")
    if corr_warns or len(corr_paras) != n:
        violations.append(f"corrected failed alignment for {n} paragraphs: {corr_warns}")

    if not (0.0 <= record.changed_char_ratio <= 1.0):
        violations.append(
            f"changed_char_ratio must be in [0, 1], got {record.changed_char_ratio}"
        )
    if not (0 <= record.changed_paragraph_count <= n):
        violations.append(
            f"changed_paragraph_count must be in [0, {n}], got {record.changed_paragraph_count}"
        )

    for sp in record.chosen_edit_spans:
        if not (0 <= sp.start <= sp.end <= len(record.corrected)):
            violations.append(
                f"chosen_edit_span [{sp.start}, {sp.end}) out of bounds for len={len(record.corrected)}"
            )
    for sp in record.rejected_edit_spans:
        if not (0 <= sp.start <= sp.end <= len(record.draft)):
            violations.append(
                f"rejected_edit_span [{sp.start}, {sp.end}) out of bounds for len={len(record.draft)}"
            )

    if record.outcome == EditOutcome.NO_CHANGE:
        if record.corrected != record.draft:
            violations.append("outcome=no_change requires corrected == draft")
        if record.edits:
            violations.append("outcome=no_change requires empty edits")
        if record.chosen_edit_spans or record.rejected_edit_spans:
            violations.append("outcome=no_change requires empty edit spans")
        if record.changed_char_ratio != 0.0 or record.changed_paragraph_count != 0:
            violations.append("outcome=no_change requires 0 changed chars and paragraphs")
    elif record.outcome == EditOutcome.EDITED:
        if record.corrected == record.draft:
            violations.append("outcome=edited requires corrected != draft")
        if not record.edits:
            violations.append("outcome=edited requires at least one ParagraphEdit")
        if not record.chosen_edit_spans and not record.rejected_edit_spans:
            violations.append("outcome=edited requires non-empty edit spans")
        if record.changed_char_ratio > max_changed_char_ratio:
            violations.append(
                f"changed_char_ratio {record.changed_char_ratio:.3f} exceeds max {max_changed_char_ratio:.3f} (looks like a full rewrite)"
            )
        for idx, ed in enumerate(record.edits):
            if not (1 <= ed.paragraph_index <= n):
                violations.append(
                    f"edits[{idx}].paragraph_index={ed.paragraph_index} out of range 1..{n}"
                )
                continue
            if ed.error_category == EditErrorCategory.NONE:
                violations.append(f"edits[{idx}] has error_category=none under outcome=edited")
            if not ed.draft_span and not ed.edited_span:
                violations.append(f"edits[{idx}] has empty draft_span and edited_span")
            if ed.draft_span == ed.edited_span:
                violations.append(f"edits[{idx}] draft_span equals edited_span")
            if require_source_evidence and not _source_evidence_matches(
                record.source_paragraphs[ed.paragraph_index - 1],
                ed.source_evidence_ko,
            ):
                violations.append(
                    f"edits[{idx}].source_evidence_ko not found in source paragraph [{ed.paragraph_index}]"
                )
    return violations


def assert_valid_minimal_edit_record(
    record: MinimalEditRecord,
    *,
    max_changed_char_ratio: float = MAX_DEFAULT_CHANGED_CHAR_RATIO,
    require_source_evidence: bool = True,
) -> None:
    violations = verify_minimal_edit_record(
        record,
        max_changed_char_ratio=max_changed_char_ratio,
        require_source_evidence=require_source_evidence,
    )
    if violations:
        raise MinimalEditVerificationError(violations)


MINIMAL_EDIT_SYSTEM_PROMPT = (
    "You are a precision bilingual Korean-to-English literary copy-editor.\n"
    "Your job is NOT to rewrite the translation from scratch. You MUST preserve the student draft's "
    "existing phrasing, rhythm, character names, and numbered [1]..[N] paragraph structure everywhere "
    "the draft is already accurate and natural.\n"
    "Only edit the minimal span(s) needed to fix concrete, source-supported defects:\n"
    "  - omission: Korean clause, timing cue, modifier, or nuance dropped in English\n"
    "  - invented_detail: fact, action, or emotion hallucinated with no support in Korean\n"
    "  - speaker: wrong speaker attribution or confused who-did-what\n"
    "  - register: mismatched formality/honorific tone (e.g. elder/junior register flip)\n"
    "  - idiom: literal calque or misread Korean idiom/metaphor\n"
    "  - voice: stiff translationese or broken English phrasing that obscures character voice\n"
    "  - glossary: active glossary term missed or mistranslated\n"
    "  - pronoun_tense: wrong pronoun gender/referent or jarring narration tense flip\n\n"
    "Rules:\n"
    "1. If the draft is already faithful and natural, return outcome='no_change' and leave corrected_paragraphs equal to the draft.\n"
    "2. If a Korean passage is genuinely ambiguous and cannot be decisively corrected from the given context, return outcome='review'.\n"
    "3. For EVERY edit, quote an exact verbatim Korean substring (`source_evidence_ko`) from that paragraph.\n"
    "4. Do NOT paraphrase already-good sentences. Keep changed text strictly minimal.\n"
    "5. Output ONLY valid JSON matching the requested schema."
)


def build_minimal_edit_messages(
    ctx: ChunkContext,
    draft_paragraphs: Sequence[str],
    *,
    diagnostic_hints: Sequence[str] = (),
) -> list[dict[str, str]]:
    """Build teacher prompt messages requesting a surgical minimal edit of a student draft."""
    if len(draft_paragraphs) != len(ctx.source_paragraphs):
        raise ValueError(
            f"Expected {len(ctx.source_paragraphs)} draft paragraphs, got {len(draft_paragraphs)}"
        )

    parts: list[str] = []
    if ctx.glossary:
        glos_lines = [
            f"- {g.source} -> {g.target}" + (f" ({g.notes})" if g.notes else "")
            for g in ctx.glossary
        ]
        parts.append("Active Glossary (must be respected verbatim):\n" + "\n".join(glos_lines))
    if ctx.prev_summary.strip():
        parts.append(f"Story Summary:\n{ctx.prev_summary.strip()}")
    if ctx.prev_tail:
        tail_block = "\n".join(f"- {t}" for t in ctx.prev_tail)
        parts.append(f"Previous Translated Paragraphs (read-only continuity context):\n{tail_block}")

    src_block = format_numbered_chunk(ctx.source_paragraphs)
    draft_block = format_numbered_chunk(draft_paragraphs)
    parts.append(f"Korean Source Paragraphs:\n{src_block}")
    parts.append(f"Student English Draft Paragraphs:\n{draft_block}")

    if diagnostic_hints:
        hint_block = "\n".join(f"- {h}" for h in diagnostic_hints)
        parts.append(
            "Automated Diagnostic Hints (verify against the Korean source; ignore if false positive):\n"
            + hint_block
        )

    parts.append(
        "Return a JSON object with keys:\n"
        '  "outcome": "edited" | "no_change" | "review",\n'
        '  "review_note": string (optional, required if outcome=="review"),\n'
        '  "edits": [{"paragraph_index": 1..N, "error_category": "...", '
        '"source_evidence_ko": "verbatim Korean substring from source paragraph", '
        '"draft_span": "substring in draft (or empty string for pure omission)", '
        '"edited_span": "replacement in corrected (or empty string for pure deletion)", '
        '"reason": "brief explanation"}],\n'
        '  "corrected_paragraphs": [array of exactly N strings matching [1]..[N] in order]'
    )
    return [
        {"role": "system", "content": MINIMAL_EDIT_SYSTEM_PROMPT},
        {"role": "user", "content": "\n\n".join(parts)},
    ]


def build_minimal_edit_record_from_payload(
    ctx: ChunkContext,
    draft_paragraphs: Sequence[str],
    payload: dict[str, Any],
    *,
    domain: str,
    teacher_model: str = "",
    max_changed_char_ratio: float = MAX_DEFAULT_CHANGED_CHAR_RATIO,
    require_source_evidence: bool = True,
) -> MinimalEditRecord:
    """Parse and verify a structured teacher minimal-edit JSON payload into MinimalEditRecord."""
    n = len(ctx.source_paragraphs)
    if len(draft_paragraphs) != n:
        raise ValueError(f"Expected {n} draft paragraphs, got {len(draft_paragraphs)}")

    draft_text = format_numbered_chunk([p.strip() for p in draft_paragraphs])
    outcome_raw = str(payload.get("outcome", "")).strip().lower()
    outcome = EditOutcome(outcome_raw)
    review_note = str(payload.get("review_note", "")).strip()

    raw_corr = payload.get("corrected_paragraphs")
    if outcome == EditOutcome.NO_CHANGE or raw_corr is None:
        corr_paras = [p.strip() for p in draft_paragraphs]
    else:
        if not isinstance(raw_corr, list) or len(raw_corr) != n:
            raise MinimalEditVerificationError(
                [f"corrected_paragraphs must be a list of length {n}"]
            )
        corr_paras = [str(p).strip() for p in raw_corr]
        # Strip accidental leading "[i] " prefixes from individual array entries
        corr_paras = [_NUM_PREFIX_RE.sub("", p, count=1).strip() for p in corr_paras]

    corr_text = format_numbered_chunk(corr_paras)
    if outcome == EditOutcome.EDITED and corr_text == draft_text:
        # Teacher marked edited but made no actual textual change -> normalize to NO_CHANGE
        outcome = EditOutcome.NO_CHANGE

    if outcome == EditOutcome.NO_CHANGE:
        record = MinimalEditRecord(
            case_id=ctx.case_id,
            chunk_index=ctx.chunk_index,
            domain=domain,
            source_paragraphs=ctx.source_paragraphs,
            draft=draft_text,
            corrected=draft_text,
            outcome=EditOutcome.NO_CHANGE,
            edits=(),
            chosen_edit_spans=(),
            rejected_edit_spans=(),
            changed_char_ratio=0.0,
            changed_paragraph_count=0,
            teacher_model=teacher_model,
            review_note=review_note,
        )
        assert_valid_minimal_edit_record(
            record,
            max_changed_char_ratio=max_changed_char_ratio,
            require_source_evidence=require_source_evidence,
        )
        return record

    if outcome == EditOutcome.REVIEW:
        diff = compute_edit_char_spans(draft_text, corr_text, n)
        record = MinimalEditRecord(
            case_id=ctx.case_id,
            chunk_index=ctx.chunk_index,
            domain=domain,
            source_paragraphs=ctx.source_paragraphs,
            draft=draft_text,
            corrected=corr_text,
            outcome=EditOutcome.REVIEW,
            edits=(),
            chosen_edit_spans=diff.chosen_edit_spans,
            rejected_edit_spans=diff.rejected_edit_spans,
            changed_char_ratio=diff.changed_char_ratio,
            changed_paragraph_count=len(diff.changed_paragraph_indices),
            teacher_model=teacher_model,
            review_note=review_note,
        )
        assert_valid_minimal_edit_record(
            record,
            max_changed_char_ratio=1.0,
            require_source_evidence=False,
        )
        return record

    raw_edits = payload.get("edits") or []
    edits: list[ParagraphEdit] = []
    for item in raw_edits:
        cat_raw = str(item.get("error_category", "")).strip().lower()
        edits.append(
            ParagraphEdit(
                paragraph_index=int(item["paragraph_index"]),
                error_category=EditErrorCategory(cat_raw),
                source_evidence_ko=str(item.get("source_evidence_ko", "")).strip(),
                draft_span=str(item.get("draft_span", "")),
                edited_span=str(item.get("edited_span", "")),
                reason=str(item.get("reason", "")).strip(),
            )
        )

    diff = compute_edit_char_spans(draft_text, corr_text, n)
    record = MinimalEditRecord(
        case_id=ctx.case_id,
        chunk_index=ctx.chunk_index,
        domain=domain,
        source_paragraphs=ctx.source_paragraphs,
        draft=draft_text,
        corrected=corr_text,
        outcome=EditOutcome.EDITED,
        edits=tuple(edits),
        chosen_edit_spans=diff.chosen_edit_spans,
        rejected_edit_spans=diff.rejected_edit_spans,
        changed_char_ratio=diff.changed_char_ratio,
        changed_paragraph_count=len(diff.changed_paragraph_indices),
        teacher_model=teacher_model,
        review_note=review_note,
    )
    assert_valid_minimal_edit_record(
        record,
        max_changed_char_ratio=max_changed_char_ratio,
        require_source_evidence=require_source_evidence,
    )
    return record


def parse_minimal_edit_response(
    raw_response: str,
    ctx: ChunkContext,
    draft_paragraphs: Sequence[str],
    *,
    domain: str,
    teacher_model: str = "",
    max_changed_char_ratio: float = MAX_DEFAULT_CHANGED_CHAR_RATIO,
    require_source_evidence: bool = True,
) -> MinimalEditRecord:
    """Parse raw JSON text (stripping optional code fences) into a verified MinimalEditRecord."""
    cleaned = raw_response.strip()
    m = _CODE_FENCE_RE.match(cleaned)
    if m:
        cleaned = m.group(1).strip()
    payload = json.loads(cleaned)
    if not isinstance(payload, dict):
        raise MinimalEditVerificationError(["minimal edit JSON response must be an object"])
    return build_minimal_edit_record_from_payload(
        ctx,
        draft_paragraphs,
        payload,
        domain=domain,
        teacher_model=teacher_model,
        max_changed_char_ratio=max_changed_char_ratio,
        require_source_evidence=require_source_evidence,
    )


def minimal_edit_to_preference_pair(
    ctx: ChunkContext,
    record: MinimalEditRecord,
    *,
    chosen_reward: float,
    rejected_reward: float,
    rejected_violations: Sequence[str] = (),
    sample_weight: float = 1.0,
    max_changed_char_ratio: float = MAX_DEFAULT_CHANGED_CHAR_RATIO,
) -> PreferencePair:
    """Convert a verified EDITED MinimalEditRecord into a span-annotated DPO PreferencePair."""
    assert_valid_minimal_edit_record(
        record,
        max_changed_char_ratio=max_changed_char_ratio,
    )
    if record.outcome != EditOutcome.EDITED:
        raise ValueError(
            f"Only outcome='edited' records can become preference pairs, got {record.outcome.value!r}"
        )
    sys_prompt, usr_prompt = build_translation_messages(
        ctx.source_paragraphs,
        active_glossary=ctx.glossary,
        prev_summary=ctx.prev_summary,
        rolling_tail=ctx.prev_tail,
        source_lang=ctx.source_lang,
        genre=ctx.genre,
    )
    pair = PreferencePair(
        case_id=ctx.case_id,
        chunk_index=ctx.chunk_index,
        system_prompt=sys_prompt,
        user_prompt=usr_prompt,
        chosen=record.corrected,
        rejected=record.draft,
        chosen_reward=float(chosen_reward),
        rejected_reward=float(rejected_reward),
        rejected_violations=tuple(rejected_violations),
        thinking_mode=False,
        sample_weight=float(sample_weight),
        chosen_edit_spans=tuple(s.to_tuple() for s in record.chosen_edit_spans),
        rejected_edit_spans=tuple(s.to_tuple() for s in record.rejected_edit_spans),
    )
    assert_valid_preference_pair(pair)
    return pair


def dump_minimal_edits_jsonl(
    records: Sequence[MinimalEditRecord],
    *,
    max_changed_char_ratio: float = MAX_DEFAULT_CHANGED_CHAR_RATIO,
    require_source_evidence: bool = True,
) -> str:
    """Serialize verified MinimalEditRecord objects as canonical UTF-8 JSONL."""
    lines: list[str] = []
    for rec in records:
        assert_valid_minimal_edit_record(
            rec,
            max_changed_char_ratio=max_changed_char_ratio,
            require_source_evidence=require_source_evidence,
        )
        lines.append(json.dumps(rec.to_dict(), ensure_ascii=False))
    return ("\n".join(lines) + "\n") if lines else ""


def load_minimal_edits_jsonl(
    text: str,
    *,
    max_changed_char_ratio: float = MAX_DEFAULT_CHANGED_CHAR_RATIO,
    require_source_evidence: bool = True,
) -> list[MinimalEditRecord]:
    """Load and verify MinimalEditRecord objects from UTF-8 JSONL."""
    out: list[MinimalEditRecord] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        obj = json.loads(line)
        edits = tuple(
            ParagraphEdit(
                paragraph_index=int(e["paragraph_index"]),
                error_category=EditErrorCategory(str(e["error_category"])),
                source_evidence_ko=str(e["source_evidence_ko"]),
                draft_span=str(e["draft_span"]),
                edited_span=str(e["edited_span"]),
                reason=str(e.get("reason", "")),
            )
            for e in obj.get("edits", ())
        )
        rec = MinimalEditRecord(
            case_id=str(obj["case_id"]),
            chunk_index=int(obj["chunk_index"]),
            domain=str(obj["domain"]),
            source_paragraphs=tuple(str(p) for p in obj["source_paragraphs"]),
            draft=str(obj["draft"]),
            corrected=str(obj["corrected"]),
            outcome=EditOutcome(str(obj["outcome"])),
            edits=edits,
            chosen_edit_spans=tuple(
                CharSpan(int(s[0]), int(s[1])) for s in obj.get("chosen_edit_spans", ())
            ),
            rejected_edit_spans=tuple(
                CharSpan(int(s[0]), int(s[1])) for s in obj.get("rejected_edit_spans", ())
            ),
            changed_char_ratio=float(obj["changed_char_ratio"]),
            changed_paragraph_count=int(obj["changed_paragraph_count"]),
            teacher_model=str(obj.get("teacher_model", "")),
            draft_reward=(
                float(obj["draft_reward"]) if obj.get("draft_reward") is not None else None
            ),
            corrected_reward=(
                float(obj["corrected_reward"])
                if obj.get("corrected_reward") is not None
                else None
            ),
            full_rewrite_reward=(
                float(obj["full_rewrite_reward"])
                if obj.get("full_rewrite_reward") is not None
                else None
            ),
            review_note=str(obj.get("review_note", "")),
        )
        assert_valid_minimal_edit_record(
            rec,
            max_changed_char_ratio=(
                1.0 if rec.outcome == EditOutcome.REVIEW else max_changed_char_ratio
            ),
            require_source_evidence=(
                False if rec.outcome == EditOutcome.REVIEW else require_source_evidence
            ),
        )
        out.append(rec)
    return out
