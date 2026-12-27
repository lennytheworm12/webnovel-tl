"""Source-grounded MQM error-span evaluation and controlled semantic-corruption calibration.

Pure-stdlib core logic operating on explicit typed records so span grounding,
MQM scoring, and corruption-detection calibration are deterministic and testable
without mocks or external APIs.
"""

from __future__ import annotations

import json
import re
import statistics
from dataclasses import dataclass
from enum import Enum
from typing import Any, Mapping, Sequence

_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
_JSON_OBJ_RE = re.compile(r"\{.*\}", re.DOTALL)
_WS_RE = re.compile(r"\s+")


class MQMSeverity(str, Enum):
    CRITICAL = "critical"
    MAJOR = "major"
    MINOR = "minor"


class MQMCategory(str, Enum):
    MISTRANSLATION = "mistranslation"
    OMISSION = "omission"
    HALLUCINATION = "hallucination"
    SUBJECT_PRONOUN = "subject_pronoun"
    SPEAKER_ATTRIBUTION = "speaker_attribution"
    IDIOM_WSD = "idiom_wsd"
    REGISTER_HONORIFIC = "register_honorific"
    FLUENCY_AWKWARD = "fluency_awkward"


class CorruptionType(str, Enum):
    CLEAN_UNMODIFIED = "clean_unmodified"
    SUBJECT_FLIP = "subject_flip"
    CLAUSE_OMISSION = "clause_omission"
    POLARITY_INVERSION = "polarity_inversion"
    IDIOM_LITERAL_MISTRANSLATION = "idiom_literal_mistranslation"
    HALLUCINATED_DETAIL = "hallucinated_detail"


SEVERITY_PENALTIES: dict[MQMSeverity, float] = {
    MQMSeverity.CRITICAL: 10.0,
    MQMSeverity.MAJOR: 3.0,
    MQMSeverity.MINOR: 1.0,
}

# Categories that must cite an exact Korean substring present in the source paragraph
SOURCE_GROUNDED_CATEGORIES: frozenset[MQMCategory] = frozenset(
    {
        MQMCategory.MISTRANSLATION,
        MQMCategory.OMISSION,
        MQMCategory.SUBJECT_PRONOUN,
        MQMCategory.IDIOM_WSD,
    }
)


def _norm_ws(text: str) -> str:
    return _WS_RE.sub(" ", text.strip())


def _compact_ko(text: str) -> str:
    """Whitespace-stripped form for tolerant Korean spacing checks (e.g. 1930s spacing)."""
    return _WS_RE.sub("", text.strip())


@dataclass(frozen=True)
class MQMErrorSpan:
    """One grounded translation error span inside a multi-paragraph chunk."""

    paragraph_index: int  # 1-indexed paragraph number
    category: MQMCategory
    severity: MQMSeverity
    source_ko: str
    translation_en: str
    explanation: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "paragraph_index": self.paragraph_index,
            "category": self.category.value,
            "severity": self.severity.value,
            "source_ko": self.source_ko,
            "translation_en": self.translation_en,
            "explanation": self.explanation,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> MQMErrorSpan:
        return cls(
            paragraph_index=int(data["paragraph_index"]),
            category=MQMCategory(str(data["category"]).strip().lower()),
            severity=MQMSeverity(str(data["severity"]).strip().lower()),
            source_ko=str(data.get("source_ko", "")).strip(),
            translation_en=str(data.get("translation_en", "")).strip(),
            explanation=str(data.get("explanation", "")).strip(),
        )


@dataclass(frozen=True)
class MQMReport:
    """Verified MQM error audit for a single chunk."""

    case_id: str
    chunk_index: int
    num_paragraphs: int
    errors: tuple[MQMErrorSpan, ...]
    raw_penalty: float
    mqm_score: float  # 0..100 normalized per 10 paragraphs
    critical_count: int
    major_count: int
    minor_count: int
    ungrounded_dropped: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "chunk_index": self.chunk_index,
            "num_paragraphs": self.num_paragraphs,
            "errors": [e.to_dict() for e in self.errors],
            "raw_penalty": self.raw_penalty,
            "mqm_score": self.mqm_score,
            "critical_count": self.critical_count,
            "major_count": self.major_count,
            "minor_count": self.minor_count,
            "ungrounded_dropped": self.ungrounded_dropped,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> MQMReport:
        return cls(
            case_id=str(data["case_id"]),
            chunk_index=int(data["chunk_index"]),
            num_paragraphs=int(data["num_paragraphs"]),
            errors=tuple(MQMErrorSpan.from_dict(e) for e in (data.get("errors") or ())),
            raw_penalty=float(data["raw_penalty"]),
            mqm_score=float(data["mqm_score"]),
            critical_count=int(data["critical_count"]),
            major_count=int(data["major_count"]),
            minor_count=int(data["minor_count"]),
            ungrounded_dropped=int(data.get("ungrounded_dropped", 0)),
        )


def verify_and_score_mqm_spans(
    *,
    case_id: str,
    chunk_index: int,
    source_paragraphs: Sequence[str],
    translation_paragraphs: Sequence[str],
    candidate_errors: Sequence[MQMErrorSpan],
) -> MQMReport:
    """Filter out ungrounded / out-of-range spans and compute bounded MQM score."""
    n = len(source_paragraphs)
    if n == 0:
        raise ValueError("source_paragraphs must be non-empty")
    if len(translation_paragraphs) != n:
        raise ValueError(
            f"translation_paragraphs ({len(translation_paragraphs)}) != source_paragraphs ({n})"
        )

    verified: list[MQMErrorSpan] = []
    dropped = 0
    for err in candidate_errors:
        if not (1 <= err.paragraph_index <= n):
            dropped += 1
            continue
        src_p = source_paragraphs[err.paragraph_index - 1]
        if err.category in SOURCE_GROUNDED_CATEGORIES:
            if not err.source_ko:
                dropped += 1
                continue
            if _compact_ko(err.source_ko) not in _compact_ko(src_p):
                dropped += 1
                continue
        verified.append(err)

    raw_pen = sum(SEVERITY_PENALTIES[e.severity] for e in verified)
    # Normalize penalty to a 10-paragraph equivalent scale so 6-para and 12-para chunks are comparable
    norm_pen = raw_pen * (10.0 / float(n))
    mqm_score = round(max(0.0, 100.0 - norm_pen), 2)

    crit = sum(1 for e in verified if e.severity == MQMSeverity.CRITICAL)
    maj = sum(1 for e in verified if e.severity == MQMSeverity.MAJOR)
    mino = sum(1 for e in verified if e.severity == MQMSeverity.MINOR)
    return MQMReport(
        case_id=case_id,
        chunk_index=chunk_index,
        num_paragraphs=n,
        errors=tuple(verified),
        raw_penalty=round(raw_pen, 2),
        mqm_score=mqm_score,
        critical_count=crit,
        major_count=maj,
        minor_count=mino,
        ungrounded_dropped=dropped,
    )


def build_mqm_audit_prompt(
    source_paragraphs: Sequence[str],
    translation_paragraphs: Sequence[str],
    *,
    prev_tail: Sequence[str] = (),
) -> tuple[str, str]:
    """Build a strict source-grounded MQM error-span audit prompt."""
    if not source_paragraphs:
        raise ValueError("source_paragraphs must be non-empty")
    if len(translation_paragraphs) != len(source_paragraphs):
        raise ValueError("translation_paragraphs length must match source_paragraphs")

    cats = ", ".join(c.value for c in MQMCategory)
    sevs = ", ".join(s.value for s in MQMSeverity)
    sys_prompt = (
        "You are a strict Korean-to-English literary MQM translation auditor.\n"
        "Compare every numbered English paragraph against the Korean source and list ONLY genuine, "
        "concrete defects — do NOT flag valid literary paraphrases.\n"
        f"Valid categories: {cats}.\n"
        f"Valid severities: {sevs}.\n"
        "Severity guide:\n"
        "- critical (-10): wrong meaning/polarity, swapped subject/speaker, hallucinated proper name, dropped key clause/fact.\n"
        "- major (-3): clear lexical/idiom error, dropped modifier/detail, wrong gender/honorific register.\n"
        "- minor (-1): slight awkwardness, minor unnatural phrasing, tiny nuance drift.\n"
        "GROUNDING RULE: For every defect, `source_ko` MUST be copied verbatim from the referenced Korean paragraph.\n"
        "Return ONLY valid JSON with exact schema:\n"
        '{"errors": [{"paragraph_index": 1, "category": "...", "severity": "...", '
        '"source_ko": "<exact substring from Korean [i]>", "translation_en": "<offending English span or EMPTY>", '
        '"explanation": "<brief reason>"}]}\n'
        'If the translation has zero real defects, return {"errors": []}.'
    )
    lines: list[str] = []
    if prev_tail:
        lines.append("Previous English context (read-only):")
        for p in prev_tail:
            lines.append(f"  {p}")
        lines.append("")
    lines.append("Korean Source:")
    for i, src in enumerate(source_paragraphs, start=1):
        lines.append(f"[{i}] {src}")
    lines.append("\nEnglish Translation to Audit:")
    for i, tr in enumerate(translation_paragraphs, start=1):
        lines.append(f"[{i}] {tr}")
    lines.append("\nReturn strictly JSON.")
    return sys_prompt, "\n".join(lines)


def parse_mqm_audit_response(raw_text: str) -> list[MQMErrorSpan]:
    """Parse strict JSON error-span array from an MQM auditor response."""
    cleaned = _CODE_FENCE_RE.sub("", raw_text.strip()).strip()
    m = _JSON_OBJ_RE.search(cleaned)
    if not m:
        raise ValueError(f"No JSON object found in MQM response: {raw_text[:120]!r}")
    obj = json.loads(m.group(0))
    raw_errors = obj.get("errors")
    if not isinstance(raw_errors, list):
        raise ValueError("MQM JSON response missing 'errors' list")
    spans: list[MQMErrorSpan] = []
    for item in raw_errors:
        if not isinstance(item, Mapping):
            continue
        try:
            spans.append(MQMErrorSpan.from_dict(item))
        except (KeyError, ValueError, TypeError):
            # Ignore malformed enum entries rather than crashing whole batch
            continue
    return spans


@dataclass(frozen=True)
class CorruptionChallengeItem:
    """One paired clean-vs-corrupted passage for judge calibration."""

    item_id: str
    domain: str
    corruption_type: CorruptionType
    corrupted_paragraph_index: int  # 1-indexed (0 for CLEAN_UNMODIFIED)
    source_paragraphs: tuple[str, ...]
    clean_paragraphs: tuple[str, ...]
    corrupted_paragraphs: tuple[str, ...]
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "item_id": self.item_id,
            "domain": self.domain,
            "corruption_type": self.corruption_type.value,
            "corrupted_paragraph_index": self.corrupted_paragraph_index,
            "source_paragraphs": list(self.source_paragraphs),
            "clean_paragraphs": list(self.clean_paragraphs),
            "corrupted_paragraphs": list(self.corrupted_paragraphs),
            "description": self.description,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CorruptionChallengeItem:
        return cls(
            item_id=str(data["item_id"]),
            domain=str(data.get("domain", "")),
            corruption_type=CorruptionType(str(data["corruption_type"]).strip().lower()),
            corrupted_paragraph_index=int(data["corrupted_paragraph_index"]),
            source_paragraphs=tuple(str(p) for p in data["source_paragraphs"]),
            clean_paragraphs=tuple(str(p) for p in data["clean_paragraphs"]),
            corrupted_paragraphs=tuple(str(p) for p in data["corrupted_paragraphs"]),
            description=str(data.get("description", "")),
        )


def verify_corruption_item(item: CorruptionChallengeItem) -> list[str]:
    """Check invariants of a controlled semantic corruption test item."""
    errors: list[str] = []
    n = len(item.source_paragraphs)
    if n == 0:
        errors.append("source_paragraphs must be non-empty")
    if len(item.clean_paragraphs) != n:
        errors.append("clean_paragraphs length mismatch")
    if len(item.corrupted_paragraphs) != n:
        errors.append("corrupted_paragraphs length mismatch")
    if item.corruption_type == CorruptionType.CLEAN_UNMODIFIED:
        if item.corrupted_paragraph_index != 0:
            errors.append("CLEAN_UNMODIFIED must have corrupted_paragraph_index == 0")
        if item.clean_paragraphs != item.corrupted_paragraphs:
            errors.append("CLEAN_UNMODIFIED must have clean_paragraphs == corrupted_paragraphs")
    else:
        if not (1 <= item.corrupted_paragraph_index <= n):
            errors.append(f"corrupted_paragraph_index {item.corrupted_paragraph_index} out of 1..{n}")
        elif item.clean_paragraphs[item.corrupted_paragraph_index - 1] == item.corrupted_paragraphs[item.corrupted_paragraph_index - 1]:
            errors.append("corrupted paragraph is identical to clean paragraph")
        # Ensure all other paragraphs are strictly untouched so the corruption is surgical
        for idx in range(n):
            if idx + 1 != item.corrupted_paragraph_index and item.clean_paragraphs[idx] != item.corrupted_paragraphs[idx]:
                errors.append(f"non-target paragraph {idx + 1} modified in corruption item {item.item_id}")
                break
    return errors


def evaluate_judge_calibration(
    items: Sequence[CorruptionChallengeItem],
    clean_scores: Sequence[float],
    corrupted_scores: Sequence[float],
    corrupted_flagged_paragraphs: Sequence[Sequence[int]] | None = None,
) -> dict[str, Any]:
    """Measure how reliably a judge distinguishes clean translations from surgical semantic corruptions."""
    if not (len(items) == len(clean_scores) == len(corrupted_scores)):
        raise ValueError("items, clean_scores, and corrupted_scores must have equal length")

    corrupt_indices = [i for i, it in enumerate(items) if it.corruption_type != CorruptionType.CLEAN_UNMODIFIED]
    if not corrupt_indices:
        raise ValueError("At least one corrupted item is required")

    detected = 0
    ties = 0
    missed = 0
    deltas: list[float] = []
    by_type: dict[str, list[bool]] = {}
    localized_hits = 0
    localized_total = 0

    for i in corrupt_indices:
        it = items[i]
        delta = float(clean_scores[i]) - float(corrupted_scores[i])
        deltas.append(delta)
        won = delta > 1e-6
        if won:
            detected += 1
        elif abs(delta) <= 1e-6:
            ties += 1
        else:
            missed += 1
        by_type.setdefault(it.corruption_type.value, []).append(won)

        if corrupted_flagged_paragraphs is not None:
            localized_total += 1
            if it.corrupted_paragraph_index in set(corrupted_flagged_paragraphs[i]):
                localized_hits += 1

    total = len(corrupt_indices)
    return {
        "corrupted_items": total,
        "detection_rate_pct": round(100.0 * detected / total, 1),
        "tie_rate_pct": round(100.0 * ties / total, 1),
        "miss_rate_pct": round(100.0 * missed / total, 1),
        "mean_score_drop": round(statistics.mean(deltas), 2),
        "median_score_drop": round(statistics.median(deltas), 2),
        "localization_recall_pct": (
            round(100.0 * localized_hits / localized_total, 1) if localized_total else None
        ),
        "by_corruption_type": {
            k: {
                "n": len(v),
                "detection_rate_pct": round(100.0 * sum(v) / len(v), 1),
            }
            for k, v in sorted(by_type.items())
        },
    }
