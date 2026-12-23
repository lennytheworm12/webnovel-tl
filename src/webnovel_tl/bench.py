"""Deterministic translation benchmarks: chrF++ scoring and webnovel failure detectors."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, Sequence

from webnovel_tl.compare import GlossaryCheckResult, TrackName, check_glossary_adherence
from webnovel_tl.ir import ComparisonDocument, assert_valid_document

_WORD_TOKEN_RE = re.compile(r"\w+|[^\w\s]")
_HANJA_PAREN_RAW_RE = re.compile(r"[\uac00-\ud7a3]+\([\u4e00-\u9fff]+\)")
_EN_PAREN_GLOSS_RE = re.compile(r"\b[A-Za-z][A-Za-z'-]*\s*\([A-Za-z][A-Za-z\s'-]{1,24}\)")
_HANJA_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")
_CJK_OR_HANGUL_RE = re.compile(r"[\uac00-\ud7a3\u4e00-\u9fff]")
_LITERAL_SFX_LINE_RE = re.compile(
    r"^(?:Startled|Shiver|Flinch|Tremble|Shudder|Gasp|Thump|Stunned)!$",
    re.IGNORECASE | re.MULTILINE,
)
_LITERAL_SFX_INLINE_RE = re.compile(
    r"(?:^|[.!?]\s+)(?:Startled|Shiver|Flinch|Tremble|Shudder|Gasp|Thump|Stunned)!",
    re.IGNORECASE,
)
_DANGLING_CONJ_RE = re.compile(r",\s*(?:but|so)\s*\.", re.IGNORECASE)
_REPETITION_CHAR_UNIT_RE = re.compile(
    r"([A-Za-z0-9]{1,6})(?:[-\s]*\1){7,}",
    re.IGNORECASE,
)
_REPETITION_PHRASE_RE = re.compile(
    r"\b([A-Za-z0-9']+(?:\s+[A-Za-z0-9']+){2,6})(?:[\s,;:-]+\1){3,}\b",
    re.IGNORECASE,
)


def _extract_ngrams(tokens: Sequence[str] | str, n: int) -> Counter[tuple[str, ...] | str]:
    if len(tokens) < n:
        return Counter()
    return Counter(tokens[i : i + n] for i in range(len(tokens) - n + 1))


def _corpus_chrf_counts(
    hypotheses: Sequence[str],
    references: Sequence[str],
    *,
    char_order: int,
    word_order: int,
    beta: float,
) -> float:
    if len(hypotheses) != len(references):
        raise ValueError(
            f"hypotheses ({len(hypotheses)}) and references ({len(references)}) length mismatch"
        )
    if not hypotheses:
        return 0.0
    if char_order < 1:
        raise ValueError(f"char_order must be >= 1, got {char_order}")
    if word_order < 0:
        raise ValueError(f"word_order must be >= 0, got {word_order}")
    if beta <= 0:
        raise ValueError(f"beta must be > 0, got {beta}")

    if all(not h and not r for h, r in zip(hypotheses, references)):
        return 100.0

    char_totals: list[list[int]] = [[0, 0, 0] for _ in range(char_order)]
    word_totals: list[list[int]] = [[0, 0, 0] for _ in range(word_order)]

    for hyp, ref in zip(hypotheses, references):
        hyp_chars = "".join(hyp.split())
        ref_chars = "".join(ref.split())
        for order_idx in range(char_order):
            n = order_idx + 1
            h_ng = _extract_ngrams(hyp_chars, n)
            r_ng = _extract_ngrams(ref_chars, n)
            matched = sum((h_ng & r_ng).values())
            char_totals[order_idx][0] += matched
            char_totals[order_idx][1] += sum(h_ng.values())
            char_totals[order_idx][2] += sum(r_ng.values())

        hyp_words = tuple(_WORD_TOKEN_RE.findall(hyp))
        ref_words = tuple(_WORD_TOKEN_RE.findall(ref))
        for order_idx in range(word_order):
            n = order_idx + 1
            h_ng = _extract_ngrams(hyp_words, n)
            r_ng = _extract_ngrams(ref_words, n)
            matched = sum((h_ng & r_ng).values())
            word_totals[order_idx][0] += matched
            word_totals[order_idx][1] += sum(h_ng.values())
            word_totals[order_idx][2] += sum(r_ng.values())

    precisions: list[float] = []
    recalls: list[float] = []
    for matched, h_sum, r_sum in [*char_totals, *word_totals]:
        if h_sum == 0 and r_sum == 0:
            continue
        precisions.append(matched / h_sum if h_sum > 0 else 0.0)
        recalls.append(matched / r_sum if r_sum > 0 else 0.0)

    if not precisions:
        return 0.0

    avg_p = sum(precisions) / len(precisions)
    avg_r = sum(recalls) / len(recalls)
    beta_sq = beta * beta
    denom = beta_sq * avg_p + avg_r
    if denom == 0.0:
        return 0.0
    return 100.0 * (1.0 + beta_sq) * avg_p * avg_r / denom


def chrf_score(
    hypothesis: str,
    reference: str,
    *,
    char_order: int = 6,
    word_order: int = 2,
    beta: float = 2.0,
) -> float:
    """Compute sentence-level chrF++ score in [0.0, 100.0]."""
    return _corpus_chrf_counts(
        [hypothesis],
        [reference],
        char_order=char_order,
        word_order=word_order,
        beta=beta,
    )


def corpus_chrf(
    hypotheses: Sequence[str],
    references: Sequence[str],
    *,
    char_order: int = 6,
    word_order: int = 2,
    beta: float = 2.0,
) -> float:
    """Compute corpus-level chrF++ score in [0.0, 100.0] over paired sequences."""
    return _corpus_chrf_counts(
        hypotheses,
        references,
        char_order=char_order,
        word_order=word_order,
        beta=beta,
    )


def has_hanja_parenthetical(raw: str) -> bool:
    """Return True when raw Korean text contains a Hangul(Hanja) inline annotation."""
    return _HANJA_PAREN_RAW_RE.search(raw) is not None


def detect_hanja_paren_leaks(raw: str, translation: str) -> bool:
    """Detect leaked Hanja characters or duplicate English parenthetical glosses."""
    if not has_hanja_parenthetical(raw):
        return False
    return (
        _EN_PAREN_GLOSS_RE.search(translation) is not None
        or _HANJA_CHAR_RE.search(translation) is not None
    )


def detect_literal_sfx(translation: str) -> bool:
    """Detect robotic standalone SFX exclamations like 'Startled!' or 'Shiver!'."""
    return (
        _LITERAL_SFX_LINE_RE.search(translation.strip()) is not None
        or _LITERAL_SFX_INLINE_RE.search(translation) is not None
    )


def detect_dangling_conjunction(translation: str) -> bool:
    """Detect Korean-style trailing clause conjunctions ending a sentence (', but.')."""
    return _DANGLING_CONJ_RE.search(translation) is not None


def detect_untranslated_cjk(translation: str) -> bool:
    """Detect untranslated Hangul or Hanja/CJK characters in English output."""
    return _CJK_OR_HANGUL_RE.search(translation) is not None


def detect_repetition_loop(translation: str) -> bool:
    """Detect degenerate decoding repetition loops like 'Ee-e-e-e-e...' or repeated phrases."""
    return (
        _REPETITION_CHAR_UNIT_RE.search(translation) is not None
        or _REPETITION_PHRASE_RE.search(translation) is not None
    )


@dataclass(frozen=True)
class TagScore:
    """Per-error-tag segment count and chrF++ score on a benchmark track."""

    tag: str
    count: int
    chrf_pp: float | None


@dataclass(frozen=True)
class BenchmarkReport:
    """Full automated quality and error-detector report for a single translation track."""

    case_id: str
    track: TrackName
    segment_count: int
    evaluated_count: int
    chrf_pp: float | None
    glossary: GlossaryCheckResult
    hanja_source_count: int
    hanja_paren_leak_count: int
    literal_sfx_count: int
    dangling_conjunction_count: int
    untranslated_cjk_count: int
    by_tag: tuple[TagScore, ...]
    repetition_loop_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Serialize report metrics to a JSON-friendly dictionary."""
        return {
            "case_id": self.case_id,
            "track": self.track,
            "segment_count": self.segment_count,
            "evaluated_count": self.evaluated_count,
            "chrf_pp": round(self.chrf_pp, 2) if self.chrf_pp is not None else None,
            "glossary": {
                "matched_hits": self.glossary.matched_hits,
                "total_hits": self.glossary.total_hits,
                "adherence_rate": (
                    round(self.glossary.adherence_rate, 4)
                    if self.glossary.adherence_rate is not None
                    else None
                ),
                "missed": [
                    {
                        "segment_index": m.segment_index,
                        "source": m.source,
                        "expected_target": m.expected_target,
                    }
                    for m in self.glossary.missed
                ],
            },
            "detectors": {
                "hanja_source_count": self.hanja_source_count,
                "hanja_paren_leak_count": self.hanja_paren_leak_count,
                "literal_sfx_count": self.literal_sfx_count,
                "dangling_conjunction_count": self.dangling_conjunction_count,
                "untranslated_cjk_count": self.untranslated_cjk_count,
                "repetition_loop_count": self.repetition_loop_count,
            },
            "by_tag": [
                {
                    "tag": t.tag,
                    "count": t.count,
                    "chrf_pp": round(t.chrf_pp, 2) if t.chrf_pp is not None else None,
                }
                for t in self.by_tag
            ],
        }


def evaluate_document(
    doc: ComparisonDocument, track: TrackName = "candidate"
) -> BenchmarkReport:
    """Evaluate a ComparisonDocument track on chrF++, glossary adherence, and detectors."""
    assert_valid_document(doc)

    evaluated_count = 0
    hyps: list[str] = []
    refs: list[str] = []
    hanja_source_count = 0
    hanja_paren_leak_count = 0
    literal_sfx_count = 0
    dangling_conjunction_count = 0
    untranslated_cjk_count = 0
    repetition_loop_count = 0

    tag_groups: dict[str, list[tuple[str | None, str | None]]] = {}

    for seg in doc.segments:
        text: str | None = getattr(seg, track)
        if text:
            evaluated_count += 1
            if seg.human:
                hyps.append(text)
                refs.append(seg.human)
            if has_hanja_parenthetical(seg.raw):
                hanja_source_count += 1
                if detect_hanja_paren_leaks(seg.raw, text):
                    hanja_paren_leak_count += 1
            if detect_literal_sfx(text):
                literal_sfx_count += 1
            if detect_dangling_conjunction(text):
                dangling_conjunction_count += 1
            if detect_untranslated_cjk(text):
                untranslated_cjk_count += 1
            if detect_repetition_loop(text):
                repetition_loop_count += 1

        for tag in seg.error_tags:
            tag_groups.setdefault(tag.value, []).append((text, seg.human))

    chrf_pp = corpus_chrf(hyps, refs) if hyps else None
    glossary = check_glossary_adherence(doc, track)

    by_tag: list[TagScore] = []
    for tag_name in sorted(tag_groups):
        items = tag_groups[tag_name]
        paired = [(h, r) for h, r in items if h and r]
        tag_chrf = (
            corpus_chrf([h for h, _ in paired], [r for _, r in paired])
            if paired
            else None
        )
        by_tag.append(TagScore(tag=tag_name, count=len(items), chrf_pp=tag_chrf))

    return BenchmarkReport(
        case_id=doc.case_id,
        track=track,
        segment_count=len(doc.segments),
        evaluated_count=evaluated_count,
        chrf_pp=chrf_pp,
        glossary=glossary,
        hanja_source_count=hanja_source_count,
        hanja_paren_leak_count=hanja_paren_leak_count,
        literal_sfx_count=literal_sfx_count,
        dangling_conjunction_count=dangling_conjunction_count,
        untranslated_cjk_count=untranslated_cjk_count,
        by_tag=tuple(by_tag),
        repetition_loop_count=repetition_loop_count,
    )


def render_benchmark_markdown(
    doc: ComparisonDocument,
    tracks: Sequence[TrackName] = ("mtl", "candidate"),
) -> str:
    """Render a side-by-side Markdown scoreboard across benchmark tracks."""
    assert_valid_document(doc)
    reports = [evaluate_document(doc, track=t) for t in tracks]

    lines: list[str] = [
        f"# Benchmark Scoreboard: `{doc.case_id}`",
        "",
        f"- **Source Language:** `{doc.source_lang.value}`",
        f"- **Genre:** {doc.genre or '_unspecified_'}",
        f"- **Segments:** {len(doc.segments)}",
        "",
        "## Track Comparison",
        "",
        "| Track | Evaluated | chrF++ | Glossary | Hanja Leaks | Literal SFX | Dangling Conj | Untranslated CJK |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in reports:
        chrf_str = f"{r.chrf_pp:.2f}" if r.chrf_pp is not None else "n/a"
        if r.glossary.adherence_rate is None:
            gloss_str = "n/a"
        else:
            gloss_str = (
                f"{r.glossary.matched_hits}/{r.glossary.total_hits} "
                f"({r.glossary.adherence_rate * 100:.1f}%)"
            )
        hanja_str = f"{r.hanja_paren_leak_count}/{r.hanja_source_count}"
        lines.append(
            f"| `{r.track}` | {r.evaluated_count}/{r.segment_count} | {chrf_str} | {gloss_str} | "
            f"{hanja_str} | {r.literal_sfx_count} | {r.dangling_conjunction_count} | "
            f"{r.untranslated_cjk_count} |"
        )

    all_tags = sorted({t.tag for r in reports for t in r.by_tag})
    if all_tags:
        header_tracks = " | ".join(f"`{r.track}` chrF++" for r in reports)
        sep_tracks = " | ".join("---" for _ in reports)
        lines.extend(
            [
                "",
                "## Score Breakdown by Error Tag",
                "",
                f"| Error Tag | Segments | {header_tracks} |",
                f"| --- | --- | {sep_tracks} |",
            ]
        )
        tag_maps = [{t.tag: t for t in r.by_tag} for r in reports]
        for tag in all_tags:
            count = next(m[tag].count for m in tag_maps if tag in m)
            cells = []
            for m in tag_maps:
                ts = m.get(tag)
                cells.append(f"{ts.chrf_pp:.2f}" if ts and ts.chrf_pp is not None else "n/a")
            lines.append(f"| `{tag}` | {count} | {' | '.join(cells)} |")

    missed_lines: list[str] = []
    for r in reports:
        for m in r.glossary.missed:
            missed_lines.append(
                f"- **`{r.track}`** segment {m.segment_index}: "
                f"`{m.source}` expected `{m.expected_target}`"
            )
    if missed_lines:
        lines.extend(["", "## Missed Glossary Terms", "", *missed_lines])

    return "\n".join(lines) + "\n"
