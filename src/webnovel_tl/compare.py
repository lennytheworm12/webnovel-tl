"""Glossary adherence metrics and Markdown comparison reporting."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Literal

from webnovel_tl.ir import ComparisonDocument, assert_valid_document

TrackName = Literal["mtl", "human", "candidate"]
_TRACKS: tuple[TrackName, ...] = ("mtl", "candidate", "human")


@dataclass(frozen=True)
class MissedTerm:
    """Occurrence where a glossary source term appeared in raw but target was absent."""

    segment_index: int
    source: str
    expected_target: str


@dataclass(frozen=True)
class GlossaryCheckResult:
    """Summary of glossary term adherence across a single translation track."""

    total_hits: int
    matched_hits: int
    missed: tuple[MissedTerm, ...]

    @property
    def adherence_rate(self) -> float | None:
        """Return matched/total ratio, or None when no glossary terms appeared in raw."""
        if self.total_hits == 0:
            return None
        return self.matched_hits / self.total_hits


@dataclass(frozen=True)
class TrackStats:
    """Aggregate coverage, character length, and glossary stats for one track."""

    present_count: int
    avg_chars: float
    glossary: GlossaryCheckResult


@dataclass(frozen=True)
class CaseMetrics:
    """Computed metrics across all translation tracks and error tags for a document."""

    segment_count: int
    avg_raw_chars: float
    mtl: TrackStats
    human: TrackStats
    candidate: TrackStats
    error_tag_counts: dict[str, int]


def check_glossary_adherence(doc: ComparisonDocument, track: TrackName) -> GlossaryCheckResult:
    """Check whether glossary targets appear whenever their source terms appear in raw."""
    total_hits = 0
    matched_hits = 0
    missed: list[MissedTerm] = []

    for seg in doc.segments:
        text: str | None = getattr(seg, track)
        if not text:
            continue
        folded_text = text.casefold()
        for entry in doc.glossary:
            if entry.source in seg.raw:
                total_hits += 1
                if entry.target.casefold() in folded_text:
                    matched_hits += 1
                else:
                    missed.append(
                        MissedTerm(
                            segment_index=seg.index,
                            source=entry.source,
                            expected_target=entry.target,
                        )
                    )

    return GlossaryCheckResult(
        total_hits=total_hits,
        matched_hits=matched_hits,
        missed=tuple(missed),
    )


def _compute_track_stats(doc: ComparisonDocument, track: TrackName) -> TrackStats:
    texts = [getattr(seg, track) for seg in doc.segments if getattr(seg, track)]
    present_count = len(texts)
    avg_chars = sum(len(t) for t in texts) / present_count if present_count else 0.0
    return TrackStats(
        present_count=present_count,
        avg_chars=avg_chars,
        glossary=check_glossary_adherence(doc, track),
    )


def compute_metrics(doc: ComparisonDocument) -> CaseMetrics:
    """Verify the document and compute summary metrics for all tracks and error tags."""
    assert_valid_document(doc)
    seg_count = len(doc.segments)
    avg_raw_chars = sum(len(s.raw) for s in doc.segments) / seg_count if seg_count else 0.0

    tag_counter: Counter[str] = Counter()
    for seg in doc.segments:
        for tag in seg.error_tags:
            tag_counter[tag.value] += 1

    return CaseMetrics(
        segment_count=seg_count,
        avg_raw_chars=avg_raw_chars,
        mtl=_compute_track_stats(doc, "mtl"),
        human=_compute_track_stats(doc, "human"),
        candidate=_compute_track_stats(doc, "candidate"),
        error_tag_counts=dict(sorted(tag_counter.items())),
    )


def _format_adherence(glossary: GlossaryCheckResult) -> str:
    rate = glossary.adherence_rate
    if rate is None:
        return "n/a (0 hits)"
    return f"{glossary.matched_hits}/{glossary.total_hits} ({rate * 100:.1f}%)"


def render_markdown_report(
    doc: ComparisonDocument, *, max_segments: int | None = None
) -> str:
    """Render a side-by-side Markdown comparison and glossary diagnostics report."""
    metrics = compute_metrics(doc)
    lines: list[str] = [
        f"# Comparison Report: `{doc.case_id}`",
        "",
        f"- **Source Language:** `{doc.source_lang.value}`",
        f"- **Genre:** {doc.genre or '_unspecified_'}",
        f"- **Segments:** {metrics.segment_count} (avg raw length: {metrics.avg_raw_chars:.1f} chars)",
    ]
    if doc.prev_summary:
        lines.extend(["", "## Previous Context Summary", "", doc.prev_summary])

    lines.extend(
        [
            "",
            "## Track Summary",
            "",
            "| Track | Coverage | Avg Chars | Glossary Adherence |",
            "| --- | --- | --- | --- |",
        ]
    )
    track_labels = {"mtl": "MTL", "candidate": "Candidate", "human": "Human"}
    for track in _TRACKS:
        stats: TrackStats = getattr(metrics, track)
        coverage = f"{stats.present_count}/{metrics.segment_count}"
        lines.append(
            f"| {track_labels[track]} | {coverage} | {stats.avg_chars:.1f} | "
            f"{_format_adherence(stats.glossary)} |"
        )

    if doc.glossary:
        lines.extend(
            [
                "",
                "## Glossary",
                "",
                "| Source | Target | Category | Notes |",
                "| --- | --- | --- | --- |",
            ]
        )
        for entry in doc.glossary:
            lines.append(
                f"| {entry.source} | {entry.target} | {entry.category or '-'} | {entry.notes or '-'} |"
            )

        missed_lines: list[str] = []
        for track in _TRACKS:
            stats = getattr(metrics, track)
            for miss in stats.glossary.missed:
                missed_lines.append(
                    f"- **{track_labels[track]}** segment {miss.segment_index}: "
                    f"`{miss.source}` expected `{miss.expected_target}`"
                )
        if missed_lines:
            lines.extend(["", "### Missed Glossary Terms", "", *missed_lines])

    if metrics.error_tag_counts:
        lines.extend(
            [
                "",
                "## Error Tag Summary",
                "",
                "| Error Tag | Count |",
                "| --- | --- |",
            ]
        )
        for tag, count in metrics.error_tag_counts.items():
            lines.append(f"| `{tag}` | {count} |")

    lines.extend(["", "## Segments", ""])
    segments_to_show = (
        doc.segments[:max_segments] if max_segments is not None else doc.segments
    )
    for seg in segments_to_show:
        lines.append(f"### Segment {seg.index}")
        lines.append("")
        lines.append(f"- **Raw:** {seg.raw}")
        if seg.mtl is not None:
            lines.append(f"- **MTL:** {seg.mtl}")
        if seg.candidate is not None:
            lines.append(f"- **Candidate:** {seg.candidate}")
        if seg.human is not None:
            lines.append(f"- **Human:** {seg.human}")
        if seg.error_tags:
            tag_list = ", ".join(f"`{t.value}`" for t in seg.error_tags)
            lines.append(f"- **Tags:** {tag_list}")
        if seg.notes:
            lines.append(f"- **Notes:** {seg.notes}")
        lines.append("")

    remaining = len(doc.segments) - len(segments_to_show)
    if remaining > 0:
        lines.append(f"_({remaining} additional segment(s) omitted via `--max-segments`)_")
        lines.append("")

    return "\n".join(lines)
