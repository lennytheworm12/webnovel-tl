#!/usr/bin/env python3
"""Score multiple translation tracks/JSONLs against a reference ComparisonDocument."""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from webnovel_tl.bench import evaluate_document  # noqa: E402
from webnovel_tl.ir import (  # noqa: E402
    ComparisonDocument,
    assert_valid_document,
    dump_jsonl,
    load_jsonl,
)

_SEGMENT_HDR_RE = re.compile(r"^### Segment (\d+)\s*$")
_CANDIDATE_BULLET_RE = re.compile(r"^- \*\*`([^`]+)`:\*\*\s*(.*)$")
_STANDARD_BULLET_RE = re.compile(r"^- \*\*(Raw|MTL|Human):\*\*\s*(.*)$")


def parse_compare_report_tracks(
    report_text: str,
) -> dict[str, dict[int, str]]:
    """Extract {model_id: {segment_index: candidate_text}} from a compare report."""
    marker = "## Side-by-Side Segments"
    pos = report_text.find(marker)
    if pos == -1:
        raise ValueError(f"Could not find {marker!r} section in compare report")

    tracks: dict[str, dict[int, str]] = {}
    current_idx: int | None = None
    active_model: str | None = None
    active_lines: list[str] = []

    def _flush() -> None:
        nonlocal active_model, active_lines
        if current_idx is not None and active_model is not None:
            tracks.setdefault(active_model, {})[current_idx] = "\n".join(active_lines).strip()
        active_model = None
        active_lines = []

    for line in report_text[pos:].splitlines()[1:]:
        seg_m = _SEGMENT_HDR_RE.match(line)
        if seg_m:
            _flush()
            current_idx = int(seg_m.group(1))
            continue
        if current_idx is None:
            continue

        cand_m = _CANDIDATE_BULLET_RE.match(line)
        if cand_m:
            _flush()
            active_model = cand_m.group(1)
            active_lines = [cand_m.group(2)]
            continue

        std_m = _STANDARD_BULLET_RE.match(line)
        if std_m:
            _flush()
            continue

        if active_model is not None and line.strip():
            active_lines.append(line.strip())

    _flush()
    return tracks


def _with_candidates(
    reference: ComparisonDocument, candidates_by_idx: dict[int, str]
) -> ComparisonDocument:
    updated_segments = tuple(
        replace(seg, candidate=candidates_by_idx.get(seg.index))
        for seg in reference.segments
    )
    updated = replace(reference, segments=updated_segments)
    assert_valid_document(updated)
    return updated


def _parse_kv_flag(raw: str, flag_name: str) -> tuple[str, str]:
    if "=" not in raw:
        raise ValueError(f"{flag_name} must be LABEL=VALUE, got {raw!r}")
    left, right = raw.split("=", 1)
    if not left.strip() or not right.strip():
        raise ValueError(f"{flag_name} must have non-empty key and value, got {raw!r}")
    return left.strip(), right.strip()


def _format_glossary(rep: dict[str, Any]) -> str:
    g = rep["glossary"]
    if g["adherence_rate"] is None:
        return "n/a"
    return f"{g['matched_hits']}/{g['total_hits']} ({g['adherence_rate'] * 100:.1f}%)"


def _sanitize_slug(label: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "_", label).strip("_").lower() or "track"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate multiple translation tracks against a reference ComparisonDocument."
    )
    parser.add_argument("--reference-jsonl", required=True, help="Reference JSONL with human/mtl.")
    parser.add_argument(
        "--compare-report-md",
        default=None,
        help="Optional run_chapter_compare.py Markdown report to parse model tracks from.",
    )
    parser.add_argument(
        "--compare-track-label",
        action="append",
        default=[],
        help="Optional MODEL_ID=DISPLAY_LABEL mapping for --compare-report-md tracks.",
    )
    parser.add_argument(
        "--export-compare-dir",
        default=None,
        help="Optional directory to export parsed --compare-report-md tracks as JSONLs.",
    )
    parser.add_argument(
        "--candidate",
        action="append",
        default=[],
        help="Additional candidate JSONL in LABEL=PATH format (repeatable).",
    )
    parser.add_argument(
        "--spotlight-indices",
        default="1,8,9,13,25,31,49,79,117",
        help="Comma-separated segment indices for spotlight comparison.",
    )
    parser.add_argument("--output-md", default=None, help="Optional output Markdown report path.")
    parser.add_argument("--output-json", default=None, help="Optional output JSON summary path.")
    args = parser.parse_args(argv)

    ref_path = Path(args.reference_jsonl)
    ref_doc = load_jsonl(ref_path.read_text(encoding="utf-8-sig"))
    expected_indices = {s.index for s in ref_doc.segments}

    label_overrides = dict(
        _parse_kv_flag(item, "--compare-track-label")
        for item in args.compare_track_label
    )

    scored_tracks: list[tuple[str, ComparisonDocument, dict[str, Any]]] = []
    track_texts: dict[str, dict[int, str]] = {}

    mtl_rep = evaluate_document(ref_doc, track="mtl").to_dict()
    if mtl_rep["evaluated_count"] > 0:
        scored_tracks.append(("mtl", ref_doc, mtl_rep))
        track_texts["mtl"] = {
            seg.index: seg.mtl or "" for seg in ref_doc.segments
        }

    if args.compare_report_md:
        cmp_path = Path(args.compare_report_md)
        parsed_models = parse_compare_report_tracks(cmp_path.read_text(encoding="utf-8"))
        export_dir = Path(args.export_compare_dir) if args.export_compare_dir else None
        if export_dir:
            export_dir.mkdir(parents=True, exist_ok=True)
        for model_id, seg_map in parsed_models.items():
            missing = sorted(expected_indices - set(seg_map))
            if missing:
                raise ValueError(
                    f"Parsed track {model_id!r} missing {len(missing)} segment(s): {missing[:5]}"
                )
            display_label = label_overrides.get(model_id, model_id)
            cand_doc = _with_candidates(ref_doc, seg_map)
            if export_dir:
                short_name = model_id.split("/")[-1]
                slug = _sanitize_slug(f"{ref_doc.case_id}_{short_name}_base")
                (export_dir / f"{slug}.jsonl").write_text(
                    dump_jsonl(cand_doc), encoding="utf-8"
                )
            rep = evaluate_document(cand_doc, track="candidate").to_dict()
            scored_tracks.append((display_label, cand_doc, rep))
            track_texts[display_label] = seg_map

    for item in args.candidate:
        label, cand_path_str = _parse_kv_flag(item, "--candidate")
        cand_doc_raw = load_jsonl(Path(cand_path_str).read_text(encoding="utf-8-sig"))
        cand_map = {
            seg.index: (seg.candidate or "")
            for seg in cand_doc_raw.segments
        }
        missing = sorted(expected_indices - set(cand_map))
        if missing:
            raise ValueError(
                f"Candidate {label!r} missing {len(missing)} segment(s): {missing[:5]}"
            )
        cand_doc = _with_candidates(ref_doc, cand_map)
        rep = evaluate_document(cand_doc, track="candidate").to_dict()
        scored_tracks.append((label, cand_doc, rep))
        track_texts[label] = cand_map

    lines: list[str] = [
        f"# Multi-Track Benchmark: `{ref_doc.case_id}`",
        "",
        f"- **Segments:** {len(ref_doc.segments)}",
        f"- **Reference Human Segments:** {sum(1 for s in ref_doc.segments if s.human)}",
        "",
        "## Leaderboard",
        "",
        "| Track | Evaluated | chrF++ | Glossary | Hanja Leaks | Literal SFX | Dangling Conj | Untranslated CJK | Repetition Loops |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for label, _doc, rep in scored_tracks:
        d = rep["detectors"]
        chrf_str = f"{rep['chrf_pp']:.2f}" if rep["chrf_pp"] is not None else "n/a"
        lines.append(
            f"| `{label}` | {rep['evaluated_count']}/{rep['segment_count']} | {chrf_str} | "
            f"{_format_glossary(rep)} | {d['hanja_paren_leak_count']}/{d['hanja_source_count']} | "
            f"{d['literal_sfx_count']} | {d['dangling_conjunction_count']} | "
            f"{d['untranslated_cjk_count']} | {d['repetition_loop_count']} |"
        )

    missed_lines: list[str] = []
    for label, _doc, rep in scored_tracks:
        for m in rep["glossary"]["missed"]:
            missed_lines.append(
                f"- **`{label}`** segment {m['segment_index']}: "
                f"`{m['source']}` expected `{m['expected_target']}`"
            )
    if missed_lines:
        lines.extend(["", "## Missed Glossary Terms", "", *missed_lines])

    spotlight_indices = [
        int(tok.strip())
        for tok in args.spotlight_indices.split(",")
        if tok.strip()
    ]
    valid_spotlight = [idx for idx in spotlight_indices if idx in expected_indices]
    seg_by_idx = {s.index: s for s in ref_doc.segments}
    if valid_spotlight:
        lines.extend(["", "## Spotlight Segments", ""])
        for idx in valid_spotlight:
            seg = seg_by_idx[idx]
            lines.append(f"### Segment {idx}")
            lines.append("")
            lines.append(f"- **Raw:** {seg.raw}")
            if seg.human:
                lines.append(f"- **Reference (`human`):** {seg.human}")
            for label, _doc, _rep in scored_tracks:
                lines.append(f"- **`{label}`:** {track_texts[label].get(idx, '')}")
            lines.append("")

    md_output = "\n".join(lines).rstrip() + "\n"
    json_payload = {
        "case_id": ref_doc.case_id,
        "segment_count": len(ref_doc.segments),
        "tracks": {label: rep for label, _doc, rep in scored_tracks},
    }

    if args.output_md:
        out_md = Path(args.output_md)
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(md_output, encoding="utf-8")
    if args.output_json:
        out_json = Path(args.output_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(
            json.dumps(json_payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    print(md_output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
