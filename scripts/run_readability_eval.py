#!/usr/bin/env python3
"""Two-layer Readability Eval: static anti-slop checks + gemini-decision-1 rubric & pairwise A/B."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
_SCRIPTS_DIR = Path(__file__).resolve().parent
for _p in (str(_SRC_DIR), str(_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from run_gemini_bench import load_api_key  # noqa: E402
from webnovel_tl import (  # noqa: E402
    ComparisonDocument,
    evaluate_document,
    evaluate_static_readability,
    load_jsonl,
)
from webnovel_tl.judge import (  # noqa: E402
    DEFAULT_DECISION_MODEL,
    GeminiDecisionBackend,
    PairwiseReport,
    RubricReport,
    evaluate_pairwise_against_anchor,
    evaluate_track_rubric,
)


def _parse_kv(raw: str) -> tuple[str, str]:
    if "=" not in raw:
        raise ValueError(f"--candidate must be LABEL=PATH, got {raw!r}")
    left, right = raw.split("=", 1)
    if not left.strip() or not right.strip():
        raise ValueError(f"--candidate must have non-empty label and path: {raw!r}")
    return left.strip(), right.strip()


def _render_markdown(
    *,
    case_id: str,
    segment_count: int,
    anchor_label: str,
    static_only: bool,
    rubric_mode: str,
    context_tail: int,
    rows: list[dict[str, Any]],
    api_stats: dict[str, Any],
) -> str:
    lines: list[str] = [
        f"# Two-Layer Readability Benchmark: `{case_id}`",
        "",
        f"- **Segments:** {segment_count}",
        f"- **Rubric Mode:** `{rubric_mode}` (`context_tail={context_tail}`)",
        f"- **Anchor Track (Pairwise A/B):** `{anchor_label}`" if not static_only else "- **Mode:** Static readability only",
    ]
    if not static_only:
        judge_label = api_stats.get("judge_model", DEFAULT_DECISION_MODEL)
        lines.append(
            f"- **`{judge_label}` Usage:** {api_stats['requests']} requests | "
            f"{api_stats['total_input_tokens']:,} input tokens (0 output tokens) | "
            f"est. cost `${api_stats['estimated_cost_usd']:.4f}`"
        )
    lines.extend(["", "## Layer 1: Static Readability & Consistency", ""])
    lines.append(
        "| Track | chrF++ | Glossary | Static Score | Hard Leaks | Rom SFX | Pron Err | Quotes | Outlier | Tense Drift | Slop | MATTR |"
    )
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")

    for row in rows:
        st = row["static"]
        g_str = (
            f"{st['glossary_matched']}/{st['glossary_total']} ({st['glossary_adherence_rate'] * 100:.1f}%)"
            if st["glossary_adherence_rate"] is not None
            else "n/a"
        )
        hard = (
            st["hanja_paren_leak_count"]
            + st["literal_sfx_count"]
            + st["untranslated_cjk_count"]
            + st["repetition_loop_count"]
        )
        chrf_str = f"{row['chrf_pp']:.2f}" if row["chrf_pp"] is not None else "n/a"
        lines.append(
            f"| `{row['label']}` | {chrf_str} | {g_str} | {st['static_score']:.2f} | {hard} | "
            f"{st['romanized_sfx_count']} | {st['pronoun_gender_mismatch_count']} | "
            f"{st['unbalanced_quote_count']} | {st['length_outlier_count']} | "
            f"{st['narration_tense_drift']:.3f} | {st['slop_phrase_count']} | {st['mattr']:.3f} |"
        )

    if not static_only:
        judge_label = api_stats.get("judge_model", DEFAULT_DECISION_MODEL)
        lines.extend(
            [
                "",
                f"## Layer 2: Calibrated `{judge_label}` Rubric & Pairwise vs. `{anchor_label}`",
                "",
            ]
        )
        if rubric_mode == "continuity":
            lines.append(
                f"| Track | Judge (0-100) | Continuity (1-5) | Fluency (1-5) | Voice (1-5) | Complete (1-5) | Win% vs `{anchor_label}` [95% CI] | Pos Bias Δ |"
            )
            lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
            for row in rows:
                rub = row["rubric"]
                pw = row["pairwise"]
                ci_str = f"[{pw['ci_low']:.1f}–{pw['ci_high']:.1f}%]"
                lines.append(
                    f"| `{row['label']}` | **{rub['judge_score']:.2f}** | "
                    f"{rub['cross_chunk_continuity']:.2f} | {rub['english_fluency']:.2f} | "
                    f"{rub['dialogue_voice']:.2f} | {rub['completeness_subtext']:.2f} | "
                    f"**{pw['win_rate']:.1f}%** {ci_str} | {pw['position_bias_delta']:+.1f}% |"
                )
        else:
            lines.append(
                f"| Track | Judge (0-100) | Idiom (1-5) | Fluency (1-5) | Voice (1-5) | Pron/Tense % | No-Omit % | Win% vs `{anchor_label}` [95% CI] | Pos Bias Δ |"
            )
            lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
            for row in rows:
                rub = row["rubric"]
                pw = row["pairwise"]
                ci_str = f"[{pw['ci_low']:.1f}–{pw['ci_high']:.1f}%]"
                lines.append(
                    f"| `{row['label']}` | **{rub['judge_score']:.2f}** | {rub['idiom_fidelity']:.2f} | "
                    f"{rub['english_fluency']:.2f} | {rub['dialogue_voice']:.2f} | "
                    f"{rub['pronoun_tense_ok'] * 100:.1f}% | {rub['no_omission_hallucination'] * 100:.1f}% | "
                    f"**{pw['win_rate']:.1f}%** {ci_str} | {pw['position_bias_delta']:+.1f}% |"
                )

    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Layer 1 static + Layer 2 Decision API eval.")
    parser.add_argument("--reference-jsonl", required=True)
    parser.add_argument("--candidate", action="append", default=[], help="LABEL=PATH (repeatable)")
    parser.add_argument("--include-human", action="store_true")
    parser.add_argument("--anchor", default="Qwen3-8B Base")
    parser.add_argument("--rubric-mode", choices=["standard", "continuity"], default="standard")
    parser.add_argument("--context-tail", type=int, default=0)
    parser.add_argument("--chunk-size", type=int, default=12)
    parser.add_argument("--max-workers", type=int, default=4)
    parser.add_argument("--static-only", action="store_true")
    parser.add_argument("--judge-model", default=DEFAULT_DECISION_MODEL)
    parser.add_argument("--env-file", default=str(_REPO_ROOT / ".env"))
    parser.add_argument("--output-md", default=None)
    parser.add_argument("--output-json", default=None)
    args = parser.parse_args(argv)

    ref_doc = load_jsonl(Path(args.reference_jsonl).read_text(encoding="utf-8-sig"))
    expected_indices = {s.index for s in ref_doc.segments}
    raw_segments = [s.raw for s in ref_doc.segments]

    tracks: list[tuple[str, ComparisonDocument, str]] = []
    if any(s.mtl for s in ref_doc.segments):
        tracks.append(("mtl", ref_doc, "mtl"))
    if args.include_human and any(s.human for s in ref_doc.segments):
        tracks.append(("human", ref_doc, "human"))

    for item in args.candidate:
        label, cand_path = _parse_kv(item)
        cand_doc_raw = load_jsonl(Path(cand_path).read_text(encoding="utf-8-sig"))
        cand_map = {s.index: (s.candidate or "") for s in cand_doc_raw.segments}
        missing = sorted(expected_indices - set(cand_map))
        if missing:
            raise ValueError(f"Track {label!r} missing {len(missing)} segment(s): {missing[:5]}")
        merged = replace(
            ref_doc,
            segments=tuple(replace(s, candidate=cand_map[s.index]) for s in ref_doc.segments),
        )
        tracks.append((label, merged, "candidate"))

    track_texts: dict[str, list[str]] = {
        label: [getattr(s, tr_field) or "" for s in doc.segments]
        for label, doc, tr_field in tracks
    }

    if not args.static_only and args.anchor not in track_texts:
        raise ValueError(
            f"--anchor {args.anchor!r} not found among tracks {list(track_texts)}"
        )

    backend: GeminiDecisionBackend | None = None
    if not args.static_only:
        from google import genai

        api_key = load_api_key(Path(args.env_file))
        client = genai.Client(api_key=api_key, http_options={"api_version": "v1beta"})
        backend = GeminiDecisionBackend(client, model=args.judge_model)

    rows: list[dict[str, Any]] = []
    for label, doc, tr_field in tracks:
        bench_rep = evaluate_document(doc, track=tr_field)  # type: ignore[arg-type]
        static_rep = evaluate_static_readability(doc, track=tr_field)  # type: ignore[arg-type]

        row: dict[str, Any] = {
            "label": label,
            "chrf_pp": round(bench_rep.chrf_pp, 2) if bench_rep.chrf_pp is not None else None,
            "static": static_rep.to_dict(),
        }

        if not args.static_only:
            assert backend is not None
            print(f"[judge] Scoring rubric & pairwise A/B for {label}...", flush=True)
            rubric_rep: RubricReport = evaluate_track_rubric(
                doc,
                tr_field,
                backend,
                chunk_size=args.chunk_size,
                max_workers=args.max_workers,
                track_label=label,
                rubric_mode=args.rubric_mode,
                context_tail_paragraphs=args.context_tail,
            )
            if label == args.anchor:
                pw_rep = PairwiseReport(
                    candidate_label=label,
                    anchor_label=args.anchor,
                    chunk_count=rubric_rep.chunk_count,
                    win_rate=50.0,
                    position_bias_delta=0.0,
                    ci_low=50.0,
                    ci_high=50.0,
                )
            else:
                pw_rep = evaluate_pairwise_against_anchor(
                    raw_segments,
                    track_texts[label],
                    track_texts[args.anchor],
                    backend,
                    glossary=ref_doc.glossary,
                    prev_summary=ref_doc.prev_summary,
                    candidate_label=label,
                    anchor_label=args.anchor,
                    chunk_size=args.chunk_size,
                    max_workers=args.max_workers,
                    rubric_mode=args.rubric_mode,
                    context_tail_paragraphs=args.context_tail,
                )
            row["rubric"] = rubric_rep.to_dict()
            row["pairwise"] = pw_rep.to_dict()

        rows.append(row)

    api_stats = {
        "judge_model": args.judge_model,
        "requests": backend.request_count if backend else 0,
        "total_input_tokens": backend.total_input_tokens if backend else 0,
        "estimated_cost_usd": round((backend.total_input_tokens / 1_000_000) * 0.10, 6)
        if backend
        else 0.0,
        "wall_seconds": round(backend.total_seconds, 2) if backend else 0.0,
    }

    md = _render_markdown(
        case_id=ref_doc.case_id,
        segment_count=len(ref_doc.segments),
        anchor_label=args.anchor,
        static_only=args.static_only,
        rubric_mode=args.rubric_mode,
        context_tail=args.context_tail,
        rows=rows,
        api_stats=api_stats,
    )
    payload = {
        "case_id": ref_doc.case_id,
        "segment_count": len(ref_doc.segments),
        "anchor": args.anchor,
        "rubric_mode": args.rubric_mode,
        "context_tail": args.context_tail,
        "static_only": args.static_only,
        "api_stats": api_stats,
        "tracks": rows,
    }

    if args.output_md:
        out_md = Path(args.output_md)
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(md, encoding="utf-8")
    if args.output_json:
        out_json = Path(args.output_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(md, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
