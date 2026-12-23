#!/usr/bin/env python3
"""Score all 4 OOD domains across local and frontier models with Layer 1 & Layer 2 eval."""

from __future__ import annotations

import argparse
import json
import statistics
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
    compute_bootstrap_ci,
    evaluate_pairwise_against_anchor,
    evaluate_track_rubric,
)

DEFAULT_MODELS = (
    "NLLB-200-600M (MTL)=nllb_200_distilled_600m,"
    "Qwen3-4B Base=qwen_qwen3_4b,"
    "Qwen3-8B Base=qwen_qwen3_8b,"
    "Qwen3-14B Base=qwen_qwen3_14b,"
    "Gemini 4 Hydrogen=gemini_4_hydrogen,"
    "Gemini 4 Neon=gemini_4_neon"
)


def _parse_model_specs(raw: str) -> list[tuple[str, str]]:
    specs: list[tuple[str, str]] = []
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"--models entry must be LABEL=SLUG, got {item!r}")
        label, slug = item.split("=", 1)
        specs.append((label.strip(), slug.strip()))
    if not specs:
        raise ValueError("--models must contain at least one LABEL=SLUG entry")
    return specs


def _render_markdown(
    *,
    manifest: dict[str, Any],
    anchor_label: str,
    static_only: bool,
    rubric_mode: str,
    context_tail: int,
    macro_rows: list[dict[str, Any]],
    per_domain_rows: dict[str, list[dict[str, Any]]],
    api_stats: dict[str, Any],
) -> str:
    lines: list[str] = [
        "# Multi-Domain Out-of-Distribution (OOD) Benchmark: `ood_v1`",
        "",
        f"- **Domains ({len(manifest['cases'])}):** "
        + ", ".join(f"`{c['case_id']}` ({c['segment_count']} segs)" for c in manifest["cases"]),
        f"- **Total Segments:** {manifest['total_segments']}",
        f"- **Rubric Mode:** `{rubric_mode}` (`context_tail={context_tail}`)",
        f"- **Anchor Track (Pairwise A/B):** `{anchor_label}`" if not static_only else "- **Mode:** Static + chrF++ only",
    ]
    if not static_only:
        judge_label = api_stats.get("judge_model", DEFAULT_DECISION_MODEL)
        lines.append(
            f"- **`{judge_label}` Usage:** {api_stats['requests']} requests | "
            f"{api_stats['total_input_tokens']:,} input tokens (0 output tokens) | "
            f"est. cost `${api_stats['estimated_cost_usd']:.4f}`"
        )

    lines.extend(["", "## Macro-Averaged 4-Domain OOD Overall Leaderboard", ""])
    if static_only:
        lines.append("| Model | OOD Mean chrF++ | OOD Static Score |")
        lines.append("| --- | --- | --- |")
        for m in macro_rows:
            lines.append(f"| `{m['label']}` | {m['mean_chrf_pp']:.2f} | {m['mean_static_score']:.2f} |")
    elif rubric_mode == "continuity":
        lines.append(
            f"| Model | OOD Mean chrF++ | OOD Static | OOD Continuity (1-5) | OOD Fluency (1-5) | OOD Voice (1-5) | OOD Complete (1-5) | OOD Judge (0-100) | OOD Win% vs `{anchor_label}` [95% CI] |"
        )
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for m in macro_rows:
            ci_str = f"[{m['ci_low']:.1f}–{m['ci_high']:.1f}%]"
            lines.append(
                f"| `{m['label']}` | {m['mean_chrf_pp']:.2f} | {m['mean_static_score']:.2f} | "
                f"{m['mean_cross_chunk_continuity']:.2f} | {m['mean_english_fluency']:.2f} | "
                f"{m['mean_dialogue_voice']:.2f} | {m['mean_completeness_subtext']:.2f} | **{m['mean_judge_score']:.2f}** | "
                f"**{m['mean_win_rate']:.1f}%** {ci_str} |"
            )
    else:
        lines.append(
            f"| Model | OOD Mean chrF++ | OOD Static | OOD Idiom (1-5) | OOD Fluency (1-5) | OOD Voice (1-5) | OOD Judge (0-100) | OOD Win% vs `{anchor_label}` [95% CI] |"
        )
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
        for m in macro_rows:
            ci_str = f"[{m['ci_low']:.1f}–{m['ci_high']:.1f}%]"
            lines.append(
                f"| `{m['label']}` | {m['mean_chrf_pp']:.2f} | {m['mean_static_score']:.2f} | "
                f"{m['mean_idiom_fidelity']:.2f} | {m['mean_english_fluency']:.2f} | "
                f"{m['mean_dialogue_voice']:.2f} | **{m['mean_judge_score']:.2f}** | "
                f"**{m['mean_win_rate']:.1f}%** {ci_str} |"
            )

    for case in manifest["cases"]:
        cid = case["case_id"]
        lines.extend(["", f"## Domain: `{cid}` ({case['segment_count']} segs, `{case['genre']}`)", ""])
        if static_only:
            lines.append("| Model | chrF++ | Static Score | Hard Leaks | Quotes | Outlier | Tense Drift | Slop |")
            lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
            for r in per_domain_rows[cid]:
                st = r["static"]
                hard = (
                    st["hanja_paren_leak_count"]
                    + st["literal_sfx_count"]
                    + st["untranslated_cjk_count"]
                    + st["repetition_loop_count"]
                )
                lines.append(
                    f"| `{r['label']}` | {r['chrf_pp']:.2f} | {st['static_score']:.2f} | "
                    f"{hard} | {st['unbalanced_quote_count']} | {st['length_outlier_count']} | "
                    f"{st['narration_tense_drift']:.3f} | {st['slop_phrase_count']} |"
                )
        elif rubric_mode == "continuity":
            lines.append(
                f"| Model | chrF++ | Static | Judge (0-100) | Continuity | Fluency | Voice | Complete | Win% vs `{anchor_label}` [95% CI] |"
            )
            lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
            for r in per_domain_rows[cid]:
                st = r["static"]
                rub = r["rubric"]
                pw = r["pairwise"]
                ci_str = f"[{pw['ci_low']:.1f}–{pw['ci_high']:.1f}%]"
                lines.append(
                    f"| `{r['label']}` | {r['chrf_pp']:.2f} | {st['static_score']:.2f} | "
                    f"**{rub['judge_score']:.2f}** | {rub['cross_chunk_continuity']:.2f} | "
                    f"{rub['english_fluency']:.2f} | {rub['dialogue_voice']:.2f} | "
                    f"{rub['completeness_subtext']:.2f} | "
                    f"**{pw['win_rate']:.1f}%** {ci_str} |"
                )
        else:
            lines.append(
                f"| Model | chrF++ | Static | Judge (0-100) | Idiom | Fluency | Voice | Pron/Tense % | No-Omit % | Win% vs `{anchor_label}` [95% CI] |"
            )
            lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
            for r in per_domain_rows[cid]:
                st = r["static"]
                rub = r["rubric"]
                pw = r["pairwise"]
                ci_str = f"[{pw['ci_low']:.1f}–{pw['ci_high']:.1f}%]"
                lines.append(
                    f"| `{r['label']}` | {r['chrf_pp']:.2f} | {st['static_score']:.2f} | "
                    f"**{rub['judge_score']:.2f}** | {rub['idiom_fidelity']:.2f} | "
                    f"{rub['english_fluency']:.2f} | {rub['dialogue_voice']:.2f} | "
                    f"{rub['pronoun_tense_ok'] * 100:.1f}% | {rub['no_omission_hallucination'] * 100:.1f}% | "
                    f"**{pw['win_rate']:.1f}%** {ci_str} |"
                )

    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score 4-domain OOD suite across models.")
    parser.add_argument("--pack-dir", default=str(_REPO_ROOT / "data" / "eval_packs" / "ood_v1"))
    parser.add_argument("--results-dir", default=str(_REPO_ROOT / "data" / "results" / "ood_v1"))
    parser.add_argument("--models", default=DEFAULT_MODELS)
    parser.add_argument("--anchor", default="Qwen3-8B Base")
    parser.add_argument("--rubric-mode", choices=["standard", "continuity"], default="standard")
    parser.add_argument("--context-tail", type=int, default=0)
    parser.add_argument("--chunk-size", type=int, default=12)
    parser.add_argument("--max-workers", type=int, default=4)
    parser.add_argument("--static-only", action="store_true")
    parser.add_argument("--judge-model", default=DEFAULT_DECISION_MODEL)
    parser.add_argument("--env-file", default=str(_REPO_ROOT / ".env"))
    parser.add_argument(
        "--output-md",
        default=str(_REPO_ROOT / "benchmarks" / "results" / "ood_v1_baseline.md"),
    )
    parser.add_argument(
        "--output-json",
        default=str(_REPO_ROOT / "benchmarks" / "results" / "ood_v1_baseline.json"),
    )
    args = parser.parse_args(argv)

    pack_dir = Path(args.pack_dir)
    results_dir = Path(args.results_dir)
    manifest = json.loads((pack_dir / "manifest.json").read_text(encoding="utf-8"))
    model_specs = _parse_model_specs(args.models)
    labels = [lbl for lbl, _ in model_specs]
    if not args.static_only and args.anchor not in labels:
        raise ValueError(f"--anchor {args.anchor!r} not in models {labels}")

    backend: GeminiDecisionBackend | None = None
    if not args.static_only:
        from google import genai

        client = genai.Client(
            api_key=load_api_key(Path(args.env_file)),
            http_options={"api_version": "v1beta"},
        )
        backend = GeminiDecisionBackend(client, model=args.judge_model)

    per_domain_rows: dict[str, list[dict[str, Any]]] = {}
    per_model_domain_rows: dict[str, list[dict[str, Any]]] = {lbl: [] for lbl in labels}
    per_model_chunk_wins: dict[str, list[float]] = {lbl: [] for lbl in labels}

    for case in manifest["cases"]:
        cid = case["case_id"]
        domain_tail = args.context_tail if int(case.get("rolling_tail_paragraphs", 0)) > 0 else 0
        ref_doc = load_jsonl((pack_dir / case["file"]).read_text(encoding="utf-8-sig"))
        expected_indices = {s.index for s in ref_doc.segments}
        raw_segments = [s.raw for s in ref_doc.segments]

        docs_by_label: dict[str, ComparisonDocument] = {}
        texts_by_label: dict[str, list[str]] = {}
        for lbl, slug in model_specs:
            pred_path = results_dir / f"{cid}_{slug}.jsonl"
            if not pred_path.is_file():
                raise FileNotFoundError(f"Missing OOD prediction file: {pred_path}")
            pred_doc = load_jsonl(pred_path.read_text(encoding="utf-8-sig"))
            pred_map = {s.index: (s.candidate or "") for s in pred_doc.segments}
            missing = sorted(expected_indices - set(pred_map))
            if missing:
                raise ValueError(f"{pred_path} missing {len(missing)} segments: {missing[:5]}")
            merged = replace(
                ref_doc,
                segments=tuple(replace(s, candidate=pred_map[s.index]) for s in ref_doc.segments),
            )
            docs_by_label[lbl] = merged
            texts_by_label[lbl] = [s.candidate or "" for s in merged.segments]

        domain_rows: list[dict[str, Any]] = []
        for lbl in labels:
            doc = docs_by_label[lbl]
            bench_rep = evaluate_document(doc, track="candidate")
            static_rep = evaluate_static_readability(doc, track="candidate")
            row: dict[str, Any] = {
                "case_id": cid,
                "label": lbl,
                "chrf_pp": round(bench_rep.chrf_pp, 2) if bench_rep.chrf_pp is not None else 0.0,
                "static": static_rep.to_dict(),
            }
            if not args.static_only:
                assert backend is not None
                print(f"[score] {cid} / {lbl}...", flush=True)
                rubric_rep = evaluate_track_rubric(
                    doc,
                    "candidate",
                    backend,
                    chunk_size=args.chunk_size,
                    max_workers=args.max_workers,
                    track_label=lbl,
                    rubric_mode=args.rubric_mode,
                    context_tail_paragraphs=domain_tail,
                )
                if lbl == args.anchor:
                    pw_rep = PairwiseReport(
                        candidate_label=lbl,
                        anchor_label=args.anchor,
                        chunk_count=rubric_rep.chunk_count,
                        win_rate=50.0,
                        position_bias_delta=0.0,
                        ci_low=50.0,
                        ci_high=50.0,
                        chunk_win_rates=tuple([50.0] * rubric_rep.chunk_count),
                    )
                else:
                    pw_rep = evaluate_pairwise_against_anchor(
                        raw_segments,
                        texts_by_label[lbl],
                        texts_by_label[args.anchor],
                        backend,
                        glossary=ref_doc.glossary,
                        prev_summary=ref_doc.prev_summary,
                        candidate_label=lbl,
                        anchor_label=args.anchor,
                        chunk_size=args.chunk_size,
                        max_workers=args.max_workers,
                        rubric_mode=args.rubric_mode,
                        context_tail_paragraphs=domain_tail,
                    )
                row["rubric"] = rubric_rep.to_dict()
                row["pairwise"] = pw_rep.to_dict()
                per_model_chunk_wins[lbl].extend(pw_rep.chunk_win_rates)

            domain_rows.append(row)
            per_model_domain_rows[lbl].append(row)

        per_domain_rows[cid] = domain_rows

    macro_rows: list[dict[str, Any]] = []
    for lbl in labels:
        drows = per_model_domain_rows[lbl]
        entry: dict[str, Any] = {
            "label": lbl,
            "mean_chrf_pp": round(statistics.mean(r["chrf_pp"] for r in drows), 2),
            "mean_static_score": round(statistics.mean(r["static"]["static_score"] for r in drows), 2),
        }
        if not args.static_only:
            ci_low, ci_high = compute_bootstrap_ci(per_model_chunk_wins[lbl])
            entry.update(
                {
                    "mean_idiom_fidelity": round(statistics.mean(r["rubric"]["idiom_fidelity"] for r in drows), 2),
                    "mean_english_fluency": round(statistics.mean(r["rubric"]["english_fluency"] for r in drows), 2),
                    "mean_dialogue_voice": round(statistics.mean(r["rubric"]["dialogue_voice"] for r in drows), 2),
                    "mean_judge_score": round(statistics.mean(r["rubric"]["judge_score"] for r in drows), 2),
                    "mean_win_rate": round(statistics.mean(r["pairwise"]["win_rate"] for r in drows), 2),
                    "ci_low": ci_low,
                    "ci_high": ci_high,
                }
            )
            if args.rubric_mode == "continuity":
                entry.update(
                    {
                        "mean_cross_chunk_continuity": round(
                            statistics.mean(r["rubric"]["cross_chunk_continuity"] for r in drows),
                            2,
                        ),
                        "mean_completeness_subtext": round(
                            statistics.mean(r["rubric"]["completeness_subtext"] for r in drows),
                            2,
                        ),
                    }
                )
        macro_rows.append(entry)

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
        manifest=manifest,
        anchor_label=args.anchor,
        static_only=args.static_only,
        rubric_mode=args.rubric_mode,
        context_tail=args.context_tail,
        macro_rows=macro_rows,
        per_domain_rows=per_domain_rows,
        api_stats=api_stats,
    )
    payload = {
        "pack_id": manifest["pack_id"],
        "total_segments": manifest["total_segments"],
        "anchor": args.anchor,
        "rubric_mode": args.rubric_mode,
        "context_tail": args.context_tail,
        "static_only": args.static_only,
        "api_stats": api_stats,
        "macro_leaderboard": macro_rows,
        "domains": per_domain_rows,
    }

    out_md = Path(args.output_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(md, encoding="utf-8")
    out_json = Path(args.output_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n" + md, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
