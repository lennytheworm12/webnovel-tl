#!/usr/bin/env python3
"""Distill frontier (Gemini 4 Neon) answers scored with gemini-decision-2 for cross-basin DPO."""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Mapping

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
_SCRIPTS_DIR = Path(__file__).resolve().parent
for _p in (str(_SRC_DIR), str(_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from build_dpo_prompts import deserialize_chunk_context  # noqa: E402
from run_gemini_bench import _GeminiInteractionsBackend, load_api_key  # noqa: E402
from webnovel_tl import ChatBackend, ChunkContext, score_rollout  # noqa: E402
from webnovel_tl.judge import DEFAULT_DECISION_MODEL, DecisionBackend, GeminiDecisionBackend  # noqa: E402
from webnovel_tl.translate import build_translation_messages, parse_numbered_translation  # noqa: E402


def distill_frontier_prompt(
    ctx: ChunkContext,
    *,
    domain: str,
    tl_backend: ChatBackend,
    judge_backend: DecisionBackend | None,
) -> dict[str, Any]:
    """Translate one ChunkContext with the frontier backend and score via rl_env."""
    sys_prompt, usr_prompt = build_translation_messages(
        ctx.source_paragraphs,
        active_glossary=ctx.glossary,
        prev_summary=ctx.prev_summary,
        rolling_tail=ctx.prev_tail,
        source_lang=ctx.source_lang,
        genre=ctx.genre,
        concise_thinking_hint=False,
    )
    raw_answer = tl_backend.complete(sys_prompt, usr_prompt)
    parsed, warnings = parse_numbered_translation(raw_answer, len(ctx.source_paragraphs))
    bd = score_rollout(
        ctx,
        parsed,
        backend=judge_backend,
        alignment_warnings=len(warnings),
    )
    return {
        "case_id": ctx.case_id,
        "chunk_index": ctx.chunk_index,
        "domain": domain,
        "raw_answer": raw_answer,
        "parsed_paragraphs": list(parsed),
        "alignment_warnings": len(warnings),
        "hard_gates_passed": bd.hard_gates.passed,
        "violations": list(bd.hard_gates.violations),
        "total_reward": bd.total_reward,
        "rubric_score": bd.rubric_score,
        "static_score": bd.static_score,
        "continuity_score": bd.continuity_score,
        "fluency_score": bd.fluency_score,
        "voice_score": bd.voice_score,
        "completeness_score": bd.completeness_score,
    }


def _summarize_frontier_records(
    records: list[Mapping[str, Any]],
    *,
    total_prompts: int,
    error_count: int,
    frontier_model: str,
    judge_model: str,
    tl_backend: Any | None,
    judge_backend: Any | None,
    elapsed_s: float,
    min_reward: float = 72.0,
) -> dict[str, Any]:
    domain_total: Counter[str] = Counter()
    domain_kept: Counter[str] = Counter()
    for rec in records:
        dom = str(rec.get("domain") or "unknown")
        domain_total[dom] += 1
        if rec.get("hard_gates_passed") and float(rec.get("total_reward", 0.0)) >= min_reward:
            domain_kept[dom] += 1

    kept_n = sum(domain_kept.values())
    passed_n = sum(1 for r in records if r.get("hard_gates_passed"))
    judge_toks = int(getattr(judge_backend, "total_input_tokens", 0)) if judge_backend else 0
    return {
        "total_prompts": total_prompts,
        "distilled_count": len(records),
        "error_count": error_count,
        "hard_gates_passed": passed_n,
        "usable_ge_min_reward": kept_n,
        "min_reward_threshold": min_reward,
        "keep_rate_pct": round(kept_n / total_prompts * 100.0, 2) if total_prompts else 0.0,
        "mean_total_reward": round(
            sum(float(r.get("total_reward", 0.0)) for r in records) / len(records), 2
        )
        if records
        else 0.0,
        "mean_rubric_score": round(
            sum(float(r.get("rubric_score") or 0.0) for r in records) / len(records), 2
        )
        if records
        else 0.0,
        "mean_static_score": round(
            sum(float(r.get("static_score", 0.0)) for r in records) / len(records), 2
        )
        if records
        else 0.0,
        "alignment_warning_prompts": sum(
            1 for r in records if int(r.get("alignment_warnings", 0)) > 0
        ),
        "by_domain": {
            d: {"usable": domain_kept[d], "distilled": domain_total[d]}
            for d in sorted(domain_total)
        },
        "frontier_model": frontier_model,
        "frontier_requests": int(getattr(tl_backend, "request_count", 0)) if tl_backend else 0,
        "frontier_input_tokens": int(getattr(tl_backend, "input_tokens", 0)) if tl_backend else 0,
        "frontier_output_tokens": int(getattr(tl_backend, "output_tokens", 0)) if tl_backend else 0,
        "judge_model": judge_model,
        "judge_requests": int(getattr(judge_backend, "request_count", 0)) if judge_backend else 0,
        "judge_input_tokens": judge_toks,
        "est_judge_cost_usd": round((judge_toks / 1_000_000) * 0.10, 4),
        "elapsed_s": round(elapsed_s, 1),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Distill Gemini 4 Neon frontier targets + gemini-decision-2 rewards for prompts JSONL."
    )
    parser.add_argument("--prompts-jsonl", required=True)
    parser.add_argument("--output-jsonl", required=True)
    parser.add_argument("--summary-json", required=True)
    parser.add_argument("--model", default="gemini-4-neon")
    parser.add_argument("--thinking-level", default="low", choices=["low", "medium", "high"])
    parser.add_argument("--max-output-tokens", type=int, default=8192)
    parser.add_argument("--temperature", type=float, default=0.3)
    parser.add_argument("--max-workers", type=int, default=6)
    parser.add_argument("--judge-model", default=DEFAULT_DECISION_MODEL)
    parser.add_argument("--min-reward", type=float, default=72.0)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--env-file", default=str(_REPO_ROOT / ".env"))
    args = parser.parse_args(argv)

    from google import genai

    prompt_rows = [
        json.loads(line)
        for line in Path(args.prompts_jsonl).read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
    out_path = Path(args.output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    existing_by_key: dict[tuple[str, int], dict[str, Any]] = {}
    if args.resume and out_path.is_file():
        for raw_line in out_path.read_text(encoding="utf-8-sig").splitlines():
            if not raw_line.strip():
                continue
            obj = json.loads(raw_line)
            existing_by_key[(str(obj["case_id"]), int(obj["chunk_index"]))] = obj
        print(f"[frontier] Resuming with {len(existing_by_key)} completed prompt(s)", flush=True)

    api_key = load_api_key(Path(args.env_file))
    tl_client = genai.Client(api_key=api_key)
    judge_client = genai.Client(api_key=api_key, http_options={"api_version": "v1beta"})
    tl_backend = _GeminiInteractionsBackend(
        tl_client,
        args.model,
        max_output_tokens=args.max_output_tokens,
        thinking_level=args.thinking_level,
        temperature=args.temperature if args.temperature >= 0 else None,
        timeout_s=180.0,
        max_retries=4,
    )
    judge_backend = GeminiDecisionBackend(judge_client, model=args.judge_model)

    pending: list[tuple[int, ChunkContext, str]] = []
    for idx, row in enumerate(prompt_rows):
        ctx, domain = deserialize_chunk_context(row)
        key = (ctx.case_id, ctx.chunk_index)
        if key not in existing_by_key:
            pending.append((idx, ctx, domain))

    print(
        f"[frontier] Distilling {len(pending)}/{len(prompt_rows)} prompt(s) via {args.model} + {args.judge_model}...",
        flush=True,
    )
    t0 = time.perf_counter()
    write_lock = threading.Lock()
    error_count = 0
    done_count = len(existing_by_key)
    mode = "a" if (args.resume and out_path.is_file()) else "w"

    with out_path.open(mode, encoding="utf-8") as fout:

        def _worker(item: tuple[int, ChunkContext, str]) -> dict[str, Any] | None:
            nonlocal done_count, error_count
            _idx, ctx, domain = item
            try:
                rec = distill_frontier_prompt(
                    ctx,
                    domain=domain,
                    tl_backend=tl_backend,
                    judge_backend=judge_backend,
                )
            except Exception as exc:  # pragma: no cover - live API fault tolerance
                with write_lock:
                    error_count += 1
                    print(
                        f"[frontier] ERROR {ctx.case_id}#c{ctx.chunk_index}: {exc}",
                        file=sys.stderr,
                        flush=True,
                    )
                return None

            with write_lock:
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
                existing_by_key[(ctx.case_id, ctx.chunk_index)] = rec
                done_count += 1
                if done_count % 20 == 0 or done_count == len(prompt_rows):
                    print(
                        f"[frontier] {done_count}/{len(prompt_rows)} done "
                        f"(last={ctx.case_id}#c{ctx.chunk_index} r={rec['total_reward']:.1f}, "
                        f"elapsed={time.perf_counter() - t0:.1f}s)",
                        flush=True,
                    )
            return rec

        if pending:
            with ThreadPoolExecutor(max_workers=max(1, args.max_workers)) as pool:
                list(pool.map(_worker, pending))

    # Rewrite in deterministic prompt order
    ordered_records: list[dict[str, Any]] = []
    for row in prompt_rows:
        key = (str(row["case_id"]), int(row["chunk_index"]))
        if key in existing_by_key:
            ordered_records.append(existing_by_key[key])
    out_path.write_text(
        ("\n".join(json.dumps(r, ensure_ascii=False) for r in ordered_records) + "\n")
        if ordered_records
        else "",
        encoding="utf-8",
    )

    summary = _summarize_frontier_records(
        ordered_records,
        total_prompts=len(prompt_rows),
        error_count=error_count,
        frontier_model=args.model,
        judge_model=args.judge_model,
        tl_backend=tl_backend,
        judge_backend=judge_backend,
        elapsed_s=time.perf_counter() - t0,
        min_reward=args.min_reward,
    )
    summary_path = Path(args.summary_json)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[frontier] Wrote {len(ordered_records)}/{len(prompt_rows)} -> {out_path}\n{json.dumps(summary, indent=2)}", flush=True)
    return 0 if error_count == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
