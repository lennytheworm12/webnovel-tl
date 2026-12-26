#!/usr/bin/env python3
"""Score on-policy DPO rollouts locally via rl_env + Decision API and build PreferencePair JSONL."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Mapping, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
_SCRIPTS_DIR = Path(__file__).resolve().parent
for _p in (str(_SRC_DIR), str(_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from build_dpo_prompts import deserialize_chunk_context  # noqa: E402
from run_gemini_bench import load_api_key  # noqa: E402
from webnovel_tl import PreferencePair, dump_dpo_jsonl, score_rollout, select_dpo_pair  # noqa: E402
from webnovel_tl.judge import DEFAULT_DECISION_MODEL, DecisionBackend, GeminiDecisionBackend  # noqa: E402
from webnovel_tl.rl_env import (  # noqa: E402
    ChunkContext,
    HardGateResult,
    RewardBreakdown,
    build_nested_domain_balanced_order,
    format_numbered_chunk,
    select_multi_dpo_pairs,
)
from webnovel_tl.translate import build_translation_messages, parse_numbered_translation  # noqa: E402

VALID_RUBRIC_MODES = frozenset({"continuity", "standard", "general_prose"})
RolloutCacheKey = tuple[str, int, int, str, str]


def _is_blocked_content_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return "prohibited_content" in msg or "input blocked" in msg or "sensitive words" in msg


def parse_domain_rubrics(specs: Sequence[str] | None) -> dict[str, str]:
    """Parse repeatable DOMAIN=MODE overrides and validate rubric mode."""
    overrides: dict[str, str] = {}
    for raw in specs or ():
        if "=" not in raw:
            raise ValueError(f"Invalid --domain-rubric {raw!r}: expected DOMAIN=MODE")
        domain, mode = raw.split("=", 1)
        domain = domain.strip()
        mode = mode.strip()
        if not domain:
            raise ValueError(f"Invalid --domain-rubric {raw!r}: domain must be non-empty")
        if mode not in VALID_RUBRIC_MODES:
            raise ValueError(
                f"Invalid --domain-rubric {raw!r}: mode must be one of {sorted(VALID_RUBRIC_MODES)}"
            )
        overrides[domain] = mode
    return overrides


def parse_domain_floats(specs: Sequence[str] | None, *, flag_name: str) -> dict[str, float]:
    """Parse repeatable DOMAIN=FLOAT overrides."""
    overrides: dict[str, float] = {}
    for raw in specs or ():
        if "=" not in raw:
            raise ValueError(f"Invalid {flag_name} {raw!r}: expected DOMAIN=FLOAT")
        domain, val_str = raw.split("=", 1)
        domain = domain.strip()
        val_str = val_str.strip()
        if not domain:
            raise ValueError(f"Invalid {flag_name} {raw!r}: domain must be non-empty")
        try:
            overrides[domain] = float(val_str)
        except ValueError as exc:
            raise ValueError(
                f"Invalid {flag_name} {raw!r}: {val_str!r} is not a valid float"
            ) from exc
    return overrides


def compute_rollout_sha256(
    source_paragraphs: Sequence[str],
    prev_tail: Sequence[str],
    raw_answer: str,
    think_tokens: int | None,
    forced_close: bool,
) -> str:
    """Hash prompt context + rollout output for deterministic score caching (no text stored)."""
    payload = json.dumps(
        [list(source_paragraphs), list(prev_tail), raw_answer, think_tokens, bool(forced_close)],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _make_rollout_cache_key(
    case_id: str,
    chunk_index: int,
    rollout_index: int,
    rubric_mode: str,
    rollout_sha256: str,
) -> RolloutCacheKey:
    return (str(case_id), int(chunk_index), int(rollout_index), str(rubric_mode), str(rollout_sha256))


def _reward_to_cache_entry(
    *,
    case_id: str,
    chunk_index: int,
    rollout_index: int,
    domain: str,
    rubric_mode: str,
    rollout_sha256: str,
    bd: RewardBreakdown,
) -> dict[str, Any]:
    return {
        "case_id": str(case_id),
        "chunk_index": int(chunk_index),
        "rollout_index": int(rollout_index),
        "domain": str(domain),
        "rubric_mode": str(rubric_mode),
        "rollout_sha256": str(rollout_sha256),
        "breakdown": bd.to_dict(),
    }


def _breakdown_from_cache_entry(entry: Mapping[str, Any]) -> RewardBreakdown:
    b = entry["breakdown"]
    gates = HardGateResult(
        passed=bool(b["passed_hard_gates"]),
        violations=tuple(str(v) for v in b.get("violations", ())),
        penalty=float(b["gate_penalty"]),
    )
    return RewardBreakdown(
        hard_gates=gates,
        static_score=float(b["static_score"]),
        continuity_score=float(b["continuity_score"]) if b.get("continuity_score") is not None else None,
        fluency_score=float(b["fluency_score"]) if b.get("fluency_score") is not None else None,
        voice_score=float(b["voice_score"]) if b.get("voice_score") is not None else None,
        completeness_score=float(b["completeness_score"]) if b.get("completeness_score") is not None else None,
        rubric_score=float(b["rubric_score"]) if b.get("rubric_score") is not None else None,
        total_reward=float(b["total_reward"]),
        think_tokens=int(b["think_tokens"]) if b.get("think_tokens") is not None else None,
        forced_close=bool(b.get("forced_close", False)),
        think_penalty=float(b.get("think_penalty", 0.0)),
    )


def load_rollout_score_cache(path: Path | None) -> dict[RolloutCacheKey, dict[str, Any]]:
    """Load sidecar rollout score cache JSONL (metadata & scores only, never passage text)."""
    cache: dict[RolloutCacheKey, dict[str, Any]] = {}
    if path is None or not path.is_file():
        return cache
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        key = _make_rollout_cache_key(
            str(obj["case_id"]),
            int(obj["chunk_index"]),
            int(obj["rollout_index"]),
            str(obj["rubric_mode"]),
            str(obj["rollout_sha256"]),
        )
        cache[key] = obj
    return cache


def save_rollout_score_cache(
    path: Path,
    cache_entries: Mapping[RolloutCacheKey, Mapping[str, Any]],
) -> None:
    """Persist rollout score cache deterministically (metadata & scores only, never passage text)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        json.dumps(cache_entries[k], ensure_ascii=False, sort_keys=True)
        for k in sorted(cache_entries)
    ]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def _match_direct_frontier_candidate(
    ctx: ChunkContext,
    frontier_record: Mapping[str, Any] | None,
) -> tuple[dict[str, Any] | None, str]:
    """Validate a direct-mode teacher record matches (case_id, chunk_index, context) verbatim.

    Returns ``(rollout_dict | None, status)`` where ``status`` is one of
    ``'matched'``, ``'missing'``, ``'context_mismatch'``, or ``'misaligned'``.
    """
    if frontier_record is None:
        return None, "missing"

    if "source_paragraphs" in frontier_record:
        f_src = tuple(str(p) for p in (frontier_record.get("source_paragraphs") or ()))
        if f_src != ctx.source_paragraphs:
            return None, "context_mismatch"
    if "prev_tail" in frontier_record:
        f_tail = tuple(str(p) for p in (frontier_record.get("prev_tail") or ()))
        if f_tail != ctx.prev_tail:
            return None, "context_mismatch"
    if "genre" in frontier_record and str(frontier_record.get("genre") or "") != ctx.genre:
        return None, "context_mismatch"
    if "glossary" in frontier_record:
        f_gloss = tuple(
            (str(g.get("source", "")), str(g.get("target", "")))
            for g in (frontier_record.get("glossary") or ())
            if isinstance(g, Mapping)
        )
        c_gloss = tuple((g.source, g.target) for g in ctx.glossary)
        if f_gloss != c_gloss:
            return None, "context_mismatch"

    expected_n = len(ctx.source_paragraphs)
    raw_paras = frontier_record.get("translations")
    if raw_paras is None:
        raw_paras = frontier_record.get("parsed_paragraphs")
    if raw_paras is not None:
        paras = [str(p).strip() for p in raw_paras]
        if len(paras) != expected_n or any(not p for p in paras):
            return None, "misaligned"
        raw_answer = format_numbered_chunk(paras)
    else:
        raw_answer = str(frontier_record.get("raw_answer", "")).strip()
        if not raw_answer:
            return None, "misaligned"
        parsed, warnings = parse_numbered_translation(raw_answer, expected_n)
        if warnings or len(parsed) != expected_n or any(not p.strip() for p in parsed):
            return None, "misaligned"

    return (
        {
            "raw_answer": raw_answer,
            "reasoning": "",
            "think_tokens": None,
            "forced_close": False,
            "source": str(frontier_record.get("source") or "teacher"),
        },
        "matched",
    )


def _expand_frontier_records(path: Path) -> dict[tuple[str, int], dict[str, Any]]:
    """Load flat chunk-level OR scene-level (agy_neon_translations.jsonl) frontier records."""
    by_key: dict[tuple[str, int], dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        if "chunks" in obj and isinstance(obj["chunks"], list) and "case_id" not in obj:
            scene_id = str(obj["scene_id"])
            genre = str(obj.get("genre") or "")
            source_label = str(obj.get("teacher_model") or "teacher")
            for ch in obj["chunks"]:
                c_idx = int(ch["chunk_index"])
                by_key[(scene_id, c_idx)] = {
                    "case_id": scene_id,
                    "chunk_index": c_idx,
                    "genre": genre,
                    "source_paragraphs": list(ch.get("source_paragraphs") or ()),
                    "prev_tail": list(ch.get("prev_tail") or ()),
                    "translations": list(ch.get("translations") or ()),
                    "source": source_label,
                }
        else:
            by_key[(str(obj["case_id"]), int(obj["chunk_index"]))] = obj
    return by_key


def _parse_nested_sizes(raw: str) -> tuple[int, ...]:
    if not raw or not raw.strip():
        return ()
    sizes: set[int] = set()
    for tok in raw.split(","):
        tok = tok.strip()
        if not tok:
            continue
        val = int(tok)
        if val <= 0:
            raise ValueError(f"--emit-nested-sizes entries must be > 0, got {val}")
        sizes.add(val)
    return tuple(sorted(sizes))


def _all_rollouts_cached(
    records: Sequence[Mapping[str, Any]],
    *,
    domain_rubrics: Mapping[str, str],
    score_cache: Mapping[RolloutCacheKey, Mapping[str, Any]],
) -> bool:
    if not score_cache or not records:
        return False
    for rec in records:
        ctx, domain = deserialize_chunk_context(rec)
        rubric_mode = domain_rubrics.get(domain, "continuity")
        for r_idx, rollout in enumerate(rec.get("rollouts") or ()):
            raw_answer = str(rollout.get("raw_answer", ""))
            think_tokens = rollout.get("think_tokens")
            forced_close = bool(rollout.get("forced_close", False))
            sha = compute_rollout_sha256(
                ctx.source_paragraphs,
                ctx.prev_tail,
                raw_answer,
                int(think_tokens) if think_tokens is not None else None,
                forced_close,
            )
            key = _make_rollout_cache_key(ctx.case_id, ctx.chunk_index, r_idx, rubric_mode, sha)
            if key not in score_cache:
                return False
    return True


def score_prompt_rollouts(
    record: Mapping[str, Any],
    *,
    judge_backend: DecisionBackend | None,
    thinking_mode: bool,
    concise_thinking_hint: bool,
    min_margin: float = 5.0,
    min_chosen_reward: float = 0.0,
    min_chosen_completeness: float = 0.0,
    rubric_mode: str = "continuity",
    reject_strategy: str = "worst",
    max_pairs_per_prompt: int = 1,
    frontier_record: Mapping[str, Any] | None = None,
    has_frontier_pool: bool = False,
    max_preferred_think_tokens: int = 450,
    score_cache: Mapping[RolloutCacheKey, Mapping[str, Any]] | None = None,
    cache_out: dict[RolloutCacheKey, dict[str, Any]] | None = None,
) -> tuple[PreferencePair | None, dict[str, Any]]:
    """Score all K rollouts (+ optional blind direct-mode teacher) and return primary pair + stats.

    When ``max_pairs_per_prompt > 1``, all selected pairs are returned in ``stats['pairs']``
    while the first pair is still returned as the first tuple element for backward compatibility.
    """
    if rubric_mode not in VALID_RUBRIC_MODES:
        raise ValueError(
            f"rubric_mode must be one of {sorted(VALID_RUBRIC_MODES)}, got {rubric_mode!r}"
        )
    if max_pairs_per_prompt < 1:
        raise ValueError(f"max_pairs_per_prompt must be >= 1, got {max_pairs_per_prompt}")
    ctx, domain = deserialize_chunk_context(record)
    raw_student_rollouts: Sequence[Mapping[str, Any]] = record.get("rollouts", ())
    rollouts: list[dict[str, Any]] = [
        {**dict(r), "source": str(r.get("source") or "student")} for r in raw_student_rollouts
    ]
    teacher_status = "none"
    if has_frontier_pool or frontier_record is not None:
        teacher_cand, teacher_status = _match_direct_frontier_candidate(ctx, frontier_record)
        if teacher_cand is not None:
            rollouts.append(teacher_cand)
    expected_n = len(ctx.source_paragraphs)
    cache_hits = 0
    cache_misses = 0
    blocked_rollouts = 0

    def _score_one(r_idx: int, rollout: Mapping[str, Any]) -> tuple[list[str], RewardBreakdown, str]:
        nonlocal cache_hits, cache_misses, blocked_rollouts
        raw_answer = str(rollout.get("raw_answer", ""))
        reasoning = str(rollout.get("reasoning", "")).strip()
        think_tokens_raw = rollout.get("think_tokens")
        think_tokens = int(think_tokens_raw) if think_tokens_raw is not None else None
        forced_close = bool(rollout.get("forced_close", False))
        parsed, warnings = parse_numbered_translation(raw_answer, expected_n)

        sha = compute_rollout_sha256(
            ctx.source_paragraphs,
            ctx.prev_tail,
            raw_answer,
            think_tokens,
            forced_close,
        )
        ckey = _make_rollout_cache_key(ctx.case_id, ctx.chunk_index, r_idx, rubric_mode, sha)
        if score_cache is not None and ckey in score_cache:
            cache_hits += 1
            return parsed, _breakdown_from_cache_entry(score_cache[ckey]), reasoning

        cache_misses += 1
        try:
            bd = score_rollout(
                ctx,
                parsed,
                backend=judge_backend,
                alignment_warnings=len(warnings),
                think_tokens=think_tokens,
                forced_close=forced_close,
                max_preferred_think_tokens=max_preferred_think_tokens,
                rubric_mode=rubric_mode,
            )
        except Exception as exc:  # noqa: BLE001
            if not _is_blocked_content_error(exc):
                raise
            blocked_rollouts += 1
            bd = RewardBreakdown(
                hard_gates=HardGateResult(
                    passed=False,
                    violations=("judge_blocked_content",),
                    penalty=30.0,
                ),
                static_score=0.0,
                continuity_score=None,
                fluency_score=None,
                voice_score=None,
                completeness_score=None,
                rubric_score=None,
                total_reward=0.0,
                think_tokens=think_tokens,
                forced_close=forced_close,
                think_penalty=0.0,
            )
        if cache_out is not None:
            cache_out[ckey] = _reward_to_cache_entry(
                case_id=ctx.case_id,
                chunk_index=ctx.chunk_index,
                rollout_index=r_idx,
                domain=domain,
                rubric_mode=rubric_mode,
                rollout_sha256=sha,
                bd=bd,
            )
        return parsed, bd, reasoning

    scored_triples = [_score_one(i, r) for i, r in enumerate(rollouts)]
    scored_candidates = [(paras, bd) for paras, bd, _r in scored_triples]
    reasonings = [r for _p, _b, r in scored_triples]

    if max_pairs_per_prompt > 1:
        emitted_pairs = select_multi_dpo_pairs(
            ctx,
            scored_candidates,
            max_pairs=max_pairs_per_prompt,
            min_reward_margin=min_margin,
            min_chosen_completeness=min_chosen_completeness,
            candidate_reasonings=reasonings if thinking_mode else None,
            thinking_mode=thinking_mode,
            concise_thinking_hint=concise_thinking_hint,
            reject_strategy=reject_strategy,
        )
    else:
        single = select_dpo_pair(
            ctx,
            scored_candidates,
            min_reward_margin=min_margin,
            min_chosen_completeness=min_chosen_completeness,
            candidate_reasonings=reasonings if thinking_mode else None,
            thinking_mode=thinking_mode,
            concise_thinking_hint=concise_thinking_hint,
            reject_strategy=reject_strategy,
        )
        emitted_pairs = [single] if single is not None else []

    dropped_low_chosen = False
    if emitted_pairs and min_chosen_reward > 0.0 and emitted_pairs[0].chosen_reward < min_chosen_reward:
        emitted_pairs = []
        dropped_low_chosen = True

    pair = emitted_pairs[0] if emitted_pairs else None

    # Map formatted translation text -> (rollout metadata) so source attribution is exact even on ties.
    text_to_meta: dict[str, Mapping[str, Any]] = {}
    for (paras, bd, _r), raw_r in zip(scored_triples, rollouts):
        ft = format_numbered_chunk(paras)
        prev_meta = text_to_meta.get(ft)
        if prev_meta is None or bd.total_reward > float(prev_meta["_reward"]):
            text_to_meta[ft] = {**raw_r, "_reward": bd.total_reward}

    chosen_tok: int | None = None
    rejected_tok: int | None = None
    chosen_forced = False
    rejected_forced = False
    chosen_source: str | None = None
    rejected_source: str | None = None
    pair_sources: list[tuple[str | None, str | None]] = []
    for p in emitted_pairs:
        c_meta = text_to_meta.get(p.chosen, {})
        r_meta = text_to_meta.get(p.rejected, {})
        c_src = str(c_meta["source"]) if c_meta.get("source") is not None else None
        r_src = str(r_meta["source"]) if r_meta.get("source") is not None else None
        pair_sources.append((c_src, r_src))
    if pair is not None:
        c_meta = text_to_meta.get(pair.chosen, {})
        r_meta = text_to_meta.get(pair.rejected, {})
        chosen_tok = c_meta.get("think_tokens")
        chosen_forced = bool(c_meta.get("forced_close", False))
        chosen_source = pair_sources[0][0]
        rejected_tok = r_meta.get("think_tokens")
        rejected_forced = bool(r_meta.get("forced_close", False))
        rejected_source = pair_sources[0][1]

    stats = {
        "domain": domain,
        "rubric_mode": rubric_mode,
        "kept": bool(emitted_pairs),
        "pairs": emitted_pairs,
        "pair_sources": pair_sources,
        "teacher_status": teacher_status,
        "dropped_low_chosen": dropped_low_chosen,
        "all_failed_gates": not any(bd.hard_gates.passed for _p, bd, _r in scored_triples),
        "blocked_rollouts": blocked_rollouts,
        "cache_hits": cache_hits,
        "cache_misses": cache_misses,
        "chosen_tok": chosen_tok,
        "rejected_tok": rejected_tok,
        "chosen_forced": chosen_forced,
        "rejected_forced": rejected_forced,
        "chosen_source": chosen_source,
        "rejected_source": rejected_source,
    }
    return pair, stats


def score_prompt_rollouts_mixed(
    record: Mapping[str, Any],
    *,
    frontier_record: Mapping[str, Any] | None,
    judge_backend: DecisionBackend | None,
    thinking_mode: bool,
    concise_thinking_hint: bool,
    min_frontier_reward: float = 72.0,
    min_frontier_margin: float = 10.0,
    onpolicy_min_margin: float = 8.0,
    max_preferred_think_tokens: int = 450,
) -> tuple[list[PreferencePair], dict[str, Any]]:
    """Emit up to 2 pairs per prompt: answer-masked cross-basin + on-policy thinking pair."""
    ctx, domain = deserialize_chunk_context(record)
    rollouts: Sequence[Mapping[str, Any]] = record.get("rollouts", ())
    expected_n = len(ctx.source_paragraphs)

    scored_items: list[tuple[list[str], RewardBreakdown, str, Mapping[str, Any]]] = []
    for rollout in rollouts:
        raw_answer = str(rollout.get("raw_answer", ""))
        reasoning = str(rollout.get("reasoning", "")).strip()
        think_tokens = rollout.get("think_tokens")
        forced_close = bool(rollout.get("forced_close", False))
        parsed, warnings = parse_numbered_translation(raw_answer, expected_n)
        bd = score_rollout(
            ctx,
            parsed,
            backend=judge_backend,
            alignment_warnings=len(warnings),
            think_tokens=int(think_tokens) if think_tokens is not None else None,
            forced_close=forced_close,
            max_preferred_think_tokens=max_preferred_think_tokens,
        )
        scored_items.append((parsed, bd, reasoning, rollout))

    scored_candidates = [(paras, bd) for paras, bd, _r, _raw in scored_items]
    reasonings = [r for _p, _b, r, _raw in scored_items]

    emitted: list[PreferencePair] = []
    cross_pair: PreferencePair | None = None
    if (
        thinking_mode
        and frontier_record is not None
        and bool(frontier_record.get("hard_gates_passed"))
        and float(frontier_record.get("total_reward", 0.0)) >= min_frontier_reward
    ):
        frontier_paras = [str(p) for p in frontier_record.get("parsed_paragraphs", ())]
        frontier_reward = float(frontier_record.get("total_reward", 0.0))
        if len(frontier_paras) == expected_n and all(p.strip() for p in frontier_paras):
            frontier_text = format_numbered_chunk(frontier_paras)
            eligible = [
                (paras, bd, reason, raw_r)
                for paras, bd, reason, raw_r in scored_items
                if reason
                and (frontier_reward - bd.total_reward) >= min_frontier_margin
                and format_numbered_chunk(paras) != frontier_text
            ]
            if eligible:
                q_paras, q_bd, q_reason, _q_raw = max(
                    eligible,
                    key=lambda item: (0 if bool(item[3].get("forced_close", False)) else 1, item[1].total_reward),
                )
                sys_prompt, usr_prompt = build_translation_messages(
                    ctx.source_paragraphs,
                    active_glossary=ctx.glossary,
                    prev_summary=ctx.prev_summary,
                    rolling_tail=ctx.prev_tail,
                    source_lang=ctx.source_lang,
                    genre=ctx.genre,
                    concise_thinking_hint=concise_thinking_hint,
                )
                cross_pair = PreferencePair(
                    case_id=ctx.case_id,
                    chunk_index=ctx.chunk_index,
                    system_prompt=sys_prompt,
                    user_prompt=usr_prompt,
                    chosen=frontier_text,
                    rejected=format_numbered_chunk(q_paras),
                    chosen_reward=round(frontier_reward, 2),
                    rejected_reward=q_bd.total_reward,
                    rejected_violations=q_bd.hard_gates.violations,
                    chosen_reasoning=q_reason,
                    rejected_reasoning=q_reason,
                    thinking_mode=True,
                    mask_think_loss=True,
                )
                emitted.append(cross_pair)

    onpolicy_pair = select_dpo_pair(
        ctx,
        scored_candidates,
        min_reward_margin=onpolicy_min_margin,
        candidate_reasonings=reasonings if thinking_mode else None,
        thinking_mode=thinking_mode,
        concise_thinking_hint=concise_thinking_hint,
    )
    if onpolicy_pair is not None:
        emitted.append(onpolicy_pair)

    chosen_tok: int | None = None
    rejected_tok: int | None = None
    chosen_forced = False
    rejected_forced = False
    if onpolicy_pair is not None:
        for (_p, bd, _r, raw_r) in scored_items:
            if bd.total_reward == onpolicy_pair.chosen_reward and chosen_tok is None:
                chosen_tok = raw_r.get("think_tokens")
                chosen_forced = bool(raw_r.get("forced_close", False))
            if bd.total_reward == onpolicy_pair.rejected_reward and rejected_tok is None:
                rejected_tok = raw_r.get("think_tokens")
                rejected_forced = bool(raw_r.get("forced_close", False))

    stats = {
        "domain": domain,
        "kept_count": len(emitted),
        "has_cross_basin": cross_pair is not None,
        "has_on_policy": onpolicy_pair is not None,
        "all_failed_gates": bool(scored_items)
        and not any(bd.hard_gates.passed for _p, bd, _r, _raw in scored_items),
        "chosen_tok": chosen_tok,
        "rejected_tok": rejected_tok,
        "chosen_forced": chosen_forced,
        "rejected_forced": rejected_forced,
    }
    return emitted, stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score DPO rollouts and emit verified PreferencePair JSONL.")
    parser.add_argument("--rollouts-jsonl", required=True)
    parser.add_argument("--output-jsonl", required=True)
    parser.add_argument("--summary-json", required=True)
    parser.add_argument("--frontier-jsonl", default=None)
    parser.add_argument("--thinking-mode", choices=["off", "on"], default="off")
    parser.add_argument("--concise-thinking", action="store_true")
    parser.add_argument("--min-margin", type=float, default=5.0)
    parser.add_argument("--min-chosen-reward", type=float, default=0.0)
    parser.add_argument(
        "--min-chosen-completeness",
        type=float,
        default=0.0,
        help="Optional semantic fidelity/completeness floor (1-5) required on the chosen rollout.",
    )
    parser.add_argument(
        "--reject-strategy",
        choices=["worst", "near_miss"],
        default="worst",
        help="Negative rollout selection: 'worst' (min overall) or 'near_miss' (ALMA-R clean near-miss first).",
    )
    parser.add_argument(
        "--max-pairs-per-prompt",
        type=int,
        default=1,
        help="Max diverse pairs per prompt (1 = select_dpo_pair; >1 = select_multi_dpo_pairs with reciprocal weights).",
    )
    parser.add_argument(
        "--emit-nested-sizes",
        default="",
        help="Optional comma-separated counts (e.g. '250,500,1000') to write nested, domain-balanced subset JSONLs.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--domain-rubric",
        action="append",
        default=[],
        help="Repeatable DOMAIN=MODE override (continuity|standard|general_prose).",
    )
    parser.add_argument(
        "--domain-min-chosen-reward",
        action="append",
        default=[],
        help="Repeatable DOMAIN=FLOAT minimum chosen reward override.",
    )
    parser.add_argument(
        "--scores-jsonl",
        default=None,
        help="Optional sidecar score cache JSONL for $0 offline re-thresholding (no passage text).",
    )
    parser.add_argument("--min-frontier-reward", type=float, default=72.0)
    parser.add_argument("--min-frontier-margin", type=float, default=10.0)
    parser.add_argument("--onpolicy-min-margin", type=float, default=8.0)
    parser.add_argument("--max-preferred-think-tokens", type=int, default=450)
    parser.add_argument("--max-workers", type=int, default=8)
    parser.add_argument("--judge-model", default=DEFAULT_DECISION_MODEL)
    parser.add_argument("--static-only", action="store_true")
    parser.add_argument("--env-file", default=str(_REPO_ROOT / ".env"))
    args = parser.parse_args(argv)

    domain_rubrics = parse_domain_rubrics(args.domain_rubric)
    domain_min_chosen = parse_domain_floats(
        args.domain_min_chosen_reward, flag_name="--domain-min-chosen-reward"
    )
    scores_path = Path(args.scores_jsonl) if args.scores_jsonl else None
    score_cache = load_rollout_score_cache(scores_path)

    records = [
        json.loads(line)
        for line in Path(args.rollouts_jsonl).read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
    thinking_on = args.thinking_mode == "on"
    concise_hint = bool(args.concise_thinking and thinking_on)

    frontier_by_key: dict[tuple[str, int], dict[str, Any]] | None = None
    if args.frontier_jsonl:
        frontier_by_key = _expand_frontier_records(Path(args.frontier_jsonl))

    nested_sizes = _parse_nested_sizes(args.emit_nested_sizes)
    use_mixed_thinking = frontier_by_key is not None and thinking_on
    all_cached = (
        not use_mixed_thinking
        and frontier_by_key is None
        and scores_path is not None
        and _all_rollouts_cached(records, domain_rubrics=domain_rubrics, score_cache=score_cache)
    )

    judge_backend: GeminiDecisionBackend | None = None
    if not args.static_only and not all_cached:
        from google import genai

        api_key = load_api_key(Path(args.env_file))
        client = genai.Client(api_key=api_key, http_options={"api_version": "v1beta"})
        judge_backend = GeminiDecisionBackend(client, model=args.judge_model)

    def _run_record(
        item: tuple[int, Mapping[str, Any]],
    ) -> tuple[int, list[PreferencePair], dict[str, Any], dict[RolloutCacheKey, dict[str, Any]]]:
        idx, rec = item
        key = (str(rec["case_id"]), int(rec["chunk_index"]))
        if use_mixed_thinking:
            emitted, st = score_prompt_rollouts_mixed(
                rec,
                frontier_record=frontier_by_key.get(key) if frontier_by_key else None,
                judge_backend=judge_backend,
                thinking_mode=thinking_on,
                concise_thinking_hint=concise_hint,
                min_frontier_reward=args.min_frontier_reward,
                min_frontier_margin=args.min_frontier_margin,
                onpolicy_min_margin=args.onpolicy_min_margin,
                max_preferred_think_tokens=args.max_preferred_think_tokens,
            )
            return idx, emitted, st, {}

        domain = str(rec.get("domain") or "")
        rubric_mode = domain_rubrics.get(domain, "continuity")
        min_chosen = domain_min_chosen.get(domain, args.min_chosen_reward)
        local_cache: dict[RolloutCacheKey, dict[str, Any]] = {}
        _primary, st = score_prompt_rollouts(
            rec,
            judge_backend=judge_backend,
            thinking_mode=thinking_on,
            concise_thinking_hint=concise_hint,
            min_margin=args.min_margin,
            min_chosen_reward=min_chosen,
            min_chosen_completeness=args.min_chosen_completeness,
            rubric_mode=rubric_mode,
            reject_strategy=args.reject_strategy,
            max_pairs_per_prompt=args.max_pairs_per_prompt,
            frontier_record=frontier_by_key.get(key) if frontier_by_key is not None else None,
            has_frontier_pool=frontier_by_key is not None,
            max_preferred_think_tokens=args.max_preferred_think_tokens,
            score_cache=score_cache if scores_path is not None else None,
            cache_out=local_cache if scores_path is not None else None,
        )
        return idx, list(st.get("pairs") or ()), st, local_cache

    with ThreadPoolExecutor(max_workers=max(1, args.max_workers)) as pool:
        results = list(pool.map(_run_record, enumerate(records)))
    results.sort(key=lambda x: x[0])

    if scores_path is not None:
        merged_cache: dict[RolloutCacheKey, dict[str, Any]] = dict(score_cache)
        for _idx, _emitted, _st, local_cache in results:
            merged_cache.update(local_cache)
        if merged_cache:
            save_rollout_score_cache(scores_path, merged_cache)

    pairs: list[PreferencePair] = []
    pair_domains: list[str] = []
    domain_kept_prompts: Counter[str] = Counter()
    domain_kept_pairs: Counter[str] = Counter()
    domain_total: Counter[str] = Counter()
    domain_low_chosen: Counter[str] = Counter()
    domain_chosen_rewards: dict[str, list[float]] = {}
    domain_margins: dict[str, list[float]] = {}
    domain_rubric_used: dict[str, str] = {}
    violation_counts: Counter[str] = Counter()
    teacher_status_counts: Counter[str] = Counter()
    all_failed_gates = 0
    dropped_low_chosen = 0
    blocked_rollouts = 0
    total_cache_hits = 0
    total_cache_misses = 0
    chosen_toks: list[int] = []
    rejected_toks: list[int] = []
    chosen_forced = 0
    rejected_forced = 0
    chosen_source_counts: Counter[str] = Counter()
    rejected_source_counts: Counter[str] = Counter()

    for _idx, emitted, st, _local_cache in results:
        domain = str(st["domain"] or "unknown")
        domain_total[domain] += 1
        if "rubric_mode" in st:
            domain_rubric_used[domain] = str(st["rubric_mode"])
        if st.get("teacher_status") and st["teacher_status"] != "none":
            teacher_status_counts[str(st["teacher_status"])] += 1
        if st.get("all_failed_gates"):
            all_failed_gates += 1
        if st.get("dropped_low_chosen"):
            dropped_low_chosen += 1
            domain_low_chosen[domain] += 1
        blocked_rollouts += int(st.get("blocked_rollouts", 0))
        total_cache_hits += int(st.get("cache_hits", 0))
        total_cache_misses += int(st.get("cache_misses", 0))
        if not emitted:
            continue
        domain_kept_prompts[domain] += 1
        domain_kept_pairs[domain] += len(emitted)
        for pair in emitted:
            pairs.append(pair)
            pair_domains.append(domain)
            domain_chosen_rewards.setdefault(domain, []).append(pair.chosen_reward)
            domain_margins.setdefault(domain, []).append(pair.chosen_reward - pair.rejected_reward)
            for v in pair.rejected_violations:
                violation_counts[v] += 1
        if st["chosen_tok"] is not None:
            chosen_toks.append(int(st["chosen_tok"]))
        if st["rejected_tok"] is not None:
            rejected_toks.append(int(st["rejected_tok"]))
        if st["chosen_forced"]:
            chosen_forced += 1
        if st["rejected_forced"]:
            rejected_forced += 1
        pair_srcs = st.get("pair_sources")
        if pair_srcs:
            for c_src, r_src in pair_srcs:
                if c_src:
                    chosen_source_counts[str(c_src)] += 1
                if r_src:
                    rejected_source_counts[str(r_src)] += 1
        else:
            if st.get("chosen_source"):
                chosen_source_counts[str(st["chosen_source"])] += 1
            if st.get("rejected_source"):
                rejected_source_counts[str(st["rejected_source"])] += 1

    out_path = Path(args.output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(dump_dpo_jsonl(pairs), encoding="utf-8")

    nested_subsets_written: dict[str, dict[str, Any]] = {}
    if nested_sizes and pairs:
        nested_order = build_nested_domain_balanced_order(pair_domains, seed=args.seed)
        for sz in nested_sizes:
            if sz >= len(pairs):
                continue
            sel_indices = nested_order[:sz]
            sub_pairs = [pairs[i] for i in sel_indices]
            sub_domains = Counter(pair_domains[i] for i in sel_indices)
            sub_path = out_path.with_name(f"{out_path.stem}_n{sz}{out_path.suffix}")
            sub_path.write_text(dump_dpo_jsonl(sub_pairs), encoding="utf-8")
            nested_subsets_written[str(sz)] = {
                "path": str(sub_path),
                "pairs": len(sub_pairs),
                "by_domain": dict(sorted(sub_domains.items())),
            }

    cross_pairs = [p for p in pairs if p.mask_think_loss]
    onpolicy_pairs = [p for p in pairs if not p.mask_think_loss]
    judge_toks = judge_backend.total_input_tokens if judge_backend else 0
    by_domain_summary: dict[str, dict[str, Any]] = {}
    for d in sorted(domain_total):
        c_rews = domain_chosen_rewards.get(d, [])
        margs = domain_margins.get(d, [])
        by_domain_summary[d] = {
            "kept": domain_kept_pairs[d],
            "kept_prompts": domain_kept_prompts[d],
            "total": domain_total[d],
            "dropped_low_chosen": domain_low_chosen[d],
            "rubric_mode": domain_rubric_used.get(d, "continuity"),
            "mean_chosen_reward": round(sum(c_rews) / len(c_rews), 2) if c_rews else 0.0,
            "mean_margin": round(sum(margs) / len(margs), 2) if margs else 0.0,
        }
    summary: dict[str, Any] = {
        "thinking_mode": args.thinking_mode,
        "concise_thinking": concise_hint,
        "reject_strategy": args.reject_strategy,
        "max_pairs_per_prompt": args.max_pairs_per_prompt,
        "min_margin": args.min_margin,
        "min_chosen_reward": args.min_chosen_reward,
        "min_chosen_completeness": args.min_chosen_completeness,
        "teacher_status_counts": dict(teacher_status_counts),
        "chosen_source_counts": dict(chosen_source_counts),
        "rejected_source_counts": dict(rejected_source_counts),
        "nested_subsets": nested_subsets_written,
        "domain_rubrics": domain_rubrics,
        "domain_min_chosen_rewards": domain_min_chosen,
        "total_prompts": len(records),
        "prompts_kept": sum(domain_kept_prompts.values()),
        "pairs_kept": len(pairs),
        "clean_rejected_pairs": sum(1 for p in pairs if not p.rejected_violations),
        "keep_rate_pct": round(len(pairs) / len(records) * 100.0, 2) if records else 0.0,
        "all_failed_gates_prompts": all_failed_gates,
        "dropped_low_chosen_prompts": dropped_low_chosen,
        "blocked_rollouts": blocked_rollouts,
        "cache_hits": total_cache_hits,
        "cache_misses": total_cache_misses,
        "mean_chosen_reward": round(sum(p.chosen_reward for p in pairs) / len(pairs), 2) if pairs else 0.0,
        "mean_rejected_reward": round(sum(p.rejected_reward for p in pairs) / len(pairs), 2) if pairs else 0.0,
        "mean_margin": round(sum(p.chosen_reward - p.rejected_reward for p in pairs) / len(pairs), 2) if pairs else 0.0,
        "cross_basin_pairs": len(cross_pairs),
        "on_policy_pairs": len(onpolicy_pairs),
        "mean_cross_basin_chosen_reward": round(
            sum(p.chosen_reward for p in cross_pairs) / len(cross_pairs), 2
        )
        if cross_pairs
        else 0.0,
        "mean_cross_basin_margin": round(
            sum(p.chosen_reward - p.rejected_reward for p in cross_pairs) / len(cross_pairs), 2
        )
        if cross_pairs
        else 0.0,
        "mean_chosen_think_tok": round(sum(chosen_toks) / len(chosen_toks), 1) if chosen_toks else None,
        "mean_rejected_think_tok": round(sum(rejected_toks) / len(rejected_toks), 1) if rejected_toks else None,
        "forced_close_chosen": chosen_forced,
        "forced_close_rejected": rejected_forced,
        "by_domain": by_domain_summary,
        "rejected_violations": dict(violation_counts),
        "judge_model": (
            "static_only"
            if args.static_only
            else ("cache_only" if all_cached else args.judge_model)
        ),
        "judge_requests": judge_backend.request_count if judge_backend else 0,
        "judge_input_tokens": judge_toks,
        "est_judge_cost_usd": round((judge_toks / 1_000_000) * 0.10, 4),
    }
    summary_path = Path(args.summary_json)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[dpo-score] Kept {len(pairs)}/{len(records)} pairs -> {out_path}\n{json.dumps(summary, indent=2)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
