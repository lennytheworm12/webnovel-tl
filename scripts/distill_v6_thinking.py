#!/usr/bin/env python3
"""Distill RL-filtered concise-thinking continuous fiction SFT data from Gemini 4."""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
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

from distill_v5_teacher import (  # noqa: E402
    BALANCED_BRYAN_ORDER,
    _collect_holdout_texts,
    _load_domain_glossary,
    _norm_ws,
    _safe_id,
    collect_balanced_scenes,
)
from run_gemini_bench import _GeminiInteractionsBackend, load_api_key  # noqa: E402
from webnovel_tl import (  # noqa: E402
    MAX_REASONING_CHARS,
    ChatBackend,
    ChunkContext,
    GlossaryEntry,
    SFTExample,
    SourceLang,
    assert_no_eval_leakage,
    assert_valid_sft_example,
    dump_sft_jsonl,
    load_jsonl,
    score_rollout,
)
from webnovel_tl.dataset import verify_sft_example  # noqa: E402
from webnovel_tl.judge import DEFAULT_DECISION_MODEL, DecisionBackend, GeminiDecisionBackend  # noqa: E402
from webnovel_tl.rl_env import format_numbered_chunk  # noqa: E402
from webnovel_tl.translate import (  # noqa: E402
    build_translation_messages,
    chunk_paragraphs,
    filter_active_glossary,
    parse_numbered_translation,
)

_FIRST_THINK_RE = re.compile(r"<think>([\s\S]*?)</think>", re.IGNORECASE)
_ANY_THINK_TAG_RE = re.compile(r"</?think>", re.IGNORECASE)
_WS_RE = re.compile(r"\s+")

_TEACHER_THINK_ADDENDUM = (
    "\n\nThinking Output Format (MANDATORY for distillation):\n"
    "1. Begin immediately with ONE concise `<think>...</think>` planning block "
    "(80-200 English words, strictly under 240 words) structured using these short labels:\n"
    "   - Speakers & Pronouns: who speaks or acts and pronoun/subject continuity from Recent Translated Context.\n"
    "   - Glossary & Terms: exact active glossary mappings and key proper nouns.\n"
    "   - Idioms, Honorifics & Tone: natural English phrasing for Korean idioms, register, or subtext without literal calques.\n"
    "2. Do NOT draft full-sentence translations inside `<think>`.\n"
    "3. Immediately after `</think>`, emit ONLY the numbered English translation paragraphs "
    "`[1] ...` through `[N] ...` matching the exact source count."
)


def build_thinking_distill_messages(
    chunk_ko: Sequence[str],
    *,
    active_glossary: Sequence[GlossaryEntry] = (),
    rolling_tail: Sequence[str] = (),
    source_lang: SourceLang = SourceLang.KO,
    genre: str = "literary_fiction",
) -> tuple[str, str, str, str]:
    """Return (prod_sys, prod_usr, teacher_sys, teacher_usr) with zero prod prompt drift."""
    prod_sys, prod_usr = build_translation_messages(
        chunk_ko,
        active_glossary=active_glossary,
        rolling_tail=rolling_tail,
        source_lang=source_lang,
        genre=genre,
        concise_thinking_hint=True,
    )
    teacher_sys = prod_sys + _TEACHER_THINK_ADDENDUM
    return prod_sys, prod_usr, teacher_sys, prod_usr


def parse_thinking_distill_output(
    raw_text: str,
    expected_count: int,
    *,
    max_reasoning_words: int = 300,
    max_reasoning_chars: int = MAX_REASONING_CHARS,
) -> tuple[str, list[str], list[str]]:
    """Extract and validate `<think>...</think>` reasoning plus `[1]..[N]` translation lines."""
    errors: list[str] = []
    match = _FIRST_THINK_RE.search(raw_text)
    if match is None:
        return "", [], ["missing <think>...</think> block"]
    if raw_text[: match.start()].strip():
        errors.append("unexpected text before <think>")

    reasoning = match.group(1).strip()
    after_think = raw_text[match.end() :].strip()

    if not reasoning:
        errors.append("empty <think> block")
    if _ANY_THINK_TAG_RE.search(reasoning) or _ANY_THINK_TAG_RE.search(after_think):
        errors.append("nested or trailing <think>/</think> tag")

    word_count = len(reasoning.split())
    if word_count > max_reasoning_words:
        errors.append(f"reasoning too long ({word_count} > {max_reasoning_words} words)")
    if len(reasoning) > max_reasoning_chars:
        errors.append(f"reasoning exceeds {max_reasoning_chars} chars ({len(reasoning)})")

    if not after_think:
        errors.append("missing translation after </think>")
        return reasoning, [], errors

    parsed, warnings = parse_numbered_translation(after_think, expected_count)
    cleaned = [_WS_RE.sub(" ", p).strip() for p in parsed]
    if warnings:
        errors.append(f"numbering drift: {warnings[0]}")
    if len(cleaned) != expected_count or any(not p for p in cleaned):
        errors.append("empty or mismatched numbered paragraph(s)")

    return reasoning, cleaned, errors


def distill_thinking_scene(
    scene_id: str,
    source_tag: str,
    ko_paras: Sequence[str],
    *,
    tl_backend: ChatBackend,
    judge_backend: DecisionBackend | None,
    min_reward: float = 80.0,
    max_chunk_chars: int = 1000,
    max_chunk_paragraphs: int = 6,
    rolling_tail_paragraphs: int = 3,
    glossary: Sequence[GlossaryEntry] = (),
    genre: str = "literary_fiction",
    max_reasoning_words: int = 300,
) -> tuple[list[SFTExample], dict[str, Any]]:
    """Translate a continuous scene with concise `<think>` traces and keep RL-passing chunks."""
    chunks = chunk_paragraphs(
        ko_paras,
        max_chars=max_chunk_chars,
        max_paragraphs=max_chunk_paragraphs,
    )
    kept_examples: list[SFTExample] = []
    dropped_parse = 0
    dropped_gates = 0
    dropped_reward = 0
    rewards: list[float] = []
    reasoning_words: list[int] = []
    reasoning_chars: list[int] = []
    parse_errors_counter: Counter[str] = Counter()
    violation_counts: Counter[str] = Counter()
    safe_scene = _safe_id(scene_id)
    rolling_tail: list[str] = []

    for c_idx, (_start_idx, chunk_ko) in enumerate(chunks):
        active_glossary = filter_active_glossary(glossary, chunk_ko)
        prev_tail = tuple(rolling_tail[-rolling_tail_paragraphs:]) if rolling_tail_paragraphs > 0 else ()
        prod_sys, prod_usr, teacher_sys, teacher_usr = build_thinking_distill_messages(
            chunk_ko,
            active_glossary=active_glossary,
            rolling_tail=prev_tail,
            source_lang=SourceLang.KO,
            genre=genre,
        )

        raw_reply = tl_backend.complete(teacher_sys, teacher_usr)
        reasoning, chunk_en, parse_errors = parse_thinking_distill_output(
            raw_reply,
            len(chunk_ko),
            max_reasoning_words=max_reasoning_words,
        )

        # Advance rolling context cleanly using translated lines whenever alignment succeeded.
        if chunk_en and len(chunk_en) == len(chunk_ko) and rolling_tail_paragraphs > 0:
            non_empty = [t for t in chunk_en if t]
            rolling_tail = (rolling_tail + non_empty)[-rolling_tail_paragraphs:]

        if parse_errors:
            dropped_parse += 1
            for err in parse_errors:
                parse_errors_counter[err.split(":", 1)[0]] += 1
            continue

        ctx = ChunkContext(
            case_id=f"{source_tag}_{safe_scene}",
            chunk_index=c_idx,
            source_paragraphs=tuple(chunk_ko),
            prev_tail=prev_tail,
            glossary=active_glossary,
            source_lang=SourceLang.KO,
            genre=genre,
        )
        bd = score_rollout(
            ctx,
            chunk_en,
            backend=judge_backend,
            alignment_warnings=0,
        )
        rewards.append(bd.total_reward)

        if not bd.hard_gates.passed:
            dropped_gates += 1
            for v in bd.hard_gates.violations:
                violation_counts[v] += 1
            continue

        if bd.total_reward < min_reward:
            dropped_reward += 1
            continue

        ex = SFTExample(
            example_id=f"distill_v6:{source_tag}:{safe_scene}:c{c_idx:02d}",
            source=f"distill_v6_neon_{source_tag}",
            system_prompt=prod_sys,
            user_prompt=prod_usr,
            assistant_response=format_numbered_chunk(chunk_en),
            paragraph_count=len(chunk_ko),
            active_glossary_count=len(active_glossary),
            reasoning=reasoning,
        )
        sft_violations = verify_sft_example(ex)
        if sft_violations:
            dropped_gates += 1
            violation_counts["sft_verify_failed"] += 1
            continue
        assert_valid_sft_example(ex)
        reasoning_words.append(len(reasoning.split()))
        reasoning_chars.append(len(reasoning))
        kept_examples.append(ex)

    stats: dict[str, Any] = {
        "scene_id": safe_scene,
        "source_tag": source_tag,
        "total_chunks": len(chunks),
        "kept": len(kept_examples),
        "dropped_parse": dropped_parse,
        "dropped_gates": dropped_gates,
        "dropped_reward": dropped_reward,
        "rewards": rewards,
        "mean_reward": round(sum(rewards) / len(rewards), 2) if rewards else 0.0,
        "reasoning_words": reasoning_words,
        "reasoning_chars": reasoning_chars,
        "parse_errors": dict(parse_errors_counter),
        "gate_violations": dict(violation_counts),
    }
    return kept_examples, stats


def _example_to_dict(ex: SFTExample) -> dict[str, Any]:
    return {
        "example_id": ex.example_id,
        "source": ex.source,
        "system_prompt": ex.system_prompt,
        "user_prompt": ex.user_prompt,
        "assistant_response": ex.assistant_response,
        "paragraph_count": ex.paragraph_count,
        "active_glossary_count": ex.active_glossary_count,
        "reasoning": ex.reasoning,
    }


def _dict_to_example(obj: Mapping[str, Any]) -> SFTExample:
    ex = SFTExample(
        example_id=str(obj["example_id"]),
        source=str(obj["source"]),
        system_prompt=str(obj["system_prompt"]),
        user_prompt=str(obj["user_prompt"]),
        assistant_response=str(obj["assistant_response"]),
        paragraph_count=int(obj["paragraph_count"]),
        active_glossary_count=int(obj["active_glossary_count"]),
        reasoning=str(obj.get("reasoning", "")),
    )
    assert_valid_sft_example(ex)
    return ex


def _load_seed_scenes(
    repo_root: Path,
) -> list[tuple[str, str, list[str], tuple[GlossaryEntry, ...], str]]:
    """Load training seed documents as sequential scenes with their native glossaries."""
    seed_specs: list[tuple[str, str, str]] = [
        ("seed_v1", "ko_webnovel_train_seed", "ko_webnovel_train_seed.jsonl"),
        ("seed_v2", "ko_webnovel_train_seed_v2", "ko_webnovel_train_seed_v2.jsonl"),
    ]
    out: list[tuple[str, str, list[str], tuple[GlossaryEntry, ...], str]] = []
    for source_tag, scene_id, fname in seed_specs:
        path = repo_root / "benchmarks" / fname
        if not path.is_file():
            continue
        doc = load_jsonl(path.read_text(encoding="utf-8-sig"))
        ko_paras = [s.raw for s in doc.segments]
        if ko_paras:
            out.append(
                (source_tag, scene_id, ko_paras, doc.glossary, doc.genre or "literary_fiction")
            )
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Distill RL-filtered concise-thinking continuous fiction SFT data from Gemini 4."
    )
    parser.add_argument(
        "--output-jsonl",
        default=str(_REPO_ROOT / "data" / "distill_v6" / "distill_v6_thinking_sft.jsonl"),
    )
    parser.add_argument(
        "--cache-dir",
        default=str(_REPO_ROOT / "data" / "distill_v6" / "scenes"),
    )
    parser.add_argument(
        "--summary-json",
        default=str(_REPO_ROOT / "data" / "distill_v6" / "distill_v6_summary.json"),
    )
    parser.add_argument("--model", default="gemini-4-neon")
    parser.add_argument("--max-chunks", type=int, default=420)
    parser.add_argument("--min-reward", type=float, default=80.0)
    parser.add_argument("--max-reasoning-words", type=int, default=300)
    parser.add_argument("--max-workers", type=int, default=6)
    parser.add_argument("--thinking-level", default="low", choices=["low", "medium", "high"])
    parser.add_argument("--max-output-tokens", type=int, default=8192)
    parser.add_argument(
        "--include-seeds",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Also distill concise-thinking traces for train_seed and train_seed_v2.",
    )
    parser.add_argument("--judge-model", default=DEFAULT_DECISION_MODEL)
    parser.add_argument("--env-file", default=str(_REPO_ROOT / ".env"))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    from google import genai
    from huggingface_hub import hf_hub_download

    dataset_rows_by_tag: list[tuple[str, list[dict[str, Any]]]] = []
    for tag, repo_id in BALANCED_BRYAN_ORDER:
        local_path = hf_hub_download(
            repo_id=repo_id,
            repo_type="dataset",
            filename="parallel.jsonl",
        )
        rows = [
            json.loads(line)
            for line in Path(local_path).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        dataset_rows_by_tag.append((tag, rows))

    holdout_texts = _collect_holdout_texts(_REPO_ROOT)
    holdout_norm = {_norm_ws(t) for t in holdout_texts if t.strip()}
    domain_glossary = _load_domain_glossary(_REPO_ROOT)

    bryan_scenes = collect_balanced_scenes(
        dataset_rows_by_tag,
        holdout_norm=holdout_norm,
        max_chunks=args.max_chunks,
    )
    scene_jobs: list[tuple[str, str, list[str], tuple[GlossaryEntry, ...], str]] = [
        (source_tag, scene_id, ko_paras, domain_glossary, "literary_fiction")
        for source_tag, scene_id, ko_paras in bryan_scenes
    ]
    if args.include_seeds:
        scene_jobs.extend(_load_seed_scenes(_REPO_ROOT))

    print(
        f"[distill-v6] Selected {len(scene_jobs)} scene(s) "
        f"(bryan={len(bryan_scenes)} targeting ~{args.max_chunks} chunks, "
        f"seeds={len(scene_jobs) - len(bryan_scenes)})...",
        flush=True,
    )

    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    api_key = load_api_key(Path(args.env_file))
    tl_client = genai.Client(api_key=api_key)
    judge_client = genai.Client(api_key=api_key, http_options={"api_version": "v1beta"})
    tl_backend = _GeminiInteractionsBackend(
        tl_client,
        args.model,
        max_output_tokens=args.max_output_tokens,
        thinking_level=args.thinking_level,
        timeout_s=180.0,
        max_retries=4,
    )
    judge_backend = GeminiDecisionBackend(judge_client, model=args.judge_model)

    t0 = time.perf_counter()

    def _process_scene(
        item: tuple[int, tuple[str, str, list[str], tuple[GlossaryEntry, ...], str]],
    ) -> tuple[int, list[SFTExample], dict[str, Any]]:
        order_idx, (source_tag, scene_id, ko_paras, scene_glossary, scene_genre) = item
        ckpt_path = cache_dir / f"{source_tag}__{_safe_id(scene_id)}.json"
        if ckpt_path.is_file() and not args.force:
            cached = json.loads(ckpt_path.read_text(encoding="utf-8"))
            cached_stats = dict(cached["stats"])
            if int(cached_stats.get("dropped_gates", 0)) == 0 and int(
                cached_stats.get("dropped_parse", 0)
            ) == 0:
                exs = [_dict_to_example(r) for r in cached["examples"]]
                return order_idx, exs, cached_stats

        exs, stats = distill_thinking_scene(
            scene_id,
            source_tag,
            ko_paras,
            tl_backend=tl_backend,
            judge_backend=judge_backend,
            min_reward=args.min_reward,
            glossary=scene_glossary,
            genre=scene_genre,
            max_reasoning_words=args.max_reasoning_words,
        )
        ckpt_payload = {
            "model": args.model,
            "min_reward": args.min_reward,
            "examples": [_example_to_dict(ex) for ex in exs],
            "stats": stats,
        }
        ckpt_path.write_text(json.dumps(ckpt_payload, ensure_ascii=False, indent=2), encoding="utf-8")
        words = stats.get("reasoning_words") or [0]
        mean_w = sum(words) / len(words) if stats["kept"] else 0.0
        print(
            f"  [scene] {source_tag}/{scene_id}: kept {stats['kept']}/{stats['total_chunks']} "
            f"(mean_reward={stats['mean_reward']:.2f}, mean_think_words={mean_w:.1f}, "
            f"parse_drop={stats['dropped_parse']}, gates_drop={stats['dropped_gates']}, "
            f"reward_drop={stats['dropped_reward']})",
            flush=True,
        )
        return order_idx, exs, stats

    with ThreadPoolExecutor(max_workers=max(1, args.max_workers)) as pool:
        results = list(pool.map(_process_scene, enumerate(scene_jobs)))

    results.sort(key=lambda r: r[0])
    all_examples: list[SFTExample] = []
    total_chunks = 0
    total_kept = 0
    dropped_parse = 0
    dropped_gates = 0
    dropped_reward = 0
    all_rewards: list[float] = []
    all_words: list[int] = []
    all_chars: list[int] = []
    agg_parse_errors: Counter[str] = Counter()
    agg_violations: Counter[str] = Counter()

    for _, exs, st in results:
        all_examples.extend(exs)
        total_chunks += int(st["total_chunks"])
        total_kept += int(st["kept"])
        dropped_parse += int(st.get("dropped_parse", 0))
        dropped_gates += int(st.get("dropped_gates", 0))
        dropped_reward += int(st.get("dropped_reward", 0))
        all_rewards.extend(float(r) for r in st.get("rewards", []))
        all_words.extend(int(w) for w in st.get("reasoning_words", []))
        all_chars.extend(int(c) for c in st.get("reasoning_chars", []))
        for k, v in st.get("parse_errors", {}).items():
            agg_parse_errors[k] += int(v)
        for k, v in st.get("gate_violations", {}).items():
            agg_violations[k] += int(v)

    assert_no_eval_leakage(all_examples, holdout_texts)
    out_path = Path(args.output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(dump_sft_jsonl(all_examples), encoding="utf-8")

    keep_rate = (total_kept / total_chunks * 100.0) if total_chunks else 0.0
    mean_reward = (sum(all_rewards) / len(all_rewards)) if all_rewards else 0.0
    mean_words = (sum(all_words) / len(all_words)) if all_words else 0.0
    max_words = max(all_words) if all_words else 0
    mean_chars = (sum(all_chars) / len(all_chars)) if all_chars else 0.0
    judge_cost = (judge_backend.total_input_tokens / 1_000_000) * 0.10
    elapsed = time.perf_counter() - t0

    summary = {
        "model": args.model,
        "judge_model": args.judge_model,
        "thinking_level": args.thinking_level,
        "min_reward": args.min_reward,
        "include_seeds": bool(args.include_seeds),
        "scene_count": len(scene_jobs),
        "total_chunks": total_chunks,
        "kept_chunks": total_kept,
        "keep_rate_pct": round(keep_rate, 2),
        "dropped_parse": dropped_parse,
        "dropped_gates": dropped_gates,
        "dropped_reward": dropped_reward,
        "mean_reward_all": round(mean_reward, 2),
        "mean_reasoning_words": round(mean_words, 1),
        "max_reasoning_words": max_words,
        "mean_reasoning_chars": round(mean_chars, 1),
        "parse_errors": dict(agg_parse_errors),
        "gate_violations": dict(agg_violations),
        "teacher_requests": tl_backend.request_count,
        "teacher_input_tokens": tl_backend.input_tokens,
        "teacher_output_tokens": tl_backend.output_tokens,
        "judge_requests": judge_backend.request_count,
        "judge_input_tokens": judge_backend.total_input_tokens,
        "est_judge_cost_usd": round(judge_cost, 4),
        "wall_seconds": round(elapsed, 2),
    }
    summary_path = Path(args.summary_json)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        f"\n[distill-v6] Done in {elapsed:.1f}s -> {out_path}\n"
        f"  Kept: {total_kept}/{total_chunks} ({keep_rate:.1f}%) | "
        f"Dropped parse={dropped_parse}, gates={dropped_gates}, reward<{args.min_reward}={dropped_reward}\n"
        f"  Mean reward (all): {mean_reward:.2f} | Reasoning words: mean={mean_words:.1f}, max={max_words}\n"
        f"  Parse errors: {dict(agg_parse_errors)} | Gate violations: {dict(agg_violations)}\n"
        f"  Teacher tokens: in={tl_backend.input_tokens:,}, out={tl_backend.output_tokens:,} | "
        f"Judge: {judge_backend.request_count} reqs, {judge_backend.total_input_tokens:,} tok (${judge_cost:.4f})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
