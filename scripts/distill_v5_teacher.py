#!/usr/bin/env python3
"""Distill RL-filtered continuous fiction SFT data from Gemini 4 Neon."""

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

from run_gemini_bench import _GeminiInteractionsBackend, load_api_key  # noqa: E402
from webnovel_tl import (  # noqa: E402
    ChatBackend,
    ChunkContext,
    GlossaryEntry,
    SFTExample,
    SourceLang,
    TranslateConfig,
    assert_no_eval_leakage,
    assert_valid_sft_example,
    dump_sft_jsonl,
    load_jsonl,
    score_rollout,
    translate_paragraphs,
)
from webnovel_tl.dataset import verify_sft_example  # noqa: E402
from webnovel_tl.judge import DEFAULT_DECISION_MODEL, DecisionBackend, GeminiDecisionBackend  # noqa: E402
from webnovel_tl.rl_env import format_numbered_chunk  # noqa: E402
from webnovel_tl.translate import (  # noqa: E402
    build_translation_messages,
    chunk_paragraphs,
    filter_active_glossary,
)

BALANCED_BRYAN_ORDER: tuple[tuple[str, str], ...] = (
    ("high_water_mark", "Bryan35406/high-water-mark"),
    ("buoys", "Bryan35406/buoys"),
    ("nykh", "Bryan35406/nykh"),
    ("agi_trilogy", "Bryan35406/agi-trilogy"),
    ("the_voice", "Bryan35406/the-voice"),
    ("fable_eightsday", "Bryan35406/fable-novel-eightsday"),
)
_SAFE_ID_RE = re.compile(r"[^A-Za-z0-9._-]+")
_WS_RE = re.compile(r"\s+")


def _norm_ws(text: str) -> str:
    return _WS_RE.sub(" ", text).strip()


def _safe_id(raw_id: str) -> str:
    return _SAFE_ID_RE.sub("_", raw_id).strip("_") or "scene"


def collect_balanced_scenes(
    dataset_rows_by_tag: Sequence[tuple[str, Sequence[Mapping[str, Any]]]],
    *,
    holdout_norm: set[str],
    max_chunks: int = 350,
    max_chunk_chars: int = 1000,
    max_chunk_paragraphs: int = 6,
) -> list[tuple[str, str, list[str]]]:
    """Select clean continuous Korean scenes in balanced story order up to max_chunks."""
    if max_chunks < 1:
        raise ValueError(f"max_chunks must be >= 1, got {max_chunks}")

    holdout_substrings = [h for h in holdout_norm if len(h) >= 8]
    selected: list[tuple[str, str, list[str]]] = []
    running_chunks = 0

    for source_tag, rows in dataset_rows_by_tag:
        for row_idx, row in enumerate(rows):
            if running_chunks >= max_chunks:
                return selected
            ko_raw = row.get("ko")
            if not isinstance(ko_raw, str):
                continue
            ko_paras = [p.strip() for p in ko_raw.split("\n\n") if p.strip()]
            if len(ko_paras) < 2:
                continue

            leaked = False
            for para in ko_paras:
                norm_p = _norm_ws(para)
                if norm_p in holdout_norm or any(sub in norm_p for sub in holdout_substrings):
                    leaked = True
                    break
            if leaked:
                continue

            chunks = chunk_paragraphs(
                ko_paras,
                max_chars=max_chunk_chars,
                max_paragraphs=max_chunk_paragraphs,
            )
            if not chunks:
                continue
            scene_id = _safe_id(str(row.get("id") or f"{source_tag}_{row_idx:03d}"))
            selected.append((source_tag, scene_id, ko_paras))
            running_chunks += len(chunks)

    return selected


def distill_and_filter_scene(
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
) -> tuple[list[SFTExample], dict[str, Any]]:
    """Translate a continuous scene sequentially and retain only RL-passing SFT chunks."""
    cfg = TranslateConfig(
        max_chunk_chars=max_chunk_chars,
        max_chunk_paragraphs=max_chunk_paragraphs,
        rolling_tail_paragraphs=rolling_tail_paragraphs,
        source_lang=SourceLang.KO,
        genre="literary_fiction",
    )
    tl_res = translate_paragraphs(
        ko_paras,
        tl_backend,
        glossary=glossary,
        config=cfg,
    )
    chunks = chunk_paragraphs(
        ko_paras,
        max_chars=max_chunk_chars,
        max_paragraphs=max_chunk_paragraphs,
    )

    kept_examples: list[SFTExample] = []
    dropped_gates = 0
    dropped_reward = 0
    rewards: list[float] = []
    violation_counts: Counter[str] = Counter()
    safe_scene = _safe_id(scene_id)

    for c_idx, (start_idx, chunk_ko) in enumerate(chunks):
        chunk_en = [_WS_RE.sub(" ", t).strip() for t in tl_res.translations[start_idx : start_idx + len(chunk_ko)]]
        if rolling_tail_paragraphs > 0 and start_idx > 0:
            lo = max(0, start_idx - rolling_tail_paragraphs)
            prev_tail = tuple(
                _WS_RE.sub(" ", t).strip()
                for t in tl_res.translations[lo:start_idx]
                if t and t.strip()
            )
        else:
            prev_tail = ()

        active_glossary = filter_active_glossary(glossary, chunk_ko)
        chunk_warn = sum(1 for w in tl_res.warnings if w.startswith(f"Chunk {c_idx}:"))
        ctx = ChunkContext(
            case_id=f"{source_tag}_{safe_scene}",
            chunk_index=c_idx,
            source_paragraphs=tuple(chunk_ko),
            prev_tail=prev_tail,
            glossary=active_glossary,
            source_lang=SourceLang.KO,
            genre="literary_fiction",
        )
        bd = score_rollout(
            ctx,
            chunk_en,
            backend=judge_backend,
            alignment_warnings=chunk_warn,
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

        sys_prompt, usr_prompt = build_translation_messages(
            chunk_ko,
            active_glossary=active_glossary,
            rolling_tail=prev_tail,
            source_lang=SourceLang.KO,
            genre="literary_fiction",
        )
        ex = SFTExample(
            example_id=f"distill_v5:{source_tag}:{safe_scene}:c{c_idx:02d}",
            source=f"distill_neon_{source_tag}",
            system_prompt=sys_prompt,
            user_prompt=usr_prompt,
            assistant_response=format_numbered_chunk(chunk_en),
            paragraph_count=len(chunk_ko),
            active_glossary_count=len(active_glossary),
        )
        sft_violations = verify_sft_example(ex)
        if sft_violations:
            dropped_gates += 1
            violation_counts["sft_verify_failed"] += 1
            continue
        assert_valid_sft_example(ex)
        kept_examples.append(ex)

    stats: dict[str, Any] = {
        "scene_id": safe_scene,
        "source_tag": source_tag,
        "total_chunks": len(chunks),
        "kept": len(kept_examples),
        "dropped_gates": dropped_gates,
        "dropped_reward": dropped_reward,
        "rewards": rewards,
        "mean_reward": round(sum(rewards) / len(rewards), 2) if rewards else 0.0,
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
    )
    assert_valid_sft_example(ex)
    return ex


def _collect_holdout_texts(repo_root: Path) -> list[str]:
    holdout_texts: list[str] = []
    candidates: list[Path] = [
        repo_root / "benchmarks" / "ko_webnovel_stress.jsonl",
        repo_root / "benchmarks" / "ko_long_context_continuity.jsonl",
    ]
    ood_dir = repo_root / "data" / "eval_packs" / "ood_v1"
    if ood_dir.is_dir():
        candidates.extend(sorted(ood_dir.glob("*.jsonl")))
    data_dir = repo_root / "data"
    if data_dir.is_dir():
        candidates.extend(sorted(data_dir.glob("*_ch*.jsonl")))

    for path in candidates:
        if not path.is_file():
            continue
        doc = load_jsonl(path.read_text(encoding="utf-8-sig"))
        holdout_texts.extend(s.raw for s in doc.segments)
    return holdout_texts


def _load_domain_glossary(repo_root: Path) -> tuple[GlossaryEntry, ...]:
    entries: list[GlossaryEntry] = []
    seen_src: set[str] = set()
    for fname in ("ko_webnovel_train_seed.jsonl", "ko_webnovel_train_seed_v2.jsonl"):
        p = repo_root / "benchmarks" / fname
        if not p.is_file():
            continue
        doc = load_jsonl(p.read_text(encoding="utf-8"))
        for g in doc.glossary:
            if g.category == "character" or g.source in seen_src:
                continue
            seen_src.add(g.source)
            entries.append(g)
    return tuple(entries)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Distill RL-filtered continuous fiction SFT data from Gemini 4.")
    parser.add_argument("--output-jsonl", default=str(_REPO_ROOT / "data" / "distill_v5" / "distill_v5_sft.jsonl"))
    parser.add_argument("--cache-dir", default=str(_REPO_ROOT / "data" / "distill_v5" / "scenes"))
    parser.add_argument("--model", default="gemini-4-neon")
    parser.add_argument("--max-chunks", type=int, default=350)
    parser.add_argument("--min-reward", type=float, default=80.0)
    parser.add_argument("--max-workers", type=int, default=6)
    parser.add_argument("--thinking-level", default="low", choices=["low", "medium", "high"])
    parser.add_argument("--max-output-tokens", type=int, default=8192)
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
    glossary = _load_domain_glossary(_REPO_ROOT)

    scenes = collect_balanced_scenes(
        dataset_rows_by_tag,
        holdout_norm=holdout_norm,
        max_chunks=args.max_chunks,
    )
    print(f"[distill] Selected {len(scenes)} balanced scenes targeting ~{args.max_chunks} chunks...", flush=True)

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
    )
    judge_backend = GeminiDecisionBackend(judge_client, model=args.judge_model)

    t0 = time.perf_counter()

    def _process_scene(item: tuple[int, tuple[str, str, list[str]]]) -> tuple[int, list[SFTExample], dict[str, Any]]:
        order_idx, (source_tag, scene_id, ko_paras) = item
        ckpt_path = cache_dir / f"{source_tag}__{scene_id}.json"
        if ckpt_path.is_file() and not args.force:
            cached = json.loads(ckpt_path.read_text(encoding="utf-8"))
            cached_stats = dict(cached["stats"])
            if int(cached_stats.get("dropped_gates", 0)) == 0:
                exs = [_dict_to_example(r) for r in cached["examples"]]
                return order_idx, exs, cached_stats

        exs, stats = distill_and_filter_scene(
            scene_id,
            source_tag,
            ko_paras,
            tl_backend=tl_backend,
            judge_backend=judge_backend,
            min_reward=args.min_reward,
            glossary=glossary,
        )
        ckpt_payload = {
            "model": args.model,
            "min_reward": args.min_reward,
            "examples": [_example_to_dict(ex) for ex in exs],
            "stats": stats,
        }
        ckpt_path.write_text(json.dumps(ckpt_payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(
            f"  [scene] {source_tag}/{scene_id}: kept {stats['kept']}/{stats['total_chunks']} "
            f"(mean_reward={stats['mean_reward']:.2f}, gates_drop={stats['dropped_gates']}, "
            f"reward_drop={stats['dropped_reward']})",
            flush=True,
        )
        return order_idx, exs, stats

    with ThreadPoolExecutor(max_workers=max(1, args.max_workers)) as pool:
        results = list(pool.map(_process_scene, enumerate(scenes)))

    results.sort(key=lambda r: r[0])
    all_examples: list[SFTExample] = []
    total_chunks = 0
    total_kept = 0
    dropped_gates = 0
    dropped_reward = 0
    all_rewards: list[float] = []
    agg_violations: Counter[str] = Counter()

    for _, exs, st in results:
        all_examples.extend(exs)
        total_chunks += int(st["total_chunks"])
        total_kept += int(st["kept"])
        dropped_gates += int(st["dropped_gates"])
        dropped_reward += int(st["dropped_reward"])
        all_rewards.extend(float(r) for r in st.get("rewards", []))
        for k, v in st.get("gate_violations", {}).items():
            agg_violations[k] += int(v)

    assert_no_eval_leakage(all_examples, holdout_texts)
    out_path = Path(args.output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(dump_sft_jsonl(all_examples), encoding="utf-8")

    keep_rate = (total_kept / total_chunks * 100.0) if total_chunks else 0.0
    mean_reward = (sum(all_rewards) / len(all_rewards)) if all_rewards else 0.0
    judge_cost = (judge_backend.total_input_tokens / 1_000_000) * 0.10
    elapsed = time.perf_counter() - t0
    print(
        f"\n[distill] Done in {elapsed:.1f}s -> {out_path}\n"
        f"  Kept: {total_kept}/{total_chunks} ({keep_rate:.1f}%) | "
        f"Dropped gates={dropped_gates}, reward<{args.min_reward}={dropped_reward}\n"
        f"  Mean continuity reward (all): {mean_reward:.2f} | Gate violations: {dict(agg_violations)}\n"
        f"  Decision API usage: {judge_backend.request_count} reqs, "
        f"{judge_backend.total_input_tokens:,} input tokens, est. judge cost=${judge_cost:.4f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
