#!/usr/bin/env python3
"""Filter raw translated v9 scenes with Layer 1 gates + gemini-decision-2 into verified SFT JSONL."""

from __future__ import annotations

import argparse
import hashlib
import json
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

from run_gemini_bench import load_api_key  # noqa: E402
from webnovel_tl import (  # noqa: E402
    ChunkContext,
    SFTExample,
    SourceLang,
    assert_valid_sft_example,
    score_rollout,
)
from webnovel_tl.dataset import verify_sft_example  # noqa: E402
from webnovel_tl.judge import DEFAULT_DECISION_MODEL, DecisionBackend, GeminiDecisionBackend  # noqa: E402
from webnovel_tl.rl_env import format_numbered_chunk  # noqa: E402
from webnovel_tl.translate import build_translation_messages  # noqa: E402

VALID_RUBRIC_MODES = frozenset({"continuity", "standard", "general_prose"})
ScoreCacheKey = tuple[str, str, int, str, str]


def _is_blocked_content_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return "prohibited_content" in msg or "input blocked" in msg or "sensitive words" in msg


def parse_bucket_rubrics(specs: Sequence[str] | None) -> dict[str, str]:
    """Parse repeatable BUCKET=MODE overrides and validate rubric mode."""
    overrides: dict[str, str] = {}
    for raw in specs or ():
        if "=" not in raw:
            raise ValueError(f"Invalid --bucket-rubric {raw!r}: expected BUCKET=MODE")
        bucket, mode = raw.split("=", 1)
        bucket = bucket.strip()
        mode = mode.strip()
        if not bucket:
            raise ValueError(f"Invalid --bucket-rubric {raw!r}: bucket must be non-empty")
        if mode not in VALID_RUBRIC_MODES:
            raise ValueError(
                f"Invalid --bucket-rubric {raw!r}: mode must be one of {sorted(VALID_RUBRIC_MODES)}"
            )
        overrides[bucket] = mode
    return overrides


def parse_bucket_floats(specs: Sequence[str] | None, *, flag_name: str) -> dict[str, float]:
    """Parse repeatable BUCKET=FLOAT overrides."""
    overrides: dict[str, float] = {}
    for raw in specs or ():
        if "=" not in raw:
            raise ValueError(f"Invalid {flag_name} {raw!r}: expected BUCKET=FLOAT")
        bucket, val_str = raw.split("=", 1)
        bucket = bucket.strip()
        val_str = val_str.strip()
        if not bucket:
            raise ValueError(f"Invalid {flag_name} {raw!r}: bucket must be non-empty")
        try:
            overrides[bucket] = float(val_str)
        except ValueError as exc:
            raise ValueError(
                f"Invalid {flag_name} {raw!r}: {val_str!r} is not a valid float"
            ) from exc
    return overrides


def compute_chunk_sha256(
    source_paragraphs: Sequence[str],
    prev_tail: Sequence[str],
    translations: Sequence[str],
) -> str:
    """Hash exact (source_paragraphs, prev_tail, translations) for deterministic cache lookup."""
    payload = json.dumps(
        [list(source_paragraphs), list(prev_tail), list(translations)],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _make_score_cache_key(
    bucket: str,
    scene_id: str,
    chunk_index: int,
    rubric_mode: str,
    translations_sha256: str,
) -> ScoreCacheKey:
    return (bucket, scene_id, int(chunk_index), rubric_mode, translations_sha256)


def load_score_cache(path: Path | None) -> dict[ScoreCacheKey, dict[str, Any]]:
    """Load sidecar chunk score cache JSONL when present."""
    cache: dict[ScoreCacheKey, dict[str, Any]] = {}
    if path is None or not path.is_file():
        return cache
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        key = _make_score_cache_key(
            str(obj["bucket"]),
            str(obj["scene_id"]),
            int(obj["chunk_index"]),
            str(obj["rubric_mode"]),
            str(obj["translations_sha256"]),
        )
        cache[key] = obj
    return cache


def save_score_cache(
    path: Path,
    cache_entries: Mapping[ScoreCacheKey, Mapping[str, Any]],
) -> None:
    """Persist score cache deterministically (metadata & scores only, never passage text)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        json.dumps(cache_entries[k], ensure_ascii=False, sort_keys=True)
        for k in sorted(cache_entries)
    ]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def _resolve_bucket_rubric(
    bucket: str,
    rolling_tail: int,
    bucket_rubrics: Mapping[str, str],
) -> str:
    if bucket in bucket_rubrics:
        mode = bucket_rubrics[bucket]
        if mode not in VALID_RUBRIC_MODES:
            raise ValueError(
                f"Invalid rubric_mode {mode!r} for bucket {bucket!r}: "
                f"expected one of {sorted(VALID_RUBRIC_MODES)}"
            )
        return mode
    return "standard" if rolling_tail == 0 else "continuity"


def _all_chunks_cached(
    records: Sequence[Mapping[str, Any]],
    *,
    bucket_rubrics: Mapping[str, str],
    score_cache: Mapping[ScoreCacheKey, Mapping[str, Any]],
) -> bool:
    """Return True if every alignment-valid chunk in records already has a cache hit."""
    if not score_cache:
        return False
    for rec in records:
        bucket = str(rec.get("bucket") or "unknown")
        scene_id = str(rec.get("scene_id") or "scene")
        rolling_tail = int(rec.get("rolling_tail", 3))
        rubric_mode = _resolve_bucket_rubric(bucket, rolling_tail, bucket_rubrics)
        for ch in rec.get("chunks") or ():
            src_paras = tuple(str(x) for x in ch.get("source_paragraphs") or ())
            prev_tail = tuple(str(x) for x in ch.get("prev_tail") or () if str(x).strip())
            translations = [str(x).strip() for x in ch.get("translations") or ()]
            if not src_paras or len(translations) != len(src_paras) or any(not t for t in translations):
                continue
            sha = compute_chunk_sha256(src_paras, prev_tail, translations)
            key = _make_score_cache_key(
                bucket, scene_id, int(ch.get("chunk_index", 0)), rubric_mode, sha
            )
            if key not in score_cache:
                return False
    return True


def filter_translated_scenes(
    records: Sequence[Mapping[str, Any]],
    *,
    judge_backend: DecisionBackend | None,
    min_reward: float = 74.0,
    min_reward_standard: float | None = None,
    bucket_rubrics: Mapping[str, str] | None = None,
    bucket_min_rewards: Mapping[str, float] | None = None,
    bucket_min_fidelity: Mapping[str, float] | None = None,
    scores_jsonl: Path | None = None,
    source_prefix: str = "v9_agy",
    max_workers: int = 1,
) -> tuple[list[SFTExample], dict[str, Any]]:
    """Score every translated chunk with Layer 1 hard gates + Decision API (or cache).

    Routes rolling_tail == 0 independent-sentence scenes to rubric_mode='standard'
    and continuous scenes (rolling_tail > 0) to rubric_mode='continuity', unless
    overridden per bucket via bucket_rubrics.
    """
    std_threshold = float(min_reward if min_reward_standard is None else min_reward_standard)
    rubric_overrides = dict(bucket_rubrics or {})
    for b, mode in rubric_overrides.items():
        if mode not in VALID_RUBRIC_MODES:
            raise ValueError(
                f"Invalid rubric_mode {mode!r} for bucket {b!r}: "
                f"expected one of {sorted(VALID_RUBRIC_MODES)}"
            )
    reward_overrides = {str(k): float(v) for k, v in (bucket_min_rewards or {}).items()}
    fidelity_overrides = {str(k): float(v) for k, v in (bucket_min_fidelity or {}).items()}
    score_cache = load_score_cache(scores_jsonl)

    tasks: list[dict[str, Any]] = []
    scenes_by_bucket: Counter[str] = Counter()
    for rec in records:
        bucket = str(rec.get("bucket") or "unknown")
        scene_id = str(rec.get("scene_id") or "scene")
        genre = str(rec.get("genre") or "")
        rolling_tail = int(rec.get("rolling_tail", 3))
        rubric_mode = _resolve_bucket_rubric(bucket, rolling_tail, rubric_overrides)
        if bucket in reward_overrides:
            threshold = reward_overrides[bucket]
        elif rubric_mode == "standard":
            threshold = std_threshold
        else:
            threshold = float(min_reward)
        min_fidelity = fidelity_overrides.get(bucket)
        scenes_by_bucket[bucket] += 1
        for ch in rec.get("chunks") or ():
            tasks.append(
                {
                    "bucket": bucket,
                    "scene_id": scene_id,
                    "genre": genre,
                    "rubric_mode": rubric_mode,
                    "threshold": threshold,
                    "min_fidelity": min_fidelity,
                    "chunk_index": int(ch.get("chunk_index", 0)),
                    "source_paragraphs": tuple(str(x) for x in ch.get("source_paragraphs") or ()),
                    "prev_tail": tuple(str(x) for x in ch.get("prev_tail") or () if str(x).strip()),
                    "translations": [str(x).strip() for x in ch.get("translations") or ()],
                }
            )

    def _eval_one(task: dict[str, Any]) -> dict[str, Any]:
        src_paras = task["source_paragraphs"]
        prev_tail = task["prev_tail"]
        translations = task["translations"]
        bucket = task["bucket"]
        scene_id = task["scene_id"]
        c_idx = task["chunk_index"]
        genre = task["genre"]
        rubric_mode = task["rubric_mode"]
        min_fidelity = task["min_fidelity"]

        if not src_paras or len(translations) != len(src_paras) or any(not t for t in translations):
            return {
                "status": "dropped_align",
                "violations": ("alignment_or_empty",),
                "cache_hit": False,
                "task": task,
            }

        sha = compute_chunk_sha256(src_paras, prev_tail, translations)
        cache_key = _make_score_cache_key(bucket, scene_id, c_idx, rubric_mode, sha)
        cached = score_cache.get(cache_key)
        cache_hit = cached is not None

        if cached is not None:
            cache_record = dict(cached)
            if cached.get("judge_blocked"):
                return {
                    "status": "dropped_gates",
                    "violations": ("judge_blocked_content",),
                    "cache_hit": True,
                    "cache_key": cache_key,
                    "cache_record": cache_record,
                    "task": task,
                }
            passed_hard_gates = bool(cached["passed_hard_gates"])
            gate_violations = tuple(str(v) for v in cached.get("violations") or ())
            completeness_score = (
                float(cached["completeness_score"])
                if cached.get("completeness_score") is not None
                else None
            )
            total_reward = float(cached["total_reward"])
        else:
            if judge_backend is None:
                raise RuntimeError(
                    f"Uncached chunk {bucket}/{scene_id}#c{c_idx} ({rubric_mode}) requires judge_backend"
                )
            ctx = ChunkContext(
                case_id=f"{bucket}_{scene_id}",
                chunk_index=c_idx,
                source_paragraphs=src_paras,
                prev_tail=prev_tail,
                glossary=(),
                source_lang=SourceLang.KO,
                genre=genre,
            )
            try:
                bd = score_rollout(
                    ctx,
                    translations,
                    backend=judge_backend,
                    alignment_warnings=0,
                    rubric_mode=rubric_mode,
                )
            except Exception as exc:  # noqa: BLE001
                if _is_blocked_content_error(exc):
                    print(f"[skip] judge_blocked_content {bucket}/{scene_id}#c{c_idx}", flush=True)
                    blocked_record = {
                        "bucket": bucket,
                        "scene_id": scene_id,
                        "chunk_index": c_idx,
                        "rubric_mode": rubric_mode,
                        "translations_sha256": sha,
                        "passed_hard_gates": False,
                        "violations": ["judge_blocked_content"],
                        "static_score": None,
                        "continuity_score": None,
                        "fluency_score": None,
                        "voice_score": None,
                        "completeness_score": None,
                        "rubric_score": None,
                        "total_reward": None,
                        "judge_blocked": True,
                    }
                    return {
                        "status": "dropped_gates",
                        "violations": ("judge_blocked_content",),
                        "cache_hit": False,
                        "cache_key": cache_key,
                        "cache_record": blocked_record,
                        "task": task,
                    }
                raise

            passed_hard_gates = bool(bd.hard_gates.passed)
            gate_violations = tuple(bd.hard_gates.violations)
            completeness_score = bd.completeness_score
            total_reward = float(bd.total_reward)
            cache_record = {
                "bucket": bucket,
                "scene_id": scene_id,
                "chunk_index": c_idx,
                "rubric_mode": rubric_mode,
                "translations_sha256": sha,
                "passed_hard_gates": passed_hard_gates,
                "violations": list(gate_violations),
                "static_score": bd.static_score,
                "continuity_score": bd.continuity_score,
                "fluency_score": bd.fluency_score,
                "voice_score": bd.voice_score,
                "completeness_score": bd.completeness_score,
                "rubric_score": bd.rubric_score,
                "total_reward": total_reward,
            }

        if not passed_hard_gates:
            return {
                "status": "dropped_gates",
                "reward": total_reward,
                "violations": gate_violations,
                "cache_hit": cache_hit,
                "cache_key": cache_key,
                "cache_record": cache_record,
                "task": task,
            }
        if total_reward < task["threshold"]:
            return {
                "status": "dropped_reward",
                "reward": total_reward,
                "violations": (),
                "cache_hit": cache_hit,
                "cache_key": cache_key,
                "cache_record": cache_record,
                "task": task,
            }
        if min_fidelity is not None and (
            completeness_score is None or completeness_score < min_fidelity
        ):
            return {
                "status": "dropped_reward",
                "reward": total_reward,
                "violations": ("below_min_fidelity",),
                "fidelity_drop": True,
                "cache_hit": cache_hit,
                "cache_key": cache_key,
                "cache_record": cache_record,
                "task": task,
            }

        sys_p, usr_p = build_translation_messages(
            src_paras,
            active_glossary=(),
            rolling_tail=prev_tail,
            source_lang=SourceLang.KO,
            genre=genre,
            concise_thinking_hint=False,
        )
        ex = SFTExample(
            example_id=f"v9:{bucket}:{scene_id}:c{c_idx:02d}",
            source=f"{source_prefix}_{bucket}",
            system_prompt=sys_p,
            user_prompt=usr_p,
            assistant_response=format_numbered_chunk(translations),
            paragraph_count=len(src_paras),
            active_glossary_count=0,
        )
        if verify_sft_example(ex):
            return {
                "status": "dropped_gates",
                "reward": total_reward,
                "violations": ("sft_verify_failed",),
                "cache_hit": cache_hit,
                "cache_key": cache_key,
                "cache_record": cache_record,
                "task": task,
            }
        assert_valid_sft_example(ex)
        return {
            "status": "kept",
            "reward": total_reward,
            "example": ex,
            "violations": (),
            "cache_hit": cache_hit,
            "cache_key": cache_key,
            "cache_record": cache_record,
            "task": task,
        }

    if max_workers > 1 and len(tasks) > 1:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            outcomes = list(pool.map(_eval_one, tasks))
    else:
        outcomes = [_eval_one(t) for t in tasks]

    kept: list[SFTExample] = []
    violations: Counter[str] = Counter()
    by_bucket: dict[str, dict[str, Any]] = {}
    all_rewards: list[float] = []
    total_chunks = 0
    dropped_align = 0
    dropped_gates = 0
    dropped_reward = 0
    fidelity_drops = 0
    cache_hits = 0

    for out in outcomes:
        t = out["task"]
        bucket = t["bucket"]
        bs = by_bucket.setdefault(
            bucket,
            {
                "scenes": scenes_by_bucket[bucket],
                "rubric_mode": t["rubric_mode"],
                "min_reward": t["threshold"],
                "min_fidelity": t["min_fidelity"],
                "chunks": 0,
                "kept": 0,
                "dropped_align": 0,
                "dropped_gates": 0,
                "dropped_reward": 0,
                "fidelity_drops": 0,
                "rewards": [],
            },
        )
        total_chunks += 1
        bs["chunks"] += 1
        if out.get("cache_hit"):
            cache_hits += 1
        if "cache_key" in out and "cache_record" in out:
            score_cache[out["cache_key"]] = out["cache_record"]
        if "reward" in out:
            all_rewards.append(out["reward"])
            bs["rewards"].append(out["reward"])
        for v in out["violations"]:
            violations[v] += 1
        if out.get("fidelity_drop"):
            fidelity_drops += 1
            bs["fidelity_drops"] += 1

        st = out["status"]
        if st == "kept":
            kept.append(out["example"])
            bs["kept"] += 1
        elif st == "dropped_align":
            dropped_align += 1
            bs["dropped_align"] += 1
        elif st == "dropped_gates":
            dropped_gates += 1
            bs["dropped_gates"] += 1
        elif st == "dropped_reward":
            dropped_reward += 1
            bs["dropped_reward"] += 1

    if scores_jsonl is not None:
        save_score_cache(scores_jsonl, score_cache)

    judge_in = int(getattr(judge_backend, "total_input_tokens", 0)) if judge_backend is not None else 0
    judge_reqs = int(getattr(judge_backend, "request_count", 0)) if judge_backend is not None else 0
    by_bucket_out: dict[str, Any] = {}
    for b, bs in sorted(by_bucket.items()):
        rs = bs["rewards"]
        ch_n = bs["chunks"]
        kp_n = bs["kept"]
        entry: dict[str, Any] = {
            "scenes": bs["scenes"],
            "rubric_mode": bs["rubric_mode"],
            "min_reward": bs["min_reward"],
            "chunks": ch_n,
            "kept": kp_n,
            "keep_rate_pct": round(100.0 * kp_n / ch_n, 2) if ch_n else 0.0,
            "mean_reward": round(sum(rs) / len(rs), 2) if rs else 0.0,
            "dropped_align": bs["dropped_align"],
            "dropped_gates": bs["dropped_gates"],
            "dropped_reward": bs["dropped_reward"],
        }
        if bs["min_fidelity"] is not None:
            entry["min_fidelity"] = bs["min_fidelity"]
            entry["fidelity_drops"] = bs["fidelity_drops"]
        by_bucket_out[b] = entry

    summary = {
        "min_reward": min_reward,
        "min_reward_standard": std_threshold,
        "total_scenes": len(records),
        "total_chunks": total_chunks,
        "kept_examples": len(kept),
        "keep_rate_pct": round(100.0 * len(kept) / total_chunks, 2) if total_chunks else 0.0,
        "mean_reward_all": round(sum(all_rewards) / len(all_rewards), 2) if all_rewards else 0.0,
        "dropped_align": dropped_align,
        "dropped_gates": dropped_gates,
        "dropped_reward": dropped_reward,
        "fidelity_drops": fidelity_drops,
        "cache_hits": cache_hits,
        "gate_violations": dict(violations),
        "by_bucket": by_bucket_out,
        "judge_requests": judge_reqs,
        "judge_input_tokens": judge_in,
        "est_judge_cost_usd": round((judge_in / 1_000_000) * 0.10, 4),
    }
    return kept, summary


def _serialize_sft_example(ex: SFTExample) -> dict[str, Any]:
    return {
        "example_id": ex.example_id,
        "source": ex.source,
        "system_prompt": ex.system_prompt,
        "user_prompt": ex.user_prompt,
        "assistant_response": ex.assistant_response,
        "paragraph_count": ex.paragraph_count,
        "active_glossary_count": ex.active_glossary_count,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score and filter raw v9 translated scenes into SFT JSONL.")
    parser.add_argument("--input-jsonl", required=True)
    parser.add_argument("--output-jsonl", required=True)
    parser.add_argument("--summary-json", required=True)
    parser.add_argument("--min-reward", type=float, default=74.0)
    parser.add_argument(
        "--min-reward-standard",
        type=float,
        default=None,
        help="Optional threshold for rolling_tail==0 standard-rubric buckets (defaults to --min-reward).",
    )
    parser.add_argument(
        "--bucket-rubric",
        action="append",
        default=[],
        help="Repeatable BUCKET=MODE override (continuity | standard | general_prose).",
    )
    parser.add_argument(
        "--bucket-min-reward",
        action="append",
        default=[],
        help="Repeatable BUCKET=FLOAT reward threshold override.",
    )
    parser.add_argument(
        "--bucket-min-fidelity",
        action="append",
        default=[],
        help="Repeatable BUCKET=FLOAT minimum completeness_score (1-5) gate.",
    )
    parser.add_argument(
        "--scores-jsonl",
        default=None,
        help="Optional sidecar JSONL cache for chunk scores (enables $0 offline re-thresholding).",
    )
    parser.add_argument(
        "--buckets",
        default=None,
        help="Optional comma-separated bucket filter.",
    )
    parser.add_argument("--max-workers", type=int, default=8)
    parser.add_argument("--source-prefix", default="v9_agy")
    parser.add_argument("--judge-model", default=DEFAULT_DECISION_MODEL)
    parser.add_argument("--env-file", default=str(_REPO_ROOT / ".env"))
    args = parser.parse_args(argv)

    bucket_rubrics = parse_bucket_rubrics(args.bucket_rubric)
    bucket_min_rewards = parse_bucket_floats(args.bucket_min_reward, flag_name="--bucket-min-reward")
    bucket_min_fidelity = parse_bucket_floats(args.bucket_min_fidelity, flag_name="--bucket-min-fidelity")
    scores_path = Path(args.scores_jsonl) if args.scores_jsonl else None

    in_path = Path(args.input_jsonl)
    out_path = Path(args.output_jsonl)
    sum_path = Path(args.summary_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sum_path.parent.mkdir(parents=True, exist_ok=True)

    records = [
        json.loads(line)
        for line in in_path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
    if args.buckets:
        wanted = {b.strip() for b in args.buckets.split(",") if b.strip()}
        records = [r for r in records if str(r.get("bucket") or "") in wanted]

    existing_cache = load_score_cache(scores_path)
    fully_cached = scores_path is not None and _all_chunks_cached(
        records,
        bucket_rubrics=bucket_rubrics,
        score_cache=existing_cache,
    )

    judge_backend: DecisionBackend | None = None
    if not fully_cached:
        from google import genai

        client = genai.Client(
            api_key=load_api_key(Path(args.env_file)),
            http_options={"api_version": "v1beta"},
        )
        judge_backend = GeminiDecisionBackend(client, model=args.judge_model)

    t0 = time.perf_counter()
    kept, summary = filter_translated_scenes(
        records,
        judge_backend=judge_backend,
        min_reward=args.min_reward,
        min_reward_standard=args.min_reward_standard,
        bucket_rubrics=bucket_rubrics,
        bucket_min_rewards=bucket_min_rewards,
        bucket_min_fidelity=bucket_min_fidelity,
        scores_jsonl=scores_path,
        source_prefix=args.source_prefix,
        max_workers=max(1, args.max_workers),
    )
    summary["elapsed_s"] = round(time.perf_counter() - t0, 1)
    summary["judge_model"] = args.judge_model

    out_path.write_text(
        "\n".join(json.dumps(_serialize_sft_example(ex), ensure_ascii=False, sort_keys=True) for ex in kept) + ("\n" if kept else ""),
        encoding="utf-8",
    )
    sum_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
