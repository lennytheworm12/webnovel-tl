#!/usr/bin/env python3
"""Blind randomized human A/B reviewer for side-by-side webnovel translations."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from webnovel_tl import load_jsonl  # noqa: E402
from webnovel_tl.judge import compute_bootstrap_ci  # noqa: E402


def _parse_kv(raw: str) -> tuple[str, str]:
    if "=" not in raw:
        raise ValueError(f"Expected LABEL=PATH, got {raw!r}")
    label, path = raw.split("=", 1)
    if not label.strip() or not path.strip():
        raise ValueError(f"Label and path must be non-empty in {raw!r}")
    return label.strip(), path.strip()


def build_blind_schedule(num_chunks: int, *, seed: int = 2026) -> list[bool]:
    """Return per-chunk boolean list: True if Model A appears in Slot 1, else Model B."""
    if num_chunks < 0:
        raise ValueError(f"num_chunks must be >= 0, got {num_chunks}")
    rng = random.Random(seed)
    return [rng.choice([True, False]) for _ in range(num_chunks)]


def summarize_blind_votes(
    votes: Sequence[dict[str, Any]],
    *,
    model_a: str,
    model_b: str,
    seed: int = 2026,
) -> dict[str, Any]:
    """Aggregate blind A/B votes into win/tie rates and a 95% bootstrap CI for Model A."""
    total = len(votes)
    if total == 0:
        return {
            "model_a": model_a,
            "model_b": model_b,
            "total_chunks": 0,
            "model_a_wins": 0,
            "model_b_wins": 0,
            "ties": 0,
            "win_rate_a": 0.0,
            "tie_rate": 0.0,
            "ci_low": 0.0,
            "ci_high": 0.0,
        }

    wins_a = 0
    wins_b = 0
    ties = 0
    per_chunk_scores: list[float] = []
    weights: list[float] = []

    for vote in votes:
        winner = str(vote["winner"])
        w = float(vote.get("segment_count", 1) or 1)
        weights.append(w)
        if winner == "a":
            wins_a += 1
            per_chunk_scores.append(100.0)
        elif winner == "b":
            wins_b += 1
            per_chunk_scores.append(0.0)
        elif winner == "tie":
            ties += 1
            per_chunk_scores.append(50.0)
        else:
            raise ValueError(f"Unsupported vote winner: {winner!r}")

    total_w = sum(weights)
    win_rate_a = sum(s * w for s, w in zip(per_chunk_scores, weights)) / total_w
    ci_low, ci_high = compute_bootstrap_ci(per_chunk_scores, weights=weights, seed=seed)
    return {
        "model_a": model_a,
        "model_b": model_b,
        "total_chunks": total,
        "model_a_wins": wins_a,
        "model_b_wins": wins_b,
        "ties": ties,
        "win_rate_a": round(win_rate_a, 2),
        "tie_rate": round((ties / total) * 100.0, 2),
        "ci_low": ci_low,
        "ci_high": ci_high,
    }


def _load_aligned_texts(ref_indices: list[int], path: Path, label: str) -> list[str]:
    doc = load_jsonl(path.read_text(encoding="utf-8-sig"))
    mapping = {s.index: (s.candidate or "") for s in doc.segments}
    missing = sorted(set(ref_indices) - set(mapping))
    if missing:
        raise ValueError(f"{label} ({path}) missing {len(missing)} segments: {missing[:5]}")
    return [mapping[idx] for idx in ref_indices]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Interactive blind human A/B chunk reviewer.")
    parser.add_argument("--reference-jsonl", required=True)
    parser.add_argument("--model-a", required=True, help="LABEL=PATH for first model")
    parser.add_argument("--model-b", required=True, help="LABEL=PATH for second model")
    parser.add_argument("--chunk-size", type=int, default=12)
    parser.add_argument("--context-tail", type=int, default=3)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output-json", default=None)
    args = parser.parse_args(argv)

    if args.chunk_size < 1:
        raise ValueError(f"--chunk-size must be >= 1, got {args.chunk_size}")
    if args.context_tail < 0:
        raise ValueError(f"--context-tail must be >= 0, got {args.context_tail}")

    label_a, path_a = _parse_kv(args.model_a)
    label_b, path_b = _parse_kv(args.model_b)

    ref_doc = load_jsonl(Path(args.reference_jsonl).read_text(encoding="utf-8-sig"))
    ref_indices = [s.index for s in ref_doc.segments]
    texts_a = _load_aligned_texts(ref_indices, Path(path_a), label_a)
    texts_b = _load_aligned_texts(ref_indices, Path(path_b), label_b)

    chunks = [
        list(range(i, min(len(ref_indices), i + args.chunk_size)))
        for i in range(0, len(ref_indices), args.chunk_size)
    ]
    schedule = build_blind_schedule(len(chunks), seed=args.seed)
    votes: list[dict[str, Any]] = []

    print(f"\nBlind A/B Review: {ref_doc.case_id} ({len(chunks)} chunks, models hidden)")
    for c_idx, (seg_positions, a_first) in enumerate(zip(chunks, schedule)):
        print("\n" + "=" * 72)
        print(f"Chunk {c_idx + 1}/{len(chunks)} (segments {seg_positions[0]}..{seg_positions[-1]})")
        if args.context_tail > 0 and seg_positions[0] > 0:
            lo = max(0, seg_positions[0] - args.context_tail)
            print("\n--- Preceding Context ---")
            for pos in range(lo, seg_positions[0]):
                ctx_line = texts_a[pos] if a_first else texts_b[pos]
                print(f"  [{ref_indices[pos]}] {ctx_line}")

        print("\n--- Korean Source ---")
        for pos in seg_positions:
            print(f"  [{ref_indices[pos]}] {ref_doc.segments[pos].raw}")

        slot1_texts = [texts_a[pos] if a_first else texts_b[pos] for pos in seg_positions]
        slot2_texts = [texts_b[pos] if a_first else texts_a[pos] for pos in seg_positions]

        print("\n--- Option [1] ---")
        for pos, line in zip(seg_positions, slot1_texts):
            print(f"  [{ref_indices[pos]}] {line}")

        print("\n--- Option [2] ---")
        for pos, line in zip(seg_positions, slot2_texts):
            print(f"  [{ref_indices[pos]}] {line}")

        while True:
            choice = input("\nVote ([1]=Option 1 better, [2]=Option 2 better, [t]=Tie, [q]=Quit): ").strip().lower()
            if choice in {"1", "2", "t", "q"}:
                break
            print("Please enter 1, 2, t, or q.")

        if choice == "q":
            print("Stopped early before unblinding.")
            break

        if choice == "t":
            winner = "tie"
        elif (choice == "1" and a_first) or (choice == "2" and not a_first):
            winner = "a"
        else:
            winner = "b"

        votes.append(
            {
                "chunk_index": c_idx,
                "segment_count": len(seg_positions),
                "a_was_slot_1": a_first,
                "raw_choice": choice,
                "winner": winner,
            }
        )

    summary = summarize_blind_votes(votes, model_a=label_a, model_b=label_b, seed=args.seed)
    print("\n" + "=" * 72)
    print("UNBLINDED RESULTS:")
    print(
        f"  {label_a} vs {label_b} over {summary['total_chunks']} chunks: "
        f"Win%({label_a})={summary['win_rate_a']:.2f}% [95% CI {summary['ci_low']:.2f}-{summary['ci_high']:.2f}%] "
        f"(A={summary['model_a_wins']}, B={summary['model_b_wins']}, Tie={summary['ties']})"
    )

    if args.output_json:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps({"summary": summary, "votes": votes}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
