#!/usr/bin/env python3
"""Merge scored pure on-policy DPO JSONL datasets with deduplication and mix checks."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

_FANTASY_PREFIXES = (
    "ko_webnovel_train_seed",
    "murim_cont_",
    "academy_cont_",
    "gate_cont_",
)


def is_fantasy_record(rec: Mapping[str, Any]) -> bool:
    """Return True if a DPO pair record originates from murim/academy/gate/seed data."""
    domain = str(rec.get("domain", "")).strip().lower()
    if domain in {"webnovel_seed", "murim_continuity"}:
        return True
    case_id = str(rec.get("case_id", "")).strip().lower()
    return case_id.startswith(_FANTASY_PREFIXES)


def _classify_record(rec: Mapping[str, Any]) -> str:
    domain = str(rec.get("domain", "")).strip()
    if domain:
        return domain
    cid = str(rec.get("case_id", ""))
    if cid.startswith("ko_webnovel_train_seed"):
        return "webnovel_seed"
    if cid.startswith(("murim_cont_", "academy_cont_", "gate_cont_")):
        return "murim_continuity"
    if cid.startswith("v7_bryan_fiction"):
        return "bryan_fiction"
    if cid.startswith("v7_ted_narrative"):
        return "ted_narrative"
    if cid.startswith("v7_multisession"):
        return "multisession_dialogue"
    if cid.startswith("v7dpo_aihub"):
        return "aihub_drama"
    if cid.startswith("v8dpo_idiom"):
        return "idiom_ko"
    return "other"


def merge_dpo_pair_records(
    sources: Sequence[Sequence[Mapping[str, Any]]],
    *,
    seed: int = 42,
    min_fantasy_ratio: float = 0.0,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Deduplicate, verify pure on-policy invariant, enforce fantasy ratio, and shuffle."""
    merged: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, int]] = set()
    dupes = 0
    cross_basin = 0

    for src in sources:
        for rec in src:
            if bool(rec.get("mask_think_loss")) or bool(rec.get("cross_basin")):
                cross_basin += 1
                continue
            key = (str(rec["case_id"]), int(rec["chunk_index"]))
            if key in seen_keys:
                dupes += 1
                continue
            seen_keys.add(key)
            merged.append(dict(rec))

    if cross_basin > 0:
        raise ValueError(f"Refusing to merge {cross_basin} cross-basin (mask_think_loss) pair(s)")
    if not merged:
        raise ValueError("Merged DPO pair list is empty")

    fantasy_count = sum(1 for r in merged if is_fantasy_record(r))
    fantasy_ratio = fantasy_count / len(merged)
    if fantasy_ratio < min_fantasy_ratio:
        raise ValueError(
            f"Fantasy ratio {fantasy_ratio:.4f} ({fantasy_count}/{len(merged)}) "
            f"is below required minimum {min_fantasy_ratio:.4f}"
        )

    rng = random.Random(seed)
    rng.shuffle(merged)

    by_bucket = Counter(_classify_record(r) for r in merged)
    mean_chosen = sum(float(r.get("chosen_reward", 0.0)) for r in merged) / len(merged)
    mean_rejected = sum(float(r.get("rejected_reward", 0.0)) for r in merged) / len(merged)
    summary = {
        "total_pairs": len(merged),
        "duplicates_dropped": dupes,
        "cross_basin_pairs": cross_basin,
        "fantasy_pairs": fantasy_count,
        "fantasy_ratio": round(fantasy_ratio, 4),
        "mean_chosen_reward": round(mean_chosen, 2),
        "mean_rejected_reward": round(mean_rejected, 2),
        "mean_margin": round(mean_chosen - mean_rejected, 2),
        "by_bucket": dict(sorted(by_bucket.items())),
        "seed": seed,
    }
    return merged, summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Merge pure on-policy DPO JSONL datasets.")
    parser.add_argument("--input-jsonl", action="append", required=True, dest="inputs")
    parser.add_argument("--output-jsonl", required=True)
    parser.add_argument("--summary-json", required=True)
    parser.add_argument("--min-fantasy-ratio", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    sources: list[list[dict[str, Any]]] = []
    for raw_p in args.inputs:
        p = Path(raw_p)
        rows = [
            json.loads(line)
            for line in p.read_text(encoding="utf-8-sig").splitlines()
            if line.strip()
        ]
        sources.append(rows)

    merged, summary = merge_dpo_pair_records(
        sources,
        seed=args.seed,
        min_fantasy_ratio=args.min_fantasy_ratio,
    )
    out_path = Path(args.output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in merged) + "\n",
        encoding="utf-8",
    )
    sum_path = Path(args.summary_json)
    sum_path.parent.mkdir(parents=True, exist_ok=True)
    sum_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[merge-dpo] Saved {len(merged)} pairs -> {out_path}\n{json.dumps(summary, indent=2)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
