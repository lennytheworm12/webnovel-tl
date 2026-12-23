"""Unit tests for pure on-policy DPO pair merger."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import pytest

_ROOT = Path(__file__).resolve().parents[1]


def _load_script(name: str) -> Any:
    path = _ROOT / "scripts" / name
    spec = importlib.util.spec_from_file_location(name.removesuffix(".py"), path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _rec(case_id: str, chunk: int, chosen_r: float = 65.0, rejected_r: float = 40.0, **extra: Any) -> dict[str, Any]:
    return {
        "case_id": case_id,
        "chunk_index": chunk,
        "chosen_reward": chosen_r,
        "rejected_reward": rejected_r,
        **extra,
    }


def test_merge_deduplicates_shuffles_and_checks_ratio() -> None:
    mod = _load_script("merge_dpo_pairs.py")
    src_a = [
        _rec("v7_bryan_fiction_a", 0),
        _rec("v7dpo_aihub_00001", 0),
        _rec("ko_webnovel_train_seed_v1", 0),
    ]
    src_b = [
        _rec("ko_webnovel_train_seed_v1", 0),  # duplicate
        _rec("murim_cont_01_pine_cliff", 1),
    ]
    merged, summary = mod.merge_dpo_pair_records([src_a, src_b], seed=42, min_fantasy_ratio=0.4)
    assert len(merged) == 4
    assert summary["duplicates_dropped"] == 1
    assert summary["fantasy_pairs"] == 2
    assert summary["fantasy_ratio"] == 0.5
    assert summary["cross_basin_pairs"] == 0
    assert summary["mean_margin"] == 25.0

    with pytest.raises(ValueError, match="Fantasy ratio"):
        mod.merge_dpo_pair_records([src_a], seed=42, min_fantasy_ratio=0.5)


def test_merge_rejects_cross_basin_pairs() -> None:
    mod = _load_script("merge_dpo_pairs.py")
    bad = [_rec("murim_cont_01_pine_cliff", 0, mask_think_loss=True)]
    with pytest.raises(ValueError, match="cross-basin"):
        mod.merge_dpo_pair_records([bad])
