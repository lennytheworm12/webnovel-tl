"""Tests for scripts/run_multichapter_gemini_eval.py cleaning and stats helpers."""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path
from typing import Any

import pytest

_ROOT = Path(__file__).resolve().parents[1]


def _load_multichapter_module() -> Any:
    script_path = _ROOT / "scripts" / "run_multichapter_gemini_eval.py"
    spec = importlib.util.spec_from_file_location("run_multichapter_gemini_eval", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_multichapter_script_syntax() -> None:
    src = (_ROOT / "scripts" / "run_multichapter_gemini_eval.py").read_text(encoding="utf-8")
    ast.parse(src)


def test_clean_raw_or_mtl_lines_strips_headers_and_dividers() -> None:
    mod = _load_multichapter_module()
    raw = (
        "---------------------------------------\n"
        "하늘의 검 - 홍길동\n"
        "[2] 검술을 만나다 (2)\n\n"
        "  첫 번째 본문 문장입니다.  \n"
        "두 번째 본문 문장입니다.\n"
        "---------------------------------------\n"
    )
    assert mod.clean_raw_or_mtl_lines(raw) == [
        "첫 번째 본문 문장입니다.",
        "두 번째 본문 문장입니다.",
    ]

    mtl = (
        "Sword of Sky - Hong Gildong\n"
        "---------------------------------------\n"
        "[2] Meet the Blade (2)\n"
        "First body sentence.\n"
    )
    assert mod.clean_raw_or_mtl_lines(mtl) == ["First body sentence."]


def test_clean_reference_chapter_text_fixes_typos_footers_and_quotes() -> None:
    mod = _load_multichapter_module()
    noisy = (
        "―Hello, Yujin‘s motherent in the vilRain.‖\n"
        "12\n"
        "Fan Translations\n"
        "Moment later, the Village slept.\n"
    )
    cleaned = mod.clean_reference_chapter_text(noisy)
    assert cleaned == '"Hello, Yujin\'s moment in the village." Moment later, the Village slept.'


def test_summarize_chapter_scores_stats() -> None:
    mod = _load_multichapter_module()
    stats = mod.summarize_chapter_scores([46.0, 48.0, 50.0, 52.0])
    assert stats == {"mean": 49.0, "std": 2.58, "min": 46.0, "max": 52.0}
    assert mod.summarize_chapter_scores([47.5]) == {"mean": 47.5, "std": 0.0, "min": 47.5, "max": 47.5}
    with pytest.raises(ValueError, match="non-empty"):
        mod.summarize_chapter_scores([])
