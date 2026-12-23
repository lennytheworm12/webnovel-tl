"""Tests for webnovel_tl.bench chrF++, error detectors, stress suite, and Colab notebook."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from webnovel_tl.bench import (
    chrf_score,
    corpus_chrf,
    detect_dangling_conjunction,
    detect_hanja_paren_leaks,
    detect_literal_sfx,
    detect_repetition_loop,
    detect_untranslated_cjk,
    evaluate_document,
    render_benchmark_markdown,
)
from webnovel_tl.ir import load_jsonl

_ROOT = Path(__file__).resolve().parents[1]


def test_chrf_score_boundaries_and_monotonicity() -> None:
    assert chrf_score("", "") == 100.0
    assert chrf_score("hello", "") == 0.0
    assert chrf_score("", "hello") == 0.0
    assert chrf_score("The guild hall opened.", "The guild hall opened.") == pytest.approx(100.0)

    close = chrf_score("He opened the Status Window calmly.", "He opened the Status Window quietly.")
    far = chrf_score("Completely unrelated banana sentence.", "He opened the Status Window quietly.")
    assert close > far

    corp = corpus_chrf(["Hello world.", "Another line."], ["Hello world.", "Another line."])
    assert corp == pytest.approx(100.0)
    with pytest.raises(ValueError, match="length mismatch"):
        corpus_chrf(["a"], ["a", "b"])


@pytest.mark.parametrize(
    ("raw", "translation", "expected"),
    [
        ("회귀(回歸)였다.", "It was return (regression).", True),
        ("회귀(回歸)였다.", "It was 회귀(回歸).", True),
        ("회귀(回歸)였다.", "It was a true regression.", False),
        ("회귀였다.", "It was return (regression).", False),
    ],
)
def test_detect_hanja_paren_leaks(raw: str, translation: str, expected: bool) -> None:
    assert detect_hanja_paren_leaks(raw, translation) is expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Startled! He looked back.", True),
        ("Shiver!\nCold air spread.", True),
        ("He felt startled by the noise.", False),
        ("A sudden chill ran down his spine.", False),
    ],
)
def test_detect_literal_sfx(text: str, expected: bool) -> None:
    assert detect_literal_sfx(text) is expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("He worked hard, but.", True),
        ("There was no answer, so.", True),
        ("The ledger looked normal, though.", False),
        ("The ledger looked normal, however.", False),
        ("He worked hard, but nothing changed.", False),
    ],
)
def test_detect_dangling_conjunction(text: str, expected: bool) -> None:
    assert detect_dangling_conjunction(text) is expected


def test_detect_untranslated_cjk() -> None:
    assert detect_untranslated_cjk("When 내공 merged.") is True
    assert detect_untranslated_cjk("Inner power (內功).") is True
    assert detect_untranslated_cjk("Pure English prose.") is False


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Ee-e-e-e-e-e-e-e-e-e", True),
        ("He stepped back step by step step by step step by step step by step.", True),
        ("Hahaha! Don't make me laugh.", False),
        ("Aaaah! That hurts!", False),
        ("Wooooah... what is that?", False),
        ("* * *", False),
        ("Vincent gripped the axe handle tightly...", False),
    ],
)
def test_detect_repetition_loop(text: str, expected: bool) -> None:
    assert detect_repetition_loop(text) is expected


def test_stress_suite_benchmarks_clean_human_vs_flawed_mtl() -> None:
    stress_path = _ROOT / "benchmarks" / "ko_webnovel_stress.jsonl"
    doc = load_jsonl(stress_path.read_text(encoding="utf-8"))
    assert doc.case_id == "ko_webnovel_stress_v1"
    assert len(doc.segments) == 24

    human_report = evaluate_document(doc, track="human")
    assert human_report.evaluated_count == 24
    assert human_report.chrf_pp == pytest.approx(100.0)
    assert human_report.glossary.adherence_rate == 1.0
    assert human_report.hanja_paren_leak_count == 0
    assert human_report.literal_sfx_count == 0
    assert human_report.dangling_conjunction_count == 0
    assert human_report.untranslated_cjk_count == 0

    mtl_report = evaluate_document(doc, track="mtl")
    assert mtl_report.evaluated_count == 24
    assert mtl_report.chrf_pp is not None and mtl_report.chrf_pp < 70.0
    assert mtl_report.glossary.adherence_rate is not None
    assert mtl_report.glossary.adherence_rate < 0.5
    assert mtl_report.hanja_paren_leak_count >= 2
    assert mtl_report.literal_sfx_count >= 2
    assert mtl_report.dangling_conjunction_count >= 2
    assert mtl_report.untranslated_cjk_count >= 2

    md = render_benchmark_markdown(doc, tracks=("mtl", "human"))
    assert "# Benchmark Scoreboard: `ko_webnovel_stress_v1`" in md
    assert "## Score Breakdown by Error Tag" in md
    assert "## Missed Glossary Terms" in md


def test_colab_notebook_valid_json_and_python_syntax() -> None:
    nb_path = _ROOT / "notebooks" / "01_colab_baseline_eval.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) >= 4
    for cell in code_cells:
        lines = [
            ln
            for ln in "".join(cell["source"]).splitlines()
            if not ln.lstrip().startswith(("!", "%"))
        ]
        ast.parse("\n".join(lines))


def test_baseline_sweep_script_syntax() -> None:
    script_path = _ROOT / "scripts" / "run_baseline_sweep.py"
    ast.parse(script_path.read_text(encoding="utf-8"))


def test_chapter_compare_script_syntax() -> None:
    script_path = _ROOT / "scripts" / "run_chapter_compare.py"
    ast.parse(script_path.read_text(encoding="utf-8"))


def test_train_qlora_script_syntax() -> None:
    script_path = _ROOT / "scripts" / "train_qlora_colab.py"
    ast.parse(script_path.read_text(encoding="utf-8"))


def test_score_chapter_tracks_script_syntax() -> None:
    script_path = _ROOT / "scripts" / "score_chapter_tracks.py"
    ast.parse(script_path.read_text(encoding="utf-8"))
