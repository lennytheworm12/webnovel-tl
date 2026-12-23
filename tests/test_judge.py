"""Tests for Layer 2 calibrated Decisions API judge and pairwise bias cancellation."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any, Mapping

import pytest

from webnovel_tl.ir import ComparisonDocument, GlossaryEntry, SegmentPair, SourceLang
from webnovel_tl.judge import (
    CONTINUITY_PAIRWISE_QUESTIONS,
    CONTINUITY_RUBRIC_QUESTIONS,
    GeminiDecisionBackend,
    compute_bootstrap_ci,
    evaluate_pairwise_against_anchor,
    evaluate_track_rubric,
)

_ROOT = Path(__file__).resolve().parents[1]


def test_readability_eval_script_syntax() -> None:
    src = (_ROOT / "scripts" / "run_readability_eval.py").read_text(encoding="utf-8")
    ast.parse(src)


class _FakeRubricBackend:
    def decide(self, input_text: str, questions: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
        assert "idiom_fidelity" in questions
        if "Yoojin" in input_text:
            return {
                "idiom_fidelity": {"type": "score", "score": 1.0},
                "english_fluency": {"type": "score", "score": 1.0},
                "dialogue_voice": {"type": "score", "score": 1.0},
                "pronoun_tense_ok": {"type": "noul", "noul": 0.4},
                "no_omission_hallucination": {"type": "noul", "noul": 0.8},
            }
        return {
            "idiom_fidelity": {"type": "score", "score": 3.5},
            "english_fluency": {"type": "score", "score": 3.5},
            "dialogue_voice": {"type": "score", "score": 3.0},
            "pronoun_tense_ok": {"type": "noul", "noul": 0.95},
            "no_omission_hallucination": {"type": "noul", "noul": 0.98},
        }


def test_evaluate_track_rubric_scores_and_separates_quality() -> None:
    doc = ComparisonDocument(
        case_id="judge_unit",
        source_lang=SourceLang.KO,
        genre="fantasy",
        glossary=(GlossaryEntry(source="유진", target="Yujin"),),
        segments=(
            SegmentPair(
                index=0,
                raw="유진은 마법을 꿈꿨다.",
                mtl="Yoojin dreamed magic.",
                candidate="Yujin dreamed of learning magic.",
            ),
            SegmentPair(
                index=1,
                raw="바람이 숲을 스쳤다.",
                mtl="Wind touched forest.",
                candidate="A breeze swept through the quiet forest.",
            ),
        ),
    )
    cand_rep = evaluate_track_rubric(doc, "candidate", _FakeRubricBackend(), chunk_size=10)
    mtl_rep = evaluate_track_rubric(doc, "mtl", _FakeRubricBackend(), chunk_size=10)

    assert cand_rep.idiom_fidelity == 4.5
    assert cand_rep.english_fluency == 4.5
    assert cand_rep.dialogue_voice == 4.0
    assert cand_rep.judge_score == pytest.approx(86.8, abs=0.05)
    assert mtl_rep.judge_score < 40.0


def test_evaluate_pairwise_cancels_position_bias() -> None:
    class _PositionBiasedBackend:
        """Prefers whichever candidate is truly stronger by +0.3, PLUS a +0.2 slot-A bias."""

        def decide(self, input_text: str, questions: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
            # Stronger candidate contains token "STRONG"; anchor has "ANCHOR"
            a_line = [l for l in input_text.splitlines() if "A :" in l][0]
            a_is_strong = "STRONG" in a_line
            if a_is_strong:
                # True margin +0.3 plus +0.2 slot-A bias -> a_better=0.80, b_better=0.10, tie=0.10
                probs = {"a_better": 0.80, "b_better": 0.10, "tie": 0.10}
            else:
                # Anchor in A gets +0.2 bias: b_better drops from 0.65 to 0.45 -> a_better=0.45, b_better=0.45, tie=0.10
                probs = {"a_better": 0.45, "b_better": 0.45, "tie": 0.10}
            return {"winner": {"type": "choice", "choice": "a_better", "probabilities": probs}}

    pw = evaluate_pairwise_against_anchor(
        ["원문 1", "원문 2"],
        ["STRONG line 1", "STRONG line 2"],
        ["ANCHOR line 1", "ANCHOR line 2"],
        _PositionBiasedBackend(),
        chunk_size=2,
    )
    # Pass 1 P(win) = 0.80 + 0.05 = 0.85; Pass 2 P(win) = 0.45 + 0.05 = 0.50 -> avg 67.5%, bias delta +35.0%
    assert pw.win_rate == 67.5
    assert pw.position_bias_delta == 35.0


class _BillingError(RuntimeError):
    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code


def test_gemini_decision_backend_fails_fast_on_billing_error() -> None:
    calls = 0

    class _FakeDecisions:
        def create(self, **kwargs: Any) -> Any:
            nonlocal calls
            calls += 1
            raise _BillingError(402, "payment_required: Your prepayment credits are depleted.")

    class _FakeClient:
        decisions = _FakeDecisions()

    backend = GeminiDecisionBackend(_FakeClient(), max_retries=3, backoff_base_s=0.01)
    with pytest.raises(_BillingError):
        backend.decide("text", {"q": {"type": "noul", "instructions": "ok?"}})
    assert calls == 1


def test_continuity_rubric_and_pairwise_tail_swapping() -> None:
    seen_rubric_prompts: list[str] = []

    class _ContinuityBackend:
        def decide(self, input_text: str, questions: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
            if "cross_chunk_continuity" in questions:
                seen_rubric_prompts.append(input_text)
                has_tail = "Preceding Translated Context" in input_text
                score = 3.5 if has_tail else 2.5
                return {
                    "cross_chunk_continuity": {"type": "score", "score": score},
                    "english_fluency": {"type": "score", "score": 3.0},
                    "dialogue_voice": {"type": "score", "score": 3.0},
                    "completeness_subtext": {"type": "score", "score": 3.5},
                }
            raise AssertionError("Unexpected questions")

    doc = ComparisonDocument(
        case_id="cont_unit",
        source_lang=SourceLang.KO,
        genre="fantasy",
        segments=(
            SegmentPair(index=0, raw="유진은 문을 열었다.", candidate="Yujin opened the gate."),
            SegmentPair(index=1, raw="그는 안으로 들어섰다.", candidate="He stepped inside."),
            SegmentPair(index=2, raw="불빛이 흔들렸다.", candidate="The torchlight flickered."),
            SegmentPair(index=3, raw="그녀는 고개를 들었다.", candidate="She raised her head."),
        ),
    )
    rep = evaluate_track_rubric(
        doc,
        "candidate",
        _ContinuityBackend(),
        chunk_size=2,
        rubric_mode="continuity",
        context_tail_paragraphs=2,
    )
    assert len(seen_rubric_prompts) == 2
    assert "Preceding Translated Context" not in seen_rubric_prompts[0]
    assert "Preceding Translated Context" in seen_rubric_prompts[1]
    assert "Yujin opened the gate." in seen_rubric_prompts[1]
    assert rep.rubric_mode == "continuity"
    assert rep.cross_chunk_continuity == 4.0
    assert rep.completeness_subtext == 4.5
    assert rep.judge_score == pytest.approx(77.5, abs=0.05)

    seen_pw: list[str] = []

    class _SwappedTailPairwiseBackend:
        def decide(self, input_text: str, questions: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
            assert set(questions) == set(CONTINUITY_PAIRWISE_QUESTIONS)
            seen_pw.append(input_text)
            a_block = input_text.split("A :", 1)[1].split("B :", 1)[0]
            if "CAND_" in a_block:
                probs = {"a_better": 0.90, "b_better": 0.05, "tie": 0.05}
            else:
                probs = {"a_better": 0.05, "b_better": 0.90, "tie": 0.05}
            return {"winner": {"type": "choice", "choice": "a_better", "probabilities": probs}}

    pw = evaluate_pairwise_against_anchor(
        ["원문 0", "원문 1", "원문 2", "원문 3"],
        ["CAND_0", "CAND_1", "CAND_2", "CAND_3"],
        ["ANC_0", "ANC_1", "ANC_2", "ANC_3"],
        _SwappedTailPairwiseBackend(),
        chunk_size=2,
        rubric_mode="continuity",
        context_tail_paragraphs=1,
    )
    # Chunk 1 AB and BA must swap Preceding Context Before Candidate A / B symmetrically
    ab_prompt, ba_prompt = seen_pw[2], seen_pw[3]
    assert "Preceding Context Before Candidate A:\n- CAND_1" in ab_prompt
    assert "Preceding Context Before Candidate B:\n- ANC_1" in ab_prompt
    assert "Preceding Context Before Candidate A:\n- ANC_1" in ba_prompt
    assert "Preceding Context Before Candidate B:\n- CAND_1" in ba_prompt
    assert pw.win_rate == pytest.approx(92.5, abs=0.05)
    assert pw.ci_low <= pw.win_rate <= pw.ci_high


def test_compute_bootstrap_ci_deterministic_and_bounds() -> None:
    assert compute_bootstrap_ci([]) == (0.0, 0.0)
    assert compute_bootstrap_ci([75.0]) == (75.0, 75.0)
    lo1, hi1 = compute_bootstrap_ci([20.0, 40.0, 60.0, 80.0, 90.0], seed=99)
    lo2, hi2 = compute_bootstrap_ci([20.0, 40.0, 60.0, 80.0, 90.0], seed=99)
    assert (lo1, hi1) == (lo2, hi2)
    assert 20.0 <= lo1 < hi1 <= 90.0
    assert set(CONTINUITY_RUBRIC_QUESTIONS) == {
        "cross_chunk_continuity",
        "english_fluency",
        "dialogue_voice",
        "completeness_subtext",
    }
