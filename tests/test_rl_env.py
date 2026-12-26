"""Unit tests for the long-context RL reward and DPO environment."""

from __future__ import annotations

from typing import Any, Mapping

import pytest

from webnovel_tl import (
    ChunkContext,
    ComparisonDocument,
    GlossaryEntry,
    SegmentPair,
    SourceLang,
    check_hard_gates,
    dump_dpo_jsonl,
    extract_chunk_contexts,
    load_dpo_jsonl,
    score_rollout,
    select_dpo_pair,
)
from webnovel_tl.rl_env import PreferenceVerificationError


def _sample_doc() -> ComparisonDocument:
    return ComparisonDocument(
        case_id="rl_story",
        source_lang=SourceLang.KO,
        genre="fantasy",
        glossary=(
            GlossaryEntry(source="유진", target="Yujin", category="character", notes="Male"),
            GlossaryEntry(source="서연", target="Seoyeon", category="character", notes="Female"),
        ),
        prev_summary="Two disciples guard the forge at dusk.",
        segments=(
            SegmentPair(index=0, raw="유진은 문을 열었다.", human="Yujin pushed open the heavy door."),
            SegmentPair(index=1, raw="서연은 차분히 불빛을 살폈다.", human="Seoyeon calmly studied the lantern light."),
            SegmentPair(index=2, raw="찬 바람이 안으로 스며들었다.", human="A chill breeze crept inside."),
            SegmentPair(index=3, raw="그는 검자루를 고쳐 쥐었다.", human="He tightened his grip on the sword hilt."),
        ),
    )


def test_extract_chunk_contexts_carries_rolling_tail_and_active_glossary() -> None:
    doc = _sample_doc()
    contexts = extract_chunk_contexts(doc, track="human", chunk_size=2, rolling_tail_paragraphs=2)
    assert len(contexts) == 2

    c0, c1 = contexts
    assert c0.chunk_index == 0
    assert c0.prev_tail == ()
    assert {g.source for g in c0.glossary} == {"유진", "서연"}

    assert c1.chunk_index == 1
    assert c1.prev_tail == (
        "Yujin pushed open the heavy door.",
        "Seoyeon calmly studied the lantern light.",
    )
    assert c1.glossary == ()


def test_check_hard_gates_catches_all_failure_modes() -> None:
    ctx = ChunkContext(
        case_id="gate_unit",
        chunk_index=0,
        source_paragraphs=("유진은 조용히 문을 닫고 마당을 바라보았다.",),
        glossary=(GlossaryEntry(source="유진", target="Yujin", category="character", notes="Male"),),
    )

    clean = check_hard_gates(ctx, ("Yujin quietly shut the door and looked out into the courtyard.",))
    assert clean.passed is True
    assert clean.violations == ()
    assert clean.penalty == 0.0

    stylistic_ctx = ChunkContext(
        case_id="style_unit",
        chunk_index=0,
        source_paragraphs=(
            "유진은 잠든 아내를 돌아보며 그녀가 편안하길 바랐다.",
            "유진은 그날의 어려움을 떠올렸다.",
            "유진은 긴 여정을 견뎌냈다.",
            "인생은 원래 그런 법이다.",
        ),
        glossary=(GlossaryEntry(source="유진", target="Yujin", category="character", notes="Male"),),
    )
    stylistic = check_hard_gates(
        stylistic_ctx,
        (
            "Yujin glanced at his sleeping wife and hoped she slept well.",
            "The weight of Yujin's past pressed down on him.",
            "The road Yujin walked stretched into the dark.",
            "The truth of life always stays the same.",
        ),
    )
    assert stylistic.passed is True
    assert stylistic.violations == ()

    mismatch = check_hard_gates(ctx, ("One.", "Two."))
    assert mismatch.passed is False
    assert mismatch.violations == ("paragraph_count_mismatch",)

    bad = check_hard_gates(
        ctx,
        ('"She closed the door, Eung-aeng. 한자',),
        alignment_warnings=1,
    )
    assert bad.passed is False
    assert "alignment_warning" in bad.violations
    assert "glossary_miss:유진->Yujin" in bad.violations
    assert "untranslated_cjk" in bad.violations
    assert "romanized_sfx" in bad.violations
    assert "unbalanced_quotes" in bad.violations
    assert "pronoun_gender_mismatch" in bad.violations
    assert bad.penalty == 50.0

    # New Layer 1 gates: elder honorific downgrade + 3rd->1st POV drift
    elder_ctx = ChunkContext(
        case_id="elder_unit",
        chunk_index=1,
        source_paragraphs=('"어머, 서 할아버지."', "단전에 고여 있던 내공이 끓어올랐다."),
        prev_tail=("He stepped quietly into the courtyard.",),
    )
    drift_gates = check_hard_gates(
        elder_ctx,
        ('"Oh my, Mr. Seo."', "The internal energy inside my dantian surged."),
    )
    assert drift_gates.passed is False
    assert "elder_honorific_downgrade" in drift_gates.violations
    assert "unexpected_first_person_shift" in drift_gates.violations


def test_score_rollout_and_select_dpo_pair_with_roundtrip_jsonl() -> None:
    class _FakeContinuityJudge:
        def decide(self, input_text: str, questions: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
            assert "Preceding Translated Context" in input_text
            if "quietly shut" in input_text:
                return {
                    "cross_chunk_continuity": {"type": "score", "score": 3.5},
                    "english_fluency": {"type": "score", "score": 3.5},
                    "dialogue_voice": {"type": "score", "score": 3.0},
                    "completeness_subtext": {"type": "score", "score": 3.5},
                }
            return {
                "cross_chunk_continuity": {"type": "score", "score": 1.0},
                "english_fluency": {"type": "score", "score": 1.5},
                "dialogue_voice": {"type": "score", "score": 1.5},
                "completeness_subtext": {"type": "score", "score": 1.5},
            }

    ctx = ChunkContext(
        case_id="dpo_unit",
        chunk_index=1,
        source_paragraphs=("유진은 문을 닫았다.", "차분한 목소리가 들렸다."),
        prev_tail=("Seoyeon stepped back from the anvil.",),
        glossary=(GlossaryEntry(source="유진", target="Yujin", category="character", notes="Male"),),
        prev_summary="At the forge.",
    )
    good_paras = ("Yujin quietly shut the door.", "A calm voice echoed inside.")
    bad_paras = ('Eugene shut door.', "Voice was heard, chuckle!")

    good_bd = score_rollout(ctx, good_paras, backend=_FakeContinuityJudge())
    bad_bd = score_rollout(ctx, bad_paras, backend=_FakeContinuityJudge())

    assert good_bd.hard_gates.passed is True
    assert good_bd.rubric_score == pytest.approx(85.0, abs=0.05)
    assert good_bd.total_reward == good_bd.rubric_score

    assert bad_bd.hard_gates.passed is False
    assert bad_bd.total_reward <= 55.0

    pair = select_dpo_pair(ctx, [(bad_paras, bad_bd), (good_paras, good_bd)])
    assert pair is not None
    assert "Recent Translated Context" in pair.user_prompt
    assert "Seoyeon stepped back from the anvil." in pair.user_prompt
    assert pair.chosen == "[1] Yujin quietly shut the door.\n[2] A calm voice echoed inside."
    assert "glossary_miss:유진->Yujin" in pair.rejected_violations

    # No DPO pair emitted if no rollout passes hard gates
    assert select_dpo_pair(ctx, [(bad_paras, bad_bd), (bad_paras, bad_bd)]) is None

    serialized = dump_dpo_jsonl([pair])
    reloaded = load_dpo_jsonl(serialized)
    assert reloaded == [pair]

    with pytest.raises(PreferenceVerificationError):
        load_dpo_jsonl(
            serialized.replace(
                f'"chosen_reward": {pair.chosen_reward}',
                f'"chosen_reward": {pair.rejected_reward}',
            )
        )


def test_public_long_context_continuity_benchmark_and_blind_ab_script() -> None:
    import ast
    import importlib.util
    from pathlib import Path

    from webnovel_tl import assert_valid_document, evaluate_static_readability, load_jsonl

    root = Path(__file__).resolve().parents[1]
    bench_path = root / "benchmarks" / "ko_long_context_continuity.jsonl"
    doc = load_jsonl(bench_path.read_text(encoding="utf-8-sig"))
    assert_valid_document(doc)
    assert doc.case_id == "ko_long_context_continuity_v1"
    assert len(doc.segments) == 48
    rep = evaluate_static_readability(doc, track="human")
    assert rep.static_score == 100.0
    assert rep.glossary_matched == rep.glossary_total and rep.glossary_total >= 18
    assert rep.pronoun_gender_mismatch_count == 0
    assert rep.narration_tense_drift == 0.0
    assert rep.repetitive_opening_count == 0

    contexts = extract_chunk_contexts(doc, track="human", chunk_size=12, rolling_tail_paragraphs=3)
    assert len(contexts) == 4
    assert len(contexts[1].prev_tail) == 3

    script_path = root / "scripts" / "blind_ab_review.py"
    ast.parse(script_path.read_text(encoding="utf-8"))
    spec = importlib.util.spec_from_file_location("blind_ab_review", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    sched1 = mod.build_blind_schedule(8, seed=2026)
    sched2 = mod.build_blind_schedule(8, seed=2026)
    assert sched1 == sched2
    assert len(sched1) == 8

    summary = mod.summarize_blind_votes(
        [
            {"winner": "a", "segment_count": 12},
            {"winner": "a", "segment_count": 12},
            {"winner": "tie", "segment_count": 12},
            {"winner": "b", "segment_count": 12},
        ],
        model_a="Qwen3-8B",
        model_b="Gemini 4 Neon",
    )
    assert summary["total_chunks"] == 4
    assert summary["model_a_wins"] == 2
    assert summary["model_b_wins"] == 1
    assert summary["ties"] == 1
    assert summary["win_rate_a"] == 62.5
    assert summary["ci_low"] <= summary["win_rate_a"] <= summary["ci_high"]


@pytest.mark.parametrize(
    ("name", "think_tokens", "forced_close", "expected_penalty"),
    [
        ("non_thinking", None, False, 0.0),
        ("within_budget", 320, False, 0.0),
        ("exact_budget", 450, False, 0.0),
        ("mild_overage", 550, False, 2.0),
        ("huge_ramble_capped", 2000, False, 12.0),
        ("forced_close_within", 256, True, 8.0),
        ("forced_close_and_over", 700, True, 13.0),
    ],
)
def test_score_rollout_think_budget_shaping(
    name: str,
    think_tokens: int | None,
    forced_close: bool,
    expected_penalty: float,
) -> None:
    ctx = ChunkContext(
        case_id="think_shape",
        chunk_index=0,
        source_paragraphs=("유진은 검을 뽑고 조용히 앞으로 걸어 나갔다.",),
        glossary=(GlossaryEntry(source="유진", target="Yujin", category="character"),),
    )
    cand = ("Yujin drew his sword and walked quietly forward.",)
    base_bd = score_rollout(ctx, cand)
    shaped_bd = score_rollout(
        ctx,
        cand,
        think_tokens=think_tokens,
        forced_close=forced_close,
        max_preferred_think_tokens=450,
    )
    assert shaped_bd.think_tokens == think_tokens, name
    assert shaped_bd.forced_close is forced_close, name
    assert shaped_bd.think_penalty == pytest.approx(expected_penalty, abs=1e-6), name
    assert shaped_bd.total_reward == pytest.approx(
        max(0.0, base_bd.total_reward - expected_penalty), abs=1e-6
    ), name


def test_select_dpo_pair_thinking_mode_and_invariants() -> None:
    ctx = ChunkContext(
        case_id="dpo_think",
        chunk_index=0,
        source_paragraphs=("유진은 문을 닫았다.",),
        glossary=(GlossaryEntry(source="유진", target="Yujin", category="character"),),
    )
    good = ("Yujin closed the door.",)
    okay = ("Yujin shut the wooden door tightly.",)
    bad = ("Eugene closed the door.",)

    good_bd = score_rollout(ctx, good, think_tokens=180, forced_close=False)
    okay_bd = score_rollout(ctx, okay, think_tokens=850, forced_close=True)
    bad_bd = score_rollout(ctx, bad, think_tokens=120, forced_close=False)
    assert good_bd.total_reward > okay_bd.total_reward > bad_bd.total_reward

    # Non-thinking default stays unchanged
    non_think_pair = select_dpo_pair(ctx, [(good, good_bd), (bad, bad_bd)])
    assert non_think_pair is not None
    assert non_think_pair.thinking_mode is False
    assert "Keep internal reasoning concise" not in non_think_pair.system_prompt
    assert "thinking_mode" not in non_think_pair.to_dict()

    # Thinking mode requires non-empty chosen reasoning and preserves both reasonings in JSONL
    assert (
        select_dpo_pair(
            ctx,
            [(good, good_bd), (bad, bad_bd)],
            candidate_reasonings=["", "Some reasoning"],
            thinking_mode=True,
        )
        is None
    )

    think_pair = select_dpo_pair(
        ctx,
        [(okay, okay_bd), (good, good_bd)],
        candidate_reasonings=[
            "Overlong ramble leading to forced close.",
            "Speakers: Yujin (male). Glossary: 유진->Yujin. Tone: crisp narrative past.",
        ],
        thinking_mode=True,
        concise_thinking_hint=True,
    )
    assert think_pair is not None
    assert think_pair.thinking_mode is True
    assert "Keep internal reasoning concise" in think_pair.system_prompt
    assert think_pair.chosen.startswith("[1] Yujin closed")
    assert "Speakers: Yujin" in think_pair.chosen_reasoning
    assert "Overlong ramble" in think_pair.rejected_reasoning

    dumped = dump_dpo_jsonl([think_pair])
    assert '"thinking_mode": true' in dumped
    assert load_dpo_jsonl(dumped) == [think_pair]

    with pytest.raises(PreferenceVerificationError, match="nested|must not contain <think>"):
        load_dpo_jsonl(dumped.replace("Speakers: Yujin", "Speakers: <think>Yujin"))


def test_select_multi_dpo_pairs_diverse_dedup_ties_and_weights() -> None:
    from webnovel_tl.rl_env import (
        HardGateResult,
        RewardBreakdown,
        build_nested_domain_balanced_order,
        select_multi_dpo_pairs,
    )

    ctx = ChunkContext(
        case_id="multi_1",
        chunk_index=0,
        source_paragraphs=("유진은 검을 뽑았다.",),
        prev_tail=(),
        glossary=(),
        prev_summary="",
        source_lang=SourceLang.KO,
        genre="fantasy",
    )

    def _bd(total: float, *, cont=4.5, flu=4.5, voice=4.5, comp=4.5, passed=True, viols=()) -> RewardBreakdown:
        return RewardBreakdown(
            hard_gates=HardGateResult(passed=passed, violations=viols, penalty=0.0 if passed else 20.0),
            static_score=100.0,
            continuity_score=cont,
            fluency_score=flu,
            voice_score=voice,
            completeness_score=comp,
            rubric_score=total,
            total_reward=total,
        )

    # All ties -> empty
    tied = [(["Yujin drew his sword."], _bd(80.0)), (["Yujin pulled out the blade."], _bd(78.0))]
    assert select_multi_dpo_pairs(ctx, tied, max_pairs=4, min_reward_margin=5.0) == []

    # Duplicate candidates only -> single unique text -> empty
    dups = [(["Yujin drew his sword."], _bd(85.0)), (["Yujin drew his sword."], _bd(60.0))]
    assert select_multi_dpo_pairs(ctx, dups, max_pairs=4, min_reward_margin=5.0) == []

    # One valid clean candidate + one failing gate -> 1 pair with weight 1.0
    one_valid = [
        (["Yujin drew his sword."], _bd(85.0)),
        (["Yujin drew 검."], _bd(40.0, passed=False, viols=("cjk_leak",))),
    ]
    single_pairs = select_multi_dpo_pairs(ctx, one_valid, max_pairs=4, min_reward_margin=5.0)
    assert len(single_pairs) == 1
    assert single_pairs[0].sample_weight == pytest.approx(1.0)

    # Rich 6-candidate pool (with duplicate) -> diverse selection:
    # Slot 1: lowest clean (58.0, weak fluency)
    # Slot 2: closest credible (78.0, weak voice)
    # Slot 3: distinct defect (66.0, weak completeness)
    # Slot 4: distinct defect (70.0, weak continuity)
    pool = [
        (["Yujin drew his blade in one clean motion."], _bd(90.0)),
        (["Yujin drew his blade in one clean motion."], _bd(82.0)),  # dup of chosen -> deduped
        (["Yujin pulled the sword out stiffly."], _bd(58.0, flu=2.0)),
        (["Yujin drew his sword swiftly."], _bd(78.0, voice=3.0)),
        (["Yujin moved."], _bd(66.0, comp=2.1)),
        (["He drew the blade."], _bd(70.0, cont=2.3)),
        (["Yujin unsheathed steel."], _bd(64.0, flu=2.5)),  # duplicate defect dim:fluency
    ]
    p1 = select_multi_dpo_pairs(ctx, pool, max_pairs=1, min_reward_margin=5.0)
    assert len(p1) == 1 and p1[0].rejected_reward == 58.0 and p1[0].sample_weight == pytest.approx(1.0)

    p2 = select_multi_dpo_pairs(ctx, pool, max_pairs=2, min_reward_margin=5.0)
    assert [p.rejected_reward for p in p2] == [58.0, 78.0]
    assert sum(p.sample_weight for p in p2) == pytest.approx(1.0)

    p4 = select_multi_dpo_pairs(ctx, pool, max_pairs=4, min_reward_margin=5.0)
    assert [p.rejected_reward for p in p4] == [58.0, 78.0, 66.0, 70.0]
    assert sum(p.sample_weight for p in p4) == pytest.approx(1.0)
    # Deterministic on repeat
    assert select_multi_dpo_pairs(ctx, pool, max_pairs=4, min_reward_margin=5.0) == p4

    # JSONL roundtrip preserves sample_weight
    reloaded = load_dpo_jsonl(dump_dpo_jsonl(p4))
    assert reloaded == p4
    assert all(p.sample_weight == pytest.approx(0.25) for p in reloaded)

    # Nested domain-balanced order is strictly nested and proportionally balanced at every prefix
    domains = (["idiom"] * 40) + (["literary"] * 30) + (["fantasy"] * 20) + (["drama"] * 10)
    order = build_nested_domain_balanced_order(domains, seed=42)
    assert sorted(order) == list(range(100))
    assert order == build_nested_domain_balanced_order(domains, seed=42)
    for k in (20, 50, 80):
        sub_doms = [domains[i] for i in order[:k]]
        assert abs(sub_doms.count("idiom") - round(k * 0.4)) <= 1
        assert abs(sub_doms.count("literary") - round(k * 0.3)) <= 1
        assert abs(sub_doms.count("fantasy") - round(k * 0.2)) <= 1
        assert abs(sub_doms.count("drama") - round(k * 0.1)) <= 1
