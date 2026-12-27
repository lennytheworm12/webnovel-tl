"""Unit tests for Suite B 4-variant Minimal-Pair Contrastive Translation Consistency."""

from __future__ import annotations

import pytest

from webnovel_tl.contrastive_eval import (
    ContrastiveQuad,
    TransformCategory,
    build_contrastive_probe_messages,
    dump_contrastive_quads_jsonl,
    expand_quad_to_probes,
    load_contrastive_quads_jsonl,
    parse_ab_answer,
    score_contrastive_quads,
    verify_contrastive_quad,
)


def _sample_quad() -> ContrastiveQuad:
    return ContrastiveQuad(
        quad_id="q_subj_001",
        category=TransformCategory.SUBJECT_SWAP,
        domain="multisession_dialogue",
        context_ko_orig=("요즘 집안일이 너무 많아요.",),
        context_ko_mod=("요즘 집안일이 너무 많아요.",),
        target_ko_orig="남편이 쉴 때 나는 일을 했다.",
        target_ko_mod="내가 쉴 때 남편이 일을 했다.",
        en_orig="I worked while my husband rested.",
        en_mod="My husband worked while I rested.",
        notes="Subject/agent swap between narrator and husband",
    )


def test_contrastive_quad_validation_and_roundtrip():
    q = _sample_quad()
    assert verify_contrastive_quad(q) == []

    # Round-trip JSONL
    loaded = load_contrastive_quads_jsonl(dump_contrastive_quads_jsonl([q]))
    assert loaded == [q]

    # Context substitution must modify context_ko_orig vs context_ko_mod
    bad_ctx = ContrastiveQuad(
        quad_id="q_ctx_bad",
        category=TransformCategory.CONTEXT_SUBSTITUTION,
        domain="ko_1930_novel",
        context_ko_orig=(),
        context_ko_mod=(),
        target_ko_orig="문을 열고 들어왔다.",
        target_ko_mod="문을 열고 들어왔다.",
        en_orig="He opened the door and came in.",
        en_mod="She opened the door and came in.",
    )
    errs = verify_contrastive_quad(bad_ctx)
    assert any("context_substitution" in e for e in errs)

    good_ctx = ContrastiveQuad(
        quad_id="q_ctx_ok",
        category=TransformCategory.CONTEXT_SUBSTITUTION,
        domain="ko_1930_novel",
        context_ko_orig=("형은 하루 종일 지쳐 있었다.",),
        context_ko_mod=("누나는 하루 종일 지쳐 있었다.",),
        target_ko_orig="아무 말 없이 문을 열고 들어왔다.",
        target_ko_mod="아무 말 없이 문을 열고 들어왔다.",
        en_orig="He opened the door and walked in without a word.",
        en_mod="She opened the door and walked in without a word.",
    )
    assert verify_contrastive_quad(good_ctx) == []


def test_contrastive_4_variant_expansion_and_bias_immunity():
    q = _sample_quad()
    probes = expand_quad_to_probes(q)
    assert len(probes) == 4
    assert [(p.variant, p.answer) for p in probes] == [
        ("v1_orig_ab", "A"),
        ("v2_orig_ba", "B"),
        ("v3_mod_ab", "B"),
        ("v4_mod_ba", "A"),
    ]
    for p in probes:
        sys_p, usr_p = build_contrastive_probe_messages(p)
        assert "Korean Target Sentence:" in usr_p and "A." in usr_p and "B." in usr_p and sys_p

    # 1. Pure position bias (always A) -> 50% probe acc, 0.0% 4/4 consistency, 100% position_bias!
    res_pos = score_contrastive_quads([q], {p.probe_id: "A" for p in probes})
    assert res_pos["probe_accuracy_pct"] == 50.0
    assert res_pos["quad_consistency_4of4_pct"] == 0.0
    assert res_pos["position_bias_rate_pct"] == 100.0
    assert res_pos["english_preference_bias_rate_pct"] == 0.0

    # 2. Pure English-fluency bias (always picks en_orig regardless of Korean!) -> 50% probe acc, 0% 4/4, 100% english_bias!
    always_orig = {
        probes[0].probe_id: "A",  # v1_orig_ab -> en_orig
        probes[1].probe_id: "B",  # v2_orig_ba -> en_orig
        probes[2].probe_id: "A",  # v3_mod_ab  -> en_orig
        probes[3].probe_id: "B",  # v4_mod_ba  -> en_orig
    }
    res_en = score_contrastive_quads([q], always_orig)
    assert res_en["probe_accuracy_pct"] == 50.0
    assert res_en["quad_consistency_4of4_pct"] == 0.0
    assert res_en["english_preference_bias_rate_pct"] == 100.0
    assert res_en["korean_flip_sensitivity_pct"] == 0.0

    # 3. True Korean-grounded discriminator -> 100% 4/4 consistency & 100% flip sensitivity!
    perfect = {p.probe_id: f"Answer: ({p.answer})." for p in probes}
    res_ok = score_contrastive_quads([q], perfect)
    assert res_ok["quad_consistency_4of4_pct"] == 100.0
    assert res_ok["probe_accuracy_pct"] == 100.0
    assert res_ok["korean_flip_sensitivity_pct"] == 100.0
    assert res_ok["position_bias_rate_pct"] == 0.0
    assert res_ok["english_preference_bias_rate_pct"] == 0.0


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("A", "A"),
        ("(B)", "B"),
        ("Answer: A.", "A"),
        ("정답: B", "B"),
        ("B — matches the subject", "B"),
        ("", None),
        ("I cannot tell", None),
    ],
)
def test_parse_ab_answer(raw: str, expected: str | None):
    assert parse_ab_answer(raw) == expected


def test_eval_contrastive_colab_prompt_rendering():
    import sys
    from pathlib import Path

    scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import eval_contrastive_colab as mod

    class _FakeTok:
        bos_token = "<bos>"

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=False):
            return f"<bos>think={enable_thinking}|{messages[1]['content'][:40]}"

    probes = expand_quad_to_probes(_sample_quad())
    txt = mod.render_contrastive_prompt_text(_FakeTok(), probes[0])
    assert "think=False" in txt
    assert mod._should_add_special_tokens(txt, "<bos>") is False
