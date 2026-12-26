"""Tests for webnovel_tl.dataset filtering, SFT IR verification, chunking, and leakage checks."""

from __future__ import annotations

from pathlib import Path

import pytest

from webnovel_tl.bench import evaluate_document
from webnovel_tl.dataset import (
    MAX_REASONING_CHARS,
    FilterConfig,
    ParallelPair,
    SFTExample,
    SFTVerificationError,
    assert_no_eval_leakage,
    assert_valid_sft_example,
    build_sft_examples_from_aligned_scenes,
    build_sft_examples_from_document,
    build_sft_examples_from_pairs,
    check_no_eval_leakage,
    dump_sft_jsonl,
    format_thinking_assistant_target,
    is_clean_pair,
    load_sft_jsonl,
    verify_sft_example,
)
from webnovel_tl.ir import ComparisonDocument, GlossaryEntry, SegmentPair, SourceLang, load_jsonl

_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    ("name", "pair", "expected_ok", "expected_reason"),
    [
        (
            "valid_pair",
            ParallelPair(
                ko="연하린은 화전민촌 어귀에 짐을 내려놓았다.",
                en="Yeon Ha-rin set down her bag at the village edge.",
            ),
            True,
            "",
        ),
        (
            "too_short_ko",
            ParallelPair(ko="짧다.", en="Short enough sentence here."),
            False,
            "ko_length",
        ),
        (
            "too_short_en",
            ParallelPair(ko="이 문장은 충분히 긴 한국어 문장입니다.", en="Short."),
            False,
            "en_length",
        ),
        (
            "insufficient_hangul",
            ParallelPair(ko="1234567890 가나", en="Numbers and two Hangul chars."),
            False,
            "insufficient_hangul",
        ),
        (
            "cjk_in_en",
            ParallelPair(ko="충분히 긴 한국어 문장입니다.", en="This has 내공 inside English."),
            False,
            "cjk_in_en",
        ),
        (
            "literal_sfx",
            ParallelPair(ko="충분히 긴 한국어 문장입니다.", en="Startled! He looked backward."),
            False,
            "literal_sfx",
        ),
        (
            "dangling_conjunction",
            ParallelPair(ko="충분히 긴 한국어 문장입니다.", en="He worked very hard, but."),
            False,
            "dangling_conjunction",
        ),
        (
            "contains_url",
            ParallelPair(
                ko="충분히 긴 한국어 문장입니다.",
                en="Visit https://example.com for more chapters.",
            ),
            False,
            "contains_url",
        ),
        (
            "contains_html",
            ParallelPair(ko="충분히 긴 한국어 문장입니다.", en="Hello <b>world</b> today."),
            False,
            "contains_html",
        ),
        (
            "contains_tl_note",
            ParallelPair(
                ko="충분히 긴 한국어 문장입니다.",
                en="He drew his sword TL/N: literally blade.",
            ),
            False,
            "contains_tl_note",
        ),
        (
            "bad_length_ratio",
            ParallelPair(
                ko="이 문장은 꽤 길고 자세한 설명이 들어 있는 한국어 문장입니다.",
                en="Ok fine.",
            ),
            False,
            "length_ratio",
        ),
        (
            "repetition_loop",
            ParallelPair(
                ko="아기가 마구간 구석에서 서럽게 울기 시작했다.",
                en="The baby cried Ee-e-e-e-e-e-e-e-e-e in the corner.",
            ),
            False,
            "repetition_loop",
        ),
        (
            "stage_cue_en",
            ParallelPair(
                ko="강연이 끝나자 객석에서 박수가 터져 나왔다.",
                en="(Applause) Everyone clapped loudly in the hall.",
            ),
            False,
            "stage_cue",
        ),
        (
            "stage_cue_ko",
            ParallelPair(
                ko="(박수) 여러분 감사합니다.",
                en="Thank you everyone for coming today.",
            ),
            False,
            "stage_cue",
        ),
        (
            "speaker_prefix_stage_cue",
            ParallelPair(
                ko="안녕하세요, 반갑습니다 여러분.",
                en="David Gallo: Hello and welcome everyone.",
            ),
            False,
            "stage_cue",
        ),
        (
            "paren_gloss_hanja",
            ParallelPair(
                ko="그는 단전(丹田)의 기운을 모았다.",
                en="He gathered energy in his dantian (dan tian).",
            ),
            False,
            "paren_gloss",
        ),
    ],
)
def test_is_clean_pair(
    name: str, pair: ParallelPair, expected_ok: bool, expected_reason: str
) -> None:
    ok, reason = is_clean_pair(pair, config=FilterConfig())
    assert ok is expected_ok, name
    assert reason == expected_reason, name


def _valid_sft() -> SFTExample:
    return SFTExample(
        example_id="seed_001",
        source="seed",
        system_prompt="You are a translator.",
        user_prompt="Source Paragraphs:\n[1] 안녕하세요, 반갑습니다.\n[2] 오늘 날씨가 좋네요.",
        assistant_response="[1] Hello there, nice to meet you.\n[2] The weather is nice today.",
        paragraph_count=2,
        active_glossary_count=0,
    )


@pytest.mark.parametrize(
    ("name", "bad_ex", "expected_substr"),
    [
        (
            "empty_id",
            SFTExample("", "s", "sys", "usr", "[1] Hello.", 1, 0),
            "example_id",
        ),
        (
            "numbering_drift",
            SFTExample("id", "s", "sys", "usr", "[1] Only one line.", 2, 0),
            "numbering drift",
        ),
        (
            "cjk_leak",
            SFTExample("id", "s", "sys", "usr", "[1] Inner energy (內功).", 1, 0),
            "CJK/Hangul",
        ),
        (
            "literal_sfx",
            SFTExample("id", "s", "sys", "usr", "[1] Shiver! Cold air spread.", 1, 0),
            "literal standalone SFX",
        ),
        (
            "dangling_conj",
            SFTExample("id", "s", "sys", "usr", "[1] He tried hard, but.", 1, 0),
            "dangling conjunction",
        ),
    ],
)
def test_verify_sft_example_invariants(
    name: str, bad_ex: SFTExample, expected_substr: str
) -> None:
    violations = verify_sft_example(bad_ex)
    assert any(expected_substr in v for v in violations), (name, violations)
    with pytest.raises(SFTVerificationError):
        assert_valid_sft_example(bad_ex)


def test_dump_and_load_sft_jsonl_round_trip() -> None:
    ex = _valid_sft()
    text = dump_sft_jsonl([ex])
    loaded = load_sft_jsonl(text)
    assert loaded == (ex,)

    with pytest.raises(ValueError, match="empty"):
        load_sft_jsonl("  \n")
    with pytest.raises(ValueError, match="Line 1: malformed JSON"):
        load_sft_jsonl("{bad\n")
    with pytest.raises(ValueError, match="field 'paragraph_count' must be an integer"):
        load_sft_jsonl(
            '{"example_id":"a","source":"s","system_prompt":"sy","user_prompt":"u",'
            '"assistant_response":"[1] Ok.","paragraph_count":true,"active_glossary_count":0}\n'
        )


def test_build_sft_examples_from_document_propagates_rolling_tail_and_glossary() -> None:
    doc = ComparisonDocument(
        case_id="doc_sft",
        source_lang=SourceLang.KO,
        genre="murim",
        glossary=(
            GlossaryEntry(source="검기", target="sword aura"),
            GlossaryEntry(source="결계", target="barrier"),
        ),
        prev_summary="Yeon Ha-rin is female.",
        segments=(
            SegmentPair(index=0, raw="검기가 뻗어 나왔다.", human="Sword aura burst forth."),
            SegmentPair(index=1, raw="결계가 빛났다.", human="The barrier glowed."),
        ),
    )
    examples = build_sft_examples_from_document(
        doc, source="unit_doc", max_chunk_chars=25, max_chunk_paragraphs=1, rolling_tail_paragraphs=1
    )
    assert len(examples) == 2
    assert examples[0].active_glossary_count == 1
    assert "검기 -> sword aura" in examples[0].user_prompt
    assert "결계 -> barrier" not in examples[0].user_prompt
    assert "Recent Translated Context" not in examples[0].user_prompt

    assert examples[1].active_glossary_count == 1
    assert "결계 -> barrier" in examples[1].user_prompt
    assert "Sword aura burst forth." in examples[1].user_prompt


def test_build_sft_examples_from_pairs_filters_dedups_and_shuffles() -> None:
    pairs = [
        ParallelPair(ko="연하린은 약초를 챙겼다.", en="Yeon Ha-rin packed the herbs.", source="hf"),
        ParallelPair(ko="연하린은 약초를 챙겼다.", en="Duplicate ignored.", source="hf"),
        ParallelPair(ko="짧음", en="Too short.", source="hf"),
        ParallelPair(ko="강무혁은 검기를 휘둘렀다.", en="Kang Mu-hyuk swung his sword aura.", source="hf"),
        ParallelPair(ko="박 할아버지가 불을 피웠다.", en="Grandfather Park lit the hearth.", source="hf"),
    ]
    glossary = (GlossaryEntry(source="검기", target="sword aura"),)
    ex1, stats1 = build_sft_examples_from_pairs(
        pairs, chunk_size=2, seed=7, glossary_bank=glossary
    )
    ex2, _ = build_sft_examples_from_pairs(
        pairs, chunk_size=2, seed=7, glossary_bank=glossary
    )
    assert ex1 == ex2
    assert stats1 == {"duplicate_ko": 1, "ko_length": 1}
    assert len(ex1) == 2
    assert sum(e.paragraph_count for e in ex1) == 3
    assert any("검기 -> sword aura" in e.user_prompt for e in ex1)


def test_check_no_eval_leakage() -> None:
    ex = _valid_sft()
    assert check_no_eval_leakage([ex], ["전혀 다른 문장입니다."]) == []
    assert_no_eval_leakage([ex], ["전혀 다른 문장입니다."])

    leaks = check_no_eval_leakage([ex], ["안녕하세요, 반갑습니다.  "])
    assert leaks == ["안녕하세요, 반갑습니다."]
    with pytest.raises(ValueError, match="Evaluation leakage detected"):
        assert_no_eval_leakage([ex], ["안녕하세요, 반갑습니다."])


def test_train_seed_clean_and_disjoint_from_stress_benchmark() -> None:
    seed_doc = load_jsonl(
        (_ROOT / "benchmarks" / "ko_webnovel_train_seed.jsonl").read_text(encoding="utf-8")
    )
    stress_doc = load_jsonl(
        (_ROOT / "benchmarks" / "ko_webnovel_stress.jsonl").read_text(encoding="utf-8")
    )
    assert seed_doc.case_id == "ko_webnovel_train_seed_v1"
    assert len(seed_doc.segments) == 40

    human_rep = evaluate_document(seed_doc, track="human")
    assert human_rep.glossary.adherence_rate == 1.0
    assert human_rep.hanja_paren_leak_count == 0
    assert human_rep.literal_sfx_count == 0
    assert human_rep.dangling_conjunction_count == 0
    assert human_rep.untranslated_cjk_count == 0

    examples = build_sft_examples_from_document(seed_doc, source="ko_webnovel_train_seed")
    assert len(examples) >= 6
    assert_no_eval_leakage(examples, [s.raw for s in stress_doc.segments])


def test_build_sft_examples_from_aligned_scenes_rolling_tail_and_filtering() -> None:
    scenes = [
        (
            "scene_ok",
            [
                "검기가 허공을 가르며 떨어졌다.",
                "하린은 호흡을 고르고 결계를 펼쳤다.",
            ],
            [
                "Sword aura sliced cleanly through the empty air.",
                "Ha-rin steadied her breathing and raised a barrier.",
            ],
        ),
        (
            "scene_dirty",
            [
                "첫 번째 문장은 정상입니다.",
                "두 번째 문장에는 문제가 있습니다.",
            ],
            [
                "The first sentence is completely clean.",
                "(Applause) Wait, stage cues should be filtered out.",
            ],
        ),
        (
            "scene_mismatch",
            ["하나만 있는 문장입니다."],
            ["Only one sentence.", "Extra unmatched sentence."],
        ),
    ]
    glossary = (
        GlossaryEntry(source="검기", target="sword aura"),
        GlossaryEntry(source="결계", target="barrier"),
    )
    examples, stats = build_sft_examples_from_aligned_scenes(
        scenes,
        source="novel_scenes",
        genre="fantasy",
        glossary_bank=glossary,
        max_chunk_chars=30,
        max_chunk_paragraphs=1,
        rolling_tail_paragraphs=1,
    )
    assert stats == {"scene_mismatch_or_short": 1, "stage_cue": 1}
    assert len(examples) == 2
    assert "검기 -> sword aura" in examples[0].user_prompt
    assert "Sword aura sliced cleanly through the empty air." in examples[1].user_prompt
    assert "결계 -> barrier" in examples[1].user_prompt


def test_train_seed_v2_clean_and_disjoint_from_stress_benchmark() -> None:
    seed2_doc = load_jsonl(
        (_ROOT / "benchmarks" / "ko_webnovel_train_seed_v2.jsonl").read_text(encoding="utf-8")
    )
    stress_doc = load_jsonl(
        (_ROOT / "benchmarks" / "ko_webnovel_stress.jsonl").read_text(encoding="utf-8")
    )
    assert seed2_doc.case_id == "ko_webnovel_train_seed_v2"
    assert len(seed2_doc.segments) == 48

    human_rep = evaluate_document(seed2_doc, track="human")
    assert human_rep.glossary.adherence_rate == 1.0
    assert human_rep.hanja_paren_leak_count == 0
    assert human_rep.literal_sfx_count == 0
    assert human_rep.dangling_conjunction_count == 0
    assert human_rep.untranslated_cjk_count == 0
    assert human_rep.repetition_loop_count == 0

    examples = build_sft_examples_from_document(seed2_doc, source="ko_webnovel_train_seed_v2")
    assert len(examples) >= 8
    assert_no_eval_leakage(examples, [s.raw for s in stress_doc.segments])


def test_build_sft_examples_from_aligned_scenes_split_on_rejected() -> None:
    scenes = [
        (
            "split_scene",
            [
                "첫 번째 단락은 아주 깨끗하고 자연스럽습니다.",
                "두 번째 단락도 문맥이 자연스럽게 이어집니다.",
                "문제가 있는 세 번째 단락입니다.",
                "네 번째 단락부터 새로운 구간이 시작됩니다.",
                "다섯 번째 단락도 깔끔하게 번역되어 있습니다.",
                "또 문제가 있는 단락입니다.",
                "고립된 마지막 한 단락은 길이가 충분합니다.",
            ],
            [
                "The first paragraph is completely clean and natural.",
                "The second paragraph continues the scene smoothly.",
                "TL/N: bad translator note here.",
                "The fourth paragraph starts a fresh clean run.",
                "The fifth paragraph is also cleanly translated.",
                "Another bad line (Applause) drops here.",
                "The trailing isolated single paragraph is long enough.",
            ],
        ),
    ]

    # Default split_on_rejected=False still drops the entire scene on first violation
    dropped_ex, dropped_stats = build_sft_examples_from_aligned_scenes(scenes, source="s")
    assert dropped_ex == []
    assert dropped_stats == {"contains_tl_note": 1}

    # With split_on_rejected=True, clean sub-runs are kept and rolling tail resets across gaps
    kept_ex, kept_stats = build_sft_examples_from_aligned_scenes(
        scenes,
        source="s",
        max_chunk_chars=1200,
        max_chunk_paragraphs=6,
        rolling_tail_paragraphs=2,
        split_on_rejected=True,
    )
    assert kept_stats == {"contains_tl_note": 1, "short_subrun": 1, "stage_cue": 1}
    assert len(kept_ex) == 2
    assert kept_ex[0].example_id == "s_split_scene_r00_chunk_000"
    assert kept_ex[0].paragraph_count == 2
    assert kept_ex[1].example_id == "s_split_scene_r01_chunk_000"
    assert kept_ex[1].paragraph_count == 2
    # Rolling tail must NOT bridge from run 0 into run 1 across the dropped paragraph
    assert "Recent Translated Context" not in kept_ex[1].user_prompt
    assert "The second paragraph continues the scene smoothly." not in kept_ex[1].user_prompt


def test_sft_example_reasoning_dual_lane_roundtrip_and_invariants() -> None:
    non_think = _valid_sft()
    non_think_text = dump_sft_jsonl([non_think])
    assert '"reasoning"' not in non_think_text
    assert load_sft_jsonl(non_think_text) == (non_think,)

    with_think = SFTExample(
        example_id="think_001",
        source="distill_v6",
        system_prompt="You are a translator.",
        user_prompt="Source Paragraphs:\n[1] 안녕하세요.",
        assistant_response="[1] Hello.",
        paragraph_count=1,
        active_glossary_count=0,
        reasoning="Speakers: polite greeting in present tense dialogue.",
    )
    think_text = dump_sft_jsonl([with_think])
    assert '"reasoning"' in think_text
    assert load_sft_jsonl(think_text) == (with_think,)

    assert format_thinking_assistant_target("", "[1] Hello.") == "[1] Hello."
    assert (
        format_thinking_assistant_target("  Plan here.  ", "[1] Hello.")
        == "<think>\nPlan here.\n</think>\n\n[1] Hello."
    )
    assert (
        format_thinking_assistant_target("  Plan here.  ", "[1] Hello.", style="gemma_channel")
        == "<|channel>thought\nPlan here.\n<channel|>[1] Hello."
    )
    with pytest.raises(ValueError, match="Unsupported thinking style"):
        format_thinking_assistant_target("Plan", "[1] Hello.", style="unknown")

    nested_tag_ex = SFTExample(
        "bad_1",
        "s",
        "sys",
        "usr",
        "[1] Ok.",
        1,
        0,
        reasoning="Nested </think> tag inside reasoning.",
    )
    assert any("<think>" in v for v in verify_sft_example(nested_tag_ex))

    nested_channel_ex = SFTExample(
        "bad_1b",
        "s",
        "sys",
        "usr",
        "[1] Ok.",
        1,
        0,
        reasoning="Nested <channel|> delimiter inside reasoning.",
    )
    assert verify_sft_example(nested_channel_ex)

    too_long_ex = SFTExample(
        "bad_2",
        "s",
        "sys",
        "usr",
        "[1] Ok.",
        1,
        0,
        reasoning="x" * (MAX_REASONING_CHARS + 1),
    )
    assert any("max length" in v for v in verify_sft_example(too_long_ex))

    with pytest.raises(ValueError, match="field 'reasoning' must be a string"):
        load_sft_jsonl(
            '{"example_id":"a","source":"s","system_prompt":"sy","user_prompt":"u",'
            '"assistant_response":"[1] Ok.","paragraph_count":1,"active_glossary_count":0,'
            '"reasoning":123}\n'
        )
