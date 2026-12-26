"""Table-driven tests for Layer 1 static readability, consistency, and slop checks."""

from __future__ import annotations

from pathlib import Path

import pytest

from webnovel_tl.ir import ComparisonDocument, GlossaryEntry, SegmentPair, SourceLang, load_jsonl
from webnovel_tl.readability import (
    compute_mattr,
    compute_narration_tense_drift,
    compute_sentence_length_cv,
    count_repetitive_openings,
    count_slop_phrases,
    detect_adjacent_boundary_swaps,
    detect_elder_honorific_downgrade,
    detect_explicit_ko_pronoun_polarity_mismatch,
    detect_length_ratio_outlier,
    detect_pronoun_gender_mismatch,
    detect_romanized_sfx,
    detect_unbalanced_quotes,
    detect_unexpected_first_person_shift,
    evaluate_static_readability,
)
from webnovel_tl.rl_env import check_hard_gates, extract_chunk_contexts


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Eung-aeng. Eung-aeng.", True),
        ("No problem, he muttered. chuckle!", True),
        ("Aigo, my back hurts.", True),
        ("She sighed softly and closed the ledger.", False),
        ("Waaah... waaah...", False),
    ],
)
def test_detect_romanized_sfx(text: str, expected: bool) -> None:
    assert detect_romanized_sfx(text) is expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('"Hello there," Minho said.', False),
        ('“Wait a second,” he replied.', False),
        ('"Hello there, Minho said.', True),
        ('“Missing closing quote.', True),
        ("He didn't think twice about Seoyeon's plan.", False),
    ],
)
def test_detect_unbalanced_quotes(text: str, expected: bool) -> None:
    assert detect_unbalanced_quotes(text) is expected


@pytest.mark.parametrize(
    ("raw", "translation", "expected"),
    [
        ("짧은 한국어 문장.", "Short.", None),
        ("유진은 차가운 겨울 바람을 맞으며 숲길을 천천히 걸어갔다.", "Too short.", "too_short"),
        (
            "민호는 도끼를 고쳐 쥐고 산비탈을 올랐다.",
            "Minho adjusted his grip on the heavy iron axe handle and began climbing up the steep, snow-covered mountain ridge toward the ancient forest clearing where tall pine trees swayed violently under dark storm clouds.",
            "too_long",
        ),
        ("민호는 도끼를 고쳐 쥐고 산비탈을 올랐다.", "Minho gripped his axe and climbed the mountain slope.", None),
        ("코렌은 조용히 문을 열고 미소를 지었다.", "“Morning,” Craith said.", None),
    ],
)
def test_detect_length_ratio_outlier(
    raw: str, translation: str, expected: str | None
) -> None:
    assert detect_length_ratio_outlier(raw, translation) == expected


def test_detect_pronoun_gender_mismatch() -> None:
    glossary = (
        GlossaryEntry(source="유진", target="Yujin", category="character", notes="Male boy"),
        GlossaryEntry(source="서연", target="Seoyeon", category="character", notes="Female wife"),
    )
    # Solo male raw with wrong narration pronoun "she" -> flagged
    assert detect_pronoun_gender_mismatch("유진은 숲을 바라보았다.", "She gazed into the forest.", glossary) is True
    # Solo male raw with matching "he" -> clean
    assert detect_pronoun_gender_mismatch("유진은 숲을 바라보았다.", "He gazed into the forest.", glossary) is False
    # Wrong pronoun inside quoted dialogue doesn't trigger false positive on speaker
    assert (
        detect_pronoun_gender_mismatch(
            "유진은 고개를 끄덕였다.",
            '"She is right," Yujin murmured to himself.',
            glossary,
        )
        is False
    )
    # Multi-character scene (both male & female glossary entries in raw) is not flagged
    assert (
        detect_pronoun_gender_mismatch(
            "유진과 서연은 집으로 돌아갔다.",
            "She smiled while Yujin walked ahead.",
            glossary,
        )
        is False
    )
    # Multi-character scene via unglossed Korean/English role nouns ("아내" / "wife") is NOT flagged
    assert (
        detect_pronoun_gender_mismatch(
            "민호는 잠든 아내를 돌아보며 그녀가 좋은 꿈을 꾸길 바랐다.",
            "Minho glanced back at his sleeping wife, hoping she was having sweet dreams.",
            glossary,
        )
        is False
    )
    assert (
        detect_pronoun_gender_mismatch(
            "민호는 잠든 동반자를 돌아보며 좋은 꿈을 꾸길 바랐다.",
            "Minho glanced back at his wife, hoping she was having sweet dreams.",
            glossary,
        )
        is False
    )
    assert (
        detect_pronoun_gender_mismatch(
            "서연은 남편의 낡은 외투를 챙겨 그가 떠나기 전에 건넸다.",
            "Seoyeon folded her husband's worn coat before handing it to him.",
            glossary,
        )
        is False
    )


def test_slop_tense_drift_and_mattr() -> None:
    assert (
        count_slop_phrases("He couldn't help but sigh, a testament to the cold that washed over him.")
        == 3
    )
    assert (
        compute_narration_tense_drift(
            [
                "Minho walked into the cabin and sat down.",
                "He looked at the ledger and closed the door.",
            ]
        )
        == 0.0
    )
    assert (
        compute_narration_tense_drift(
            [
                "Minho walked into the cabin and sat down.",
                "He walks toward the window and opens the shutter.",
            ]
        )
        == 0.5
    )
    assert compute_mattr(["alpha beta gamma delta"] * 3, window=5) == 0.8


def test_evaluate_static_readability_ranks_clean_prose_above_flawed_mtl() -> None:
    glossary = (
        GlossaryEntry(source="유진", target="Yujin", category="character", notes="Male"),
        GlossaryEntry(source="민호", target="Minho", category="character", notes="Male"),
    )
    doc = ComparisonDocument(
        case_id="static_test",
        source_lang=SourceLang.KO,
        genre="fantasy",
        glossary=glossary,
        segments=(
            SegmentPair(
                index=0,
                raw="유진은 눈을 뜨고 산길을 걸어 내려갔다.",
                mtl="Yoojin opens her eyes and walks down. chuckle!",
                candidate="Yujin opened his eyes and walked down the mountain path.",
            ),
            SegmentPair(
                index=1,
                raw="민호는 조용히 고개를 끄덕이며 웃었다.",
                mtl='"Minho nodded quietly. Eung-aeng.',
                candidate="Minho nodded quietly with a gentle smile.",
            ),
        ),
    )
    cand_rep = evaluate_static_readability(doc, track="candidate")
    mtl_rep = evaluate_static_readability(doc, track="mtl")

    assert cand_rep.static_score == 100.0
    assert mtl_rep.pronoun_gender_mismatch_count == 1
    assert mtl_rep.romanized_sfx_count == 2
    assert mtl_rep.unbalanced_quote_count == 1
    assert mtl_rep.narration_tense_drift == 0.5
    assert mtl_rep.static_score < cand_rep.static_score - 30.0


@pytest.mark.parametrize(
    ("lines", "expected_runs"),
    [
        (["He opened the gate.", "He stepped inside."], 0),
        (["He opened the gate.", "He stepped inside.", "He checked the forge."], 1),
        (["He walked in.", '"Wait!"', "He paused.", "He sat down."], 0),
        (["He a.", "", "He b.", "He c."], 1),
        (["She a.", "She b.", "She c.", "He d.", "He e.", "He f."], 2),
    ],
)
def test_count_repetitive_openings(lines: list[str], expected_runs: int) -> None:
    assert count_repetitive_openings(lines) == expected_runs


def test_compute_sentence_length_cv() -> None:
    assert compute_sentence_length_cv(["Too few.", "Only two."]) == 0.0
    assert compute_sentence_length_cv(["One two three. Four five six. Seven eight nine."]) == 0.0
    cv = compute_sentence_length_cv(["Short line. Another brief bit. Then an unusually elaborate and rhythmic long sentence unfolded."])
    assert cv > 0.5


def test_diagnostics_do_not_penalize_natural_anaphora_or_isolated_idiom() -> None:
    doc = ComparisonDocument(
        case_id="anaphora_clean",
        source_lang=SourceLang.KO,
        genre="fantasy",
        segments=(
            SegmentPair(index=0, raw="첫째 이유였다.", candidate="The difficulty of learning the language weighed on him."),
            SegmentPair(index=1, raw="둘째 이유였다.", candidate="The struggle to read and write felt endless."),
            SegmentPair(index=2, raw="셋째 이유였다.", candidate="The hardship of survival pushed him onward, and he couldn't help but sigh."),
        ),
    )
    rep = evaluate_static_readability(doc, track="candidate")
    assert rep.repetitive_opening_count == 1
    assert rep.slop_phrase_count == 1
    assert rep.static_score == 100.0


@pytest.mark.parametrize(
    ("name", "raw", "translation", "expected"),
    [
        ("downgrade_mr_seo", '"어머, 서 할아버지."', '"Oh my, Mr. Seo."', True),
        ("downgrade_mrs_halmoni", "할머니가 웃으셨다.", "Mrs. Park smiled gently.", True),
        ("proper_grandfather", '"어머, 서 할아버지."', '"Oh my, Grandfather Seo."', False),
        ("proper_old_man", "서 할아버지가 말했다.", "Old Man Seo spoke softly.", False),
        ("mixed_mr_and_grandfather", "서 할아버지가 김 씨를 불렀다.", "Grandfather Seo called out to Mr. Kim.", False),
        ("no_ko_elder_marker", "김 씨가 문을 열었다.", "Mr. Kim opened the door.", False),
    ],
)
def test_detect_elder_honorific_downgrade(
    name: str, raw: str, translation: str, expected: bool
) -> None:
    assert detect_elder_honorific_downgrade(raw, translation) is expected, name


@pytest.mark.parametrize(
    ("name", "sources", "candidates", "prev_tail", "expected"),
    [
        (
            "catches_pov_flip_after_3rd_tail",
            ["흰 비단을 풀어 헤쳤다."],
            ["As we unwrapped the white silk, the blade glimmered."],
            ["She set the wrapped sword gently on the table."],
            True,
        ),
        (
            "catches_multi_line_drift_in_3rd_chunk",
            ["그는 안마당을 살폈다.", "검기가 솟구쳤다.", "바람이 불었다."],
            [
                "He surveyed the inner courtyard.",
                "Internal energy surged inside my dantian.",
                "A cold chill ran down my spine.",
            ],
            [],
            True,
        ),
        (
            "allows_quoted_dialogue_and_inner_thought",
            ["그가 조용히 중얼거렸다."],
            ["\"I can handle this,\" he muttered, thinking 'I must stay calm' as he stepped back."],
            ["He gripped the sword hilt."],
            False,
        ),
        (
            "allows_possessives_without_eating_narration",
            ["그녀가 문을 열었다."],
            ["Yujin's sword didn't waver as she stepped inside."],
            ["He watched carefully."],
            False,
        ),
        (
            "allows_genuine_first_person_source",
            ["나는 조용히 문을 닫았다."],
            ["I quietly shut the door."],
            ["He stood outside in the rain."],
            False,
        ),
        (
            "allows_first_person_when_tail_is_also_first_person",
            ["조용히 눈을 감았다."],
            ["I quietly closed my eyes."],
            ["I waited by the hearth."],
            False,
        ),
    ],
)
def test_detect_unexpected_first_person_shift(
    name: str,
    sources: list[str],
    candidates: list[str],
    prev_tail: list[str],
    expected: bool,
) -> None:
    assert (
        detect_unexpected_first_person_shift(sources, candidates, prev_tail=prev_tail)
        is expected
    ), name


def test_public_human_benchmarks_have_zero_new_gate_false_positives() -> None:
    root = Path(__file__).resolve().parents[1] / "benchmarks"
    for fname in (
        "ko_webnovel_stress.jsonl",
        "ko_long_context_continuity.jsonl",
        "ko_webnovel_train_seed.jsonl",
        "ko_webnovel_train_seed_v2.jsonl",
    ):
        doc = load_jsonl((root / fname).read_text(encoding="utf-8-sig"))
        rep = evaluate_static_readability(doc, track="human")
        assert rep.elder_honorific_downgrade_count == 0, fname
        for ctx in extract_chunk_contexts(doc, track="human", chunk_size=12, rolling_tail_paragraphs=3):
            chunk_humans = [
                doc.segments[idx].human or ""
                for idx in range(
                    ctx.chunk_index * 12,
                    min(len(doc.segments), (ctx.chunk_index + 1) * 12),
                )
            ]
            gates = check_hard_gates(ctx, chunk_humans)
            assert "elder_honorific_downgrade" not in gates.violations, (fname, ctx.chunk_index)
            assert "unexpected_first_person_shift" not in gates.violations, (fname, ctx.chunk_index)
        ko_all = [s.raw for s in doc.segments]
        en_all = [s.human or "" for s in doc.segments]
        assert detect_adjacent_boundary_swaps(ko_all, en_all) == (), fname
        assert all(
            not detect_explicit_ko_pronoun_polarity_mismatch(k, e) for k, e in zip(ko_all, en_all)
        ), fname


@pytest.mark.parametrize(
    ("name", "raw", "translation", "expected"),
    [
        (
            "catches_male_ko_rendered_as_she",
            "그가 방에서 본 광경은 보통 사람들의 기준으로는 특이했다.",
            "What she saw in the room was unusual by ordinary standards.",
            True,
        ),
        (
            "catches_male_geudo_rendered_as_her",
            "그도 놀라며 뒤로 한 걸음 물러섰다.",
            "Stunned, she took a step back.",
            True,
        ),
        (
            "catches_female_ko_rendered_as_he",
            "그녀는 조용히 검을 내려놓고 한숨을 내쉬었다.",
            "He quietly set the sword down and let out a sigh.",
            True,
        ),
        (
            "ignores_determiner_geu_before_noun",
            "그 능력은 너무 위험해서 그녀는 사용하지 않았다.",
            "That ability was so dangerous that she never used it.",
            False,
        ),
        (
            "ignores_quoted_dialogue_opposite_gender",
            '"그는 절대 물러서지 않을 거야." 서연이 중얼거렸다.',
            '"He will never back down," she muttered softly.',
            False,
        ),
        (
            "allows_mixed_gender_paragraph",
            "그는 소녀의 손을 잡고 조용히 고개를 끄덕였다.",
            "She looked up as he held the girl's hand and nodded.",
            False,
        ),
        (
            "allows_matching_male_pronoun",
            "그가 문을 열자 차가운 바람이 불어왔다.",
            "When he opened the door, a cold wind blew in.",
            False,
        ),
    ],
)
def test_detect_explicit_ko_pronoun_polarity_mismatch(
    name: str, raw: str, translation: str, expected: bool
) -> None:
    assert detect_explicit_ko_pronoun_polarity_mismatch(raw, translation) is expected, name


def test_detect_adjacent_boundary_swaps_up_down_and_clean() -> None:
    ko_pair = [
        "갑자기 총소리가 대기를 가득 채웠고 괴물은 쓰러졌다. 어둠이 모두 사라졌다. 케일이 소총을 들고 서서 숨을 쉬고 있었다.",
        '"가장 이상한 점프였어." 케일은 거칠게 숨을 내쉬었다. 그의 눈은 검게 빛났고 기운이 감돌았다. 갑옷의 색이 돌아왔고 눈도 노란색으로 돌아왔다.',
    ]
    swapped_up = [
        "Suddenly gunfire filled the air and the monster collapsed. The darkness vanished completely. Standing over the creature was Kael, his chest heaving. For some reason his eyes gleamed dark and a shadowy aura clung to him. Yet as he spoke, color returned to his armor and his eyes turned yellow.",
        '"That was the strangest jump." Kael exhaled.',
    ]
    clean_pair = [
        "Suddenly gunfire filled the air and the monster collapsed. The darkness vanished. Kael stood holding his rifle, breathing heavily.",
        '"That was the strangest jump," Kael exhaled harshly. His eyes gleamed dark as aura clung to him. Color returned to his armor and his eyes turned yellow.',
    ]
    assert detect_adjacent_boundary_swaps(ko_pair, swapped_up) == ((0, 1),)
    assert detect_adjacent_boundary_swaps(list(reversed(ko_pair)), list(reversed(swapped_up))) == ((0, 1),)
    assert detect_adjacent_boundary_swaps(ko_pair, clean_pair) == ()
    with pytest.raises(ValueError, match="length mismatch"):
        detect_adjacent_boundary_swaps(ko_pair, [clean_pair[0]])
