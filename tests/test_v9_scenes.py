"""Table-driven unit tests for v9 scene ingestion and SFT filtering."""

from __future__ import annotations

import importlib.util
import sys
import zipfile
from pathlib import Path
from typing import Any

import pytest

_SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"


def _load_script(name: str) -> Any:
    path = _SCRIPTS_DIR / name
    spec = importlib.util.spec_from_file_location(name.replace(".py", ""), path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize(
    ("raw_lines", "expected"),
    [
        (
            ["하늘에서 차가운 빗방울이", "천천히 떨어지고 있었다.", "42", "“지금 당장 조심해라!”"],
            ["하늘에서 차가운 빗방울이 천천히 떨어지고 있었다.", "“지금 당장 조심해라!”"],
        ),
        (
            ["[시스템 알림: 새로운 퀘스트가 열렸습니다.]", "그는 숨을 죽이고 검을 들었다."],
            ["[시스템 알림: 새로운 퀘스트가 열렸습니다.]", "그는 숨을 죽이고 검을 들었다."],
        ),
        (
            ["", "  - 12 -  ", "어두운 복도 끝에서 발소리가 울렸다."],
            ["어두운 복도 끝에서 발소리가 울렸다."],
        ),
    ],
)
def test_merge_pdf_lines_to_paragraphs(raw_lines: list[str], expected: list[str]) -> None:
    mod = _load_script("build_v9_scenes.py")
    assert mod.merge_pdf_lines_to_paragraphs(raw_lines) == expected


def test_split_train_holdout_chapters() -> None:
    mod = _load_script("build_v9_scenes.py")
    chapters = [[f"문단 {i}번의 긴 테스트 문장입니다."] for i in range(20)]
    train, hold = mod.split_train_holdout_chapters(chapters, holdout_ratio=0.1)
    assert len(train) == 18
    assert len(hold) == 2
    train_set = {p for ch in train for p in ch}
    hold_set = {p for ch in hold for p in ch}
    assert train_set.isdisjoint(hold_set)

    with pytest.raises(ValueError, match="holdout_ratio"):
        mod.split_train_holdout_chapters(chapters, holdout_ratio=0.5)
    with pytest.raises(ValueError, match="at least 2 chapters"):
        mod.split_train_holdout_chapters([["단 하나의 장만 있습니다."]], holdout_ratio=0.1)


def test_extract_epub_paragraphs_respects_opf_spine(tmp_path: Path) -> None:
    mod = _load_script("build_v9_scenes.py")
    epub = tmp_path / "sample.epub"
    container_xml = (
        '<?xml version="1.0"?>'
        '<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
        '<rootfiles><rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/></rootfiles>'
        "</container>"
    )
    opf_xml = (
        '<?xml version="1.0"?>'
        '<package xmlns="http://www.idpf.org/2007/opf">'
        "<manifest>"
        '<item id="c2" href="ch2.xhtml" media-type="application/xhtml+xml"/>'
        '<item id="c1" href="ch1.xhtml" media-type="application/xhtml+xml"/>'
        "</manifest>"
        '<spine><itemref idref="c1"/><itemref idref="c2"/></spine>'
        "</package>"
    )
    ch1 = "<html><head><style>p{color:red}</style></head><body><p>첫 번째 장의 &quot;시작&quot; 문장입니다.</p></body></html>"
    ch2 = "<html><body><p>두 번째 장의 이어지는 이야기입니다.</p></body></html>"

    with zipfile.ZipFile(epub, "w") as zf:
        zf.writestr("META-INF/container.xml", container_xml)
        zf.writestr("OEBPS/content.opf", opf_xml)
        zf.writestr("OEBPS/ch1.xhtml", ch1)
        zf.writestr("OEBPS/ch2.xhtml", ch2)

    chapters = mod.extract_epub_paragraphs(epub, min_chapter_paras=1)
    assert len(chapters) == 2
    assert chapters[0] == ['첫 번째 장의 "시작" 문장입니다.']
    assert chapters[1] == ["두 번째 장의 이어지는 이야기입니다."]


def test_build_1930_novel_scenes_ordering_and_disjointness() -> None:
    mod = _load_script("build_v9_scenes.py")
    rows = [
        {
            "id": "NT-001-작가-소설A_0001",
            "text": "\n".join(f"소설A 두 번째 장면의 문장 {i}입니다." for i in range(6)),
        },
        {
            "id": "NT-001-작가-소설A_0000",
            "text": "\n".join(f"소설A 첫 번째 장면의 문장 {i}입니다." for i in range(6)),
        },
    ]
    scenes = mod.build_1930_novel_scenes(rows, target_chunks=10, paras_per_scene=24, chunk_size=6)
    assert len(scenes) == 1
    assert scenes[0].bucket == "ko_1930_novel"
    assert "첫 번째" in scenes[0].paragraphs[0]
    assert "두 번째" in scenes[0].paragraphs[6]


def test_filter_translated_scenes_gates_and_reward() -> None:
    mod = _load_script("filter_v9_sft.py")

    class _FakeJudge:
        def __init__(self) -> None:
            self.request_count = 0
            self.total_input_tokens = 0

        def score_yes_no(self, prompt: str, *, cache_key: str | None = None) -> float:
            self.request_count += 1
            self.total_input_tokens += 100
            return 0.9 if "High quality" in prompt else 0.2

        def score_rubric(self, prompt: str, choices: Any, *, cache_key: str | None = None) -> dict[str, float]:
            self.request_count += 1
            self.total_input_tokens += 100
            score = 0.9 if "High quality" in prompt else 0.2
            keys = list(choices)
            return {k: (score if i == len(keys) - 1 else (1.0 - score) / max(1, len(keys) - 1)) for i, k in enumerate(keys)}

        def decide(self, prompt: str, questions: Any) -> Any:
            self.request_count += 1
            self.total_input_tokens += 100
            good = "GOOD_TL:" in prompt
            s = 3.5 if good else 1.0
            return {
                "cross_chunk_continuity": {"score": s},
                "english_fluency": {"score": s},
                "dialogue_voice": {"score": s},
                "completeness_subtext": {"score": s},
            }

    records = [
        {
            "bucket": "local_murim",
            "scene_id": "m1",
            "genre": "fantasy_murim",
            "rolling_tail": 3,
            "chunks": [
                {
                    "chunk_index": 0,
                    "source_paragraphs": ["검객이 조용히 검을 뽑았다."],
                    "prev_tail": [],
                    "translations": ["GOOD_TL: The swordsman quietly drew his blade."],
                },
                {
                    "chunk_index": 1,
                    "source_paragraphs": ["차가운 바람이 불었다."],
                    "prev_tail": ["Previous context sentence."],
                    "translations": ["LOW_TL: Wind blew."],
                },
                {
                    "chunk_index": 2,
                    "source_paragraphs": ["그가 앞으로 걸어갔다."],
                    "prev_tail": [],
                    "translations": ["GOOD_TL: 그는 walked forward."],
                },
            ],
        }
    ]

    kept, summary = mod.filter_translated_scenes(records, judge_backend=_FakeJudge(), min_reward=74.0)
    assert summary["total_chunks"] == 3
    assert summary["kept_examples"] == 1
    assert summary["dropped_gates"] == 1
    assert summary["dropped_reward"] == 1
    assert kept[0].example_id == "v9:local_murim:m1:c00"


def test_build_idiom_train_scenes_head_only_and_zero_leak() -> None:
    mod = _load_script("build_v9_general_scenes.py")
    rows = [
        # Non ko->en row should be ignored and not count toward max_head_rows
        {"source_language": "en", "target_language": "ko", "idiom": "break a leg", "sentence": "영어 관용구 문장입니다."},
        # Excluded tail idiom must be skipped
        {"source_language": "ko", "target_language": "en", "idiom": "전차복철", "sentence": "전차복철을 피하려고 노력했다."},
        # Holdout sentence substring must be skipped
        {"source_language": "ko", "target_language": "en", "idiom": "금상첨화", "sentence": "이 문장은 홀드아웃 테스트 문장입니다."},
        # 6 clean head rows
        *[
            {
                "source_language": "ko",
                "target_language": "en",
                "idiom": f"관용{i}",
                "sentence": f"오늘은 정말 좋은 관용 표현 예문 {i}번을 공부합니다.",
            }
            for i in range(6)
        ],
        # Tail row beyond max_head_rows must be strictly excluded
        {
            "source_language": "ko",
            "target_language": "en",
            "idiom": "후반관용",
            "sentence": "이 문장은 절대로 학습에 들어가면 안 되는 꼬리 데이터입니다.",
        },
    ]
    scenes = mod.build_idiom_train_scenes(
        rows,
        holdout_norm={"홀드아웃 테스트 문장"},
        excluded_idioms={"전차복철"},
        max_head_rows=8,
        target_chunks=5,
        chunk_size=6,
        seed=42,
    )
    assert len(scenes) == 1
    assert scenes[0].bucket == "idiom_prose"
    assert scenes[0].genre == "idiomatic_prose"
    assert scenes[0].rolling_tail == 0
    assert len(scenes[0].paragraphs) == 6
    joined = "\n".join(scenes[0].paragraphs)
    assert "전차복철" not in joined
    assert "홀드아웃" not in joined
    assert "꼬리 데이터" not in joined


def test_load_existing_translated_paragraphs(tmp_path: Path) -> None:
    import json

    mod = _load_script("build_v9_general_scenes.py")
    p1 = tmp_path / "prior.jsonl"
    p1.write_text(
        json.dumps(
            {
                "scene_id": "s1",
                "chunks": [
                    {"source_paragraphs": ["  이미   번역된 문단입니다.  ", "두 번째 문단입니다."]},
                ],
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    seen = mod._load_existing_translated_paragraphs([p1, tmp_path / "missing.jsonl"])
    assert seen == {"이미 번역된 문단입니다.", "두 번째 문단입니다."}


def test_filter_translated_scenes_skips_judge_blocked_content() -> None:
    mod = _load_script("filter_v9_sft.py")

    class _BlockingJudge:
        def __init__(self) -> None:
            self.request_count = 0
            self.total_input_tokens = 0

        def decide(self, prompt: str, questions: Any) -> Any:
            self.request_count += 1
            self.total_input_tokens += 100
            if "BLOCK_ME" in prompt:
                raise RuntimeError("Error code: 400 - {'code': 'prohibited_content', 'message': 'Input blocked'}")
            return {
                "cross_chunk_continuity": {"score": 3.5},
                "english_fluency": {"score": 3.5},
                "dialogue_voice": {"score": 3.5},
                "completeness_subtext": {"score": 3.5},
            }

    records = [
        {
            "bucket": "ko_1930_novel",
            "scene_id": "n1",
            "genre": "classic_korean_fiction",
            "rolling_tail": 3,
            "chunks": [
                {
                    "chunk_index": 0,
                    "source_paragraphs": ["검객이 조용히 문을 열었다."],
                    "prev_tail": [],
                    "translations": ["BLOCK_ME translation text."],
                },
                {
                    "chunk_index": 1,
                    "source_paragraphs": ["차가운 바람이 불었다."],
                    "prev_tail": [],
                    "translations": ["The cold wind blew quietly."],
                },
            ],
        }
    ]
    kept, summary = mod.filter_translated_scenes(records, judge_backend=_BlockingJudge(), min_reward=74.0)
    assert summary["total_chunks"] == 2
    assert summary["kept_examples"] == 1
    assert summary["dropped_gates"] == 1
    assert summary["gate_violations"]["judge_blocked_content"] == 1
    assert kept[0].example_id == "v9:ko_1930_novel:n1:c01"


def test_score_rollout_standard_rubric_and_validation() -> None:
    from webnovel_tl import ChunkContext, SourceLang, score_rollout

    class _StdJudge:
        def decide(self, prompt: str, questions: Any) -> Any:
            assert "idiom_fidelity" in questions
            assert "cross_chunk_continuity" not in questions
            return {
                "idiom_fidelity": {"score": 3.0},       # 4.0 / 5 -> 0.75
                "english_fluency": {"score": 3.0},      # 4.0 / 5 -> 0.75
                "dialogue_voice": {"score": 2.0},       # 3.0 / 5 -> 0.50
                "pronoun_tense_ok": {"noul": 0.9},
                "no_omission_hallucination": {"noul": 0.8},
            }

    ctx = ChunkContext(
        case_id="std_test",
        chunk_index=0,
        source_paragraphs=("검객이 조용히 검을 뽑았다.",),
        prev_tail=(),
        glossary=(),
        source_lang=SourceLang.KO,
        genre="drama_dialogue",
    )
    bd = score_rollout(
        ctx,
        ["The swordsman quietly drew his blade."],
        backend=_StdJudge(),
        rubric_mode="standard",
    )
    # 100 * (0.30*0.75 + 0.30*0.75 + 0.20*0.50 + 0.10*0.9 + 0.10*0.8) = 72.0
    assert bd.rubric_score == 72.0
    assert bd.total_reward == 72.0
    assert bd.continuity_score is None
    assert bd.completeness_score == 4.0

    with pytest.raises(ValueError, match="rubric_mode"):
        score_rollout(ctx, ["Text."], backend=_StdJudge(), rubric_mode="bogus")


def test_filter_translated_scenes_routes_tail_zero_to_standard() -> None:
    mod = _load_script("filter_v9_sft.py")
    seen_modes: list[str] = []

    class _RoutingJudge:
        def __init__(self) -> None:
            self.request_count = 0
            self.total_input_tokens = 0

        def decide(self, prompt: str, questions: Any) -> Any:
            self.request_count += 1
            self.total_input_tokens += 100
            if "idiom_fidelity" in questions:
                seen_modes.append("standard")
                return {
                    "idiom_fidelity": {"score": 3.0},
                    "english_fluency": {"score": 3.0},
                    "dialogue_voice": {"score": 2.0},
                    "pronoun_tense_ok": {"noul": 0.9},
                    "no_omission_hallucination": {"noul": 0.8},
                }  # 72.0
            seen_modes.append("continuity")
            return {
                "cross_chunk_continuity": {"score": 3.0},
                "english_fluency": {"score": 3.0},
                "dialogue_voice": {"score": 3.0},
                "completeness_subtext": {"score": 3.0},
            }  # 75.0

    records = [
        {
            "bucket": "aihub_drama",
            "scene_id": "d1",
            "genre": "drama_dialogue",
            "rolling_tail": 0,
            "chunks": [
                {
                    "chunk_index": 0,
                    "source_paragraphs": ["오늘 날씨가 참 좋습니다."],
                    "prev_tail": [],
                    "translations": ["The weather is really nice today."],
                }
            ],
        },
        {
            "bucket": "ko_1930_novel",
            "scene_id": "n1",
            "genre": "classic_korean_fiction",
            "rolling_tail": 3,
            "chunks": [
                {
                    "chunk_index": 0,
                    "source_paragraphs": ["차가운 바람이 불었다."],
                    "prev_tail": [],
                    "translations": ["A cold wind blew."],
                }
            ],
        },
    ]
    kept, summary = mod.filter_translated_scenes(
        records,
        judge_backend=_RoutingJudge(),
        min_reward=74.0,
        min_reward_standard=70.0,
        max_workers=2,
    )
    assert sorted(seen_modes) == ["continuity", "standard"]
    assert summary["kept_examples"] == 2
    assert summary["by_bucket"]["aihub_drama"]["rubric_mode"] == "standard"
    assert summary["by_bucket"]["aihub_drama"]["min_reward"] == 70.0
    assert summary["by_bucket"]["ko_1930_novel"]["rubric_mode"] == "continuity"
    assert summary["by_bucket"]["ko_1930_novel"]["min_reward"] == 74.0
    assert len(kept) == 2


@pytest.mark.parametrize(
    ("raw_fidelity", "raw_fluency", "no_omit", "expected_reward", "expected_fidelity", "expected_fluency"),
    [
        (4.0, 4.0, 1.0, 100.0, 5.0, 5.0),
        (3.0, 2.0, 0.8, 67.5, 4.0, 3.0),
        (2.8, 3.2, 0.9, 78.5, 3.8, 4.2),
        (0.0, 0.0, 0.0, 0.0, 1.0, 1.0),
    ],
)
def test_score_rollout_general_prose_rubric_math(
    raw_fidelity: float,
    raw_fluency: float,
    no_omit: float,
    expected_reward: float,
    expected_fidelity: float,
    expected_fluency: float,
) -> None:
    from webnovel_tl import ChunkContext, SourceLang, score_rollout
    from webnovel_tl.judge import (
        CONTINUITY_RUBRIC_QUESTIONS,
        GENERAL_PROSE_RUBRIC_QUESTIONS,
        RUBRIC_QUESTIONS,
    )

    # Confirm benchmark rubric keys remain untouched
    assert set(RUBRIC_QUESTIONS) == {
        "idiom_fidelity",
        "english_fluency",
        "dialogue_voice",
        "pronoun_tense_ok",
        "no_omission_hallucination",
    }
    assert set(CONTINUITY_RUBRIC_QUESTIONS) == {
        "cross_chunk_continuity",
        "english_fluency",
        "dialogue_voice",
        "completeness_subtext",
    }
    assert set(GENERAL_PROSE_RUBRIC_QUESTIONS) == {
        "meaning_idiom_fidelity",
        "natural_english_fluency",
        "completeness_no_hallucination",
    }

    class _GeneralJudge:
        def decide(self, prompt: str, questions: Any) -> Any:
            assert set(questions) == set(GENERAL_PROSE_RUBRIC_QUESTIONS)
            return {
                "meaning_idiom_fidelity": {"score": raw_fidelity},
                "natural_english_fluency": {"score": raw_fluency},
                "completeness_no_hallucination": {"noul": no_omit},
            }

    ctx = ChunkContext(
        case_id="gp_test",
        chunk_index=0,
        source_paragraphs=("속시원한 이별을 택했다.",),
        prev_tail=(),
        glossary=(),
        source_lang=SourceLang.KO,
        genre="idiomatic_prose",
    )
    bd = score_rollout(
        ctx,
        ["She chose a cathartic farewell."],
        backend=_GeneralJudge(),
        rubric_mode="general_prose",
    )
    assert bd.rubric_score == expected_reward
    assert bd.total_reward == expected_reward
    assert bd.completeness_score == expected_fidelity
    assert bd.fluency_score == expected_fluency
    assert bd.voice_score is None
    assert bd.continuity_score is None

    with pytest.raises(ValueError, match="general_prose"):
        score_rollout(ctx, ["Text."], backend=_GeneralJudge(), rubric_mode="invalid_mode")


def test_filter_translated_scenes_bucket_overrides_and_min_fidelity() -> None:
    mod = _load_script("filter_v9_sft.py")

    assert mod.parse_bucket_rubrics(["idiom_prose=general_prose", "ko_1930_novel=continuity"]) == {
        "idiom_prose": "general_prose",
        "ko_1930_novel": "continuity",
    }
    assert mod.parse_bucket_floats(["idiom_prose=75.0", "ko_1930_novel=71.0"], flag_name="--bucket-min-reward") == {
        "idiom_prose": 75.0,
        "ko_1930_novel": 71.0,
    }
    with pytest.raises(ValueError, match="bucket-rubric"):
        mod.parse_bucket_rubrics(["idiom_prose=unknown_mode"])
    with pytest.raises(ValueError, match="bucket-min-reward"):
        mod.parse_bucket_floats(["idiom_prose=not_a_float"], flag_name="--bucket-min-reward")

    seen_rubrics: list[str] = []

    class _OverrideJudge:
        def __init__(self) -> None:
            self.request_count = 0
            self.total_input_tokens = 0

        def decide(self, prompt: str, questions: Any) -> Any:
            self.request_count += 1
            self.total_input_tokens += 100
            if "meaning_idiom_fidelity" in questions:
                seen_rubrics.append("general_prose")
                if "LOW_FIDELITY" in prompt:
                    # fidelity=3.5 (< 3.75 min_fidelity), fluency=5.0, no_omit=1.0 -> 0.4*0.625 + 0.35*1.0 + 0.25*1.0 = 85.0 (>= 75.0!)
                    return {
                        "meaning_idiom_fidelity": {"score": 2.5},
                        "natural_english_fluency": {"score": 4.0},
                        "completeness_no_hallucination": {"noul": 1.0},
                    }
                # fidelity=4.0 (>= 3.75), fluency=4.0, no_omit=1.0 -> 0.4*0.75 + 0.35*0.75 + 0.25*1.0 = 81.25
                return {
                    "meaning_idiom_fidelity": {"score": 3.0},
                    "natural_english_fluency": {"score": 3.0},
                    "completeness_no_hallucination": {"noul": 1.0},
                }
            seen_rubrics.append("continuity")
            # 72.5 -> kept under ko_1930_novel override 71.0, would be dropped under default 74.0
            return {
                "cross_chunk_continuity": {"score": 2.9},
                "english_fluency": {"score": 2.9},
                "dialogue_voice": {"score": 2.9},
                "completeness_subtext": {"score": 2.9},
            }

    records = [
        {
            "bucket": "idiom_prose",
            "scene_id": "id1",
            "genre": "idiomatic_prose",
            "rolling_tail": 0,
            "chunks": [
                {
                    "chunk_index": 0,
                    "source_paragraphs": ["속시원한 이별을 택했다."],
                    "prev_tail": [],
                    "translations": ["GOOD: She chose a cathartic farewell."],
                },
                {
                    "chunk_index": 1,
                    "source_paragraphs": ["식은 죽 먹기였다."],
                    "prev_tail": [],
                    "translations": ["LOW_FIDELITY: It was a very easy dinner."],
                },
            ],
        },
        {
            "bucket": "ko_1930_novel",
            "scene_id": "n1",
            "genre": "classic_korean_fiction",
            "rolling_tail": 3,
            "chunks": [
                {
                    "chunk_index": 0,
                    "source_paragraphs": ["차가운 바람이 골목을 스쳤다."],
                    "prev_tail": [],
                    "translations": ["A cold wind brushed through the alley."],
                }
            ],
        },
    ]

    kept, summary = mod.filter_translated_scenes(
        records,
        judge_backend=_OverrideJudge(),
        min_reward=74.0,
        bucket_rubrics={"idiom_prose": "general_prose"},
        bucket_min_rewards={"idiom_prose": 75.0, "ko_1930_novel": 71.0},
        bucket_min_fidelity={"idiom_prose": 3.75},
    )
    assert seen_rubrics.count("general_prose") == 2
    assert seen_rubrics.count("continuity") == 1
    assert summary["kept_examples"] == 2
    assert summary["dropped_reward"] == 1
    assert summary["fidelity_drops"] == 1
    assert summary["gate_violations"]["below_min_fidelity"] == 1
    assert summary["by_bucket"]["idiom_prose"]["rubric_mode"] == "general_prose"
    assert summary["by_bucket"]["idiom_prose"]["min_reward"] == 75.0
    assert summary["by_bucket"]["idiom_prose"]["min_fidelity"] == 3.75
    assert summary["by_bucket"]["idiom_prose"]["fidelity_drops"] == 1
    assert summary["by_bucket"]["ko_1930_novel"]["kept"] == 1
    assert [ex.example_id for ex in kept] == ["v9:idiom_prose:id1:c00", "v9:ko_1930_novel:n1:c00"]


def test_filter_v9_sft_scores_jsonl_cache_enables_zero_cost_offline_rethreshold(tmp_path: Path) -> None:
    import json

    mod = _load_script("filter_v9_sft.py")

    class _CountingJudge:
        def __init__(self) -> None:
            self.request_count = 0
            self.total_input_tokens = 0

        def decide(self, prompt: str, questions: Any) -> Any:
            self.request_count += 1
            self.total_input_tokens += 150
            if "HIGH_SCORE" in prompt:
                return {
                    "meaning_idiom_fidelity": {"score": 3.5},
                    "natural_english_fluency": {"score": 3.5},
                    "completeness_no_hallucination": {"noul": 1.0},
                }  # 90.62
            return {
                "meaning_idiom_fidelity": {"score": 2.5},
                "natural_english_fluency": {"score": 3.0},
                "completeness_no_hallucination": {"noul": 0.8},
            }  # 71.25

    records = [
        {
            "bucket": "idiom_prose",
            "scene_id": "id_cache_1",
            "genre": "idiomatic_prose",
            "rolling_tail": 0,
            "chunks": [
                {
                    "chunk_index": 0,
                    "source_paragraphs": ["눈 깜짝할 사이에 끝났다."],
                    "prev_tail": [],
                    "translations": ["HIGH_SCORE: It was over in the blink of an eye."],
                },
                {
                    "chunk_index": 1,
                    "source_paragraphs": ["발 없는 말이 천 리 간다."],
                    "prev_tail": [],
                    "translations": ["MID_SCORE: Rumors travel far and wide."],
                },
            ],
        }
    ]

    scores_path = tmp_path / "scores_cache.jsonl"
    judge1 = _CountingJudge()
    kept1, sum1 = mod.filter_translated_scenes(
        records,
        judge_backend=judge1,
        min_reward=70.0,
        bucket_rubrics={"idiom_prose": "general_prose"},
        scores_jsonl=scores_path,
    )
    assert judge1.request_count == 2
    assert sum1["cache_hits"] == 0
    assert sum1["kept_examples"] == 2
    assert scores_path.is_file()

    # Sidecar cache must never persist raw passage text
    cache_text = scores_path.read_text(encoding="utf-8")
    assert "눈 깜짝할 사이에" not in cache_text
    assert "blink of an eye" not in cache_text
    assert "translations_sha256" in cache_text

    # Pass 2: tighter threshold via filter_translated_scenes with judge_backend=None -> 0 judge calls
    kept2, sum2 = mod.filter_translated_scenes(
        records,
        judge_backend=None,
        min_reward=80.0,
        bucket_rubrics={"idiom_prose": "general_prose"},
        scores_jsonl=scores_path,
    )
    assert sum2["cache_hits"] == 2
    assert sum2["judge_requests"] == 0
    assert sum2["est_judge_cost_usd"] == 0.0
    assert sum2["kept_examples"] == 1
    assert sum2["dropped_reward"] == 1
    assert kept2[0].example_id == "v9:idiom_prose:id_cache_1:c00"

    # Pass 3: full CLI main() offline re-thresholding with missing .env succeeds at $0
    in_path = tmp_path / "in.jsonl"
    out_path = tmp_path / "out.jsonl"
    sum_path = tmp_path / "summary.json"
    in_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8")

    rc = mod.main(
        [
            "--input-jsonl",
            str(in_path),
            "--output-jsonl",
            str(out_path),
            "--summary-json",
            str(sum_path),
            "--min-reward",
            "80.0",
            "--bucket-rubric",
            "idiom_prose=general_prose",
            "--bucket-min-fidelity",
            "idiom_prose=4.0",
            "--scores-jsonl",
            str(scores_path),
            "--env-file",
            str(tmp_path / "nonexistent.env"),
        ]
    )
    assert rc == 0
    cli_sum = json.loads(sum_path.read_text(encoding="utf-8"))
    assert cli_sum["cache_hits"] == 2
    assert cli_sum["judge_requests"] == 0
    assert cli_sum["kept_examples"] == 1


@pytest.mark.parametrize(
    ("specs", "bucket", "default_model", "default_thinking", "expected"),
    [
        (
            ["idiom_prose=google-ai-ultra/gemini-4-neon:low"],
            "idiom_prose",
            "google-ai-ultra/gemini-helium",
            "medium",
            ("google-ai-ultra/gemini-4-neon", "low"),
        ),
        (
            ["idiom_prose=google-ai-ultra/gemini-4-neon:low"],
            "aihub_drama",
            "google-ai-ultra/gemini-helium",
            "medium",
            ("google-ai-ultra/gemini-helium", "medium"),
        ),
        (
            ["idiom_prose=google-ai-ultra/gemini-4-neon"],
            "idiom_prose",
            "google-ai-ultra/gemini-helium",
            "medium",
            ("google-ai-ultra/gemini-4-neon", "medium"),
        ),
        (
            [],
            "ko_1930_novel",
            "google-ai-ultra/gemini-helium",
            "medium",
            ("google-ai-ultra/gemini-helium", "medium"),
        ),
    ],
)
def test_pi_runner_bucket_model_routing_and_filtering(
    specs: list[str],
    bucket: str,
    default_model: str,
    default_thinking: str,
    expected: tuple[str, str],
) -> None:
    mod = _load_script("run_pi_v9_translate.py")
    overrides = mod.parse_bucket_model_overrides(specs)
    assert mod.resolve_scene_model(bucket, default_model, default_thinking, overrides) == expected


@pytest.mark.parametrize(
    "bad_spec",
    [
        "idiom_prose",
        "=google-ai-ultra/gemini-4-neon",
        "idiom_prose=",
        "idiom_prose=:low",
        "idiom_prose=google-ai-ultra/gemini-4-neon:",
    ],
)
def test_pi_runner_bucket_model_invalid_specs(bad_spec: str) -> None:
    mod = _load_script("run_pi_v9_translate.py")
    with pytest.raises(ValueError, match="bucket-model"):
        mod.parse_bucket_model_overrides([bad_spec])


def test_pi_runner_buckets_filter_and_privacy_invariants(monkeypatch: pytest.MonkeyPatch) -> None:
    mod = _load_script("run_pi_v9_translate.py")
    scenes = [
        {"bucket": "idiom_prose", "scene_id": "i1"},
        {"bucket": "aihub_drama", "scene_id": "d1"},
        {"bucket": "ted_narrative", "scene_id": "t1"},
    ]
    assert [s["scene_id"] for s in mod.filter_scenes_by_buckets(scenes, None)] == ["i1", "d1", "t1"]
    assert [s["scene_id"] for s in mod.filter_scenes_by_buckets(scenes, "idiom_prose")] == ["i1"]
    assert [s["scene_id"] for s in mod.filter_scenes_by_buckets(scenes, "idiom_prose, ted_narrative")] == [
        "i1",
        "t1",
    ]

    # Verify API keys are always stripped and google.genai is never imported
    monkeypatch.setenv("GEMINI_API_KEY", "secret1")
    monkeypatch.setenv("GOOGLE_API_KEY", "secret2")
    monkeypatch.setenv("GENAI_API_KEY", "secret3")
    cleaned = mod._clean_subprocess_env()
    for k in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GENAI_API_KEY"):
        assert k not in cleaned
    src = (_SCRIPTS_DIR / "run_pi_v9_translate.py").read_text(encoding="utf-8")
    assert "google.genai" not in src
    assert "from google import" not in src

