"""Tests for v7-ProvingGround dataset builders, cleaners, holdouts, and distillation."""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path
from typing import Any, Mapping

from webnovel_tl.dataset import assert_no_eval_leakage, assert_valid_sft_example

_ROOT = Path(__file__).resolve().parents[1]


def _load_script(name: str) -> Any:
    import sys

    path = _ROOT / "scripts" / name
    mod_name = name.removesuffix(".py")
    spec = importlib.util.spec_from_file_location(mod_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_clean_korean_line_filters_dirty_and_chat_slang() -> None:
    src = (_ROOT / "scripts" / "build_v7_proving_ground.py").read_text(encoding="utf-8")
    ast.parse(src)
    mod = _load_script("build_v7_proving_ground.py")

    assert mod.clean_korean_line("https://example.com 여기를 보세요") is None
    assert mod.clean_korean_line("<br>안녕하세요 여러분") is None
    assert mod.clean_korean_line("(박수) 여러분 감사합니다.") is None
    assert mod.clean_korean_line("***") is None
    assert mod.clean_korean_line("## 제1장 시작", strip_markdown=False) is None
    assert (
        mod.clean_korean_line("## **제1장** 첫 문장입니다.", strip_markdown=True, min_chars=5)
        == "제1장 첫 문장입니다."
    )
    assert mod.clean_korean_line("오늘 날씨 정말 좋네요 ㅋㅋㅋ", reject_chat_slang=True) is None
    assert mod.clean_korean_line("반갑습니다~ 오늘 뭐하세요?", reject_chat_slang=True) is None
    assert (
        mod.clean_korean_line("오늘 날씨가 참 맑고 선선하네요.", reject_chat_slang=True)
        == "오늘 날씨가 참 맑고 선선하네요."
    )


def test_build_v7_bucket_builders_and_holdout_exclusion() -> None:
    mod = _load_script("build_v7_proving_ground.py")
    holdout = ["절대로 학습에 들어가면 안 되는 문장입니다."]

    # 1. AIHub drama (only source=71382, deduped, holdout excluded, 6-line scenes)
    aihub_rows = [
        {"source": 71265, "ko": "이것은 일상 대화지만 다른 소스 번호라 제외됩니다."},
        {"source": 71382, "ko": holdout[0]},
        *[
            {"source": 71382, "ko": f"드라마 대사 {i}번입니다. 지금 바로 회의실로 와 주세요."}
            for i in range(8)
        ],
        {"source": 71382, "ko": "드라마 대사 0번입니다. 지금 바로 회의실로 와 주세요."},  # dup
    ]
    drama_scenes = mod.build_aihub_drama_scenes(
        aihub_rows, holdout_texts=holdout, target_chunks=5, chunk_size=6, seed=1
    )
    assert len(drama_scenes) == 1
    assert drama_scenes[0].rolling_tail == 0
    assert len(drama_scenes[0].paragraphs) == 6
    assert all(holdout[0] not in p for p in drama_scenes[0].paragraphs)

    # 2. TED narrative splits cleanly when dirty/leaked line interrupts run
    ted_rows = [
        {"korean": f"첫 번째 연설의 {i}번째 자연스러운 한국어 문장입니다."} for i in range(14)
    ] + [{"korean": holdout[0]}] + [
        {"korean": f"두 번째 연설의 {i}번째 문장인데 길고 자세하게 이어집니다."} for i in range(16)
    ]
    ted_scenes = mod.build_ted_narrative_scenes(
        ted_rows, holdout_texts=holdout, target_chunks=10, chunk_size=4, paras_per_scene=6
    )
    assert ted_scenes
    assert all(sc.rolling_tail == 3 for sc in ted_scenes)
    assert all(holdout[0] not in p for sc in ted_scenes for p in sc.paragraphs)

    # 3. Bryan KO-only round-robin with markdown cleaning
    bryan_by_tag = [
        (
            "nykh",
            [
                {
                    "id": "s1",
                    "ko": (
                        "### 프롤로그\n\n"
                        "그는 비 내리는 서울의 골목길을 조용히 걸어 내려갔다.\n\n"
                        "***\n\n"
                        f"{holdout[0]}\n\n"
                        "가로등 불빛이 젖은 아스팔트 위에 길게 번져 나갔다.\n\n"
                        "발걸음 소리가 텅 빈 거리에 나지막이 울려 퍼졌다."
                    ),
                }
            ],
        ),
        (
            "buoys",
            [
                {
                    "id": "b1",
                    "ko": (
                        "짙은 해무가 부표 주변을 천천히 감싸 안기 시작했다.\n\n"
                        "멀리서 뱃고동 소리가 낮게 울리며 새벽을 깨웠다."
                    ),
                }
            ],
        ),
    ]
    bryan_scenes = mod.build_bryan_clean_scenes(
        bryan_by_tag, holdout_texts=holdout, target_chunks=4, chunk_size=6
    )
    assert len(bryan_scenes) == 2
    assert all(holdout[0] not in p for sc in bryan_scenes for p in sc.paragraphs)

    # 4. Multi-session dialogue filters slang and prefers clean turns
    ms_rows = [
        {
            "session1": str(
                [
                    "안녕하세요 20대입니다",
                    "반갑습니다 30대입니다",
                    "직업이 뭐예요",
                    "요즘 공원에서 산책하는 시간이 참 좋아졌습니다.",
                    "저도 저녁 먹고 가볍게 걷는 편을 선호합니다.",
                ]
            ),
            "session2": str(
                [
                    "이틀 만에 다시 연락드리게 되어 정말 반갑습니다.",
                    "그러게요. 지난주에 말씀하신 전시회는 잘 다녀오셨나요?",
                    "네, 생각보다 사람이 적어서 작품을 차분하게 감상했습니다.",
                    "다행이네요. 저도 이번 주말에는 미술관에 들러볼까 합니다.",
                    "오전 일찍 가시면 대기 없이 바로 입장하실 수 있을 거예요.",
                    "좋은 정보 감사합니다. 일찍 서둘러서 출발해 보겠습니다.",
                ]
            ),
        }
    ]
    ms_scenes = mod.build_multisession_dialogue_scenes(
        ms_rows, holdout_texts=holdout, target_chunks=2, chunk_size=6
    )
    assert len(ms_scenes) == 1
    assert ms_scenes[0].rolling_tail == 3
    assert len(ms_scenes[0].paragraphs) == 6

    interleaved = mod.interleave_scenes_by_bucket(
        [*drama_scenes, *ted_scenes, *bryan_scenes, *ms_scenes]
    )
    buckets_first4 = [sc.bucket for sc in interleaved[:4]]
    assert set(buckets_first4) == {
        "aihub_drama",
        "ted_narrative",
        "bryan_fiction",
        "multisession_dialogue",
    }


def test_distill_scene_to_sft_enforces_gates_and_thresholds() -> None:
    mod = _load_script("build_v7_proving_ground.py")
    scene = mod.SourceScene(
        bucket="ted_narrative",
        scene_id="ted_00001",
        genre="spoken_narrative",
        rolling_tail=2,
        paragraphs=(
            "오늘 밤 도시에는 조용한 비가 내리고 있었습니다.",
            "창밖으로 젖은 가로등 불빛이 희미하게 번졌습니다.",
            "그는 오래된 노트를 펼치고 첫 문장을 적기 시작했습니다.",
            "종이 위로 잉크가 천천히 스며들며 밤이 깊어갔습니다.",
        ),
        max_chunk_paragraphs=2,
    )

    class _FakeTL:
        def complete(self, system_prompt: str, user_prompt: str) -> str:
            if "도시에는" in user_prompt:
                return (
                    "[1] Quiet rain was falling over the city tonight.\n"
                    "[2] Wet streetlight glow blurred faintly beyond the window."
                )
            return (
                "[1] He opened the old notebook and began writing the first line.\n"
                "[2] Ink soaked slowly into the paper as the night deepened."
            )

    class _FakeJudge:
        def decide(self, input_text: str, questions: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
            # Chunk 0 passes high; Chunk 1 falls below min_reward_prose=68.0
            score = 1.5 if "He opened the old notebook" in input_text else 3.2
            return {k: {"type": "score", "score": score} for k in questions}

    kept, stats = mod.distill_scene_to_sft(
        scene,
        tl_backend=_FakeTL(),
        judge_backend=_FakeJudge(),
        min_reward_drama=62.0,
        min_reward_prose=68.0,
    )
    assert stats["total_chunks"] == 2
    assert stats["kept"] == 1
    assert stats["dropped_reward"] == 1
    assert len(kept) == 1
    ex = kept[0]
    assert ex.reasoning == ""
    assert_valid_sft_example(ex)
    assert_no_eval_leakage(kept, ["전혀 관련 없는 평가 문장입니다."])


def test_load_all_holdout_texts_collects_benchmarks() -> None:
    mod = _load_script("build_v7_proving_ground.py")
    texts = mod.load_all_holdout_texts(_ROOT)
    assert len(texts) >= 24


def test_train_qlora_local_only_and_split_flags(tmp_path: Path) -> None:
    from webnovel_tl.dataset import SFTExample, dump_sft_jsonl

    trainer_mod = _load_script("train_qlora_colab.py")
    parser = trainer_mod._build_arg_parser()
    parsed = parser.parse_args(
        [
            "--hf-mix",
            "local_only",
            "--thinking-mode",
            "off",
            "--local-sft",
            "clean.jsonl",
            "--eval-ratio",
            "0.03",
            "--save-steps",
            "100",
            "--skip-post-eval",
        ]
    )
    assert parsed.hf_mix == "local_only"
    assert parsed.eval_ratio == 0.03
    assert parsed.save_steps == 100
    assert parsed.skip_post_eval is True

    sft_path = tmp_path / "local.jsonl"
    sample_ex = SFTExample(
        example_id="v7:test:c00",
        source="v7_test",
        system_prompt="You are a translator.",
        user_prompt="Translate:\n[1] 안녕하세요 반갑습니다.",
        assistant_response="[1] Hello, nice to meet you.",
        paragraph_count=1,
        active_glossary_count=0,
    )
    sft_path.write_text(dump_sft_jsonl([sample_ex]), encoding="utf-8")
    loaded, label = trainer_mod._load_local_only_examples(str(sft_path))
    assert len(loaded) == 1
    assert label == "local_only:local.jsonl"

    samples = [{"input_ids": [i], "attention_mask": [1], "labels": [i]} for i in range(100)]
    tr, va = trainer_mod._split_train_eval_samples(samples, 0.03, seed=42)
    assert len(tr) == 97
    assert len(va) == 3
    tr_full, va_empty = trainer_mod._split_train_eval_samples(samples, 0.0, seed=42)
    assert len(tr_full) == 100 and va_empty == []


