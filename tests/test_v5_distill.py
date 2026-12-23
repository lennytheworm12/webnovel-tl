"""Tests for v5 teacher distillation, RL filtering, and literary_continuity_v5 loaders."""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path
from typing import Any, Mapping

import pytest

from webnovel_tl.dataset import assert_valid_sft_example
from webnovel_tl.ir import GlossaryEntry

_ROOT = Path(__file__).resolve().parents[1]


def _load_script(name: str) -> Any:
    path = _ROOT / "scripts" / name
    spec = importlib.util.spec_from_file_location(name.removesuffix(".py"), path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _FakeColumnDataset:
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self._rows = rows

    def select_columns(self, cols: list[str]) -> _FakeColumnDataset:
        return _FakeColumnDataset([{k: r.get(k) for k in cols} for r in self._rows])

    def __iter__(self):
        return iter(self._rows)


def test_distill_v5_script_syntax_and_collect_balanced_scenes() -> None:
    src = (_ROOT / "scripts" / "distill_v5_teacher.py").read_text(encoding="utf-8")
    ast.parse(src)
    mod = _load_script("distill_v5_teacher.py")

    holdout_line = "반드시 제외되어야 하는 평가 문장입니다."
    holdout_norm = {holdout_line}
    rows_by_tag = [
        (
            "high_water_mark",
            [
                {"id": "short_only", "ko": "짧은 한 줄."},
                {"id": "leaked", "ko": f"{holdout_line}\n\n두 번째 문단입니다."},
                {
                    "id": "hwm_1",
                    "ko": "첫 번째 문단입니다. 빗소리가 들렸습니다.\n\n두 번째 문단입니다. 등불이 흔들렸습니다.",
                },
            ],
        ),
        (
            "buoys",
            [
                {
                    "id": "buoy_1",
                    "ko": "바다 위 부표가 흔들렸습니다.\n\n파도가 뱃전을 두드렸습니다.",
                },
                {
                    "id": "buoy_2",
                    "ko": "안개가 수면 위로 짙게 깔렸습니다.\n\n등대 불빛이 희미하게 비쳤습니다.",
                },
            ],
        ),
    ]
    selected = mod.collect_balanced_scenes(rows_by_tag, holdout_norm=holdout_norm, max_chunks=2)
    assert [(t, sid) for t, sid, _ in selected] == [
        ("high_water_mark", "hwm_1"),
        ("buoys", "buoy_1"),
    ]


def test_distill_and_filter_scene_enforces_gates_reward_and_rolling_tail() -> None:
    mod = _load_script("distill_v5_teacher.py")

    seen_tl_prompts: list[str] = []

    class _FakeTranslator:
        def complete(self, system_prompt: str, user_prompt: str) -> str:
            seen_tl_prompts.append(user_prompt)
            if "첫째" in user_prompt:
                return (
                    "[1] Yujin opened the heavy iron door calmly.\n"
                    "[2] Rain fell across the stone courtyard.\n"
                    "[3] A cold wind swept past the hearth."
                )
            if "넷째" in user_prompt:
                # Drops glossary '유진 -> Yujin' -> fails hard gate (3 lines for 3 inputs)
                return (
                    "[1] Eugene sat down quietly inside.\n"
                    "[2] Night grew deeper.\n"
                    "[3] Yujin stood by the gate quietly."
                )
            # Passes hard gates (1 line for 1 input) but low continuity reward -> dropped by min_reward
            return "[1] Shadows lengthened across the cold courtyard."

    class _FakeJudge:
        def decide(self, input_text: str, questions: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
            assert "cross_chunk_continuity" in questions
            if "heavy iron door" in input_text:
                return {
                    "cross_chunk_continuity": {"type": "score", "score": 3.5},
                    "english_fluency": {"type": "score", "score": 3.5},
                    "dialogue_voice": {"type": "score", "score": 3.0},
                    "completeness_subtext": {"type": "score", "score": 3.5},
                }
            return {
                "cross_chunk_continuity": {"type": "score", "score": 1.0},
                "english_fluency": {"type": "score", "score": 2.0},
                "dialogue_voice": {"type": "score", "score": 2.0},
                "completeness_subtext": {"type": "score", "score": 2.0},
            }

    ko_paras = [
        "첫째 문단에서 유진은 문을 열었습니다.",
        "둘째 문단에서 마당에 비가 내렸습니다.",
        "셋째 문단에서 찬 바람이 화덕을 스쳤습니다.",
        "넷째 문단에서 유진은 자리에 앉았습니다.",
        "다섯째 문단에서 밤이 깊어졌습니다.",
        "여섯째 문단에서 유진은 대문 곁에 섰습니다.",
        "일곱째 문단에서 그림자가 길게 졌습니디.",
    ]
    exs, stats = mod.distill_and_filter_scene(
        "scene_a",
        "nykh",
        ko_paras,
        tl_backend=_FakeTranslator(),
        judge_backend=_FakeJudge(),
        min_reward=80.0,
        max_chunk_chars=1000,
        max_chunk_paragraphs=3,
        rolling_tail_paragraphs=2,
        glossary=(GlossaryEntry(source="유진", target="Yujin", category="character", notes="Male"),),
    )
    assert stats["total_chunks"] == 3
    assert stats["kept"] == 1
    assert stats["dropped_gates"] == 1
    assert stats["dropped_reward"] == 1
    assert "glossary_miss:유진->Yujin" in stats["gate_violations"]
    assert len(exs) == 1
    assert_valid_sft_example(exs[0])
    assert "Recent Translated Context" in seen_tl_prompts[1]
    assert "A cold wind swept past the hearth." in seen_tl_prompts[1]


def test_literary_continuity_v5_loader_uses_creatively_and_skips_tail() -> None:
    mod = _load_script("train_qlora_colab.py")

    fake_bryan = {
        ds_name: [
            {
                "id": f"{tag}_01",
                "ko": f"{tag} 첫 번째 깨끗한 문단입니다.\n\n검기가 어둠을 가르고 날아갔습니다.",
                "en": f"First clean paragraph of {tag}.\n\nSword aura sliced through the dark.",
            }
        ]
        for ds_name, tag in mod.BRYAN_V4_DATASETS
    }

    idiom_rows: list[dict[str, Any]] = []
    # First 5000 Korean->English rows (head): only translate_creatively must be kept
    for i in range(5000):
        idiom_rows.append(
            {
                "source_language": "Korean",
                "target_language": "English",
                "sentence": f"그녀는 마침내 뜻을 {i}번이나 굽히지 않았습니다.",
                "translate_author": f"Archaic didst hath phrase {i}.",
                "translate_creatively": f"Modern fluent idiom rendering {i}.",
            }
        )
    # Tail rows (>5000) reserved for ood_idiom_holdout must NEVER enter training
    for j in range(10):
        idiom_rows.append(
            {
                "source_language": "Korean",
                "target_language": "English",
                "sentence": f"꼬리 평가용 홀드아웃 문장 {j}번입니다.",
                "translate_author": f"Tail archaic {j}.",
                "translate_creatively": f"Tail creative holdout {j}.",
            }
        )

    aihub_rows = [
        {
            "ko": f"오늘 밤 성문 앞에서 {i}번 대원이 대기할 것입니다.",
            "en": f"Tonight squad member {i} will wait at the gate.",
            "source": 71382,
        }
        for i in range(220)
    ]

    def fake_load(ds_name: str, split: str = "train") -> Any:
        if ds_name in fake_bryan:
            return fake_bryan[ds_name]
        if ds_name == "kenantang/IdiomTranslate30":
            return _FakeColumnDataset(idiom_rows)
        if ds_name == "traintogpb/aihub-koen-translation-integrated-small-100k":
            return _FakeColumnDataset(aihub_rows)
        raise AssertionError(ds_name)

    examples, stats = mod._load_literary_continuity_v5_examples(
        load_dataset_fn=fake_load,
        holdout_norm=set(),
        domain_glossary=[GlossaryEntry(source="검기", target="sword aura")],
        idiom_chunks_limit=60,
        broadcast_chunks_limit=60,
    )
    assert len(examples) >= 100
    joined = "\n".join(ex.user_prompt + "\n" + ex.assistant_response for ex in examples)
    assert "Modern fluent idiom rendering" in joined
    assert "Archaic didst hath" not in joined
    assert "꼬리 평가용 홀드아웃" not in joined
    assert any("IdiomTranslate30[creatively]:" in s for s in stats["sources"])
