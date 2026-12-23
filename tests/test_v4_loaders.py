"""Tests for QLoRA v4 dataset loading, source filtering, and leakage guards."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import pytest

from webnovel_tl.dataset import assert_no_eval_leakage, assert_valid_sft_example
from webnovel_tl.ir import GlossaryEntry

_ROOT = Path(__file__).resolve().parents[1]


def _load_colab_trainer_module() -> Any:
    script_path = _ROOT / "scripts" / "train_qlora_colab.py"
    spec = importlib.util.spec_from_file_location("train_qlora_colab", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _FakeColumnDataset:
    """Minimal HF-Dataset-like wrapper supporting select_columns and iteration."""

    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self._rows = rows
        self.selected_cols: list[str] | None = None

    def select_columns(self, cols: list[str]) -> _FakeColumnDataset:
        self.selected_cols = list(cols)
        return _FakeColumnDataset([{k: r.get(k) for k in cols} for r in self._rows])

    def __iter__(self):
        return iter(self._rows)


def test_load_literary_idiom_v4_examples_filters_sources_and_holdouts() -> None:
    mod = _load_colab_trainer_module()
    holdout_ko = "유출되어서는 안 되는 평가용 문장입니다."
    holdout_norm = {" ".join(holdout_ko.split())}

    fake_bryan: dict[str, list[dict[str, Any]]] = {}
    for ds_name, tag in mod.BRYAN_V4_DATASETS:
        if tag == "fable_eightsday":
            fake_bryan[ds_name] = [
                {
                    "id": "ep01/1",
                    "ko": (
                        "화요일이었고 나는 그날 수영을 빼먹었다.\n\n"
                        "그녀는 창밖을 바라보며 조용히 숨을 내쉬었다.\n\n"
                        "TL/N: corrupt paragraph inside scene\n\n"
                        "바람이 불어와 젖은 소매를 스쳤다.\n\n"
                        "우리는 결국 아무 말도 하지 않았다."
                    ),
                    "en": (
                        "It was a Tuesday, and I skipped swimming that day.\n\n"
                        "She looked out the window and exhaled softly.\n\n"
                        "TL/N: bad translator note should split this scene cleanly\n\n"
                        "A breeze blew past and brushed her damp sleeve.\n\n"
                        "In the end, neither of us said a word."
                    ),
                },
                {
                    "id": "ep01/leak",
                    "ko": f"{holdout_ko}\n\n같은 장면의 두 번째 문단입니다.",
                    "en": "Holdout line should never enter.\n\nSecond paragraph here.",
                },
            ]
        else:
            fake_bryan[ds_name] = [
                {
                    "id": f"{tag}_01",
                    "ko": f"{tag} 이야기의 첫 번째 깨끗한 문장입니다.\n\n검기가 차갑게 번뜩이며 밤공기를 갈랐다.",
                    "en": f"This is the first clean line from {tag}.\n\nSword aura glinted coldly as it cut the night air.",
                }
            ]

    idiom_rows: list[dict[str, Any]] = [
        {
            "source_language": "Chinese",
            "target_language": "English",
            "sentence": "画蛇添足",
            "translate_author": "Gild the lily.",
            "translate_creatively": "Gild the lily.",
        },
        {
            "source_language": "Korean",
            "target_language": "French",
            "sentence": "식은 죽 먹기라는 말은 여기서 잘 통한다.",
            "translate_author": "C'est du gateau.",
            "translate_creatively": "C'est facile.",
        },
        {
            "source_language": "Korean",
            "target_language": "English",
            "sentence": holdout_ko,
            "translate_author": "This holdout idiom must be excluded.",
            "translate_creatively": "Holdout must be excluded.",
        },
    ]
    for i in range(220):
        idiom_rows.append(
            {
                "source_language": "Korean",
                "target_language": "English",
                "sentence": f"그녀는 결국 제 발등을 찍고 말았다고 {i}번째로 중얼거렸다.",
                "translate_author": f"She muttered for the {i}th time that she had shot herself in the foot.",
                "translate_creatively": f"Fallback creative translation {i}.",
            }
        )

    aihub_rows: list[dict[str, Any]] = [
        {"ko": "비방송 특허 데이터 문장이라 제외되어야 합니다.", "en": "Non-broadcast patent row should be rejected.", "source": 563},
        {"ko": "일상생활 구어체 데이터라 이번 테스트에서 제외됩니다.", "en": "Colloquial 71265 row should be rejected.", "source": 71265},
        {"ko": holdout_ko, "en": "Holdout broadcast row must be excluded.", "source": 71382},
    ]
    for i in range(220):
        aihub_rows.append(
            {
                "ko": f"오늘 밤 성문 앞에서 {i}번 대원이 몰래 기다리고 있을 거야.",
                "en": f"Tonight squad member {i} will be waiting quietly before the gate.",
                "source": 71382,
            }
        )

    def fake_load_dataset(ds_name: str, split: str = "train") -> Any:
        assert split == "train"
        if ds_name in fake_bryan:
            return fake_bryan[ds_name]
        if ds_name == "kenantang/IdiomTranslate30":
            return _FakeColumnDataset(idiom_rows)
        if ds_name == "traintogpb/aihub-koen-translation-integrated-small-100k":
            return _FakeColumnDataset(aihub_rows)
        raise AssertionError(f"Unexpected dataset: {ds_name}")

    examples, stats = mod._load_literary_idiom_v4_examples(
        load_dataset_fn=fake_load_dataset,
        holdout_norm=holdout_norm,
        domain_glossary=[GlossaryEntry(source="검기", target="sword aura")],
        idiom_chunks_limit=60,
        broadcast_chunks_limit=60,
    )

    assert len(examples) >= 100
    for ex in examples:
        assert_valid_sft_example(ex)
    assert_no_eval_leakage(examples, [holdout_ko])

    # Confirm non-Korean IdiomTranslate30 rows & non-71382 AIHub rows never leaked
    joined_prompts = "\n".join(ex.user_prompt + "\n" + ex.assistant_response for ex in examples)
    assert "画蛇添足" not in joined_prompts
    assert "C'est du gateau" not in joined_prompts
    assert "비방송 특허 데이터" not in joined_prompts
    assert "일상생활 구어체" not in joined_prompts

    # Confirm Bryan fable scene split cleanly into two runs around the TL/N line
    fable_ids = [ex.example_id for ex in examples if ex.source == "fable_eightsday"]
    assert fable_ids == [
        "fable_eightsday_ep01/1_r00_chunk_000",
        "fable_eightsday_ep01/1_r01_chunk_000",
    ]
    assert any(s.startswith("kenantang/IdiomTranslate30:") for s in stats["sources"])
    assert any(s.startswith("traintogpb/aihub-koen-translation-integrated-small-100k[71382]:") for s in stats["sources"])


def test_load_literary_idiom_v4_fails_fast_when_too_small() -> None:
    mod = _load_colab_trainer_module()

    def empty_loader(ds_name: str, split: str = "train") -> list[dict[str, Any]]:
        return []

    with pytest.raises(RuntimeError, match="literary_idiom_v4 yielded only"):
        mod._load_literary_idiom_v4_examples(
            load_dataset_fn=empty_loader,
            holdout_norm=set(),
            domain_glossary=[],
            idiom_chunks_limit=10,
            broadcast_chunks_limit=10,
        )
