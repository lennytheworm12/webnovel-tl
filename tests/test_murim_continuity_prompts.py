"""Unit tests for synthetic murim/fantasy continuity prompt generator."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import pytest

_ROOT = Path(__file__).resolve().parents[1]


def _load_script(name: str) -> Any:
    path = _ROOT / "scripts" / name
    mod_name = name.removesuffix(".py")
    spec = importlib.util.spec_from_file_location(mod_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_valid_scene_dict(prefix: str = "윤태겸") -> dict[str, Any]:
    paras = [
        f"{prefix}은 송혜란과 함께 청하검가의 마당에서 내공(內功)을 가다듬으며 {i + 1}번째 초식(招式)을 천천히 펼쳤다."
        for i in range(28)
    ]
    return {
        "prev_summary": f"{prefix} (male sword disciple) trains at Qinghe Sword Manor under Song Hye-ran (female).",
        "genre": "murim_martial_arts",
        "glossary": [
            {"source": prefix, "target": "Yun Tae-gyeom", "category": "character", "notes": "Male, young disciple"},
            {"source": "송혜란", "target": "Song Hye-ran", "category": "character", "notes": "Female, senior sister"},
            {"source": "청하검가", "target": "Qinghe Sword Manor", "category": "organization", "notes": "Sword sect"},
            {"source": "내공", "target": "inner energy", "category": "martial", "notes": "Cultivated qi"},
            {"source": "초식", "target": "sword form", "category": "martial", "notes": "Blade technique"},
            {"source": "마당", "target": "courtyard", "category": "location", "notes": "Training yard"},
        ],
        "paragraphs": paras,
    }


def test_blueprints_have_unique_ids_and_no_forbidden_names() -> None:
    mod = _load_script("generate_murim_continuity_prompts.py")
    ids = [bp.scene_id for bp in mod.SCENE_BLUEPRINTS]
    assert len(ids) == 18
    assert len(set(ids)) == 18
    for bp in mod.SCENE_BLUEPRINTS:
        assert "서진" not in bp.characters_en
        assert "하백" not in bp.characters_en
        assert "강철호" not in bp.characters_en
        assert "한도진" not in bp.characters_en
        assert "백서연" not in bp.characters_en
        assert "유진" not in bp.characters_en


@pytest.mark.parametrize(
    ("mutator", "expected_substr"),
    [
        (lambda d: d.update(prev_summary=""), "empty prev_summary"),
        (lambda d: d.update(paragraphs=d["paragraphs"][:5]), "too few paragraphs"),
        (lambda d: d.update(paragraphs=["English only sentence."] + d["paragraphs"][1:]), "missing Hangul"),
        (lambda d: d.update(glossary=d["glossary"][:2]), "too few glossary"),
        (lambda d: d["glossary"][0].update(notes=""), "missing notes"),
        (
            lambda d: d.update(paragraphs=["나는 내공을 모으고 마당에서 초식을 펼쳤다."] * 24),
            "first_person_ratio",
        ),
    ],
)
def test_verify_synthetic_scene_rejects_bad_scenes(mutator: Any, expected_substr: str) -> None:
    mod = _load_script("generate_murim_continuity_prompts.py")
    payload = _make_valid_scene_dict()
    mutator(payload)
    scene = mod.parse_synthetic_scene_json(json.dumps(payload, ensure_ascii=False), mod.SCENE_BLUEPRINTS[0])
    errs = mod.verify_synthetic_scene(scene)
    assert any(expected_substr in e for e in errs), f"Expected {expected_substr!r} in {errs}"


def test_generate_one_scene_prompts_builds_rolling_tail_and_glossary() -> None:
    mod = _load_script("generate_murim_continuity_prompts.py")
    bp = mod.SCENE_BLUEPRINTS[0]
    scene_payload = _make_valid_scene_dict()

    class _FakeBackend:
        def __init__(self) -> None:
            self.calls = 0

        def complete(self, system_prompt: str, user_prompt: str) -> str:
            self.calls += 1
            if self.calls == 1:
                return "```json\n" + json.dumps(scene_payload, ensure_ascii=False) + "\n```"
            src_block = user_prompt.split("Source Paragraphs:\n")[-1]
            lines = [ln for ln in src_block.splitlines() if ln.strip().startswith("[")]
            return "\n".join(f"[{i}] Translated line {i}." for i in range(1, len(lines) + 1))

    backend = _FakeBackend()
    pairs, meta = mod.generate_one_scene_prompts(bp, backend=backend, max_chunk_paragraphs=6)
    assert len(pairs) == 5  # 28 paragraphs -> 6,6,6,6,4
    assert meta["with_prev_tail"] == 4
    assert meta["with_glossary"] == 5
    assert pairs[0][0].prev_tail == ()
    assert len(pairs[1][0].prev_tail) == 3
    assert pairs[1][1] == "murim_continuity"
    assert any(g.source == "내공" for g in pairs[0][0].glossary)

    # Leakage guard catches overlap
    with pytest.raises(ValueError, match="Eval leakage detected"):
        mod.assert_no_prompt_leakage(pairs, [scene_payload["paragraphs"][0]])
