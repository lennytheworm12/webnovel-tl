"""Tests for v7-DPO prompt builder, SFT round-trip parsing, and leakage guards."""

from __future__ import annotations

import ast
import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest

from webnovel_tl import GlossaryEntry, SFTExample, SourceLang
from webnovel_tl.translate import build_translation_messages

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


def test_parse_sft_example_to_context_roundtrip() -> None:
    src = (_ROOT / "scripts" / "build_v7_dpo_prompts.py").read_text(encoding="utf-8")
    ast.parse(src)
    mod = _load_script("build_v7_dpo_prompts.py")

    glossary = (
        GlossaryEntry(source="검기", target="sword aura", category="martial", notes="qi aura"),
        GlossaryEntry(source="사저", target="Senior Sister", category="honorific"),
    )
    paras = (
        "그녀는 검기를 거두며 사저를 바라보았다.",
        "달빛 아래 안개가 조용히 흩어졌다.",
    )
    tail = ("Wind brushed past the pine eaves.",)
    sys_p, usr_p = build_translation_messages(
        paras,
        active_glossary=glossary,
        prev_summary="The sect disciples gathered at dusk.",
        rolling_tail=tail,
        source_lang=SourceLang.KO,
        genre="literary_fiction",
    )
    ex = SFTExample(
        example_id="v7:bryan_fiction:nykh_01_0_s00:c01",
        source="v7_neon_bryan_fiction",
        system_prompt=sys_p,
        user_prompt=usr_p,
        assistant_response="[1] She sheathed her sword aura and looked at Senior Sister.\n[2] Mist drifted quietly beneath the moonlight.",
        paragraph_count=2,
        active_glossary_count=2,
    )
    ctx = mod.parse_sft_example_to_context(
        ex, "bryan_fiction", glossary_bank=glossary, verify_roundtrip=True
    )
    assert ctx.case_id == "v7_bryan_fiction_nykh_01_0_s00"
    assert ctx.chunk_index == 1
    assert ctx.source_paragraphs == paras
    assert ctx.prev_tail == tail
    assert ctx.prev_summary == "The sect disciples gathered at dusk."
    assert ctx.genre == "literary_fiction"
    assert len(ctx.glossary) == 2
    assert ctx.glossary[0].category == "martial"


def test_select_sft_literary_and_fresh_aihub_disjoint() -> None:
    mod = _load_script("build_v7_dpo_prompts.py")

    def _make_ex(src: str, idx: int, paras: tuple[str, ...], tail: tuple[str, ...] = ()) -> SFTExample:
        sys_p, usr_p = build_translation_messages(
            paras,
            rolling_tail=tail,
            source_lang=SourceLang.KO,
            genre="literary_fiction" if "bryan" in src else "spoken_narrative",
        )
        ans = "\n".join(f"[{i}] Clean line {i}." for i in range(1, len(paras) + 1))
        return SFTExample(
            example_id=f"v7:{src}:sc_{idx:03d}:c00",
            source=src,
            system_prompt=sys_p,
            user_prompt=usr_p,
            assistant_response=ans,
            paragraph_count=len(paras),
            active_glossary_count=0,
        )

    exs = [
        _make_ex(
            "v7_neon_bryan_fiction",
            0,
            ("나는 오늘 혼자 걸었다.", "나는 하늘을 올려다보았다."),
            tail=(),
        ),
        _make_ex(
            "v7_neon_bryan_fiction",
            1,
            ("그녀는 창밖의 밤비를 바라보았다.", "작은 등불이 바람에 흔들렸다.", "발자국 소리가 멀리서 들렸다."),
            tail=("Previous quiet sentence.",),
        ),
        _make_ex(
            "v7_neon_ted_narrative",
            0,
            ("우리는 바다의 깊이를 생각해보아야 합니다.", "해저에는 아직 밝혀지지 않은 생태계가 있습니다.", "과학자들은 매일 새로운 발견을 이어갑니다."),
            tail=("Let us look beneath the surface.",),
        ),
        _make_ex(
            "v7_neon_multisession_dialogue",
            0,
            ("주말에 전시회 잘 다녀오셨나요?", "네, 생각보다 사람이 적어서 좋았습니다.", "다음에 또 같이 가시면 좋겠어요."),
            tail=("Good morning!",),
        ),
    ]
    selected, sft_norm = mod.select_sft_literary_prompts(
        exs, bryan_target=1, ted_target=1, ms_target=1
    )
    assert len(selected) == 3
    # Lowest 1P + prev_tail bryan prompt must win over 1P-heavy sc_000
    assert selected[0][0].case_id.endswith("sc_001")

    holdout = ["절대 포함되면 안 되는 평가 문장입니다."]
    seen_in_sft = "그녀는 창밖의 밤비를 바라보았다."
    aihub_rows = [
        {"source": 71382, "ko": holdout[0]},
        {"source": 71382, "ko": seen_in_sft},
        *[
            {"source": 71382, "ko": f"새로운 드라마 대사 {i}번입니다. 어서 이동합시다."}
            for i in range(8)
        ],
    ]
    fresh = mod.select_fresh_aihub_drama_prompts(
        aihub_rows, sft_norm=sft_norm, holdout_texts=holdout, target=1, chunk_size=6, seed=7
    )
    assert len(fresh) == 1
    assert all(seen_in_sft not in p and holdout[0] not in p for p in fresh[0][0].source_paragraphs)

    with pytest.raises(ValueError, match="Eval leakage detected"):
        mod.assert_no_prompt_leakage(
            [(fresh[0][0], "aihub_drama")],
            [fresh[0][0].source_paragraphs[0]],
        )


def test_select_idiom_ko_prompts_respects_head_boundary_and_holdouts() -> None:
    mod = _load_script("build_v7_dpo_prompts.py")
    tail_holdout = "꼬리 부분에 있는 평가용 관용구 문장입니다."
    rows = [
        {"source_language": "Chinese", "target_language": "English", "sentence": "画蛇添足"},
        {"source_language": "Korean", "target_language": "French", "sentence": "그림의 떡이라는 말입니다."},
        *[
            {
                "source_language": "Korean",
                "target_language": "English",
                "sentence": f"식은 죽 먹기라는 {i}번째 관용구 문장입니다.",
            }
            for i in range(6)
        ],
        # After max_head=6, this Korean->English row must NOT be visited
        {
            "source_language": "Korean",
            "target_language": "English",
            "sentence": tail_holdout,
        },
    ]
    prompts = mod.select_idiom_ko_prompts(
        rows,
        holdout_texts=["전혀 다른 평가 문장"],
        target=1,
        chunk_size=4,
        max_head=6,
        seed=9,
    )
    assert len(prompts) == 1
    ctx, dom = prompts[0]
    assert dom == "idiom_ko"
    assert ctx.case_id == "v8dpo_idiom_00000"
    assert len(ctx.source_paragraphs) == 4
    assert all(tail_holdout not in p for p in ctx.source_paragraphs)
    assert all("画蛇添足" not in p for p in ctx.source_paragraphs)


def test_load_extra_prompts_and_interleave(tmp_path: Path) -> None:
    import json

    mod = _load_script("build_v7_dpo_prompts.py")
    extra_path = tmp_path / "extra.jsonl"
    recs = [
        {
            "case_id": f"murim_cont_{i:02d}",
            "chunk_index": 0,
            "domain": "murim_continuity",
            "source_paragraphs": [f"청하검가 {i}번째 수련 문장입니다."],
            "prev_tail": ["Previous English line."],
            "glossary": [{"source": "청하검가", "target": "Qinghe Sword Manor", "category": "organization", "notes": "sect"}],
            "prev_summary": "Training scene.",
            "source_lang": "ko",
            "genre": "murim_martial_arts",
        }
        for i in range(3)
    ]
    extra_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in recs) + "\n", encoding="utf-8")
    loaded = mod.load_extra_prompts(extra_path, target=2)
    assert len(loaded) == 2
    assert loaded[0][1] == "murim_continuity"
    assert loaded[0][0].glossary[0].target == "Qinghe Sword Manor"
    assert loaded[0][0].prev_tail == ("Previous English line.",)

