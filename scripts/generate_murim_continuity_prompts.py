#!/usr/bin/env python3
"""Generate original Korean fantasy/murim/hunter-gate continuity prompts (no Neon targets)."""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
_SCRIPTS_DIR = Path(__file__).resolve().parent
for _p in (str(_SRC_DIR), str(_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from build_dpo_prompts import (  # noqa: E402
    assert_no_prompt_leakage,
    first_person_ratio,
    serialize_chunk_context,
)
from build_v7_proving_ground import load_all_holdout_texts  # noqa: E402
from run_gemini_bench import _GeminiInteractionsBackend, load_api_key  # noqa: E402
from webnovel_tl import (  # noqa: E402
    ChatBackend,
    ChunkContext,
    GlossaryEntry,
    SourceLang,
    TranslateConfig,
    translate_paragraphs,
)
from webnovel_tl.translate import chunk_paragraphs, filter_active_glossary  # noqa: E402

_HANGUL_RE = re.compile(r"[\uac00-\ud7a3]")
_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


@dataclass(frozen=True)
class SceneBlueprint:
    """Original Korean fantasy/murim/gate scene specification."""

    scene_id: str
    genre: str
    setting_en: str
    characters_en: str
    style_hints_en: str


# 18 original blueprints across 3 subgenres (zero name overlap with eval/seed suites).
SCENE_BLUEPRINTS: tuple[SceneBlueprint, ...] = (
    # --- 6 Classical Murim Martial Sects ---
    SceneBlueprint(
        scene_id="murim_cont_01_pine_cliff",
        genre="murim_martial_arts",
        setting_en="A mist-wrapped pine cliff courtyard of the Qinghe Sword Manor (청하검가) during an autumn dusk sparring review.",
        characters_en="윤태겸 (Yun Tae-gyeom, male, young sword disciple), 송혜란 (Song Hye-ran, female, stern senior sister / 사저), 노만석 (No Man-seok, male, elderly weapon-hall elder / 장로님).",
        style_hints_en="Include Hanja-in-parens terms (내공(內功), 검기(劍氣), 초식(招式)), elder honorifics (장로님, 사저, 어르신), sharp Korean SFX (챙!, 휙!, 스릉!), and at least 3 traditional idioms.",
    ),
    SceneBlueprint(
        scene_id="murim_cont_02_medicine_vale",
        genre="murim_martial_arts",
        setting_en="A lantern-lit herbal pavilion inside the Red Crane Valley (적학곡) while diagnosing a meridian blockage from frost poison.",
        characters_en="채무진 (Chae Mu-jin, male, blunt escort warrior / 무인), 백운옥 (Baek Un-ok, female, elderly physician / 할머니), 강소미 (Kang So-mi, female, anxious apprentice herbalist).",
        style_hints_en="Include Hanja-in-parens terms (경맥(經脈), 단전(丹田), 영약(靈藥), 한독(寒毒)), elder honorifics (할머니, 어르신, 대협), subtle humor, and SFX (탁!, 꿀꺽, 치익).",
    ),
    SceneBlueprint(
        scene_id="murim_cont_03_river_ferry",
        genre="murim_martial_arts",
        setting_en="A rain-soaked wooden ferry dock along the Black Reed River (흑갈강) where rival sect scouts confront an escort caravan.",
        characters_en="조현우 (Jo Hyeon-woo, male, composed caravan captain / 표두), 임세아 (Lim Se-a, female, quick-witted scout / 사형 calls her 사매), 표대산 (Pyo Dae-san, male, hulking saber user).",
        style_hints_en="Include Hanja-in-parens terms (표국(鏢局), 경공(輕功), 살기(殺氣)), rough dialect dialogue from bandit scouts, and SFX (철썩!, 쾅!, 휘릭!).",
    ),
    SceneBlueprint(
        scene_id="murim_cont_04_bamboo_library",
        genre="murim_martial_arts",
        setting_en="The locked second floor of the Quiet Bamboo Pavilion (정죽각), deciphering a torn breathing-method manual by oil lamp.",
        characters_en="남궁혁 (Namgung Hyeok, male, disciplined heir), 오연지 (Oh Yeon-ji, female, perceptive archivist), 황도원 (Hwang Do-won, male, retired blind grandmaster / 할아버지).",
        style_hints_en="Include Hanja-in-parens terms (심법(心法), 기연(奇緣), 진기(眞氣), 비급(秘笈)), elder honorifics (할아버지, 노인장), measured third-person narration, and SFX (사각, 펄럭, 쿵).",
    ),
    SceneBlueprint(
        scene_id="murim_cont_05_iron_market",
        genre="murim_martial_arts",
        setting_en="A bustling dawn street market outside the Iron Wall Garrison (철벽성) where forged manuals and spirit ore change hands.",
        characters_en="문지훈 (Mun Ji-hun, male, street-smart broker), 신가영 (Shin Ga-yeong, female, cold-eyed blade prodigy), 고영배 (Go Yeong-bae, male, boisterous veteran blacksmith / 장인).",
        style_hints_en="Include Hanja-in-parens terms (천재(天才), 강골(强骨), 명검(名劍)), lively banter/idioms, bargaining speech levels, and SFX (탕탕!, 쨍그랑!, 껄껄).",
    ),
    SceneBlueprint(
        scene_id="murim_cont_06_snow_temple",
        genre="murim_martial_arts",
        setting_en="A wind-whipped stone courtyard of an abandoned snow temple (설산사) as two rival masters negotiate a truce over a sealed jade slip.",
        characters_en="곽정민 (Kwak Jeong-min, male, stoic monk-turned-wanderer), 유나리 (Yoo Na-ri, female, sharp-tongued demonic-cult emissary), 배철수 (Bae Cheol-soo, male, weary orthodox elder / 장로님).",
        style_hints_en="Include Hanja-in-parens terms (정파(正派), 마교(魔教), 호신강기(護身罡氣)), shifting speech levels (존댓말 vs 반말), idioms, and SFX (우우웅, 콰앙!, 쩌적).",
    ),
    # --- 6 Arcane Academy / Mage Tower ---
    SceneBlueprint(
        scene_id="academy_cont_07_circle_exam",
        genre="fantasy_academy",
        setting_en="The marble practical hall of the Silver Astrolabe Academy (은성관) during a third-circle resonance exam.",
        characters_en="이시원 (Lee Si-won, male, methodical commoner scholarship student), 최아린 (Choi A-rin, female, proud noble prodigy), 박정호 (Park Jeong-ho, male, stern dean / 교수님).",
        style_hints_en="Include Hanja-in-parens terms (마력(魔力), 진식(陣式), 결계(結界), 영창(詠唱)), academy honorifics (교수님, 선배, 공녀님), and SFX (지이잉!, 퍼엉!, 파직!).",
    ),
    SceneBlueprint(
        scene_id="academy_cont_08_star_tower",
        genre="fantasy_academy",
        setting_en="The drafty observatory dome at the top of the Cobalt Spire (청옥탑), calibrating a fractured planar lens before midnight.",
        characters_en="한재민 (Han Jae-min, male, sleep-deprived assistant), 정다혜 (Jeong Da-hye, female, strict tower master / 탑주님), 김석구 (Kim Seok-gu, male, elderly glassblower / 할아버지).",
        style_hints_en="Include Hanja-in-parens terms (마탑(魔塔), 탑주(塔主), 정령(精靈)), mixed deferential/blunt dialogue, and SFX (딸각, 삐걱, 촤르륵!).",
    ),
    SceneBlueprint(
        scene_id="academy_cont_09_alchemy_cellar",
        genre="fantasy_academy",
        setting_en="A stone alchemy cellar below the Verdigris Hall (청록당) when a mana-solvent cauldron nearly boils over.",
        characters_en="윤서아 (Yoon Seo-a, female, fearless potion crafter), 권태산 (Kwon Tae-san, male, cautious shield knight), 송덕만 (Song Deok-man, male, grumpy quartermaster / 영감님).",
        style_hints_en="Include Hanja-in-parens terms (연금술(鍊金術), 촉매(觸媒), 마석(魔石)), idioms and exasperated banter, and SFX (보글보글, 펑!, 치이이익!).",
    ),
    SceneBlueprint(
        scene_id="academy_cont_10_duel_grounds",
        genre="fantasy_academy",
        setting_en="An open sand arena surrounded by rune pillars during an inter-dormitory mock duel under sudden drizzle.",
        characters_en="장도윤 (Jang Do-yun, male, agile wind-spear student), 안예슬 (Ahn Ye-seul, female, calm barrier mage), 노진석 (No Jin-seok, male, booming referee / 교관님).",
        style_hints_en="Include Hanja-in-parens terms (마법사(魔法師), 검술(劍術), 대련(對鍊)), tense pacing, crowd exclamations, and SFX (콰아앙!, 슝!, 퍽!).",
    ),
    SceneBlueprint(
        scene_id="academy_cont_11_forbidden_vault",
        genre="fantasy_academy",
        setting_en="A silent underground archive lined with chained grimoires as a student squad recovers a missing seal ledger.",
        characters_en="허민재 (Heo Min-jae, male, sharp-eyed scholar), 전수빈 (Jeon Su-bin, female, quiet ward breaker), 서영식 (Seo Yeong-sik, male, veteran gatekeeper / 할아버지).",
        style_hints_en="Include Hanja-in-parens terms (봉인(封印), 고문서(古文書), 마나(魔力)), elder honorifics, and SFX (덜컥!, 끼이익, 슥).",
    ),
    SceneBlueprint(
        scene_id="academy_cont_12_greenhouse_trial",
        genre="fantasy_academy",
        setting_en="A glass-domed botanical conservatory at dawn where mutated frost vines threaten a sleeping spirit tree.",
        characters_en="홍지우 (Hong Ji-woo, male, gentle spirit tamer), 마채린 (Ma Chae-rin, female, decisive fire-rune prefect / 선배), 이춘자 (Lee Chun-ja, female, witty old groundskeeper / 할머니).",
        style_hints_en="Include Hanja-in-parens terms (정령술(精靈術), 수호목(守護木), 속성(屬性)), warm elder banter, and SFX (파지직!, 스르륵, 쨍!).",
    ),
    # --- 6 Dungeon / Hunter-Gate / Status-Window ---
    SceneBlueprint(
        scene_id="gate_cont_13_subway_rift",
        genre="hunter_dungeon",
        setting_en="A flooded subway transfer station turned E-rank mana rift, minutes before the guild extraction timer expires.",
        characters_en="김도훈 (Kim Do-hun, male, tired tank leader), 박지민 (Park Ji-min, female, razor-sharp sniper), 오창식 (Oh Chang-sik, male, sarcastic veteran porter / 아저씨).",
        style_hints_en="Include system/status brackets ([상태창], [경고]), Hanja-in-parens terms (균열(龜裂), 마수(魔獸), 각성자(覺醒者)), snappy modern Korean banter, and SFX (탕!, 으르렁, 삐빅!).",
    ),
    SceneBlueprint(
        scene_id="gate_cont_14_obsidian_bridge",
        genre="hunter_dungeon",
        setting_en="A crumbling obsidian suspension bridge inside an A-rank canyon dungeon during a boss phase transition.",
        characters_en="류성현 (Ryu Seong-hyun, male, cool-headed guild tactician), 강민주 (Kang Min-ju, female, fiery melee striker), 최복동 (Choi Bok-dong, male, steady healer elder / 선생님).",
        style_hints_en="Include status-window alerts ([스킬 발동], [체력 경고]), Hanja-in-parens terms (공략(攻略), 보스(Boss), 길드(Guild)), varied speech levels, and SFX (쿠르르릉!, 콰직!, 팟!).",
    ),
    SceneBlueprint(
        scene_id="gate_cont_15_guild_briefing",
        genre="hunter_dungeon",
        setting_en="A fluorescent-lit basement raid briefing room of the Dawn Shield Guild (여명방패) arguing over loot distribution.",
        characters_en="신우성 (Shin Woo-seong, male, pragmatic raid coordinator), 조은비 (Jo Eun-bi, female, fierce scout captain), 하태민 (Ha Tae-min, male, veteran appraiser / 부길드장님).",
        style_hints_en="Include corporate/hunter honorifics (부길드장님, 팀장님), Hanja-in-parens terms (정산(精算), 마정석(魔精石), 등급(等級)), idioms, and SFX (탁!, 짝!, 휴우).",
    ),
    SceneBlueprint(
        scene_id="gate_cont_16_hospital_ward",
        genre="hunter_dungeon",
        setting_en="A quiet night-shift ward in the Awakener Recovery Center (각성자 회복센터) as a rookie examines a newly unlocked hidden trait.",
        characters_en="이준혁 (Lee Jun-hyeok, male, bruised rookie mage), 윤하영 (Yoon Ha-yeong, female, no-nonsense attending nurse), 김덕수 (Kim Deok-su, male, retired S-rank patient / 어르신).",
        style_hints_en="Include status-window notifications ([숨겨진 특성 개방]), Hanja-in-parens terms (특성(特性), 부작용(副作用), 치유(治癒)), elder warmth/honorifics, and SFX (삐—, 똑똑, 후우).",
    ),
    SceneBlueprint(
        scene_id="gate_cont_17_relic_auction",
        genre="hunter_dungeon",
        setting_en="A velvet-draped secret auction hall beneath Myeong-dong trading cursed dungeon artifacts.",
        characters_en="송민규 (Song Min-gyu, male, poker-faced relic dealer), 배서현 (Bae Seo-hyun, female, undercover association inspector), 권영호 (Kwon Yeong-ho, male, wealthy patron / 회장님).",
        style_hints_en="Include Hanja-in-parens terms (아티팩트(Artifact), 저주(詛咒), 감정(鑑定)), veiled polite-speech tension, idioms, and SFX (땅!, 웅성웅성, 딸깍).",
    ),
    SceneBlueprint(
        scene_id="gate_cont_18_tower_floor_camp",
        genre="hunter_dungeon",
        setting_en="A campfire stone clearing on the 14th floor of a labyrinth tower while climbers trade clues about the floor guardian.",
        characters_en="임건우 (Lim Geon-woo, male, quiet spearman), 황보람 (Hwang Bo-ram, female, cheerful barrier crafter), 정병철 (Jeong Byeong-cheol, male, grizzled floor guide / 형님).",
        style_hints_en="Include status-window hints ([층수 보스 조건]), Hanja-in-parens terms (미궁(迷宮), 파수꾼(守門將), 성좌(星座)), natural camaraderie/idioms, and SFX (타닥타닥, 스윽, 쿵!).",
    ),
)


@dataclass(frozen=True)
class SyntheticScene:
    """Validated Korean synthetic fantasy scene + metadata."""

    scene_id: str
    genre: str
    prev_summary: str
    glossary: tuple[GlossaryEntry, ...]
    paragraphs: tuple[str, ...]


def build_scene_generation_messages(bp: SceneBlueprint) -> list[dict[str, str]]:
    """Build JSON-only prompt asking Gemini 4 Neon to write one original Korean fantasy scene."""
    sys_msg = (
        "You are an expert Korean webnovel author. Write original, natural Korean webnovel scenes "
        "in THIRD-PERSON past-tense narration mixed with vivid character dialogue. "
        "Respond ONLY with valid JSON matching the exact requested schema. No markdown commentary."
    )
    user_msg = (
        f"Write ONE cohesive Korean webnovel scene (~36 short paragraphs, 1-2 sentences each, natural pacing).\n"
        f"- Setting: {bp.setting_en}\n"
        f"- Characters (use EXACT Korean names, strict consistent gender/roles):\n  {bp.characters_en}\n"
        f"- Genre tag: {bp.genre}\n"
        f"- Style requirements: {bp.style_hints_en}\n"
        "- Narration MUST be strictly third-person Korean (avoid 1st-person 나는/내가/나는 outside quotes!).\n"
        "- Include at least 8 glossary entries covering all character names (with gender/age/role in notes) "
        "plus key sect/magic/system terms that appear multiple times across the scene.\n"
        "- Make sure glossary Korean `source` terms actually appear literally in the paragraphs.\n\n"
        "Return ONLY JSON with keys:\n"
        '{\n'
        '  "prev_summary": "1-2 English sentences introducing the characters, gender, roles, and setting.",\n'
        '  "genre": "' + bp.genre + '",\n'
        '  "glossary": [\n'
        '    {"source": "한글용어", "target": "Exact English", "category": "character|martial|magic|item|organization|concept", "notes": "Gender/age/role or short meaning"}\n'
        '  ],\n'
        '  "paragraphs": ["문단1", "문단2", "... (32 to 40 paragraphs)"]\n'
        '}'
    )
    return [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": user_msg},
    ]


def parse_synthetic_scene_json(raw_text: str, blueprint: SceneBlueprint) -> SyntheticScene:
    """Parse raw model JSON response into a SyntheticScene."""
    cleaned = _CODE_FENCE_RE.sub("", raw_text.strip()).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError(f"Scene {blueprint.scene_id!r} response missing JSON object")
    data = json.loads(cleaned[start : end + 1])
    if not isinstance(data, Mapping):
        raise ValueError(f"Scene {blueprint.scene_id!r} JSON root must be an object")

    prev_summary = str(data.get("prev_summary", "")).strip()
    genre = str(data.get("genre", blueprint.genre)).strip() or blueprint.genre
    raw_glos = data.get("glossary") or []
    raw_paras = data.get("paragraphs") or []
    if not isinstance(raw_glos, list) or not isinstance(raw_paras, list):
        raise ValueError(f"Scene {blueprint.scene_id!r} glossary/paragraphs must be lists")

    glossary: list[GlossaryEntry] = []
    seen_src: set[str] = set()
    for item in raw_glos:
        if not isinstance(item, Mapping):
            continue
        src = str(item.get("source", "")).strip()
        tgt = str(item.get("target", "")).strip()
        cat = str(item.get("category", "")).strip()
        notes = str(item.get("notes", "")).strip()
        if not src or not tgt or src in seen_src:
            continue
        seen_src.add(src)
        glossary.append(GlossaryEntry(source=src, target=tgt, category=cat, notes=notes))

    paragraphs = tuple(str(p).strip() for p in raw_paras if str(p).strip())
    return SyntheticScene(
        scene_id=blueprint.scene_id,
        genre=genre,
        prev_summary=prev_summary,
        glossary=tuple(glossary),
        paragraphs=paragraphs,
    )


def verify_synthetic_scene(
    scene: SyntheticScene,
    *,
    min_paragraphs: int = 24,
    min_glossary: int = 6,
    max_first_person_ratio: float = 0.25,
) -> list[str]:
    """Return list of invariant violations for a SyntheticScene (empty = valid)."""
    errors: list[str] = []
    if not scene.prev_summary:
        errors.append("empty prev_summary")
    if len(scene.paragraphs) < min_paragraphs:
        errors.append(f"too few paragraphs: {len(scene.paragraphs)} < {min_paragraphs}")
    non_hangul = [i for i, p in enumerate(scene.paragraphs) if not _HANGUL_RE.search(p)]
    if non_hangul:
        errors.append(f"paragraphs missing Hangul at indices {non_hangul[:5]}")
    narration_only = [p for p in scene.paragraphs if not p.lstrip().startswith(('"', "“", "'", "‘", "["))]
    fp_ratio = first_person_ratio(narration_only)
    if fp_ratio > max_first_person_ratio:
        errors.append(f"narration first_person_ratio {fp_ratio:.3f} > {max_first_person_ratio:.3f}")
    if len(scene.glossary) < min_glossary:
        errors.append(f"too few glossary entries: {len(scene.glossary)} < {min_glossary}")
    missing_notes = [g.source for g in scene.glossary if not g.notes.strip()]
    if missing_notes:
        errors.append(f"glossary entries missing notes: {missing_notes[:5]}")
    joined = "\n".join(scene.paragraphs)
    present = sum(1 for g in scene.glossary if g.source in joined)
    if present < min(min_glossary, len(scene.glossary)):
        errors.append(f"too few glossary terms appear in text: {present}/{len(scene.glossary)}")
    return errors


def build_scene_prompt_contexts(
    scene: SyntheticScene,
    english_context_paragraphs: Sequence[str],
    *,
    max_chunk_chars: int = 1200,
    max_chunk_paragraphs: int = 6,
    rolling_tail: int = 3,
) -> list[tuple[ChunkContext, str]]:
    """Slice a validated SyntheticScene into sequential ChunkContexts with EN prev_tail."""
    if len(english_context_paragraphs) != len(scene.paragraphs):
        raise ValueError(
            f"Context paragraph count mismatch for {scene.scene_id!r}: "
            f"{len(english_context_paragraphs)} != {len(scene.paragraphs)}"
        )
    chunks = chunk_paragraphs(
        scene.paragraphs,
        max_chars=max_chunk_chars,
        max_paragraphs=max_chunk_paragraphs,
    )
    out: list[tuple[ChunkContext, str]] = []
    for c_idx, (offset, chunk) in enumerate(chunks):
        tail_start = max(0, offset - rolling_tail)
        prev_tail = tuple(english_context_paragraphs[tail_start:offset]) if rolling_tail > 0 and offset > 0 else ()
        active_glos = filter_active_glossary(scene.glossary, chunk)
        ctx = ChunkContext(
            case_id=scene.scene_id,
            chunk_index=c_idx,
            source_paragraphs=tuple(chunk),
            prev_tail=prev_tail,
            glossary=tuple(active_glos),
            prev_summary=scene.prev_summary,
            source_lang=SourceLang.KO,
            genre=scene.genre,
        )
        out.append((ctx, "murim_continuity"))
    return out


def generate_one_scene_prompts(
    blueprint: SceneBlueprint,
    *,
    backend: ChatBackend,
    max_retries: int = 2,
    max_chunk_chars: int = 1200,
    max_chunk_paragraphs: int = 6,
    rolling_tail: int = 3,
) -> tuple[list[tuple[ChunkContext, str]], dict[str, Any]]:
    """Generate, verify, build EN prev_tail context, and chunk one blueprint scene."""
    last_errors: list[str] = []
    scene: SyntheticScene | None = None
    for attempt in range(max_retries + 1):
        msgs = build_scene_generation_messages(blueprint)
        if attempt > 0 and last_errors:
            msgs[1]["content"] += f"\n\nFix these issues from the previous attempt: {'; '.join(last_errors)}"
        raw = backend.complete(msgs[0]["content"], msgs[1]["content"])
        try:
            cand = parse_synthetic_scene_json(raw, blueprint)
            errs = verify_synthetic_scene(cand)
            if not errs:
                scene = cand
                break
            last_errors = errs
        except (json.JSONDecodeError, ValueError) as exc:
            last_errors = [str(exc)]

    if scene is None:
        raise RuntimeError(
            f"Failed to generate valid scene {blueprint.scene_id!r} after {max_retries + 1} attempts: {last_errors}"
        )

    # Call 2: translate ONLY to supply realistic EN prev_tail for chunks c1..cN (never DPO targets).
    tl_cfg = TranslateConfig(
        max_chunk_chars=max_chunk_chars,
        max_chunk_paragraphs=max_chunk_paragraphs,
        rolling_tail_paragraphs=rolling_tail,
        source_lang=SourceLang.KO,
        genre=scene.genre,
    )
    tl_res = translate_paragraphs(
        scene.paragraphs,
        backend,
        glossary=scene.glossary,
        prev_summary=scene.prev_summary,
        config=tl_cfg,
    )
    en_paras = tl_res.translations
    if len(en_paras) != len(scene.paragraphs):
        raise RuntimeError(
            f"Context translation mismatch for {scene.scene_id!r}: {len(en_paras)} != {len(scene.paragraphs)}"
        )

    prompt_pairs = build_scene_prompt_contexts(
        scene,
        en_paras,
        max_chunk_chars=max_chunk_chars,
        max_chunk_paragraphs=max_chunk_paragraphs,
        rolling_tail=rolling_tail,
    )
    meta = {
        "scene_id": scene.scene_id,
        "genre": scene.genre,
        "paragraphs": len(scene.paragraphs),
        "glossary_entries": len(scene.glossary),
        "chunks": len(prompt_pairs),
        "with_prev_tail": sum(1 for ctx, _d in prompt_pairs if ctx.prev_tail),
        "with_glossary": sum(1 for ctx, _d in prompt_pairs if ctx.glossary),
        "tl_warnings": len(tl_res.warnings),
    }
    return prompt_pairs, meta


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate original Korean murim/fantasy/gate continuity prompts."
    )
    parser.add_argument(
        "--output-jsonl",
        default=str(_REPO_ROOT / "data" / "v8_think_dpo" / "murim_continuity_prompts.jsonl"),
    )
    parser.add_argument(
        "--summary-json",
        default=str(_REPO_ROOT / "data" / "v8_think_dpo" / "murim_continuity_prompts_summary.json"),
    )
    parser.add_argument(
        "--state-jsonl",
        default=str(_REPO_ROOT / "data" / "v8_think_dpo" / "murim_continuity_state.jsonl"),
    )
    parser.add_argument("--num-scenes", type=int, default=18)
    parser.add_argument("--model", default="gemini-4-neon")
    parser.add_argument("--thinking-level", default="low", choices=["low", "medium", "high"])
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max-output-tokens", type=int, default=4096)
    parser.add_argument("--max-workers", type=int, default=6)
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--env-file", default=str(_REPO_ROOT / ".env"))
    args = parser.parse_args(argv)

    from google import genai

    blueprints = SCENE_BLUEPRINTS[: max(1, min(args.num_scenes, len(SCENE_BLUEPRINTS)))]
    out_path = Path(args.output_jsonl)
    state_path = Path(args.state_jsonl)
    sum_path = Path(args.summary_json)
    for p in (out_path, state_path, sum_path):
        p.parent.mkdir(parents=True, exist_ok=True)

    done_ids: set[str] = set()
    existing_states: list[dict[str, Any]] = []
    if args.resume and state_path.is_file():
        for line in state_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            st = json.loads(line)
            done_ids.add(str(st["scene_id"]))
            existing_states.append(st)
    elif not args.resume:
        for p in (out_path, state_path):
            if p.is_file():
                p.unlink()

    pending = [bp for bp in blueprints if bp.scene_id not in done_ids]
    print(f"[murim-prompts] Done={len(done_ids)} | Pending={len(pending)}/{len(blueprints)}", flush=True)

    holdout_texts = load_all_holdout_texts(_REPO_ROOT)
    for seed_name in ("ko_webnovel_train_seed.jsonl", "ko_webnovel_train_seed_v2.jsonl"):
        sp = _REPO_ROOT / "benchmarks" / seed_name
        if sp.is_file():
            for line in sp.read_text(encoding="utf-8-sig").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("type") == "segment" and row.get("raw"):
                    holdout_texts.append(str(row["raw"]))

    t0 = time.perf_counter()
    new_states: list[dict[str, Any]] = []
    io_lock = threading.Lock()
    backend: _GeminiInteractionsBackend | None = None

    if pending:
        api_key = load_api_key(Path(args.env_file))
        client = genai.Client(api_key=api_key)
        backend = _GeminiInteractionsBackend(
            client,
            args.model,
            max_output_tokens=args.max_output_tokens,
            thinking_level=args.thinking_level,
            temperature=args.temperature,
        )

        with out_path.open("a", encoding="utf-8") as fout, state_path.open("a", encoding="utf-8") as fstate:
            def _worker(bp: SceneBlueprint) -> dict[str, Any]:
                pairs, meta = generate_one_scene_prompts(
                    bp,
                    backend=backend,
                    max_retries=args.max_retries,
                )
                assert_no_prompt_leakage(pairs, holdout_texts)
                with io_lock:
                    for ctx, dom in pairs:
                        fout.write(json.dumps(serialize_chunk_context(ctx, domain=dom), ensure_ascii=False) + "\n")
                    fout.flush()
                    fstate.write(json.dumps(meta, ensure_ascii=False) + "\n")
                    fstate.flush()
                return meta

            with ThreadPoolExecutor(max_workers=max(1, args.max_workers)) as pool:
                futs = [pool.submit(_worker, bp) for bp in pending]
                for idx, fut in enumerate(as_completed(futs), start=1):
                    st = fut.result()
                    new_states.append(st)
                    print(
                        f"  [{idx}/{len(pending)}] {st['scene_id']}: paras={st['paragraphs']} "
                        f"chunks={st['chunks']} tail={st['with_prev_tail']} glos={st['with_glossary']}",
                        flush=True,
                    )

    # Re-verify full output file deterministically
    from build_dpo_prompts import deserialize_chunk_context

    all_rows = [
        json.loads(line)
        for line in out_path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
    all_pairs = [deserialize_chunk_context(r) for r in all_rows]
    assert_no_prompt_leakage(all_pairs, holdout_texts)

    with_tail = sum(1 for ctx, _d in all_pairs if ctx.prev_tail)
    with_glos = sum(1 for ctx, _d in all_pairs if ctx.glossary)
    fp_mean = (
        round(sum(first_person_ratio(ctx.source_paragraphs) for ctx, _d in all_pairs) / len(all_pairs), 4)
        if all_pairs
        else 0.0
    )
    summary = {
        "model": args.model,
        "scenes_completed": len(existing_states) + len(new_states),
        "total_prompts": len(all_pairs),
        "total_paragraphs": sum(len(ctx.source_paragraphs) for ctx, _d in all_pairs),
        "with_prev_tail": with_tail,
        "with_glossary": with_glos,
        "mean_first_person_ratio": fp_mean,
        "teacher_requests": int(getattr(backend, "request_count", 0)) if backend else 0,
        "teacher_input_tokens": int(getattr(backend, "input_tokens", 0)) if backend else 0,
        "teacher_output_tokens": int(getattr(backend, "output_tokens", 0)) if backend else 0,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    sum_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[murim-prompts] Done -> {out_path}\n{json.dumps(summary, indent=2)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
