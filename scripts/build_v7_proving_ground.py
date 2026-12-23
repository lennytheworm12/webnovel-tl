#!/usr/bin/env python3
"""Build and distill the scaled v7-ProvingGround non-thinking SFT dataset from Gemini 4 Neon."""

from __future__ import annotations

import argparse
import ast
import csv
import json
import random
import re
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
_SCRIPTS_DIR = Path(__file__).resolve().parent
for _p in (str(_SRC_DIR), str(_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from run_gemini_bench import _GeminiInteractionsBackend, load_api_key  # noqa: E402
from webnovel_tl import (  # noqa: E402
    ChatBackend,
    ChunkContext,
    GlossaryEntry,
    SFTExample,
    SourceLang,
    TranslateConfig,
    assert_no_eval_leakage,
    assert_valid_sft_example,
    load_jsonl,
    load_sft_jsonl,
    score_rollout,
    translate_paragraphs,
)
from webnovel_tl.dataset import verify_sft_example  # noqa: E402
from webnovel_tl.judge import DEFAULT_DECISION_MODEL, DecisionBackend, GeminiDecisionBackend  # noqa: E402
from webnovel_tl.rl_env import format_numbered_chunk  # noqa: E402
from webnovel_tl.translate import (  # noqa: E402
    build_translation_messages,
    chunk_paragraphs,
    filter_active_glossary,
)

BRYAN_V7_DATASETS: tuple[tuple[str, str], ...] = (
    ("high_water_mark", "Bryan35406/high-water-mark"),
    ("buoys", "Bryan35406/buoys"),
    ("nykh", "Bryan35406/nykh"),
    ("agi_trilogy", "Bryan35406/agi-trilogy"),
    ("the_voice", "Bryan35406/the-voice"),
    ("fable_eightsday", "Bryan35406/fable-novel-eightsday"),
)

_WS_RE = re.compile(r"\s+")
_SAFE_ID_RE = re.compile(r"[^A-Za-z0-9._-]+")
_HANGUL_RE = re.compile(r"[\uac00-\ud7a3]")
_URL_RE = re.compile(r"(?:https?://|www\.)", re.IGNORECASE)
_HTML_TAG_RE = re.compile(r"<[a-zA-Z][^>]*>")
_STAGE_CUE_KO_RE = re.compile(r"[\(\[](?:박수|웃음|음악|환호|박수\s*소리|노래|한숨|울음|기침)[\)\]]")
_MD_HEADER_RE = re.compile(r"^\s*#{1,6}\s*")
_MD_RULE_RE = re.compile(r"^\s*(?:\*{3,}|-{3,}|_{3,}|={3,})\s*$")
_MD_IMAGE_RE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_CHAT_SLANG_RE = re.compile(r"(?:ㅋㅋ+|ㅎㅎ+|ㅠㅠ+|ㅜㅜ+|ㄷㄷ+|ㅇㅇ+|;;+|\^\^|~)")
_LEADING_SPEAKER_RE = re.compile(r"^\s*(?:>\s*|[A-Za-z가-힣]{1,12}\s*:\s*)$")


@dataclass(frozen=True)
class SourceScene:
    """Single clean Korean scene ready for sequential or chunked Neon distillation."""

    bucket: str
    scene_id: str
    genre: str
    rolling_tail: int
    paragraphs: tuple[str, ...]
    max_chunk_chars: int = 1200
    max_chunk_paragraphs: int = 6

    def expected_chunks(self) -> int:
        return len(
            chunk_paragraphs(
                self.paragraphs,
                max_chars=self.max_chunk_chars,
                max_paragraphs=self.max_chunk_paragraphs,
            )
        )


def _norm_ws(text: str) -> str:
    return _WS_RE.sub(" ", text).strip()


def _safe_id(raw_id: str) -> str:
    return _SAFE_ID_RE.sub("_", raw_id).strip("_") or "scene"


def _build_holdout_index(holdout_texts: Sequence[str]) -> tuple[set[str], list[str]]:
    holdout_norm = {_norm_ws(t) for t in holdout_texts if t and t.strip()}
    holdout_substrings = [h for h in holdout_norm if len(h) >= 8]
    return holdout_norm, holdout_substrings


def _is_holdout_leak(
    norm_text: str, holdout_norm: set[str], holdout_substrings: Sequence[str]
) -> bool:
    if norm_text in holdout_norm:
        return True
    return any(sub in norm_text for sub in holdout_substrings)


def load_all_holdout_texts(
    repo_root: Path, private_eval: Path | None = None
) -> list[str]:
    """Collect all held-out eval Korean source paragraphs without logging private text."""
    holdout_texts: list[str] = []
    candidates: list[Path] = [
        repo_root / "benchmarks" / "ko_webnovel_stress.jsonl",
        repo_root / "benchmarks" / "ko_long_context_continuity.jsonl",
    ]
    ood_dir = repo_root / "data" / "eval_packs" / "ood_v1"
    if ood_dir.is_dir():
        candidates.extend(sorted(ood_dir.glob("*.jsonl")))
    data_dir = repo_root / "data"
    if data_dir.is_dir():
        candidates.extend(sorted(data_dir.glob("*_ch*.jsonl")))
    if private_eval is not None and private_eval.is_file():
        candidates.append(private_eval)

    seen_paths: set[Path] = set()
    for path in candidates:
        resolved = path.resolve()
        if resolved in seen_paths or not path.is_file():
            continue
        seen_paths.add(resolved)
        doc = load_jsonl(path.read_text(encoding="utf-8-sig"))
        holdout_texts.extend(seg.raw for seg in doc.segments)
    return holdout_texts


def _load_domain_glossary(repo_root: Path) -> tuple[GlossaryEntry, ...]:
    entries: list[GlossaryEntry] = []
    seen_src: set[str] = set()
    for fname in ("ko_webnovel_train_seed.jsonl", "ko_webnovel_train_seed_v2.jsonl"):
        p = repo_root / "benchmarks" / fname
        if not p.is_file():
            continue
        doc = load_jsonl(p.read_text(encoding="utf-8-sig"))
        for g in doc.glossary:
            if g.category == "character" or g.source in seen_src:
                continue
            seen_src.add(g.source)
            entries.append(g)
    return tuple(entries)


def clean_korean_line(
    text: str,
    *,
    strip_markdown: bool = False,
    reject_chat_slang: bool = False,
    min_hangul: int = 4,
    min_chars: int = 8,
    max_chars: int = 600,
) -> str | None:
    """Normalize and filter a raw Korean line or paragraph; return None if dirty."""
    if not isinstance(text, str):
        return None
    cleaned = text.strip()
    if not cleaned:
        return None

    if _URL_RE.search(cleaned) or _HTML_TAG_RE.search(cleaned) or _STAGE_CUE_KO_RE.search(cleaned):
        return None

    if strip_markdown:
        if _MD_RULE_RE.match(cleaned) or _MD_IMAGE_RE.search(cleaned):
            return None
        cleaned = _MD_HEADER_RE.sub("", cleaned)
        cleaned = _MD_LINK_RE.sub(r"\1", cleaned)
        cleaned = cleaned.replace("**", "").replace("__", "").strip()
    else:
        if _MD_HEADER_RE.match(cleaned) or _MD_RULE_RE.match(cleaned):
            return None

    if cleaned.startswith(">"):
        cleaned = cleaned.lstrip(">").strip()
    cleaned = _norm_ws(cleaned)
    if not cleaned or _LEADING_SPEAKER_RE.match(cleaned):
        return None
    if len(cleaned) < min_chars or len(cleaned) > max_chars:
        return None
    if len(_HANGUL_RE.findall(cleaned)) < min_hangul:
        return None
    if reject_chat_slang and _CHAT_SLANG_RE.search(cleaned):
        return None
    return cleaned


def build_aihub_drama_scenes(
    rows: Iterable[Mapping[str, Any]],
    *,
    holdout_texts: Sequence[str] = (),
    holdout_norm: set[str] | None = None,
    target_chunks: int = 900,
    chunk_size: int = 6,
    seed: int = 2027,
) -> list[SourceScene]:
    """Build independent 6-line modern drama scenes from AIHub source=71382 train rows."""
    h_norm, h_subs = (
        (holdout_norm, [h for h in holdout_norm if len(h) >= 8])
        if holdout_norm is not None
        else _build_holdout_index(holdout_texts)
    )
    seen_ko: set[str] = set()
    clean_lines: list[str] = []
    for row in rows:
        if str(row.get("source", "")).strip() != "71382":
            continue
        cleaned = clean_korean_line(
            str(row.get("ko") or ""),
            min_chars=18,
            max_chars=300,
            min_hangul=5,
        )
        if not cleaned:
            continue
        if _is_holdout_leak(cleaned, h_norm, h_subs):
            continue
        if cleaned in seen_ko:
            continue
        seen_ko.add(cleaned)
        clean_lines.append(cleaned)

    rng = random.Random(seed)
    rng.shuffle(clean_lines)

    scenes: list[SourceScene] = []
    max_lines = target_chunks * chunk_size
    for idx, start in enumerate(range(0, min(len(clean_lines), max_lines), chunk_size)):
        group = clean_lines[start : start + chunk_size]
        if len(group) < chunk_size:
            break
        scenes.append(
            SourceScene(
                bucket="aihub_drama",
                scene_id=f"drama_{idx:05d}",
                genre="drama_dialogue",
                rolling_tail=0,
                paragraphs=tuple(group),
                max_chunk_paragraphs=chunk_size,
            )
        )
    return scenes


def _group_sentences_into_paragraphs(
    sentences: Sequence[str],
    *,
    min_para_chars: int = 70,
    max_para_chars: int = 260,
    max_sentences: int = 3,
) -> list[str]:
    paragraphs: list[str] = []
    buf: list[str] = []
    buf_len = 0
    for sent in sentences:
        add_len = len(sent) + (1 if buf else 0)
        if buf and (buf_len + add_len > max_para_chars or len(buf) >= max_sentences):
            paragraphs.append(" ".join(buf))
            buf = [sent]
            buf_len = len(sent)
        else:
            buf.append(sent)
            buf_len += add_len
            if buf_len >= min_para_chars and len(buf) >= 2:
                paragraphs.append(" ".join(buf))
                buf = []
                buf_len = 0
    if buf:
        if paragraphs and buf_len < min_para_chars and len(paragraphs[-1]) + 1 + buf_len <= max_para_chars + 40:
            paragraphs[-1] = f"{paragraphs[-1]} {' '.join(buf)}"
        else:
            paragraphs.append(" ".join(buf))
    return paragraphs


def build_ted_narrative_scenes(
    rows: Iterable[Mapping[str, Any]],
    *,
    holdout_texts: Sequence[str] = (),
    holdout_norm: set[str] | None = None,
    target_chunks: int = 650,
    chunk_size: int = 6,
    paras_per_scene: int = 24,
) -> list[SourceScene]:
    """Build continuous narrative scenes from sequential TED KO lines without bridging gaps."""
    h_norm, h_subs = (
        (holdout_norm, [h for h in holdout_norm if len(h) >= 8])
        if holdout_norm is not None
        else _build_holdout_index(holdout_texts)
    )
    runs: list[list[str]] = []
    cur_run: list[str] = []
    seen_runs: set[str] = set()

    for row in rows:
        raw_ko = str(row.get("korean") or row.get("ko") or "")
        cleaned = clean_korean_line(raw_ko, min_chars=8, max_chars=350, min_hangul=4)
        if not cleaned or _is_holdout_leak(cleaned, h_norm, h_subs):
            if len(cur_run) >= 12:
                runs.append(cur_run)
            cur_run = []
            continue
        cur_run.append(cleaned)
    if len(cur_run) >= 12:
        runs.append(cur_run)

    scenes: list[SourceScene] = []
    total_chunks = 0
    for run in runs:
        paras = _group_sentences_into_paragraphs(run)
        if len(paras) < chunk_size:
            continue
        for start in range(0, len(paras), paras_per_scene):
            sub_paras = paras[start : start + paras_per_scene]
            if len(sub_paras) < chunk_size:
                if scenes and scenes[-1].bucket == "ted_narrative" and len(scenes[-1].paragraphs) + len(sub_paras) <= paras_per_scene + 5:
                    merged = scenes[-1].paragraphs + tuple(sub_paras)
                    old_chunks = scenes[-1].expected_chunks()
                    updated = SourceScene(
                        bucket="ted_narrative",
                        scene_id=scenes[-1].scene_id,
                        genre="spoken_narrative",
                        rolling_tail=3,
                        paragraphs=merged,
                        max_chunk_paragraphs=chunk_size,
                    )
                    scenes[-1] = updated
                    total_chunks += updated.expected_chunks() - old_chunks
                break
            sig = " ".join(sub_paras[:2])
            if sig in seen_runs:
                continue
            seen_runs.add(sig)
            scene = SourceScene(
                bucket="ted_narrative",
                scene_id=f"ted_{len(scenes):05d}",
                genre="spoken_narrative",
                rolling_tail=3,
                paragraphs=tuple(sub_paras),
                max_chunk_paragraphs=chunk_size,
            )
            scenes.append(scene)
            total_chunks += scene.expected_chunks()
            if total_chunks >= target_chunks:
                return scenes
    return scenes


def build_bryan_clean_scenes(
    dataset_rows_by_tag: Sequence[tuple[str, Sequence[Mapping[str, Any]]]],
    *,
    holdout_texts: Sequence[str] = (),
    holdout_norm: set[str] | None = None,
    target_chunks: int = 450,
    chunk_size: int = 6,
) -> list[SourceScene]:
    """Build clean continuous literary fiction scenes from Bryan35406 Korean texts only."""
    h_norm, h_subs = (
        (holdout_norm, [h for h in holdout_norm if len(h) >= 8])
        if holdout_norm is not None
        else _build_holdout_index(holdout_texts)
    )
    tag_runs: dict[str, list[SourceScene]] = {}

    for tag, rows in dataset_rows_by_tag:
        bucket_scenes: list[SourceScene] = []
        for r_idx, row in enumerate(rows):
            ko_raw = row.get("ko")
            if not isinstance(ko_raw, str):
                continue
            raw_paras = [p.strip() for p in ko_raw.split("\n\n") if p.strip()]
            cur_paras: list[str] = []
            sub_idx = 0
            for raw_p in raw_paras:
                cleaned = clean_korean_line(
                    raw_p,
                    strip_markdown=True,
                    min_chars=15,
                    max_chars=600,
                    min_hangul=6,
                )
                if not cleaned or _is_holdout_leak(cleaned, h_norm, h_subs):
                    if len(cur_paras) >= 2:
                        base_id = _safe_id(str(row.get("id") or f"{tag}_{r_idx:03d}"))
                        bucket_scenes.append(
                            SourceScene(
                                bucket="bryan_fiction",
                                scene_id=f"{tag}_{base_id}_s{sub_idx:02d}",
                                genre="literary_fiction",
                                rolling_tail=3,
                                paragraphs=tuple(cur_paras),
                                max_chunk_paragraphs=chunk_size,
                            )
                        )
                        sub_idx += 1
                    cur_paras = []
                    continue
                cur_paras.append(cleaned)
            if len(cur_paras) >= 2:
                base_id = _safe_id(str(row.get("id") or f"{tag}_{r_idx:03d}"))
                bucket_scenes.append(
                    SourceScene(
                        bucket="bryan_fiction",
                        scene_id=f"{tag}_{base_id}_s{sub_idx:02d}",
                        genre="literary_fiction",
                        rolling_tail=3,
                        paragraphs=tuple(cur_paras),
                        max_chunk_paragraphs=chunk_size,
                    )
                )
        tag_runs[tag] = bucket_scenes

    # Round-robin across Bryan works so no single story dominates
    ordered: list[SourceScene] = []
    total_chunks = 0
    idx = 0
    while total_chunks < target_chunks:
        progressed = False
        for tag, _ in dataset_rows_by_tag:
            cand_list = tag_runs.get(tag, [])
            if idx < len(cand_list):
                sc = cand_list[idx]
                ordered.append(sc)
                total_chunks += sc.expected_chunks()
                progressed = True
                if total_chunks >= target_chunks:
                    break
        if not progressed:
            break
        idx += 1
    return ordered


def _parse_turns(raw: Any) -> list[str]:
    if isinstance(raw, list):
        return [str(x) for x in raw]
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return []
        try:
            parsed = ast.literal_eval(text)
            if isinstance(parsed, list):
                return [str(x) for x in parsed]
        except (ValueError, SyntaxError):
            return []
    return []


def build_multisession_dialogue_scenes(
    rows: Iterable[Mapping[str, Any]],
    *,
    holdout_texts: Sequence[str] = (),
    holdout_norm: set[str] | None = None,
    target_chunks: int = 400,
    chunk_size: int = 6,
) -> list[SourceScene]:
    """Build clean multi-turn Korean dialogue scenes from session2 and tail of session1."""
    h_norm, h_subs = (
        (holdout_norm, [h for h in holdout_norm if len(h) >= 8])
        if holdout_norm is not None
        else _build_holdout_index(holdout_texts)
    )
    scenes: list[SourceScene] = []
    seen_heads: set[str] = set()
    total_chunks = 0

    for row_idx, row in enumerate(rows):
        # Prefer session2 first (avoids persona intro boilerplate), then session1 after turn 2
        session_specs = [
            ("s2", _parse_turns(row.get("session2"))),
            ("s1", _parse_turns(row.get("session1"))[3:]),
        ]
        for s_tag, turns in session_specs:
            cur_turns: list[str] = []
            for turn in turns:
                cleaned = clean_korean_line(
                    turn,
                    reject_chat_slang=True,
                    min_chars=15,
                    max_chars=220,
                    min_hangul=5,
                )
                if not cleaned or _is_holdout_leak(cleaned, h_norm, h_subs):
                    if len(cur_turns) >= chunk_size:
                        break
                    cur_turns = []
                    continue
                cur_turns.append(cleaned)
            if len(cur_turns) < chunk_size:
                continue
            head_sig = " ".join(cur_turns[:3])
            if head_sig in seen_heads:
                continue
            seen_heads.add(head_sig)
            usable = tuple(cur_turns[: min(len(cur_turns), chunk_size * 2)])
            sc = SourceScene(
                bucket="multisession_dialogue",
                scene_id=f"ms_{row_idx:06d}_{s_tag}",
                genre="drama_dialogue",
                rolling_tail=3,
                paragraphs=usable,
                max_chunk_paragraphs=chunk_size,
            )
            scenes.append(sc)
            total_chunks += sc.expected_chunks()
            if total_chunks >= target_chunks:
                return scenes
    return scenes


def interleave_scenes_by_bucket(scenes: Sequence[SourceScene]) -> list[SourceScene]:
    """Round-robin interleave scenes across buckets so capped runs stay balanced."""
    by_bucket: dict[str, list[SourceScene]] = {}
    for sc in scenes:
        by_bucket.setdefault(sc.bucket, []).append(sc)
    buckets = list(by_bucket.keys())
    out: list[SourceScene] = []
    idx = 0
    while True:
        added = False
        for b in buckets:
            items = by_bucket[b]
            if idx < len(items):
                out.append(items[idx])
                added = True
        if not added:
            break
        idx += 1
    return out


def distill_scene_to_sft(
    scene: SourceScene,
    *,
    tl_backend: ChatBackend,
    judge_backend: DecisionBackend | None,
    min_reward_drama: float = 62.0,
    min_reward_prose: float = 68.0,
    glossary: Sequence[GlossaryEntry] = (),
) -> tuple[list[SFTExample], dict[str, Any]]:
    """Translate one SourceScene sequentially via Neon, score/gate chunks, and return verified SFTExamples."""
    cfg = TranslateConfig(
        max_chunk_chars=scene.max_chunk_chars,
        max_chunk_paragraphs=scene.max_chunk_paragraphs,
        rolling_tail_paragraphs=scene.rolling_tail,
        source_lang=SourceLang.KO,
        genre=scene.genre,
        concise_thinking_hint=False,
    )
    tl_res = translate_paragraphs(
        scene.paragraphs,
        tl_backend,
        glossary=glossary,
        config=cfg,
    )
    chunks = chunk_paragraphs(
        scene.paragraphs,
        max_chars=scene.max_chunk_chars,
        max_paragraphs=scene.max_chunk_paragraphs,
    )

    min_reward = min_reward_drama if scene.rolling_tail == 0 else min_reward_prose
    kept: list[SFTExample] = []
    dropped_gates = 0
    dropped_reward = 0
    dropped_align = 0
    rewards: list[float] = []
    violations_ctr: Counter[str] = Counter()

    for c_idx, (start_idx, chunk_ko) in enumerate(chunks):
        chunk_warn = sum(1 for w in tl_res.warnings if w.startswith(f"Chunk {c_idx}:"))
        chunk_en = [
            _norm_ws(t) for t in tl_res.translations[start_idx : start_idx + len(chunk_ko)]
        ]
        if chunk_warn > 0:
            dropped_align += 1
            violations_ctr["alignment_warning"] += 1
            continue

        if scene.rolling_tail > 0 and start_idx > 0:
            lo = max(0, start_idx - scene.rolling_tail)
            prev_tail = tuple(
                _norm_ws(t)
                for t in tl_res.translations[lo:start_idx]
                if t and t.strip()
            )
        else:
            prev_tail = ()

        active_glossary = filter_active_glossary(glossary, chunk_ko)
        ctx = ChunkContext(
            case_id=f"{scene.bucket}_{scene.scene_id}",
            chunk_index=c_idx,
            source_paragraphs=tuple(chunk_ko),
            prev_tail=prev_tail,
            glossary=active_glossary,
            source_lang=SourceLang.KO,
            genre=scene.genre,
        )
        bd = score_rollout(
            ctx,
            chunk_en,
            backend=judge_backend,
            alignment_warnings=0,
        )
        rewards.append(bd.total_reward)

        if not bd.hard_gates.passed:
            dropped_gates += 1
            for v in bd.hard_gates.violations:
                violations_ctr[v] += 1
            continue

        if bd.total_reward < min_reward:
            dropped_reward += 1
            continue

        sys_prompt, usr_prompt = build_translation_messages(
            chunk_ko,
            active_glossary=active_glossary,
            rolling_tail=prev_tail,
            source_lang=SourceLang.KO,
            genre=scene.genre,
            concise_thinking_hint=False,
        )
        ex = SFTExample(
            example_id=f"v7:{scene.bucket}:{scene.scene_id}:c{c_idx:02d}",
            source=f"v7_neon_{scene.bucket}",
            system_prompt=sys_prompt,
            user_prompt=usr_prompt,
            assistant_response=format_numbered_chunk(chunk_en),
            paragraph_count=len(chunk_ko),
            active_glossary_count=len(active_glossary),
            reasoning="",
        )
        sft_viol = verify_sft_example(ex)
        if sft_viol:
            dropped_gates += 1
            violations_ctr["sft_verify_failed"] += 1
            continue
        assert_valid_sft_example(ex)
        kept.append(ex)

    stats = {
        "bucket": scene.bucket,
        "scene_id": scene.scene_id,
        "total_chunks": len(chunks),
        "kept": len(kept),
        "dropped_align": dropped_align,
        "dropped_gates": dropped_gates,
        "dropped_reward": dropped_reward,
        "rewards": rewards,
        "mean_reward": round(sum(rewards) / len(rewards), 2) if rewards else 0.0,
        "gate_violations": dict(violations_ctr),
    }
    return kept, stats


def _example_to_record(ex: SFTExample) -> dict[str, Any]:
    return {
        "example_id": ex.example_id,
        "source": ex.source,
        "system_prompt": ex.system_prompt,
        "user_prompt": ex.user_prompt,
        "assistant_response": ex.assistant_response,
        "paragraph_count": ex.paragraph_count,
        "active_glossary_count": ex.active_glossary_count,
    }


def _download_v7_hf_sources() -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[tuple[str, list[dict[str, Any]]]],
    list[dict[str, Any]],
]:
    """Download all 4 v7 source corpora without requiring the HuggingFace `datasets` package."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()

    print("[download] Fetching AIHub train.csv (source=71382 filter)...", flush=True)
    aihub_path = hf_hub_download(
        repo_id="traintogpb/aihub-koen-translation-integrated-base-1m",
        repo_type="dataset",
        filename="train.csv",
    )
    aihub_71382: list[dict[str, Any]] = []
    with Path(aihub_path).open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if str(row.get("source", "")).strip() == "71382":
                aihub_71382.append({"source": "71382", "ko": row.get("ko") or ""})

    print("[download] Fetching TED talks train.json...", flush=True)
    ted_path = hf_hub_download(
        repo_id="msarmi9/korean-english-multitarget-ted-talks-task",
        repo_type="dataset",
        filename="train.json",
    )
    ted_rows: list[dict[str, Any]] = []
    with Path(ted_path).open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                obj = json.loads(line)
                ted_rows.append({"korean": obj.get("korean") or ""})

    print("[download] Fetching Bryan35406 Korean texts...", flush=True)
    bryan_rows: list[tuple[str, list[dict[str, Any]]]] = []
    for tag, repo_id in BRYAN_V7_DATASETS:
        p = hf_hub_download(repo_id=repo_id, repo_type="dataset", filename="parallel.jsonl")
        rows = [
            json.loads(line)
            for line in Path(p).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        bryan_rows.append((tag, rows))

    print("[download] Fetching nayohan/141_korean_multi_session_dialogue parquet...", flush=True)
    nayohan_files = [
        f
        for f in api.list_repo_files(
            repo_id="nayohan/141_korean_multi_session_dialogue", repo_type="dataset"
        )
        if f.endswith(".parquet") and "train" in f
    ]
    if not nayohan_files:
        raise RuntimeError("No train parquet found in nayohan/141_korean_multi_session_dialogue")
    parquet_path = hf_hub_download(
        repo_id="nayohan/141_korean_multi_session_dialogue",
        repo_type="dataset",
        filename=sorted(nayohan_files)[0],
    )
    table = pq.read_table(parquet_path, columns=["session1", "session2"])
    ms_rows = table.to_pylist()
    return aihub_71382, ted_rows, bryan_rows, ms_rows


def _build_summary(
    *,
    examples: Sequence[SFTExample],
    state_records: Sequence[Mapping[str, Any]],
    tl_backend: Any | None,
    judge_backend: Any | None,
    elapsed_s: float,
    model: str,
    judge_model: str,
    min_reward_drama: float,
    min_reward_prose: float,
) -> dict[str, Any]:
    bucket_stats: dict[str, dict[str, Any]] = {}
    all_rewards: list[float] = []
    violations: Counter[str] = Counter()
    total_chunks = 0
    total_kept = 0

    for st in state_records:
        b = str(st.get("bucket") or "unknown")
        bs = bucket_stats.setdefault(
            b,
            {
                "scenes": 0,
                "total_chunks": 0,
                "kept_chunks": 0,
                "dropped_align": 0,
                "dropped_gates": 0,
                "dropped_reward": 0,
                "rewards": [],
            },
        )
        bs["scenes"] += 1
        bs["total_chunks"] += int(st.get("total_chunks", 0))
        bs["kept_chunks"] += int(st.get("kept", 0))
        bs["dropped_align"] += int(st.get("dropped_align", 0))
        bs["dropped_gates"] += int(st.get("dropped_gates", 0))
        bs["dropped_reward"] += int(st.get("dropped_reward", 0))
        rs = [float(x) for x in st.get("rewards", [])]
        bs["rewards"].extend(rs)
        all_rewards.extend(rs)
        total_chunks += int(st.get("total_chunks", 0))
        total_kept += int(st.get("kept", 0))
        for k, v in st.get("gate_violations", {}).items():
            violations[k] += int(v)

    by_bucket_out: dict[str, dict[str, Any]] = {}
    for b, bs in sorted(bucket_stats.items()):
        tc = bs["total_chunks"]
        kc = bs["kept_chunks"]
        rs = bs["rewards"]
        by_bucket_out[b] = {
            "scenes": bs["scenes"],
            "total_chunks": tc,
            "kept_chunks": kc,
            "keep_rate_pct": round(kc / tc * 100.0, 2) if tc else 0.0,
            "dropped_align": bs["dropped_align"],
            "dropped_gates": bs["dropped_gates"],
            "dropped_reward": bs["dropped_reward"],
            "mean_reward": round(sum(rs) / len(rs), 2) if rs else 0.0,
        }

    neon_in = int(getattr(tl_backend, "input_tokens", 0)) if tl_backend else 0
    neon_out = int(getattr(tl_backend, "output_tokens", 0)) if tl_backend else 0
    judge_in = int(getattr(judge_backend, "total_input_tokens", 0)) if judge_backend else 0
    est_judge_cost = round((judge_in / 1_000_000) * 0.10, 4)

    return {
        "model": model,
        "judge_model": judge_model,
        "min_reward_drama": min_reward_drama,
        "min_reward_prose": min_reward_prose,
        "scenes_processed": len(state_records),
        "total_source_chunks": total_chunks,
        "kept_examples": len(examples),
        "kept_chunks_reported": total_kept,
        "keep_rate_pct": round(total_kept / total_chunks * 100.0, 2) if total_chunks else 0.0,
        "mean_reward_all": round(sum(all_rewards) / len(all_rewards), 2) if all_rewards else 0.0,
        "gate_violations": dict(violations),
        "by_bucket": by_bucket_out,
        "teacher_requests": int(getattr(tl_backend, "request_count", 0)) if tl_backend else 0,
        "teacher_input_tokens": neon_in,
        "teacher_output_tokens": neon_out,
        "judge_requests": int(getattr(judge_backend, "request_count", 0)) if judge_backend else 0,
        "judge_input_tokens": judge_in,
        "est_judge_cost_usd": est_judge_cost,
        "elapsed_s": round(elapsed_s, 1),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Distill scaled non-thinking v7-ProvingGround SFT corpus from Gemini 4 Neon."
    )
    parser.add_argument(
        "--output-jsonl",
        default=str(_REPO_ROOT / "data" / "v7_proving_ground" / "v7_sft_clean.jsonl"),
    )
    parser.add_argument(
        "--state-jsonl",
        default=str(_REPO_ROOT / "data" / "v7_proving_ground" / "v7_sft_state.jsonl"),
    )
    parser.add_argument(
        "--summary-json",
        default=str(_REPO_ROOT / "data" / "v7_proving_ground" / "v7_sft_summary.json"),
    )
    parser.add_argument("--drama-chunks", type=int, default=900)
    parser.add_argument("--ted-chunks", type=int, default=650)
    parser.add_argument("--bryan-chunks", type=int, default=450)
    parser.add_argument("--dialogue-chunks", type=int, default=400)
    parser.add_argument("--limit-chunks", type=int, default=0, help="Optional balanced cap for pilot runs.")
    parser.add_argument("--model", default="gemini-4-neon")
    parser.add_argument("--thinking-level", default="low", choices=["low", "medium", "high"])
    parser.add_argument("--temperature", type=float, default=0.3)
    parser.add_argument("--max-output-tokens", type=int, default=4096)
    parser.add_argument("--judge-model", default=DEFAULT_DECISION_MODEL)
    parser.add_argument("--min-reward-drama", type=float, default=62.0)
    parser.add_argument("--min-reward-prose", type=float, default=68.0)
    parser.add_argument("--max-workers", type=int, default=10)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--private-eval", default=None)
    parser.add_argument("--env-file", default=str(_REPO_ROOT / ".env"))
    args = parser.parse_args(argv)

    from google import genai

    out_path = Path(args.output_jsonl)
    state_path = Path(args.state_jsonl)
    summary_path = Path(args.summary_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    priv_path = Path(args.private_eval) if args.private_eval else None
    holdout_texts = load_all_holdout_texts(_REPO_ROOT, private_eval=priv_path)
    holdout_norm, _ = _build_holdout_index(holdout_texts)
    glossary = _load_domain_glossary(_REPO_ROOT)

    aihub_rows, ted_rows, bryan_rows, ms_rows = _download_v7_hf_sources()

    drama_scenes = build_aihub_drama_scenes(
        aihub_rows, holdout_norm=holdout_norm, target_chunks=args.drama_chunks
    )
    ted_scenes = build_ted_narrative_scenes(
        ted_rows, holdout_norm=holdout_norm, target_chunks=args.ted_chunks
    )
    bryan_scenes = build_bryan_clean_scenes(
        bryan_rows, holdout_norm=holdout_norm, target_chunks=args.bryan_chunks
    )
    ms_scenes = build_multisession_dialogue_scenes(
        ms_rows, holdout_norm=holdout_norm, target_chunks=args.dialogue_chunks
    )

    all_scenes = interleave_scenes_by_bucket(
        [*drama_scenes, *ted_scenes, *bryan_scenes, *ms_scenes]
    )
    if args.limit_chunks > 0:
        selected: list[SourceScene] = []
        running = 0
        for sc in all_scenes:
            selected.append(sc)
            running += sc.expected_chunks()
            if running >= args.limit_chunks:
                break
        all_scenes = selected

    planned_chunks = sum(sc.expected_chunks() for sc in all_scenes)
    print(
        f"[plan] Scenes={len(all_scenes)} (~{planned_chunks} source chunks): "
        f"drama={sum(s.expected_chunks() for s in drama_scenes)}, "
        f"ted={sum(s.expected_chunks() for s in ted_scenes)}, "
        f"bryan={sum(s.expected_chunks() for s in bryan_scenes)}, "
        f"ms={sum(s.expected_chunks() for s in ms_scenes)}",
        flush=True,
    )

    done_scene_keys: set[tuple[str, str]] = set()
    existing_states: list[dict[str, Any]] = []
    if args.resume and state_path.is_file():
        for line in state_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            st = json.loads(line)
            done_scene_keys.add((str(st["bucket"]), str(st["scene_id"])))
            existing_states.append(st)
    elif not args.resume:
        if out_path.is_file():
            out_path.unlink()
        if state_path.is_file():
            state_path.unlink()

    pending = [
        sc for sc in all_scenes if (sc.bucket, sc.scene_id) not in done_scene_keys
    ]
    print(
        f"[resume] Already done: {len(done_scene_keys)} scenes | Remaining: {len(pending)} scenes",
        flush=True,
    )

    api_key = load_api_key(Path(args.env_file))
    tl_client = genai.Client(api_key=api_key)
    judge_client = genai.Client(api_key=api_key, http_options={"api_version": "v1beta"})
    tl_backend = _GeminiInteractionsBackend(
        tl_client,
        args.model,
        max_output_tokens=args.max_output_tokens,
        thinking_level=args.thinking_level,
        temperature=args.temperature,
    )
    judge_backend = GeminiDecisionBackend(judge_client, model=args.judge_model)

    io_lock = threading.Lock()
    t0 = time.perf_counter()
    new_states: list[dict[str, Any]] = []

    if pending:
        with out_path.open("a", encoding="utf-8") as f_out, state_path.open(
            "a", encoding="utf-8"
        ) as f_state:

            def _worker(sc: SourceScene) -> dict[str, Any]:
                kept_exs, st = distill_scene_to_sft(
                    sc,
                    tl_backend=tl_backend,
                    judge_backend=judge_backend,
                    min_reward_drama=args.min_reward_drama,
                    min_reward_prose=args.min_reward_prose,
                    glossary=glossary,
                )
                with io_lock:
                    for ex in kept_exs:
                        f_out.write(
                            json.dumps(
                                _example_to_record(ex), ensure_ascii=False, sort_keys=True
                            )
                            + "\n"
                        )
                    f_out.flush()
                    f_state.write(json.dumps(st, ensure_ascii=False) + "\n")
                    f_state.flush()
                return st

            with ThreadPoolExecutor(max_workers=max(1, args.max_workers)) as pool:
                futures = [pool.submit(_worker, sc) for sc in pending]
                for idx, fut in enumerate(as_completed(futures), start=1):
                    st = fut.result()
                    new_states.append(st)
                    if idx % 25 == 0 or idx == len(pending):
                        print(
                            f"  [progress] {idx}/{len(pending)} scenes | "
                            f"last={st['bucket']}/{st['scene_id']} "
                            f"({st['kept']}/{st['total_chunks']}, r={st['mean_reward']:.1f})",
                            flush=True,
                        )

    all_examples = (
        list(load_sft_jsonl(out_path.read_text(encoding="utf-8-sig")))
        if out_path.is_file() and out_path.read_text(encoding="utf-8-sig").strip()
        else []
    )
    assert_no_eval_leakage(all_examples, holdout_texts)

    summary = _build_summary(
        examples=all_examples,
        state_records=[*existing_states, *new_states],
        tl_backend=tl_backend,
        judge_backend=judge_backend,
        elapsed_s=time.perf_counter() - t0,
        model=args.model,
        judge_model=args.judge_model,
        min_reward_drama=args.min_reward_drama,
        min_reward_prose=args.min_reward_prose,
    )
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[done] Summary saved to {summary_path}:\n{json.dumps(summary, indent=2)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
