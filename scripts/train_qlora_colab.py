#!/usr/bin/env python3
"""Colab QLoRA fine-tuning and post-training evaluation for Korean webnovel translation."""

from __future__ import annotations

import argparse
import importlib.metadata
import inspect
import json
import os
import random
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

REPO_URL = "https://github.com/lennytheworm12/webnovel-tl-pipeline.git"
COLAB_REPO_DIR = Path("/content/webnovel-tl")
COLAB_BUNDLE_ZIP = Path("/content/webnovel_tl_bundle.zip")

for _cand_dir in (
    Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd() / "scripts",
    COLAB_REPO_DIR / "scripts",
):
    if (_cand_dir / "colab_model_utils.py").is_file() and str(_cand_dir) not in sys.path:
        sys.path.insert(0, str(_cand_dir))

from colab_model_utils import (  # noqa: E402
    DEFAULT_LORA_TARGET_MODULES,
    _compute_masked_causal_lm_loss,
    _format_eos_token_ids,
    _load_4bit_model,
    _needs_transformers_install,
    _normalize_token_ids,
    _parse_version_tuple,
    _prepare_kbit_model_for_training,
    _resolve_hf_token,
    _resolve_lora_rank_and_alpha,
    _resolve_lora_target_modules,
    _resolve_pad_token_id,
    _resolve_think_end_token_id,
    _set_use_cache,
    _should_add_special_tokens,
    _tokenize_prompt_and_full,
)

BRYAN_V3_DATASETS: tuple[tuple[str, str], ...] = (
    ("Bryan35406/nykh", "nykh"),
    ("Bryan35406/high-water-mark", "high_water_mark"),
)
BRYAN_V4_DATASETS: tuple[tuple[str, str], ...] = (
    ("Bryan35406/fable-novel-eightsday", "fable_eightsday"),
    ("Bryan35406/the-voice", "the_voice"),
    ("Bryan35406/agi-trilogy", "agi_trilogy"),
    ("Bryan35406/nykh", "nykh"),
    ("Bryan35406/buoys", "buoys"),
    ("Bryan35406/high-water-mark", "high_water_mark"),
)


def _bootstrap_environment() -> Path:
    """Ensure repo and QLoRA dependencies (transformers, peft, bitsandbytes, datasets) exist."""
    local_root = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()
    if (local_root / "benchmarks" / "ko_webnovel_stress.jsonl").is_file():
        repo_root = local_root
    elif COLAB_BUNDLE_ZIP.is_file():
        repo_root = COLAB_REPO_DIR
        print(f"[setup] Extracting {COLAB_BUNDLE_ZIP} into {repo_root}...", flush=True)
        repo_root.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(COLAB_BUNDLE_ZIP, "r") as zf:
            zf.extractall(repo_root)
    else:
        repo_root = COLAB_REPO_DIR
        if (repo_root / ".git").is_dir():
            subprocess.check_call(["git", "-C", str(repo_root), "pull", "-q"])
        else:
            subprocess.check_call(["git", "clone", "-q", REPO_URL, str(repo_root)])

    for sub in (repo_root / "src", repo_root / "scripts"):
        if str(sub) not in sys.path:
            sys.path.insert(0, str(sub))

    try:
        import webnovel_tl  # noqa: F401
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-e", str(repo_root)])

    installed_tf: str | None
    try:
        installed_tf = importlib.metadata.version("transformers")
    except importlib.metadata.PackageNotFoundError:
        installed_tf = None
    need_ml_install = _needs_transformers_install(installed_tf)

    for pkg in ("peft", "bitsandbytes", "accelerate", "datasets"):
        try:
            importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            need_ml_install = True

    if need_ml_install:
        print(
            "[setup] Installing/upgrading transformers>=5.27.0, peft, bitsandbytes, accelerate, datasets...",
            flush=True,
        )
        subprocess.check_call(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "-q",
                "-U",
                "transformers>=5.27.0",
                "peft",
                "bitsandbytes",
                "accelerate",
                "datasets",
            ]
        )

    return repo_root


def _load_hf_parallel_pairs(limit: int, load_dataset_fn: Any) -> tuple[list[Any], str]:
    """Load clean Korean-English parallel pairs from ungated public HF datasets."""
    from webnovel_tl.dataset import ParallelPair

    candidates: list[tuple[str, str | None, str, str]] = [
        ("lemon-mint/korean_parallel_sentences_v1.1", None, "train", "lemon_mint"),
        ("Moo/korean-parallel-corpora", None, "train", "moo_ko"),
        ("Helsinki-NLP/opus-100", "en-ko", "train", "opus100_train"),
    ]

    for dataset_name, config_name, split_name, source_tag in candidates:
        try:
            print(f"[data] Trying HF dataset {dataset_name} ({split_name})...", flush=True)
            ds = (
                load_dataset_fn(dataset_name, config_name, split=f"{split_name}[:{limit * 2}]")
                if config_name
                else load_dataset_fn(dataset_name, split=f"{split_name}[:{limit * 2}]")
            )
            pairs: list[ParallelPair] = []
            for row in ds:
                if "translation" in row and isinstance(row["translation"], dict):
                    ko = row["translation"].get("ko", "")
                    en = row["translation"].get("en", "")
                else:
                    ko = row.get("ko") or row.get("korean") or ""
                    en = row.get("en") or row.get("english") or ""
                if isinstance(ko, str) and isinstance(en, str):
                    pairs.append(ParallelPair(ko=ko, en=en, source=source_tag))
                if len(pairs) >= limit * 2:
                    break
            if pairs:
                print(f"[data] Loaded {len(pairs)} raw rows from {dataset_name}", flush=True)
                return pairs, dataset_name
        except Exception as exc:  # noqa: BLE001
            print(f"[data] Skipped {dataset_name}: {exc}", flush=True)

    raise RuntimeError("Failed to load any public Korean-English HF parallel dataset")


def _load_fiction_scene_examples(
    *,
    load_dataset_fn: Any,
    holdout_norm: set[str],
    domain_glossary: list[Any],
    upsample: int = 1,
    dataset_specs: tuple[tuple[str, str], ...] = BRYAN_V3_DATASETS,
    split_on_rejected: bool = False,
) -> tuple[list[Any], list[str], dict[str, Any]]:
    """Load clean aligned literary fiction scenes with rolling tail."""
    from webnovel_tl.dataset import FilterConfig, build_sft_examples_from_aligned_scenes

    scene_filter = FilterConfig(
        min_ko_chars=4,
        max_ko_chars=600,
        min_en_chars=4,
        max_en_chars=1200,
        min_hangul_chars=2,
        min_len_ratio=0.6,
        max_len_ratio=6.0,
        reject_paren_gloss=True,
        reject_stage_cues=True,
    )
    scene_examples_all: list[Any] = []
    sources: list[str] = []
    rejections: dict[str, Any] = {}

    for ds_name, tag in dataset_specs:
        try:
            print(f"[data] Loading fiction scenes from {ds_name}...", flush=True)
            ds = load_dataset_fn(ds_name, split="train")
            scenes: list[tuple[str, list[str], list[str]]] = []
            for row_idx, row in enumerate(ds):
                ko_raw = row.get("ko") or ""
                en_raw = row.get("en") or ""
                if not isinstance(ko_raw, str) or not isinstance(en_raw, str):
                    continue
                ko_paras = [p.strip() for p in ko_raw.split("\n\n") if p.strip()]
                en_paras = [p.strip() for p in en_raw.split("\n\n") if p.strip()]
                if any(" ".join(p.split()) in holdout_norm for p in ko_paras):
                    continue
                scene_id = str(row.get("id") or f"{tag}_{row_idx:03d}")
                scenes.append((scene_id, ko_paras, en_paras))
            ex_list, rej = build_sft_examples_from_aligned_scenes(
                scenes,
                source=tag,
                genre="literary_fiction",
                glossary_bank=domain_glossary,
                max_chunk_chars=1200,
                max_chunk_paragraphs=6,
                rolling_tail_paragraphs=3,
                filter_config=scene_filter,
                split_on_rejected=split_on_rejected,
            )
            scene_examples_all.extend(ex_list)
            sources.append(f"{ds_name}:{len(ex_list)}x{upsample}")
            rejections[tag] = rej
        except Exception as exc:  # noqa: BLE001
            print(f"[data] Skipped {ds_name}: {exc}", flush=True)

    return scene_examples_all * max(1, upsample), sources, rejections


def _load_pure_fiction_v3_examples(
    *,
    load_dataset_fn: Any,
    holdout_norm: set[str],
    domain_glossary: list[Any],
) -> tuple[list[Any], dict[str, Any]]:
    """Build 100% pure literary-fiction SFT chunks (nykh + high-water-mark, no subtitles/TED/Wiki)."""
    examples, sources, rejections = _load_fiction_scene_examples(
        load_dataset_fn=load_dataset_fn,
        holdout_norm=holdout_norm,
        domain_glossary=domain_glossary,
        upsample=1,
    )
    if not examples:
        raise RuntimeError(
            "Both Bryan35406/nykh and Bryan35406/high-water-mark failed to load for pure_fiction_v3"
        )
    return examples, {"sources": sources, "rejections": rejections}


def _print_sample_chunks(label: str, examples: list[Any], limit: int = 2) -> None:
    for idx, ex in enumerate(examples[:limit]):
        src_preview = ex.user_prompt.replace("\n", " ")[:140]
        tgt_preview = ex.assistant_response.replace("\n", " ")[:140]
        print(f"[sample:{label}#{idx}] id={ex.example_id} | {src_preview} => {tgt_preview}", flush=True)


def _load_literary_idiom_v4_examples(
    *,
    load_dataset_fn: Any,
    holdout_norm: set[str],
    domain_glossary: list[Any],
    idiom_chunks_limit: int,
    broadcast_chunks_limit: int,
) -> tuple[list[Any], dict[str, Any]]:
    """Build scaled clean literary, Korean idiom, and drama-dialogue SFT mix for QLoRA v4."""
    from webnovel_tl.dataset import (
        FilterConfig,
        ParallelPair,
        build_sft_examples_from_pairs,
    )

    # 1. All 6 Bryan35406 bilingual novels/stories with sub-run splitting across dirty paragraphs
    fiction_examples, sources, rejections = _load_fiction_scene_examples(
        load_dataset_fn=load_dataset_fn,
        holdout_norm=holdout_norm,
        domain_glossary=domain_glossary,
        upsample=1,
        dataset_specs=BRYAN_V4_DATASETS,
        split_on_rejected=True,
    )
    _print_sample_chunks("bryan_fiction", fiction_examples)
    examples: list[Any] = list(fiction_examples)
    mix_stats: dict[str, Any] = {"sources": list(sources), "rejections": dict(rejections)}

    # 2. Creative Korean->English idiom translations (kenantang/IdiomTranslate30)
    idiom_filter = FilterConfig(
        min_ko_chars=10,
        max_ko_chars=350,
        min_en_chars=10,
        max_en_chars=450,
        min_len_ratio=0.7,
        max_len_ratio=5.0,
        reject_paren_gloss=True,
        reject_stage_cues=True,
    )
    if idiom_chunks_limit > 0:
        try:
            ds_name = "kenantang/IdiomTranslate30"
            print(f"[data] Loading KO->EN idioms from {ds_name}...", flush=True)
            ds = load_dataset_fn(ds_name, split="train")
            if hasattr(ds, "select_columns"):
                ds = ds.select_columns(
                    [
                        "source_language",
                        "target_language",
                        "sentence",
                        "translate_author",
                        "translate_creatively",
                    ]
                )
            idiom_pairs: list[ParallelPair] = []
            max_idiom_pairs = max(1, idiom_chunks_limit * 8)
            for row in ds:
                if row.get("source_language") != "Korean" or row.get("target_language") != "English":
                    continue
                ko = (row.get("sentence") or "").strip()
                en = (row.get("translate_author") or row.get("translate_creatively") or "").strip()
                if ko and en and " ".join(ko.split()) not in holdout_norm:
                    idiom_pairs.append(ParallelPair(ko=ko, en=en, source="idiom_ko"))
                    if len(idiom_pairs) >= max_idiom_pairs:
                        break
            idiom_ex, idiom_rej = build_sft_examples_from_pairs(
                idiom_pairs,
                chunk_size=4,
                seed=42,
                glossary_bank=domain_glossary,
                filter_config=idiom_filter,
                genre="idiomatic_prose",
            )
            idiom_ex = idiom_ex[:idiom_chunks_limit]
            _print_sample_chunks("idiom_ko", idiom_ex)
            examples.extend(idiom_ex)
            mix_stats["sources"].append(f"{ds_name}:{len(idiom_ex)}")
            mix_stats["rejections"]["idiom_ko"] = idiom_rej
        except Exception as exc:  # noqa: BLE001
            print(f"[data] Skipped IdiomTranslate30: {exc}", flush=True)

    # 3. AIHub broadcast/drama KO-EN subset ONLY (source == 71382)
    broadcast_filter = FilterConfig(
        min_ko_chars=18,
        max_ko_chars=300,
        min_en_chars=20,
        max_en_chars=400,
        min_len_ratio=0.9,
        max_len_ratio=4.0,
        reject_paren_gloss=True,
        reject_stage_cues=True,
    )
    if broadcast_chunks_limit > 0:
        try:
            ds_name = "traintogpb/aihub-koen-translation-integrated-small-100k"
            print(f"[data] Loading broadcast/drama (source=71382) from {ds_name}...", flush=True)
            ds = load_dataset_fn(ds_name, split="train")
            if hasattr(ds, "select_columns"):
                ds = ds.select_columns(["ko", "en", "source"])
            broadcast_pairs: list[ParallelPair] = []
            max_broadcast_pairs = max(1, broadcast_chunks_limit * 8)
            for row in ds:
                if row.get("source") != 71382:
                    continue
                ko = (row.get("ko") or "").strip()
                en = (row.get("en") or "").strip()
                if ko and en and " ".join(ko.split()) not in holdout_norm:
                    broadcast_pairs.append(ParallelPair(ko=ko, en=en, source="aihub_71382"))
                    if len(broadcast_pairs) >= max_broadcast_pairs:
                        break
            broadcast_ex, broadcast_rej = build_sft_examples_from_pairs(
                broadcast_pairs,
                chunk_size=4,
                seed=44,
                glossary_bank=domain_glossary,
                filter_config=broadcast_filter,
                genre="drama_dialogue",
            )
            broadcast_ex = broadcast_ex[:broadcast_chunks_limit]
            _print_sample_chunks("aihub_71382", broadcast_ex)
            examples.extend(broadcast_ex)
            mix_stats["sources"].append(f"{ds_name}[71382]:{len(broadcast_ex)}")
            mix_stats["rejections"]["aihub_71382"] = broadcast_rej
        except Exception as exc:  # noqa: BLE001
            print(f"[data] Skipped AIHub 71382: {exc}", flush=True)

    if len(examples) < 100:
        raise RuntimeError(
            f"literary_idiom_v4 yielded only {len(examples)} chunks (< 100 minimum); sources={mix_stats['sources']}"
        )

    return examples, mix_stats


def _load_literary_continuity_v5_examples(
    *,
    load_dataset_fn: Any,
    holdout_norm: set[str],
    domain_glossary: list[Any],
    idiom_chunks_limit: int,
    broadcast_chunks_limit: int,
) -> tuple[list[Any], dict[str, Any]]:
    """Build v5 sequential literary + modern-idiom + drama SFT mix (no archaic translate_author)."""
    from webnovel_tl.dataset import (
        FilterConfig,
        ParallelPair,
        build_sft_examples_from_pairs,
    )

    fiction_examples, sources, rejections = _load_fiction_scene_examples(
        load_dataset_fn=load_dataset_fn,
        holdout_norm=holdout_norm,
        domain_glossary=domain_glossary,
        upsample=1,
        dataset_specs=BRYAN_V4_DATASETS,
        split_on_rejected=True,
    )
    _print_sample_chunks("bryan_fiction_v5", fiction_examples)
    examples: list[Any] = list(fiction_examples)
    mix_stats: dict[str, Any] = {"sources": list(sources), "rejections": dict(rejections)}

    # 2. Modern Korean->English idiom translations ONLY (translate_creatively, strictly slice[:5000])
    idiom_filter = FilterConfig(
        min_ko_chars=10,
        max_ko_chars=350,
        min_en_chars=10,
        max_en_chars=450,
        min_len_ratio=0.7,
        max_len_ratio=5.0,
        reject_paren_gloss=True,
        reject_stage_cues=True,
    )
    if idiom_chunks_limit > 0:
        try:
            ds_name = "kenantang/IdiomTranslate30"
            print(f"[data] Loading modern KO->EN idioms (translate_creatively, head[:5000]) from {ds_name}...", flush=True)
            ds = load_dataset_fn(ds_name, split="train")
            if hasattr(ds, "select_columns"):
                ds = ds.select_columns(
                    [
                        "source_language",
                        "target_language",
                        "sentence",
                        "translate_creatively",
                    ]
                )
            idiom_pairs: list[ParallelPair] = []
            max_idiom_pairs = max(1, idiom_chunks_limit * 8)
            ko_en_seen = 0
            for row in ds:
                if row.get("source_language") != "Korean" or row.get("target_language") != "English":
                    continue
                ko_en_seen += 1
                if ko_en_seen > 5000:
                    break
                ko = (row.get("sentence") or "").strip()
                en = (row.get("translate_creatively") or "").strip()
                if ko and en and " ".join(ko.split()) not in holdout_norm:
                    idiom_pairs.append(ParallelPair(ko=ko, en=en, source="idiom_ko_creative"))
                    if len(idiom_pairs) >= max_idiom_pairs:
                        break
            idiom_ex, idiom_rej = build_sft_examples_from_pairs(
                idiom_pairs,
                chunk_size=4,
                seed=42,
                glossary_bank=domain_glossary,
                filter_config=idiom_filter,
                genre="idiomatic_prose",
            )
            idiom_ex = idiom_ex[:idiom_chunks_limit]
            _print_sample_chunks("idiom_ko_v5", idiom_ex)
            examples.extend(idiom_ex)
            mix_stats["sources"].append(f"{ds_name}[creatively]:{len(idiom_ex)}")
            mix_stats["rejections"]["idiom_ko_creative"] = idiom_rej
        except Exception as exc:  # noqa: BLE001
            print(f"[data] Skipped IdiomTranslate30: {exc}", flush=True)

    # 3. AIHub broadcast/drama KO-EN subset ONLY (source == 71382)
    broadcast_filter = FilterConfig(
        min_ko_chars=18,
        max_ko_chars=300,
        min_en_chars=20,
        max_en_chars=400,
        min_len_ratio=0.9,
        max_len_ratio=4.0,
        reject_paren_gloss=True,
        reject_stage_cues=True,
    )
    if broadcast_chunks_limit > 0:
        try:
            ds_name = "traintogpb/aihub-koen-translation-integrated-small-100k"
            print(f"[data] Loading broadcast/drama (source=71382) from {ds_name}...", flush=True)
            ds = load_dataset_fn(ds_name, split="train")
            if hasattr(ds, "select_columns"):
                ds = ds.select_columns(["ko", "en", "source"])
            broadcast_pairs: list[ParallelPair] = []
            max_broadcast_pairs = max(1, broadcast_chunks_limit * 8)
            for row in ds:
                if row.get("source") != 71382:
                    continue
                ko = (row.get("ko") or "").strip()
                en = (row.get("en") or "").strip()
                if ko and en and " ".join(ko.split()) not in holdout_norm:
                    broadcast_pairs.append(ParallelPair(ko=ko, en=en, source="aihub_71382"))
                    if len(broadcast_pairs) >= max_broadcast_pairs:
                        break
            broadcast_ex, broadcast_rej = build_sft_examples_from_pairs(
                broadcast_pairs,
                chunk_size=4,
                seed=44,
                glossary_bank=domain_glossary,
                filter_config=broadcast_filter,
                genre="drama_dialogue",
            )
            broadcast_ex = broadcast_ex[:broadcast_chunks_limit]
            _print_sample_chunks("aihub_71382_v5", broadcast_ex)
            examples.extend(broadcast_ex)
            mix_stats["sources"].append(f"{ds_name}[71382]:{len(broadcast_ex)}")
            mix_stats["rejections"]["aihub_71382"] = broadcast_rej
        except Exception as exc:  # noqa: BLE001
            print(f"[data] Skipped AIHub 71382: {exc}", flush=True)

    if len(examples) < 100:
        raise RuntimeError(
            f"literary_continuity_v5 yielded only {len(examples)} chunks (< 100 minimum); sources={mix_stats['sources']}"
        )

    return examples, mix_stats


def _load_literary_v2_examples(
    *,
    load_dataset_fn: Any,
    holdout_norm: set[str],
    domain_glossary: list[Any],
    ted_chunks_limit: int,
    sub_chunks_limit: int,
    hf_samples_fallback: int,
) -> tuple[list[Any], dict[str, Any]]:
    """Build balanced literary + spoken + dialogue SFT examples for QLoRA v2."""
    from webnovel_tl.dataset import (
        FilterConfig,
        ParallelPair,
        build_sft_examples_from_pairs,
    )

    examples, sources, rejections = _load_fiction_scene_examples(
        load_dataset_fn=load_dataset_fn,
        holdout_norm=holdout_norm,
        domain_glossary=domain_glossary,
        upsample=2,
    )
    mix_stats: dict[str, Any] = {"sources": sources, "rejections": rejections}

    # 2. Spoken storytelling prose (TED Talks)
    ted_filter = FilterConfig(
        min_ko_chars=20,
        max_ko_chars=350,
        min_en_chars=20,
        max_en_chars=450,
        min_len_ratio=0.9,
        max_len_ratio=4.5,
        reject_paren_gloss=True,
        reject_stage_cues=True,
    )
    try:
        ds_name = "msarmi9/korean-english-multitarget-ted-talks-task"
        print(f"[data] Loading spoken prose from {ds_name}...", flush=True)
        ds = load_dataset_fn(ds_name, split="train[:4000]")
        ted_pairs: list[ParallelPair] = []
        for row in ds:
            ko = row.get("korean") or row.get("ko") or ""
            en = row.get("english") or row.get("en") or ""
            if (
                isinstance(ko, str)
                and isinstance(en, str)
                and " ".join(ko.split()) not in holdout_norm
            ):
                ted_pairs.append(ParallelPair(ko=ko, en=en, source="ted_ko"))
        ted_ex, ted_rej = build_sft_examples_from_pairs(
            ted_pairs,
            chunk_size=4,
            seed=42,
            glossary_bank=domain_glossary,
            filter_config=ted_filter,
            genre="spoken_narrative",
        )
        ted_ex = ted_ex[: max(0, ted_chunks_limit)]
        examples.extend(ted_ex)
        mix_stats["sources"].append(f"{ds_name}:{len(ted_ex)}")
        mix_stats["rejections"]["ted_ko"] = ted_rej
    except Exception as exc:  # noqa: BLE001
        print(f"[data] Skipped TED Talks: {exc}", flush=True)

    # 3. Conversational dialogue (OpenSubtitles en-ko, skipping initial credits slice)
    sub_filter = FilterConfig(
        min_ko_chars=18,
        max_ko_chars=300,
        min_en_chars=20,
        max_en_chars=400,
        min_len_ratio=0.9,
        max_len_ratio=4.0,
        reject_paren_gloss=True,
        reject_stage_cues=True,
    )
    try:
        ds_name = "sentence-transformers/parallel-sentences-opensubtitles"
        print(f"[data] Loading dialogue from {ds_name} (en-ko)...", flush=True)
        ds = load_dataset_fn(ds_name, "en-ko", split="train[200:5200]")
        sub_pairs: list[ParallelPair] = []
        for row in ds:
            ko = row.get("non_english") or row.get("ko") or ""
            en = row.get("english") or row.get("en") or ""
            if (
                isinstance(ko, str)
                and isinstance(en, str)
                and " ".join(ko.split()) not in holdout_norm
            ):
                sub_pairs.append(ParallelPair(ko=ko, en=en, source="opensub_ko"))
        sub_ex, sub_rej = build_sft_examples_from_pairs(
            sub_pairs,
            chunk_size=4,
            seed=43,
            glossary_bank=domain_glossary,
            filter_config=sub_filter,
            genre="dialogue",
        )
        sub_ex = sub_ex[: max(0, sub_chunks_limit)]
        examples.extend(sub_ex)
        mix_stats["sources"].append(f"{ds_name}:{len(sub_ex)}")
        mix_stats["rejections"]["opensub_ko"] = sub_rej
    except Exception as exc:  # noqa: BLE001
        print(f"[data] Skipped OpenSubtitles: {exc}", flush=True)

    # Fallback only if all three literary/spoken HF sources failed
    if not examples:
        print("[data] All literary_v2 HF sources failed; falling back to legacy_v1", flush=True)
        raw_pairs, hf_name = _load_hf_parallel_pairs(hf_samples_fallback, load_dataset_fn)
        filtered = [p for p in raw_pairs if " ".join(p.ko.split()) not in holdout_norm]
        fb_ex, fb_rej = build_sft_examples_from_pairs(
            filtered, chunk_size=4, seed=42, glossary_bank=domain_glossary
        )
        fb_ex = fb_ex[: max(1, hf_samples_fallback // 4)]
        examples.extend(fb_ex)
        mix_stats["sources"].append(f"fallback:{hf_name}:{len(fb_ex)}")
        mix_stats["rejections"]["fallback"] = fb_rej

    return examples, mix_stats


def _apply_chat(
    tokenizer: Any,
    messages: list[dict[str, str]],
    add_gen: bool,
    *,
    enable_thinking: bool = False,
) -> str:
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_gen,
            enable_thinking=enable_thinking,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_gen,
        )


def _build_training_texts(
    tokenizer: Any,
    ex: Any,
    *,
    thinking_mode: bool,
) -> tuple[str, str]:
    """Build (prompt_text, full_text) for either non-thinking or thinking-native SFT."""
    from webnovel_tl.dataset import format_thinking_assistant_target

    if thinking_mode:
        if not getattr(ex, "reasoning", "").strip():
            raise ValueError(
                f"SFTExample {ex.example_id!r} has empty reasoning while --thinking-mode on"
            )
        target_text = format_thinking_assistant_target(ex.reasoning, ex.assistant_response)
    else:
        target_text = ex.assistant_response

    prompt_msgs = [
        {"role": "system", "content": ex.system_prompt},
        {"role": "user", "content": ex.user_prompt},
    ]
    full_msgs = [*prompt_msgs, {"role": "assistant", "content": target_text}]
    prompt_text = _apply_chat(
        tokenizer, prompt_msgs, add_gen=True, enable_thinking=thinking_mode
    )
    full_text = _apply_chat(
        tokenizer, full_msgs, add_gen=False, enable_thinking=thinking_mode
    )
    if prompt_text.endswith("<think>\n") and target_text.startswith("<think>\n"):
        dup_prefix = prompt_text + "<think>\n"
        if full_text.startswith(dup_prefix):
            full_text = prompt_text + full_text[len(dup_prefix) :]
    if not full_text.startswith(prompt_text):
        if prompt_text.endswith("<think>\n") and target_text.startswith("<think>\n"):
            target_suffix = target_text[len("<think>\n") :]
        else:
            target_suffix = target_text
        full_text = prompt_text + target_suffix + (getattr(tokenizer, "eos_token", None) or "")
    return prompt_text, full_text


def _encode_sft_example(
    tokenizer: Any,
    ex: Any,
    *,
    thinking_mode: bool,
) -> dict[str, Any]:
    """Tokenize one SFT example with double-BOS guard and assistant-only loss masking."""
    prompt_text, full_text = _build_training_texts(
        tokenizer, ex, thinking_mode=thinking_mode
    )
    prompt_ids, full_ids = _tokenize_prompt_and_full(tokenizer, prompt_text, full_text)
    labels = ([-100] * len(prompt_ids)) + full_ids[len(prompt_ids) :]
    return {
        "prompt_text": prompt_text,
        "full_text": full_text,
        "prompt_ids": prompt_ids,
        "input_ids": full_ids,
        "labels": labels,
    }


def _load_local_only_examples(
    local_sft_path: str | None,
    *,
    upsample: int = 1,
    mix_name: str = "local_only",
) -> tuple[list[Any], str]:
    """Load strictly verified local SFT JSONL examples without HF mixes or webnovel seeds."""
    from webnovel_tl.dataset import load_sft_jsonl

    if not local_sft_path:
        raise ValueError(f"--hf-mix {mix_name} requires --local-sft pointing to a verified SFT JSONL")
    extra_path = Path(local_sft_path)
    if not extra_path.is_file():
        raise FileNotFoundError(f"--local-sft file not found: {extra_path}")
    local_examples = list(load_sft_jsonl(extra_path.read_text(encoding="utf-8-sig")))
    return local_examples * max(1, upsample), f"{mix_name}:{extra_path.name}"


def _split_train_eval_samples(
    encoded_samples: list[dict[str, list[int]]],
    eval_ratio: float,
    *,
    seed: int = 42,
) -> tuple[list[dict[str, list[int]]], list[dict[str, list[int]]]]:
    """Deterministically split encoded samples into (train, eval) sets when eval_ratio > 0."""
    if eval_ratio < 0.0 or eval_ratio >= 0.5:
        raise ValueError(f"--eval-ratio must be in [0.0, 0.5), got {eval_ratio}")
    if eval_ratio == 0.0 or len(encoded_samples) < 2:
        return encoded_samples, []
    val_count = max(1, int(len(encoded_samples) * eval_ratio))
    if val_count >= len(encoded_samples):
        val_count = len(encoded_samples) - 1
    indices = list(range(len(encoded_samples)))
    random.Random(seed).shuffle(indices)
    val_idx = set(indices[:val_count])
    train_rows = [row for i, row in enumerate(encoded_samples) if i not in val_idx]
    eval_rows = [row for i, row in enumerate(encoded_samples) if i in val_idx]
    return train_rows, eval_rows


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train Qwen3 QLoRA on Colab and evaluate.")
    parser.add_argument("--base-model", default="Qwen/Qwen3-4B")
    parser.add_argument(
        "--hf-mix",
        choices=[
            "local_only",
            "thinking_v6",
            "literary_continuity_v5",
            "literary_idiom_v4",
            "pure_fiction_v3",
            "literary_v2",
            "legacy_v1",
        ],
        default="pure_fiction_v3",
    )
    parser.add_argument(
        "--thinking-mode",
        choices=["off", "on"],
        default="off",
        help="Training/eval lane: 'off' keeps non-thinking SFT; 'on' trains <think>+answer pairs.",
    )
    parser.add_argument("--hf-samples", type=int, default=1500)
    parser.add_argument("--idiom-chunks", type=int, default=300)
    parser.add_argument("--broadcast-chunks", type=int, default=250)
    parser.add_argument("--ted-chunks", type=int, default=100)
    parser.add_argument("--sub-chunks", type=int, default=80)
    parser.add_argument("--seed-upsample", type=int, default=4)
    parser.add_argument("--local-sft", default=None, help="Optional extra SFT JSONL path.")
    parser.add_argument("--local-sft-upsample", type=int, default=1)
    parser.add_argument("--ood-pack-dir", default=None, help="Optional OOD pack dir to hold out.")
    parser.add_argument("--private-eval", default=None, help="Optional private chapter JSONL path.")
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument(
        "--lora-alpha",
        type=int,
        default=None,
        help="LoRA alpha scaling (defaults to 2 * --lora-r when omitted).",
    )
    parser.add_argument(
        "--init-adapter",
        default=None,
        help="Optional existing LoRA adapter dir to continue SFT from (e.g. Stage 2 on top of Stage 1).",
    )
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--repetition-penalty", type=float, default=1.08)
    parser.add_argument("--max-seq-len", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument(
        "--group-by-length",
        action="store_true",
        help="Group similar-length examples per batch to minimize padding overhead.",
    )
    parser.add_argument("--eval-ratio", type=float, default=0.0, help="Optional validation split ratio in [0, 0.5).")
    parser.add_argument("--save-steps", type=int, default=0, help="Optional checkpoint interval (0 disables).")
    parser.add_argument(
        "--resume-from-checkpoint",
        default=None,
        help="Optional checkpoint directory path to resume QLoRA training from.",
    )
    parser.add_argument("--skip-post-eval", action="store_true", help="Skip built-in Stress/OPUS/private eval after saving adapter.")
    parser.add_argument("--opus-eval-samples", type=int, default=50)
    parser.add_argument("--revision", default=None)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--output-dir", default="/content/qlora_run")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_arg_parser()
    args, _unknown = parser.parse_known_args(argv)
    lora_r, lora_alpha = _resolve_lora_rank_and_alpha(args.lora_r, args.lora_alpha)

    repo_root = _bootstrap_environment()

    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    import torch
    import transformers
    from datasets import Dataset as HFDataset
    from datasets import load_dataset
    from peft import LoraConfig, PeftModel, get_peft_model
    from torch.utils.data import Dataset
    from transformers import (
        AutoTokenizer,
        BitsAndBytesConfig,
        Trainer,
        TrainingArguments,
    )

    from webnovel_tl import (
        TranslateConfig,
        assert_no_eval_leakage,
        build_sft_examples_from_document,
        build_sft_examples_from_pairs,
        corpus_chrf,
        dump_jsonl,
        evaluate_document,
        load_jsonl,
        load_sft_jsonl,
        render_benchmark_markdown,
        translate_document,
        translate_paragraphs,
    )

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for QLoRA training")

    use_bf16 = torch.cuda.get_device_capability(0)[0] >= 8
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16
    env_info = {
        "gpu_name": torch.cuda.get_device_name(0),
        "cuda_version": torch.version.cuda,
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "compute_dtype": str(compute_dtype),
    }
    print(f"[env] {json.dumps(env_info)}", flush=True)

    # 1. Load benchmarks (strictly held out) and webnovel training seeds
    stress_doc = load_jsonl(
        (repo_root / "benchmarks" / "ko_webnovel_stress.jsonl").read_text(encoding="utf-8")
    )
    seed_doc = load_jsonl(
        (repo_root / "benchmarks" / "ko_webnovel_train_seed.jsonl").read_text(encoding="utf-8")
    )
    seed2_path = repo_root / "benchmarks" / "ko_webnovel_train_seed_v2.jsonl"
    seed2_doc = (
        load_jsonl(seed2_path.read_text(encoding="utf-8")) if seed2_path.is_file() else None
    )
    opus_eval_ds = load_dataset(
        "Helsinki-NLP/opus-100", "en-ko", split=f"test[:{args.opus_eval_samples}]"
    )
    opus_eval_ko = [row["translation"]["ko"] for row in opus_eval_ds]
    opus_eval_en = [row["translation"]["en"] for row in opus_eval_ds]

    resolved_private_eval = args.private_eval
    if resolved_private_eval is None and Path("/content/private_eval.jsonl").is_file():
        resolved_private_eval = "/content/private_eval.jsonl"
    private_doc = (
        load_jsonl(Path(resolved_private_eval).read_text(encoding="utf-8-sig"))
        if resolved_private_eval
        else None
    )

    holdout_texts = [s.raw for s in stress_doc.segments] + opus_eval_ko
    cont_path = repo_root / "benchmarks" / "ko_long_context_continuity.jsonl"
    if cont_path.is_file():
        cont_doc = load_jsonl(cont_path.read_text(encoding="utf-8-sig"))
        holdout_texts.extend(s.raw for s in cont_doc.segments)

    resolved_ood_dir: Path | None = None
    if args.ood_pack_dir:
        resolved_ood_dir = Path(args.ood_pack_dir)
    elif Path("/content/ood_v1").is_dir():
        resolved_ood_dir = Path("/content/ood_v1")
    elif (repo_root / "data" / "eval_packs" / "ood_v1").is_dir():
        resolved_ood_dir = repo_root / "data" / "eval_packs" / "ood_v1"
    if resolved_ood_dir is not None and resolved_ood_dir.is_dir():
        for ood_file in sorted(resolved_ood_dir.glob("*.jsonl")):
            ood_doc = load_jsonl(ood_file.read_text(encoding="utf-8-sig"))
            holdout_texts.extend(s.raw for s in ood_doc.segments)

    if private_doc is not None:
        holdout_texts.extend(s.raw for s in private_doc.segments)
    holdout_norm = {" ".join(t.split()) for t in holdout_texts if t.strip()}

    # Build deduplicated non-character domain glossary for HF datasets
    domain_glossary: list[Any] = []
    seen_glossary_src: set[str] = set()
    for doc_item in (seed_doc, seed2_doc):
        if doc_item is None:
            continue
        for entry in doc_item.glossary:
            if entry.category == "character" or entry.source in seen_glossary_src:
                continue
            seen_glossary_src.add(entry.source)
            domain_glossary.append(entry)

    # 2. Build mixed training dataset (pre-filtered against holdouts)
    if args.hf_mix in ("thinking_v6", "local_only"):
        hf_examples = []
        seed_examples = []
        train_examples, hf_dataset_used = _load_local_only_examples(
            args.local_sft,
            upsample=args.local_sft_upsample,
            mix_name=args.hf_mix,
        )
        rejection_stats = {}
    else:
        if args.hf_mix == "literary_continuity_v5":
            hf_examples, hf_mix_stats = _load_literary_continuity_v5_examples(
                load_dataset_fn=load_dataset,
                holdout_norm=holdout_norm,
                domain_glossary=domain_glossary,
                idiom_chunks_limit=args.idiom_chunks,
                broadcast_chunks_limit=args.broadcast_chunks,
            )
            hf_dataset_used = "literary_continuity_v5:" + ",".join(hf_mix_stats["sources"])
            rejection_stats = hf_mix_stats["rejections"]
        elif args.hf_mix == "literary_idiom_v4":
            hf_examples, hf_mix_stats = _load_literary_idiom_v4_examples(
                load_dataset_fn=load_dataset,
                holdout_norm=holdout_norm,
                domain_glossary=domain_glossary,
                idiom_chunks_limit=args.idiom_chunks,
                broadcast_chunks_limit=args.broadcast_chunks,
            )
            hf_dataset_used = "literary_idiom_v4:" + ",".join(hf_mix_stats["sources"])
            rejection_stats = hf_mix_stats["rejections"]
        elif args.hf_mix == "pure_fiction_v3":
            hf_examples, hf_mix_stats = _load_pure_fiction_v3_examples(
                load_dataset_fn=load_dataset,
                holdout_norm=holdout_norm,
                domain_glossary=domain_glossary,
            )
            hf_dataset_used = "pure_fiction_v3:" + ",".join(hf_mix_stats["sources"])
            rejection_stats = hf_mix_stats["rejections"]
        elif args.hf_mix == "literary_v2":
            hf_examples, hf_mix_stats = _load_literary_v2_examples(
                load_dataset_fn=load_dataset,
                holdout_norm=holdout_norm,
                domain_glossary=domain_glossary,
                ted_chunks_limit=args.ted_chunks,
                sub_chunks_limit=args.sub_chunks,
                hf_samples_fallback=args.hf_samples,
            )
            hf_dataset_used = "literary_v2:" + ",".join(hf_mix_stats["sources"])
            rejection_stats = hf_mix_stats["rejections"]
        else:
            raw_pairs, hf_dataset_used = _load_hf_parallel_pairs(args.hf_samples, load_dataset)
            filtered_raw_pairs = [
                p for p in raw_pairs if " ".join(p.ko.split()) not in holdout_norm
            ]
            hf_examples, rejection_stats = build_sft_examples_from_pairs(
                filtered_raw_pairs,
                chunk_size=4,
                seed=42,
                glossary_bank=domain_glossary,
            )
            max_hf_chunks = max(1, args.hf_samples // 4)
            hf_examples = hf_examples[:max_hf_chunks]

        seed_examples = build_sft_examples_from_document(
            seed_doc,
            source="ko_webnovel_train_seed",
            max_chunk_chars=1200,
            max_chunk_paragraphs=6,
            rolling_tail_paragraphs=3,
        )
        if seed2_doc is not None:
            seed2_examples = build_sft_examples_from_document(
                seed2_doc,
                source="ko_webnovel_train_seed_v2",
                max_chunk_chars=1200,
                max_chunk_paragraphs=6,
                rolling_tail_paragraphs=3,
            )
            seed_examples.extend(seed2_examples)

        train_examples = list(hf_examples) + list(seed_examples) * max(1, args.seed_upsample)

        if args.local_sft:
            extra_path = Path(args.local_sft)
            if not extra_path.is_file():
                raise FileNotFoundError(f"--local-sft file not found: {extra_path}")
            extra_examples = list(load_sft_jsonl(extra_path.read_text(encoding="utf-8-sig")))
            train_examples.extend(extra_examples * max(1, args.local_sft_upsample))

    thinking_mode_on = args.thinking_mode == "on"
    if thinking_mode_on:
        missing_reasoning = [ex.example_id for ex in train_examples if not ex.reasoning.strip()]
        if missing_reasoning:
            raise ValueError(
                f"--thinking-mode on requires non-empty reasoning on all examples; "
                f"missing on {len(missing_reasoning)} example(s) (first={missing_reasoning[0]!r})"
            )

    assert_no_eval_leakage(train_examples, holdout_texts)
    random.Random(42).shuffle(train_examples)
    print(
        f"[data] thinking_mode={args.thinking_mode}, HF source={hf_dataset_used}, "
        f"hf_chunks={len(hf_examples)}, seed_chunks={len(seed_examples)}x{args.seed_upsample}, "
        f"total_train={len(train_examples)}, rejections={rejection_stats}",
        flush=True,
    )

    # 3. Load base model in 4-bit NF4 and attach QLoRA
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=True,
    )
    hf_token = _resolve_hf_token()
    tokenizer = AutoTokenizer.from_pretrained(
        args.base_model,
        revision=args.revision,
        token=hf_token,
        trust_remote_code=args.trust_remote_code,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = _load_4bit_model(
        args.base_model,
        quantization_config=bnb_config,
        compute_dtype=compute_dtype,
        revision=args.revision,
        hf_token=hf_token,
        trust_remote_code=args.trust_remote_code,
    )
    _set_use_cache(model, False)
    model = _prepare_kbit_model_for_training(model, use_gradient_checkpointing=True)

    lora_target_modules: list[str] | str | None = None
    if args.init_adapter:
        print(f"[lora] Loading trainable init adapter from {args.init_adapter}...", flush=True)
        model = PeftModel.from_pretrained(model, args.init_adapter, is_trainable=True)
        active_cfg = getattr(model, "peft_config", {}).get("default")
        if active_cfg is not None:
            lora_r = int(getattr(active_cfg, "r", lora_r))
            lora_alpha = int(getattr(active_cfg, "lora_alpha", lora_alpha))
            tm = getattr(active_cfg, "target_modules", None)
            lora_target_modules = sorted(tm) if isinstance(tm, set) else tm
    else:
        lora_target_modules = _resolve_lora_target_modules(model, DEFAULT_LORA_TARGET_MODULES)
        print(
            f"[lora] r={lora_r} alpha={lora_alpha} target_modules={lora_target_modules}",
            flush=True,
        )
        lora_config = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=lora_target_modules,
        )
        model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # 4. Tokenize with explicit assistant-only loss masking
    encoded_samples: list[dict[str, list[int]]] = []
    skipped_truncated = 0
    logged_boundary = False
    for ex in train_examples:
        enc = _encode_sft_example(tokenizer, ex, thinking_mode=thinking_mode_on)
        prompt_text = enc["prompt_text"]
        full_text = enc["full_text"]
        prompt_ids = enc["prompt_ids"]
        full_ids = enc["input_ids"]
        labels = enc["labels"]

        if not logged_boundary:
            logged_boundary = True
            target_part = full_text[len(prompt_text) :]
            print(
                f"[tok-check] ex={ex.example_id} thinking={thinking_mode_on} "
                f"prompt_tail={prompt_text[-36:]!r} target_head={target_part[:36]!r} "
                f"prompt_tok={len(prompt_ids)} total_tok={len(full_ids)}",
                flush=True,
            )

        if len(full_ids) > args.max_seq_len:
            skipped_truncated += 1
            continue
        input_ids = full_ids
        if not any(lbl != -100 for lbl in labels):
            skipped_truncated += 1
            continue
        encoded_samples.append(
            {
                "input_ids": input_ids,
                "attention_mask": [1] * len(input_ids),
                "labels": labels,
            }
        )

    if not encoded_samples:
        raise RuntimeError("No usable training samples remained after max_seq_len truncation")
    print(
        f"[tok] Tokenized {len(encoded_samples)} examples (skipped_truncated={skipped_truncated})",
        flush=True,
    )

    class _ListDataset(Dataset):
        def __init__(self, rows: list[dict[str, list[int]]]) -> None:
            self.rows = rows

        def __len__(self) -> int:
            return len(self.rows)

        def __getitem__(self, idx: int) -> dict[str, list[int]]:
            return self.rows[idx]

    pad_id = _resolve_pad_token_id(tokenizer, model)

    def _collate(batch: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        max_len = max(len(item["input_ids"]) for item in batch)
        input_ids, attention_mask, labels = [], [], []
        for item in batch:
            pad_len = max_len - len(item["input_ids"])
            input_ids.append(item["input_ids"] + [pad_id] * pad_len)
            attention_mask.append(item["attention_mask"] + [0] * pad_len)
            labels.append(item["labels"] + [-100] * pad_len)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    train_samples, eval_samples = _split_train_eval_samples(
        encoded_samples, args.eval_ratio, seed=42
    )
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    steps_per_epoch = max(1, len(train_samples) // (args.batch_size * args.grad_accum))
    total_steps = max(1, int(steps_per_epoch * args.epochs))
    eval_steps_interval = max(20, total_steps // 6) if eval_samples else None

    ta_kwargs: dict[str, Any] = {
        "output_dir": str(out_dir / "checkpoints"),
        "num_train_epochs": args.epochs,
        "per_device_train_batch_size": args.batch_size,
        "gradient_accumulation_steps": args.grad_accum,
        "learning_rate": args.lr,
        "lr_scheduler_type": "cosine",
        "warmup_steps": max(1, int(total_steps * 0.08)),
        "logging_steps": 10,
        "save_strategy": "steps" if args.save_steps > 0 else "no",
        "fp16": not use_bf16,
        "bf16": use_bf16,
        "optim": "paged_adamw_8bit",
        "seed": 42,
        "report_to": "none",
        "remove_unused_columns": False,
    }
    if args.group_by_length:
        ta_sig = inspect.signature(TrainingArguments.__init__).parameters
        if "train_sampling_strategy" in ta_sig:
            ta_kwargs["train_sampling_strategy"] = "group_by_length"
        elif "group_by_length" in ta_sig:
            ta_kwargs["group_by_length"] = True
    if args.save_steps > 0:
        ta_kwargs["save_steps"] = args.save_steps
        ta_kwargs["save_total_limit"] = 2
    if eval_samples:
        ta_kwargs["eval_strategy"] = "steps"
        ta_kwargs["eval_steps"] = eval_steps_interval
        ta_kwargs["per_device_eval_batch_size"] = args.batch_size

    try:
        training_args = TrainingArguments(**ta_kwargs)
    except TypeError:
        if "eval_strategy" in ta_kwargs:
            ta_kwargs["evaluation_strategy"] = ta_kwargs.pop("eval_strategy")
        training_args = TrainingArguments(**ta_kwargs)

    class _MaskedLossTrainer(Trainer):
        def compute_loss(
            self,
            model: Any,
            inputs: dict[str, Any],
            return_outputs: bool = False,
            num_items_in_batch: Any = None,
        ) -> Any:
            loss = _compute_masked_causal_lm_loss(
                model, inputs, num_items_in_batch=num_items_in_batch
            )
            if loss is None:
                return super().compute_loss(
                    model,
                    inputs,
                    return_outputs=return_outputs,
                    num_items_in_batch=num_items_in_batch,
                )
            return (loss, {"loss": loss.detach()}) if return_outputs else loss

    train_dataset_obj: Any = (
        HFDataset.from_list(
            [
                {
                    "input_ids": r["input_ids"],
                    "attention_mask": r["attention_mask"],
                    "labels": r["labels"],
                    "length": len(r["input_ids"]),
                }
                for r in train_samples
            ]
        )
        if args.group_by_length
        else _ListDataset(train_samples)
    )
    eval_dataset_obj: Any = _ListDataset(eval_samples) if eval_samples else None

    trainer = _MaskedLossTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset_obj,
        eval_dataset=eval_dataset_obj,
        data_collator=_collate,
    )

    t_train = time.perf_counter()
    print(
        f"[train] Starting QLoRA training (train={len(train_samples)}, val={len(eval_samples)})...",
        flush=True,
    )
    train_output = trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    eval_metrics = trainer.evaluate() if eval_samples else None
    train_seconds = time.perf_counter() - t_train
    print(f"[train] Finished in {train_seconds:.1f}s: {train_output.metrics}", flush=True)
    if eval_metrics is not None:
        print(f"[eval-val] Final validation metrics: {eval_metrics}", flush=True)

    adapter_dir = out_dir / "adapter"
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    zip_base = out_dir / "qlora_adapter"
    shutil.make_archive(str(zip_base), "zip", root_dir=str(adapter_dir))
    print(f"[saved] Saved adapter to {adapter_dir} and {zip_base}.zip", flush=True)

    if args.skip_post_eval:
        eval_summary = {
            "base_model": args.base_model,
            "init_adapter": args.init_adapter,
            "hf_mix": args.hf_mix,
            "thinking_mode": args.thinking_mode,
            "lora_r": lora_r,
            "lora_alpha": lora_alpha,
            "lora_target_modules": lora_target_modules,
            "repetition_penalty": args.repetition_penalty,
            "env": env_info,
            "hf_dataset_used": hf_dataset_used,
            "train_examples": len(train_samples),
            "val_examples": len(eval_samples),
            "skipped_truncated": skipped_truncated,
            "train_seconds": round(train_seconds, 2),
            "train_metrics": train_output.metrics,
            "eval_metrics": eval_metrics,
        }
        (out_dir / "qlora_eval_summary.json").write_text(
            json.dumps(eval_summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print("[done] --skip-post-eval set; skipping built-in Stress/OPUS eval.", flush=True)
        return 0

    # 5. Evaluate fine-tuned model on held-out benchmarks
    _set_use_cache(model, True)
    model.eval()
    think_end_id: int | None = None
    if thinking_mode_on:
        torch.manual_seed(42)
        think_end_id = _resolve_think_end_token_id(tokenizer)
    else:
        model.generation_config.temperature = None
        model.generation_config.top_p = None
        model.generation_config.top_k = None
    eos_stop = _format_eos_token_ids(
        tokenizer.eos_token_id,
        getattr(model.generation_config, "eos_token_id", None),
    )

    class _EvalBackend:
        def complete(self, system_prompt: str, user_prompt: str) -> str:
            prompt_text = _apply_chat(
                tokenizer,
                [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                add_gen=True,
                enable_thinking=thinking_mode_on,
            )
            inputs = tokenizer(
                prompt_text,
                return_tensors="pt",
                add_special_tokens=_should_add_special_tokens(
                    prompt_text, getattr(tokenizer, "bos_token", None)
                ),
            ).to(model.device)
            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": 2048 if thinking_mode_on else 1024,
                "repetition_penalty": args.repetition_penalty,
                "pad_token_id": pad_id,
            }
            if eos_stop is not None:
                gen_kwargs["eos_token_id"] = eos_stop
            if thinking_mode_on:
                gen_kwargs.update(
                    {
                        "do_sample": True,
                        "temperature": 0.6,
                        "top_p": 0.95,
                        "top_k": 20,
                    }
                )
            else:
                gen_kwargs["do_sample"] = False
            with torch.no_grad():
                out_ids = model.generate(**inputs, **gen_kwargs)
            new_tokens = out_ids[0][inputs["input_ids"].shape[1] :]
            if thinking_mode_on:
                output_ids = new_tokens.tolist()
                if think_end_id is not None and think_end_id in output_ids:
                    index = len(output_ids) - output_ids[::-1].index(think_end_id)
                else:
                    index = 0
                print(
                    f"[eval-think] think_tok={index} ans_tok={len(output_ids) - index} "
                    f"total={len(output_ids)}",
                    flush=True,
                )
                return tokenizer.decode(output_ids[index:], skip_special_tokens=True)
            return tokenizer.decode(new_tokens, skip_special_tokens=True)

    eval_backend = _EvalBackend()
    print("[eval] Evaluating fine-tuned adapter on ko_webnovel_stress_v1...", flush=True)
    stress_cfg = TranslateConfig(
        max_chunk_chars=1200,
        max_chunk_paragraphs=6,
        rolling_tail_paragraphs=3,
        source_lang=stress_doc.source_lang,
        genre=stress_doc.genre,
        concise_thinking_hint=thinking_mode_on,
    )
    scored_stress, stress_tl = translate_document(stress_doc, eval_backend, config=stress_cfg)
    stress_report = evaluate_document(scored_stress, track="candidate").to_dict()
    (out_dir / "stress_candidate.jsonl").write_text(dump_jsonl(scored_stress), encoding="utf-8")

    print(f"[eval] Evaluating on OPUS-100 en-ko test[:{len(opus_eval_ko)}]...", flush=True)
    opus_cfg = TranslateConfig(
        max_chunk_chars=900,
        max_chunk_paragraphs=8,
        rolling_tail_paragraphs=0,
        source_lang=stress_doc.source_lang,
        concise_thinking_hint=thinking_mode_on,
    )
    opus_tl = translate_paragraphs(opus_eval_ko, eval_backend, config=opus_cfg)
    opus_chrf = corpus_chrf(opus_tl.translations, opus_eval_en)

    spotlight_indices = (0, 2, 3, 4, 5, 9, 11)
    spotlight_rows = [
        {
            "index": idx,
            "raw": scored_stress.segments[idx].raw,
            "mtl": scored_stress.segments[idx].mtl,
            "human": scored_stress.segments[idx].human,
            "candidate": scored_stress.segments[idx].candidate,
        }
        for idx in spotlight_indices
    ]

    eval_summary: dict[str, Any] = {
        "base_model": args.base_model,
        "init_adapter": args.init_adapter,
        "hf_mix": args.hf_mix,
        "thinking_mode": args.thinking_mode,
        "lora_r": lora_r,
        "lora_alpha": lora_alpha,
        "lora_target_modules": lora_target_modules,
        "repetition_penalty": args.repetition_penalty,
        "env": env_info,
        "hf_dataset_used": hf_dataset_used,
        "train_examples": len(train_samples),
        "val_examples": len(eval_samples),
        "skipped_truncated": skipped_truncated,
        "train_seconds": round(train_seconds, 2),
        "train_metrics": train_output.metrics,
        "eval_metrics": eval_metrics,
        "stress_report": stress_report,
        "repetition_loop_count": stress_report["detectors"]["repetition_loop_count"],
        "stress_warnings": list(stress_tl.warnings),
        "opus_chrf_pp": round(opus_chrf, 2),
        "opus_warnings": list(opus_tl.warnings),
        "spotlight": spotlight_rows,
    }

    spotlight_lines = [
        "",
        "## Training & General Benchmark",
        "",
        f"- **Base Model:** `{args.base_model}` (LoRA r={lora_r}, alpha={lora_alpha}, epochs={args.epochs}, lr={args.lr}, rep_penalty={args.repetition_penalty})",
        f"- **HF Dataset:** `{hf_dataset_used}` | **Train Examples:** {len(encoded_samples)} | **Train Time:** {train_seconds:.1f}s | **Train Loss:** {train_output.metrics.get('train_loss', 'n/a')}",
        f"- **OPUS-100 (`test[:{len(opus_eval_ko)}]`):** `{opus_chrf:.2f}` chrF++ | **Stress Repetition Loops:** {stress_report['detectors']['repetition_loop_count']}",
        "",
        "## Stress Spotlight",
        "",
    ]
    for row in spotlight_rows:
        spotlight_lines.extend(
            [
                f"### Segment {row['index']}",
                "",
                f"- **Raw:** {row['raw']}",
                f"- **MTL:** {row['mtl']}",
                f"- **Human:** {row['human']}",
                f"- **QLoRA:** {row['candidate']}",
                "",
            ]
        )

    report_md = render_benchmark_markdown(scored_stress, tracks=("mtl", "candidate")) + "\n".join(
        spotlight_lines
    )
    (out_dir / "qlora_eval_summary.json").write_text(
        json.dumps(eval_summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "qlora_eval_report.md").write_text(report_md, encoding="utf-8")

    if private_doc is not None:
        print(f"[eval] Evaluating on private case {private_doc.case_id}...", flush=True)
        priv_cfg = TranslateConfig(
            max_chunk_chars=1200,
            max_chunk_paragraphs=8,
            rolling_tail_paragraphs=3,
            source_lang=private_doc.source_lang,
            genre=private_doc.genre,
            concise_thinking_hint=thinking_mode_on,
        )
        scored_priv, priv_tl = translate_document(private_doc, eval_backend, config=priv_cfg)
        priv_report = evaluate_document(scored_priv, track="candidate").to_dict()
        (out_dir / "private_candidate.jsonl").write_text(dump_jsonl(scored_priv), encoding="utf-8")
        private_summary = {
            "base_model": args.base_model,
            "init_adapter": args.init_adapter,
            "hf_mix": args.hf_mix,
            "repetition_penalty": args.repetition_penalty,
            "train_examples": len(encoded_samples),
            "private_report": priv_report,
            "repetition_loop_count": priv_report["detectors"]["repetition_loop_count"],
            "private_warnings": list(priv_tl.warnings),
        }
        (out_dir / "qlora_eval_summary_private.json").write_text(
            json.dumps(private_summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    print("\n" + report_md, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
