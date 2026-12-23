#!/usr/bin/env python3
"""Build 500 literary-weighted, zero-leakage prompts for v7-DPO on-policy rollouts."""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
_SCRIPTS_DIR = Path(__file__).resolve().parent
for _p in (str(_SRC_DIR), str(_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from build_dpo_prompts import (  # noqa: E402
    _collect_seed_prompts,
    assert_no_prompt_leakage,
    deserialize_chunk_context,
    first_person_ratio,
    serialize_chunk_context,
)
from build_v7_proving_ground import (  # noqa: E402
    _build_holdout_index,
    _is_holdout_leak,
    _load_domain_glossary,
    _norm_ws,
    _safe_id,
    build_aihub_drama_scenes,
    clean_korean_line,
    load_all_holdout_texts,
)
from webnovel_tl import (  # noqa: E402
    ChunkContext,
    GlossaryEntry,
    SFTExample,
    SourceLang,
    load_sft_jsonl,
)
from webnovel_tl.translate import (  # noqa: E402
    build_translation_messages,
    filter_active_glossary,
    parse_numbered_translation,
)

_GLOSSARY_LINE_RE = re.compile(r"^- (.+?) -> (.+?)(?: \(([^()]+)\))?$")
_SOURCE_LINE_RE = re.compile(r"^\[(\d+)\]\s*(.*)$")


def parse_sft_example_to_context(
    ex: SFTExample,
    domain: str,
    *,
    glossary_bank: Sequence[GlossaryEntry] = (),
    verify_roundtrip: bool = True,
) -> ChunkContext:
    """Reconstruct an exact ChunkContext from an SFTExample prompt."""
    sections = [sec for sec in ex.user_prompt.split("\n\n") if sec.strip()]
    genre = ""
    prev_summary = ""
    glossary_items: list[GlossaryEntry] = []
    prev_tail: list[str] = []
    source_paragraphs: list[str] = []

    bank_by_pair: dict[tuple[str, str], GlossaryEntry] = {
        (g.source, g.target): g for g in glossary_bank
    }

    for sec in sections:
        if sec.startswith("Genre: "):
            genre = sec[len("Genre: ") :].strip()
        elif sec.startswith("Story Context Summary:\n"):
            prev_summary = sec[len("Story Context Summary:\n") :].strip()
        elif sec.startswith("Active Glossary (use exact targets):\n"):
            for raw_line in sec.splitlines()[1:]:
                m = _GLOSSARY_LINE_RE.match(raw_line.strip())
                if not m:
                    raise ValueError(
                        f"Malformed glossary line in {ex.example_id!r}: {raw_line!r}"
                    )
                src_term = m.group(1).strip()
                tgt_term = m.group(2).strip()
                notes = (m.group(3) or "").strip()
                matched = bank_by_pair.get((src_term, tgt_term))
                category = matched.category if matched is not None else ""
                glossary_items.append(
                    GlossaryEntry(
                        source=src_term,
                        target=tgt_term,
                        category=category,
                        notes=notes,
                    )
                )
        elif sec.startswith("Recent Translated Context (for continuity only; do NOT re-translate):\n"):
            prev_tail = [ln for ln in sec.splitlines()[1:] if ln.strip()]
        elif sec.startswith("Source Paragraphs:\n"):
            src_body = sec[len("Source Paragraphs:\n") :]
            parsed, warnings = parse_numbered_translation(src_body, ex.paragraph_count)
            if warnings or len(parsed) != ex.paragraph_count:
                lines = [ln for ln in src_body.splitlines() if ln.strip()]
                parsed_fallback: list[str] = []
                for ln in lines:
                    sm = _SOURCE_LINE_RE.match(ln.strip())
                    parsed_fallback.append(sm.group(2) if sm else ln.strip())
                if len(parsed_fallback) != ex.paragraph_count:
                    raise ValueError(
                        f"Could not extract {ex.paragraph_count} source paragraphs from {ex.example_id!r}"
                    )
                parsed = parsed_fallback
            source_paragraphs = list(parsed)

    if not source_paragraphs or len(source_paragraphs) != ex.paragraph_count:
        raise ValueError(
            f"Missing/mismatched Source Paragraphs in {ex.example_id!r}: "
            f"got {len(source_paragraphs)} expected {ex.paragraph_count}"
        )

    parts = ex.example_id.split(":")
    if len(parts) >= 4 and parts[-1].startswith("c") and parts[-1][1:].isdigit():
        case_id = _safe_id("_".join(parts[:-1]))
        chunk_index = int(parts[-1][1:])
    else:
        case_id = _safe_id(ex.example_id)
        chunk_index = 0

    ctx = ChunkContext(
        case_id=case_id,
        chunk_index=chunk_index,
        source_paragraphs=tuple(source_paragraphs),
        prev_tail=tuple(prev_tail),
        glossary=tuple(glossary_items),
        prev_summary=prev_summary,
        source_lang=SourceLang.KO,
        genre=genre,
    )

    if verify_roundtrip:
        rt_sys, rt_usr = build_translation_messages(
            ctx.source_paragraphs,
            active_glossary=ctx.glossary,
            prev_summary=ctx.prev_summary,
            rolling_tail=ctx.prev_tail,
            source_lang=ctx.source_lang,
            genre=ctx.genre,
            concise_thinking_hint=False,
        )
        if rt_sys != ex.system_prompt or rt_usr != ex.user_prompt:
            raise ValueError(
                f"Round-trip prompt mismatch for {ex.example_id!r}: parsed context does not match SFT prompt"
            )
    return ctx


def select_sft_literary_prompts(
    sft_examples: Sequence[SFTExample],
    *,
    bryan_target: int = 200,
    ted_target: int = 150,
    ms_target: int = 35,
    glossary_bank: Sequence[GlossaryEntry] = (),
) -> tuple[list[tuple[ChunkContext, str]], set[str]]:
    """Select POV-balanced multi-paragraph prompts from v7_sft_clean, preferring prev_tail."""
    bucket_map = {
        "v7_neon_bryan_fiction": ("bryan_fiction", bryan_target),
        "v7_neon_ted_narrative": ("ted_narrative", ted_target),
        "v7_neon_multisession_dialogue": ("multisession_dialogue", ms_target),
    }
    by_source: dict[str, list[tuple[ChunkContext, float, int]]] = {
        src: [] for src in bucket_map
    }
    all_sft_norm: set[str] = set()

    for ex in sft_examples:
        dom = bucket_map.get(ex.source, (ex.source, 0))[0]
        ctx = parse_sft_example_to_context(
            ex, dom, glossary_bank=glossary_bank, verify_roundtrip=True
        )
        for p in ctx.source_paragraphs:
            norm_p = _norm_ws(p)
            if norm_p:
                all_sft_norm.add(norm_p)
        if ex.source not in by_source:
            continue
        fp = first_person_ratio(ctx.source_paragraphs)
        # Prefer prompts that have rolling tail and multi-paragraph literary context, plus low 1P
        has_tail = 1 if ctx.prev_tail else 0
        multi_para = 1 if len(ctx.source_paragraphs) >= 3 else 0
        by_source[ex.source].append((ctx, fp, -(has_tail * 2 + multi_para)))

    selected: list[tuple[ChunkContext, str]] = []
    for src, (dom, target) in bucket_map.items():
        if target <= 0:
            continue
        pool = by_source[src]
        if dom == "bryan_fiction":
            # Keep lowest 1st-person ratio first, with tail/multi-paragraph tie-breaker
            pool.sort(key=lambda item: (item[1] > 0.25, item[2], item[1], item[0].case_id, item[0].chunk_index))
        else:
            # Prefer rolling-tail + multi-paragraph chunks first
            pool.sort(key=lambda item: (item[2], item[1], item[0].case_id, item[0].chunk_index))
        if len(pool) < target:
            raise ValueError(
                f"Source {src!r} has only {len(pool)} examples, cannot select {target}"
            )
        for ctx, _fp, _prio in pool[:target]:
            selected.append((ctx, dom))

    return selected, all_sft_norm


def select_fresh_aihub_drama_prompts(
    rows: Iterable[Mapping[str, Any]],
    *,
    sft_norm: set[str],
    holdout_texts: Sequence[str],
    domain_glossary: Sequence[GlossaryEntry] = (),
    target: int = 100,
    chunk_size: int = 6,
    seed: int = 2028,
) -> list[tuple[ChunkContext, str]]:
    """Select fresh unseen AIHub source=71382 chunks disjoint from BOTH SFT and eval holdouts."""
    if target <= 0:
        return []
    combined_exclude = {_norm_ws(t) for t in holdout_texts if t and t.strip()} | set(sft_norm)
    scenes = build_aihub_drama_scenes(
        rows,
        holdout_norm=combined_exclude,
        target_chunks=target,
        chunk_size=chunk_size,
        seed=seed,
    )
    if len(scenes) < target:
        raise ValueError(
            f"Only {len(scenes)} fresh AIHub 71382 chunks available after SFT+holdout exclusion (need {target})"
        )
    prompts: list[tuple[ChunkContext, str]] = []
    for idx, sc in enumerate(scenes[:target]):
        active = filter_active_glossary(domain_glossary, sc.paragraphs)
        ctx = ChunkContext(
            case_id=f"v7dpo_aihub_{idx:05d}",
            chunk_index=0,
            source_paragraphs=sc.paragraphs,
            prev_tail=(),
            glossary=active,
            prev_summary="",
            source_lang=SourceLang.KO,
            genre=sc.genre,
        )
        prompts.append((ctx, "aihub_drama"))
    return prompts


def select_idiom_ko_prompts(
    rows: Iterable[Mapping[str, Any]],
    *,
    holdout_texts: Sequence[str],
    domain_glossary: Sequence[GlossaryEntry] = (),
    target: int = 25,
    chunk_size: int = 4,
    max_head: int = 5000,
    seed: int = 2029,
) -> list[tuple[ChunkContext, str]]:
    """Select Korean-only IdiomTranslate30 head[:max_head] prompts disjoint from tail holdouts."""
    if target <= 0:
        return []
    h_norm, h_subs = _build_holdout_index(holdout_texts)
    seen_ko: set[str] = set()
    clean_lines: list[str] = []
    ko_en_seen = 0

    for row in rows:
        if row.get("source_language") != "Korean" or row.get("target_language") != "English":
            continue
        ko_en_seen += 1
        if ko_en_seen > max_head:
            break
        cleaned = clean_korean_line(
            str(row.get("sentence") or ""),
            min_chars=10,
            max_chars=350,
            min_hangul=5,
        )
        if not cleaned or _is_holdout_leak(cleaned, h_norm, h_subs):
            continue
        if cleaned in seen_ko:
            continue
        seen_ko.add(cleaned)
        clean_lines.append(cleaned)

    rng = random.Random(seed)
    rng.shuffle(clean_lines)
    needed = target * chunk_size
    if len(clean_lines) < needed:
        raise ValueError(
            f"Only {len(clean_lines)} clean head Korean idiom lines available (need {needed})"
        )

    prompts: list[tuple[ChunkContext, str]] = []
    for idx in range(target):
        chunk_paras = tuple(clean_lines[idx * chunk_size : (idx + 1) * chunk_size])
        active = filter_active_glossary(domain_glossary, chunk_paras)
        ctx = ChunkContext(
            case_id=f"v8dpo_idiom_{idx:05d}",
            chunk_index=0,
            source_paragraphs=chunk_paras,
            prev_tail=(),
            glossary=active,
            prev_summary="",
            source_lang=SourceLang.KO,
            genre="idiomatic_prose",
        )
        prompts.append((ctx, "idiom_ko"))
    return prompts


def _load_aihub_71382_rows() -> list[dict[str, Any]]:
    from huggingface_hub import hf_hub_download

    aihub_path = hf_hub_download(
        repo_id="traintogpb/aihub-koen-translation-integrated-base-1m",
        repo_type="dataset",
        filename="train.csv",
    )
    rows: list[dict[str, Any]] = []
    with Path(aihub_path).open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if str(row.get("source", "")).strip() == "71382":
                rows.append({"source": "71382", "ko": row.get("ko") or ""})
    return rows


def _load_idiom_rows() -> list[dict[str, Any]]:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    idiom_path = hf_hub_download(
        repo_id="kenantang/IdiomTranslate30",
        repo_type="dataset",
        filename="IdiomTranslate30.parquet",
    )
    table = pq.read_table(
        idiom_path,
        columns=["source_language", "target_language", "sentence"],
    )
    return table.to_pylist()


def _interleave_prompts_by_domain(
    prompts: Sequence[tuple[ChunkContext, str]],
) -> list[tuple[ChunkContext, str]]:
    by_dom: dict[str, list[tuple[ChunkContext, str]]] = {}
    for item in prompts:
        by_dom.setdefault(item[1], []).append(item)
    doms = list(by_dom.keys())
    out: list[tuple[ChunkContext, str]] = []
    idx = 0
    while True:
        added = False
        for d in doms:
            bucket = by_dom[d]
            if idx < len(bucket):
                out.append(bucket[idx])
                added = True
        if not added:
            break
        idx += 1
    return out


def load_extra_prompts(
    extra_jsonl: Path,
    *,
    target: int = 0,
) -> list[tuple[ChunkContext, str]]:
    """Load pre-serialized ChunkContext prompts from JSONL (bounded by target if > 0)."""
    rows = [
        json.loads(line)
        for line in extra_jsonl.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
    pairs = [deserialize_chunk_context(r) for r in rows]
    if target > 0:
        return pairs[:target]
    return pairs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build 500 literary-weighted v7-DPO prompts from v7_sft_clean + unseen AIHub 71382 + seeds."
    )
    parser.add_argument(
        "--sft-jsonl",
        default=str(_REPO_ROOT / "data" / "v7_proving_ground" / "v7_sft_clean.jsonl"),
    )
    parser.add_argument(
        "--output-jsonl",
        default=str(_REPO_ROOT / "data" / "v7_proving_ground" / "v7_dpo_prompts.jsonl"),
    )
    parser.add_argument(
        "--summary-json",
        default=str(_REPO_ROOT / "data" / "v7_proving_ground" / "v7_dpo_prompts_summary.json"),
    )
    parser.add_argument("--bryan-target", type=int, default=200)
    parser.add_argument("--ted-target", type=int, default=150)
    parser.add_argument("--aihub-target", type=int, default=100)
    parser.add_argument("--ms-target", type=int, default=35)
    parser.add_argument("--idiom-target", type=int, default=0)
    parser.add_argument("--seed-target", type=int, default=15)
    parser.add_argument("--extra-prompts-jsonl", default=None)
    parser.add_argument("--extra-target", type=int, default=0)
    parser.add_argument("--aihub-seed", type=int, default=2028)
    args = parser.parse_args(argv)

    holdout_texts = load_all_holdout_texts(_REPO_ROOT)
    domain_glossary = _load_domain_glossary(_REPO_ROOT)
    sft_examples = load_sft_jsonl(Path(args.sft_jsonl).read_text(encoding="utf-8-sig"))

    sft_prompts, sft_norm = select_sft_literary_prompts(
        sft_examples,
        bryan_target=args.bryan_target,
        ted_target=args.ted_target,
        ms_target=args.ms_target,
        glossary_bank=domain_glossary,
    )
    aihub_rows = _load_aihub_71382_rows() if args.aihub_target > 0 else []
    aihub_prompts = select_fresh_aihub_drama_prompts(
        aihub_rows,
        sft_norm=sft_norm,
        holdout_texts=holdout_texts,
        domain_glossary=domain_glossary,
        target=args.aihub_target,
        seed=args.aihub_seed,
    )
    idiom_rows = _load_idiom_rows() if args.idiom_target > 0 else []
    idiom_prompts = select_idiom_ko_prompts(
        idiom_rows,
        holdout_texts=holdout_texts,
        domain_glossary=domain_glossary,
        target=args.idiom_target,
    )
    seed_prompts = _collect_seed_prompts(_REPO_ROOT)[: max(0, args.seed_target)]
    extra_prompts = (
        load_extra_prompts(Path(args.extra_prompts_jsonl), target=args.extra_target)
        if args.extra_prompts_jsonl and args.extra_target > 0
        else []
    )

    prompts = _interleave_prompts_by_domain(
        [*sft_prompts, *aihub_prompts, *idiom_prompts, *seed_prompts, *extra_prompts]
    )
    assert_no_prompt_leakage(prompts, holdout_texts)

    out_path = Path(args.output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        "\n".join(
            json.dumps(serialize_chunk_context(ctx, domain=dom), ensure_ascii=False)
            for ctx, dom in prompts
        )
        + "\n",
        encoding="utf-8",
    )

    by_domain = Counter(dom for _ctx, dom in prompts)
    with_tail = sum(1 for ctx, _d in prompts if ctx.prev_tail)
    with_glossary = sum(1 for ctx, _d in prompts if ctx.glossary)
    fp_mean = (
        round(sum(first_person_ratio(ctx.source_paragraphs) for ctx, _d in prompts) / len(prompts), 4)
        if prompts
        else 0.0
    )
    summary = {
        "total_prompts": len(prompts),
        "total_paragraphs": sum(len(ctx.source_paragraphs) for ctx, _d in prompts),
        "by_domain": dict(sorted(by_domain.items())),
        "with_prev_tail": with_tail,
        "with_glossary": with_glossary,
        "mean_first_person_ratio": fp_mean,
    }
    sum_path = Path(args.summary_json)
    sum_path.parent.mkdir(parents=True, exist_ok=True)
    sum_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[v7-dpo-prompts] Saved {len(prompts)} prompts -> {out_path}\n{json.dumps(summary, indent=2)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
