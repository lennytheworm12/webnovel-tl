#!/usr/bin/env python3
"""Build untouched, zero-leakage v9 DPO prompt bank across fantasy, idiom, literary, and drama.

Privacy: Never prints passage text from local books; logs counts and metadata only.
"""

from __future__ import annotations

import argparse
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
    assert_no_prompt_leakage,
    first_person_ratio,
    serialize_chunk_context,
)
from build_v7_proving_ground import (  # noqa: E402
    _build_holdout_index,
    _is_holdout_leak,
    _load_domain_glossary,
    _norm_ws,
    _safe_id,
    clean_korean_line,
    load_all_holdout_texts,
)
from webnovel_tl import ChunkContext, GlossaryEntry, SourceLang  # noqa: E402
from webnovel_tl.translate import chunk_paragraphs, filter_active_glossary  # noqa: E402

_SOURCE_LINE_RE = re.compile(r"^\[\d+\]\s*(.*)$")


def collect_sft_source_norms(sft_paths: Sequence[Path]) -> set[str]:
    """Extract normalized Korean source paragraphs from all SFT JSONL files."""
    norms: set[str] = set()
    for path in sft_paths:
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            usr = str(obj.get("user_prompt") or "")
            if "Source Paragraphs:\n" not in usr:
                continue
            body = usr.split("Source Paragraphs:\n", 1)[1]
            for raw_ln in body.splitlines():
                m = _SOURCE_LINE_RE.match(raw_ln.strip())
                if m:
                    n = _norm_ws(m.group(1))
                    if n:
                        norms.add(n)
    return norms


def collect_prompt_source_norms(prompt_paths: Sequence[Path]) -> set[str]:
    """Extract normalized Korean source paragraphs from prior DPO prompt JSONL files."""
    norms: set[str] = set()
    for path in prompt_paths:
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            for para in obj.get("source_paragraphs") or ():
                n = _norm_ws(str(para))
                if n:
                    norms.add(n)
    return norms


def collect_local_holdout_texts(holdout_scenes_path: Path | None) -> list[str]:
    """Load Korean paragraphs from local blind holdout_scenes.jsonl when present."""
    if holdout_scenes_path is None or not holdout_scenes_path.is_file():
        return []
    texts: list[str] = []
    for line in holdout_scenes_path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        for para in obj.get("paragraphs") or ():
            s = str(para).strip()
            if s:
                texts.append(s)
    return texts


def _interleave_by_domain(
    prompts: Sequence[tuple[ChunkContext, str]],
) -> list[tuple[ChunkContext, str]]:
    by_dom: dict[str, list[tuple[ChunkContext, str]]] = {}
    for item in prompts:
        by_dom.setdefault(item[1], []).append(item)
    doms = sorted(by_dom.keys())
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


def select_unseen_tail_chunks(
    translated_records: Iterable[Mapping[str, Any]],
    *,
    bucket: str,
    target: int,
    sft_norms: set[str],
    holdout_norm: set[str],
    holdout_subs: Sequence[str],
    domain_glossary: Sequence[GlossaryEntry],
    seen_norms: set[str],
    seed: int = 2041,
    require_tail: bool = True,
) -> list[tuple[ChunkContext, str]]:
    """Select unseen chunks (not in SFT or holdouts) carrying real English prev_tail."""
    if target <= 0:
        return []
    pool: list[tuple[float, int, str, int, tuple[str, ...], tuple[str, ...], str]] = []
    seen_keys: set[tuple[str, int]] = set()
    for rec in translated_records:
        if str(rec.get("bucket") or "") != bucket:
            continue
        scene_id = _safe_id(str(rec.get("scene_id") or "scene"))
        genre = str(rec.get("genre") or "")
        for ch in rec.get("chunks") or ():
            c_idx = int(ch.get("chunk_index", 0))
            key = (f"{bucket}_{scene_id}", c_idx)
            if key in seen_keys:
                continue
            src = tuple(str(x).strip() for x in (ch.get("source_paragraphs") or ()) if str(x).strip())
            tail = tuple(str(x).strip() for x in (ch.get("prev_tail") or ()) if str(x).strip())
            if len(src) < 2:
                continue
            if require_tail and not tail:
                continue
            if any(_norm_ws(p) in sft_norms or _norm_ws(p) in seen_norms for p in src):
                continue
            if any(_is_holdout_leak(p, holdout_norm, holdout_subs) for p in src):
                continue
            seen_keys.add(key)
            fp = first_person_ratio(src)
            pool.append((fp, -len(src), key[0], c_idx, src, tail, genre))

    rng = random.Random(seed)
    rng.shuffle(pool)
    # Prefer multi-paragraph, lower-1P chunks while keeping diversity via prior shuffle
    pool.sort(key=lambda item: (item[0] > 0.35, item[1] > -4))

    selected: list[tuple[ChunkContext, str]] = []
    for _fp, _neg_len, case_id, c_idx, src, tail, genre in pool:
        if len(selected) >= target:
            break
        if any(_norm_ws(p) in seen_norms for p in src):
            continue
        for p in src:
            seen_norms.add(_norm_ws(p))
        active = filter_active_glossary(domain_glossary, src)
        ctx = ChunkContext(
            case_id=case_id,
            chunk_index=c_idx,
            source_paragraphs=src,
            prev_tail=tail,
            glossary=active,
            prev_summary="",
            source_lang=SourceLang.KO,
            genre=genre,
        )
        selected.append((ctx, bucket))
    if len(selected) < target:
        raise ValueError(
            f"Bucket {bucket!r} only had {len(selected)} unseen tail chunks (requested {target})"
        )
    return selected


def select_untouched_raw_scenes(
    raw_scenes: Iterable[Mapping[str, Any]],
    *,
    bucket: str,
    target: int,
    skip_scene_ids: set[str],
    sft_norms: set[str],
    holdout_norm: set[str],
    holdout_subs: Sequence[str],
    domain_glossary: Sequence[GlossaryEntry],
    seen_norms: set[str],
    max_chunk_chars: int = 1200,
    max_chunk_paragraphs: int = 6,
    seed: int = 2042,
) -> list[tuple[ChunkContext, str]]:
    """Select chunk 0 from completely untouched raw_scenes disjoint from translated/SFT/holdouts."""
    if target <= 0:
        return []
    candidates: list[Mapping[str, Any]] = []
    for rec in raw_scenes:
        if str(rec.get("bucket") or "") != bucket:
            continue
        sid = str(rec.get("scene_id") or "")
        if sid in skip_scene_ids:
            continue
        candidates.append(rec)

    rng = random.Random(seed)
    rng.shuffle(candidates)

    selected: list[tuple[ChunkContext, str]] = []
    for rec in candidates:
        if len(selected) >= target:
            break
        paras = [str(x).strip() for x in (rec.get("paragraphs") or ()) if str(x).strip()]
        if len(paras) < 2:
            continue
        chunks = chunk_paragraphs(
            paras, max_chars=max_chunk_chars, max_paragraphs=max_chunk_paragraphs
        )
        if not chunks:
            continue
        _start_idx, chunk_ko = chunks[0]
        if len(chunk_ko) < 2:
            continue
        if any(_norm_ws(p) in sft_norms or _norm_ws(p) in seen_norms for p in chunk_ko):
            continue
        if any(_is_holdout_leak(p, holdout_norm, holdout_subs) for p in chunk_ko):
            continue
        for p in chunk_ko:
            seen_norms.add(_norm_ws(p))
        case_id = f"{bucket}_{_safe_id(str(rec.get('scene_id') or 'raw'))}"
        active = filter_active_glossary(domain_glossary, chunk_ko)
        ctx = ChunkContext(
            case_id=case_id,
            chunk_index=0,
            source_paragraphs=chunk_ko,
            prev_tail=(),
            glossary=active,
            prev_summary="",
            source_lang=SourceLang.KO,
            genre=str(rec.get("genre") or ""),
        )
        selected.append((ctx, bucket))
    if len(selected) < target:
        raise ValueError(
            f"Bucket {bucket!r} only had {len(selected)} untouched raw scenes (requested {target})"
        )
    return selected


def select_mid_idiom_prompts(
    rows: Iterable[Mapping[str, Any]],
    *,
    target: int,
    sft_norms: set[str],
    holdout_norm: set[str],
    holdout_subs: Sequence[str],
    domain_glossary: Sequence[GlossaryEntry],
    seen_norms: set[str],
    start_row: int = 4500,
    end_row: int = 21000,
    chunk_size: int = 4,
    seed: int = 2043,
) -> list[tuple[ChunkContext, str]]:
    """Select clean untouched IdiomTranslate30 ko->en[start_row:end_row] prompts (zero idiom overlap with tail)."""
    if target <= 0:
        return []
    ko_rows = [
        r
        for r in rows
        if str(r.get("source_language", "")).strip().lower() in ("korean", "ko")
        and str(r.get("target_language", "")).strip().lower() in ("english", "en")
    ]
    tail_idioms = {
        _norm_ws(str(r.get("idiom") or ""))
        for r in ko_rows[end_row:]
        if _norm_ws(str(r.get("idiom") or ""))
    }
    # Also exclude any idiom whose sentence matches any holdout text
    for r in ko_rows:
        sent = str(r.get("sentence") or "")
        if sent and _is_holdout_leak(sent, holdout_norm, holdout_subs):
            idiom_norm = _norm_ws(str(r.get("idiom") or ""))
            if idiom_norm:
                tail_idioms.add(idiom_norm)

    # Pick at most 1 clean sentence per unique idiom so chunks span diverse idioms
    by_idiom: dict[str, list[str]] = {}
    for r in ko_rows[start_row:end_row]:
        idiom_norm = _norm_ws(str(r.get("idiom") or ""))
        if idiom_norm and idiom_norm in tail_idioms:
            continue
        cleaned = clean_korean_line(
            str(r.get("sentence") or ""),
            min_chars=15,
            max_chars=280,
            min_hangul=6,
        )
        if not cleaned:
            continue
        if cleaned in sft_norms or cleaned in seen_norms:
            continue
        if _is_holdout_leak(cleaned, holdout_norm, holdout_subs):
            continue
        key = idiom_norm or cleaned
        by_idiom.setdefault(key, []).append(cleaned)

    rng = random.Random(seed)
    idiom_keys = sorted(by_idiom.keys())
    rng.shuffle(idiom_keys)

    lines: list[str] = []
    local_seen: set[str] = set()
    needed = target * chunk_size
    for k in idiom_keys:
        cands = list(by_idiom[k])
        rng.shuffle(cands)
        for sent in cands:
            if sent not in local_seen:
                local_seen.add(sent)
                lines.append(sent)
                break
        if len(lines) >= needed:
            break

    if len(lines) < needed:
        raise ValueError(
            f"Only {len(lines)} clean untouched idiom sentences in [{start_row}:{end_row}] (need {needed})"
        )

    prompts: list[tuple[ChunkContext, str]] = []
    for idx in range(target):
        chunk_ko = tuple(lines[idx * chunk_size : (idx + 1) * chunk_size])
        for p in chunk_ko:
            seen_norms.add(_norm_ws(p))
        active = filter_active_glossary(domain_glossary, chunk_ko)
        ctx = ChunkContext(
            case_id=f"v9dpo_idiom_{idx:05d}",
            chunk_index=0,
            source_paragraphs=chunk_ko,
            prev_tail=(),
            glossary=active,
            prev_summary="",
            source_lang=SourceLang.KO,
            genre="idiomatic_prose",
        )
        prompts.append((ctx, "idiom_prose"))
    return prompts


def _load_jsonl_records(paths: Sequence[Path]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for p in paths:
        if not p.is_file():
            continue
        for line in p.read_text(encoding="utf-8-sig").splitlines():
            if line.strip():
                records.append(json.loads(line))
    return records


def _download_idiom_rows() -> list[dict[str, Any]]:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    idiom_path = hf_hub_download(
        repo_id="kenantang/IdiomTranslate30",
        repo_type="dataset",
        filename="IdiomTranslate30.parquet",
    )
    table = pq.read_table(
        idiom_path,
        columns=["source_language", "target_language", "idiom", "sentence"],
    )
    return table.to_pylist()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build untouched, zero-leakage v9 DPO prompt bank for on-policy rollouts."
    )
    parser.add_argument(
        "--output-jsonl",
        default=str(_REPO_ROOT / "data" / "v9_e4b_dpo" / "v9_e4b_dpo_prompts.jsonl"),
    )
    parser.add_argument(
        "--summary-json",
        default=str(_REPO_ROOT / "data" / "v9_e4b_dpo" / "v9_e4b_dpo_prompts_summary.json"),
    )
    parser.add_argument("--murim-tail", type=int, default=35)
    parser.add_argument("--murim-raw", type=int, default=15)
    parser.add_argument("--high-fantasy-tail", type=int, default=35)
    parser.add_argument("--high-fantasy-raw", type=int, default=15)
    parser.add_argument("--system-fantasy-tail", type=int, default=35)
    parser.add_argument("--system-fantasy-raw", type=int, default=15)
    parser.add_argument("--idiom-target", type=int, default=90)
    parser.add_argument("--novel-1930-tail", type=int, default=60)
    parser.add_argument("--aihub-drama-raw", type=int, default=40)
    parser.add_argument("--multisession-raw", type=int, default=20)
    parser.add_argument(
        "--exclude-prompts-jsonl",
        action="append",
        default=[],
        help="Repeatable prior DPO prompt JSONL whose source paragraphs must be strictly excluded.",
    )
    parser.add_argument("--seed", type=int, default=2040)
    args = parser.parse_args(argv)

    data_dir = _REPO_ROOT / "data"
    sft_paths = [
        data_dir / "v9_general" / "v9_general_sft_stage1.jsonl",
        data_dir / "v9_gemma4" / "v9_fantasy_stage2.jsonl",
    ]
    sft_norms = collect_sft_source_norms(sft_paths)
    excluded_prompt_paths = [Path(p) for p in args.exclude_prompts_jsonl if str(p).strip()]
    excluded_prompt_norms = collect_prompt_source_norms(excluded_prompt_paths)
    blocked_norms = sft_norms | excluded_prompt_norms

    public_holdouts = load_all_holdout_texts(_REPO_ROOT)
    local_holdouts = collect_local_holdout_texts(data_dir / "v9_gemma4" / "holdout_scenes.jsonl")
    all_holdouts = [*public_holdouts, *local_holdouts]
    holdout_norm, holdout_subs = _build_holdout_index(all_holdouts)
    domain_glossary = _load_domain_glossary(_REPO_ROOT)

    fantasy_translated = _load_jsonl_records(
        [
            data_dir / "v9_gemma4" / "agy_translations_fantasy.jsonl",
            data_dir / "v9_gemma4" / "pi_translations.jsonl",
            data_dir / "v9_gemma4" / "agy_translations_pilot.jsonl",
        ]
    )
    translated_fantasy_sids = {str(r.get("scene_id") or "") for r in fantasy_translated}
    fantasy_raw = _load_jsonl_records([data_dir / "v9_gemma4" / "raw_scenes.jsonl"])

    general_translated = _load_jsonl_records(
        [
            data_dir / "v9_general" / "pi_translations.jsonl",
            data_dir / "v9_general" / "agy_translations.jsonl",
        ]
    )
    translated_general_sids = {str(r.get("scene_id") or "") for r in general_translated}
    general_raw = _load_jsonl_records([data_dir / "v9_general" / "raw_scenes.jsonl"])

    seen_norms: set[str] = set()
    prompts: list[tuple[ChunkContext, str]] = []

    for offset, (bucket, n_tail, n_raw) in enumerate(
        [
            ("local_murim", args.murim_tail, args.murim_raw),
            ("local_high_fantasy", args.high_fantasy_tail, args.high_fantasy_raw),
            ("local_system_fantasy", args.system_fantasy_tail, args.system_fantasy_raw),
        ]
    ):
        prompts.extend(
            select_unseen_tail_chunks(
                fantasy_translated,
                bucket=bucket,
                target=n_tail,
                sft_norms=blocked_norms,
                holdout_norm=holdout_norm,
                holdout_subs=holdout_subs,
                domain_glossary=domain_glossary,
                seen_norms=seen_norms,
                seed=args.seed + offset * 10 + 1,
                require_tail=True,
            )
        )
        prompts.extend(
            select_untouched_raw_scenes(
                fantasy_raw,
                bucket=bucket,
                target=n_raw,
                skip_scene_ids=translated_fantasy_sids,
                sft_norms=blocked_norms,
                holdout_norm=holdout_norm,
                holdout_subs=holdout_subs,
                domain_glossary=domain_glossary,
                seen_norms=seen_norms,
                seed=args.seed + offset * 10 + 2,
            )
        )

    if args.idiom_target > 0:
        idiom_rows = _download_idiom_rows()
        prompts.extend(
            select_mid_idiom_prompts(
                idiom_rows,
                target=args.idiom_target,
                sft_norms=blocked_norms,
                holdout_norm=holdout_norm,
                holdout_subs=holdout_subs,
                domain_glossary=domain_glossary,
                seen_norms=seen_norms,
                seed=args.seed + 50,
            )
        )

    prompts.extend(
        select_unseen_tail_chunks(
            general_translated,
            bucket="ko_1930_novel",
            target=args.novel_1930_tail,
            sft_norms=blocked_norms,
            holdout_norm=holdout_norm,
            holdout_subs=holdout_subs,
            domain_glossary=domain_glossary,
            seen_norms=seen_norms,
            seed=args.seed + 60,
            require_tail=True,
        )
    )
    prompts.extend(
        select_untouched_raw_scenes(
            general_raw,
            bucket="aihub_drama",
            target=args.aihub_drama_raw,
            skip_scene_ids=translated_general_sids,
            sft_norms=blocked_norms,
            holdout_norm=holdout_norm,
            holdout_subs=holdout_subs,
            domain_glossary=domain_glossary,
            seen_norms=seen_norms,
            seed=args.seed + 70,
        )
    )
    prompts.extend(
        select_untouched_raw_scenes(
            general_raw,
            bucket="multisession_dialogue",
            target=args.multisession_raw,
            skip_scene_ids=translated_general_sids,
            sft_norms=blocked_norms,
            holdout_norm=holdout_norm,
            holdout_subs=holdout_subs,
            domain_glossary=domain_glossary,
            seen_norms=seen_norms,
            seed=args.seed + 80,
        )
    )

    prompts = _interleave_by_domain(prompts)

    # Strict triple-leakage verification: zero overlap with holdouts, SFT, or excluded DPO prompts
    assert_no_prompt_leakage(prompts, all_holdouts)
    sft_overlap = sum(
        1
        for ctx, _dom in prompts
        for para in ctx.source_paragraphs
        if _norm_ws(para) in sft_norms
    )
    if sft_overlap > 0:
        raise ValueError(f"SFT overlap detected in DPO prompts: {sft_overlap} paragraph(s)")
    prior_prompt_overlap = sum(
        1
        for ctx, _dom in prompts
        for para in ctx.source_paragraphs
        if _norm_ws(para) in excluded_prompt_norms
    )
    if prior_prompt_overlap > 0:
        raise ValueError(
            f"Prior DPO prompt overlap detected: {prior_prompt_overlap} paragraph(s)"
        )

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
    tail_by_domain = Counter(dom for ctx, dom in prompts if ctx.prev_tail)
    summary = {
        "total_prompts": len(prompts),
        "total_paragraphs": sum(len(ctx.source_paragraphs) for ctx, _d in prompts),
        "by_domain": dict(sorted(by_domain.items())),
        "with_prev_tail": sum(1 for ctx, _d in prompts if ctx.prev_tail),
        "with_prev_tail_by_domain": dict(sorted(tail_by_domain.items())),
        "with_glossary": sum(1 for ctx, _d in prompts if ctx.glossary),
        "mean_first_person_ratio": round(
            sum(first_person_ratio(ctx.source_paragraphs) for ctx, _d in prompts)
            / max(1, len(prompts)),
            4,
        ),
        "sft_overlap_paragraphs": sft_overlap,
        "excluded_prompt_overlap_paragraphs": prior_prompt_overlap,
        "holdout_texts_checked": len(all_holdouts),
    }
    sum_path = Path(args.summary_json)
    sum_path.parent.mkdir(parents=True, exist_ok=True)
    sum_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[v9-dpo-prompts] Saved {len(prompts)} zero-leakage prompts -> {out_path}\n"
        f"{json.dumps(summary, indent=2)}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
