#!/usr/bin/env python3
"""Build the Stage 1 balanced v9-General native-Korean raw scene bank (~30,000 chunks, Cadence-scale).

Buckets (all ungated open datasets, zero fantasy-book bias):
  1. ko_1930_novel          (9,000 chunks, werty1248/Korean-1930-Novel-Scene-Summarize)
  2. multisession_dialogue  (7,000 chunks, nayohan/141_korean_multi_session_dialogue)
  3. ted_narrative          (6,500 chunks, msarmi9/korean-english-multitarget-ted-talks-task)
  4. aihub_drama            (6,000 chunks, AIHub source=71382 modern dialogue)
  5. bryan_fiction          (  750 chunks, Bryan35406/* modern Korean fiction)
  6. idiom_prose            (  750 chunks, kenantang/IdiomTranslate30 head < 4500 only)

Strictly disjoint from all 5 public benchmarks, local private *_ch*.jsonl holdouts,
and any already-translated scenes in data/v9_gemma4/{pi_translations,agy_translations_pilot}.jsonl.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
_SCRIPTS_DIR = Path(__file__).resolve().parent
for _p in (str(_SRC_DIR), str(_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from build_v7_proving_ground import (  # noqa: E402
    SourceScene,
    _build_holdout_index,
    _download_v7_hf_sources,
    _is_holdout_leak,
    _norm_ws,
    build_aihub_drama_scenes,
    build_bryan_clean_scenes,
    build_multisession_dialogue_scenes,
    build_ted_narrative_scenes,
    clean_korean_line,
    interleave_scenes_by_bucket,
    load_all_holdout_texts,
)
from build_v9_scenes import (  # noqa: E402
    _download_1930_novel_rows,
    _summarize_scenes,
    build_1930_novel_scenes,
    serialize_source_scene,
)


def _load_existing_translated_paragraphs(paths: Sequence[Path]) -> set[str]:
    """Collect normalized Korean source paragraphs already translated in prior wave JSONLs."""
    seen: set[str] = set()
    for path in paths:
        if not path.is_file():
            continue
        for raw_line in path.read_text(encoding="utf-8-sig").splitlines():
            if not raw_line.strip():
                continue
            try:
                rec = json.loads(raw_line)
            except json.JSONDecodeError:
                continue
            for ch in rec.get("chunks") or ():
                for para in ch.get("source_paragraphs") or ():
                    norm = _norm_ws(str(para))
                    if norm:
                        seen.add(norm)
    return seen


def _collect_excluded_idioms(rows: Sequence[Mapping[str, Any]], *, skip_head: int = 5000) -> set[str]:
    """Collect all normalized idioms appearing in the IdiomTranslate30 holdout tail."""
    excluded: set[str] = set()
    ko_rows = [
        r
        for r in rows
        if str(r.get("source_language", "")).strip().lower() in ("korean", "ko")
        and str(r.get("target_language", "")).strip().lower() in ("english", "en")
    ]
    for r in ko_rows[skip_head:]:
        idiom = _norm_ws(str(r.get("idiom") or ""))
        if idiom:
            excluded.add(idiom)
    return excluded


def build_idiom_train_scenes(
    rows: Iterable[Mapping[str, Any]],
    *,
    holdout_norm: set[str],
    excluded_idioms: Iterable[str] = (),
    exact_skip_norm: set[str] | None = None,
    max_head_rows: int = 4500,
    target_chunks: int = 650,
    chunk_size: int = 6,
    seed: int = 2031,
) -> list[SourceScene]:
    """Build 6-line idiom_prose SourceScenes strictly from the ko->en head slice (< max_head_rows)."""
    h_norm, h_subs = _build_holdout_index(sorted(holdout_norm))
    ex_idioms = {_norm_ws(str(x)) for x in excluded_idioms if str(x).strip()}
    skip_norm = exact_skip_norm or set()

    ko_en_rows: list[Mapping[str, Any]] = []
    for row in rows:
        if (
            str(row.get("source_language", "")).strip().lower() in ("korean", "ko")
            and str(row.get("target_language", "")).strip().lower() in ("english", "en")
        ):
            ko_en_rows.append(row)

    head_rows = ko_en_rows[:max_head_rows]
    seen_ko: set[str] = set()
    clean_lines: list[str] = []
    for row in head_rows:
        idiom = _norm_ws(str(row.get("idiom") or ""))
        if idiom and idiom in ex_idioms:
            continue
        cleaned = clean_korean_line(
            str(row.get("sentence") or ""),
            min_chars=12,
            max_chars=350,
            min_hangul=5,
        )
        if not cleaned:
            continue
        if cleaned in seen_ko or cleaned in skip_norm:
            continue
        if h_norm and _is_holdout_leak(cleaned, h_norm, h_subs):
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
                bucket="idiom_prose",
                scene_id=f"idiom_{idx:05d}",
                genre="idiomatic_prose",
                rolling_tail=0,
                paragraphs=tuple(group),
                max_chunk_paragraphs=chunk_size,
            )
        )
    return scenes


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


def _filter_prior_translated_scenes(
    scenes: Sequence[SourceScene],
    prior_norm: set[str],
) -> tuple[list[SourceScene], int]:
    if not prior_norm:
        return list(scenes), 0
    kept: list[SourceScene] = []
    dropped = 0
    for sc in scenes:
        if any(_norm_ws(p) in prior_norm for p in sc.paragraphs):
            dropped += 1
            continue
        kept.append(sc)
    return kept, dropped


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build Stage 1 v9-General raw scene bank.")
    parser.add_argument("--data-dir", default=str(_REPO_ROOT / "data"))
    parser.add_argument("--output-dir", default=str(_REPO_ROOT / "data" / "v9_general"))
    parser.add_argument("--aihub-chunks", type=int, default=6000)
    parser.add_argument("--novel-1930-chunks", type=int, default=9000)
    parser.add_argument("--multisession-chunks", type=int, default=7000)
    parser.add_argument("--ted-chunks", type=int, default=6500)
    parser.add_argument("--idiom-chunks", type=int, default=750)
    parser.add_argument("--bryan-chunks", type=int, default=750)
    parser.add_argument("--idiom-max-head", type=int, default=4500)
    parser.add_argument("--idiom-holdout-skip-head", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=2031)
    args = parser.parse_args(argv)

    data_dir = Path(args.data_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    holdout_texts = load_all_holdout_texts(_REPO_ROOT)
    holdout_norm, holdout_subs = _build_holdout_index(holdout_texts)

    prior_paths = [
        data_dir / "v9_gemma4" / "pi_translations.jsonl",
        data_dir / "v9_gemma4" / "agy_translations_pilot.jsonl",
    ]
    prior_norm = _load_existing_translated_paragraphs(prior_paths)
    print(f"[skip] Loaded {len(prior_norm)} already-translated paragraphs from prior v9 waves", flush=True)

    print("[download] Fetching open HF sources (AIHub, TED, Bryan, Multi-Session, 1930 Novel, IdiomTranslate30)...", flush=True)
    aihub_rows, ted_rows, bryan_rows, ms_rows = _download_v7_hf_sources()
    novel_1930_rows = _download_1930_novel_rows()
    idiom_rows = _download_idiom_rows()

    excluded_idioms = _collect_excluded_idioms(idiom_rows, skip_head=args.idiom_holdout_skip_head)
    print(
        f"[idiom] total_rows={len(idiom_rows)} excluded_tail_idioms={len(excluded_idioms)} "
        f"max_head_rows={args.idiom_max_head}",
        flush=True,
    )

    aihub_scenes = build_aihub_drama_scenes(
        aihub_rows,
        holdout_norm=holdout_norm,
        target_chunks=args.aihub_chunks + 80,
        seed=args.seed,
    )
    ted_scenes = build_ted_narrative_scenes(
        ted_rows,
        holdout_norm=holdout_norm,
        target_chunks=args.ted_chunks + 80,
    )
    bryan_scenes = build_bryan_clean_scenes(
        bryan_rows,
        holdout_norm=holdout_norm,
        target_chunks=args.bryan_chunks + 80,
    )
    ms_scenes = build_multisession_dialogue_scenes(
        ms_rows,
        holdout_norm=holdout_norm,
        target_chunks=args.multisession_chunks + 80,
    )
    novel_1930_scenes = build_1930_novel_scenes(
        novel_1930_rows,
        target_chunks=args.novel_1930_chunks + 200,
        holdout_norm=holdout_norm,
        seed=args.seed + 1,
    )
    idiom_scenes = build_idiom_train_scenes(
        idiom_rows,
        holdout_norm=holdout_norm,
        excluded_idioms=excluded_idioms,
        exact_skip_norm=prior_norm,
        max_head_rows=args.idiom_max_head,
        target_chunks=args.idiom_chunks,
        seed=args.seed + 2,
    )

    def _trim_and_cap(scenes: Sequence[SourceScene], target_chunks: int) -> tuple[list[SourceScene], int]:
        filtered, dropped = _filter_prior_translated_scenes(scenes, prior_norm)
        capped: list[SourceScene] = []
        running = 0
        for sc in filtered:
            capped.append(sc)
            running += sc.expected_chunks()
            if running >= target_chunks:
                break
        return capped, dropped

    bucket_specs = [
        ("aihub_drama", aihub_scenes, args.aihub_chunks),
        ("ko_1930_novel", novel_1930_scenes, args.novel_1930_chunks),
        ("multisession_dialogue", ms_scenes, args.multisession_chunks),
        ("ted_narrative", ted_scenes, args.ted_chunks),
        ("idiom_prose", idiom_scenes, args.idiom_chunks),
        ("bryan_fiction", bryan_scenes, args.bryan_chunks),
    ]

    all_scenes: list[SourceScene] = []
    skipped_prior_by_bucket: dict[str, int] = {}
    for b_name, b_scenes, b_target in bucket_specs:
        capped, dropped = _trim_and_cap(b_scenes, b_target)
        skipped_prior_by_bucket[b_name] = dropped
        all_scenes.extend(capped)

    # Zero-leakage assertion against all benchmark holdouts.
    overlap_count = 0
    for sc in all_scenes:
        for p in sc.paragraphs:
            if _is_holdout_leak(_norm_ws(p), holdout_norm, holdout_subs):
                overlap_count += 1
                raise RuntimeError(f"Holdout leakage detected in {sc.bucket}/{sc.scene_id}")

    interleaved = interleave_scenes_by_bucket(all_scenes)
    if not interleaved:
        raise RuntimeError("No v9-General scenes produced")

    raw_path = out_dir / "raw_scenes.jsonl"
    summary_path = out_dir / "raw_scenes_summary.json"
    raw_path.write_text(
        "\n".join(json.dumps(serialize_source_scene(sc), ensure_ascii=False) for sc in interleaved) + "\n",
        encoding="utf-8",
    )

    summary = {
        "train": _summarize_scenes(interleaved),
        "skipped_prior_scenes_by_bucket": skipped_prior_by_bucket,
        "idiom_excluded_tail_idioms": len(excluded_idioms),
        "holdout_overlap": overlap_count,
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
