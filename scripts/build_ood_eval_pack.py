#!/usr/bin/env python3
"""Build a deterministic 4-domain Korean->English Out-of-Distribution (OOD) eval pack."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from webnovel_tl import (  # noqa: E402
    ComparisonDocument,
    FilterConfig,
    ParallelPair,
    SegmentPair,
    SourceLang,
    assert_valid_document,
    dump_jsonl,
    is_clean_pair,
    load_jsonl,
)

_WS_RE = re.compile(r"\s+")

_AIHUB_DRAMA_FILTER = FilterConfig(
    min_ko_chars=18,
    max_ko_chars=300,
    min_en_chars=20,
    max_en_chars=400,
    min_len_ratio=0.9,
    max_len_ratio=4.0,
    reject_paren_gloss=True,
    reject_stage_cues=True,
)

_IDIOM_FILTER = FilterConfig(
    min_ko_chars=10,
    max_ko_chars=350,
    min_en_chars=10,
    max_en_chars=450,
    min_len_ratio=0.7,
    max_len_ratio=5.0,
    reject_paren_gloss=True,
    reject_stage_cues=True,
)


def _norm(text: str) -> str:
    return _WS_RE.sub(" ", text).strip()


def _is_truthy(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        return val.strip().lower() in {"true", "1", "yes"}
    return bool(val)


def build_wmt24pp_literary_doc(rows: Iterable[Mapping[str, Any]]) -> ComparisonDocument:
    """Build ood_wmt24pp_literary ComparisonDocument (target=KO raw, source=EN ref)."""
    segments: list[SegmentPair] = []
    for row in rows:
        if row.get("domain") != "literary":
            continue
        if _is_truthy(row.get("is_bad_source")):
            continue
        ko = str(row.get("target") or "").strip()
        en = str(row.get("source") or "").strip()
        if not ko or not en:
            continue
        segments.append(SegmentPair(index=len(segments), raw=ko, human=en))

    if not segments:
        raise ValueError("No valid literary segments found in WMT24++ rows")

    doc = ComparisonDocument(
        case_id="ood_wmt24pp_literary",
        source_lang=SourceLang.KO,
        genre="literary_fiction",
        prev_summary="Reverse-aligned published literary passages from WMT24++ (en->ko).",
        segments=tuple(segments),
    )
    assert_valid_document(doc)
    return doc


def build_aihub_drama_test_doc(
    rows: Iterable[Mapping[str, Any]],
    *,
    limit: int = 100,
    seed: int = 2026,
) -> ComparisonDocument:
    """Build ood_aihub_drama_test ComparisonDocument from held-out AIHub source=71382 rows."""
    seen_ko: set[str] = set()
    clean: list[tuple[str, str]] = []
    for row in rows:
        if str(row.get("source", "")).strip() != "71382":
            continue
        ko = str(row.get("ko") or "").strip()
        en = str(row.get("en") or "").strip()
        ok, _ = is_clean_pair(ParallelPair(ko=ko, en=en), config=_AIHUB_DRAMA_FILTER)
        if not ok:
            continue
        norm_ko = _norm(ko)
        if norm_ko in seen_ko:
            continue
        seen_ko.add(norm_ko)
        clean.append((ko, en))

    rng = random.Random(seed)
    rng.shuffle(clean)
    chosen = clean[:limit]
    if not chosen:
        raise ValueError("No clean AIHub source=71382 segments found")

    segments = tuple(
        SegmentPair(index=idx, raw=ko, human=en)
        for idx, (ko, en) in enumerate(chosen)
    )
    doc = ComparisonDocument(
        case_id="ood_aihub_drama_test",
        source_lang=SourceLang.KO,
        genre="drama_dialogue",
        prev_summary="Independent Korean broadcast and drama lines from AIHub test split.",
        segments=segments,
    )
    assert_valid_document(doc)
    return doc


def build_idiom_holdout_doc(
    rows: Iterable[Mapping[str, Any]],
    *,
    skip_head: int = 5000,
    limit: int = 60,
) -> ComparisonDocument:
    """Build ood_idiom_holdout from tail Korean->English rows of IdiomTranslate30."""
    ko_en_rows: list[Mapping[str, Any]] = [
        r
        for r in rows
        if r.get("source_language") == "Korean" and r.get("target_language") == "English"
    ]
    tail_rows = ko_en_rows[skip_head:] if len(ko_en_rows) > skip_head else []
    if not tail_rows:
        raise ValueError(
            f"IdiomTranslate30 Korean->English rows ({len(ko_en_rows)}) did not exceed skip_head={skip_head}"
        )

    seen_idioms: set[str] = set()
    seen_sentences: set[str] = set()
    chosen: list[tuple[str, str]] = []
    for row in reversed(tail_rows):
        idiom = _norm(str(row.get("idiom") or ""))
        ko = str(row.get("sentence") or "").strip()
        en = str(row.get("translate_creatively") or "").strip()
        norm_ko = _norm(ko)
        if not idiom or not ko or not en:
            continue
        if idiom in seen_idioms or norm_ko in seen_sentences:
            continue
        ok, _ = is_clean_pair(ParallelPair(ko=ko, en=en), config=_IDIOM_FILTER)
        if not ok:
            continue
        seen_idioms.add(idiom)
        seen_sentences.add(norm_ko)
        chosen.append((ko, en))
        if len(chosen) >= limit:
            break

    if not chosen:
        raise ValueError("No clean tail idiom holdout segments found")

    segments = tuple(
        SegmentPair(index=idx, raw=ko, human=en)
        for idx, (ko, en) in enumerate(chosen)
    )
    doc = ComparisonDocument(
        case_id="ood_idiom_holdout",
        source_lang=SourceLang.KO,
        genre="idiomatic_prose",
        prev_summary="Held-out Korean figurative idiom sentences (creative reference track).",
        segments=segments,
    )
    assert_valid_document(doc)
    return doc


def _download_hf_sources() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq

    wmt_path = hf_hub_download(
        repo_id="google/wmt24pp",
        repo_type="dataset",
        filename="en-ko_KR.jsonl",
    )
    wmt_rows = [
        json.loads(line)
        for line in Path(wmt_path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    aihub_path = hf_hub_download(
        repo_id="traintogpb/aihub-koen-translation-integrated-small-100k",
        repo_type="dataset",
        filename="test.csv",
    )
    with Path(aihub_path).open("r", encoding="utf-8-sig", newline="") as f:
        aihub_rows = list(csv.DictReader(f))

    idiom_path = hf_hub_download(
        repo_id="kenantang/IdiomTranslate30",
        repo_type="dataset",
        filename="IdiomTranslate30.parquet",
    )
    table = pq.read_table(
        idiom_path,
        columns=[
            "source_language",
            "target_language",
            "idiom",
            "sentence",
            "translate_creatively",
        ],
    )
    idiom_rows = table.to_pylist()
    return wmt_rows, aihub_rows, idiom_rows


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build 4-domain OOD eval pack under data/eval_packs/ood_v1.")
    parser.add_argument(
        "--output-dir",
        default=str(_REPO_ROOT / "data" / "eval_packs" / "ood_v1"),
    )
    parser.add_argument("--aihub-limit", type=int, default=100)
    parser.add_argument("--idiom-skip-head", type=int, default=5000)
    parser.add_argument("--idiom-limit", type=int, default=60)
    args = parser.parse_args(argv)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[download] Fetching WMT24++, AIHub test.csv, and IdiomTranslate30...", flush=True)
    wmt_rows, aihub_rows, idiom_rows = _download_hf_sources()

    wmt_doc = build_wmt24pp_literary_doc(wmt_rows)
    aihub_doc = build_aihub_drama_test_doc(aihub_rows, limit=args.aihub_limit)
    idiom_doc = build_idiom_holdout_doc(
        idiom_rows, skip_head=args.idiom_skip_head, limit=args.idiom_limit
    )
    stress_doc = load_jsonl(
        (_REPO_ROOT / "benchmarks" / "ko_webnovel_stress.jsonl").read_text(encoding="utf-8")
    )

    case_specs: list[tuple[ComparisonDocument, str, int]] = [
        (wmt_doc, "ood_wmt24pp_literary.jsonl", 3),
        (aihub_doc, "ood_aihub_drama_test.jsonl", 0),
        (idiom_doc, "ood_idiom_holdout.jsonl", 0),
        (stress_doc, "ko_webnovel_stress_v1.jsonl", 3),
    ]

    manifest_cases: list[dict[str, Any]] = []
    for doc, fname, rolling_tail in case_specs:
        payload = dump_jsonl(doc)
        dest = out_dir / fname
        dest.write_text(payload, encoding="utf-8")
        digest = _sha256_bytes(payload.encode("utf-8"))
        manifest_cases.append(
            {
                "case_id": doc.case_id,
                "file": fname,
                "genre": doc.genre,
                "segment_count": len(doc.segments),
                "rolling_tail_paragraphs": rolling_tail,
                "sha256": digest,
            }
        )
        print(
            f"[ok] {doc.case_id}: {len(doc.segments)} segments, "
            f"rolling_tail={rolling_tail} -> {dest.name}",
            flush=True,
        )

    manifest = {
        "pack_id": "ood_v1",
        "cases": manifest_cases,
        "total_segments": sum(c["segment_count"] for c in manifest_cases),
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[saved] Wrote manifest ({manifest['total_segments']} total segments) to {out_dir / 'manifest.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
