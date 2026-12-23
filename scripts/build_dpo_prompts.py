#!/usr/bin/env python3
"""Build a POV-balanced, zero-leakage prompt suite for on-policy DPO rollouts."""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
_SCRIPTS_DIR = Path(__file__).resolve().parent
for _p in (str(_SRC_DIR), str(_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from distill_v5_teacher import (  # noqa: E402
    BALANCED_BRYAN_ORDER,
    _collect_holdout_texts,
    _load_domain_glossary,
    _norm_ws,
    _safe_id,
)
from webnovel_tl import (  # noqa: E402
    ChunkContext,
    GlossaryEntry,
    SourceLang,
    load_jsonl,
)
from webnovel_tl.translate import chunk_paragraphs, filter_active_glossary  # noqa: E402

_FIRST_PERSON_RE = re.compile(r"(?:^|[\s\"'“‘])(나는|내가|나의|나를|난|내|우리는|우리가|우리를|우리의)(?:$|[\s,.?!\"'”’])")
_HANGUL_RE = re.compile(r"[\uac00-\ud7a3]")


def first_person_ratio(paragraphs: Sequence[str]) -> float:
    """Return fraction of paragraphs containing explicit Korean 1st-person markers."""
    if not paragraphs:
        return 0.0
    hits = sum(1 for p in paragraphs if _FIRST_PERSON_RE.search(p))
    return round(hits / len(paragraphs), 4)


def serialize_chunk_context(ctx: ChunkContext, *, domain: str = "") -> dict[str, Any]:
    """Serialize a ChunkContext + domain label into canonical JSON-friendly dict."""
    return {
        "case_id": ctx.case_id,
        "chunk_index": ctx.chunk_index,
        "domain": domain,
        "source_paragraphs": list(ctx.source_paragraphs),
        "prev_tail": list(ctx.prev_tail),
        "glossary": [
            {
                "source": g.source,
                "target": g.target,
                "category": g.category,
                "notes": g.notes,
            }
            for g in ctx.glossary
        ],
        "prev_summary": ctx.prev_summary,
        "source_lang": ctx.source_lang.value,
        "genre": ctx.genre,
    }


def deserialize_chunk_context(obj: Mapping[str, Any]) -> tuple[ChunkContext, str]:
    """Restore (ChunkContext, domain) from a serialized rollout prompt record."""
    glossary = tuple(
        GlossaryEntry(
            source=str(g["source"]),
            target=str(g["target"]),
            category=str(g.get("category", "")),
            notes=str(g.get("notes", "")),
        )
        for g in obj.get("glossary", ())
    )
    ctx = ChunkContext(
        case_id=str(obj["case_id"]),
        chunk_index=int(obj["chunk_index"]),
        source_paragraphs=tuple(str(p) for p in obj["source_paragraphs"]),
        prev_tail=tuple(str(p) for p in obj.get("prev_tail", ())),
        glossary=glossary,
        prev_summary=str(obj.get("prev_summary", "")),
        source_lang=SourceLang(str(obj.get("source_lang", SourceLang.KO.value))),
        genre=str(obj.get("genre", "")),
    )
    return ctx, str(obj.get("domain", ""))


def assert_no_prompt_leakage(
    prompts: Sequence[tuple[ChunkContext, str]],
    holdout_texts: Sequence[str],
) -> None:
    """Fail fast if any rollout prompt source paragraph overlaps with holdout texts."""
    holdout_norm = {_norm_ws(t) for t in holdout_texts if t and t.strip()}
    holdout_subs = [h for h in holdout_norm if len(h) >= 8]
    for ctx, _domain in prompts:
        for para in ctx.source_paragraphs:
            norm_p = _norm_ws(para)
            if norm_p in holdout_norm or any(sub in norm_p for sub in holdout_subs):
                raise ValueError(
                    f"Eval leakage detected in prompt {ctx.case_id}#c{ctx.chunk_index}: {para[:80]!r}"
                )


def _is_leaked(text: str, holdout_norm: set[str], holdout_subs: Sequence[str]) -> bool:
    norm_p = _norm_ws(text)
    if not norm_p:
        return True
    return norm_p in holdout_norm or any(sub in norm_p for sub in holdout_subs)


def _load_preserved_prompts(
    path: Path,
) -> tuple[list[tuple[ChunkContext, str]], set[tuple[str, int]], set[str]]:
    """Load existing prompts while collecting seen keys and normalized paragraphs for dedup."""
    prompts: list[tuple[ChunkContext, str]] = []
    seen_keys: set[tuple[str, int]] = set()
    seen_norms: set[str] = set()
    for raw_line in path.read_text(encoding="utf-8-sig").splitlines():
        if not raw_line.strip():
            continue
        ctx, domain = deserialize_chunk_context(json.loads(raw_line))
        key = (ctx.case_id, ctx.chunk_index)
        if key in seen_keys:
            continue
        seen_keys.add(key)
        for p in ctx.source_paragraphs:
            norm_p = _norm_ws(p)
            if norm_p:
                seen_norms.add(norm_p)
        prompts.append((ctx, domain))
    return prompts, seen_keys, seen_norms


def _collect_seed_prompts(
    repo_root: Path,
    *,
    skip_keys: set[tuple[str, int]] | None = None,
    skip_norms: set[str] | None = None,
) -> list[tuple[ChunkContext, str]]:
    prompts: list[tuple[ChunkContext, str]] = []
    seen_keys = skip_keys or set()
    seen_norms = skip_norms or set()
    specs = (
        ("webnovel_seed", "ko_webnovel_train_seed.jsonl"),
        ("webnovel_seed", "ko_webnovel_train_seed_v2.jsonl"),
    )
    for domain, fname in specs:
        path = repo_root / "benchmarks" / fname
        if not path.is_file():
            continue
        doc = load_jsonl(path.read_text(encoding="utf-8-sig"))
        ko_paras = [s.raw for s in doc.segments]
        human_paras = [s.human or "" for s in doc.segments]
        chunks = chunk_paragraphs(ko_paras, max_chars=1000, max_paragraphs=6)
        for c_idx, (start_idx, chunk_ko) in enumerate(chunks):
            if (doc.case_id, c_idx) in seen_keys:
                continue
            if any(_norm_ws(p) in seen_norms for p in chunk_ko):
                continue
            prev_tail = (
                tuple(t.strip() for t in human_paras[max(0, start_idx - 3) : start_idx] if t.strip())
                if start_idx > 0
                else ()
            )
            active = filter_active_glossary(doc.glossary, chunk_ko)
            ctx = ChunkContext(
                case_id=doc.case_id,
                chunk_index=c_idx,
                source_paragraphs=chunk_ko,
                prev_tail=prev_tail,
                glossary=active,
                prev_summary=doc.prev_summary,
                source_lang=doc.source_lang,
                genre=doc.genre or "webnovel_fantasy",
            )
            prompts.append((ctx, domain))
    return prompts


def _collect_bryan_prompts(
    dataset_rows_by_tag: Sequence[tuple[str, Sequence[Mapping[str, Any]]]],
    *,
    holdout_norm: set[str],
    domain_glossary: Sequence[GlossaryEntry],
    max_chunks: int = 40,
    max_first_person_ratio: float = 0.25,
    skip_keys: set[tuple[str, int]] | None = None,
    skip_norms: set[str] | None = None,
) -> list[tuple[ChunkContext, str]]:
    """Select clean Bryan35406 chunks strictly bounded by max_first_person_ratio."""
    if max_chunks <= 0:
        return []
    seen_keys = skip_keys or set()
    seen_norms = skip_norms or set()
    holdout_subs = [h for h in holdout_norm if len(h) >= 8]
    candidates: list[tuple[float, int, str, str, list[str], list[str]]] = []

    for order_idx, (source_tag, rows) in enumerate(dataset_rows_by_tag):
        for row_idx, row in enumerate(rows):
            ko_raw = row.get("ko")
            en_raw = row.get("en")
            if not isinstance(ko_raw, str):
                continue
            ko_paras = [p.strip() for p in ko_raw.split("\n\n") if p.strip()]
            en_paras = [p.strip() for p in en_raw.split("\n\n") if p.strip()] if isinstance(en_raw, str) else []
            if len(ko_paras) < 2:
                continue
            if any(_is_leaked(p, holdout_norm, holdout_subs) for p in ko_paras):
                continue
            ratio = first_person_ratio(ko_paras)
            if ratio > max_first_person_ratio:
                continue
            chunks = chunk_paragraphs(ko_paras, max_chars=1000, max_paragraphs=6)
            if not chunks:
                continue
            scene_id = _safe_id(str(row.get("id") or f"{source_tag}_{row_idx:03d}"))
            candidates.append((ratio, order_idx, source_tag, scene_id, ko_paras, en_paras))

    # Prefer lowest 1st-person ratio scenes first, interleaved across Bryan collections.
    candidates.sort(key=lambda item: (item[0] > 0.2, item[0], item[1], item[3]))
    selected: list[tuple[ChunkContext, str]] = []
    for _ratio, _ord, source_tag, scene_id, ko_paras, en_paras in candidates:
        if len(selected) >= max_chunks:
            break
        aligned_en = en_paras if len(en_paras) == len(ko_paras) else []
        chunks = chunk_paragraphs(ko_paras, max_chars=1000, max_paragraphs=6)
        case_id = f"bryan_{source_tag}_{scene_id}"
        for c_idx, (start_idx, chunk_ko) in enumerate(chunks):
            if len(selected) >= max_chunks:
                break
            if (case_id, c_idx) in seen_keys:
                continue
            if any(_norm_ws(p) in seen_norms for p in chunk_ko):
                continue
            prev_tail = (
                tuple(t for t in aligned_en[max(0, start_idx - 3) : start_idx] if t)
                if (aligned_en and start_idx > 0)
                else ()
            )
            ctx = ChunkContext(
                case_id=case_id,
                chunk_index=c_idx,
                source_paragraphs=chunk_ko,
                prev_tail=prev_tail,
                glossary=filter_active_glossary(domain_glossary, chunk_ko),
                source_lang=SourceLang.KO,
                genre="literary_fiction",
            )
            selected.append((ctx, "bryan_fiction"))
    return selected


def _collect_drama_prompts(
    rows: Sequence[Mapping[str, Any]],
    *,
    holdout_norm: set[str],
    domain_glossary: Sequence[GlossaryEntry],
    max_chunks: int = 30,
    skip_keys: set[tuple[str, int]] | None = None,
    skip_norms: set[str] | None = None,
) -> list[tuple[ChunkContext, str]]:
    if max_chunks <= 0:
        return []
    seen_keys = skip_keys or set()
    holdout_subs = [h for h in holdout_norm if len(h) >= 8]
    lines: list[str] = []
    seen: set[str] = set(skip_norms or ())
    needed_lines = max_chunks * 4
    for row in rows:
        if str(row.get("source", "")).strip() != "71382":
            continue
        ko = _norm_ws(str(row.get("ko") or ""))
        if not (18 <= len(ko) <= 300) or len(_HANGUL_RE.findall(ko)) < 5:
            continue
        if ko in seen or _is_leaked(ko, holdout_norm, holdout_subs):
            continue
        seen.add(ko)
        lines.append(ko)
        if len(lines) >= needed_lines * 3:
            break

    random.Random(42).shuffle(lines)
    start_chunk_idx = max(
        (idx for cid, idx in seen_keys if cid == "aihub_drama_dpo"),
        default=-1,
    ) + 1
    prompts: list[tuple[ChunkContext, str]] = []
    for offset in range(min(max_chunks, len(lines) // 4)):
        chunk_ko = tuple(lines[offset * 4 : (offset + 1) * 4])
        ctx = ChunkContext(
            case_id="aihub_drama_dpo",
            chunk_index=start_chunk_idx + offset,
            source_paragraphs=chunk_ko,
            glossary=filter_active_glossary(domain_glossary, chunk_ko),
            source_lang=SourceLang.KO,
            genre="dialogue",
        )
        prompts.append((ctx, "aihub_drama"))
    return prompts


def _collect_idiom_prompts(
    rows: Sequence[Mapping[str, Any]],
    *,
    holdout_norm: set[str],
    domain_glossary: Sequence[GlossaryEntry],
    max_chunks: int = 35,
    skip_keys: set[tuple[str, int]] | None = None,
    skip_norms: set[str] | None = None,
) -> list[tuple[ChunkContext, str]]:
    if max_chunks <= 0:
        return []
    seen_keys = skip_keys or set()
    holdout_subs = [h for h in holdout_norm if len(h) >= 8]
    lines: list[str] = []
    seen: set[str] = set(skip_norms or ())
    ko_en_seen = 0
    for row in rows:
        if row.get("source_language") != "Korean" or row.get("target_language") != "English":
            continue
        ko_en_seen += 1
        # Strictly stay in head[:5000] so tail (>5000) ood_idiom_holdout stays unseen.
        if ko_en_seen > 5000:
            break
        ko = _norm_ws(str(row.get("sentence") or ""))
        if not (12 <= len(ko) <= 350) or len(_HANGUL_RE.findall(ko)) < 4:
            continue
        if ko in seen or _is_leaked(ko, holdout_norm, holdout_subs):
            continue
        seen.add(ko)
        lines.append(ko)

    random.Random(43).shuffle(lines)
    start_chunk_idx = max(
        (idx for cid, idx in seen_keys if cid == "ko_idiom_dpo"),
        default=-1,
    ) + 1
    prompts: list[tuple[ChunkContext, str]] = []
    for offset in range(min(max_chunks, len(lines) // 4)):
        chunk_ko = tuple(lines[offset * 4 : (offset + 1) * 4])
        ctx = ChunkContext(
            case_id="ko_idiom_dpo",
            chunk_index=start_chunk_idx + offset,
            source_paragraphs=chunk_ko,
            glossary=filter_active_glossary(domain_glossary, chunk_ko),
            source_lang=SourceLang.KO,
            genre="idiom_literature",
        )
        prompts.append((ctx, "idiom_ko"))
    return prompts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build POV-balanced zero-leakage DPO rollout prompts.")
    parser.add_argument(
        "--output-jsonl",
        default=str(_REPO_ROOT / "data" / "dpo_v6" / "dpo_prompts_v6.jsonl"),
    )
    parser.add_argument(
        "--summary-json",
        default=str(_REPO_ROOT / "data" / "dpo_v6" / "dpo_prompts_summary.json"),
    )
    parser.add_argument("--preserve-existing-jsonl", default=None)
    parser.add_argument("--bryan-chunks", type=int, default=40)
    parser.add_argument("--drama-chunks", type=int, default=30)
    parser.add_argument("--idiom-chunks", type=int, default=35)
    parser.add_argument("--max-first-person-ratio", type=float, default=0.25)
    parser.add_argument(
        "--include-seeds",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    args = parser.parse_args(argv)

    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    holdout_texts = _collect_holdout_texts(_REPO_ROOT)
    holdout_norm = {_norm_ws(t) for t in holdout_texts if t.strip()}
    domain_glossary = _load_domain_glossary(_REPO_ROOT)

    prompts: list[tuple[ChunkContext, str]] = []
    skip_keys: set[tuple[str, int]] = set()
    skip_norms: set[str] = set()
    if args.preserve_existing_jsonl:
        prompts, skip_keys, skip_norms = _load_preserved_prompts(Path(args.preserve_existing_jsonl))

    existing_counts = Counter(domain for _ctx, domain in prompts)
    rem_bryan = max(0, args.bryan_chunks - existing_counts["bryan_fiction"])
    rem_drama = max(0, args.drama_chunks - existing_counts["aihub_drama"])
    rem_idiom = max(0, args.idiom_chunks - existing_counts["idiom_ko"])

    if args.include_seeds:
        prompts.extend(
            _collect_seed_prompts(_REPO_ROOT, skip_keys=skip_keys, skip_norms=skip_norms)
        )

    if rem_bryan > 0:
        dataset_rows_by_tag: list[tuple[str, list[dict[str, Any]]]] = []
        for tag, repo_id in BALANCED_BRYAN_ORDER:
            local_path = hf_hub_download(
                repo_id=repo_id,
                repo_type="dataset",
                filename="parallel.jsonl",
            )
            rows = [
                json.loads(line)
                for line in Path(local_path).read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            dataset_rows_by_tag.append((tag, rows))

        prompts.extend(
            _collect_bryan_prompts(
                dataset_rows_by_tag,
                holdout_norm=holdout_norm,
                domain_glossary=domain_glossary,
                max_chunks=rem_bryan,
                max_first_person_ratio=args.max_first_person_ratio,
                skip_keys=skip_keys,
                skip_norms=skip_norms,
            )
        )

    if rem_drama > 0:
        aihub_path = hf_hub_download(
            repo_id="traintogpb/aihub-koen-translation-integrated-small-100k",
            repo_type="dataset",
            filename="train.csv",
        )
        with Path(aihub_path).open("r", encoding="utf-8-sig", newline="") as f:
            aihub_rows = list(csv.DictReader(f))
        prompts.extend(
            _collect_drama_prompts(
                aihub_rows,
                holdout_norm=holdout_norm,
                domain_glossary=domain_glossary,
                max_chunks=rem_drama,
                skip_keys=skip_keys,
                skip_norms=skip_norms,
            )
        )

    if rem_idiom > 0:
        idiom_path = hf_hub_download(
            repo_id="kenantang/IdiomTranslate30",
            repo_type="dataset",
            filename="IdiomTranslate30.parquet",
        )
        idiom_rows = pq.read_table(
            idiom_path,
            columns=["source_language", "target_language", "sentence"],
        ).to_pylist()
        prompts.extend(
            _collect_idiom_prompts(
                idiom_rows,
                holdout_norm=holdout_norm,
                domain_glossary=domain_glossary,
                max_chunks=rem_idiom,
                skip_keys=skip_keys,
                skip_norms=skip_norms,
            )
        )

    assert_no_prompt_leakage(prompts, holdout_texts)

    out_path = Path(args.output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        json.dumps(serialize_chunk_context(ctx, domain=domain), ensure_ascii=False)
        for ctx, domain in prompts
    ]
    out_path.write_text(("\n".join(lines) + "\n") if lines else "", encoding="utf-8")

    domain_counts = Counter(domain for _ctx, domain in prompts)
    first_person_mean = round(
        sum(first_person_ratio(ctx.source_paragraphs) for ctx, _ in prompts) / max(1, len(prompts)),
        4,
    )
    summary = {
        "total_prompts": len(prompts),
        "total_paragraphs": sum(len(ctx.source_paragraphs) for ctx, _ in prompts),
        "by_domain": dict(domain_counts),
        "mean_first_person_ratio": first_person_mean,
        "glossary_prompt_hits": sum(1 for ctx, _ in prompts if ctx.glossary),
    }
    summary_path = Path(args.summary_json)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[dpo-prompts] Wrote {len(prompts)} zero-leakage prompts -> {out_path}\n{json.dumps(summary, indent=2)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
