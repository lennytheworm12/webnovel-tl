#!/usr/bin/env python3
"""Evaluate Gemini 4 models across multiple novel chapters against raw MTL & reference text."""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
_SCRIPTS_DIR = Path(__file__).resolve().parent
for _p in (str(_SRC_DIR), str(_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from run_gemini_bench import (  # noqa: E402
    _GeminiInteractionsBackend,
    _sanitize_slug,
    load_api_key,
)
from webnovel_tl import (  # noqa: E402
    ComparisonDocument,
    SegmentPair,
    SourceLang,
    TranslateConfig,
    assert_valid_document,
    dump_jsonl,
    load_jsonl,
    translate_document,
)
from webnovel_tl.bench import (  # noqa: E402
    chrf_score,
    detect_dangling_conjunction,
    detect_hanja_paren_leaks,
    detect_literal_sfx,
    detect_repetition_loop,
    detect_untranslated_cjk,
)
from webnovel_tl.compare import check_glossary_adherence  # noqa: E402
from webnovel_tl.ingest import parse_glossary_json  # noqa: E402

_DIVIDER_RE = re.compile(r"^-{5,}$")
_CHAPTER_HDR_RE = re.compile(r"^\[\d+\]\s+.*$")
_SERIES_HDR_RE = re.compile(
    r"^[^\n\[\]]{2,40}\s+-\s+[^\n]{2,40}$",
    re.IGNORECASE,
)
_REF_FOOTER_RE = re.compile(r"^\s*(?:Fan\s+Translations|\d{1,4})\s*$", re.MULTILINE)
_WS_RE = re.compile(r"\s+")

_DEFAULT_SUMMARY = (
    "Third-person Korean fantasy webnovel. Maintain consistent character names, "
    "gender pronouns, speech levels, and glossary terms across chapters."
)


def clean_raw_or_mtl_lines(text: str) -> list[str]:
    """Strip headers and divider lines from raw Korean or MTL chapter text."""
    lines: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if _DIVIDER_RE.match(line):
            continue
        if _SERIES_HDR_RE.match(line):
            continue
        if _CHAPTER_HDR_RE.match(line):
            continue
        lines.append(line)
    return lines


def clean_reference_chapter_text(text: str) -> str:
    """Clean PDF-extracted reference chapter prose (quotes, page footers, common OCR typos)."""
    cleaned = _REF_FOOTER_RE.sub("", text)
    cleaned = cleaned.replace("―", '"').replace("‖", '"')
    cleaned = cleaned.replace("“", '"').replace("”", '"')
    cleaned = cleaned.replace("‘", "'").replace("’", "'")
    cleaned = re.sub(r"\bmotherent\b", "moment", cleaned)
    cleaned = re.sub(r"\bMotherent\b", "Moment", cleaned)
    cleaned = re.sub(r"\bvilRain\b", "village", cleaned)
    cleaned = re.sub(r"\bVilRain\b", "Village", cleaned)
    return _WS_RE.sub(" ", cleaned).strip()


def extract_reference_chapters(pdf_path: Path, chapters: Sequence[int]) -> dict[int, str]:
    """Extract chapter body texts from a local reference PDF (skipping TOC pages)."""
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise RuntimeError(
            "pypdf is required to parse PDF directly; pass --reference-json or install pypdf"
        ) from exc

    reader = PdfReader(str(pdf_path))
    if len(reader.pages) <= 2:
        raise ValueError(f"Expected >2 pages in {pdf_path}, got {len(reader.pages)}")

    body_pages = "\n".join((p.extract_text() or "") for p in reader.pages[2:])
    markers = list(re.finditer(r"Chapter\s+(\d+)\s*[–-]\s*[^\n]+", body_pages))
    by_num: dict[int, str] = {}
    for idx, match in enumerate(markers):
        ch_num = int(match.group(1))
        start = match.end()
        end = markers[idx + 1].start() if idx + 1 < len(markers) else len(body_pages)
        by_num[ch_num] = clean_reference_chapter_text(body_pages[start:end])

    missing = [ch for ch in chapters if ch not in by_num or not by_num[ch]]
    if missing:
        raise ValueError(f"Missing chapters in {pdf_path}: {missing}")
    return {ch: by_num[ch] for ch in chapters}


def summarize_chapter_scores(scores: Sequence[float]) -> dict[str, float]:
    """Compute mean, sample std dev, min, and max for a non-empty sequence of scores."""
    if not scores:
        raise ValueError("scores must be non-empty")
    vals = [float(s) for s in scores]
    mean_v = statistics.mean(vals)
    std_v = statistics.stdev(vals) if len(vals) >= 2 else 0.0
    return {
        "mean": round(mean_v, 2),
        "std": round(std_v, 2),
        "min": round(min(vals), 2),
        "max": round(max(vals), 2),
    }


def _find_chapter_file(directory: Path, ch_num: int) -> Path:
    matches = sorted(directory.glob(f"Chapter - {ch_num} - *.txt"))
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected exactly 1 Chapter {ch_num} .txt file in {directory}, found {len(matches)}"
        )
    return matches[0]


def _score_chapter_track(
    doc: ComparisonDocument,
    track: str,
    ref_text_clean: str,
) -> dict[str, Any]:
    texts = [getattr(seg, track) or "" for seg in doc.segments]
    joined_clean = _WS_RE.sub(" ", " ".join(t for t in texts if t.strip())).strip()
    chrf = round(chrf_score(joined_clean, ref_text_clean), 2)
    glossary_res = check_glossary_adherence(doc, track)  # type: ignore[arg-type]

    hanja_src = 0
    hanja_leaks = 0
    literal_sfx = 0
    dangling = 0
    cjk_leaks = 0
    rep_loops = 0
    for seg in doc.segments:
        text = getattr(seg, track) or ""
        if "(" in seg.raw and re.search(r"[\u4e00-\u9fff]", seg.raw):
            hanja_src += 1
        if detect_hanja_paren_leaks(seg.raw, text):
            hanja_leaks += 1
        if detect_literal_sfx(text):
            literal_sfx += 1
        if detect_dangling_conjunction(text):
            dangling += 1
        if detect_untranslated_cjk(text):
            cjk_leaks += 1
        if detect_repetition_loop(text):
            rep_loops += 1

    return {
        "segment_count": len(doc.segments),
        "chrf_pp": chrf,
        "joined_clean": joined_clean,
        "glossary": {
            "matched_hits": glossary_res.matched_hits,
            "total_hits": glossary_res.total_hits,
            "adherence_rate": (
                round(glossary_res.adherence_rate, 4)
                if glossary_res.adherence_rate is not None
                else None
            ),
            "missed": [
                {
                    "segment_index": m.segment_index,
                    "source": m.source,
                    "expected_target": m.expected_target,
                }
                for m in glossary_res.missed
            ],
        },
        "detectors": {
            "hanja_source_count": hanja_src,
            "hanja_paren_leak_count": hanja_leaks,
            "literal_sfx_count": literal_sfx,
            "dangling_conjunction_count": dangling,
            "untranslated_cjk_count": cjk_leaks,
            "repetition_loop_count": rep_loops,
        },
    }


def _render_report_markdown(
    *,
    case_prefix: str,
    chapters: list[int],
    tracks_order: list[str],
    per_chapter_rows: list[dict[str, Any]],
    aggregates: dict[str, Any],
) -> str:
    lines: list[str] = [
        f"# Multi-Chapter Gemini 4 Evaluation: `{case_prefix}`",
        "",
        f"- **Chapters Evaluated:** {', '.join(str(c) for c in chapters)}",
        "- **Reference:** Cleaned local reference prose (OCR typos, headers/footers stripped)",
        "",
        "## Aggregate Stability Summary",
        "",
        "| Track | Mean chrF++ | Std Dev | Min | Max | Pooled chrF++ | Glossary Hits | Leaks / Loops | Warnings |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]

    for tr in tracks_order:
        ag = aggregates[tr]
        st = ag["chrf_stats"]
        g_rate = (
            f"{ag['glossary_matched']}/{ag['glossary_total']} ({ag['glossary_matched'] / ag['glossary_total'] * 100:.1f}%)"
            if ag["glossary_total"]
            else "n/a"
        )
        lines.append(
            f"| `{tr}` | {st['mean']:.2f} | {st['std']:.2f} | {st['min']:.2f} | {st['max']:.2f} | "
            f"{ag['pooled_chrf_pp']:.2f} | {g_rate} | {ag['total_detector_hits']} | {ag['total_warnings']} |"
        )

    lines.extend(["", "## Per-Chapter Breakdown", ""])
    lines.append(
        "| Chapter | Segments | Track | chrF++ | Glossary | Hanja | Literal SFX | Dangling | CJK | Rep Loop | Warnings |"
    )
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")

    for ch_row in per_chapter_rows:
        ch = ch_row["chapter"]
        segs = ch_row["segment_count"]
        for tr in tracks_order:
            m = ch_row["tracks"][tr]
            g = m["glossary"]
            d = m["detectors"]
            g_str = (
                f"{g['matched_hits']}/{g['total_hits']} ({g['adherence_rate'] * 100:.1f}%)"
                if g["adherence_rate"] is not None
                else "n/a"
            )
            lines.append(
                f"| Ch. {ch} | {segs} | `{tr}` | {m['chrf_pp']:.2f} | {g_str} | "
                f"{d['hanja_paren_leak_count']} | {d['literal_sfx_count']} | "
                f"{d['dangling_conjunction_count']} | {d['untranslated_cjk_count']} | "
                f"{d['repetition_loop_count']} | {m.get('warning_count', 0)} |"
            )

    lines.extend(["", "## Missed Glossary Details", ""])
    any_missed = False
    for ch_row in per_chapter_rows:
        ch = ch_row["chapter"]
        for tr in tracks_order:
            for m in ch_row["tracks"][tr]["glossary"]["missed"]:
                any_missed = True
                lines.append(
                    f"- **Ch. {ch} `{tr}`** seg {m['segment_index']}: `{m['source']}` expected `{m['expected_target']}`"
                )
    if not any_missed:
        lines.append("- None across all evaluated tracks and chapters.")

    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate Gemini 4 across Chapters 1-5.")
    parser.add_argument("--case-prefix", default="private_novel")
    parser.add_argument("--mtl-subdir", default="mtl")
    parser.add_argument("--chapters", default="1,2,3,4,5")
    parser.add_argument("--models", default="gemini-4-hydrogen,gemini-4-neon")
    parser.add_argument("--data-dir", default=str(_REPO_ROOT / "data"))
    parser.add_argument("--results-dir", default=str(_REPO_ROOT / "data" / "results"))
    parser.add_argument(
        "--glossary",
        default=str(_REPO_ROOT / "data" / "samples" / "private_novel_glossary.json"),
    )
    parser.add_argument("--summary-file", default=None, help="Optional story context summary text file.")
    parser.add_argument("--reference-json", default=None, help="Pre-extracted {ch: text} JSON.")
    parser.add_argument("--reference-pdf", default=None, help="Local reference PDF path if pypdf installed.")
    parser.add_argument(
        "--output-md",
        default=str(_REPO_ROOT / "data" / "results" / "private_novel_ch1_5_gemini_bench.md"),
    )
    parser.add_argument(
        "--output-json",
        default=str(_REPO_ROOT / "data" / "results" / "private_novel_ch1_5_gemini_bench.json"),
    )
    parser.add_argument("--max-output-tokens", type=int, default=4096)
    parser.add_argument("--force", action="store_true", help="Re-translate even if JSONL exists.")
    parser.add_argument("--env-file", default=str(_REPO_ROOT / ".env"))
    args = parser.parse_args(argv)

    chapters = [int(x.strip()) for x in args.chapters.split(",") if x.strip()]
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    data_dir = Path(args.data_dir)
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    glossary = parse_glossary_json(Path(args.glossary).read_text(encoding="utf-8-sig"))
    story_summary = (
        Path(args.summary_file).read_text(encoding="utf-8-sig").strip()
        if args.summary_file
        else _DEFAULT_SUMMARY
    )

    if args.reference_json:
        raw_ref_map = json.loads(Path(args.reference_json).read_text(encoding="utf-8-sig"))
        ref_by_ch = {int(k): clean_reference_chapter_text(v) for k, v in raw_ref_map.items()}
    elif args.reference_pdf:
        ref_by_ch = extract_reference_chapters(Path(args.reference_pdf), chapters)
    else:
        raise ValueError("Must pass either --reference-json or --reference-pdf")

    from google import genai

    api_key = load_api_key(Path(args.env_file))
    client = genai.Client(api_key=api_key)

    tracks_order = ["mtl", *models]
    per_chapter_rows: list[dict[str, Any]] = []
    pooled_refs: list[str] = []
    pooled_preds: dict[str, list[str]] = {tr: [] for tr in tracks_order}

    for ch in chapters:
        raw_path = _find_chapter_file(data_dir, ch)
        mtl_path = _find_chapter_file(data_dir / args.mtl_subdir, ch)
        raw_lines = clean_raw_or_mtl_lines(raw_path.read_text(encoding="utf-8-sig"))
        mtl_lines = clean_raw_or_mtl_lines(mtl_path.read_text(encoding="utf-8-sig"))
        if len(raw_lines) != len(mtl_lines):
            raise ValueError(
                f"Chapter {ch} raw/mtl line mismatch: raw={len(raw_lines)} vs mtl={len(mtl_lines)}"
            )

        ch_doc_path = data_dir / f"{args.case_prefix}_ch{ch}.jsonl"
        if ch == 1 and ch_doc_path.is_file():
            existing_ch1 = load_jsonl(ch_doc_path.read_text(encoding="utf-8-sig"))
            base_doc = replace(existing_ch1, glossary=glossary, prev_summary=story_summary)
        else:
            segments = tuple(
                SegmentPair(index=idx, raw=r, mtl=m)
                for idx, (r, m) in enumerate(zip(raw_lines, mtl_lines))
            )
            base_doc = ComparisonDocument(
                case_id=f"{args.case_prefix}_ch{ch}",
                source_lang=SourceLang.KO,
                genre="fantasy",
                glossary=glossary,
                prev_summary=story_summary,
                segments=segments,
            )
            assert_valid_document(base_doc)
            ch_doc_path.write_text(dump_jsonl(base_doc), encoding="utf-8")

        ref_clean = ref_by_ch[ch]
        pooled_refs.append(ref_clean)
        ch_tracks: dict[str, Any] = {}

        mtl_metrics = _score_chapter_track(base_doc, "mtl", ref_clean)
        mtl_metrics["warning_count"] = 0
        pooled_preds["mtl"].append(mtl_metrics.pop("joined_clean"))
        ch_tracks["mtl"] = mtl_metrics

        for model_id in models:
            slug = _sanitize_slug(model_id)
            out_jsonl = results_dir / f"{args.case_prefix}_ch{ch}_{slug}.jsonl"
            warnings_list: list[str] = []
            usage_info = {"requests": 0, "total_tokens": 0, "wall_seconds": 0.0}

            if out_jsonl.is_file() and not args.force:
                print(f"[reuse] Ch. {ch} {model_id} from {out_jsonl.name}", flush=True)
                loaded_doc = load_jsonl(out_jsonl.read_text(encoding="utf-8-sig"))
                if len(loaded_doc.segments) != len(base_doc.segments):
                    raise ValueError(
                        f"Cached {out_jsonl} segment count {len(loaded_doc.segments)} != {len(base_doc.segments)}"
                    )
                scored_doc = replace(loaded_doc, glossary=glossary)
            else:
                print(f"[translate] Ch. {ch} ({len(base_doc.segments)} segs) via {model_id}...", flush=True)
                t0 = time.perf_counter()
                backend = _GeminiInteractionsBackend(
                    client,
                    model_id,
                    max_output_tokens=args.max_output_tokens,
                )
                cfg = TranslateConfig(
                    max_chunk_chars=1200,
                    max_chunk_paragraphs=8,
                    rolling_tail_paragraphs=3,
                    source_lang=base_doc.source_lang,
                    genre=base_doc.genre,
                )
                scored_doc, tl_res = translate_document(base_doc, backend, config=cfg)
                out_jsonl.write_text(dump_jsonl(scored_doc), encoding="utf-8")
                warnings_list = list(tl_res.warnings)
                usage_info = {
                    "requests": backend.request_count,
                    "total_tokens": backend.total_tokens,
                    "wall_seconds": round(time.perf_counter() - t0, 2),
                }

            cand_metrics = _score_chapter_track(scored_doc, "candidate", ref_clean)
            cand_metrics["warning_count"] = len(warnings_list)
            cand_metrics["warnings"] = warnings_list
            cand_metrics["usage"] = usage_info
            pooled_preds[model_id].append(cand_metrics.pop("joined_clean"))
            ch_tracks[model_id] = cand_metrics
            print(
                f"  -> Ch. {ch} {model_id}: chrF++={cand_metrics['chrf_pp']}, "
                f"glossary={cand_metrics['glossary']['matched_hits']}/{cand_metrics['glossary']['total_hits']}",
                flush=True,
            )

        per_chapter_rows.append(
            {
                "chapter": ch,
                "segment_count": len(base_doc.segments),
                "tracks": ch_tracks,
            }
        )

    aggregates: dict[str, Any] = {}
    pooled_ref_text = " ".join(pooled_refs)
    for tr in tracks_order:
        scores = [row["tracks"][tr]["chrf_pp"] for row in per_chapter_rows]
        g_matched = sum(row["tracks"][tr]["glossary"]["matched_hits"] for row in per_chapter_rows)
        g_total = sum(row["tracks"][tr]["glossary"]["total_hits"] for row in per_chapter_rows)
        det_hits = sum(
            row["tracks"][tr]["detectors"]["hanja_paren_leak_count"]
            + row["tracks"][tr]["detectors"]["literal_sfx_count"]
            + row["tracks"][tr]["detectors"]["dangling_conjunction_count"]
            + row["tracks"][tr]["detectors"]["untranslated_cjk_count"]
            + row["tracks"][tr]["detectors"]["repetition_loop_count"]
            for row in per_chapter_rows
        )
        warn_hits = sum(row["tracks"][tr].get("warning_count", 0) for row in per_chapter_rows)
        aggregates[tr] = {
            "chrf_stats": summarize_chapter_scores(scores),
            "pooled_chrf_pp": round(chrf_score(" ".join(pooled_preds[tr]), pooled_ref_text), 2),
            "glossary_matched": g_matched,
            "glossary_total": g_total,
            "total_detector_hits": det_hits,
            "total_warnings": warn_hits,
        }

    md = _render_report_markdown(
        case_prefix=args.case_prefix,
        chapters=chapters,
        tracks_order=tracks_order,
        per_chapter_rows=per_chapter_rows,
        aggregates=aggregates,
    )
    payload = {
        "chapters": chapters,
        "tracks": tracks_order,
        "aggregates": aggregates,
        "per_chapter": per_chapter_rows,
    }
    Path(args.output_md).write_text(md, encoding="utf-8")
    Path(args.output_json).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n" + md, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
