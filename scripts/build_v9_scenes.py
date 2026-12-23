#!/usr/bin/env python3
"""Build the balanced v9 native-Korean raw scene bank with strict holdout separation.

Ingests:
  1. local_murim          (user-supplied local murim EPUBs via --murim-glob)
  2. local_high_fantasy   (user-supplied local high-fantasy EPUBs via --high-fantasy-glob)
  3. local_system_fantasy (user-supplied local system-fantasy PDFs via --system-fantasy-glob)
  4. ko_1930_novel        (werty1248/Korean-1930-Novel-Scene-Summarize)
  5. open_dialogue_fiction (Bryan35406/* + AIHub 71382 + nayohan multi-session dialogue)

Privacy: Never prints passage text from local books; logs counts and metadata only.
"""

from __future__ import annotations

import argparse
import html
import json
import posixpath
import random
import re
import sys
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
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
    _safe_id,
    build_aihub_drama_scenes,
    build_bryan_clean_scenes,
    build_multisession_dialogue_scenes,
    clean_korean_line,
    interleave_scenes_by_bucket,
    load_all_holdout_texts,
)
from webnovel_tl.translate import chunk_paragraphs  # noqa: E402

_SCRIPT_STYLE_RE = re.compile(r"<(script|style)[^>]*>.*?</\1>", re.S | re.I)
_BLOCK_TAG_RE = re.compile(r"</?(?:p|div|br|h[1-6]|li|blockquote|tr)[^>]*>", re.I)
_ANY_TAG_RE = re.compile(r"<[^>]+>")
_NUM_TOKEN_RE = re.compile(r"(\d+)")
_PURE_PAGE_NUM_RE = re.compile(r"^\s*[-–—\[\(]?\s*\d{1,5}\s*[-–—\]\)]?\s*$")
_TERMINAL_END_CHARS = frozenset(".!?…”\"’'』」〉》]")
_DIALOGUE_START_CHARS = frozenset("\"“‘'「『[<")
_NOVEL_SCENE_ID_RE = re.compile(r"^(.*)_(\d+)$")


def _natural_key(text: str) -> tuple[Any, ...]:
    parts = _NUM_TOKEN_RE.split(text.lower())
    return tuple(int(p) if p.isdigit() else p for p in parts)


def _strip_xhtml_to_paragraphs(raw_html: str) -> list[str]:
    cleaned = _SCRIPT_STYLE_RE.sub("", raw_html)
    cleaned = _BLOCK_TAG_RE.sub("\n", cleaned)
    cleaned = _ANY_TAG_RE.sub("", cleaned)
    cleaned = html.unescape(cleaned)
    paras: list[str] = []
    for line in cleaned.splitlines():
        p = clean_korean_line(line, min_hangul=6, min_chars=12, max_chars=600)
        if p:
            paras.append(p)
    return paras


def _resolve_epub_spine_paths(zf: zipfile.ZipFile) -> list[str]:
    names = set(zf.namelist())
    opf_path: str | None = None
    if "META-INF/container.xml" in names:
        try:
            root = ET.fromstring(zf.read("META-INF/container.xml"))
            for elem in root.iter():
                if elem.tag.endswith("rootfile"):
                    cand = elem.attrib.get("full-path", "").strip()
                    if cand and cand in names:
                        opf_path = cand
                        break
        except ET.ParseError:
            opf_path = None

    if opf_path is not None:
        try:
            opf_dir = posixpath.dirname(opf_path)
            opf_root = ET.fromstring(zf.read(opf_path))
            manifest: dict[str, str] = {}
            spine_ids: list[str] = []
            for elem in opf_root.iter():
                tag = elem.tag.split("}")[-1]
                if tag == "item":
                    item_id = elem.attrib.get("id", "")
                    href = elem.attrib.get("href", "")
                    media = elem.attrib.get("media-type", "")
                    if item_id and href and ("html" in media.lower() or href.lower().endswith((".xhtml", ".html", ".htm"))):
                        resolved = posixpath.normpath(posixpath.join(opf_dir, href)) if opf_dir else href
                        if resolved in names:
                            manifest[item_id] = resolved
                elif tag == "itemref":
                    idref = elem.attrib.get("idref", "")
                    if idref:
                        spine_ids.append(idref)
            ordered = [manifest[i] for i in spine_ids if i in manifest]
            if ordered:
                return ordered
        except ET.ParseError:
            pass

    html_files = [n for n in names if n.lower().endswith((".xhtml", ".html", ".htm"))]
    return sorted(html_files, key=_natural_key)


def extract_epub_paragraphs(
    epub_path: Path,
    *,
    min_chapter_paras: int = 8,
) -> list[list[str]]:
    """Extract ordered chapter paragraph lists from an EPUB using OPF spine order when present."""
    chapters: list[list[str]] = []
    with zipfile.ZipFile(epub_path, "r") as zf:
        for entry in _resolve_epub_spine_paths(zf):
            raw_html = zf.read(entry).decode("utf-8", errors="ignore")
            paras = _strip_xhtml_to_paragraphs(raw_html)
            if len(paras) >= min_chapter_paras:
                chapters.append(paras)
    return chapters


def merge_pdf_lines_to_paragraphs(
    raw_lines: Sequence[str],
    *,
    min_hangul: int = 6,
    min_chars: int = 12,
    max_chars: int = 600,
) -> list[str]:
    """Merge mid-sentence wrapped PDF lines into clean Korean paragraphs."""
    merged: list[str] = []
    buf = ""

    def _flush() -> None:
        nonlocal buf
        if buf:
            cleaned = clean_korean_line(
                buf,
                min_hangul=min_hangul,
                min_chars=min_chars,
                max_chars=max_chars,
            )
            if cleaned:
                merged.append(cleaned)
            buf = ""

    for raw in raw_lines:
        s = _norm_ws(str(raw))
        if not s or _PURE_PAGE_NUM_RE.match(s):
            _flush()
            continue

        if not buf:
            buf = s
            continue

        prev_ends_terminal = buf[-1] in _TERMINAL_END_CHARS
        next_starts_block = s[0] in _DIALOGUE_START_CHARS
        candidate_len = len(buf) + 1 + len(s)
        if prev_ends_terminal or next_starts_block or candidate_len > max_chars:
            _flush()
            buf = s
        else:
            buf = f"{buf} {s}"

    _flush()
    return merged


def split_train_holdout_chapters(
    chapters: Sequence[Sequence[str]],
    holdout_ratio: float = 0.05,
) -> tuple[list[list[str]], list[list[str]]]:
    """Strictly hold out the final fraction of chapters untouched for blind eval."""
    if not (0.0 < holdout_ratio < 0.5):
        raise ValueError(f"holdout_ratio must be in (0, 0.5), got {holdout_ratio}")
    ch_list = [list(ch) for ch in chapters if ch]
    if len(ch_list) < 2:
        raise ValueError(f"Need at least 2 chapters to split train/holdout, got {len(ch_list)}")
    n_holdout = max(1, int(len(ch_list) * holdout_ratio))
    if n_holdout >= len(ch_list):
        n_holdout = len(ch_list) - 1
    return ch_list[:-n_holdout], ch_list[-n_holdout:]


def _collect_exact_norm_from_chapters(chapters: Sequence[Sequence[str]]) -> set[str]:
    result: set[str] = set()
    for ch in chapters:
        for p in ch:
            norm = _norm_ws(p)
            if norm:
                result.add(norm)
    return result


def slice_chapters_into_scenes(
    chapters: Sequence[Sequence[str]],
    *,
    bucket: str,
    genre: str,
    target_chunks: int,
    scene_prefix: str = "sc",
    paras_per_scene: int = 24,
    chunk_size: int = 6,
    rolling_tail: int = 3,
    holdout_norm: set[str] | None = None,
    exact_holdout_norm: set[str] | None = None,
    seed: int = 2029,
) -> list[SourceScene]:
    """Slice chapters into continuous windows spread evenly across chapters via deterministic shuffle."""
    h_norm, h_subs = _build_holdout_index(sorted(holdout_norm)) if holdout_norm else (set(), [])
    ex_norm = exact_holdout_norm or set()
    candidates: list[tuple[int, int, tuple[str, ...]]] = []
    for ch_idx, ch_paras in enumerate(chapters):
        clean_run: list[str] = []
        sub_idx = 0
        for raw_p in ch_paras:
            norm_p = _norm_ws(raw_p)
            is_leak = (
                not norm_p
                or norm_p in ex_norm
                or (bool(h_norm) and _is_holdout_leak(norm_p, h_norm, h_subs))
            )
            if is_leak:
                if len(clean_run) >= chunk_size:
                    for start in range(0, len(clean_run), paras_per_scene):
                        window = clean_run[start : start + paras_per_scene]
                        if len(window) >= chunk_size:
                            candidates.append((ch_idx, sub_idx, tuple(window)))
                            sub_idx += 1
                clean_run = []
                continue
            clean_run.append(norm_p)
        if len(clean_run) >= chunk_size:
            for start in range(0, len(clean_run), paras_per_scene):
                window = clean_run[start : start + paras_per_scene]
                if len(window) >= chunk_size:
                    candidates.append((ch_idx, sub_idx, tuple(window)))
                    sub_idx += 1

    if not candidates:
        return []

    rng = random.Random(seed)
    rng.shuffle(candidates)

    selected: list[SourceScene] = []
    total_chunks = 0
    for ch_idx, sub_idx, window in candidates:
        sc = SourceScene(
            bucket=bucket,
            scene_id=f"{_safe_id(scene_prefix)}_ch{ch_idx:04d}_s{sub_idx:02d}",
            genre=genre,
            rolling_tail=rolling_tail,
            paragraphs=window,
            max_chunk_paragraphs=chunk_size,
        )
        selected.append(sc)
        total_chunks += sc.expected_chunks()
        if total_chunks >= target_chunks:
            break
    return selected


def build_1930_novel_scenes(
    rows: Iterable[Mapping[str, Any]],
    *,
    target_chunks: int = 2000,
    paras_per_scene: int = 24,
    chunk_size: int = 6,
    rolling_tail: int = 3,
    holdout_norm: set[str] | None = None,
    seed: int = 2029,
) -> list[SourceScene]:
    """Group werty1248/Korean-1930-Novel-Scene-Summarize rows by novel, sort by index, and slice."""
    grouped: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for idx, row in enumerate(rows):
        raw_id = str(row.get("id") or f"novel_{idx:05d}")
        raw_text = str(row.get("text") or "")
        if not raw_text.strip():
            continue
        m = _NOVEL_SCENE_ID_RE.match(raw_id)
        if m:
            novel_key, seq_num = m.group(1), int(m.group(2))
        else:
            novel_key, seq_num = raw_id, idx
        grouped[novel_key].append((seq_num, raw_text))

    chapters: list[list[str]] = []
    for novel_key in sorted(grouped):
        ordered = sorted(grouped[novel_key], key=lambda item: item[0])
        paras: list[str] = []
        for _seq, txt in ordered:
            for line in txt.splitlines():
                cleaned = clean_korean_line(line, min_hangul=6, min_chars=12, max_chars=600)
                if cleaned:
                    paras.append(cleaned)
        if len(paras) >= chunk_size:
            chapters.append(paras)

    return slice_chapters_into_scenes(
        chapters,
        bucket="ko_1930_novel",
        genre="classic_korean_fiction",
        target_chunks=target_chunks,
        scene_prefix="k1930",
        paras_per_scene=paras_per_scene,
        chunk_size=chunk_size,
        rolling_tail=rolling_tail,
        holdout_norm=holdout_norm,
        seed=seed,
    )


def serialize_source_scene(scene: SourceScene) -> dict[str, Any]:
    """Serialize a SourceScene into explicit JSONL IR."""
    chunks = chunk_paragraphs(
        scene.paragraphs,
        max_chars=scene.max_chunk_chars,
        max_paragraphs=scene.max_chunk_paragraphs,
    )
    return {
        "bucket": scene.bucket,
        "scene_id": scene.scene_id,
        "genre": scene.genre,
        "rolling_tail": scene.rolling_tail,
        "max_chunk_chars": scene.max_chunk_chars,
        "max_chunk_paragraphs": scene.max_chunk_paragraphs,
        "expected_chunks": len(chunks),
        "paragraphs": list(scene.paragraphs),
    }


def _extract_pdf_chapters(pdf_path: Path, *, pages_per_chapter: int = 12) -> list[list[str]]:
    from pypdf import PdfReader

    rd = PdfReader(str(pdf_path))
    chapters: list[list[str]] = []
    for start in range(0, len(rd.pages), pages_per_chapter):
        raw_lines: list[str] = []
        for page in rd.pages[start : start + pages_per_chapter]:
            txt = page.extract_text() or ""
            raw_lines.extend(txt.splitlines())
        paras = merge_pdf_lines_to_paragraphs(raw_lines)
        if len(paras) >= 8:
            chapters.append(paras)
    return chapters


def _download_1930_novel_rows() -> list[dict[str, Any]]:
    from huggingface_hub import hf_hub_download

    p = hf_hub_download(
        repo_id="werty1248/Korean-1930-Novel-Scene-Summarize",
        repo_type="dataset",
        filename="ko_text.json",
    )
    raw = json.loads(Path(p).read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise RuntimeError(f"Expected JSON list in ko_text.json, got {type(raw).__name__}")
    return raw


def _summarize_scenes(scenes: Sequence[SourceScene]) -> dict[str, Any]:
    by_bucket_scenes: Counter[str] = Counter()
    by_bucket_chunks: Counter[str] = Counter()
    by_bucket_paras: Counter[str] = Counter()
    para_lens: list[int] = []
    for sc in scenes:
        by_bucket_scenes[sc.bucket] += 1
        by_bucket_chunks[sc.bucket] += sc.expected_chunks()
        by_bucket_paras[sc.bucket] += len(sc.paragraphs)
        para_lens.extend(len(p) for p in sc.paragraphs)
    para_lens.sort()
    median_len = para_lens[len(para_lens) // 2] if para_lens else 0
    return {
        "total_scenes": len(scenes),
        "total_chunks": sum(by_bucket_chunks.values()),
        "total_paragraphs": sum(by_bucket_paras.values()),
        "median_paragraph_chars": median_len,
        "by_bucket": {
            b: {
                "scenes": by_bucket_scenes[b],
                "chunks": by_bucket_chunks[b],
                "paragraphs": by_bucket_paras[b],
            }
            for b in sorted(by_bucket_scenes)
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build balanced v9 raw scene bank + holdout bank.")
    parser.add_argument("--data-dir", default=str(_REPO_ROOT / "data"))
    parser.add_argument("--output-dir", default=str(_REPO_ROOT / "data" / "v9_gemma4"))
    parser.add_argument("--murim-glob", default="local_murim*.epub")
    parser.add_argument("--high-fantasy-glob", default="local_high_fantasy*.epub")
    parser.add_argument("--system-fantasy-glob", default="local_system_fantasy*.pdf")
    parser.add_argument("--per-bucket-chunks", type=int, default=2000)
    parser.add_argument("--holdout-ratio", type=float, default=0.05)
    parser.add_argument("--holdout-chunks-per-book", type=int, default=60)
    parser.add_argument("--seed", type=int, default=2029)
    args = parser.parse_args(argv)

    data_dir = Path(args.data_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    base_holdout_texts = load_all_holdout_texts(_REPO_ROOT)
    base_holdout_norm, _ = _build_holdout_index(base_holdout_texts)

    murim_epubs = sorted(data_dir.glob(args.murim_glob))
    hf_epubs = sorted(data_dir.glob(args.high_fantasy_glob))
    sys_pdfs = sorted(data_dir.glob(args.system_fantasy_glob))
    if not murim_epubs:
        raise FileNotFoundError(f"Missing local murim EPUB ({args.murim_glob}) in {data_dir}")
    if not hf_epubs:
        raise FileNotFoundError(f"Missing local high-fantasy EPUBs ({args.high_fantasy_glob}) in {data_dir}")
    if not sys_pdfs:
        raise FileNotFoundError(f"Missing local system-fantasy PDF ({args.system_fantasy_glob}) in {data_dir}")

    train_scenes: list[SourceScene] = []
    holdout_scenes: list[SourceScene] = []

    print("[extract] Reading local murim EPUB...", flush=True)
    murim_chapters = extract_epub_paragraphs(murim_epubs[0])
    m_train, m_hold = split_train_holdout_chapters(murim_chapters, args.holdout_ratio)
    m_exact = _collect_exact_norm_from_chapters(m_hold)
    train_scenes.extend(
        slice_chapters_into_scenes(
            m_train,
            bucket="local_murim",
            genre="fantasy_murim",
            target_chunks=args.per_bucket_chunks,
            scene_prefix="murim",
            holdout_norm=base_holdout_norm,
            exact_holdout_norm=m_exact,
            seed=args.seed,
        )
    )
    holdout_scenes.extend(
        slice_chapters_into_scenes(
            m_hold,
            bucket="local_murim",
            genre="fantasy_murim",
            target_chunks=args.holdout_chunks_per_book,
            scene_prefix="murim_hold",
            holdout_norm=base_holdout_norm,
            seed=args.seed + 1,
        )
    )
    print(f"  local_murim chapters={len(murim_chapters)} (train={len(m_train)}, holdout={len(m_hold)})", flush=True)

    print("[extract] Reading local high-fantasy EPUBs (4 vols)...", flush=True)
    hf_train_all: list[list[str]] = []
    hf_hold_all: list[list[str]] = []
    for vol_path in hf_epubs:
        vol_ch = extract_epub_paragraphs(vol_path)
        vt, vh = split_train_holdout_chapters(vol_ch, args.holdout_ratio)
        hf_train_all.extend(vt)
        hf_hold_all.extend(vh)
    hf_exact = _collect_exact_norm_from_chapters(hf_hold_all)
    train_scenes.extend(
        slice_chapters_into_scenes(
            hf_train_all,
            bucket="local_high_fantasy",
            genre="literary_high_fantasy",
            target_chunks=args.per_bucket_chunks,
            scene_prefix="hfan",
            holdout_norm=base_holdout_norm,
            exact_holdout_norm=hf_exact,
            seed=args.seed + 2,
        )
    )
    holdout_scenes.extend(
        slice_chapters_into_scenes(
            hf_hold_all,
            bucket="local_high_fantasy",
            genre="literary_high_fantasy",
            target_chunks=args.holdout_chunks_per_book,
            scene_prefix="hfan_hold",
            holdout_norm=base_holdout_norm,
            seed=args.seed + 3,
        )
    )
    print(f"  local_high_fantasy vols={len(hf_epubs)} (train_ch={len(hf_train_all)}, holdout_ch={len(hf_hold_all)})", flush=True)

    print("[extract] Reading local system-fantasy PDF with line-wrap merging...", flush=True)
    sys_chapters = _extract_pdf_chapters(sys_pdfs[0], pages_per_chapter=12)
    s_train, s_hold = split_train_holdout_chapters(sys_chapters, args.holdout_ratio)
    s_exact = _collect_exact_norm_from_chapters(s_hold)
    train_scenes.extend(
        slice_chapters_into_scenes(
            s_train,
            bucket="local_system_fantasy",
            genre="modern_system_fantasy",
            target_chunks=args.per_bucket_chunks,
            scene_prefix="sysf",
            holdout_norm=base_holdout_norm,
            exact_holdout_norm=s_exact,
            seed=args.seed + 4,
        )
    )
    holdout_scenes.extend(
        slice_chapters_into_scenes(
            s_hold,
            bucket="local_system_fantasy",
            genre="modern_system_fantasy",
            target_chunks=args.holdout_chunks_per_book,
            scene_prefix="sysf_hold",
            holdout_norm=base_holdout_norm,
            seed=args.seed + 5,
        )
    )
    print(f"  local_system_fantasy chapters={len(sys_chapters)} (train={len(s_train)}, holdout={len(s_hold)})", flush=True)

    print("[download] Fetching Korean-1930-Novel ko_text.json...", flush=True)
    novel_1930_rows = _download_1930_novel_rows()
    train_scenes.extend(
        build_1930_novel_scenes(
            novel_1930_rows,
            target_chunks=args.per_bucket_chunks,
            holdout_norm=base_holdout_norm,
            seed=args.seed + 6,
        )
    )

    print("[download] Fetching open dialogue/fiction pools (Bryan, AIHub 71382, Multi-Session)...", flush=True)
    aihub_rows, _ted_rows, bryan_rows, ms_rows = _download_v7_hf_sources()
    open_bryan = build_bryan_clean_scenes(bryan_rows, holdout_norm=base_holdout_norm, target_chunks=450)
    open_aihub = build_aihub_drama_scenes(aihub_rows, holdout_norm=base_holdout_norm, target_chunks=850, seed=args.seed + 7)
    open_ms = build_multisession_dialogue_scenes(ms_rows, holdout_norm=base_holdout_norm, target_chunks=700)
    for sc in interleave_scenes_by_bucket([*open_bryan, *open_aihub, *open_ms]):
        train_scenes.append(
            SourceScene(
                bucket="open_dialogue_fiction",
                scene_id=f"{sc.bucket}_{sc.scene_id}",
                genre=sc.genre,
                rolling_tail=sc.rolling_tail,
                paragraphs=sc.paragraphs,
                max_chunk_chars=sc.max_chunk_chars,
                max_chunk_paragraphs=sc.max_chunk_paragraphs,
            )
        )

    # Zero-overlap assertion between train and holdout paragraphs.
    holdout_para_set = {_norm_ws(p) for sc in holdout_scenes for p in sc.paragraphs}
    for sc in train_scenes:
        for p in sc.paragraphs:
            if _norm_ws(p) in holdout_para_set:
                raise RuntimeError(f"Leakage detected: train scene {sc.scene_id} overlaps holdout set")

    interleaved_train = interleave_scenes_by_bucket(train_scenes)

    raw_path = out_dir / "raw_scenes.jsonl"
    hold_path = out_dir / "holdout_scenes.jsonl"
    summary_path = out_dir / "raw_scenes_summary.json"

    raw_path.write_text(
        "\n".join(json.dumps(serialize_source_scene(sc), ensure_ascii=False) for sc in interleaved_train) + "\n",
        encoding="utf-8",
    )
    hold_path.write_text(
        "\n".join(json.dumps(serialize_source_scene(sc), ensure_ascii=False) for sc in holdout_scenes) + "\n",
        encoding="utf-8",
    )

    summary = {
        "train": _summarize_scenes(interleaved_train),
        "holdout": _summarize_scenes(holdout_scenes),
        "train_holdout_overlap": 0,
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
