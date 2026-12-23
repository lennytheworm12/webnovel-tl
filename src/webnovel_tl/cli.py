"""Thin CLI driver over webnovel_tl ingest, IR verification, and comparison."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Sequence

from webnovel_tl.bench import evaluate_document, render_benchmark_markdown
from webnovel_tl.compare import TrackName, render_markdown_report
from webnovel_tl.dataset import (
    SFTExample,
    SFTVerificationError,
    assert_no_eval_leakage,
    build_sft_examples_from_document,
    dump_sft_jsonl,
)
from webnovel_tl.extract import (
    CleanOptions,
    InputFormat,
    extract_file,
    parse_chapter_range,
    write_extracted_chapters,
)
from webnovel_tl.ingest import SplitMode, load_case_dir, parse_glossary_json, split_paragraphs
from webnovel_tl.ir import IRVerificationError, SourceLang, dump_jsonl, load_jsonl
from webnovel_tl.translate import (
    OpenAICompatibleBackend,
    TranslateConfig,
    TranslationBackendError,
    translate_document,
    translate_paragraphs,
)


def _write_stdout_utf8(text: str) -> None:
    """Write text to stdout as UTF-8 regardless of Windows console codepage."""
    buffer = getattr(sys.stdout, "buffer", None)
    if buffer is not None:
        buffer.write(text.encode("utf-8"))
        buffer.flush()
    else:
        sys.stdout.write(text)


def _cmd_pack(args: argparse.Namespace) -> int:
    doc, warnings = load_case_dir(
        Path(args.case_dir),
        case_id=args.case_id,
        source_lang=SourceLang(args.lang),
        genre=args.genre,
        split_mode=SplitMode(args.split),
    )
    for warning in warnings:
        print(f"warning: {warning}", file=sys.stderr)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(dump_jsonl(doc), encoding="utf-8")
    print(f"Packed {len(doc.segments)} segment(s) to {out_path}")
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    path = Path(args.file)
    if not path.is_file():
        print(f"error: file not found: {path}", file=sys.stderr)
        return 1
    doc = load_jsonl(path.read_text(encoding="utf-8-sig"))
    print(f"OK: {doc.case_id} ({len(doc.segments)} segment(s), lang={doc.source_lang.value})")
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    path = Path(args.file)
    if not path.is_file():
        print(f"error: file not found: {path}", file=sys.stderr)
        return 1
    if args.max_segments is not None and args.max_segments < 0:
        print("error: --max-segments must be non-negative", file=sys.stderr)
        return 1
    doc = load_jsonl(path.read_text(encoding="utf-8-sig"))
    report = render_markdown_report(doc, max_segments=args.max_segments)
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(report, encoding="utf-8")
        print(f"Wrote report to {out_path}")
    else:
        _write_stdout_utf8(report)
    return 0


def _cmd_extract(args: argparse.Namespace) -> int:
    options = CleanOptions(
        strip_tl_notes=not args.keep_tl_notes,
        drop_boilerplate=not args.keep_boilerplate,
        normalize_quotes=args.normalize_quotes,
    )
    fmt = InputFormat(args.format) if args.format else None
    chapters = extract_file(Path(args.input_path), fmt=fmt, options=options)
    if args.chapters:
        start, end = parse_chapter_range(args.chapters, len(chapters))
        chapters = chapters[start:end]
    written = write_extracted_chapters(chapters, Path(args.output))
    dest = written[0] if len(written) == 1 else Path(args.output)
    print(f"Extracted {len(written)} chapter(s) to {dest}")
    return 0


def _build_backend_from_args(args: argparse.Namespace) -> OpenAICompatibleBackend:
    api_key = os.environ.get(args.api_key_env, "") if args.api_key_env else ""
    extra_body = {"chat_template_kwargs": {"enable_thinking": True}} if args.thinking else None
    return OpenAICompatibleBackend(
        args.base_url,
        args.model,
        api_key=api_key,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        extra_body=extra_body,
        timeout_s=args.timeout_s,
    )


def _load_glossary_and_summary(args: argparse.Namespace) -> tuple[tuple, str]:
    glossary = ()
    if args.glossary:
        glossary_path = Path(args.glossary)
        if not glossary_path.is_file():
            raise FileNotFoundError(f"Glossary file not found: {glossary_path}")
        glossary = parse_glossary_json(glossary_path.read_text(encoding="utf-8-sig"))

    prev_summary = ""
    if args.summary:
        summary_path = Path(args.summary)
        if not summary_path.is_file():
            raise FileNotFoundError(f"Summary file not found: {summary_path}")
        prev_summary = summary_path.read_text(encoding="utf-8-sig").strip()
    return glossary, prev_summary


def _natural_sort_key(path: Path) -> list[tuple[int, int | str]]:
    parts: list[tuple[int, int | str]] = []
    for tok in re.split(r"(\d+)", path.stem):
        if not tok:
            continue
        if tok.isdigit():
            parts.append((0, int(tok)))
        else:
            parts.append((1, tok.lower()))
    return parts


def _cmd_translate(args: argparse.Namespace) -> int:
    in_path = Path(args.input_path)
    if not in_path.is_file():
        print(f"error: file not found: {in_path}", file=sys.stderr)
        return 1

    backend = _build_backend_from_args(args)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if in_path.suffix.lower() == ".jsonl":
        doc = load_jsonl(in_path.read_text(encoding="utf-8-sig"))
        config = TranslateConfig(
            max_chunk_chars=args.max_chunk_chars,
            max_chunk_paragraphs=args.max_chunk_paragraphs,
            rolling_tail_paragraphs=args.rolling_tail,
            source_lang=doc.source_lang,
            genre=args.genre or doc.genre,
            concise_thinking_hint=args.concise_thinking,
        )
        updated_doc, result = translate_document(doc, backend, config=config)
        for warning in result.warnings:
            print(f"warning: {warning}", file=sys.stderr)
        out_path.write_text(dump_jsonl(updated_doc), encoding="utf-8")
        print(
            f"Translated {len(updated_doc.segments)} segment(s) in {result.chunk_count} "
            f"chunk(s) to {out_path}"
        )
        return 0

    raw_text = in_path.read_text(encoding="utf-8-sig")
    paragraphs = split_paragraphs(raw_text, mode=SplitMode.LINE)
    if not paragraphs:
        raise ValueError(f"Input file produced zero non-empty paragraphs: {in_path}")

    glossary, prev_summary = _load_glossary_and_summary(args)

    config = TranslateConfig(
        max_chunk_chars=args.max_chunk_chars,
        max_chunk_paragraphs=args.max_chunk_paragraphs,
        rolling_tail_paragraphs=args.rolling_tail,
        source_lang=SourceLang(args.lang),
        genre=args.genre,
        concise_thinking_hint=args.concise_thinking,
    )
    result = translate_paragraphs(
        paragraphs,
        backend,
        glossary=glossary,
        prev_summary=prev_summary,
        config=config,
    )
    for warning in result.warnings:
        print(f"warning: {warning}", file=sys.stderr)
    out_text = "\n".join(result.translations) + ("\n" if result.translations else "")
    out_path.write_text(out_text, encoding="utf-8")
    print(
        f"Translated {len(result.translations)} paragraph(s) in {result.chunk_count} "
        f"chunk(s) to {out_path}"
    )
    return 0


def _cmd_translate_book(args: argparse.Namespace) -> int:
    in_path = Path(args.input_path)
    if not in_path.exists():
        print(f"error: input path not found: {in_path}", file=sys.stderr)
        return 1

    chapters: list[tuple[str, tuple[str, ...]]] = []
    if in_path.is_dir():
        txt_files = sorted(in_path.glob("*.txt"), key=_natural_sort_key)
        if not txt_files:
            raise ValueError(f"Input directory contains no .txt chapter files: {in_path}")
        for txt_file in txt_files:
            paras = split_paragraphs(txt_file.read_text(encoding="utf-8-sig"), mode=SplitMode.LINE)
            if paras:
                chapters.append((txt_file.name, tuple(paras)))
    else:
        fmt = InputFormat(args.format) if args.format else None
        extracted = extract_file(in_path, fmt=fmt)
        for idx, ch in enumerate(extracted, start=1):
            if ch.paragraphs:
                chapters.append((f"ch{idx:03d}.txt", ch.paragraphs))

    if not chapters:
        raise ValueError(f"No non-empty chapters found in {in_path}")
    if args.chapters:
        start, end = parse_chapter_range(args.chapters, len(chapters))
        chapters = chapters[start:end]

    glossary, prev_summary = _load_glossary_and_summary(args)
    config = TranslateConfig(
        max_chunk_chars=args.max_chunk_chars,
        max_chunk_paragraphs=args.max_chunk_paragraphs,
        rolling_tail_paragraphs=args.rolling_tail,
        source_lang=SourceLang(args.lang),
        genre=args.genre,
        concise_thinking_hint=args.concise_thinking,
    )
    backend = _build_backend_from_args(args)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    tail: list[str] = []
    translated_count = 0
    skipped_count = 0
    for out_name, paras in chapters:
        dest = out_dir / out_name
        if args.resume and dest.is_file():
            existing = [
                ln.strip()
                for ln in dest.read_text(encoding="utf-8-sig").splitlines()
                if ln.strip()
            ]
            if config.rolling_tail_paragraphs > 0:
                tail = (tail + existing)[-config.rolling_tail_paragraphs :]
            skipped_count += 1
            continue

        res = translate_paragraphs(
            paras,
            backend,
            glossary=glossary,
            prev_summary=prev_summary,
            config=config,
            initial_rolling_tail=tail,
        )
        for warning in res.warnings:
            print(f"warning ({out_name}): {warning}", file=sys.stderr)
        dest.write_text(
            "\n".join(res.translations) + ("\n" if res.translations else ""),
            encoding="utf-8",
        )
        translated_count += 1
        if config.rolling_tail_paragraphs > 0:
            non_empty = [t for t in res.translations if t.strip()]
            tail = (tail + non_empty)[-config.rolling_tail_paragraphs :]

    print(
        f"Book translation complete: translated={translated_count}, resumed_skipped={skipped_count}, "
        f"output_dir={out_dir}"
    )
    return 0


_VALID_TRACKS = {"mtl", "candidate", "human"}


def _parse_tracks(spec: str) -> tuple[TrackName, ...]:
    tracks: list[TrackName] = []
    for raw_item in spec.split(","):
        item = raw_item.strip()
        if not item:
            continue
        if item not in _VALID_TRACKS:
            raise ValueError(
                f"Invalid track {item!r}; expected comma-separated subset of mtl, candidate, human"
            )
        if item not in tracks:
            tracks.append(item)  # type: ignore[arg-type]
    if not tracks:
        raise ValueError("At least one track must be specified")
    return tuple(tracks)


def _cmd_bench(args: argparse.Namespace) -> int:
    path = Path(args.file)
    if not path.is_file():
        print(f"error: file not found: {path}", file=sys.stderr)
        return 1
    tracks = _parse_tracks(args.tracks)
    doc = load_jsonl(path.read_text(encoding="utf-8-sig"))
    if args.json:
        payload = {
            "case_id": doc.case_id,
            "reports": [evaluate_document(doc, track=t).to_dict() for t in tracks],
        }
        rendered = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    else:
        rendered = render_benchmark_markdown(doc, tracks=tracks)

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered, encoding="utf-8")
        print(f"Wrote benchmark report to {out_path}")
    else:
        _write_stdout_utf8(rendered)
    return 0


def _cmd_build_sft(args: argparse.Namespace) -> int:
    examples: list[SFTExample] = []
    for raw_input in args.inputs:
        in_path = Path(raw_input)
        if not in_path.is_file():
            raise FileNotFoundError(f"Input JSONL file not found: {in_path}")
        doc = load_jsonl(in_path.read_text(encoding="utf-8-sig"))
        examples.extend(
            build_sft_examples_from_document(
                doc,
                source=in_path.stem,
                max_chunk_chars=args.max_chunk_chars,
                max_chunk_paragraphs=args.max_chunk_paragraphs,
                rolling_tail_paragraphs=args.rolling_tail,
            )
        )

    holdout_raws: list[str] = []
    for raw_holdout in args.eval_holdout:
        holdout_path = Path(raw_holdout)
        if not holdout_path.is_file():
            raise FileNotFoundError(f"Eval holdout file not found: {holdout_path}")
        holdout_doc = load_jsonl(holdout_path.read_text(encoding="utf-8-sig"))
        holdout_raws.extend(seg.raw for seg in holdout_doc.segments)

    if holdout_raws:
        assert_no_eval_leakage(examples, holdout_raws)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(dump_sft_jsonl(examples), encoding="utf-8")
    print(f"Built {len(examples)} verified SFT example(s) -> {out_path}")
    return 0


def _add_translate_common_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--base-url",
        required=True,
        help="OpenAI-compatible base URL (e.g. http://localhost:11434/v1).",
    )
    p.add_argument("--model", required=True, help="Model name expected by endpoint.")
    p.add_argument(
        "--api-key-env",
        default="",
        help="Optional environment variable holding the API bearer token.",
    )
    p.add_argument("--glossary", default=None, help="Optional glossary.json path.")
    p.add_argument("--summary", default=None, help="Optional summary.txt path.")
    p.add_argument("--genre", default="", help="Optional genre label.")
    p.add_argument(
        "--lang",
        choices=[lang.value for lang in SourceLang],
        default=SourceLang.KO.value,
        help="Source language code.",
    )
    p.add_argument("--max-chunk-chars", type=int, default=1200)
    p.add_argument("--max-chunk-paragraphs", type=int, default=12)
    p.add_argument("--rolling-tail", type=int, default=3)
    p.add_argument("--temperature", type=float, default=0.2)
    p.add_argument("--top-p", type=float, default=None)
    p.add_argument("--max-tokens", type=int, default=2048)
    p.add_argument(
        "--thinking",
        action="store_true",
        help="Enable chat_template_kwargs.enable_thinking=True on thinking-capable servers.",
    )
    p.add_argument(
        "--concise-thinking",
        action="store_true",
        help="Include concise-reasoning instruction in the translation system prompt.",
    )
    p.add_argument("--timeout-s", type=float, default=120.0)


def build_parser() -> argparse.ArgumentParser:
    """Construct the top-level argument parser for webnovel-tl."""
    parser = argparse.ArgumentParser(
        prog="webnovel-tl",
        description="Context-aware webnovel translation inspection and comparison toolkit.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    pack_p = sub.add_parser("pack", help="Pack a case directory into a verified JSONL IR file.")
    pack_p.add_argument("case_dir", help="Path to directory containing raw.txt and optional tracks.")
    pack_p.add_argument("-o", "--output", required=True, help="Output JSONL file path.")
    pack_p.add_argument("--case-id", default=None, help="Case identifier (defaults to dir name).")
    pack_p.add_argument(
        "--lang",
        choices=[lang.value for lang in SourceLang],
        default=SourceLang.KO.value,
        help="Source language code.",
    )
    pack_p.add_argument(
        "--split",
        choices=[mode.value for mode in SplitMode],
        default=SplitMode.LINE.value,
        help="Paragraph splitting strategy.",
    )
    pack_p.add_argument("--genre", default="", help="Optional genre label.")
    pack_p.set_defaults(func=_cmd_pack)

    verify_p = sub.add_parser("verify", help="Verify a JSONL IR file against all invariants.")
    verify_p.add_argument("file", help="Path to JSONL file.")
    verify_p.set_defaults(func=_cmd_verify)

    report_p = sub.add_parser("report", help="Render a Markdown comparison report from JSONL.")
    report_p.add_argument("file", help="Path to JSONL file.")
    report_p.add_argument("-o", "--output", default=None, help="Write report to file instead of stdout.")
    report_p.add_argument(
        "--max-segments",
        type=int,
        default=None,
        help="Maximum number of segments to include in the report.",
    )
    report_p.set_defaults(func=_cmd_report)

    extract_p = sub.add_parser(
        "extract",
        help="Extract and clean chapter text from local EPUB, HTML, Markdown, or TXT files.",
    )
    extract_p.add_argument("input_path", help="Path to local .epub, .html, .md, or .txt file.")
    extract_p.add_argument(
        "-o",
        "--output",
        required=True,
        help="Output .txt file (single chapter) or directory (multiple chapters).",
    )
    extract_p.add_argument(
        "--format",
        choices=[fmt.value for fmt in InputFormat],
        default=None,
        help="Override input format detection.",
    )
    extract_p.add_argument(
        "--chapters",
        default=None,
        help="1-based chapter index or range (e.g., 1 or 1-5).",
    )
    extract_p.add_argument(
        "--keep-tl-notes",
        action="store_true",
        help="Keep inline and standalone translator notes.",
    )
    extract_p.add_argument(
        "--keep-boilerplate",
        action="store_true",
        help="Keep standalone navigation chrome lines (e.g., 'Next Chapter').",
    )
    extract_p.add_argument(
        "--normalize-quotes",
        action="store_true",
        help="Convert curly quotes to straight ASCII quotes.",
    )
    extract_p.set_defaults(func=_cmd_extract)

    translate_p = sub.add_parser(
        "translate",
        help="Translate a .jsonl IR file or .txt file via an OpenAI-compatible chat endpoint.",
    )
    translate_p.add_argument("input_path", help="Path to .jsonl IR file or raw .txt file.")
    translate_p.add_argument("-o", "--output", required=True, help="Output .jsonl or .txt path.")
    _add_translate_common_args(translate_p)
    translate_p.set_defaults(func=_cmd_translate)

    book_p = sub.add_parser(
        "translate-book",
        help="Translate a multi-chapter directory of .txt files or an EPUB/HTML/MD/TXT book with cross-chapter continuity.",
    )
    book_p.add_argument("input_path", help="Path to chapter directory or .epub/.html/.md/.txt book.")
    book_p.add_argument("-o", "--output", required=True, help="Output directory for translated .txt chapters.")
    book_p.add_argument(
        "--format",
        choices=[fmt.value for fmt in InputFormat],
        default=None,
        help="Override input format detection when input_path is a file.",
    )
    book_p.add_argument("--chapters", default=None, help="1-based chapter range (e.g. 1-5).")
    book_p.add_argument("--resume", action="store_true", help="Skip existing output chapters while carrying their tail.")
    _add_translate_common_args(book_p)
    book_p.set_defaults(func=_cmd_translate_book)

    bench_p = sub.add_parser(
        "bench",
        help="Run automated chrF++, glossary, and error-detector benchmarks on a JSONL IR file.",
    )
    bench_p.add_argument("file", help="Path to JSONL file.")
    bench_p.add_argument(
        "--tracks",
        default="mtl,candidate",
        help="Comma-separated tracks to evaluate (subset of mtl,candidate,human).",
    )
    bench_p.add_argument("-o", "--output", default=None, help="Write output to file instead of stdout.")
    bench_p.add_argument("--json", action="store_true", help="Emit JSON metrics instead of Markdown.")
    bench_p.set_defaults(func=_cmd_bench)

    sft_p = sub.add_parser(
        "build-sft",
        help="Build verified context-conditioned SFT JSONL examples from ComparisonDocument JSONL files.",
    )
    sft_p.add_argument("inputs", nargs="+", help="One or more input JSONL IR files with human tracks.")
    sft_p.add_argument("-o", "--output", required=True, help="Output SFT JSONL file path.")
    sft_p.add_argument(
        "--eval-holdout",
        action="append",
        default=[],
        help="Held-out JSONL IR file(s) to check for zero prompt leakage (repeatable).",
    )
    sft_p.add_argument("--max-chunk-chars", type=int, default=1200)
    sft_p.add_argument("--max-chunk-paragraphs", type=int, default=6)
    sft_p.add_argument("--rolling-tail", type=int, default=3)
    sft_p.set_defaults(func=_cmd_build_sft)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning an explicit process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (
        FileNotFoundError,
        IRVerificationError,
        SFTVerificationError,
        TranslationBackendError,
        ValueError,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
