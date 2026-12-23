#!/usr/bin/env python3
"""Translate all 4 OOD eval pack domains via Gemini 4 Interactions API."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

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
    TranslateConfig,
    dump_jsonl,
    load_jsonl,
    translate_document,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Translate OOD pack or single JSONL with Gemini 4 models.")
    parser.add_argument("--input-jsonl", default=None)
    parser.add_argument("--rolling-tail", type=int, default=3)
    parser.add_argument("--pack-dir", default=str(_REPO_ROOT / "data" / "eval_packs" / "ood_v1"))
    parser.add_argument("--results-dir", default=str(_REPO_ROOT / "data" / "results" / "ood_v1"))
    parser.add_argument("--models", default="gemini-4-hydrogen,gemini-4-neon")
    parser.add_argument("--max-output-tokens", type=int, default=4096)
    parser.add_argument("--thinking-level", default=None)
    parser.add_argument("--slug-suffix", default="")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--env-file", default=str(_REPO_ROOT / ".env"))
    args = parser.parse_args(argv)

    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    if args.input_jsonl:
        single_doc = load_jsonl(Path(args.input_jsonl).read_text(encoding="utf-8-sig"))
        jobs = [(single_doc.case_id, args.rolling_tail, single_doc)]
    else:
        pack_dir = Path(args.pack_dir)
        manifest = json.loads((pack_dir / "manifest.json").read_text(encoding="utf-8"))
        jobs = [
            (
                str(case["case_id"]),
                int(case.get("rolling_tail_paragraphs", 3)),
                load_jsonl((pack_dir / str(case["file"])).read_text(encoding="utf-8-sig")),
            )
            for case in manifest["cases"]
        ]
    models = [m.strip() for m in args.models.split(",") if m.strip()]

    from google import genai

    client = genai.Client(api_key=load_api_key(Path(args.env_file)))

    suffix = f"_{_sanitize_slug(args.slug_suffix)}" if args.slug_suffix.strip() else ""
    for model_id in models:
        slug = f"{_sanitize_slug(model_id)}{suffix}"
        backend = _GeminiInteractionsBackend(
            client,
            model_id,
            max_output_tokens=args.max_output_tokens,
            thinking_level=args.thinking_level,
        )
        for case_id, rolling_tail, doc in jobs:
            out_path = results_dir / f"{case_id}_{slug}.jsonl"

            if out_path.is_file() and not args.force:
                cached = load_jsonl(out_path.read_text(encoding="utf-8-sig"))
                if len(cached.segments) == len(doc.segments):
                    print(f"[reuse] {case_id} ({model_id}) -> {out_path.name}", flush=True)
                    continue

            print(
                f"[translate] {case_id} ({len(doc.segments)} segs, tail={rolling_tail}) via {model_id}...",
                flush=True,
            )
            t0 = time.perf_counter()
            cfg = TranslateConfig(
                max_chunk_chars=1200,
                max_chunk_paragraphs=8,
                rolling_tail_paragraphs=rolling_tail,
                source_lang=doc.source_lang,
                genre=doc.genre,
            )
            scored, tl_res = translate_document(doc, backend, config=cfg)
            out_path.write_text(dump_jsonl(scored), encoding="utf-8")
            print(
                f"  -> done in {time.perf_counter() - t0:.1f}s, warnings={len(tl_res.warnings)}",
                flush=True,
            )
        print(
            f"[usage] {slug}: requests={backend.request_count}, "
            f"input_tokens={backend.input_tokens}, output_tokens={backend.output_tokens}, "
            f"thought_tokens={backend.thought_tokens}, total_tokens={backend.total_tokens}",
            flush=True,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
