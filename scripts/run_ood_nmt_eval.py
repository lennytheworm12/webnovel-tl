#!/usr/bin/env python3
"""Translate all 4 OOD eval pack domains via a local segment-level NMT model."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from webnovel_tl import (  # noqa: E402
    ComparisonDocument,
    dump_jsonl,
    load_jsonl,
)


def translate_segments_in_batches(
    texts: Sequence[str],
    translate_batch_fn: Callable[[list[str]], list[str]],
    *,
    batch_size: int = 16,
) -> list[str]:
    """Translate segments in bounded batches and enforce strict 1-to-1 alignment."""
    if not (1 <= batch_size <= 64):
        raise ValueError(f"batch_size must be in [1, 64], got {batch_size}")

    results: list[str] = []
    text_list = list(texts)
    for start in range(0, len(text_list), batch_size):
        batch = text_list[start : start + batch_size]
        outputs = translate_batch_fn(batch)
        if len(outputs) != len(batch):
            raise ValueError(
                f"Batch translator returned {len(outputs)} outputs for {len(batch)} inputs"
            )
        results.extend(item.strip() for item in outputs)
    return results


def apply_candidate_translations(
    doc: ComparisonDocument,
    translations: Sequence[str],
) -> ComparisonDocument:
    """Attach segment-level candidate translations onto a ComparisonDocument."""
    if len(translations) != len(doc.segments):
        raise ValueError(
            f"Expected {len(doc.segments)} translations for {doc.case_id}, got {len(translations)}"
        )
    updated_segments = tuple(
        replace(seg, candidate=tl) for seg, tl in zip(doc.segments, translations)
    )
    return replace(doc, segments=updated_segments)


def _load_seq2seq_model(model_id: str, dtype: object) -> object:
    from transformers import AutoModelForSeq2SeqLM

    try:
        return AutoModelForSeq2SeqLM.from_pretrained(model_id, dtype=dtype)
    except TypeError:
        return AutoModelForSeq2SeqLM.from_pretrained(model_id, torch_dtype=dtype)


def resolve_pending_jobs(args: argparse.Namespace) -> list[tuple[str, ComparisonDocument, Path]]:
    """Resolve pending NMT translation jobs from either single-file args or an OOD pack manifest."""
    has_input = bool(getattr(args, "input_jsonl", None))
    has_output = bool(getattr(args, "output_jsonl", None))
    if has_input != has_output:
        raise ValueError("--input-jsonl and --output-jsonl must be provided together")

    candidates: list[tuple[str, ComparisonDocument, Path]] = []
    if has_input and has_output:
        doc = load_jsonl(Path(args.input_jsonl).read_text(encoding="utf-8-sig"))
        candidates.append((doc.case_id, doc, Path(args.output_jsonl)))
    else:
        pack_dir = Path(args.pack_dir)
        results_dir = Path(args.results_dir)
        manifest = json.loads((pack_dir / "manifest.json").read_text(encoding="utf-8"))
        for case in manifest["cases"]:
            case_id = str(case["case_id"])
            doc = load_jsonl((pack_dir / str(case["file"])).read_text(encoding="utf-8-sig"))
            candidates.append((case_id, doc, results_dir / f"{case_id}_{args.slug}.jsonl"))

    pending: list[tuple[str, ComparisonDocument, Path]] = []
    for case_id, doc, out_path in candidates:
        if out_path.is_file() and not args.force:
            cached = load_jsonl(out_path.read_text(encoding="utf-8-sig"))
            if len(cached.segments) == len(doc.segments):
                print(f"[reuse] {case_id} ({args.model_id}) -> {out_path.name}", flush=True)
                continue
        pending.append((case_id, doc, out_path))
    return pending


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Translate OOD pack or JSONL file with a local NMT model.")
    parser.add_argument("--input-jsonl", default=None, help="Optional single ComparisonDocument JSONL to translate.")
    parser.add_argument("--output-jsonl", default=None, help="Output JSONL path when using --input-jsonl.")
    parser.add_argument("--pack-dir", default=str(_REPO_ROOT / "data" / "eval_packs" / "ood_v1"))
    parser.add_argument("--results-dir", default=str(_REPO_ROOT / "data" / "results" / "ood_v1"))
    parser.add_argument("--model-id", default="facebook/nllb-200-distilled-600M")
    parser.add_argument("--slug", default="nllb_200_distilled_600m")
    parser.add_argument("--src-lang", default="kor_Hang")
    parser.add_argument("--tgt-lang", default="eng_Latn")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-beams", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    pending_cases = resolve_pending_jobs(args)
    if not pending_cases:
        return 0

    import torch
    from transformers import AutoTokenizer

    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    dtype = torch.bfloat16 if use_cuda else torch.float32
    print(f"[load] {args.model_id} on {device} ({dtype})...", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_id,
        use_fast=True,
        src_lang=args.src_lang,
    )
    bos_id = tokenizer.convert_tokens_to_ids(args.tgt_lang)
    if not isinstance(bos_id, int) or bos_id < 0 or bos_id == tokenizer.unk_token_id:
        raise ValueError(f"Could not resolve valid BOS token id for tgt_lang={args.tgt_lang!r}: {bos_id!r}")

    model = _load_seq2seq_model(args.model_id, dtype)
    model.to(device)
    model.eval()

    def _translate_batch(batch: list[str]) -> list[str]:
        with torch.inference_mode():
            encoded = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            ).to(device)
            generated = model.generate(
                **encoded,
                forced_bos_token_id=bos_id,
                max_new_tokens=args.max_new_tokens,
                num_beams=args.num_beams,
                no_repeat_ngram_size=4,
            )
            return tokenizer.batch_decode(generated, skip_special_tokens=True)

    for case_id, doc, out_path in pending_cases:
        print(
            f"[translate] {case_id} ({len(doc.segments)} segs, batch={args.batch_size}, beams={args.num_beams})...",
            flush=True,
        )
        t0 = time.perf_counter()
        raw_texts = [seg.raw for seg in doc.segments]
        translations = translate_segments_in_batches(
            raw_texts,
            _translate_batch,
            batch_size=args.batch_size,
        )
        scored = apply_candidate_translations(doc, translations)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(dump_jsonl(scored), encoding="utf-8")
        elapsed = time.perf_counter() - t0
        print(f"  -> done in {elapsed:.1f}s ({len(translations)} segs)", flush=True)
        for sample in scored.segments[:2]:
            print(f"  [sample #{sample.index}] raw={sample.raw[:60]!r} -> {sample.candidate[:90]!r}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
