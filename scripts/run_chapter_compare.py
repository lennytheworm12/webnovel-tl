#!/usr/bin/env python3
"""Evaluate zero-shot or fine-tuned local LLMs side-by-side on a packed JSONL chapter."""

from __future__ import annotations

import argparse
import gc
import importlib.metadata
import json
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

REPO_URL = "https://github.com/lennytheworm12/webnovel-tl-pipeline.git"
COLAB_REPO_DIR = Path("/content/webnovel-tl")
COLAB_BUNDLE_ZIP = Path("/content/webnovel_tl_bundle.zip")
DEFAULT_MODELS = ("Qwen/Qwen3-4B", "Qwen/Qwen3-8B")


def _parse_version_tuple(ver: str) -> tuple[int, ...]:
    parts: list[int] = []
    for token in ver.split(".")[:3]:
        digits = "".join(ch for ch in token if ch.isdigit())
        parts.append(int(digits) if digits else 0)
    return tuple(parts)


def _bootstrap_environment() -> Path:
    """Ensure package and required transformers/bitsandbytes dependencies are ready."""
    local_root = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()
    if (local_root / "src" / "webnovel_tl").is_dir():
        repo_root = local_root
    elif COLAB_BUNDLE_ZIP.is_file():
        repo_root = COLAB_REPO_DIR
        print(f"[setup] Extracting {COLAB_BUNDLE_ZIP} into {repo_root}...", flush=True)
        repo_root.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(COLAB_BUNDLE_ZIP, "r") as zf:
            zf.extractall(repo_root)
    else:
        repo_root = COLAB_REPO_DIR
        if (repo_root / ".git").is_dir():
            subprocess.check_call(["git", "-C", str(repo_root), "pull", "-q"])
        else:
            subprocess.check_call(["git", "clone", "-q", REPO_URL, str(repo_root)])

    src_dir = str(repo_root / "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)

    try:
        import webnovel_tl  # noqa: F401
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-e", str(repo_root)])

    need_ml_install = False
    try:
        tf_ver = importlib.metadata.version("transformers")
        if _parse_version_tuple(tf_ver) < (4, 51, 0):
            need_ml_install = True
    except importlib.metadata.PackageNotFoundError:
        need_ml_install = True

    for pkg in ("bitsandbytes", "accelerate"):
        try:
            importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            need_ml_install = True

    if need_ml_install:
        print(
            "[setup] Installing/upgrading transformers>=4.51.0, bitsandbytes, accelerate...",
            flush=True,
        )
        subprocess.check_call(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "-q",
                "-U",
                "transformers>=4.51.0",
                "bitsandbytes",
                "accelerate",
            ]
        )

    return repo_root


def _render_compare_markdown(
    *,
    case_id: str,
    env_info: dict[str, Any],
    mtl_report: dict[str, Any],
    model_results: list[dict[str, Any]],
    segments: list[dict[str, Any]],
) -> str:
    lines: list[str] = [
        f"# Chapter Comparison Report: `{case_id}`",
        "",
        f"- **GPU:** {env_info['gpu_name']}",
        f"- **CUDA / PyTorch / Transformers:** `{env_info['cuda_version']}` / `{env_info['torch_version']}` / `{env_info['transformers_version']}`",
        "- **Quantization & Decoding:** 4-bit NF4 (`float16` compute), `enable_thinking=False`, greedy (`do_sample=False`)",
        f"- **Segments:** {len(segments)}",
        "",
        "## Track Metrics",
        "",
        "| Track / Model | Evaluated | Glossary | Literal SFX | Dangling Conj | Untranslated CJK | Chunk Warnings | Decode tok/s | Wall (s) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]

    if mtl_report["evaluated_count"] > 0:
        mg = mtl_report["glossary"]
        md = mtl_report["detectors"]
        mg_str = (
            f"{mg['matched_hits']}/{mg['total_hits']} ({mg['adherence_rate'] * 100:.1f}%)"
            if mg["adherence_rate"] is not None
            else "n/a"
        )
        lines.append(
            f"| `mtl` | {mtl_report['evaluated_count']}/{mtl_report['segment_count']} | {mg_str} | "
            f"{md['literal_sfx_count']} | {md['dangling_conjunction_count']} | "
            f"{md['untranslated_cjk_count']} | 0 | n/a | n/a |"
        )

    for res in model_results:
        rep = res["report"]
        g = rep["glossary"]
        d = rep["detectors"]
        g_str = (
            f"{g['matched_hits']}/{g['total_hits']} ({g['adherence_rate'] * 100:.1f}%)"
            if g["adherence_rate"] is not None
            else "n/a"
        )
        lines.append(
            f"| `{res['model_id']}` | {rep['evaluated_count']}/{rep['segment_count']} | {g_str} | "
            f"{d['literal_sfx_count']} | {d['dangling_conjunction_count']} | "
            f"{d['untranslated_cjk_count']} | {len(res['warnings'])} | "
            f"{res['decode_tok_per_s']:.1f} | {res['wall_seconds']:.1f} |"
        )

    missed_lines: list[str] = []
    if mtl_report["evaluated_count"] > 0:
        for m in mtl_report["glossary"]["missed"]:
            missed_lines.append(
                f"- **`mtl`** segment {m['segment_index']}: `{m['source']}` expected `{m['expected_target']}`"
            )
    for res in model_results:
        for m in res["report"]["glossary"]["missed"]:
            missed_lines.append(
                f"- **`{res['model_id']}`** segment {m['segment_index']}: `{m['source']}` expected `{m['expected_target']}`"
            )
    if missed_lines:
        lines.extend(["", "## Missed Glossary Terms", "", *missed_lines])

    lines.extend(["", "## Side-by-Side Segments", ""])
    for seg in segments:
        lines.append(f"### Segment {seg['index']}")
        lines.append("")
        lines.append(f"- **Raw:** {seg['raw']}")
        if seg.get("mtl") is not None:
            lines.append(f"- **MTL:** {seg['mtl']}")
        if seg.get("human") is not None:
            lines.append(f"- **Human:** {seg['human']}")
        for model_id, cand_text in seg["candidates"].items():
            lines.append(f"- **`{model_id}`:** {cand_text}")
        lines.append("")

    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare models side-by-side on a packed JSONL chapter.")
    parser.add_argument("--input", default="/content/input_case.jsonl", help="Input ComparisonDocument JSONL.")
    parser.add_argument("--models", default=",".join(DEFAULT_MODELS), help="Comma-separated HF model IDs.")
    parser.add_argument("--max-new-tokens", type=int, default=1200)
    parser.add_argument("--output-dir", default=None)
    args, _unknown = parser.parse_known_args(argv)

    repo_root = _bootstrap_environment()

    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    from webnovel_tl import (
        TranslateConfig,
        dump_jsonl,
        evaluate_document,
        load_jsonl,
        translate_document,
    )

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for 4-bit chapter comparison")

    in_path = Path(args.input)
    if not in_path.is_file():
        raise FileNotFoundError(f"Input JSONL not found: {in_path}")

    doc = load_jsonl(in_path.read_text(encoding="utf-8-sig"))
    mtl_report = evaluate_document(doc, track="mtl").to_dict()

    env_info = {
        "gpu_name": torch.cuda.get_device_name(0),
        "cuda_version": torch.version.cuda,
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
    }
    print(f"[env] {json.dumps(env_info)}", flush=True)

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    class _ChatRunner:
        def __init__(self, model: Any, tokenizer: Any, max_new_tokens: int) -> None:
            self.model = model
            self.tokenizer = tokenizer
            self.max_new_tokens = max_new_tokens
            self.generated_tokens = 0
            self.generation_seconds = 0.0

        def complete(self, system_prompt: str, user_prompt: str) -> str:
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]
            try:
                prompt_text = self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            except TypeError:
                prompt_text = self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            inputs = self.tokenizer(prompt_text, return_tensors="pt").to(self.model.device)
            pad_id = (
                self.tokenizer.pad_token_id
                if self.tokenizer.pad_token_id is not None
                else self.tokenizer.eos_token_id
            )
            t0 = time.perf_counter()
            with torch.no_grad():
                out_ids = self.model.generate(
                    **inputs,
                    max_new_tokens=self.max_new_tokens,
                    do_sample=False,
                    pad_token_id=pad_id,
                )
            elapsed = time.perf_counter() - t0
            new_tokens = out_ids[0][inputs["input_ids"].shape[1] :]
            self.generated_tokens += int(new_tokens.shape[0])
            self.generation_seconds += elapsed
            return self.tokenizer.decode(new_tokens, skip_special_tokens=True)

    out_dir = (
        Path(args.output_dir)
        if args.output_dir
        else (Path("/content") if Path("/content").is_dir() else repo_root / "data" / "results")
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    model_ids = [m.strip() for m in args.models.split(",") if m.strip()]
    model_results: list[dict[str, Any]] = []
    candidates_by_model: dict[str, list[str]] = {}

    cfg = TranslateConfig(
        max_chunk_chars=1200,
        max_chunk_paragraphs=8,
        rolling_tail_paragraphs=3,
        source_lang=doc.source_lang,
        genre=doc.genre,
    )

    for idx, model_id in enumerate(model_ids):
        t_start = time.perf_counter()
        print(f"\n[model] Loading {model_id} in 4-bit NF4...", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            quantization_config=bnb_config,
            device_map="auto",
        )
        model.eval()
        model.generation_config.temperature = None
        model.generation_config.top_p = None
        model.generation_config.top_k = None

        runner = _ChatRunner(model, tokenizer, max_new_tokens=args.max_new_tokens)
        print(f"[translate] Translating {len(doc.segments)} segments with {model_id}...", flush=True)
        scored_doc, tl_res = translate_document(doc, runner, config=cfg)
        rep = evaluate_document(scored_doc, track="candidate").to_dict()

        model_out_path = out_dir / f"out_{idx}.jsonl"
        model_out_path.write_text(dump_jsonl(scored_doc), encoding="utf-8")

        wall_seconds = time.perf_counter() - t_start
        tok_per_s = (
            runner.generated_tokens / runner.generation_seconds
            if runner.generation_seconds > 0
            else 0.0
        )
        candidates_by_model[model_id] = [s.candidate or "" for s in scored_doc.segments]
        model_results.append(
            {
                "model_id": model_id,
                "wall_seconds": round(wall_seconds, 2),
                "generated_tokens": runner.generated_tokens,
                "generation_seconds": round(runner.generation_seconds, 2),
                "decode_tok_per_s": round(tok_per_s, 2),
                "warnings": list(tl_res.warnings),
                "report": rep,
            }
        )
        print(
            f"[done] {model_id}: glossary={rep['glossary']['matched_hits']}/{rep['glossary']['total_hits']}, "
            f"warnings={len(tl_res.warnings)}, tok/s={tok_per_s:.1f}, wall={wall_seconds:.1f}s",
            flush=True,
        )

        del runner, model, tokenizer
        gc.collect()
        torch.cuda.empty_cache()

    segments_payload: list[dict[str, Any]] = []
    for i, seg in enumerate(doc.segments):
        segments_payload.append(
            {
                "index": seg.index,
                "raw": seg.raw,
                "mtl": seg.mtl,
                "human": seg.human,
                "candidates": {m: candidates_by_model[m][i] for m in model_ids},
            }
        )

    summary_payload = {
        "case_id": doc.case_id,
        "env": env_info,
        "mtl_report": mtl_report,
        "models": model_results,
    }
    markdown = _render_compare_markdown(
        case_id=doc.case_id,
        env_info=env_info,
        mtl_report=mtl_report,
        model_results=model_results,
        segments=segments_payload,
    )

    summary_path = out_dir / "compare_summary.json"
    report_path = out_dir / "compare_report.md"
    summary_path.write_text(json.dumps(summary_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    report_path.write_text(markdown, encoding="utf-8")
    print(f"[saved] Wrote {summary_path} and {report_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
