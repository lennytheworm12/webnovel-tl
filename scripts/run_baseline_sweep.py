#!/usr/bin/env python3
"""Colab T4 baseline sweep across Qwen3 model sizes (4-bit NF4, non-thinking mode)."""

from __future__ import annotations

import argparse
import gc
import importlib.metadata
import json
import re
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

REPO_URL = "https://github.com/lennytheworm12/webnovel-tl-pipeline.git"
COLAB_REPO_DIR = Path("/content/webnovel-tl")
COLAB_BUNDLE_ZIP = Path("/content/webnovel_tl_bundle.zip")
SPOTLIGHT_INDICES = (0, 2, 3, 4, 5, 9, 11)
DEFAULT_MODELS = (
    "Qwen/Qwen3-1.7B",
    "Qwen/Qwen3-4B",
    "Qwen/Qwen3-8B",
)


def _parse_version_tuple(ver: str) -> tuple[int, ...]:
    parts: list[int] = []
    for token in ver.split(".")[:3]:
        digits = "".join(ch for ch in token if ch.isdigit())
        parts.append(int(digits) if digits else 0)
    return tuple(parts)


def _bootstrap_environment() -> Path:
    """Ensure repo and required ML packages are present on a fresh Colab VM."""
    local_root = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()
    if (local_root / "benchmarks" / "ko_webnovel_stress.jsonl").is_file():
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
            print(f"[setup] Pulling latest repo in {repo_root}...", flush=True)
            subprocess.check_call(["git", "-C", str(repo_root), "pull", "-q"])
        else:
            print(f"[setup] Cloning {REPO_URL} into {repo_root}...", flush=True)
            subprocess.check_call(["git", "clone", "-q", REPO_URL, str(repo_root)])

    src_dir = str(repo_root / "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)

    try:
        import webnovel_tl  # noqa: F401
    except ImportError:
        print("[setup] Installing webnovel-tl in editable mode...", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-e", str(repo_root)])

    need_ml_install = False
    try:
        tf_ver = importlib.metadata.version("transformers")
        if _parse_version_tuple(tf_ver) < (4, 51, 0):
            need_ml_install = True
    except importlib.metadata.PackageNotFoundError:
        need_ml_install = True

    for pkg in ("bitsandbytes", "accelerate", "datasets"):
        try:
            importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            need_ml_install = True

    if need_ml_install:
        print(
            "[setup] Installing/upgrading transformers>=4.51.0, bitsandbytes, accelerate, datasets...",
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
                "datasets",
            ]
        )

    return repo_root


def _render_sweep_markdown(
    *,
    env_info: dict[str, Any],
    mtl_report: dict[str, Any],
    results: list[dict[str, Any]],
    spotlight_rows: list[dict[str, Any]],
    opus_samples: int,
) -> str:
    dtype_label = env_info.get("compute_dtype", "float16").replace("torch.", "")
    rep_pen = env_info.get("repetition_penalty", 1.0)
    lines: list[str] = [
        f"# Qwen3 4-bit Baseline Sweep ({env_info['gpu_name']})",
        "",
        f"- **GPU:** {env_info['gpu_name']}",
        f"- **CUDA / PyTorch / Transformers:** `{env_info['cuda_version']}` / `{env_info['torch_version']}` / `{env_info['transformers_version']}`",
        f"- **Quantization & Decoding:** 4-bit NF4 (`{dtype_label}` compute), `enable_thinking=False`, greedy (`do_sample=False`, `repetition_penalty={rep_pen}`)",
        f"- **Benchmarks:** `ko_webnovel_stress_v1` (24 segments) + `Helsinki-NLP/opus-100` `en-ko` (`test[:{opus_samples}]`)",
        "",
        "## Scaling Summary",
        "",
        "| Model | Stress chrF++ | Glossary | Hanja Leaks | Literal SFX | Dangling Conj | Untranslated CJK | OPUS-100 chrF++ | Decode tok/s | Wall (s) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]

    mtl_g = mtl_report["glossary"]
    mtl_d = mtl_report["detectors"]
    mtl_rate = (
        f"{mtl_g['matched_hits']}/{mtl_g['total_hits']} ({mtl_g['adherence_rate'] * 100:.1f}%)"
        if mtl_g["adherence_rate"] is not None
        else "n/a"
    )
    lines.append(
        f"| `mtl` (reference baseline) | {mtl_report['chrf_pp']:.2f} | {mtl_rate} | "
        f"{mtl_d['hanja_paren_leak_count']}/{mtl_d['hanja_source_count']} | "
        f"{mtl_d['literal_sfx_count']} | {mtl_d['dangling_conjunction_count']} | "
        f"{mtl_d['untranslated_cjk_count']} | n/a | n/a | n/a |"
    )

    for r in results:
        sr = r["stress_report"]
        g = sr["glossary"]
        d = sr["detectors"]
        g_str = (
            f"{g['matched_hits']}/{g['total_hits']} ({g['adherence_rate'] * 100:.1f}%)"
            if g["adherence_rate"] is not None
            else "n/a"
        )
        chrf_str = f"{sr['chrf_pp']:.2f}" if sr["chrf_pp"] is not None else "n/a"
        opus_str = f"{r['opus_chrf_pp']:.2f}" if r["opus_chrf_pp"] is not None else "n/a"
        lines.append(
            f"| `{r['model_id']}` | {chrf_str} | {g_str} | "
            f"{d['hanja_paren_leak_count']}/{d['hanja_source_count']} | "
            f"{d['literal_sfx_count']} | {d['dangling_conjunction_count']} | "
            f"{d['untranslated_cjk_count']} | {opus_str} | {r['decode_tok_per_s']:.1f} | {r['wall_seconds']:.1f} |"
        )

    all_tags = sorted({t["tag"] for t in mtl_report["by_tag"]})
    if all_tags:
        model_headers = " | ".join(f"`{r['model_id']}`" for r in results)
        seps = " | ".join("---" for _ in results)
        lines.extend(
            [
                "",
                "## Stress chrF++ by Error Tag",
                "",
                f"| Error Tag | Segments | `mtl` | {model_headers} |",
                f"| --- | --- | --- | {seps} |",
            ]
        )
        mtl_tags = {t["tag"]: t for t in mtl_report["by_tag"]}
        model_tag_maps = [{t["tag"]: t for t in r["stress_report"]["by_tag"]} for r in results]
        for tag in all_tags:
            cnt = mtl_tags[tag]["count"]
            mtl_val = f"{mtl_tags[tag]['chrf_pp']:.2f}" if mtl_tags[tag]["chrf_pp"] is not None else "n/a"
            vals = []
            for m in model_tag_maps:
                entry = m.get(tag)
                vals.append(f"{entry['chrf_pp']:.2f}" if entry and entry["chrf_pp"] is not None else "n/a")
            lines.append(f"| `{tag}` | {cnt} | {mtl_val} | {' | '.join(vals)} |")

    lines.extend(["", "## Qualitative Spotlight", ""])
    for row in spotlight_rows:
        lines.append(f"### Segment {row['index']}")
        lines.append("")
        lines.append(f"- **Raw:** {row['raw']}")
        lines.append(f"- **MTL:** {row['mtl']}")
        lines.append(f"- **Human:** {row['human']}")
        for model_id, text in row["candidates"].items():
            lines.append(f"- **`{model_id}`:** {text}")
        lines.append("")

    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Qwen3 baseline sweep on Colab T4.")
    parser.add_argument(
        "--models",
        default=",".join(DEFAULT_MODELS),
        help="Comma-separated Hugging Face model IDs.",
    )
    parser.add_argument("--opus-samples", type=int, default=50)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--repetition-penalty", type=float, default=1.0)
    parser.add_argument("--private-eval", default=None, help="Optional private chapter JSONL path.")
    parser.add_argument("--output-prefix", default="qwen3_t4_baseline")
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Directory to save <output-prefix>.md and .json.",
    )
    args, _unknown = parser.parse_known_args(argv)

    repo_root = _bootstrap_environment()

    import torch
    import transformers
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    from webnovel_tl import (
        TranslateConfig,
        corpus_chrf,
        dump_jsonl,
        evaluate_document,
        load_jsonl,
        translate_document,
        translate_paragraphs,
    )

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for the 4-bit baseline sweep")

    use_bf16 = torch.cuda.get_device_capability(0)[0] >= 8
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16
    env_info = {
        "gpu_name": torch.cuda.get_device_name(0),
        "cuda_version": torch.version.cuda,
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "compute_dtype": str(compute_dtype),
        "repetition_penalty": args.repetition_penalty,
    }
    print(f"[env] {json.dumps(env_info)}", flush=True)

    stress_path = repo_root / "benchmarks" / "ko_webnovel_stress.jsonl"
    stress_doc = load_jsonl(stress_path.read_text(encoding="utf-8"))
    mtl_report = evaluate_document(stress_doc, track="mtl").to_dict()

    private_doc = (
        load_jsonl(Path(args.private_eval).read_text(encoding="utf-8-sig"))
        if args.private_eval
        else None
    )

    print(f"[data] Loading Helsinki-NLP/opus-100 en-ko test[:{args.opus_samples}]...", flush=True)
    opus_ds = load_dataset("Helsinki-NLP/opus-100", "en-ko", split=f"test[:{args.opus_samples}]")
    opus_ko = [row["translation"]["ko"] for row in opus_ds]
    opus_en = [row["translation"]["en"] for row in opus_ds]

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=True,
    )

    class _QwenChatBackend:
        def __init__(
            self,
            model: Any,
            tokenizer: Any,
            max_new_tokens: int,
            repetition_penalty: float = 1.0,
        ) -> None:
            self.model = model
            self.tokenizer = tokenizer
            self.max_new_tokens = max_new_tokens
            self.repetition_penalty = repetition_penalty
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
                    repetition_penalty=self.repetition_penalty,
                    pad_token_id=pad_id,
                )
            elapsed = time.perf_counter() - t0
            new_tokens = out_ids[0][inputs["input_ids"].shape[1] :]
            self.generated_tokens += int(new_tokens.shape[0])
            self.generation_seconds += elapsed
            return self.tokenizer.decode(new_tokens, skip_special_tokens=True)

    model_ids = [m.strip() for m in args.models.split(",") if m.strip()]
    results: list[dict[str, Any]] = []
    spotlight_by_model: dict[str, dict[int, str]] = {}
    private_summaries: list[dict[str, Any]] = []

    out_dir = (
        Path(args.output_dir)
        if args.output_dir
        else (Path("/content") if Path("/content").is_dir() else repo_root / "benchmarks" / "results")
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    for model_id in model_ids:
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

        backend = _QwenChatBackend(
            model,
            tokenizer,
            max_new_tokens=args.max_new_tokens,
            repetition_penalty=args.repetition_penalty,
        )

        print(f"[bench] Running stress suite on {model_id}...", flush=True)
        stress_cfg = TranslateConfig(
            max_chunk_chars=1200,
            max_chunk_paragraphs=6,
            rolling_tail_paragraphs=3,
            source_lang=stress_doc.source_lang,
            genre=stress_doc.genre,
        )
        scored_doc, stress_tl = translate_document(stress_doc, backend, config=stress_cfg)
        stress_report = evaluate_document(scored_doc, track="candidate").to_dict()
        spotlight_by_model[model_id] = {
            idx: scored_doc.segments[idx].candidate or "" for idx in SPOTLIGHT_INDICES
        }

        print(f"[bench] Running OPUS-100 ({len(opus_ko)} sents) on {model_id}...", flush=True)
        opus_cfg = TranslateConfig(
            max_chunk_chars=900,
            max_chunk_paragraphs=8,
            rolling_tail_paragraphs=0,
            source_lang=stress_doc.source_lang,
        )
        opus_tl = translate_paragraphs(opus_ko, backend, config=opus_cfg)
        opus_chrf = corpus_chrf(opus_tl.translations, opus_en)

        wall_seconds = time.perf_counter() - t_start
        tok_per_s = (
            backend.generated_tokens / backend.generation_seconds
            if backend.generation_seconds > 0
            else 0.0
        )

        entry = {
            "model_id": model_id,
            "wall_seconds": round(wall_seconds, 2),
            "generated_tokens": backend.generated_tokens,
            "generation_seconds": round(backend.generation_seconds, 2),
            "decode_tok_per_s": round(tok_per_s, 2),
            "stress_report": stress_report,
            "stress_warnings": list(stress_tl.warnings),
            "opus_chrf_pp": round(opus_chrf, 2),
            "opus_warnings": list(opus_tl.warnings),
        }
        results.append(entry)
        print(
            f"[done] {model_id}: stress_chrF++={stress_report['chrf_pp']}, "
            f"glossary={stress_report['glossary']['matched_hits']}/{stress_report['glossary']['total_hits']}, "
            f"opus_chrF++={entry['opus_chrf_pp']}, tok/s={entry['decode_tok_per_s']}",
            flush=True,
        )

        if private_doc is not None:
            print(f"[bench] Running private eval {private_doc.case_id} on {model_id}...", flush=True)
            priv_cfg = TranslateConfig(
                max_chunk_chars=1200,
                max_chunk_paragraphs=8,
                rolling_tail_paragraphs=3,
                source_lang=private_doc.source_lang,
                genre=private_doc.genre,
            )
            scored_priv, priv_tl = translate_document(private_doc, backend, config=priv_cfg)
            priv_report = evaluate_document(scored_priv, track="candidate").to_dict()
            if len(model_ids) == 1:
                priv_name = f"{args.output_prefix}_private_candidate.jsonl"
            else:
                slug = re.sub(r"[^a-zA-Z0-9]+", "_", model_id).strip("_").lower() or "model"
                priv_name = f"{args.output_prefix}_{slug}_private_candidate.jsonl"
            (out_dir / priv_name).write_text(dump_jsonl(scored_priv), encoding="utf-8")
            private_summaries.append(
                {
                    "model_id": model_id,
                    "repetition_penalty": args.repetition_penalty,
                    "private_candidate_file": priv_name,
                    "private_report": priv_report,
                    "private_warnings": list(priv_tl.warnings),
                }
            )
            print(
                f"[done:private] {model_id}: chrF++={priv_report['chrf_pp']}, "
                f"glossary={priv_report['glossary']['matched_hits']}/{priv_report['glossary']['total_hits']}",
                flush=True,
            )

        del backend, model, tokenizer
        gc.collect()
        torch.cuda.empty_cache()

    spotlight_rows = []
    for idx in SPOTLIGHT_INDICES:
        seg = stress_doc.segments[idx]
        spotlight_rows.append(
            {
                "index": idx,
                "raw": seg.raw,
                "mtl": seg.mtl,
                "human": seg.human,
                "candidates": {m: spotlight_by_model[m][idx] for m in model_ids},
            }
        )

    markdown = _render_sweep_markdown(
        env_info=env_info,
        mtl_report=mtl_report,
        results=results,
        spotlight_rows=spotlight_rows,
        opus_samples=len(opus_ko),
    )
    payload = {
        "env": env_info,
        "opus_samples": len(opus_ko),
        "mtl_report": mtl_report,
        "models": results,
        "spotlight": spotlight_rows,
    }

    md_path = out_dir / f"{args.output_prefix}.md"
    json_path = out_dir / f"{args.output_prefix}.json"
    md_path.write_text(markdown, encoding="utf-8")
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    if private_summaries:
        priv_summary_path = out_dir / f"{args.output_prefix}_private_summary.json"
        priv_summary_path.write_text(
            json.dumps({"env": env_info, "models": private_summaries}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    print(f"[saved] Wrote {md_path} and {json_path}", flush=True)

    print("\n" + markdown, flush=True)
    print("===SWEEP_JSON_START===", flush=True)
    print(json.dumps(payload, ensure_ascii=False, indent=2), flush=True)
    print("===SWEEP_JSON_END===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
