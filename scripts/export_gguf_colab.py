#!/usr/bin/env python3
"""Merge a QLoRA/DPO PEFT adapter into Qwen3-8B and export Q4_K_M GGUF + Ollama Modelfile."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path


def render_ollama_modelfile(
    gguf_filename: str,
    *,
    thinking_mode: bool = True,
    num_ctx: int = 8192,
) -> str:
    """Render an Ollama Modelfile tuned for 8 GB GPUs in thinking or non-thinking mode."""
    if not gguf_filename.strip():
        raise ValueError("gguf_filename must be non-empty")
    if num_ctx < 512:
        raise ValueError(f"num_ctx must be >= 512, got {num_ctx}")

    temp = 0.6 if thinking_mode else 0.2
    top_p = 0.95 if thinking_mode else 0.9
    top_k = 20 if thinking_mode else 40
    mode_note = "Thinking-Native (concise <think>)" if thinking_mode else "Non-Thinking (fast greedy)"
    return (
        f"# Webnovel-TL {mode_note} Ollama Modelfile (8 GB GPU target)\n"
        f"FROM ./{gguf_filename.strip()}\n"
        f"PARAMETER num_ctx {num_ctx}\n"
        f"PARAMETER temperature {temp}\n"
        f"PARAMETER top_p {top_p}\n"
        f"PARAMETER top_k {top_k}\n"
        "PARAMETER repeat_penalty 1.08\n"
    )


def render_local_8gb_readme(
    gguf_filename: str,
    *,
    model_name: str = "webnovel-qwen3-8b",
    thinking_mode: bool = True,
) -> str:
    """Render reproducible local 8 GB GPU instructions for llama.cpp and Ollama."""
    think_flags = " --thinking --concise-thinking --temperature 0.6 --top-p 0.95 --max-tokens 2048" if thinking_mode else " --temperature 0.2 --max-tokens 1536"
    return (
        f"# Running `{model_name}` Locally on an 8 GB GPU (`{gguf_filename}`)\n\n"
        "## Option A: Ollama (`http://localhost:11434/v1`)\n"
        "```bash\n"
        f"ollama create {model_name} -f Modelfile\n"
        "webnovel-tl translate-book ./chapters -o ./translated_chapters \\\n"
        "  --base-url http://localhost:11434/v1 \\\n"
        f"  --model {model_name} \\\n"
        f"  --glossary ./glossary.json --resume{think_flags}\n"
        "```\n\n"
        "## Option B: `llama.cpp` Server (`http://localhost:8080/v1`)\n"
        "```bash\n"
        f"llama-server -m ./{gguf_filename} -ngl 99 -c 8192 --port 8080\n"
        "webnovel-tl translate-book ./chapters -o ./translated_chapters \\\n"
        "  --base-url http://localhost:8080/v1 \\\n"
        f"  --model {model_name} \\\n"
        f"  --glossary ./glossary.json --resume{think_flags}\n"
        "```\n"
    )


def _resolve_adapter_dir(adapter_path: Path, work_dir: Path) -> Path:
    if adapter_path.is_dir():
        return adapter_path
    if adapter_path.is_file() and adapter_path.suffix.lower() == ".zip":
        extracted = work_dir / "extracted_adapter"
        extracted.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(adapter_path, "r") as zf:
            zf.extractall(extracted)
        return extracted
    raise FileNotFoundError(f"Adapter path not found or unsupported: {adapter_path}")


def _ensure_llama_cpp(llama_dir: Path) -> None:
    if not llama_dir.is_dir():
        subprocess.check_call(
            ["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp.git", str(llama_dir)]
        )
    quant_bin = llama_dir / "build" / "bin" / "llama-quantize"
    if not quant_bin.is_file():
        subprocess.check_call(
            ["cmake", "-B", str(llama_dir / "build"), str(llama_dir), "-DGGML_CUDA=OFF"]
        )
        subprocess.check_call(
            ["cmake", "--build", str(llama_dir / "build"), "--target", "llama-quantize", "-j", "4"]
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Merge PEFT adapter and export Q4_K_M GGUF for 8 GB GPUs.")
    parser.add_argument("--base-model", default="Qwen/Qwen3-8B")
    parser.add_argument("--adapter", required=True, help="Path to adapter directory or qlora_adapter.zip.")
    parser.add_argument("--output-dir", default="/content/gguf_export")
    parser.add_argument("--model-name", default="webnovel-qwen3-8b")
    parser.add_argument("--quant", default="Q4_K_M")
    parser.add_argument("--thinking-mode", choices=["off", "on"], default="on")
    parser.add_argument("--llama-cpp-dir", default="/content/llama.cpp")
    args = parser.parse_args(argv)

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    merged_dir = out_dir / "merged_hf"
    adapter_dir = _resolve_adapter_dir(Path(args.adapter), out_dir)

    print(f"[export] Loading base model {args.base_model} in fp16/bf16 for lossless merge...", flush=True)
    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    base_model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=dtype,
        device_map="auto" if torch.cuda.is_available() else "cpu",
    )
    peft_model = PeftModel.from_pretrained(base_model, str(adapter_dir))
    merged = peft_model.merge_and_unload()
    merged.save_pretrained(str(merged_dir))
    tokenizer.save_pretrained(str(merged_dir))

    llama_dir = Path(args.llama_cpp_dir)
    _ensure_llama_cpp(llama_dir)

    f16_gguf = out_dir / f"{args.model_name}-f16.gguf"
    quant_gguf = out_dir / f"{args.model_name}-{args.quant}.gguf"
    print(f"[export] Converting HF -> {f16_gguf}...", flush=True)
    subprocess.check_call(
        [
            sys.executable,
            str(llama_dir / "convert_hf_to_gguf.py"),
            str(merged_dir),
            "--outfile",
            str(f16_gguf),
            "--outtype",
            "f16",
        ]
    )

    quant_bin = llama_dir / "build" / "bin" / "llama-quantize"
    print(f"[export] Quantizing {f16_gguf.name} -> {quant_gguf.name} ({args.quant})...", flush=True)
    subprocess.check_call([str(quant_bin), str(f16_gguf), str(quant_gguf), args.quant])
    f16_gguf.unlink(missing_ok=True)
    shutil.rmtree(merged_dir, ignore_errors=True)

    thinking_on = args.thinking_mode == "on"
    (out_dir / "Modelfile").write_text(
        render_ollama_modelfile(quant_gguf.name, thinking_mode=thinking_on),
        encoding="utf-8",
    )
    (out_dir / "README_LOCAL_8GB.md").write_text(
        render_local_8gb_readme(quant_gguf.name, model_name=args.model_name, thinking_mode=thinking_on),
        encoding="utf-8",
    )
    print(f"[export] Ready: {quant_gguf} ({quant_gguf.stat().st_size / 1e9:.2f} GB)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
