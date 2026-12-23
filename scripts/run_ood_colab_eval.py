#!/usr/bin/env python3
"""Colab 4-bit NF4 evaluator for all 4 domains of the OOD eval pack."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import re
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

COLAB_REPO_DIR = Path("/content/webnovel-tl")
COLAB_BUNDLE_ZIP = Path("/content/webnovel_tl_bundle.zip")

for _cand_dir in (
    Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd() / "scripts",
    COLAB_REPO_DIR / "scripts",
):
    if (_cand_dir / "colab_model_utils.py").is_file() and str(_cand_dir) not in sys.path:
        sys.path.insert(0, str(_cand_dir))

from colab_model_utils import (  # noqa: E402
    _format_eos_token_ids,
    _load_4bit_model,
    _needs_transformers_install,
    _normalize_token_ids,
    _parse_version_tuple,
    _resolve_hf_token,
    _resolve_pad_token_id,
    _resolve_think_end_token_id,
    _should_add_special_tokens,
)


def _bootstrap_environment() -> Path:
    local_root = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()
    if (local_root / "src" / "webnovel_tl").is_dir():
        repo_root = local_root
    elif COLAB_BUNDLE_ZIP.is_file():
        repo_root = COLAB_REPO_DIR
        repo_root.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(COLAB_BUNDLE_ZIP, "r") as zf:
            zf.extractall(repo_root)
    else:
        raise RuntimeError("Repo source and /content/webnovel_tl_bundle.zip not found")

    for sub in (repo_root / "src", repo_root / "scripts"):
        if str(sub) not in sys.path:
            sys.path.insert(0, str(sub))

    try:
        import webnovel_tl  # noqa: F401
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-e", str(repo_root)])

    installed_tf: str | None
    try:
        installed_tf = importlib.metadata.version("transformers")
    except importlib.metadata.PackageNotFoundError:
        installed_tf = None
    need_ml_install = _needs_transformers_install(installed_tf)

    for pkg in ("peft", "bitsandbytes", "accelerate"):
        try:
            importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            need_ml_install = True

    if need_ml_install:
        subprocess.check_call(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "-q",
                "-U",
                "transformers>=5.27.0",
                "peft",
                "bitsandbytes",
                "accelerate",
            ]
        )

    return repo_root


def _sanitize_slug(model_id: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "_", model_id).strip("_").lower() or "model"


def _log_think_summary(case_id: str, stats: list[dict[str, Any]]) -> None:
    if not stats:
        return
    think_toks = [int(s["think_tok"]) for s in stats]
    mean_t = sum(think_toks) / len(think_toks)
    max_t = max(think_toks)
    forced_n = sum(1 for s in stats if s["forced_close"])
    cap_n = sum(1 for s in stats if s["hit_cap"])
    print(
        f"  [think-summary] {case_id}: mean_think_tok={mean_t:.1f}, max_think_tok={max_t}, "
        f"forced_close_chunks={forced_n}/{len(stats)}, hit_cap_chunks={cap_n}/{len(stats)}",
        flush=True,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Translate OOD pack on Colab GPU with Qwen3 4-bit.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--slug", default=None)
    parser.add_argument("--input-jsonl", default=None)
    parser.add_argument("--output-jsonl", default=None)
    parser.add_argument("--rolling-tail", type=int, default=3)
    parser.add_argument("--max-chunk-paragraphs", type=int, default=8)
    parser.add_argument("--max-chunk-chars", type=int, default=1200)
    parser.add_argument("--pack-dir", default="/content/ood_v1")
    parser.add_argument("--output-dir", default="/content/ood_out")
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--repetition-penalty", type=float, default=1.08)
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument("--concise-thinking", action="store_true")
    parser.add_argument("--think-budget-tokens", type=int, default=0)
    parser.add_argument("--enable-refine", action="store_true")
    parser.add_argument("--refine-thinking", action="store_true")
    parser.add_argument("--refine-think-budget-tokens", type=int, default=0)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--revision", default=None)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cases", default=None, help="Comma-separated filter of manifest case_ids")
    args, _unknown = parser.parse_known_args(argv)

    has_input = bool(args.input_jsonl)
    has_output = bool(args.output_jsonl)
    if has_input != has_output:
        raise ValueError("--input-jsonl and --output-jsonl must be provided together")

    _bootstrap_environment()

    import torch
    import transformers
    from transformers import AutoTokenizer, BitsAndBytesConfig

    from webnovel_tl import TranslateConfig, dump_jsonl, load_jsonl, translate_document

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")

    use_bf16 = torch.cuda.get_device_capability(0)[0] >= 8
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=True,
    )
    hf_token = _resolve_hf_token()
    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        revision=args.revision,
        token=hf_token,
        trust_remote_code=args.trust_remote_code,
    )
    model = _load_4bit_model(
        args.model,
        quantization_config=bnb_config,
        compute_dtype=compute_dtype,
        revision=args.revision,
        hf_token=hf_token,
        trust_remote_code=args.trust_remote_code,
    )
    if args.adapter:
        from peft import PeftModel

        print(f"[adapter] Loading PEFT LoRA adapter from {args.adapter}...", flush=True)
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    any_thinking = bool(args.enable_thinking or (args.enable_refine and args.refine_thinking))
    if any_thinking:
        torch.manual_seed(args.seed)
    else:
        model.generation_config.temperature = None
        model.generation_config.top_p = None
        model.generation_config.top_k = None
    pad_id = _resolve_pad_token_id(tokenizer, model)
    think_end_id: int | None = _resolve_think_end_token_id(tokenizer) if any_thinking else None

    draft_concise = bool(
        args.concise_thinking or (args.enable_thinking and args.think_budget_tokens > 0)
    )
    refine_concise = bool(
        args.enable_refine and args.refine_thinking and args.refine_think_budget_tokens > 0
    )
    eos_id = tokenizer.eos_token_id
    gen_eos = getattr(model.generation_config, "eos_token_id", None)
    eos_ids = _normalize_token_ids(eos_id, gen_eos)
    eos_id_set = set(eos_ids)
    eos_stop = _format_eos_token_ids(eos_ids)
    print(
        f"[env] gpu={torch.cuda.get_device_name(0)}, dtype={compute_dtype}, "
        f"transformers={transformers.__version__}, model={args.model}, "
        f"rep_penalty={args.repetition_penalty}, eos_id={eos_id}, "
        f"gen_eos={gen_eos}, think_end_id={think_end_id}",
        flush=True,
    )
    phase1_eos = _format_eos_token_ids(eos_ids, think_end_id)

    class _HFChatBackend:
        def __init__(self, *, enable_thinking: bool, think_budget_tokens: int) -> None:
            self.enable_thinking = enable_thinking
            self.think_budget_tokens = think_budget_tokens
            self.chunk_stats: list[dict[str, Any]] = []

        def reset_stats(self) -> list[dict[str, Any]]:
            prev = list(self.chunk_stats)
            self.chunk_stats.clear()
            return prev

        def complete(self, system_prompt: str, user_prompt: str) -> str:
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]
            try:
                prompt_text = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=self.enable_thinking,
                )
            except TypeError:
                prompt_text = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            inputs = tokenizer(
                prompt_text,
                return_tensors="pt",
                add_special_tokens=_should_add_special_tokens(prompt_text, tokenizer.bos_token),
            ).to(model.device)
            prompt_len = inputs["input_ids"].shape[1]
            if self.enable_thinking and self.think_budget_tokens > 0:
                sample_kwargs: dict[str, Any] = {
                    "do_sample": True,
                    "temperature": args.temperature,
                    "top_p": args.top_p,
                    "top_k": args.top_k,
                    "repetition_penalty": args.repetition_penalty,
                    "pad_token_id": pad_id,
                }
                with torch.no_grad():
                    out1 = model.generate(
                        **inputs,
                        max_new_tokens=self.think_budget_tokens,
                        eos_token_id=phase1_eos,
                        **sample_kwargs,
                    )
                think_ids = out1[0][prompt_len:].tolist()
                if think_end_id is not None and think_end_id in think_ids:
                    forced_close = False
                    cut = think_ids.index(think_end_id) + 1
                    think_ids = think_ids[:cut]
                    prefix_ids = out1[0][: prompt_len + cut]
                else:
                    forced_close = True
                    while think_ids and think_ids[-1] in eos_id_set and think_ids[-1] != think_end_id:
                        think_ids.pop()
                    close_ids = (
                        ([think_end_id] if think_end_id is not None else [])
                        + tokenizer.encode(
                            "\n\n" if think_end_id is not None else "\n</think>\n\n",
                            add_special_tokens=False,
                        )
                    )
                    prefix_ids = torch.cat(
                        [
                            inputs["input_ids"][0],
                            torch.tensor(
                                think_ids + close_ids,
                                device=model.device,
                                dtype=inputs["input_ids"].dtype,
                            ),
                        ]
                    )
                ans_inputs = {
                    "input_ids": prefix_ids.unsqueeze(0),
                    "attention_mask": torch.ones_like(prefix_ids).unsqueeze(0),
                }
                with torch.no_grad():
                    out2 = model.generate(
                        **ans_inputs,
                        max_new_tokens=args.max_new_tokens,
                        eos_token_id=eos_stop,
                        **sample_kwargs,
                    )
                ans_ids = out2[0][prefix_ids.shape[0] :].tolist()
                hit_cap = len(ans_ids) >= args.max_new_tokens
                self.chunk_stats.append(
                    {
                        "think_tok": len(think_ids),
                        "forced_close": forced_close,
                        "hit_cap": hit_cap,
                    }
                )
                print(
                    f"[think] think_tok={len(think_ids)} forced_close={forced_close} "
                    f"ans_tok={len(ans_ids)} total={len(think_ids) + len(ans_ids)} "
                    f"hit_cap={hit_cap}",
                    flush=True,
                )
                return tokenizer.decode(ans_ids, skip_special_tokens=True)

            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": args.max_new_tokens,
                "repetition_penalty": args.repetition_penalty,
                "pad_token_id": pad_id,
            }
            if self.enable_thinking:
                gen_kwargs.update(
                    {
                        "do_sample": True,
                        "temperature": args.temperature,
                        "top_p": args.top_p,
                        "top_k": args.top_k,
                    }
                )
            else:
                gen_kwargs["do_sample"] = False
            with torch.no_grad():
                out_ids = model.generate(**inputs, **gen_kwargs)
            new_tokens = out_ids[0][prompt_len:]
            if self.enable_thinking:
                output_ids = new_tokens.tolist()
                if think_end_id is not None and think_end_id in output_ids:
                    index = len(output_ids) - output_ids[::-1].index(think_end_id)
                    forced_close = False
                else:
                    index = 0
                    forced_close = True
                hit_cap = len(output_ids) >= args.max_new_tokens
                self.chunk_stats.append(
                    {
                        "think_tok": index,
                        "forced_close": forced_close,
                        "hit_cap": hit_cap,
                    }
                )
                print(
                    f"[think] think_tok={index} ans_tok={len(output_ids) - index} "
                    f"total={len(output_ids)} hit_cap={hit_cap}",
                    flush=True,
                )
                return tokenizer.decode(output_ids[index:], skip_special_tokens=True)
            return tokenizer.decode(new_tokens, skip_special_tokens=True)

    backend = _HFChatBackend(
        enable_thinking=bool(args.enable_thinking),
        think_budget_tokens=args.think_budget_tokens,
    )
    refine_backend = (
        _HFChatBackend(
            enable_thinking=bool(args.refine_thinking),
            think_budget_tokens=args.refine_think_budget_tokens,
        )
        if args.enable_refine
        else None
    )
    if has_input and has_output:
        doc = load_jsonl(Path(args.input_jsonl).read_text(encoding="utf-8-sig"))
        print(
            f"[translate] {doc.case_id} ({len(doc.segments)} segs, tail={args.rolling_tail}, "
            f"chunk={args.max_chunk_paragraphs}, refine={args.enable_refine}) via {args.model}...",
            flush=True,
        )
        t0 = time.perf_counter()
        cfg = TranslateConfig(
            max_chunk_chars=args.max_chunk_chars,
            max_chunk_paragraphs=args.max_chunk_paragraphs,
            rolling_tail_paragraphs=args.rolling_tail,
            source_lang=doc.source_lang,
            genre=doc.genre,
            concise_thinking_hint=draft_concise,
            enable_refine=bool(args.enable_refine),
            refine_concise_thinking_hint=refine_concise,
        )
        backend.reset_stats()
        if refine_backend is not None:
            refine_backend.reset_stats()
        scored, tl_res = translate_document(doc, backend, config=cfg, refine_backend=refine_backend)
        case_think_stats = backend.reset_stats()
        refine_think_stats = refine_backend.reset_stats() if refine_backend is not None else []
        out_path = Path(args.output_jsonl)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(dump_jsonl(scored), encoding="utf-8")
        _log_think_summary(f"{doc.case_id} [draft]", case_think_stats)
        _log_think_summary(f"{doc.case_id} [refine]", refine_think_stats)
        print(
            f"  -> wrote {out_path.name} in {time.perf_counter() - t0:.1f}s (warnings={len(tl_res.warnings)})",
            flush=True,
        )
        return 0

    pack_dir = Path(args.pack_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((pack_dir / "manifest.json").read_text(encoding="utf-8"))
    cases = manifest["cases"]
    if args.cases:
        wanted = [c.strip() for c in args.cases.split(",") if c.strip()]
        available = {c["case_id"] for c in cases}
        missing = [c for c in wanted if c not in available]
        if missing:
            raise ValueError(f"--cases requested unknown case_id(s): {missing} (available={sorted(available)})")
        wanted_set = set(wanted)
        cases = [c for c in cases if c["case_id"] in wanted_set]
    slug = args.slug.strip() if args.slug and args.slug.strip() else _sanitize_slug(args.model)

    for case in cases:
        case_id = case["case_id"]
        rolling_tail = int(case.get("rolling_tail_paragraphs", 3))
        doc = load_jsonl((pack_dir / case["file"]).read_text(encoding="utf-8-sig"))
        print(
            f"[translate] {case_id} ({len(doc.segments)} segs, tail={rolling_tail}, "
            f"chunk={args.max_chunk_paragraphs}, refine={args.enable_refine}) via {args.model}...",
            flush=True,
        )
        t0 = time.perf_counter()
        cfg = TranslateConfig(
            max_chunk_chars=args.max_chunk_chars,
            max_chunk_paragraphs=args.max_chunk_paragraphs,
            rolling_tail_paragraphs=rolling_tail,
            source_lang=doc.source_lang,
            genre=doc.genre,
            concise_thinking_hint=draft_concise,
            enable_refine=bool(args.enable_refine),
            refine_concise_thinking_hint=refine_concise,
        )
        backend.reset_stats()
        if refine_backend is not None:
            refine_backend.reset_stats()
        scored, tl_res = translate_document(doc, backend, config=cfg, refine_backend=refine_backend)
        case_think_stats = backend.reset_stats()
        refine_think_stats = refine_backend.reset_stats() if refine_backend is not None else []
        out_path = out_dir / f"{case_id}_{slug}.jsonl"
        out_path.write_text(dump_jsonl(scored), encoding="utf-8")
        _log_think_summary(f"{case_id} [draft]", case_think_stats)
        _log_think_summary(f"{case_id} [refine]", refine_think_stats)
        print(
            f"  -> wrote {out_path.name} in {time.perf_counter() - t0:.1f}s (warnings={len(tl_res.warnings)})",
            flush=True,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
