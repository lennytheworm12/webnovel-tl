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
    _build_thinking_close_ids,
    _choose_inference_plan,
    _estimate_model_params_billions,
    _format_eos_token_ids,
    _group_indices_by_length,
    _is_cuda_oom,
    _left_pad_sequences,
    _load_4bit_model,
    _load_inference_model,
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
    parser.add_argument(
        "--rep-penalty-scope",
        choices=["all", "generated"],
        default="all",
        help="Apply repetition penalty to all tokens (HF default) or generated completion tokens only.",
    )
    parser.add_argument(
        "--lookahead-paragraphs",
        type=int,
        default=0,
        help="Optional number of read-only upcoming source paragraphs for bidirectional pronoun disambiguation.",
    )
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument("--concise-thinking", action="store_true")
    parser.add_argument("--think-budget-tokens", type=int, default=0)
    parser.add_argument("--enable-refine", action="store_true")
    parser.add_argument("--repair-on-issues", action="store_true")
    parser.add_argument("--isolate-boundary-swaps", action="store_true")
    parser.add_argument("--refine-thinking", action="store_true")
    parser.add_argument("--refine-think-budget-tokens", type=int, default=0)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--revision", default=None)
    parser.add_argument(
        "--precision",
        choices=["auto", "bf16", "fp16", "4bit"],
        default="auto",
        help="Inference weight precision ('auto' uses bf16/fp16 + merged LoRA when GPU VRAM fits, else 4-bit NF4).",
    )
    parser.add_argument(
        "--merge-adapter",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Merge PEFT LoRA weights into bf16/fp16 base weights for faster inference (ignored in 4-bit mode).",
    )
    parser.add_argument(
        "--eval-batch-size",
        type=int,
        default=0,
        help="Max chunks per batch for independent (rolling_tail=0) suites (0 = auto from GPU VRAM).",
    )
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
    from transformers import AutoTokenizer, LogitsProcessor, LogitsProcessorList

    from webnovel_tl import TranslateConfig, dump_jsonl, load_jsonl, translate_document

    class _GeneratedOnlyRepetitionPenalty(LogitsProcessor):
        """Apply repetition penalty strictly to generated tokens (idx >= prompt_len), sparing prompt glossary/tail."""

        def __init__(self, penalty: float, prompt_len: int) -> None:
            if penalty <= 0.0:
                raise ValueError(f"penalty must be > 0, got {penalty}")
            self.penalty = float(penalty)
            self.prompt_len = max(0, int(prompt_len))

        def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
            if self.penalty == 1.0 or input_ids.shape[1] <= self.prompt_len:
                return scores
            gen_ids = input_ids[:, self.prompt_len :]
            score = torch.gather(scores, 1, gen_ids)
            score = torch.where(score < 0, score * self.penalty, score / self.penalty)
            return scores.scatter(1, gen_ids, score)

    def _build_rep_penalty_kwargs(prompt_len: int) -> dict[str, Any]:
        if args.repetition_penalty == 1.0:
            return {"repetition_penalty": 1.0}
        if args.rep_penalty_scope == "generated":
            return {
                "repetition_penalty": 1.0,
                "logits_processor": LogitsProcessorList(
                    [_GeneratedOnlyRepetitionPenalty(args.repetition_penalty, prompt_len)]
                ),
            }
        return {"repetition_penalty": args.repetition_penalty}

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")

    props = torch.cuda.get_device_properties(0)
    total_vram_gb = props.total_memory / (1024 ** 3)
    cc_major = torch.cuda.get_device_capability(0)[0]
    plan = _choose_inference_plan(
        total_vram_gb=total_vram_gb,
        est_params_b=_estimate_model_params_billions(args.model),
        has_adapter=bool(args.adapter),
        precision=args.precision,
        merge_adapter=args.merge_adapter,
        num_rollouts=1,
        max_prompt_batch_size=args.eval_batch_size,
        max_seq_len=max(2560, args.max_new_tokens + 1536),
        compute_capability_major=cc_major,
    )
    hf_token = _resolve_hf_token()
    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        revision=args.revision,
        token=hf_token,
        trust_remote_code=args.trust_remote_code,
    )
    model = _load_inference_model(
        args.model,
        plan=plan,
        adapter=args.adapter,
        revision=args.revision,
        hf_token=hf_token,
        trust_remote_code=args.trust_remote_code,
    )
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
        f"[env] gpu={torch.cuda.get_device_name(0)} ({total_vram_gb:.1f}GB), "
        f"precision={plan.precision}, merge_adapter={plan.merge_adapter}, "
        f"eval_batch_size={plan.prompt_batch_size}, transformers={transformers.__version__}, "
        f"model={args.model}, rep_penalty={args.repetition_penalty}, "
        f"eos_id={eos_id}, gen_eos={gen_eos}, think_end_id={think_end_id}",
        flush=True,
    )
    phase1_eos = _format_eos_token_ids(eos_ids, think_end_id)

    class _HFChatBackend:
        def __init__(
            self,
            *,
            enable_thinking: bool,
            think_budget_tokens: int,
            eval_batch_size: int = 1,
        ) -> None:
            self.enable_thinking = enable_thinking
            self.think_budget_tokens = think_budget_tokens
            self.eval_batch_size = max(1, int(eval_batch_size))
            self.chunk_stats: list[dict[str, Any]] = []

        def reset_stats(self) -> list[dict[str, Any]]:
            prev = list(self.chunk_stats)
            self.chunk_stats.clear()
            return prev

        def _format_prompt_text(self, system_prompt: str, user_prompt: str) -> str:
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]
            try:
                return tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=self.enable_thinking,
                )
            except TypeError:
                return tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )

        def complete_batch(self, prompts: list[tuple[str, str]]) -> list[str]:
            if self.enable_thinking or self.eval_batch_size <= 1 or len(prompts) <= 1:
                return [self.complete(sys_p, usr_p) for sys_p, usr_p in prompts]

            encoded: list[list[int]] = []
            for sys_p, usr_p in prompts:
                prompt_text = self._format_prompt_text(sys_p, usr_p)
                ids = tokenizer(
                    prompt_text,
                    add_special_tokens=_should_add_special_tokens(
                        prompt_text, tokenizer.bos_token
                    ),
                )["input_ids"]
                encoded.append(list(ids))

            outputs: list[str] = [""] * len(prompts)
            pending = [i for grp in _group_indices_by_length([len(s) for s in encoded], 1) for i in grp]
            cur_bs = self.eval_batch_size
            pos = 0
            while pos < len(pending):
                batch_indices = pending[pos : pos + cur_bs]
                batch_seqs = [encoded[idx] for idx in batch_indices]
                padded_ids, attn_masks = _left_pad_sequences(batch_seqs, pad_id)
                batch_inputs = {
                    "input_ids": torch.tensor(padded_ids, device=model.device, dtype=torch.long),
                    "attention_mask": torch.tensor(attn_masks, device=model.device, dtype=torch.long),
                }
                batch_width = batch_inputs["input_ids"].shape[1]
                gen_kwargs: dict[str, Any] = {
                    "max_new_tokens": args.max_new_tokens,
                    "pad_token_id": pad_id,
                    "do_sample": False,
                    **_build_rep_penalty_kwargs(batch_width),
                }
                if eos_stop is not None:
                    gen_kwargs["eos_token_id"] = eos_stop
                try:
                    with torch.no_grad():
                        out_ids = model.generate(**batch_inputs, **gen_kwargs)
                except RuntimeError as exc:
                    if not _is_cuda_oom(exc) or cur_bs <= 1:
                        raise
                    torch.cuda.empty_cache()
                    cur_bs = max(1, cur_bs // 2)
                    self.eval_batch_size = cur_bs
                    print(
                        f"[eval-oom] Reducing eval_batch_size -> {cur_bs} and retrying...",
                        flush=True,
                    )
                    continue

                for row_i, orig_idx in enumerate(batch_indices):
                    outputs[orig_idx] = tokenizer.decode(
                        out_ids[row_i][batch_width:], skip_special_tokens=True
                    )
                pos += len(batch_indices)
            return outputs

        def complete(self, system_prompt: str, user_prompt: str) -> str:
            prompt_text = self._format_prompt_text(system_prompt, user_prompt)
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
                    "pad_token_id": pad_id,
                    **_build_rep_penalty_kwargs(prompt_len),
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
                    close_ids = _build_thinking_close_ids(tokenizer, think_end_id)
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
                "pad_token_id": pad_id,
                **_build_rep_penalty_kwargs(prompt_len),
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
        eval_batch_size=plan.prompt_batch_size,
    )
    refine_backend = (
        _HFChatBackend(
            enable_thinking=bool(args.refine_thinking),
            think_budget_tokens=args.refine_think_budget_tokens,
            eval_batch_size=plan.prompt_batch_size,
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
            repair_on_issues=bool(args.repair_on_issues),
            isolate_boundary_swaps=bool(args.isolate_boundary_swaps),
            lookahead_paragraphs=max(0, int(args.lookahead_paragraphs)),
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
            f"  -> wrote {out_path.name} in {time.perf_counter() - t0:.1f}s "
            f"(warnings={len(tl_res.warnings)}, repaired_chunks={tl_res.repaired_chunks}, "
            f"isolated_swap_lines={tl_res.isolated_swap_lines})",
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
            repair_on_issues=bool(args.repair_on_issues),
            isolate_boundary_swaps=bool(args.isolate_boundary_swaps),
            lookahead_paragraphs=max(0, int(args.lookahead_paragraphs)),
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
            f"  -> wrote {out_path.name} in {time.perf_counter() - t0:.1f}s "
            f"(warnings={len(tl_res.warnings)}, repaired_chunks={tl_res.repaired_chunks}, "
            f"isolated_swap_lines={tl_res.isolated_swap_lines})",
            flush=True,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
