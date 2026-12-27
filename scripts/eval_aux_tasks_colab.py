#!/usr/bin/env python3
"""Colab GPU batched evaluator for Verifiable Korean Capability Auxiliary Tasks (Option 3 / Phase 1).

Evaluates any base model or merged LoRA adapter on a frozen `VerifiableAuxItem` JSONL file
in deterministic greedy mode (non-thinking or Gemma-4 native thinking with a capped budget),
saving per-item raw predictions plus the full `score_aux_predictions` report.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _sub in (_REPO_ROOT / "src", _REPO_ROOT / "scripts"):
    if _sub.is_dir() and str(_sub) not in sys.path:
        sys.path.insert(0, str(_sub))

from colab_model_utils import (  # noqa: E402
    _build_thinking_close_ids,
    _choose_inference_plan,
    _estimate_model_params_billions,
    _format_eos_token_ids,
    _group_indices_by_length,
    _is_cuda_oom,
    _left_pad_sequences,
    _load_inference_model,
    _resolve_hf_token,
    _resolve_pad_token_id,
    _resolve_think_end_token_id,
    _should_add_special_tokens,
)
from webnovel_tl.aux_tasks import (  # noqa: E402
    VerifiableAuxItem,
    build_aux_task_messages,
    load_aux_items_jsonl,
    parse_aux_answer,
    score_aux_predictions,
)


def render_aux_prompt_text(
    tokenizer: Any,
    item: VerifiableAuxItem,
    *,
    enable_thinking: bool = False,
) -> str:
    """Render chat-template prompt text for a VerifiableAuxItem."""
    sys_prompt, usr_prompt = build_aux_task_messages(item)
    messages = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": usr_prompt},
    ]
    try:
        return str(
            tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
        )
    except TypeError:
        return str(
            tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        )


def _generate_batch_no_think(
    *,
    model: Any,
    tokenizer: Any,
    prompt_seqs: Sequence[Sequence[int]],
    pad_id: int,
    eos_ids: int | list[int] | None,
    max_new_tokens: int,
    device: Any,
) -> list[str]:
    import torch

    padded, attn_mask = _left_pad_sequences(prompt_seqs, pad_id=pad_id)
    input_ids = torch.tensor(padded, dtype=torch.long, device=device)
    attention_mask = torch.tensor(attn_mask, dtype=torch.long, device=device)
    prompt_len = input_ids.shape[1]

    gen_kwargs: dict[str, Any] = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "max_new_tokens": max_new_tokens,
        "do_sample": False,
        "pad_token_id": pad_id,
    }
    if eos_ids is not None:
        gen_kwargs["eos_token_id"] = eos_ids

    with torch.inference_mode():
        out = model.generate(**gen_kwargs)

    decoded: list[str] = []
    for row in out:
        gen_ids = row[prompt_len:].tolist()
        decoded.append(tokenizer.decode(gen_ids, skip_special_tokens=True).strip())
    return decoded


def _generate_batch_with_thinking(
    *,
    model: Any,
    tokenizer: Any,
    prompt_seqs: Sequence[Sequence[int]],
    pad_id: int,
    eos_ids: int | list[int] | None,
    think_end_id: int | None,
    think_budget: int,
    max_answer_tokens: int,
    device: Any,
) -> tuple[list[str], list[int], list[bool]]:
    import torch

    # Phase 1: capped thinking pass
    padded1, mask1 = _left_pad_sequences(prompt_seqs, pad_id=pad_id)
    in1 = torch.tensor(padded1, dtype=torch.long, device=device)
    am1 = torch.tensor(mask1, dtype=torch.long, device=device)
    p1_len = in1.shape[1]

    stop1 = _format_eos_token_ids(eos_ids, think_end_id)
    gen1_kwargs: dict[str, Any] = {
        "input_ids": in1,
        "attention_mask": am1,
        "max_new_tokens": think_budget,
        "do_sample": False,
        "pad_token_id": pad_id,
    }
    if stop1 is not None:
        gen1_kwargs["eos_token_id"] = stop1

    with torch.inference_mode():
        out1 = model.generate(**gen1_kwargs)

    close_ids = _build_thinking_close_ids(tokenizer, think_end_id=think_end_id)
    phase2_seqs: list[list[int]] = []
    think_lens: list[int] = []
    forced_flags: list[bool] = []

    eos_set = set(eos_ids if isinstance(eos_ids, list) else ([eos_ids] if eos_ids is not None else []))
    for orig_seq, row in zip(prompt_seqs, out1):
        gen1 = row[p1_len:].tolist()
        while gen1 and gen1[-1] == pad_id and pad_id != think_end_id:
            gen1.pop()
        while gen1 and gen1[-1] in eos_set and gen1[-1] != think_end_id:
            gen1.pop()
        if think_end_id is not None and think_end_id in gen1:
            cut = gen1.index(think_end_id)
            reason = gen1[:cut]
            forced = False
        else:
            reason = gen1
            forced = True
        think_lens.append(len(reason))
        forced_flags.append(forced)
        phase2_seqs.append(list(orig_seq) + reason + list(close_ids))

    # Phase 2: short deterministic answer pass after thinking closes
    answers = _generate_batch_no_think(
        model=model,
        tokenizer=tokenizer,
        prompt_seqs=phase2_seqs,
        pad_id=pad_id,
        eos_ids=eos_ids,
        max_new_tokens=max_answer_tokens,
        device=device,
    )
    return answers, think_lens, forced_flags


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate a checkpoint on Verifiable Korean Aux tasks.")
    parser.add_argument("--model", default="google/gemma-4-12B-it")
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--label", default="")
    parser.add_argument("--aux-jsonl", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--thinking-mode", choices=["off", "on"], default="off")
    parser.add_argument("--think-budget", type=int, default=256)
    parser.add_argument("--max-new-tokens", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--precision", choices=["auto", "bf16", "fp16", "4bit"], default="auto")
    parser.add_argument("--merge-adapter", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--trust-remote-code", action="store_true")
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    items = load_aux_items_jsonl(Path(args.aux_jsonl).read_text(encoding="utf-8-sig"))
    if not items:
        raise RuntimeError(f"No verifiable aux items loaded from {args.aux_jsonl}")

    import torch
    from transformers import AutoTokenizer

    hf_token = _resolve_hf_token()
    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        token=hf_token,
        trust_remote_code=args.trust_remote_code,
    )
    total_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    cc_major = torch.cuda.get_device_capability(0)[0]
    plan = _choose_inference_plan(
        total_vram_gb=total_vram_gb,
        est_params_b=_estimate_model_params_billions(args.model),
        has_adapter=bool(args.adapter),
        precision=args.precision,
        merge_adapter=args.merge_adapter,
        num_rollouts=1,
        max_prompt_batch_size=args.batch_size,
        max_seq_len=1536,
        compute_capability_major=cc_major,
    )
    model = _load_inference_model(
        args.model,
        plan=plan,
        adapter=args.adapter,
        hf_token=hf_token,
        trust_remote_code=args.trust_remote_code,
    )
    model.eval()
    device = next(model.parameters()).device

    pad_id = _resolve_pad_token_id(tokenizer, model)
    eos_ids = _format_eos_token_ids(
        getattr(tokenizer, "eos_token_id", None),
        getattr(getattr(model, "generation_config", None), "eos_token_id", None),
    )
    enable_thinking = args.thinking_mode == "on"
    think_end_id = _resolve_think_end_token_id(tokenizer) if enable_thinking else None

    prompt_seqs: list[list[int]] = []
    for it in items:
        txt = render_aux_prompt_text(tokenizer, it, enable_thinking=enable_thinking)
        add_sp = _should_add_special_tokens(txt, getattr(tokenizer, "bos_token", None))
        ids = tokenizer.encode(txt, add_special_tokens=add_sp)
        prompt_seqs.append(list(ids))

    groups = _group_indices_by_length([len(s) for s in prompt_seqs], batch_size=max(1, args.batch_size))
    raw_outputs: dict[str, str] = {}
    think_meta: dict[str, dict[str, Any]] = {}

    for grp in groups:
        sub_batches: list[list[int]] = [list(grp)]
        while sub_batches:
            cur = sub_batches.pop(0)
            seqs = [prompt_seqs[i] for i in cur]
            try:
                if enable_thinking:
                    outs, t_lens, f_flags = _generate_batch_with_thinking(
                        model=model,
                        tokenizer=tokenizer,
                        prompt_seqs=seqs,
                        pad_id=pad_id,
                        eos_ids=eos_ids,
                        think_end_id=think_end_id,
                        think_budget=args.think_budget,
                        max_answer_tokens=args.max_new_tokens,
                        device=device,
                    )
                    for idx, raw, tl, fl in zip(cur, outs, t_lens, f_flags):
                        iid = items[idx].item_id
                        raw_outputs[iid] = raw
                        think_meta[iid] = {"think_tokens": tl, "forced_close": fl}
                else:
                    outs = _generate_batch_no_think(
                        model=model,
                        tokenizer=tokenizer,
                        prompt_seqs=seqs,
                        pad_id=pad_id,
                        eos_ids=eos_ids,
                        max_new_tokens=args.max_new_tokens,
                        device=device,
                    )
                    for idx, raw in zip(cur, outs):
                        raw_outputs[items[idx].item_id] = raw
            except RuntimeError as exc:
                if _is_cuda_oom(exc) and len(cur) > 1:
                    torch.cuda.empty_cache()
                    mid = len(cur) // 2
                    sub_batches.insert(0, cur[mid:])
                    sub_batches.insert(0, cur[:mid])
                    continue
                raise

    report = score_aux_predictions(items, raw_outputs)
    elapsed_s = round(time.perf_counter() - t0, 1)
    payload: dict[str, Any] = {
        "label": args.label or (Path(args.adapter).name if args.adapter else args.model),
        "model": args.model,
        "adapter": args.adapter,
        "thinking_mode": args.thinking_mode,
        "think_budget": args.think_budget if enable_thinking else 0,
        "precision": plan.precision,
        "merged_adapter": plan.merge_adapter,
        "elapsed_s": elapsed_s,
        "summary": report,
        "predictions": raw_outputs,
        "parsed": {it.item_id: parse_aux_answer(raw_outputs.get(it.item_id, ""), it.task_type) for it in items},
    }
    if think_meta:
        payload["thinking_stats"] = {
            "mean_think_tokens": round(
                sum(v["think_tokens"] for v in think_meta.values()) / max(1, len(think_meta)), 1
            ),
            "forced_close_pct": round(
                100.0 * sum(1 for v in think_meta.values() if v["forced_close"]) / max(1, len(think_meta)), 1
            ),
        }

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[eval_aux:{payload['label']}] acc={report['accuracy_pct']:.1f}% "
        f"(unparsed={report['unparsed']}) | by_task="
        + ", ".join(f"{k}={v['accuracy_pct']:.1f}%" for k, v in report["by_task"].items())
        + f" | elapsed={elapsed_s}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
