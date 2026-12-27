#!/usr/bin/env python3
"""Colab GPU batched evaluator for Suite B: 4-Variant Minimal-Pair Contrastive Translation Consistency.

Expands every `ContrastiveQuad` into its 4 counterbalanced A/B probes, runs deterministic greedy
decoding (thinking=off, max_new_tokens=8), and computes 4/4 consistency, probe accuracy,
position bias, English-fluency preference bias, and per-transformation breakdowns.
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
    _choose_inference_plan,
    _estimate_model_params_billions,
    _format_eos_token_ids,
    _group_indices_by_length,
    _is_cuda_oom,
    _left_pad_sequences,
    _load_inference_model,
    _resolve_hf_token,
    _resolve_pad_token_id,
    _should_add_special_tokens,
)
from webnovel_tl.contrastive_eval import (  # noqa: E402
    ContrastiveProbe,
    build_contrastive_probe_messages,
    expand_all_quads_to_probes,
    load_contrastive_quads_jsonl,
    parse_ab_answer,
    score_contrastive_quads,
)


def render_contrastive_prompt_text(tokenizer: Any, probe: ContrastiveProbe) -> str:
    sys_p, usr_p = build_contrastive_probe_messages(probe)
    messages = [
        {"role": "system", "content": sys_p},
        {"role": "user", "content": usr_p},
    ]
    try:
        return str(
            tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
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


def _generate_batch(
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

    return [
        tokenizer.decode(row[prompt_len:].tolist(), skip_special_tokens=True).strip()
        for row in out
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate a checkpoint on Suite B Contrastive Quads.")
    parser.add_argument("--model", default="google/gemma-4-12B-it")
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--label", default="")
    parser.add_argument("--quads-jsonl", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--precision", choices=["auto", "bf16", "fp16", "4bit"], default="auto")
    parser.add_argument("--merge-adapter", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--trust-remote-code", action="store_true")
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    quads = load_contrastive_quads_jsonl(Path(args.quads_jsonl).read_text(encoding="utf-8-sig"))
    probes = expand_all_quads_to_probes(quads)
    if not probes:
        raise RuntimeError(f"No contrastive quads loaded from {args.quads_jsonl}")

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
        max_seq_len=1024,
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

    bos_tok = getattr(tokenizer, "bos_token", None)
    prompt_seqs: list[list[int]] = []
    for pr in probes:
        txt = render_contrastive_prompt_text(tokenizer, pr)
        add_sp = _should_add_special_tokens(txt, bos_tok)
        prompt_seqs.append(list(tokenizer.encode(txt, add_special_tokens=add_sp)))

    groups = _group_indices_by_length([len(s) for s in prompt_seqs], batch_size=max(1, args.batch_size))
    raw_outputs: dict[str, str] = {}

    for grp in groups:
        sub_batches: list[list[int]] = [list(grp)]
        while sub_batches:
            cur = sub_batches.pop(0)
            seqs = [prompt_seqs[i] for i in cur]
            try:
                outs = _generate_batch(
                    model=model,
                    tokenizer=tokenizer,
                    prompt_seqs=seqs,
                    pad_id=pad_id,
                    eos_ids=eos_ids,
                    max_new_tokens=args.max_new_tokens,
                    device=device,
                )
                for idx, raw in zip(cur, outs):
                    raw_outputs[probes[idx].probe_id] = raw
            except RuntimeError as exc:
                if _is_cuda_oom(exc) and len(cur) > 1:
                    torch.cuda.empty_cache()
                    mid = len(cur) // 2
                    sub_batches.insert(0, cur[mid:])
                    sub_batches.insert(0, cur[:mid])
                    continue
                raise

    report = score_contrastive_quads(quads, raw_outputs)
    elapsed_s = round(time.perf_counter() - t0, 1)
    payload: dict[str, Any] = {
        "label": args.label or (Path(args.adapter).name if args.adapter else args.model),
        "model": args.model,
        "adapter": args.adapter,
        "precision": plan.precision,
        "merged_adapter": plan.merge_adapter,
        "elapsed_s": elapsed_s,
        "summary": report,
        "predictions": raw_outputs,
        "parsed": {pr.probe_id: parse_ab_answer(raw_outputs.get(pr.probe_id, "")) for pr in probes},
    }
    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[eval_suite_b:{payload['label']}] 4/4={report['quad_consistency_4of4_pct']:.1f}% | "
        f"probe={report['probe_accuracy_pct']:.1f}% | en_bias={report['english_preference_bias_rate_pct']:.1f}% | "
        f"pos_bias={report['position_bias_rate_pct']:.1f}% | unparsed={report['unparsed_probes']} | elapsed={elapsed_s}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
