#!/usr/bin/env python3
"""Colab GPU batched generator for dual-lane (non-thinking / thinking) DPO rollouts."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import re
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Any, Sequence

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

_GEMMA_THOUGHT_OPEN_RE = re.compile(r"^\s*<\|channel>thought\s*\n?", re.IGNORECASE)
_ANY_THINK_RE = re.compile(r"</?think>|<\|?channel\|?>|<\|think\|>", re.IGNORECASE)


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


def _clean_reasoning_text(text: str) -> str:
    cleaned = _GEMMA_THOUGHT_OPEN_RE.sub("", text, count=1)
    return _ANY_THINK_RE.sub("", cleaned).strip()


def _decode_reasoning_ids(tokenizer: Any, reason_ids: Sequence[int]) -> str:
    """Decode Phase-1 reasoning token IDs cleanly for both XML <think> and Gemma 4 thought channels."""
    raw_with_special = tokenizer.decode(reason_ids, skip_special_tokens=False)
    if "<|channel>" in raw_with_special:
        stripped = _GEMMA_THOUGHT_OPEN_RE.sub("", raw_with_special, count=1)
        for sp in getattr(tokenizer, "all_special_tokens", ()) or ():
            if sp:
                stripped = stripped.replace(sp, "")
        return _clean_reasoning_text(stripped)
    return _clean_reasoning_text(tokenizer.decode(reason_ids, skip_special_tokens=True))


def _extract_phase1_reasoning(
    seq_ids: Sequence[int],
    *,
    think_end_id: int | None,
    eos_id: int | Sequence[int] | None,
    pad_id: int | None,
) -> tuple[list[int], bool]:
    """Trim padding/EOS (scalar or list) and detect whether Phase 1 closed thinking naturally."""
    trimmed = list(seq_ids)
    eos_id_set = set(_normalize_token_ids(eos_id))
    while trimmed and pad_id is not None and trimmed[-1] == pad_id and pad_id != think_end_id:
        trimmed.pop()
    while trimmed and trimmed[-1] in eos_id_set and trimmed[-1] != think_end_id:
        trimmed.pop()

    if think_end_id is not None and think_end_id in trimmed:
        cut = trimmed.index(think_end_id)
        return trimmed[:cut], False
    return trimmed, True


def _plan_rollout_batches(num_rollouts: int, max_batch_size: int) -> list[int]:
    """Split num_rollouts into independent batches bounded by max_batch_size (0 = single batch)."""
    if num_rollouts < 1:
        raise ValueError(f"num_rollouts must be >= 1, got {num_rollouts}")
    if max_batch_size <= 0 or max_batch_size >= num_rollouts:
        return [num_rollouts]
    full, rem = divmod(num_rollouts, max_batch_size)
    return ([max_batch_size] * full) + ([rem] if rem > 0 else [])


def _split_rollout_budgets(num_rollouts: int, budgets: Sequence[int]) -> list[tuple[int, int]]:
    if num_rollouts < 1:
        raise ValueError(f"num_rollouts must be >= 1, got {num_rollouts}")
    valid_budgets = [b for b in budgets if b > 0]
    if not valid_budgets:
        raise ValueError("At least one positive budget is required")
    base, rem = divmod(num_rollouts, len(valid_budgets))
    schedule: list[tuple[int, int]] = []
    for i, b in enumerate(valid_budgets):
        cnt = base + (1 if i < rem else 0)
        if cnt > 0:
            schedule.append((b, cnt))
    return schedule


class StreamingUncertaintyRecorder:
    """Memory-safe LogitsProcessor recording per-sequence mean log-prob and entropy.

    Stores only the single previous step's log-probabilities (`[B, V]` in bfloat16/float32)
    rather than retaining `[B, T, V]` across all decoding steps, avoiding multi-GB VRAM spikes
    on 262k-vocab models like Gemma 4.
    """

    def __init__(
        self,
        *,
        eos_ids: Sequence[int] = (),
        pad_id: int | None = None,
        store_bf16: bool = True,
    ) -> None:
        self._stop_ids: set[int] = {int(x) for x in eos_ids}
        if pad_id is not None:
            self._stop_ids.add(int(pad_id))
        self._store_bf16 = bool(store_bf16)
        self._prev_log_probs: Any = None
        self._prev_entropy: Any = None
        self._logp_sum: Any = None
        self._ent_sum: Any = None
        self._tok_cnt: Any = None
        self._finished: Any = None

    def _is_stop_mask(self, toks: Any) -> Any:
        import torch

        mask = torch.zeros_like(toks, dtype=torch.bool)
        for sid in self._stop_ids:
            mask |= toks == sid
        return mask

    def _accumulate_prev(self, chosen_toks: Any) -> None:
        import torch

        if self._prev_log_probs is None:
            return
        active = ~self._finished
        if bool(active.any().item()):
            lp = self._prev_log_probs.gather(1, chosen_toks.unsqueeze(1)).squeeze(1).float()
            self._logp_sum = self._logp_sum + torch.where(active, lp, torch.zeros_like(lp))
            self._ent_sum = self._ent_sum + torch.where(
                active, self._prev_entropy, torch.zeros_like(self._prev_entropy)
            )
            self._tok_cnt = self._tok_cnt + active.float()
        self._finished = self._finished | self._is_stop_mask(chosen_toks)

    def __call__(self, input_ids: Any, scores: Any) -> Any:
        import torch
        import torch.nn.functional as F

        bsz = scores.shape[0]
        device = scores.device
        if self._logp_sum is None:
            self._logp_sum = torch.zeros((bsz,), device=device, dtype=torch.float32)
            self._ent_sum = torch.zeros((bsz,), device=device, dtype=torch.float32)
            self._tok_cnt = torch.zeros((bsz,), device=device, dtype=torch.float32)
            self._finished = torch.zeros((bsz,), device=device, dtype=torch.bool)
        else:
            self._accumulate_prev(input_ids[:, -1])

        log_probs = F.log_softmax(scores.float(), dim=-1)
        probs = log_probs.exp()
        # Guard 0.0 * (-inf) = NaN for masked/unused vocab slots (e.g. Gemma 4)
        terms = torch.where(probs > 0.0, probs * log_probs, torch.zeros_like(log_probs))
        ent = (-terms.sum(dim=-1)).clamp(min=0.0)
        self._prev_entropy = ent
        self._prev_log_probs = (
            log_probs.to(torch.bfloat16) if (self._store_bf16 and scores.is_cuda) else log_probs
        )
        return scores

    def finalize(self, final_tokens: Any) -> None:
        """Fold in the final sampled token from `out[:, -1]` after `model.generate` exits."""
        if self._prev_log_probs is not None:
            self._accumulate_prev(final_tokens)
            self._prev_log_probs = None
            self._prev_entropy = None

    def results(self) -> list[tuple[float | None, float | None]]:
        if self._logp_sum is None:
            return []
        lps = self._logp_sum.detach().cpu().tolist()
        ents = self._ent_sum.detach().cpu().tolist()
        cnts = self._tok_cnt.detach().cpu().tolist()
        out: list[tuple[float | None, float | None]] = []
        for lp, ent, cnt in zip(lps, ents, cnts):
            if cnt <= 0.0:
                out.append((None, None))
            else:
                out.append((round(lp / cnt, 5), round(ent / cnt, 5)))
        return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate K on-policy rollouts per prompt on Colab GPU.")
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--prompts-jsonl", required=True)
    parser.add_argument("--output-jsonl", required=True)
    parser.add_argument("--thinking-mode", choices=["off", "on"], default="off")
    parser.add_argument("--concise-thinking", action="store_true")
    parser.add_argument("--num-rollouts", type=int, default=4)
    parser.add_argument("--max-batch-size", type=int, default=0, help="Split non-thinking K rollouts into batches of <= N (0 = single batch).")
    parser.add_argument(
        "--prompt-batch-size",
        type=int,
        default=0,
        help="Number of prompts to generate concurrently in non-thinking mode (0 = auto from GPU VRAM).",
    )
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
        help="Merge PEFT LoRA weights into bf16/fp16 base weights for faster rollouts (ignored in 4-bit mode).",
    )
    parser.add_argument("--think-budgets", default="280,512")
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.85)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--repetition-penalty", type=float, default=1.08)
    parser.add_argument(
        "--rep-penalty-scope",
        choices=["all", "generated"],
        default="all",
        help="Apply repetition penalty to prompt+generated tokens ('all') or generated tokens only ('generated').",
    )
    parser.add_argument(
        "--record-logprobs",
        action="store_true",
        help="Record per-rollout mean_logprob and mean_entropy via streaming LogitsProcessor.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--revision", default=None)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--max-prompts", type=int, default=0, help="Stop cleanly after writing N new prompts (0 = unlimited).")
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    args, _unknown = parser.parse_known_args(argv)

    _bootstrap_environment()

    import torch
    import transformers
    from transformers import AutoTokenizer, LogitsProcessor, LogitsProcessorList

    from build_dpo_prompts import deserialize_chunk_context
    from webnovel_tl.translate import build_translation_messages

    class _GeneratedOnlyRepetitionPenalty(LogitsProcessor):
        """Apply repetition penalty strictly to generated tokens (idx >= prompt_len)."""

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

    def _build_gen_processors(
        prompt_width: int,
        *,
        record_uncertainty: bool = False,
    ) -> tuple[dict[str, Any], StreamingUncertaintyRecorder | None]:
        procs: list[Any] = []
        recorder: StreamingUncertaintyRecorder | None = None
        if record_uncertainty:
            recorder = StreamingUncertaintyRecorder(eos_ids=eos_ids, pad_id=pad_id)
            procs.append(recorder)
        if args.repetition_penalty != 1.0 and args.rep_penalty_scope == "generated":
            procs.append(_GeneratedOnlyRepetitionPenalty(args.repetition_penalty, prompt_width))
            kwargs: dict[str, Any] = {"repetition_penalty": 1.0}
        else:
            kwargs = {"repetition_penalty": args.repetition_penalty}
        if procs:
            kwargs["logits_processor"] = LogitsProcessorList(procs)
        return kwargs, recorder

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for DPO rollout generation")

    thinking_on = args.thinking_mode == "on"
    concise_hint = bool(args.concise_thinking and thinking_on)
    budgets = [int(x.strip()) for x in args.think_budgets.split(",") if x.strip()]
    budget_schedule = _split_rollout_budgets(args.num_rollouts, budgets) if thinking_on else []

    out_path = Path(args.output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done_keys: set[tuple[str, int]] = set()
    if args.resume and out_path.is_file():
        for raw_line in out_path.read_text(encoding="utf-8-sig").splitlines():
            if not raw_line.strip():
                continue
            obj = json.loads(raw_line)
            done_keys.add((str(obj["case_id"]), int(obj["chunk_index"])))
        print(f"[rollouts] Resuming with {len(done_keys)} completed prompt(s)", flush=True)

    prompt_rows = [
        json.loads(line)
        for line in Path(args.prompts_jsonl).read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]

    props = torch.cuda.get_device_properties(0)
    total_vram_gb = props.total_memory / (1024 ** 3)
    cc_major = torch.cuda.get_device_capability(0)[0]
    plan = _choose_inference_plan(
        total_vram_gb=total_vram_gb,
        est_params_b=_estimate_model_params_billions(args.model),
        has_adapter=bool(args.adapter),
        precision=args.precision,
        merge_adapter=args.merge_adapter,
        num_rollouts=args.num_rollouts,
        max_prompt_batch_size=args.prompt_batch_size,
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
    torch.manual_seed(args.seed)

    gen_eos = getattr(model.generation_config, "eos_token_id", None)
    eos_ids = _normalize_token_ids(tokenizer.eos_token_id, gen_eos)
    eos_stop = _format_eos_token_ids(eos_ids)
    pad_id = _resolve_pad_token_id(tokenizer, model)

    think_end_id: int | None = _resolve_think_end_token_id(tokenizer) if thinking_on else None
    phase1_eos = _format_eos_token_ids(eos_ids, think_end_id) if thinking_on else eos_stop
    print(
        f"[env] gpu={torch.cuda.get_device_name(0)} ({total_vram_gb:.1f}GB), "
        f"precision={plan.precision}, merge_adapter={plan.merge_adapter}, "
        f"prompt_batch_size={plan.prompt_batch_size}, max_total_seqs={plan.max_total_sequences}, "
        f"transformers={transformers.__version__}, model={args.model}, "
        f"eos_ids={eos_ids}, pad_id={pad_id}, think_end_id={think_end_id}",
        flush=True,
    )

    if args.num_rollouts == 1 and args.temperature <= 0.0:
        model.generation_config.temperature = None
        model.generation_config.top_p = None
        model.generation_config.top_k = None
        sample_kwargs: dict[str, Any] = {
            "do_sample": False,
            "pad_token_id": pad_id,
        }
    else:
        sample_kwargs = {
            "do_sample": True,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "top_k": args.top_k,
            "pad_token_id": pad_id,
        }

    def _encode_prompt_row(row: dict[str, Any]) -> tuple[Any, str, list[int]]:
        ctx, domain = deserialize_chunk_context(row)
        sys_prompt, usr_prompt = build_translation_messages(
            ctx.source_paragraphs,
            active_glossary=ctx.glossary,
            prev_summary=ctx.prev_summary,
            rolling_tail=ctx.prev_tail,
            source_lang=ctx.source_lang,
            genre=ctx.genre,
            concise_thinking_hint=concise_hint,
        )
        msgs = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": usr_prompt},
        ]
        try:
            prompt_text = tokenizer.apply_chat_template(
                msgs,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=thinking_on,
            )
        except TypeError:
            prompt_text = tokenizer.apply_chat_template(
                msgs,
                tokenize=False,
                add_generation_prompt=True,
            )
        ids = list(
            tokenizer(
                prompt_text,
                add_special_tokens=_should_add_special_tokens(
                    prompt_text, getattr(tokenizer, "bos_token", None)
                ),
            )["input_ids"]
        )
        return ctx, domain, ids

    t0 = time.perf_counter()
    written = 0
    mode = "a" if (args.resume and out_path.is_file()) else "w"
    use_multi_prompt_batch = (
        not thinking_on
        and plan.prompt_batch_size > 1
        and (args.max_batch_size <= 0 or args.max_batch_size >= args.num_rollouts)
    )
    with out_path.open(mode, encoding="utf-8") as fout:
        if use_multi_prompt_batch:
            pending_items: list[tuple[int, dict[str, Any], Any, str, list[int]]] = []
            for p_idx, row in enumerate(prompt_rows):
                ctx, domain = deserialize_chunk_context(row)
                if (ctx.case_id, ctx.chunk_index) in done_keys:
                    continue
                ctx, domain, prompt_ids_list = _encode_prompt_row(row)
                pending_items.append((p_idx, row, ctx, domain, prompt_ids_list))
                if args.max_prompts > 0 and len(pending_items) >= args.max_prompts:
                    break

            ordered_idx = [
                i
                for grp in _group_indices_by_length(
                    [len(item[4]) for item in pending_items], 1
                )
                for i in grp
            ]
            cur_pbs = plan.prompt_batch_size
            pos = 0
            while pos < len(ordered_idx):
                batch_slots = ordered_idx[pos : pos + cur_pbs]
                batch_items = [pending_items[slot] for slot in batch_slots]
                padded_ids, attn_masks = _left_pad_sequences(
                    [item[4] for item in batch_items], pad_id
                )
                batch_inputs = {
                    "input_ids": torch.tensor(padded_ids, device=model.device, dtype=torch.long),
                    "attention_mask": torch.tensor(attn_masks, device=model.device, dtype=torch.long),
                }
                batch_prompt_width = batch_inputs["input_ids"].shape[1]
                gen_kwargs, recorder = _build_gen_processors(
                    batch_prompt_width, record_uncertainty=args.record_logprobs
                )
                try:
                    with torch.no_grad():
                        out = model.generate(
                            **batch_inputs,
                            max_new_tokens=args.max_new_tokens,
                            num_return_sequences=args.num_rollouts,
                            eos_token_id=eos_stop,
                            **gen_kwargs,
                            **sample_kwargs,
                        )
                except RuntimeError as exc:
                    if not _is_cuda_oom(exc) or cur_pbs <= 1:
                        raise
                    torch.cuda.empty_cache()
                    cur_pbs = max(1, cur_pbs // 2)
                    print(
                        f"[rollouts-oom] Reducing prompt_batch_size -> {cur_pbs} and retrying...",
                        flush=True,
                    )
                    continue

                unc_list: list[tuple[float | None, float | None]] = []
                if recorder is not None:
                    if out.shape[1] > batch_prompt_width:
                        recorder.finalize(out[:, -1])
                    unc_list = recorder.results()

                for b_i, (p_idx, row, ctx, domain, _prompt_ids_list) in enumerate(batch_items):
                    rollouts = []
                    base_row = b_i * args.num_rollouts
                    for r_i in range(args.num_rollouts):
                        seq_idx = base_row + r_i
                        ans_ids = out[seq_idx][batch_prompt_width:].tolist()
                        rec_item: dict[str, Any] = {
                            "raw_answer": tokenizer.decode(ans_ids, skip_special_tokens=True),
                            "reasoning": "",
                            "think_tokens": None,
                            "forced_close": False,
                            "budget": 0,
                        }
                        if seq_idx < len(unc_list):
                            rec_item["mean_logprob"], rec_item["mean_entropy"] = unc_list[seq_idx]
                        rollouts.append(rec_item)
                    record = {
                        **row,
                        "domain": domain,
                        "thinking_mode": False,
                        "rollouts": rollouts,
                    }
                    fout.write(json.dumps(record, ensure_ascii=False) + "\n")
                    written += 1
                fout.flush()
                pos += len(batch_slots)
                print(
                    f"[batch pbs={len(batch_slots)} K={args.num_rollouts}] "
                    f"written={written}/{len(pending_items)} "
                    f"elapsed={time.perf_counter() - t0:.1f}s",
                    flush=True,
                )
        else:
            for p_idx, row in enumerate(prompt_rows):
                ctx, domain = deserialize_chunk_context(row)
                key = (ctx.case_id, ctx.chunk_index)
                if key in done_keys:
                    continue

                ctx, domain, prompt_ids_list = _encode_prompt_row(row)
                inputs = {
                    "input_ids": torch.tensor([prompt_ids_list], device=model.device, dtype=torch.long),
                    "attention_mask": torch.ones((1, len(prompt_ids_list)), device=model.device, dtype=torch.long),
                }
                prompt_len = len(prompt_ids_list)
                rollouts = []

                if thinking_on:
                    close_tokens = _build_thinking_close_ids(tokenizer, think_end_id)
                    prefix_seqs: list[list[int]] = []
                    meta_items: list[tuple[str, int, bool, int]] = []

                    for budget, k_cnt in budget_schedule:
                        p1_kwargs, _ = _build_gen_processors(prompt_len, record_uncertainty=False)
                        with torch.no_grad():
                            out1 = model.generate(
                                **inputs,
                                max_new_tokens=budget,
                                num_return_sequences=k_cnt,
                                eos_token_id=phase1_eos,
                                **p1_kwargs,
                                **sample_kwargs,
                            )
                        for r_i in range(out1.shape[0]):
                            raw_phase1 = out1[r_i][prompt_len:].tolist()
                            reason_ids, forced_close = _extract_phase1_reasoning(
                                raw_phase1,
                                think_end_id=think_end_id,
                                eos_id=eos_ids,
                                pad_id=pad_id,
                            )
                            reason_text = _decode_reasoning_ids(tokenizer, reason_ids)
                            prefix_seqs.append(prompt_ids_list + reason_ids + close_tokens)
                            meta_items.append((reason_text, len(reason_ids), forced_close, budget))

                    padded_ids, attn_masks = _left_pad_sequences(prefix_seqs, pad_id)
                    ans_batch = {
                        "input_ids": torch.tensor(padded_ids, device=model.device, dtype=torch.long),
                        "attention_mask": torch.tensor(attn_masks, device=model.device, dtype=torch.long),
                    }
                    batch_prompt_width = ans_batch["input_ids"].shape[1]
                    p2_kwargs, p2_recorder = _build_gen_processors(
                        batch_prompt_width, record_uncertainty=args.record_logprobs
                    )
                    with torch.no_grad():
                        out2 = model.generate(
                            **ans_batch,
                            max_new_tokens=args.max_new_tokens,
                            eos_token_id=eos_stop,
                            **p2_kwargs,
                            **sample_kwargs,
                        )
                    p2_unc: list[tuple[float | None, float | None]] = []
                    if p2_recorder is not None:
                        if out2.shape[1] > batch_prompt_width:
                            p2_recorder.finalize(out2[:, -1])
                        p2_unc = p2_recorder.results()
                    for r_i, (reason_text, think_tok, forced_close, budget) in enumerate(meta_items):
                        ans_ids = out2[r_i][batch_prompt_width:].tolist()
                        raw_answer = tokenizer.decode(ans_ids, skip_special_tokens=True)
                        rec_item = {
                            "raw_answer": raw_answer,
                            "reasoning": reason_text,
                            "think_tokens": think_tok,
                            "forced_close": forced_close,
                            "budget": budget,
                        }
                        if r_i < len(p2_unc):
                            rec_item["mean_logprob"], rec_item["mean_entropy"] = p2_unc[r_i]
                        rollouts.append(rec_item)
                else:
                    for batch_k in _plan_rollout_batches(args.num_rollouts, args.max_batch_size):
                        s_kwargs, s_recorder = _build_gen_processors(
                            prompt_len, record_uncertainty=args.record_logprobs
                        )
                        with torch.no_grad():
                            out = model.generate(
                                **inputs,
                                max_new_tokens=args.max_new_tokens,
                                num_return_sequences=batch_k,
                                eos_token_id=eos_stop,
                                **s_kwargs,
                                **sample_kwargs,
                            )
                        s_unc: list[tuple[float | None, float | None]] = []
                        if s_recorder is not None:
                            if out.shape[1] > prompt_len:
                                s_recorder.finalize(out[:, -1])
                            s_unc = s_recorder.results()
                        for r_i in range(out.shape[0]):
                            ans_ids = out[r_i][prompt_len:].tolist()
                            rec_item = {
                                "raw_answer": tokenizer.decode(ans_ids, skip_special_tokens=True),
                                "reasoning": "",
                                "think_tokens": None,
                                "forced_close": False,
                                "budget": 0,
                            }
                            if r_i < len(s_unc):
                                rec_item["mean_logprob"], rec_item["mean_entropy"] = s_unc[r_i]
                            rollouts.append(rec_item)

                record = {
                    **row,
                    "domain": domain,
                    "thinking_mode": thinking_on,
                    "rollouts": rollouts,
                }
                fout.write(json.dumps(record, ensure_ascii=False) + "\n")
                fout.flush()
                written += 1

                think_info = (
                    f"think={[r['think_tokens'] for r in rollouts]} forced={sum(1 for r in rollouts if r['forced_close'])}/{len(rollouts)}"
                    if thinking_on
                    else "non-thinking"
                )
                print(
                    f"[{p_idx + 1}/{len(prompt_rows)}] {ctx.case_id}#c{ctx.chunk_index} ({domain}) "
                    f"{think_info} elapsed={time.perf_counter() - t0:.1f}s",
                    flush=True,
                )
                if args.max_prompts > 0 and written >= args.max_prompts:
                    print(
                        f"[rollouts] Reached --max-prompts={args.max_prompts}; stopping cleanly.",
                        flush=True,
                    )
                    break

    print(f"[rollouts] Done: wrote {written} new prompt(s) -> {out_path} in {time.perf_counter() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
