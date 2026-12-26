#!/usr/bin/env python3
"""Dual-lane (non-thinking / thinking) QLoRA DPO trainer on Colab GPU (no trl needed)."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import os
import random
import shutil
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
    DEFAULT_LORA_TARGET_MODULES,
    _apply_chat_template,
    _build_chat_prompt_and_full,
    _load_4bit_model,
    _needs_transformers_install,
    _normalize_token_ids,
    _parse_version_tuple,
    _prepare_kbit_model_for_training,
    _resolve_hf_token,
    _resolve_lora_rank_and_alpha,
    _resolve_lora_target_modules,
    _resolve_think_end_token_id,
    _set_use_cache,
    _should_add_special_tokens,
    _tokenize_prompt_and_full,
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


def _apply_chat(
    tokenizer: Any,
    messages: list[dict[str, str]],
    add_gen: bool,
    *,
    enable_thinking: bool = False,
) -> str:
    return _apply_chat_template(
        tokenizer,
        messages,
        add_generation_prompt=add_gen,
        enable_thinking=enable_thinking,
    )


def _format_chat_pair(
    tokenizer: Any,
    prompt_msgs: list[dict[str, str]],
    target_text: str,
    *,
    reasoning: str = "",
    enable_thinking: bool,
) -> tuple[str, str, str]:
    return _build_chat_prompt_and_full(
        tokenizer,
        prompt_msgs,
        target_text,
        reasoning=reasoning,
        enable_thinking=enable_thinking,
    )


def _build_dpo_training_texts(
    tokenizer: Any,
    pair: Any,
    *,
    thinking_mode: bool,
) -> tuple[str, str, str]:
    """Build model-native (prompt_text, chosen_full_text, rejected_full_text) for DPO/CPO."""
    chosen_reason = ""
    rejected_reason = ""
    if thinking_mode:
        chosen_reason = getattr(pair, "chosen_reasoning", "").strip()
        rejected_reason = getattr(pair, "rejected_reasoning", "").strip()
        if not chosen_reason:
            raise ValueError(
                f"PreferencePair {pair.case_id}#c{pair.chunk_index} missing chosen_reasoning for thinking DPO"
            )

    prompt_msgs = [
        {"role": "system", "content": pair.system_prompt},
        {"role": "user", "content": pair.user_prompt},
    ]
    prompt_text, chosen_full, _ = _format_chat_pair(
        tokenizer,
        prompt_msgs,
        pair.chosen,
        reasoning=chosen_reason,
        enable_thinking=thinking_mode,
    )
    _, rejected_full, _ = _format_chat_pair(
        tokenizer,
        prompt_msgs,
        pair.rejected,
        reasoning=rejected_reason,
        enable_thinking=thinking_mode,
    )
    return prompt_text, chosen_full, rejected_full


def _encode_dpo_pair(
    tokenizer: Any,
    pair: Any,
    *,
    thinking_mode: bool,
) -> dict[str, Any]:
    """Encode (chosen, rejected) token IDs plus loss_start_len (answer-only if mask_think_loss)."""
    chosen_reason = getattr(pair, "chosen_reasoning", "").strip() if thinking_mode else ""
    rejected_reason = getattr(pair, "rejected_reasoning", "").strip() if thinking_mode else ""
    if thinking_mode and not chosen_reason:
        raise ValueError(
            f"PreferencePair {pair.case_id}#c{pair.chunk_index} missing chosen_reasoning for thinking DPO"
        )
    prompt_msgs = [
        {"role": "system", "content": pair.system_prompt},
        {"role": "user", "content": pair.user_prompt},
    ]
    prompt_text, chosen_full, chosen_think_prefix = _format_chat_pair(
        tokenizer,
        prompt_msgs,
        pair.chosen,
        reasoning=chosen_reason,
        enable_thinking=thinking_mode,
    )
    _, rejected_full, rejected_think_prefix = _format_chat_pair(
        tokenizer,
        prompt_msgs,
        pair.rejected,
        reasoning=rejected_reason,
        enable_thinking=thinking_mode,
    )
    mask_think = bool(thinking_mode and getattr(pair, "mask_think_loss", False))
    add_special = _should_add_special_tokens(
        prompt_text, getattr(tokenizer, "bos_token", None)
    )
    if mask_think:
        if pair.chosen_reasoning != pair.rejected_reasoning or not chosen_reason:
            raise ValueError(
                f"PreferencePair {pair.case_id}#c{pair.chunk_index} has invalid shared reasoning for mask_think_loss"
            )
        think_prefix_str = chosen_think_prefix
        if (
            think_prefix_str != rejected_think_prefix
            or not chosen_full.startswith(think_prefix_str)
            or not rejected_full.startswith(think_prefix_str)
        ):
            raise ValueError(
                f"PreferencePair {pair.case_id}#c{pair.chunk_index} formatted targets missing shared think prefix"
            )
        think_prefix_ids = list(
            tokenizer(think_prefix_str, add_special_tokens=add_special)["input_ids"]
        )
        chosen_ids = think_prefix_ids + list(
            tokenizer(chosen_full[len(think_prefix_str) :], add_special_tokens=False)["input_ids"]
        )
        rejected_ids = think_prefix_ids + list(
            tokenizer(rejected_full[len(think_prefix_str) :], add_special_tokens=False)["input_ids"]
        )
        loss_start_len = len(think_prefix_ids)
        chosen_search_from = len(think_prefix_str)
        rejected_search_from = len(think_prefix_str)
    else:
        prompt_ids, chosen_ids = _tokenize_prompt_and_full(tokenizer, prompt_text, chosen_full)
        _, rejected_ids = _tokenize_prompt_and_full(tokenizer, prompt_text, rejected_full)
        loss_start_len = len(prompt_ids)
        chosen_search_from = len(prompt_text)
        rejected_search_from = len(prompt_text)

    chosen_answer_start = chosen_full.find(pair.chosen, chosen_search_from)
    if chosen_answer_start < 0:
        chosen_answer_start = chosen_search_from
    rejected_answer_start = rejected_full.find(pair.rejected, rejected_search_from)
    if rejected_answer_start < 0:
        rejected_answer_start = rejected_search_from

    return {
        "prompt_text": prompt_text,
        "chosen_full": chosen_full,
        "rejected_full": rejected_full,
        "chosen_answer_start": chosen_answer_start,
        "chosen_answer_end": chosen_answer_start + len(pair.chosen),
        "rejected_answer_start": rejected_answer_start,
        "rejected_answer_end": rejected_answer_start + len(pair.rejected),
        "loss_start_len": loss_start_len,
        "mask_think_loss": mask_think,
        "chosen_ids": chosen_ids,
        "rejected_ids": rejected_ids,
        "add_special_tokens": add_special,
    }


VALID_LOSS_TYPES: frozenset[str] = frozenset({"dpo", "cpo"})
VALID_TOKEN_WEIGHT_NORMS: frozenset[str] = frozenset({"mean", "sum"})


def _compute_token_char_intervals(
    tokenizer: Any,
    full_text: str,
    token_ids: Sequence[int],
    *,
    add_special_tokens: bool,
) -> list[tuple[int, int]]:
    """Map each token index in `token_ids` to its half-open [start, end) char span in `full_text`.

    Uses HF fast-tokenizer `offset_mapping` when available and exact; falls back to
    monotonic per-token decode alignment so slow SentencePiece and lightweight test
    tokenizers are handled identically (including multi-byte Korean Unicode).
    """
    n_tok = len(token_ids)
    if n_tok == 0:
        return []

    try:
        enc = tokenizer(
            full_text,
            add_special_tokens=add_special_tokens,
            return_offsets_mapping=True,
        )
        enc_ids = list(enc.get("input_ids", ()))
        offsets = enc.get("offset_mapping")
        if offsets is not None and len(offsets) == n_tok and enc_ids == list(token_ids):
            return [(int(s), int(e)) for s, e in offsets]
    except Exception:  # noqa: BLE001
        pass

    # Fallback: align decoded pieces monotonically inside full_text
    special_ids = set(getattr(tokenizer, "all_special_ids", ()) or ())
    intervals: list[tuple[int, int]] = []
    cursor = 0
    text_len = len(full_text)
    for tok_id in token_ids:
        if tok_id in special_ids:
            intervals.append((cursor, cursor))
            continue
        piece = ""
        if hasattr(tokenizer, "decode"):
            try:
                piece = tokenizer.decode([int(tok_id)], skip_special_tokens=False)
            except Exception:  # noqa: BLE001
                piece = ""
        if not piece:
            intervals.append((cursor, cursor))
            continue
        pos = full_text.find(piece, cursor)
        if pos >= 0:
            end = pos + len(piece)
            intervals.append((pos, end))
            cursor = end
        else:
            # Handle SentencePiece leading space or byte-fallback pieces
            stripped = piece.lstrip(" \u2581")
            if stripped:
                pos2 = full_text.find(stripped, cursor)
                if pos2 >= 0:
                    end2 = pos2 + len(stripped)
                    intervals.append((pos2, end2))
                    cursor = end2
                    continue
            # Preserve progress without overflowing bounds
            end_fallback = min(text_len, cursor + len(piece))
            intervals.append((cursor, end_fallback))
            cursor = end_fallback
    return intervals


def normalize_token_weights(
    weights: Sequence[float],
    *,
    norm_mode: str = "mean",
) -> tuple[list[float], float]:
    """Normalize per-token completion weights and return (normalized_weights, effective_denom).

    - `norm_mode="mean"`: rescales positive weights so `sum(w_norm) == active_count`
      (and `effective_denom == active_count`). When all active tokens have uniform weight
      1.0, `w_norm == weights` identically, recovering exact baseline DPO & CPO loss/grads.
    - `norm_mode="sum"`: rescales positive weights so `sum(w_norm) == 1.0`
      (and `effective_denom == 1.0`) for a length-normalized weighted average objective.
    """
    if norm_mode not in VALID_TOKEN_WEIGHT_NORMS:
        raise ValueError(
            f"norm_mode must be one of {sorted(VALID_TOKEN_WEIGHT_NORMS)}, got {norm_mode!r}"
        )
    active = [w for w in weights if w > 0.0]
    active_count = len(active)
    raw_sum = float(sum(active))
    if active_count == 0 or raw_sum <= 0.0:
        return [0.0] * len(weights), 1.0
    if norm_mode == "sum":
        scale = 1.0 / raw_sum
        return [float(w * scale) if w > 0.0 else 0.0 for w in weights], 1.0
    scale = float(active_count) / raw_sum
    return [float(w * scale) if w > 0.0 else 0.0 for w in weights], float(active_count)


def map_char_spans_to_completion_weights(
    tokenizer: Any,
    full_text: str,
    token_ids: Sequence[int],
    *,
    loss_start_len: int,
    answer_char_start: int,
    answer_char_end: int,
    char_spans: Sequence[tuple[int, int]],
    edit_span_weight: float = 1.0,
    unchanged_weight: float = 1.0,
    add_special_tokens: bool = True,
    pad_token_id: int | None = None,
    norm_mode: str = "mean",
) -> tuple[list[float], float]:
    """Map answer-relative char edit spans to completion-token weights (Roadmap #5).

    Conventions:
      - Prompt tokens (`index < loss_start_len`) are excluded; returned list has exact
        length `max(0, len(token_ids) - loss_start_len)`.
      - Padding tokens (`token_id == pad_token_id`) receive weight `0.0`.
      - Unchanged completion tokens keep nonzero `unchanged_weight` (> 0).
      - Non-empty edit spans `[s, e)` boost every overlapping answer token to
        `edit_span_weight`.
      - Zero-width boundary spans `[pos, pos)` (e.g., an omission in rejected with no
        deleted text, or a pure deletion in chosen) boost the adjacent decision-boundary
        token: the active answer token covering `pos` (`t_s <= pos < t_e`), or if `pos`
        falls between tokens / at end-of-answer (within visible non-truncated text), the
        immediately adjacent active answer token.
      - Truncated sequences (`token_ids` shorter than `full_text`) safely ignore spans
        beyond the visible decoded prefix.
    """
    if edit_span_weight <= 0.0:
        raise ValueError(f"edit_span_weight must be > 0, got {edit_span_weight}")
    if unchanged_weight <= 0.0:
        raise ValueError(f"unchanged_weight must be > 0, got {unchanged_weight}")

    comp_ids = list(token_ids[loss_start_len:])
    n_comp = len(comp_ids)
    if n_comp == 0:
        return [], 1.0

    raw_weights: list[float] = [
        0.0 if (pad_token_id is not None and tid == pad_token_id) else float(unchanged_weight)
        for tid in comp_ids
    ]

    if not char_spans or edit_span_weight == unchanged_weight:
        return normalize_token_weights(raw_weights, norm_mode=norm_mode)

    all_intervals = _compute_token_char_intervals(
        tokenizer,
        full_text,
        token_ids,
        add_special_tokens=add_special_tokens,
    )
    comp_intervals = all_intervals[loss_start_len:]
    active_answer_indices = [
        k
        for k, (t_s, t_e) in enumerate(comp_intervals)
        if raw_weights[k] > 0.0 and t_e > t_s and t_s < answer_char_end and t_e > answer_char_start
    ]
    if not active_answer_indices:
        return normalize_token_weights(raw_weights, norm_mode=norm_mode)

    visible_end_char = max(comp_intervals[k][1] for k in active_answer_indices)
    first_ans_idx = active_answer_indices[0]
    last_ans_idx = active_answer_indices[-1]

    for rel_start, rel_end in char_spans:
        abs_s = answer_char_start + int(rel_start)
        abs_e = answer_char_start + int(rel_end)
        if abs_s < abs_e:
            for k in active_answer_indices:
                t_s, t_e = comp_intervals[k]
                if t_s < abs_e and t_e > abs_s:
                    raw_weights[k] = float(edit_span_weight)
        else:
            # Zero-width boundary (omission / deletion point): mark adjacent decision boundary
            if abs_s > visible_end_char:
                # Boundary was truncated beyond max_seq_len -> skip safely
                continue
            chosen_k: int | None = None
            for k in active_answer_indices:
                t_s, t_e = comp_intervals[k]
                if t_s <= abs_s < t_e:
                    chosen_k = k
                    break
            if chosen_k is None:
                if abs_s <= comp_intervals[first_ans_idx][0]:
                    chosen_k = first_ans_idx
                elif abs_s >= comp_intervals[last_ans_idx][1]:
                    chosen_k = last_ans_idx
                else:
                    # Between two answer tokens (e.g. skipped whitespace) -> pick the following token
                    for k in active_answer_indices:
                        if comp_intervals[k][0] >= abs_s:
                            chosen_k = k
                            break
                    if chosen_k is None:
                        chosen_k = last_ans_idx
            raw_weights[chosen_k] = float(edit_span_weight)

    return normalize_token_weights(raw_weights, norm_mode=norm_mode)


def parse_pair_milestones(raw: str) -> tuple[int, ...]:
    """Parse a comma-separated list of positive cumulative pair counts for scaling-curve checkpoints."""
    if not raw or not raw.strip():
        return ()
    out: set[int] = set()
    for tok in raw.split(","):
        tok = tok.strip()
        if not tok:
            continue
        val = int(tok)
        if val <= 0:
            raise ValueError(f"--save-pair-milestones entries must be > 0, got {val}")
        out.add(val)
    return tuple(sorted(out))


def compute_dpo_loss(
    policy_chosen_logp: Any,
    policy_rejected_logp: Any,
    ref_chosen_logp: Any = None,
    ref_rejected_logp: Any = None,
    *,
    beta: float = 0.1,
    nll_weight: float = 0.05,
    chosen_token_count: int = 1,
    rejected_token_count: int = 1,
    loss_type: str = "dpo",
) -> tuple[Any, dict[str, float]]:
    """Compute Rafailov DPO (+ optional chosen-NLL) or ALMA-R reference-free CPO loss."""
    import torch.nn.functional as F

    if loss_type not in VALID_LOSS_TYPES:
        raise ValueError(
            f"loss_type must be one of {sorted(VALID_LOSS_TYPES)}, got {loss_type!r}"
        )

    c_tok = max(1e-8, float(chosen_token_count))
    r_tok = max(1e-8, float(rejected_token_count))

    if loss_type == "cpo":
        avg_chosen = policy_chosen_logp / c_tok
        avg_rejected = policy_rejected_logp / r_tok
        logits = beta * (avg_chosen - avg_rejected)
        pref_loss = -F.logsigmoid(logits)
        nll_loss = -avg_chosen
        total_loss = (pref_loss + nll_weight * nll_loss) if nll_weight > 0.0 else pref_loss
        chosen_r = float((beta * avg_chosen).detach().item())
        rejected_r = float((beta * avg_rejected).detach().item())
    else:
        if ref_chosen_logp is None or ref_rejected_logp is None:
            raise ValueError("loss_type='dpo' requires ref_chosen_logp and ref_rejected_logp")
        chosen_delta = policy_chosen_logp - ref_chosen_logp
        rejected_delta = policy_rejected_logp - ref_rejected_logp
        logits = beta * (chosen_delta - rejected_delta)
        pref_loss = -F.logsigmoid(logits)
        if nll_weight > 0.0:
            nll_loss = -policy_chosen_logp / c_tok
            total_loss = pref_loss + nll_weight * nll_loss
        else:
            total_loss = pref_loss
        chosen_r = float((beta * chosen_delta).detach().item())
        rejected_r = float((beta * rejected_delta).detach().item())

    metrics = {
        "loss": float(total_loss.detach().item()),
        "dpo_loss": float(pref_loss.detach().item()),
        "chosen_reward": chosen_r,
        "rejected_reward": rejected_r,
        "reward_margin": chosen_r - rejected_r,
        "accuracy": 1.0 if chosen_r > rejected_r else 0.0,
    }
    return total_loss, metrics


def _sequence_token_logprobs(model: Any, input_ids: Any, prompt_len: int) -> Any:
    """Return 1-D per-token log-probabilities `[T_comp]` for completion tokens starting at prompt_len.

    Projects only completion hidden states `[:, target_start:-1, :]` through `lm_head`
    (applying `final_logit_softcapping` when configured) so large-vocab models like
    Gemma 4 never materialize full-sequence `[1, T, 262144]` logits during DPO.
    """
    import torch
    import torch.nn.functional as F

    target_start = max(0, prompt_len - 1)
    targets = input_ids[:, target_start + 1 :]
    if targets.shape[1] == 0:
        return input_ids.new_zeros((0,), dtype=torch.float32)

    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    backbone = getattr(base, "model", None)
    lm_head = getattr(base, "lm_head", None)
    if backbone is not None and lm_head is not None:
        out = backbone(input_ids=input_ids, use_cache=False)
        hidden = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
        comp_hidden = hidden[:, target_start:-1, :]
        logits = lm_head(comp_hidden)
        cfg = getattr(base, "config", None)
        text_cfg = (
            cfg.get_text_config()
            if (cfg is not None and hasattr(cfg, "get_text_config") and callable(cfg.get_text_config))
            else getattr(cfg, "text_config", cfg)
        )
        softcap = getattr(text_cfg, "final_logit_softcapping", None)
        if softcap is not None:
            logits = torch.tanh(logits / softcap) * softcap
        logits = logits.float()
    else:
        outputs = model(input_ids=input_ids)
        logits = outputs.logits[:, target_start:-1, :].float()

    log_probs = F.log_softmax(logits, dim=-1)
    token_log_probs = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    return token_log_probs.squeeze(0)


def _sequence_logprob(
    model: Any,
    input_ids: Any,
    prompt_len: int,
    *,
    token_weights: Sequence[float] | Any | None = None,
) -> Any:
    """Compute (optionally token-weighted) summed log-prob over completion tokens starting at prompt_len."""
    import torch

    token_log_probs = _sequence_token_logprobs(model, input_ids, prompt_len)
    if token_log_probs.numel() == 0:
        return input_ids.new_zeros((), dtype=torch.float32)
    if token_weights is None:
        return token_log_probs.sum()
    if isinstance(token_weights, torch.Tensor):
        w = token_weights.to(device=token_log_probs.device, dtype=token_log_probs.dtype)
    else:
        w = torch.tensor(list(token_weights), device=token_log_probs.device, dtype=token_log_probs.dtype)
    if w.numel() != token_log_probs.numel():
        raise ValueError(
            f"token_weights length ({w.numel()}) != completion tokens ({token_log_probs.numel()})"
        )
    return (token_log_probs * w).sum()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train dual-lane QLoRA DPO on Colab GPU.")
    parser.add_argument("--base-model", default="Qwen/Qwen3-8B")
    parser.add_argument("--init-adapter", default=None)
    parser.add_argument("--dpo-jsonl", required=True)
    parser.add_argument("--thinking-mode", choices=["off", "on"], default="off")
    parser.add_argument(
        "--loss-type",
        choices=["dpo", "cpo"],
        default="dpo",
        help="Preference objective: 'dpo' (Rafailov DPO + chosen-NLL) or 'cpo' (ALMA-R reference-free length-normalized CPO).",
    )
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--nll-weight", type=float, default=0.05)
    parser.add_argument(
        "--edit-span-weight",
        type=float,
        default=1.0,
        help="Roadmap #5: relative token weight on edited char spans (1.0 = uniform; e.g. 2.0 for 2x boost).",
    )
    parser.add_argument(
        "--token-weight-norm",
        choices=["mean", "sum"],
        default="mean",
        help="Token-weight normalization: 'mean' preserves active token count scale; 'sum' uses length-normalized average.",
    )
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=None, help="Defaults to 2 * --lora-r when omitted.")
    parser.add_argument("--max-seq-len", type=int, default=2560)
    parser.add_argument(
        "--max-pairs",
        type=int,
        default=0,
        help="Optional cap on usable training pairs (0 = use all; deterministic seeded slice).",
    )
    parser.add_argument(
        "--max-train-tokens",
        type=int,
        default=0,
        help="Optional cap on cumulative completion tokens (chosen+rejected) trained for token-matched ablations (0 = unlimited).",
    )
    parser.add_argument(
        "--save-pair-milestones",
        default="",
        help="Optional comma-separated cumulative pair counts (e.g. '250,500,1000,1500,2000') to snapshot scaling-curve adapters.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--revision", default=None)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--output-dir", default="/content/dpo_run")
    args, _unknown = parser.parse_known_args(argv)
    lora_r, lora_alpha = _resolve_lora_rank_and_alpha(args.lora_r, args.lora_alpha)

    _bootstrap_environment()
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    import torch
    import transformers
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoTokenizer, BitsAndBytesConfig, get_cosine_schedule_with_warmup

    from webnovel_tl import load_dpo_jsonl

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for DPO training")

    thinking_on = args.thinking_mode == "on"
    pairs = load_dpo_jsonl(Path(args.dpo_jsonl).read_text(encoding="utf-8-sig"))
    if not pairs:
        raise RuntimeError("DPO JSONL contains zero valid preference pairs")

    hf_token = _resolve_hf_token()
    tokenizer = AutoTokenizer.from_pretrained(
        args.base_model,
        revision=args.revision,
        token=hf_token,
        trust_remote_code=args.trust_remote_code,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    encoded_pairs: list[dict[str, Any]] = []
    skipped_truncated = 0
    answer_masked_count = 0
    full_thinking_count = 0
    logged_check = False
    for pair in pairs:
        enc = _encode_dpo_pair(tokenizer, pair, thinking_mode=thinking_on)
        prompt_text = enc["prompt_text"]
        chosen_full = enc["chosen_full"]
        chosen_ids = enc["chosen_ids"]
        rejected_ids = enc["rejected_ids"]

        if not logged_check:
            logged_check = True
            print(
                f"[dpo-tok-check] thinking={thinking_on} masked={enc['mask_think_loss']} "
                f"prompt_tail={prompt_text[-36:]!r} "
                f"chosen_head={chosen_full[len(prompt_text) : len(prompt_text) + 40]!r} "
                f"loss_start={enc['loss_start_len']} chosen_tok={len(chosen_ids)} rejected_tok={len(rejected_ids)}",
                flush=True,
            )

        if len(chosen_ids) > args.max_seq_len or len(rejected_ids) > args.max_seq_len:
            skipped_truncated += 1
            continue
        if enc["mask_think_loss"]:
            answer_masked_count += 1
        elif thinking_on:
            full_thinking_count += 1
        c_spans = getattr(pair, "chosen_edit_spans", ())
        r_spans = getattr(pair, "rejected_edit_spans", ())
        use_token_weights = bool(
            args.token_weight_norm == "sum"
            or (args.edit_span_weight != 1.0 and (c_spans or r_spans))
        )
        eff_pad_id = (
            tokenizer.pad_token_id
            if tokenizer.pad_token_id != tokenizer.eos_token_id
            else None
        )
        if use_token_weights:
            chosen_w, chosen_denom = map_char_spans_to_completion_weights(
                tokenizer,
                enc["chosen_full"],
                chosen_ids,
                loss_start_len=enc["loss_start_len"],
                answer_char_start=enc["chosen_answer_start"],
                answer_char_end=enc["chosen_answer_end"],
                char_spans=c_spans,
                edit_span_weight=args.edit_span_weight,
                unchanged_weight=1.0,
                add_special_tokens=enc["add_special_tokens"],
                pad_token_id=eff_pad_id,
                norm_mode=args.token_weight_norm,
            )
            rejected_w, rejected_denom = map_char_spans_to_completion_weights(
                tokenizer,
                enc["rejected_full"],
                rejected_ids,
                loss_start_len=enc["loss_start_len"],
                answer_char_start=enc["rejected_answer_start"],
                answer_char_end=enc["rejected_answer_end"],
                char_spans=r_spans,
                edit_span_weight=args.edit_span_weight,
                unchanged_weight=1.0,
                add_special_tokens=enc["add_special_tokens"],
                pad_token_id=eff_pad_id,
                norm_mode=args.token_weight_norm,
            )
        else:
            chosen_w = None
            rejected_w = None
            chosen_denom = float(max(1, len(chosen_ids) - enc["loss_start_len"]))
            rejected_denom = float(max(1, len(rejected_ids) - enc["loss_start_len"]))

        encoded_pairs.append(
            {
                "prompt_key": f"{pair.case_id}#{pair.chunk_index}",
                "sample_weight": float(getattr(pair, "sample_weight", 1.0)),
                "loss_start_len": enc["loss_start_len"],
                "mask_think_loss": enc["mask_think_loss"],
                "chosen_ids": chosen_ids,
                "rejected_ids": rejected_ids,
                "chosen_weights": chosen_w,
                "rejected_weights": rejected_w,
                "chosen_denom": chosen_denom,
                "rejected_denom": rejected_denom,
            }
        )

    if not encoded_pairs:
        raise RuntimeError("All DPO pairs exceeded --max-seq-len")
    milestones = parse_pair_milestones(args.save_pair_milestones)
    if args.max_pairs > 0 and len(encoded_pairs) > args.max_pairs:
        cap_rng = random.Random(args.seed)
        cap_rng.shuffle(encoded_pairs)
        encoded_pairs = encoded_pairs[: args.max_pairs]
    print(
        f"[dpo-data] Usable pairs={len(encoded_pairs)} "
        f"(answer_masked={answer_masked_count}, full_thinking={full_thinking_count}, "
        f"skipped_truncated={skipped_truncated}, milestones={list(milestones)})",
        flush=True,
    )

    use_bf16 = torch.cuda.get_device_capability(0)[0] >= 8
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=True,
    )
    model = _load_4bit_model(
        args.base_model,
        quantization_config=bnb_config,
        compute_dtype=compute_dtype,
        revision=args.revision,
        hf_token=hf_token,
        trust_remote_code=args.trust_remote_code,
    )
    print(
        f"[env] gpu={torch.cuda.get_device_name(0)}, dtype={compute_dtype}, "
        f"transformers={transformers.__version__}, base_model={args.base_model}",
        flush=True,
    )
    if args.init_adapter:
        print(f"[dpo] Loading initial reference adapter {args.init_adapter}...", flush=True)
        model = PeftModel.from_pretrained(model, args.init_adapter, is_trainable=True)

    # 1. Precompute frozen reference log-probabilities once before DPO updates (skipped for CPO)
    model.eval()
    _set_use_cache(model, False)
    if args.loss_type == "cpo":
        print("[cpo] Skipping reference log-probability pass (reference-free ALMA-R CPO)...", flush=True)
        for item in encoded_pairs:
            item["ref_chosen_logp"] = None
            item["ref_rejected_logp"] = None
    else:
        print("[dpo] Precomputing reference log-probabilities...", flush=True)
        with torch.no_grad():
            for item in encoded_pairs:
                c_t = torch.tensor([item["chosen_ids"]], device=model.device, dtype=torch.long)
                r_t = torch.tensor([item["rejected_ids"]], device=model.device, dtype=torch.long)
                item["ref_chosen_logp"] = float(
                    _sequence_logprob(
                        model,
                        c_t,
                        item["loss_start_len"],
                        token_weights=item.get("chosen_weights"),
                    ).item()
                )
                item["ref_rejected_logp"] = float(
                    _sequence_logprob(
                        model,
                        r_t,
                        item["loss_start_len"],
                        token_weights=item.get("rejected_weights"),
                    ).item()
                )

    # 2. Prepare trainable QLoRA policy (if starting from Base, attach fresh LoRA)
    _set_use_cache(model, False)
    lora_target_modules: list[str] | str | None = None
    if not args.init_adapter:
        model = _prepare_kbit_model_for_training(model, use_gradient_checkpointing=True)
        lora_target_modules = _resolve_lora_target_modules(model, DEFAULT_LORA_TARGET_MODULES)
        print(
            f"[lora] r={lora_r} alpha={lora_alpha} target_modules={lora_target_modules}",
            flush=True,
        )
        lora_config = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=lora_target_modules,
        )
        model = get_peft_model(model, lora_config)
    else:
        active_cfg = getattr(model, "peft_config", {}).get("default")
        if active_cfg is not None:
            lora_r = int(getattr(active_cfg, "r", lora_r))
            lora_alpha = int(getattr(active_cfg, "lora_alpha", lora_alpha))
            tm = getattr(active_cfg, "target_modules", None)
            lora_target_modules = sorted(tm) if isinstance(tm, set) else tm
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        if hasattr(model, "activation_checkpointing_enable"):
            model.activation_checkpointing_enable(
                activation_checkpointing_kwargs={"use_reentrant": False}
            )
        else:
            try:
                model.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )
            except TypeError:
                model.gradient_checkpointing_enable()

    model.print_trainable_parameters()

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    try:
        import bitsandbytes as bnb

        optimizer = bnb.optim.PagedAdamW8bit(trainable_params, lr=args.lr, weight_decay=0.01)
    except Exception:  # noqa: BLE001
        optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01)
    total_examples = len(encoded_pairs) * max(1, args.epochs)
    total_opt_steps = max(1, math.ceil(total_examples / max(1, args.grad_accum)))
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, int(total_opt_steps * 0.1)),
        num_training_steps=total_opt_steps,
    )

    rng = random.Random(args.seed)
    model.train()
    optimizer.zero_grad()
    t0 = time.perf_counter()
    step_logs: list[dict[str, float]] = []
    micro_step = 0
    opt_step = 0
    train_completion_tokens = 0
    accum_count = 0
    stop_early = False
    saved_milestones: list[dict[str, Any]] = []
    pending_milestones = [m for m in milestones if m < total_examples]
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(args.epochs):
        if stop_early:
            break
        order = list(encoded_pairs)
        rng.shuffle(order)
        for item in order:
            c_t = torch.tensor([item["chosen_ids"]], device=model.device, dtype=torch.long)
            r_t = torch.tensor([item["rejected_ids"]], device=model.device, dtype=torch.long)
            l_start = item["loss_start_len"]
            c_comp_tok = max(1, len(item["chosen_ids"]) - l_start)
            r_comp_tok = max(1, len(item["rejected_ids"]) - l_start)

            pi_c = _sequence_logprob(
                model,
                c_t,
                l_start,
                token_weights=item.get("chosen_weights"),
            )
            pi_r = _sequence_logprob(
                model,
                r_t,
                l_start,
                token_weights=item.get("rejected_weights"),
            )
            loss, m = compute_dpo_loss(
                pi_c,
                pi_r,
                item["ref_chosen_logp"],
                item["ref_rejected_logp"],
                beta=args.beta,
                nll_weight=args.nll_weight,
                chosen_token_count=item.get("chosen_denom", c_comp_tok),
                rejected_token_count=item.get("rejected_denom", r_comp_tok),
                loss_type=args.loss_type,
            )
            sample_w = float(item.get("sample_weight", 1.0))
            (loss * sample_w / max(1, args.grad_accum)).backward()
            step_logs.append(m)
            micro_step += 1
            accum_count += 1
            train_completion_tokens += c_comp_tok + r_comp_tok

            hit_token_cap = bool(args.max_train_tokens > 0 and train_completion_tokens >= args.max_train_tokens)
            hit_milestone = bool(pending_milestones and micro_step >= pending_milestones[0])
            if accum_count >= args.grad_accum or micro_step == total_examples or hit_milestone or hit_token_cap:
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                accum_count = 0
                opt_step += 1
                if opt_step % 5 == 0 or opt_step == total_opt_steps or hit_milestone or hit_token_cap:
                    recent = step_logs[-min(len(step_logs), args.grad_accum * 5) :]
                    mean_loss = sum(x["loss"] for x in recent) / len(recent)
                    mean_margin = sum(x["reward_margin"] for x in recent) / len(recent)
                    mean_acc = sum(x["accuracy"] for x in recent) / len(recent)
                    print(
                        f"[dpo step {opt_step}/{total_opt_steps} ep={epoch + 1} pairs={micro_step} tok={train_completion_tokens}] "
                        f"loss={mean_loss:.4f} margin={mean_margin:+.4f} acc={mean_acc * 100:.1f}%",
                        flush=True,
                    )
                while pending_milestones and micro_step >= pending_milestones[0]:
                    ms_val = pending_milestones.pop(0)
                    ms_dir = out_dir / "milestones" / f"pairs_{ms_val}"
                    ms_dir.mkdir(parents=True, exist_ok=True)
                    model.save_pretrained(str(ms_dir))
                    tokenizer.save_pretrained(str(ms_dir))
                    recent = step_logs[-min(len(step_logs), args.grad_accum * 5) :]
                    ms_rec = {
                        "pairs_seen": micro_step,
                        "milestone": ms_val,
                        "optimizer_steps": opt_step,
                        "train_completion_tokens": train_completion_tokens,
                        "elapsed_s": round(time.perf_counter() - t0, 2),
                        "recent_mean_loss": round(sum(x["loss"] for x in recent) / len(recent), 4),
                        "recent_mean_margin": round(sum(x["reward_margin"] for x in recent) / len(recent), 4),
                        "recent_mean_acc": round(sum(x["accuracy"] for x in recent) / len(recent), 4),
                        "adapter_dir": str(ms_dir),
                    }
                    (ms_dir / "milestone_summary.json").write_text(
                        json.dumps(ms_rec, indent=2), encoding="utf-8"
                    )
                    saved_milestones.append(ms_rec)
                    print(f"[dpo-milestone] Saved scaling checkpoint -> {ms_dir}", flush=True)
            if hit_token_cap:
                print(
                    f"[dpo] Reached --max-train-tokens={args.max_train_tokens} "
                    f"(seen={train_completion_tokens}, pairs={micro_step}); stopping cleanly.",
                    flush=True,
                )
                stop_early = True
                break

    train_seconds = round(time.perf_counter() - t0, 2)
    adapter_dir = out_dir / "adapter"
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    zip_base = out_dir / "qlora_dpo_adapter"
    shutil.make_archive(str(zip_base), "zip", root_dir=str(adapter_dir))

    summary = {
        "base_model": args.base_model,
        "init_adapter": args.init_adapter,
        "thinking_mode": args.thinking_mode,
        "loss_type": args.loss_type,
        "lora_r": lora_r,
        "lora_alpha": lora_alpha,
        "lora_target_modules": lora_target_modules,
        "beta": args.beta,
        "nll_weight": args.nll_weight,
        "edit_span_weight": args.edit_span_weight,
        "token_weight_norm": args.token_weight_norm,
        "token_weighted_pairs": sum(1 for it in encoded_pairs if it.get("chosen_weights") is not None),
        "lr": args.lr,
        "epochs": args.epochs,
        "usable_pairs": len(encoded_pairs),
        "unique_prompts": len({item["prompt_key"] for item in encoded_pairs}),
        "pairs_trained": micro_step,
        "train_completion_tokens": train_completion_tokens,
        "max_train_tokens": args.max_train_tokens,
        "answer_masked_pairs": answer_masked_count,
        "full_thinking_pairs": full_thinking_count,
        "skipped_truncated": skipped_truncated,
        "optimizer_steps": opt_step,
        "train_seconds": train_seconds,
        "final_mean_loss": round(sum(x["loss"] for x in step_logs[-args.grad_accum :]) / max(1, len(step_logs[-args.grad_accum :])), 4),
        "final_mean_margin": round(sum(x["reward_margin"] for x in step_logs[-args.grad_accum :]) / max(1, len(step_logs[-args.grad_accum :])), 4),
        "final_mean_acc": round(sum(x["accuracy"] for x in step_logs[-args.grad_accum :]) / max(1, len(step_logs[-args.grad_accum :])), 4),
        "saved_milestones": saved_milestones,
    }
    (out_dir / "dpo_train_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[dpo] Saved adapter -> {zip_base}.zip in {train_seconds:.1f}s\n{json.dumps(summary, indent=2)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
