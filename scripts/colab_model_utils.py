#!/usr/bin/env python3
"""Shared 4-bit model loading, tokenization, and multimodal LoRA helpers for Colab scripts."""

from __future__ import annotations

from dataclasses import dataclass
import os
import re
from typing import Any, Sequence

VALID_INFERENCE_PRECISIONS: frozenset[str] = frozenset({"auto", "bf16", "fp16", "4bit"})

_PARAM_BILLIONS_RE = re.compile(r"(?:^|[-_/])(\d+(?:\.\d+)?)\s*[bB](?:$|[-_/])")
_EDGE_PARAM_FOOTPRINT_B: tuple[tuple[re.Pattern[str], float], ...] = (
    # Gemma 4 E-series models carry per-layer embedding tables (~7.5B total for E4B, ~4.5B for E2B).
    (re.compile(r"(?:^|[-_/])e4b(?:$|[-_/])", re.IGNORECASE), 8.0),
    (re.compile(r"(?:^|[-_/])e2b(?:$|[-_/])", re.IGNORECASE), 5.0),
)


@dataclass(frozen=True)
class InferencePlan:
    """Resolved GPU precision, adapter-merge policy, and batch sizing for inference."""

    precision: str
    use_4bit: bool
    merge_adapter: bool
    max_total_sequences: int
    prompt_batch_size: int
    est_params_b: float | None
    est_weights_gb: float
    total_vram_gb: float

DEFAULT_LORA_TARGET_MODULES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)

_THINK_END_CANDIDATES: tuple[str, ...] = ("</think>", "<channel|>")

_MULTIMODAL_MODULE_MARKERS: tuple[str, ...] = (
    "vision_tower",
    "audio_tower",
    "vision_model",
    "audio_model",
    "vision_encoder",
    "audio_encoder",
    "embed_vision",
    "embed_audio",
    "multi_modal_projector",
    "multimodal_projector",
    "mm_projector",
)

_MULTIMODAL_EXCLUDE_SUBSTRINGS: tuple[str, ...] = (
    "vision",
    "audio",
    "multi_modal",
    "multimodal",
    "visual",
    "mm_projector",
)


def _parse_version_tuple(ver: str) -> tuple[int, ...]:
    parts: list[int] = []
    for token in ver.split(".")[:3]:
        digits = "".join(ch for ch in token if ch.isdigit())
        parts.append(int(digits) if digits else 0)
    return tuple(parts)


def _needs_transformers_install(
    installed_version: str | None,
    min_version: tuple[int, ...] = (4, 51, 0),
) -> bool:
    if installed_version is None:
        return True
    return _parse_version_tuple(installed_version) < min_version


def _resolve_hf_token() -> str | None:
    """Read Hugging Face auth token from standard environment variables when set."""
    return os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None


def _normalize_token_ids(*values: Any) -> list[int]:
    """Flatten int / list / tuple token ID specs into deduplicated non-negative ints."""
    result: list[int] = []
    seen: set[int] = set()

    def _visit(val: Any) -> None:
        if val is None or isinstance(val, bool):
            return
        if isinstance(val, int):
            if val >= 0 and val not in seen:
                seen.add(val)
                result.append(val)
            return
        if isinstance(val, (list, tuple)):
            for item in val:
                _visit(item)

    for value in values:
        _visit(value)
    return result


def _format_eos_token_ids(*values: Any) -> int | list[int] | None:
    """Normalize EOS token IDs into the int | list[int] | None shape accepted by generate()."""
    ids = _normalize_token_ids(*values)
    if len(ids) > 1:
        return ids
    if len(ids) == 1:
        return ids[0]
    return None


def _resolve_pad_token_id(tokenizer: Any, model: Any = None) -> int:
    """Return a single integer pad_token_id even when eos_token_id is a list."""
    gen_cfg = getattr(model, "generation_config", None) if model is not None else None
    candidates = _normalize_token_ids(
        getattr(tokenizer, "pad_token_id", None),
        getattr(tokenizer, "eos_token_id", None),
        getattr(gen_cfg, "eos_token_id", None),
    )
    if candidates:
        return candidates[0]
    return 0


def _has_special_token(tokenizer: Any, token: str) -> bool:
    """Return True when tokenizer maps `token` to a valid non-UNK vocabulary ID."""
    convert = getattr(tokenizer, "convert_tokens_to_ids", None)
    if not callable(convert):
        return False
    unk_id = getattr(tokenizer, "unk_token_id", None)
    raw_id = convert(token)
    return (
        isinstance(raw_id, int)
        and not isinstance(raw_id, bool)
        and raw_id >= 0
        and (unk_id is None or raw_id != unk_id)
    )


def _detect_thinking_style(tokenizer: Any) -> str:
    """Detect native thinking delimiter format ('gemma_channel' vs 'xml_think')."""
    if getattr(tokenizer, "eoc_token", None) == "<channel|>":
        return "gemma_channel"
    if _has_special_token(tokenizer, "<|channel>") and _has_special_token(
        tokenizer, "<channel|>"
    ):
        return "gemma_channel"
    return "xml_think"


def _resolve_think_end_token_id(tokenizer: Any) -> int | None:
    """Resolve thinking-end token ID: checks '</think>' first, then falls back to '<channel|>'."""
    convert = getattr(tokenizer, "convert_tokens_to_ids", None)
    if not callable(convert):
        return None
    unk_id = getattr(tokenizer, "unk_token_id", None)
    for token in _THINK_END_CANDIDATES:
        raw_id = convert(token)
        if (
            isinstance(raw_id, int)
            and not isinstance(raw_id, bool)
            and raw_id >= 0
            and (unk_id is None or raw_id != unk_id)
        ):
            return raw_id
    return None


def _build_thinking_close_ids(tokenizer: Any, think_end_id: int | None) -> list[int]:
    """Build forced thinking-close token IDs matching the tokenizer's native format."""
    if think_end_id is None:
        return list(tokenizer.encode("\n</think>\n\n", add_special_tokens=False))
    if _detect_thinking_style(tokenizer) == "gemma_channel":
        return list(tokenizer.encode("\n", add_special_tokens=False)) + [think_end_id]
    return [think_end_id] + list(tokenizer.encode("\n\n", add_special_tokens=False))


def _apply_chat_template(
    tokenizer: Any,
    messages: Sequence[dict[str, Any]],
    *,
    add_generation_prompt: bool,
    enable_thinking: bool = False,
) -> str:
    """Apply tokenizer chat template with fallback when `enable_thinking` is unsupported."""
    try:
        return tokenizer.apply_chat_template(
            list(messages),
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=enable_thinking,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            list(messages),
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )


def _extract_template_turn_suffix(
    full_text: str,
    answer_text: str,
    fallback_eos: str | None,
) -> str:
    """Extract the chat template's native assistant turn terminator (e.g. '<turn|>', '<|im_end|>')."""
    idx = full_text.rfind(answer_text)
    if idx != -1:
        suffix = full_text[idx + len(answer_text) :].rstrip("\r\n")
        if suffix:
            return suffix
    return fallback_eos or ""


def _build_chat_prompt_and_full(
    tokenizer: Any,
    prompt_msgs: Sequence[dict[str, Any]],
    answer_text: str,
    *,
    reasoning: str = "",
    enable_thinking: bool = False,
) -> tuple[str, str, str]:
    """Build model-native (prompt_text, full_text, think_prefix_text) for SFT & DPO.

    Supports both Gemma 4 channel-based thinking (`<|think|>` + `<|channel>thought\\n...\\n<channel|>`)
    and Qwen3 XML `<think>...</think>` formatting, while preserving the chat template's real
    turn-closing token (such as Gemma 4 `<turn|>`) whenever `add_generation_prompt=True` appends
    an empty thought stub (e.g. Gemma 4 / Qwen3 non-thinking mode).
    """
    from webnovel_tl.dataset import format_thinking_assistant_target

    style = _detect_thinking_style(tokenizer)
    prompt_text = _apply_chat_template(
        tokenizer,
        prompt_msgs,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )
    cleaned_reason = reasoning.strip()

    if enable_thinking and cleaned_reason:
        if style == "gemma_channel":
            full_msgs = [
                *prompt_msgs,
                {"role": "assistant", "reasoning": cleaned_reason, "content": answer_text},
            ]
            full_text = _apply_chat_template(
                tokenizer,
                full_msgs,
                add_generation_prompt=False,
                enable_thinking=True,
            )
            open_tag = "" if prompt_text.endswith("<|channel>thought\n") else "<|channel>thought\n"
            think_prefix = f"{prompt_text}{open_tag}{cleaned_reason}\n<channel|>"
            if not full_text.startswith(think_prefix):
                turn_suffix = _extract_template_turn_suffix(
                    full_text, answer_text, getattr(tokenizer, "eos_token", None)
                )
                full_text = f"{think_prefix}{answer_text}{turn_suffix}"
            return prompt_text, full_text, think_prefix

        target_text = format_thinking_assistant_target(
            cleaned_reason, answer_text, style="xml_think"
        )
        full_msgs = [*prompt_msgs, {"role": "assistant", "content": target_text}]
        full_text = _apply_chat_template(
            tokenizer,
            full_msgs,
            add_generation_prompt=False,
            enable_thinking=True,
        )
        if prompt_text.endswith("<think>\n") and target_text.startswith("<think>\n"):
            dup_prefix = prompt_text + "<think>\n"
            if full_text.startswith(dup_prefix):
                full_text = prompt_text + full_text[len(dup_prefix) :]
        open_tag = "" if prompt_text.endswith("<think>\n") else "<think>\n"
        think_prefix = f"{prompt_text}{open_tag}{cleaned_reason}\n</think>\n\n"
        if not full_text.startswith(prompt_text):
            turn_suffix = _extract_template_turn_suffix(
                full_text, answer_text, getattr(tokenizer, "eos_token", None)
            )
            target_suffix = (
                target_text[len("<think>\n") :]
                if prompt_text.endswith("<think>\n") and target_text.startswith("<think>\n")
                else target_text
            )
            full_text = prompt_text + target_suffix + turn_suffix
        return prompt_text, full_text, think_prefix

    full_msgs = [*prompt_msgs, {"role": "assistant", "content": answer_text}]
    full_text = _apply_chat_template(
        tokenizer,
        full_msgs,
        add_generation_prompt=False,
        enable_thinking=enable_thinking,
    )
    if not full_text.startswith(prompt_text):
        turn_suffix = _extract_template_turn_suffix(
            full_text, answer_text, getattr(tokenizer, "eos_token", None)
        )
        full_text = prompt_text + answer_text + turn_suffix
    return prompt_text, full_text, prompt_text


def _should_add_special_tokens(prompt_text: str, bos_token: str | None) -> bool:
    """Avoid double-BOS when a model chat template (e.g. Gemma 3/4) already emits bos_token."""
    if bos_token and prompt_text.startswith(bos_token):
        return False
    return True


def _tokenize_prompt_and_full(
    tokenizer: Any,
    prompt_text: str,
    full_text: str,
) -> tuple[list[int], list[int]]:
    """Tokenize (prompt_text, full_text) with double-BOS guard and guaranteed prefix alignment."""
    add_special = _should_add_special_tokens(
        prompt_text, getattr(tokenizer, "bos_token", None)
    )
    prompt_ids = list(
        tokenizer(prompt_text, add_special_tokens=add_special)["input_ids"]
    )
    full_ids = list(
        tokenizer(full_text, add_special_tokens=add_special)["input_ids"]
    )
    if full_ids[: len(prompt_ids)] != prompt_ids:
        suffix_ids = list(
            tokenizer(full_text[len(prompt_text) :], add_special_tokens=False)[
                "input_ids"
            ]
        )
        full_ids = prompt_ids + suffix_ids
    return prompt_ids, full_ids


def _load_pretrained_causal_lm(
    model_id: str,
    *,
    compute_dtype: Any,
    quantization_config: Any = None,
    revision: str | None = None,
    hf_token: str | None = None,
    trust_remote_code: bool = False,
) -> Any:
    """Load a causal/multimodal LM in full or quantized precision with loader fallback."""
    import transformers

    loader_names = (
        "AutoModelForCausalLM",
        "AutoModelForImageTextToText",
        "AutoModelForMultimodalLM",
    )
    candidates: list[tuple[str, Any]] = []
    for name in loader_names:
        cls = getattr(transformers, name, None)
        if cls is not None:
            candidates.append((name, cls))

    base_kwargs: dict[str, Any] = {
        "revision": revision,
        "device_map": "auto",
        "token": hf_token,
        "trust_remote_code": trust_remote_code,
    }
    if quantization_config is not None:
        base_kwargs["quantization_config"] = quantization_config

    last_err: ValueError | None = None
    for idx, (loader_name, loader_cls) in enumerate(candidates):
        try:
            try:
                return loader_cls.from_pretrained(model_id, dtype=compute_dtype, **base_kwargs)
            except TypeError as exc:
                if "dtype" not in str(exc):
                    raise
                return loader_cls.from_pretrained(
                    model_id, torch_dtype=compute_dtype, **base_kwargs
                )
        except ValueError as exc:
            last_err = exc
            if idx + 1 < len(candidates):
                next_name = candidates[idx + 1][0]
                print(
                    f"[model] {loader_name} rejected {model_id!r} ({exc}); "
                    f"falling back to {next_name}...",
                    flush=True,
                )
    if last_err is not None:
        raise last_err
    raise RuntimeError("No transformers AutoModel loader classes available")


def _load_4bit_model(
    model_id: str,
    *,
    quantization_config: Any,
    compute_dtype: Any,
    revision: str | None = None,
    hf_token: str | None = None,
    trust_remote_code: bool = False,
) -> Any:
    """Load 4-bit causal LM, falling back across image-text and multimodal auto loaders."""
    return _load_pretrained_causal_lm(
        model_id,
        compute_dtype=compute_dtype,
        quantization_config=quantization_config,
        revision=revision,
        hf_token=hf_token,
        trust_remote_code=trust_remote_code,
    )


def _estimate_model_params_billions(model_id: str) -> float | None:
    """Estimate total memory-resident parameter count (in billions) from a Hugging Face model ID."""
    text = str(model_id or "").strip()
    if not text:
        return None
    for pattern, footprint_b in _EDGE_PARAM_FOOTPRINT_B:
        if pattern.search(text):
            return footprint_b
    match = _PARAM_BILLIONS_RE.search(text)
    if match:
        val = float(match.group(1))
        if val > 0:
            return val
    return None


def _choose_inference_plan(
    *,
    total_vram_gb: float,
    est_params_b: float | None,
    has_adapter: bool = False,
    precision: str = "auto",
    merge_adapter: bool = True,
    num_rollouts: int = 1,
    max_prompt_batch_size: int = 0,
    max_seq_len: int = 2560,
    compute_capability_major: int = 8,
) -> InferencePlan:
    """Select bf16/fp16+merged vs 4-bit precision and safe multi-prompt batch size for a GPU."""
    prec_norm = str(precision or "auto").strip().lower()
    if prec_norm not in VALID_INFERENCE_PRECISIONS:
        raise ValueError(
            f"precision must be one of {sorted(VALID_INFERENCE_PRECISIONS)}, got {precision!r}"
        )
    if total_vram_gb <= 0:
        raise ValueError(f"total_vram_gb must be > 0, got {total_vram_gb}")
    if num_rollouts < 1:
        raise ValueError(f"num_rollouts must be >= 1, got {num_rollouts}")
    if max_prompt_batch_size < 0:
        raise ValueError(f"max_prompt_batch_size must be >= 0, got {max_prompt_batch_size}")
    if max_seq_len < 128:
        raise ValueError(f"max_seq_len must be >= 128, got {max_seq_len}")

    full_prec = "bf16" if compute_capability_major >= 8 else "fp16"
    if prec_norm == "auto":
        if est_params_b is not None and (est_params_b * 2.15 + 10.0) <= total_vram_gb:
            resolved_prec = full_prec
            use_4bit = False
        else:
            resolved_prec = "4bit"
            use_4bit = True
    elif prec_norm == "4bit":
        resolved_prec = "4bit"
        use_4bit = True
    else:
        resolved_prec = prec_norm
        use_4bit = False

    effective_params_b = est_params_b if est_params_b is not None else 12.0
    est_weights_gb = round(effective_params_b * (0.72 if use_4bit else 2.15), 2)
    free_kv_gb = max(0.0, total_vram_gb - est_weights_gb - 6.0)
    per_seq_gb = max(0.25, 0.55 * (effective_params_b / 12.0) * (max_seq_len / 2560.0))
    max_total_sequences = max(1, min(64, int(free_kv_gb / per_seq_gb)))

    auto_cap = 32 if num_rollouts == 1 else 16
    auto_prompt_bs = max(1, min(auto_cap, max_total_sequences // num_rollouts))
    prompt_batch_size = min(max_prompt_batch_size, 64) if max_prompt_batch_size > 0 else auto_prompt_bs
    should_merge = bool(has_adapter and merge_adapter and not use_4bit)

    return InferencePlan(
        precision=resolved_prec,
        use_4bit=use_4bit,
        merge_adapter=should_merge,
        max_total_sequences=max_total_sequences,
        prompt_batch_size=prompt_batch_size,
        est_params_b=est_params_b,
        est_weights_gb=est_weights_gb,
        total_vram_gb=round(total_vram_gb, 2),
    )


def _load_inference_model(
    model_id: str,
    *,
    plan: InferencePlan,
    adapter: str | None = None,
    revision: str | None = None,
    hf_token: str | None = None,
    trust_remote_code: bool = False,
) -> Any:
    """Load an inference model according to InferencePlan, merging LoRA into bf16/fp16 when safe."""
    import torch
    from transformers import BitsAndBytesConfig

    use_bf16 = (
        plan.precision == "bf16"
        or (plan.use_4bit and torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8)
    )
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16
    bnb_config = (
        BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=True,
        )
        if plan.use_4bit
        else None
    )
    model = _load_pretrained_causal_lm(
        model_id,
        compute_dtype=compute_dtype,
        quantization_config=bnb_config,
        revision=revision,
        hf_token=hf_token,
        trust_remote_code=trust_remote_code,
    )
    if adapter:
        from peft import PeftModel

        print(f"[adapter] Loading PEFT LoRA adapter from {adapter}...", flush=True)
        model = PeftModel.from_pretrained(model, adapter)
        if plan.merge_adapter and hasattr(model, "merge_and_unload"):
            print(
                f"[adapter] Merging LoRA adapter into {plan.precision} weights for fast inference...",
                flush=True,
            )
            model = model.merge_and_unload()
    _set_use_cache(model, True)
    model.eval()
    return model


def _left_pad_sequences(
    seqs: Sequence[Sequence[int]],
    pad_id: int,
) -> tuple[list[list[int]], list[list[int]]]:
    """Left-pad token sequences to uniform length for batched autoregressive generation."""
    if not seqs:
        return [], []
    max_len = max(len(s) for s in seqs)
    padded_ids: list[list[int]] = []
    attn_masks: list[list[int]] = []
    for seq in seqs:
        pad_len = max_len - len(seq)
        padded_ids.append(([pad_id] * pad_len) + list(seq))
        attn_masks.append(([0] * pad_len) + ([1] * len(seq)))
    return padded_ids, attn_masks


def _group_indices_by_length(lengths: Sequence[int], batch_size: int) -> list[list[int]]:
    """Group item indices into length-sorted batches (longest first) to minimize left-padding."""
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if not lengths:
        return []
    ordered = sorted(range(len(lengths)), key=lambda i: (-lengths[i], i))
    return [ordered[pos : pos + batch_size] for pos in range(0, len(ordered), batch_size)]


def _is_cuda_oom(exc: BaseException) -> bool:
    """Detect CUDA out-of-memory errors cleanly for automatic batch-size backoff."""
    name = type(exc).__name__.lower()
    if "outofmemory" in name:
        return True
    msg = str(exc).lower()
    return "out of memory" in msg and ("cuda" in msg or "cublas" in msg or "hip" in msg)


def _set_use_cache(model: Any, enabled: bool) -> None:
    """Set use_cache on both model.config and model.config.text_config (for Gemma 3/4)."""
    cfg = getattr(model, "config", None)
    if cfg is None:
        return
    if hasattr(cfg, "use_cache"):
        cfg.use_cache = enabled
    text_cfg = getattr(cfg, "text_config", None)
    if text_cfg is not None and hasattr(text_cfg, "use_cache"):
        text_cfg.use_cache = enabled


def _resolve_lora_rank_and_alpha(
    lora_r: int,
    lora_alpha: int | None,
) -> tuple[int, int]:
    """Validate LoRA rank and default lora_alpha to 2 * lora_r when unspecified."""
    if lora_r < 1:
        raise ValueError(f"--lora-r must be >= 1, got {lora_r}")
    resolved_alpha = (2 * lora_r) if lora_alpha is None else int(lora_alpha)
    if resolved_alpha < 1:
        raise ValueError(f"--lora-alpha must be >= 1, got {resolved_alpha}")
    return int(lora_r), resolved_alpha


def _is_multimodal_module_name(name: str) -> bool:
    lower = name.lower()
    return any(marker in lower for marker in _MULTIMODAL_MODULE_MARKERS) or any(
        sub in lower for sub in _MULTIMODAL_EXCLUDE_SUBSTRINGS
    )


def _resolve_lora_target_modules(
    model: Any,
    base_modules: Sequence[str] = DEFAULT_LORA_TARGET_MODULES,
) -> list[str] | str:
    """Return text-decoder-only LoRA target_modules (excluding vision/audio on multimodal backbones)."""
    leaf_targets = [str(m) for m in base_modules if str(m).strip()]
    if not leaf_targets:
        raise ValueError("base_modules must contain at least one target projection name")

    module_names: list[str] = []
    if hasattr(model, "named_modules") and callable(model.named_modules):
        module_names = [name for name, _ in model.named_modules() if name]

    cfg = getattr(model, "config", None)
    has_multimodal_cfg = (
        getattr(cfg, "vision_config", None) is not None
        or getattr(cfg, "audio_config", None) is not None
    )
    has_multimodal_submodules = has_multimodal_cfg or any(
        _is_multimodal_module_name(name) for name in module_names
    )
    if not has_multimodal_submodules:
        return leaf_targets

    leaf_set = set(leaf_targets)
    has_language_model_projections = any(
        ("language_model" in name.split("."))
        and not _is_multimodal_module_name(name)
        and (name.rsplit(".", 1)[-1] in leaf_set)
        for name in module_names
    )
    leaf_pat = "|".join(re.escape(m) for m in leaf_targets)
    excl_pat = "|".join(re.escape(s) for s in _MULTIMODAL_EXCLUDE_SUBSTRINGS)
    if has_language_model_projections:
        return rf"^(?!.*(?:{excl_pat}))(?:.*\.)?language_model\..*\.(?:{leaf_pat})$"
    return rf"^(?!.*(?:{excl_pat}))(?:.*\.)?(?:{leaf_pat})$"


def _prepare_kbit_model_for_training(
    model: Any,
    *,
    use_gradient_checkpointing: bool = True,
) -> Any:
    """Freeze base weights and enable activation checkpointing without fp32 embedding bloat.

    `peft.prepare_model_for_kbit_training` blindly upcasts every non-4bit bf16/fp16 parameter
    (including Gemma 4's ~7 GB frozen `embed_tokens_per_layer` + `embed_tokens` tables) to fp32,
    causing instant OOM on 24 GB GPUs. Keeping frozen base weights in their loaded compute dtype
    preserves full bf16 numerical stability while cutting VRAM by ~7 GB on Gemma-4-E4B-it.
    """
    for param in model.parameters():
        param.requires_grad = False

    if use_gradient_checkpointing:
        if hasattr(model, "enable_input_require_grads") and callable(
            model.enable_input_require_grads
        ):
            model.enable_input_require_grads()
        if hasattr(model, "activation_checkpointing_enable") and callable(
            model.activation_checkpointing_enable
        ):
            model.activation_checkpointing_enable(
                activation_checkpointing_kwargs={"use_reentrant": False}
            )
        elif hasattr(model, "gradient_checkpointing_enable") and callable(
            model.gradient_checkpointing_enable
        ):
            try:
                model.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )
            except TypeError:
                model.gradient_checkpointing_enable()
    return model


def _compute_masked_causal_lm_loss(
    model: Any,
    inputs: dict[str, Any],
    *,
    num_items_in_batch: Any = None,
) -> Any | None:
    """Compute exact causal LM cross-entropy over active (labels != -100) tokens only.

    Avoids materializing full-sequence `[B, T, V]` fp32 logits tensors on large-vocab models
    (e.g., Gemma 4's 262,144-token vocab where ~74% of SFT tokens are masked prompt tokens).
    Returns `None` when the model does not expose `.model` + `.lm_head` or `labels` is absent.
    """
    import torch
    import torch.nn.functional as F

    labels = inputs.get("labels")
    input_ids = inputs.get("input_ids")
    if labels is None or input_ids is None:
        return None

    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    backbone = getattr(base, "model", None)
    lm_head = getattr(base, "lm_head", None)
    if backbone is None or lm_head is None:
        return None

    backbone_kwargs: dict[str, Any] = {
        "input_ids": input_ids,
        "use_cache": False,
    }
    if "attention_mask" in inputs and inputs["attention_mask"] is not None:
        backbone_kwargs["attention_mask"] = inputs["attention_mask"]

    outputs = backbone(**backbone_kwargs)
    hidden = outputs.last_hidden_state if hasattr(outputs, "last_hidden_state") else outputs[0]

    shift_hidden = hidden[:, :-1, :]
    shift_labels = labels[:, 1:]
    active_mask = shift_labels.ne(-100)
    if not bool(active_mask.any().item()):
        return hidden.sum() * 0.0

    active_hidden = shift_hidden[active_mask]
    active_labels = shift_labels[active_mask]
    logits = lm_head(active_hidden)

    cfg = getattr(base, "config", None)
    text_cfg = (
        cfg.get_text_config()
        if (cfg is not None and hasattr(cfg, "get_text_config") and callable(cfg.get_text_config))
        else getattr(cfg, "text_config", cfg)
    )
    softcap = getattr(text_cfg, "final_logit_softcapping", None)
    if softcap is not None:
        logits = torch.tanh(logits / softcap) * softcap

    if num_items_in_batch is not None:
        return F.cross_entropy(logits.float(), active_labels, reduction="sum") / num_items_in_batch
    return F.cross_entropy(logits.float(), active_labels, reduction="mean")
