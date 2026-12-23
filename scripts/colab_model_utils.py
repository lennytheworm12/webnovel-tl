#!/usr/bin/env python3
"""Shared 4-bit model loading, tokenization, and multimodal LoRA helpers for Colab scripts."""

from __future__ import annotations

import os
import re
from typing import Any, Sequence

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
        "quantization_config": quantization_config,
        "device_map": "auto",
        "token": hf_token,
        "trust_remote_code": trust_remote_code,
    }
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
