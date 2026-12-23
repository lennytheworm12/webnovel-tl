"""Unit tests for v6 thinking-native dual-lane SFT formatting and CLI/distill helpers."""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path
from typing import Any, Mapping

import pytest

from webnovel_tl.dataset import SFTExample, assert_valid_sft_example, dump_sft_jsonl, load_sft_jsonl
from webnovel_tl.ir import GlossaryEntry

_ROOT = Path(__file__).resolve().parents[1]


def _load_script(name: str) -> Any:
    path = _ROOT / "scripts" / name
    spec = importlib.util.spec_from_file_location(name.removesuffix(".py"), path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _FakeQwen3Tokenizer:
    """Mimics Qwen3 apply_chat_template: add_gen appends <|im_start|>assistant\\n (no <think>)."""

    eos_token = "<|im_end|>"

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = False,
        enable_thinking: bool = False,
    ) -> str:
        assert tokenize is False
        parts: list[str] = []
        for msg in messages:
            parts.append(f"<|im_start|>{msg['role']}\n{msg['content']}<|im_end|>\n")
        if add_generation_prompt:
            suffix = "<|im_start|>assistant\n" if enable_thinking else "<|im_start|>assistant\n<think>\n\n</think>\n\n"
            parts.append(suffix)
        return "".join(parts)


class _FakePreOpenedThinkTokenizer:
    """Mimics a chat template whose generation prompt pre-opens '<think>\\n'."""

    eos_token = "<|im_end|>"

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = False,
        enable_thinking: bool = False,
    ) -> str:
        assert tokenize is False
        parts: list[str] = []
        for msg in messages:
            parts.append(f"<|im_start|>{msg['role']}\n{msg['content']}<|im_end|>\n")
        if add_generation_prompt:
            parts.append("<|im_start|>assistant\n<think>\n" if enable_thinking else "<|im_start|>assistant\n")
        return "".join(parts)


def test_train_qlora_dual_lane_training_texts_and_syntax() -> None:
    src = (_ROOT / "scripts" / "train_qlora_colab.py").read_text(encoding="utf-8")
    ast.parse(src)
    assert "--thinking-mode" in src
    assert "thinking_v6" in src

    ood_src = (_ROOT / "scripts" / "run_ood_colab_eval.py").read_text(encoding="utf-8")
    ast.parse(ood_src)
    assert "--concise-thinking" in ood_src
    assert "[think-summary]" in ood_src

    mod = _load_script("train_qlora_colab.py")
    tok = _FakeQwen3Tokenizer()
    preopen_tok = _FakePreOpenedThinkTokenizer()

    non_think_ex = SFTExample(
        example_id="v5_01",
        source="seed",
        system_prompt="SYS",
        user_prompt="USR",
        assistant_response="[1] Hello.",
        paragraph_count=1,
        active_glossary_count=0,
    )
    prompt_off, full_off = mod._build_training_texts(tok, non_think_ex, thinking_mode=False)
    assert prompt_off.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    assert full_off.startswith(prompt_off)
    assert full_off[len(prompt_off) :] == "[1] Hello.<|im_end|>"

    # Thinking mode rejects empty reasoning cleanly
    with pytest.raises(ValueError, match="empty reasoning"):
        mod._build_training_texts(tok, non_think_ex, thinking_mode=True)

    think_ex = SFTExample(
        example_id="v6_01",
        source="distill_v6",
        system_prompt="SYS",
        user_prompt="USR",
        assistant_response="[1] Hello.",
        paragraph_count=1,
        active_glossary_count=0,
        reasoning="Speakers: calm greeting.",
    )
    prompt_on, full_on = mod._build_training_texts(tok, think_ex, thinking_mode=True)
    assert prompt_on.endswith("<|im_start|>assistant\n")
    assert full_on.startswith(prompt_on)
    completion = full_on[len(prompt_on) :]
    assert completion.startswith("<think>\nSpeakers: calm greeting.\n</think>\n\n[1] Hello.")

    # Pre-opened <think>\n generation prompt deduplicates leading <think>\n cleanly
    pre_prompt, pre_full = mod._build_training_texts(preopen_tok, think_ex, thinking_mode=True)
    assert pre_prompt.endswith("<think>\n")
    assert pre_full.startswith(pre_prompt)
    assert pre_full.count("<think>") == 1
    assert pre_full[len(pre_prompt) :].startswith("Speakers: calm greeting.\n</think>\n\n[1] Hello.")


@pytest.mark.parametrize(
    ("name", "raw_reply", "expected_count", "expect_ok", "expected_err_sub"),
    [
        (
            "valid_concise",
            "<think>\nSpeakers: Yujin opens door.\nGlossary: 유진->Yujin.\n</think>\n\n[1] Yujin opened the door.",
            1,
            True,
            "",
        ),
        (
            "missing_think",
            "[1] Yujin opened the door.",
            1,
            False,
            "missing <think>",
        ),
        (
            "empty_think",
            "<think>   </think>\n[1] Yujin opened the door.",
            1,
            False,
            "empty <think>",
        ),
        (
            "nested_think_in_answer",
            "<think>\nPlan.\n</think>\n[1] Yujin said </think> quietly.",
            1,
            False,
            "nested or trailing",
        ),
        (
            "too_long_words",
            "<think>\n" + ("word " * 310) + "\n</think>\n[1] Yujin opened the door.",
            1,
            False,
            "too long",
        ),
        (
            "numbering_drift",
            "<think>\nPlan.\n</think>\n[1] Only one paragraph returned.",
            2,
            False,
            "numbering drift",
        ),
    ],
)
def test_parse_thinking_distill_output(
    name: str,
    raw_reply: str,
    expected_count: int,
    expect_ok: bool,
    expected_err_sub: str,
) -> None:
    src = (_ROOT / "scripts" / "distill_v6_thinking.py").read_text(encoding="utf-8")
    ast.parse(src)
    mod = _load_script("distill_v6_thinking.py")

    reasoning, paras, errors = mod.parse_thinking_distill_output(raw_reply, expected_count)
    if expect_ok:
        assert errors == [], name
        assert reasoning
        assert len(paras) == expected_count
    else:
        assert any(expected_err_sub in e for e in errors), (name, errors)


def test_distill_thinking_scene_keeps_clean_chunks_and_preserves_prod_prompt() -> None:
    mod = _load_script("distill_v6_thinking.py")
    seen_teacher_sys: list[str] = []
    seen_teacher_usr: list[str] = []

    class _FakeTeacher:
        def complete(self, system_prompt: str, user_prompt: str) -> str:
            seen_teacher_sys.append(system_prompt)
            seen_teacher_usr.append(user_prompt)
            if "첫째" in user_prompt:
                return (
                    "<think>\n"
                    "- Speakers & Pronouns: Yujin is the subject.\n"
                    "- Glossary & Terms: 유진 -> Yujin.\n"
                    "- Idioms, Honorifics & Tone: crisp past tense.\n"
                    "</think>\n\n"
                    "[1] Yujin opened the heavy iron door calmly.\n"
                    "[2] Rain fell across the courtyard."
                )
            if "셋째" in user_prompt:
                # Drops glossary term '유진 -> Yujin' -> should fail hard gates
                return (
                    "<think>\n"
                    "- Speakers & Pronouns: Yujin sits inside.\n"
                    "</think>\n\n"
                    "[1] Eugene sat down quietly.\n"
                    "[2] Night settled over the hall."
                )
            # Missing <think> -> dropped_parse
            return "[1] Shadows crept across the cold courtyard."

    class _FakeJudge:
        def decide(self, input_text: str, questions: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
            assert "cross_chunk_continuity" in questions
            return {
                "cross_chunk_continuity": {"type": "score", "score": 3.5},
                "english_fluency": {"type": "score", "score": 3.5},
                "dialogue_voice": {"type": "score", "score": 3.0},
                "completeness_subtext": {"type": "score", "score": 3.5},
            }

    ko_paras = [
        "첫째 문단에서 유진은 철문을 열었습니다.",
        "둘째 문단에서 마당에 비가 내렸습니다.",
        "셋째 문단에서 유진은 자리에 앉았습니다.",
        "넷째 문단에서 밤이 깊어졌습니다.",
        "다섯째 문단에서 그림자가 길게 졌습니디.",
    ]
    exs, stats = mod.distill_thinking_scene(
        "scene_v6",
        "nykh",
        ko_paras,
        tl_backend=_FakeTeacher(),
        judge_backend=_FakeJudge(),
        min_reward=80.0,
        max_chunk_chars=1000,
        max_chunk_paragraphs=2,
        rolling_tail_paragraphs=2,
        glossary=(GlossaryEntry(source="유진", target="Yujin", category="character", notes="Male"),),
    )
    assert stats["total_chunks"] == 3
    assert stats["kept"] == 1
    assert stats["dropped_gates"] == 1
    assert stats["dropped_parse"] == 1
    assert len(exs) == 1
    ex = exs[0]
    assert_valid_sft_example(ex)
    # Zero train/eval prompt drift: stored prompt uses production concise hint, NOT teacher addendum
    assert "Thinking Output Format (MANDATORY" in seen_teacher_sys[0]
    assert "Thinking Output Format (MANDATORY" not in ex.system_prompt
    assert "Keep internal reasoning concise" in ex.system_prompt
    assert "Speakers & Pronouns:" in ex.reasoning
    assert "<think>" not in ex.reasoning

    # Chunk 1 received rolling tail from Chunk 0
    assert "Recent Translated Context" in seen_teacher_usr[1]
    assert "Rain fell across the courtyard." in seen_teacher_usr[1]

    # Roundtrip through dataset JSONL
    reloaded = load_sft_jsonl(dump_sft_jsonl(exs))
    assert reloaded == tuple(exs)


def test_gemini_bench_transient_timeout_detection() -> None:
    mod = _load_script("run_gemini_bench.py")
    assert mod._is_transient_error(RuntimeError("Request timed out.")) is True
    assert mod._is_transient_error(TimeoutError("read operation timed out")) is True
    assert mod._is_transient_error(RuntimeError("403 payment_required")) is False
