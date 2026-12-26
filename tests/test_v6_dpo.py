"""Unit tests for Gemini Decision 2 default and Stage 3 dual-lane DPO pipeline."""

from __future__ import annotations

import ast
import importlib.util
import json
from pathlib import Path
from typing import Any, Mapping

import pytest

from webnovel_tl import (
    ChunkContext,
    GlossaryEntry,
    PreferencePair,
    SourceLang,
    dump_dpo_jsonl,
    load_dpo_jsonl,
)
from webnovel_tl.rl_env import PreferenceVerificationError
from webnovel_tl.judge import (
    DEFAULT_DECISION_MODEL,
    GeminiDecisionBackend,
    _is_transient_decision_error,
)

_ROOT = Path(__file__).resolve().parents[1]


def _load_script(name: str) -> Any:
    path = _ROOT / "scripts" / name
    spec = importlib.util.spec_from_file_location(name.removesuffix(".py"), path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_decision_2_default_and_transient_timeout_retry() -> None:
    assert DEFAULT_DECISION_MODEL == "gemini-decision-2"
    assert _is_transient_decision_error(RuntimeError("Request timed out.")) is True
    assert _is_transient_error_msg("429 Resource Exhausted") is True

    calls: list[dict[str, Any]] = []

    class _FakeUsage:
        total_input_tokens = 120

    class _FakeResp:
        usage = _FakeUsage()
        answers = {"ok": {"type": "noul", "noul": 0.9, "confidence": 0.9}}

    class _FakeDecisions:
        def create(self, *, model: str, input: str, questions: Mapping[str, Any]) -> Any:
            calls.append({"model": model, "input": input, "questions": dict(questions)})
            if len(calls) == 1:
                raise RuntimeError("read operation timed out")
            return _FakeResp()

    class _FakeClient:
        decisions = _FakeDecisions()

    sleeps: list[float] = []
    backend = GeminiDecisionBackend(_FakeClient(), backoff_base_s=0.1, sleep_fn=sleeps.append)
    assert backend.model == "gemini-decision-2"
    out = backend.decide("test input", {"ok": {"type": "noul"}})
    assert out["ok"]["noul"] == 0.9
    assert len(calls) == 2
    assert sleeps == [0.1]
    assert backend.total_input_tokens == 120


def _is_transient_error_msg(msg: str) -> bool:
    return _is_transient_decision_error(RuntimeError(msg))


def test_build_dpo_prompts_serialization_pov_and_leakage() -> None:
    src = (_ROOT / "scripts" / "build_dpo_prompts.py").read_text(encoding="utf-8")
    ast.parse(src)
    mod = _load_script("build_dpo_prompts.py")

    assert mod.first_person_ratio(["그는 검을 들었다.", "바람이 불었다."]) == 0.0
    assert mod.first_person_ratio(["나는 검을 들었다.", "바람이 불었다."]) == 0.5

    ctx = ChunkContext(
        case_id="seed_case",
        chunk_index=1,
        source_paragraphs=("유진은 안마당을 살폈다.", "서연이 고개를 끄덕였다."),
        prev_tail=("A lantern flickered in the rain.",),
        glossary=(GlossaryEntry(source="유진", target="Yujin", category="character", notes="Male"),),
        prev_summary="At the forge.",
        source_lang=SourceLang.KO,
        genre="murim",
    )
    payload = mod.serialize_chunk_context(ctx, domain="webnovel_seed")
    restored, domain = mod.deserialize_chunk_context(payload)
    assert restored == ctx
    assert domain == "webnovel_seed"

    mod.assert_no_prompt_leakage([(ctx, domain)], ["전혀 다른 홀드아웃 문장입니다."])
    with pytest.raises(ValueError, match="Eval leakage detected"):
        mod.assert_no_prompt_leakage([(ctx, domain)], ["유진은 안마당을 살폈다."])


def test_generate_dpo_rollouts_helpers_and_syntax() -> None:
    src = (_ROOT / "scripts" / "generate_dpo_rollouts_colab.py").read_text(encoding="utf-8")
    ast.parse(src)
    mod = _load_script("generate_dpo_rollouts_colab.py")

    # Natural </think> close before padding and eos
    ids, forced = mod._extract_phase1_reasoning(
        [10, 11, 12, 999, 2, 0, 0],
        think_end_id=999,
        eos_id=2,
        pad_id=0,
    )
    assert ids == [10, 11, 12]
    assert forced is False

    # Missing </think> -> forced close with pad/eos trimmed
    ids2, forced2 = mod._extract_phase1_reasoning(
        [10, 11, 12, 0, 0],
        think_end_id=999,
        eos_id=2,
        pad_id=0,
    )
    assert ids2 == [10, 11, 12]
    assert forced2 is True

    padded, masks = mod._left_pad_sequences([[1, 2], [3, 4, 5, 6]], pad_id=0)
    assert padded == [[0, 0, 1, 2], [3, 4, 5, 6]]
    assert masks == [[0, 0, 1, 1], [1, 1, 1, 1]]

    assert mod._split_rollout_budgets(4, [280, 512]) == [(280, 2), (512, 2)]
    assert mod._clean_reasoning_text("<think>  Plan here.\n</think>") == "Plan here."


def test_score_dpo_rollouts_dual_lane() -> None:
    src = (_ROOT / "scripts" / "score_dpo_rollouts.py").read_text(encoding="utf-8")
    ast.parse(src)
    mod = _load_script("score_dpo_rollouts.py")

    class _FakeJudge:
        def decide(self, input_text: str, questions: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
            if "inner courtyard" in input_text:
                return {
                    "cross_chunk_continuity": {"type": "score", "score": 3.5},
                    "english_fluency": {"type": "score", "score": 3.5},
                    "dialogue_voice": {"type": "score", "score": 3.5},
                    "completeness_subtext": {"type": "score", "score": 3.5},
                }
            return {
                "cross_chunk_continuity": {"type": "score", "score": 1.5},
                "english_fluency": {"type": "score", "score": 2.0},
                "dialogue_voice": {"type": "score", "score": 2.0},
                "completeness_subtext": {"type": "score", "score": 2.0},
            }

    record = {
        "case_id": "seed_01",
        "chunk_index": 0,
        "domain": "webnovel_seed",
        "source_paragraphs": ["유진은 조용히 안마당을 살폈다."],
        "prev_tail": [],
        "glossary": [{"source": "유진", "target": "Yujin", "category": "character", "notes": "Male"}],
        "prev_summary": "",
        "source_lang": "ko",
        "genre": "murim",
        "rollouts": [
            {
                "raw_answer": "[1] Yujin quietly surveyed the inner courtyard.",
                "reasoning": "Subject is Yujin (3rd person); 안마당 = inner courtyard.",
                "think_tokens": 120,
                "forced_close": False,
                "budget": 280,
            },
            {
                "raw_answer": "[1] I quietly looked around the massage hall.",
                "reasoning": "Long rambling reasoning hitting cap.",
                "think_tokens": 512,
                "forced_close": True,
                "budget": 512,
            },
        ],
    }

    think_pair, think_stats = mod.score_prompt_rollouts(
        record,
        judge_backend=_FakeJudge(),
        thinking_mode=True,
        concise_thinking_hint=True,
        min_margin=5.0,
    )
    assert think_pair is not None
    assert think_pair.thinking_mode is True
    assert "Keep internal reasoning concise" in think_pair.system_prompt
    assert "inner courtyard" in think_pair.chosen
    assert "안마당 = inner courtyard" in think_pair.chosen_reasoning
    assert think_stats["chosen_tok"] == 120
    assert think_stats["rejected_forced"] is True

    reloaded = load_dpo_jsonl(dump_dpo_jsonl([think_pair]))
    assert reloaded == [think_pair]

    off_pair, _ = mod.score_prompt_rollouts(
        record,
        judge_backend=_FakeJudge(),
        thinking_mode=False,
        concise_thinking_hint=False,
        min_margin=5.0,
    )
    assert off_pair is not None
    assert off_pair.thinking_mode is False
    assert off_pair.chosen_reasoning == ""


def test_train_dpo_colab_texts_and_loss() -> None:
    src = (_ROOT / "scripts" / "train_dpo_colab.py").read_text(encoding="utf-8")
    ast.parse(src)
    mod = _load_script("train_dpo_colab.py")

    class _FakeTok:
        eos_token = "<|im_end|>"

        def __call__(self, text: str, *, add_special_tokens: bool = False) -> dict[str, list[int]]:
            return {"input_ids": [ord(ch) for ch in text]}

        def apply_chat_template(
            self,
            messages: list[dict[str, str]],
            *,
            tokenize: bool = False,
            add_generation_prompt: bool = False,
            enable_thinking: bool = False,
        ) -> str:
            parts = [f"<|{m['role']}|>{m['content']}<|end|>" for m in messages]
            if add_generation_prompt:
                parts.append("<|assistant|>" if enable_thinking else "<|assistant|><think>\n\n</think>")
            return "".join(parts)

    tok = _FakeTok()
    pair = PreferencePair(
        case_id="c",
        chunk_index=0,
        system_prompt="SYS",
        user_prompt="USR",
        chosen="[1] Good.",
        rejected="[1] Bad.",
        chosen_reward=88.0,
        rejected_reward=55.0,
        rejected_violations=("glossary_miss",),
        chosen_reasoning="Good plan.",
        rejected_reasoning="Bad plan.",
        thinking_mode=True,
    )

    p_on, c_on, r_on = mod._build_dpo_training_texts(tok, pair, thinking_mode=True)
    assert p_on.endswith("<|assistant|>")
    assert c_on.startswith(p_on + "<think>\nGood plan.\n</think>\n\n[1] Good.")
    assert r_on.startswith(p_on + "<think>\nBad plan.\n</think>\n\n[1] Bad.")

    p_off, c_off, r_off = mod._build_dpo_training_texts(tok, pair, thinking_mode=False)
    assert p_off.endswith("<think>\n\n</think>")
    assert c_off.startswith(p_off + "[1] Good.")
    assert r_off.startswith(p_off + "[1] Bad.")

    torch = pytest.importorskip("torch")
    pi_c = torch.tensor(-10.0, requires_grad=True)
    pi_r = torch.tensor(-12.0, requires_grad=True)
    loss, metrics = mod.compute_dpo_loss(
        pi_c, pi_r, -10.0, -12.0, beta=0.1, nll_weight=0.05, chosen_token_count=10
    )
    loss.backward()
    assert metrics["reward_margin"] == pytest.approx(0.0, abs=1e-6)
    # Increasing chosen logp lowers loss -> negative gradient; decreasing rejected logp lowers loss -> positive gradient
    assert float(pi_c.grad.item()) < 0.0
    assert float(pi_r.grad.item()) > 0.0


def test_export_gguf_colab_templates_and_syntax() -> None:
    src = (_ROOT / "scripts" / "export_gguf_colab.py").read_text(encoding="utf-8")
    ast.parse(src)
    mod = _load_script("export_gguf_colab.py")

    mf_on = mod.render_ollama_modelfile("webnovel-qwen3-8b-Q4_K_M.gguf", thinking_mode=True)
    assert "FROM ./webnovel-qwen3-8b-Q4_K_M.gguf" in mf_on
    assert "PARAMETER temperature 0.6" in mf_on
    assert "PARAMETER top_p 0.95" in mf_on
    assert "PARAMETER repeat_penalty 1.08" in mf_on

    mf_off = mod.render_ollama_modelfile("webnovel-qwen3-8b-Q4_K_M.gguf", thinking_mode=False)
    assert "PARAMETER temperature 0.2" in mf_off

    readme = mod.render_local_8gb_readme(
        "webnovel-qwen3-8b-Q4_K_M.gguf",
        model_name="webnovel-qwen3-8b",
        thinking_mode=True,
    )
    assert "webnovel-tl translate-book" in readme
    assert "--thinking --concise-thinking" in readme
    assert "llama-server -m ./webnovel-qwen3-8b-Q4_K_M.gguf" in readme


def test_preference_pair_mask_think_loss_invariants_and_roundtrip() -> None:
    pair = PreferencePair(
        case_id="cb_01",
        chunk_index=0,
        system_prompt="SYS",
        user_prompt="USR",
        chosen="[1] Frontier crisp prose.",
        rejected="[1] Base clunky prose.",
        chosen_reward=84.5,
        rejected_reward=54.0,
        rejected_violations=(),
        chosen_reasoning="Keep 3rd person; resolve idiom cleanly.",
        rejected_reasoning="Keep 3rd person; resolve idiom cleanly.",
        thinking_mode=True,
        mask_think_loss=True,
    )
    reloaded = load_dpo_jsonl(dump_dpo_jsonl([pair]))
    assert reloaded == [pair]
    assert '"mask_think_loss": true' in dump_dpo_jsonl([pair])

    # Backward compatibility with legacy JSONL omitting mask_think_loss
    legacy_line = json.dumps(
        {
            "case_id": "old_01",
            "chunk_index": 0,
            "system_prompt": "SYS",
            "user_prompt": "USR",
            "chosen": "[1] Good.",
            "rejected": "[1] Bad.",
            "chosen_reward": 70.0,
            "rejected_reward": 50.0,
            "rejected_violations": [],
            "thinking_mode": True,
            "chosen_reasoning": "Plan A.",
            "rejected_reasoning": "Plan B.",
        }
    )
    legacy_loaded = load_dpo_jsonl(legacy_line)
    assert len(legacy_loaded) == 1
    assert legacy_loaded[0].mask_think_loss is False

    # Reject thinking_mode=False when mask_think_loss=True
    bad_off = PreferencePair(
        case_id="cb_bad1",
        chunk_index=0,
        system_prompt="SYS",
        user_prompt="USR",
        chosen="[1] A.",
        rejected="[1] B.",
        chosen_reward=80.0,
        rejected_reward=50.0,
        rejected_violations=(),
        chosen_reasoning="Plan.",
        rejected_reasoning="Plan.",
        thinking_mode=False,
        mask_think_loss=True,
    )
    with pytest.raises(PreferenceVerificationError, match="mask_think_loss requires thinking_mode=True"):
        dump_dpo_jsonl([bad_off])

    # Reject mismatched reasoning when mask_think_loss=True
    bad_diff = PreferencePair(
        case_id="cb_bad2",
        chunk_index=0,
        system_prompt="SYS",
        user_prompt="USR",
        chosen="[1] A.",
        rejected="[1] B.",
        chosen_reward=80.0,
        rejected_reward=50.0,
        rejected_violations=(),
        chosen_reasoning="Plan A.",
        rejected_reasoning="Plan B.",
        thinking_mode=True,
        mask_think_loss=True,
    )
    with pytest.raises(PreferenceVerificationError, match="chosen_reasoning == rejected_reasoning"):
        dump_dpo_jsonl([bad_diff])


def test_train_dpo_colab_encode_answer_masked() -> None:
    mod = _load_script("train_dpo_colab.py")

    class _CharTok:
        eos_token = "<|im_end|>"

        def __call__(self, text: str, *, add_special_tokens: bool = False) -> dict[str, list[int]]:
            return {"input_ids": [ord(ch) for ch in text]}

        def apply_chat_template(
            self,
            messages: list[dict[str, str]],
            *,
            tokenize: bool = False,
            add_generation_prompt: bool = False,
            enable_thinking: bool = False,
        ) -> str:
            parts = [f"<|{m['role']}|>{m['content']}<|end|>" for m in messages]
            if add_generation_prompt:
                parts.append("<|assistant|>")
            return "".join(parts)

    tok = _CharTok()
    masked_pair = PreferencePair(
        case_id="m",
        chunk_index=0,
        system_prompt="SYS",
        user_prompt="USR",
        chosen="[1] Frontier line.",
        rejected="[1] Base line.",
        chosen_reward=85.0,
        rejected_reward=52.0,
        rejected_violations=(),
        chosen_reasoning="Shared concise plan.",
        rejected_reasoning="Shared concise plan.",
        thinking_mode=True,
        mask_think_loss=True,
    )
    enc = mod._encode_dpo_pair(tok, masked_pair, thinking_mode=True)
    assert enc["mask_think_loss"] is True
    start = enc["loss_start_len"]
    expected_prefix = "<|system|>SYS<|end|><|user|>USR<|end|><|assistant|><think>\nShared concise plan.\n</think>\n\n"
    assert start == len(expected_prefix)
    assert enc["chosen_ids"][:start] == enc["rejected_ids"][:start]
    assert "".join(chr(x) for x in enc["chosen_ids"][start:]).startswith("[1] Frontier line.")
    assert "".join(chr(x) for x in enc["rejected_ids"][start:]).startswith("[1] Base line.")


def test_build_dpo_prompts_preserve_and_pov_filter(tmp_path: Path) -> None:
    mod = _load_script("build_dpo_prompts.py")
    existing_ctx = ChunkContext(
        case_id="bryan_s1_row0",
        chunk_index=0,
        source_paragraphs=("유진은 조용히 문을 열었다.", "바람이 불었다."),
        glossary=(),
        source_lang=SourceLang.KO,
        genre="literary_fiction",
    )
    existing_path = tmp_path / "existing.jsonl"
    existing_path.write_text(
        json.dumps(mod.serialize_chunk_context(existing_ctx, domain="bryan_fiction"), ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    preserved, skip_keys, skip_norms = mod._load_preserved_prompts(existing_path)
    assert len(preserved) == 1
    assert ("bryan_s1_row0", 0) in skip_keys

    rows = [
        {"id": "row0", "ko": "유진은 조용히 문을 열었다.\n\n바람이 불었다.", "en": ""},
        {"id": "row1", "ko": "나는 오늘 시장에 갔다.\n\n내가 고른 사과가 달았다.", "en": ""},
        {"id": "row2", "ko": "철수는 대장간으로 들어갔다.\n\n불꽃이 타올랐다.", "en": ""},
    ]
    added = mod._collect_bryan_prompts(
        [("s1", rows)],
        holdout_norm=set(),
        domain_glossary=(),
        max_chunks=10,
        max_first_person_ratio=0.25,
        skip_keys=skip_keys,
        skip_norms=skip_norms,
    )
    assert len(added) == 1
    assert added[0][0].case_id == "bryan_s1_row2"


def test_distill_frontier_and_mixed_dpo_scoring() -> None:
    distill_src = (_ROOT / "scripts" / "distill_v6_r2_frontier.py").read_text(encoding="utf-8")
    ast.parse(distill_src)
    distill_mod = _load_script("distill_v6_r2_frontier.py")
    score_mod = _load_script("score_dpo_rollouts.py")

    class _FakeTL:
        def complete(self, sys_p: str, usr_p: str) -> str:
            return "[1] Yujin quietly surveyed the inner courtyard."

    class _FakeJudge:
        def decide(self, input_text: str, questions: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
            if "inner courtyard" in input_text:
                return {
                    "cross_chunk_continuity": {"type": "score", "score": 3.5},
                    "english_fluency": {"type": "score", "score": 3.5},
                    "dialogue_voice": {"type": "score", "score": 3.5},
                    "completeness_subtext": {"type": "score", "score": 3.5},
                }
            if "wooden veranda" in input_text:
                return {
                    "cross_chunk_continuity": {"type": "score", "score": 2.0},
                    "english_fluency": {"type": "score", "score": 2.0},
                    "dialogue_voice": {"type": "score", "score": 2.0},
                    "completeness_subtext": {"type": "score", "score": 2.0},
                }
            return {
                "cross_chunk_continuity": {"type": "score", "score": 1.0},
                "english_fluency": {"type": "score", "score": 1.0},
                "dialogue_voice": {"type": "score", "score": 1.0},
                "completeness_subtext": {"type": "score", "score": 1.0},
            }

    ctx = ChunkContext(
        case_id="mix_01",
        chunk_index=0,
        source_paragraphs=("유진은 조용히 안마당을 살폈다.",),
        glossary=(GlossaryEntry(source="유진", target="Yujin", category="character", notes="Male"),),
        source_lang=SourceLang.KO,
        genre="murim",
    )
    frontier_rec = distill_mod.distill_frontier_prompt(
        ctx, domain="webnovel_seed", tl_backend=_FakeTL(), judge_backend=_FakeJudge()
    )
    assert frontier_rec["hard_gates_passed"] is True
    assert frontier_rec["total_reward"] > 80.0

    rollout_record = {
        "case_id": "mix_01",
        "chunk_index": 0,
        "domain": "webnovel_seed",
        "source_paragraphs": ["유진은 조용히 안마당을 살폈다."],
        "prev_tail": [],
        "glossary": [{"source": "유진", "target": "Yujin", "category": "character", "notes": "Male"}],
        "prev_summary": "",
        "source_lang": "ko",
        "genre": "murim",
        "rollouts": [
            {
                "raw_answer": "[1] Yujin quietly checked the wooden veranda.",
                "reasoning": "Natural close plan on Yujin.",
                "think_tokens": 180,
                "forced_close": False,
                "budget": 280,
            },
            {
                "raw_answer": "[1] Someone quietly looked at the floor.",
                "reasoning": "Forced noisy plan.",
                "think_tokens": 512,
                "forced_close": True,
                "budget": 512,
            },
        ],
    }

    emitted, stats = score_mod.score_prompt_rollouts_mixed(
        rollout_record,
        frontier_record=frontier_rec,
        judge_backend=_FakeJudge(),
        thinking_mode=True,
        concise_thinking_hint=True,
        min_frontier_reward=72.0,
        min_frontier_margin=10.0,
        onpolicy_min_margin=8.0,
    )
    assert stats["has_cross_basin"] is True
    assert stats["has_on_policy"] is True
    assert len(emitted) == 2

    cb, onp = emitted[0], emitted[1]
    assert cb.mask_think_loss is True
    assert "inner courtyard" in cb.chosen
    assert "wooden veranda" in cb.rejected
    assert cb.chosen_reasoning == cb.rejected_reasoning == "Natural close plan on Yujin."

    assert onp.mask_think_loss is False
    assert "wooden veranda" in onp.chosen
    assert onp.chosen_reasoning == "Natural close plan on Yujin."
    assert onp.rejected_reasoning == "Forced noisy plan."


@pytest.mark.parametrize(
    ("num_rollouts", "max_batch_size", "expected"),
    [
        (8, 0, [8]),
        (8, 8, [8]),
        (8, 12, [8]),
        (8, 4, [4, 4]),
        (7, 3, [3, 3, 1]),
        (1, 4, [1]),
    ],
)
def test_plan_rollout_batches(num_rollouts: int, max_batch_size: int, expected: list[int]) -> None:
    mod = _load_script("generate_dpo_rollouts_colab.py")
    assert mod._plan_rollout_batches(num_rollouts, max_batch_size) == expected
    with pytest.raises(ValueError, match="num_rollouts"):
        mod._plan_rollout_batches(0, 4)


@pytest.mark.parametrize(
    ("prompt_text", "bos_token", "expected"),
    [
        ("<bos><start_of_turn>user\nHi", "<bos>", False),
        ("<start_of_turn>user\nHi", "<bos>", True),
        ("Hello", None, True),
        ("Hello", "", True),
    ],
)
def test_should_add_special_tokens(prompt_text: str, bos_token: str | None, expected: bool) -> None:
    mod = _load_script("run_ood_colab_eval.py")
    assert mod._should_add_special_tokens(prompt_text, bos_token) is expected


@pytest.mark.parametrize(
    ("installed_version", "expected"),
    [
        (None, True),
        ("4.50.9", True),
        ("4.51.0", False),
        ("4.57.6", False),
        ("5.10.0", False),
        ("5.27.1", False),
    ],
)
def test_needs_transformers_install(installed_version: str | None, expected: bool) -> None:
    mod = _load_script("run_ood_colab_eval.py")
    assert mod._needs_transformers_install(installed_version) is expected


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ((None,), []),
        ((151645,), [151645]),
        (([1, 106, 50],), [1, 106, 50]),
        (([1, 106, 1], 106, (50, -1, None, True, 99)), [1, 106, 50, 99]),
        ((-1, -5, None), []),
    ],
)
def test_normalize_token_ids(values: tuple[Any, ...], expected: list[int]) -> None:
    mod = _load_script("run_ood_colab_eval.py")
    assert mod._normalize_token_ids(*values) == expected


def test_load_4bit_model_fallback_and_dtype(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    import types

    mod = _load_script("run_ood_colab_eval.py")
    calls: list[tuple[str, dict[str, Any]]] = []

    class _CausalLoader:
        @staticmethod
        def from_pretrained(model_id: str, **kwargs: Any) -> Any:
            calls.append(("causal", kwargs))
            raise ValueError("Unrecognized configuration class for CausalLM")

    class _ImageTextLoader:
        @staticmethod
        def from_pretrained(model_id: str, **kwargs: Any) -> Any:
            calls.append(("image_text", kwargs))
            raise ValueError("Unrecognized configuration class for ImageTextToText")

    class _MultimodalLoader:
        @staticmethod
        def from_pretrained(model_id: str, **kwargs: Any) -> Any:
            calls.append(("multimodal", kwargs))
            if "dtype" in kwargs:
                raise TypeError("from_pretrained() got an unexpected keyword argument 'dtype'")
            return {"loaded_by": "multimodal", "model_id": model_id, "kwargs": kwargs}

    fake_tf = types.SimpleNamespace(
        AutoModelForCausalLM=_CausalLoader,
        AutoModelForImageTextToText=_ImageTextLoader,
        AutoModelForMultimodalLM=_MultimodalLoader,
    )
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)

    loaded = mod._load_4bit_model(
        "google/gemma-4-12B-it",
        quantization_config="bnb",
        compute_dtype="bf16",
        revision=None,
        hf_token=None,
        trust_remote_code=False,
    )
    assert loaded["loaded_by"] == "multimodal"
    assert loaded["kwargs"]["torch_dtype"] == "bf16"
    assert "dtype" not in loaded["kwargs"]
    assert [name for name, _ in calls] == ["causal", "image_text", "multimodal", "multimodal"]


def test_gemini_interactions_backend_tracks_thought_tokens() -> None:
    import types

    mod = _load_script("run_gemini_bench.py")
    seen_cfg: list[dict[str, Any]] = []

    class _FakeInteractions:
        def create(self, **kwargs: Any) -> Any:
            seen_cfg.append(dict(kwargs.get("generation_config") or {}))
            usage = types.SimpleNamespace(
                total_input_tokens=850,
                total_output_tokens=455,
                total_thought_tokens=200,
                total_tokens=1505,
            )
            return types.SimpleNamespace(output_text="[1] Hello.", usage=usage)

    fake_client = types.SimpleNamespace(interactions=_FakeInteractions())
    backend = mod._GeminiInteractionsBackend(
        fake_client,
        "gemini-4-helium",
        max_output_tokens=8192,
        thinking_level="low",
    )
    out = backend.complete("sys", "usr")
    assert out == "[1] Hello."
    assert seen_cfg == [{"max_output_tokens": 8192, "thinking_level": "low"}]
    assert backend.input_tokens == 850
    assert backend.output_tokens == 455
    assert backend.thought_tokens == 200
    assert backend.total_tokens == 1505


def test_gemini_interactions_backend_service_tier_flex() -> None:
    import types

    mod = _load_script("run_gemini_bench.py")
    seen_kwargs: list[dict[str, Any]] = []

    class _FakeInteractions:
        def create(self, **kwargs: Any) -> Any:
            seen_kwargs.append(dict(kwargs))
            return types.SimpleNamespace(output_text="[1] Ok.", usage=None)

    fake_client = types.SimpleNamespace(interactions=_FakeInteractions())
    backend_std = mod._GeminiInteractionsBackend(fake_client, "gemini-4-helium")
    backend_std.complete("sys", "usr")
    assert "service_tier" not in seen_kwargs[0]
    assert seen_kwargs[0]["timeout"] == 120.0

    backend_flex = mod._GeminiInteractionsBackend(
        fake_client,
        "gemini-4-helium",
        service_tier="flex",
    )
    backend_flex.complete("sys", "usr")
    assert seen_kwargs[1]["service_tier"] == "flex"
    assert seen_kwargs[1]["timeout"] == 600.0


@pytest.mark.parametrize(
    ("token_map", "unk_token_id", "expected"),
    [
        ({"</think>": 151668, "<channel|>": 50}, 0, 151668),
        ({"</think>": 151668}, None, 151668),
        ({"</think>": None, "<channel|>": 50}, None, 50),
        ({"</think>": -1, "<channel|>": 49}, None, 49),
        ({"</think>": 3, "<channel|>": 50}, 3, 50),
        ({"</think>": 3, "<channel|>": 3}, 3, None),
        ({}, None, None),
    ],
)
def test_resolve_think_end_token_id(
    token_map: dict[str, int | None],
    unk_token_id: int | None,
    expected: int | None,
) -> None:
    utils = _load_script("colab_model_utils.py")

    class _FakeThinkTok:
        def __init__(self) -> None:
            self.unk_token_id = unk_token_id

        def convert_tokens_to_ids(self, tok: str) -> int | None:
            return token_map.get(tok, unk_token_id)

    tok = _FakeThinkTok()
    assert utils._resolve_think_end_token_id(tok) == expected


@pytest.mark.parametrize(
    ("case_name", "module_names", "cfg_attrs", "expect_list", "expected_matched"),
    [
        (
            "pure_text_qwen3",
            [
                "model.layers.0.self_attn.q_proj",
                "model.layers.0.self_attn.k_proj",
                "model.layers.0.self_attn.v_proj",
                "model.layers.0.self_attn.o_proj",
                "model.layers.0.mlp.gate_proj",
                "model.layers.0.mlp.up_proj",
                "model.layers.0.mlp.down_proj",
            ],
            {},
            True,
            [
                "model.layers.0.self_attn.q_proj",
                "model.layers.0.self_attn.k_proj",
                "model.layers.0.self_attn.v_proj",
                "model.layers.0.self_attn.o_proj",
                "model.layers.0.mlp.gate_proj",
                "model.layers.0.mlp.up_proj",
                "model.layers.0.mlp.down_proj",
            ],
        ),
        (
            "gemma4_e4b_multimodal_vision_audio",
            [
                "model.vision_tower.encoder.layers.0.self_attn.q_proj",
                "model.vision_tower.encoder.layers.0.self_attn.k_proj",
                "model.vision_tower.encoder.layers.0.mlp.gate_proj",
                "model.audio_tower.layers.0.self_attn.q_proj",
                "model.audio_tower.layers.0.self_attn.v_proj",
                "model.embed_vision.embedding_projection",
                "model.embed_audio.embedding_projection",
                "model.language_model.layers.0.self_attn.q_proj",
                "model.language_model.layers.0.self_attn.k_proj",
                "model.language_model.layers.0.self_attn.v_proj",
                "model.language_model.layers.0.self_attn.o_proj",
                "model.language_model.layers.0.mlp.gate_proj",
                "model.language_model.layers.0.mlp.up_proj",
                "model.language_model.layers.0.mlp.down_proj",
            ],
            {"vision_config": object(), "audio_config": object()},
            False,
            [
                "model.language_model.layers.0.self_attn.q_proj",
                "model.language_model.layers.0.self_attn.k_proj",
                "model.language_model.layers.0.self_attn.v_proj",
                "model.language_model.layers.0.self_attn.o_proj",
                "model.language_model.layers.0.mlp.gate_proj",
                "model.language_model.layers.0.mlp.up_proj",
                "model.language_model.layers.0.mlp.down_proj",
            ],
        ),
        (
            "gemma4_12b_unified_multimodal",
            [
                "model.embed_vision.proj",
                "model.embed_audio.proj",
                "model.language_model.layers.0.self_attn.q_proj",
                "model.language_model.layers.0.self_attn.o_proj",
                "model.language_model.layers.0.mlp.down_proj",
            ],
            {"vision_config": object()},
            False,
            [
                "model.language_model.layers.0.self_attn.q_proj",
                "model.language_model.layers.0.self_attn.o_proj",
                "model.language_model.layers.0.mlp.down_proj",
            ],
        ),
        (
            "multimodal_without_language_model_wrapper",
            [
                "model.vision_tower.layers.0.self_attn.q_proj",
                "model.audio_encoder.layers.0.mlp.up_proj",
                "model.layers.0.self_attn.q_proj",
                "model.layers.0.mlp.down_proj",
            ],
            {},
            False,
            [
                "model.layers.0.self_attn.q_proj",
                "model.layers.0.mlp.down_proj",
            ],
        ),
    ],
)
def test_multimodal_lora_text_module_targeting(
    case_name: str,
    module_names: list[str],
    cfg_attrs: dict[str, Any],
    expect_list: bool,
    expected_matched: list[str],
) -> None:
    import re
    import types

    utils = _load_script("colab_model_utils.py")

    class _FakeModel:
        config = types.SimpleNamespace(**cfg_attrs)

        def named_modules(self) -> list[tuple[str, Any]]:
            return [("", self)] + [(name, object()) for name in module_names]

    target = utils._resolve_lora_target_modules(_FakeModel())
    if expect_list:
        assert isinstance(target, list), case_name
        assert target == list(utils.DEFAULT_LORA_TARGET_MODULES)
        matched = [n for n in module_names if n.rsplit(".", 1)[-1] in set(target)]
    else:
        assert isinstance(target, str), case_name
        matched = [n for n in module_names if re.fullmatch(target, n)]
    assert matched == expected_matched, case_name
    assert not any("vision" in n or "audio" in n for n in matched), case_name


@pytest.mark.parametrize(
    ("lora_r", "lora_alpha", "expected"),
    [
        (8, None, (8, 16)),
        (32, None, (32, 64)),
        (64, None, (64, 128)),
        (32, 32, (32, 32)),
        (64, 128, (64, 128)),
    ],
)
def test_resolve_lora_rank_and_alpha(
    lora_r: int,
    lora_alpha: int | None,
    expected: tuple[int, int],
) -> None:
    utils = _load_script("colab_model_utils.py")
    assert utils._resolve_lora_rank_and_alpha(lora_r, lora_alpha) == expected
    with pytest.raises(ValueError, match="--lora-r"):
        utils._resolve_lora_rank_and_alpha(0, 16)


@pytest.mark.parametrize(
    ("case_name", "bos_token", "template_emits_bos", "expected_bos_count"),
    [
        ("gemma4_template_with_bos", "<bos>", True, 1),
        ("template_missing_bos_adds_once", "<bos>", False, 1),
        ("qwen3_no_bos", None, False, 0),
    ],
)
def test_double_bos_safe_sft_and_dpo_tokenization(
    case_name: str,
    bos_token: str | None,
    template_emits_bos: bool,
    expected_bos_count: int,
) -> None:
    from webnovel_tl.dataset import SFTExample

    sft_mod = _load_script("train_qlora_colab.py")
    dpo_mod = _load_script("train_dpo_colab.py")
    bos_id = 2

    class _FakeGemmaOrQwenTok:
        eos_token = "<eos>"

        def __init__(self) -> None:
            self.bos_token = bos_token

        def apply_chat_template(
            self,
            messages: list[dict[str, str]],
            *,
            tokenize: bool = False,
            add_generation_prompt: bool = False,
            enable_thinking: bool = False,
        ) -> str:
            prefix = bos_token if (template_emits_bos and bos_token) else ""
            body = "".join(f"<|turn>{m['role']}\n{m['content']}<turn|>\n" for m in messages)
            tail = "<|turn>model\n" if add_generation_prompt else ""
            return f"{prefix}{body}{tail}"

        def __call__(self, text: str, *, add_special_tokens: bool = True) -> dict[str, list[int]]:
            ids: list[int] = []
            if add_special_tokens and self.bos_token is not None:
                ids.append(bos_id)
            rest = text
            while self.bos_token and rest.startswith(self.bos_token):
                ids.append(bos_id)
                rest = rest[len(self.bos_token) :]
            ids.extend(1000 + ord(ch) for ch in rest)
            return {"input_ids": ids}

    tok = _FakeGemmaOrQwenTok()

    # 1. SFT encoding (train_qlora_colab._encode_sft_example)
    ex = SFTExample(
        example_id="g4_01",
        source="v9",
        system_prompt="SYS",
        user_prompt="USR",
        assistant_response="[1] Crisp line.",
        paragraph_count=1,
        active_glossary_count=0,
    )
    sft_enc = sft_mod._encode_sft_example(tok, ex, thinking_mode=False)
    assert sft_enc["prompt_ids"].count(bos_id) == expected_bos_count, case_name
    assert sft_enc["input_ids"].count(bos_id) == expected_bos_count, case_name
    p_len = len(sft_enc["prompt_ids"])
    assert sft_enc["input_ids"][:p_len] == sft_enc["prompt_ids"]
    assert sft_enc["labels"][:p_len] == [-100] * p_len
    assert sft_enc["labels"][p_len:] == sft_enc["input_ids"][p_len:]

    # 2. DPO non-thinking encoding (train_dpo_colab._encode_dpo_pair)
    pair = PreferencePair(
        case_id="g4_dpo",
        chunk_index=0,
        system_prompt="SYS",
        user_prompt="USR",
        chosen="[1] Good line.",
        rejected="[1] Weak line.",
        chosen_reward=85.0,
        rejected_reward=55.0,
        rejected_violations=(),
        thinking_mode=False,
    )
    dpo_enc = dpo_mod._encode_dpo_pair(tok, pair, thinking_mode=False)
    assert dpo_enc["chosen_ids"].count(bos_id) == expected_bos_count, case_name
    assert dpo_enc["rejected_ids"].count(bos_id) == expected_bos_count, case_name
    assert dpo_enc["chosen_ids"][: dpo_enc["loss_start_len"]] == dpo_enc["rejected_ids"][: dpo_enc["loss_start_len"]]

    # 3. DPO masked-thinking encoding also preserves single BOS
    masked_pair = PreferencePair(
        case_id="g4_dpo_m",
        chunk_index=0,
        system_prompt="SYS",
        user_prompt="USR",
        chosen="[1] Good line.",
        rejected="[1] Weak line.",
        chosen_reward=85.0,
        rejected_reward=55.0,
        rejected_violations=(),
        chosen_reasoning="Brief plan.",
        rejected_reasoning="Brief plan.",
        thinking_mode=True,
        mask_think_loss=True,
    )
    dpo_m = dpo_mod._encode_dpo_pair(tok, masked_pair, thinking_mode=True)
    assert dpo_m["chosen_ids"].count(bos_id) == expected_bos_count, case_name
    assert dpo_m["rejected_ids"].count(bos_id) == expected_bos_count, case_name


def test_list_eos_rollouts_and_shared_colab_helpers(monkeypatch: pytest.MonkeyPatch) -> None:
    import types

    roll_mod = _load_script("generate_dpo_rollouts_colab.py")
    utils = _load_script("colab_model_utils.py")

    # List eos_token_id=[1, 106, 50] with Gemma 4 <channel|> token ID (e.g. 50)
    ids_nat, forced_nat = roll_mod._extract_phase1_reasoning(
        [10, 11, 50, 106, 1, 0, 0],
        think_end_id=50,
        eos_id=[1, 106, 50],
        pad_id=0,
    )
    assert ids_nat == [10, 11]
    assert forced_nat is False

    ids_forced, forced_flag = roll_mod._extract_phase1_reasoning(
        [10, 11, 12, 106, 1, 0],
        think_end_id=50,
        eos_id=[1, 106],
        pad_id=0,
    )
    assert ids_forced == [10, 11, 12]
    assert forced_flag is True

    # Pad ID resolution handles list eos_token_id when pad_token_id is None
    fake_tok = types.SimpleNamespace(pad_token_id=None, eos_token_id=[1, 106, 50])
    assert utils._resolve_pad_token_id(fake_tok) == 1
    assert utils._format_eos_token_ids([1, 106, 50], 50) == [1, 106, 50]

    # HF_TOKEN resolution from os.environ
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
    assert utils._resolve_hf_token() is None
    monkeypatch.setenv("HF_TOKEN", "hf_test_token")
    assert utils._resolve_hf_token() == "hf_test_token"

    # All 4 Colab scripts parse cleanly and share the unified helpers
    for script_name in (
        "colab_model_utils.py",
        "run_ood_colab_eval.py",
        "train_qlora_colab.py",
        "generate_dpo_rollouts_colab.py",
        "train_dpo_colab.py",
    ):
        src = (_ROOT / "scripts" / script_name).read_text(encoding="utf-8")
        ast.parse(src)
        mod = _load_script(script_name)
        for attr in (
            "_load_4bit_model",
            "_should_add_special_tokens",
            "_normalize_token_ids",
            "_resolve_think_end_token_id",
            "_resolve_hf_token",
        ):
            assert hasattr(mod, attr), (script_name, attr)


def test_prepare_kbit_model_preserves_bf16_and_enables_checkpointing() -> None:
    import types

    utils = _load_script("colab_model_utils.py")

    class _FakeParam:
        def __init__(self, dtype: str) -> None:
            self.dtype = dtype
            self.requires_grad = True

    calls: list[tuple[str, Any]] = []

    class _ModernModel:
        def __init__(self) -> None:
            self._params = [_FakeParam("bfloat16"), _FakeParam("uint8")]

        def parameters(self) -> list[_FakeParam]:
            return self._params

        def enable_input_require_grads(self) -> None:
            calls.append(("enable_input_require_grads", None))

        def activation_checkpointing_enable(self, **kwargs: Any) -> None:
            calls.append(("activation_checkpointing_enable", kwargs))

    m1 = _ModernModel()
    out1 = utils._prepare_kbit_model_for_training(m1, use_gradient_checkpointing=True)
    assert out1 is m1
    assert all(not p.requires_grad for p in m1._params)
    # Must NOT upcast frozen bf16 embeddings to fp32
    assert m1._params[0].dtype == "bfloat16"
    assert calls == [
        ("enable_input_require_grads", None),
        ("activation_checkpointing_enable", {"activation_checkpointing_kwargs": {"use_reentrant": False}}),
    ]

    # Legacy fallback model without activation_checkpointing_enable
    legacy_calls: list[str] = []
    m2 = types.SimpleNamespace(
        parameters=lambda: [],
        gradient_checkpointing_enable=lambda **kw: legacy_calls.append(str(kw)),
    )
    utils._prepare_kbit_model_for_training(m2, use_gradient_checkpointing=True)
    assert len(legacy_calls) == 1 and "use_reentrant" in legacy_calls[0]


@pytest.mark.parametrize("softcap", [None, 30.0])
def test_compute_masked_causal_lm_loss_matches_full_ce(softcap: float | None) -> None:
    import types

    torch = pytest.importorskip("torch")
    import torch.nn as nn
    import torch.nn.functional as F

    utils = _load_script("colab_model_utils.py")
    torch.manual_seed(7)
    vocab, hidden_dim, batch_size, seq_len = 32, 16, 2, 10

    class _FakeBackbone(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(vocab, hidden_dim)
            self.proj = nn.Linear(hidden_dim, hidden_dim)

        def forward(self, input_ids: Any, attention_mask: Any = None, use_cache: bool = False) -> Any:
            assert use_cache is False
            return types.SimpleNamespace(last_hidden_state=self.proj(self.emb(input_ids)))

    class _FakeCausalLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = _FakeBackbone()
            self.lm_head = nn.Linear(hidden_dim, vocab, bias=False)
            self.config = types.SimpleNamespace(
                get_text_config=lambda: types.SimpleNamespace(final_logit_softcapping=softcap)
            )

    lm = _FakeCausalLM()
    input_ids = torch.randint(0, vocab, (batch_size, seq_len))
    attention_mask = torch.ones_like(input_ids)
    labels = input_ids.clone()
    labels[:, :6] = -100  # mask 60% prompt tokens

    # Reference full-sequence causal LM loss
    full_hidden = lm.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state
    full_logits = lm.lm_head(full_hidden)
    if softcap is not None:
        full_logits = torch.tanh(full_logits / softcap) * softcap
    ref_mean = F.cross_entropy(
        full_logits[:, :-1, :].reshape(-1, vocab).float(),
        labels[:, 1:].reshape(-1),
        ignore_index=-100,
        reduction="mean",
    )

    masked_mean = utils._compute_masked_causal_lm_loss(
        lm, {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}
    )
    assert masked_mean is not None
    assert torch.allclose(masked_mean, ref_mean, atol=1e-5)

    active_count = int(labels[:, 1:].ne(-100).sum().item())
    masked_with_n = utils._compute_masked_causal_lm_loss(
        lm,
        {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels},
        num_items_in_batch=active_count,
    )
    assert masked_with_n is not None
    assert torch.allclose(masked_with_n, ref_mean, atol=1e-5)

    # Graceful fallback when lm_head is absent
    assert utils._compute_masked_causal_lm_loss(types.SimpleNamespace(), {"input_ids": input_ids, "labels": labels}) is None


@pytest.mark.parametrize("softcap", [None, 30.0])
def test_dpo_sequence_logprob_completion_slice_matches_full(softcap: float | None) -> None:
    import types

    torch = pytest.importorskip("torch")
    import torch.nn as nn
    import torch.nn.functional as F

    dpo_mod = _load_script("train_dpo_colab.py")
    sft_mod = _load_script("train_qlora_colab.py")

    # Verify --init-adapter flag exists on train_qlora_colab.py
    parsed = sft_mod._build_arg_parser().parse_args(["--init-adapter", "/tmp/stage1_adapter"])
    assert parsed.init_adapter == "/tmp/stage1_adapter"

    torch.manual_seed(11)
    vocab, hidden_dim, seq_len, prompt_len = 24, 12, 10, 6

    class _FakeBackbone(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(vocab, hidden_dim)
            self.proj = nn.Linear(hidden_dim, hidden_dim)

        def forward(self, input_ids: Any, use_cache: bool = False) -> Any:
            assert use_cache is False
            return types.SimpleNamespace(last_hidden_state=self.proj(self.emb(input_ids)))

    class _FakeLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = _FakeBackbone()
            self.lm_head = nn.Linear(hidden_dim, vocab, bias=False)
            self.config = types.SimpleNamespace(
                get_text_config=lambda: types.SimpleNamespace(final_logit_softcapping=softcap)
            )

    lm = _FakeLM()
    input_ids = torch.randint(0, vocab, (1, seq_len))

    full_hidden = lm.model(input_ids=input_ids, use_cache=False).last_hidden_state
    full_logits = lm.lm_head(full_hidden)
    if softcap is not None:
        full_logits = torch.tanh(full_logits / softcap) * softcap
    ref_lp = F.log_softmax(full_logits[:, prompt_len - 1 : -1, :].float(), dim=-1)
    ref_sum = ref_lp.gather(-1, input_ids[:, prompt_len:].unsqueeze(-1)).squeeze(-1).sum()

    sliced_sum = dpo_mod._sequence_logprob(lm, input_ids, prompt_len)
    assert torch.allclose(sliced_sum, ref_sum, atol=1e-5)


def test_score_dpo_rollouts_general_prose_cache_and_min_chosen(tmp_path: Path) -> None:
    mod = _load_script("score_dpo_rollouts.py")

    assert mod.parse_domain_rubrics(["idiom_prose=general_prose", "aihub_drama=standard"]) == {
        "idiom_prose": "general_prose",
        "aihub_drama": "standard",
    }
    with pytest.raises(ValueError, match="mode must be one of"):
        mod.parse_domain_rubrics(["idiom_prose=invalid_mode"])
    assert mod.parse_domain_floats(["idiom_prose=72.5"], flag_name="--domain-min-chosen-reward") == {
        "idiom_prose": 72.5
    }

    calls: list[list[str]] = []

    class _FakeGeneralJudge:
        def decide(self, input_text: str, questions: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
            calls.append(sorted(questions.keys()))
            if "PROHIBITED_TRIGGER" in input_text:
                raise RuntimeError("PROHIBITED_CONTENT: input blocked")
            if "quietly struck" in input_text:
                return {
                    "meaning_idiom_fidelity": {"type": "score", "score": 3.5},
                    "natural_english_fluency": {"type": "score", "score": 3.5},
                    "completeness_no_hallucination": {"type": "noul", "noul": 0.95},
                }
            return {
                "meaning_idiom_fidelity": {"type": "score", "score": 1.5},
                "natural_english_fluency": {"type": "score", "score": 2.0},
                "completeness_no_hallucination": {"type": "noul", "noul": 0.60},
            }

    rec = {
        "case_id": "v9dpo_idiom_00001",
        "chunk_index": 0,
        "domain": "idiom_prose",
        "source_paragraphs": ["그는 겉으로는 웃었지만 속으로는 칼을 갈았다."],
        "prev_tail": [],
        "glossary": [],
        "prev_summary": "",
        "source_lang": "ko",
        "genre": "idiomatic_prose",
        "rollouts": [
            {"raw_answer": "[1] He smiled on the outside while quietly struck by vengeance inside."},
            {"raw_answer": "[1] He laughed outside and sharpened a kitchen knife inside."},
            {"raw_answer": "[1] PROHIBITED_TRIGGER text."},
        ],
    }

    cache_out: dict[Any, dict[str, Any]] = {}
    pair, st = mod.score_prompt_rollouts(
        rec,
        judge_backend=_FakeGeneralJudge(),
        thinking_mode=False,
        concise_thinking_hint=False,
        min_margin=6.0,
        min_chosen_reward=70.0,
        rubric_mode="general_prose",
        cache_out=cache_out,
    )
    assert pair is not None
    assert pair.chosen_reward >= 70.0
    assert st["rubric_mode"] == "general_prose"
    assert st["blocked_rollouts"] == 1
    assert st["cache_misses"] == 3
    assert len(calls) == 3
    assert all(
        q == ["completeness_no_hallucination", "meaning_idiom_fidelity", "natural_english_fluency"]
        for q in calls
    )

    # Save cache and confirm zero passage text is persisted
    cache_path = tmp_path / "dpo_scores_cache.jsonl"
    mod.save_rollout_score_cache(cache_path, cache_out)
    cache_raw = cache_path.read_text(encoding="utf-8")
    assert "겉으로는" not in cache_raw
    assert "kitchen knife" not in cache_raw
    assert "quietly struck" not in cache_raw

    # Offline CLI re-thresholding ($0): no .env / no API calls when cache hits 100%
    rollouts_path = tmp_path / "rollouts.jsonl"
    rollouts_path.write_text(json.dumps(rec, ensure_ascii=False) + "\n", encoding="utf-8")
    out_strict = tmp_path / "strict_pairs.jsonl"
    sum_strict = tmp_path / "strict_summary.json"
    rc = mod.main(
        [
            "--rollouts-jsonl",
            str(rollouts_path),
            "--output-jsonl",
            str(out_strict),
            "--summary-json",
            str(sum_strict),
            "--scores-jsonl",
            str(cache_path),
            "--domain-rubric",
            "idiom_prose=general_prose",
            "--min-margin",
            "6.0",
            "--min-chosen-reward",
            "95.0",
            "--env-file",
            str(tmp_path / "nonexistent.env"),
        ]
    )
    assert rc == 0
    s_obj = json.loads(sum_strict.read_text(encoding="utf-8"))
    assert s_obj["judge_model"] == "cache_only"
    assert s_obj["judge_requests"] == 0
    assert s_obj["cache_hits"] == 3
    assert s_obj["cache_misses"] == 0
    assert s_obj["pairs_kept"] == 0
    assert s_obj["dropped_low_chosen_prompts"] == 1


def test_build_v9_dpo_prompts_disjointness_and_idiom_exclusion() -> None:
    src = (_ROOT / "scripts" / "build_v9_dpo_prompts.py").read_text(encoding="utf-8")
    ast.parse(src)
    mod = _load_script("build_v9_dpo_prompts.py")

    sft_norms = {"이미 학습된 문장입니다."}
    holdout_norm = {"홀드아웃 문장입니다."}
    holdout_subs = ["홀드아웃 문장입니다."]
    seen: set[str] = set()

    # 1. Unseen tail chunks skip SFT, holdout, and empty prev_tail
    translated_recs = [
        {
            "bucket": "local_murim",
            "scene_id": "m_001",
            "genre": "murim",
            "chunks": [
                {
                    "chunk_index": 0,
                    "source_paragraphs": ["첫 번째 청크 문장 하나.", "첫 번째 청크 문장 둘."],
                    "prev_tail": [],
                },
                {
                    "chunk_index": 1,
                    "source_paragraphs": ["이미 학습된 문장입니다.", "다른 무림 문장입니다."],
                    "prev_tail": ["Previous line one."],
                },
                {
                    "chunk_index": 2,
                    "source_paragraphs": ["새로운 무림 문장 하나입니다.", "새로운 무림 문장 둘입니다."],
                    "prev_tail": ["The sword gleamed in the rain."],
                },
            ],
        }
    ]
    murim_tail = mod.select_unseen_tail_chunks(
        translated_recs,
        bucket="local_murim",
        target=1,
        sft_norms=sft_norms,
        holdout_norm=holdout_norm,
        holdout_subs=holdout_subs,
        domain_glossary=(),
        seen_norms=seen,
    )
    assert len(murim_tail) == 1
    assert murim_tail[0][0].chunk_index == 2
    assert murim_tail[0][0].prev_tail == ("The sword gleamed in the rain.",)

    # 2. Mid-slice idioms exclude both tail idioms and holdout-matched idioms
    rows = []
    # head[:2] (skipped by start_row=2)
    rows.append({"source_language": "Korean", "target_language": "English", "idiom": "head_id", "sentence": "머리 구간의 문장입니다 아주 길어요."})
    rows.append({"source_language": "Korean", "target_language": "English", "idiom": "head_id2", "sentence": "머리 구간의 두번째 문장입니다 아주 길어요."})
    # mid[2:6]
    rows.append({"source_language": "Korean", "target_language": "English", "idiom": "leaked_tail", "sentence": "이 문장은 꼬리 관용구와 겹칩니다 아주 길어요."})
    rows.append({"source_language": "Korean", "target_language": "English", "idiom": "clean_a", "sentence": "깨끗한 첫 번째 관용구 예문입니다 아주 자연스럽죠."})
    rows.append({"source_language": "Korean", "target_language": "English", "idiom": "clean_b", "sentence": "깨끗한 두 번째 관용구 예문입니다 아주 자연스럽죠."})
    rows.append({"source_language": "Korean", "target_language": "English", "idiom": "clean_c", "sentence": "깨끗한 세 번째 관용구 예문입니다 아주 자연스럽죠."})
    # tail[6:]
    rows.append({"source_language": "Korean", "target_language": "English", "idiom": "leaked_tail", "sentence": "꼬리 홀드아웃 예문입니다 아주 길어요."})

    idiom_prompts = mod.select_mid_idiom_prompts(
        rows,
        target=1,
        sft_norms=sft_norms,
        holdout_norm=holdout_norm,
        holdout_subs=holdout_subs,
        domain_glossary=(),
        seen_norms=seen,
        start_row=2,
        end_row=6,
        chunk_size=2,
    )
    assert len(idiom_prompts) == 1
    assert idiom_prompts[0][1] == "idiom_prose"
    joined = " ".join(idiom_prompts[0][0].source_paragraphs)
    assert "꼬리 관용구" not in joined
    assert "머리 구간" not in joined

    # 3. collect_prompt_source_norms extracts normalized paragraphs for Round-2 exclusion
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        prior_p = Path(td) / "r1_prompts.jsonl"
        prior_p.write_text(
            json.dumps(
                {
                    "case_id": "r1_001",
                    "chunk_index": 0,
                    "domain": "local_murim",
                    "source_paragraphs": ["  이미   사용된 문장입니다. ", "두 번째 라운드 제외 문장."],
                },
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
        ex = mod.collect_prompt_source_norms([prior_p, Path(td) / "missing.jsonl"])
        assert "이미 사용된 문장입니다." in ex
        assert "두 번째 라운드 제외 문장." in ex
        assert len(ex) == 2


@pytest.mark.parametrize(
    ("model_id", "expected_b"),
    [
        ("google/gemma-4-12B-it", 12.0),
        ("google/gemma-4-27B-it", 27.0),
        ("google/gemma-4-E4B-it", 8.0),
        ("google/gemma-4-E2B-it", 5.0),
        ("Qwen/Qwen3-8B", 8.0),
        ("Qwen/Qwen2.5-1.5B-Instruct", 1.5),
        ("custom/my-translator-v1", None),
    ],
)
def test_estimate_model_params_billions(model_id: str, expected_b: float | None) -> None:
    utils = _load_script("colab_model_utils.py")
    assert utils._estimate_model_params_billions(model_id) == expected_b


@pytest.mark.parametrize(
    (
        "label",
        "vram_gb",
        "params_b",
        "has_adapter",
        "precision",
        "merge_adapter",
        "num_rollouts",
        "cc_major",
        "exp_prec",
        "exp_4bit",
        "exp_merge",
        "min_pbs",
    ),
    [
        ("12B_L4_K8", 22.5, 12.0, True, "auto", True, 8, 8, "4bit", True, False, 1),
        ("12B_A100_40_K8", 39.5, 12.0, True, "auto", True, 8, 8, "bf16", False, True, 1),
        ("12B_A100_80_K8", 79.3, 12.0, True, "auto", True, 8, 8, "bf16", False, True, 8),
        ("12B_A100_80_eval", 79.3, 12.0, True, "auto", True, 1, 8, "bf16", False, True, 32),
        ("E4B_L4_K8", 22.5, 8.0, True, "auto", True, 8, 8, "4bit", True, False, 2),
        ("E4B_A100_40_K8", 39.5, 8.0, True, "auto", True, 8, 8, "bf16", False, True, 4),
        ("27B_A100_40_K8", 39.5, 27.0, True, "auto", True, 8, 8, "4bit", True, False, 1),
        ("27B_A100_80_eval", 79.3, 27.0, True, "auto", True, 1, 8, "bf16", False, True, 8),
        ("27B_G4_96_K8", 96.0, 27.0, True, "auto", True, 8, 8, "bf16", False, True, 3),
        ("4B_T4_fp16", 15.0, 2.0, True, "auto", True, 1, 7, "fp16", False, True, 16),
        ("force_4bit_on_A100", 79.3, 12.0, True, "4bit", True, 8, 8, "4bit", True, False, 8),
        ("no_merge_flag", 79.3, 12.0, True, "auto", False, 1, 8, "bf16", False, False, 32),
        ("unknown_model_safe_4bit", 79.3, None, True, "auto", True, 8, 8, "4bit", True, False, 8),
    ],
)
def test_choose_inference_plan_matrix(
    label: str,
    vram_gb: float,
    params_b: float | None,
    has_adapter: bool,
    precision: str,
    merge_adapter: bool,
    num_rollouts: int,
    cc_major: int,
    exp_prec: str,
    exp_4bit: bool,
    exp_merge: bool,
    min_pbs: int,
) -> None:
    utils = _load_script("colab_model_utils.py")
    plan = utils._choose_inference_plan(
        total_vram_gb=vram_gb,
        est_params_b=params_b,
        has_adapter=has_adapter,
        precision=precision,
        merge_adapter=merge_adapter,
        num_rollouts=num_rollouts,
        compute_capability_major=cc_major,
    )
    assert plan.precision == exp_prec, label
    assert plan.use_4bit is exp_4bit, label
    assert plan.merge_adapter is exp_merge, label
    assert plan.prompt_batch_size >= min_pbs, label
    assert 1 <= plan.max_total_sequences <= 64, label

    override = utils._choose_inference_plan(
        total_vram_gb=79.3,
        est_params_b=12.0,
        has_adapter=False,
        num_rollouts=8,
        max_prompt_batch_size=3,
    )
    assert override.prompt_batch_size == 3
    assert override.merge_adapter is False

    with pytest.raises(ValueError, match="precision"):
        utils._choose_inference_plan(total_vram_gb=24.0, est_params_b=8.0, precision="int8")


def test_load_inference_model_merges_bf16_and_skips_merge_4bit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    import types

    utils = _load_script("colab_model_utils.py")
    events: list[tuple[str, Any]] = []

    class _FakeBaseModel:
        def __init__(self) -> None:
            self.config = types.SimpleNamespace(
                use_cache=False, text_config=types.SimpleNamespace(use_cache=False)
            )
            self.eval_called = False

        def eval(self) -> None:
            self.eval_called = True

    class _FakePeftModel(_FakeBaseModel):
        def __init__(self, base: _FakeBaseModel) -> None:
            super().__init__()
            self._base = base

        def merge_and_unload(self) -> _FakeBaseModel:
            events.append(("merge_and_unload", True))
            return self._base

    class _FakePeftCls:
        @staticmethod
        def from_pretrained(model: _FakeBaseModel, adapter: str) -> _FakePeftModel:
            events.append(("peft_load", adapter))
            return _FakePeftModel(model)

    class _FakeAutoCausal:
        @staticmethod
        def from_pretrained(model_id: str, **kwargs: Any) -> _FakeBaseModel:
            events.append(("load_base", kwargs.get("quantization_config") is not None))
            return _FakeBaseModel()

    class _FakeBnb:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    fake_tf = types.SimpleNamespace(
        AutoModelForCausalLM=_FakeAutoCausal,
        BitsAndBytesConfig=_FakeBnb,
    )
    fake_peft = types.SimpleNamespace(PeftModel=_FakePeftCls)
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)
    monkeypatch.setitem(sys.modules, "peft", fake_peft)

    # Case 1: bf16 + adapter -> no quantization_config, calls merge_and_unload(), sets use_cache=True
    plan_bf16 = utils._choose_inference_plan(
        total_vram_gb=79.3, est_params_b=12.0, has_adapter=True, precision="auto"
    )
    m_bf16 = utils._load_inference_model("google/gemma-4-12B-it", plan=plan_bf16, adapter="/tmp/a")
    assert events == [("load_base", False), ("peft_load", "/tmp/a"), ("merge_and_unload", True)]
    assert m_bf16.config.use_cache is True
    assert m_bf16.config.text_config.use_cache is True
    assert m_bf16.eval_called is True

    # Case 2: 4bit + adapter -> passes quantization_config, does NOT call merge_and_unload()
    events.clear()
    plan_4bit = utils._choose_inference_plan(
        total_vram_gb=22.5, est_params_b=12.0, has_adapter=True, precision="auto"
    )
    m_4bit = utils._load_inference_model("google/gemma-4-12B-it", plan=plan_4bit, adapter="/tmp/a")
    assert events == [("load_base", True), ("peft_load", "/tmp/a")]
    assert m_4bit.config.use_cache is True
    assert m_4bit.eval_called is True


def test_group_indices_by_length_and_cuda_oom_detection() -> None:
    utils = _load_script("colab_model_utils.py")
    assert utils._group_indices_by_length([10, 50, 30, 50, 5], batch_size=2) == [
        [1, 3],
        [2, 0],
        [4],
    ]
    assert utils._group_indices_by_length([], batch_size=4) == []
    with pytest.raises(ValueError, match="batch_size"):
        utils._group_indices_by_length([10], batch_size=0)

    assert utils._is_cuda_oom(RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")) is True
    assert utils._is_cuda_oom(RuntimeError("some unrelated runtime error")) is False


def test_translate_paragraphs_batches_only_when_rolling_tail_zero() -> None:
    from webnovel_tl import TranslateConfig, translate_paragraphs

    class _BatchAwareBackend:
        def __init__(self) -> None:
            self.single_calls = 0
            self.batch_calls: list[int] = []

        def complete(self, system_prompt: str, user_prompt: str) -> str:
            self.single_calls += 1
            count = user_prompt.count("\n[") + (1 if "[1] " in user_prompt else 0)
            lines = [ln for ln in user_prompt.splitlines() if ln.startswith("[")]
            n = max(1, len(lines)) if lines else max(1, count)
            return "\n".join(f"[{i}] En line {i}" for i in range(1, n + 1))

        def complete_batch(self, prompts: Sequence[tuple[str, str]]) -> list[str]:
            self.batch_calls.append(len(prompts))
            results: list[str] = []
            for _sys_p, usr_p in prompts:
                lines = [ln for ln in usr_p.splitlines() if ln.startswith("[")]
                n = max(1, len(lines))
                results.append("\n".join(f"[{i}] Batch line {i}" for i in range(1, n + 1)))
            return results

    paras = [f"한국어 문장 {i}입니다." for i in range(6)]

    # rolling_tail=0 -> dispatches a single complete_batch over 3 chunks (2 paras/chunk)
    b_zero = _BatchAwareBackend()
    res_zero = translate_paragraphs(
        paras,
        b_zero,
        config=TranslateConfig(max_chunk_paragraphs=2, rolling_tail_paragraphs=0),
    )
    assert b_zero.batch_calls == [3]
    assert b_zero.single_calls == 0
    assert res_zero.chunk_count == 3
    assert len(res_zero.translations) == 6
    assert res_zero.warnings == ()

    # rolling_tail=3 -> strictly sequential (never calls complete_batch)
    b_tail = _BatchAwareBackend()
    res_tail = translate_paragraphs(
        paras,
        b_tail,
        config=TranslateConfig(max_chunk_paragraphs=2, rolling_tail_paragraphs=3),
    )
    assert b_tail.batch_calls == []
    assert b_tail.single_calls == 3
    assert len(res_tail.translations) == 6
    assert res_tail.warnings == ()


def test_select_dpo_pair_near_miss_vs_worst_and_fallback() -> None:
    from webnovel_tl import ChunkContext, SourceLang, select_dpo_pair
    from webnovel_tl.rl_env import HardGateResult, RewardBreakdown

    ctx = ChunkContext(
        case_id="nm_test",
        chunk_index=0,
        source_paragraphs=("그는 칼을 뽑았다.",),
        prev_tail=(),
        glossary=(),
        prev_summary="",
        source_lang=SourceLang.KO,
        genre="murim",
    )

    def _bd(score: float, passed: bool, violations: tuple[str, ...] = ()) -> RewardBreakdown:
        return RewardBreakdown(
            hard_gates=HardGateResult(passed=passed, violations=violations, penalty=0.0 if passed else 30.0),
            static_score=100.0 if passed else 60.0,
            continuity_score=None,
            fluency_score=None,
            voice_score=None,
            completeness_score=None,
            rubric_score=score,
            total_reward=score,
        )

    candidates = [
        (["He drew his blade in one fluid motion."], _bd(83.0, True)),
        (["He pulled out his sword stiffly."], _bd(66.0, True)),
        (["He drew his blade cleanly."], _bd(79.0, True)),
        (["He sword drew!!! (劍)"], _bd(31.0, False, ("hanja_paren_leak",))),
    ]

    p_worst = select_dpo_pair(ctx, candidates, min_reward_margin=8.0, reject_strategy="worst")
    assert p_worst is not None
    assert p_worst.chosen_reward == 83.0
    assert p_worst.rejected_reward == 31.0
    assert p_worst.rejected_violations == ("hanja_paren_leak",)

    # ALMA-R near_miss prefers the stiff-but-clean 66.0 candidate over the 31.0 glitch
    p_nm = select_dpo_pair(ctx, candidates, min_reward_margin=8.0, reject_strategy="near_miss")
    assert p_nm is not None
    assert p_nm.chosen_reward == 83.0
    assert p_nm.rejected_reward == 66.0
    assert p_nm.rejected_violations == ()

    # When no clean candidate clears min_reward_margin, near_miss falls back cleanly to worst
    tight_candidates = [
        (["He drew his blade in one fluid motion."], _bd(83.0, True)),
        (["He drew his blade cleanly."], _bd(80.0, True)),
        (["He sword drew!!! (劍)"], _bd(31.0, False, ("hanja_paren_leak",))),
    ]
    p_fb = select_dpo_pair(ctx, tight_candidates, min_reward_margin=8.0, reject_strategy="near_miss")
    assert p_fb is not None
    assert p_fb.rejected_reward == 31.0
    assert p_fb.rejected_violations == ("hanja_paren_leak",)

    with pytest.raises(ValueError, match="reject_strategy"):
        select_dpo_pair(ctx, candidates, reject_strategy="random")


def test_compute_dpo_loss_cpo_mode_and_validation() -> None:
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F

    dpo_mod = _load_script("train_dpo_colab.py")

    pi_c = torch.tensor(-20.0, requires_grad=True)
    pi_r = torch.tensor(-30.0, requires_grad=True)

    # CPO: reference-free, length-normalized preference loss + chosen-NLL anchor
    loss_cpo, metrics = dpo_mod.compute_dpo_loss(
        pi_c,
        pi_r,
        beta=1.0,
        nll_weight=0.5,
        chosen_token_count=10,
        rejected_token_count=10,
        loss_type="cpo",
    )
    avg_c = -2.0
    avg_r = -3.0
    expected = float(-F.logsigmoid(torch.tensor(1.0 * (avg_c - avg_r))).item() + 0.5 * (-avg_c))
    assert abs(float(loss_cpo.item()) - expected) < 1e-5
    assert metrics["accuracy"] == 1.0
    assert abs(metrics["reward_margin"] - 1.0) < 1e-5
    loss_cpo.backward()
    assert pi_c.grad is not None and pi_r.grad is not None

    # DPO requires ref logprobs; invalid loss_type raises
    with pytest.raises(ValueError, match="ref_chosen_logp"):
        dpo_mod.compute_dpo_loss(pi_c.detach(), pi_r.detach(), loss_type="dpo")
    with pytest.raises(ValueError, match="loss_type"):
        dpo_mod.compute_dpo_loss(pi_c.detach(), pi_r.detach(), loss_type="simpo")


def test_select_dpo_pair_completeness_prerequisite_and_blind_source_selection() -> None:
    from webnovel_tl.ir import SourceLang
    from webnovel_tl.rl_env import ChunkContext, HardGateResult, RewardBreakdown, select_dpo_pair

    ctx = ChunkContext(
        case_id="fidelity_gate",
        chunk_index=0,
        source_paragraphs=("그는 웃었다. 하지만 눈은 웃고 있지 않았다.",),
        prev_tail=(),
        glossary=(),
        prev_summary="",
        source_lang=SourceLang.KO,
        genre="literary",
    )

    def _bd(total: float, comp: float) -> RewardBreakdown:
        return RewardBreakdown(
            hard_gates=HardGateResult(passed=True, violations=(), penalty=0.0),
            static_score=100.0,
            continuity_score=4.0,
            fluency_score=4.5,
            voice_score=4.2,
            completeness_score=comp,
            rubric_score=total,
            total_reward=total,
            think_tokens=None,
            forced_close=False,
            think_penalty=0.0,
        )

    # Candidate A has higher overall reward (82.0) via high fluency, but low completeness (3.1);
    # Candidate B is faithful (completeness=4.3, total=79.0); Candidate C is stiff (total=65.0).
    candidates = [
        (["He smiled warmly."], _bd(82.0, 3.1)),
        (["He smiled, yet the smile never reached his eyes."], _bd(79.0, 4.3)),
        (["He smiled. However, his eyes were not smiling."], _bd(65.0, 4.0)),
    ]
    # Without completeness gate, Candidate A wins despite dropping the second clause
    p_ungated = select_dpo_pair(ctx, candidates, min_reward_margin=8.0, reject_strategy="near_miss")
    assert p_ungated is not None and p_ungated.chosen_reward == 82.0

    # With completeness prerequisite >= 3.8, Candidate A is disqualified from chosen -> B wins cleanly!
    p_gated = select_dpo_pair(
        ctx,
        candidates,
        min_reward_margin=8.0,
        min_chosen_completeness=3.8,
        reject_strategy="near_miss",
    )
    assert p_gated is not None
    assert p_gated.chosen_reward == 79.0
    assert "never reached his eyes" in p_gated.chosen
    assert p_gated.rejected_reward == 65.0

    # Verify parse_pair_milestones handles R3 scaling curve milestones cleanly
    dpo_mod = _load_script("train_dpo_colab.py")
    assert dpo_mod.parse_pair_milestones("250, 500, 1000, 1500, 2000") == (250, 500, 1000, 1500, 2000)
    assert dpo_mod.parse_pair_milestones("") == ()
    with pytest.raises(ValueError, match="> 0"):
        dpo_mod.parse_pair_milestones("250,0")


def test_direct_frontier_blind_scoring_teacher_student_missing_mismatch_and_ties(tmp_path: Path) -> None:
    from webnovel_tl.rl_env import load_dpo_jsonl

    score_mod = _load_script("score_dpo_rollouts.py")

    # Fake judge scores deterministically by translation cue words (completely blind to origin!)
    class _CueJudge:
        request_count = 0
        total_input_tokens = 0

        def decide(self, text: str, questions: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
            self.request_count += 1
            if "GOLD_WIN" in text:
                sc = 3.9
            elif "MID_OK" in text:
                sc = 2.5
            elif "TIE_SAME" in text:
                sc = 3.0
            else:
                sc = 1.5
            return {qid: {"type": "score", "score": sc} for qid in questions}

    def _rec(case_id: str, domain: str, ko: str, student_answers: list[str], prev_tail: list[str] | None = None) -> dict[str, Any]:
        return {
            "case_id": case_id,
            "chunk_index": 0,
            "domain": domain,
            "genre": "fantasy",
            "source_lang": "ko",
            "source_paragraphs": [ko],
            "prev_tail": prev_tail or [],
            "prev_summary": "",
            "glossary": [],
            "rollouts": [
                {"raw_answer": f"[1] {ans}", "reasoning": "", "think_tokens": None, "forced_close": False}
                for ans in student_answers
            ],
        }

    # 1. Teacher wins (student=LOW, teacher=GOLD_WIN)
    # 2. Student wins (student=GOLD_WIN, teacher=MID_OK) -> student win preserved!
    # 3. Missing teacher -> falls back to student vs student (GOLD_WIN vs LOW)
    # 4. Context mismatch (prev_tail differs) -> teacher rejected, student vs student kept
    # 5. Tie (both TIE_SAME -> margin 0 < 5) -> dropped cleanly
    rollout_rows = [
        _rec("s_teacher_wins", "idiom", "그는 웃었다.", ["LOW stiff line."]),
        _rec("s_student_wins", "fantasy", "그녀는 달렸다.", ["GOLD_WIN vivid prose."]),
        _rec("s_missing_teacher", "literary", "비가 내렸다.", ["GOLD_WIN rain fell.", "LOW rain came down."]),
        _rec("s_ctx_mismatch", "drama", "문을 열었다.", ["MID_OK opened door.", "LOW door opened."], prev_tail=["Earlier line."]),
        _rec("s_tie", "idiom", "바람이 불었다.", ["TIE_SAME wind blew."]),
    ]
    frontier_scenes = [
        {
            "scene_id": "s_teacher_wins",
            "genre": "fantasy",
            "teacher_model": "Gemini Neon",
            "chunks": [{"chunk_index": 0, "source_paragraphs": ["그는 웃었다."], "prev_tail": [], "translations": ["GOLD_WIN natural smile."]}],
        },
        {
            "scene_id": "s_student_wins",
            "genre": "fantasy",
            "teacher_model": "Gemini Neon",
            "chunks": [{"chunk_index": 0, "source_paragraphs": ["그녀는 달렸다."], "prev_tail": [], "translations": ["MID_OK she ran."]}],
        },
        {
            "scene_id": "s_ctx_mismatch",
            "genre": "fantasy",
            "teacher_model": "Gemini Neon",
            "chunks": [{"chunk_index": 0, "source_paragraphs": ["문을 열었다."], "prev_tail": ["WRONG TAIL"], "translations": ["GOLD_WIN should be ignored."]}],
        },
        {
            "scene_id": "s_tie",
            "genre": "fantasy",
            "teacher_model": "Gemini Neon",
            "chunks": [{"chunk_index": 0, "source_paragraphs": ["바람이 불었다."], "prev_tail": [], "translations": ["TIE_SAME a breeze blew."]}],
        },
    ]

    frontier_path = tmp_path / "frontier.jsonl"
    frontier_path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in frontier_scenes) + "\n", encoding="utf-8")
    frontier_map = score_mod._expand_frontier_records(frontier_path)
    judge = _CueJudge()

    # Verify each case directly via score_prompt_rollouts
    p1, st1 = score_mod.score_prompt_rollouts(
        rollout_rows[0],
        judge_backend=judge,
        thinking_mode=False,
        concise_thinking_hint=False,
        min_margin=5.0,
        reject_strategy="near_miss",
        frontier_record=frontier_map.get(("s_teacher_wins", 0)),
        has_frontier_pool=True,
    )
    assert p1 is not None
    assert st1["teacher_status"] == "matched"
    assert st1["chosen_source"] == "Gemini Neon"
    assert st1["rejected_source"] == "student"

    p2, st2 = score_mod.score_prompt_rollouts(
        rollout_rows[1],
        judge_backend=judge,
        thinking_mode=False,
        concise_thinking_hint=False,
        min_margin=5.0,
        reject_strategy="near_miss",
        frontier_record=frontier_map.get(("s_student_wins", 0)),
        has_frontier_pool=True,
    )
    assert p2 is not None
    assert st2["teacher_status"] == "matched"
    assert st2["chosen_source"] == "student"
    assert st2["rejected_source"] == "Gemini Neon"

    p3, st3 = score_mod.score_prompt_rollouts(
        rollout_rows[2],
        judge_backend=judge,
        thinking_mode=False,
        concise_thinking_hint=False,
        min_margin=5.0,
        reject_strategy="near_miss",
        frontier_record=frontier_map.get(("s_missing_teacher", 0)),
        has_frontier_pool=True,
    )
    assert p3 is not None
    assert st3["teacher_status"] == "missing"
    assert st3["chosen_source"] == "student"
    assert st3["rejected_source"] == "student"

    p4, st4 = score_mod.score_prompt_rollouts(
        rollout_rows[3],
        judge_backend=judge,
        thinking_mode=False,
        concise_thinking_hint=False,
        min_margin=5.0,
        reject_strategy="near_miss",
        frontier_record=frontier_map.get(("s_ctx_mismatch", 0)),
        has_frontier_pool=True,
    )
    assert p4 is not None
    assert st4["teacher_status"] == "context_mismatch"
    assert "GOLD_WIN" not in p4.chosen
    assert st4["chosen_source"] == "student"

    p5, st5 = score_mod.score_prompt_rollouts(
        rollout_rows[4],
        judge_backend=judge,
        thinking_mode=False,
        concise_thinking_hint=False,
        min_margin=5.0,
        reject_strategy="near_miss",
        frontier_record=frontier_map.get(("s_tie", 0)),
        has_frontier_pool=True,
    )
    assert p5 is None
    assert st5["teacher_status"] == "matched"

    # End-to-end CLI check with --static-only + --emit-nested-sizes
    rollouts_path = tmp_path / "rollouts.jsonl"
    rollouts_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rollout_rows[:4]) + "\n", encoding="utf-8")
    out_jsonl = tmp_path / "pairs.jsonl"
    summary_json = tmp_path / "summary.json"
    rc = score_mod.main([
        "--rollouts-jsonl", str(rollouts_path),
        "--frontier-jsonl", str(frontier_path),
        "--output-jsonl", str(out_jsonl),
        "--summary-json", str(summary_json),
        "--static-only",
        "--min-margin", "5.0",
        "--emit-nested-sizes", "1,2",
    ])
    assert rc == 0
    summary = json.loads(summary_json.read_text(encoding="utf-8"))
    assert summary["teacher_status_counts"]["matched"] == 2
    assert summary["teacher_status_counts"]["missing"] == 1
    assert summary["teacher_status_counts"]["context_mismatch"] == 1


def test_merge_lora_adapters_endpoint_reproduction(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from safetensors.torch import load_file, save_file
    import zipfile

    merge_mod = _load_script("merge_lora_adapters.py")

    def _make_adapter(path: Path, seed: int) -> tuple[Any, Any]:
        g = torch.Generator().manual_seed(seed)
        a_w = torch.randn(4, 16, generator=g, dtype=torch.float32)
        b_w = torch.randn(12, 4, generator=g, dtype=torch.float32)
        cfg = {"r": 4, "lora_alpha": 8, "peft_type": "LORA"}
        st_path = tmp_path / f"tmp_{seed}.safetensors"
        save_file({"base_model.model.l0.lora_A.weight": a_w, "base_model.model.l0.lora_B.weight": b_w}, str(st_path))
        with zipfile.ZipFile(path, "w") as zf:
            zf.writestr("adapter_config.json", json.dumps(cfg))
            zf.write(st_path, "adapter_model.safetensors")
        return a_w, b_w

    zip_a = tmp_path / "a.zip"
    zip_b = tmp_path / "b.zip"
    a1, b1 = _make_adapter(zip_a, 1)
    a2, b2 = _make_adapter(zip_b, 2)
    dw_a = 2.0 * (b1 @ a1)
    dw_b = 2.0 * (b2 @ a2)

    for alpha, expected in ((0.0, dw_a), (1.0, dw_b), (0.5, 0.5 * dw_a + 0.5 * dw_b)):
        out_zip = tmp_path / f"m_{alpha}.zip"
        merge_mod.merge_adapters(zip_a, zip_b, out_zip, alpha=alpha)
        with zipfile.ZipFile(out_zip) as zf:
            out_st = tmp_path / f"out_{alpha}.safetensors"
            out_st.write_bytes(zf.read("adapter_model.safetensors"))
            sd = load_file(str(out_st))
        got_dw = 2.0 * (sd["base_model.model.l0.lora_B.weight"].float() @ sd["base_model.model.l0.lora_A.weight"].float())
        if alpha in (0.0, 1.0):
            assert torch.allclose(got_dw, expected, atol=1e-4, rtol=1e-4)
        else:
            # Rank-4 approximation of sum of two rank-4 matrices has non-zero singular tail;
            # verify merged update lies closer to target than either endpoint alone.
            err_merged = float(torch.linalg.norm(got_dw - expected))
            err_a = float(torch.linalg.norm(dw_a - expected))
            err_b = float(torch.linalg.norm(dw_b - expected))
            assert err_merged < min(err_a, err_b)





