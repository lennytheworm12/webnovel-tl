"""Unit and numerical-equivalence tests for Roadmap #4 (Minimal-Edit Pairs) & #5 (Token-Level DPO)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from webnovel_tl.ir import GlossaryEntry, SourceLang
from webnovel_tl.minimal_edits import (
    CharSpan,
    EditErrorCategory,
    EditOutcome,
    MinimalEditRecord,
    MinimalEditVerificationError,
    ParagraphEdit,
    build_minimal_edit_messages,
    build_minimal_edit_record_from_payload,
    compute_edit_char_spans,
    dump_minimal_edits_jsonl,
    load_minimal_edits_jsonl,
    minimal_edit_to_preference_pair,
    parse_minimal_edit_response,
    verify_minimal_edit_record,
)
from webnovel_tl.rl_env import (
    ChunkContext,
    PreferencePair,
    PreferenceVerificationError,
    assert_valid_preference_pair,
    dump_dpo_jsonl,
    load_dpo_jsonl,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_dpo_trainer() -> Any:
    script_path = REPO_ROOT / "scripts" / "train_dpo_colab.py"
    spec = importlib.util.spec_from_file_location("train_dpo_colab_r5", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["train_dpo_colab_r5"] = mod
    spec.loader.exec_module(mod)
    return mod


def _sample_ctx() -> ChunkContext:
    return ChunkContext(
        case_id="synth_minimal_01",
        chunk_index=0,
        source_paragraphs=(
            "그제야 그는 문을 열었다.",
            "복도에는 아무도 없었다.",
            "서연은 검을 쥐고 조용히 숨을 골랐다.",
        ),
        glossary=(GlossaryEntry(source="서연", target="Seoyeon", notes="female"),),
        prev_summary="Seoyeon waits outside the inner hall.",
        prev_tail=("The corridor fell completely silent.",),
        source_lang=SourceLang.KO,
        genre="murim",
    )


def test_compute_edit_char_spans_replacement_omission_and_deletion() -> None:
    draft = (
        "[1] He opened the door.\n"
        "[2] Nobody was in the hall.\n"
        "[3] Seoyeon gripped her sword furiously and steadied her breath."
    )
    corrected = (
        "[1] Only then did he open the door.\n"
        "[2] Nobody was in the dark hall.\n"
        "[3] Seoyeon gripped her sword and steadied her breath."
    )
    diff = compute_edit_char_spans(draft, corrected, expected_paragraphs=3)
    assert diff.changed_paragraph_indices == (1, 2, 3)
    assert 0.0 < diff.changed_char_ratio < 0.35

    # Paragraph 1 replacement covers "Only then did he open" / "He opened"
    chosen_slices = [corrected[s.start : s.end] for s in diff.chosen_edit_spans]
    rejected_slices = [draft[s.start : s.end] for s in diff.rejected_edit_spans]
    assert any("Only then" in sl for sl in chosen_slices)
    assert any("dark " in sl or "dark" in sl for sl in chosen_slices)
    assert any("furiously" in sl for sl in rejected_slices)

    # Pure omission in [2] ("dark ") yields a zero-width boundary point in rejected
    zero_width_rej = [s for s in diff.rejected_edit_spans if s.start == s.end]
    assert len(zero_width_rej) >= 1
    # Pure deletion in [3] (" furiously") yields a zero-width boundary point in chosen
    zero_width_cho = [s for s in diff.chosen_edit_spans if s.start == s.end]
    assert len(zero_width_cho) >= 1


def test_compute_edit_char_spans_isolates_repeated_phrases_by_paragraph() -> None:
    draft = (
        "[1] He opened the door.\n"
        "[2] He opened the door.\n"
        "[3] He opened the door."
    )
    corrected = (
        "[1] He opened the door.\n"
        "[2] Only then did he open the door.\n"
        "[3] He opened the door."
    )
    diff = compute_edit_char_spans(draft, corrected, expected_paragraphs=3)
    assert diff.changed_paragraph_indices == (2,)
    line2_start_c = corrected.index("[2] ")
    line3_start_c = corrected.index("[3] ")
    for sp in diff.chosen_edit_spans:
        assert line2_start_c <= sp.start <= sp.end <= line3_start_c


def test_parse_minimal_edit_response_and_jsonl_roundtrip() -> None:
    ctx = _sample_ctx()
    draft_paras = [
        "He opened the door.",
        "There was no one in the corridor.",
        "Seoyeon gripped her sword and quietly steadied her breath.",
    ]
    msgs = build_minimal_edit_messages(
        ctx,
        draft_paras,
        diagnostic_hints=["Check timing cue in [1]."],
    )
    assert len(msgs) == 2
    assert "Active Glossary" in msgs[1]["content"]
    assert "그제야 그는 문을 열었다." in msgs[1]["content"]

    raw_json = json.dumps(
        {
            "outcome": "edited",
            "edits": [
                {
                    "paragraph_index": 1,
                    "error_category": "omission",
                    "source_evidence_ko": "그제야",
                    "draft_span": "He opened",
                    "edited_span": "Only then did he open",
                    "reason": "Restores the omitted timing cue '그제야'.",
                }
            ],
            "corrected_paragraphs": [
                "Only then did he open the door.",
                "There was no one in the corridor.",
                "Seoyeon gripped her sword and quietly steadied her breath.",
            ],
        },
        ensure_ascii=False,
    )
    rec = parse_minimal_edit_response(
        f"```json\n{raw_json}\n```",
        ctx,
        draft_paras,
        domain="murim_fantasy",
        teacher_model="gemini-4-neon",
    )
    assert rec.outcome == EditOutcome.EDITED
    assert rec.changed_paragraph_count == 1
    assert 0.0 < rec.changed_char_ratio < 0.25

    dumped = dump_minimal_edits_jsonl([rec])
    reloaded = load_minimal_edits_jsonl(dumped)
    assert reloaded == [rec]

    pair = minimal_edit_to_preference_pair(
        ctx,
        rec,
        chosen_reward=84.0,
        rejected_reward=71.0,
    )
    assert pair.chosen_edit_spans
    assert pair.rejected_edit_spans
    reloaded_pairs = load_dpo_jsonl(dump_dpo_jsonl([pair]))
    assert reloaded_pairs == [pair]


def test_minimal_edit_no_change_and_review_outcomes() -> None:
    ctx = _sample_ctx()
    draft_paras = [
        "Only then did he open the door.",
        "There was no one in the corridor.",
        "Seoyeon gripped her sword and quietly steadied her breath.",
    ]
    no_change = build_minimal_edit_record_from_payload(
        ctx,
        draft_paras,
        {"outcome": "no_change", "edits": [], "corrected_paragraphs": draft_paras},
        domain="murim_fantasy",
    )
    assert no_change.outcome == EditOutcome.NO_CHANGE
    assert no_change.changed_char_ratio == 0.0
    assert no_change.chosen_edit_spans == ()
    assert load_minimal_edits_jsonl(dump_minimal_edits_jsonl([no_change])) == [no_change]

    with pytest.raises(ValueError, match="outcome='edited'"):
        minimal_edit_to_preference_pair(ctx, no_change, chosen_reward=80.0, rejected_reward=70.0)

    review = build_minimal_edit_record_from_payload(
        ctx,
        draft_paras,
        {
            "outcome": "review",
            "review_note": "Subject pronoun in [1] ambiguous without earlier scene.",
            "edits": [],
            "corrected_paragraphs": draft_paras,
        },
        domain="murim_fantasy",
    )
    assert review.outcome == EditOutcome.REVIEW
    assert load_minimal_edits_jsonl(dump_minimal_edits_jsonl([review])) == [review]


def test_minimal_edit_verifier_rejects_full_rewrites_and_ungrounded_evidence() -> None:
    ctx = _sample_ctx()
    draft_paras = [
        "He opened the door.",
        "There was no one in the corridor.",
        "Seoyeon gripped her sword and quietly steadied her breath.",
    ]
    # Hallucinated Korean source evidence not in paragraph [1]
    with pytest.raises(MinimalEditVerificationError, match="source_evidence_ko"):
        build_minimal_edit_record_from_payload(
            ctx,
            draft_paras,
            {
                "outcome": "edited",
                "edits": [
                    {
                        "paragraph_index": 1,
                        "error_category": "omission",
                        "source_evidence_ko": "존재하지않는단어",
                        "draft_span": "He opened",
                        "edited_span": "Only then did he open",
                    }
                ],
                "corrected_paragraphs": [
                    "Only then did he open the door.",
                    draft_paras[1],
                    draft_paras[2],
                ],
            },
            domain="murim_fantasy",
        )

    # Full rewrite masquerading as minimal edit (> 45% chars changed)
    with pytest.raises(MinimalEditVerificationError, match="full rewrite"):
        build_minimal_edit_record_from_payload(
            ctx,
            draft_paras,
            {
                "outcome": "edited",
                "edits": [
                    {
                        "paragraph_index": 1,
                        "error_category": "voice",
                        "source_evidence_ko": "그제야",
                        "draft_span": "He opened the door.",
                        "edited_span": "At long last, the tall warrior pushed wide the heavy timber portal.",
                    }
                ],
                "corrected_paragraphs": [
                    "At long last, the tall warrior pushed wide the heavy timber portal.",
                    "Not a single living soul lingered anywhere down the shadowy passageway.",
                    "Clenching the hilt of her cold blade tightly, Seoyeon drew a deep, hushed breath.",
                ],
            },
            domain="murim_fantasy",
        )


def test_preference_pair_rejects_out_of_bounds_edit_spans() -> None:
    bad = PreferencePair(
        case_id="c1",
        chunk_index=0,
        system_prompt="sys",
        user_prompt="usr",
        chosen="[1] Only then did he open the door.",
        rejected="[1] He opened the door.",
        chosen_reward=80.0,
        rejected_reward=70.0,
        rejected_violations=(),
        chosen_edit_spans=((0, 999),),
    )
    with pytest.raises(PreferenceVerificationError, match="out of bounds"):
        assert_valid_preference_pair(bad)


class _WordOffsetTokenizer:
    """Deterministic whitespace/token tokenizer supporting optional fast offset_mapping & Unicode."""

    def __init__(self, *, support_offsets: bool = True) -> None:
        self.support_offsets = support_offsets
        self.bos_token = "<bos>"
        self.eos_token = "<eos>"
        self.pad_token = "<pad>"
        self.pad_token_id = 0
        self.eos_token_id = 1
        self.all_special_ids = [0, 1, 2]
        self._tok2id: dict[str, int] = {"<pad>": 0, "<eos>": 1, "<bos>": 2}
        self._id2tok: dict[int, str] = {0: "<pad>", 1: "<eos>", 2: "<bos>"}

    def _split_spans(self, text: str) -> list[tuple[str, int, int]]:
        import re

        out: list[tuple[str, int, int]] = []
        for m in re.finditer(r"<[^>]+>|[^\s\w]|\w+", text, flags=re.UNICODE):
            out.append((m.group(0), m.start(), m.end()))
        return out

    def _intern(self, tok: str) -> int:
        if tok not in self._tok2id:
            tid = len(self._tok2id)
            self._tok2id[tok] = tid
            self._id2tok[tid] = tok
        return self._tok2id[tok]

    def __call__(
        self,
        text: str,
        *,
        add_special_tokens: bool = True,
        return_offsets_mapping: bool = False,
    ) -> dict[str, Any]:
        ids: list[int] = []
        offsets: list[tuple[int, int]] = []
        if add_special_tokens:
            ids.append(2)
            offsets.append((0, 0))
        for tok, s, e in self._split_spans(text):
            ids.append(self._intern(tok))
            offsets.append((s, e))
        res: dict[str, Any] = {"input_ids": ids}
        if return_offsets_mapping and self.support_offsets:
            res["offset_mapping"] = offsets
        return res

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        parts = []
        for tid in ids:
            if skip_special_tokens and tid in self.all_special_ids:
                continue
            parts.append(self._id2tok.get(int(tid), ""))
        return "".join(parts)


@pytest.mark.parametrize("support_offsets", [True, False])
def test_roadmap5_span_mapping_unicode_omission_repeated_padding_truncation(
    support_offsets: bool,
) -> None:
    mod = _load_dpo_trainer()
    tok = _WordOffsetTokenizer(support_offsets=support_offsets)

    prompt = "<start_of_turn>user\n한국어 원문: 그제야 그는 문을 열었다.\n<end_of_turn>\n<start_of_turn>model\n"
    chosen_ans = "[1] Only then did he open the door.\n[2] He opened the door."
    rejected_ans = "[1] He opened the door.\n[2] He opened the door."

    chosen_full = prompt + chosen_ans + "<end_of_turn>"
    rejected_full = prompt + rejected_ans + "<end_of_turn>"

    diff = compute_edit_char_spans(rejected_ans, chosen_ans, expected_paragraphs=2)
    prompt_ids = tok(prompt, add_special_tokens=True)["input_ids"]
    chosen_ids = prompt_ids + tok(chosen_full[len(prompt) :], add_special_tokens=False)["input_ids"]
    rejected_ids = prompt_ids + tok(rejected_full[len(prompt) :], add_special_tokens=False)["input_ids"]

    # Chosen: boost ONLY paragraph [1]'s edited tokens, NOT repeated paragraph [2]
    w_c, denom_c = mod.map_char_spans_to_completion_weights(
        tok,
        chosen_full,
        chosen_ids,
        loss_start_len=len(prompt_ids),
        answer_char_start=len(prompt),
        answer_char_end=len(prompt) + len(chosen_ans),
        char_spans=[s.to_tuple() for s in diff.chosen_edit_spans],
        edit_span_weight=2.0,
        unchanged_weight=1.0,
        add_special_tokens=True,
        pad_token_id=tok.pad_token_id,
        norm_mode="mean",
    )
    assert len(w_c) == len(chosen_ids) - len(prompt_ids)
    assert pytest.approx(sum(w_c), rel=1e-5) == len(w_c)
    assert pytest.approx(denom_c, rel=1e-5) == len(w_c)
    assert min(w_c) > 0.0  # unchanged prose keeps strictly nonzero weight
    assert max(w_c) == pytest.approx(2.0 * min(w_c), rel=1e-5)

    # Confirm the repeated second line ("He opened the door") stayed at base weight, not boosted
    comp_tokens_c = [tok.decode([tid]) for tid in chosen_ids[len(prompt_ids) :]]
    idx_only = comp_tokens_c.index("Only")
    idx_second_line_opened = len(comp_tokens_c) - 1 - comp_tokens_c[::-1].index("opened")
    assert w_c[idx_only] == pytest.approx(2.0 * w_c[idx_second_line_opened], rel=1e-5)

    # Pure omission insertion (zero-width boundary on rejected) marks adjacent decision boundary
    rej_omit = "[1] Nobody was in the hall."
    cho_omit = "[1] Nobody was in the dark hall."
    omit_diff = compute_edit_char_spans(rej_omit, cho_omit, expected_paragraphs=1)
    assert all(s.start == s.end for s in omit_diff.rejected_edit_spans)
    r_full_omit = prompt + rej_omit + "<end_of_turn>"
    r_ids_omit = prompt_ids + tok(r_full_omit[len(prompt) :], add_special_tokens=False)["input_ids"]
    # Append explicit padding tokens to verify pad masking -> 0.0
    r_ids_padded = r_ids_omit + [tok.pad_token_id, tok.pad_token_id]
    w_r, denom_r = mod.map_char_spans_to_completion_weights(
        tok,
        r_full_omit,
        r_ids_padded,
        loss_start_len=len(prompt_ids),
        answer_char_start=len(prompt),
        answer_char_end=len(prompt) + len(rej_omit),
        char_spans=[s.to_tuple() for s in omit_diff.rejected_edit_spans],
        edit_span_weight=2.0,
        unchanged_weight=1.0,
        add_special_tokens=True,
        pad_token_id=tok.pad_token_id,
        norm_mode="mean",
    )
    assert w_r[-2:] == [0.0, 0.0]
    active_r = [x for x in w_r if x > 0.0]
    assert denom_r == pytest.approx(len(active_r), rel=1e-5)
    assert max(active_r) == pytest.approx(2.0 * min(active_r), rel=1e-5)
    # Exactly the token at the omission boundary ("hall") got boosted
    comp_r_toks = [tok.decode([tid]) for tid in r_ids_padded[len(prompt_ids) :]]
    assert w_r[comp_r_toks.index("hall")] == pytest.approx(max(active_r), rel=1e-5)

    # Truncation safety: truncating before the span does not crash and leaves visible tokens uniform
    trunc_ids = chosen_ids[: len(prompt_ids) + 2]
    w_trunc, _ = mod.map_char_spans_to_completion_weights(
        tok,
        chosen_full,
        trunc_ids,
        loss_start_len=len(prompt_ids),
        answer_char_start=len(prompt),
        answer_char_end=len(prompt) + len(chosen_ans),
        char_spans=[(len(chosen_ans) - 5, len(chosen_ans) - 1)],
        edit_span_weight=2.0,
        unchanged_weight=1.0,
        add_special_tokens=True,
        pad_token_id=tok.pad_token_id,
        norm_mode="mean",
    )
    assert len(w_trunc) == 2
    assert w_trunc == pytest.approx([1.0, 1.0], rel=1e-5)


def test_roadmap5_uniform_weights_recover_exact_loss_and_gradients() -> None:
    torch = pytest.importorskip("torch")
    mod = _load_dpo_trainer()

    class _TinyCausalLM(torch.nn.Module):
        def __init__(self, vocab: int = 32, dim: int = 8) -> None:
            super().__init__()
            self.emb = torch.nn.Embedding(vocab, dim)
            self.head = torch.nn.Linear(dim, vocab, bias=False)

        def forward(self, input_ids: Any) -> Any:
            logits = self.head(self.emb(input_ids))
            return type("Out", (), {"logits": logits})()

    torch.manual_seed(7)
    base_state = _TinyCausalLM().state_dict()
    c_ids = torch.tensor([[2, 4, 5, 6, 7, 8, 9, 1]], dtype=torch.long)
    r_ids = torch.tensor([[2, 4, 5, 10, 11, 12, 1]], dtype=torch.long)
    prompt_len = 3

    for loss_type in ("dpo", "cpo"):
        m_ref = _TinyCausalLM()
        m_ref.load_state_dict(base_state)
        m_base = _TinyCausalLM()
        m_base.load_state_dict(base_state)
        m_unif = _TinyCausalLM()
        m_unif.load_state_dict(base_state)

        with torch.no_grad():
            ref_c = float(mod._sequence_logprob(m_ref, c_ids, prompt_len).item())
            ref_r = float(mod._sequence_logprob(m_ref, r_ids, prompt_len).item())

        # Baseline (token_weights=None)
        pi_c0 = mod._sequence_logprob(m_base, c_ids, prompt_len)
        pi_r0 = mod._sequence_logprob(m_base, r_ids, prompt_len)
        loss0, _ = mod.compute_dpo_loss(
            pi_c0,
            pi_r0,
            ref_c if loss_type == "dpo" else None,
            ref_r if loss_type == "dpo" else None,
            beta=0.2,
            nll_weight=0.1,
            chosen_token_count=c_ids.shape[1] - prompt_len,
            rejected_token_count=r_ids.shape[1] - prompt_len,
            loss_type=loss_type,
        )
        loss0.backward()

        # Explicit uniform token weights (1.0 everywhere, mean-normalized)
        w_c_unif, d_c = mod.normalize_token_weights([1.0] * (c_ids.shape[1] - prompt_len), norm_mode="mean")
        w_r_unif, d_r = mod.normalize_token_weights([1.0] * (r_ids.shape[1] - prompt_len), norm_mode="mean")
        with torch.no_grad():
            ref_c1 = float(mod._sequence_logprob(m_ref, c_ids, prompt_len, token_weights=w_c_unif).item())
            ref_r1 = float(mod._sequence_logprob(m_ref, r_ids, prompt_len, token_weights=w_r_unif).item())
        pi_c1 = mod._sequence_logprob(m_unif, c_ids, prompt_len, token_weights=w_c_unif)
        pi_r1 = mod._sequence_logprob(m_unif, r_ids, prompt_len, token_weights=w_r_unif)
        loss1, _ = mod.compute_dpo_loss(
            pi_c1,
            pi_r1,
            ref_c1 if loss_type == "dpo" else None,
            ref_r1 if loss_type == "dpo" else None,
            beta=0.2,
            nll_weight=0.1,
            chosen_token_count=d_c,
            rejected_token_count=d_r,
            loss_type=loss_type,
        )
        loss1.backward()

        assert abs(float(loss0.item()) - float(loss1.item())) < 1e-6
        for (n0, p0), (n1, p1) in zip(m_base.named_parameters(), m_unif.named_parameters()):
            assert n0 == n1
            assert p0.grad is not None and p1.grad is not None
            assert float((p0.grad - p1.grad).abs().max().item()) < 1e-6

    # Length-normalized sum mode with 2x edit boost changes loss & keeps sum(w)==1.0
    w_c_boost, d_c_sum = mod.normalize_token_weights([2.0, 2.0, 1.0, 1.0, 1.0], norm_mode="sum")
    w_r_boost, d_r_sum = mod.normalize_token_weights([2.0, 1.0, 1.0, 1.0], norm_mode="sum")
    assert sum(w_c_boost) == pytest.approx(1.0, rel=1e-6)
    assert d_c_sum == 1.0 and d_r_sum == 1.0
    m_boost = _TinyCausalLM()
    m_boost.load_state_dict(base_state)
    pi_cb = mod._sequence_logprob(m_boost, c_ids, prompt_len, token_weights=w_c_boost)
    pi_rb = mod._sequence_logprob(m_boost, r_ids, prompt_len, token_weights=w_r_boost)
    loss_b, metrics_b = mod.compute_dpo_loss(
        pi_cb,
        pi_rb,
        None,
        None,
        beta=2.0,
        nll_weight=0.1,
        chosen_token_count=d_c_sum,
        rejected_token_count=d_r_sum,
        loss_type="cpo",
    )
    loss_b.backward()
    assert metrics_b["loss"] > 0.0
    assert m_boost.head.weight.grad is not None
    assert float(m_boost.head.weight.grad.abs().sum().item()) > 0.0
