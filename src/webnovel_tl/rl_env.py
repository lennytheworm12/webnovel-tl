"""Long-context reinforcement learning and DPO preference environment."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Sequence

from webnovel_tl.bench import TrackName, evaluate_document
from webnovel_tl.ir import (
    ComparisonDocument,
    GlossaryEntry,
    SegmentPair,
    SourceLang,
    assert_valid_document,
)
from webnovel_tl.judge import (
    CONTINUITY_RUBRIC_QUESTIONS,
    GENERAL_PROSE_RUBRIC_QUESTIONS,
    RUBRIC_QUESTIONS,
    DecisionBackend,
    format_rubric_input,
)
from webnovel_tl.readability import (
    detect_length_ratio_outlier,
    detect_unexpected_first_person_shift,
    evaluate_static_readability,
)
from webnovel_tl.translate import build_translation_messages, filter_active_glossary

_THINK_TAG_RE = re.compile(r"</?think>|<\|?channel\|?>|<\|think\|>", re.IGNORECASE)


@dataclass(frozen=True)
class ChunkContext:
    """Single continuous chunk rollout task with active glossary and rolling tail."""

    case_id: str
    chunk_index: int
    source_paragraphs: tuple[str, ...]
    prev_tail: tuple[str, ...] = ()
    glossary: tuple[GlossaryEntry, ...] = ()
    prev_summary: str = ""
    source_lang: SourceLang = SourceLang.KO
    genre: str = ""


@dataclass(frozen=True)
class HardGateResult:
    """Deterministic Layer 1 gate verification outcome for one chunk rollout."""

    passed: bool
    violations: tuple[str, ...]
    penalty: float


@dataclass(frozen=True)
class RewardBreakdown:
    """Composite RL reward combining hard deterministic gates and calibrated continuity rubric."""

    hard_gates: HardGateResult
    static_score: float
    continuity_score: float | None
    fluency_score: float | None
    voice_score: float | None
    completeness_score: float | None
    rubric_score: float | None
    total_reward: float
    think_tokens: int | None = None
    forced_close: bool = False
    think_penalty: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed_hard_gates": self.hard_gates.passed,
            "violations": list(self.hard_gates.violations),
            "gate_penalty": self.hard_gates.penalty,
            "static_score": self.static_score,
            "continuity_score": self.continuity_score,
            "fluency_score": self.fluency_score,
            "voice_score": self.voice_score,
            "completeness_score": self.completeness_score,
            "rubric_score": self.rubric_score,
            "total_reward": self.total_reward,
            "think_tokens": self.think_tokens,
            "forced_close": self.forced_close,
            "think_penalty": self.think_penalty,
        }


class PreferenceVerificationError(ValueError):
    """Raised when a PreferencePair fails structural or reward-ordering invariants."""

    def __init__(self, violations: Sequence[str]) -> None:
        self.violations = tuple(violations)
        summary = "; ".join(self.violations)
        super().__init__(
            f"Preference verification failed ({len(self.violations)} violation(s)): {summary}"
        )


@dataclass(frozen=True)
class PreferencePair:
    """DPO training preference pair derived from composite rollout scoring."""

    case_id: str
    chunk_index: int
    system_prompt: str
    user_prompt: str
    chosen: str
    rejected: str
    chosen_reward: float
    rejected_reward: float
    rejected_violations: tuple[str, ...]
    chosen_reasoning: str = ""
    rejected_reasoning: str = ""
    thinking_mode: bool = False
    mask_think_loss: bool = False
    sample_weight: float = 1.0
    chosen_edit_spans: tuple[tuple[int, int], ...] = ()
    rejected_edit_spans: tuple[tuple[int, int], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        record: dict[str, Any] = {
            "case_id": self.case_id,
            "chunk_index": self.chunk_index,
            "system_prompt": self.system_prompt,
            "user_prompt": self.user_prompt,
            "chosen": self.chosen,
            "rejected": self.rejected,
            "chosen_reward": self.chosen_reward,
            "rejected_reward": self.rejected_reward,
            "rejected_violations": list(self.rejected_violations),
        }
        if self.thinking_mode or self.chosen_reasoning or self.rejected_reasoning or self.mask_think_loss:
            record["thinking_mode"] = self.thinking_mode
            record["chosen_reasoning"] = self.chosen_reasoning
            record["rejected_reasoning"] = self.rejected_reasoning
        if self.mask_think_loss:
            record["mask_think_loss"] = True
        if self.sample_weight != 1.0:
            record["sample_weight"] = self.sample_weight
        if self.chosen_edit_spans:
            record["chosen_edit_spans"] = [[s, e] for s, e in self.chosen_edit_spans]
        if self.rejected_edit_spans:
            record["rejected_edit_spans"] = [[s, e] for s, e in self.rejected_edit_spans]
        return record


def format_numbered_chunk(paragraphs: Sequence[str]) -> str:
    """Format translated paragraphs in the pipeline's numbered [1]..[N] form."""
    return "\n".join(f"[{i}] {p}" for i, p in enumerate(paragraphs, start=1))


def extract_chunk_contexts(
    doc: ComparisonDocument,
    *,
    track: TrackName = "human",
    chunk_size: int = 8,
    rolling_tail_paragraphs: int = 3,
) -> list[ChunkContext]:
    """Build sequential ChunkContext tasks across a continuous ComparisonDocument."""
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
    if rolling_tail_paragraphs < 0:
        raise ValueError(
            f"rolling_tail_paragraphs must be >= 0, got {rolling_tail_paragraphs}"
        )
    assert_valid_document(doc)

    contexts: list[ChunkContext] = []
    segs = doc.segments
    for chunk_idx, start in enumerate(range(0, len(segs), chunk_size)):
        chunk_segs = segs[start : start + chunk_size]
        src_paras = tuple(s.raw for s in chunk_segs)
        if rolling_tail_paragraphs > 0 and start > 0:
            lo = max(0, start - rolling_tail_paragraphs)
            tail_list: list[str] = []
            for prev_seg in segs[lo:start]:
                text = getattr(prev_seg, track)
                if text and text.strip():
                    tail_list.append(text.strip())
            prev_tail = tuple(tail_list)
        else:
            prev_tail = ()
        active_glossary = filter_active_glossary(doc.glossary, src_paras)
        contexts.append(
            ChunkContext(
                case_id=doc.case_id,
                chunk_index=chunk_idx,
                source_paragraphs=src_paras,
                prev_tail=prev_tail,
                glossary=active_glossary,
                prev_summary=doc.prev_summary,
                source_lang=doc.source_lang,
                genre=doc.genre,
            )
        )
    return contexts


def _build_chunk_doc(
    ctx: ChunkContext,
    candidate_paragraphs: Sequence[str],
) -> ComparisonDocument:
    pairs = tuple(
        SegmentPair(index=idx, raw=raw, candidate=cand)
        for idx, (raw, cand) in enumerate(zip(ctx.source_paragraphs, candidate_paragraphs))
    )
    return ComparisonDocument(
        case_id=ctx.case_id,
        source_lang=ctx.source_lang,
        genre=ctx.genre,
        glossary=ctx.glossary,
        prev_summary=ctx.prev_summary,
        segments=pairs,
    )


def _add_unique(violations: list[str], tag: str) -> None:
    if tag not in violations:
        violations.append(tag)


def check_hard_gates(
    ctx: ChunkContext,
    candidate_paragraphs: Sequence[str],
    *,
    alignment_warnings: int = 0,
) -> HardGateResult:
    """Verify deterministic alignment, glossary, leak, quote, ratio, pronoun, and tense gates."""
    if alignment_warnings < 0:
        raise ValueError(f"alignment_warnings must be >= 0, got {alignment_warnings}")

    violations: list[str] = []
    if alignment_warnings > 0:
        violations.append("alignment_warning")

    if len(candidate_paragraphs) != len(ctx.source_paragraphs):
        violations.append("paragraph_count_mismatch")
        penalty = round(25.0 + 5.0 * min(5, len(violations)), 2)
        return HardGateResult(passed=False, violations=tuple(violations), penalty=penalty)

    if any(not (p and p.strip()) for p in candidate_paragraphs):
        violations.append("empty_paragraph")

    doc = _build_chunk_doc(ctx, candidate_paragraphs)
    bench_rep = evaluate_document(doc, track="candidate")
    static_rep = evaluate_static_readability(doc, track="candidate")

    for miss in bench_rep.glossary.missed:
        _add_unique(violations, f"glossary_miss:{miss.source}->{miss.expected_target}")

    if bench_rep.hanja_paren_leak_count > 0:
        _add_unique(violations, "hanja_paren_leak")
    if bench_rep.untranslated_cjk_count > 0:
        _add_unique(violations, "untranslated_cjk")
    if bench_rep.repetition_loop_count > 0:
        _add_unique(violations, "repetition_loop")
    if bench_rep.literal_sfx_count > 0:
        _add_unique(violations, "literal_sfx")
    if static_rep.romanized_sfx_count > 0:
        _add_unique(violations, "romanized_sfx")
    if static_rep.unbalanced_quote_count > 0:
        _add_unique(violations, "unbalanced_quotes")

    for raw, cand in zip(ctx.source_paragraphs, candidate_paragraphs):
        if cand and cand.strip():
            kind = detect_length_ratio_outlier(raw, cand)
            if kind is not None:
                _add_unique(violations, f"length_outlier:{kind}")

    if static_rep.pronoun_gender_mismatch_count > 0:
        _add_unique(violations, "pronoun_gender_mismatch")
    if static_rep.elder_honorific_downgrade_count > 0:
        _add_unique(violations, "elder_honorific_downgrade")
    if detect_unexpected_first_person_shift(
        ctx.source_paragraphs, candidate_paragraphs, prev_tail=ctx.prev_tail
    ):
        _add_unique(violations, "unexpected_first_person_shift")

    passed = len(violations) == 0
    penalty = 0.0 if passed else round(25.0 + 5.0 * min(5, len(violations)), 2)
    return HardGateResult(passed=passed, violations=tuple(violations), penalty=penalty)


def score_rollout(
    ctx: ChunkContext,
    candidate_paragraphs: Sequence[str],
    *,
    backend: DecisionBackend | None = None,
    alignment_warnings: int = 0,
    think_tokens: int | None = None,
    forced_close: bool = False,
    max_preferred_think_tokens: int = 450,
    rubric_mode: str = "continuity",
) -> RewardBreakdown:
    """Compute composite RL reward combining hard deterministic gates and optional Decision rubric."""
    if rubric_mode not in {"continuity", "standard", "general_prose"}:
        raise ValueError(
            "rubric_mode must be 'continuity', 'standard', or 'general_prose', "
            f"got {rubric_mode!r}"
        )
    if think_tokens is not None and think_tokens < 0:
        raise ValueError(f"think_tokens must be >= 0, got {think_tokens}")
    if max_preferred_think_tokens <= 0:
        raise ValueError(
            f"max_preferred_think_tokens must be > 0, got {max_preferred_think_tokens}"
        )

    think_penalty = 0.0
    if forced_close:
        think_penalty += 8.0
    if think_tokens is not None and think_tokens > max_preferred_think_tokens:
        think_penalty += min(
            12.0, round((think_tokens - max_preferred_think_tokens) / 50.0, 2)
        )
    think_penalty = round(think_penalty, 2)

    gates = check_hard_gates(ctx, candidate_paragraphs, alignment_warnings=alignment_warnings)
    if len(candidate_paragraphs) != len(ctx.source_paragraphs):
        return RewardBreakdown(
            hard_gates=gates,
            static_score=0.0,
            continuity_score=None,
            fluency_score=None,
            voice_score=None,
            completeness_score=None,
            rubric_score=None,
            total_reward=0.0,
            think_tokens=think_tokens,
            forced_close=forced_close,
            think_penalty=think_penalty,
        )

    doc = _build_chunk_doc(ctx, candidate_paragraphs)
    static_rep = evaluate_static_readability(doc, track="candidate")

    continuity_score: float | None = None
    fluency_score: float | None = None
    voice_score: float | None = None
    completeness_score: float | None = None
    rubric_score: float | None = None

    if backend is not None:
        items = [
            (i, raw, cand.strip())
            for i, (raw, cand) in enumerate(zip(ctx.source_paragraphs, candidate_paragraphs))
        ]
        prompt = format_rubric_input(
            items,
            glossary=ctx.glossary,
            prev_summary=ctx.prev_summary,
            prev_tail=ctx.prev_tail,
        )
        if rubric_mode == "standard":
            ans = backend.decide(prompt, RUBRIC_QUESTIONS)
            idiom = float(ans["idiom_fidelity"]["score"]) + 1.0
            fluency = float(ans["english_fluency"]["score"]) + 1.0
            voice = float(ans["dialogue_voice"]["score"]) + 1.0
            pronoun_ok = float(ans["pronoun_tense_ok"]["noul"])
            no_omit = float(ans["no_omission_hallucination"]["noul"])
            fluency_score = round(fluency, 2)
            voice_score = round(voice, 2)
            completeness_score = round(idiom, 2)
            continuity_score = None
            rubric_score = round(
                100.0
                * (
                    0.30 * ((idiom - 1.0) / 4.0)
                    + 0.30 * ((fluency - 1.0) / 4.0)
                    + 0.20 * ((voice - 1.0) / 4.0)
                    + 0.10 * pronoun_ok
                    + 0.10 * no_omit
                ),
                2,
            )
        elif rubric_mode == "general_prose":
            ans = backend.decide(prompt, GENERAL_PROSE_RUBRIC_QUESTIONS)
            fidelity = float(ans["meaning_idiom_fidelity"]["score"]) + 1.0
            fluency = float(ans["natural_english_fluency"]["score"]) + 1.0
            no_omit = float(ans["completeness_no_hallucination"]["noul"])
            completeness_score = round(fidelity, 2)
            fluency_score = round(fluency, 2)
            voice_score = None
            continuity_score = None
            rubric_score = round(
                100.0
                * (
                    0.40 * ((fidelity - 1.0) / 4.0)
                    + 0.35 * ((fluency - 1.0) / 4.0)
                    + 0.25 * no_omit
                ),
                2,
            )
        else:
            ans = backend.decide(prompt, CONTINUITY_RUBRIC_QUESTIONS)
            continuity = float(ans["cross_chunk_continuity"]["score"]) + 1.0
            fluency = float(ans["english_fluency"]["score"]) + 1.0
            voice = float(ans["dialogue_voice"]["score"]) + 1.0
            completeness = float(ans["completeness_subtext"]["score"]) + 1.0
            continuity_score = round(continuity, 2)
            fluency_score = round(fluency, 2)
            voice_score = round(voice, 2)
            completeness_score = round(completeness, 2)
            rubric_score = round(
                100.0
                * (
                    0.30 * ((continuity - 1.0) / 4.0)
                    + 0.30 * ((fluency - 1.0) / 4.0)
                    + 0.20 * ((voice - 1.0) / 4.0)
                    + 0.20 * ((completeness - 1.0) / 4.0)
                ),
                2,
            )

    base = rubric_score if rubric_score is not None else static_rep.static_score
    adjusted = base - think_penalty
    if gates.passed:
        total = round(max(0.0, min(100.0, adjusted)), 2)
    else:
        total = round(max(0.0, min(55.0, adjusted - gates.penalty)), 2)

    return RewardBreakdown(
        hard_gates=gates,
        static_score=static_rep.static_score,
        continuity_score=continuity_score,
        fluency_score=fluency_score,
        voice_score=voice_score,
        completeness_score=completeness_score,
        rubric_score=rubric_score,
        total_reward=total,
        think_tokens=think_tokens,
        forced_close=forced_close,
        think_penalty=think_penalty,
    )


def verify_preference_pair(pair: PreferencePair) -> list[str]:
    """Validate structural and reward-ordering invariants on a DPO PreferencePair."""
    violations: list[str] = []
    if not pair.case_id.strip():
        violations.append("case_id must be non-empty")
    if pair.chunk_index < 0:
        violations.append(f"chunk_index must be >= 0, got {pair.chunk_index}")
    if not pair.system_prompt.strip():
        violations.append("system_prompt must be non-empty")
    if not pair.user_prompt.strip():
        violations.append("user_prompt must be non-empty")
    if not pair.chosen.strip():
        violations.append("chosen must be non-empty")
    if not pair.rejected.strip():
        violations.append("rejected must be non-empty")
    if pair.chosen == pair.rejected:
        violations.append("chosen and rejected must differ")
    if not (0.0 <= pair.rejected_reward < pair.chosen_reward <= 100.0):
        violations.append(
            f"Expected 0 <= rejected_reward ({pair.rejected_reward}) < chosen_reward ({pair.chosen_reward}) <= 100"
        )
    if _THINK_TAG_RE.search(pair.chosen_reasoning):
        violations.append("chosen_reasoning must not contain <think> or </think> tags")
    if _THINK_TAG_RE.search(pair.rejected_reasoning):
        violations.append("rejected_reasoning must not contain <think> or </think> tags")
    if pair.thinking_mode and not pair.chosen_reasoning.strip():
        violations.append("chosen_reasoning must be non-empty when thinking_mode is True")
    if pair.mask_think_loss:
        if not pair.thinking_mode:
            violations.append("mask_think_loss requires thinking_mode=True")
        elif not pair.chosen_reasoning.strip():
            violations.append("mask_think_loss requires non-empty chosen_reasoning")
        elif pair.chosen_reasoning != pair.rejected_reasoning:
            violations.append("mask_think_loss requires chosen_reasoning == rejected_reasoning")
    if pair.sample_weight <= 0.0:
        violations.append(f"sample_weight must be > 0, got {pair.sample_weight}")
    for side_name, spans, text in (
        ("chosen_edit_spans", pair.chosen_edit_spans, pair.chosen),
        ("rejected_edit_spans", pair.rejected_edit_spans, pair.rejected),
    ):
        for idx, span in enumerate(spans):
            if len(span) != 2:
                violations.append(f"{side_name}[{idx}] must be a (start, end) pair")
                continue
            start, end = span
            if not (0 <= start <= end <= len(text)):
                violations.append(
                    f"{side_name}[{idx}] ({start}, {end}) out of bounds for len={len(text)}"
                )
    return violations


def assert_valid_preference_pair(pair: PreferencePair) -> None:
    violations = verify_preference_pair(pair)
    if violations:
        raise PreferenceVerificationError(violations)


VALID_REJECT_STRATEGIES: frozenset[str] = frozenset({"worst", "near_miss"})


def select_dpo_pair(
    ctx: ChunkContext,
    scored_candidates: Sequence[tuple[Sequence[str], RewardBreakdown]],
    *,
    min_reward_margin: float = 5.0,
    min_chosen_completeness: float = 0.0,
    candidate_reasonings: Sequence[str] | None = None,
    thinking_mode: bool = False,
    concise_thinking_hint: bool = False,
    reject_strategy: str = "worst",
) -> PreferencePair | None:
    """Select one clean (chosen, rejected) DPO pair from scored chunk rollouts.

    ``reject_strategy`` controls how the negative candidate is chosen:
    - ``"worst"`` (default): lowest-scoring candidate overall (preferring gate failures on ties).
    - ``"near_miss"`` (ALMA-R style): lowest-scoring *clean gate-passing* candidate that still
      clears ``min_reward_margin`` below ``chosen`` (contrasting great prose against stiff-but-valid
      near-misses instead of 1-in-8 formatting glitches), falling back to ``"worst"`` only when no
      clean near-miss qualifies.
    """
    if min_reward_margin <= 0.0:
        raise ValueError(f"min_reward_margin must be > 0, got {min_reward_margin}")
    if min_chosen_completeness < 0.0:
        raise ValueError(
            f"min_chosen_completeness must be >= 0, got {min_chosen_completeness}"
        )
    if reject_strategy not in VALID_REJECT_STRATEGIES:
        raise ValueError(
            f"reject_strategy must be one of {sorted(VALID_REJECT_STRATEGIES)}, got {reject_strategy!r}"
        )
    if candidate_reasonings is not None and len(candidate_reasonings) != len(scored_candidates):
        raise ValueError(
            f"candidate_reasonings length ({len(candidate_reasonings)}) must match "
            f"scored_candidates ({len(scored_candidates)})"
        )
    if len(scored_candidates) < 2:
        return None

    reasonings = (
        [r.strip() for r in candidate_reasonings]
        if candidate_reasonings is not None
        else ["" for _ in scored_candidates]
    )
    items = [
        (paras, bd, reason)
        for (paras, bd), reason in zip(scored_candidates, reasonings)
    ]

    clean = [
        item
        for item in items
        if item[1].hard_gates.passed and (not thinking_mode or bool(item[2]))
    ]
    if not clean:
        return None

    chosen_pool = (
        [
            item
            for item in clean
            if item[1].completeness_score is None
            or item[1].completeness_score >= min_chosen_completeness
        ]
        if min_chosen_completeness > 0.0
        else clean
    )
    if not chosen_pool:
        return None

    chosen_paras, chosen_bd, chosen_reason = max(chosen_pool, key=lambda item: item[1].total_reward)
    chosen_text = format_numbered_chunk(chosen_paras)

    if reject_strategy == "near_miss":
        clean_near_misses = [
            item
            for item in clean
            if (chosen_bd.total_reward - item[1].total_reward) >= min_reward_margin
            and format_numbered_chunk(item[0]) != chosen_text
        ]
        if clean_near_misses:
            rejected_paras, rejected_bd, rejected_reason = min(
                clean_near_misses, key=lambda item: item[1].total_reward
            )
        else:
            rejected_paras, rejected_bd, rejected_reason = min(
                items,
                key=lambda item: (item[1].total_reward, 0 if not item[1].hard_gates.passed else 1),
            )
    else:
        rejected_paras, rejected_bd, rejected_reason = min(
            items,
            key=lambda item: (item[1].total_reward, 0 if not item[1].hard_gates.passed else 1),
        )

    if chosen_bd.total_reward - rejected_bd.total_reward < min_reward_margin:
        return None

    rejected_text = format_numbered_chunk(rejected_paras)
    if chosen_text == rejected_text:
        return None

    sys_prompt, usr_prompt = build_translation_messages(
        ctx.source_paragraphs,
        active_glossary=ctx.glossary,
        prev_summary=ctx.prev_summary,
        rolling_tail=ctx.prev_tail,
        source_lang=ctx.source_lang,
        genre=ctx.genre,
        concise_thinking_hint=concise_thinking_hint,
    )
    pair = PreferencePair(
        case_id=ctx.case_id,
        chunk_index=ctx.chunk_index,
        system_prompt=sys_prompt,
        user_prompt=usr_prompt,
        chosen=chosen_text,
        rejected=rejected_text,
        chosen_reward=chosen_bd.total_reward,
        rejected_reward=rejected_bd.total_reward,
        rejected_violations=rejected_bd.hard_gates.violations,
        chosen_reasoning=chosen_reason,
        rejected_reasoning=rejected_reason,
        thinking_mode=thinking_mode,
    )
    assert_valid_preference_pair(pair)
    return pair


def _primary_defect_tag(bd: RewardBreakdown) -> str:
    """Identify a candidate's primary weakness for diverse multi-pair reject selection."""
    if not bd.hard_gates.passed and bd.hard_gates.violations:
        return f"gate:{bd.hard_gates.violations[0]}"
    dims = [
        (name, score)
        for name, score in (
            ("continuity", bd.continuity_score),
            ("fluency", bd.fluency_score),
            ("voice", bd.voice_score),
            ("completeness", bd.completeness_score),
        )
        if score is not None
    ]
    if dims:
        worst_name, _ = min(dims, key=lambda item: item[1])
        return f"dim:{worst_name}"
    return "static"


def select_multi_dpo_pairs(
    ctx: ChunkContext,
    scored_candidates: Sequence[tuple[Sequence[str], RewardBreakdown]],
    *,
    max_pairs: int = 4,
    min_reward_margin: float = 5.0,
    min_chosen_completeness: float = 0.0,
    candidate_reasonings: Sequence[str] | None = None,
    thinking_mode: bool = False,
    concise_thinking_hint: bool = False,
    reject_strategy: str = "near_miss",
) -> list[PreferencePair]:
    """Select up to ``max_pairs`` diverse (chosen, rejected) pairs with equal prompt weight.

    Deduplicates identical formatted translations, excludes ties / sub-margin gaps, and picks:
    1. Lowest-scoring eligible reject (matching ``select_dpo_pair`` when ``max_pairs=1``).
    2. Closest credible reject still clearing ``min_reward_margin`` below ``chosen``.
    3+. Rejects with distinct primary error types (rubric dimension or gate violation), then
        widest reward spread among remaining eligible candidates.

    Each returned pair carries ``sample_weight = 1.0 / len(pairs)`` so every prompt contributes
    total weight 1.0 regardless of how many pairs it yields.
    """
    if max_pairs < 1:
        raise ValueError(f"max_pairs must be >= 1, got {max_pairs}")
    if min_reward_margin <= 0.0:
        raise ValueError(f"min_reward_margin must be > 0, got {min_reward_margin}")
    if min_chosen_completeness < 0.0:
        raise ValueError(
            f"min_chosen_completeness must be >= 0, got {min_chosen_completeness}"
        )
    if reject_strategy not in VALID_REJECT_STRATEGIES:
        raise ValueError(
            f"reject_strategy must be one of {sorted(VALID_REJECT_STRATEGIES)}, got {reject_strategy!r}"
        )
    if candidate_reasonings is not None and len(candidate_reasonings) != len(scored_candidates):
        raise ValueError(
            f"candidate_reasonings length ({len(candidate_reasonings)}) must match "
            f"scored_candidates ({len(scored_candidates)})"
        )
    if len(scored_candidates) < 2:
        return []

    reasonings = (
        [r.strip() for r in candidate_reasonings]
        if candidate_reasonings is not None
        else ["" for _ in scored_candidates]
    )

    dedup_by_text: dict[str, tuple[int, Sequence[str], RewardBreakdown, str, str]] = {}
    for orig_idx, ((paras, bd), reason) in enumerate(zip(scored_candidates, reasonings)):
        text = format_numbered_chunk(paras)
        prev = dedup_by_text.get(text)
        if prev is None or bd.total_reward > prev[2].total_reward:
            dedup_by_text[text] = (orig_idx, paras, bd, reason, text)
    items = sorted(dedup_by_text.values(), key=lambda x: x[0])
    if len(items) < 2:
        return []

    clean = [
        item
        for item in items
        if item[2].hard_gates.passed and (not thinking_mode or bool(item[3]))
    ]
    if not clean:
        return []

    chosen_pool = (
        [
            item
            for item in clean
            if item[2].completeness_score is None
            or item[2].completeness_score >= min_chosen_completeness
        ]
        if min_chosen_completeness > 0.0
        else clean
    )
    if not chosen_pool:
        return []

    chosen = max(chosen_pool, key=lambda item: (item[2].total_reward, -item[0]))
    chosen_bd = chosen[2]
    chosen_reason = chosen[3]
    chosen_text = chosen[4]

    eligible_clean = [
        item
        for item in clean
        if item[4] != chosen_text and (chosen_bd.total_reward - item[2].total_reward) >= min_reward_margin
    ]
    eligible_all = [
        item
        for item in items
        if item[4] != chosen_text and (chosen_bd.total_reward - item[2].total_reward) >= min_reward_margin
    ]
    if not eligible_all:
        return []

    pool = list(eligible_clean if (reject_strategy == "near_miss" and eligible_clean) else eligible_all)
    selected: list[tuple[int, Sequence[str], RewardBreakdown, str, str]] = []
    used_texts: set[str] = set()
    seen_defects: set[str] = set()

    def _pick(cand: tuple[int, Sequence[str], RewardBreakdown, str, str]) -> None:
        selected.append(cand)
        used_texts.add(cand[4])
        seen_defects.add(_primary_defect_tag(cand[2]))

    # Slot 1: lowest-scoring eligible reject (exact near_miss / worst anchor).
    slot1 = min(
        pool,
        key=lambda item: (item[2].total_reward, 0 if not item[2].hard_gates.passed else 1, item[0]),
    )
    _pick(slot1)

    # Slot 2: closest credible reject (highest reward still clearing min_reward_margin).
    if len(selected) < max_pairs:
        rem = [item for item in pool if item[4] not in used_texts]
        if rem:
            slot2 = max(rem, key=lambda item: (item[2].total_reward, -item[0]))
            _pick(slot2)

    # Slots 3+: distinct primary defect types first, then max reward spacing from selected rejects.
    while len(selected) < max_pairs:
        rem = [item for item in pool if item[4] not in used_texts]
        if not rem:
            break
        unseen = [item for item in rem if _primary_defect_tag(item[2]) not in seen_defects]
        if unseen:
            nxt = min(unseen, key=lambda item: (item[2].total_reward, item[0]))
        else:
            sel_rewards = [s[2].total_reward for s in selected]
            nxt = max(
                rem,
                key=lambda item: (
                    min(abs(item[2].total_reward - r) for r in sel_rewards),
                    -item[0],
                ),
            )
        _pick(nxt)

    sys_prompt, usr_prompt = build_translation_messages(
        ctx.source_paragraphs,
        active_glossary=ctx.glossary,
        prev_summary=ctx.prev_summary,
        rolling_tail=ctx.prev_tail,
        source_lang=ctx.source_lang,
        genre=ctx.genre,
        concise_thinking_hint=concise_thinking_hint,
    )
    weight = 1.0 / len(selected)
    pairs: list[PreferencePair] = []
    for _idx, _paras, rej_bd, rej_reason, rej_text in selected:
        pair = PreferencePair(
            case_id=ctx.case_id,
            chunk_index=ctx.chunk_index,
            system_prompt=sys_prompt,
            user_prompt=usr_prompt,
            chosen=chosen_text,
            rejected=rej_text,
            chosen_reward=chosen_bd.total_reward,
            rejected_reward=rej_bd.total_reward,
            rejected_violations=rej_bd.hard_gates.violations,
            chosen_reasoning=chosen_reason,
            rejected_reasoning=rej_reason,
            thinking_mode=thinking_mode,
            sample_weight=weight,
        )
        assert_valid_preference_pair(pair)
        pairs.append(pair)
    return pairs


def build_nested_domain_balanced_order(
    domains: Sequence[str],
    *,
    seed: int = 42,
) -> list[int]:
    """Return a deterministic domain-balanced permutation whose prefixes are strictly nested."""
    import random

    if not domains:
        return []
    rng = random.Random(seed)
    by_domain: dict[str, list[int]] = {}
    for idx, dom in enumerate(domains):
        by_domain.setdefault(str(dom), []).append(idx)
    domain_keys = sorted(by_domain)
    totals: dict[str, int] = {}
    for d in domain_keys:
        rng.shuffle(by_domain[d])
        totals[d] = len(by_domain[d])

    picked: dict[str, int] = {d: 0 for d in domain_keys}
    order: list[int] = []
    for _ in range(len(domains)):
        active = [d for d in domain_keys if picked[d] < totals[d]]
        best_d = min(active, key=lambda d: ((picked[d] + 0.5) / totals[d], d))
        order.append(by_domain[best_d][picked[best_d]])
        picked[best_d] += 1
    return order


def dump_dpo_jsonl(pairs: Sequence[PreferencePair]) -> str:
    """Serialize validated PreferencePair records as canonical UTF-8 JSONL."""
    lines: list[str] = []
    for pair in pairs:
        assert_valid_preference_pair(pair)
        lines.append(json.dumps(pair.to_dict(), ensure_ascii=False))
    return ("\n".join(lines) + "\n") if lines else ""


def load_dpo_jsonl(text: str) -> list[PreferencePair]:
    """Load and validate PreferencePair records from UTF-8 JSONL."""
    pairs: list[PreferencePair] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        obj = json.loads(line)
        chosen_reasoning = obj.get("chosen_reasoning", "")
        if not isinstance(chosen_reasoning, str):
            raise ValueError("field 'chosen_reasoning' must be a string")
        rejected_reasoning = obj.get("rejected_reasoning", "")
        if not isinstance(rejected_reasoning, str):
            raise ValueError("field 'rejected_reasoning' must be a string")
        thinking_mode = obj.get("thinking_mode", False)
        if not isinstance(thinking_mode, bool):
            raise ValueError("field 'thinking_mode' must be a boolean")
        mask_think_loss = obj.get("mask_think_loss", False)
        if not isinstance(mask_think_loss, bool):
            raise ValueError("field 'mask_think_loss' must be a boolean")
        sample_weight_raw = obj.get("sample_weight", 1.0)
        if isinstance(sample_weight_raw, bool) or not isinstance(sample_weight_raw, (int, float)):
            raise ValueError("field 'sample_weight' must be a number")

        def _parse_spans(field_name: str) -> tuple[tuple[int, int], ...]:
            raw_spans = obj.get(field_name)
            if raw_spans is None:
                return ()
            if not isinstance(raw_spans, list):
                raise ValueError(f"field {field_name!r} must be a list of [start, end] pairs")
            parsed: list[tuple[int, int]] = []
            for item in raw_spans:
                if (
                    not isinstance(item, (list, tuple))
                    or len(item) != 2
                    or isinstance(item[0], bool)
                    or isinstance(item[1], bool)
                    or not isinstance(item[0], int)
                    or not isinstance(item[1], int)
                ):
                    raise ValueError(f"invalid span entry in {field_name!r}: {item!r}")
                parsed.append((int(item[0]), int(item[1])))
            return tuple(parsed)

        chosen_edit_spans = _parse_spans("chosen_edit_spans")
        rejected_edit_spans = _parse_spans("rejected_edit_spans")

        pair = PreferencePair(
            case_id=str(obj["case_id"]),
            chunk_index=int(obj["chunk_index"]),
            system_prompt=str(obj["system_prompt"]),
            user_prompt=str(obj["user_prompt"]),
            chosen=str(obj["chosen"]),
            rejected=str(obj["rejected"]),
            chosen_reward=float(obj["chosen_reward"]),
            rejected_reward=float(obj["rejected_reward"]),
            rejected_violations=tuple(str(v) for v in obj.get("rejected_violations", ())),
            chosen_reasoning=chosen_reasoning,
            rejected_reasoning=rejected_reasoning,
            thinking_mode=thinking_mode,
            mask_think_loss=mask_think_loss,
            sample_weight=float(sample_weight_raw),
            chosen_edit_spans=chosen_edit_spans,
            rejected_edit_spans=rejected_edit_spans,
        )
        assert_valid_preference_pair(pair)
        pairs.append(pair)
    return pairs
