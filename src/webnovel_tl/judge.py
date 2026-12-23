"""Layer 2 calibrated prose rubric and swapped pairwise A/B evaluation via Decisions API."""

from __future__ import annotations

import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Callable, Literal, Mapping, Protocol, Sequence

from webnovel_tl.bench import TrackName
from webnovel_tl.ir import ComparisonDocument, GlossaryEntry, assert_valid_document

_TRANSIENT_CODES = frozenset({429, 500, 502, 503, 504})
DEFAULT_DECISION_MODEL = "gemini-decision-2"

RUBRIC_QUESTIONS: dict[str, dict[str, Any]] = {
    "idiom_fidelity": {
        "type": "score",
        "instructions": (
            "Rate how accurately the English translation conveys the Korean source meaning, "
            "idioms, and figurative expressions without literal calques."
        ),
        "criteria": [
            "Severe mistranslations, literal Korean calques, or nonsense distorting meaning.",
            "Multiple awkward literalisms or idiom errors that hurt comprehension.",
            "Core meaning mostly intact, but several idioms or nuances read stiffly.",
            "Accurate meaning and solid idiom handling with only minor awkwardness.",
            "Idioms, nuance, and subtext are conveyed naturally and faithfully in English.",
        ],
    },
    "english_fluency": {
        "type": "score",
        "instructions": (
            "Rate how smoothly the English reads as fiction prose, free of stiff "
            "translationese or awkward sentence rhythm."
        ),
        "criteria": [
            "Broken grammar, machine-translated syntax, or unreadable phrasing.",
            "Noticeably stiff, repetitive, or clunky translationese throughout.",
            "Understandable English, though sentence rhythm feels flat or uneven.",
            "Clean, smooth, grammatical prose that reads comfortably.",
            "Publication-grade literary English prose with natural rhythm and varied phrasing.",
        ],
    },
    "dialogue_voice": {
        "type": "score",
        "instructions": (
            "Rate dialogue naturalness, character voice/honorific handling, and sound effects "
            "(penalize robotic SFX like Startled! or untranslated Romanized stems like Eung-aeng)."
        ),
        "criteria": [
            "Robotic dialogue, literal SFX exclamations, or broken honorifics.",
            "Stiff, unnatural speech or awkward sound effects that break immersion.",
            "Passable dialogue and sound effects, though tone feels somewhat generic.",
            "Natural-sounding speech, appropriate register/honorifics, and clean sound effects.",
            "Expressive character voices, spot-on social register, and vivid natural SFX.",
        ],
    },
    "pronoun_tense_ok": {
        "type": "noul",
        "instructions": (
            "Does this translation keep character pronouns/genders aligned with context "
            "and keep narration tense consistent without jarring mid-scene flips?"
        ),
        "criteria": {
            "true_description": (
                "Pronouns/genders match character context and narration tense stays consistent."
            ),
            "false_description": (
                "Contains wrong character pronouns/genders or jarring mid-scene tense flips."
            ),
        },
    },
    "no_omission_hallucination": {
        "type": "noul",
        "instructions": (
            "Are all Korean clauses translated completely without dropped sentences or "
            "invented details?"
        ),
        "criteria": {
            "true_description": (
                "Faithful coverage of all source clauses without omissions or hallucinations."
            ),
            "false_description": (
                "Drops meaningful source content or invents ungrounded details."
            ),
        },
    },
}

PAIRWISE_QUESTIONS: dict[str, dict[str, Any]] = {
    "winner": {
        "type": "choice",
        "instructions": (
            "Compare Candidate A and Candidate B as English webnovel translations of the Korean "
            "source. Which reads more naturally, captures Korean idioms accurately, and "
            "preserves proper character voice and continuity?"
        ),
        "criteria": {
            "a_better": "Candidate A is clearly better overall in readability, idiom fidelity, and prose flow.",
            "b_better": "Candidate B is clearly better overall in readability, idiom fidelity, and prose flow.",
            "tie": "Both translations are essentially equal in overall quality.",
        },
    }
}

CONTINUITY_RUBRIC_QUESTIONS: dict[str, dict[str, Any]] = {
    "cross_chunk_continuity": {
        "type": "score",
        "instructions": (
            "Rate how seamlessly this chunk continues the Preceding Translated Context and Story Context: "
            "correct dropped-subject pronouns, consistent character genders/names/titles, "
            "clear speaker attribution in multi-turn dialogue, and consistent narration tense."
        ),
        "criteria": [
            "Severe pronoun/gender flips, wrong speakers, broken names, or jarring tense shifts.",
            "Multiple confusing pronoun/attribution slips or inconsistent terms across paragraphs.",
            "Mostly follows context, with occasional minor pronoun ambiguity or tense wobble.",
            "Smooth, accurate continuity of pronouns, speakers, names, and tense.",
            "Seamless native narrative flow across chunk boundaries with zero attribution friction.",
        ],
    },
    "english_fluency": {
        "type": "score",
        "instructions": (
            "Rate how intuitively and naturally the English reads as modern fiction prose, "
            "with varied sentence rhythm and zero Korean word-order stiffness."
        ),
        "criteria": [
            "Broken syntax, unreadable machine phrasing, or incoherent sentences.",
            "Heavy translationese, awkward calques, or repetitive robotic sentence openings.",
            "Understandable English, but rhythm feels flat, stiff, or overly literal.",
            "Clean, smooth, natural fiction prose that reads intuitively.",
            "Native-grade, effortless storytelling prose with vivid flow and natural rhythm.",
        ],
    },
    "dialogue_voice": {
        "type": "score",
        "instructions": (
            "Rate dialogue naturalness, distinct speaker voices, honorific/register shifts "
            "(formal vs casual Korean tone), and natural English sound effects."
        ),
        "criteria": [
            "Robotic dialogue, broken social register, literal SFX tags, or Romanized SFX leaks.",
            "Stiff dialogue that sounds translated rather than spoken, or awkward SFX.",
            "Passable dialogue and SFX, though speakers sound somewhat flat or generic.",
            "Natural spoken dialogue, solid social register cues, and clean SFX.",
            "Sharp, distinct character voices, effortless register shifts, and vivid natural SFX.",
        ],
    },
    "completeness_subtext": {
        "type": "score",
        "instructions": (
            "Rate whether all Korean clauses, emotional beats, and everyday nuance are faithfully "
            "conveyed without dropped sentences or invented details. Focus on story meaning and "
            "intuitive intent rather than penalizing rare historical trivia."
        ),
        "criteria": [
            "Drops entire clauses/sentences, invents facts, or reverses core story meaning.",
            "Frequent omissions or distorted story beats that mislead the reader.",
            "Core plot intact, though some nuance or minor clauses are smoothed away or muddy.",
            "Faithful coverage of all Korean clauses, emotional beats, and everyday idioms.",
            "Complete, nuanced rendering preserving every story beat and subtext naturally.",
        ],
    },
}

CONTINUITY_PAIRWISE_QUESTIONS: dict[str, dict[str, Any]] = {
    "winner": {
        "type": "choice",
        "instructions": (
            "Compare Candidate A and Candidate B as English fiction translations continuing the story. "
            "Which reads more intuitively like native English prose while preserving pronouns, speaker "
            "attribution, tense, character voice, and complete story meaning across context?"
        ),
        "criteria": {
            "a_better": "Candidate A is clearly better in native readability, context continuity, and voice.",
            "b_better": "Candidate B is clearly better in native readability, context continuity, and voice.",
            "tie": "Both translations are essentially equal in overall quality and continuity.",
        },
    }
}

GENERAL_PROSE_RUBRIC_QUESTIONS: dict[str, dict[str, Any]] = {
    "meaning_idiom_fidelity": {
        "type": "score",
        "instructions": (
            "Rate how accurately the English translation conveys the Korean source meaning, "
            "idioms, and figurative expressions without literal calques, omissions, or distortion."
        ),
        "criteria": [
            "Severe mistranslations, literal Korean calques, omissions, or nonsense distorting meaning.",
            "Multiple awkward literalisms, idiom errors, or missing nuances that hurt comprehension.",
            "Core meaning mostly intact, though some idioms or figurative nuances read stiffly or imprecisely.",
            "Accurate meaning and natural idiom handling with only minor awkwardness or slight smoothing.",
            "Faithful, idiomatic rendering that captures every nuance and figurative meaning cleanly.",
        ],
    },
    "natural_english_fluency": {
        "type": "score",
        "instructions": (
            "Rate how naturally, clearly, and idiomatically the English reads for the passage's "
            "register and genre (conversation, talk, drama, narration, or standalone sentence), "
            "free of stiff translationese or Korean word-order awkwardness."
        ),
        "criteria": [
            "Broken grammar, unreadable machine syntax, or incoherent English phrasing.",
            "Noticeably stiff translationese, awkward Korean word order, or unnatural phrasing throughout.",
            "Understandable English, though rhythm or phrasing feels flat, overly literal, or uneven.",
            "Clean, clear, natural English that fits the register and reads smoothly.",
            "Effortless, publication-grade idiomatic English perfectly matched to the passage's register.",
        ],
    },
    "completeness_no_hallucination": {
        "type": "noul",
        "instructions": (
            "Are all Korean clauses translated completely without dropped sentences or "
            "invented details?"
        ),
        "criteria": {
            "true_description": (
                "All Korean clauses are translated completely with no dropped sentences or invented details."
            ),
            "false_description": (
                "Drops meaningful Korean clauses/sentences or invents ungrounded details."
            ),
        },
    },
}


class DecisionBackend(Protocol):
    """Protocol for calibrated zero-output decision evaluators."""

    def decide(self, input_text: str, questions: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
        """Evaluate typed questions over input_text and return normalized answers."""
        ...


def _is_transient_decision_error(exc: Exception) -> bool:
    msg = str(exc)
    msg_lower = msg.lower()
    if (
        "free tier" in msg_lower
        or "payment_required" in msg_lower
        or "prepayment" in msg_lower
    ):
        return False
    if isinstance(exc, TimeoutError) or "timed out" in msg_lower or "timeout" in msg_lower:
        return True
    status = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    if isinstance(status, int) and status in _TRANSIENT_CODES:
        return True
    return any(f" {c} " in f" {msg} " or f"status={c}" in msg for c in _TRANSIENT_CODES)


def _normalize_answers(raw_answers: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    normalized: dict[str, dict[str, Any]] = {}
    for q_name, ans in raw_answers.items():
        if isinstance(ans, Mapping):
            normalized[q_name] = dict(ans)
            continue
        ans_type = getattr(ans, "type", "")
        entry: dict[str, Any] = {
            "type": ans_type,
            "confidence": float(getattr(ans, "confidence", 0.0) or 0.0),
        }
        if hasattr(ans, "score") and getattr(ans, "score") is not None:
            entry["score"] = float(getattr(ans, "score"))
        if hasattr(ans, "noul") and getattr(ans, "noul") is not None:
            entry["noul"] = float(getattr(ans, "noul"))
        if hasattr(ans, "choice") and getattr(ans, "choice") is not None:
            entry["choice"] = str(getattr(ans, "choice"))
        probs = getattr(ans, "probabilities", None)
        if probs is not None:
            entry["probabilities"] = {str(k): float(v) for k, v in dict(probs).items()}
        normalized[q_name] = entry
    return normalized


class GeminiDecisionBackend:
    """Thread-safe Gemini Decisions API backend (gemini-decision-2 default, v1beta)."""

    def __init__(
        self,
        client: Any,
        *,
        model: str = DEFAULT_DECISION_MODEL,
        max_retries: int = 3,
        backoff_base_s: float = 1.0,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        if not model.strip():
            raise ValueError("model must be non-empty")
        if max_retries < 0:
            raise ValueError(f"max_retries must be >= 0, got {max_retries}")
        self.client = client
        self.model = model.strip()
        self.max_retries = max_retries
        self.backoff_base_s = backoff_base_s
        self._sleep = sleep_fn
        self._lock = threading.Lock()
        self.request_count = 0
        self.total_input_tokens = 0
        self.total_seconds = 0.0

    def decide(self, input_text: str, questions: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
        """Call client.decisions.create with bounded retry on transient failures."""
        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            t0 = time.perf_counter()
            try:
                resp = self.client.decisions.create(
                    model=self.model,
                    input=input_text,
                    questions=dict(questions),
                )
                elapsed = time.perf_counter() - t0
                usage = getattr(resp, "usage", None)
                in_toks = (
                    int(getattr(usage, "total_input_tokens", 0) or 0)
                    if usage is not None
                    else 0
                )
                with self._lock:
                    self.request_count += 1
                    self.total_input_tokens += in_toks
                    self.total_seconds += elapsed
                raw_answers = getattr(resp, "answers", {}) or {}
                return _normalize_answers(raw_answers)
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                if not _is_transient_decision_error(exc) or attempt >= self.max_retries:
                    raise
                self._sleep(self.backoff_base_s * (2**attempt))

        assert last_exc is not None
        raise last_exc


def chunk_segments_for_judging(
    items: Sequence[tuple[int, str, str]],
    *,
    chunk_size: int = 10,
) -> list[list[tuple[int, str, str]]]:
    """Split aligned (index, raw, text) tuples into bounded evaluation chunks."""
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
    return [list(items[i : i + chunk_size]) for i in range(0, len(items), chunk_size)]


def _format_glossary_notes(glossary: Sequence[GlossaryEntry]) -> str:
    if not glossary:
        return ""
    lines = ["Glossary & Character Reference:"]
    for g in glossary:
        note = f" ({g.notes})" if g.notes else ""
        lines.append(f"- {g.source} -> {g.target}{note}")
    return "\n".join(lines)


def format_rubric_input(
    chunk: Sequence[tuple[int, str, str]],
    *,
    glossary: Sequence[GlossaryEntry] = (),
    prev_summary: str = "",
    prev_tail: Sequence[str] = (),
) -> str:
    """Format a Korean+English chunk cleanly for decision rubric scoring."""
    parts: list[str] = []
    if prev_summary.strip():
        parts.append(f"Story Context:\n{prev_summary.strip()}")
    g_text = _format_glossary_notes(glossary)
    if g_text:
        parts.append(g_text)
    clean_tail = [p.strip() for p in prev_tail if p and p.strip()]
    if clean_tail:
        tail_lines = "\n".join(f"- {p}" for p in clean_tail)
        parts.append(
            "Preceding Translated Context (do not re-translate; verify continuity from this tail):\n"
            + tail_lines
        )
    parts.append("Aligned Paragraphs (Korean Raw -> English Candidate):")
    for idx, raw, cand in chunk:
        parts.append(f"[{idx}] KO: {raw}\n    EN: {cand}")
    return "\n\n".join(parts)


def format_pairwise_input(
    chunk: Sequence[tuple[int, str, str, str]],
    *,
    glossary: Sequence[GlossaryEntry] = (),
    prev_summary: str = "",
    prev_tail_a: Sequence[str] = (),
    prev_tail_b: Sequence[str] = (),
) -> str:
    """Format a Korean source chunk paired with blind Candidate A & Candidate B."""
    parts: list[str] = []
    if prev_summary.strip():
        parts.append(f"Story Context:\n{prev_summary.strip()}")
    g_text = _format_glossary_notes(glossary)
    if g_text:
        parts.append(g_text)
    clean_a = [p.strip() for p in prev_tail_a if p and p.strip()]
    clean_b = [p.strip() for p in prev_tail_b if p and p.strip()]
    if clean_a or clean_b:
        tail_blocks: list[str] = []
        if clean_a:
            tail_blocks.append(
                "Preceding Context Before Candidate A:\n" + "\n".join(f"- {p}" for p in clean_a)
            )
        if clean_b:
            tail_blocks.append(
                "Preceding Context Before Candidate B:\n" + "\n".join(f"- {p}" for p in clean_b)
            )
        parts.append("\n\n".join(tail_blocks))
    parts.append("Compare Candidate A vs. Candidate B for each Korean paragraph:")
    for idx, raw, cand_a, cand_b in chunk:
        parts.append(f"[{idx}] KO: {raw}\n    A : {cand_a}\n    B : {cand_b}")
    return "\n\n".join(parts)


def compute_bootstrap_ci(
    values: Sequence[float],
    *,
    weights: Sequence[float] | None = None,
    n_resamples: int = 2000,
    seed: int = 2026,
) -> tuple[float, float]:
    """Compute deterministic 95% bootstrap percentile CI for weighted or unweighted values."""
    if n_resamples < 1:
        raise ValueError(f"n_resamples must be >= 1, got {n_resamples}")
    n = len(values)
    if n == 0:
        return (0.0, 0.0)
    if weights is not None and len(weights) != n:
        raise ValueError(f"weights length ({len(weights)}) must match values length ({n})")
    if n == 1:
        v = round(float(values[0]), 2)
        return (v, v)

    w_list = [float(w) for w in weights] if weights is not None else [1.0] * n
    if any(w < 0.0 for w in w_list) or sum(w_list) <= 0.0:
        raise ValueError("weights must be non-negative with positive sum")

    rng = random.Random(seed)
    means: list[float] = []
    for _ in range(n_resamples):
        idxs = rng.choices(range(n), k=n)
        num = sum(w_list[i] * float(values[i]) for i in idxs)
        den = sum(w_list[i] for i in idxs)
        means.append(num / den)

    means.sort()
    lo_idx = max(0, min(n_resamples - 1, int(0.025 * (n_resamples - 1))))
    hi_idx = max(0, min(n_resamples - 1, int(0.975 * (n_resamples - 1))))
    return (round(means[lo_idx], 2), round(means[hi_idx], 2))


@dataclass(frozen=True)
class RubricReport:
    """Calibrated rubric evaluation across all chunks of a track."""

    case_id: str
    track: str
    chunk_count: int
    evaluated_segments: int
    idiom_fidelity: float
    english_fluency: float
    dialogue_voice: float
    pronoun_tense_ok: float
    no_omission_hallucination: float
    judge_score: float
    rubric_mode: str = "standard"
    cross_chunk_continuity: float | None = None
    completeness_subtext: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "track": self.track,
            "chunk_count": self.chunk_count,
            "evaluated_segments": self.evaluated_segments,
            "idiom_fidelity": self.idiom_fidelity,
            "english_fluency": self.english_fluency,
            "dialogue_voice": self.dialogue_voice,
            "pronoun_tense_ok": self.pronoun_tense_ok,
            "no_omission_hallucination": self.no_omission_hallucination,
            "judge_score": self.judge_score,
            "rubric_mode": self.rubric_mode,
            "cross_chunk_continuity": self.cross_chunk_continuity,
            "completeness_subtext": self.completeness_subtext,
        }


@dataclass(frozen=True)
class PairwiseReport:
    """Position-swapped pairwise win-rate against a reference anchor track."""

    candidate_label: str
    anchor_label: str
    chunk_count: int
    win_rate: float
    position_bias_delta: float
    ci_low: float = 0.0
    ci_high: float = 0.0
    chunk_win_rates: tuple[float, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_label": self.candidate_label,
            "anchor_label": self.anchor_label,
            "chunk_count": self.chunk_count,
            "win_rate": self.win_rate,
            "position_bias_delta": self.position_bias_delta,
            "ci_low": self.ci_low,
            "ci_high": self.ci_high,
        }


def evaluate_track_rubric(
    doc: ComparisonDocument,
    track: TrackName | str,
    backend: DecisionBackend,
    *,
    chunk_size: int = 12,
    max_workers: int = 4,
    track_label: str | None = None,
    rubric_mode: Literal["standard", "continuity"] = "standard",
    context_tail_paragraphs: int = 0,
) -> RubricReport:
    """Evaluate a ComparisonDocument track using the calibrated decision rubric."""
    if rubric_mode not in {"standard", "continuity"}:
        raise ValueError(f"Unsupported rubric_mode: {rubric_mode!r}")
    if context_tail_paragraphs < 0:
        raise ValueError(f"context_tail_paragraphs must be >= 0, got {context_tail_paragraphs}")

    assert_valid_document(doc)
    items: list[tuple[int, str, str]] = []
    for seg in doc.segments:
        text = getattr(seg, track)
        if text and text.strip():
            items.append((seg.index, seg.raw, text.strip()))
    if not items:
        raise ValueError(f"Track {track!r} has no non-empty segments in {doc.case_id!r}")

    chunks = chunk_segments_for_judging(items, chunk_size=chunk_size)
    prompts: list[str] = []
    offset = 0
    for ch in chunks:
        tail = (
            [t for _, _, t in items[max(0, offset - context_tail_paragraphs) : offset]]
            if context_tail_paragraphs > 0 and offset > 0
            else ()
        )
        prompts.append(
            format_rubric_input(
                ch,
                glossary=doc.glossary,
                prev_summary=doc.prev_summary,
                prev_tail=tail,
            )
        )
        offset += len(ch)

    questions = CONTINUITY_RUBRIC_QUESTIONS if rubric_mode == "continuity" else RUBRIC_QUESTIONS
    with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
        chunk_answers = list(
            pool.map(lambda prompt: backend.decide(prompt, questions), prompts)
        )

    weights = [len(ch) for ch in chunks]
    total_w = float(sum(weights))

    def _wavg(key: str, field: str, offset_val: float = 0.0) -> float:
        val = sum(
            w * (float(ans[key][field]) + offset_val)
            for w, ans in zip(weights, chunk_answers)
        )
        return val / total_w

    if rubric_mode == "continuity":
        continuity = _wavg("cross_chunk_continuity", "score", offset_val=1.0)
        fluency = _wavg("english_fluency", "score", offset_val=1.0)
        voice = _wavg("dialogue_voice", "score", offset_val=1.0)
        completeness = _wavg("completeness_subtext", "score", offset_val=1.0)
        composite = 100.0 * (
            0.30 * ((continuity - 1.0) / 4.0)
            + 0.30 * ((fluency - 1.0) / 4.0)
            + 0.20 * ((voice - 1.0) / 4.0)
            + 0.20 * ((completeness - 1.0) / 4.0)
        )
        return RubricReport(
            case_id=doc.case_id,
            track=track_label or str(track),
            chunk_count=len(chunks),
            evaluated_segments=len(items),
            idiom_fidelity=round(completeness, 2),
            english_fluency=round(fluency, 2),
            dialogue_voice=round(voice, 2),
            pronoun_tense_ok=round((continuity - 1.0) / 4.0, 4),
            no_omission_hallucination=round((completeness - 1.0) / 4.0, 4),
            judge_score=round(composite, 2),
            rubric_mode="continuity",
            cross_chunk_continuity=round(continuity, 2),
            completeness_subtext=round(completeness, 2),
        )

    idiom = _wavg("idiom_fidelity", "score", offset_val=1.0)
    fluency = _wavg("english_fluency", "score", offset_val=1.0)
    voice = _wavg("dialogue_voice", "score", offset_val=1.0)
    pronoun_ok = _wavg("pronoun_tense_ok", "noul")
    no_omit = _wavg("no_omission_hallucination", "noul")

    composite = 100.0 * (
        0.30 * ((idiom - 1.0) / 4.0)
        + 0.30 * ((fluency - 1.0) / 4.0)
        + 0.20 * ((voice - 1.0) / 4.0)
        + 0.10 * pronoun_ok
        + 0.10 * no_omit
    )

    return RubricReport(
        case_id=doc.case_id,
        track=track_label or str(track),
        chunk_count=len(chunks),
        evaluated_segments=len(items),
        idiom_fidelity=round(idiom, 2),
        english_fluency=round(fluency, 2),
        dialogue_voice=round(voice, 2),
        pronoun_tense_ok=round(pronoun_ok, 4),
        no_omission_hallucination=round(no_omit, 4),
        judge_score=round(composite, 2),
        rubric_mode="standard",
    )


def evaluate_pairwise_against_anchor(
    raw_segments: Sequence[str],
    candidate_texts: Sequence[str],
    anchor_texts: Sequence[str],
    backend: DecisionBackend,
    *,
    glossary: Sequence[GlossaryEntry] = (),
    prev_summary: str = "",
    candidate_label: str = "candidate",
    anchor_label: str = "anchor",
    chunk_size: int = 12,
    max_workers: int = 4,
    rubric_mode: Literal["standard", "continuity"] = "standard",
    context_tail_paragraphs: int = 0,
    bootstrap_seed: int = 2026,
) -> PairwiseReport:
    """Compute position-swapped calibrated pairwise win-rate and 95% CI vs. an anchor track."""
    if rubric_mode not in {"standard", "continuity"}:
        raise ValueError(f"Unsupported rubric_mode: {rubric_mode!r}")
    if context_tail_paragraphs < 0:
        raise ValueError(f"context_tail_paragraphs must be >= 0, got {context_tail_paragraphs}")
    if not (len(raw_segments) == len(candidate_texts) == len(anchor_texts)):
        raise ValueError("raw_segments, candidate_texts, and anchor_texts must have equal length")
    if not raw_segments:
        raise ValueError("raw_segments must be non-empty")

    items_ab = [
        (idx, r, c, a)
        for idx, (r, c, a) in enumerate(zip(raw_segments, candidate_texts, anchor_texts))
    ]
    step = max(1, chunk_size)
    chunks_ab = [items_ab[i : i + step] for i in range(0, len(items_ab), step)]
    chunks_ba = [[(idx, r, a, c) for idx, r, c, a in ch] for ch in chunks_ab]

    prompts_ab: list[str] = []
    prompts_ba: list[str] = []
    offset = 0
    for ch_ab, ch_ba in zip(chunks_ab, chunks_ba):
        if context_tail_paragraphs > 0 and offset > 0:
            lo = max(0, offset - context_tail_paragraphs)
            tail_cand = [c for _, _, c, _ in items_ab[lo:offset]]
            tail_anc = [a for _, _, _, a in items_ab[lo:offset]]
        else:
            tail_cand = []
            tail_anc = []
        prompts_ab.append(
            format_pairwise_input(
                ch_ab,
                glossary=glossary,
                prev_summary=prev_summary,
                prev_tail_a=tail_cand,
                prev_tail_b=tail_anc,
            )
        )
        prompts_ba.append(
            format_pairwise_input(
                ch_ba,
                glossary=glossary,
                prev_summary=prev_summary,
                prev_tail_a=tail_anc,
                prev_tail_b=tail_cand,
            )
        )
        offset += len(ch_ab)

    pw_questions = (
        CONTINUITY_PAIRWISE_QUESTIONS if rubric_mode == "continuity" else PAIRWISE_QUESTIONS
    )

    def _eval_pair(pair_prompts: tuple[str, str]) -> tuple[float, float]:
        ans1 = backend.decide(pair_prompts[0], pw_questions)["winner"]
        ans2 = backend.decide(pair_prompts[1], pw_questions)["winner"]
        probs1 = ans1["probabilities"]
        probs2 = ans2["probabilities"]
        p_ab = float(probs1.get("a_better", 0.0)) + 0.5 * float(probs1.get("tie", 0.0))
        p_ba = float(probs2.get("b_better", 0.0)) + 0.5 * float(probs2.get("tie", 0.0))
        return p_ab, p_ba

    with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
        pair_scores = list(pool.map(_eval_pair, zip(prompts_ab, prompts_ba)))

    weights = [len(ch) for ch in chunks_ab]
    total_w = float(sum(weights))
    chunk_wins = [round(0.5 * (p_ab + p_ba) * 100.0, 2) for p_ab, p_ba in pair_scores]
    win_rate = sum(w * cw for w, cw in zip(weights, chunk_wins)) / total_w
    bias_delta = sum(w * (p_ab - p_ba) for w, (p_ab, p_ba) in zip(weights, pair_scores)) / total_w
    ci_low, ci_high = compute_bootstrap_ci(chunk_wins, weights=weights, seed=bootstrap_seed)

    return PairwiseReport(
        candidate_label=candidate_label,
        anchor_label=anchor_label,
        chunk_count=len(chunks_ab),
        win_rate=round(win_rate, 2),
        position_bias_delta=round(bias_delta * 100.0, 2),
        ci_low=ci_low,
        ci_high=ci_high,
        chunk_win_rates=tuple(chunk_wins),
    )
