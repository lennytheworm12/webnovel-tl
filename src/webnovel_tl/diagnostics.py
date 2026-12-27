"""Stage 5.5 diagnostics: exact Best-of-N scaling, MBR/uncertainty reranking,
objective-interference analysis, and independent position-swapped A/B verification.

Pure-stdlib core logic operating on explicit typed records so all diagnostic stages
can be tested deterministically without GPU or API mocks.
"""

from __future__ import annotations

import json
import math
import random
import re
import statistics
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from webnovel_tl.bench import chrf_score

_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
_JSON_OBJ_RE = re.compile(r"\{.*\}", re.DOTALL)


def _normalize_fidelity(
    no_omit_rate: float | None,
    completeness_score: float | None,
) -> float | None:
    """Map rubric fidelity onto a unified [0, 1] scale across standard and continuity modes."""
    if no_omit_rate is not None:
        return max(0.0, min(1.0, float(no_omit_rate)))
    if completeness_score is not None:
        return max(0.0, min(1.0, (float(completeness_score) - 1.0) / 4.0))
    return None


@dataclass(frozen=True)
class CandidateMetrics:
    """Scored candidate translation for a single chunk."""

    rollout_index: int
    raw_answer: str
    paragraphs: tuple[str, ...]
    passed_hard_gates: bool
    total_reward: float
    rubric_score: float
    static_score: float
    fluency_score: float | None = None
    voice_score: float | None = None
    idiom_score: float | None = None
    continuity_score: float | None = None
    completeness_score: float | None = None
    no_omit_rate: float | None = None
    mean_logprob: float | None = None
    mean_entropy: float | None = None
    think_tokens: int | None = None
    forced_close: bool = False

    @property
    def fidelity_score(self) -> float | None:
        return _normalize_fidelity(self.no_omit_rate, self.completeness_score)

    @property
    def joined_text(self) -> str:
        return "\n".join(self.paragraphs) if self.paragraphs else self.raw_answer

    def to_dict(self) -> dict[str, Any]:
        return {
            "rollout_index": self.rollout_index,
            "raw_answer": self.raw_answer,
            "paragraphs": list(self.paragraphs),
            "passed_hard_gates": self.passed_hard_gates,
            "total_reward": self.total_reward,
            "rubric_score": self.rubric_score,
            "static_score": self.static_score,
            "fluency_score": self.fluency_score,
            "voice_score": self.voice_score,
            "idiom_score": self.idiom_score,
            "continuity_score": self.continuity_score,
            "completeness_score": self.completeness_score,
            "no_omit_rate": self.no_omit_rate,
            "mean_logprob": self.mean_logprob,
            "mean_entropy": self.mean_entropy,
            "think_tokens": self.think_tokens,
            "forced_close": self.forced_close,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CandidateMetrics:
        def _opt_float(key: str) -> float | None:
            v = data.get(key)
            if v is None:
                return None
            f = float(v)
            return f if math.isfinite(f) else None

        def _opt_int(key: str) -> int | None:
            v = data.get(key)
            return None if v is None else int(v)

        return cls(
            rollout_index=int(data["rollout_index"]),
            raw_answer=str(data.get("raw_answer", "")),
            paragraphs=tuple(str(p) for p in (data.get("paragraphs") or ())),
            passed_hard_gates=bool(data["passed_hard_gates"]),
            total_reward=float(data["total_reward"]),
            rubric_score=float(data.get("rubric_score", data["total_reward"])),
            static_score=float(data.get("static_score", 100.0)),
            fluency_score=_opt_float("fluency_score"),
            voice_score=_opt_float("voice_score"),
            idiom_score=_opt_float("idiom_score"),
            continuity_score=_opt_float("continuity_score"),
            completeness_score=_opt_float("completeness_score"),
            no_omit_rate=_opt_float("no_omit_rate"),
            mean_logprob=_opt_float("mean_logprob"),
            mean_entropy=_opt_float("mean_entropy"),
            think_tokens=_opt_int("think_tokens"),
            forced_close=bool(data.get("forced_close", False)),
        )


@dataclass(frozen=True)
class ChunkRolloutGroup:
    """All scored sampled rollouts (plus optional greedy reference) for one chunk."""

    case_id: str
    chunk_index: int
    suite: str
    domain: str
    source_paragraphs: tuple[str, ...]
    prev_tail: tuple[str, ...] = ()
    candidates: tuple[CandidateMetrics, ...] = ()
    greedy: CandidateMetrics | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "chunk_index": self.chunk_index,
            "suite": self.suite,
            "domain": self.domain,
            "source_paragraphs": list(self.source_paragraphs),
            "prev_tail": list(self.prev_tail),
            "candidates": [c.to_dict() for c in self.candidates],
            "greedy": self.greedy.to_dict() if self.greedy is not None else None,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ChunkRolloutGroup:
        greedy_raw = data.get("greedy")
        return cls(
            case_id=str(data["case_id"]),
            chunk_index=int(data["chunk_index"]),
            suite=str(data.get("suite", "")),
            domain=str(data.get("domain", "")),
            source_paragraphs=tuple(str(p) for p in (data.get("source_paragraphs") or ())),
            prev_tail=tuple(str(p) for p in (data.get("prev_tail") or ())),
            candidates=tuple(CandidateMetrics.from_dict(c) for c in (data.get("candidates") or ())),
            greedy=CandidateMetrics.from_dict(greedy_raw) if greedy_raw is not None else None,
        )


def verify_chunk_rollout_group(group: ChunkRolloutGroup) -> list[str]:
    """Validate structural invariants of a ChunkRolloutGroup."""
    errors: list[str] = []
    if not group.case_id.strip():
        errors.append("case_id must be non-empty")
    if group.chunk_index < 0:
        errors.append(f"chunk_index must be >= 0, got {group.chunk_index}")
    if not group.source_paragraphs:
        errors.append("source_paragraphs must be non-empty")
    seen_idx: set[int] = set()
    for c in group.candidates:
        if c.rollout_index < 0:
            errors.append(f"rollout_index must be >= 0, got {c.rollout_index}")
        if c.rollout_index in seen_idx:
            errors.append(f"duplicate rollout_index {c.rollout_index}")
        seen_idx.add(c.rollout_index)
        if not math.isfinite(c.total_reward):
            errors.append(f"non-finite total_reward on rollout {c.rollout_index}")
        if c.mean_entropy is not None and c.mean_entropy < -1e-6:
            errors.append(f"negative mean_entropy ({c.mean_entropy}) on rollout {c.rollout_index}")
    return errors


def assert_valid_chunk_rollout_group(group: ChunkRolloutGroup) -> None:
    errors = verify_chunk_rollout_group(group)
    if errors:
        raise ValueError(f"Invalid ChunkRolloutGroup {group.case_id}#{group.chunk_index}: {'; '.join(errors)}")


def dump_rollout_groups_jsonl(groups: Sequence[ChunkRolloutGroup]) -> str:
    lines: list[str] = []
    for g in groups:
        assert_valid_chunk_rollout_group(g)
        lines.append(json.dumps(g.to_dict(), ensure_ascii=False))
    return ("\n".join(lines) + "\n") if lines else ""


def load_rollout_groups_jsonl(text: str) -> list[ChunkRolloutGroup]:
    groups: list[ChunkRolloutGroup] = []
    for line in text.splitlines():
        if not line.strip():
            continue
        g = ChunkRolloutGroup.from_dict(json.loads(line))
        assert_valid_chunk_rollout_group(g)
        groups.append(g)
    return groups


def exact_best_of_n_expectation(scores: Sequence[float], n: int) -> float:
    """Compute exact combinatorial E[max(S)] over all n-subsets S of scores (zero MC variance).

    Given sorted scores s_0 <= s_1 <= ... <= s_{K-1}:
        E[max_{|S|=n}] = (1 / C(K, n)) * sum_{j=n-1}^{K-1} C(j, n-1) * s_j
    """
    k = len(scores)
    if k == 0:
        raise ValueError("scores must be non-empty")
    if n < 1 or n > k:
        raise ValueError(f"n must be in [1, {k}], got {n}")
    ordered = sorted(float(s) for s in scores)
    denom = math.comb(k, n)
    num = 0.0
    for j in range(n - 1, k):
        num += math.comb(j, n - 1) * ordered[j]
    return num / denom


def _filter_pool(
    candidates: Sequence[CandidateMetrics],
    *,
    require_gates: bool,
) -> list[CandidateMetrics]:
    if not candidates:
        raise ValueError("candidates must be non-empty")
    if require_gates:
        passing = [c for c in candidates if c.passed_hard_gates]
        if passing:
            return passing
    return list(candidates)


def select_oracle_best(
    candidates: Sequence[CandidateMetrics],
    *,
    require_gates: bool = False,
) -> CandidateMetrics:
    pool = _filter_pool(candidates, require_gates=require_gates)
    return max(pool, key=lambda c: (c.total_reward, -c.rollout_index))


def select_mbr_chrf(
    candidates: Sequence[CandidateMetrics],
    *,
    require_gates: bool = False,
) -> CandidateMetrics:
    """Minimum Bayes Risk decoding via pure-stdlib pairwise chrF++ consensus."""
    pool = _filter_pool(candidates, require_gates=require_gates)
    if len(pool) == 1:
        return pool[0]
    texts = [c.joined_text for c in pool]
    best_cand = pool[0]
    best_utility = -1.0
    for i, cand in enumerate(pool):
        # Mean chrF++ utility against all other candidates in pool
        util = sum(chrf_score(texts[i], texts[j]) for j in range(len(pool)) if j != i) / (len(pool) - 1)
        if util > best_utility + 1e-12 or (
            abs(util - best_utility) <= 1e-12 and cand.rollout_index < best_cand.rollout_index
        ):
            best_utility = util
            best_cand = cand
    return best_cand


def select_by_logprob(
    candidates: Sequence[CandidateMetrics],
    *,
    require_gates: bool = True,
) -> CandidateMetrics | None:
    """Zero-judge reranker selecting highest mean token log-probability."""
    pool = [c for c in _filter_pool(candidates, require_gates=require_gates) if c.mean_logprob is not None]
    if not pool:
        return None
    return max(pool, key=lambda c: (float(c.mean_logprob), -c.rollout_index))


def select_by_min_entropy(
    candidates: Sequence[CandidateMetrics],
    *,
    require_gates: bool = True,
) -> CandidateMetrics | None:
    """Zero-judge reranker selecting lowest mean predictive token entropy."""
    pool = [c for c in _filter_pool(candidates, require_gates=require_gates) if c.mean_entropy is not None]
    if not pool:
        return None
    return min(pool, key=lambda c: (float(c.mean_entropy), c.rollout_index))


def _pearson(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    if len(xs) != len(ys) or len(xs) < 2:
        return None
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    dx = [x - mx for x in xs]
    dy = [y - my for y in ys]
    vx = sum(a * a for a in dx)
    vy = sum(b * b for b in dy)
    if vx <= 1e-12 or vy <= 1e-12:
        return None
    return sum(a * b for a, b in zip(dx, dy)) / math.sqrt(vx * vy)


def analyze_objective_interference(
    groups: Sequence[ChunkRolloutGroup],
    *,
    fluency_drop_tol: float = 0.15,
    fidelity_gain_tol: float = 0.05,
    low_fidelity_threshold: float = 0.80,
    recovered_fidelity_threshold: float = 0.85,
) -> dict[str, Any]:
    """Quantify whether fidelity and fluency trade off within the sampled pool per chunk."""
    corrs: list[float] = []
    analyzed = 0
    disagree = 0
    true_interference = 0
    pareto_dom_greedy = 0
    greedy_compared = 0
    low_fid_greedy = 0
    low_fid_recoverable = 0

    for g in groups:
        valid = [c for c in g.candidates if c.fidelity_score is not None and c.fluency_score is not None]
        if len(valid) < 2:
            continue
        analyzed += 1
        fids = [float(c.fidelity_score) for c in valid]
        flus = [float(c.fluency_score) for c in valid]
        r = _pearson(fids, flus)
        if r is not None:
            corrs.append(r)

        best_fid = max(valid, key=lambda c: (float(c.fidelity_score), float(c.fluency_score), -c.rollout_index))
        best_flu = max(valid, key=lambda c: (float(c.fluency_score), float(c.fidelity_score), -c.rollout_index))
        if best_fid.rollout_index != best_flu.rollout_index:
            disagree += 1
            if float(best_flu.fluency_score) - float(best_fid.fluency_score) > fluency_drop_tol:
                true_interference += 1

        if g.greedy is not None and g.greedy.fidelity_score is not None and g.greedy.fluency_score is not None:
            greedy_compared += 1
            gf = float(g.greedy.fidelity_score)
            gl = float(g.greedy.fluency_score)
            if any(
                c.passed_hard_gates
                and float(c.fidelity_score) >= gf + fidelity_gain_tol
                and float(c.fluency_score) >= gl - 0.05
                for c in valid
            ):
                pareto_dom_greedy += 1
            if gf < low_fidelity_threshold:
                low_fid_greedy += 1
                if any(
                    c.passed_hard_gates
                    and float(c.fidelity_score) >= recovered_fidelity_threshold
                    and float(c.fluency_score) >= gl - 0.10
                    for c in valid
                ):
                    low_fid_recoverable += 1

    return {
        "chunks_analyzed": analyzed,
        "chunks_with_nonconstant_corr": len(corrs),
        "mean_within_chunk_fid_flu_corr": round(statistics.mean(corrs), 4) if corrs else None,
        "argmax_disagree_pct": round(100.0 * disagree / max(1, analyzed), 1),
        "true_interference_pct": round(100.0 * true_interference / max(1, analyzed), 1),
        "greedy_compared": greedy_compared,
        "pareto_dominates_greedy_pct": (
            round(100.0 * pareto_dom_greedy / greedy_compared, 1) if greedy_compared else None
        ),
        "low_fidelity_greedy_chunks": low_fid_greedy,
        "low_fidelity_recoverable_pct": (
            round(100.0 * low_fid_recoverable / low_fid_greedy, 1) if low_fid_greedy else None
        ),
    }


def _summarize_subset(
    groups: Sequence[ChunkRolloutGroup],
    *,
    budgets: Sequence[int],
) -> dict[str, Any]:
    if not groups:
        return {"chunks": 0}
    min_k = min(len(g.candidates) for g in groups)
    valid_budgets = [b for b in budgets if 1 <= b <= min_k]

    greedy_rewards = [g.greedy.total_reward for g in groups if g.greedy is not None]
    greedy_fids = [g.greedy.fidelity_score for g in groups if g.greedy is not None and g.greedy.fidelity_score is not None]
    greedy_flus = [g.greedy.fluency_score for g in groups if g.greedy is not None and g.greedy.fluency_score is not None]
    greedy_gates = [g.greedy.passed_hard_gates for g in groups if g.greedy is not None]

    oracle_curve: dict[str, float] = {}
    for b in valid_budgets:
        vals = [exact_best_of_n_expectation([c.total_reward for c in g.candidates], b) for g in groups]
        oracle_curve[f"best_of_{b}"] = round(statistics.mean(vals), 2)

    mbr_rewards = [select_mbr_chrf(g.candidates, require_gates=False).total_reward for g in groups]
    gmbr_rewards = [select_mbr_chrf(g.candidates, require_gates=True).total_reward for g in groups]

    lp_picks = [select_by_logprob(g.candidates, require_gates=True) for g in groups]
    ent_picks = [select_by_min_entropy(g.candidates, require_gates=True) for g in groups]
    lp_mean = (
        round(statistics.mean(p.total_reward for p in lp_picks if p is not None), 2)
        if all(p is not None for p in lp_picks)
        else None
    )
    ent_mean = (
        round(statistics.mean(p.total_reward for p in ent_picks if p is not None), 2)
        if all(p is not None for p in ent_picks)
        else None
    )

    best_k_picks = [select_oracle_best(g.candidates, require_gates=False) for g in groups]
    best_k_fids = [c.fidelity_score for c in best_k_picks if c.fidelity_score is not None]
    best_k_flus = [c.fluency_score for c in best_k_picks if c.fluency_score is not None]

    return {
        "chunks": len(groups),
        "min_k": min_k,
        "greedy_mean": round(statistics.mean(greedy_rewards), 2) if greedy_rewards else None,
        "greedy_gate_pct": round(100.0 * sum(greedy_gates) / len(greedy_gates), 1) if greedy_gates else None,
        "greedy_fidelity_pct": round(100.0 * statistics.mean(greedy_fids), 1) if greedy_fids else None,
        "greedy_fluency": round(statistics.mean(greedy_flus), 2) if greedy_flus else None,
        "oracle_curve": oracle_curve,
        "oracle_max_fidelity_pct": round(100.0 * statistics.mean(best_k_fids), 1) if best_k_fids else None,
        "oracle_max_fluency": round(statistics.mean(best_k_flus), 2) if best_k_flus else None,
        "mbr_chrf_mean": round(statistics.mean(mbr_rewards), 2),
        "gated_mbr_chrf_mean": round(statistics.mean(gmbr_rewards), 2),
        "max_logprob_mean": lp_mean,
        "min_entropy_mean": ent_mean,
        "interference": analyze_objective_interference(groups),
    }


def summarize_best_of_n_groups(
    groups: Sequence[ChunkRolloutGroup],
    *,
    budgets: Sequence[int] = (1, 2, 4, 8, 16),
) -> dict[str, Any]:
    """Summarize Best-of-N scaling curves, zero-judge rerankers, and interference overall and by suite."""
    by_suite: dict[str, list[ChunkRolloutGroup]] = {}
    for g in groups:
        by_suite.setdefault(g.suite or g.domain or "default", []).append(g)
    return {
        "overall": _summarize_subset(groups, budgets=budgets),
        "by_suite": {
            suite: _summarize_subset(s_groups, budgets=budgets)
            for suite, s_groups in sorted(by_suite.items())
        },
    }


def build_independent_ab_prompt(
    source_paragraphs: Sequence[str],
    translation_a: Sequence[str],
    translation_b: Sequence[str],
    *,
    prev_tail: Sequence[str] = (),
) -> tuple[str, str]:
    """Build a blind pairwise evaluation prompt independent of gemini-decision-2."""
    if not source_paragraphs:
        raise ValueError("source_paragraphs must be non-empty")
    if len(translation_a) != len(source_paragraphs) or len(translation_b) != len(source_paragraphs):
        raise ValueError("translation_a and translation_b must match source_paragraphs length")

    sys_prompt = (
        "You are an expert Korean-to-English literary translation editor conducting a blind A/B comparison.\n"
        "Judge strictly against the Korean source on:\n"
        "1. Semantic fidelity & completeness (no dropped clauses, no invented details, accurate idioms/subjects).\n"
        "2. Natural English literary fluency & character voice (no stiff translationese, consistent pronouns/tense).\n"
        "Fidelity and completeness are prerequisites: a fluent translation that drops meaning or flips a speaker/pronoun "
        "should lose to a faithful, natural one.\n"
        "Output ONLY valid JSON with exact keys:\n"
        '{"winner": "A"|"B"|"TIE", "fidelity_winner": "A"|"B"|"TIE", "fluency_winner": "A"|"B"|"TIE", "reason": "<1-2 concise sentences>"}'
    )
    parts: list[str] = []
    if prev_tail:
        parts.append("Previous English context (read-only):")
        for line in prev_tail:
            parts.append(f"  {line}")
        parts.append("")
    parts.append("Korean Source:")
    for i, src in enumerate(source_paragraphs, start=1):
        parts.append(f"[{i}] {src}")
    parts.append("\nTranslation A:")
    for i, ta in enumerate(translation_a, start=1):
        parts.append(f"[{i}] {ta}")
    parts.append("\nTranslation B:")
    for i, tb in enumerate(translation_b, start=1):
        parts.append(f"[{i}] {tb}")
    parts.append("\nReturn strictly JSON.")
    return sys_prompt, "\n".join(parts)


def parse_independent_ab_response(raw_text: str) -> dict[str, str]:
    """Parse strict JSON verdict from an independent blind A/B judge."""
    cleaned = _CODE_FENCE_RE.sub("", raw_text.strip()).strip()
    m = _JSON_OBJ_RE.search(cleaned)
    if not m:
        raise ValueError(f"No JSON object found in independent A/B judge response: {raw_text[:120]!r}")
    obj = json.loads(m.group(0))
    out: dict[str, str] = {}
    for key in ("winner", "fidelity_winner", "fluency_winner"):
        val = str(obj.get(key, "")).strip().upper()
        if val not in ("A", "B", "TIE"):
            raise ValueError(f"Invalid {key!r} value {val!r} in independent A/B verdict")
        out[key] = val
    out["reason"] = str(obj.get("reason", "")).strip()
    return out


def aggregate_blind_ab_pairs(
    paired_verdicts: Sequence[tuple[str, str]],
    *,
    bootstrap_samples: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Aggregate position-swapped (cand_as_A_verdict, cand_as_B_verdict) pairs.

    Each element is `(verdict_ab, verdict_ba)` where:
      - `verdict_ab`: "A" means candidate won in (cand, ref); "B" means ref won; "TIE" means tie.
      - `verdict_ba`: "B" means candidate won in (ref, cand); "A" means ref won; "TIE" means tie.
    """
    if not paired_verdicts:
        raise ValueError("paired_verdicts must be non-empty")

    def _score_ab(v: str) -> float:
        u = v.strip().upper()
        if u == "A":
            return 1.0
        if u == "B":
            return 0.0
        if u == "TIE":
            return 0.5
        raise ValueError(f"Unexpected verdict: {v!r}")

    def _score_ba(v: str) -> float:
        u = v.strip().upper()
        if u == "B":
            return 1.0
        if u == "A":
            return 0.0
        if u == "TIE":
            return 0.5
        raise ValueError(f"Unexpected verdict: {v!r}")

    ab_scores = [_score_ab(ab) for ab, _ in paired_verdicts]
    ba_scores = [_score_ba(ba) for _, ba in paired_verdicts]
    item_scores = [0.5 * (a + b) for a, b in zip(ab_scores, ba_scores)]

    win_rate = 100.0 * (sum(item_scores) / len(item_scores))
    pos_bias = 100.0 * ((sum(ab_scores) - sum(ba_scores)) / len(paired_verdicts))
    consistent_wins = sum(1 for a, b in zip(ab_scores, ba_scores) if a == 1.0 and b == 1.0)
    consistent_losses = sum(1 for a, b in zip(ab_scores, ba_scores) if a == 0.0 and b == 0.0)
    ties_or_flips = len(paired_verdicts) - consistent_wins - consistent_losses

    rng = random.Random(seed)
    n = len(item_scores)
    boots: list[float] = []
    for _ in range(bootstrap_samples):
        s = sum(item_scores[rng.randrange(n)] for _ in range(n)) / n
        boots.append(100.0 * s)
    boots.sort()
    lo = boots[int(0.025 * len(boots))]
    hi = boots[min(len(boots) - 1, int(0.975 * len(boots)))]

    return {
        "n_chunks": n,
        "win_rate_pct": round(win_rate, 1),
        "ci95_pct": [round(lo, 1), round(hi, 1)],
        "position_bias_delta_pct": round(pos_bias, 1),
        "consistent_wins": consistent_wins,
        "consistent_losses": consistent_losses,
        "ties_or_position_flips": ties_or_flips,
    }
