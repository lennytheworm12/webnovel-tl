"""Unit tests for Stage 5.5 diagnostics (Best-of-N math, MBR, interference, blind A/B)."""

from __future__ import annotations

import itertools
import statistics

import pytest

from webnovel_tl.diagnostics import (
    CandidateMetrics,
    ChunkRolloutGroup,
    aggregate_blind_ab_pairs,
    analyze_objective_interference,
    build_independent_ab_prompt,
    dump_rollout_groups_jsonl,
    exact_best_of_n_expectation,
    load_rollout_groups_jsonl,
    parse_independent_ab_response,
    select_by_logprob,
    select_by_min_entropy,
    select_mbr_chrf,
    summarize_best_of_n_groups,
)


def _cand(
    idx: int,
    text: str,
    reward: float,
    *,
    gates: bool = True,
    no_omit: float | None = None,
    comp: float | None = None,
    flu: float | None = 4.0,
    logprob: float | None = None,
    entropy: float | None = None,
) -> CandidateMetrics:
    return CandidateMetrics(
        rollout_index=idx,
        raw_answer=f"[1] {text}",
        paragraphs=(text,),
        passed_hard_gates=gates,
        total_reward=reward,
        rubric_score=reward,
        static_score=100.0,
        fluency_score=flu,
        no_omit_rate=no_omit,
        completeness_score=comp,
        mean_logprob=logprob,
        mean_entropy=entropy,
    )


def test_exact_best_of_n_matches_brute_force_subsets() -> None:
    scores = [61.5, 74.0, 68.2, 79.4, 71.1, 74.0, 65.8, 82.3]
    for n in (1, 2, 3, 4, 8):
        brute = statistics.mean(max(sub) for sub in itertools.combinations(scores, n))
        exact = exact_best_of_n_expectation(scores, n)
        assert abs(exact - brute) < 1e-10
    assert abs(exact_best_of_n_expectation(scores, 1) - statistics.mean(scores)) < 1e-10
    assert abs(exact_best_of_n_expectation(scores, len(scores)) - max(scores)) < 1e-10
    with pytest.raises(ValueError):
        exact_best_of_n_expectation(scores, 0)
    with pytest.raises(ValueError):
        exact_best_of_n_expectation(scores, len(scores) + 1)


def test_mbr_and_uncertainty_rerankers() -> None:
    # Three similar translations plus one outlier with higher logprob but failed hard gate
    cands = [
        _cand(0, "He drew his blade in the cold rain.", 75.0, logprob=-0.40, entropy=0.45),
        _cand(1, "He drew his sword in the cold rain.", 77.0, logprob=-0.35, entropy=0.38),
        _cand(2, "He drew his blade in the freezing rain.", 76.0, logprob=-0.42, entropy=0.50),
        _cand(3, "Completely unrelated garbage sentence.", 40.0, gates=False, logprob=-0.10, entropy=0.10),
    ]
    # Consensus MBR picks one of the rain/blade cluster, not the outlier
    mbr_pick = select_mbr_chrf(cands, require_gates=False)
    assert mbr_pick.rollout_index in (0, 1, 2)
    # Gated logprob & entropy ignore the failed-gate outlier (idx 3) and pick idx 1
    assert select_by_logprob(cands, require_gates=True).rollout_index == 1  # type: ignore[union-attr]
    assert select_by_min_entropy(cands, require_gates=True).rollout_index == 1  # type: ignore[union-attr]
    # Ungated picks idx 3
    assert select_by_logprob(cands, require_gates=False).rollout_index == 3  # type: ignore[union-attr]


def test_objective_interference_detects_tradeoff_and_pareto_recovery() -> None:
    # Chunk 1: clear negative correlation (high fidelity has low fluency and vice versa)
    g_conflict = ChunkRolloutGroup(
        case_id="c1",
        chunk_index=0,
        suite="literary",
        domain="literary",
        source_paragraphs=("원문 한 줄",),
        greedy=_cand(0, "Greedy draft", 70.0, no_omit=0.60, flu=4.0),
        candidates=(
            _cand(0, "Faithful stiff", 72.0, no_omit=0.95, flu=3.3),
            _cand(1, "Mid", 73.0, no_omit=0.80, flu=3.7),
            _cand(2, "Fluent omit", 71.0, no_omit=0.55, flu=4.4),
        ),
    )
    # Chunk 2: Pareto-dominating candidate exists (high fidelity AND high fluency)
    g_pareto = ChunkRolloutGroup(
        case_id="c2",
        chunk_index=0,
        suite="continuity",
        domain="continuity",
        source_paragraphs=("원문 두 줄",),
        greedy=_cand(0, "Greedy draft", 68.0, comp=3.2, flu=3.9),  # fidelity=0.55
        candidates=(
            _cand(0, "Weak", 65.0, comp=3.0, flu=3.5),
            _cand(1, "Dominant", 82.0, comp=4.6, flu=4.2),  # fidelity=0.90, flu=4.2
        ),
    )
    rep = analyze_objective_interference([g_conflict, g_pareto])
    assert rep["chunks_analyzed"] == 2
    assert rep["true_interference_pct"] == 50.0
    assert rep["pareto_dominates_greedy_pct"] == 50.0
    assert rep["low_fidelity_greedy_chunks"] == 2
    assert rep["low_fidelity_recoverable_pct"] == 50.0

    # Round-trip JSONL serialization & summary check
    text = dump_rollout_groups_jsonl([g_conflict, g_pareto])
    loaded = load_rollout_groups_jsonl(text)
    assert len(loaded) == 2
    summary = summarize_best_of_n_groups(loaded, budgets=(1, 2))
    assert summary["overall"]["chunks"] == 2
    assert summary["overall"]["oracle_curve"]["best_of_2"] > summary["overall"]["oracle_curve"]["best_of_1"]
    assert "literary" in summary["by_suite"] and "continuity" in summary["by_suite"]


def test_independent_ab_prompt_parse_and_debiased_aggregation() -> None:
    sys_p, usr_p = build_independent_ab_prompt(
        ["그는 웃었다."],
        ["He smiled."],
        ["He grinned coldly."],
        prev_tail=["Silence filled the courtyard."],
    )
    assert "JSON" in sys_p
    assert "Previous English context" in usr_p

    verdict = parse_independent_ab_response(
        '```json\n{"winner": "a", "fidelity_winner": "A", "fluency_winner": "TIE", "reason": "B invents coldly."}\n```'
    )
    assert verdict["winner"] == "A"
    assert verdict["fluency_winner"] == "TIE"

    # 3 consistent wins (A in AB, B in BA), 1 consistent loss (B in AB, A in BA), 1 position flip (A in AB, A in BA)
    agg = aggregate_blind_ab_pairs(
        [("A", "B"), ("A", "B"), ("A", "B"), ("B", "A"), ("A", "A")],
        bootstrap_samples=500,
        seed=7,
    )
    assert agg["n_chunks"] == 5
    assert agg["consistent_wins"] == 3
    assert agg["consistent_losses"] == 1
    assert agg["ties_or_position_flips"] == 1
    assert agg["win_rate_pct"] == 70.0
    assert agg["position_bias_delta_pct"] == 20.0
    assert agg["ci95_pct"][0] <= 70.0 <= agg["ci95_pct"][1]


def test_streaming_uncertainty_recorder_matches_exact_log_softmax() -> None:
    import sys
    from pathlib import Path

    torch = pytest.importorskip("torch")
    import torch.nn.functional as F

    scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from generate_dpo_rollouts_colab import StreamingUncertaintyRecorder

    # 2 sequences, vocab=5, EOS=4, PAD=0
    # Seq 0 generates tokens [1, 2, 4] (stops at step 2 -> 3 active steps)
    # Seq 1 generates tokens [3, 4, 0] (stops at step 1 -> 2 active steps; step 2 is PAD after EOS and MUST be ignored!)
    s0 = torch.tensor([[1.0, 2.0, 0.5, -1.0, 0.0], [0.0, 0.5, 1.0, 2.5, -0.5]])
    s1 = torch.tensor([[0.2, -0.3, 3.0, 0.1, 0.0], [0.1, 0.2, 0.3, 0.4, 2.0]])
    s2 = torch.tensor([[0.0, 0.0, 0.0, 0.0, 4.0], [5.0, -5.0, -5.0, -5.0, -5.0]])

    rec = StreamingUncertaintyRecorder(eos_ids=[4], pad_id=0, store_bf16=False)
    ids = torch.tensor([[9, 9], [9, 9]])
    assert torch.equal(rec(ids, s0), s0)
    ids = torch.cat([ids, torch.tensor([[1], [3]])], dim=1)
    assert torch.equal(rec(ids, s1), s1)
    ids = torch.cat([ids, torch.tensor([[2], [4]])], dim=1)
    assert torch.equal(rec(ids, s2), s2)
    rec.finalize(torch.tensor([4, 0]))

    res = rec.results()
    assert len(res) == 2

    def _exact(steps_scores, toks):
        lps = []
        ents = []
        for sc, t in zip(steps_scores, toks):
            lp = F.log_softmax(sc.float(), dim=-1)
            p = lp.exp()
            lps.append(float(lp[t].item()))
            ents.append(float(-(p * lp).sum().item()))
        return sum(lps) / len(lps), sum(ents) / len(ents)

    exp0_lp, exp0_ent = _exact([s0[0], s1[0], s2[0]], [1, 2, 4])
    exp1_lp, exp1_ent = _exact([s0[1], s1[1]], [3, 4])
    assert abs(res[0][0] - exp0_lp) < 1e-4  # type: ignore[operator]
    assert abs(res[0][1] - exp0_ent) < 1e-4  # type: ignore[operator]
    assert abs(res[1][0] - exp1_lp) < 1e-4  # type: ignore[operator]
    assert abs(res[1][1] - exp1_ent) < 1e-4  # type: ignore[operator]

    # Verify masked -inf vocab logits do not produce NaN entropy (e.g. Gemma 4 unused slots)
    inf_scores = torch.tensor([[1.0, 2.0, float("-inf"), float("-inf"), 0.0]])
    rec_inf = StreamingUncertaintyRecorder(eos_ids=[4], pad_id=0, store_bf16=False)
    rec_inf(torch.tensor([[9]]), inf_scores)
    rec_inf.finalize(torch.tensor([1]))
    lp_inf, ent_inf = rec_inf.results()[0]
    assert lp_inf is not None and ent_inf is not None
    assert ent_inf > 0.0 and ent_inf == ent_inf

