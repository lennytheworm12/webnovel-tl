# How far can a local 12B model take Korean webnovel translation?

The aim is to translate a chapter on a consumer GPU while preserving who said what, what the narrator left unsaid, and how the prose sounds in English. First measure how far training alone takes a single direct translation. Then measure what the same model gains from spending more time on difficult passages.

**Start here.** The [scoreboard](README.md) and [experiment log](EXPERIMENTS.md) through Lesson 38 establish the baseline. Gemma 4 12B went from **65.06** to **72.98** across five suites after SFT and two rounds of DPO. The largest remaining gaps to the recorded Neon reference were idioms (6.42 points), literary prose (5.38) and continuity (4.33). The reported 71.1% pairwise win rate used the **12B base** as its opponent.

R3 data preparation is underway. The entries below describe planned experiments. Record completed runs, including failed replications, in the experiment log. Keep this page focused on what to try and how to decide.

| Priority | Experiment | Relative compute | Research upside |
| --- | --- | --- | --- |
| 1 | [R3 data scaling](#1-r3-data-scaling) | Underway | High |
| 2 | [Decoding and checkpoint ablations](#2-decoding-and-checkpoint-ablations) | Very low | Moderate |
| 3 | [Multi-pair preference optimization](#3-multi-pair-preference-optimization) | Low | High |
| 4 | [Minimal-edit preference pairs](#4-minimal-edit-preference-pairs) | Medium | Very high |
| 5 | [Token-level preference optimization](#5-token-level-preference-optimization) | Medium | Very high |
| 6 | [On-policy distillation](#6-on-policy-distillation) | Medium–high | Very high |
| 7 | [Online GRPO](#7-online-grpo) | High | High |
| 8 | [Reasoning recovery](#8-reasoning-recovery) | Medium–high | Very high |
| 9 | [Learned multipass translation](#9-learned-multipass-translation) | High | Very high |
| 10 | [Adaptive inference scaling](#10-adaptive-inference-scaling) | High | Very high |

Compute and upside are planning estimates. Run a small pilot before each expensive experiment. If the control wins, keep it.

## Comparison protocol

- **Direct track, 1–7.** One 12B generation per chunk, thinking off. Keep the same source, active glossary, previous translation tail and chunk boundaries. Training may use teachers and judges. At deployment, exclude retrieval, reranking and external verification.
- **Inference track, 8–10.** Freeze the best direct checkpoint as a control. Allow the same 12B model more tokens or passes. Record all generated tokens, passes, wall time per chapter, peak VRAM and hardware. Score the final translation.
- **Separate development from evaluation.** Use the five historical suites for development. Keep the unweighted mean and individual suite scores. Before choosing any new settings, reserve fresh native-Korean chapters split by work and author. Keep adjacent scenes together. Check normalized paragraph duplicates, near-duplicates and idiom identity. Report familiar idioms in new contexts separately from unseen idioms.
- **Decide on evidence.** Preselect a primary metric and an acceptable regression margin for fidelity and continuity. Compare the same passages with anonymized, position-swapped A/B judgments. Track omissions, invented facts, speaker errors, glossary failures and alignment warnings alongside fluency. Repeat close results with another seed. Report paired 95% intervals resampling independent works or scenes, and flag small samples as inconclusive.
- **Make the final comparison fair.** Run a direct head-to-head against each named reference on the frozen set. Record model revisions, context and decoding settings. Use an independent judge or blinded bilingual review for the strongest claims. State the precision used for each local result. A higher historical mean alone cannot establish a frontier win.

## 1. R3 data scaling

**Question.** Does broader supervision improve idioms and literary comprehension without undoing R2's gains on fantasy dialogue?

1. Start from R2. The planned bank contains 1,200 scenes and 2,433 candidate chunks across Korean idioms, classic fiction, fantasy and dialogue. Log actual retained prompts, pairs and target tokens per domain after filtering. A chunk can yield zero or multiple pairs.
2. Follow the exclusion logic in [build_v9_dpo_prompts.py](scripts/build_v9_dpo_prompts.py). Match teacher and student inputs by scene, chunk and identical context. Reject misaligned outputs and blind the scorer to origin. Keep student wins.
3. **Check the direct path first.** In [score_dpo_rollouts.py](scripts/score_dpo_rollouts.py) at `5eaa8be`, `score_prompt_rollouts_mixed` gates the teacher pair on `thinking_mode`. Verify or implement a direct-mode path before relying on `--frontier-jsonl`. Test teacher wins, student wins, missing matches and ties on synthetic fixtures. Count selected pairs by origin.
4. In [train_dpo_colab.py](scripts/train_dpo_colab.py), compare `--loss-type dpo` and `--loss-type cpo` on identical pairs. For the winning objective, train from the same R2 checkpoint on nested, domain-balanced subsets of 250, 500, 1,000 and all retained pairs where available. Keep the schedule explicit. A checkpoint curve from one run measures training progress and confounds data size with steps.

**Deliverable.** Plot per-suite quality against retained pairs and training tokens. If the curve flattens, prioritize better labels before collecting another large bank. If it climbs, replicate the last gain on fresh prompts.

## 2. Decoding and checkpoint ablations

**Question.** How much of the measured gain survives a fixed inference setup?

- In [run_ood_colab_eval.py](scripts/run_ood_colab_eval.py), rerun R2 and R3 at matched precision, merge mode, chunking, seed and sampling settings. Sweep `--repetition-penalty` over 1.00, 1.03 and 1.08. Check legitimate repeated names, sound-effect loops and omitted clauses.
- Separately test interpolation between compatible checkpoints. Use the same original base and cumulative effective weight updates. Sweep 0, 0.25, 0.5, 0.75 and 1. Verify both endpoints reproduce their parents before scoring intermediate weights. Averaging LoRA factors separately introduces cross terms.
- Recheck the winner on the intended local quantization. Label NF4, merged BF16 and any GGUF results separately.

**Deliverable.** Publish a quality, speed and memory table. Freeze the best reproducible configuration for subsequent comparisons.

## 3. Multi-pair preference optimization

**Question.** Can the same eight samples teach more than one preference per prompt?

Extend [rl_env.py](src/webnovel_tl/rl_env.py) beside `select_dpo_pair`. Reuse saved rollouts when available. Deduplicate translations, filter failed gates and exclude ties or margins smaller than judge noise. Compare the current one-pair `near_miss` rule with two and four diverse pairs. The current rule chooses the lowest-scoring eligible clean reject. Include a closer credible reject and a distinct error type where possible.

Keep every prompt's total weight equal by sampling a prompt before a pair or weighting each pair by the reciprocal of that prompt's pair count. Match total training tokens and report prompt coverage. Test duplicate candidates, all-tie groups, one valid candidate and deterministic sampling.

**Deliverable.** Show quality per rollout and per training token. Keep the simplest selector that reproduces the gain. Save rejected examples privately for error analysis.

## 4. Minimal-edit preference pairs

**Question.** Can a single correction teach fidelity more effectively than two unrelated rewrites?

Sample student translations with one verified error. Ask a teacher to edit only the affected text while preserving rhythm, names and paragraph numbering. Save the error category, supporting source span, draft, correction and changed offsets locally. Include omission, invented detail, speaker, register, idiom and voice cases. Route uncertain interpretations to review. Preserve acceptable drafts as no-change examples for experiment 9.

For example, in the synthetic sentence **그제야 그는 문을 열었다**, compare “He opened the door” with “Only then did he open the door.” The second rendering restores the timing cue. A reviewer should be able to name the exact source evidence for the edit.

**Deliverable.** Compare verified minimal edits against full rewrites from the same drafts under the same objective. Report targeted errors corrected, unrelated changes and new errors introduced. Audit a blinded sample before scaling.

## 5. Token-level preference optimization

**Question.** Does assigning more weight to a known error help the model learn from the pairs in experiment 4?

Extend `_sequence_logprob` in [train_dpo_colab.py](scripts/train_dpo_colab.py) to retain completion-token log probabilities until weighting. Map each side's edit offsets independently after applying the training template. Mask prompts and padding. For an omission with no rejected span, mark the adjacent decision boundary and document the convention. Keep a nonzero weight for unchanged prose.

Compare uniform weights with a modest edit boost such as 2×. Normalize by total active weight for a length-normalized objective. Reuse the same masks for policy and reference when applicable. Test Korean Unicode, insertions, deletions, repeated phrases and truncation. Uniform weights must recover the original loss and gradients within numerical tolerance.

**Deliverable.** Break down gains by error type and check full-passage fluency. Try [translationese probes](https://github.com/lennytheworm12/webnovel-mtl-interp) as an additional signal only after validating them on annotated 12B outputs.

## 6. On-policy distillation

**Question.** Can a teacher help the student recover at the points where its own drafts go wrong?

1. Generate fresh samples with the current student using [generate_dpo_rollouts_colab.py](scripts/generate_dpo_rollouts_colab.py). Record the generating checkpoint. Mark the first verified divergence and cut the prefix **before** the error.
2. Give the teacher the same Korean context and fixed student prefix. Request a continuation. Reject examples that contradict the prefix or lose source content. If the prefix is already wrong, move the boundary earlier.
3. Add a continuation-only loss mask to [train_qlora_colab.py](scripts/train_qlora_colab.py). Preserve the prefix as input. Test that its labels receive no loss. Refresh samples after each short training round.

**Deliverable.** Compare full teacher SFT, minimal edits and prefix-conditioned continuations at equal teacher and student token budgets. Evaluate from the original source with no supplied prefix. Label text-only supervision as sampled distillation. Distribution matching needs teacher probabilities.

## 7. Online GRPO

**Question.** Does updating on fresh groups of student translations outperform the strongest offline preference method?

Build a separate Group Relative Policy Optimization trainer. Reuse [hard gates and rewards](src/webnovel_tl/rl_env.py). Start with four to eight outputs per prompt. Store the sampling policy version, completion masks and old token log probabilities. Compute advantages within each group, skip zero-variance groups and monitor the skip rate. Use clipped updates and track divergence from a frozen reference. Refresh rollouts as the policy changes.

First test that bad alignment or major invented facts cannot earn a high reward through fluent prose. Check the trainer on synthetic groups with identical rewards, reversed rankings and masked padding. Track completion length, clipping rate, reward components, independent quality and GPU cost. Pause if reward rises while factual accuracy falls.

**Deliverable.** Compare against offline CPO using the same starting model, prompt pool, generation budget and judge budget. Report training cost separately. Choose and freeze the best direct model before comparing inference methods.

## 8. Reasoning recovery

**Question.** Where in post-training did explicit thinking start helping or hurting translation?

Run the original instruction model, general SFT, fantasy SFT, R2 and the best later checkpoint with thinking off and on. Use the same input context and enough output space to finish. Record empty, malformed and truncated outputs, reasoning token counts, final translation quality and latency. Separate format failures from valid generations that translate poorly.

Inspect the rendered tokens for one synthetic example in training and inference. [dataset.py](src/webnovel_tl/dataset.py) uses literal `<think>` wrappers in `format_thinking_assistant_target`. Check the pinned Gemma tokenizer's native channel boundaries, the DPO shared-prefix mask and answer extraction before training. Add a round-trip test for both modes.

**Deliverable.** Plot the thinking-on minus thinking-off quality difference at each checkpoint. If it shrinks, compare a small mixed-mode recovery run from the direct winner with an equal-budget branch from an earlier checkpoint. Retest both modes. A shorter trace alone cannot establish lost reasoning ability.

## 9. Learned multipass translation

**Question.** Can the model repair more errors than it introduces?

Use [the existing refinement path](scripts/run_ood_colab_eval.py) with `--enable-refine` for a baseline. Train the same model on source, draft and corrected translation from experiment 4. Include verified unchanged drafts. Restrict edits to source-supported defects. Keep draft and revision paragraph IDs aligned for comparison.

Compare direct output, prompted refinement and learned revision on identical drafts. Review edits blind and count correct-to-wrong, wrong-to-correct, unchanged errors and equivalent paraphrases. Include a single-pass thinking control at similar latency.

**Deliverable.** Report net errors removed per 100 passages and per extra second, alongside voice and fidelity. Keep revision only where the improvement survives independent review.

## 10. Adaptive inference scaling

**Question.** Which passages deserve the extra computation?

On development data, run direct, thinking and draft–revise modes for each passage. Estimate the quality gain and time cost of each action. Start with a simple policy using source length, dialogue changes and ambiguous references. Post-draft confidence can trigger revision if its cost is counted. Never use the final judge score at runtime.

Tune routing thresholds on development data at fixed average latency budgets. Compare with always-direct, always-thinking, always-revise and random routing at equal cost. An oracle using the best observed result per passage provides a diagnostic upper bound. Include discarded drafts, retries and routing overhead.

**Deliverable.** Plot quality against median and 95th-percentile chapter latency, generated tokens and peak VRAM on one named GPU. Report the fraction routed to each mode and any genre regressions. Test distilling verified improvements back into a one-pass model as a separate direct-track experiment.

## Handoff and public results

Before a full run, execute `python -m pytest -q` after relevant code changes and take one synthetic scene through the changed path end to end. The public fixtures exercise the pipeline. Reproducing the full training runs requires separately prepared data and model access.

Append a run record to [EXPERIMENTS.md](EXPERIMENTS.md) so the next contributor can reproduce the decision.

| Record | Include |
| --- | --- |
| Question | Roadmap number, hypothesis, control, primary metric, regression limits |
| Reproduction | Commit, exact command with secrets removed, base revision, adapter lineage, seed, software and hardware |
| Data | Split version, leakage checks, unique scenes, prompts, retained pairs, token counts and domain mix |
| Cost | Teacher and judge calls, GPU hours, precision, peak VRAM and chapter latency |
| Outcome | Per-suite deltas, uncertainty, hard failures, blind comparisons, and what to keep, change or stop |

For a public write-up, lead with one question and a chart of direct model quality across checkpoints. Show one original Korean example where the winning intervention fixed a concrete mistake and one where it failed. Include the strongest control, an ablation that changed the plan, and deployment measurements. Link to the exact code revision and a small reproducible example. Keep private passages, training records, credentials and model artifacts out of Git.
