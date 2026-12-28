# PROGRESS.md — Live Shared Project State & Task Coordination

**Last Updated (UTC):** `2026-12-28T02:45Z` · **Tracked Test Suite:** `413 passed`

> **Every agent (Codex, Gemini, Claude, etc.) MUST read [`AGENTS.md`](AGENTS.md) and this file before starting work, claim substantial tasks in Section 2 before editing, and release ownership after verifying tests and updating this file.**

---

## 1. Current Objective & Active Milestone

- **Project Objective:** Push a consumer-GPU (`8–16 GB` VRAM) single-pass non-thinking `Gemma-4-12B-it` Korean-to-English literary/webnovel translator as close as possible to frontier quality on **both** semantic fidelity and literary prose naturalness, validated with independent, contamination-free benchmarks.
- **Current Champion Checkpoints (Local / Drive — Not Committed to Git):**
  - **Best Fluency / 5-Suite OOD Champion (Frozen Baseline):** `MP k=4 full` (`models/v9_12b_mp_k4_full/`, `73.94` 5-suite `decision-2` Macro in `BF16 rp=1.08 gen`; `92.29` blind Neon MQM on `untouched_v2`).
  - **Best Semantic Fidelity Champion (Phase 2 Winner):** `Arm C: Both+Rep` (`Drive/webnovel_tl_colab/phase2_factorial/armC_both_replay_adapter.zip`, `93.27` blind Neon MQM on sealed `untouched_v2`, **`-16.1%` verified semantic errors**, **`68.3%` Neon Fidelity `p = 0.0433`**, **`66.7%` Helium Overall**, `0` flips).
- **Active Milestone:** **Phase 2.5 — Eliminating the SFT Fluency Tax While Preserving `Arm C`'s Fidelity Gain** (parallelizable with **Phase 1.5C — Non-Gemini Open-Weights Judge Calibration**).
  - *Why this is the immediate bottleneck:* Phase 2's matched-budget Replay Control (`Arm 0`) proved that every SFT arm lost `82–88%` on Literary Fluency vs `MP k=4 full` because the 240 translation replay chunks came from Stage-1 SFT prose rather than `MP k=4`'s DPO-polished prose. Fixing that single confound unlocks **both** `Arm C`'s `+68.3%` semantic fidelity **and** `MP k=4`'s literary fluency in one single-pass model.

---

## 2. Active Agent Ownership

Claim any substantial task here **before** editing code or launching GPU runs. Release (remove or mark `done` and move summary to Section 3) immediately on completion.

| Task ID | Scope / Files | Owner (Agent / Session) | Branch / Worktree | Status | Updated (UTC) |
| --- | --- | --- | --- | --- | --- |
| *(none currently claimed — ready for pickup)* | — | — | — | — | `2026-12-28T02:45Z` |

### Coordination Rules for Active Claims
- **No overlapping edits** on the same files/modules without explicit coordination.
- **Separate worktrees** are strongly recommended for multi-file feature branches (`git worktree add ../webnovel-tl-<slug> -b <agent>/<slug>`).
- **Uncommitted local workspace note:** The primary local checkout currently holds an active, uncommitted interpretability workstream (`contrastive`, `interp`, `repair`, `sae`, `xray_eval`, plus `src/webnovel_tl/__init__.py` exports). Agents working on translation/post-training milestones must **never** stage, revert, or overwrite those files (stage only explicit task files).

---

## 3. Completed Milestones

Full verified metrics live in [`RESULTS.md`](RESULTS.md); detailed chronological logs for Lessons #1–#49 are archived in [`docs/archive/EXPERIMENTS_LOG_L1_L49.md`](docs/archive/EXPERIMENTS_LOG_L1_L49.md).

- [x] **Core Library, IR, Layer 1/2 Eval & Qwen3 Baselines (Lessons #1–#32):** Pure-stdlib IR, chunker, rolling-tail conditioning, Layer 1 static readability gates, Layer 2 `gemini-decision-2` rubric/pairwise judge, and Qwen3 1.7B/4B/8B/14B baselines (`src/webnovel_tl/`).
- [x] **Gemma-4-E4B & 12B 3-Stage Pipeline: SFT1 -> SFT2 -> On-Policy DPO R1/R2 (Lessons #33–#38):** Solved 24 GB L4 VRAM bottlenecks (`bf16` frozen embeddings, active-token 262k-vocab loss); E4B reached `63.30` Macro (`+3.35`), 12B R2 (`near_miss`) reached `72.98` Macro (`+7.91`).
- [x] **Roadmap #1–#5 & Stage 4 Ablations (Lessons #39–#44):**
  - Precision/decoding audit (`--rep-penalty-scope generated`), exact SVD LoRA merging (`scripts/merge_lora_adapters.py`), and deterministic Layer 1 guards (`0` false positives).
  - **Multi-Pair `k=4` DPO (`MP k=4 full`)**: `73.94` Macro (`+0.96` vs R2 at `$0` new rollouts; beat `Hydrogen` `53.4%/55.9%` and `Helium` `52.7%/53.4%` on `decision-2`).
  - R3 off-policy full-rewrite scaling (`250–1,000` pairs) proved precomputed-ref DPO+NLL beats CPO (`+3.21`) and exposed off-policy style drift.
  - Surgical Minimal-Edit IR (`minimal_edits.py`) + token-weighted DPO (`w=2.0, nll=0.20`) eliminated `85%` of off-policy drift and lifted `No-Omit` across all 5/5 suites (`Literary +6.9 pp`).
- [x] **Stage 5.5 Independent Cross-Judge & Oracle BoN Diagnostic (Lesson #45):** Added `diagnostics.py` + streaming logprob/entropy recorder; exposed `gemini-decision-2` Best-of-16 winner's curse under independent `gemini-4-helium` blind A/B (`MP k=4` beats Base `70.0%` on `untouched_v1` via `93.3%` Fluency while Fidelity stayed flat at `51.7%`).
- [x] **Option 3 Phase 1 & 1.5 Independent Verification Suite (Lessons #46–#48):**
  - Built source-grounded `mqm.py` (`97.5%` detection, `97.5%–100%` localization on 40 fluent corruptions), polarity-counterbalanced `aux_tasks.py` (ruled out YES-bias; proved genuine `60% -> 28%` error-recall collapse `p = 0.0078`), `600`-item 100%-human **Suite A** (`HAERAE 1.1` + `KLUE-NLI`), `500`-quad / `2,000`-probe **Suite B** (`contrastive_eval.py`, pinpointing 4 exact 12B deficits), and sealed **`untouched_v2`** (`30` scenes / `345` paras).
- [x] **Option 3 Phase 2 — Matched-Budget 5-Arm Verifiable Capability Factorial & Sealed `untouched_v2` Unsealing (Lesson #49):**
  - Added `task_kind="auxiliary"` to `dataset.py` (`413` tests passing).
  - Trained 4 matched-budget arms (`1,200` examples / `75` steps each from `MP k=4`, `0` overlap across all evals) on A100-40GB (`0` errors, `0` idle CU).
  - Pillar 2 restored error recall (`28% -> 60%`, `p = 0.0078`) and doubled self-error detection (`13.6% -> 31.8%`); `Arm C (Both+Rep)` unanimously won `dev_untouched_v1` and transferred to **sealed `untouched_v2`** (`Neon MQM 92.29 -> 93.27`, **`-16.1%` semantic errors**, **`68.3%` Neon Fidelity `p = 0.0433`**, **`66.7%` Helium / `61.7%` Neon Overall**, `0` flips).
- [x] **Multi-Agent Repository Coordination Setup:** Established single-source-of-truth root docs (`AGENTS.md`, `PROGRESS.md`, `README.md`, `RESEARCH.md`, `RESULTS.md`) and archived superseded docs safely under `docs/archive/`.

---

## 4. Known Blockers & Operational Constraints

1. **External Gemini AI Studio API credits depleted (`HTTP 402 payment_required`):** Do not rely on paid AI Studio API calls (`GEMINI_API_KEY`) for bulk authoring or judging. Use zero-cost agent workflows, open-weights local/Colab models (`Qwen3`, `MetricX-24-QE`, `CometKiwi`), or user-approved billing resets.
2. **`untouched_v2` has now been unsealed once (for Phase 2 `Arm C` vs `MP k=4`):** Treat `untouched_v2` as a recorded Phase 2 benchmark — **do not tune Phase 2.5 hyperparameters on `untouched_v2`**. Seal a fresh **`untouched_v3`** set (disjoint from all prior scenes) before final Phase 2.5 / Phase 3 claims.
3. **Google Drive CLI rate limits:** Intermittent `403 rateLimitExceeded` occurs on rapid consecutive Drive API calls; always wrap `gdrive` commands in a bounded retry loop with backoff.
4. **GPU selection on Colab:** Prefer **A100** (`~9.6 CU/hr`, fits merged 12B BF16 inference cleanly) with **L4** fallback; avoid H100 unless explicitly requested. Always confirm `0 active sessions` after every run.

---

## 5. Key Decisions Log

| Date | Decision | Rationale & Evidence |
| --- | --- | --- |
| `2026-12-25` | Freeze `MP k=4 full` + `--rep-penalty-scope generated` as primary fluency baseline | Best 5-suite OOD Macro (`73.94`) & `93.3%` Fluency win vs Base (`Results §1, §3`). |
| `2026-12-25` | Prefer precomputed-ref DPO+NLL over reference-free CPO | Beat CPO by `+3.21` Macro (`70.95` vs `67.74`) at identical single-model VRAM and wall time (`Results §2`). |
| `2026-12-26` | Do not run Online GRPO on `gemini-decision-2` alone | Stage 5.5 exposed severe Best-of-16 winner's curse under independent `helium` cross-judge (`54.1%` vs Greedy despite `+6.4` `decision-2` jump). |
| `2026-12-27` | Keep single-pass non-thinking deployment as primary track; defer thinking-mode recovery | Unmodified Gemma-4 capped thinking (`256–512` tok) hits `97.5%–100%` forced closes and regresses `MP k=4` (`-10.9%` vs greedy on `helium`). |
| `2026-12-28` | Select `Arm C (Both+Rep)` as Phase 2 winner; target on-policy self-replay / SVD merge next | `Arm C` unanimously beat `Arm A`, `Arm B`, and `Arm 0` on dev and cut sealed `untouched_v2` semantic errors `-16.1%` (`68.3%` Neon Fidelity, `p=0.043`); `Arm 0` isolated the Stage-1 SFT replay fluency tax (`13.3%` Fluency). |

---

## 6. Actionable Next Steps (Ready to Claim)

1. **`P2.5-A` — Exact SVD LoRA Merge Sweep (`MP k=4 full <-> Arm C`, `α ∈ {0.25, 0.50, 0.75}`, ~10 min A100):**
   - Use `scripts/merge_lora_adapters.py` on `roadmap_123/mp_k4_full_adapter.zip` and `phase2_factorial/armC_both_replay_adapter.zip` (both share identical `Gemma-4-12B-it` base and `r=32` target modules).
   - Screen on `dev_untouched_v1` (blind MQM + position-swapped Fidelity & Fluency A/B vs `MP k=4`), `Aux 700`, and `Suite B` to test whether merging recovers `MP k=4`'s fluency while keeping `Arm C`'s `-16%` semantic error drop.
2. **`P2.5-B` — On-Policy Self-Replay `Arm C-v2` & Post-`Arm C` DPO Fluency Polish (~30 min A100):**
   - Replace the 240 Stage-1 SFT replay chunks in `Arm C` with `MP k=4 full`'s own high-fluency verified translations (filtered for `0` MQM errors) **and/or** run a light on-policy DPO fluency polish on top of `Arm C` (with counterbalanced verification retained in eval).
   - Seal a fresh **`untouched_v3`** (`30` brand-new disjoint Korean scenes) before final evaluation.
3. **`P1.5C` — Non-Gemini Open-Weights Judge Calibration:**
   - Benchmark open-weights **`Qwen3` MQM** + reference-free neural QE (**`MetricX-24-QE` / `CometKiwi`**) on the `40`-item corruption set and real model outputs (`Base 12B`, `MP k=4`, `Arm C`, `Neon`) to eliminate Google-family judge circularity.
4. **`P3-A` — Open-Weights Backbone & Logit-Teacher Shootout + Local Q4 Parity:**
   - Benchmark `google/gemma-4-26b-a4b-it` (25.2B MoE, 4B active) and `google/gemma-4-31b-it` (30.7B dense, shared 262k tokenizer for true token-level Reverse-KL on-policy distillation), and measure `Q4_K_M / Q6_K` GGUF consumer-GPU parity for our best 12B checkpoint.
