# PROGRESS.md — Live Shared Project State & Task Coordination

**Last Updated (UTC):** `2026-12-28T14:40Z` · **Tracked Test Suite:** `413 passed`

> **Every agent (Codex, Gemini, Claude, etc.) MUST read [`AGENTS.md`](AGENTS.md) and this file before starting work, claim substantial tasks in Section 2 before editing, and release ownership after verifying tests and updating this file.**

---

## 1. Current Objective & Active Milestone

- **Project Objective:** Push a consumer-GPU (`8–16 GB` VRAM) single-pass non-thinking `Gemma-4-12B-it` Korean-to-English literary/webnovel translator as close as possible to frontier quality on **both** semantic fidelity and literary prose naturalness, validated with independent, contamination-free benchmarks.
- **Current Champion Checkpoints (Local / Drive — Not Committed to Git):**
  - **Primary Single-Pass 12B Pareto Champion (`SVD a050` — `50% MP k=4 + 50% Arm C`):** `Drive/webnovel_tl_colab/phase25_pareto/svd_a050_adapter.zip` (`mean_rel_svd_err = 0.0023`). Beat **both** parents across all `3/3` domains on strictly sealed **`untouched_v3`** (`30` scenes / `322` paras): **`95.35` Neon MQM** (`-13.8%` semantic errors vs `MP k=4`), **`78.3%` Helium (`p=0.0015`) / `70.0%` Neon (`p=0.0428`) Fidelity**, **exact Literary Fluency parity (`50.0%` Helium / `48.3%` Neon, `p=1.000`)**, **`75.0%` Helium (`p=0.0059`) / `70.0%` Neon (`p=0.0428`) Overall** (`0` flips), plus **`Suite A 83.7%`**, **`Suite B 86.8%`**, and **`Err(E) 56.0%` (`p=0.0156`)**.
  - **Prior Fluency Baseline:** `MP k=4 full` (`models/v9_12b_mp_k4_full/`, `73.94` 5-suite `decision-2` Macro in `BF16 rp=1.08 gen`).
  - **Highest Capability Checkpoint (`SelfRep lr=2e-5`):** `Drive/webnovel_tl_colab/phase25_pareto/armC_selfreplay_lr2e5_adapter.zip` (`Suite A 84.0%` [Reading `80%`, Rare `80%`], `Err(E) 64.0%` `p=0.0039`, `Self-Err 2/2 40.9%` — 3× `MP k=4` and above `Base 12B`).
- **Active Milestone:** **Phase 1.5C — Non-Gemini Open-Weights Judge Calibration (`Qwen3` MQM + `MetricX-24-QE` / `CometKiwi`)** and **Phase 3 — Scaling Verifiable Capability Data (`3k–5k`) / Open-Weights Backbone Shootout (`Gemma-4-26B-A4B MoE` & `31B`) + Consumer Q4 GGUF Parity**.

---

## 2. Active Agent Ownership

Claim any substantial task here **before** editing code or launching GPU runs. Release (remove or mark `done` and move summary to Section 3) immediately on completion.

| Task ID | Scope / Files | Owner (Agent / Session) | Branch / Worktree | Status | Updated (UTC) |
| --- | --- | --- | --- | --- | --- |
| *(none currently claimed — ready for pickup)* | — | — | — | — | `2026-12-28T14:40Z` |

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
- [x] **Option 3 Phase 2.5 — Strict Single-Pass Pareto Win (`SVD a050`) & On-Policy Self-Replay Ablation (`untouched_v3`, `16.18 CU` 80 GB A100, `0` Idle CU):**
  - Tested exact SVD LoRA merges (`svd_a025`, `svd_a050`) vs `MP k=4` on-policy self-replay (`armC_selfreplay_lr2e5`, `lr1e5`) at matched `1,200` budget (`0` leaks across all 8 eval suites, `0` unparsed across `10,800` probes).
  - Confirmed our replay hypothesis (`SelfRep lr=1e-5` beat `MP k=4` on Fluency under both judges `53.3%`/`56.7%`; `SelfRep lr=2e-5` hit all-time highs `Suite A 84.0%`, `Err(E) 64.0%`, `Self-Err 40.9%`), while **`SVD a050` (`50% MP k=4 + 50% Arm C`)** won dev selection and achieved a **statistically significant dual-frontier strict Pareto win on strictly sealed `untouched_v3`** (`95.35` Neon MQM beating both parents `3/3` domains, `-13.8%` semantic errors; Helium `78.3%` Fid `p=0.0015` / `50.0%` Flu / `75.0%` Overall `p=0.0059`; Neon `70.0%` Fid `p=0.0428` / `48.3%` Flu / `70.0%` Overall `p=0.0428`; `0` flips; `Results §5.4`).

---

## 4. Known Blockers & Operational Constraints

1. **External Gemini AI Studio API credits depleted (`HTTP 402 payment_required`):** Do not rely on paid AI Studio API calls (`GEMINI_API_KEY`) for bulk authoring or judging. Use zero-cost agent workflows, open-weights local/Colab models (`Qwen3`, `MetricX-24-QE`, `CometKiwi`), or user-approved billing resets.
2. **`untouched_v2` and `untouched_v3` have each been unsealed once (Phase 2 & Phase 2.5):** Treat both as recorded historical benchmarks — **do not tune future hyperparameters on `untouched_v2` or `untouched_v3`**. Seal a fresh **`untouched_v4`** (`30` fresh disjoint Korean scenes) before final Phase 3 claims.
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
| `2026-12-28` | Promote `SVD a050` (`50% MP k=4 + 50% Arm C`) as new Single-Pass 12B Pareto Champion | Achieved dual-frontier statistically significant strict Pareto win on sealed `untouched_v3` (`75.0% p=0.0059` Helium / `70.0% p=0.0428` Neon Overall, `50.0%`/`48.3%` exact Fluency parity, `-13.8%` semantic errors, beating both parents `3/3` domains). |

---

## 6. Actionable Next Steps (Ready to Claim)

1. **`P1.5C` — Non-Gemini Open-Weights Judge Calibration (Eliminate Google-Family Circularity):**
   - Benchmark open-weights **`Qwen3` MQM** + reference-free neural QE (**`MetricX-24-QE` / `CometKiwi`**) on the `40`-item corruption set and real anonymized outputs (`Base 12B`, `MP k=4`, `SVD a050`, `Neon`) to verify our `SVD a050` Pareto win outside the Gemini judge family.
2. **`P3-Scale` — Scaling Verifiable Capability Training (`3k–5k` Examples) + SVD Subspace Merge:**
   - Phase 2/2.5 proved transfer & a strict Pareto win from only `960` pilot auxiliary examples (`75` steps). Scale Pillar 1 (`KLUE-MRC` has `17.5k` human train pairs, `KLUE-NLI` `25k`, plus disjoint kinship/archaic/idiom drills) + Pillar 2 counterbalanced verification to `3,000–5,000` examples, merge with `MP k=4` (or polish via fidelity-gated on-policy DPO), and evaluate on a fresh sealed **`untouched_v4`**!
3. **`P3-Backbone` — Open-Weights Backbone / Logit-Teacher Shootout & Local Q4 GGUF Parity:**
   - Benchmark `google/gemma-4-26b-a4b-it` (25.2B MoE, 4B active) and `google/gemma-4-31b-it` (30.7B dense, shared 262k tokenizer for true token-level Reverse-KL on-policy distillation) on `dev_untouched_v1` + `Suite A/B`.
   - Export **`SVD a050`** via `scripts/export_gguf_colab.py` (`Q4_K_M`, `Q6_K`) and measure consumer `8–16 GB` GPU quality parity and tokens/sec.
4. **`P3-OOD` — Optional `SVD a050` 5-Suite OOD + Frontier H2H Check:**
   - Evaluate `SVD a050` on the historical `5`-suite OOD benchmark (`438` segments) + compare `SVD a050` directly against `Gemini 4 Hydrogen / Helium / Neon` on `untouched_v3` to measure how much of the frontier gap closed!
