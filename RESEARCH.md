# RESEARCH.md — Design Reasoning, Hypotheses & Experimental Roadmap

This document is the authoritative home for **research questions, experimental hypotheses, comparison protocols, and planned experiments**. Completed verified numbers live in [`RESULTS.md`](RESULTS.md); live task ownership lives in [`PROGRESS.md`](PROGRESS.md). *(Supersedes [`docs/archive/ROADMAP_v1_lesson38.md`](docs/archive/ROADMAP_v1_lesson38.md).)*

---

## 1. Core Research Question

**How far can a consumer-GPU (`8–16 GB` VRAM) single-pass `12B` open-weights model push Korean-to-English literary and webnovel translation — preserving dropped-subject coreference, kinship/honorific nuance, idioms, and narrative voice without multi-pass latency?**

Two empirical findings (see [`RESULTS.md`](RESULTS.md)) shape the current program:
1. **Standard translation post-training (`SFT -> On-Policy DPO`) solved prose fluency but plateaued on semantic fidelity:** Under independent blind review (`gemini-4-helium`), `MP k=4 full` beats `Base 12B` **`70.0%` overall** on `dev_untouched_v1` via a **`93.3%` Fluency win rate**, while **Semantic Fidelity stayed flat (`51.7%`)** and single-candidate error detection collapsed `60.0% -> 28.0%` (`p = 0.0078`).
2. **Verifiable non-translation capability post-training (`Option 3 / Phase 2`) broke that fidelity ceiling:** Adding matched-budget targeted Korean comprehension + counterbalanced bilingual verification (`Arm C`) cut semantic errors **`-16.1%`** on strictly sealed `untouched_v2` (`Neon Fidelity 68.3%`, `p = 0.0433`; `Helium Overall 66.7%`), while our Replay Control (`Arm 0`) proved the accompanying fluency drop (`12–18%` Fluency vs `MP k=4`) came specifically from replaying Stage-1 SFT targets over a DPO-aligned policy.

---

## 2. Comparison & Sealed-Evaluation Protocol

Every experiment must follow these non-negotiable standards:
- **Direct track (primary deployment):** Single `12B` generation per chunk, `thinking=off`, identical source, active glossary, rolling target tail, and chunk boundaries. Exclude test-time retrieval, reranking, and external verification at deployment.
- **Inference-scaling track:** Freeze the best direct checkpoint as the control; record all generated tokens, passes, wall time per chapter, peak VRAM, and hardware.
- **Strict train / dev / sealed-eval separation:**
  - Keep the 5 historical OOD suites + `dev_untouched_v1` strictly for development and hyperparameter/arm selection.
  - Reserve completely unseen native-Korean chapters split by work/author with zero normalized paragraph or idiom overlap (`untouched_v2` was unsealed once for Phase 2; seal **`untouched_v3`** before final Phase 2.5 / Phase 3 claims).
  - Report familiar idioms in new contexts separately from completely unseen idioms.
- **Separate Fidelity from Fluency & guard against judge circularity:**
  - Always evaluate **Semantic Fidelity** and **Literary Fluency** separately using anonymized, position-swapped (`fwd` + `rev`) A/B comparisons alongside verbatim-grounded MQM error spans and deterministic benchmarks (`Suite A`, `Suite B 4/4`).
  - Never rely solely on `gemini-decision-2` for frontier claims or RL selection (Stage 5.5 proved `decision-2` exhibits Best-of-16 winner's curse).
  - Match weight precision (`NF4`, merged `BF16`, `GGUF`) and decoding flags (`--repetition-penalty`, `--rep-penalty-scope`) across compared arms.

---

## 3. Master Experimental Status Matrix

| Track / ID | Experiment | Status | Primary Outcome / Next Action |
| --- | --- | :---: | --- |
| Roadmap #1 | R3 off-policy Neon data scaling & DPO vs CPO | **Done** | Precomputed-ref DPO+NLL beat CPO (`+3.21`); full rewrites caused style drift -> pivoted to minimal edits (`Results §2`). |
| Roadmap #2 | Decoding (`rep-penalty-scope`), precision (`BF16/NF4`), SVD merge & guards | **Done** | Keep `--rep-penalty-scope generated` (`1.08`) + zero-FP guards; always match precision (`Results §2`). |
| Roadmap #3 | Multi-pair on-policy preference optimization (`MP k=4`) | **Done** | Swept 5/5 suites vs R2 at `$0` new rollouts -> froze **`MP k=4 full` (`73.94` Macro)** (`Results §1, §2`). |
| Roadmap #4 | Surgical minimal-edit preference pairs (`minimal_edits.py`) | **Done** | Cut edit drift `5.4×` (`10%` vs `54%` chars) and lifted 5/5 `No-Omit` (`Results §2`). |
| Roadmap #5 | Token-level preference weighting (`w=1, 2, 4`) & SVD follow-up | **Done** | Clean inverted-U peak at `w=2.0, nll=0.20` (`73.51` Macro, `Literary No-Omit +6.9 pp`) (`Results §2`). |
| Stage 5.5 | Oracle Best-of-16, `untouched_v1`, independent cross-judge & Thinking-ON | **Done** | Exposed `decision-2` winner's curse & Fluency-vs-Fidelity split (`Results §3`). |
| Option 3 / P1–P1.5 | MQM calibration, counterbalanced verif, Suite A (`600`), Suite B (`500` quads) | **Done** | Ruled out YES-bias (`p=0.0078`); pinpointed 4 exact 12B deficits (`Results §4`). |
| Option 3 / P2 | 5-arm matched-budget verifiable capability factorial + sealed `untouched_v2` | **Done** | **`Arm C` proved transfer:** `-16.1%` semantic errors, `68.3%` Neon Fidelity (`p=0.043`), isolated SFT replay fluency tax (`Results §5`). |
| **Option 3 / P2.5** | **Eliminate SFT fluency tax via SVD merge & self-replay (`untouched_v3`)** | **Done** | **`SVD a050` (`50% MP k=4 + 50% Arm C`) achieved strict dual-frontier Pareto win:** `78.3%`/`70.0%` Fid, `50.0%`/`48.3%` exact Fluency parity, `75.0%`/`70.0%` Overall (`p=0.0059`/`0.0428`), `-13.8%` semantic errors (`Results §5.4`). |
| **Phase 1.5C** | **Non-Gemini open-weights judge calibration (`Qwen3` MQM + `MetricX-QE`)** | **Active Next** | Remove Google-family circularity and independently validate `SVD a050` (`§4.2`). |
| **Option 3 / P3** | **Scale verifiable capability data (`3k–5k`) + SVD / DPO polish (`untouched_v4`)** | **Active Next** | Phase 2/2.5 used only `960` pilot aux examples; scale `KLUE-MRC`/`NLI` + targeted drills (`§4.1`). |
| Roadmap #6 | On-policy distillation (prefix continuations & 31B Reverse-KL logits) | **Planned** | Benchmark `Gemma-4-31B-it` / `26B-A4B MoE` first; test mode-seeking Reverse-KL (`§4.3`). |
| Roadmap #7 | Multi-objective online GRPO (calibrated verifier + variable entropy) | **Planned** | Blocked until Phase 1.5C calibrated verifier is validated (`§4.4`). |
| Roadmap #8–#10 | Native Gemma-4 reasoning recovery, learned multipass & adaptive routing | **Deferred** | Secondary inference-time track once direct single-pass ceiling is exhausted (`§4.5`). |

---

## 4. Active & Planned Experimental Designs

### 4.1 Phase 3 — Scaling Verifiable Capability Data (`3k–5k`) After Phase 2.5's Strict Pareto Win
- **Completed Phase 2.5 validation (`Results §5.4`):** Exact SVD merging (`SVD a050`: `50% MP k=4 + 50% Arm C`, `mean_rel_svd_err = 0.0023`) solved the fluency trade-off on sealed `untouched_v3` (`75.0% p=0.0059` Helium / `70.0% p=0.0428` Neon Overall, `50.0%`/`48.3%` exact Fluency parity, `-13.8%` semantic errors), while `SelfRep lr=1e-5` independently confirmed that replacing Stage-1 SFT replay with `MP k=4` self-replay eliminates the fluency tax (`53.3%`/`56.7%` Fluency).
- **Phase 3 Scaling Hypothesis:** Because `Arm C` achieved this jump from only **`960` pilot auxiliary examples (`75` steps)**, scaling Pillar 1 (`KLUE-MRC` `17.5k` human train + `KLUE-NLI` `25k` + targeted kinship/archaic/idiom drills) and Pillar 2 counterbalanced verification to **`3,000–5,000` examples** — then blending via exact SVD merge with `MP k=4` (or fidelity-gated on-policy DPO polish) — should push single-pass literary fidelity substantially closer to frontier `Neon` while retaining full DPO prose quality.
- **Sealed Evaluation Rule:** Lock in the best scaled checkpoint on `dev_untouched_v1` + `Suite A/B`, then unseal a brand-new **`untouched_v4`** (`30` unseen native Korean scenes) **once**.

### 4.2 Phase 1.5C — Non-Gemini Open-Weights Judge Calibration
- **Hypothesis:** Calibrating independent open-weights evaluators eliminates Google-family bias and enables trustworthy online RL rewards.
- **Design:** Benchmark **`Qwen3-14B / 32B` MQM**, **`MetricX-24-QE`**, and **`CometKiwi`** alongside our Gemini auditors on:
  1. The `40`-item controlled semantic corruption set (`mqm.py` calibration harness).
  2. `100` real anonymized outputs spanning `Base 12B`, `MP k=4`, `Arm C`, an independent open-weights translator, and `Neon` (measuring critical-error recall, false-positive rate, family self-preference, and position consistency).
  3. Optional blind bilingual human Best-Worst Scaling on a 40-scene subset.

### 4.3 Roadmap #6 — Open-Weights Backbone Shootout & On-Policy Reverse-KL Distillation
- **Pre-check:** Baseline `google/gemma-4-26b-a4b-it` (25.2B MoE, 4B active — higher lexical capacity at fast consumer speed) and `google/gemma-4-31b-it` (30.7B dense, shares exact 262k Gemma 4 tokenizer with `12B`) on `dev_untouched_v1` + `Suite A/B`.
- **Distillation hypothesis:** If `31B-it` substantially outperforms `12B` on Korean literary fidelity/idioms, compute true token-level **On-Policy Reverse-KL** (`KL(p_student || p_teacher)`) along the 12B student's own trajectories (4-bit frozen `31B` + QLoRA `12B` fits on a single 80 GB A100), avoiding forward-KL mode-averaging / smooth bluffing.

### 4.4 Roadmap #7 — Multi-Objective Online GRPO & Variable Entropy RL
- **Prerequisite:** Validated non-hackable fidelity reward from Phase 1.5C + Phase 2.5 checkpoint.
- **Design:** Group-relative policy optimization (`G = 8` fresh rollouts per prompt) separating semantic fidelity/completeness advantages from literary fluency advantages, with bounded KL to reference and strict early stopping if independent MQM diverges from training reward. Once stable, test context-dependent entropy control (low entropy on names/numbers/polarity, higher exploration on idioms/dialogue).

### 4.5 Roadmap #8–#10 — Inference-Time Scaling & Consumer Deployment Parity (Secondary Track)
- **Consumer Q4/GGUF parity:** Export the best direct-track checkpoint via `scripts/export_gguf_colab.py` (`Q4_K_M`, `Q6_K`) and measure quality delta, tok/s, and peak VRAM on `8–16 GB` GPUs.
- **Reasoning recovery (`#8`):** Recover Gemma-4 native `<|channel>thought\n...\n<channel|>` conciseness via mixed-budget reasoning SFT/RL only after exhausting direct single-pass gains.
- **Learned multipass (`#9`) & adaptive routing (`#10`):** Train a source-grounded draft-repair model on the `360` archived `no_change` + `305` minimal-edit records from Lesson #43, routing only high-uncertainty / dense literary chunks to a second pass under strict latency budgets.

---

## 5. Standard Run-Record Reporting Schema

Every completed experimental run added to [`RESULTS.md`](RESULTS.md) must include:

| Field | Required Details |
| --- | --- |
| **Question & Control** | Hypothesis, matched-budget control arm, primary metric, regression guardrails |
| **Reproduction** | Git commit, base model & init adapter lineage, exact flags, seed, precision, hardware |
| **Data & Leakage** | Split sizes, domain mix, token counts, verified `0`-overlap leakage audit |
| **Compute & Cost** | GPU hours / Compute Units, judge/API cost, confirmed `0` idle sessions |
| **Outcome** | Per-suite & per-domain metrics, Fidelity vs Fluency separation, statistical tests (`McNemar` / sign test / 95% CIs), and explicit **Keep / Change / Stop** verdict |
