# webnovel-tl

Context-aware Korean-to-English literary and webnovel translation pipeline targeting **consumer 8–16 GB GPUs (4-bit Q4)** — combining a typed intermediate representation, rolling cross-chunk continuity conditioning, deterministic Layer 1 quality gates, calibrated Layer 2 rubric/pairwise evaluation, and a **2-Stage QLoRA SFT + On-Policy DPO** post-training stack for Gemma 4 (`E4B` & `12B`) and Qwen3.

**[12B research roadmap](ROADMAP.md)** · Ten experiments for contributors, from scaling preference data to testing when a second pass improves a chapter. Each includes a control and a result to report. See the [experiment log](EXPERIMENTS.md) for completed runs.

> **Privacy & Data Notice:** All local books (`.epub`, `.pdf`), distilled training datasets (`data/`), model adapters (`models/`), checkpoints, and `.env` credentials are strictly excluded from this repository. Bundled JSONLs consist solely of small synthetic test fixtures (`4–49` segments) and aggregate benchmark reports. See [`data/README.md`](data/README.md) for the exact open-corpus recipe and synthetic training schema snippets.

---

## 5-Suite OOD Benchmark Scoreboard (`gemini-decision-2`, 438 Segments)

All local models are evaluated in single-pass non-thinking mode (`zero` alignment warnings; precision and repetition-penalty scope labeled explicitly per row) across five held-out suites:
- **AIHub Drama** (`100` segs): modern spoken Korean dialogue
- **WMT24++ Literary** (`206` segs): diverse literary/non-fiction prose
- **OOD Idiom** (`60` segs): held-out `IdiomTranslate30` tail idioms (`53` completely unseen in prior SFT, `7` seen)
- **Webnovel Stress** (`24` segs): synthetic murim/xianxia idioms, SFX, honorifics & 20-term glossary
- **Continuity** (`48` segs): multi-chunk rolling-tail murim prose & 21-term glossary

| Model *(Precision / Decoding)* | AIHub Drama | WMT24++ Literary | OOD Idiom | Webnovel Stress | Continuity | Macro Avg | Seg-Wtd |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Gemma-4-E4B-it` Base *(NF4, `rp=1.08 all`)* | 61.76 | 59.23 | 61.18 | 59.58 | 57.99 | 59.95 | 59.96 |
| `Gemma-4-E4B-it` **Stage 1 General** *(NF4, 15.1k SFT)* | 65.10 | 61.02 | 58.03 | 55.21 | 63.60 | 60.59 | 61.51 |
| `Gemma-4-E4B-it` **Stage 2 Fantasy** *(NF4, +3.2k)* | 67.74 | 60.17 | 57.43 | 58.14 | 66.22 | 61.94 | 62.07 |
| `Gemma-4-E4B-it` **Stage 3 DPO R1** *(NF4, 233 pairs)* | 67.66 | 60.40 | 57.47 | 58.37 | 66.53 | 62.09 | 62.22 |
| **`Gemma-4-E4B-it` Stage 3 DPO R2** *(BF16, 223 pairs)* | **65.86** | **62.04** | **58.79** | **63.90** | **65.92** | **63.30** | **62.99** |
| `Gemma-4-12B-it` Base *(NF4, zero-shot reference)* | 65.28 | 68.84 | 60.54 | 67.14 | 63.52 | 65.06 | 66.21 |
| `Gemma-4-12B-it` **Stage 1 General** *(NF4, 12.5k SFT)* | 67.27 | 65.89 | 63.09 | 76.23 | 67.72 | 68.04 | 66.59 |
| `Gemma-4-12B-it` **Stage 2 Fantasy** *(NF4, +3.2k)* | 70.00 | 70.29 | 62.17 | 73.53 | 65.66 | 68.33 | 68.78 |
| `Gemma-4-12B-it` **Stage 3 DPO R1** *(NF4 / BF16 `all`)* | 71.29 / 73.59 | 72.29 / 72.97 | 66.41 / 68.18 | 77.93 / 81.53 | 70.04 / 70.04 | 71.59 / 73.26 | 71.32 / 72.60 |
| `Gemma-4-12B-it` **Stage 3 DPO R2** *(NF4, `rp=1.08 all`)* | 72.37 | 72.39 | 66.84 | 79.06 | 69.05 | 71.94 | 71.62 |
| `Gemma-4-12B-it` **Stage 3 DPO R2** *(BF16, `rp=1.08 all`)* | 72.78 | 71.62 | 68.13 | 79.38 | 72.97 | 72.98 | 71.98 |
| `Gemma-4-12B-it` **Stage 3 DPO R2** *(BF16, `rp=1.08 gen`)* | 73.96 | **74.10** | 68.75 | 77.21 | 71.95 | 73.19 | **73.27** |
| `Gemma-4-12B-it` **Multi-Pair `k=4` DPO** *(BF16, `rp=1.08 all`)* | 74.78 | 73.13 | 68.56 | 77.84 | **73.54** | 73.57 | 73.18 |
| **`Gemma-4-12B-it` Multi-Pair `k=4` DPO** *(BF16, `rp=1.08 gen`)* | **75.68** | 72.13 *(72.71\*)* | **69.20** | **80.95** | 71.76 *(71.04\*)* | **73.94** *(73.92\*)* | 72.98 *(73.18\*)* |
| `Gemma-4-12B-it` **R4 Ctrl FullRewrite** *(BF16, `rp=1.08 gen`, 232p)* | 70.62 | 72.73 | 67.76 | 74.58 | 70.07 | 71.15 | 71.38 |
| `Gemma-4-12B-it` **R4 MinEdit `w=1.0`** *(BF16, `rp=1.08 gen`, 232p)* | 73.34 | 72.92 | 66.57 | 77.50 | 72.00 | 72.47 | 72.30 |
| `Gemma-4-12B-it` **R5 MinEdit `w=2.0`** *(BF16, `rp=1.08 gen`, 232p)* | 74.57 | 72.75 | 68.60 | 79.21 | 72.44 | 73.51 | 72.92 |
| `Gemini 4 Hydrogen` *(frontier reference)* | 73.10 | 75.10 | 63.45 | 80.14 | 76.78 | 73.71 | 73.51 |
| `Gemini 4 Helium (low)` *(frontier reference)* | 75.52 | 76.10 | 66.36 | 78.02 | 75.64 | 74.33 | 74.69 |
| `Gemini 4 Neon` *(frontier reference)* | 75.61 | 77.00 | 74.55 | 81.56 | 77.30 | 77.20 | 76.63 |

*\*With deterministic Layer 1 surgical guards (`--repair-on-issues --isolate-boundary-swaps`), which touched strictly `3 / 254` Literary + Continuity segments (`0` false positives), fixing the `[62, 63]` Literary boundary swap (`No-Omit 65.6% -> 68.8%`) and reaching `21/21 (100.0%)` Continuity glossary & `100.0` Static.*

Highlights across our post-trained Gemma 4 models (`0` alignment warnings, `0` hard leaks, and `0` Romanized SFX across all `438` segments):
- **`Gemma-4-12B-it` Multi-Pair `k=4` On-Policy DPO (`677` pairs mined from existing `K=8` rollouts at `$0` new data) + `--rep-penalty-scope generated` (`73.94` Macro, `+8.88` vs `12B Base`, `+0.96` vs R2):**
  - **Surpasses `Gemini 4 Hydrogen` (`73.71`) on 5-suite Macro Average** and **wins direct position-swapped 5-suite H2H** on `gemini-decision-2` against both **`Gemini 4 Hydrogen`** (**`53.2%` Macro / `55.6%` Seg-Wtd**; **`53.4% / 55.9%`** with surgical guards; Drama `60.8%` [55.1–66.5%], Literary `56.3%` [50.0–62.6%]) and **`Gemini 4 Helium (low)`** (**`52.5%` Macro / `52.9%` Seg-Wtd**; **`52.7% / 53.4%`** with guards; winning `4/5` suites). *(Note: evaluated in merged `BF16` on the 5 development suites using `gemini-decision-2`; `Neon` still leads by `+3.26` Macro via higher `No-Omit` fidelity and long-context Continuity. Independent-judge, untouched fresh-book, and local Q4 deployment evals are next on [`ROADMAP.md`](ROADMAP.md).)*
  - **New local 12B highs across three suites:** **AIHub Drama (`75.68`**, ahead of `Neon` `75.61` and `Helium` `75.52`), **Webnovel Stress (`80.95`**, ahead of `Hydrogen` `80.14` and `Helium` `78.02`, `100.0` Static, `20/20` glossary), and **OOD Idiom (`69.20`**, `+5.75` over `Hydrogen` — driven entirely by **53 completely unseen idioms** at `67.93–68.72` vs `Hydrogen` `64.21` & `Helium` `64.86`, confirming zero memorization).
  - **Matches or beats single-pair R2 even at identical FLOPs (`58` steps / `74.9k` tok -> `73.49` Macro / `73.13` Seg-Wtd, `56.6%` Seg win)** and sweeps all `5/5` suites head-to-head vs R2 (`57.0% / 57.6%` at `rp=1.08 all`; `56.7% / 56.0%` at `rp=1.08 gen`).
  - **Decoding, Precision & Off-Policy Scaling Diagnostics (Lessons #39–#42):** Matched-precision eval unmasked a `+1.67` NF4->BF16 gap on R1 (`71.59 -> 73.26`) and `-1.04` BF16->NF4 gap on R2 (`72.98 -> 71.94`); generated-only repetition penalty (`--rep-penalty-scope generated`) lifted R2 Literary `+2.48` & `No-Omit +7.5 pp` with `0` loops; exact SVD merging (`R1↔R2 α=0.25`) hit `73.62` Macro; and R3 off-policy full-rewrite scaling (`250–1,000` Neon pairs) proved precomputed-ref DPO+NLL beats reference-free CPO (`+3.21` pts) and lifts Literary `No-Omit +11.1 pp` (`76.2%`), while off-policy style drift motivated Roadmap #4/#5.
  - **Minimal-Edit Pairs, Token-Level Weighting & SVD Merge Follow-Up (Roadmap #4 & #5, Lessons #43–#44):** On `232` strictly matched on-policy `MP k=4 full` error prompts (`10.0%` mean / `7.7%` median chars changed vs `54.3%` for full Neon rewrites, lifting blind draft reward `59.07 -> 79.01`), `FullRewrite -> MinEdit w=1.0 -> MinEdit w=2.0 -> MinEdit w=4.0 (nll=0.05)` traced a clean inverted-U (`71.15 -> 72.47 -> 73.51 -> 72.65` Macro; `71.38 -> 72.30 -> 72.92 -> 72.08` Seg-Wtd), proving **`w=2.0 + nll=0.20`** is the optimal operating point — eliminating `85%` of off-policy drift while beating `MP k=4 full` on `No-Omit`/Completeness across all `5/5` suites (`Literary No-Omit 72.5%` `+6.9 pp`, `Drama No-Omit 89.3%` `+4.3 pp`, `Continuity 72.44`). Exact SVD merging (`75% MP k=4 + 25% R5 w=2`, `mean_rel_svd_err = 0.0048%`) hit new highs on Disjoint Dev (`72.65`) and OOD Idiom (`69.56`), landing at `72.88` Macro overall.
  - **Stage 5.5 Independent Cross-Judge, Oracle Best-of-16 & Thinking-ON Audit (Lesson #45):** Evaluated `MP k=4 full` (`K=1`, `K=16`, `Think-ON`), `R5 MinEdit w=2` (`K=8`), and `Base 12B` (`Think-OFF/ON`) across all 5 suites plus a newly frozen **`untouched_v1`** native Korean set (`15` scenes / `174` paragraphs, verified `0` overlap across `499` prior files). Under an **independent generative bilingual editor (`gemini-4-helium`, blind position-swapped A/B)**, `MP k=4 full` beats `Base 12B` **`66.2%` overall (`70.0%` on `untouched_v1`)** driven by a massive **`89.2%–93.3%` Fluency win rate**, while semantic **Fidelity remains flat (`45.9%–51.7%`)** and trails `Gemini 4 Neon` (`10.0%` win rate on `untouched_v1`). Crucially, cross-judge verification revealed that `~85%` of `gemini-decision-2`'s `+4.3 to +6.4` Best-of-16 jump was winner's-curse judge noise (`54.1%` vs Greedy, `10.0%` vs Neon under `helium`).
  - **Phase 1 & 1.5 Independent Evaluation Suite — MQM Calibration, Counterbalanced Verification, Human Suite A & 4-Variant Contrastive Suite B (Lessons #46–#48):** Built four complementary verification harnesses: (1) source-grounded **MQM error-span auditing** (`mqm.py` — `97.5%` detection & `97.5%–100.0%` paragraph localization on `40` fluent corruptions; `0` ungrounded spans across `543` blind `dev_untouched_v1` spans: `Base 81.07 → MP k=4 84.65` vs `95.42–96.41` frontier); (2) **polarity-counterbalanced bilingual verification** (`aux_tasks.py`), ruling out YES-bias and proving genuine post-training loss of single-candidate error rejection (`Error`-worded recall `60.0% → 28.0%`, `p = 0.0078` McNemar; consistent `2/2` acc `62.0% → 48.0%`, `p = 0.039`; self-error `2/2` `36.4% → 13.6%`); (3) **`600`-item 100%-human-authored Suite A** (`build_phase15_eval.py`: `HAERAE 1.1` + `KLUE-NLI`, showing zero forgetting `81.7% → 82.2%` vs `94.5%` Hydrogen / `95.5%` Helium / `98.0%` Neon, with a `20+ pp` gap on `HAERAE Reading` & `Rare Words`); and (4) **`500`-quad / `2,000`-probe 4-variant Contrastive Suite B** (`contrastive_eval.py`, `eval_contrastive_colab.py` — `MP k=4` holds `86.6%` `4/4` consistency vs `85.6%` Base, `77.0%` Flash-Lite, `98.6%` Hydrogen, `99.4%` Helium, pinpointing four surgical deficits: `kinship_substitution 47.6%`, `context_substitution 65.9%`, `idiom_literalization 78.0%` [down from `90.2%` at Stage 1], and `speaker_swap 83.3%`). Also sealed **`untouched_v2`** (`30` scenes / `345` paras) for final Phase 2 evaluation.
  - **Phase 2 Matched-Budget 5-Arm Verifiable Capability Transfer Experiment & Sealed `untouched_v2` Verdict (Lesson #49):** Trained 4 matched-budget QLoRA arms (`1,200` examples / `75` steps each from `MP k=4 full`, `0` overlap across all eval suites) comparing `Replay Control` (`Arm 0`), `Pillar 1 Korean Comprehension` (`Arm A`), `Pillar 2 Counterbalanced Verification` (`Arm B`), and **`Both Pillars + Replay` (`Arm C`)**. Pillar 2 restored error-worded recall (`28.0% → 60.0%`, `+8/-0`, `p = 0.0078` McNemar) and doubled self-error `2/2` detection (`13.6% → 31.8%`), while `Arm C` hit a new 12B high on human Suite A (`83.3%`), lifted `kinship` `+9.5 pp` & `idiom` `+4.9 pp`, and unanimously won dev selection (`dev_untouched_v1`: #1 Neon MQM `94.20`, beating `Arm A` & `Arm 0` under both Helium and Neon with `0` flips). Unsealing **`untouched_v2` (`30` fresh native Korean scenes / `345` paras)** ONCE in single-pass non-thinking BF16 confirmed genuine cross-task transfer: **`Arm C` cut verified semantic errors `-16.1%` (`62 → 52`, halving omissions `6 → 3` and cutting hallucinations `3 → 1`), lifted blind Neon MQM `92.29 → 93.27 (+0.98)`, won blind Neon Semantic Fidelity `68.3%` (`18W–7L`, `p = 0.0433`), and won Overall under BOTH independent judges (`66.7%` Helium / `61.7%` Neon, `0` flips)** — while `Arm 0` cleanly isolated a Stage-1 SFT replay fluency tax (`12–18%` Fluency vs `MP k=4`) pointing straight to on-policy self-replay / post-`Arm C` DPO fluency polish next.
- **`Gemma-4-E4B-it` Stage 3 DPO R2 (`63.30` avg, `+3.35` vs `E4B Base`, `+1.22` vs R1, `63.5%` avg win rate, 8 GB GPU class):**
  - **Completely eliminated the E4B Webnovel Stress regression (`58.37 -> 63.90`, `+5.53` vs R1, `+4.32` vs Base)** with `0` hard leaks (`Static 98.61`), `chrF++ 57.06`, and `Voice 3.03 -> 3.63`.
  - **Beats `E4B Base` >55% head-to-head on all 5 suites** (`65.5%` Drama, `64.4%` Literary `62.04`, `55.3%` Idiom `58.79`, `55.0%` Stress `63.90`, and `77.4%` Continuity `65.92`, `Flu 3.78`), while beating `Gemma-4-12B-it` Base on **AIHub Drama** (`65.86` vs `65.28`) and **Continuity** (`65.92` vs `63.52`).

---

## Training & Alignment Pipeline

```mermaid
flowchart LR
    A["Open Native-KO Corpora<br/>(6 public HF datasets)"] --> B["Teacher Distillation<br/>(Rolling-tail chunks)"]
    B --> C["Two-Layer Filter<br/>L1 Hard Gates + L2 Rubric<br/>($0 offline score cache)"]
    C --> D["Stage 1: General QLoRA SFT<br/>(15.1k / 12.5k balanced, r=32)"]
    D --> E["Stage 2: Domain SFT<br/>(64% Fantasy + 36% General Replay)"]
    E --> F["Stage 3: Pure On-Policy DPO<br/>(K=8 rollouts -> L1+L2 pairs)"]
    F --> G["5-Suite OOD Evaluation<br/>(438 segments)"]
```

### Key Engineering Highlights
- **Gemma 4 QLoRA on 24 GB L4 without OOM:**
  - **Frozen `bf16` embedding preservation** (`scripts/colab_model_utils.py:_prepare_kbit_model_for_training`): avoids `peft.prepare_model_for_kbit_training`'s blind `fp32` upcast of Gemma 4's `~7 GB` per-layer embedding tables (`-7 GB` VRAM).
  - **Active-token-only 262k-vocab `lm_head` loss** (`_compute_masked_causal_lm_loss` for SFT; completion-slice `_sequence_logprob` for DPO, both with `final_logit_softcapping`): skips projecting the `~74%` masked `-100` prompt tokens (`0.00e+00` loss diff, `4x` logits VRAM reduction, peak `12–16 GB` at `sl=2560`).
  - **Text-decoder-only multimodal LoRA targeting** (`_resolve_lora_target_modules`): targets only `language_model` attention/MLP projections on multimodal Gemma 4 backbones, excluding vision/audio towers.
  - **Adaptive GPU inference (`_choose_inference_plan` & `_load_inference_model`):** automatically selects `bf16`/`fp16` + `merge_and_unload()` with VRAM-aware length-sorted multi-prompt batching (and automatic OOM halving backoff) on 40–96 GB GPUs (`A100`/`H100`/`G4`), while falling back cleanly to 4-bit NF4 on 16–24 GB GPUs (`T4`/`L4`).
- **Two-Layer Evaluation & RL Reward Environment (`webnovel_tl.rl_env`):**
  - **Layer 1 (Pure-stdlib deterministic hard gates):** alignment/paragraph count, active glossary adherence, Hanja parenthetical leaks, untranslated CJK, romanized/literal SFX, unbalanced quotes, length ratio outliers, pronoun gender mismatches, elder honorific downgrades, unexpected 1st-person shifts, repetition loops, MATTR lexical diversity, and narration tense drift.
  - **Layer 2 (Calibrated Decision API rubric + position-debiased A/B pairwise):** `continuity`, `standard`, and `general_prose` rubrics with deterministic SHA-256 sidecar score caching (`--scores-jsonl`, metadata/scores only — never stores passage text) for `$0` offline re-thresholding.
  - **Iterative On-Policy & Token-Weighted Preference Tuning (`--exclude-prompts-jsonl`, `--reject-strategy near_miss`, `--edit-span-weight`, `--loss-type cpo`):** Supports zero-overlap multi-round prompt banks, ALMA-R hard near-miss pair mining, surgical minimal-edit span extraction (`webnovel_tl.minimal_edits`), token-level preference weighting (`--edit-span-weight` / `--token-weight-norm`), and both precomputed-ref DPO+NLL and reference-free CPO losses.
- **Explicit Typed IR & Invariant Verifiers:** Every pipeline stage communicates strictly via verified UTF-8 JSONL records (`ComparisonDocument`, `SFTExample`, `PreferencePair`, `MinimalEditRecord`) with strict eval-leakage assertions.

---

## Repository Layout

- `src/webnovel_tl/` — Core library:
  - `ir.py` — Typed `ComparisonDocument` IR, invariant verifier, JSONL I/O
  - `extract.py` & `ingest.py` — Pure-stdlib `.epub`/`.html`/`.md`/`.txt` extraction and paragraph packing
  - `translate.py` — Chunked rolling-tail & active-glossary translator + OpenAI-compatible client
  - `bench.py` & `readability.py` — Pure-stdlib chrF++, failure detectors, and Layer 1 readability diagnostics
  - `judge.py`, `rl_env.py`, `minimal_edits.py`, `diagnostics.py`, `mqm.py`, `aux_tasks.py` & `contrastive_eval.py` — Layer 2 calibrated rubrics, pairwise A/B evaluator, hard gates, DPO pair selection, surgical minimal-edit IR + char-span alignment, exact Best-of-N / MBR / objective-interference / blind cross-judge diagnostics, source-grounded MQM error-span auditing & judge calibration, deterministic `0/1` verifiable Korean comprehension & polarity-counterbalanced contradiction tasks, and 4-variant minimal-pair contrastive consistency evaluation
  - `dataset.py` — Quality-filtered SFT builder, deduplication, and leakage verifier
  - `cli.py` — Thin CLI driver (`extract`, `pack`, `verify`, `report`, `translate`, `bench`, `build-sft`)
- `scripts/` — Training, distillation, filtering, DPO rollout/scoring, Suite A/B evaluation, and Colab L4/T4 evaluation drivers
- `benchmarks/` — Original synthetic Korean webnovel test suites (`24–48` segments) and historical baseline reports
- `data/README.md` — Training corpus breakdown, filtering thresholds, and synthetic JSONL schema examples
- `EXPERIMENTS.md` — Detailed chronological research log (Lessons #1–#49)
- `tests/` — Unit and integration test suite (`413` tests)

---

## Quickstart

Requires Python 3.11+:

```bash
pip install -e .[dev]

# Run the unit test suite
python -m pytest -q

# Verify the bundled 4-segment synthetic Korean demo
python -m webnovel_tl verify examples/synthetic_ko_demo.jsonl

# Render a Markdown comparison report
python -m webnovel_tl report examples/synthetic_ko_demo.jsonl -o report.md

# Run deterministic benchmarks on the 24-segment synthetic Korean webnovel stress suite
python -m webnovel_tl bench benchmarks/ko_webnovel_stress.jsonl --tracks mtl,human

# Build verified SFT JSONL from the synthetic seed with strict eval-leakage verification
python -m webnovel_tl build-sft benchmarks/ko_webnovel_train_seed.jsonl \
  --eval-holdout benchmarks/ko_webnovel_stress.jsonl \
  -o data/sft_seed.jsonl

# Translate a JSONL or raw .txt file via any OpenAI-compatible server (Ollama, LM Studio, vLLM)
python -m webnovel_tl translate benchmarks/ko_webnovel_stress.jsonl \
  -o data/stress_candidate.jsonl \
  --base-url http://localhost:11434/v1 \
  --model your-local-model
```

See [`EXPERIMENTS.md`](EXPERIMENTS.md) for the full experimental log and [`data/README.md`](data/README.md) for dataset construction recipes and training format snippets.
