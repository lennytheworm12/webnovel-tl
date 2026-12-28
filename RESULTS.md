# RESULTS.md — Verified Benchmarks & Significant Findings

This document is the single authoritative ledger of **verified benchmark scoreboards, controlled ablations, and significant empirical findings** for `webnovel-tl`. Detailed chronological run logs for Lessons #1–#49 are preserved in [`docs/archive/EXPERIMENTS_LOG_L1_L49.md`](docs/archive/EXPERIMENTS_LOG_L1_L49.md), and raw historical Qwen3/OOD reports remain under [`benchmarks/results/`](benchmarks/results/).

---

## 1. 5-Suite OOD Development Scoreboard (`gemini-decision-2`, 438 Segments)

All local models evaluated in single-pass non-thinking mode (`0` alignment warnings, `0` hard leaks, `0` Romanized SFX; precision & repetition-penalty scope labeled explicitly per row) across: **AIHub Drama** (`100`), **WMT24++ Literary** (`206`), **OOD Idiom** (`60`: `53` unseen + `7` seen), **Webnovel Stress** (`24`, 20-term glossary), and **Continuity** (`48`, 21-term glossary).

| Model *(Precision / Decoding)* | AIHub Drama | WMT24++ Literary | OOD Idiom | Webnovel Stress | Continuity | Macro Avg | Seg-Wtd |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Gemma-4-E4B-it` Base *(NF4, `rp=1.08 all`)* | 61.76 | 59.23 | 61.18 | 59.58 | 57.99 | 59.95 | 59.96 |
| `Gemma-4-E4B-it` Stage 1 General *(NF4, 15.1k)* | 65.10 | 61.02 | 58.03 | 55.21 | 63.60 | 60.59 | 61.51 |
| `Gemma-4-E4B-it` Stage 2 Fantasy *(NF4, +3.2k)* | 67.74 | 60.17 | 57.43 | 58.14 | 66.22 | 61.94 | 62.07 |
| `Gemma-4-E4B-it` Stage 3 DPO R1 *(NF4, 233p)* | 67.66 | 60.40 | 57.47 | 58.37 | 66.53 | 62.09 | 62.22 |
| **`Gemma-4-E4B-it` Stage 3 DPO R2** *(BF16, 223p)* | **65.86** | **62.04** | **58.79** | **63.90** | **65.92** | **63.30** | **62.99** |
| `Gemma-4-12B-it` Base *(NF4, zero-shot)* | 65.28 | 68.84 | 60.54 | 67.14 | 63.52 | 65.06 | 66.21 |
| `Gemma-4-12B-it` Stage 1 General *(NF4, 12.5k)* | 67.27 | 65.89 | 63.09 | 76.23 | 67.72 | 68.04 | 66.59 |
| `Gemma-4-12B-it` Stage 2 Fantasy *(NF4, +3.2k)* | 70.00 | 70.29 | 62.17 | 73.53 | 65.66 | 68.33 | 68.78 |
| `Gemma-4-12B-it` Stage 3 DPO R1 *(NF4 / BF16 `all`)* | 71.29 / 73.59 | 72.29 / 72.97 | 66.41 / 68.18 | 77.93 / 81.53 | 70.04 / 70.04 | 71.59 / 73.26 | 71.32 / 72.60 |
| `Gemma-4-12B-it` Stage 3 DPO R2 *(NF4 / BF16 `all`)* | 72.37 / 72.78 | 72.39 / 71.62 | 66.84 / 68.13 | 79.06 / 79.38 | 69.05 / 72.97 | 71.94 / 72.98 | 71.62 / 71.98 |
| `Gemma-4-12B-it` Stage 3 DPO R2 *(BF16, `rp=1.08 gen`)* | 73.96 | **74.10** | 68.75 | 77.21 | 71.95 | 73.19 | **73.27** |
| `Gemma-4-12B-it` Multi-Pair `k=4` *(BF16, `rp=1.08 all`)* | 74.78 | 73.13 | 68.56 | 77.84 | **73.54** | 73.57 | 73.18 |
| **`Gemma-4-12B-it` Multi-Pair `k=4`** *(BF16, `rp=1.08 gen`)* | **75.68** | 72.13 *(72.71\*)* | **69.20** | **80.95** | 71.76 *(71.04\*)* | **73.94** *(73.92\*)* | 72.98 *(73.18\*)* |
| `Gemma-4-12B-it` R4 Ctrl FullRewrite *(BF16 `gen`, 232p)* | 70.62 | 72.73 | 67.76 | 74.58 | 70.07 | 71.15 | 71.38 |
| `Gemma-4-12B-it` R4 MinEdit `w=1.0` *(BF16 `gen`, 232p)* | 73.34 | 72.92 | 66.57 | 77.50 | 72.00 | 72.47 | 72.30 |
| `Gemma-4-12B-it` R5 MinEdit `w=2.0` *(BF16 `gen`, 232p)* | 74.57 | 72.75 | 68.60 | 79.21 | 72.44 | 73.51 | 72.92 |
| `Gemma-4-12B-it` SVD Merge `75% MP k=4 + 25% R5` *(BF16 `gen`)* | 72.48 | 72.31 | **69.56** | 78.93 | 71.12 | 72.88 | 72.20 |
| `Gemma-4-12B-it` R5-v2 `w=4.0, nll=0.05` *(BF16 `gen`)* | 71.00 | 72.86 | 68.52 | 78.86 | 72.01 | 72.65 | 72.08 |
| `Gemini 4 Hydrogen` *(frontier reference)* | 73.10 | 75.10 | 63.45 | 80.14 | 76.78 | 73.71 | 73.51 |
| `Gemini 4 Helium (low)` *(frontier reference)* | 75.52 | 76.10 | 66.36 | 78.02 | 75.64 | 74.33 | 74.69 |
| `Gemini 4 Neon` *(frontier reference)* | 75.61 | 77.00 | 74.55 | 81.56 | 77.30 | 77.20 | 76.63 |

*\*With deterministic Layer 1 surgical guards (`--repair-on-issues --isolate-boundary-swaps`), touching `3 / 254` Literary + Continuity lines (`0` false positives; Literary `No-Omit 65.6% -> 68.8%`; Continuity `21/21` glossary).*

- **Direct `decision-2` H2H (`MP k=4 full` + guards vs Frontier):** Beats `Hydrogen` (`53.4%` Macro / `55.9%` Seg-Wtd) and `Helium (low)` (`52.7%` Macro / `53.4%` Seg-Wtd), while trailing `Neon` (`49.3%` Macro / `53.6%` Seg-Wtd). **Important caveat:** Stage 5.5 (`§3`) proved `decision-2` favors fluency over subtle semantic defects; independent blind audits (`§3–§5`) govern fidelity claims.

---

## 2. Roadmap #1–#5 Controlled Ablations Summary

- **Precision & Decoding (Lesson #39):** Matched-precision re-eval revealed a `+1.67` `NF4 -> BF16` jump on R1 (`71.59 -> 73.26`) and `-1.04` drop on R2 (`72.98 -> 71.94`). Excluding prompt tokens via `--rep-penalty-scope generated` (`1.08`) lifted R2 Literary `+2.48` (`71.62 -> 74.10`) and `No-Omit +7.5 pp` (`65.1% -> 72.6%`) with `0` loops.
- **Multi-Pair Preference Mining (Lesson #40):** Mining `k=4` diverse pairs (`677` pairs, reciprocal `1/m_i` prompt weighting) from the *same* `K=8` R2 rollouts (`$0` new data) beat single-pair R2 even at matched FLOPs (`58` steps / `75k` tok -> `73.49` Macro / `56.6%` Seg win) and swept all `5/5` suites at full budget (`73.57` Macro / `57.6%` Seg win).
- **Off-Policy Scaling & DPO vs CPO (Lesson #41):** On `500` identical Neon-vs-R2 pairs, precomputed-ref `DPO+NLL` (`70.95`) beat reference-free `CPO` (`67.74`) by **`+3.21` Macro** (`8/8` dev domains) at identical VRAM and speed. Off-policy full rewrites lifted Literary `No-Omit +11.1 pp` (`76.2%`) and scaled monotonically on **53 completely unseen idioms** (`66.36 -> 67.33 -> 67.97 -> 68.93`, proving zero memorization), yet eroded Drama/Stress via style drift (`71.23–71.69` Macro).
- **Minimal-Edit Pairs & Token Weighting (Lessons #43–#44):** On `232` matched error prompts (`10.0%` mean chars changed vs `54.3%` for full rewrites; blind draft reward `59.07 -> 79.01`), `FullRewrite -> MinEdit w=1.0 -> w=2.0 -> w=4.0 (nll=0.05)` traced a clean inverted-U: **`71.15 -> 72.47 -> 73.51 -> 72.65` Macro** (`71.38 -> 72.30 -> 72.92 -> 72.08` Seg-Wtd). **`w=2.0, nll=0.20`** eliminated `85%` of off-policy drift while beating `MP k=4` on `No-Omit`/Completeness across all `5/5` suites (`Literary No-Omit +6.9 pp` to `72.5%`). Exact SVD merging (`75% MP k=4 + 25% R5 w=2`, `mean_rel_svd_err = 0.0048%`) set highs on Disjoint Dev (`72.65`, `96.7%` hard gates) and OOD Idiom (`69.56`), landing at `72.88` Macro overall.

---

## 3. Stage 5.5 Independent Cross-Judge & Oracle Best-of-16 Audit (Lesson #45)

Evaluated across `53` chunks (`38` OOD + `15` newly frozen `dev_untouched_v1` scenes / `174` paras, `0` overlap across `499` prior files) in merged `BF16`, audited independently by a generative bilingual editor (`gemini-4-helium`, position-swapped blind A/B):

| Pairwise Comparison (`gemini-4-helium`, Blind Position-Swapped) | `n` | Overall Win% `[95% CI]` | W / L / Flip | **Fidelity Win%** | **Fluency Win%** |
| --- | ---: | ---: | :---: | ---: | ---: |
| **`MP k=4 Greedy` vs `Base 12B Greedy`** *(Lit+Cont+Unt)* | 37 | **`66.2%`** `[51.4, 81.1]` | `23 / 11 / 3` | 45.9% | **`89.2%`** |
| **`MP k=4 Greedy` vs `Base 12B Greedy`** *(`dev_untouched_v1`)* | 15 | **`70.0%`** `[46.7, 90.0]` | `10 / 4 / 1` | 51.7% | **`93.3%`** |
| `MP k=4 Best-of-16` vs `MP k=4 Greedy` *(Lit+Cont+Unt)* | 37 | **54.1%** `[40.5, 66.2]` | `14 / 11 / 12` | 51.4% | 58.1% |
| `MP k=4 Gated-MBR` vs `MP k=4 Greedy` *(Lit+Cont+Unt)* | 37 | **37.8%** `[23.0, 52.7]` | `12 / 21 / 4` | 37.2% | 43.2% |
| `Base 12B Think-ON (512)` vs `Base 12B Greedy` | 37 | **56.8%** `[41.2, 70.9]` | `19 / 13 / 5` | 41.2% | **68.9%** |
| `MP k=4 Think-ON (512)` vs `MP k=4 Greedy` | 37 | **45.9%** `[31.1, 60.8]` | `14 / 17 / 6` | 45.3% | 49.3% |
| `MP k=4 Greedy` vs **`Gemini 4 Neon`** *(`dev_untouched_v1`)* | 15 | **10.0%** `[0.0, 26.7]` | `1 / 13 / 1` | 10.0% | 20.0% |
| `MP k=4 Best-of-16` vs **`Gemini 4 Neon`** *(`dev_untouched_v1`)* | 15 | **10.0%** `[0.0, 26.7]` | `1 / 13 / 1` | 6.7% | 25.0% |

- **Key Diagnostic Verdict:** Although `decision-2` Best-of-16 jumped `+6.42` overall (`+4.29` on `dev_untouched_v1`), `helium` showed `~85%` of that gain was winner's-curse judge overfitting (`54.1%` vs Greedy, `10.0%` vs Neon). Meanwhile, `MP k=4`'s real gain over Base (`70.0%`) was overwhelmingly **Fluency (`93.3%`)** while **Fidelity stayed flat (`51.7%`)** — directly motivating Option 3.

---

## 4. Option 3 Phase 1 & 1.5 — Independent Evaluation & Diagnostic Audit (Lessons #46–#48)

### 4.1 Judge Calibration (`40` Surgical Fluent Corruptions + `5` Null Controls)
- `gemini-decision-2`, `Helium MQM`, and `Neon MQM` all achieved **`97.5%` (`39/40`) detection** (`0%` miss); `MQM` added **`97.5%–100.0%` verbatim-grounded paragraph localization** (`0` ungrounded spans dropped; `0.0` null-control delta).
- On frozen `dev_untouched_v1` (`15` scenes / `174` paras, blind `Agy Pro` MQM, `0/543` ungrounded dropped): `Base 12B = 81.07 (10C/52M/77m)` -> `MP k=4 = 84.65 (10C/39M/55m)` vs `Helium 95.42 (0/6/62)`, `Neon 95.91 (0/5/55)`, `Hydrogen 96.41 (1/4/41)`.

### 4.2 Polarity-Counterbalanced Bilingual Verification (`n=50` Pairs), Human Suite A (`600` Items), & Contrastive Suite B (`500` Quads / `2,000` Probes)

| Model | Verif `2/2` Acc | Err Recall (F / E) | **Self-Err `2/2`** | **Suite A (`600` Human)** | HAERAE Read / Rare | **Suite B `4/4`** | Kinship | Context | Idiom |
| --- | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: |
| `Gemma-4-12B Base` | **62.0%** | 48.0% / **60.0%** | **36.4%** | 81.7% | 76.0% / 76.0% | 85.6% | 52.4% | 61.0% | 75.6% |
| `Stage 1 General SFT` | 58.0% | 36.0% / 36.0% | 27.3% | 81.2% | 76.0% / 74.0% | **87.0%** | 47.6% | 63.4% | **90.2%** |
| `Stage 2 Fantasy SFT` | 50.0% | 28.0% / 40.0% | 18.2% | 82.5% | 75.3% / 78.0% | 86.2% | — | — | — |
| `MP k=4 full` | **48.0%** | **24.0% / 28.0%** | **13.6%** | 82.2% | 76.0% / 76.0% | 86.6% | **47.6%** | **65.9%** | **78.0%** |
| `R5 MinEdit w=2.0` | 48.0% | 24.0% / 28.0% | 13.6% | 82.2% | 77.3% / 74.0% | 86.4% | — | — | — |
| `Flash-Lite` *(Ref)* | — | — | — | 91.2% | 90.7% / 89.3% | 77.0% | 59.5% | 51.2% | 82.9% |
| `Gemini Hydrogen (Low)` *(Ref)* | — | — | — | 94.5% | 94.7% / 92.0% | 98.6% | 100.0% | 95.1% | 100.0% |
| `Gemini Helium (Low)` *(Ref)* | — | — | — | 95.5% | 96.7% / 93.3% | **99.4%** | 100.0% | 97.6% | 97.6% |
| `Gemini Neon (Low)` *(Ref)* | — | — | — | **98.0%** | 98.0% / 97.3% | — | — | — | — |

- **Unified Diagnosis Across Lessons #46–#48:**
  1. **Zero forgetting on pure Korean comprehension** (`Suite A`: `81.7% -> 82.2%`) and **comparative A/B discrimination** (`Suite B`: `85.6% -> 86.6%`, `p = 0.405`, beating `Flash-Lite 77.0%`).
  2. **YES-bias definitively ruled out — single-candidate error rejection collapsed across post-training:** Even under error-worded framing (*"Does this contain a semantic error?"*), `Base 12B` caught `60.0%` vs `MP k=4`'s `28.0%` (`8` lost vs `0` gained, `p = 0.0078` McNemar); `2/2` acc fell `62% -> 48%` (`p = 0.039`) and `Self-Err 2/2` fell `36.4% -> 13.6%`.
  3. **Four sharp 12B blind spots vs Frontier:** `kinship_substitution` (`47.6%` vs `100%`), `context_substitution` (`65.9%` vs `95–98%`), `idiom_literalization` (`78.0%`, regressed `-12.2 pp` from Stage 1's `90.2%`), and `HAERAE Reading/Rare Words` (`76%` vs `95–98%`).

---

## 5. Option 3 Phase 2 — Matched-Budget 5-Arm Factorial & Sealed `untouched_v2` Verdict (Lesson #49)

**Setup (`A100-40GB`, `122.3m`, `19.18 CU`, `0` errors, `0` skipped truncated examples at `--max-seq-len 2560`, `0` overlap across all eval suites):** Trained 4 matched-budget arms (`1,200` examples / `75` steps each from `MP k=4 full`, `r=32, alpha=64, lr=2e-5, epochs=1.0`, homogeneous random batching without `--group-by-length`) and evaluated all arms in identical single-pass non-thinking merged `BF16`.

### 5.1 Capability Acquisition (`Aux 700` + `Suite B`, Merged `BF16`)

| Model | Bilingual Verif `2/2` | Err Recall (F / E) | **Self-Err `2/2`** | **Suite A (`600` Human)** | HAERAE Read | **Suite B `4/4`** | Kinship | Idiom | EN-Bias |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `MP k=4 full` (Init) | 48.0% | 24.0% / 28.0% | 13.6% | 82.2% | 76.0% | 86.6% | 47.6% | 78.0% | 4.0% |
| `Arm 0: Replay Ctrl` *(1,200 Stage-1 replay)* | 56.0% | 24.0% / 44.0% | 13.6% | 83.2% | 78.0% | 86.2% | 47.6% | 82.9% | 3.6% |
| `Arm A: P1 Comp+Rep` *(960 P1 + 240 rep)* | 48.0% | 28.0% / 56.0% | 18.2% | 82.0% | 75.3% | 84.8% | **57.1%** | 73.2% | 3.4% |
| **`Arm B: P2 Verif+Rep`** *(960 P2 + 240 rep)* | 54.0% | **40.0% / 56.0%** (`p=0.016`) | **31.8% (+18.2)** | 82.8% | **80.0% (+4.0)** | **87.2% (HIGH)** | **57.1% (+9.5)** | **82.9% (+4.9)** | **2.8% (LOW)** |
| **`Arm C: Both+Rep`** *(480 P1 + 480 P2 + 240 rep)* | 50.0% | **40.0% / 60.0%** (`p=0.008`) | **31.8% (+18.2)** | **83.3% (HIGH)** | 78.7% | 86.6% | **57.1% (+9.5)** | **82.9% (+4.9)** | 3.0% |

### 5.2 Dev Transfer & Unanimous Winner Selection on `dev_untouched_v1` (`15` Scenes / `174` Paras)

| System *(All 4 Arms `174/174` Aligned, `0` Warnings/CJK/Loops)* | **Neon Blind MQM** (`0` dropped) | Crit / Maj / Min | `1930s` Novel MQM | **Helium A/B Fid vs `MP k=4`** | **Helium A/B Flu vs `MP k=4`** | **Helium A/B Overall** (`0` flips) |
| --- | ---: | :---: | ---: | ---: | ---: | ---: |
| `MP k=4 full` (Init) | 92.42 | 6 / 21 / 12 | 86.94 | — | — | — |
| `Arm 0: Replay Ctrl` | 93.92 (+1.51) | 4 / 18 / 14 | 90.42 (+3.48) | 53.3% (8W/16T/6L) | 13.3% (4W/26L) | 26.7% (4W–11L) |
| `Arm A: P1 Comp+Rep` | 93.52 (+1.11) | 4 / 21 / 12 | 89.72 (+2.78) | **60.0% (18W/0T/12L)** | 13.3% (4W/26L) | **53.3% (7W–6L)** |
| `Arm B: P2 Verif+Rep` | 93.27 (+0.85) | 6 / 17 / 9 | **91.25 (+4.31)** | 33.3% (4W/12T/14L) | 13.3% (4W/26L) | 13.3% (2W–13L) |
| **`Arm C: Both+Rep`** | **94.20 (+1.78)** | **4 / 17 / 12** | **91.11 (+4.17)** | 50.0% (12W/6T/12L) | 10.0% (2W/26L) | 40.0% (6W–9L) |

- **Direct Blind Dev Tiebreakers (`0` flips across `120` pairs):** `Arm C` unanimously beat both `Arm A` (`Helium 66.7% [10W–5L]`; `Neon 53.3% [8W–7L], 60.0% Fid`) and `Arm 0` (`Helium 60.0% [9W–6L]`; `Neon 53.3% [8W–7L]`) -> **`Arm C: Both+Rep` locked in before unsealing `untouched_v2`.**

### 5.3 Final Strictly Sealed `untouched_v2` Verdict (`30` Brand-New Korean Scenes / `345` Paras, Unsealed Once)

| System *(Merged `BF16`, Single-Pass Greedy, `0/200` Ungrounded Spans)* | **Blind Neon MQM** | Crit / Maj / Min | Semantic Errors *(excl. fluency)* | `1930s` / `Dialogue` / `TED` | Warnings / CJK / Rep |
| --- | ---: | :---: | ---: | :---: | :---: |
| `Gemma-4-12B Base` | 90.27 (-2.02) | 21 / 39 / 21 | 73 (`41` mis, `8` omit, `17` pron) | 80.14 / 97.12 / 96.89 | 1 / 0 / 0 |
| `MP k=4 full` *(Prior Champion)* | 92.29 *(base)* | 16 / 33 / 14 | 62 (`40` mis, `6` omit, `3` hall, `8` pron) | 84.03 / 99.23 / 96.01 | 1 / 0 / 0 |
| **`Arm C: Both+Rep` *(Dev Winner)*** | **93.27 (+0.98)** | **14 / 30 / 12** | **52 (`-16.1%`! `35` mis, `3` omit, `1` hall, `7` pron)** | **84.10 / 99.14 / 99.69** | **0 / 0 / 0** |

| Independent Blind Judge (`Arm C` vs `MP k=4`, `60` Swapped Pairs / `30` Scenes, `0` Flips) | **Semantic Fidelity** | **Literary Fluency** | **Overall Winner** |
| --- | --- | --- | --- |
| **`Gemini Neon (Low)`** | **`68.3%`** (`36W/10T/14L`; strict `18W–7L`, **`p = 0.0433`**) | `11.7%` (`3W–26L`) | **`61.7%`** (`18W–11L` strict) |
| **`Gemini Helium (Low)`** | **`65.0%`** (`38W/2T/20L`; strict `19W–10L`) | `18.3%` (`4W–23L`) | **`66.7%`** (`20W–10L` strict, `p = 0.0987`) |

---

## 5.4 Option 3 Phase 2.5 — Strict Pareto Win via Exact SVD Subspace Merge & Self-Replay Ablation (Sealed `untouched_v3`, `71.5m` on 80 GB A100, `16.18 CU`, `0` Errors)

**Goal:** Eliminate Phase 2's Stage-1 SFT fluency tax (`11.7%–18.3%` Fluency vs `MP k=4 full`) without giving up `Arm C`'s semantic fidelity gain. Tested two remedies side-by-side:
1. **Zero-training Exact SVD LoRA Merges (`MP k=4 <-> Arm C`, `α ∈ {0.25, 0.50}`, `mean_rel_svd_err = 0.0018–0.0023`):** Blends `MP k=4`'s DPO fluency subspace with `Arm C`'s verifiable-capability subspace (`scripts/merge_lora_adapters.py`).
2. **On-Policy Self-Replay (`armC_selfreplay_lr2e5` & `lr1e5`):** Replaces *only* the `240` Stage-1 SFT replay chunks in `Arm C` with `240` domain-balanced, gate-passing, high-fluency `MP k=4 full` self-generated translations (`50` each `ko_1930_novel`, `multisession_dialogue`, `aihub_drama`, `kiss_idiom`; `40` `idiom_prose`; `0` overlap across all `8` eval suites; `0` skipped truncated examples at `--max-seq-len 2560`).

### 5.4.1 Capability Acquisition & Blind `dev_untouched_v1` Pareto Frontier (`0` Unparsed Across `10,800` Probes; `0` Flips Across `240` A/B Pairs)

| Arm *(Merged `BF16`, Single-Pass Greedy)* | Err(E) (`p` vs MP) | Self-Err `2/2` | Cln `2/2` | **Suite A (`600`)** | **Suite B `4/4`** | **Dev `v1` Neon MQM** (`SemErr`) | **Dev `v1` Helium Fid / Flu / Ovr** | **Dev `v1` Neon Fid / Flu / Ovr** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `MP k=4 full` *(Init)* | 28.0% *(base)* | 13.6% | 72.0% | 82.2% | 86.6% | 96.17 *(28)* | — | — |
| `Arm C` *(Stage-1 rep)* | 60.0% (`0.0078`) | 31.8% | 60.0% | 83.3% | 86.6% | 96.83 *(24)* | 50.0% / 10.0% / 40.0% | *(v2: 68.3% / 11.7% / 61.7%)* |
| `SVD a025` *(75/25)* | 40.0% (`0.3750`) | 18.2% | **84.0%** | 83.3% | 86.2% | 96.00 *(29)* | 60.0% / 30.0% / 60.0% | 50.0% / 30.0% / 50.0% |
| **`SVD a050` *(50/50, Dev Winner)*** | **56.0% (`0.0156`)** | 18.2% | **80.0%** | **83.7%** | **86.8% (HIGH)** | **96.89 *(23, #1)*** | **60.0%** / 36.7% / 46.7% | **86.7% (`13W–2L`)** / 20.0% / **86.7%** |
| **`SelfRep lr=2e-5`** | **64.0% (`0.0039`, HIGH)** | **40.9% (3×!)** | 60.0% | **84.0% (HIGH)** | 86.2% | 96.37 *(26)* | 50.0% / **43.3%** / 53.3% | 43.3% / 36.7% / 40.0% |
| **`SelfRep lr=1e-5`** | 60.0% (`0.0078`) | 27.3% | 64.0% | 83.8% | 86.2% | 96.55 *(26)* | 36.7% / **53.3% (BEATS MP)** | 33.3% / **56.7% (BEATS MP)** |

- **Replay confound definitively confirmed:** Swapping Stage-1 SFT replay -> `MP k=4` self-replay vaulted Fluency from `10.0%` (`Arm C`) up to `43.3%` (`SelfRep lr=2e-5`) and **`53.3%` Helium / `56.7%` Neon** (`SelfRep lr=1e-5`, outright beating `MP k=4` on Fluency under both judges!), while pushing `SelfRep lr=2e-5` to all-time 12B capability highs (`Suite A 84.0%`, `HAERAE Reading 80.0%`, `Rare Words 80.0%`, `Err(E) 64.0%`, `Self-Err 40.9%`). However, replaying `MP k=4`'s own outputs anchored translation fidelity slightly closer to `MP k=4`, whereas **`SVD a050` (`50% MP k=4 + 50% Arm C`)** dominated `dev_untouched_v1` (#1 MQM `96.89`, fewest semantic errors `23`, #1 Neon Fidelity & Overall `86.7%` `13W–2L`, #1 Suite B `86.8%`).

### 5.4.2 Final Strictly Sealed `untouched_v3` Verdict (`30` Brand-New Korean Scenes / `322` Paras, Unsealed Once After Dev Lock-In)

*Zero overlap verified across `579` prior files / `83,500` paragraphs (`sha256: 0812c0ab...`). All 3 systems achieved `322/322` alignment, `0` warnings, `0` CJK leaks, `0` repetition loops; `0 / 198` ungrounded MQM spans dropped; `0 / 120` position flips across both blind A/B judges.*

| System *(Sealed `untouched_v3`, 30 Scenes / 322 Paras)* | **Blind Neon MQM** | Crit / Maj / Min | **Semantic Errors** *(excl. fluency)* | `1930s` / `Dialogue` / `TED` MQM | Flu Awk |
| --- | ---: | :---: | ---: | :---: | ---: |
| `MP k=4 full` *(Prior Fluency Champion)* | 94.91 *(base)* | 1 / 45 / 23 | 65 (`42` mis, `15` pron, `6` idiom, `2` omit) | 90.00 / 98.40 / 97.90 | 4 |
| `Arm C: Both+Rep` *(Phase 2 Fidelity Champion)* | 94.70 (-0.21) | 2 / 43 / 23 | 62 (`36` mis, `18` pron, `7` idiom, `1` hall) | 89.92 / 98.67 / 96.89 | 6 |
| **`SVD a050` (`50% MP k=4 + 50% Arm C`)** | **95.35 (+0.44)** | **1 / 41 / 19** | **56 (`-13.8%` vs MP! `34` mis, `14` pron, `7` idiom, `1` omit, `0` hall)** | **90.61 / 98.77 / 98.18 (BEATS BOTH 3/3!)** | 5 |

| Independent Blind Judge (`SVD a050` vs `MP k=4`, `60` Swapped Pairs / `30` Scenes, `0` Flips) | **Semantic Fidelity** | **Literary Fluency** | **Overall Winner** |
| --- | --- | --- | --- |
| **`Gemini Helium (Low)`** | **`78.3%`** (`44W/6T/10L`; strict `22W–5L`, **`p = 0.0015`**) | **`50.0%`** (`12W–12L`, **`p = 1.000`** parity!) | **`75.0%`** (`21W–6L`, **`p = 0.0059`**; wins 3/3 domains) |
| **`Gemini Neon (Low)`** | **`70.0%`** (`42W/0T/18L`; strict `21W–9L`, **`p = 0.0428`**) | **`48.3%`** (`10W–11L`, **`p = 1.000`** parity!) | **`70.0%`** (`21W–9L`, **`p = 0.0428`**) |

- **Verdict — Strict Single-Pass Pareto Champion Established (`SVD a050`):** `SVD a050` (`50% MP k=4 full + 50% Arm C`, zero extra inference compute) beats **both** parents across all `3/3` sealed `untouched_v3` domains in Neon MQM (`-13.8%` semantic errors vs `MP k=4`, `-9.7%` vs `Arm C`), wins **Semantic Fidelity** (`78.3% p=0.0015` Helium / `70.0% p=0.0428` Neon) and **Overall** (`75.0% p=0.0059` Helium / `70.0% p=0.0428` Neon) with **exact Literary Fluency parity (`50.0%` Helium / `48.3%` Neon, `p = 1.000`)**, and simultaneously beats `MP k=4` on `Suite A` (`+1.5 pp`), `Suite B` (`86.8%`), and counterbalanced error detection (`+28.0 pp Err(E)`, `p = 0.0156`).

---

## 6. Historical Qwen3 & Multi-Chapter Baselines (Reference Summary)

Full tables live in [`docs/archive/EXPERIMENTS_LOG_L1_L49.md`](docs/archive/EXPERIMENTS_LOG_L1_L49.md) and [`benchmarks/results/`](benchmarks/results/).

- **Public `ko_webnovel_stress_v1` (`24` segs) / `OPUS-100` (`50` segs) `chrF++` (4-bit NF4):** `Qwen3-4B Base` `45.33 / 30.76` -> `Qwen3-4B QLoRA v5` `47.90 / 30.99`; `Qwen3-8B Base` `50.06 / 29.75` -> `Qwen3-8B QLoRA v5` `49.53 / 32.33`; `Qwen3-14B Base` `51.28 / 31.62`; `Gemini 4 Hydrogen` `60.01 / 35.28`; `Gemini 4 Neon` `60.94 / 34.21`.
- **Multi-Chapter Continuity Stability (`5` chapters, `608` segs, aggregate only):** `mtl` `58.59 ± 1.59` (`47.8%` glossary) -> `Gemini 4 Hydrogen` `64.63 ± 1.00` (`100%` glossary) -> `Gemini 4 Neon` `65.33 ± 1.73` (`72.18` pooled `chrF++`, `100%` glossary, `0` warnings).

---

## 7. Distilled Project Findings (Carry Forward)

1. **Verifiable auxiliary post-training + exact SVD subspace merging yields a strict single-pass Pareto win (`Lessons #49–#50`):** Combining Korean comprehension + counterbalanced bilingual verification (`Arm C`) cut semantic errors `-16.1%` on sealed `untouched_v2`, and blending `50% MP k=4 + 50% Arm C` (`SVD a050`, `mean_rel_svd_err = 0.0023`) beat **both** parents across all `3/3` domains on sealed `untouched_v3` (`-13.8%` semantic errors vs `MP k=4`; `78.3%` Helium / `70.0%` Neon Fidelity; `75.0% p=0.0059` Helium / `70.0% p=0.0428` Neon Overall) with **exact Literary Fluency parity (`50.0%` / `48.3%`, `p = 1.000`)**.
2. **Replay source directly controls the fluency–fidelity axis (`Lessons #44, #49–#50`):** Replaying stale DPO pairs hurt dev (`-0.59`), Stage-1 SFT replay over DPO caused a uniform `82–88%` Fluency tax, and `MP k=4` self-replay (`SelfRep lr=1e-5`) fully restored/exceeded Fluency (`53.3%–56.7%`) and broke capability records (`Suite A 84.0%`, `Self-Err 40.9%`) while anchoring translation errors closer to `MP k=4`. Exact SVD merging cleanly separated and combined the best of both subspaces.
3. **Never optimize a single 1-token judge (`Lesson #45`):** `gemini-decision-2` catches gross errors (`97.5%`) yet suffers severe winner's curse when selecting among fluent same-policy rollouts. Always verify with source-grounded MQM + independent position-swapped Fidelity/Fluency A/B.
4. **Always match weight precision & isolate prompt repetition penalties (`Lesson #39`):** `BF16` vs `NF4` shifts 12B scores by `1.0–1.7` points; `--rep-penalty-scope generated` (`1.08`) prevents glossary/rolling-tail penalties from causing clause omissions.
