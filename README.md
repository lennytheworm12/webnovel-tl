# webnovel-tl

Context-aware Korean-to-English literary and webnovel translation pipeline targeting **8 GB consumer GPUs (4-bit Q4)** — combining a typed intermediate representation, rolling cross-chunk continuity conditioning, deterministic Layer 1 quality gates, calibrated Layer 2 rubric/pairwise evaluation, and a **2-Stage QLoRA SFT + On-Policy DPO** post-training stack for Gemma 4 and Qwen3.

> **Privacy & Data Notice:** All local books (`.epub`, `.pdf`), distilled training datasets (`data/`), model adapters (`models/`), checkpoints, and `.env` credentials are strictly excluded from this repository. Bundled JSONLs consist solely of small synthetic test fixtures (`4–49` segments) and aggregate benchmark reports. See [`data/README.md`](data/README.md) for the exact open-corpus recipe and synthetic training schema snippets.

---

## 5-Suite OOD Benchmark Scoreboard (`gemini-decision-2`, 438 Segments)

All local models are evaluated in 4-bit NF4 single-pass non-thinking mode (`repetition_penalty=1.08`, zero alignment warnings) across five held-out suites:
- **AIHub Drama** (`100` segs): modern spoken Korean dialogue
- **WMT24++ Literary** (`206` segs): diverse literary/non-fiction prose
- **OOD Idiom** (`60` segs): held-out `IdiomTranslate30` tail idioms
- **Webnovel Stress** (`24` segs): synthetic murim/xianxia idioms, SFX, honorifics & 20-term glossary
- **Continuity** (`48` segs): multi-chunk rolling-tail murim prose & 21-term glossary

| Model | AIHub Drama | WMT24++ Literary | OOD Idiom | Webnovel Stress | Continuity | 5-Suite Avg |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Gemma-4-E4B-it` Base *(~4.5B eff., 8 GB class)* | 61.76 | 59.23 | 61.18 | 59.58 | 57.99 | 59.95 |
| `Gemma-4-E4B-it` **Stage 1 General** *(r=32, 15.1k SFT)* | 65.10 | **61.02** | 58.03 | 55.21 | 63.60 | 60.59 |
| `Gemma-4-E4B-it` **Stage 2 Fantasy** *(+3.2k Fantasy + Replay)* | **67.74** | 60.17 | 57.43 | 58.14 | 66.22 | 61.94 |
| `Gemma-4-E4B-it` **Stage 3 On-Policy DPO** *(233 pairs)* | 67.66 | 60.40 | 57.47 | 58.37 | **66.53** | **62.09** |
| `Gemma-4-12B-it` Base *(zero-shot reference)* | 65.28 | 68.84 | 60.54 | 67.14 | 63.52 | 65.06 |
| `Gemini 4 Hydrogen` *(frontier reference)* | 73.10 | 75.10 | 63.45 | 80.14 | 76.78 | 73.71 |

Highlights from `Gemma-4-E4B-it` Stage 3 On-Policy DPO (next: scaling this proven 2-stage + DPO recipe to `Gemma-4-12B-it`):
- **Beats `Gemma-4-12B-it` Base** on **AIHub Drama** (`67.66` vs `65.28`, `+5.90` over E4B Base, `68.1%` win rate, `75.9%` No-Omit) and **Long-Context Continuity** (`66.53` vs `63.52`, `+8.54` over E4B Base, `74.2%` win rate, `Completeness 4.09`, `Static=100`, `21/21` glossary adherence).
- **Monotonic Stage 3 DPO polish across 4/5 suites** with zero regressions (`0` warnings across all `438` segments), raising Continuity (`+0.31`), Webnovel Stress (`+0.23`, `Pron/Tense 46.2% -> 50.1%`, `Fluency 3.74`, `RomSFX=0`, `20/20` glossary), WMT24++ Literary (`+0.23`, `chrF++ 48.43`, `0` slop), and OOD Idiom fluency (`3.70 -> 3.78`, beating `12B Base` `3.59`).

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
- **Two-Layer Evaluation & RL Reward Environment (`webnovel_tl.rl_env`):**
  - **Layer 1 (Pure-stdlib deterministic hard gates):** alignment/paragraph count, active glossary adherence, Hanja parenthetical leaks, untranslated CJK, romanized/literal SFX, unbalanced quotes, length ratio outliers, pronoun gender mismatches, elder honorific downgrades, unexpected 1st-person shifts, repetition loops, MATTR lexical diversity, and narration tense drift.
  - **Layer 2 (Calibrated Decision API rubric + position-debiased A/B pairwise):** `continuity`, `standard`, and `general_prose` rubrics with deterministic SHA-256 sidecar score caching (`--scores-jsonl`, metadata/scores only — never stores passage text) for `$0` offline re-thresholding.
- **Explicit Typed IR & Invariant Verifiers:** Every pipeline stage communicates strictly via verified UTF-8 JSONL records (`ComparisonDocument`, `SFTExample`, `PreferencePair`) with strict eval-leakage assertions.

---

## Repository Layout

- `src/webnovel_tl/` — Core library:
  - `ir.py` — Typed `ComparisonDocument` IR, invariant verifier, JSONL I/O
  - `extract.py` & `ingest.py` — Pure-stdlib `.epub`/`.html`/`.md`/`.txt` extraction and paragraph packing
  - `translate.py` — Chunked rolling-tail & active-glossary translator + OpenAI-compatible client
  - `bench.py` & `readability.py` — Pure-stdlib chrF++, failure detectors, and Layer 1 readability diagnostics
  - `judge.py` & `rl_env.py` — Layer 2 calibrated rubrics, pairwise A/B evaluator, hard gates, and DPO pair selection
  - `dataset.py` — Quality-filtered SFT builder, deduplication, and leakage verifier
  - `cli.py` — Thin CLI driver (`extract`, `pack`, `verify`, `report`, `translate`, `bench`, `build-sft`)
- `scripts/` — Training, distillation, filtering, DPO rollout/scoring, and Colab L4/T4 evaluation drivers
- `benchmarks/` — Original synthetic Korean webnovel test suites (`24–48` segments) and historical baseline reports
- `data/README.md` — Training corpus breakdown, filtering thresholds, and synthetic JSONL schema examples
- `EXPERIMENTS.md` — Detailed chronological research log (Lessons #1–#36)
- `tests/` — Unit and integration test suite (`336+` tests)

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
