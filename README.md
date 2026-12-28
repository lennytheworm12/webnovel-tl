# webnovel-tl

Context-aware Korean-to-English literary and webnovel translation pipeline targeting **consumer 8–16 GB GPUs (`4-bit Q4`)** — combining a zero-dependency typed intermediate representation, rolling cross-chunk continuity conditioning, deterministic Layer 1 quality gates, source-grounded MQM & contrastive evaluation harnesses, and a **2-Stage QLoRA SFT + On-Policy Multi-Pair DPO + Verifiable Auxiliary Capability** post-training stack for Gemma 4 (`E4B` & `12B`) and Qwen3.

> **Privacy & Data Notice:** All local books (`.epub`, `.pdf`), distilled training datasets (`data/`), model adapters (`models/`), checkpoints, and `.env` credentials are strictly excluded from Git. Bundled fixtures consist solely of small synthetic test sets (`4–48` segments) and aggregate benchmark reports. See [`data/README.md`](data/README.md) for open-corpus recipes and synthetic JSONL schemas.

---

## Project Documentation (Single Source of Truth)

| Document | Purpose |
| --- | --- |
| [`AGENTS.md`](AGENTS.md) | Engineering conventions, architecture invariants, testing/privacy gates, and multi-agent coordination rules (**required first read for coding agents**) |
| [`PROGRESS.md`](PROGRESS.md) | Current objective, active milestone, agent ownership table, blockers, decisions, and actionable next steps (**required first read for coding agents**) |
| [`RESULTS.md`](RESULTS.md) | Complete verified benchmark scoreboards (`5-suite OOD`, `Stage 5.5`, `Suite A`, `Suite B`, and **sealed `untouched_v2`**) and distilled empirical findings |
| [`RESEARCH.md`](RESEARCH.md) | Design reasoning, hypotheses, sealed-evaluation comparison protocol, and active experimental roadmap (`Phase 2.5`, `Phase 1.5C`, `Roadmap #6–#10`) |
| [`data/README.md`](data/README.md) | Public-corpus training mix recipes, filtering thresholds, synthetic JSONL schemas, and local `data/samples/` layout |

---

## Headline Results Snapshot

Full scoreboards, per-domain breakdowns, ablations, and statistical tests live in **[`RESULTS.md`](RESULTS.md)**.

| Checkpoint *(Gemma-4-12B-it, Single-Pass Non-Thinking `BF16`)* | 5-Suite OOD Macro (`decision-2`) | Suite A (`600` Human KO) | Suite B (`500` Quads `4/4`) | Sealed `untouched_v2` / `v3` Neon MQM | Blind Dual-Frontier vs `MP k=4` (Fid / Flu / Ovr) |
| --- | ---: | ---: | ---: | :---: | :---: |
| `Gemma-4-12B-it` Base *(zero-shot)* | 65.06 *(NF4)* | 81.7% | 85.6% | `v2`: 90.27 (`73` sem err) | — |
| `MP k=4 full` *(2-Stage SFT + Multi-Pair DPO)* | **73.94** *(+8.88)* | 82.2% | 86.6% | `v2`: 92.29 / `v3`: 94.91 (`65` sem err) | baseline |
| `Arm C: Both+Rep` *(+960 Verifiable Aux Tasks)* | — | 83.3% | 86.6% | `v2`: **93.27** (`-16.1%`) / `v3`: 94.70 | `v2`: `65–68%` / `12–18%` / `62–67%` |
| **`SVD a050` (`50% MP k=4 + 50% Arm C`)** | *(Phase 3 OOD next)* | **83.7%** | **86.8%** | `v3`: **95.35 (`56` sem err, `-13.8%`!)** | **`v3`: `70–78%` / `48–50%` / `70–75%` (`p≤0.043`)** |

On strictly sealed **`untouched_v3`** (`30` brand-new native Korean scenes / `322` paragraphs, unsealed once after dev selection), **`SVD a050`** achieved a **strict dual-frontier Pareto win over `MP k=4 full`** with zero extra inference compute: beating both parents across all `3/3` domains in blind Neon MQM (`-13.8%` semantic errors), winning **Semantic Fidelity** (`78.3% p=0.0015` Helium / `70.0% p=0.0428` Neon) and **Overall** (`75.0% p=0.0059` Helium / `70.0% p=0.0428` Neon, `0` flips), while maintaining **exact Literary Fluency parity (`50.0%` / `48.3%`, `p = 1.000`)** — see [`RESULTS.md`](RESULTS.md) and [`PROGRESS.md`](PROGRESS.md).

---

## Architecture & Post-Training Pipeline

```mermaid
flowchart LR
    A["Open Native-KO Corpora<br/>(6 public HF datasets)"] --> B["Teacher Distillation<br/>(Rolling-tail chunks)"]
    B --> C["Two-Layer Filter<br/>L1 Hard Gates + L2 Rubric"]
    C --> D["Stage 1–2: QLoRA SFT<br/>(General + Domain Replay)"]
    D --> E["Stage 3: On-Policy DPO<br/>(Multi-Pair k=4 / MinEdit)"]
    E --> F["Phase 2: Verifiable Aux Tasks<br/>(KO Comp + Counterbalanced Verif)"]
    F --> G["Independent Verification<br/>(MQM + Suite A/B + Sealed Eval)"]
```

### Key Engineering Highlights
- **Zero-dependency pure-stdlib core library (`src/webnovel_tl/`):** All IR types, verifiers, chunkers, readability detectors, MQM span grounders, verifiable comprehension tasks, and 4-variant contrastive scorers run with zero third-party runtime dependencies (`Python >= 3.11`, `413` fast hermetic unit tests).
- **Explicit Typed IR & Invariant Verifiers:** Every pipeline boundary exchanges verified UTF-8 JSONL (`ComparisonDocument`, `SFTExample` [`"translation"` & `"auxiliary"`], `PreferencePair`, `MinimalEditRecord`, `MQMReport`, `VerifiableAuxItem`, `ContrastiveQuad`) with strict eval-leakage checks (`assert_no_eval_leakage`).
- **Consumer-GPU & Colab-Efficient Gemma 4 Training (`scripts/colab_model_utils.py`):**
  - Frozen `bf16` embedding preservation (`-7 GB` VRAM vs naive `fp32` upcast).
  - Active-token-only 262k-vocab `lm_head` loss with `final_logit_softcapping` (`0.00e+00` loss diff, `4×` logits VRAM reduction).
  - Text-decoder-only multimodal LoRA targeting (`language_model` projections only).
  - Adaptive GPU inference (`_choose_inference_plan`): merged `bf16`/`fp16` + length-sorted multi-prompt batching on 40–80 GB GPUs, automatic `4-bit NF4` fallback on 16–24 GB GPUs.
- **Bias-Immune Evaluation Suite:** Deterministic Layer 1 hard gates (`readability.py`, `bench.py`), source-grounded verbatim Korean MQM error-span verification (`mqm.py`), polarity-counterbalanced error detection & 600-item human Suite A (`aux_tasks.py`), and 500-quad / 2,000-probe 4-variant contrastive consistency (`contrastive_eval.py`).

---

## Repository Layout

```text
webnovel-tl/
├── AGENTS.md                 # Engineering contract & multi-agent coordination rules
├── PROGRESS.md               # Live shared state, agent ownership table & next steps
├── README.md                 # Architecture, installation & CLI usage (this file)
├── RESEARCH.md               # Hypotheses, comparison protocol & experimental roadmap
├── RESULTS.md                # Verified benchmark scoreboards & distilled findings
├── pyproject.toml            # Pure-stdlib package config (Python >= 3.11)
├── src/webnovel_tl/          # Core library (zero third-party runtime deps)
│   ├── ir.py                 # Typed ComparisonDocument IR, verifiers & JSONL I/O
│   ├── extract.py, ingest.py # EPUB/HTML/MD/TXT extraction & paragraph packing
│   ├── translate.py          # Rolling-tail & active-glossary chunked translator + OpenAI client
│   ├── bench.py              # chrF++, failure detectors & Markdown benchmark renderer
│   ├── readability.py        # Layer 1 deterministic readability & pronoun/honorific/POV gates
│   ├── dataset.py            # Quality-filtered translation & auxiliary SFT builder + leakage guard
│   ├── judge.py, rl_env.py   # Layer 2 calibrated rubrics, pairwise A/B, hard gates & DPO mining
│   ├── minimal_edits.py      # Surgical minimal-edit IR, char-span diffing & grounding verifier
│   ├── diagnostics.py        # Exact Best-of-N, MBR, interference & cross-judge diagnostics
│   ├── mqm.py                # Verbatim-grounded MQM error-span scoring & corruption calibration
│   ├── aux_tasks.py          # Verifiable Korean comprehension & counterbalanced verification IR
│   ├── contrastive_eval.py   # 4-variant minimal-pair contrastive consistency IR & scorer
│   ├── compare.py, cli.py    # Glossary metrics & thin CLI entrypoint
├── scripts/                  # Colab/GPU training, DPO rollouts, SVD merge, Suite A/B & eval drivers
├── benchmarks/               # Original synthetic Korean stress/continuity/seed suites & baseline reports
├── examples/                 # Small synthetic JSONL demos
├── data/README.md            # Open-corpus training recipes & synthetic schema examples (data/* gitignored)
├── docs/archive/             # Read-only historical snapshots (ROADMAP_v1, EXPERIMENTS_LOG_L1_L49)
└── tests/                    # 413 fast hermetic unit & integration tests
```

---

## Installation & Quickstart

Requires **Python 3.11+**:

```bash
# Editable install with pytest
pip install -e .[dev]

# Run the tracked unit test suite (413 tests, < 15s, CPU-only)
python -m pytest -q

# Verify the bundled 4-segment synthetic Korean demo
python -m webnovel_tl verify examples/synthetic_ko_demo.jsonl

# Render a Markdown comparison report
python -m webnovel_tl report examples/synthetic_ko_demo.jsonl -o report.md

# Run deterministic benchmarks on the 24-segment synthetic Korean webnovel stress suite
python -m webnovel_tl bench benchmarks/ko_webnovel_stress.jsonl --tracks mtl,human

# Build verified SFT JSONL from the synthetic seed with strict eval-leakage checks
python -m webnovel_tl build-sft benchmarks/ko_webnovel_train_seed.jsonl \
  --eval-holdout benchmarks/ko_webnovel_stress.jsonl \
  -o data/sft_seed.jsonl

# Translate a JSONL or raw .txt file via any OpenAI-compatible server (Ollama, LM Studio, vLLM)
python -m webnovel_tl translate benchmarks/ko_webnovel_stress.jsonl \
  -o data/stress_candidate.jsonl \
  --base-url http://localhost:11434/v1 \
  --model your-local-model
```

GPU training and Colab evaluation scripts (`scripts/train_qlora_colab.py`, `scripts/train_dpo_colab.py`, `scripts/generate_dpo_rollouts_colab.py`, `scripts/eval_aux_tasks_colab.py`, `scripts/eval_contrastive_colab.py`, `scripts/merge_lora_adapters.py`) additionally require `transformers>=5.27.0`, `peft`, `bitsandbytes`, `accelerate`, and `datasets`.
