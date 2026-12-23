# Data Overview, Training Recipes & Format Snippets (`data/`)

Everything under `data/` (except this `README.md`) is strictly gitignored so local novels, raw chapters, distilled training corpora, and intermediate rollouts remain private and are **not** distributed in this repository.

This document summarizes the exact open-corpus composition, filtering rules, and JSONL schemas used across the **v9 2-Stage QLoRA + On-Policy DPO** pipeline, along with small **synthetic** format snippets.

---

## 1. Training Corpus Recipes (Aggregate Metadata Only)

### Stage 1 — General Literary & Dialogue SFT (`v9-General`)

Built strictly from six ungated public native-Korean Hugging Face datasets (disjoint from all 5 OOD/webnovel holdout benchmarks), translated in rolling-tail chunks (`max_chars=1200`, `max_paragraphs=6`) and filtered via Layer 1 hard gates + Layer 2 calibrated rubric (`scripts/filter_v9_sft.py`):

| Bucket | Open Source Dataset | Rolling Tail | Scoring Rubric | Full Mix (`15,094`) | Balanced 12B Mix (`12,507`) |
| --- | --- | ---: | --- | ---: | ---: |
| `ted_narrative` | `msarmi9/korean-english-multitarget-ted-talks-task` | 3 | `general_prose` | ~33.7% | **20.0%** *(top 2,500 by reward)* |
| `ko_1930_novel` | `werty1248/Korean-1930-Novel-Scene-Summarize` | 3 | `continuity` | ~27% | ~33% |
| `multisession_dialogue` | `nayohan/141_korean_multi_session_dialogue` | 3 | `continuity` | ~18% | ~22% |
| `aihub_drama` | `traintogpb/aihub-koen-translation-integrated-base-1m` (`source=71382`) | 0 | `general_prose` | ~13% | ~16% |
| `bryan_fiction` | `Bryan35406/*` modern Korean fiction collections | 3 | `continuity` | ~6% | ~7% |
| `idiom_prose` | `kenantang/IdiomTranslate30` (`ko->en` head slice `< 4500`, disjoint from tail holdout) | 0 | `general_prose` (`>= 74.0`) | ~1.9% (`285`) | ~2.3% (`285`) |

- Every accepted chunk passes all **Layer 1 deterministic hard gates** (`0` CJK/Hanja leaks, `0` unbalanced quotes, `0` unexpected 1st-person shifts, `0` repetition loops, `0` length outliers) and clears the calibrated Layer 2 reward floor.
- Zero eval leakage is asserted automatically against all held-out benchmark paragraphs before training.

### Stage 2 — Fantasy Domain Specialization + General Replay (`v9-Fantasy`, `3,209` examples)

Continued via `--init-adapter` (`lr=3e-5`, 1 epoch) from Stage 1 to specialize in murim/fantasy terminology, action cadence, and SFX localization without catastrophic forgetting:

- **64.2% Domain Fantasy (`2,059` chunks):** User-supplied local Korean EPUB/PDF fantasy/murim/system novels (5% trailing chapters strictly held out untouched; never committed or logged), filtered at `>= 73.0` continuity reward (`74.6%` keep rate).
- **35.8% Top-Reward General Replay (`1,150` chunks):** Highest-reward Stage 1 chunks across all 6 general buckets (`285` `idiom_prose`, `250` `ko_1930_novel`, `250` `aihub_drama`, `150` `multisession_dialogue`, `150` `bryan_fiction`, `65` `ted_narrative`).

### Stage 3 — Pure On-Policy DPO (`v9-DPO`)

- **360 untouched prompts** (`1,975` paragraphs, `0` overlap with Stage 1/2 SFT and `0` overlap with all `1,882` holdout segments): `150` fantasy (`105` with rolling English `prev_tail` + `45` fresh chunk-0), `90` untouched mid-slice `IdiomTranslate30` (`ko->en[4500:21000]`, zero idiom overlap with `OOD Idiom`), `60` `ko_1930_novel` with `prev_tail`, and `60` modern dialogue/drama.
- Generates `K=8` on-policy rollouts per prompt (`scripts/generate_dpo_rollouts_colab.py`), scores each rollout with Layer 1 hard gates + Layer 2 rubric (`scripts/score_dpo_rollouts.py`, cached to `--scores-jsonl` with SHA-256 keys only), and trains QLoRA DPO (`scripts/train_dpo_colab.py`, `beta=0.15`, `nll_weight=0.10`, `lr=5e-6`).

---

## 2. Synthetic Format Snippets

### `SFTExample` JSONL Record (Stage 1 / Stage 2)

```json
{
  "example_id": "synthetic_murim_0001:c1",
  "source": "synthetic_demo",
  "paragraph_count": 2,
  "system_prompt": "You are an expert literary translator specializing in Korean-to-English webnovel and fiction translation...",
  "user_prompt": "Genre: fantasy_murim\n\nActive Glossary (use exact targets):\n- 검기 -> sword aura (Projected blade qi)\n\nRecent Translated Context (for continuity only; do NOT re-translate):\nA lantern flickered in the rain.\n\nSource Paragraphs:\n[1] 유진은 조용히 안마당을 살폈다.\n[2] 그의 검 끝에서 푸른 검기가 피어올랐다.",
  "assistant_output": "[1] Yujin quietly surveyed the inner courtyard.\n[2] Azure sword aura bloomed from the tip of his blade."
}
```

### `PreferencePair` JSONL Record (Stage 3 On-Policy DPO)

```json
{
  "case_id": "synthetic_murim_0001",
  "chunk_index": 1,
  "system_prompt": "You are an expert literary translator...",
  "user_prompt": "Genre: fantasy_murim\n\nSource Paragraphs:\n[1] 유진은 조용히 안마당을 살폈다.",
  "chosen": "[1] Yujin quietly surveyed the inner courtyard.",
  "rejected": "[1] I quietly looked around the massage hall.",
  "chosen_reward": 86.5,
  "rejected_reward": 34.0,
  "rejected_violations": ["unexpected_first_person_shift"]
}
```

---

## 3. Local Sample Layout (`data/samples/`)

Place optional local comparison excerpts under `data/samples/<case_name>/`:

```text
data/samples/<case_name>/
  raw.txt         # Required: Korean (or Chinese) source text
  mtl.txt         # Optional: Machine translation baseline
  human.txt       # Optional: Human/fan translation target
  candidate.txt   # Optional: Local/base LLM translation output
  summary.txt     # Optional: Rolling context / scene summary before this excerpt
  glossary.json   # Optional: Term list for consistency checks
```

### `glossary.json` Format

```json
[
  {
    "source": "흑철 길드",
    "target": "Black Iron Guild",
    "category": "organization",
    "notes": "Main protagonist's guild"
  }
]
```

### Extracting, Packing & Inspecting Local Files

```bash
# Convert a local HTML/EPUB/TXT file into clean chapter text
python -m webnovel_tl extract data/novel.epub --chapters 1-3 -o data/samples/my_case/extracted

# Pack into verified JSONL IR and generate a comparison report
python -m webnovel_tl pack data/samples/my_case -o data/my_case.jsonl --lang ko
python -m webnovel_tl report data/my_case.jsonl -o data/my_case_report.md
```
