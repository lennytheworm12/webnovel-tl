# Two-Layer Readability Benchmark: `ood_idiom_holdout`

- **Segments:** 60
- **Rubric Mode:** `standard` (`context_tail=0`)
- **Anchor Track (Pairwise A/B):** `Qwen3-8B Base`
- **`gemini-decision-1` Usage:** 123 requests | 137,752 input tokens (0 output tokens) | est. cost `$0.0138`

## Layer 1: Static Readability & Consistency

| Track | chrF++ | Glossary | Static Score | Hard Leaks | Rom SFX | Pron Err | Quotes | Outlier | Tense Drift | Slop | MATTR |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `Qwen3-4B Base` | 30.40 | n/a | 95.21 | 0 | 0 | 0 | 0 | 0 | 0.192 | 0 | 0.869 |
| `Qwen3-4B QLoRA v5` | 32.98 | n/a | 94.05 | 0 | 0 | 0 | 0 | 0 | 0.238 | 0 | 0.887 |
| `Qwen3-8B Base` | 30.65 | n/a | 96.59 | 0 | 0 | 0 | 0 | 0 | 0.136 | 0 | 0.886 |
| `Qwen3-8B QLoRA v5` | 31.81 | n/a | 94.77 | 0 | 0 | 0 | 0 | 0 | 0.209 | 0 | 0.891 |
| `Qwen3-8B Base (Think-256)` | 29.62 | n/a | 98.69 | 0 | 0 | 0 | 0 | 0 | 0.053 | 0 | 0.905 |
| `Qwen3-8B Base (Thinking)` | 29.26 | n/a | 97.62 | 0 | 0 | 0 | 0 | 0 | 0.095 | 0 | 0.896 |
| `Qwen3-8B QLoRA v5 (Thinking)` | 31.07 | n/a | 96.62 | 0 | 0 | 0 | 0 | 1 | 0.075 | 0 | 0.885 |
| `Qwen3-14B Base` | 32.47 | n/a | 95.12 | 0 | 0 | 0 | 0 | 0 | 0.195 | 0 | 0.896 |
| `Gemini 4 Neon` | 38.88 | n/a | 94.56 | 0 | 0 | 0 | 0 | 0 | 0.217 | 0 | 0.880 |

## Layer 2: Calibrated `gemini-decision-1` Rubric & Pairwise vs. `Qwen3-8B Base`

| Track | Judge (0-100) | Idiom (1-5) | Fluency (1-5) | Voice (1-5) | Pron/Tense % | No-Omit % | Win% vs `Qwen3-8B Base` [95% CI] | Pos Bias Δ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `Qwen3-4B Base` | **47.01** | 2.15 | 3.17 | 2.88 | 68.8% | 58.9% | **39.5%** [34.5–44.1%] | +3.5% |
| `Qwen3-4B QLoRA v5` | **51.28** | 2.13 | 3.56 | 3.07 | 73.4% | 58.8% | **44.7%** [36.1–53.2%] | +0.8% |
| `Qwen3-8B Base` | **56.49** | 2.54 | 3.55 | 3.14 | 74.7% | 76.2% | **50.0%** [50.0–50.0%] | +0.0% |
| `Qwen3-8B QLoRA v5` | **52.81** | 2.27 | 3.51 | 3.17 | 71.8% | 63.8% | **50.1%** [40.5–59.3%] | +2.7% |
| `Qwen3-8B Base (Think-256)` | **64.52** | 3.06 | 3.99 | 3.41 | 76.6% | 68.7% | **65.2%** [57.7–72.5%] | +5.9% |
| `Qwen3-8B Base (Thinking)` | **62.49** | 2.84 | 4.02 | 3.42 | 72.2% | 66.6% | **67.6%** [54.9–79.1%] | +8.7% |
| `Qwen3-8B QLoRA v5 (Thinking)` | **59.75** | 2.73 | 4.09 | 3.47 | 60.5% | 52.3% | **68.6%** [57.2–76.2%] | +5.9% |
| `Qwen3-14B Base` | **57.92** | 2.58 | 3.64 | 3.34 | 75.2% | 70.8% | **56.9%** [51.2–64.0%] | +1.0% |
| `Gemini 4 Neon` | **75.76** | 3.96 | 4.05 | 3.75 | 87.2% | 81.8% | **64.0%** [48.1–79.4%] | +7.1% |
