# AGENTS.md — Engineering Conventions & Multi-Agent Coordination Protocol

This file is the authoritative engineering contract and collaboration guide for every coding agent (**Codex, Gemini, Claude, and human contributors**) working in `webnovel-tl`.

---

## 1. Mandatory Session Start & End Protocol

### Before Making Any Changes (Every Agent, Every Session)
1. **Read shared project memory first:**
   - Read [`AGENTS.md`](AGENTS.md) (this file) for permanent rules and invariants.
   - Read [`PROGRESS.md`](PROGRESS.md) for current objective, active milestone, claimed tasks, blockers, and next steps.
   - Read [`RESEARCH.md`](RESEARCH.md) and [`RESULTS.md`](RESULTS.md) when planning or interpreting experiments.
2. **Inspect live repository state before editing:**
   ```bash
   git status --short
   git diff --stat
   git log -10 --oneline
   git worktree list
   ```
3. **Claim substantial tasks before implementation:**
   - Add or update your row in the **Active Agent Ownership** table in [`PROGRESS.md`](PROGRESS.md) with your agent name/session tag, exact file/module scope, branch or worktree name, status (`in_progress`), and UTC timestamp.
   - Do not claim overlapping write scopes already held by another active agent without explicit user approval or coordination.
4. **Preserve other agents' work & isolate parallel changes:**
   - **Never run `git add -A`, `git add .`, `git checkout -- .`, or `git reset --hard`.** Stage only the explicit files belonging to your task.
   - If unrelated modified or untracked files exist in the working tree (for example, an in-progress interpretability workstream), leave them completely untouched.
   - For concurrent multi-file feature branches or long-running refactors, create a separate Git worktree:
     ```bash
     git worktree add ../webnovel-tl-<slug> -b <agent>/<task-slug>
     ```

### After Completing a Meaningful Milestone
1. **Run relevant tests and checks** (see Section 4).
2. **Review your exact diff** (`git diff --cached` and `git status --short`) to confirm zero unintended files, zero private data, and zero broken invariants.
3. **Update shared documentation cleanly (one home per fact):**
   - Update [`PROGRESS.md`](PROGRESS.md): move finished items to Completed Milestones, record key decisions/blockers, update Actionable Next Steps, and **release your row** in the Active Agent Ownership table.
   - Update [`RESULTS.md`](RESULTS.md) only when you have **verified** new benchmark numbers or experimental conclusions.
   - Update [`RESEARCH.md`](RESEARCH.md) only when experimental hypotheses, protocols, or roadmap priorities change.
   - Update [`README.md`](README.md) only when architecture, installation, layout, or CLI usage changes.
4. **Never create per-agent handoff files** (no `HANDOFF_CLAUDE.md`, `CODEX_NOTES.md`, etc.). All shared memory belongs in the five authoritative root docs below.

---

## 2. Single-Source-of-Truth Documentation Map

Maintain strictly **one authoritative location** for each category of information:

| Document | Authoritative Owner Of | Update Cadence |
| --- | --- | --- |
| [`AGENTS.md`](AGENTS.md) | Engineering conventions, architecture invariants, testing/privacy gates, Colab/eval gotchas, multi-agent coordination rules | Rare (only when rules or workflows change) |
| [`PROGRESS.md`](PROGRESS.md) | Live project objective, active milestone, **Active Agent Ownership table**, completed milestones, blockers, decisions, next steps | Every substantial task claim & milestone completion |
| [`README.md`](README.md) | Project overview, architecture diagram, installation, repository layout, CLI quickstart | When architecture, layout, or usage changes |
| [`RESEARCH.md`](RESEARCH.md) | Design reasoning, hypotheses, comparison/sealed-eval protocol, roadmap & active experimental plans | When experimental designs or priorities change |
| [`RESULTS.md`](RESULTS.md) | Verified scoreboards, ablations, diagnostic audits, and distilled empirical findings | After verified benchmark or experimental runs |
| [`data/README.md`](data/README.md) | Training corpus recipes, filtering thresholds, synthetic JSONL schemas, local `data/samples/` layout | When training data recipes or schemas change |
| [`docs/archive/`](docs/archive/README.md) | Read-only historical snapshots (`ROADMAP_v1_lesson38.md`, `EXPERIMENTS_LOG_L1_L49.md`) | Frozen (never edit) |

---

## 3. Repository Architecture & Non-Negotiable Invariants

### Layering & Dependency Direction
- **Pure-stdlib core library (`src/webnovel_tl/`):** `pyproject.toml` declares **zero third-party runtime dependencies** (`dependencies = []`, Python `>= 3.11`). Do not add runtime ML/HTTP dependencies (such as `torch`, `transformers`, `requests`, `numpy`) into `src/webnovel_tl/`. Optional ML/GPU dependencies belong strictly inside `scripts/` (lazy-imported inside `main()` or training/eval helpers).
- **Thin CLI & script drivers:** `src/webnovel_tl/cli.py` and `scripts/*.py` are thin drivers over pure library modules. Keep core parsing, verification, scoring, chunking, and math pure in `src/webnovel_tl/` so unit tests run fast and hermetically with no GPU or network.
- **Explicit typed IR + boundary verification:** Stages communicate strictly through canonical UTF-8 JSONL records with explicit verifiers:
  - `ComparisonDocument` / `SegmentPair` / `GlossaryEntry` (`ir.py`, `assert_valid_document`)
  - `SFTExample` (`dataset.py`, `verify_sft_example`, `task_kind in {"translation", "auxiliary"}`, `assert_no_eval_leakage`)
  - `PreferencePair` (`rl_env.py`)
  - `MinimalEditRecord` (`minimal_edits.py`, `assert_valid_minimal_edit_record`)
  - `MQMReport` / `MQMErrorSpan` (`mqm.py`, verbatim Korean substring grounding)
  - `VerifiableAuxItem` (`aux_tasks.py`)
  - `ContrastiveQuad` / `ContrastiveProbe` (`contrastive_eval.py`)

### Frozen Contracts (Do Not Silently Mutate)
- **Judge rubric stability:** Never modify `RUBRIC_QUESTIONS` or `CONTINUITY_RUBRIC_QUESTIONS` in `src/webnovel_tl/judge.py`. Historical 5-suite OOD scoreboards (`gemini-decision-2`) and SHA-256 score caches depend on exact prompt text. If a new rubric is needed, add a separate named mode or module (as done in `mqm.py`).
- **Gemma 4 thinking format:** Gemma 4 uses native `<|channel>thought\n...\n<channel|>` delimiters (`format_thinking_assistant_target(..., style="gemma_channel")`), whereas Qwen3 uses `<think>\n...\n</think>`. Always verify tokenized prompt/completion boundaries before thinking-mode training or eval.
- **Zero eval leakage:** Every new training or distillation dataset must run `assert_no_eval_leakage` against all held-out benchmarks (`benchmarks/*.jsonl`, `ood_v1`, `dev_untouched_v1`, `untouched_v2`, `Suite A`, `Suite B`, and any future sealed eval set).
- **Sealed evaluation discipline:** Never open, print, quote, or inspect text from a sealed evaluation set (e.g., future `untouched_v3`) until development selection has locked in the single candidate checkpoint. Unseal each set once.

### Strict Privacy & Repository Hygiene Boundary
- **Never commit, log, quote, or include in test fixtures:**
  - Copyrighted local books, chapter excerpts, titles, or character/world names from local `.epub`/`.pdf` files under `data/`.
  - Trained model weights, adapters, checkpoints (`models/`, `*.safetensors`, `*.gguf`, `*.bin`, `*.pt`).
  - Credentials, API keys, OAuth tokens, `.env` files, or personal account emails/local absolute paths.
- All committed benchmarks, fixtures, and documentation examples must use **original synthetic Korean text** or **aggregate metrics from ungated public corpora**.
- When building Colab zip bundles from a working tree that may contain unrelated uncommitted files, build from tracked files (`git ls-files`) and read clean `HEAD` contents for any modified shared file outside your task scope (e.g., `git show HEAD:src/webnovel_tl/__init__.py`), then smoke-test importing all target modules from an isolated temporary directory before upload.

---

## 4. Testing, Verification & Quality Gates

### Required Local Checks Before Every Commit
1. **Run the tracked unit test suite** (fast, hermetic, CPU-only, `< 15s`):
   ```bash
   # Clean checkout / worktree:
   python -m pytest -q

   # If untracked WIP test files exist in the local workspace, run all git-tracked tests:
   # (PowerShell)
   $tests = git ls-files "tests/*.py"; python -m pytest -q @tests
   # (Bash)
   python -m pytest -q $(git ls-files 'tests/*.py')
   ```
   Currently **`413` tracked tests** must pass with zero warnings/errors.
2. **Add regression tests for every bug fix and new feature:**
   - Table-driven tests covering boundary cases (empty, single item, Unicode/Hangul, truncation, malformed inputs, failure paths).
   - No mocks of pure core logic; test behavior through public library interfaces.
3. **Run privacy & secret scan across tracked files before pushing:**
   Verify zero API keys (`AIzaSy...`, `hf_...`, `ghp_...`), zero personal emails, and zero copyrighted private-novel strings appear in any staged or tracked file.
4. **Verify synthetic end-to-end CLI path** when touching pipeline/IR/translation code:
   ```bash
   python -m webnovel_tl verify examples/synthetic_ko_demo.jsonl
   python -m webnovel_tl bench benchmarks/ko_webnovel_stress.jsonl --tracks mtl,human
   ```

---

## 5. Colab GPU, Eval & Dual-Repo Operational Conventions

- **Zero idle GPU burn:** Every Colab notebook/runner must wrap execution in `try/finally` that flushes Google Drive (`os.sync(); drive.flush_and_unmount()`) and immediately calls `runtime.unassign()`, and agents must verify `0 active sessions` after completion.
- **Precision & decoding transparency:** Always report weight precision (`NF4` vs merged `BF16` vs `GGUF`) and decoding settings (`--repetition-penalty`, `--rep-penalty-scope {all,generated}`, `--thinking-mode {off,on}`, `--max-new-tokens`) explicitly. Never compare an `NF4` arm against a `BF16` arm as an algorithmic gain.
- **Gemma 4 QLoRA VRAM guards (in `scripts/colab_model_utils.py`):**
  - Keep frozen `bf16` embeddings (`_prepare_kbit_model_for_training`) to avoid `~7 GB` fp32 upcast overhead.
  - Keep active-token-only 262k-vocab `lm_head` loss (`_compute_masked_causal_lm_loss` / completion-slice `_sequence_logprob` with `final_logit_softcapping`).
  - Target text-decoder `language_model` projections only (`_resolve_lora_target_modules`).
- **Mixed auxiliary + translation SFT batching:** Avoid `--group-by-length` when mixing short auxiliary tasks with long translation chunks, so every gradient-accumulated optimizer step sees a homogeneous ratio of auxiliary and replay tokens.
- **Independent evaluation & bias immunity:** Never claim frontier parity solely from `gemini-decision-2` (vulnerable to fluency overfitting / winner's curse on high-scoring rollouts). Pair deterministic checks (`Suite A`, `Suite B 4/4`, counterbalanced error detection) with verbatim-grounded MQM and position-swapped blind A/B separating **Semantic Fidelity** and **Literary Fluency**.
- **Public mirror hygiene:** This workspace tracks private `webnovel-tl-pipeline` (`origin`) and syncs public releases to `webnovel-tl`. Every public sync must pass a clean standalone `pytest` run and zero-hit privacy scan before pushing.
