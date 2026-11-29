# SYDE 522 Exploration Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox syntax for tracking.

**Goal:** Implement and launch reproducible, compute-aware exploratory analyses without changing the original held-out results.

**Architecture:** A standalone sklearn runner performs validation-only screening and repeated comparisons, checkpoints JSONL rows, then runs a separate test-analysis phase after selection is fixed. New outputs and runtime artifacts use unique names.

**Tech Stack:** Python 3.10, NumPy, pandas, scikit-learn, Matplotlib, threadpoolctl, pytest, tmux.

**Spec:** `docs/superpowers/specs/2026-11-28-letter-recognition-exploration-design.md`

## Global Constraints
- Dataset: UCI Letter Recognition only; first 16,000 rows are the training pool, last 4,000 are held-out test.
- Preprocessing: training-only StandardScaler; no alternative scaler.
- Model families and definitions remain sklearn OLS/ridge, logistic, perceptron, SVM, MLP.
- New tuning never reads held-out rows; test analysis runs after configurations are locked.
- Preserve existing results and figures; use distinct additive output names.
- Use at most 20 stratified repetitions; no more than ten concurrent CPU fits; numerical inner threads limited to one.
- Do not start the tmux process until code, data, dependencies, and static checks are ready.

## Review Focus
- Input CSV headers/order and row count: reject incompatible data before fitting.
- Validation-only mode: read only 16,000 rows and never inspect test labels.
- Interrupted run: retain each completed JSONL record and resume without duplicating completed fits.
- Test-analysis mode: require completed/locked validation outputs and existing saved prediction arrays.
- Parallel execution: deterministic seeds, bounded workers, and no writes to original artifacts.

---

### Task 1: Runtime and data preparation

**Files:** Create `.venv522/` (ignored), `data/letter-recognition.csv` (ignored), `.gitignore`, and `requirements-exploration522.txt`.

- [ ] Create the project-local venv and install compatible numerical, plotting, and test dependencies.
- [ ] Fetch the canonical UCI dataset, convert its 17 columns to the project's expected CSV header, and verify 20,000 rows/17 fields.
- [ ] Ignore the venv and downloaded dataset so no generated runtime files enter source control.

### Task 2: Validation-safe experiment runner

**Files:** Create `code/explore522.py`, `tests/test_explore522.py`.

**Interfaces:** `load_pool(path) -> (X_pool, y_pool, feature_names)` reads exactly 16,000 rows; `parameter_count(hidden_layers) -> int`; `select_repeated_configs(screen_records) -> (rbf_configs, mlp_configs)`; runner checkpoints records in `results/exploration522_records.jsonl`.

- [ ] Add tests that fail for test-row reads, MLP parameter counts, and deterministic split/config selection.
- [ ] Implement bounded screens (49 RBF settings, 36 MLP interaction settings), 20 shared stratified splits, matched MLP capacities, degree 1–3 ridge, timing, and validation permutation importance.
- [ ] Incrementally checkpoint every result and create new response-surface/feature plots and CSV summaries.

### Task 3: Locked test diagnostics

**Files:** Modify `code/explore522.py`, `tests/test_explore522.py`.

**Interfaces:** `analyze_test(path, locked_summary, predictions_path) -> dict` loads test rows only after validation completion and computes per-letter metrics, confusion matrices, and duplicate-overlap strata from saved predictions.

- [ ] Add tests that fail when validation is not locked, labels/rows are malformed, or prediction lengths do not match the 4,000 test examples.
- [ ] Implement test analysis for existing saved final predictions; never refit or write existing result files.

### Task 4: Static checks and launch

**Files:** Create/modify `README.txt` with run instructions if needed; capture output in `logs/exploration522/exploration522output.txt` through shell redirection.

- [ ] Run the new unit suite and Python compilation checks; do not run the legacy scripts.
- [ ] Launch the validation then test-analysis sequence in a detached tmux session, redirecting stdout/stderr to `logs/exploration522/exploration522output.txt`.
- [ ] Confirm tmux session/process starts and the first checkpoint appears; report command, session, and remaining work.
