# Letter Recognition Experimental Extension

## Intent
Strengthen the existing SYDE 522 Letter Recognition study with focused interaction, capacity, polynomial-complexity, feature-importance, error, and efficiency analyses while preserving the UCI data, sklearn model families, existing results, and first-16,000/last-4,000 protocol.

## Goals
- Screen the RBF SVM C×gamma interaction and MLP learning-rate×L2 interaction on the existing 12,000/4,000 validation split.
- Repeat selected interactions, matched-parameter MLP architectures, and polynomial degrees across shared stratified splits from the 16,000-example training pool.
- Report parameter counts, polynomial feature counts, fit/predict costs, permutation importance, and uncertainty.
- After validation configurations are locked, analyze existing saved final predictions on the held-out test labels, including per-letter metrics and overlap groups.
- Save incrementally to new, clearly named files; preserve existing artifacts.

## Non-goals and constraints
- No new datasets, model families, preprocessing comparisons, or training-size study.
- Keep StandardScaler fitted on training rows only.
- Never score or load test rows during validation exploration.
- Existing test labels, result JSON, prediction arrays, and figures remain unmodified.
- Use CPU sklearn models; do not port or replace them with a GPU framework.
- Run at most 20 shared stratified repetitions unless resource behavior requires fewer; cap execution at the user's 8-hour budget.
- Use bounded CPU parallelism with deterministic seeds and single-threaded numerical kernels.

## Approach
Use one standalone `code/explore522.py` with separate validation and post-lock test phases. It reads only the first 16,000 CSV rows during exploration, records each completed fit in JSONL, summarizes to new JSON/CSV outputs, and saves new plots. The screen uses a 7×7 RBF grid and 6×6 MLP grid; selected settings and informative alternatives receive 20 repeated stratified 80/20 splits. Six matched-count MLPs and polynomial degrees 1–3 are also repeated. Feature importance reuses representative split fits. The final phase loads the test rows and the existing saved prediction arrays only after the validation summary is written.

## Compute and runtime
The current visible host is a 12-core/24-thread AMD Threadripper PRO 5945WX, 62 GiB RAM, and two RTX A4500 GPUs. Existing sklearn SVC/MLP code is CPU-bound; GPUs are not useful without changing model implementations. Use at most ten concurrent fits with numerical inner threads capped at one. The runtime environment initially lacks pandas and Matplotlib, and the dataset is absent; a project-local venv and the canonical UCI Letter Recognition file are required before running.

## Outputs
- `results/exploration522_records.jsonl` and `results/exploration522_summary.json`
- `results/exploration522_per_letter.csv`, `results/exploration522_features.csv`, and `results/exploration522_timing.csv`
- `figures/fig7_exploration522.pdf` and `figures/fig8_features522.pdf`
- `logs/exploration522/exploration522output.txt` for the detached tmux session; later cap-run logs are stored alongside it

## Remaining calls
Tie-breaking favors simpler/less-flexible settings when validation scores are within 0.1 percentage points. Repetition means/s.d. describe split variability and are not presented as a fresh independent test estimate. If the full repeated suite approaches the 8-hour cap, finish the active model-family block, checkpoint, and report completed versus omitted comparisons.
