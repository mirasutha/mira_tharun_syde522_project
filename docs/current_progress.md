# Current Progress: SYDE 522 Letter Recognition Report

Updated: 2026-11-30

## Project objective

The report's finalized research question is:

> How much do model nonlinearity and complexity improve letter classification based on features derived from letter images, and what trade-offs in model capacity, tuning, convergence, and computational cost accompany those gains?

The study retains the UCI Letter Recognition dataset, its original model families, and the established train/validation/test protocol. The report uses the available original and follow-up exploration results; no new model training was run during the report-editing work.

## Current report state

- `paper.tex` now uses the IEEE conference document class and numerical IEEE-style citations/references. The previous NeurIPS format was removed.
- The paper identifies the task, data source, all 16 features and target, split/scaling protocol, model families and varied parameters, results, and limitations.
- The main text covers final test performance, nonlinearity, parameter interactions, MLP capacity, polynomial complexity, the higher-cap training-size curve, the 150-epoch-cap comparison, feature reliance, per-letter errors, duplicate overlap, and computational cost.
- The cap effect is discussed in one focused paragraph. Other analyses use higher-cap results when those runs were performed; settings that converged before the old cap remain valid unchanged.
- The appendix contains complexity/timing results, feature-importance analysis, a complete per-letter precision/recall/F1 table for four representative models, repeated-validation results, locked configurations, and a hyperparameter-sweep summary. Each appendix component is cited in the paper. The appendix and IEEE-generated References heading begin on separate pages.
- `table2.tex` reports locked-test accuracy, test-example bootstrap intervals, seed standard deviations and run counts, macro-F1, and no-overlap accuracy. Single-run deterministic fits are shown as `n=1`; bootstrap intervals are not presented as training-run variability.
- The focused plotting script is `code/plot_highcap_learning_curve.py`. It regenerates `figures/fig10_training_size_highcap.pdf`, `figures/fig11_features_converged.pdf`, and `figures/fig12_converged_exploration.pdf` from saved results; it does not fit models.
- `README.txt`'s report-format line was changed to describe IEEE conference format.
- The current compiled `paper.pdf` is 10 pages: 6 pages of main body, 3 pages of appendix, and 1 references page. It compiled twice with the installed `IEEEtran.cls`; the appendix and references start on separate pages.
- Figure source blocks follow their first discussion in the main text; IEEE's two-column float rules determine the final page-top placement. The feature-importance plot is a main-text figure and is explained again in Appendix B.
- Fig. 2 uses larger labels and tick text for readability at two-column width. The locked-settings table includes the fixed training-size MLP setting and polynomial-SVM `gamma=scale=1/16`; the dataset section states class-index encoding and each classifier's multiclass strategy.
- IEEE references are balanced across two columns and begin on their own page. The remaining lower-page whitespace reflects the required separate references page and the concise reference list.
- The report now uses the completed five-split high-cap run for all five training-size curves and all 11 locked validation configurations. Main figures show 95% t intervals where repeated results support them; broad joint grids remain clearly labeled as single-split screening.

## Changes since the previous push

- Refined the paper into a self-contained report: removed revision-log wording, placed figures directly after their first discussion in the source, and kept the feature-importance figure with the main-text analysis it supports.
- Improved the four-panel exploration figure's readability by enlarging axis titles, labels, ticks, and colorbar text; regenerated the feature-importance and exploration figures and rebuilt `paper.pdf`.
- Added the classifier target-encoding description, the training-size MLP configuration and polynomial-SVM gamma value to the locked-settings table, and the deterministic-fit note to the held-out test table caption.
- Balanced the IEEE references into two columns on the required separate page. No model training or new experiments were run during these formatting and report edits.

- Added `code/repeat522.py` and `tests/test_repeat522.py` for the final repeated validation protocol. The completed run used five shared stratified splits of the original 16,000-row training pool, retained the locked configurations, applied a 1,000-epoch MLP ceiling, and did not read held-out test rows.
- The runner's test file is included for reproducibility; it was not executed during this report update.
- Added the run log and reproducible outputs: `logs/exploration522/exploration522finalrepeatsoutput.txt` and the `results/exploration522_repeat522_{manifest,records,summary}` files (JSONL records, JSON summary, and CSV summary). All 210 planned fits completed; none of the MLP fits reached the ceiling.
- Added figures 13–14 for the five-split training-size curves and the 11 locked validation configurations. Updated figures 11–12 to show uncertainty where repeated data support it, and revised the high-cap plotting script accordingly.
- Expanded `paper.tex` and rebuilt `paper.pdf`: the main text now analyzes the repeated curves and locked-model comparisons; the appendix includes their uncertainty summaries alongside focused per-letter, feature, polynomial, and complexity results. It retains single-split joint grids as explicitly labeled screening evidence.
- Updated `README.txt` with the repeated-run command and artifact locations. No training or test-set evaluation was run while editing the report.
- New repeated-split results: at 12,000 training examples, RBF SVM validation accuracy averaged 96.79%, polynomial SVM 95.80%, and medium MLP 94.32%. The 64–64 MLP training-size curve increased from 64.5% at 250 examples to 94.6% at 12,000. These are five-split validation results, not held-out test estimates.

## Main findings currently reported

- On the fixed 4,000-example test set, the RBF SVM scores 97.35%, polynomial SVM 96.40%, cubic-feature ridge 92.85%, medium MLP 95.255%, deep MLP 95.12%, and linear SVM 83.975%. The RBF SVM is 2.23 percentage points above the deep MLP in the paired bootstrap comparison.
- Linear OLS/ridge score about 54.7%; logistic regression 77.35%; perceptron 50.75%. Nonlinear representations and decision functions give substantial gains on these engineered descriptors.
- Across 20 shared stratified validation splits, selected RBF SVM `(C=10, gamma=0.1)` averages 97.16% (split SD 0.24 percentage points). Selected MLP learning-rate/L2 settings `(0.003, 0.1)` and `(0.001, 0.1)` average 95.49% (SD 0.40) and 95.48% (SD 0.44).
- At roughly matched parameter counts, two-layer MLPs outperform four-layer MLPs in the tested comparisons: about 93.6% vs. 91.4% near 2,500 parameters, and 95.5% vs. 94.2% near 6,900 parameters. A one-layer network is close to the two-layer network at both budgets.
- Polynomial ridge validation accuracy rises from 55.6% with 16 features to 79.8% with 152 and 93.1% with 968; fit time rises with feature count.
- The replacement training-size analysis repeats all five fixed model curves across five shared stratified splits. The 64–64 MLP mean rises from 64.5% at 250 examples to 94.6% at 12,000; RBF SVM reaches 96.8%, and linear ridge 55.6%. Configurations are not retuned by size.
- The latest repeated validation comparison averages 96.79% for RBF SVM, 95.80% for polynomial SVM, and 94.32% for medium MLP over five shared splits. RBF exceeds polynomial SVM in all five paired splits by a mean 0.99 points; split variability and 95% t intervals for all 11 models appear in the appendix.
- In five paired cap comparisons, the medium MLP at learning rate `1e-4` and L2 `1e-4` improves from an average 87.8% at 150 epochs to 94.7% after convergence; convergence took 1,196–1,337 epochs. A separate run that was unfinished at 1,000 epochs converged at epoch 1,187. The simple MLP's mean paired change from 150 to 1,000 epochs was zero across five seeds.
- Permutation importance across five validation splits consistently ranks `y-ege`, `x-ege`, and `x2bar` highly across the representative model families. H has the lowest F1 for all four models in the per-letter table. Exact overlap with training is associated with higher test accuracy, though overlap analysis is post-selection and is not evidence that duplicates alone cause the difference.
- The timing comparison reports five serial measurements and model-size measures: polynomial feature count, RBF support-vector count, and MLP parameter count. The RBF SVM fits faster but predicts more slowly than the measured 64–64 MLP in this setup; timings are hardware/software-specific.

## Constraints and unresolved grading risks

These are explicitly visible in the report and should not be obscured or represented as resolved:

1. **Five-repetition requirement:** MLP and perceptron results with five seeds, the 20-split validation comparisons, and the five-repeat timing study report variability. Several deterministic final-test model fits have only one run (`n=1`). Their test bootstrap intervals quantify uncertainty over test examples, not across training trials.
2. **Single-split screening:** RBF and MLP joint grids are labeled as screening evidence from one split; selected configurations and key explanatory comparisons are repeated separately. The instructor may decide whether this meets the assignment's minimum-five-trials rule for grid experiments.
3. **Per-letter test estimates:** Per-letter precision, recall, and F1 are included for four representative models. The deep MLP aggregates five seeds; deterministic representatives are single locked fits on the fixed test set. Their test bootstrap intervals are not per-training-run variability.
4. **Domain scope:** The benchmark contains synthetic-font examples represented by engineered numerical descriptors, not raw handwritten images. The paper does not claim handwriting or raw-image OCR performance.
5. **Timing portability:** Timings include the documented serial procedure and preprocessing, but are specific to the host and software environment; they should not be generalized as device-independent performance.

## Useful workspace artifacts

- Report source: `paper.tex`, `table2.tex`
- Current compiled report: `paper.pdf`
- Plot generator: `code/plot_highcap_learning_curve.py`
- New final-repeat runner: `code/repeat522.py`; it repeats the original seven training sizes and all locked final model configurations on five shared stratified 12,000/4,000 validation splits. It reads only the first 16,000 dataset rows, uses a 1,000-epoch MLP ceiling, and checkpoints independently from prior runs.
- Completed repeated-run outputs: `results/exploration522_repeat522_records.jsonl`, `results/exploration522_repeat522_summary.json`, `results/exploration522_repeat522_summary.csv`, and `results/exploration522_repeat522_manifest.json`; the 210-fit run completed with no MLP fits hitting the 1,000-epoch ceiling and did not read held-out test rows.
- Repeated-analysis plots: `figures/fig13_training_size_repeated.pdf` and `figures/fig14_locked_models_repeated.pdf`. The plotting script also adds supported confidence intervals to `figures/fig11_features_converged.pdf` and the polynomial panel in `figures/fig12_converged_exploration.pdf`.
- Saved follow-up exploration summaries and detailed records: `results/exploration522*_summary.json`, `results/exploration522*_records.jsonl`, feature/timing/per-letter CSVs, and the cap-completion prediction archive
- Run logs: `logs/exploration522/`; archived LaTeX compile log: `logs/latex/paper.log` (a new `pdflatex` run writes `paper.log` at the project root, which is git-ignored)
- Exploration environments and dependencies: `.venv522/` for the experiment runner, `.venv/` for plotting utilities, and `requirements-exploration522.txt`

The report itself contains its tables and analysis; it does not ask the reader to obtain a separate results file.

## Suggested next steps

1. Review `paper.pdf` visually at normal reading size, especially the repeated comparison figures, the per-letter appendix table, and the hyperparameter table; then confirm the Overleaf build uses the IEEE conference template.
2. Ask the instructor whether the single-split screening grids satisfy the minimum-five-trials expectation. The report labels them as screening and separates their evidence from repeated comparisons.
3. If further repetitions are required, identify the specific experiment first. The final 4,000 dataset rows must remain locked for evaluation, not tuning.
4. Submit the self-contained PDF and matching Overleaf source; the report does not require an external results file.
