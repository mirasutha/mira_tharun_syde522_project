# Current Progress: SYDE 522 Letter Recognition Report

Updated: 2026-11-29

## Project objective

The report's finalized research question is:

> How much do model nonlinearity and complexity improve letter classification based on features derived from letter images, and what trade-offs in model capacity, tuning, convergence, and computational cost accompany those gains?

The study retains the UCI Letter Recognition dataset, its original model families, and the established train/validation/test protocol. The report uses the available original and follow-up exploration results; no new model training was run during the report-editing work.

## Current report state

- `paper.tex` now uses the IEEE conference document class and numerical IEEE-style citations/references. The previous NeurIPS format was removed.
- The paper identifies the task, data source, all 16 features and target, split/scaling protocol, model families and varied parameters, results, and limitations.
- The main text covers final test performance, nonlinearity, parameter interactions, MLP capacity, polynomial complexity, the higher-cap training-size curve, the 150-epoch-cap comparison, feature reliance, per-letter errors, duplicate overlap, and computational cost.
- The cap effect is discussed in one focused paragraph. Other analyses use higher-cap results when those runs were performed; settings that converged before the old cap remain valid unchanged.
- The appendix contains complexity/timing results, feature-importance analysis, a complete per-letter precision/recall/F1 table for four representative models, and a hyperparameter-sweep summary. Each appendix component is cited in the paper. The appendix and IEEE-generated References heading begin on separate pages.
- `table2.tex` reports locked-test accuracy, test-example bootstrap intervals, seed standard deviations and run counts, macro-F1, and no-overlap accuracy. Single-run deterministic fits are shown as `n=1`; bootstrap intervals are not presented as training-run variability.
- The focused plotting script is `code/plot_highcap_learning_curve.py`. It regenerates `figures/fig10_training_size_highcap.pdf`, `figures/fig11_features_converged.pdf`, and `figures/fig12_converged_exploration.pdf` from saved results; it does not fit models.
- `README.txt`'s report-format line was changed to describe IEEE conference format.
- The current compiled `paper.pdf` is 8 pages: 4 pages of main body, 3 pages of appendix, and 1 references page. It was compiled twice after the latest edits. The local TeX installation did not include `IEEEtran.cls`; compilation used an extracted IEEEtran class in `/tmp`. On Debian, install `texlive-publishers`; Overleaf's IEEE conference template includes the class.

## Main findings currently reported

- On the fixed 4,000-example test set, the RBF SVM scores 97.35%, polynomial SVM 96.40%, cubic-feature ridge 92.85%, medium MLP 95.255%, deep MLP 95.12%, and linear SVM 83.975%. The RBF SVM is 2.23 percentage points above the deep MLP in the paired bootstrap comparison.
- Linear OLS/ridge score about 54.7%; logistic regression 77.35%; perceptron 50.75%. Nonlinear representations and decision functions give substantial gains on these engineered descriptors.
- Across 20 shared stratified validation splits, selected RBF SVM `(C=10, gamma=0.1)` averages 97.16% (split SD 0.24 percentage points). Selected MLP learning-rate/L2 settings `(0.003, 0.1)` and `(0.001, 0.1)` average 95.49% (SD 0.40) and 95.48% (SD 0.44).
- At roughly matched parameter counts, two-layer MLPs outperform four-layer MLPs in the tested comparisons: about 93.6% vs. 91.4% near 2,500 parameters, and 95.5% vs. 94.2% near 6,900 parameters. A one-layer network is close to the two-layer network at both budgets.
- Polynomial ridge validation accuracy rises from 55.6% with 16 features to 79.8% with 152 and 93.1% with 968; fit time rises with feature count.
- The replacement MLP training-size curve uses five high-cap seeds at each of the original seven sizes. Mean validation accuracy rises from 62.3% at 250 training examples to 94.3% at 12,000. Other model curves retain the original single-split results and were not retuned by training size.
- In five paired cap comparisons, the medium MLP at learning rate `1e-4` and L2 `1e-4` improves from an average 87.8% at 150 epochs to 94.7% after convergence; convergence took 1,196–1,337 epochs. A separate run that was unfinished at 1,000 epochs converged at epoch 1,187. The simple MLP's mean paired change from 150 to 1,000 epochs was zero across five seeds.
- Permutation importance across five validation splits consistently ranks `y-ege`, `x-ege`, and `x2bar` highly across the representative model families. H has the lowest F1 for all four models in the per-letter table. Exact overlap with training is associated with higher test accuracy, though overlap analysis is post-selection and is not evidence that duplicates alone cause the difference.
- The timing comparison reports five serial measurements and model-size measures: polynomial feature count, RBF support-vector count, and MLP parameter count. The RBF SVM fits faster but predicts more slowly than the measured 64–64 MLP in this setup; timings are hardware/software-specific.

## Constraints and unresolved grading risks

These are explicitly visible in the report and should not be obscured or represented as resolved:

1. **Five-repetition requirement:** MLP and perceptron results with five seeds, the 20-split validation comparisons, and the five-repeat timing study report variability. Several deterministic final-test model fits have only one run (`n=1`). Their test bootstrap intervals quantify uncertainty over test examples, not across training trials.
2. **Single-split screening:** RBF and MLP joint grids are labeled as screening evidence from one split; selected configurations and key explanatory comparisons are repeated separately. The instructor may decide whether this meets the assignment's minimum-five-trials rule for grid experiments.
3. **Figures without plotted variability:** The MLP size curve has five-seed error bars. The retained original model curves are single-split results; the feature-importance figure and polynomial panel do not show uncertainty bars. The text and saved tables report repeated-split values where available. This was left as-is pending instructor guidance.
4. **Report length:** The current main body is four IEEE pages. The assignment allows up to six body pages and says six is typical; it warns that a shorter paper may lack detail. The appendix and references do not count toward that body limit. Consider instructor feedback before adding material solely to reach six pages.
5. **Domain scope:** The benchmark contains synthetic-font examples represented by engineered numerical descriptors, not raw handwritten images. The paper does not claim handwriting or raw-image OCR performance.
6. **Timing portability:** Timings include the documented serial procedure and preprocessing, but are specific to the host and software environment; they should not be generalized as device-independent performance.

## Useful workspace artifacts

- Report source: `paper.tex`, `table2.tex`
- Current compiled report: `paper.pdf`
- Plot generator: `code/plot_highcap_learning_curve.py`
- New figures: `figures/fig10_training_size_highcap.pdf`, `figures/fig11_features_converged.pdf`, `figures/fig12_converged_exploration.pdf`
- Saved follow-up exploration summaries and detailed records: `results/exploration522*_summary.json`, `results/exploration522*_records.jsonl`, feature/timing/per-letter CSVs, and the cap-completion prediction archive
- Run logs: `logs/exploration522/`; archived LaTeX compile log: `logs/latex/paper.log` (a new `pdflatex` run writes `paper.log` at the project root, which is git-ignored)
- Exploration environments and dependencies: `.venv522/` for the experiment runner, `.venv/` for plotting utilities, and `requirements-exploration522.txt`

The report itself contains its tables and analysis; it does not ask the reader to obtain a separate results file.

## Suggested next steps

1. Review `paper.pdf` visually at normal reading size, especially the two main figures, the per-letter appendix table, and the hyperparameter table; check the final Overleaf build with the IEEE conference template.
2. Ask the instructor about the four unresolved grading points above: single-run deterministic final fits, screening-grid repetitions, variability presentation, and whether a four-page body is sufficiently detailed.
3. If the instructor requires more repetitions, determine which specific experiments need repeating before any new runs. Keep the last 4,000 rows locked for final evaluation; do not use their results to tune settings.
4. If instructor feedback requires new evidence, update the report from actual saved/new run outputs, preserve the existing artifacts, and regenerate figures from the plotting script. Do not invent trial variability or label bootstrap resamples as repeated training runs.
5. Before submission, confirm the submitted PDF is the final compile and that no external results file is required; the report is intended to be self-contained.
