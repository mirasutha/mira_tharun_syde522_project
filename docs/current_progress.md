# SYDE 522 Letter Recognition — Current Progress

Updated: 2026-12-20

## Project and report

- Research question: how much do nonlinearity and model complexity improve classification from letter-image features, and what capacity, tuning, convergence, and compute trade-offs accompany those gains?
- The study uses the UCI Letter Recognition data and original model families. No new datasets or models were added.
- `paper.tex` is the report source; `paper.pdf` is its compiled output. The report uses the accepted NeurIPS-style layout. It includes results, analysis, figures, appendix tables, and references; readers do not need a separate results file.
- The PDF compiled successfully after the latest edits (12 pages). No experiments or training were run during these report edits.

## Work since the previous progress update

- Integrated the degree-four ridge follow-up into the report’s feature-importance, training-size, complexity, and final-model analyses. Degree three remains in the polynomial degree sweep; its separate row was removed from the repeated-test table.
- Analyzed the latest `final522_additions.zip` records and local degree-four follow-up outputs. They support the reported MLP repeated-test results, degree-four ridge sweep and timing, and the approximately 4.0-point deep-MLP overlap gap.
- Corrected report details: final 12,000/4,000 splits are identified as stratified; LIBSVM is attributed to all SVMs; feature names use `y-ege`/`x-ege`; the RBF joint-grid values are explicit; the ridge penalty list and degree-specific Figure 3 ranges are specified; Figure 3 states its five-split means.
- Removed the degree-three row from Appendix Table VII and changed the simple-MLP cap comparison from “test run” to “validation run.”
- Recompiled `paper.pdf`. Figure 11 was not regenerated. Figure 12’s updated polynomial-complexity panel uses degree-four results and timing.

## Current findings reported

- On the fixed 4,000-example test set, RBF SVM reaches 97.35%, degree-four ridge 96.45%, polynomial SVM 96.40%, medium MLP 95.87%, and deep MLP 96.11%.
- Across 20 shared validation splits, RBF SVM exceeds degree-four ridge by 0.79 percentage points (95% CI 0.64–0.94).
- Polynomial ridge validation accuracy rises from 55.62% at 16 features to 80.06% at 152, 93.16% at 968, and 96.31% at 4,844; fit time rises from 0.02 s to 6.12 s.
- At matched parameter budgets, two-layer MLPs outperform four-layer MLPs in the tested comparisons; medium and deep MLPs are nearly tied in repeated test results.
- The 150-epoch ceiling limits the slow-learning \(\eta=10^{-4}\) setting: two paired runs required 1,196 and 1,337 epochs to converge. The cap effect is discussed separately from the main higher-cap results.
- Feature-importance and per-letter analyses identify high-impact edge/moment features and letter H as the lowest-F1 class across the reported representative models. Duplicate-overlap results are reported separately from tuning.

## Outstanding risks and next steps

- Broad RBF/MLP joint grids are single-split screening evidence; selected settings and main comparisons are repeated. Instructor interpretation of the five-repetition requirement for screening grids remains a grading risk; no further runs are currently identified as necessary.
- Deterministic headline test fits have one training run; the reported test bootstrap intervals describe test-example uncertainty, not run-to-run variability.
- `code/plot_highcap_learning_curve.py` still contains a feature-importance plotting function that sources degree-three ridge. The current Figure 11 uses degree-four data; do not regenerate it through that stale function.
- Review the compiled PDF and Overleaf rendering. Copy `figures/fig12_converged_exploration.pdf` to Overleaf if its latest update has not been copied. No figure changed during the latest text-only pass.
- No external results file is required for submission. The paper contains the tables and analysis needed by the reader.
