SYDE 522 final project: Letter Recognition (UCI / Kaggle letter-recognition.csv)

paper.tex, table2.tex, figures/   -> IEEE conference format; compile from the project root with: pdflatex paper.tex (twice). Requires IEEEtran.cls (Debian: texlive-publishers; available in the Overleaf IEEE conference template).
code/      scripts (run in order: phaseA, phaseB, phaseC, best, phaseE, phaseD, phaseF, build_table, figs)
           common.py reads the CSV from /mnt/user-data/uploads/letter-recognition.csv -- change DATA path if needed.
           (code/*.py expect to be run from a folder that has a results/ and figures/ sibling; ROOT is set in common.py.)
results/   original and exploration results (JSON/CSV/JSONL/NPZ)
logs/      captured exploration runs and an archived LaTeX build log
docs/current_progress.md          current report status, results, concerns, and next steps

Protocol: first 16,000 rows = training pool, last 4,000 = test (used once, in phaseD).
Tuning: fixed-seed random 12,000 train / 4,000 validation split of the pool.

Additional focused exploration (separate from the original phases):
- The validation-only runner is code/explore522.py. It reads exactly the first 16,000 CSV rows until the selected settings and repeated validation analyses are locked; only then does its test stage read rows 16,001-20,000 and the existing results/final_arrays.npz.
- UCI Letter Recognition was fetched from https://archive.ics.uci.edu/static/public/59/letter+recognition.zip and stored locally as data/letter-recognition.csv (ignored by git; CC BY 4.0). It is the same 20,000-row dataset used by this study.
- Create the local environment with: python3 -m venv .venv522 && .venv522/bin/python -m pip install -r requirements-exploration522.txt
- Run: .venv522/bin/python code/explore522.py --stage all --repeats 20 --workers 10 --max-hours 8
- Exploration logs are under logs/exploration522/; generated summaries and records are under results/, and figures are under figures/.
- Experiment records use exploration522 names and preserve the original result files. Report figures are regenerated from saved data; `code/plot_highcap_learning_curve.py` updates figures 10--12, and the completed repeated runner generates figures 13--14. The original scripts' legacy hardcoded paths are unchanged.
- The final paired validation repeats are in code/repeat522.py. They use five shared stratified 12,000/4,000 splits, repeat the original seven training sizes and locked model configurations, and never read the held-out rows. Launch with: .venv522/bin/python code/repeat522.py --repeats 5 --workers 6. Records/summary are written incrementally to results/exploration522_repeat522_*; the two repeated-analysis figures are written as figures/fig13_training_size_repeated.pdf and figures/fig14_locked_models_repeated.pdf when all MLP fits converge.
- Local virtual environments (.venv/ and .venv522/), downloaded data, and LaTeX auxiliary files are ignored by git.
