"""Matched degree-four replacements for degree-three explanatory analyses.

The script mirrors the original split, preprocessing, scoring, and repetition
protocols. Validation analyses read only the first 16,000 rows; the held-out
test rows are read only after validation outputs are complete and the locked
degree-four ridge configuration (degree=4, alpha=10) is fixed.
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import t as student_t
from sklearn.metrics import confusion_matrix
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import explore522 as base
import repeat522 as repeated

DATA = base.DEFAULT_DATA
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
OUT = "exploration522_degree4_followup"
MANIFEST = RESULTS / f"{OUT}_manifest.json"
RECORDS = RESULTS / f"{OUT}_records.jsonl"
CURVE_CSV = RESULTS / f"{OUT}_learning_curve.csv"
IMPORTANCE_CSV = RESULTS / f"{OUT}_permutation_importance.csv"
FULL_PERLETTER_CSV = RESULTS / f"{OUT}_per_letter_full_pool.csv"
REPEAT_PERLETTER_CSV = RESULTS / f"{OUT}_per_letter_five_splits.csv"
TEST_SUMMARY = RESULTS / f"{OUT}_test_summary.json"
CURVE_FIG = FIGURES / "fig17_degree4_ridge_learning_curve.pdf"
IMPORTANCE_FIG = FIGURES / "fig18_degree4_permutation_importance.pdf"

DEGREE = 4
ALPHA = 10.0
SIZES = repeated.TRAIN_SIZES
N_REPEATS = 5
SEED = 522
T975_DF4 = float(student_t.ppf(0.975, df=4))


def digest_pool(X: np.ndarray, y: np.ndarray, names: list[str]) -> str:
    h = hashlib.sha256()
    h.update(json.dumps(names, separators=(",", ":")).encode())
    h.update(np.asarray(X, dtype="<f8").tobytes(order="C"))
    h.update("\0".join(map(str, y)).encode())
    return h.hexdigest()


def append_record(row: dict[str, Any]) -> None:
    with RECORDS.open("a") as stream:
        stream.write(json.dumps(row, allow_nan=False) + "\n")
        stream.flush()


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fit_poly_predict(X_train: np.ndarray, y_train: np.ndarray,
                     X_eval: np.ndarray, classes: np.ndarray) -> np.ndarray:
    """Use the project's raw scaler -> polynomial map -> expanded scaler pipeline."""
    raw_scaler = StandardScaler().fit(X_train)
    Xtr = raw_scaler.transform(X_train)
    Xev = raw_scaler.transform(X_eval)
    poly = PolynomialFeatures(degree=DEGREE, include_bias=False)
    Xtr = poly.fit_transform(Xtr)
    Xev = poly.transform(Xev)
    expanded_scaler = StandardScaler().fit(Xtr)
    Xtr = expanded_scaler.transform(Xtr)
    Xev = expanded_scaler.transform(Xev)
    target = (y_train[:, None] == classes[None, :]).astype(float)
    model = Ridge(alpha=ALPHA).fit(Xtr, target)
    return classes[model.predict(Xev).argmax(axis=1)]


def metrics_by_letter(y_true: np.ndarray, y_pred: np.ndarray,
                      classes: np.ndarray) -> tuple[np.ndarray, list[dict[str, Any]]]:
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    rows = []
    for i, label in enumerate(classes):
        tp = int(cm[i, i])
        support = int(cm[i, :].sum())
        predicted = int(cm[:, i].sum())
        precision = tp / predicted if predicted else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        rows.append({"letter": str(label), "precision": precision, "recall": recall,
                     "f1": f1, "support": support})
    return cm, rows


def summarize_curve(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output = []
    for size in SIZES:
        vals = np.asarray([r["validation_accuracy"] for r in rows
                           if r["train_size"] == size], dtype=float)
        mean, sd = float(vals.mean()), float(vals.std(ddof=1))
        half = T975_DF4 * sd / np.sqrt(len(vals))
        output.append({"train_size": size, "n_splits": len(vals), "mean_accuracy": mean,
                       "sd_accuracy": sd, "ci95_t_low": max(0.0, mean - half),
                       "ci95_t_high": min(1.0, mean + half),
                       "split_accuracies": json.dumps(vals.tolist())})
    return output


def plot_curve(rows: list[dict[str, Any]]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sizes = np.asarray([r["train_size"] for r in rows])
    means = np.asarray([r["mean_accuracy"] for r in rows])
    lower = means - np.asarray([r["ci95_t_low"] for r in rows])
    upper = np.asarray([r["ci95_t_high"] for r in rows]) - means
    fig, ax = plt.subplots(figsize=(5.0, 3.2))
    ax.errorbar(sizes, means, yerr=np.vstack((lower, upper)), marker="o", capsize=3)
    ax.set_xscale("log", base=2)
    ax.set_xticks(sizes, [f"{n:,}" for n in sizes])
    ax.set_xlabel("Training examples")
    ax.set_ylabel("Validation accuracy")
    ax.set_title("Degree-four polynomial ridge (five shared splits)")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(CURVE_FIG)
    plt.close(fig)


def summarize_importance(rows: list[dict[str, Any]], feature_names: list[str]) -> list[dict[str, Any]]:
    output = []
    for feature in feature_names:
        vals = np.asarray([r["importance_mean"] for r in rows
                           if r["feature"] == feature], dtype=float)
        mean, sd = float(vals.mean()), float(vals.std(ddof=1))
        half = T975_DF4 * sd / np.sqrt(len(vals))
        output.append({"model": "Polynomial ridge, degree 4", "feature": feature,
                       "n_splits": len(vals), "mean_accuracy_drop": mean,
                       "sd_across_splits": sd, "ci95_t_low": mean - half,
                       "ci95_t_high": mean + half})
    return output


def plot_importance(d4_rows: list[dict[str, Any]], feature_names: list[str]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    values: dict[tuple[str, str], list[float]] = {}
    for path, family_map in (
        (RESULTS / "exploration522_features.csv",
         {"rbf_repeat": "RBF SVM", "poly_ridge": "Polynomial ridge, degree 3"}),
        (RESULTS / "exploration522_mlp_longcap_features.csv",
         {"mlp_long_repeat": "MLP 64--64"}),
    ):
        with path.open() as stream:
            for row in csv.DictReader(stream):
                if row["family"] in family_map:
                    key = (family_map[row["family"]], row["feature"])
                    values.setdefault(key, []).append(float(row["importance_mean"]))
    for row in d4_rows:
        key = ("Polynomial ridge, degree 4", row["feature"])
        values.setdefault(key, []).append(float(row["importance_mean"]))

    # Match the earlier feature-comparison figure while substituting the new degree-four fit.
    families = ["RBF SVM", "Polynomial ridge, degree 4", "MLP 64--64"]
    means, cis = {}, {}
    for family in families:
        for feature in feature_names:
            arr = np.asarray(values.get((family, feature), []), dtype=float)
            if len(arr):
                means[(family, feature)] = float(arr.mean())
                cis[(family, feature)] = float(T975_DF4 * arr.std(ddof=1) / np.sqrt(len(arr)))
    ordered = sorted(feature_names,
                     key=lambda f: max(abs(means.get((fam, f), 0.0)) for fam in families))
    yloc = np.arange(len(ordered))
    fig, ax = plt.subplots(figsize=(7.1, 4.3))
    width = 0.25
    for i, family in enumerate(families):
        ax.barh(yloc + (i - 1) * width,
                [means.get((family, f), 0.0) for f in ordered], height=width,
                xerr=[cis.get((family, f), 0.0) for f in ordered], capsize=1.5,
                label=family)
    ax.set_yticks(yloc, ordered)
    ax.set_xlabel("Validation accuracy drop after feature permutation (mean and 95% t CI)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(pad=0.4)
    fig.savefig(IMPORTANCE_FIG)
    plt.close(fig)


def main() -> None:
    for path in (MANIFEST, RECORDS, CURVE_CSV, IMPORTANCE_CSV,
                 FULL_PERLETTER_CSV, REPEAT_PERLETTER_CSV, TEST_SUMMARY,
                 CURVE_FIG, IMPORTANCE_FIG):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite existing output: {path}")

    X, y, names = base.load_training_pool(DATA)
    classes = np.asarray(sorted(np.unique(y)))
    manifest = {
        "protocol": "matched degree-three replacement analyses",
        "dataset": str(DATA), "training_rows_read_before_lock": len(y),
        "training_pool_sha256": digest_pool(X, y, names), "degree": DEGREE,
        "alpha": ALPHA, "feature_importance": {
            "protocol": "same five 80/20 stratified splits and three shuffles per feature as degree-three importance",
            "seed": SEED, "splits": 5, "permutations_per_feature_per_split": 3,
            "test_rows_read": False},
        "learning_curve": {
            "protocol": "same five shared stratified 12k/4k splits and seven nested sizes as repeat522",
            "seed": SEED, "splits": N_REPEATS, "train_sizes": list(SIZES),
            "test_rows_read": False},
        "test": {"protocol": "locked post-selection fixed-test evaluation",
                 "full_pool_final_fit": True, "five_shared_12k_subset_fits": True,
                 "test_used_for_tuning": False},
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")

    curve_records: list[dict[str, Any]] = []
    importance_records: list[dict[str, Any]] = []
    config = {"degree": DEGREE, "alpha": ALPHA}
    print("Validation phase: degree-four permutation importance and training-size curve; test rows untouched.", flush=True)
    # Feature importance mirrors explore522's first five 80/20 repeats exactly.
    with threadpool_limits(limits=1):
        importance_splits = base.stratified_splits(y, n_splits=5, seed=SEED)
        job = {"kind": "poly_ridge", "config": config}
        for split_id, (itr, iva) in enumerate(importance_splits):
            record, feat_rows = base._evaluate(
                job, X[itr], y[itr], X[iva], y[iva], classes,
                split_id, SEED + split_id, names, do_importance=True)
            record["analysis"] = "permutation_importance"
            append_record(record)
            for item in feat_rows:
                append_record({"analysis": "permutation_importance", **item})
                importance_records.append(item)
            print(f"importance split {split_id + 1}/5: validation accuracy {record['val_accuracy']:.4f}", flush=True)

        # Learning-curve protocol mirrors repeat522's shared splits and nested samples.
        curve_splits = repeated.make_splits(y, n_splits=N_REPEATS, seed=SEED)
        for split_id, (outer_train, outer_valid) in enumerate(curve_splits):
            Xouter, youter = X[outer_train], y[outer_train]
            nested = repeated.nested_stratified_order(youter, SEED + split_id)
            for size in SIZES:
                chosen = nested[:size]
                row = repeated.fit_validation_job(
                    {"split": split_id, "model": "poly_ridge", "train_size": size,
                     "config": config, "analyses": ["learning_curve"]},
                    Xouter[chosen], youter[chosen], X[outer_valid], y[outer_valid],
                    classes, SEED + split_id)
                row["analysis"] = "learning_curve"
                append_record(row)
                curve_records.append(row)
            print(f"learning curve split {split_id + 1}/5 complete", flush=True)

    curve_summary = summarize_curve(curve_records)
    write_csv(CURVE_CSV, curve_summary)
    write_csv(IMPORTANCE_CSV, summarize_importance(importance_records, names))
    plot_curve(curve_summary)
    plot_importance(importance_records, names)

    # Only now read the locked held-out test rows. No selection or tuning follows.
    print("Validation complete and configuration locked; beginning fixed-test per-letter analysis.", flush=True)
    test_frame = base._load_test_rows(DATA)
    y_test = test_frame.pop("letter").astype(str).to_numpy()
    X_test = test_frame.to_numpy(dtype=float)
    full_predictions: np.ndarray
    with threadpool_limits(limits=1):
        full_predictions = fit_poly_predict(X, y, X_test, classes)
        full_cm, full_letter_rows = metrics_by_letter(y_test, full_predictions, classes)
        for row in full_letter_rows:
            row["model"] = "Polynomial ridge, degree 4"
        write_csv(FULL_PERLETTER_CSV, full_letter_rows)

        # Match the five post-selection 12k-subset test runs used for the paired comparison.
        repeat_splits = repeated.make_splits(y, n_splits=N_REPEATS, seed=SEED)
        repeat_letters: dict[str, list[tuple[float, float, float]]] = {str(c): [] for c in classes}
        repeat_confusions = []
        repeat_accuracies = []
        for split_id, (outer_train, _outer_valid) in enumerate(repeat_splits):
            Xouter, youter = X[outer_train], y[outer_train]
            nested = repeated.nested_stratified_order(youter, SEED + split_id)
            chosen = nested[:12000]
            pred = fit_poly_predict(Xouter[chosen], youter[chosen], X_test, classes)
            cm, rows = metrics_by_letter(y_test, pred, classes)
            repeat_confusions.append(cm.tolist())
            repeat_accuracies.append(float(np.mean(pred == y_test)))
            for row in rows:
                repeat_letters[row["letter"]].append((row["precision"], row["recall"], row["f1"]))
            print(f"fixed-test per-letter repeat {split_id + 1}/5: accuracy {np.mean(pred == y_test):.4f}", flush=True)

    repeated_rows = []
    for letter in classes:
        letter = str(letter)
        metrics = np.asarray(repeat_letters[letter], dtype=float)
        item = {"letter": letter, "support": int(np.sum(y_test == letter))}
        for j, name in enumerate(("precision", "recall", "f1")):
            vals = metrics[:, j]
            mean, sd = float(vals.mean()), float(vals.std(ddof=1))
            half = T975_DF4 * sd / np.sqrt(N_REPEATS)
            item[f"{name}_mean"] = mean
            item[f"{name}_sd"] = sd
            item[f"{name}_ci95_t_low"] = max(0.0, mean - half)
            item[f"{name}_ci95_t_high"] = min(1.0, mean + half)
        repeated_rows.append(item)
    write_csv(REPEAT_PERLETTER_CSV, repeated_rows)

    pool_vectors = {tuple(row) for row in X}
    overlap = np.asarray([tuple(row) in pool_vectors for row in X_test], dtype=bool)
    summary = {
        "status": "complete", "locked_config": config,
        "validation_test_rows_read": False, "test_rows_read_after_validation_complete": True,
        "test_rows": int(len(y_test)), "full_pool_test_accuracy": float(np.mean(full_predictions == y_test)),
        "full_pool_test_macro_f1": float(np.mean([r["f1"] for r in full_letter_rows])),
        "full_pool_overlap_n": int(overlap.sum()), "full_pool_overlap_accuracy": float(np.mean(full_predictions[overlap] == y_test[overlap])),
        "full_pool_no_overlap_n": int((~overlap).sum()), "full_pool_no_overlap_accuracy": float(np.mean(full_predictions[~overlap] == y_test[~overlap])),
        "full_pool_confusion_matrix": full_cm.tolist(),
            "five_subset_test_accuracies": repeat_accuracies,
        "five_subset_test_confusion_matrices": repeat_confusions,
        "curve_summary": curve_summary,
        "files": {"curve_csv": str(CURVE_CSV.relative_to(ROOT)),
                  "importance_csv": str(IMPORTANCE_CSV.relative_to(ROOT)),
                  "full_pool_per_letter_csv": str(FULL_PERLETTER_CSV.relative_to(ROOT)),
                  "five_split_per_letter_csv": str(REPEAT_PERLETTER_CSV.relative_to(ROOT)),
                  "curve_figure": str(CURVE_FIG.relative_to(ROOT)),
                  "importance_figure": str(IMPORTANCE_FIG.relative_to(ROOT))},
    }
    TEST_SUMMARY.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: summary[k] for k in (
        "status", "full_pool_test_accuracy", "full_pool_no_overlap_accuracy",
        "five_subset_test_accuracies")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
