"""Five paired, high-cap validation repetitions for the locked Letter Recognition study.

This runner reads only the first 16,000 rows. It repeats the existing seven-point
training-size analysis and evaluates the already-locked final model configurations
on the same five stratified 12,000/4,000 splits. No setting is selected or tuned.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any
import sys

import numpy as np
from joblib import Parallel, delayed
from sklearn.linear_model import LinearRegression, LogisticRegression, Perceptron, Ridge
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parent))
import explore522 as base

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
RECORDS_PATH = RESULTS / "exploration522_repeat522_records.jsonl"
SUMMARY_PATH = RESULTS / "exploration522_repeat522_summary.json"
MANIFEST_PATH = RESULTS / "exploration522_repeat522_manifest.json"
CSV_PATH = RESULTS / "exploration522_repeat522_summary.csv"
CURVE_FIGURE = FIGURES / "fig13_training_size_repeated.pdf"
MODEL_FIGURE = FIGURES / "fig14_locked_models_repeated.pdf"

TRAIN_SIZES = (250, 500, 1000, 2000, 4000, 8000, 12000)
N_SPLITS = 5
TEST_FRACTION = 0.25  # 12,000 training examples and 4,000 validation examples.
MAX_ITER = 1000
T_975_DF4 = 2.7764451051977987

# Frozen from the original project selection. These are not selected again here.
CURVE_CONFIGS: dict[str, dict[str, Any]] = {
    "ridge": {"alpha": 10.0},
    "poly_ridge": {"degree": 3, "alpha": 1.0},
    "logistic": {"penalty": "l2", "C": 10.0},
    "rbf_svm": {"C": 10.0, "gamma": 0.1},
    # Preserve the original training-size curve's default learning rate/L2.
    "mlp_curve": {"layers": [64, 64], "lr": 1e-3, "alpha": 1e-4,
                   "batch_size": "auto", "max_iter": MAX_ITER},
}
FINAL_CONFIGS: dict[str, dict[str, Any]] = {
    "ols": {},
    "ridge": {"alpha": 10.0},
    "poly_ridge": {"degree": 3, "alpha": 1.0},
    "logistic": {"penalty": "l2", "C": 10.0},
    "perceptron": {"epochs": 10},
    "linear_svm": {"C": 1.0},
    "poly_svm": {"degree": 4, "C": 1.0, "coef0": 1.0},
    "rbf_svm": {"C": 10.0, "gamma": 0.1},
    "mlp_simple": {"layers": [16], "lr": 0.01, "alpha": 0.1,
                    "batch_size": "auto", "max_iter": MAX_ITER},
    "mlp_medium": {"layers": [64, 64], "lr": 0.01, "alpha": 0.1,
                    "batch_size": "auto", "max_iter": MAX_ITER},
    "mlp_deep": {"layers": [128, 128, 128, 128], "lr": 0.01, "alpha": 0.1,
                  "batch_size": "auto", "max_iter": MAX_ITER},
}
CURVE_ORDER = ("ridge", "poly_ridge", "logistic", "rbf_svm", "mlp_curve")
FINAL_ORDER = tuple(FINAL_CONFIGS)
DISPLAY_NAMES = {
    "ols": "OLS linear regression",
    "ridge": "Ridge regression",
    "poly_ridge": "Polynomial ridge (degree 3)",
    "logistic": "Logistic regression",
    "perceptron": "Perceptron",
    "linear_svm": "Linear SVM",
    "poly_svm": "Polynomial SVM (degree 4)",
    "rbf_svm": "RBF SVM",
    "mlp_simple": "MLP simple",
    "mlp_medium": "MLP medium",
    "mlp_deep": "MLP deep",
    "mlp_curve": "MLP 64–64 (training-size setting)",
}


def load_pool(path: str | Path) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Load the training pool through the existing reader, which parses only 16k rows."""
    return base.load_training_pool(path)


def make_splits(y: np.ndarray, n_splits: int = N_SPLITS,
                seed: int = 522) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return deterministic, shared stratified 12k/4k splits of the training pool."""
    splitter = StratifiedShuffleSplit(n_splits=n_splits, test_size=TEST_FRACTION,
                                      random_state=seed)
    return [(train, valid) for train, valid in splitter.split(np.zeros(len(y)), y)]


def nested_stratified_order(y: np.ndarray, seed: int) -> np.ndarray:
    """Make a nested, approximately class-balanced ordering of training indices."""
    rng = np.random.RandomState(seed)
    per_class = [rng.permutation(np.flatnonzero(y == label))
                 for label in sorted(np.unique(y))]
    class_order = rng.permutation(len(per_class))
    order: list[int] = []
    for depth in range(max(map(len, per_class))):
        for class_index in class_order:
            if depth < len(per_class[class_index]):
                order.append(int(per_class[class_index][depth]))
    return np.asarray(order, dtype=int)


def _config_key(config: dict[str, Any]) -> str:
    return json.dumps(config, sort_keys=True, separators=(",", ":"))


def _job_key(job: dict[str, Any]) -> tuple[Any, ...]:
    return (job["split"], job["model"], job["train_size"], _config_key(job["config"]))


def build_jobs(n_splits: int = N_SPLITS) -> list[dict[str, Any]]:
    """Build curve and final-config jobs, de-duplicating identical full-size fits."""
    jobs: dict[tuple[Any, ...], dict[str, Any]] = {}
    for split in range(n_splits):
        for model in CURVE_ORDER:
            for size in TRAIN_SIZES:
                job = {"split": split, "model": model, "train_size": size,
                       "config": dict(CURVE_CONFIGS[model]),
                       "analyses": ["learning_curve"]}
                key = _job_key(job)
                if key in jobs:
                    jobs[key]["analyses"].append("learning_curve")
                else:
                    jobs[key] = job
        for model, config in FINAL_CONFIGS.items():
            job = {"split": split, "model": model, "train_size": 12000,
                   "config": dict(config), "analyses": ["final_validation"]}
            key = _job_key(job)
            if key in jobs:
                jobs[key]["analyses"].append("final_validation")
            else:
                jobs[key] = job
    return list(jobs.values())


def _model_for(model_name: str, config: dict[str, Any], seed: int):
    if model_name == "ols":
        return LinearRegression()
    if model_name in ("ridge", "poly_ridge"):
        return Ridge(alpha=float(config["alpha"]))
    if model_name == "logistic":
        return LogisticRegression(C=float(config["C"]), penalty=config["penalty"], max_iter=1000)
    if model_name == "perceptron":
        return Perceptron(max_iter=int(config["epochs"]), tol=None, random_state=seed)
    if model_name == "linear_svm":
        return SVC(kernel="linear", C=float(config["C"]), max_iter=2000000, cache_size=300)
    if model_name == "poly_svm":
        return SVC(kernel="poly", degree=int(config["degree"]), coef0=float(config["coef0"]),
                   C=float(config["C"]), cache_size=300)
    if model_name == "rbf_svm":
        return SVC(kernel="rbf", C=float(config["C"]), gamma=float(config["gamma"]), cache_size=300)
    if model_name.startswith("mlp"):
        return MLPClassifier(hidden_layer_sizes=tuple(config["layers"]),
                             learning_rate_init=float(config["lr"]), alpha=float(config["alpha"]),
                             batch_size=config["batch_size"], max_iter=int(config["max_iter"]),
                             random_state=seed)
    raise ValueError(f"Unknown model configuration: {model_name}")


def fit_validation_job(job: dict[str, Any], X_train: np.ndarray, y_train: np.ndarray,
                       X_valid: np.ndarray, y_valid: np.ndarray, classes: np.ndarray,
                       seed: int) -> dict[str, Any]:
    """Fit one frozen configuration with all preprocessing learned from training rows."""
    scaler = StandardScaler().fit(X_train)
    Xtr = scaler.transform(X_train)
    Xva = scaler.transform(X_valid)
    model_name, config = job["model"], job["config"]
    poly = None
    poly_scaler = None
    if model_name == "poly_ridge":
        poly = PolynomialFeatures(degree=int(config["degree"]), include_bias=False)
        Xtr = poly.fit_transform(Xtr)
        Xva = poly.transform(Xva)
        poly_scaler = StandardScaler().fit(Xtr)
        Xtr = poly_scaler.transform(Xtr)
        Xva = poly_scaler.transform(Xva)

    model = _model_for(model_name, config, seed)
    t0 = time.perf_counter()
    if model_name in ("ols", "ridge", "poly_ridge"):
        targets = (y_train[:, None] == classes[None, :]).astype(float)
        model.fit(Xtr, targets)
        predictions = classes[model.predict(Xva).argmax(axis=1)]
    else:
        model.fit(Xtr, y_train)
        predictions = model.predict(Xva)
    fit_seconds = time.perf_counter() - t0
    n_iter = getattr(model, "n_iter_", None)
    if isinstance(n_iter, np.ndarray):
        if n_iter.size == 1:
            n_iter = int(n_iter.reshape(-1)[0])
        else:
            n_iter = {"n_classifiers": int(n_iter.size),
                      "sum": int(n_iter.sum()), "max": int(n_iter.max())}
    elif n_iter is not None and np.isscalar(n_iter):
        n_iter = int(n_iter)
    hit_cap = bool(model.n_iter_ >= int(config["max_iter"])) if model_name.startswith("mlp") else None
    return {
        "id": f"{job['split']}|{job['model']}|{job['train_size']}|{_config_key(config)}",
        "split": int(job["split"]), "seed": int(seed), "model": model_name,
        "display_name": DISPLAY_NAMES[model_name], "train_size": int(job["train_size"]),
        "config": config, "analyses": job["analyses"],
        "validation_accuracy": float(accuracy_score(y_valid, predictions)),
        "fit_seconds_wall": float(fit_seconds), "n_iter": n_iter,
        "hit_max_iter": hit_cap,
    }


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _append_record(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        stream.write(json.dumps(row, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def _training_digest(X: np.ndarray, y: np.ndarray, feature_names: list[str]) -> str:
    digest = hashlib.sha256()
    digest.update(json.dumps(feature_names, separators=(",", ":")).encode())
    digest.update(np.asarray(X, dtype="<f8").tobytes(order="C"))
    digest.update("\0".join(map(str, y)).encode())
    return digest.hexdigest()


def _summary_rows(records: list[dict[str, Any]], field: str) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, int], list[float]] = defaultdict(list)
    for row in records:
        if field == "learning_curve" and field in row["analyses"]:
            grouped[(row["model"], row["train_size"])].append(row["validation_accuracy"])
        elif field == "final_validation" and field in row["analyses"]:
            grouped[(row["model"], row["train_size"])].append(row["validation_accuracy"])
    output = []
    for (model, size), values in sorted(grouped.items()):
        arr = np.asarray(values, dtype=float)
        sd = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
        sem = sd / np.sqrt(len(arr))
        output.append({
            "model": model, "display_name": DISPLAY_NAMES[model], "train_size": size,
            "n_splits": int(len(arr)), "mean_accuracy": float(arr.mean()),
            "sd_accuracy": sd,
            "ci95_t_low": (float(max(0.0, arr.mean() - T_975_DF4 * sem))
                           if len(arr) == N_SPLITS else None),
            "ci95_t_high": (float(min(1.0, arr.mean() + T_975_DF4 * sem))
                            if len(arr) == N_SPLITS else None),
            "split_accuracies": arr.tolist(),
        })
    return output


def summarize(records: list[dict[str, Any]], manifest: dict[str, Any],
              wall_seconds: float, status: str) -> dict[str, Any]:
    curves = _summary_rows(records, "learning_curve")
    final = _summary_rows(records, "final_validation")
    capped_mlp_fits = sum(bool(row.get("hit_max_iter")) for row in records
                          if row["model"].startswith("mlp"))
    if status == "complete" and capped_mlp_fits:
        status = "needs_mlp_cap_followup"
    return {
        "status": status,
        "protocol": "Five shared stratified 12,000/4,000 splits of the 16,000-row training pool.",
        "held_out_test_rows_read": False,
        "configurations_retuned": False,
        "mlp_max_iter": MAX_ITER,
        "training_pool_sha256": manifest["training_pool_sha256"],
        "n_splits": manifest["n_splits"], "seed": manifest["seed"],
        "expected_fits": manifest["expected_fits"], "completed_fits": len(records),
        "capped_mlp_fits": int(capped_mlp_fits),
        "all_mlp_converged": capped_mlp_fits == 0,
        "wall_seconds": float(wall_seconds),
        "learning_curve": curves, "final_validation": final,
        "notes": [
            "Learning-size settings match the original Phase E; only the split repetitions and MLP iteration ceiling changed.",
            "All feature transformations and scalers are fitted using each fit's training subset only.",
            "Intervals describe variability across five paired validation splits, not held-out test uncertainty.",
            "Split trials reuse portions of the same training pool and are descriptive rather than independent samples.",
        ],
    }


def save_plots(summary: dict[str, Any], figures_dir: Path = FIGURES) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 12, "axes.labelsize": 12,
                         "xtick.labelsize": 11, "ytick.labelsize": 11,
                         "legend.fontsize": 10})
    figures_dir.mkdir(parents=True, exist_ok=True)
    curve_rows = summary["learning_curve"]
    fig, ax = plt.subplots(figsize=(7.4, 4.8))
    for model in CURVE_ORDER:
        rows = sorted((r for r in curve_rows if r["model"] == model), key=lambda r: r["train_size"])
        means = np.asarray([r["mean_accuracy"] for r in rows])
        lower = np.asarray([r["ci95_t_low"] for r in rows])
        upper = np.asarray([r["ci95_t_high"] for r in rows])
        ax.errorbar([r["train_size"] for r in rows], [r["mean_accuracy"] for r in rows],
                    yerr=np.vstack((means - lower, upper - means)), marker="o", capsize=3,
                    linewidth=1.5, label=DISPLAY_NAMES[model])
    ax.set_xscale("log", base=2)
    ax.set_xticks(TRAIN_SIZES, [str(n) for n in TRAIN_SIZES])
    ax.set_xlabel("training examples")
    ax.set_ylabel("validation accuracy")
    ax.set_ylim(0.45, 1.0)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(figures_dir / CURVE_FIGURE.name)
    plt.close(fig)

    rows = [r for r in summary["final_validation"] if r["model"] in FINAL_ORDER]
    rows.sort(key=lambda r: FINAL_ORDER.index(r["model"]))
    fig, ax = plt.subplots(figsize=(10.0, 4.8))
    x = np.arange(len(rows))
    means = np.asarray([r["mean_accuracy"] for r in rows])
    lower = np.asarray([r["ci95_t_low"] for r in rows])
    upper = np.asarray([r["ci95_t_high"] for r in rows])
    ax.bar(x, [r["mean_accuracy"] for r in rows],
           yerr=np.vstack((means - lower, upper - means)), capsize=3, color="#527c9e")
    ax.set_xticks(x, [DISPLAY_NAMES[r["model"]] for r in rows], rotation=35, ha="right")
    ax.set_ylabel("validation accuracy")
    ax.set_ylim(0.4, 1.0)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(figures_dir / MODEL_FIGURE.name)
    plt.close(fig)


def run(args: argparse.Namespace) -> dict[str, Any]:
    X, y, feature_names = load_pool(args.data)
    digest = _training_digest(X, y, feature_names)
    jobs = build_jobs(args.repeats)
    manifest = {
        "protocol": "repeat522-v1", "training_pool_sha256": digest,
        "training_rows": len(y), "feature_names": feature_names,
        "n_splits": args.repeats, "seed": args.seed, "workers": args.workers,
        "test_fraction": TEST_FRACTION, "train_sizes": list(TRAIN_SIZES),
        "mlp_max_iter": MAX_ITER, "expected_fits": len(jobs),
        "curve_configs": CURVE_CONFIGS, "final_configs": FINAL_CONFIGS,
        "test_rows_read": False,
    }
    if MANIFEST_PATH.exists():
        previous = json.loads(MANIFEST_PATH.read_text())
        for key in ("protocol", "training_pool_sha256", "n_splits", "seed", "train_sizes",
                    "mlp_max_iter", "expected_fits", "curve_configs", "final_configs"):
            if previous.get(key) != manifest.get(key):
                raise ValueError(f"Existing repeated-run manifest differs for {key}; use a new output name")
    else:
        _write_json(MANIFEST_PATH, manifest)

    records = _read_jsonl(RECORDS_PATH)
    done = {r["id"] for r in records}
    splits = make_splits(y, n_splits=args.repeats, seed=args.seed)
    classes = np.asarray(sorted(np.unique(y)))
    pending: list[tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]] = []
    for split_id, (train_idx, valid_idx) in enumerate(splits):
        X_outer, y_outer = X[train_idx], y[train_idx]
        nested = nested_stratified_order(y_outer, args.seed + split_id)
        Xva, yva = X[valid_idx], y[valid_idx]
        for job in (j for j in jobs if j["split"] == split_id):
            # The ID includes model/config/size and split; keep construction identical to record IDs.
            rid = f"{split_id}|{job['model']}|{job['train_size']}|{_config_key(job['config'])}"
            if rid in done:
                continue
            positions = nested[:job["train_size"]]
            pending.append((job, X_outer[positions], y_outer[positions], Xva, yva,
                            args.seed + split_id))

    print(f"repeat522: {len(pending)} fits pending of {len(jobs)}; {args.repeats} shared 12k/4k splits; test rows untouched", flush=True)
    start = time.monotonic()
    if pending:
        with threadpool_limits(limits=1):
            results = Parallel(n_jobs=args.workers, prefer="threads", return_as="generator_unordered")(
                delayed(fit_validation_job)(job, Xtr, ytr, Xva, yva, classes, seed)
                for job, Xtr, ytr, Xva, yva, seed in pending
            )
            for row in results:
                _append_record(RECORDS_PATH, row)
                records.append(row)
                done.add(row["id"])
                print(f"completed {len(done)}/{len(jobs)} {row['model']} split={row['split']} n={row['train_size']} val={row['validation_accuracy']:.4f} n_iter={row['n_iter']} capped={row['hit_max_iter']}", flush=True)

    expected_ids = {f"{j['split']}|{j['model']}|{j['train_size']}|{_config_key(j['config'])}" for j in jobs}
    complete = expected_ids.issubset(done)
    summary = summarize(records, manifest, time.monotonic() - start,
                        "complete" if complete else "incomplete")
    _write_json(SUMMARY_PATH, summary)
    if complete and summary["all_mlp_converged"]:
        csv_rows = []
        for analysis, items in (("learning_curve", summary["learning_curve"]),
                                ("final_validation", summary["final_validation"])):
            csv_rows.extend({"analysis": analysis, **{k: r[k] for k in (
                "model", "display_name", "train_size", "n_splits", "mean_accuracy",
                "sd_accuracy", "ci95_t_low", "ci95_t_high")}} for r in items)
        with CSV_PATH.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(csv_rows[0]))
            writer.writeheader()
            writer.writerows(csv_rows)
        save_plots(summary)
    print(f"repeat522 {summary['status']}: {len(done)}/{len(jobs)} fits; capped MLP fits={summary['capped_mlp_fits']}; {summary['wall_seconds']/60:.1f} min; test rows untouched", flush=True)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=base.DEFAULT_DATA)
    parser.add_argument("--repeats", type=int, default=N_SPLITS)
    parser.add_argument("--seed", type=int, default=522)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.repeats != N_SPLITS:
        parser.error("this run is specified for exactly five paired repetitions")
    if not 1 <= args.workers <= 10:
        parser.error("--workers must be between 1 and 10")
    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
