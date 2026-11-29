"""Focused, resumable Letter Recognition exploration (validation first, test last)."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

warnings.filterwarnings("ignore", category=ConvergenceWarning)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "data" / "letter-recognition.csv"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
RECORDS_PATH = RESULTS / "exploration522_records.jsonl"
SUMMARY_PATH = RESULTS / "exploration522_summary.json"
PER_LETTER_PATH = RESULTS / "exploration522_per_letter.csv"
FEATURES_PATH = RESULTS / "exploration522_features.csv"
TIMING_PATH = RESULTS / "exploration522_timing.csv"
SCREEN_C = [0.1, 1, 3, 10, 30, 100, 300]
SCREEN_GAMMA = [0.003, 0.01, 0.03, 0.1, 0.3, 0.6, 1.0]
SCREEN_LR = [3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 5e-2]
SCREEN_ALPHA = [1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1.0]
CAPACITY_LAYERS = [(58,), (32, 32), (22, 22, 22, 22), (160,), (64, 64), (41, 41, 41, 41)]
EXPECTED_COLUMNS = ["letter", "x-box", "y-box", "width", "high", "onpix", "x-bar", "y-bar",
                    "x2bar", "y2bar", "xybar", "x2ybr", "xy2br", "x-ege", "xegvy", "y-ege", "yegvx"]
MANIFEST_PATH = RESULTS / "exploration522_manifest.json"


def load_training_pool(path: str | Path) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Read only the first 16,000 rows, so tuning cannot inspect the test rows."""
    # This structural byte count verifies dataset size without parsing/loading any test values.
    _require_dataset_rows(path)
    frame = pd.read_csv(path, nrows=16000)
    if list(frame.columns) != EXPECTED_COLUMNS or len(frame) != 16000:
        raise ValueError("Expected the canonical Letter Recognition header and 16,000 training-pool rows")
    y = frame.pop("letter").astype(str).to_numpy()
    names = list(frame.columns)
    X = frame.to_numpy(dtype=float)
    if X.ndim != 2 or X.shape[1] != 16 or not np.isfinite(X).all():
        raise ValueError("Letter Recognition must contain 16 finite numeric features")
    if set(y) != set("ABCDEFGHIJKLMNOPQRSTUVWXYZ"):
        raise ValueError("The 16,000-row training pool must contain all 26 letter classes")
    return X, y, names


def _require_dataset_rows(path: str | Path, minimum: int = 20000) -> None:
    """Count CSV records as bytes only; do not parse labels/features beyond the training pool."""
    newline_count = 0
    last_byte = b""
    with Path(path).open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            newline_count += chunk.count(b"\n")
            last_byte = chunk[-1:]
    records_including_header = newline_count + int(bool(last_byte) and last_byte != b"\n")
    if records_including_header < minimum + 1:
        raise ValueError(f"Expected at least {minimum:,} Letter Recognition rows")


def _make_manifest(X: np.ndarray, y: np.ndarray, names: list[str], args: argparse.Namespace,
                   poly_alphas: dict[int, float] | None = None) -> dict[str, Any]:
    digest = hashlib.sha256()
    digest.update(json.dumps(names, separators=(",", ":")).encode())
    digest.update(np.asarray(X, dtype="<f8").tobytes(order="C"))
    digest.update("\0".join(map(str, y)).encode())
    return {
        "protocol": "exploration522-v2", "training_pool_sha256": digest.hexdigest(),
        "training_rows": int(len(y)), "feature_names": names, "classes": sorted(set(map(str, y))),
        "seed": int(args.seed), "repeats": int(args.repeats), "workers": int(args.workers),
        "screen_C": SCREEN_C, "screen_gamma": SCREEN_GAMMA,
        "screen_lr": SCREEN_LR, "screen_alpha": SCREEN_ALPHA,
        "capacity_layers": [list(layer) for layer in CAPACITY_LAYERS],
        "poly_alphas": poly_alphas,
    }


def _ensure_manifest(path: Path, manifest: dict[str, Any]) -> None:
    if path.exists():
        if json.loads(path.read_text()) != manifest:
            raise ValueError(f"Existing exploration manifest does not match this run: {path}")
        return
    _write_json(path, manifest)


def _validation_complete(expected_ids: set[str], actual_ids: set[str]) -> bool:
    return expected_ids.issubset(actual_ids)


def parameter_count(hidden_layers: tuple[int, ...] | list[int], input_dim: int = 16,
                    n_classes: int = 26) -> int:
    """Count MLP weights and biases, including the classifier output layer."""
    previous = input_dim
    total = 0
    for width in hidden_layers:
        if int(width) <= 0:
            raise ValueError("Hidden-layer widths must be positive")
        total += (previous + 1) * int(width)
        previous = int(width)
    return total + (previous + 1) * n_classes


def stratified_splits(y: np.ndarray, n_splits: int = 20, seed: int = 522) -> list[tuple[np.ndarray, np.ndarray]]:
    splitter = StratifiedShuffleSplit(n_splits=n_splits, test_size=0.2, random_state=seed)
    return [(train, valid) for train, valid in splitter.split(np.zeros(len(y)), y)]


def _best(records: list[dict[str, Any]], *, tie_keys: tuple[str, ...]) -> dict[str, Any]:
    top = max(row["val_accuracy"] for row in records)
    near = [row for row in records if row["val_accuracy"] >= top - 0.001]
    def tie_value(row: dict[str, Any], key: str) -> float:
        reverse = key.startswith("-")
        value = float(row["config"][key[1:] if reverse else key])
        return -value if reverse else value
    return sorted(near, key=lambda row: tuple(tie_value(row, k) for k in tie_keys))[0]


def select_repeated_configs(screen_records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Choose a compact set of strong and informative settings from screening grids."""
    rbf = [r for r in screen_records if r["kind"] == "rbf_screen"]
    mlp = [r for r in screen_records if r["kind"] == "mlp_screen"]
    if len(rbf) < 20 or len(mlp) < 20:
        raise ValueError("Both screening grids must be complete before repeated evaluation")
    rbf_best = _best(rbf, tie_keys=("C", "gamma"))
    rbf_cfgs = [rbf_best["config"]]
    c0, g0 = rbf_best["config"]["C"], rbf_best["config"]["gamma"]
    for predicate in (
        lambda c, g: c < c0,
        lambda c, g: c > c0,
        lambda c, g: g < g0,
        lambda c, g: g > g0,
    ):
        choices = [r for r in rbf if predicate(r["config"]["C"], r["config"]["gamma"])
                   and r["config"] not in rbf_cfgs]
        if choices:
            rbf_cfgs.append(_best(choices, tie_keys=("C", "gamma"))["config"])
    for r in sorted(rbf, key=lambda row: (-row["val_accuracy"], row["config"]["C"], row["config"]["gamma"])):
        if len(rbf_cfgs) >= 5:
            break
        if r["config"] not in rbf_cfgs:
            rbf_cfgs.append(r["config"])

    mlp_best = _best(mlp, tie_keys=("-alpha", "lr"))
    mlp_cfgs = [mlp_best["config"]]
    lr0, alpha0 = mlp_best["config"]["lr"], mlp_best["config"]["alpha"]
    defaults = min(mlp, key=lambda r: (abs(math.log10(r["config"]["lr"] / 1e-3))
                                      + abs(math.log10(r["config"]["alpha"] / 1e-4)),
                                      -r["val_accuracy"]))
    if defaults["config"] not in mlp_cfgs:
        mlp_cfgs.append(defaults["config"])
    for predicate in (
        lambda lr, alpha: lr < lr0,
        lambda lr, alpha: lr > lr0,
        lambda lr, alpha: alpha < alpha0,
        lambda lr, alpha: alpha > alpha0,
    ):
        choices = [r for r in mlp if predicate(r["config"]["lr"], r["config"]["alpha"])
                   and r["config"] not in mlp_cfgs]
        if choices:
            mlp_cfgs.append(_best(choices, tie_keys=("-alpha", "lr"))["config"])
    for r in sorted(mlp, key=lambda row: (-row["val_accuracy"], row["config"]["lr"], row["config"]["alpha"])):
        if len(mlp_cfgs) >= 6:
            break
        if r["config"] not in mlp_cfgs:
            mlp_cfgs.append(r["config"])
    return rbf_cfgs[:5], mlp_cfgs[:6]


def _record_id(kind: str, split: int | None, config: dict[str, Any]) -> str:
    suffix = ",".join(f"{k}={config[k]}" for k in sorted(config))
    return f"{kind}|split={split if split is not None else 'screen'}|{suffix}"


def _read_records(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    records = []
    with path.open() as stream:
        for line in stream:
            if line.strip():
                records.append(json.loads(line))
    return records


def _append_record(record: dict[str, Any], path: Path = RECORDS_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        stream.write(json.dumps(record, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def _screen_split(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    order = np.random.RandomState(0).permutation(16000)
    train, valid = order[:12000], order[12000:]
    return X[train], y[train], X[valid], y[valid]


def _evaluate(job: dict[str, Any], Xtr: np.ndarray, ytr: np.ndarray,
              Xva: np.ndarray, yva: np.ndarray, classes: np.ndarray,
              split: int | None, seed: int, feature_names: list[str],
              do_importance: bool = False) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    kind, cfg = job["kind"], job["config"]
    t0 = time.perf_counter()
    raw_scaler = StandardScaler().fit(Xtr)
    Str = raw_scaler.transform(Xtr)
    model = None
    poly = None
    poly_scaler = None
    if kind.startswith("rbf"):
        model = SVC(kernel="rbf", C=float(cfg["C"]), gamma=float(cfg["gamma"]), cache_size=300)
        model.fit(Str, ytr)
        predict = lambda A: model.predict(A)
        nfeat = Str.shape[1]
        nsv = int(model.n_support_.sum())
        params = None
    elif kind == "linear_svm_bench":
        model = SVC(kernel="linear", C=float(cfg["C"]), max_iter=2000000, cache_size=300)
        model.fit(Str, ytr)
        predict = lambda A: model.predict(A)
        nfeat = Str.shape[1]
        nsv = int(model.n_support_.sum())
        params = None
    elif kind == "logistic_bench":
        model = LogisticRegression(C=float(cfg["C"]), penalty=cfg["penalty"], max_iter=1000)
        model.fit(Str, ytr)
        predict = lambda A: model.predict(A)
        nfeat = Str.shape[1]
        nsv = None
        params = None
    elif kind.startswith("mlp") or kind == "capacity":
        layers = tuple(cfg["layers"])
        model = MLPClassifier(hidden_layer_sizes=layers,
                              learning_rate_init=float(cfg["lr"]), alpha=float(cfg["alpha"]),
                              batch_size=200, max_iter=int(cfg.get("max_iter", 150)), random_state=seed)
        model.fit(Str, ytr)
        predict = lambda A: model.predict(A)
        nfeat = Str.shape[1]
        nsv = None
        params = parameter_count(layers, Str.shape[1], len(classes))
    elif kind in ("poly_ridge", "poly_bench"):
        degree = int(cfg["degree"])
        poly = PolynomialFeatures(degree=degree, include_bias=False)
        Ptr = poly.fit_transform(Str)
        poly_scaler = StandardScaler().fit(Ptr)
        Ptr = poly_scaler.transform(Ptr)
        targets = (ytr[:, None] == classes[None, :]).astype(float)
        model = Ridge(alpha=float(cfg["alpha"])).fit(Ptr, targets)
        predict = lambda A: classes[model.predict(poly_scaler.transform(poly.transform(A))).argmax(axis=1)]
        nfeat = Ptr.shape[1]
        nsv = None
        params = None
    else:
        raise ValueError(f"Unknown experiment kind: {kind}")
    fit_sec = time.perf_counter() - t0
    t1 = time.perf_counter()
    Sva = raw_scaler.transform(Xva)
    if kind in ("poly_ridge", "poly_bench"):
        yhat = predict(Sva)
    else:
        yhat = predict(Sva)
    predict_sec = time.perf_counter() - t1
    if kind in ("poly_ridge", "poly_bench"):
        ytrain_hat = classes[model.predict(poly_scaler.transform(poly.transform(Str))).argmax(axis=1)]
    else:
        ytrain_hat = predict(Str)
    record = {
        "id": _record_id(kind, split, cfg), "kind": kind, "split": split,
        "seed": int(seed), "config": cfg, "val_accuracy": float(np.mean(yhat == yva)),
        "train_accuracy": float(np.mean(ytrain_hat == ytr)),
        "fit_seconds_wall": float(fit_sec), "predict_seconds_wall": float(predict_sec),
        "parameter_count": params, "feature_count": int(nfeat), "support_vector_count": nsv,
        "n_iter": int(model.n_iter_) if kind.startswith("mlp") or kind == "capacity" else None,
        "hit_max_iter": bool(model.n_iter_ >= int(cfg.get("max_iter", 150)))
                        if kind.startswith("mlp") or kind == "capacity" else None,
    }
    importance = []
    if do_importance:
        base_acc = record["val_accuracy"]
        rng = np.random.RandomState(seed + 901)
        for j, name in enumerate(feature_names):
            drops = []
            for rep in range(3):
                Xperm = Xva.copy()
                Xperm[:, j] = Xperm[rng.permutation(len(Xperm)), j]
                if kind == "poly_ridge":
                    pred = predict(raw_scaler.transform(Xperm))
                else:
                    pred = model.predict(raw_scaler.transform(Xperm))
                drops.append(base_acc - float(np.mean(pred == yva)))
            importance.append({"id": f"{_record_id(kind, split, cfg)}|feature={name}",
                               "family": kind, "split": split, "feature": name,
                               "importance_mean": float(np.mean(drops)),
                               "importance_sd": float(np.std(drops, ddof=1))})
    return record, importance


def _run_jobs(jobs: list[dict[str, Any]], Xtr: np.ndarray, ytr: np.ndarray,
              Xva: np.ndarray, yva: np.ndarray, classes: np.ndarray, split: int | None,
              seed: int, names: list[str], workers: int, done: set[str],
              importance: bool = False) -> list[dict[str, Any]]:
    pending = [j for j in jobs if _record_id(j["kind"], split, j["config"]) not in done]
    if not pending:
        return []
    results = Parallel(n_jobs=workers, prefer="threads", return_as="generator_unordered")(
        delayed(_evaluate)(job, Xtr, ytr, Xva, yva, classes, split, seed, names,
                          importance and split is not None and split < 5
                          and (job.get("importance", False)
                               or (job["kind"] == "poly_ridge" and int(job["config"]["degree"]) == 3)))
        for job in pending
    )
    completed = []
    for record, feature_rows in results:
        for row in feature_rows:
            _append_feature(row)
        _append_record(record)
        completed.append(record)
        print(f"completed {record['id']} val={record['val_accuracy']:.4f}", flush=True)
    return completed


def _append_feature(row: dict[str, Any]) -> None:
    FEATURES_PATH.parent.mkdir(parents=True, exist_ok=True)
    _append_unique_feature(row, FEATURES_PATH)


def _append_unique_feature(row: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    feature_id = row["id"]
    if path.exists():
        with path.open(newline="") as stream:
            if any(existing.get("id") == feature_id for existing in csv.DictReader(stream)):
                return
    new_file = not path.exists()
    with path.open("a", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        if new_file:
            writer.writeheader()
        writer.writerow(row)
        stream.flush()
        os.fsync(stream.fileno())


def _screen_jobs() -> list[dict[str, Any]]:
    jobs = []
    for C in SCREEN_C:
        for gamma in SCREEN_GAMMA:
            jobs.append({"kind": "rbf_screen", "config": {"C": C, "gamma": gamma}})
    for lr in SCREEN_LR:
        for alpha in SCREEN_ALPHA:
            jobs.append({"kind": "mlp_screen", "config": {"layers": [64, 64], "lr": lr, "alpha": alpha}})
    return jobs


def _existing_poly_alphas(path: Path = RESULTS / "phaseA.json") -> dict[int, float]:
    """Reuse the original sweep's per-degree selected penalties without per-split tuning."""
    if not path.exists():
        raise FileNotFoundError(f"Existing polynomial sweep is required: {path}")
    sweep = json.loads(path.read_text())
    selected = {}
    for degree in (1, 2, 3):
        rows = [row for row in sweep["ridge"] if int(row["degree"]) == degree]
        best = max(rows, key=lambda item: (round(float(item["val"]), 3), float(item["alpha"])))
        selected[degree] = float(best["alpha"])
    return selected


def _repeat_jobs(rbf_cfgs: list[dict[str, Any]], mlp_cfgs: list[dict[str, Any]],
                 best_mlp: dict[str, Any], poly_alphas: dict[int, float]) -> list[dict[str, Any]]:
    jobs = []
    jobs.extend({"kind": "rbf_repeat", "config": cfg, "importance": i == 0}
                for i, cfg in enumerate(rbf_cfgs))
    jobs.extend({"kind": "mlp_repeat", "config": {"layers": [64, 64], **cfg}, "importance": i == 0}
                for i, cfg in enumerate(mlp_cfgs))
    jobs.extend({"kind": "capacity", "config": {"layers": list(layers), **best_mlp}}
                for layers in CAPACITY_LAYERS)
    jobs.extend({"kind": "poly_ridge", "config": {"degree": d, "alpha": poly_alphas[d]}}
                for d in (1, 2, 3))
    unique = {}
    for job in jobs:
        unique[_record_id(job["kind"], None, job["config"])] = job
    return list(unique.values())


def _summarize(records: list[dict[str, Any]], args: argparse.Namespace,
               rbf_cfgs: list[dict[str, Any]], mlp_cfgs: list[dict[str, Any]]) -> dict[str, Any]:
    repeat_kinds = {"rbf_repeat", "mlp_repeat", "capacity", "poly_ridge"}
    repeated = [r for r in records if r["kind"] in repeat_kinds and r["split"] is not None]
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in repeated:
        groups.setdefault(row["kind"], []).append(row)
    metrics = {}
    for kind, rows in groups.items():
        for config in {json.dumps(r["config"], sort_keys=True) for r in rows}:
            subset = [r for r in rows if json.dumps(r["config"], sort_keys=True) == config]
            values = np.array([r["val_accuracy"] for r in subset])
            metrics[f"{kind}:{config}"] = {
                "n_splits": int(len(values)), "mean_accuracy": float(values.mean()),
                "sd_accuracy": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                "mean_fit_seconds_wall": float(np.mean([r["fit_seconds_wall"] for r in subset])),
                "mean_predict_seconds_wall": float(np.mean([r["predict_seconds_wall"] for r in subset])),
            }
    capacity = []
    for layers in CAPACITY_LAYERS:
        rows = [r for r in repeated if r["kind"] == "capacity" and r["config"]["layers"] == list(layers)]
        values = np.array([r["val_accuracy"] for r in rows])
        capacity.append({"layers": list(layers), "parameter_count": parameter_count(layers),
                         "n_splits": len(rows), "mean_accuracy": float(values.mean()) if len(values) else None,
                         "sd_accuracy": float(values.std(ddof=1)) if len(values) > 1 else None,
                         "mean_fit_seconds_wall": float(np.mean([r["fit_seconds_wall"] for r in rows])) if rows else None})
    poly = []
    for degree in (1, 2, 3):
        rows = [r for r in repeated if r["kind"] == "poly_ridge" and r["config"]["degree"] == degree]
        values = np.array([r["val_accuracy"] for r in rows])
        count = PolynomialFeatures(degree=degree, include_bias=False).fit(np.zeros((1, 16))).n_output_features_
        poly.append({"degree": degree, "alpha": rows[0]["config"]["alpha"] if rows else None,
                     "feature_count": int(count), "n_splits": len(rows),
                     "mean_accuracy": float(values.mean()) if len(values) else None,
                     "sd_accuracy": float(values.std(ddof=1)) if len(values) > 1 else None,
                     "mean_fit_seconds_wall": float(np.mean([r["fit_seconds_wall"] for r in rows])) if rows else None})
    summary = {
        "status": "incomplete", "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "data_rows_used_for_validation": 16000, "test_rows_read": False,
        "split_seed": args.seed, "n_splits": args.repeats, "workers": args.workers,
        "thread_limit_per_fit": 1, "selected_rbf_configs": rbf_cfgs,
        "selected_mlp_lr_alpha_configs": mlp_cfgs, "selected_mlp_lr_alpha": _best(
            [r for r in records if r["kind"] == "mlp_screen"], tie_keys=("-alpha", "lr"))["config"],
        "repeated_metrics": metrics, "matched_capacity": capacity, "polynomial_complexity": poly,
        "fit_count": len(records), "notes": [
            "Screening results use the original fixed 12,000/4,000 split and are single-split evidence.",
            "Repeated validation scores describe split variability for selected settings; their standard deviations are descriptive because splits overlap.",
            "Timing observed during concurrent screening/repetitions is diagnostic only; use the dedicated serial benchmark CSV for comparisons.",
        ],
    }
    return summary


def _write_json(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def _save_validation_figures(records: list[dict[str, Any]], summary: dict[str, Any], names: list[str]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    RESULTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    rbf = [r for r in records if r["kind"] == "rbf_screen"]
    mlp = [r for r in records if r["kind"] == "mlp_screen"]
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.2))
    for ax, rows, xkey, ykey, title in (
        (axes[0, 0], rbf, "gamma", "C", "RBF SVM screening, validation accuracy"),
        (axes[0, 1], mlp, "alpha", "lr", "MLP interaction screening, validation accuracy"),
    ):
        xs = sorted({r["config"][xkey] for r in rows})
        ys = sorted({r["config"][ykey] for r in rows})
        mat = np.array([[next(r["val_accuracy"] for r in rows
                              if r["config"][xkey] == x and r["config"][ykey] == y)
                         for x in xs] for y in ys])
        im = ax.imshow(mat, origin="lower", aspect="auto", cmap="viridis")
        ax.set_xticks(range(len(xs)), [f"{v:g}" for v in xs], rotation=45, ha="right")
        ax.set_yticks(range(len(ys)), [f"{v:g}" for v in ys])
        ax.set_xlabel(xkey)
        ax.set_ylabel(ykey)
        ax.set_title(title + " (single split)")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="accuracy")
    cap = summary["matched_capacity"]
    axes[1, 0].errorbar([r["parameter_count"] for r in cap], [r["mean_accuracy"] for r in cap],
                        yerr=[r["sd_accuracy"] for r in cap], fmt="o", capsize=3)
    for row in cap:
        axes[1, 0].annotate("×".join(map(str, row["layers"])),
                            (row["parameter_count"], row["mean_accuracy"]), xytext=(4, 4),
                            textcoords="offset points", fontsize=7)
    axes[1, 0].set_xscale("log")
    axes[1, 0].set_xlabel("MLP trainable parameter count (log scale)")
    axes[1, 0].set_ylabel("validation accuracy (mean ± split s.d.)")
    axes[1, 0].set_title("Matched MLP parameter budgets")
    poly = summary["polynomial_complexity"]
    ax = axes[1, 1]
    ax.plot([r["feature_count"] for r in poly], [r["mean_accuracy"] for r in poly], "o-")
    ax.set_xlabel("polynomial feature count")
    ax.set_ylabel("validation accuracy")
    ax2 = ax.twinx()
    serial_poly = pd.read_csv(TIMING_PATH) if TIMING_PATH.exists() else pd.DataFrame()
    if not serial_poly.empty:
        serial_poly = serial_poly[serial_poly["kind"] == "poly_bench"]
    means = serial_poly.groupby("config")["fit_seconds_wall"].mean().to_dict() if not serial_poly.empty else {}
    fit_means = []
    for row in poly:
        key = json.dumps({"degree": row["degree"], "alpha": row["alpha"]}, sort_keys=True)
        fit_means.append(means.get(key, np.nan))
    ax2.plot([r["feature_count"] for r in poly], fit_means, "s--", color="tab:red")
    ax2.set_ylabel("serial fit seconds (mean of 5)", color="tab:red")
    ax.set_title("Polynomial ridge complexity")
    fig.tight_layout()
    fig.savefig(FIGURES / "fig7_exploration522.pdf")
    plt.close(fig)

    if FEATURES_PATH.exists():
        fdf = pd.read_csv(FEATURES_PATH)
        if not fdf.empty:
            agg = fdf.groupby(["family", "feature"], as_index=False)["importance_mean"].mean()
            pivot = agg.pivot(index="feature", columns="family", values="importance_mean").fillna(0)
            order = pivot.abs().max(axis=1).sort_values().index
            fig, ax = plt.subplots(figsize=(8, 5))
            pivot.loc[order].plot.barh(ax=ax)
            ax.axvline(0, color="black", linewidth=0.6)
            ax.set_xlabel("validation accuracy drop after permuting feature")
            ax.set_ylabel("")
            ax.set_title("Validation permutation importance (representative models)")
            fig.tight_layout()
            fig.savefig(FIGURES / "fig8_features522.pdf")
            plt.close(fig)


def run_validation(args: argparse.Namespace) -> dict[str, Any]:
    X, y, names = load_training_pool(args.data)
    classes = np.array(sorted(np.unique(y)))
    poly_alphas = _existing_poly_alphas()
    _ensure_manifest(MANIFEST_PATH, _make_manifest(X, y, names, args, poly_alphas))
    Xtr, ytr, Xva, yva = _screen_split(X, y)
    existing = _read_records(RECORDS_PATH)
    done = {r["id"] for r in existing}
    start = time.monotonic()
    deadline = start + args.max_hours * 3600
    with threadpool_limits(limits=1):
        _run_jobs(_screen_jobs(), Xtr, ytr, Xva, yva, classes, None, 0, names,
                  args.workers, done)
        existing = _read_records(RECORDS_PATH)
        screen = [r for r in existing if r["kind"] in ("rbf_screen", "mlp_screen")]
        screen_ids = {row["id"] for row in screen}
        expected_screen_ids = {_record_id(job["kind"], None, job["config"]) for job in _screen_jobs()}
        if not expected_screen_ids.issubset(screen_ids):
            raise RuntimeError("Screening was interrupted; rerun to resume before repeated evaluation")
        rbf_cfgs, mlp_cfgs = select_repeated_configs(screen)
        mlp_best = _best([r for r in screen if r["kind"] == "mlp_screen"], tie_keys=("-alpha", "lr"))["config"]
        repeat_jobs = _repeat_jobs(rbf_cfgs, mlp_cfgs,
                                   {"lr": mlp_best["lr"], "alpha": mlp_best["alpha"]}, poly_alphas)
        splits = stratified_splits(y, n_splits=args.repeats, seed=args.seed)
        for split_id, (itr, iva) in enumerate(splits):
            if time.monotonic() >= deadline:
                print("time budget reached; checkpointing incomplete validation run", flush=True)
                break
            _run_jobs(repeat_jobs, X[itr], y[itr], X[iva], y[iva], classes, split_id,
                      args.seed + split_id, names, args.workers, done, importance=True)
            done = {r["id"] for r in _read_records(RECORDS_PATH)}
    records = _read_records(RECORDS_PATH)
    expected_repeats = len(stratified_splits(y, n_splits=args.repeats, seed=args.seed))
    repeat_kinds = {"rbf_repeat", "mlp_repeat", "capacity", "poly_ridge"}
    completed_splits = sorted({r["split"] for r in records if r["kind"] in repeat_kinds and r["split"] is not None})
    expected_ids = {
        _record_id(job["kind"], split_id, job["config"])
        for split_id in range(expected_repeats) for job in repeat_jobs
    }
    actual_ids = {r["id"] for r in records}
    repeats_complete = expected_ids.issubset(actual_ids)
    timing_jobs = _serial_bench_jobs(rbf_cfgs[0], mlp_best, poly_alphas)
    expected_timing_ids = {_record_id(job["kind"], repeat, job["config"])
                           for repeat in range(5) for job in timing_jobs}
    if repeats_complete and time.monotonic() < deadline:
        _run_serial_benchmarks(X, y, names, classes, rbf_cfgs[0], mlp_best, deadline)
        records = _read_records(RECORDS_PATH)
        actual_ids = {r["id"] for r in records}
    timing_complete = expected_timing_ids.issubset(actual_ids)
    summary = _summarize(records, args, rbf_cfgs, mlp_cfgs)
    summary["status"] = "locked" if _validation_complete(expected_ids | expected_timing_ids,
                                                          actual_ids) else "incomplete"
    summary["repetitions_complete"] = repeats_complete
    summary["serial_timing_complete"] = timing_complete
    summary["completed_splits"] = completed_splits
    summary["expected_splits"] = expected_repeats
    summary["wall_seconds"] = time.monotonic() - start
    _write_json(SUMMARY_PATH, summary)
    _write_timing_csv(records)
    _save_validation_figures(records, summary, names)
    print(f"validation {summary['status']}: {len(records)} fits; {len(completed_splits)}/{expected_repeats} splits; {summary['wall_seconds']/60:.1f} min", flush=True)
    return summary


def _write_timing_csv(records: list[dict[str, Any]]) -> None:
    """Export serial validation-only timing reruns for fairer cost comparisons."""
    rows = []
    for record in records:
        if record["kind"].endswith("_bench"):
            rows.append({"kind": record["kind"], "config": json.dumps(record["config"], sort_keys=True),
                         "repeat": record["split"], "fit_seconds_wall": record["fit_seconds_wall"],
                         "predict_seconds_wall": record["predict_seconds_wall"],
                         "validation_accuracy": record["val_accuracy"],
                         "parameter_count": record["parameter_count"],
                         "feature_count": record["feature_count"],
                         "support_vector_count": record["support_vector_count"],
                         "timing_context": "serial; preprocessing included"})
    if rows:
        TIMING_PATH.parent.mkdir(parents=True, exist_ok=True)
        with TIMING_PATH.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def _run_serial_benchmarks(X: np.ndarray, y: np.ndarray, names: list[str], classes: np.ndarray,
                           selected_rbf: dict[str, Any], selected_mlp: dict[str, Any],
                           deadline: float) -> None:
    Xtr, ytr, Xva, yva = _screen_split(X, y)
    jobs = _serial_bench_jobs(selected_rbf, selected_mlp, _existing_poly_alphas())
    existing = {row["id"] for row in _read_records(RECORDS_PATH)}
    for repeat in range(5):
        for job in jobs:
            if time.monotonic() >= deadline:
                print("time budget reached during serial timing; completed rows are checkpointed", flush=True)
                break
            kind = job["kind"]
            config = job["config"]
            job_id = _record_id(kind, repeat, config)
            if job_id in existing:
                continue
            # Keep timing runs serial: concurrent contention would obscure model cost.
            record, _ = _evaluate(job, Xtr, ytr, Xva, yva, classes, repeat,
                                  8000 + repeat, names, do_importance=False)
            record["id"] = job_id
            record["kind"] = kind
            record["timing_model"] = kind
            _append_record(record)
            existing.add(job_id)
            print(f"timing {job_id} fit={record['fit_seconds_wall']:.3f}s predict={record['predict_seconds_wall']:.3f}s", flush=True)
        if time.monotonic() >= deadline:
            break
    _write_timing_csv(_read_records(RECORDS_PATH))


def _serial_bench_jobs(selected_rbf: dict[str, Any], selected_mlp: dict[str, Any],
                       poly_alphas: dict[int, float]) -> list[dict[str, Any]]:
    mlp_selected = {"lr": selected_mlp["lr"], "alpha": selected_mlp["alpha"]}
    jobs = [
        {"kind": "rbf_bench", "config": selected_rbf},
        {"kind": "linear_svm_bench", "config": {"C": 1.0}},
        {"kind": "logistic_bench", "config": {"penalty": "l2", "C": 10.0}},
    ]
    jobs.extend({"kind": "poly_bench", "config": {"degree": degree, "alpha": poly_alphas[degree]}}
                for degree in (1, 2, 3))
    jobs.extend({"kind": "mlp_bench", "config": {"layers": list(layers), **mlp_selected}}
                for layers in CAPACITY_LAYERS)
    return jobs


def _load_test_rows(path: str | Path) -> pd.DataFrame:
    """Read only rows 16,001–20,000, and only after validation is locked."""
    frame = pd.read_csv(path, skiprows=range(1, 16001))
    if len(frame) != 4000 or list(frame.columns) != EXPECTED_COLUMNS:
        raise ValueError("Expected exactly 4,000 held-out rows with the canonical Letter Recognition header")
    if not set(frame["letter"].astype(str)).issubset(set("ABCDEFGHIJKLMNOPQRSTUVWXYZ")):
        raise ValueError("Held-out labels must be letters A through Z")
    return frame


def _bootstrap_accuracy_ci(predictions: np.ndarray, truth: np.ndarray,
                           mask: np.ndarray, seed: int) -> list[float]:
    per_example_accuracy = (predictions[:, mask] == truth[None, mask]).mean(axis=0)
    rng = np.random.RandomState(seed)
    draws = rng.randint(0, len(per_example_accuracy), size=(1000, len(per_example_accuracy)))
    estimates = per_example_accuracy[draws].mean(axis=1)
    return [float(v) for v in np.percentile(estimates, [2.5, 97.5])]


def analyze_test(path: str | Path, locked_summary: dict[str, Any],
                 predictions_path: str | Path, X_pool: np.ndarray,
                 output_dir: str | Path = RESULTS) -> dict[str, Any]:
    if locked_summary.get("status") != "locked" or locked_summary.get("test_rows_read") is not False:
        raise ValueError("Test analysis requires a completed locked validation summary")
    frame = _load_test_rows(path)
    classes = np.array(sorted(np.unique(frame["letter"].astype(str))))
    y = frame.pop("letter").astype(str).to_numpy()
    Xtest = frame.to_numpy(dtype=float)
    Xpool = np.asarray(X_pool, dtype=float)
    if Xtest.shape[0] != 4000 or Xtest.shape[1] != Xpool.shape[1]:
        raise ValueError("Held-out feature shape does not match the original split")
    class_to_index = {name: i for i, name in enumerate(classes)}
    yt = np.array([class_to_index[label] for label in y])
    pool_vectors = {tuple(row) for row in Xpool}
    overlap = np.array([tuple(row) in pool_vectors for row in Xtest], dtype=bool)
    if not overlap.any() or overlap.all():
        raise ValueError("Expected both overlapping and non-overlapping held-out vectors")
    per_letter, model_summary = [], {}
    with np.load(predictions_path, allow_pickle=False) as archive:
        names = sorted(k[5:] for k in archive.files if k.startswith("pred_"))
        if not names:
            raise ValueError("Saved prediction archive has no pred_* arrays")
        for name in names:
            pred = np.atleast_2d(archive[f"pred_{name}"])
            if pred.shape[1] != 4000:
                raise ValueError(f"Prediction length mismatch for {name}: {pred.shape}")
            pred_i = pred.astype(int)
            if pred_i.min() < 0 or pred_i.max() >= len(classes):
                raise ValueError(f"Prediction class index out of range for {name}")
            confusions = np.stack([confusion_matrix(yt, row, labels=np.arange(len(classes))) for row in pred_i])
            cm = confusions.sum(axis=0)
            # Per-letter metrics are calculated from the mean confusion counts across seeds.
            cm_mean = confusions.mean(axis=0)
            p = np.divide(cm_mean.diagonal(), cm_mean.sum(axis=0), out=np.zeros(len(classes)), where=cm_mean.sum(axis=0) > 0)
            r = np.divide(cm_mean.diagonal(), cm_mean.sum(axis=1), out=np.zeros(len(classes)), where=cm_mean.sum(axis=1) > 0)
            f = np.divide(2 * p * r, p + r, out=np.zeros(len(classes)), where=(p + r) > 0)
            for i, label in enumerate(classes):
                per_letter.append({"model": name, "letter": label, "precision": float(p[i]),
                                   "recall": float(r[i]), "f1": float(f[i]),
                                   "support": int(cm_mean.sum(axis=1)[i])})
            accs = np.mean(pred_i == yt[None, :], axis=1)
            overlap_acc = np.mean(pred_i[:, overlap] == yt[None, overlap], axis=1)
            no_overlap_acc = np.mean(pred_i[:, ~overlap] == yt[None, ~overlap], axis=1)
            model_summary[name] = {
                "n_seeds": int(len(pred_i)), "test_accuracy_mean": float(accs.mean()),
                "test_accuracy_seed_sd": float(accs.std(ddof=1)) if len(accs) > 1 else 0.0,
                "test_accuracy_ci95_bootstrap": _bootstrap_accuracy_ci(
                    pred_i, yt, np.ones(len(yt), dtype=bool), seed=522),
                "macro_f1_from_mean_confusion": float(f.mean()),
                "overlap_n": int(overlap.sum()), "overlap_accuracy_mean": float(overlap_acc.mean()),
                "overlap_accuracy_ci95_bootstrap": _bootstrap_accuracy_ci(pred_i, yt, overlap, seed=523),
                "no_overlap_n": int((~overlap).sum()), "no_overlap_accuracy_mean": float(no_overlap_acc.mean()),
                "no_overlap_accuracy_ci95_bootstrap": _bootstrap_accuracy_ci(pred_i, yt, ~overlap, seed=524),
                "confusion_matrix_sum_across_seeds": cm.tolist(),
                "top_confusions": sorted(
                    [{"true": str(classes[i]), "predicted": str(classes[j]), "count": int(cm[i, j])}
                     for i in range(len(classes)) for j in range(len(classes)) if i != j],
                    key=lambda row: (-row["count"], row["true"], row["predicted"]))[:8],
            }
    output_dir = Path(output_dir)
    per_letter_path = output_dir / PER_LETTER_PATH.name
    per_letter_path.parent.mkdir(parents=True, exist_ok=True)
    with per_letter_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(per_letter[0]))
        writer.writeheader()
        writer.writerows(per_letter)
    result = {
        "status": "complete", "test_rows_read_after_validation_lock": True,
        "n_test": len(y), "overlap_n": int(overlap.sum()), "no_overlap_n": int((~overlap).sum()),
        "models": model_summary, "per_letter_csv": str(per_letter_path),
    }
    _write_json(output_dir / "exploration522_test_summary.json", result)
    print(f"test diagnostics complete: {len(y)} rows; overlap {overlap.sum()}, no-overlap {(~overlap).sum()}", flush=True)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--seed", type=int, default=522)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--max-hours", type=float, default=8.0)
    parser.add_argument("--stage", choices=("all", "validation", "test"), default="all")
    args = parser.parse_args(argv)
    if not 5 <= args.repeats <= 20:
        parser.error("--repeats must be from 5 through 20")
    if not 1 <= args.workers <= 10:
        parser.error("--workers must be from 1 through 10")
    if not 0 < args.max_hours <= 8:
        parser.error("--max-hours must be greater than 0 and at most 8")
    if args.stage in ("all", "validation"):
        summary = run_validation(args)
    else:
        if not SUMMARY_PATH.exists():
            raise SystemExit("Missing validation summary; run the validation stage first")
        summary = json.loads(SUMMARY_PATH.read_text())
    if args.stage in ("all", "test"):
        if summary.get("status") != "locked":
            raise SystemExit("Validation is incomplete; test rows will not be loaded")
        X_pool, _, _ = load_training_pool(args.data)
        analyze_test(args.data, summary, RESULTS / "final_arrays.npz", X_pool)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
