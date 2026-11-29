"""MLP-only convergence sensitivity run; validation only, with resumable checkpoints."""
from __future__ import annotations

import argparse
import csv
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits

import explore522 as base

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
MAX_ITER = 1000
RECORDS = RESULTS / "exploration522_mlp_longcap_records.jsonl"
SUMMARY = RESULTS / "exploration522_mlp_longcap_summary.json"
FEATURES = RESULTS / "exploration522_mlp_longcap_features.csv"
TIMING = RESULTS / "exploration522_mlp_longcap_timing.csv"
MANIFEST = RESULTS / "exploration522_mlp_longcap_manifest.json"
LR_GRID = base.SCREEN_LR
ALPHA_GRID = base.SCREEN_ALPHA


def record_id(kind: str, split: int | None, cfg: dict[str, Any]) -> str:
    suffix = ",".join(f"{key}={cfg[key]}" for key in sorted(cfg))
    return f"{kind}|split={split if split is not None else 'screen'}|{suffix}"


def append_feature(row: dict[str, Any]) -> None:
    FEATURES.parent.mkdir(parents=True, exist_ok=True)
    if FEATURES.exists():
        with FEATURES.open(newline="") as stream:
            if any(old.get("id") == row["id"] for old in csv.DictReader(stream)):
                return
    new = not FEATURES.exists()
    with FEATURES.open("a", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        if new:
            writer.writeheader()
        writer.writerow(row)
        stream.flush()
        os.fsync(stream.fileno())


def screen_jobs() -> list[dict[str, Any]]:
    return [{"kind": "mlp_long_screen", "config": {
        "layers": [64, 64], "lr": lr, "alpha": alpha, "max_iter": MAX_ITER,
    }} for lr in LR_GRID for alpha in ALPHA_GRID]


def select_screen_configs(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if len(rows) != len(LR_GRID) * len(ALPHA_GRID):
        raise ValueError("The complete 36-point long-cap screening grid is required")

    def rank(row: dict[str, Any]) -> tuple[float, float, float]:
        cfg = row["config"]
        return (-row["val_accuracy"], -float(cfg["alpha"]), float(cfg["lr"]))

    best = min(rows, key=rank)
    cfgs = [best["config"]]
    lr0, alpha0 = best["config"]["lr"], best["config"]["alpha"]
    default = min(rows, key=lambda row: (
        abs(np.log10(row["config"]["lr"] / 1e-3))
        + abs(np.log10(row["config"]["alpha"] / 1e-4)),
        -row["val_accuracy"],
    ))
    if default["config"] not in cfgs:
        cfgs.append(default["config"])
    for predicate in (
        lambda lr, alpha: lr < lr0,
        lambda lr, alpha: lr > lr0,
        lambda lr, alpha: alpha < alpha0,
        lambda lr, alpha: alpha > alpha0,
    ):
        choices = [row for row in rows if predicate(row["config"]["lr"], row["config"]["alpha"])
                   and row["config"] not in cfgs]
        if choices:
            cfgs.append(min(choices, key=rank)["config"])
    for row in sorted(rows, key=rank):
        if len(cfgs) >= 6:
            break
        if row["config"] not in cfgs:
            cfgs.append(row["config"])
    return cfgs[:6]


def add_role(jobs: dict[str, dict[str, Any]], config: dict[str, Any], role: str,
             importance: bool = False) -> None:
    key = json.dumps(config, sort_keys=True)
    if key not in jobs:
        jobs[key] = {"kind": "mlp_long_repeat", "config": config, "roles": [], "importance": False}
    if role not in jobs[key]["roles"]:
        jobs[key]["roles"].append(role)
    jobs[key]["importance"] = jobs[key]["importance"] or importance


def _fit(job: dict[str, Any], Xtr: np.ndarray, ytr: np.ndarray, Xva: np.ndarray,
         yva: np.ndarray, classes: np.ndarray, split: int | None, seed: int,
         names: list[str], importance: bool) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    row, features = base._evaluate(job, Xtr, ytr, Xva, yva, classes, split, seed, names, importance)
    row["roles"] = job.get("roles", [])
    return row, features


def append_batch(jobs: list[dict[str, Any]], Xtr: np.ndarray, ytr: np.ndarray, Xva: np.ndarray,
                 yva: np.ndarray, classes: np.ndarray, split: int | None, seed: int,
                 names: list[str], workers: int, done: set[str], importance: bool = False) -> list[dict[str, Any]]:
    pending = [job for job in jobs if record_id(job["kind"], split, job["config"]) not in done]
    if not pending:
        return []
    fits = Parallel(n_jobs=workers, prefer="threads", return_as="generator_unordered")(
        delayed(_fit)(item, Xtr, ytr, Xva, yva, classes, split, seed, names,
                      importance and split is not None and split < 5 and item.get("importance", False))
        for item in pending
    )
    completed = []
    for row, features in fits:
        if importance:
            for feature in features:
                append_feature(feature)
        base._append_record(row, RECORDS)
        done.add(row["id"])
        completed.append(row)
        print(f"completed {row['id']} val={row['val_accuracy']:.4f} n_iter={row['n_iter']} capped={row['hit_max_iter']}", flush=True)
    return completed


def _aggregate(records: list[dict[str, Any]], kind: str) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in records:
        if row["kind"] == kind:
            groups.setdefault(json.dumps(row["config"], sort_keys=True), []).append(row)
    result = []
    for key, rows in groups.items():
        values = np.array([r["val_accuracy"] for r in rows])
        result.append({
            "config": json.loads(key), "n": len(rows), "mean_accuracy": float(values.mean()),
            "sd_accuracy": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
            "mean_n_iter": float(np.mean([r["n_iter"] for r in rows])),
            "capped_fits": int(sum(bool(r["hit_max_iter"]) for r in rows)),
            "mean_fit_seconds": float(np.mean([r["fit_seconds_wall"] for r in rows])),
            "mean_predict_seconds": float(np.mean([r["predict_seconds_wall"] for r in rows])),
        })
    return sorted(result, key=lambda row: (-row["mean_accuracy"], row["config"]["lr"], row["config"]["alpha"]))


def _paired_cap_sensitivity(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    old_path = RESULTS / "exploration522_records.jsonl"
    if not old_path.exists():
        return []
    old_records = base._read_records(old_path)
    old_by_key: dict[tuple[int, str], list[dict[str, Any]]] = {}
    for row in old_records:
        if row["kind"] not in {"mlp_repeat", "capacity"} or row["split"] is None:
            continue
        key = (row["split"], json.dumps(row["config"], sort_keys=True))
        old_by_key.setdefault(key, []).append(row)
    groups: dict[str, list[tuple[float, float]]] = {}
    for row in records:
        if row["kind"] != "mlp_long_repeat" or row["split"] is None:
            continue
        old_cfg = {k: v for k, v in row["config"].items() if k != "max_iter"}
        key = (row["split"], json.dumps(old_cfg, sort_keys=True))
        candidates = old_by_key.get(key, [])
        if not candidates:
            continue
        baseline = candidates[0]["val_accuracy"]
        groups.setdefault(json.dumps(old_cfg, sort_keys=True), []).append((baseline, row["val_accuracy"]))
    result = []
    for key, pairs in groups.items():
        delta = np.array([new - old for old, new in pairs])
        result.append({"config": json.loads(key), "n_paired_splits": len(delta),
                       "mean_150_accuracy": float(np.mean([p[0] for p in pairs])),
                       "mean_1000_accuracy": float(np.mean([p[1] for p in pairs])),
                       "mean_paired_delta": float(delta.mean()),
                       "sd_paired_delta": float(delta.std(ddof=1)) if len(delta) > 1 else 0.0})
    return result


def _save_plot(summary: dict[str, Any]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = summary["matched_capacity_new_best"]
    fig, ax = plt.subplots(figsize=(7.4, 4.8))
    ax.errorbar([r["parameter_count"] for r in rows], [r["mean_accuracy"] for r in rows],
                yerr=[r["sd_accuracy"] for r in rows], fmt="o", capsize=3)
    for row in rows:
        ax.annotate("×".join(map(str, row["layers"])),
                    (row["parameter_count"], row["mean_accuracy"]), xytext=(4, 4),
                    textcoords="offset points", fontsize=8)
    ax.set_xscale("log")
    ax.set_xlabel("MLP trainable parameter count (log scale)")
    ax.set_ylabel("validation accuracy (mean ± split s.d.)")
    ax.set_title("Matched MLP capacities with 1,000-epoch ceiling")
    fig.tight_layout()
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / "fig9_mlp_longcap522.pdf")
    plt.close(fig)


def run(args: argparse.Namespace) -> dict[str, Any]:
    X, y, names = base.load_training_pool(args.data)
    classes = np.array(sorted(np.unique(y)))
    args.repeats = 20
    args.workers = args.workers
    protocol = {"base_protocol": base._make_manifest(X, y, names, args, base._existing_poly_alphas()),
                "mlp_max_iter": MAX_ITER, "solver": "adam", "early_stopping": False,
                "tol": 1e-4, "n_iter_no_change": 10, "batch_size": 200,
                "purpose": "validation-only MLP convergence sensitivity"}
    base._ensure_manifest(MANIFEST, protocol)

    Xscreen_tr, yscreen_tr, Xscreen_va, yscreen_va = base._screen_split(X, y)
    done = {row["id"] for row in base._read_records(RECORDS)}
    start = time.monotonic()
    deadline = start + args.max_hours * 3600
    with threadpool_limits(limits=1):
        append_batch(screen_jobs(), Xscreen_tr, yscreen_tr, Xscreen_va, yscreen_va,
                     classes, None, 0, names, args.workers, done)
        records = base._read_records(RECORDS)
        screens = [r for r in records if r["kind"] == "mlp_long_screen"]
        if len(screens) != len(screen_jobs()):
            raise RuntimeError("Long-cap screen is incomplete; rerun to resume")
        new_cfgs = select_screen_configs(screens)
        new_best = {"lr": new_cfgs[0]["lr"], "alpha": new_cfgs[0]["alpha"]}
        old_summary = json.loads((RESULTS / "exploration522_summary.json").read_text())
        old_cfgs = [{"layers": [64, 64], "lr": c["lr"], "alpha": c["alpha"], "max_iter": MAX_ITER}
                    for c in old_summary["selected_mlp_lr_alpha_configs"]]
        new_repeat_cfgs = [dict(c) for c in new_cfgs]
        cfg_jobs: dict[str, dict[str, Any]] = {}
        for cfg in old_cfgs:
            add_role(cfg_jobs, cfg, "previously_selected_lr_alpha")
        for cfg in new_repeat_cfgs:
            add_role(cfg_jobs, cfg, "selected_by_long_cap_screen",
                     importance=cfg["lr"] == new_best["lr"] and cfg["alpha"] == new_best["alpha"])
        old_best = old_summary["selected_mlp_lr_alpha"]
        for label, setting in (("old_screen_best_capacity", old_best), ("long_cap_best_capacity", new_best)):
            for layers in base.CAPACITY_LAYERS:
                add_role(cfg_jobs, {"layers": list(layers), "lr": setting["lr"],
                                    "alpha": setting["alpha"], "max_iter": MAX_ITER}, label)
        jobs = list(cfg_jobs.values())
        splits = base.stratified_splits(y, n_splits=args.repeats, seed=args.seed)
        for split, (itr, iva) in enumerate(splits):
            if time.monotonic() >= deadline:
                print("time budget reached; validation records are checkpointed", flush=True)
                break
            Xtr, Xva = X[itr], X[iva]
            ytr, yva = y[itr], y[iva]
            pending = [job for job in jobs if record_id(job["kind"], split, job["config"]) not in done]
            if pending:
                fits = Parallel(n_jobs=args.workers, prefer="threads", return_as="generator_unordered")(
                    delayed(_fit)(job, Xtr, ytr, Xva, yva, classes, split, args.seed + split,
                                  names, job.get("importance", False) and split < 5)
                    for job in pending
                )
                for row, features in fits:
                    for feature in features:
                        append_feature(feature)
                    base._append_record(row, RECORDS)
                    done.add(row["id"])
                    print(f"completed {row['id']} val={row['val_accuracy']:.4f} n_iter={row['n_iter']} capped={row['hit_max_iter']}", flush=True)

        records = base._read_records(RECORDS)
        repeated_ids = {record_id(job["kind"], split, job["config"])
                        for split in range(args.repeats) for job in jobs}
        actual_ids = {r["id"] for r in records}
        repeats_complete = repeated_ids.issubset(actual_ids)
        if repeats_complete and time.monotonic() < deadline:
            bench_jobs: dict[str, dict[str, Any]] = {}
            for layers in base.CAPACITY_LAYERS:
                cfg = {"layers": list(layers), "lr": new_best["lr"], "alpha": new_best["alpha"], "max_iter": MAX_ITER}
                bench_jobs[json.dumps(cfg, sort_keys=True)] = {"kind": "mlp_long_bench", "config": cfg}
            best_cfg = {"layers": [64, 64], "lr": new_best["lr"], "alpha": new_best["alpha"], "max_iter": MAX_ITER}
            bench_jobs[json.dumps(best_cfg, sort_keys=True)] = {"kind": "mlp_long_bench", "config": best_cfg}
            existing = {r["id"] for r in records}
            for repetition in range(5):
                for job in bench_jobs.values():
                    job_id = record_id(job["kind"], repetition, job["config"])
                    if job_id in existing:
                        continue
                    if time.monotonic() >= deadline:
                        break
                    row, _ = _fit(job, Xscreen_tr, yscreen_tr, Xscreen_va, yscreen_va,
                                  classes, repetition, 8000 + repetition, names, False)
                    base._append_record(row, RECORDS)
                    existing.add(row["id"])
                    print(f"timing {row['id']} fit={row['fit_seconds_wall']:.2f}s capped={row['hit_max_iter']}", flush=True)
                if time.monotonic() >= deadline:
                    break

    records = base._read_records(RECORDS)
    screen_rows = _aggregate(records, "mlp_long_screen")
    repeated_rows = _aggregate(records, "mlp_long_repeat")
    new_capacity = []
    for layers in base.CAPACITY_LAYERS:
        candidates = [r for r in repeated_rows if r["config"]["layers"] == list(layers)
                      and "long_cap_best_capacity" in next((row["roles"] for row in records
                          if row["kind"] == "mlp_long_repeat" and row["config"] == r["config"]), [])]
        if candidates:
            row = candidates[0]
            new_capacity.append({"layers": list(layers), "parameter_count": base.parameter_count(layers),
                                 "n_splits": row["n"], "mean_accuracy": row["mean_accuracy"],
                                 "sd_accuracy": row["sd_accuracy"], "capped_fits": row["capped_fits"],
                                 "mean_fit_seconds_wall": row["mean_fit_seconds"]})
    summary = {
        "status": "locked" if repeats_complete else "incomplete",
        "screen_complete": len([r for r in records if r["kind"] == "mlp_long_screen"]) == 36,
        "repetitions_complete": repeats_complete, "max_iter": MAX_ITER,
        "early_stopping": False, "stopping": "scikit-learn training-loss convergence at tol=1e-4, 10 no-improvement epochs, or max_iter=1000",
        "test_rows_read": False, "screening_top6": screen_rows[:6],
        "selected_long_cap_configs": new_cfgs, "selected_long_cap_best": new_best,
        "repeated_metrics": repeated_rows, "matched_capacity_new_best": new_capacity,
        "paired_150_vs_1000": _paired_cap_sensitivity(records),
        "n_records": len(records), "wall_seconds": time.monotonic() - start,
        "notes": [
            "This is an MLP-only validation sensitivity analysis; all non-MLP settings and prior outputs remain unchanged.",
            "The 1,000 epoch value is a high ceiling, not an unlimited run; default Adam training-loss convergence remains enabled.",
            "Repeated stratified splits overlap, so means and split standard deviations are descriptive.",
            "No held-out test rows were parsed or scored in this run.",
        ],
    }
    _write_summary(summary)
    _write_timing(records)
    _save_plot(summary)
    print(f"long-cap validation {summary['status']}: {len(records)} records; {summary['wall_seconds']/60:.1f} min; test untouched", flush=True)
    return summary


def _write_summary(summary: dict[str, Any]) -> None:
    SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    temporary = SUMMARY.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    temporary.replace(SUMMARY)


def _write_timing(records: list[dict[str, Any]]) -> None:
    rows = []
    for row in records:
        if row["kind"] == "mlp_long_bench":
            rows.append({"config": json.dumps(row["config"], sort_keys=True), "repeat": row["split"],
                         "fit_seconds_wall": row["fit_seconds_wall"],
                         "predict_seconds_wall": row["predict_seconds_wall"],
                         "validation_accuracy": row["val_accuracy"], "parameter_count": row["parameter_count"],
                         "n_iter": row["n_iter"], "hit_max_iter": row["hit_max_iter"],
                         "timing_context": "serial; preprocessing included"})
    if rows:
        TIMING.parent.mkdir(parents=True, exist_ok=True)
        with TIMING.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=base.DEFAULT_DATA)
    parser.add_argument("--seed", type=int, default=522)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--max-hours", type=float, default=8.0)
    args = parser.parse_args()
    if not 1 <= args.workers <= 10 or not 0 < args.max_hours <= 8:
        parser.error("workers must be 1–10 and max-hours greater than 0 through 8")
    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
