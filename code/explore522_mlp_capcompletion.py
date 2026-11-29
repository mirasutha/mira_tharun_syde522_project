"""Complete original MLP phases under a 1,000-epoch ceiling; keep outputs additive."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import explore522 as base

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
MAX_ITER = 1000
RECORDS = RESULTS / "exploration522_mlp_capcompletion_records.jsonl"
SUMMARY = RESULTS / "exploration522_mlp_capcompletion_summary.json"
MANIFEST = RESULTS / "exploration522_mlp_capcompletion_manifest.json"
PREDICTIONS = RESULTS / "exploration522_mlp_capcompletion_test_predictions.npz"
LONGCAP_RECORDS = RESULTS / "exploration522_mlp_longcap_records.jsonl"


def read_json(path: Path):
    return json.loads(path.read_text())


def rows(path: Path) -> list[dict]:
    return base._read_records(path)


def append(row: dict) -> None:
    base._append_record(row, RECORDS)


def config_key(layers, lr, alpha, max_iter=MAX_ITER):
    return json.dumps({"layers": list(layers), "lr": float(lr), "alpha": float(alpha),
                       "max_iter": int(max_iter)}, sort_keys=True)


def _fit_record(kind: str, config: dict, Xtr: np.ndarray, ytr: np.ndarray,
                 Xva: np.ndarray, yva: np.ndarray, seed: int, batch_size,
                 split: int | None = None) -> dict:
    t0 = time.perf_counter()
    scaler = StandardScaler().fit(Xtr)
    Str, Sva = scaler.transform(Xtr), scaler.transform(Xva)
    model = MLPClassifier(hidden_layer_sizes=tuple(config["layers"]),
                          learning_rate_init=float(config["lr"]), alpha=float(config["alpha"]),
                          batch_size=batch_size, max_iter=MAX_ITER, random_state=int(seed))
    model.fit(Str, ytr)
    elapsed = time.perf_counter() - t0
    return {
        "id": base._record_id(kind, split, config), "kind": kind, "split": split,
        "seed": int(seed), "config": config,
        "val_accuracy": float(np.mean(model.predict(Sva) == yva)),
        "train_accuracy": float(np.mean(model.predict(Str) == ytr)),
        "fit_seconds_wall": float(elapsed), "predict_seconds_wall": None,
        "parameter_count": base.parameter_count(config["layers"], Str.shape[1], len(np.unique(ytr))),
        "feature_count": int(Str.shape[1]), "support_vector_count": None,
        "n_iter": int(model.n_iter_), "hit_max_iter": bool(model.n_iter_ >= MAX_ITER),
    }


def run_missing_phase_c(X, y, names, classes, old_c, old_long) -> dict:
    """Reuse exact existing high-cap grid fits; run only unrepresented Phase C points."""
    old_long_grid = {
        config_key(r["config"]["layers"], r["config"]["lr"], r["config"]["alpha"],
                   r["config"]["max_iter"]): r
        for r in old_long if r["kind"] == "mlp_long_screen"
    }
    old_completion = rows(RECORDS)
    old_done = {r["id"] for r in old_completion}
    Xtr, ytr, Xva, yva = base._screen_split(X, y)

    # Original Phase C architecture settings that hit 150; reuse the high-cap 64x64
    # default point already present in the 36-point long-cap grid.
    original_grid = {(int(r["depth"]), int(r["width"])): r for r in old_c["grid"]}
    needed: dict[str, tuple[str, dict, int]] = {}
    for (depth, width), old in original_grid.items():
        if old["hit_max"]:
            cfg = {"layers": [width] * depth, "lr": 1e-3, "alpha": 1e-4, "max_iter": MAX_ITER}
            key = config_key(cfg["layers"], cfg["lr"], cfg["alpha"])
            if key not in old_long_grid:
                needed[key] = ("mlp_capcomplete_architecture", cfg, 0)

    # The long-cap grid covers the original LR sweep except lr=1e-4, and the
    # original alpha sweep except alpha=0 (both at their original fixed setting).
    for old in old_c["lr"]:
        if old["hit_max"]:
            cfg = {"layers": [64, 64], "lr": float(old["lr"]), "alpha": 1e-4, "max_iter": MAX_ITER}
            key = config_key(cfg["layers"], cfg["lr"], cfg["alpha"])
            if key not in old_long_grid:
                needed[key] = ("mlp_capcomplete_lr", cfg, 0)
    for old in old_c["alpha"]:
        if old["hit_max"]:
            cfg = {"layers": [64, 64], "lr": 1e-3, "alpha": float(old["alpha"]), "max_iter": MAX_ITER}
            key = config_key(cfg["layers"], cfg["lr"], cfg["alpha"])
            if key not in old_long_grid:
                needed[key] = ("mlp_capcomplete_alpha", cfg, 0)

    with threadpool_limits(limits=4):
        for key, (kind, cfg, seed) in needed.items():
            rid = base._record_id(kind, None, cfg)
            if rid in old_done:
                continue
            row = _fit_record(kind, cfg, Xtr, ytr, Xva, yva, seed, batch_size=200)
            append(row)
            old_done.add(row["id"])
            print(f"Phase C {kind}: {cfg['layers']} lr={cfg['lr']:g} alpha={cfg['alpha']:g} "
                  f"val={row['val_accuracy']:.4f} n_iter={row['n_iter']}", flush=True)

    newly_run = [r for r in rows(RECORDS) if r["kind"] in {
        "mlp_capcomplete_architecture", "mlp_capcomplete_lr", "mlp_capcomplete_alpha"}]
    completion_by_cfg = {config_key(r["config"]["layers"], r["config"]["lr"],
                                    r["config"]["alpha"]): r for r in newly_run}

    def cap_row(cfg):
        key = config_key(cfg["layers"], cfg["lr"], cfg["alpha"])
        return old_long_grid.get(key) or completion_by_cfg.get(key)

    arch_results = []
    for (depth, width), old in sorted(original_grid.items()):
        cfg = {"layers": [width] * depth, "lr": 1e-3, "alpha": 1e-4, "max_iter": MAX_ITER}
        new = cap_row(cfg)
        arch_results.append({"depth": depth, "width": width, "layers": cfg["layers"],
                             "old_val_accuracy": old["val"],
                             "old_hit_150": bool(old["hit_max"]),
                             "highcap_val_accuracy": new["val_accuracy"] if new else old["val"],
                             "highcap_n_iter": new["n_iter"] if new else old["iters"],
                             "highcap_rerun": bool(new),
                             "delta_accuracy": (new["val_accuracy"] - old["val"]) if new else 0.0})

    lr_results = []
    for old in old_c["lr"]:
        cfg = {"layers": [64, 64], "lr": float(old["lr"]), "alpha": 1e-4, "max_iter": MAX_ITER}
        new = cap_row(cfg)
        lr_results.append({"lr": old["lr"], "alpha_fixed": 1e-4, "old_val_accuracy": old["val"],
                           "old_hit_150": bool(old["hit_max"]),
                           "highcap_val_accuracy": new["val_accuracy"] if new else None,
                           "highcap_n_iter": new["n_iter"] if new else None,
                           "highcap_source": new["kind"] if new else None})
    alpha_results = []
    for old in old_c["alpha"]:
        cfg = {"layers": [64, 64], "lr": 1e-3, "alpha": float(old["alpha"]), "max_iter": MAX_ITER}
        new = cap_row(cfg)
        alpha_results.append({"alpha": old["alpha"], "lr_fixed": 1e-3, "old_val_accuracy": old["val"],
                              "old_hit_150": bool(old["hit_max"]),
                              "highcap_val_accuracy": new["val_accuracy"] if new else None,
                              "highcap_n_iter": new["n_iter"] if new else None,
                              "highcap_source": new["kind"] if new else None})
    return {"architecture_grid": arch_results, "learning_rate_sweep": lr_results,
            "alpha_sweep": alpha_results,
            "rerun_fit_count": len(newly_run),
            "note": "The 1,000-ceiling joint-grid fit is reused when its full architecture and hyperparameters match exactly."}


def run_phase_f(X, y, c_f) -> dict:
    Xtr, ytr, Xva, yva = base._screen_split(X, y)
    cfg = {"layers": [], "lr": float(read_json(RESULTS / "final.json")["mlp_lr"]),
           "alpha": float(read_json(RESULTS / "final.json")["mlp_alpha"]), "max_iter": MAX_ITER}
    arch = [("MLP, simple", [16]), ("MLP, medium", [64, 64]), ("MLP, deep", [128] * 4)]
    existing = {r["id"] for r in rows(RECORDS)}
    with threadpool_limits(limits=4):
        for name, layers in arch:
            current = {**cfg, "layers": layers}
            for seed in range(5):
                rid = base._record_id("mlp_capcomplete_phaseF", seed, current)
                if rid in existing:
                    continue
                row = _fit_record("mlp_capcomplete_phaseF", current, Xtr, ytr, Xva, yva,
                                  seed, batch_size="auto", split=seed)
                row["phaseF_name"] = name
                append(row); existing.add(row["id"])
                print(f"Phase F {name} seed={seed} val={row['val_accuracy']:.4f} n_iter={row['n_iter']}", flush=True)
    phase_rows = [r for r in rows(RECORDS) if r["kind"] == "mlp_capcomplete_phaseF"]
    result = {}
    old_values = {"MLP, simple": c_f["MLP, simple"], "MLP, medium": c_f["MLP, medium"],
                  "MLP, deep": c_f["MLP, deep"]}
    for name, _ in arch:
        subset = [r for r in phase_rows if r.get("phaseF_name") == name]
        vals = np.array([r["val_accuracy"] for r in subset])
        result[name] = {"old_150_mean": old_values[name]["val_mean"],
                        "old_150_sd": old_values[name]["val_sd"],
                        "highcap_n": len(vals), "highcap_mean": float(vals.mean()),
                        "highcap_sd": float(vals.std()),
                        "highcap_mean_n_iter": float(np.mean([r["n_iter"] for r in subset])),
                        "highcap_capped_fits": int(sum(r["hit_max_iter"] for r in subset))}
    return result


def run_phase_e(X, y, old_e) -> dict:
    Xtr, ytr, Xva, yva = base._screen_split(X, y)
    # Preserve Phase E's original preprocessing: scaler fit on the full 12k
    # training split, then use prefixes of that standardized training matrix.
    scaler = StandardScaler().fit(Xtr)
    Str, Sva = scaler.transform(Xtr), scaler.transform(Xva)
    results = {}
    existing = {r["id"] for r in rows(RECORDS)}
    with threadpool_limits(limits=4):
        for n in [250, 500, 1000, 2000, 4000, 8000, 12000]:
            cfg = {"layers": [64, 64], "lr": 1e-3, "alpha": 1e-4,
                   "max_iter": MAX_ITER, "train_size": n}
            for seed in range(3):
                rid = base._record_id("mlp_capcomplete_phaseE", seed, cfg)
                if rid in existing:
                    continue
                t0 = time.perf_counter()
                model = MLPClassifier(hidden_layer_sizes=(64, 64), max_iter=MAX_ITER,
                                      random_state=seed)
                model.fit(Str[:n], ytr[:n])
                sec = time.perf_counter() - t0
                row = {"id": rid, "kind": "mlp_capcomplete_phaseE", "split": seed,
                       "seed": seed, "config": cfg,
                       "val_accuracy": float(np.mean(model.predict(Sva) == yva)),
                       "train_accuracy": float(np.mean(model.predict(Str[:n]) == ytr[:n])),
                       "fit_seconds_wall": float(sec), "predict_seconds_wall": None,
                       "parameter_count": base.parameter_count((64, 64)), "feature_count": 16,
                       "support_vector_count": None, "n_iter": int(model.n_iter_),
                       "hit_max_iter": bool(model.n_iter_ >= MAX_ITER)}
                append(row); existing.add(rid)
                print(f"Phase E n={n} seed={seed} val={row['val_accuracy']:.4f} n_iter={row['n_iter']}", flush=True)
    all_rows = [r for r in rows(RECORDS) if r["kind"] == "mlp_capcomplete_phaseE"]
    for n in [250, 500, 1000, 2000, 4000, 8000, 12000]:
        subset = [r for r in all_rows if r["config"]["train_size"] == n]
        vals = np.array([r["val_accuracy"] for r in subset])
        old = old_e[str(n)]
        results[str(n)] = {"old_150_mean": old["mlp"], "old_150_sd": old["mlp_sd"],
                           "highcap_n": len(vals), "highcap_mean": float(vals.mean()),
                           "highcap_sd": float(vals.std()),
                           "highcap_mean_n_iter": float(np.mean([r["n_iter"] for r in subset])),
                           "highcap_capped_fits": int(sum(r["hit_max_iter"] for r in subset))}
    return results


def run_final_simple_test(data_path: Path, old_final: dict) -> dict:
    """After all validation work is locked, update only the formerly cap-hit test model."""
    frame = pd.read_csv(data_path)
    if len(frame) != 20000 or "letter" not in frame:
        raise ValueError("Expected canonical 20,000-row Letter Recognition CSV")
    yall = frame.pop("letter").astype(str).to_numpy()
    Xall = frame.to_numpy(dtype=float)
    Xpool, ypool, Xtest, ytest = Xall[:16000], yall[:16000], Xall[16000:], yall[16000:]
    scaler = StandardScaler().fit(Xpool)
    Sp, St = scaler.transform(Xpool), scaler.transform(Xtest)
    mlp_old = old_final["models"]["MLP, simple"]
    cfg = {"layers": [16], "lr": float(mlp_old["hyper"]["lr"]),
           "alpha": float(mlp_old["hyper"]["alpha"]), "max_iter": MAX_ITER}
    cidx = {c: i for i, c in enumerate(sorted(np.unique(yall)))}
    yt = np.array([cidx[c] for c in ytest])
    pool_vectors = set(map(tuple, Xpool))
    noleak = np.array([tuple(row) not in pool_vectors for row in Xtest])
    preds, metrics = [], []
    existing = {r["id"] for r in rows(RECORDS)}
    with threadpool_limits(limits=4):
        for seed in range(5):
            rid = base._record_id("mlp_capcomplete_final_simple_test", seed, cfg)
            found = next((r for r in rows(RECORDS) if r["id"] == rid), None)
            if found is not None:
                continue
            t0 = time.perf_counter()
            model = MLPClassifier(hidden_layer_sizes=(16,), learning_rate_init=cfg["lr"],
                                  alpha=cfg["alpha"], max_iter=MAX_ITER, random_state=seed)
            model.fit(Sp, ypool)
            sec = time.perf_counter() - t0
            pred = model.predict(St)
            preds.append(pred)
            row = {"id": rid, "kind": "mlp_capcomplete_final_simple_test", "split": seed,
                   "seed": seed, "config": cfg,
                   "test_accuracy": float(np.mean(pred == ytest)),
                   "test_macro_f1": float(f1_score(ytest, pred, average="macro")),
                   "test_noleak_accuracy": float(np.mean(pred[noleak] == ytest[noleak])),
                   "train_accuracy": float(np.mean(model.predict(Sp) == ypool)),
                   "fit_seconds_wall": float(sec), "n_iter": int(model.n_iter_),
                   "hit_max_iter": bool(model.n_iter_ >= MAX_ITER)}
            append(row); existing.add(rid); metrics.append(row)
            print(f"test simple seed={seed} acc={row['test_accuracy']:.4f} n_iter={row['n_iter']}", flush=True)
    test_rows = [r for r in rows(RECORDS) if r["kind"] == "mlp_capcomplete_final_simple_test"]
    # Persist predictions for any seed added in this call. Completed rows are
    # checkpointed individually; final NPZ can be reconstructed from records on resume.
    if len(preds) == 5:
        np.savez_compressed(PREDICTIONS, predictions=np.asarray(preds), y_test=ytest)
    elif not PREDICTIONS.exists():
        # Refit predictions only if a prior interruption occurred before the
        # final array write; same locked seed/config produces deterministic fits.
        replay = []
        for seed in range(5):
            model = MLPClassifier(hidden_layer_sizes=(16,), learning_rate_init=cfg["lr"],
                                  alpha=cfg["alpha"], max_iter=MAX_ITER, random_state=seed)
            model.fit(Sp, ypool); replay.append(model.predict(St))
        np.savez_compressed(PREDICTIONS, predictions=np.asarray(replay), y_test=ytest)
    BIDX = np.random.RandomState(123).randint(0, len(ytest), (1000, len(ytest)))
    # Bootstrap across test examples using saved predictions, preserving original report convention.
    saved = np.load(PREDICTIONS)
    pred_labels = saved["predictions"]
    correct = pred_labels == ytest[None, :]
    boots = np.array([correct[:, BIDX[b]].mean() for b in range(len(BIDX))])
    return {"config": cfg, "seeds": len(test_rows),
            "test_accuracy_mean": float(np.mean([r["test_accuracy"] for r in test_rows])),
            "test_accuracy_sd": float(np.std([r["test_accuracy"] for r in test_rows])),
            "test_bootstrap_ci_low": float(np.percentile(boots, 2.5)),
            "test_bootstrap_ci_high": float(np.percentile(boots, 97.5)),
            "macro_f1_mean": float(np.mean([r["test_macro_f1"] for r in test_rows])),
            "noleak_accuracy_mean": float(np.mean([r["test_noleak_accuracy"] for r in test_rows])),
            "mean_n_iter": float(np.mean([r["n_iter"] for r in test_rows])),
            "capped_fits": int(sum(r["hit_max_iter"] for r in test_rows)),
            "old_150_test_accuracy_mean": mlp_old["test_acc"],
            "old_150_per_seed_n_iter": mlp_old["n_iter"],
            "note": "Post-lock test-only sensitivity update; prior final.json remains unchanged."}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=base.DEFAULT_DATA)
    args = p.parse_args()
    X, y, names = base.load_training_pool(args.data)
    classes = np.array(sorted(np.unique(y)))
    old_c = read_json(RESULTS / "phaseC.json")
    old_e = read_json(RESULTS / "phaseE.json")
    old_f = read_json(RESULTS / "phaseF.json")
    old_final = read_json(RESULTS / "final.json")
    old_long = rows(LONGCAP_RECORDS)
    digest = hashlib.sha256(np.asarray(X, dtype="<f8").tobytes()).hexdigest()
    manifest = {"purpose": "complete original MLP fits under high epoch ceiling",
                "training_pool_sha256": digest, "max_iter": MAX_ITER,
                "phase_c_split": "same seed-0 12k/4k split as original Phase C",
                "phase_e_sizes": [250, 500, 1000, 2000, 4000, 8000, 12000],
                "phase_e_seeds": [0, 1, 2], "phase_f_seeds": [0, 1, 2, 3, 4],
                "final_test": "simple MLP only; after validation is complete; original artifacts untouched",
                "test_rows_read": "only after all validation reruns are locked"}
    if MANIFEST.exists() and read_json(MANIFEST) != manifest:
        raise ValueError(f"Existing completion manifest differs: {MANIFEST}")
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")

    start = time.monotonic()
    with threadpool_limits(limits=4):
        phase_c = run_missing_phase_c(X, y, names, classes, old_c, old_long)
    phase_f = run_phase_f(X, y, old_f)
    phase_e = run_phase_e(X, y, old_e)
    # This call parses held-out rows only after all validation reruns above finish.
    final_simple = run_final_simple_test(args.data, old_final)
    records = rows(RECORDS)
    summary = {"status": "locked", "max_iter": MAX_ITER,
               "test_rows_read": True, "validation_complete_before_test": True,
               "phase_c": phase_c, "phase_f": phase_f, "phase_e": phase_e,
               "final_simple_test": final_simple,
               "n_records": len(records), "wall_seconds": time.monotonic() - start,
               "notes": ["All outputs are additive; prior results files were not overwritten.",
                         "1,000 is a high ceiling. Default MLP training-loss convergence remains active.",
                         "Phase E reproduces the original seven training sizes and three seeds; it adds no sizes.",
                         "GPUs are not used because scikit-learn MLPClassifier is CPU-based."]}
    tmp = SUMMARY.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    tmp.replace(SUMMARY)
    print(f"cap completion {summary['status']}: {len(records)} checkpoint records; "
          f"{summary['wall_seconds']/60:.1f} min", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
