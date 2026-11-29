"""Resolve the one original Phase C MLP sweep fit that reached the 1,000 cap."""
from __future__ import annotations
import json
import time
from pathlib import Path
import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import explore522 as base

ROOT = Path(__file__).resolve().parents[1]
MAX_ITER = 5000
OUT = ROOT / "results" / "exploration522_mlp_lr_tail.json"


def main() -> int:
    data = base.DEFAULT_DATA
    X, y, _ = base.load_training_pool(data)
    Xtr, ytr, Xva, yva = base._screen_split(X, y)
    scaler = StandardScaler().fit(Xtr)
    Str, Sva = scaler.transform(Xtr), scaler.transform(Xva)
    start = time.perf_counter()
    with threadpool_limits(limits=4):
        model = MLPClassifier(hidden_layer_sizes=(64, 64), learning_rate_init=1e-4,
                              alpha=1e-4, batch_size=200, max_iter=MAX_ITER,
                              random_state=0)
        model.fit(Str, ytr)
    result = {"status": "locked", "purpose": "resolve original Phase C lr=0.0001 sweep fit",
              "config": {"layers": [64, 64], "lr": 1e-4, "alpha": 1e-4,
                         "batch_size": 200, "max_iter": MAX_ITER, "seed": 0},
              "train_rows": int(len(ytr)), "validation_rows": int(len(yva)),
              "validation_accuracy": float(np.mean(model.predict(Sva) == yva)),
              "train_accuracy": float(np.mean(model.predict(Str) == ytr)),
              "n_iter": int(model.n_iter_), "hit_max_iter": bool(model.n_iter_ >= MAX_ITER),
              "fit_seconds": float(time.perf_counter() - start),
              "test_rows_read": False,
              "note": "Same seed-0 Phase C split/preprocessing; training-loss convergence remains enabled."}
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
