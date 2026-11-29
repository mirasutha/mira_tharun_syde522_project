import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "code" / "explore522.py"


def load_module():
    spec = importlib.util.spec_from_file_location("explore522", MODULE_PATH)
    assert spec is not None, "exploration module must exist"
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_training_loader_reads_only_the_first_16000_rows(tmp_path, monkeypatch):
    module = load_module()
    path = tmp_path / "letters.csv"
    data = {name: np.arange(20000) if i == 0 else np.zeros(20000)
            for i, name in enumerate(module.EXPECTED_COLUMNS[1:])}
    labels = np.resize(np.array(list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")), 20000)
    pd.DataFrame({"letter": labels, **data}, columns=module.EXPECTED_COLUMNS).to_csv(path, index=False)
    real_read_csv = pd.read_csv
    observed = []

    def tracking_read_csv(*args, **kwargs):
        observed.append(kwargs.get("nrows"))
        return real_read_csv(*args, **kwargs)

    monkeypatch.setattr(module.pd, "read_csv", tracking_read_csv)
    X, y, names = module.load_training_pool(path)

    assert observed == [16000]
    assert X.shape == (16000, 16)
    assert len(y) == 16000
    assert names == module.EXPECTED_COLUMNS[1:]


def test_training_loader_rejects_noncanonical_header(tmp_path):
    module = load_module()
    path = tmp_path / "wrong.csv"
    pd.DataFrame({"letter": ["A"] * 20000, **{f"f{i}": np.zeros(20000) for i in range(16)}}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="canonical"):
        module.load_training_pool(path)


def test_training_loader_requires_full_dataset_and_all_classes(tmp_path):
    module = load_module()
    path = tmp_path / "short.csv"
    frame = pd.DataFrame({name: np.zeros(19999) for name in module.EXPECTED_COLUMNS})
    frame["letter"] = np.resize(np.array(list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")), 19999)
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match="20,000"):
        module.load_training_pool(path)


@pytest.mark.parametrize(
    "layers,expected",
    [((58,), 2520), ((32, 32), 2458), ((22, 22, 22, 22), 2490),
     ((160,), 6906), ((64, 64), 6938), ((41, 41, 41, 41), 6955)],
)
def test_parameter_count_includes_biases_and_output_layer(layers, expected):
    module = load_module()
    assert module.parameter_count(layers) == expected


def test_repeated_splits_are_deterministic_stratified_and_disjoint():
    module = load_module()
    y = np.repeat(np.array(list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")), 10)
    first = list(module.stratified_splits(y, n_splits=3, seed=19))
    second = list(module.stratified_splits(y, n_splits=3, seed=19))

    assert len(first) == 3
    for (train_a, valid_a), (train_b, valid_b) in zip(first, second):
        np.testing.assert_array_equal(train_a, train_b)
        np.testing.assert_array_equal(valid_a, valid_b)
        assert not set(train_a).intersection(valid_a)
        assert len(train_a) == 208
        assert len(valid_a) == 52
        assert len(np.unique(y[train_a])) == 26
        assert len(np.unique(y[valid_a])) == 26


def test_test_analysis_requires_a_locked_validation_summary():
    module = load_module()
    with pytest.raises(ValueError, match="locked"):
        module.analyze_test("unused.csv", {"status": "running"}, "unused.npz", np.zeros((1, 1)))


def test_grid_selection_returns_strong_informative_subsets():
    module = load_module()
    records = []
    for C in (0.1, 1, 10, 100, 300):
        for gamma in (0.003, 0.01, 0.1, 0.3, 1):
            records.append({"kind": "rbf_screen", "config": {"C": C, "gamma": gamma},
                            "val_accuracy": 0.95 - abs(np.log10(C * gamma / 1.0)) * 0.01})
    for lr in (3e-4, 1e-3, 1e-2, 3e-2, 1e-1):
        for alpha in (1e-5, 1e-4, 1e-2, 0.1, 1):
            records.append({"kind": "mlp_screen", "config": {"lr": lr, "alpha": alpha},
                            "val_accuracy": 0.9 - abs(np.log10(lr / 1e-2)) * 0.01})
    rbf, mlp = module.select_repeated_configs(records)

    assert 3 <= len(rbf) <= 5
    assert 4 <= len(mlp) <= 6
    assert len({json.dumps(x, sort_keys=True) for x in rbf}) == len(rbf)
    assert len({json.dumps(x, sort_keys=True) for x in mlp}) == len(mlp)
    assert mlp[0]["alpha"] == 1


def test_locked_test_analysis_reports_overlap_and_per_letter_metrics(tmp_path):
    module = load_module()
    path = tmp_path / "letters.csv"
    features = np.zeros(20000, dtype=int)
    features[16380:] = 1
    labels = np.array(["A"] * 20000)
    data = {name: features if i == 0 else np.zeros(20000)
            for i, name in enumerate(module.EXPECTED_COLUMNS[1:])}
    pd.DataFrame({"letter": labels, **data}, columns=module.EXPECTED_COLUMNS).to_csv(path, index=False)
    predictions = tmp_path / "predictions.npz"
    np.savez_compressed(predictions, **{"pred_Model A": np.zeros((1, 4000), dtype=int)})
    locked = {"status": "locked", "test_rows_read": False}

    result = module.analyze_test(path, locked, predictions, np.zeros((16000, 16)), tmp_path)

    assert result["status"] == "complete"
    assert result["overlap_n"] == 380
    assert result["no_overlap_n"] == 3620
    assert result["models"]["Model A"]["test_accuracy_mean"] == 1.0
    assert Path(result["per_letter_csv"]).name == "exploration522_per_letter.csv"
    assert Path(result["per_letter_csv"]).parent == tmp_path


def test_manifest_rejects_changed_seed_or_training_data(tmp_path):
    module = load_module()
    X = np.zeros((16000, 16))
    y = np.resize(np.array(list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")), 16000)
    args = type("Args", (), {"seed": 522, "repeats": 20, "workers": 10})()
    path = tmp_path / "manifest.json"
    manifest = module._make_manifest(X, y, module.EXPECTED_COLUMNS[1:], args)
    module._ensure_manifest(path, manifest)
    module._ensure_manifest(path, manifest)
    changed = dict(manifest, seed=523)
    with pytest.raises(ValueError, match="manifest"):
        module._ensure_manifest(path, changed)


def test_serial_benchmark_covers_all_capacities_and_polynomial_degrees():
    module = load_module()
    jobs = module._serial_bench_jobs({"C": 10, "gamma": 0.1}, {"lr": 0.01, "alpha": 0.001},
                                     {1: 10.0, 2: 1.0, 3: 1.0})
    assert {tuple(j["config"]["layers"]) for j in jobs if j["kind"] == "mlp_bench"} == set(module.CAPACITY_LAYERS)
    assert {j["config"]["degree"] for j in jobs if j["kind"] == "poly_bench"} == {1, 2, 3}
    assert len(jobs) == 12


def test_lock_requires_every_serial_benchmark_id():
    module = load_module()
    assert not module._validation_complete({"repeat-1", "timing-1", "timing-2"}, {"repeat-1", "timing-1"})
    assert module._validation_complete({"repeat-1", "timing-1"}, {"repeat-1", "timing-1"})
