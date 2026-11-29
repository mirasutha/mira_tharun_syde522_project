import importlib.util
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "code" / "repeat522.py"


def load_module():
    spec = importlib.util.spec_from_file_location("repeat522", MODULE_PATH)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_paired_splits_are_reproducible_stratified_and_12k_4k():
    module = load_module()
    y = np.resize(np.array(list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")), 16000)
    splits = module.make_splits(y, n_splits=5, seed=21)
    again = module.make_splits(y, n_splits=5, seed=21)

    assert len(splits) == 5
    for (train, valid), (train_again, valid_again) in zip(splits, again):
        np.testing.assert_array_equal(train, train_again)
        np.testing.assert_array_equal(valid, valid_again)
        assert len(train) == 12000
        assert len(valid) == 4000
        assert not set(train).intersection(valid)
        assert set(y[train]) == set("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
        assert set(y[valid]) == set("ABCDEFGHIJKLMNOPQRSTUVWXYZ")


def test_nested_training_prefixes_are_class_balanced_and_nested():
    module = load_module()
    y = np.repeat(np.array(list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")), 500)
    order = module.nested_stratified_order(y, seed=7)
    subsets = [order[:n] for n in (250, 500, 1000, 2000, 4000, 8000, 12000)]

    for smaller, larger in zip(subsets, subsets[1:]):
        assert set(smaller).issubset(set(larger))
    for n, indices in zip((250, 500, 1000, 2000, 4000, 8000, 12000), subsets):
        counts = np.unique(y[indices], return_counts=True)[1]
        assert len(indices) == n
        assert counts.max() - counts.min() <= 1


def test_fixed_models_and_curve_share_only_matching_full_size_jobs():
    module = load_module()
    jobs = module.build_jobs(n_splits=5)

    assert len(jobs) == 210
    assert {job["split"] for job in jobs} == set(range(5))
    assert {job["train_size"] for job in jobs if "learning_curve" in job["analyses"]} == {
        250, 500, 1000, 2000, 4000, 8000, 12000
    }
    final_models = {job["model"] for job in jobs if "final_validation" in job["analyses"]}
    assert final_models == {
        "ols", "ridge", "poly_ridge", "logistic", "perceptron", "linear_svm",
        "poly_svm", "rbf_svm", "mlp_simple", "mlp_medium", "mlp_deep"
    }
    assert all(job["config"].get("max_iter", 1000) == 1000 for job in jobs
               if job["model"].startswith("mlp"))


def test_data_loader_delegates_to_training_pool_only(monkeypatch, tmp_path):
    module = load_module()
    observed = []

    def loader(path):
        observed.append(path)
        return np.zeros((16000, 16)), np.resize(np.array(list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")), 16000), [
            f"f{i}" for i in range(16)
        ]

    monkeypatch.setattr(module.base, "load_training_pool", loader)
    X, y, names = module.load_pool(tmp_path / "data.csv")

    assert X.shape == (16000, 16)
    assert len(y) == 16000
    assert len(names) == 16
    assert observed == [tmp_path / "data.csv"]


def test_summary_flags_any_mlp_fit_that_reaches_the_iteration_ceiling():
    module = load_module()
    manifest = {"training_pool_sha256": "abc", "n_splits": 5, "seed": 522,
                "expected_fits": 1}
    row = {"id": "one", "split": 0, "model": "mlp_curve", "train_size": 250,
           "analyses": ["learning_curve"], "validation_accuracy": 0.6,
           "fit_seconds_wall": 1.0, "n_iter": 1000, "hit_max_iter": True}

    summary = module.summarize([row], manifest, wall_seconds=1.0, status="complete")

    assert summary["capped_mlp_fits"] == 1
    assert summary["all_mlp_converged"] is False
    assert summary["status"] == "needs_mlp_cap_followup"
