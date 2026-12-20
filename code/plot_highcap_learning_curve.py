"""Plot the original learning-size curves with the five-seed higher-cap MLP results."""

import json
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t as student_t

plt.rcParams.update({
    "font.size": 9,
    "axes.titlesize": 9,
    "axes.labelsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8,
})


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"


def main() -> None:
    original = json.loads((RESULTS / "phaseE.json").read_text())
    highcap = json.loads((RESULTS / "exploration522_mlp_capreps_summary.json").read_text())
    sizes = [int(k) for k in original]

    fig, ax = plt.subplots(figsize=(3.45, 2.0))
    curves = [
        ("ridge", "Ridge, linear"),
        ("logreg", "Logistic regression"),
        ("ridge_poly", "Ridge, degree 3"),
        ("svm_rbf", "RBF SVM"),
    ]
    for key, label in curves:
        ax.plot(sizes, [original[str(n)][key] for n in sizes], marker="o", label=label)

    mlp = [highcap["phase_e_five_seed"][str(n)] for n in sizes]
    ax.errorbar(
        sizes,
        [r["highcap_mean"] for r in mlp],
        yerr=[r["highcap_sd"] for r in mlp],
        marker="s",
        capsize=2,
        label="MLP 64--64 (5 seeds)",
    )
    ax.set_xscale("log")
    ax.set_xticks(sizes, [f"{n:,}" for n in sizes], rotation=30, ha="right")
    ax.set_xlabel("Training examples")
    ax.set_ylabel("Validation accuracy")
    ax.set_ylim(0.4, 1.0)
    ax.grid(True, alpha=0.25, linewidth=0.5)
    ax.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, 1.28), ncol=2)
    fig.tight_layout(pad=0.4)
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / "fig10_training_size_highcap.pdf")
    plt.close(fig)

    plot_converged_exploration()
    plot_converged_feature_importance()


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def plot_converged_exploration() -> None:
    base_records = read_jsonl(RESULTS / "exploration522_records.jsonl")
    mlp_records = read_jsonl(RESULTS / "exploration522_mlp_longcap_records.jsonl")
    repeated = json.loads((RESULTS / "exploration522_mlp_longcap_summary.json").read_text())
    base_summary = json.loads((RESULTS / "exploration522_summary.json").read_text())
    timings = list(csv.DictReader((RESULTS / "exploration522_timing.csv").open()))

    rbf = [r for r in base_records if r["kind"] == "rbf_screen"]
    mlp = [r for r in mlp_records if r["kind"] == "mlp_long_screen"]
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 5.1))
    for ax, rows, xkey, ykey, title in (
        (axes[0, 0], rbf, "gamma", "C", "RBF SVM, validation screen"),
        (axes[0, 1], mlp, "alpha", "lr", "MLP, converged validation screen"),
    ):
        xs = sorted({r["config"][xkey] for r in rows})
        ys = sorted({r["config"][ykey] for r in rows})
        values = {(r["config"][xkey], r["config"][ykey]): r["val_accuracy"] for r in rows}
        mat = np.array([[values[(x, y)] for x in xs] for y in ys])
        im = ax.imshow(mat, origin="lower", aspect="auto", cmap="viridis")
        ax.set_xticks(range(len(xs)), [f"{v:g}" for v in xs], rotation=45, ha="right")
        ax.set_yticks(range(len(ys)), [f"{v:g}" for v in ys])
        ax.set_xlabel(xkey)
        ax.set_ylabel(ykey)
        ax.set_title(title + " (one split)")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="accuracy")

    capacity_layers = [[58], [32, 32], [22, 22, 22, 22],
                       [160], [64, 64], [41, 41, 41, 41]]
    capacity = [r for r in repeated["repeated_metrics"]
                if r["config"]["layers"] in capacity_layers
                and r["config"]["lr"] == 0.003 and r["config"]["alpha"] == 0.1]
    def parameter_count(layers: list[int]) -> int:
        dims = [16, *layers, 26]
        return sum((a + 1) * b for a, b in zip(dims, dims[1:]))

    ax = axes[1, 0]
    capacity = sorted(capacity, key=lambda r: (parameter_count(r["config"]["layers"]),
                                               len(r["config"]["layers"])))
    labels = [f"{len(r['config']['layers'])}×{r['config']['layers'][0]} "
              f"({parameter_count(r['config']['layers']):,})" for r in capacity]
    ypos = np.arange(len(capacity))
    ax.errorbar([r["mean_accuracy"] for r in capacity], ypos,
                xerr=[r["sd_accuracy"] for r in capacity], fmt="o", capsize=2)
    ax.set_yticks(ypos, labels)
    ax.set_xlabel("Validation accuracy")
    ax.set_ylabel("Hidden units per layer (parameters)")
    ax.set_xlim(0.89, 0.97)
    ax.grid(axis="x", alpha=0.25, linewidth=0.5)
    ax.set_title("Matched MLP parameter counts, 20 splits")

    poly = base_summary["polynomial_complexity"]
    by_config = defaultdict(list)
    for row in timings:
        if row["kind"] == "poly_bench":
            by_config[row["config"]].append(float(row["fit_seconds_wall"]))
    ax = axes[1, 1]
    # Degree four uses the later five-split follow-up; the original degree
    # 1--3 screening summaries retain their 20-split estimates.
    degree4 = next(r for r in csv.DictReader(
        (RESULTS / "exploration522_degree4_followup_learning_curve.csv").open())
        if int(r["train_size"]) == 12000)
    feat = [r["feature_count"] for r in poly] + [4844]
    accuracy = [r["mean_accuracy"] for r in poly] + [float(degree4["mean_accuracy"])]
    poly_ci = [student_t.ppf(0.975, r["n_splits"] - 1)
               * r["sd_accuracy"] / np.sqrt(r["n_splits"]) for r in poly]
    poly_ci.append((float(degree4["ci95_t_high"]) - float(degree4["ci95_t_low"])) / 2)
    ax.errorbar(feat, accuracy,
                yerr=poly_ci, fmt="o-", capsize=2,
                label="validation accuracy (95% t CI)")
    ax.set_xlabel("Polynomial feature count")
    ax.set_ylabel("Validation accuracy")
    ax2 = ax.twinx()
    fit = []
    fit_sd = []
    for row in poly:
        config = json.dumps({"degree": row["degree"], "alpha": row["alpha"]}, sort_keys=True)
        samples = np.asarray(by_config[config], dtype=float)
        fit.append(float(np.mean(samples)))
        fit_sd.append(float(np.std(samples, ddof=1)))
    fit.append(6.12)
    fit_sd.append(0.13)
    ax2.errorbar(feat, fit, yerr=fit_sd, fmt="s--", color="tab:red", capsize=2,
                 label="fit time (5 measurements, mean $\\pm$ SD)")
    ax2.set_ylabel("Fit time (s)", color="tab:red")
    ax.set_title("Polynomial ridge complexity")

    # Keep labels readable when the four-panel figure is placed at IEEE
    # two-column width; matplotlib's default ticks are smaller than the text.
    for ax in axes.flat:
        ax.title.set_size(10)
        ax.xaxis.label.set_size(10)
        ax.yaxis.label.set_size(10)
        ax.tick_params(axis="both", labelsize=9)
    for colorbar_ax in fig.axes[4:]:
        colorbar_ax.tick_params(axis="both", labelsize=9)
        colorbar_ax.yaxis.label.set_size(10)

    fig.tight_layout(pad=0.5)
    fig.savefig(FIGURES / "fig12_converged_exploration.pdf")
    plt.close(fig)


def plot_converged_feature_importance() -> None:
    values = defaultdict(list)
    sources = [
        (RESULTS / "exploration522_features.csv", {"rbf_repeat": "RBF SVM", "poly_ridge": "Polynomial ridge"}),
        (RESULTS / "exploration522_mlp_longcap_features.csv", {"mlp_long_repeat": "MLP 64--64"}),
    ]
    for path, names in sources:
        with path.open() as stream:
            for row in csv.DictReader(stream):
                if row["family"] in names:
                    values[(names[row["family"]], row["feature"])].append(float(row["importance_mean"]))
    families = ["RBF SVM", "Polynomial ridge", "MLP 64--64"]
    features = sorted({feature for _, feature in values})
    means = {key: float(np.mean(v)) for key, v in values.items()}
    cis = {key: (float(student_t.ppf(0.975, len(v) - 1)
                       * np.std(v, ddof=1) / np.sqrt(len(v))) if len(v) > 1 else 0.0)
           for key, v in values.items()}
    order = sorted(features, key=lambda feature: max(abs(means.get((fam, feature), 0)) for fam in families))
    y = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(7.1, 4.3))
    width = 0.25
    for i, family in enumerate(families):
        ax.barh(y + (i - 1) * width,
                [means.get((family, f), 0) for f in order], height=width,
                xerr=[cis.get((family, f), 0) for f in order], capsize=1.5,
                label=family)
    ax.set_yticks(y, order)
    ax.set_xlabel("Validation accuracy drop after feature permutation (mean and 95% t CI)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(pad=0.4)
    fig.savefig(FIGURES / "fig11_features_converged.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
