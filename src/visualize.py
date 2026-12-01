from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"

summary = pd.read_csv(
    RESULTS_DIR / "full_summary.csv"
)

trials = pd.read_csv(
    RESULTS_DIR / "full_trial_results.csv"
)

folds = pd.read_csv(
    RESULTS_DIR / "full_fold_results.csv"
)

assert len(folds) == 1250
assert len(trials) == 125
assert len(summary) == 5

assert not folds.duplicated(
    ["trial", "fold", "model"]
).any()

metrics = {
    "precision": "Precision",
    "recall": "Recall",
    "f1": "F1 Score",
    "roc_auc": "ROC-AUC"
}

models = [
    "Random Forest",
    "XGBoost",
    "Logistic Regression",
    "SVM",
    "Naive Bayes"
]

summary = summary.set_index("model").loc[models]

fig, ax = plt.subplots(figsize=(12, 6))

positions = list(range(len(models)))
width = 0.18

for i, (metric, label) in enumerate(metrics.items()):
    x = [
        p + (i - 1.5) * width
        for p in positions
    ]

    ax.bar(
        x,
        summary[f"{metric}_mean"],
        width=width,
        yerr=summary[f"{metric}_std"],
        capsize=3,
        label=label
    )

ax.set_xticks(positions)
ax.set_xticklabels(models, rotation=15)
ax.set_ylabel("Score")
ax.set_ylim(0, 1)
ax.set_title("Classification Model Performance")
ax.legend()
ax.grid(axis="y", alpha=0.2)

fig.tight_layout()

fig.savefig(
    RESULTS_DIR / "model_comparison.png",
    dpi=300
)

plt.close(fig)

for metric, label in metrics.items():
    fig, ax = plt.subplots(figsize=(10, 5))

    for model in models:
        data = trials[
            trials["model"] == model
        ].sort_values("trial")

        ax.plot(
            data["trial"],
            data[metric],
            marker="o",
            markersize=3,
            label=model
        )

    ax.set_xlabel("Trial")
    ax.set_ylabel(label)
    ax.set_title(f"{label} Across 25 Trials")
    ax.set_ylim(0, 1)
    ax.legend()
    ax.grid(alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        RESULTS_DIR / f"{metric}_trials.png",
        dpi=300
    )

    plt.close(fig)

runtime = folds.groupby("model")["seconds"].mean()
runtime = runtime.loc[models]

fig, ax = plt.subplots(figsize=(10, 5))

bars = ax.bar(runtime.index, runtime.values)

ax.bar_label(bars, fmt="%.2f s")
ax.set_ylabel("Seconds")
ax.set_title("Average Training and Evaluation Time")
ax.tick_params(axis="x", rotation=15)
ax.grid(axis="y", alpha=0.2)
ax.margins(y=0.15)

fig.tight_layout()

fig.savefig(
    RESULTS_DIR / "runtime_comparison.png",
    dpi=300
)

plt.close(fig)

print("All result files validated successfully.")
print("All figures saved successfully.")
print("Output directory:", RESULTS_DIR)