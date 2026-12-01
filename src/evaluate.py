from pathlib import Path
from time import perf_counter
import argparse

import pandas as pd

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

from models import get_models


ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = ROOT / "data" / "processed_features.csv"
RESULTS_DIR = ROOT / "results"

METRICS = ["precision", "recall", "f1", "roc_auc"]

FEATURE_COLUMNS = [
    "total_clicks",
    "active_days",
    "unique_resources",
    "avg_daily_clicks",
    "forum_clicks",
    "forum_active_days",
    "assessment_count",
    "avg_score",
    "max_score",
    "min_score",
    "score_std",
    "late_submissions",
    "due_assessments",
    "submission_rate",
    "has_assessment"
]


def load_dataset():
    data = pd.read_csv(DATA_FILE)

    X = data[FEATURE_COLUMNS]
    y = data["at_risk"]
    groups = data["id_student"]

    return X, y, groups


def evaluate_model(model, X_train, y_train,
                   X_test, y_test):

    start = perf_counter()

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    if hasattr(model, "predict_proba"):
        scores = model.predict_proba(X_test)[:, 1]
    else:
        scores = model.decision_function(X_test)

    return {
        "precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "f1": f1_score(
            y_test, predictions, zero_division=0
        ),
        "roc_auc": roc_auc_score(y_test, scores),
        "seconds": perf_counter() - start
    }


def run_experiments(trials=25, folds=10):
    X, y, groups = load_dataset()

    RESULTS_DIR.mkdir(exist_ok=True)

    prefix = (
        "full" if trials == 25 and folds == 10
        else f"test_{trials}x{folds}"
    )

    output = RESULTS_DIR / f"{prefix}_fold_results.csv"


    results = []
    total = trials * folds * len(get_models())
    completed = 0
    start = perf_counter()

    print("Dataset shape:", X.shape)
    print("Trials:", trials)
    print("Folds:", folds)
    print("Total model fits:", total)

    for trial in range(trials):
        seed = 42 + trial

        cv = StratifiedGroupKFold(
            n_splits=folds,
            shuffle=True,
            random_state=seed
        )

        for fold, (train_idx, test_idx) in enumerate(
            cv.split(X, y, groups), start=1
        ):
            X_train = X.iloc[train_idx]
            X_test = X.iloc[test_idx]

            y_train = y.iloc[train_idx]
            y_test = y.iloc[test_idx]

            train_students = set(
                groups.iloc[train_idx]
            )

            test_students = set(
                groups.iloc[test_idx]
            )

            assert train_students.isdisjoint(
                test_students
            )

            for name, model in get_models(seed).items():

                metrics = evaluate_model(
                    model,
                    X_train,
                    y_train,
                    X_test,
                    y_test
                )

                results.append({
                    "trial": trial + 1,
                    "fold": fold,
                    "seed": seed,
                    "model": name,
                    **metrics
                })

                completed += 1

                print(
                    f"[{completed}/{total}] "
                    f"Trial {trial + 1} "
                    f"Fold {fold} | {name} | "
                    f"F1: {metrics['f1']:.4f} | "
                    f"AUC: {metrics['roc_auc']:.4f} | "
                    f"{metrics['seconds']:.2f}s",
                    flush=True
                )

                pd.DataFrame(results).to_csv(
                    output, index=False
                )

    results = pd.DataFrame(results)

    trial_results = results.groupby(
        ["trial", "model"]
    )[METRICS].mean().reset_index()

    summary = trial_results.groupby(
        "model"
    )[METRICS].agg(["mean", "std"])

    trial_results.to_csv(
        RESULTS_DIR / f"{prefix}_trial_results.csv",
        index=False
    )

    summary.columns = [
        f"{metric}_{stat}"
        for metric, stat in summary.columns
    ]

    summary.to_csv(
        RESULTS_DIR / f"{prefix}_summary.csv"
    )

    print("\nFinal summary:")
    print(summary.round(4).to_string())

    elapsed = perf_counter() - start

    print(f"\nTotal runtime: {elapsed / 60:.2f} minutes")
    print("Results saved to:", RESULTS_DIR)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--trials", type=int, default=25
    )

    parser.add_argument(
        "--folds", type=int, default=10
    )

    args = parser.parse_args()

    run_experiments(
        trials=args.trials,
        folds=args.folds
    )