
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.metrics import evaluate


def optimize_threshold(model, results_dir="results",
                       target_recall=0.90):

    folder = Path(results_dir) / model
    prediction_file = folder / "val_predictions.csv"

    if not prediction_file.exists():
        raise FileNotFoundError(prediction_file)

    df = pd.read_csv(prediction_file)

    y = df["label"].to_numpy(dtype=int)
    scores = df["score"].to_numpy(dtype=float)

    if set(y) != {0, 1}:
        raise ValueError("Both classes are required")

    if not np.isfinite(scores).all():
        raise ValueError("Invalid prediction scores")

    if ((scores < 0) | (scores > 1)).any():
        raise ValueError("Scores must be between 0 and 1")

    print("\n" + "=" * 65)
    print(f"THRESHOLD OPTIMIZATION | {model.upper()}")
    print("=" * 65)

    print(f"Validation samples: {len(df)}")
    print(f"Target sensitivity: {target_recall:.0%}")

    print("\nPrediction score statistics:")

    print(
        df.groupby("label")["score"]
        .describe()
        .round(4)
        .to_string()
    )

    # Include every distinct classification operating point.
    thresholds = np.unique(
        np.concatenate([
            [0.0, 0.5, 1.0],
            scores,
            [np.nextafter(scores.max(), np.inf)]
        ])
    )

    rows = []

    for threshold in thresholds:

        metrics = evaluate(y, scores, threshold)

        metrics["youden_j"] = (
            metrics["recall"]
            + metrics["specificity"]
            - 1
        )

        metrics["balanced_accuracy"] = (
            metrics["recall"]
            + metrics["specificity"]
        ) / 2

        rows.append(metrics)

    sweep = pd.DataFrame(rows)

    # Strategy 1: Maximum F1
    best_f1 = sweep.sort_values(
        ["f1", "recall", "specificity"],
        ascending=False
    ).iloc[0]

    # Strategy 2: Maximum Youden's J
    best_youden = sweep.sort_values(
        ["youden_j", "recall", "specificity"],
        ascending=False
    ).iloc[0]

    # Strategy 3: Screening-oriented threshold
    eligible = sweep[
        sweep["recall"] >= target_recall
    ]

    best_screening = eligible.sort_values(
        ["specificity", "recall", "f1", "threshold"],
        ascending=False
    ).iloc[0]

    default_metrics = evaluate(y, scores, 0.5)

    report = {
        "model": model,
        "dataset": "validation",
        "target_recall": target_recall,
        "default_threshold": default_metrics,
        "max_f1": best_f1.to_dict(),
        "youden_j": best_youden.to_dict(),
        "screening": best_screening.to_dict(),
        "notice": (
            "Validation-only threshold selection. "
            "Not a clinically validated screening system."
        )
    }

    print("\nTHRESHOLD COMPARISON")

    comparison = pd.DataFrame({
        "Default": default_metrics,
        "Max F1": best_f1.to_dict(),
        "Youden J": best_youden.to_dict(),
        "Screening": best_screening.to_dict()
    }).T

    columns = [
        "threshold",
        "accuracy",
        "precision",
        "recall",
        "specificity",
        "f1",
        "roc_auc",
        "fp",
        "fn"
    ]

    print(
        comparison[columns]
        .round(4)
        .to_string()
    )

    # Save separate results without overwriting
    # the original training experiment.
    output = folder / "threshold_analysis"
    output.mkdir(parents=True, exist_ok=True)

    sweep.to_csv(
        output / "threshold_sweep.csv",
        index=False
    )

    comparison.to_csv(
        output / "comparison.csv"
    )

    (output / "threshold_report.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    selected_threshold = float(
        best_screening["threshold"]
    )

    df["optimized_prediction"] = (
        scores >= selected_threshold
    ).astype(int)

    df.to_csv(
        output / "optimized_val_predictions.csv",
        index=False
    )

    # Plot 1: Threshold versus performance
    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(
        sweep["threshold"],
        sweep["recall"],
        label="Sensitivity"
    )

    ax.plot(
        sweep["threshold"],
        sweep["specificity"],
        label="Specificity"
    )

    ax.plot(
        sweep["threshold"],
        sweep["f1"],
        label="F1-score"
    )

    ax.axvline(
        0.5,
        linestyle="--",
        label="Default threshold"
    )

    ax.axvline(
        selected_threshold,
        linestyle=":",
        label="Screening threshold"
    )

    ax.axhline(
        target_recall,
        linestyle="--",
        alpha=0.4,
        label="Sensitivity target"
    )

    ax.set_xlabel("Classification threshold")
    ax.set_ylabel("Metric value")
    ax.set_title(f"{model.upper()} Threshold Analysis")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.05)
    ax.legend()
    ax.grid(alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        output / "threshold_analysis.png",
        dpi=150
    )

    plt.close(fig)

    # Plot 2: Prediction score distributions
    fig, ax = plt.subplots(figsize=(10, 6))

    bins = np.linspace(0, 1, 21)

    ax.hist(
        scores[y == 0],
        bins=bins,
        alpha=0.6,
        label="Normal"
    )

    ax.hist(
        scores[y == 1],
        bins=bins,
        alpha=0.6,
        label="TB-associated"
    )

    ax.axvline(
        0.5,
        linestyle="--",
        label="Default threshold"
    )

    ax.axvline(
        selected_threshold,
        linestyle=":",
        label="Screening threshold"
    )

    ax.set_xlabel("Model prediction score")
    ax.set_ylabel("Number of images")
    ax.set_title(
        f"{model.upper()} Validation Score Distribution"
    )

    ax.legend()
    fig.tight_layout()

    fig.savefig(
        output / "score_distribution.png",
        dpi=150
    )

    plt.close(fig)

    print("\nSelected screening-oriented threshold:")
    print(f"Threshold   : {selected_threshold:.6f}")
    print(f"Sensitivity : {best_screening['recall']:.2%}")
    print(f"Specificity : {best_screening['specificity']:.2%}")
    print(f"F1-score    : {best_screening['f1']:.4f}")
    print(f"False neg.  : {int(best_screening['fn'])}")
    print(f"False pos.  : {int(best_screening['fp'])}")

    print(f"\nResults saved to: {output}")

    print(
        "\nCompleted without accessing "
        "internal or external test predictions."
    )

    return report


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        choices=["hog", "cnn", "resnet18"],
        required=True
    )

    parser.add_argument(
        "--results",
        default="results"
    )

    parser.add_argument(
        "--target-recall",
        type=float,
        default=0.90
    )

    args = parser.parse_args()

    if not 0 < args.target_recall <= 1:
        parser.error("Target recall must be in (0, 1]")

    optimize_threshold(
        model=args.model,
        results_dir=args.results,
        target_recall=args.target_recall
    )
