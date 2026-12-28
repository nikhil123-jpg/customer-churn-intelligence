
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
    precision_score,
    recall_score,
    f1_score,
)


BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "Telco-Customer-Churn.csv"
MODEL_PATH = BASE_DIR / "models" / "best_churn_model.joblib"
FIGURE_DIR = BASE_DIR / "reports" / "figures"
REPORT_DIR = BASE_DIR / "reports"

sns.set_theme(style="whitegrid")


def load_data():
    df = pd.read_csv(DATA_PATH)

    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"], errors="coerce"
    )

    df = df.dropna(subset=["TotalCharges"])
    df = df.drop(columns=["customerID"])

    X = df.drop(columns=["Churn"])
    y = df["Churn"].map({"No": 0, "Yes": 1})

    return X, y


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Trained model not found. Run 03_model_training.py first."
        )

    return joblib.load(MODEL_PATH)


def evaluate_thresholds(y_true, probabilities):
    thresholds = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]

    results = []

    for threshold in thresholds:
        predictions = (probabilities >= threshold).astype(int)

        results.append({
            "Threshold": threshold,
            "Precision": precision_score(
                y_true, predictions, zero_division=0
            ),
            "Recall": recall_score(
                y_true, predictions, zero_division=0
            ),
            "F1 Score": f1_score(
                y_true, predictions, zero_division=0
            ),
        })

    return pd.DataFrame(results)


def plot_confusion_matrix(y_true, predictions):
    matrix = confusion_matrix(y_true, predictions)

    plt.figure(figsize=(7, 5))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["No Churn", "Churn"],
        yticklabels=["No Churn", "Churn"],
    )

    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "08_confusion_matrix.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()


def plot_roc_curve(y_true, probabilities):
    fpr, tpr, _ = roc_curve(y_true, probabilities)
    auc_score = roc_auc_score(y_true, probabilities)

    plt.figure(figsize=(7, 5))
    plt.plot(
        fpr,
        tpr,
        label=f"ROC-AUC = {auc_score:.3f}",
    )
    plt.plot([0, 1], [0, 1], linestyle="--")

    plt.title("ROC Curve")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "09_roc_curve.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()


def plot_precision_recall(y_true, probabilities):
    precision, recall, _ = precision_recall_curve(
        y_true, probabilities
    )

    plt.figure(figsize=(7, 5))
    plt.plot(recall, precision)

    plt.title("Precision-Recall Curve")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "10_precision_recall_curve.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()


def plot_threshold_comparison(results):
    plt.figure(figsize=(9, 5))

    for metric in ["Precision", "Recall", "F1 Score"]:
        plt.plot(
            results["Threshold"],
            results[metric],
            marker="o",
            label=metric,
        )

    plt.title("Model Performance at Different Thresholds")
    plt.xlabel("Prediction Threshold")
    plt.ylabel("Score")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "11_threshold_comparison.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()


def main():
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    X, y = load_data()
    model = load_model()

    probabilities = model.predict_proba(X)[:, 1]

    default_predictions = (probabilities >= 0.50).astype(int)

    threshold_results = evaluate_thresholds(y, probabilities)

    print("\nDEFAULT THRESHOLD: 0.50")
    print("=" * 45)
    print(classification_report(
        y, default_predictions, zero_division=0
    ))

    print("\nTHRESHOLD COMPARISON")
    print("=" * 65)
    print(threshold_results.to_string(index=False))

    best_threshold_row = threshold_results.loc[
        threshold_results["F1 Score"].idxmax()
    ]

    print("\nBest threshold based on F1 Score:")
    print(best_threshold_row.to_string())

    plot_confusion_matrix(y, default_predictions)
    plot_roc_curve(y, probabilities)
    plot_precision_recall(y, probabilities)
    plot_threshold_comparison(threshold_results)

    threshold_results.to_csv(
        REPORT_DIR / "threshold_comparison.csv",
        index=False,
    )

    print("\nEvaluation completed successfully.")
    print(f"Charts saved in: {FIGURE_DIR}")


if __name__ == "__main__":
    main()
