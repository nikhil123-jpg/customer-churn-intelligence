
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "Telco-Customer-Churn.csv"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"
FIGURE_DIR = REPORT_DIR / "figures"

RANDOM_STATE = 42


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


def build_pipeline():
    numeric_features = [
        "SeniorCitizen",
        "tenure",
        "MonthlyCharges",
        "TotalCharges",
    ]

    categorical_features = [
        column for column in [
            "gender", "Partner", "Dependents", "PhoneService",
            "MultipleLines", "InternetService", "OnlineSecurity",
            "OnlineBackup", "DeviceProtection", "TechSupport",
            "StreamingTV", "StreamingMovies", "Contract",
            "PaperlessBilling", "PaymentMethod",
        ]
    ]

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features),
    ])

    classifier = GradientBoostingClassifier(
        n_estimators=150,
        learning_rate=0.05,
        max_depth=3,
        random_state=RANDOM_STATE,
    )

    return Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier),
    ])


def choose_threshold(y_true, probabilities):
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

    results_df = pd.DataFrame(results)
    best_row = results_df.loc[results_df["F1 Score"].idxmax()]

    return float(best_row["Threshold"]), results_df


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    X, y = load_data()

    # Reserve an independent test set.
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    # Split the remaining data into training and validation sets.
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=0.25,
        random_state=RANDOM_STATE,
        stratify=y_train_val,
    )

    print(f"Training records: {len(X_train)}")
    print(f"Validation records: {len(X_val)}")
    print(f"Testing records: {len(X_test)}")

    model = build_pipeline()
    model.fit(X_train, y_train)

    # Select the threshold using validation data only.
    val_probabilities = model.predict_proba(X_val)[:, 1]

    best_threshold, threshold_results = choose_threshold(
        y_val,
        val_probabilities,
    )

    print("\nVALIDATION THRESHOLD RESULTS")
    print("=" * 60)
    print(threshold_results.to_string(index=False))
    print(f"\nSelected threshold: {best_threshold:.2f}")

    # Evaluate once on the independent test set.
    test_probabilities = model.predict_proba(X_test)[:, 1]
    test_predictions = (
        test_probabilities >= best_threshold
    ).astype(int)

    print("\nFINAL TEST RESULTS")
    print("=" * 60)

    print(classification_report(
        y_test,
        test_predictions,
        target_names=["No Churn", "Churn"],
        zero_division=0,
    ))

    print(f"Accuracy: {accuracy_score(y_test, test_predictions):.4f}")
    print(f"Precision: {precision_score(y_test, test_predictions):.4f}")
    print(f"Recall: {recall_score(y_test, test_predictions):.4f}")
    print(f"F1 Score: {f1_score(y_test, test_predictions):.4f}")
    print(f"ROC-AUC: {roc_auc_score(y_test, test_probabilities):.4f}")

    matrix = confusion_matrix(y_test, test_predictions)

    plt.figure(figsize=(7, 5))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["No Churn", "Churn"],
        yticklabels=["No Churn", "Churn"],
    )
    plt.title("Final Test Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "12_final_test_confusion_matrix.png", dpi=300)
    plt.close()

    # Save the trained pipeline and selected threshold together.
    artifact = {
        "model": model,
        "threshold": best_threshold,
        "features": list(X.columns),
    }

    joblib.dump(
        artifact,
        MODEL_DIR / "validated_churn_model.joblib",
    )

    threshold_results.to_csv(
        REPORT_DIR / "validation_thresholds.csv",
        index=False,
    )

    print("\nValidated model saved successfully.")
    print(f"Selected threshold: {best_threshold:.2f}")


if __name__ == "__main__":
    main()
