
from pathlib import Path

import joblib
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "validated_churn_model.joblib"


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Validated model not found. Run 05_model_validation.py first."
        )

    return joblib.load(MODEL_PATH)


def get_customer_details():
    print("\nCUSTOMER DETAILS")
    print("=" * 40)

    customer = {
        "gender": input("Gender (Male/Female): ").strip().title(),
        "SeniorCitizen": int(input("Senior Citizen (0/1): ")),
        "Partner": input("Has Partner (Yes/No): ").strip().title(),
        "Dependents": input("Has Dependents (Yes/No): ").strip().title(),
        "tenure": int(input("Tenure in months (0-72): ")),
        "PhoneService": input("Phone Service (Yes/No): ").strip().title(),
        "MultipleLines": input(
            "Multiple Lines (Yes/No/No phone service): "
        ).strip().title(),
        "InternetService": input(
            "Internet Service (DSL/Fiber optic/No): "
        ).strip().title(),
        "OnlineSecurity": input(
            "Online Security (Yes/No/No internet service): "
        ).strip().title(),
        "OnlineBackup": input(
            "Online Backup (Yes/No/No internet service): "
        ).strip().title(),
        "DeviceProtection": input(
            "Device Protection (Yes/No/No internet service): "
        ).strip().title(),
        "TechSupport": input(
            "Tech Support (Yes/No/No internet service): "
        ).strip().title(),
        "StreamingTV": input(
            "Streaming TV (Yes/No/No internet service): "
        ).strip().title(),
        "StreamingMovies": input(
            "Streaming Movies (Yes/No/No internet service): "
        ).strip().title(),
        "Contract": input(
            "Contract (Month-to-month/One year/Two year): "
        ).strip().title(),
        "PaperlessBilling": input(
            "Paperless Billing (Yes/No): "
        ).strip().title(),
        "PaymentMethod": input(
            "Payment Method: "
        ).strip(),
        "MonthlyCharges": float(input("Monthly Charges: ")),
        "TotalCharges": float(input("Total Charges: ")),
    }

    return pd.DataFrame([customer])


def predict_churn(model_artifact, customer_data):
    model = model_artifact["model"]
    threshold = model_artifact["threshold"]

    probability = model.predict_proba(customer_data)[0][1]
    prediction = int(probability >= threshold)

    print("\nCUSTOMER CHURN PREDICTION")
    print("=" * 40)
    print(f"Churn probability: {probability * 100:.2f}%")
    print(f"Decision threshold: {threshold:.2f}")

    if prediction == 1:
        print("Prediction: Customer is at risk of churning.")
    else:
        print("Prediction: Customer is unlikely to churn.")

    print("\nThis prediction is an estimate, not a guarantee.")


def main():
    model_artifact = load_model()
    customer_data = get_customer_details()

    expected_features = model_artifact["features"]
    customer_data = customer_data[expected_features]

    predict_churn(model_artifact, customer_data)


if __name__ == "__main__":
    main()
