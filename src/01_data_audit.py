
from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "Telco-Customer-Churn.csv"
REPORT_DIR = BASE_DIR / "reports"
REPORT_PATH = REPORT_DIR / "data_audit.txt"


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA_PATH)

    print("\nDATASET OVERVIEW")
    print("=" * 40)
    print(f"Rows: {df.shape[0]}")
    print(f"Columns: {df.shape[1]}")
    print(f"Duplicate rows: {df.duplicated().sum()}")

    print("\nCOLUMN DATA TYPES")
    print("=" * 40)
    print(df.dtypes.to_string())

    print("\nMISSING VALUES")
    print("=" * 40)
    missing_values = df.isnull().sum()
    print(missing_values[missing_values > 0].to_string())

    print("\nUNIQUE VALUES")
    print("=" * 40)
    print(df.nunique().to_string())

    total_charges = pd.to_numeric(
        df["TotalCharges"], errors="coerce"
    )

    report = [
        "CUSTOMER CHURN - DATA AUDIT",
        "=" * 40,
        f"Dataset rows: {df.shape[0]}",
        f"Dataset columns: {df.shape[1]}",
        f"Duplicate rows: {df.duplicated().sum()}",
        f"Missing values: {df.isnull().sum().sum()}",
        f"Invalid TotalCharges values: {total_charges.isna().sum()}",
        "",
        "Column data types:",
        df.dtypes.to_string(),
        "",
        "Missing values by column:",
        df.isnull().sum().to_string(),
    ]

    REPORT_PATH.write_text("\n".join(report), encoding="utf-8")

    print(f"\nAudit report saved at: {REPORT_PATH}")


if __name__ == "__main__":
    main()
