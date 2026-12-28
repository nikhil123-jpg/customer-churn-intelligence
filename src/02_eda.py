
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "Telco-Customer-Churn.csv"
FIGURE_DIR = BASE_DIR / "reports" / "figures"
SUMMARY_PATH = BASE_DIR / "reports" / "eda_summary.txt"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")


def load_data():
    """Load and prepare the customer churn dataset."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)

    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"], errors="coerce"
    )

    df.dropna(subset=["TotalCharges"], inplace=True)

    df["SeniorCitizen"] = df["SeniorCitizen"].map(
        {0: "No", 1: "Yes"}
    )

    return df


def save_plot(filename):
    """Save the current plot and close the figure."""
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / filename, dpi=300, bbox_inches="tight")
    plt.close()


def perform_eda(df):
    """Generate visual reports for the churn dataset."""

    # 1. Churn distribution
    plt.figure(figsize=(7, 5))
    sns.countplot(data=df, x="Churn", hue="Churn", legend=False)
    plt.title("Customer Churn Distribution")
    plt.xlabel("Churn")
    plt.ylabel("Number of Customers")
    save_plot("01_churn_distribution.png")

    # 2. Customer tenure
    plt.figure(figsize=(9, 5))
    sns.histplot(
        data=df,
        x="tenure",
        hue="Churn",
        bins=30,
        kde=True,
        multiple="stack"
    )
    plt.title("Customer Tenure Distribution")
    plt.xlabel("Tenure (Months)")
    plt.ylabel("Number of Customers")
    save_plot("02_tenure_distribution.png")

    # 3. Monthly charges by churn status
    plt.figure(figsize=(8, 5))
    sns.boxplot(data=df, x="Churn", y="MonthlyCharges")
    plt.title("Monthly Charges by Churn Status")
    plt.xlabel("Churn")
    plt.ylabel("Monthly Charges")
    save_plot("03_monthly_charges.png")

    # 4. Contract type and churn
    contract_data = pd.crosstab(
        df["Contract"], df["Churn"], normalize="index"
    )

    contract_data.plot(
        kind="bar",
        stacked=True,
        figsize=(9, 5)
    )
    plt.title("Churn Rate by Contract Type")
    plt.xlabel("Contract Type")
    plt.ylabel("Proportion of Customers")
    plt.legend(title="Churn")
    save_plot("04_contract_churn.png")

    # 5. Internet service and churn
    internet_data = pd.crosstab(
        df["InternetService"], df["Churn"], normalize="index"
    )

    internet_data.plot(
        kind="bar",
        stacked=True,
        figsize=(9, 5)
    )
    plt.title("Churn Rate by Internet Service")
    plt.xlabel("Internet Service")
    plt.ylabel("Proportion of Customers")
    plt.legend(title="Churn")
    save_plot("05_internet_churn.png")

    # 6. Correlation between numerical features
    numeric_df = df.select_dtypes(include="number")

    plt.figure(figsize=(10, 7))
    sns.heatmap(
        numeric_df.corr(),
        annot=True,
        cmap="coolwarm",
        fmt=".2f"
    )
    plt.title("Correlation Heatmap")
    save_plot("06_correlation_heatmap.png")

    # 7. Churn rate across tenure groups
    df["TenureGroup"] = pd.cut(
        df["tenure"],
        bins=[0, 12, 24, 48, 72],
        labels=["0-12", "13-24", "25-48", "49-72"],
        include_lowest=True
    )

    tenure_churn = (
        df.groupby("TenureGroup", observed=False)["Churn"]
        .apply(lambda x: (x == "Yes").mean() * 100)
    )

    plt.figure(figsize=(8, 5))
    sns.barplot(
        x=tenure_churn.index,
        y=tenure_churn.values
    )
    plt.title("Churn Rate by Tenure Group")
    plt.xlabel("Tenure (Months)")
    plt.ylabel("Churn Rate (%)")
    save_plot("07_tenure_group_churn.png")


def create_summary(df):
    """Write key dataset statistics to a text report."""

    churn_rate = (df["Churn"] == "Yes").mean() * 100
    retained_rate = (df["Churn"] == "No").mean() * 100

    summary = [
        "CUSTOMER CHURN - EDA SUMMARY",
        "=" * 35,
        f"Total customers: {len(df)}",
        f"Total features: {df.shape[1]}",
        f"Churned customers: {(df['Churn'] == 'Yes').sum()}",
        f"Retained customers: {(df['Churn'] == 'No').sum()}",
        f"Churn rate: {churn_rate:.2f}%",
        f"Retention rate: {retained_rate:.2f}%",
        "",
        "Average tenure:",
        f"{df['tenure'].mean():.2f} months",
        "",
        "Average monthly charges:",
        f"{df['MonthlyCharges'].mean():.2f}",
        "",
        "Average total charges:",
        f"{df['TotalCharges'].mean():.2f}",
    ]

    SUMMARY_PATH.write_text("\n".join(summary), encoding="utf-8")

    print("\n".join(summary))


def main():
    df = load_data()

    print(f"Dataset loaded successfully: {df.shape[0]} rows, {df.shape[1]} columns")

    perform_eda(df)
    create_summary(df)

    print(f"\nCharts saved in: {FIGURE_DIR}")
    print(f"Summary saved at: {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
