
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

# Project configuration
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "validated_churn_model.joblib"
DATA_PATH = BASE_DIR / "data" / "Telco-Customer-Churn.csv"

st.set_page_config(
    page_title="ChurnIQ | Customer Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom styling and animations
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: linear-gradient(
        -45deg, #080D19, #11152B, #17143A, #080D19
    );
    background-size: 400% 400%;
    animation: backgroundFlow 15s ease infinite;
    color: #F1F5F9;
}

@keyframes backgroundFlow {
    0% { background-position: 0% 50%; }
    50% { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}

.block-container {
    max-width: 1450px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

[data-testid="stSidebar"] {
    background: #0D1424;
    border-right: 1px solid #25334B;
}

.hero {
    position: relative;
    overflow: hidden;
    background: linear-gradient(120deg, #172554, #312E81, #1E1B4B);
    border: 1px solid #4338CA;
    border-radius: 20px;
    padding: 32px;
    margin-bottom: 28px;
    animation: fadeUp 0.9s ease both;
}

.hero h1 {
    color: #FFFFFF;
    font-size: 34px;
    font-weight: 800;
    margin-bottom: 8px;
}

.hero p {
    color: #C7D2FE;
    margin: 0;
}

.hero::after {
    content: "";
    position: absolute;
    width: 230px;
    height: 230px;
    right: -60px;
    top: -90px;
    background: radial-gradient(
        circle, rgba(129,140,248,0.4), transparent 70%
    );
    animation: glow 5s ease-in-out infinite alternate;
}

@keyframes glow {
    from { transform: translateX(-15px) scale(0.8); }
    to { transform: translateX(20px) scale(1.3); }
}

@keyframes fadeUp {
    from { opacity: 0; transform: translateY(20px); }
    to { opacity: 1; transform: translateY(0); }
}

.metric-card {
    background: linear-gradient(145deg, #18243A, #101827);
    border: 1px solid #293951;
    border-radius: 16px;
    padding: 22px;
    min-height: 130px;
    animation: fadeUp 0.8s ease both;
    transition: all 0.3s ease;
}

.metric-card:hover {
    transform: translateY(-7px);
    border-color: #818CF8;
    box-shadow: 0 12px 30px rgba(99,102,241,0.2);
}

.metric-label {
    color: #94A3B8;
    font-size: 12px;
    font-weight: 600;
    letter-spacing: 1px;
}

.metric-value {
    color: #F8FAFC;
    font-size: 29px;
    font-weight: 800;
    margin-top: 12px;
}

.metric-note {
    color: #818CF8;
    font-size: 12px;
    margin-top: 5px;
}

.section-title {
    font-size: 21px;
    font-weight: 700;
    margin: 28px 0 16px;
    animation: fadeUp 0.7s ease both;
}

div[data-testid="stForm"] {
    background: #111B2D;
    border: 1px solid #293951;
    border-radius: 16px;
    padding: 22px;
}

.stButton button,
div[data-testid="stFormSubmitButton"] button {
    background: linear-gradient(90deg, #4F46E5, #7C3AED);
    color: white;
    border: none;
    border-radius: 10px;
    font-weight: 700;
    transition: all 0.25s ease;
}

.stButton button:hover,
div[data-testid="stFormSubmitButton"] button:hover {
    transform: translateY(-3px);
    box-shadow: 0 8px 25px rgba(99,102,241,0.35);
}

div[data-testid="stMetric"] {
    background: #141E32;
    border: 1px solid #293951;
    border-radius: 14px;
    padding: 16px;
}

div[data-testid="stProgressBar"] > div > div {
    background: linear-gradient(90deg, #6366F1, #A78BFA);
}

[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {
    color: #E2E8F0;
}

@media (prefers-reduced-motion: reduce) {
    *, *::before, *::after {
        animation: none !important;
        transition: none !important;
    }
}
</style>
""", unsafe_allow_html=True)


# Load trained model and dataset
@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Validated model file not found.")
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError("Dataset file not found.")

    data = pd.read_csv(DATA_PATH)
    data["TotalCharges"] = pd.to_numeric(
        data["TotalCharges"], errors="coerce"
    )
    return data.dropna(subset=["TotalCharges"])


try:
    artifact = load_model()
    df = load_data()
except Exception as error:
    st.error(f"Unable to load project files: {error}")
    st.stop()


# Sidebar
with st.sidebar:
    st.markdown("## ◈ ChurnIQ")
    st.caption("CUSTOMER INTELLIGENCE")
    st.divider()

    page = st.radio(
        "NAVIGATION",
        ["Overview", "Customer Prediction", "Model Insights"],
    )

    st.divider()
    st.caption("POWERED BY MACHINE LEARNING")
    st.caption("Python • Scikit-learn • Streamlit")


# Main header
st.markdown("""
<div class="hero">
    <h1>Customer Churn Intelligence</h1>
    <p>Understand customer behaviour. Discover churn patterns.
    Make data-driven decisions.</p>
</div>
""", unsafe_allow_html=True)


# Overview
if page == "Overview":

    total = len(df)
    churned = int((df["Churn"] == "Yes").sum())
    retained = int((df["Churn"] == "No").sum())
    churn_rate = churned / total * 100

    st.markdown(
        '<div class="section-title">Business Overview</div>',
        unsafe_allow_html=True,
    )

    columns = st.columns(4)

    cards = [
        ("TOTAL CUSTOMERS", f"{total:,}", "Dataset records"),
        ("CHURNED CUSTOMERS", f"{churned:,}", "Customers who left"),
        ("RETAINED CUSTOMERS", f"{retained:,}", "Active customers"),
        ("CHURN RATE", f"{churn_rate:.2f}%", "Overall churn percentage"),
    ]

    for column, (label, value, note) in zip(columns, cards):
        with column:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">{label}</div>
                <div class="metric-value">{value}</div>
                <div class="metric-note">{note}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-title">Customer Analytics</div>',
        unsafe_allow_html=True,
    )

    left, right = st.columns(2)

    with left:
        st.markdown("#### Churn Distribution")
        st.bar_chart(
            df["Churn"].value_counts(),
            color="#818CF8",
        )

    with right:
        st.markdown("#### Churn by Contract")
        contract_data = (
            df.groupby(["Contract", "Churn"])
            .size()
            .unstack(fill_value=0)
        )
        st.bar_chart(contract_data, color=["#818CF8", "#22D3EE"])

    st.markdown("#### Customer Tenure Distribution")
    st.bar_chart(
        df["tenure"].value_counts().sort_index(),
        color="#A78BFA",
    )


# Customer prediction
elif page == "Customer Prediction":

    st.markdown(
        '<div class="section-title">Customer Risk Assessment</div>',
        unsafe_allow_html=True,
    )

    st.write("Enter customer information to estimate churn probability.")

    with st.form("prediction_form"):

        col1, col2, col3 = st.columns(3)

        with col1:
            gender = st.selectbox("Gender", ["Male", "Female"])
            senior = st.selectbox("Senior Citizen", [0, 1])
            partner = st.selectbox("Partner", ["Yes", "No"])
            dependents = st.selectbox("Dependents", ["Yes", "No"])
            tenure = st.number_input("Tenure (months)", 0, 72, 12)
            phone = st.selectbox("Phone Service", ["Yes", "No"])
            lines = st.selectbox(
                "Multiple Lines",
                ["No", "Yes", "No phone service"],
            )

        with col2:
            internet = st.selectbox(
                "Internet Service", ["DSL", "Fiber optic", "No"]
            )
            security = st.selectbox(
                "Online Security", ["No", "Yes", "No internet service"]
            )
            backup = st.selectbox(
                "Online Backup", ["No", "Yes", "No internet service"]
            )
            protection = st.selectbox(
                "Device Protection", ["No", "Yes", "No internet service"]
            )
            support = st.selectbox(
                "Tech Support", ["No", "Yes", "No internet service"]
            )
            tv = st.selectbox(
                "Streaming TV", ["No", "Yes", "No internet service"]
            )
            movies = st.selectbox(
                "Streaming Movies", ["No", "Yes", "No internet service"]
            )

        with col3:
            contract = st.selectbox(
                "Contract", ["Month-to-month", "One year", "Two year"]
            )
            paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
            payment = st.selectbox(
                "Payment Method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)",
                ],
            )
            monthly = st.number_input(
                "Monthly Charges", min_value=0.0, value=70.0
            )
            total = st.number_input(
                "Total Charges", min_value=0.0, value=840.0
            )

        submitted = st.form_submit_button(
            "✦ Analyse Customer Churn",
            use_container_width=True,
        )

    if submitted:

        customer = pd.DataFrame([{
            "gender": gender,
            "SeniorCitizen": senior,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone,
            "MultipleLines": lines,
            "InternetService": internet,
            "OnlineSecurity": security,
            "OnlineBackup": backup,
            "DeviceProtection": protection,
            "TechSupport": support,
            "StreamingTV": tv,
            "StreamingMovies": movies,
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment,
            "MonthlyCharges": monthly,
            "TotalCharges": total,
        }])

        customer = customer[artifact["features"]]

        probability = artifact["model"].predict_proba(customer)[0][1]
        threshold = artifact["threshold"]
        prediction = int(probability >= threshold)

        st.divider()
        st.markdown("### Prediction Results")

        result1, result2 = st.columns(2)

        with result1:
            st.metric("Churn Probability", f"{probability * 100:.2f}%")
            st.progress(float(probability))

        with result2:
            st.metric("Decision Threshold", f"{threshold * 100:.0f}%")

        if prediction:
            st.error("⚠️ Customer is at risk of churning.")
        else:
            st.success("✓ Customer is unlikely to churn.")

        st.caption("This prediction is an estimate, not a guarantee.")

        with st.expander("View customer details"):
            st.dataframe(customer, use_container_width=True)


# Model insights
elif page == "Model Insights":

    st.markdown(
        '<div class="section-title">Model Performance</div>',
        unsafe_allow_html=True,
    )

    st.caption("Evaluation on the held-out test dataset.")

    columns = st.columns(5)

    metrics = [
        ("ACCURACY", "76.40%"),
        ("PRECISION", "53.90%"),
        ("RECALL", "77.54%"),
        ("F1 SCORE", "63.60%"),
        ("ROC-AUC", "83.84%"),
    ]

    for column, (label, value) in zip(columns, metrics):
        with column:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">{label}</div>
                <div class="metric-value">{value}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-title">Model Information</div>',
        unsafe_allow_html=True,
    )

    st.markdown("""
    <div class="metric-card">
        <h3>Gradient Boosting Classifier</h3>
        <p>Supervised machine learning model for customer churn prediction.</p>
        <p><b>Training split:</b> 60%</p>
        <p><b>Validation split:</b> 20%</p>
        <p><b>Test split:</b> 20%</p>
        <p><b>Decision threshold:</b> 0.30</p>
    </div>
    """, unsafe_allow_html=True)

    st.info(
        "The decision threshold was selected on validation data. "
        "The displayed metrics come from the separate test dataset."
    )


st.divider()
st.caption("ChurnIQ | Customer Churn Intelligence | Machine Learning Project")
