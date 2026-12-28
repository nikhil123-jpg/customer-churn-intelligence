
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


# ---------------------------------------------------------
# PROJECT CONFIGURATION
# ---------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "Telco-Customer-Churn.csv"
MODEL_PATH = BASE_DIR / "models" / "validated_churn_model.joblib"

st.set_page_config(
    page_title="ChurnIQ | Customer Intelligence",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------
# LOAD PROJECT DATA
# ---------------------------------------------------------

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)

    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"], errors="coerce"
    )

    df = df.dropna(subset=["TotalCharges"]).copy()
    return df


try:
    artifact = load_model()
    df = load_data()

    model = artifact["model"]
    threshold = artifact["threshold"]
    expected_features = artifact["features"]

except Exception as error:
    st.error(f"Project loading error: {error}")
    st.stop()


# ---------------------------------------------------------
# GLOBAL DESIGN SYSTEM
# ---------------------------------------------------------

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background:
        radial-gradient(circle at 10% 5%, #21134c 0%, transparent 27%),
        radial-gradient(circle at 90% 20%, #102c53 0%, transparent 30%),
        linear-gradient(135deg, #070b18, #0b1022 55%, #090d1c);
    color: #f4f6ff;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1550px;
}

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #10152b, #0a1020);
    border-right: 1px solid rgba(139, 124, 255, 0.18);
}

h1, h2, h3 {
    color: #f7f8ff !important;
    font-weight: 800 !important;
}

p, label, span {
    color: #c4cce3;
}

.hero {
    padding: 32px;
    border-radius: 24px;
    background:
        radial-gradient(circle at 85% 20%, rgba(0, 214, 255, .15), transparent 30%),
        linear-gradient(120deg, rgba(102, 70, 255, .20), rgba(22, 35, 74, .65));
    border: 1px solid rgba(142, 130, 255, .25);
    box-shadow: 0 15px 55px rgba(0,0,0,.25);
    margin-bottom: 25px;
    position: relative;
    overflow: hidden;
}

.hero:after {
    content: "";
    position: absolute;
    width: 240px;
    height: 240px;
    right: -90px;
    top: -110px;
    background: #6c5cff;
    filter: blur(100px);
    opacity: .35;
}

.hero-tag {
    color: #8ceaff;
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 3px;
}

.hero h1 {
    font-size: clamp(30px, 4vw, 48px);
    margin: 12px 0 8px;
    background: linear-gradient(90deg, #ffffff, #a89aff, #6deaff);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.hero p {
    font-size: 15px;
    color: #b7c2df;
    max-width: 700px;
}

.kpi {
    padding: 22px;
    min-height: 145px;
    border-radius: 19px;
    background: linear-gradient(145deg, #171e39, #10162c);
    border: 1px solid rgba(143, 130, 255, .20);
    box-shadow: 0 10px 30px rgba(0,0,0,.20);
    transition: all .3s ease;
    transform-style: preserve-3d;
}

.kpi:hover {
    transform: translateY(-7px) rotateX(3deg);
    border-color: #8b7cff;
    box-shadow: 0 16px 35px rgba(99, 80, 255, .20);
}

.kpi-label {
    font-size: 12px;
    color: #9da9c8;
    font-weight: 700;
    letter-spacing: 1px;
    text-transform: uppercase;
}

.kpi-value {
    font-size: 30px;
    color: white;
    font-weight: 900;
    margin-top: 12px;
}

.kpi-note {
    font-size: 12px;
    color: #8290b3;
    margin-top: 5px;
}

.panel {
    padding: 22px;
    border-radius: 20px;
    background: rgba(19, 27, 52, .82);
    border: 1px solid rgba(143, 130, 255, .16);
    box-shadow: 0 12px 30px rgba(0,0,0,.16);
    margin-bottom: 18px;
}

.section-label {
    color: #8ceaff;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 2px;
    margin-bottom: 7px;
}

div[data-testid="stMetric"] {
    background: #141c35;
    border: 1px solid #293458;
    padding: 16px;
    border-radius: 15px;
}

div[data-testid="stMetricValue"] {
    color: #ffffff;
}

.stButton > button {
    background: linear-gradient(100deg, #6654f5, #268de8);
    color: white;
    border: none;
    border-radius: 11px;
    font-weight: 700;
    padding: 10px 22px;
    transition: all .25s ease;
}

.stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 25px rgba(91, 91, 255, .35);
    color: white;
}

.stSelectbox label, .stNumberInput label,
.stSlider label, .stRadio label {
    color: #dce4ff !important;
}

div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div {
    background: #131b32;
    border-color: #344064;
}

[data-testid="stDataFrame"] {
    border: 1px solid #293458;
    border-radius: 12px;
    overflow: hidden;
}

.footer {
    text-align: center;
    color: #7482a5;
    font-size: 12px;
    padding: 25px 0 5px;
}

@keyframes glow {
    0% { opacity: .45; }
    50% { opacity: .9; }
    100% { opacity: .45; }
}

.live-dot {
    display: inline-block;
    height: 8px;
    width: 8px;
    border-radius: 50%;
    background: #48e6ad;
    box-shadow: 0 0 12px #48e6ad;
    animation: glow 1.8s infinite;
    margin-right: 7px;
}

@media (prefers-reduced-motion: reduce) {
    *, *:before, *:after {
        animation: none !important;
        transition: none !important;
    }
}

</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------
# HELPER FUNCTIONS
# ---------------------------------------------------------

def predict_customer(customer):
    customer = customer[expected_features]
    probability = model.predict_proba(customer)[0][1]
    prediction = int(probability >= threshold)
    return probability, prediction


def make_customer(
    gender,
    senior,
    partner,
    dependents,
    tenure,
    phone,
    lines,
    internet,
    security,
    backup,
    protection,
    support,
    tv,
    movies,
    contract,
    paperless,
    payment,
    monthly,
    total,
):
    return pd.DataFrame([{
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


def style_chart(fig, height=360):
    fig.update_layout(
        template="plotly_dark",
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(
            family="Inter",
            color="#dce4ff",
            size=12,
        ),
        margin=dict(l=15, r=15, t=45, b=15),
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            font=dict(color="#cbd5f0"),
        ),
        hoverlabel=dict(
            bgcolor="#171f3c",
            font_size=13,
            font_color="white",
        ),
    )
    return fig


def kpi_card(label, value, note):
    st.markdown(f"""
    <div class="kpi">
        <div class="kpi-label">{label}</div>
        <div class="kpi-value">{value}</div>
        <div class="kpi-note">{note}</div>
    </div>
    """, unsafe_allow_html=True)


def section_heading(tag, heading, description=None):
    st.markdown(f"""
    <div style="margin: 25px 0 15px;">
        <div class="section-label">{tag}</div>
        <h2 style="margin:0;">{heading}</h2>
        {f'<p style="color:#93a0c0;">{description}</p>' if description else ''}
    </div>
    """, unsafe_allow_html=True)


# ---------------------------------------------------------
# DATA ANALYSIS
# ---------------------------------------------------------

total_customers = len(df)
churned = int((df["Churn"] == "Yes").sum())
retained = total_customers - churned
churn_rate = churned / total_customers * 100

df["CustomerRisk"] = np.where(
    df["Churn"] == "Yes", "Churned", "Retained"
)

# Calculate actual churn probabilities for the customer dataset.
# This is a model-based risk estimate, not a causal conclusion.

@st.cache_data
def calculate_customer_risk(data):
    customers = data[expected_features]
    probabilities = model.predict_proba(customers)[:, 1]

    result = data.copy()
    result["ChurnProbability"] = probabilities
    result["RiskLevel"] = np.where(
        probabilities >= 0.60,
        "High",
        np.where(probabilities >= 0.30, "Medium", "Low")
    )
    return result


risk_df = calculate_customer_risk(df)


# ---------------------------------------------------------
# SIDEBAR
# ---------------------------------------------------------

with st.sidebar:

    st.markdown("""
    <div style="padding:12px 5px 25px;">
        <div style="font-size:12px;color:#8ceaff;letter-spacing:3px;">
            CUSTOMER ANALYTICS
        </div>
        <div style="font-size:27px;font-weight:900;color:white;">
            CHURN<span style="color:#8b7cff;">IQ</span>
        </div>
        <div style="font-size:11px;color:#8795b8;">
            BEYOND ANALYTICS
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(
        '<span class="live-dot"></span> Intelligence Engine Active',
        unsafe_allow_html=True
    )

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Command Center",
            "Risk Intelligence",
            "What-if Lab",
            "3D Customer Universe",
            "Model Intelligence",
        ],
    )

    st.divider()

    st.markdown("### Project Status")
    st.caption("Validated ML model loaded")
    st.caption(f"Decision threshold: {threshold:.2f}")
    st.caption(f"Dataset records: {total_customers:,}")

    st.divider()
    st.caption("ChurnIQ | Customer Intelligence Platform")
    st.caption("Built with Python, Streamlit & ML")


# ---------------------------------------------------------
# COMMAND CENTER
# ---------------------------------------------------------

if page == "Command Center":

    st.markdown("""
    <div class="hero">
        <div class="hero-tag">◈ CUSTOMER INTELLIGENCE PLATFORM</div>
        <h1>See the signals before customers leave.</h1>
        <p>
            An intelligent analytics command center for understanding
            customer behaviour, discovering churn patterns and exploring
            customer retention opportunities.
        </p>
        <div style="color:#48e6ad;font-size:12px;font-weight:700;">
            ● MODEL STATUS: OPERATIONAL
        </div>
    </div>
    """, unsafe_allow_html=True)

    section_heading(
        "EXECUTIVE OVERVIEW",
        "Your business at a glance",
        "A high-level view of customer activity and churn."
    )

    cols = st.columns(4)

    with cols[0]:
        kpi_card(
            "Total Customers",
            f"{total_customers:,}",
            "Customers in the dataset"
        )

    with cols[1]:
        kpi_card(
            "Churned Customers",
            f"{churned:,}",
            "Recorded customer churn"
        )

    with cols[2]:
        kpi_card(
            "Retained Customers",
            f"{retained:,}",
            "Customers who stayed"
        )

    with cols[3]:
        kpi_card(
            "Churn Rate",
            f"{churn_rate:.2f}%",
            "Overall historical churn"
        )

    section_heading(
        "BEHAVIOUR ANALYTICS",
        "Understand customer behaviour"
    )

    left, right = st.columns(2)

    with left:
        churn_fig = go.Figure(
            data=[
                go.Pie(
                    labels=["Retained", "Churned"],
                    values=[retained, churned],
                    hole=0.72,
                    marker=dict(
                        colors=["#22c99a", "#ff5478"],
                        line=dict(color="#10162c", width=4),
                    ),
                    textinfo="label+percent",
                    hovertemplate="%{label}: %{value:,}<extra></extra>",
                )
            ]
        )

        churn_fig.update_layout(
            title="Customer Retention Distribution",
            annotations=[dict(
                text=f"{churn_rate:.1f}%<br>CHURN",
                x=0.5,
                y=0.5,
                showarrow=False,
                font=dict(size=20, color="white"),
            )],
        )

        st.plotly_chart(
            style_chart(churn_fig),
            use_container_width=True
        )

    with right:
        contract_data = (
            df.groupby(["Contract", "Churn"])
            .size()
            .reset_index(name="Customers")
        )

        contract_fig = px.bar(
            contract_data,
            x="Contract",
            y="Customers",
            color="Churn",
            barmode="group",
            color_discrete_map={
                "Yes": "#ff5478",
                "No": "#536dfe",
            },
            title="Customer Churn by Contract",
            text_auto=True,
        )

        st.plotly_chart(
            style_chart(contract_fig),
            use_container_width=True
        )

    left, right = st.columns(2)

    with left:
        tenure_fig = px.histogram(
            df,
            x="tenure",
            color="Churn",
            nbins=30,
            barmode="overlay",
            opacity=0.78,
            color_discrete_map={
                "Yes": "#ff5478",
                "No": "#26c6da",
            },
            title="Customer Tenure Distribution",
        )

        st.plotly_chart(
            style_chart(tenure_fig),
            use_container_width=True
        )

    with right:
        charge_fig = px.box(
            df,
            x="Churn",
            y="MonthlyCharges",
            color="Churn",
            color_discrete_map={
                "Yes": "#ff5478",
                "No": "#536dfe",
            },
            title="Monthly Charges vs Churn",
        )

        st.plotly_chart(
            style_chart(charge_fig),
            use_container_width=True
        )

    section_heading(
        "BUSINESS INSIGHTS",
        "Patterns worth investigating"
    )

    contract_rate = (
        df.groupby("Contract")["Churn"]
        .apply(lambda x: (x == "Yes").mean() * 100)
        .sort_values(ascending=False)
    )

    highest_contract = contract_rate.index[0]

    st.markdown(f"""
    <div class="panel">
        <div class="section-label">CONTRACT ANALYSIS</div>
        <h3>{highest_contract} contracts show the highest historical churn rate.</h3>
        <p>
            Their observed churn rate is {contract_rate.iloc[0]:.1f}%.
            This is a useful area for further customer retention analysis.
        </p>
    </div>
    """, unsafe_allow_html=True)


# ---------------------------------------------------------
# RISK INTELLIGENCE
# ---------------------------------------------------------

elif page == "Risk Intelligence":

    st.markdown("""
    <div class="hero">
        <div class="hero-tag">◈ PREDICTIVE CUSTOMER ANALYTICS</div>
        <h1>Risk Intelligence</h1>
        <p>
            Explore customer-level churn probabilities generated
            by the validated machine learning model.
        </p>
    </div>
    """, unsafe_allow_html=True)

    section_heading(
        "RISK SEGMENTATION",
        "Customer risk distribution"
    )

    risk_counts = (
        risk_df["RiskLevel"]
        .value_counts()
        .reindex(["High", "Medium", "Low"], fill_value=0)
    )

    cols = st.columns(3)

    with cols[0]:
        kpi_card("High Risk", f"{risk_counts['High']:,}",
                 "Model probability ≥ 60%")

    with cols[1]:
        kpi_card("Medium Risk", f"{risk_counts['Medium']:,}",
                 "Model probability 30–59.9%")

    with cols[2]:
        kpi_card("Low Risk", f"{risk_counts['Low']:,}",
                 "Model probability below 30%")

    risk_fig = px.pie(
        names=risk_counts.index,
        values=risk_counts.values,
        hole=0.65,
        color=risk_counts.index,
        color_discrete_map={
            "High": "#ff5478",
            "Medium": "#ffbd59",
            "Low": "#22c99a",
        },
        title="Predicted Customer Risk Segments",
    )

    st.plotly_chart(
        style_chart(risk_fig, 380),
        use_container_width=True
    )

    section_heading(
        "CUSTOMER EXPLORER",
        "Find customers by risk level"
    )

    selected_risk = st.multiselect(
        "Choose risk segments",
        ["High", "Medium", "Low"],
        default=["High", "Medium"],
    )

    search_id = st.text_input(
        "Search customer ID",
        placeholder="Enter customer ID..."
    )

    filtered = risk_df[
        risk_df["RiskLevel"].isin(selected_risk)
    ].copy()

    if search_id:
        filtered = filtered[
            filtered["customerID"].astype(str).str.contains(
                search_id,
                case=False,
                na=False
            )
        ]

    display_columns = [
        "customerID",
        "tenure",
        "Contract",
        "MonthlyCharges",
        "ChurnProbability",
        "RiskLevel",
        "Churn",
    ]

    filtered = filtered.sort_values(
        "ChurnProbability",
        ascending=False
    )

    display = filtered[display_columns].copy()
    display["ChurnProbability"] = (
        display["ChurnProbability"] * 100
    ).round(2).astype(str) + "%"

    st.dataframe(
        display.head(100),
        use_container_width=True,
        hide_index=True,
    )

    st.caption(
        "Showing up to 100 customers. Risk groups are model-generated "
        "segments, not confirmed future outcomes."
    )


# ---------------------------------------------------------
# WHAT-IF LAB
# ---------------------------------------------------------

elif page == "What-if Lab":

    st.markdown("""
    <div class="hero">
        <div class="hero-tag">◈ INTERACTIVE SCENARIO SIMULATION</div>
        <h1>What-if Lab</h1>
        <p>
            Change customer details and observe how the model's
            predicted churn probability responds.
        </p>
    </div>
    """, unsafe_allow_html=True)

    section_heading(
        "SCENARIO BUILDER",
        "Create a customer profile"
    )

    with st.form("what_if_form"):

        c1, c2, c3 = st.columns(3)

        with c1:
            gender = st.selectbox(
                "Gender", ["Male", "Female"]
            )
            senior = st.selectbox(
                "Senior Citizen", [0, 1]
            )
            partner = st.selectbox(
                "Partner", ["Yes", "No"]
            )
            dependents = st.selectbox(
                "Dependents", ["Yes", "No"]
            )
            tenure = st.slider(
                "Tenure (months)", 0, 72, 12
            )
            phone = st.selectbox(
                "Phone Service", ["Yes", "No"]
            )
            lines = st.selectbox(
                "Multiple Lines", ["No", "Yes", "No phone service"]
            )

        with c2:
            internet = st.selectbox(
                "Internet Service",
                ["DSL", "Fiber optic", "No"]
            )
            security = st.selectbox(
                "Online Security",
                ["No", "Yes", "No internet service"]
            )
            backup = st.selectbox(
                "Online Backup",
                ["No", "Yes", "No internet service"]
            )
            protection = st.selectbox(
                "Device Protection",
                ["No", "Yes", "No internet service"]
            )
            support = st.selectbox(
                "Tech Support",
                ["No", "Yes", "No internet service"]
            )
            tv = st.selectbox(
                "Streaming TV",
                ["No", "Yes", "No internet service"]
            )
            movies = st.selectbox(
                "Streaming Movies",
                ["No", "Yes", "No internet service"]
            )

        with c3:
            contract = st.selectbox(
                "Contract",
                ["Month-to-month", "One year", "Two year"]
            )
            paperless = st.selectbox(
                "Paperless Billing", ["Yes", "No"]
            )
            payment = st.selectbox(
                "Payment Method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)",
                ]
            )
            monthly = st.number_input(
                "Monthly Charges",
                min_value=0.0,
                max_value=200.0,
                value=70.0,
            )
            total = st.number_input(
                "Total Charges",
                min_value=0.0,
                max_value=10000.0,
                value=840.0,
            )

        submitted = st.form_submit_button(
            "ANALYSE CUSTOMER"
        )

    if submitted:

        customer = make_customer(
            gender,
            senior,
            partner,
            dependents,
            tenure,
            phone,
            lines,
            internet,
            security,
            backup,
            protection,
            support,
            tv,
            movies,
            contract,
            paperless,
            payment,
            monthly,
            total,
        )

        try:
            probability, prediction = predict_customer(customer)

            st.divider()

            section_heading(
                "MODEL RESULT",
                "Customer churn analysis"
            )

            a, b = st.columns(2)

            with a:
                st.metric(
                    "Predicted Churn Probability",
                    f"{probability * 100:.2f}%"
                )

                st.progress(
                    float(np.clip(probability, 0, 1))
                )

            with b:
                if prediction == 1:
                    st.error(
                        "Higher predicted churn risk "
                        "according to the selected threshold."
                    )
                else:
                    st.success(
                        "Below the model's churn decision threshold."
                    )

                st.caption(
                    f"Decision threshold: {threshold:.2f}"
                )

            # Compare two illustrative customer scenarios.
            # Only one input is changed at a time.

            section_heading(
                "SCENARIO COMPARISON",
                "Explore changes in customer details"
            )

            baseline = customer.copy()

            scenario_a = customer.copy()
            scenario_b = customer.copy()

            scenario_a.loc[0, "Contract"] = "One year"
            scenario_b.loc[0, "Contract"] = "Two year"

            p_base = model.predict_proba(
                baseline[expected_features]
            )[0][1]

            p_a = model.predict_proba(
                scenario_a[expected_features]
            )[0][1]

            p_b = model.predict_proba(
                scenario_b[expected_features]
            )[0][1]

            comparison = pd.DataFrame({
                "Scenario": [
                    "Current Profile",
                    "One Year Contract",
                    "Two Year Contract",
                ],
                "Predicted Probability": [
                    p_base * 100,
                    p_a * 100,
                    p_b * 100,
                ],
            })

            scenario_fig = px.bar(
                comparison,
                x="Scenario",
                y="Predicted Probability",
                color="Scenario",
                text_auto=".2f",
                title="Model Probability Across Contract Scenarios",
                color_discrete_sequence=[
                    "#8b7cff",
                    "#26c6da",
                    "#22c99a",
                ],
            )

            scenario_fig.update_yaxes(
                title="Predicted churn probability (%)",
                range=[0, 100],
            )

            st.plotly_chart(
                style_chart(scenario_fig, 400),
                use_container_width=True
            )

            st.info(
                "This is model-based sensitivity analysis. "
                "It does not establish that changing a contract "
                "will causally change a customer's behaviour."
            )

        except Exception as error:
            st.error(f"Prediction failed: {error}")


# ---------------------------------------------------------
# 3D CUSTOMER UNIVERSE
# ---------------------------------------------------------

elif page == "3D Customer Universe":

    st.markdown("""
    <div class="hero">
        <div class="hero-tag">◈ THREE-DIMENSIONAL DATA EXPLORATION</div>
        <h1>3D Customer Universe</h1>
        <p>
            Explore customers in a three-dimensional analytical space.
            Rotate, zoom and hover to investigate customer patterns.
        </p>
    </div>
    """, unsafe_allow_html=True)

    section_heading(
        "INTERACTIVE DATA SPACE",
        "Explore the customer universe"
    )

    universe = df.sample(
        n=min(1200, len(df)),
        random_state=42
    ).copy()

    universe["Churn Status"] = universe["Churn"].map({
        "Yes": "Churned",
        "No": "Retained",
    })

    fig3d = px.scatter_3d(
        universe,
        x="tenure",
        y="MonthlyCharges",
        z="TotalCharges",
        color="Churn Status",
        symbol="Churn Status",
        hover_name="customerID",
        hover_data=[
            "Contract",
            "InternetService",
            "PaymentMethod",
        ],
        color_discrete_map={
            "Churned": "#ff5478",
            "Retained": "#36c9ff",
        },
        opacity=0.78,
        title="Customer Distribution in 3D Space",
    )

    fig3d.update_traces(
        marker=dict(
            size=4,
            line=dict(width=0.2, color="#ffffff"),
        )
    )

    fig3d.update_layout(
        scene=dict(
            xaxis_title="Tenure (Months)",
            yaxis_title="Monthly Charges",
            zaxis_title="Total Charges",
            bgcolor="rgba(0,0,0,0)",
            xaxis=dict(
                gridcolor="#273354",
                zerolinecolor="#52618a",
            ),
            yaxis=dict(
                gridcolor="#273354",
                zerolinecolor="#52618a",
            ),
            zaxis=dict(
                gridcolor="#273354",
                zerolinecolor="#52618a",
            ),
        ),
        height=720,
    )

    st.plotly_chart(
        fig3d,
        use_container_width=True,
        config={
            "displayModeBar": True,
            "scrollZoom": True,
        },
    )

    st.markdown("""
    <div class="panel">
        <div class="section-label">HOW TO EXPLORE</div>
        <p>
            🖱️ Drag to rotate the universe.
            <br>
            🔍 Scroll to zoom in and out.
            <br>
            📍 Hover over a point to inspect customer details.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.caption(
        "The 3D chart displays a reproducible sample of up to "
        "1,200 customers from the dataset."
    )


# ---------------------------------------------------------
# MODEL INTELLIGENCE
# ---------------------------------------------------------

elif page == "Model Intelligence":

    st.markdown("""
    <div class="hero">
        <div class="hero-tag">◈ MACHINE LEARNING PERFORMANCE</div>
        <h1>Model Intelligence</h1>
        <p>
            Review the validated model's performance and understand
            how it supports customer churn prediction.
        </p>
    </div>
    """, unsafe_allow_html=True)

    section_heading(
        "VALIDATION RESULTS",
        "Held-out test performance"
    )

    metrics = {
        "Accuracy": 76.40,
        "Precision": 53.90,
        "Recall": 77.54,
        "F1 Score": 63.60,
        "ROC-AUC": 83.84,
    }

    cols = st.columns(5)

    for col, (name, value) in zip(cols, metrics.items()):
        with col:
            kpi_card(
                name,
                f"{value:.2f}%",
                "Validated test result"
            )

    metric_df = pd.DataFrame({
        "Metric": list(metrics.keys()),
        "Score": list(metrics.values()),
    })

    metric_fig = px.bar(
        metric_df,
        x="Metric",
        y="Score",
        color="Score",
        color_continuous_scale=[
            "#5142c7",
            "#268de8",
            "#35d4c0",
        ],
        text_auto=".2f",
        title="Model Performance Metrics",
    )

    metric_fig.update_yaxes(range=[0, 100])

    st.plotly_chart(
        style_chart(metric_fig, 400),
        use_container_width=True
    )

    section_heading(
        "MODEL CONFIGURATION",
        "How the prediction engine works"
    )

    st.markdown(f"""
    <div class="panel">
        <div class="section-label">SELECTED MODEL</div>
        <h3>Gradient Boosting Classifier</h3>
        <p>
            The model combines multiple decision trees sequentially.
            Each new tree attempts to improve the errors made by
            the previous trees.
        </p>
        <hr style="border-color:#293458;">
        <p><b>Decision threshold:</b> {threshold:.2f}</p>
        <p><b>Input features:</b> {len(expected_features)}</p>
        <p><b>Evaluation:</b> Separate held-out test dataset</p>
    </div>
    """, unsafe_allow_html=True)

    section_heading(
        "FEATURE IMPORTANCE",
        "What information does the model use?"
    )

    estimator = model

    if hasattr(model, "named_steps"):
        for step in model.named_steps.values():
            if hasattr(step, "feature_importances_"):
                estimator = step
                break

    if hasattr(estimator, "feature_importances_"):

        importance = estimator.feature_importances_

        if len(importance) == len(expected_features):

            importance_df = pd.DataFrame({
                "Feature": expected_features,
                "Importance": importance,
            }).sort_values(
                "Importance",
                ascending=True
            )

            importance_fig = px.bar(
                importance_df,
                x="Importance",
                y="Feature",
                orientation="h",
                color="Importance",
                color_continuous_scale=[
                    "#5142c7",
                    "#268de8",
                    "#35d4c0",
                ],
                title="Model Feature Importance",
            )

            st.plotly_chart(
                style_chart(importance_fig, 550),
                use_container_width=True
            )

        else:
            st.info(
                "The model's transformed feature names do not match "
                "the original input columns, so a feature importance "
                "chart cannot be displayed safely here."
            )

    else:
        st.info(
            "Feature importance is not exposed by this model object."
        )

    st.markdown("""
    <div class="panel">
        <div class="section-label">UNDERSTANDING THE METRICS</div>
        <p><b>Accuracy:</b> Overall proportion of correct predictions.</p>
        <p><b>Precision:</b> How many predicted churn cases were actually churn cases.</p>
        <p><b>Recall:</b> How many actual churn cases the model identified.</p>
        <p><b>F1 Score:</b> Balance between precision and recall.</p>
        <p><b>ROC-AUC:</b> How well the model separates the two classes across thresholds.</p>
    </div>
    """, unsafe_allow_html=True)


# ---------------------------------------------------------
# FOOTER
# ---------------------------------------------------------

st.markdown("""
<div class="footer">
    CHURNIQ · BEYOND ANALYTICS
    <br>
    Customer Intelligence Platform | Python · Machine Learning · Streamlit · Plotly
</div>
""", unsafe_allow_html=True)
