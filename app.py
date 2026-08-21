import os
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st


# ---------------------------------------------------------
# Page configuration
# ---------------------------------------------------------
st.set_page_config(
    page_title="Customer Churn Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("📊 Customer Churn Analysis & Prediction")
st.caption("Interactive dashboard built from the Telco Customer Churn analysis.")


# ---------------------------------------------------------
# Paths
# ---------------------------------------------------------
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MODEL_PATH = ROOT / "customer_churn_logistic_model.pkl"


# ---------------------------------------------------------
# Helper functions
# ---------------------------------------------------------
@st.cache_data
def load_data():
    csv_files = list(DATA_DIR.glob("*.csv"))

    if not csv_files:
        raise FileNotFoundError(
            "No CSV file found inside the 'data' folder."
        )

    # Use the first CSV if only one exists.
    # If there are several, choose the largest one.
    csv_path = max(csv_files, key=lambda p: p.stat().st_size)
    data = pd.read_csv(csv_path)

    # Clean column names and string values.
    data.columns = data.columns.str.strip()

    for col in data.select_dtypes(include=["object", "string"]).columns:
        data[col] = data[col].astype("string").str.strip()

    return data, csv_path.name


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "customer_churn_logistic_model.pkl was not found in the project root."
        )
    return joblib.load(MODEL_PATH)


def make_model_features(input_df: pd.DataFrame, training_df: pd.DataFrame):
    """
    Recreate the same one-hot encoding approach used in the notebook:
        pd.get_dummies(..., drop_first=True)

    The resulting columns are aligned to the columns that were present
    during training.
    """
    raw = input_df.copy()

    # customerID was removed before training.
    if "customerID" in raw.columns:
        raw = raw.drop(columns=["customerID"])

    # Recreate training feature matrix.
    training_features = training_df.drop(
        columns=["Churn", "customerID"],
        errors="ignore"
    )

    training_encoded = pd.get_dummies(
        training_features,
        drop_first=True
    )

    input_encoded = pd.get_dummies(
        raw,
        drop_first=True
    )

    # Make sure the prediction row has exactly the same columns/order.
    input_encoded = input_encoded.reindex(
        columns=training_encoded.columns,
        fill_value=0
    )

    return input_encoded


# ---------------------------------------------------------
# Load data/model
# ---------------------------------------------------------
try:
    df, csv_name = load_data()
    model = load_model()
except Exception as e:
    st.error(str(e))
    st.info(
        "Expected structure:\n\n"
        "Customer-Churn-Project/\n"
        "├── app.py\n"
        "├── customer_churn_logistic_model.pkl\n"
        "└── data/\n"
        "    └── your_dataset.csv"
    )
    st.stop()


# ---------------------------------------------------------
# Basic cleaning for dashboard calculations
# ---------------------------------------------------------
dashboard_df = df.copy()

if "Churn" in dashboard_df.columns:
    dashboard_df["Churn"] = (
        dashboard_df["Churn"]
        .astype("string")
        .str.strip()
    )

# Numeric conversion where appropriate.
for col in ["tenure", "MonthlyCharges", "TotalCharges"]:
    if col in dashboard_df.columns:
        dashboard_df[col] = pd.to_numeric(
            dashboard_df[col],
            errors="coerce"
        )


# ---------------------------------------------------------
# Sidebar filters
# ---------------------------------------------------------
st.sidebar.header("🔎 Dashboard Filters")

filtered_df = dashboard_df.copy()

if "Contract" in dashboard_df.columns:
    contracts = sorted(
        dashboard_df["Contract"].dropna().unique().tolist()
    )
    selected_contracts = st.sidebar.multiselect(
        "Contract",
        contracts,
        default=contracts,
    )
    filtered_df = filtered_df[
        filtered_df["Contract"].isin(selected_contracts)
    ]

if "InternetService" in dashboard_df.columns:
    services = sorted(
        dashboard_df["InternetService"].dropna().unique().tolist()
    )
    selected_services = st.sidebar.multiselect(
        "Internet Service",
        services,
        default=services,
    )
    filtered_df = filtered_df[
        filtered_df["InternetService"].isin(selected_services)
    ]

if "PaymentMethod" in dashboard_df.columns:
    payments = sorted(
        dashboard_df["PaymentMethod"].dropna().unique().tolist()
    )
    selected_payments = st.sidebar.multiselect(
        "Payment Method",
        payments,
        default=payments,
    )
    filtered_df = filtered_df[
        filtered_df["PaymentMethod"].isin(selected_payments)
    ]


# ---------------------------------------------------------
# KPI cards
# ---------------------------------------------------------
total_customers = len(filtered_df)

if total_customers > 0 and "Churn" in filtered_df.columns:
    churned_customers = int(
        (filtered_df["Churn"] == "Yes").sum()
    )
    churn_rate = churned_customers / total_customers * 100
else:
    churned_customers = 0
    churn_rate = 0

avg_monthly = (
    filtered_df["MonthlyCharges"].mean()
    if "MonthlyCharges" in filtered_df.columns
    else 0
)

avg_tenure = (
    filtered_df["tenure"].mean()
    if "tenure" in filtered_df.columns
    else 0
)

k1, k2, k3, k4 = st.columns(4)

k1.metric("👥 Total Customers", f"{total_customers:,}")
k2.metric("🚨 Churned Customers", f"{churned_customers:,}")
k3.metric("📉 Churn Rate", f"{churn_rate:.2f}%")
k4.metric("💰 Avg Monthly Charges", f"${avg_monthly:,.2f}")


st.divider()


# ---------------------------------------------------------
# Dashboard charts
# ---------------------------------------------------------
if total_customers == 0:
    st.warning("No customers match the selected filters.")
    st.stop()

col1, col2 = st.columns(2)

with col1:
    if "Churn" in filtered_df.columns:
        churn_counts = (
            filtered_df["Churn"]
            .value_counts()
            .rename_axis("Churn")
            .reset_index(name="Customers")
        )

        fig = px.pie(
            churn_counts,
            names="Churn",
            values="Customers",
            hole=0.50,
            title="Customer Churn Distribution",
        )
        fig.update_traces(textposition="inside", textinfo="percent+label")
        st.plotly_chart(fig, use_container_width=True)

with col2:
    if "Contract" in filtered_df.columns and "Churn" in filtered_df.columns:
        contract_churn = (
            pd.crosstab(
                filtered_df["Contract"],
                filtered_df["Churn"],
                normalize="index",
            )
            .reset_index()
        )

        contract_long = contract_churn.melt(
            id_vars="Contract",
            var_name="Churn",
            value_name="Percentage",
        )
        contract_long["Percentage"] *= 100

        fig = px.bar(
            contract_long,
            x="Contract",
            y="Percentage",
            color="Churn",
            barmode="stack",
            title="Churn by Contract Type",
            labels={"Percentage": "Percentage (%)"},
        )
        st.plotly_chart(fig, use_container_width=True)


col3, col4 = st.columns(2)

with col3:
    if "PaymentMethod" in filtered_df.columns and "Churn" in filtered_df.columns:
        payment_churn = (
            filtered_df.groupby("PaymentMethod")["Churn"]
            .apply(lambda x: (x == "Yes").mean() * 100)
            .reset_index(name="Churn Rate")
            .sort_values("Churn Rate")
        )

        fig = px.bar(
            payment_churn,
            x="Churn Rate",
            y="PaymentMethod",
            orientation="h",
            text="Churn Rate",
            title="Churn Rate by Payment Method",
            labels={"Churn Rate": "Churn Rate (%)"},
        )
        fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        st.plotly_chart(fig, use_container_width=True)

with col4:
    if "InternetService" in filtered_df.columns and "Churn" in filtered_df.columns:
        service_churn = (
            filtered_df.groupby("InternetService")["Churn"]
            .apply(lambda x: (x == "Yes").mean() * 100)
            .reset_index(name="Churn Rate")
            .sort_values("Churn Rate")
        )

        fig = px.bar(
            service_churn,
            x="InternetService",
            y="Churn Rate",
            text="Churn Rate",
            title="Churn Rate by Internet Service",
            labels={"Churn Rate": "Churn Rate (%)"},
        )
        fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        st.plotly_chart(fig, use_container_width=True)


col5, col6 = st.columns(2)

with col5:
    if "tenure" in filtered_df.columns and "Churn" in filtered_df.columns:
        fig = px.histogram(
            filtered_df,
            x="tenure",
            color="Churn",
            nbins=24,
            marginal="box",
            title="Tenure Distribution by Churn",
            labels={"tenure": "Tenure (Months)"},
        )
        st.plotly_chart(fig, use_container_width=True)

with col6:
    if "MonthlyCharges" in filtered_df.columns and "Churn" in filtered_df.columns:
        fig = px.box(
            filtered_df,
            x="Churn",
            y="MonthlyCharges",
            color="Churn",
            title="Monthly Charges by Churn",
            labels={"MonthlyCharges": "Monthly Charges"},
        )
        st.plotly_chart(fig, use_container_width=True)


st.divider()


# ---------------------------------------------------------
# Prediction section
# ---------------------------------------------------------
st.header("🤖 Customer Churn Prediction")
st.write(
    "Enter customer details below. The saved Logistic Regression model "
    "will estimate the probability that the customer will churn."
)

# Create input form from columns available in the dataset.
input_values = {}

with st.form("prediction_form"):
    p1, p2, p3 = st.columns(3)

    # Common Telco columns
    with p1:
        if "gender" in dashboard_df.columns:
            input_values["gender"] = st.selectbox(
                "Gender",
                sorted(dashboard_df["gender"].dropna().unique())
            )

        if "SeniorCitizen" in dashboard_df.columns:
            input_values["SeniorCitizen"] = st.selectbox(
                "Senior Citizen",
                [0, 1],
                format_func=lambda x: "Yes" if x == 1 else "No"
            )

        if "Partner" in dashboard_df.columns:
            input_values["Partner"] = st.selectbox(
                "Partner",
                sorted(dashboard_df["Partner"].dropna().unique())
            )

        if "Dependents" in dashboard_df.columns:
            input_values["Dependents"] = st.selectbox(
                "Dependents",
                sorted(dashboard_df["Dependents"].dropna().unique())
            )

    with p2:
        if "tenure" in dashboard_df.columns:
            input_values["tenure"] = st.number_input(
                "Tenure (Months)",
                min_value=0,
                max_value=100,
                value=12,
                step=1
            )

        if "PhoneService" in dashboard_df.columns:
            input_values["PhoneService"] = st.selectbox(
                "Phone Service",
                sorted(dashboard_df["PhoneService"].dropna().unique())
            )

        if "MultipleLines" in dashboard_df.columns:
            input_values["MultipleLines"] = st.selectbox(
                "Multiple Lines",
                sorted(dashboard_df["MultipleLines"].dropna().unique())
            )

        if "InternetService" in dashboard_df.columns:
            input_values["InternetService"] = st.selectbox(
                "Internet Service",
                sorted(dashboard_df["InternetService"].dropna().unique())
            )

    with p3:
        if "OnlineSecurity" in dashboard_df.columns:
            input_values["OnlineSecurity"] = st.selectbox(
                "Online Security",
                sorted(dashboard_df["OnlineSecurity"].dropna().unique())
            )

        if "OnlineBackup" in dashboard_df.columns:
            input_values["OnlineBackup"] = st.selectbox(
                "Online Backup",
                sorted(dashboard_df["OnlineBackup"].dropna().unique())
            )

        if "DeviceProtection" in dashboard_df.columns:
            input_values["DeviceProtection"] = st.selectbox(
                "Device Protection",
                sorted(dashboard_df["DeviceProtection"].dropna().unique())
            )

        if "TechSupport" in dashboard_df.columns:
            input_values["TechSupport"] = st.selectbox(
                "Tech Support",
                sorted(dashboard_df["TechSupport"].dropna().unique())
            )

    p4, p5, p6 = st.columns(3)

    with p4:
        if "StreamingTV" in dashboard_df.columns:
            input_values["StreamingTV"] = st.selectbox(
                "Streaming TV",
                sorted(dashboard_df["StreamingTV"].dropna().unique())
            )

        if "StreamingMovies" in dashboard_df.columns:
            input_values["StreamingMovies"] = st.selectbox(
                "StreamingMovies",
                sorted(dashboard_df["StreamingMovies"].dropna().unique())
            )

    with p5:
        if "Contract" in dashboard_df.columns:
            input_values["Contract"] = st.selectbox(
                "Contract",
                sorted(dashboard_df["Contract"].dropna().unique())
            )

        if "PaperlessBilling" in dashboard_df.columns:
            input_values["PaperlessBilling"] = st.selectbox(
                "Paperless Billing",
                sorted(dashboard_df["PaperlessBilling"].dropna().unique())
            )

    with p6:
        if "PaymentMethod" in dashboard_df.columns:
            input_values["PaymentMethod"] = st.selectbox(
                "Payment Method",
                sorted(dashboard_df["PaymentMethod"].dropna().unique())
            )

        if "MonthlyCharges" in dashboard_df.columns:
            input_values["MonthlyCharges"] = st.number_input(
                "Monthly Charges",
                min_value=0.0,
                value=70.0,
                step=1.0
            )

        if "TotalCharges" in dashboard_df.columns:
            input_values["TotalCharges"] = st.number_input(
                "Total Charges",
                min_value=0.0,
                value=840.0,
                step=10.0
            )

    submitted = st.form_submit_button(
        "🔮 Predict Churn",
        use_container_width=True
    )

if submitted:
    try:
        prediction_row = pd.DataFrame([input_values])

        # Ensure numeric columns are numeric.
        for col in ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]:
            if col in prediction_row.columns:
                prediction_row[col] = pd.to_numeric(
                    prediction_row[col],
                    errors="coerce"
                )

        prediction_features = make_model_features(
            prediction_row,
            dashboard_df
        )

        prediction = int(model.predict(prediction_features)[0])
        probability = float(
            model.predict_proba(prediction_features)[0][1]
        )

        if prediction == 1:
            st.error(
                f"🚨 High churn risk — estimated probability: {probability:.1%}"
            )
        else:
            st.success(
                f"✅ Low churn risk — estimated probability: {probability:.1%}"
            )

        st.progress(min(max(probability, 0.0), 1.0))

    except Exception as e:
        st.error(f"Prediction failed: {e}")


# ---------------------------------------------------------
# Footer
# ---------------------------------------------------------
st.divider()
st.caption(
    f"Dataset: {csv_name} | Model: Logistic Regression | "
    "Customer Churn Prediction Project"
)