from textwrap import dedent
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st


# --------------------------------------------------
# 1. PAGE SETTINGS
# --------------------------------------------------

st.set_page_config(
    page_title="ChurnIQ | Customer Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "Model" / "churn_model.pkl"
THRESHOLD_PATH = BASE_DIR / "Model" / "churn_threshold.pkl"
DATASET_PATH = BASE_DIR / "WA_Fn-UseC_-Telco-Customer-Churn.csv"


# --------------------------------------------------
# 2. DARK THEME DESIGN
# --------------------------------------------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #0B1120;
    color: #E5EAF3;
}

[data-testid="stSidebar"] {
    background: #111A2B;
    border-right: 1px solid #26344A;
}

[data-testid="stSidebar"] * {
    color: #DCE5F2;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1450px;
}

h1, h2, h3 {
    color: #F4F7FC !important;
    font-weight: 700 !important;
}

p, label, .stMarkdown {
    color: #B8C4D8;
}

div[data-testid="stMetric"] {
    background: #141F32;
    border: 1px solid #263750;
    padding: 20px;
    border-radius: 13px;
}

div[data-testid="stMetricLabel"] {
    color: #A9B8CE;
}

div[data-testid="stMetricValue"] {
    color: #F4F7FC;
}

div[data-testid="stMetricDelta"] {
    color: #55D6A5;
}

div[data-testid="stForm"] {
    background: #141F32;
    padding: 22px;
    border: 1px solid #263750;
    border-radius: 14px;
}

.stTextInput input,
.stNumberInput input,
.stSelectbox div[data-baseweb="select"] {
    background: #101A2B;
    color: #F4F7FC;
}

/* Main prediction button */
[data-testid="stFormSubmitButton"] button {
    background: linear-gradient(135deg, #2563EB, #3978F6) !important;
    color: #FFFFFF !important;
    opacity: 1 !important;
    font-size: 16px !important;
    font-weight: 700 !important;
    letter-spacing: 0.4px;
    border: 1px solid #5594FF !important;
    border-radius: 10px !important;
    min-height: 52px;
    box-shadow: 0 4px 14px rgba(37, 99, 235, 0.25);
    transition: all 0.2s ease-in-out;
}

/* Ensure button text stays bright */
[data-testid="stFormSubmitButton"] button p {
    color: #FFFFFF !important;
    font-weight: 700 !important;
    opacity: 1 !important;
}

/* Hover effect */
[data-testid="stFormSubmitButton"] button:hover {
    background: linear-gradient(135deg, #1D4ED8, #2563EB) !important;
    border-color: #80AEFF !important;
    box-shadow: 0 6px 20px rgba(37, 99, 235, 0.4);
    transform: translateY(-2px);
}

/* Click effect */
[data-testid="stFormSubmitButton"] button:active {
    transform: scale(0.99);
}

.stButton button:hover,
.stFormSubmitButton button:hover {
    background: #2864DB;
    color: white;
}

[data-testid="stDataFrame"] {
    border: 1px solid #263750;
    border-radius: 10px;
}

hr {
    border-color: #263750;
}

.small-muted {
    color: #8FA1BB;
    font-size: 13px;
}

.section-heading {
    color: #F4F7FC;
    font-size: 19px;
    font-weight: 700;
    margin-top: 12px;
    margin-bottom: 12px;
}

.result-panel {
    background: #141F32;
    border: 1px solid #263750;
    border-radius: 14px;
    padding: 22px;
    margin-top: 18px;
}
/* Prediction result design */

.result-hero {
    background: linear-gradient(120deg, #172943, #142238);
    border: 1px solid #2B4262;
    border-radius: 16px;
    padding: 25px;
    margin: 15px 0 22px 0;
}

.result-label {
    color: #91A7C5;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 1.5px;
}

.result-status {
    color: #FFFFFF;
    font-size: 27px;
    font-weight: 800;
    margin-top: 9px;
}

.result-description {
    color: #A9B9CF;
    font-size: 14px;
    margin-top: 8px;
}

.probability-card {
    background: #141F32;
    border: 1px solid #293C56;
    border-radius: 14px;
    padding: 20px;
    min-height: 125px;
}

.probability-label {
    color: #A6B7CE;
    font-size: 13px;
    font-weight: 600;
}

.probability-value {
    color: #FFFFFF;
    font-size: 32px;
    font-weight: 800;
    margin-top: 8px;
}

.probability-note {
    color: #8296B3;
    font-size: 12px;
    margin-top: 5px;
}

.result-section {
    background: #141F32;
    border: 1px solid #293C56;
    border-radius: 14px;
    padding: 20px;
    margin-top: 18px;
}

/* ===== PREMIUM SIDEBAR NAVIGATION ===== */

[data-testid="stSidebar"] {
    background: #0F192B !important;
    border-right: 1px solid #253750;
}

[data-testid="stSidebar"] > div:first-child {
    padding-top: 1.8rem;
}

[data-testid="stSidebar"] div[role="radiogroup"] {
    gap: 7px;
}

[data-testid="stSidebar"] div[role="radiogroup"] label {
    background: transparent;
    border: 1px solid transparent;
    border-radius: 9px;
    padding: 11px 12px;
    min-height: 43px;
    transition: all 0.2s ease;
}

[data-testid="stSidebar"] div[role="radiogroup"] label > div:first-child {
    display: none;
}

[data-testid="stSidebar"] div[role="radiogroup"] label p {
    color: #A9B9CF !important;
    font-size: 13px;
    font-weight: 500;
}

[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
    background: #192942;
    border-color: #2A4161;
}

[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
    background: linear-gradient(90deg, #1D3558, #192A43);
    border: 1px solid #31588B;
    box-shadow: inset 3px 0 0 #5594FF;
}

[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) p {
    color: #FFFFFF !important;
    font-weight: 700 !important;
}

[data-testid="stSidebar"] hr {
    border-color: #293B54 !important;
    margin: 22px 0;
}

[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
    color: #8298B8 !important;
    font-size: 11px;
    text-align: center;
}


</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# 3. LOAD MODEL AND THRESHOLD
# --------------------------------------------------

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    if not THRESHOLD_PATH.exists():
        raise FileNotFoundError(
            f"Threshold file not found: {THRESHOLD_PATH}"
        )

    model = joblib.load(MODEL_PATH)
    saved_threshold = joblib.load(THRESHOLD_PATH)

    # Supports either a saved number or a dictionary.
    if isinstance(saved_threshold, dict):
        threshold = saved_threshold.get(
            "threshold",
            saved_threshold.get("best_threshold", 0.5)
        )
    else:
        threshold = saved_threshold

    threshold = float(np.asarray(threshold).item())

    return model, threshold


try:
    model, threshold = load_model()
except Exception as error:
    st.error(f"Unable to load the model: {error}")
    st.info(
        "Check that churn_model.pkl and churn_threshold.pkl "
        "are inside your Model folder."
    )
    st.stop()


# --------------------------------------------------
# 4. LOAD DATASET
# --------------------------------------------------

@st.cache_data
def read_dataset(file_bytes):
    from io import BytesIO
    return pd.read_csv(BytesIO(file_bytes))


def prepare_dataset(uploaded_file):
    if uploaded_file is not None:
        return read_dataset(uploaded_file.getvalue())

    if DATASET_PATH.exists():
        return pd.read_csv(DATASET_PATH)

    return None


# --------------------------------------------------
# 5. SESSION STATE
# --------------------------------------------------

if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []

if "last_prediction" not in st.session_state:
    st.session_state.last_prediction = None


# --------------------------------------------------
# 6. PREMIUM SIDEBAR NAVIGATION
# --------------------------------------------------

with st.sidebar:

    # BRAND HEADER
    st.markdown(
        dedent("""        <div style="padding:12px 0 22px 0;display:flex;align-items:center;gap:12px;">
            <div style="background:linear-gradient(135deg,#263F68,#1B3151);width:43px;height:43px;border-radius:11px;display:flex;align-items:center;justify-content:center;color:#70A5FF;font-size:23px;font-weight:800;">C</div>
            <div>
                <div style="font-size:25px;font-weight:800;color:#FFFFFF;line-height:1.2;">Churn<span style="color:#70A5FF;">IQ</span></div>
                <div style="font-size:9px;color:#8298B8;letter-spacing:1.1px;margin-top:4px;">CUSTOMER ANALYTICS PLATFORM</div>
            </div>
        </div>
        """),
        unsafe_allow_html=True
    )

    st.markdown("---")

    # NAVIGATION HEADING
    st.markdown(
        """
        <div style="
            color:#8298B8;
            font-size:11px;
            font-weight:700;
            letter-spacing:1.5px;
            margin-bottom:10px;
        ">
            WORKSPACE MENU
        </div>
        """,
        unsafe_allow_html=True
    )

    # NAVIGATION OPTIONS
    page = st.radio(
        "Navigation",
        [
            "Overview",
            "Analyze Customer",
            "Prediction History",
            "About"
        ],
        format_func=lambda x: {
            "Overview": "▦   Overview",
            "Analyze Customer": "⌕   Analyze Customer",
            "Prediction History": "◷   Prediction History",
            "About": "ⓘ   About"
        }[x],
        label_visibility="collapsed"
    )

    st.markdown("---")

    # MODEL STATUS CARD
    # Use st.html() so Streamlit renders the HTML directly instead of
    # interpreting indented inner tags as a Markdown code block.
    st.html(
        f"""
        <div style="background:linear-gradient(145deg,#162A32,#142532);border:1px solid #285044;border-radius:12px;padding:15px;margin-top:5px;">
            <div style="display:flex;justify-content:space-between;align-items:center;">
                <span style="color:#91A9B9;font-size:10px;font-weight:700;letter-spacing:1px;">MODEL STATUS</span>
                <span style="background:#174B3D;color:#55D6A5;padding:4px 8px;border-radius:5px;font-size:9px;font-weight:800;">ACTIVE</span>
            </div>
            <div style="color:#55D6A5;font-size:12px;font-weight:600;margin-top:13px;">
                ● Model loaded successfully
            </div>
            <div style="height:1px;background:#285044;margin:15px 0;"></div>
            <div style="color:#91A9B9;font-size:11px;">Decision threshold</div>
            <div style="color:#FFFFFF;font-size:25px;font-weight:800;margin-top:5px;">
                {threshold:.3f}
            </div>
        </div>
        """
    )

    st.markdown("---")

    # FOOTER
    st.markdown(
        """
        <div style="
            text-align:center;
            padding:5px 0 10px 0;
            color:#8298B8;
            font-size:10px;
        ">
            ChurnIQ · Machine Learning Project
        </div>
        """,
        unsafe_allow_html=True
    )



# --------------------------------------------------
# 7. DATASET INPUT
# --------------------------------------------------

uploaded_dataset = None

if page == "Overview":
    st.sidebar.markdown("### Dataset")
    uploaded_dataset = st.sidebar.file_uploader(
        "Upload your churn CSV",
        type=["csv"],
        help="Upload the original customer churn dataset to display analytics."
    )

dataset = prepare_dataset(uploaded_dataset)

if dataset is not None:
    dataset.columns = dataset.columns.str.strip()

    if "Churn" in dataset.columns:
        dataset["Churn"] = (
            dataset["Churn"]
            .astype(str)
            .str.strip()
            .str.lower()
        )


# --------------------------------------------------
# 8. COMMON CHART SETTINGS
# --------------------------------------------------

CHART_LAYOUT = {
    "paper_bgcolor": "#141F32",
    "plot_bgcolor": "#141F32",
    "font": {"color": "#DCE5F2"},
    "margin": {"l": 20, "r": 20, "t": 45, "b": 20},
    "legend": {"font": {"color": "#DCE5F2"}}
}


# --------------------------------------------------
# 9. OVERVIEW DASHBOARD
# --------------------------------------------------

if page == "Overview":

    st.title("Customer Analytics")
    st.write(
        "Monitor customer churn, understand customer behaviour "
        "and explore important business patterns."
    )

    st.markdown("---")

    if dataset is None:
        st.warning(
            "Dataset not found. Place "
            "'WA_Fn-UseC_-Telco-Customer-Churn.csv' "
            "in your project folder or upload it using the sidebar."
        )

        st.info(
            "Your model is loaded. You can still use the "
            "'Analyze Customer' page to make predictions."
        )

    elif "Churn" not in dataset.columns:
        st.error("The uploaded CSV must contain a 'Churn' column.")

    else:
        total_customers = len(dataset)

        churned = int(
            (dataset["Churn"] == "yes").sum()
        )

        retained = int(
            (dataset["Churn"] == "no").sum()
        )

        churn_rate = (
            churned / total_customers * 100
            if total_customers > 0 else 0
        )

        st.markdown("### Business Overview")

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Total Customers",
            f"{total_customers:,}"
        )

        col2.metric(
            "Churned Customers",
            f"{churned:,}"
        )

        col3.metric(
            "Retained Customers",
            f"{retained:,}"
        )

        col4.metric(
            "Churn Rate",
            f"{churn_rate:.1f}%"
        )

        st.markdown("---")

        # PIE CHART
        st.markdown(
            '<div class="section-heading">Customer Distribution</div>',
            unsafe_allow_html=True
        )

        left, right = st.columns(2)

        with left:

            pie_data = pd.DataFrame({
                "Customer Status": [
                    "Churned",
                    "Retained"
                ],
                "Customers": [
                    churned,
                    retained
                ]
            })

            fig_pie = px.pie(
                pie_data,
                names="Customer Status",
                values="Customers",
                hole=0.65,
                color="Customer Status",
                color_discrete_map={
                    "Churned": "#F05D6C",
                    "Retained": "#4389F5"
                }
            )

            fig_pie.update_layout(
                **CHART_LAYOUT,
                title="Churn vs Retained",
                height=350
            )

            fig_pie.update_traces(
                textinfo="percent",
                textfont_size=14
            )

            st.plotly_chart(
                fig_pie,
                use_container_width=True
            )

        # CONTRACT BAR CHART
        with right:

            if "Contract" in dataset.columns:

                contract_data = (
                    dataset.groupby(
                        ["Contract", "Churn"]
                    )
                    .size()
                    .reset_index(name="Customers")
                )

                fig_contract = px.bar(
                    contract_data,
                    x="Contract",
                    y="Customers",
                    color="Churn",
                    barmode="group",
                    color_discrete_map={
                        "yes": "#F05D6C",
                        "no": "#4389F5"
                    },
                    title="Churn by Contract Type"
                )

                fig_contract.update_layout(
                    **CHART_LAYOUT,
                    height=350,
                    xaxis_title="Contract Type",
                    yaxis_title="Number of Customers"
                )

                st.plotly_chart(
                    fig_contract,
                    use_container_width=True
                )

        # TENURE CHART
        st.markdown("---")
        st.markdown(
            '<div class="section-heading">Customer Tenure Analysis</div>',
            unsafe_allow_html=True
        )

        if "tenure" in dataset.columns:

            tenure_data = dataset.copy()

            tenure_data["tenure"] = pd.to_numeric(
                tenure_data["tenure"],
                errors="coerce"
            )

            tenure_data = tenure_data.dropna(
                subset=["tenure"]
            )

            tenure_data["Tenure Group"] = (
                (tenure_data["tenure"] // 6) * 6
            ).astype(int)

            tenure_data["Customer Status"] = (
                tenure_data["Churn"].map({
                    "yes": "Churned",
                    "no": "Retained"
                })
            )

            tenure_chart = (
                tenure_data.groupby(
                    ["Tenure Group", "Customer Status"]
                )
                .size()
                .reset_index(name="Customers")
            )

            fig_tenure = px.line(
                tenure_chart,
                x="Tenure Group",
                y="Customers",
                color="Customer Status",
                markers=True,
                color_discrete_map={
                    "Churned": "#F05D6C",
                    "Retained": "#4389F5"
                },
                title="Customer Distribution by Tenure"
            )

            fig_tenure.update_layout(
                **CHART_LAYOUT,
                height=380,
                xaxis_title="Tenure (Months)",
                yaxis_title="Number of Customers"
            )

            st.plotly_chart(
                fig_tenure,
                use_container_width=True
            )

        st.caption(
            "All dashboard statistics and charts are calculated "
            "from the uploaded or locally loaded dataset."
        )


# --------------------------------------------------
# 10. ANALYZE CUSTOMER
# --------------------------------------------------

elif page == "Analyze Customer":

    st.title("Analyze Customer")

    st.write(
        "Enter customer information to predict the likelihood "
        "of customer churn."
    )

    st.markdown("---")

    with st.form("customer_form"):

        st.markdown("### Personal Information")

        c1, c2, c3 = st.columns(3)

        with c1:
            gender = st.selectbox(
                "Gender",
                ["Male", "Female"]
            )

        with c2:
            senior = st.selectbox(
                "Senior Citizen",
                [0, 1],
                format_func=lambda x: "Yes" if x == 1 else "No"
            )

        with c3:
            partner = st.selectbox(
                "Has Partner?",
                ["Yes", "No"]
            )

        c1, c2, c3 = st.columns(3)

        with c1:
            dependents = st.selectbox(
                "Has Dependents?",
                ["Yes", "No"]
            )

        with c2:
            tenure = st.number_input(
                "Tenure (Months)",
                min_value=0,
                max_value=72,
                value=12
            )

        with c3:
            phone = st.selectbox(
                "Phone Service",
                ["Yes", "No"]
            )

        st.markdown("---")
        st.markdown("### Internet and Services")

        c1, c2, c3 = st.columns(3)

        with c1:
            internet = st.selectbox(
                "Internet Service",
                ["DSL", "Fiber optic", "No"]
            )

        with c2:
            multiple_lines = st.selectbox(
                "Multiple Lines",
                ["Yes", "No", "No phone service"]
            )

        with c3:
            online_security = st.selectbox(
                "Online Security",
                ["Yes", "No", "No internet service"]
            )

        c1, c2, c3 = st.columns(3)

        with c1:
            online_backup = st.selectbox(
                "Online Backup",
                ["Yes", "No", "No internet service"]
            )

        with c2:
            device_protection = st.selectbox(
                "Device Protection",
                ["Yes", "No", "No internet service"]
            )

        with c3:
            tech_support = st.selectbox(
                "Tech Support",
                ["Yes", "No", "No internet service"]
            )

        c1, c2, c3 = st.columns(3)

        with c1:
            streaming_tv = st.selectbox(
                "Streaming TV",
                ["Yes", "No", "No internet service"]
            )

        with c2:
            streaming_movies = st.selectbox(
                "Streaming Movies",
                ["Yes", "No", "No internet service"]
            )

        with c3:
            contract = st.selectbox(
                "Contract",
                ["Month-to-month", "One year", "Two year"]
            )

        st.markdown("---")
        st.markdown("### Billing Information")

        c1, c2 = st.columns(2)

        with c1:
            paperless = st.selectbox(
                "Paperless Billing",
                ["Yes", "No"]
            )

            payment = st.selectbox(
                "Payment Method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)"
                ]
            )

        with c2:
            monthly_charges = st.number_input(
                "Monthly Charges",
                min_value=0.0,
                max_value=1000.0,
                value=70.0,
                step=1.0
            )

            total_charges = st.number_input(
                "Total Charges",
                min_value=0.0,
                max_value=100000.0,
                value=840.0,
                step=1.0
            )

        st.markdown("---")

        submitted = st.form_submit_button(
            "Predict Customer Churn",
            use_container_width=True
        )

    if submitted:

        customer = pd.DataFrame([{
            "gender": gender,
            "SeniorCitizen": senior,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone,
            "MultipleLines": multiple_lines,
            "InternetService": internet,
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device_protection,
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment,
            "MonthlyCharges": monthly_charges,
            "TotalCharges": total_charges
        }])

        try:

            probabilities = model.predict_proba(customer)[0]

            classes = list(model.classes_)

            churn_index = classes.index(1)
            churn_probability = float(
                probabilities[churn_index]
            )

            prediction = (
                1 if churn_probability >= threshold else 0
            )

            status = (
                "Likely to Churn"
                if prediction == 1
                else "Likely to Stay"
            )

            st.session_state.last_prediction = {
                "status": status,
                "prediction": prediction,
                "churn_probability": churn_probability,
                "stay_probability": 1 - churn_probability,
                "threshold": threshold
            }

            st.session_state.prediction_history.append({
                "Prediction": status,
                "Churn Probability": round(
                    churn_probability * 100, 2
                ),
                "Stay Probability": round(
                    (1 - churn_probability) * 100, 2
                ),
                "Contract": contract,
                "Tenure": tenure,
                "Monthly Charges": monthly_charges
            })

        except Exception as error:
            st.error(f"Prediction failed: {error}")

    # --------------------------------------------------
    # ENHANCED PREDICTION RESULT
    # --------------------------------------------------

    result = st.session_state.last_prediction

    if result is not None:

        churn_prob = result["churn_probability"] * 100
        stay_prob = result["stay_probability"] * 100
        decision_threshold = result["threshold"] * 100
        is_churn = result["prediction"] == 1

        if is_churn:
            status_color = "#F05D6C"
            status_text = "HIGHER CHURN RISK"
            status_title = "Customer Likely to Churn"
            status_description = (
                "The model predicts that this customer may leave "
                "the service. Consider reviewing their experience."
            )
        else:
            status_color = "#39C99A"
            status_text = "CUSTOMER RETENTION"
            status_title = "Customer Likely to Stay"
            status_description = (
                "The model predicts that this customer is likely "
                "to continue using the service."
            )

        # HERO RESULT PANEL
        st.markdown(
            dedent(f"""
            <div class="result-hero">
                <div class="result-label">CUSTOMER PREDICTION REPORT</div>
                <div style="display:flex;align-items:center;gap:12px;margin-top:12px;">
                    <div style="width:12px;height:12px;border-radius:50%;background:{status_color};box-shadow:0 0 12px {status_color};"></div>
                    <div style="color:{status_color};font-size:12px;font-weight:800;letter-spacing:1px;">
                        {status_text}
                    </div>
                </div>
                <div class="result-status">{status_title}</div>
                <div class="result-description">{status_description}</div>
            </div>
            """),
            unsafe_allow_html=True
        )

        # PROBABILITY CARDS
        st.markdown("### Prediction Breakdown")
        col1, col2 = st.columns(2)

        with col1:
            st.markdown(
                f"""
                <div class="probability-card">
                    <div class="probability-label">CHURN PROBABILITY</div>
                    <div class="probability-value" style="color:#F16B7B;">{churn_prob:.2f}%</div>
                    <div class="probability-note">Probability of customer leaving</div>
                </div>
                """,
                unsafe_allow_html=True
            )

        with col2:
            st.markdown(
                f"""
                <div class="probability-card">
                    <div class="probability-label">RETENTION PROBABILITY</div>
                    <div class="probability-value" style="color:#48A0FF;">{stay_prob:.2f}%</div>
                    <div class="probability-note">Probability of customer staying</div>
                </div>
                """,
                unsafe_allow_html=True
            )

        # PROBABILITY CHARTS
        st.markdown("### Probability Analysis")
        st.caption("Visual comparison of the model's predicted probabilities.")
        chart_col1, chart_col2 = st.columns([1, 1.5])

        with chart_col1:
            probability_data = pd.DataFrame({
                "Outcome": ["Churn", "Stay"],
                "Probability": [churn_prob, stay_prob]
            })

            fig_donut = px.pie(
                probability_data,
                names="Outcome",
                values="Probability",
                hole=0.72,
                color="Outcome",
                color_discrete_map={"Churn": "#F05D6C", "Stay": "#4389F5"}
            )
            fig_donut.update_traces(
                textinfo="none",
                hovertemplate="%{label}: %{value:.2f}%<extra></extra>",
                marker=dict(line=dict(color="#141F32", width=4))
            )
            fig_donut.add_annotation(
                text=f"<b>{churn_prob:.1f}%</b><br><span style='font-size:11px'>Churn risk</span>",
                x=0.5, y=0.5, showarrow=False,
                font=dict(color="white", size=19)
            )
            fig_donut.update_layout(
                paper_bgcolor="#141F32",
                plot_bgcolor="#141F32",
                font=dict(color="#DCE5F2"),
                showlegend=True,
                legend=dict(orientation="h", y=-0.12, x=0.5, xanchor="center"),
                margin=dict(l=10, r=10, t=15, b=35),
                height=330
            )
            st.plotly_chart(fig_donut, use_container_width=True, config={"displayModeBar": False})

        with chart_col2:
            bar_data = pd.DataFrame({
                "Outcome": ["Churn", "Stay"],
                "Probability": [churn_prob, stay_prob]
            })
            fig_bar = px.bar(
                bar_data,
                x="Probability",
                y="Outcome",
                orientation="h",
                color="Outcome",
                text="Probability",
                color_discrete_map={"Churn": "#F05D6C", "Stay": "#4389F5"}
            )
            fig_bar.update_traces(
                texttemplate="%{text:.2f}%",
                textposition="outside",
                cliponaxis=False,
                marker_line_width=0
            )
            fig_bar.update_layout(
                paper_bgcolor="#141F32",
                plot_bgcolor="#141F32",
                font=dict(color="#DCE5F2"),
                showlegend=False,
                xaxis=dict(title="Probability (%)", range=[0, 112], gridcolor="#293C56", zeroline=False),
                yaxis=dict(title="", categoryorder="array", categoryarray=["Stay", "Churn"]),
                margin=dict(l=15, r=35, t=20, b=40),
                height=330
            )
            st.plotly_chart(fig_bar, use_container_width=True, config={"displayModeBar": False})

        # MODEL DECISION DETAILS
        st.markdown("### Model Decision Details")
        decision_col1, decision_col2 = st.columns(2)
        decision_col1.metric("Decision Threshold", f"{decision_threshold:.2f}%")
        decision_col2.metric("Predicted Churn Probability", f"{churn_prob:.2f}%")
        st.progress(
            min(max(churn_prob / 100, 0.0), 1.0),
            text="Predicted churn probability"
        )
        st.caption(
            "The customer is classified as likely to churn when the predicted "
            "churn probability is greater than or equal to the saved model threshold."
        )


# --------------------------------------------------
# 11. PREDICTION HISTORY
# --------------------------------------------------

elif page == "Prediction History":

    st.title("Prediction History")

    st.write(
        "Review the customer predictions made during this session."
    )

    history = st.session_state.prediction_history

    if history:

        history_df = pd.DataFrame(history)

        col1, col2 = st.columns(2)

        col1.metric(
            "Total Predictions",
            len(history_df)
        )

        col2.metric(
            "Predicted Churn",
            int(
                (history_df["Prediction"] == "Likely to Churn").sum()
            )
        )

        st.markdown("---")

        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True
        )

        csv_data = history_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "Download Prediction History",
            data=csv_data,
            file_name="churniq_prediction_history.csv",
            mime="text/csv"
        )

        if st.button("Clear Prediction History"):
            st.session_state.prediction_history = []
            st.session_state.last_prediction = None
            st.rerun()

    else:

        st.info(
            "No predictions yet. Go to Analyze Customer "
            "to make your first prediction."
        )


# --------------------------------------------------
# 12. ABOUT
# --------------------------------------------------

elif page == "About":

    st.title("About ChurnIQ")

    st.write(
        "ChurnIQ is a machine learning-based customer churn "
        "prediction application."
    )

    st.markdown("---")

    st.markdown("### Project Information")

    st.write(
        "**Project:** Customer Churn Prediction"
    )

    st.write(
        "**Application:** ChurnIQ"
    )

    st.write(
        "**Model:** Your saved machine learning pipeline"
    )

    st.write(
        "**Purpose:** Predict whether a customer is likely "
        "to leave a service."
    )

    st.markdown("---")

    st.markdown("### Technology Stack")

    st.write("- Python")
    st.write("- Pandas and NumPy")
    st.write("- Scikit-learn")
    st.write("- Streamlit")
    st.write("- Plotly")
    st.write("- Joblib")

    st.markdown("---")

    st.markdown("### How It Works")

    st.write(
        "1. Enter customer information."
    )

    st.write(
        "2. The saved preprocessing and ML pipeline processes the data."
    )

    st.write(
        "3. The model calculates the churn probability."
    )

    st.write(
        "4. The saved decision threshold determines the prediction."
    )
