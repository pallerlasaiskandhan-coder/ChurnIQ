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
# 2. MIDNIGHT INDIGO THEME DESIGN
# --------------------------------------------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: #0B1020;
    color: #EEF3FF;
}

[data-testid="stSidebar"] {
    background: #111A2D;
    border-right: 1px solid #263550;
}

[data-testid="stSidebar"] * {
    color: #DCE6F8;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1450px;
}

h1, h2, h3 {
    color: #F4F6FF !important;
    font-weight: 700 !important;
}

p, label, .stMarkdown {
    color: #B8C6DD;
}

div[data-testid="stMetric"] {
    background: #151F35;
    border: 1px solid #2C3A56;
    padding: 20px;
    border-radius: 13px;
}

div[data-testid="stMetricLabel"] {
    color: #AAB9D2;
}

div[data-testid="stMetricValue"] {
    color: #F4F6FF;
}

div[data-testid="stMetricDelta"] {
    color: #55D6C2;
}

div[data-testid="stForm"] {
    background: #151F35;
    padding: 22px;
    border: 1px solid #2C3A56;
    border-radius: 14px;
}

.stTextInput input,
.stNumberInput input,
.stSelectbox div[data-baseweb="select"] {
    background: #10192C;
    color: #F4F6FF;
}

/* Main prediction button */
[data-testid="stFormSubmitButton"] button {
    background: linear-gradient(135deg, #7967E8, #9585FF) !important;
    color: #FFFFFF !important;
    opacity: 1 !important;
    font-size: 16px !important;
    font-weight: 700 !important;
    letter-spacing: 0.4px;
    border: 1px solid #B9B0FF !important;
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
    background: linear-gradient(135deg, #6553D6, #7967E8) !important;
    border-color: #C7C0FF !important;
    box-shadow: 0 6px 20px rgba(37, 99, 235, 0.4);
    transform: translateY(-2px);
}

/* Click effect */
[data-testid="stFormSubmitButton"] button:active {
    transform: scale(0.99);
}

.stButton button:hover,
.stFormSubmitButton button:hover {
    background: #7967E8;
    color: white;
}

[data-testid="stDataFrame"] {
    border: 1px solid #2C3A56;
    border-radius: 10px;
}

hr {
    border-color: #2C3A56;
}

.small-muted {
    color: #94A6C4;
    font-size: 13px;
}

.section-heading {
    color: #F4F6FF;
    font-size: 19px;
    font-weight: 700;
    margin-top: 12px;
    margin-bottom: 12px;
}

.result-panel {
    background: #151F35;
    border: 1px solid #2C3A56;
    border-radius: 14px;
    padding: 22px;
    margin-top: 18px;
}
/* Prediction result design */

.result-hero {
    background: linear-gradient(120deg, #1B2944, #172640);
    border: 1px solid #354765;
    border-radius: 16px;
    padding: 25px;
    margin: 15px 0 22px 0;
}

.result-label {
    color: #A7B7D1;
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
    color: #B5C4DC;
    font-size: 14px;
    margin-top: 8px;
}

.probability-card {
    background: #151F35;
    border: 1px solid #30405E;
    border-radius: 14px;
    padding: 20px;
    min-height: 125px;
}

.probability-label {
    color: #B5C4DC;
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
    color: #91A4C2;
    font-size: 12px;
    margin-top: 5px;
}

.result-section {
    background: #151F35;
    border: 1px solid #30405E;
    border-radius: 14px;
    padding: 20px;
    margin-top: 18px;
}

/* ===== CREATIVE CHURNIQ SIDEBAR ===== */

[data-testid="stSidebar"] {
    background:
        radial-gradient(ellipse at 12% 0%, rgba(169, 111, 69, 0.16), transparent 38%),
        linear-gradient(180deg, #101C31 0%, #0B1424 100%) !important;
    border-right: 1px solid #2C3A56;
}

[data-testid="stSidebar"] > div:first-child {
    padding-top: 1.1rem;
}

[data-testid="stSidebar"] div[role="radiogroup"] {
    gap: 8px;
}

[data-testid="stSidebar"] div[role="radiogroup"] label {
    background: rgba(18, 32, 53, 0.58);
    border: 1px solid rgba(150, 139, 116, 0.22);
    border-radius: 12px;
    padding: 11px 13px;
    min-height: 45px;
    transition: all 0.22s ease;
}

[data-testid="stSidebar"] div[role="radiogroup"] label > div:first-child {
    display: none;
}

[data-testid="stSidebar"] div[role="radiogroup"] label p {
    color: #B5C4DC !important;
    font-size: 13px;
    font-weight: 600;
}

[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
    background: rgba(76, 72, 59, 0.72);
    border-color: #42699C;
    transform: translateX(2px);
}

[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
    background: linear-gradient(100deg, rgba(169, 111, 69, 0.22), rgba(48, 49, 41, 0.92));
    border: 1px solid #477FC5;
    box-shadow: inset 3px 0 0 #66B5FF, 0 5px 18px rgba(13, 83, 180, 0.12);
}

[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) p {
    color: #FFFFFF !important;
    font-weight: 700 !important;
}

[data-testid="stSidebar"] hr {
    border-color: rgba(91, 121, 164, 0.28) !important;
    margin: 18px 0;
}

[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
    color: #8298B8 !important;
    font-size: 11px;
}

.brand-panel {
    position: relative;
    overflow: hidden;
    padding: 19px 16px 17px 16px;
    border-radius: 18px;
    border: 1px solid rgba(103, 157, 226, 0.34);
    background: linear-gradient(145deg, rgba(31, 65, 108, 0.78), rgba(15, 29, 50, 0.96) 70%);
    box-shadow: 0 12px 30px rgba(0, 0, 0, 0.22);
    margin: 0 0 17px 0;
}

.brand-panel:after {
    content: "";
    position: absolute;
    width: 125px;
    height: 125px;
    right: -48px;
    top: -55px;
    border-radius: 50%;
    background: rgba(77, 158, 255, 0.16);
    filter: blur(2px);
}

.brand-top {
    display: flex;
    align-items: center;
    gap: 11px;
    position: relative;
    z-index: 1;
}

.brand-symbol {
    width: 42px;
    height: 42px;
    display: flex;
    align-items: center;
    justify-content: center;
    border-radius: 13px;
    color: #FFFFFF;
    font-size: 22px;
    font-weight: 800;
    background: linear-gradient(140deg, #A294FF, #9585FF 70%);
    box-shadow: 0 5px 18px rgba(53, 120, 255, 0.35);
}

.brand-name {
    color: #F4F6FF;
    font-size: 22px;
    line-height: 1.1;
    font-weight: 800;
    letter-spacing: -0.7px;
}

.brand-tagline {
    color: #C1CDE0;
    font-size: 11px;
    line-height: 1.45;
    margin-top: 13px;
    position: relative;
    z-index: 1;
}

.brand-status {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    color: #9AF0E2;
    background: rgba(30, 160, 117, 0.13);
    border: 1px solid rgba(76, 205, 160, 0.24);
    border-radius: 20px;
    padding: 5px 9px;
    margin-top: 12px;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 0.3px;
}

.brand-dot {
    width: 6px;
    height: 6px;
    background: #55D6C2;
    border-radius: 50%;
    box-shadow: 0 0 9px #55D6C2;
}

.sidebar-section-label {
    color: #91A4C2;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 1.7px;
    text-transform: uppercase;
    margin: 8px 0 7px 2px;
}



/* ===== PREMIUM BILLING ESTIMATE CARD ===== */
.billing-estimate-card {
    position: relative;
    width: 100%;
    box-sizing: border-box;
    overflow: hidden;
    margin-top: 7px;
    padding: 19px 20px 17px;
    min-height: 195px;
    border: 1px solid rgba(121, 103, 232, 0.42);
    border-radius: 17px;
    background:
        radial-gradient(circle at 95% 0%, rgba(85, 214, 194, 0.16), transparent 34%),
        linear-gradient(135deg, #172640 0%, #172640 52%, #1B3150 100%);
    box-shadow: 0 12px 30px rgba(0, 0, 0, 0.18), inset 0 1px 0 rgba(255,255,255,0.04);
}
.billing-estimate-card-full {
    margin-top: 18px;
    margin-bottom: 4px;
}
.billing-card-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
}
.billing-eyebrow {
    color: #B8AEFF;
    font-size: 9px;
    font-weight: 800;
    letter-spacing: 1.55px;
}
.billing-card-title {
    color: #D8E2F5;
    font-size: 13px;
    font-weight: 600;
    margin-top: 5px;
}
.billing-icon {
    display: flex;
    align-items: center;
    justify-content: center;
    width: 39px;
    height: 39px;
    border: 1px solid rgba(85, 214, 194, 0.38);
    border-radius: 12px;
    color: #55D6C2;
    font-size: 23px;
    font-weight: 700;
    background: rgba(85, 214, 194, 0.12);
    box-shadow: 0 0 22px rgba(53, 205, 181, 0.10);
}
.billing-amount {
    color: #55D6C2;
    font-size: clamp(27px, 3vw, 36px);
    line-height: 1.15;
    font-weight: 800;
    letter-spacing: -1.1px;
    margin-top: 13px;
    text-shadow: 0 0 22px rgba(74, 220, 183, 0.16);
}
.billing-card-note {
    color: #AAB9D2;
    font-size: 10px;
    margin-top: 4px;
}
.billing-divider {
    height: 1px;
    margin: 13px 0 10px;
    background: linear-gradient(90deg, rgba(99, 190, 207, 0.38), rgba(99, 190, 207, 0.04));
}
.billing-math-row {
    display: flex;
    align-items: center;
    gap: 8px;
    color: #D4DDF0;
    font-size: 11px;
    font-weight: 600;
}
.billing-multiply {
    color: #55D6C2;
    font-size: 14px;
    font-weight: 800;
}
.billing-formula {
    color: #A7B7D1;
    font-size: 10px;
    margin-top: 5px;
}
.billing-status {
    display: flex;
    align-items: center;
    gap: 7px;
    color: #55D6C2;
    font-size: 8px;
    font-weight: 800;
    letter-spacing: 1.05px;
    margin-top: 11px;
}
.billing-status-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: #55D6C2;
    box-shadow: 0 0 10px rgba(85, 221, 181, 0.7);
}
@media (max-width: 700px) {
    .billing-estimate-card { padding: 16px; }
    .billing-amount { font-size: 29px; }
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


# ==========================================================
# 6. APPLICATION MODE AND SIDEBAR NAVIGATION
# ==========================================================

with st.sidebar:

    st.markdown("""
    <div class="brand-panel">
        <div class="brand-top">
            <div class="brand-symbol">C</div>
            <div class="brand-name">ChurnIQ</div>
        </div>
        <div class="brand-tagline">
            INTELLIGENT ANALYTICS WORKSPACE<br>
            Explore data. Train models. Discover insights.
        </div>
        <div class="brand-status">
            <span class="brand-dot"></span>
            UNIVERSAL ML PLATFORM
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="sidebar-section-label">WORKSPACE</div>', unsafe_allow_html=True)

    app_mode = st.radio(
        "Choose your workspace",
        ["Telco Churn", "Custom ML Studio"],
        format_func=lambda value: "📡  Telco Churn" if value == "Telco Churn" else "🧪  Custom ML Studio",
        key="application_mode"
    )

    if app_mode == "Telco Churn":

        st.markdown('<div class="sidebar-section-label">TELCO MENU</div>', unsafe_allow_html=True)

        page = st.radio(
            "Navigate",
            [
                "Overview",
                "Analyze Customer",
                "Prediction History",
                "About"
            ],
            format_func=lambda value: {
                "Overview": "◈  Overview",
                "Analyze Customer": "◎  Analyze Customer",
                "Prediction History": "▤  Prediction History",
                "About": "ⓘ  About"
            }[value],
            key="telco_navigation"
        )

    else:
        page = "Custom ML Studio"

    st.markdown("---")
    st.markdown(
        '<div style="text-align:center;color:#91A4C2;font-size:10px;'
        'letter-spacing:1px;padding:2px 0 8px 0;">CHURNIQ • BUILT FOR ML EXPLORATION</div>',
        unsafe_allow_html=True
    )




# ==========================================================
# CUSTOM ML STUDIO - DATASET LIBRARY
# ==========================================================

if page == "Custom ML Studio":

    from sklearn.datasets import (
        load_iris,
        load_wine,
        load_breast_cancer,
        load_digits,
        load_diabetes,
        fetch_california_housing,
        fetch_openml
    )

    st.title("Custom ML Studio")
    st.caption("A workspace to explore datasets and prepare machine learning projects.")
    st.markdown("---")

    # Store the currently selected dataset independently from Telco Churn.
    if "custom_df" not in st.session_state:
        st.session_state.custom_df = None
    if "custom_dataset_name" not in st.session_state:
        st.session_state.custom_dataset_name = None
    if "custom_dataset_source" not in st.session_state:
        st.session_state.custom_dataset_source = None
    if "custom_target" not in st.session_state:
        st.session_state.custom_target = None

    @st.cache_data(show_spinner=False)
    def load_builtin_dataset(dataset_name):
        """Load a supported scikit-learn sample dataset as a DataFrame."""
        loaders = {
            "Iris": load_iris,
            "Wine": load_wine,
            "Breast Cancer Wisconsin": load_breast_cancer,
            "Digits": load_digits,
            "Diabetes": load_diabetes,
            "California Housing": fetch_california_housing,
        }
        data = loaders[dataset_name](as_frame=True)
        return data.frame.copy()

    @st.cache_data(show_spinner=False)
    def load_openml_dataset(search_value):
        """Load an OpenML dataset by numeric ID or exact dataset name."""
        value = search_value.strip()
        if value.isdigit():
            data = fetch_openml(data_id=int(value), as_frame=True)
        else:
            data = fetch_openml(name=value, version="active", as_frame=True)

        if getattr(data, "frame", None) is not None:
            return data.frame.copy()

        features = data.data
        if not isinstance(features, pd.DataFrame):
            features = pd.DataFrame(features)
        if data.target is not None:
            target = data.target
            if isinstance(target, pd.DataFrame):
                for column in target.columns:
                    features[column] = target[column].values
            else:
                features["target"] = target.values if hasattr(target, "values") else target
        return features

    st.subheader("1. Choose a Dataset Source")
    source = st.radio(
        "How would you like to get your dataset?",
        ["Built-in Datasets", "OpenML Library", "Upload CSV / Excel"],
        horizontal=True,
        key="custom_dataset_source_choice"
    )

    if source == "Built-in Datasets":
        st.markdown("#### Explore built-in datasets")
        dataset_options = [
            "Iris",
            "Wine",
            "Breast Cancer Wisconsin",
            "Digits",
            "Diabetes",
            "California Housing"
        ]
        descriptions = {
            "Iris": "Classify flowers into three iris species.",
            "Wine": "Classify wine varieties using chemical measurements.",
            "Breast Cancer Wisconsin": "Classify tumors as benign or malignant.",
            "Digits": "Recognize handwritten digits from numerical pixel features.",
            "Diabetes": "Predict a numerical diabetes progression measure.",
            "California Housing": "Predict median house values from California housing features. This dataset may need an internet connection on first load."
        }
        chosen_builtin = st.selectbox("Select a dataset", dataset_options)
        st.info(descriptions[chosen_builtin])
        if st.button("Load Dataset", type="primary", key="load_builtin_button"):
            try:
                with st.spinner("Loading dataset..."):
                    loaded_df = load_builtin_dataset(chosen_builtin)
                st.session_state.custom_df = loaded_df
                st.session_state.custom_dataset_name = chosen_builtin
                st.session_state.custom_dataset_source = "Scikit-learn built-in"
                st.session_state.custom_target = None
                st.success("Dataset loaded successfully.")
            except Exception as error:
                st.error(f"Could not load dataset: {error}")

    elif source == "OpenML Library":
        st.markdown("#### Search public datasets on OpenML")
        st.write("Enter a dataset name or numeric OpenML dataset ID. Use an exact name or ID to avoid ambiguous matches.")
        openml_value = st.text_input(
            "OpenML dataset name or ID",
            placeholder="Example: iris or 61",
            key="openml_dataset_search"
        )
        if st.button("Load from OpenML", type="primary", key="load_openml_button"):
            if not openml_value.strip():
                st.warning("Enter a dataset name or ID first.")
            else:
                try:
                    with st.spinner("Connecting to OpenML and downloading the dataset..."):
                        loaded_df = load_openml_dataset(openml_value)
                    if loaded_df.empty:
                        st.warning("The selected dataset is empty.")
                    else:
                        st.session_state.custom_df = loaded_df
                        st.session_state.custom_dataset_name = openml_value.strip()
                        st.session_state.custom_dataset_source = "OpenML"
                        st.session_state.custom_target = None
                        st.success("OpenML dataset loaded successfully.")
                except Exception as error:
                    st.error(f"Could not load this OpenML dataset: {error}")
                    st.caption("Check the dataset name or ID and your internet connection. Some OpenML datasets require a target or a specific version.")

    else:
        st.markdown("#### Upload your own dataset")
        uploaded_custom_file = st.file_uploader(
            "Choose a CSV or Excel file",
            type=["csv", "xlsx", "xls"],
            key="custom_dataset_upload"
        )
        if uploaded_custom_file is not None:
            try:
                if uploaded_custom_file.name.lower().endswith(".csv"):
                    loaded_df = pd.read_csv(uploaded_custom_file)
                else:
                    loaded_df = pd.read_excel(uploaded_custom_file)
                if loaded_df.empty:
                    st.warning("The uploaded file contains no data rows.")
                else:
                    st.session_state.custom_df = loaded_df
                    st.session_state.custom_dataset_name = uploaded_custom_file.name
                    st.session_state.custom_dataset_source = "Uploaded file"
                    st.session_state.custom_target = None
                    st.success("Your dataset was uploaded successfully.")
            except ImportError:
                st.error("Excel support is missing. Run: pip install openpyxl xlrd")
            except Exception as error:
                st.error(f"Could not read the uploaded file: {error}")

    # Dataset details and preview.
    custom_df = st.session_state.custom_df
    if custom_df is not None:
        custom_df = custom_df.copy()
        custom_df.columns = [str(column).strip() for column in custom_df.columns]
        st.session_state.custom_df = custom_df
        st.markdown("---")
        st.subheader("2. Dataset Overview")
        st.caption(f"Dataset: {st.session_state.custom_dataset_name}  |  Source: {st.session_state.custom_dataset_source}")

        metric1, metric2, metric3, metric4 = st.columns(4)
        metric1.metric("Rows", f"{len(custom_df):,}")
        metric2.metric("Columns", f"{custom_df.shape[1]:,}")
        metric3.metric("Missing values", f"{int(custom_df.isna().sum().sum()):,}")
        metric4.metric("Duplicate rows", f"{int(custom_df.duplicated().sum()):,}")

        st.markdown("#### Dataset preview")
        st.dataframe(custom_df.head(25), use_container_width=True, hide_index=True)

        with st.expander("View column information"):
            column_info = pd.DataFrame({
                "Column": custom_df.columns.astype(str),
                "Data Type": custom_df.dtypes.astype(str).values,
                "Missing Values": custom_df.isna().sum().values,
                "Unique Values": custom_df.nunique(dropna=True).values
            })
            st.dataframe(column_info, use_container_width=True, hide_index=True)

        with st.expander("View statistical summary"):
            st.dataframe(custom_df.describe(include="all").transpose(), use_container_width=True)

        st.markdown("---")
        st.subheader("3. Select Your Machine Learning Target")
        st.write("For supervised learning, select the column you want to predict. For clustering, select no target.")
        target_choices = ["No target (Clustering)"] + custom_df.columns.tolist()
        current_target = st.session_state.custom_target
        default_index = target_choices.index(current_target) if current_target in target_choices else 0
        selected_target = st.selectbox(
            "Target column",
            target_choices,
            index=default_index,
            key="custom_target_selector"
        )
        st.session_state.custom_target = None if selected_target == "No target (Clustering)" else selected_target

        if st.session_state.custom_target is None:
            st.info("Clustering selected: no target column is required.")
        else:
            st.success(f"Target column selected: {st.session_state.custom_target}")
            target_counts = custom_df[st.session_state.custom_target].value_counts(dropna=False).head(15)
            if 1 < custom_df[st.session_state.custom_target].nunique(dropna=True) <= 15:
                target_chart_df = target_counts.rename_axis("Value").reset_index(name="Count")
                fig_target = px.bar(
                    target_chart_df, x="Value", y="Count",
                    title="Target column distribution",
                    color="Count", color_continuous_scale="Blues"
                )
                fig_target.update_layout(
                    paper_bgcolor="#151F35", plot_bgcolor="#151F35",
                    font_color="#DCE6F8", margin=dict(l=20, r=20, t=50, b=20)
                )
                st.plotly_chart(fig_target, use_container_width=True)

        st.markdown("---")
        st.subheader("4. Train Machine Learning Models")

        from sklearn.compose import ColumnTransformer
        from sklearn.impute import SimpleImputer
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import OneHotEncoder, StandardScaler
        from sklearn.model_selection import train_test_split
        from sklearn.metrics import (
            accuracy_score, precision_score, recall_score, f1_score,
            confusion_matrix, mean_absolute_error, mean_squared_error,
            r2_score, silhouette_score
        )
        from sklearn.linear_model import LogisticRegression, LinearRegression
        from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
        from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
        from sklearn.neighbors import KNeighborsClassifier
        from sklearn.svm import SVC
        from sklearn.cluster import KMeans
        from sklearn.base import clone
        import io
        import joblib

        selected_features = []
        chosen_algorithms = []
        task_default = "Clustering" if st.session_state.custom_target is None else "Classification"
        task = st.selectbox(
            "Choose the machine learning task",
            ["Classification", "Regression", "Clustering"],
            index=["Classification", "Regression", "Clustering"].index(task_default),
            key="custom_ml_task"
        )

        if task in ["Classification", "Regression"]:
            if st.session_state.custom_target is None:
                st.warning("Select a target column above before using classification or regression.")
                training_ready = False
            else:
                training_ready = True
                target_col = st.session_state.custom_target
                available_features = [c for c in custom_df.columns if c != target_col]
                selected_features = st.multiselect(
                    "Select input feature columns",
                    available_features,
                    default=available_features,
                    key="custom_selected_features"
                )
                if not selected_features:
                    st.warning("Select at least one input feature.")
                    training_ready = False

            if task == "Classification":
                algorithm_options = [
                    "Logistic Regression", "Decision Tree", "Random Forest",
                    "K-Nearest Neighbors", "Support Vector Machine"
                ]
            else:
                algorithm_options = [
                    "Linear Regression", "Decision Tree Regressor", "Random Forest Regressor"
                ]
            chosen_algorithms = st.multiselect(
                "Choose algorithms to compare",
                algorithm_options,
                default=algorithm_options[:3],
                key=f"algorithms_{task.lower()}"
            )
        else:
            training_ready = True
            selected_features = st.multiselect(
                "Select columns for clustering",
                custom_df.columns.tolist(),
                default=custom_df.select_dtypes(include=np.number).columns.tolist(),
                key="custom_clustering_features"
            )
            n_clusters = st.slider("Number of clusters", min_value=2, max_value=10, value=3)
            chosen_algorithms = ["K-Means"]

        if st.button("Train and Compare Models", type="primary", key="train_custom_models"):
            if not training_ready:
                st.error("Please correct the dataset and feature selections before training.")
            elif not selected_features:
                st.error("Select at least one feature column.")
            elif task != "Clustering" and not chosen_algorithms:
                st.error("Choose at least one algorithm to train.")
            else:
                try:
                    with st.spinner("Preparing data and training models..."):
                        X = custom_df[selected_features].copy()
                        numeric_columns = X.select_dtypes(include=np.number).columns.tolist()
                        categorical_columns = [c for c in X.columns if c not in numeric_columns]

                        transformers = []
                        if numeric_columns:
                            numeric_pipeline = Pipeline([
                                ("imputer", SimpleImputer(strategy="median")),
                                ("scaler", StandardScaler())
                            ])
                            transformers.append(("numeric", numeric_pipeline, numeric_columns))
                        if categorical_columns:
                            categorical_pipeline = Pipeline([
                                ("imputer", SimpleImputer(strategy="most_frequent")),
                                ("encoder", OneHotEncoder(handle_unknown="ignore"))
                            ])
                            transformers.append(("categorical", categorical_pipeline, categorical_columns))

                        preprocessor = ColumnTransformer(transformers=transformers)
                        training_results = []
                        best_model = None
                        best_model_name = None
                        best_score = None
                        output_buffer = io.BytesIO()

                        if task == "Clustering":
                            clean_X = X.replace([np.inf, -np.inf], np.nan)
                            if len(clean_X) < n_clusters + 1:
                                raise ValueError("There are not enough rows for the selected number of clusters.")
                            cluster_pipeline = Pipeline([
                                ("preprocessing", preprocessor),
                                ("model", KMeans(n_clusters=n_clusters, random_state=42, n_init=10))
                            ])
                            cluster_labels = cluster_pipeline.fit_predict(clean_X)
                            transformed = cluster_pipeline.named_steps["preprocessing"].transform(clean_X)
                            silhouette = silhouette_score(transformed, cluster_labels) if len(set(cluster_labels)) > 1 and len(set(cluster_labels)) < len(cluster_labels) else None
                            training_results.append({
                                "Algorithm": "K-Means",
                                "Silhouette Score": round(float(silhouette), 4) if silhouette is not None else "Not available",
                                "Inertia": round(float(cluster_pipeline.named_steps["model"].inertia_), 3)
                            })
                            result_df = pd.DataFrame({"Cluster": cluster_labels})
                            st.session_state.custom_cluster_results = result_df
                            best_model = cluster_pipeline
                            best_model_name = "K-Means"
                        else:
                            y = custom_df[target_col]
                            valid_rows = y.notna()
                            X = X.loc[valid_rows].replace([np.inf, -np.inf], np.nan)
                            y = y.loc[valid_rows]

                            if task == "Regression":
                                y = pd.to_numeric(y, errors="coerce")
                                valid_target = y.notna()
                                X = X.loc[valid_target]
                                y = y.loc[valid_target]
                            if len(X) < 5:
                                raise ValueError("At least five usable rows are required for training.")
                            if y.nunique() < 2:
                                raise ValueError("The selected target has fewer than two distinct values.")

                            stratify_values = y if task == "Classification" and y.value_counts().min() >= 2 else None
                            X_train, X_test, y_train, y_test = train_test_split(
                                X, y, test_size=0.2, random_state=42, stratify=stratify_values
                            )

                            model_definitions = {
                                "Logistic Regression": LogisticRegression(max_iter=2000),
                                "Decision Tree": DecisionTreeClassifier(random_state=42),
                                "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
                                "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=min(5, len(X_train))),
                                "Support Vector Machine": SVC(),
                                "Linear Regression": LinearRegression(),
                                "Decision Tree Regressor": DecisionTreeRegressor(random_state=42),
                                "Random Forest Regressor": RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
                            }

                            for algorithm_name in chosen_algorithms:
                                try:
                                    candidate = Pipeline([
                                        ("preprocessing", clone(preprocessor)),
                                        ("model", model_definitions[algorithm_name])
                                    ])
                                    candidate.fit(X_train, y_train)
                                    predictions = candidate.predict(X_test)
                                    if task == "Classification":
                                        accuracy = accuracy_score(y_test, predictions)
                                        precision = precision_score(y_test, predictions, average="weighted", zero_division=0)
                                        recall = recall_score(y_test, predictions, average="weighted", zero_division=0)
                                        f1 = f1_score(y_test, predictions, average="weighted", zero_division=0)
                                        training_results.append({
                                            "Algorithm": algorithm_name,
                                            "Accuracy": round(float(accuracy), 4),
                                            "Precision": round(float(precision), 4),
                                            "Recall": round(float(recall), 4),
                                            "F1 Score": round(float(f1), 4)
                                        })
                                        score = f1
                                    else:
                                        mae = mean_absolute_error(y_test, predictions)
                                        rmse = float(np.sqrt(mean_squared_error(y_test, predictions)))
                                        r2 = r2_score(y_test, predictions)
                                        training_results.append({
                                            "Algorithm": algorithm_name,
                                            "MAE": round(float(mae), 4),
                                            "RMSE": round(rmse, 4),
                                            "R2 Score": round(float(r2), 4)
                                        })
                                        score = r2
                                    if best_score is None or score > best_score:
                                        best_score = score
                                        best_model = candidate
                                        best_model_name = algorithm_name
                                    if algorithm_name == chosen_algorithms[0] and task == "Classification":
                                        st.session_state.custom_confusion_matrix = confusion_matrix(y_test, predictions).tolist()
                                        st.session_state.custom_confusion_labels = [str(v) for v in sorted(pd.Series(y).unique(), key=str)]
                                except Exception as model_error:
                                    training_results.append({"Algorithm": algorithm_name, "Error": str(model_error)[:180]})

                        if not training_results:
                            raise ValueError("No model could be trained. Check your dataset and selected algorithms.")

                        st.session_state.custom_training_results = training_results
                        st.session_state.custom_trained_model = best_model
                        st.session_state.custom_trained_model_name = best_model_name
                        st.session_state.custom_training_task = task
                        st.session_state.custom_training_features = selected_features
                        if task == "Clustering":
                            st.session_state.custom_cluster_results = result_df

                    st.success("Training completed. Review the model results below.")
                except Exception as error:
                    st.error(f"Training could not be completed: {error}")

        if "custom_training_results" in st.session_state and st.session_state.get("custom_training_task") == task:
            st.markdown("#### Model comparison results")
            results_df = pd.DataFrame(st.session_state.custom_training_results)
            st.dataframe(results_df, use_container_width=True, hide_index=True)
            if st.session_state.get("custom_trained_model") is not None:
                st.success(f"Best available model: {st.session_state.custom_trained_model_name}")
                model_bytes = io.BytesIO()
                joblib.dump(st.session_state.custom_trained_model, model_bytes)
                st.download_button(
                    "Download trained model",
                    data=model_bytes.getvalue(),
                    file_name="churniq_custom_model.joblib",
                    mime="application/octet-stream",
                    key="download_custom_trained_model"
                )
            if task == "Clustering" and "custom_cluster_results" in st.session_state:
                st.markdown("#### Cluster assignments")
                st.dataframe(
                    pd.concat([custom_df.reset_index(drop=True), st.session_state.custom_cluster_results.reset_index(drop=True)], axis=1),
                    use_container_width=True,
                    hide_index=True
                )
            if task == "Classification" and "custom_confusion_matrix" in st.session_state:
                cm = np.array(st.session_state.custom_confusion_matrix)
                labels = st.session_state.get("custom_confusion_labels", [])
                fig_cm = px.imshow(
                    cm, text_auto=True, x=labels, y=labels,
                    labels=dict(x="Predicted", y="Actual", color="Count"),
                    title="Confusion Matrix", color_continuous_scale="Blues"
                )
                fig_cm.update_layout(paper_bgcolor="#151F35", plot_bgcolor="#151F35", font_color="#DCE6F8")
                st.plotly_chart(fig_cm, use_container_width=True)

        csv_bytes = custom_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download current dataset as CSV",
            data=csv_bytes,
            file_name="churniq_dataset.csv",
            mime="text/csv",
            key="download_custom_dataset"
        )
        st.markdown("---")
        st.success("Dataset loaded and ready for the next stage: preprocessing and model training.")
    else:
        st.info("Choose a dataset source above to load your first dataset.")

    st.stop()


# Load the Telco model only when the user is in Telco Churn mode.
# The model and threshold files are read-only in this application.
model = None
threshold = None
model_load_error = None

try:
    model, threshold = load_model()
except Exception as error:
    model_load_error = str(error)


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
    "paper_bgcolor": "#151F35",
    "plot_bgcolor": "#151F35",
    "font": {"color": "#DCE6F8"},
    "margin": {"l": 20, "r": 20, "t": 45, "b": 20},
    "legend": {"font": {"color": "#DCE6F8"}}
}


# --------------------------------------------------
# 9. OVERVIEW DASHBOARD - CUSTOMER ANALYTICS
# --------------------------------------------------

if page == "Overview":

    # Styles are scoped to this dashboard only. Other pages keep their current UI.
    st.markdown("""
    <style>
    .ca-hero {
        position: relative;
        overflow: hidden;
        padding: 30px 32px;
        border-radius: 22px;
        border: 1px solid rgba(91, 145, 220, .30);
        background: radial-gradient(circle at 88% 15%, rgba(169, 111, 69, .18), transparent 28%),
                    radial-gradient(circle at 72% 100%, rgba(145, 167, 138, .12), transparent 30%),
                    linear-gradient(120deg, #172640 0%, #121D32 58%, #172640 100%);
        box-shadow: 0 16px 38px rgba(0,0,0,.18);
        margin: 4px 0 24px 0;
    }
    .ca-eyebrow { color:#A294FF; font-size:11px; font-weight:800; letter-spacing:2px; text-transform:uppercase; }
    .ca-title { color:#F4F6FF; font-size:34px; line-height:1.15; font-weight:800; letter-spacing:-1.2px; margin:9px 0 8px 0; }
    .ca-subtitle { color:#B8C6DD; font-size:14px; max-width:680px; line-height:1.65; }
    .ca-live { display:inline-flex; align-items:center; gap:8px; margin-top:18px; padding:7px 11px; border-radius:30px;
        background:rgba(40,190,145,.12); border:1px solid rgba(72,211,169,.25); color:#8DE6C6; font-size:11px; font-weight:700; letter-spacing:.5px; }
    .ca-live-dot { width:7px; height:7px; border-radius:50%; background:#55D6C2; box-shadow:0 0 10px #55D6C2; }
    .ca-kpi-grid { display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:14px; margin:0 0 22px 0; }
    .ca-kpi { position:relative; overflow:hidden; min-height:135px; padding:19px 20px 17px; border-radius:17px;
        background:linear-gradient(145deg,#172640,#172640); border:1px solid #30405E; box-shadow:0 9px 22px rgba(0,0,0,.13); }
    .ca-kpi:after { content:''; position:absolute; width:95px; height:95px; right:-35px; top:-40px; border-radius:50%; background:var(--glow); opacity:.12; }
    .ca-kpi-top { display:flex; align-items:center; justify-content:space-between; gap:8px; color:#B8C8E4; font-size:12px; font-weight:600; }
    .ca-kpi-icon { display:flex; align-items:center; justify-content:center; width:31px; height:31px; border-radius:10px; background:var(--icon-bg); color:var(--accent); font-size:16px; }
    .ca-kpi-value { color:#F4F6FF; font-size:29px; font-weight:800; letter-spacing:-.8px; margin-top:12px; line-height:1.1; }
    .ca-kpi-foot { color:#91A4C2; font-size:11px; margin-top:7px; }
    .ca-section-head { display:flex; align-items:flex-end; justify-content:space-between; gap:12px; margin:23px 0 12px; }
    .ca-section-title { color:#F2F6FD; font-size:18px; font-weight:750; }
    .ca-section-note { color:#91A4C2; font-size:11px; }
    .ca-insight-grid { display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:12px; margin:0 0 20px; }
    .ca-insight { background:#172640; border:1px solid #263B56; border-radius:14px; padding:15px 17px; }
    .ca-insight-label { color:#91A6C1; font-size:11px; font-weight:600; }
    .ca-insight-value { color:#F2F7FF; font-size:20px; font-weight:750; margin-top:6px; }
    .ca-insight-help { color:#91A4C2; font-size:11px; margin-top:3px; }
    @media(max-width:850px) { .ca-kpi-grid {grid-template-columns:repeat(2,minmax(0,1fr));} .ca-insight-grid {grid-template-columns:1fr;} .ca-title {font-size:28px;} }
    @media(max-width:520px) { .ca-kpi-grid {grid-template-columns:1fr;} .ca-hero {padding:23px 20px;} }
    </style>
    """, unsafe_allow_html=True)

    if dataset is None:
        st.markdown("""
        <div class="ca-hero">
          <div class="ca-eyebrow">CHURNIQ · CUSTOMER INTELLIGENCE</div>
          <div class="ca-title">Customer Analytics</div>
          <div class="ca-subtitle">A clear view of customer retention, churn behaviour and the patterns shaping your business.</div>
        </div>
        """, unsafe_allow_html=True)
        st.warning(
            "Dataset not found. Place 'WA_Fn-UseC_-Telco-Customer-Churn.csv' "
            "in your project folder or upload it using the sidebar."
        )
        st.info("Your trained model remains available on the Analyze Customer page.")

    elif "Churn" not in dataset.columns:
        st.error("The uploaded CSV must contain a 'Churn' column.")

    else:
        total_customers = len(dataset)
        churned = int((dataset["Churn"] == "yes").sum())
        retained = int((dataset["Churn"] == "no").sum())
        churn_rate = (churned / total_customers * 100) if total_customers else 0
        retention_rate = 100 - churn_rate

        # Header / hero
        st.markdown("""
        <div class="ca-hero">
          <div class="ca-eyebrow">CHURNIQ · CUSTOMER INTELLIGENCE</div>
          <div class="ca-title">Customer Analytics</div>
          <div class="ca-subtitle">Your customer base, at a glance. Track retention health, uncover churn patterns and turn customer data into smarter decisions.</div>
          <div class="ca-live"><span class="ca-live-dot"></span> DATASET CONNECTED &nbsp;·&nbsp; LIVE OVERVIEW</div>
        </div>
        """, unsafe_allow_html=True)

        # KPI cards
        kpis = [
            ("TOTAL CUSTOMERS", f"{total_customers:,}", "Customers in this dataset", "♙", "#A294FF", "rgba(67,145,235,.17)"),
            ("CHURNED CUSTOMERS", f"{churned:,}", f"{churn_rate:.1f}% of customer base", "↗", "#FF7887", "rgba(240,93,108,.17)"),
            ("RETAINED CUSTOMERS", f"{retained:,}", f"{retention_rate:.1f}% retention rate", "✓", "#55D6C2", "rgba(48,190,145,.17)"),
            ("OVERALL CHURN RATE", f"{churn_rate:.1f}%", "Share of customers who left", "◌", "#B69AFF", "rgba(153,112,255,.17)"),
        ]
        cards_html = '<div class="ca-kpi-grid">'
        for label, value, foot, symbol, accent, icon_bg in kpis:
            cards_html += f"""<div class="ca-kpi" style="--accent:{accent};--glow:{accent};--icon-bg:{icon_bg};">
                <div class="ca-kpi-top"><span>{label}</span><span class="ca-kpi-icon">{symbol}</span></div>
                <div class="ca-kpi-value">{value}</div><div class="ca-kpi-foot">{foot}</div>
            </div>"""
        cards_html += '</div>'
        st.markdown(cards_html, unsafe_allow_html=True)

        # Quick business signals
        avg_tenure = None
        if "tenure" in dataset.columns:
            tenure_values = pd.to_numeric(dataset["tenure"], errors="coerce")
            if tenure_values.notna().any():
                avg_tenure = tenure_values.mean()

        avg_monthly = None
        if "MonthlyCharges" in dataset.columns:
            monthly_values = pd.to_numeric(dataset["MonthlyCharges"], errors="coerce")
            if monthly_values.notna().any():
                avg_monthly = monthly_values.mean()

        if churn_rate >= 30:
            churn_signal = "Needs attention"
            churn_help = "Churn is above 30% — review retention strategies."
        elif churn_rate >= 20:
            churn_signal = "Moderate watch"
            churn_help = "Monitor at-risk segments and contract patterns."
        else:
            churn_signal = "Healthy range"
            churn_help = "Current churn is below the 20% watch level."

        tenure_text = f"{avg_tenure:.1f} months" if avg_tenure is not None else "Not available"
        monthly_text = f"{avg_monthly:,.2f}" if avg_monthly is not None else "Not available"
        st.markdown(f"""
        <div class="ca-section-head"><div class="ca-section-title">Business signals</div><div class="ca-section-note">Quick indicators from your dataset</div></div>
        <div class="ca-insight-grid">
          <div class="ca-insight"><div class="ca-insight-label">CHURN HEALTH</div><div class="ca-insight-value">{churn_signal}</div><div class="ca-insight-help">{churn_help}</div></div>
          <div class="ca-insight"><div class="ca-insight-label">AVERAGE CUSTOMER TENURE</div><div class="ca-insight-value">{tenure_text}</div><div class="ca-insight-help">Average length of customer relationship</div></div>
          <div class="ca-insight"><div class="ca-insight-label">AVERAGE MONTHLY CHARGES</div><div class="ca-insight-value">{monthly_text}</div><div class="ca-insight-help">Average monthly customer bill</div></div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown('<div class="ca-section-head"><div class="ca-section-title">Customer behaviour</div><div class="ca-section-note">Understand who stays and who leaves</div></div>', unsafe_allow_html=True)
        left, right = st.columns([0.9, 1.1], gap="large")

        with left:
            pie_data = pd.DataFrame({
                "Customer Status": ["Churned", "Retained"],
                "Customers": [churned, retained]
            })
            fig_pie = px.pie(
                pie_data, names="Customer Status", values="Customers", hole=0.70,
                color="Customer Status",
                color_discrete_map={"Churned": "#F06B7A", "Retained": "#55D6C2"}
            )
            fig_pie.update_layout(
                **{
                    **CHART_LAYOUT,
                    "margin": {"l": 15, "r": 15, "t": 55, "b": 15},
                    "legend": {"orientation": "h", "y": -0.08, "x": 0.5, "xanchor": "center"}
                },
                title="Retention mix", height=350
            )
            fig_pie.update_traces(textinfo="percent", textposition="inside", hole=0.70)
            fig_pie.add_annotation(
                text=f"<b>{total_customers:,}</b><br><span style='font-size:11px'>customers</span>",
                x=0.5, y=0.5, showarrow=False,
                font={"size": 20, "color": "#F4F6FF"}
            )
            st.plotly_chart(fig_pie, use_container_width=True, config={"displayModeBar": False})

        with right:
            if "Contract" in dataset.columns:
                contract_data = dataset.copy()
                contract_data["Customer Status"] = contract_data["Churn"].map({"yes": "Churned", "no": "Retained"})
                contract_data = contract_data.groupby(["Contract", "Customer Status"]).size().reset_index(name="Customers")
                fig_contract = px.bar(
                    contract_data, x="Contract", y="Customers", color="Customer Status",
                    barmode="group", color_discrete_map={"Churned": "#F06B7A", "Retained": "#A294FF"},
                    title="Churn by contract type"
                )
                fig_contract.update_layout(
                    **{
                        **CHART_LAYOUT,
                        "margin": {"l": 15, "r": 15, "t": 55, "b": 15},
                        "legend": {"orientation": "h", "y": 1.12, "x": 1, "xanchor": "right"}
                    },
                    height=350, xaxis_title="Contract type", yaxis_title="Customers"
                )
                st.plotly_chart(fig_contract, use_container_width=True, config={"displayModeBar": False})
            else:
                st.info("Add a Contract column to explore churn by contract type.")

        # Tenure analysis
        if "tenure" in dataset.columns:
            tenure_data = dataset.copy()
            tenure_data["tenure"] = pd.to_numeric(tenure_data["tenure"], errors="coerce")
            tenure_data = tenure_data.dropna(subset=["tenure"])
            tenure_data["Tenure Group"] = ((tenure_data["tenure"] // 6) * 6).astype(int)
            tenure_data["Customer Status"] = tenure_data["Churn"].map({"yes": "Churned", "no": "Retained"})
            tenure_chart = tenure_data.groupby(["Tenure Group", "Customer Status"]).size().reset_index(name="Customers")
            fig_tenure = px.area(
                tenure_chart, x="Tenure Group", y="Customers", color="Customer Status",
                markers=True, line_group="Customer Status",
                color_discrete_map={"Churned": "#F06B7A", "Retained": "#A294FF"},
                title="Customer distribution across tenure"
            )
            fig_tenure.update_layout(
                **{
                    **CHART_LAYOUT,
                    "margin": {"l": 15, "r": 15, "t": 55, "b": 15},
                    "legend": {"orientation": "h", "y": 1.12, "x": 1, "xanchor": "right"}
                },
                height=365, xaxis_title="Tenure (months)", yaxis_title="Customers"
            )
            st.plotly_chart(fig_tenure, use_container_width=True, config={"displayModeBar": False})

        st.caption("Dashboard insights are calculated from the selected Telco churn dataset. Your trained prediction model and saved threshold are not changed by this dashboard.")


# --------------------------------------------------
# 10. ANALYZE CUSTOMER
# --------------------------------------------------

elif page == "Analyze Customer":

    # Premium page header: clear purpose, stronger hierarchy, and a visual
    # identity consistent with the ChurnIQ About page.
    st.markdown(
        """
        <div style="
            position: relative;
            overflow: hidden;
            padding: 34px 38px 30px 38px;
            margin: 2px 0 10px 0;
            border: 1px solid rgba(169,111,69,0.30);
            border-radius: 22px;
            background: linear-gradient(112deg, #1A2945 0%, #172640 54%, #1B2B49 100%);
            box-shadow: 0 14px 34px rgba(0, 0, 0, 0.18);
        ">
            <div style="
                display: inline-flex;
                align-items: center;
                gap: 8px;
                padding: 7px 12px;
                margin-bottom: 17px;
                border: 1px solid rgba(105, 220, 197, 0.28);
                border-radius: 999px;
                background: rgba(145,167,138,0.12);
                color: #55D6C2;
                font-size: 12px;
                font-weight: 800;
                letter-spacing: 1.5px;
            ">
                <span style="font-size: 13px;">✦</span>
                CUSTOMER RISK ANALYSIS
            </div>
            <div style="
                max-width: 850px;
                color: #F4F6FF;
                font-size: clamp(30px, 3.2vw, 44px);
                line-height: 1.12;
                font-weight: 850;
                letter-spacing: -1.3px;
                margin-bottom: 13px;
            ">
                See the signals.<br>
                <span style="color: #55D6C2;">Understand the risk.</span>
            </div>
            <div style="
                max-width: 760px;
                color: #C3D0E5;
                font-size: 16px;
                line-height: 1.75;
            ">
                Build a customer profile and estimate the likelihood of churn
                using service, contract and billing information. Review the
                prediction to support more informed retention decisions.
            </div>
            <div style="display:flex; flex-wrap:wrap; gap:9px; margin-top:22px;">
                <span style="padding:7px 12px; border-radius:999px; background:rgba(8,18,34,.25); border:1px solid rgba(169,157,132,.22); color:#D8E2F5; font-size:11px; font-weight:700; letter-spacing:.5px;">CUSTOMER PROFILE</span>
                <span style="padding:7px 12px; border-radius:999px; background:rgba(8,18,34,.25); border:1px solid rgba(169,157,132,.22); color:#D8E2F5; font-size:11px; font-weight:700; letter-spacing:.5px;">CHURN PROBABILITY</span>
                <span style="padding:7px 12px; border-radius:999px; background:rgba(8,18,34,.25); border:1px solid rgba(169,157,132,.22); color:#D8E2F5; font-size:11px; font-weight:700; letter-spacing:.5px;">RETENTION INSIGHTS</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    if model is None:
        st.error(f"The Telco Churn model could not be loaded: {model_load_error}")
        st.info("Check that Model/churn_model.pkl and Model/churn_threshold.pkl exist. Custom ML Studio can still be used independently.")
        st.stop()

    # Keep the customer form visually connected to the hero section.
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
                "Monthly Charges (₹)",
                min_value=0.0,
                max_value=1000.0,
                value=70.0,
                step=1.0,
                help="Enter the customer's current monthly bill amount."
            )

        # Keep the estimate OUTSIDE both columns so it spans the full form width.
        # This is an estimate assuming the monthly price stayed constant.
        total_charges = round(float(tenure) * float(monthly_charges), 2)
        st.markdown(
            f"""
            <div class="billing-estimate-card billing-estimate-card-full">
                <div class="billing-card-top">
                    <div>
                        <div class="billing-eyebrow">LIVE BILLING CALCULATION</div>
                        <div class="billing-card-title">Estimated Total Charges</div>
                    </div>
                    <div class="billing-icon">₹</div>
                </div>
                <div class="billing-amount">₹{total_charges:,.2f}</div>
                <div class="billing-card-note">Estimated accumulated customer charges</div>
                <div class="billing-divider"></div>
                <div class="billing-math-row">
                    <span>{int(tenure)} months</span>
                    <span class="billing-multiply">×</span>
                    <span>₹{monthly_charges:,.2f} / month</span>
                </div>
                <div class="billing-formula">{int(tenure)} × ₹{monthly_charges:,.2f} = ₹{total_charges:,.2f}</div>
                <div class="billing-status"><span class="billing-status-dot"></span> AUTOMATICALLY CALCULATED</div>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.markdown("---")

        submitted = st.form_submit_button(
            "Predict Customer Churn",
            use_container_width=True
        )

    if submitted:
        # Clear any previous result before making a new prediction.
        st.session_state.last_prediction = None

        # TotalCharges is calculated from tenure × monthly charges above.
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
            churn_probability = float(probabilities[churn_index])

            prediction = 1 if churn_probability >= threshold else 0
            status = "Likely to Churn" if prediction == 1 else "Likely to Stay"

            st.session_state.last_prediction = {
                "status": status,
                "prediction": prediction,
                "churn_probability": churn_probability,
                "stay_probability": 1 - churn_probability,
                "threshold": threshold
            }

            st.session_state.prediction_history.append({
                "Prediction": status,
                "Churn Probability": round(churn_probability * 100, 2),
                "Stay Probability": round((1 - churn_probability) * 100, 2),
                "Contract": contract,
                "Tenure": tenure,
                "Monthly Charges": monthly_charges,
                "Estimated Total Charges": total_charges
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
            status_color = "#55D6C2"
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
                    <div class="probability-value" style="color:#D47B69;">{churn_prob:.2f}%</div>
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
                    <div class="probability-value" style="color:#A294FF;">{stay_prob:.2f}%</div>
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
                color_discrete_map={"Churn": "#F05D6C", "Stay": "#A294FF"}
            )
            fig_donut.update_traces(
                textinfo="none",
                hovertemplate="%{label}: %{value:.2f}%<extra></extra>",
                marker=dict(line=dict(color="#151F35", width=4))
            )
            fig_donut.add_annotation(
                text=f"<b>{churn_prob:.1f}%</b><br><span style='font-size:11px'>Churn risk</span>",
                x=0.5, y=0.5, showarrow=False,
                font=dict(color="white", size=19)
            )
            fig_donut.update_layout(
                paper_bgcolor="#151F35",
                plot_bgcolor="#151F35",
                font=dict(color="#DCE6F8"),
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
                color_discrete_map={"Churn": "#F05D6C", "Stay": "#A294FF"}
            )
            fig_bar.update_traces(
                texttemplate="%{text:.2f}%",
                textposition="outside",
                cliponaxis=False,
                marker_line_width=0
            )
            fig_bar.update_layout(
                paper_bgcolor="#151F35",
                plot_bgcolor="#151F35",
                font=dict(color="#DCE6F8"),
                showlegend=False,
                xaxis=dict(title="Probability (%)", range=[0, 112], gridcolor="#30405E", zeroline=False),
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

    st.markdown("""
    <style>
    .about-page { color:#EAF0FC; }
    .about-hero {
        position:relative; overflow:hidden; display:grid; grid-template-columns:minmax(0,1.55fr) minmax(190px,.65fr);
        gap:24px; align-items:center; padding:36px 38px; margin:8px 0 30px;
        border:1px solid rgba(169,111,69,.32); border-radius:25px;
        background:radial-gradient(circle at 84% 18%,rgba(145,167,138,.16),transparent 29%),
                   radial-gradient(circle at 4% 100%,rgba(169,111,69,.18),transparent 36%),
                   linear-gradient(125deg,#1A2945 0%,#172640 54%,#103344 100%);
        box-shadow:0 20px 55px rgba(0,0,0,.22);
    }
    .about-kicker { display:inline-flex; align-items:center; gap:8px; color:#55D6C2; font-size:12px; font-weight:900; letter-spacing:2px; text-transform:uppercase; }
    .about-kicker:before { content:''; width:7px; height:7px; border-radius:50%; background:#55D6C2; box-shadow:0 0 12px #55D6C2; }
    .about-headline { color:#F4F6FF; font-size:clamp(40px,4.8vw,58px); line-height:1.08; font-weight:850; letter-spacing:-1.8px; margin:15px 0 13px; }
    .about-headline span { background:linear-gradient(90deg,#B9B0FF,#67E0C0); -webkit-background-clip:text; background-clip:text; color:transparent; }
    .about-subtitle { color:#C1CDE0; font-size:17px; line-height:1.8; max-width:760px; margin:0; }
    .about-hero-tags { display:flex; flex-wrap:wrap; gap:8px; margin-top:21px; }
    .about-hero-tag { padding:7px 11px; border:1px solid rgba(135,190,226,.23); border-radius:999px; background:rgba(9,24,43,.30); color:#C7D9EC; font-size:12px; font-weight:750; letter-spacing:.3px; }
    .about-mark { justify-self:center; width:168px; height:168px; display:flex; flex-direction:column; align-items:center; justify-content:center; border-radius:42px; border:1px solid rgba(122,222,218,.45); background:linear-gradient(145deg,rgba(169,111,69,.22),rgba(145,167,138,.16)); box-shadow:inset 0 1px 25px rgba(255,255,255,.07),0 0 55px rgba(54,183,190,.15); transform:rotate(3deg); }
    .about-mark strong { color:#A6F0E2; font-size:54px; line-height:1; font-weight:900; letter-spacing:-5px; }
    .about-mark small { color:#C2DDE7; font-size:9px; letter-spacing:2.4px; font-weight:900; margin-top:12px; }
    .about-section-head { display:flex; justify-content:space-between; align-items:end; gap:15px; margin:31px 0 13px; }
    .about-section-kicker { color:#55D6C2; font-size:10px; font-weight:900; letter-spacing:1.8px; text-transform:uppercase; margin-bottom:5px; }
    .about-section-title { color:#EEF3FF; font-size:26px; line-height:1.25; font-weight:800; letter-spacing:-.4px; }
    .about-section-desc { color:#94A6C4; font-size:13px; text-align:right; }
    .about-info-grid { display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:12px; margin:14px 0 26px; }
    .about-info-card { min-height:128px; padding:21px; border-radius:17px; border:1px solid #30405E; background:linear-gradient(145deg,#172640,#111E31); transition:transform .2s ease,border-color .2s ease; }
    .about-info-card:hover { transform:translateY(-3px); border-color:#4B8CA6; }
    .about-info-icon { display:flex; align-items:center; justify-content:center; width:36px; height:36px; border-radius:12px; margin-bottom:13px; background:rgba(169,111,69,.13); font-size:17px; }
    .about-info-label { color:#94A6C4; font-size:11px; letter-spacing:1.3px; font-weight:900; text-transform:uppercase; }
    .about-info-value { color:#EAF0FC; font-size:16px; font-weight:750; margin-top:8px; line-height:1.5; }
    .about-capability-grid { display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:12px; margin:14px 0 27px; }
    .about-capability { padding:23px; border:1px solid #30405E; border-radius:17px; background:linear-gradient(155deg,#172640,#121D32); }
    .about-capability-icon { font-size:21px; margin-bottom:13px; }
    .about-capability-title { color:#EEF3FF; font-size:17px; font-weight:800; margin-bottom:9px; }
    .about-capability-copy { color:#AAB9D2; font-size:14px; line-height:1.75; }
    .about-tech-grid { display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:10px; margin:14px 0 27px; }
    .about-tech { display:flex; align-items:center; gap:11px; padding:12px 14px; border:1px solid #30405E; border-radius:13px; background:#121F33; color:#D8E2F5; font-size:15px; font-weight:700; }
    .about-tech span { display:inline-flex; align-items:center; justify-content:center; width:32px; height:32px; flex:0 0 32px; border-radius:10px; background:rgba(169,111,69,.13); color:#B9B0FF; font-size:16px; }
    .about-workflow { display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:11px; margin:14px 0 26px; }
    .about-step { position:relative; padding:21px 19px; border:1px solid #30405E; border-radius:16px; background:linear-gradient(160deg,#172640,#121D32); }
    .about-step-num { color:#55D6C2; font-size:11px; font-weight:950; letter-spacing:1.6px; }
    .about-step-title { color:#EEF3FF; font-size:16px; font-weight:800; margin:13px 0 9px; }
    .about-step-copy { color:#AAB9D2; font-size:14px; line-height:1.75; }
    .about-principle { display:grid; grid-template-columns:auto 1fr; gap:14px; align-items:start; padding:20px 21px; border-radius:17px; border:1px solid rgba(145,167,138,.28); background:linear-gradient(100deg,rgba(85,101,75,.20),rgba(75,69,54,.18)); margin:22px 0 8px; }
    .about-principle-icon { width:38px; height:38px; display:flex; align-items:center; justify-content:center; border-radius:12px; background:rgba(145,167,138,.13); color:#55D6C2; font-size:19px; }
    .about-principle-title { color:#A6F0E2; font-size:16px; font-weight:850; margin-bottom:7px; }
    .about-principle-copy { color:#C3D0E5; font-size:14px; line-height:1.8; }
    .about-footer { display:flex; justify-content:space-between; gap:12px; flex-wrap:wrap; padding-top:17px; margin-top:20px; border-top:1px solid #2C3A56; color:#91A4C2; font-size:11px; letter-spacing:1.2px; font-weight:800; text-transform:uppercase; }
    @media(max-width:950px) { .about-info-grid{grid-template-columns:repeat(2,minmax(0,1fr));} .about-workflow{grid-template-columns:repeat(2,minmax(0,1fr));} .about-hero{grid-template-columns:1fr auto;} }
    @media(max-width:680px) { .about-hero{grid-template-columns:1fr;padding:27px 23px;} .about-mark{display:none;} .about-capability-grid,.about-tech-grid{grid-template-columns:repeat(2,minmax(0,1fr));} .about-section-desc{display:none;} }
    @media(max-width:460px) { .about-info-grid,.about-capability-grid,.about-tech-grid,.about-workflow{grid-template-columns:1fr;} }
    </style>

    <div class="about-page">
      <div class="about-hero">
        <div>
          <div class="about-kicker">Customer intelligence · Churn analytics</div>
          <div class="about-headline">Understand customers.<br><span>Anticipate churn.</span></div>
          <p class="about-subtitle">ChurnIQ turns customer and service information into a clear churn-risk estimate. Explore customer profiles, review prediction outcomes and use visual insights to better understand the factors surrounding customer retention.</p>
          <div class="about-hero-tags">
            <span class="about-hero-tag">CUSTOMER ANALYTICS</span>
            <span class="about-hero-tag">CHURN PREDICTION</span>
            <span class="about-hero-tag">VISUAL INSIGHTS</span>
          </div>
        </div>
        <div class="about-mark"><strong>IQ</strong><small>CHURN INSIGHTS</small></div>
      </div>

      <div class="about-section-head">
        <div><div class="about-section-kicker">01 / The platform</div><div class="about-section-title">ChurnIQ at a glance</div></div>
        <div class="about-section-desc">A quick introduction to the workspace</div>
      </div>
      <div class="about-info-grid">
        <div class="about-info-card"><div class="about-info-icon">🧭</div><div class="about-info-label">Project</div><div class="about-info-value">Customer Churn Prediction</div></div>
        <div class="about-info-card"><div class="about-info-icon">✦</div><div class="about-info-label">Application</div><div class="about-info-value">ChurnIQ Analytics Workspace</div></div>
        <div class="about-info-card"><div class="about-info-icon">📈</div><div class="about-info-label">Core capability</div><div class="about-info-value">Churn probability and retention insights</div></div>
        <div class="about-info-card"><div class="about-info-icon">🎯</div><div class="about-info-label">Purpose</div><div class="about-info-value">Help explore customer churn risk</div></div>
      </div>

      <div class="about-section-head">
        <div><div class="about-section-kicker">02 / What you can explore</div><div class="about-section-title">One workspace. Clearer answers.</div></div>
        <div class="about-section-desc">Designed around the customer analysis journey</div>
      </div>
      <div class="about-capability-grid">
        <div class="about-capability"><div class="about-capability-icon">👤</div><div class="about-capability-title">Customer profiles</div><div class="about-capability-copy">Review customer details, subscribed services, contract information and billing inputs in one place.</div></div>
        <div class="about-capability"><div class="about-capability-icon">🧠</div><div class="about-capability-title">Churn risk estimates</div><div class="about-capability-copy">Use the trained machine-learning model to estimate the likelihood that a customer may leave.</div></div>
        <div class="about-capability"><div class="about-capability-icon">📊</div><div class="about-capability-title">Visual analysis & history</div><div class="about-capability-copy">Explore prediction results, visual breakdowns and previously recorded predictions.</div></div>
      </div>

      <div class="about-section-head">
        <div><div class="about-section-kicker">03 / Technology</div><div class="about-section-title">Built with proven tools</div></div>
        <div class="about-section-desc">The technologies powering this project</div>
      </div>
      <div class="about-tech-grid">
        <div class="about-tech"><span>🐍</span>Python</div>
        <div class="about-tech"><span>▦</span>Pandas &amp; NumPy</div>
        <div class="about-tech"><span>⚙</span>Scikit-learn</div>
        <div class="about-tech"><span>◈</span>Streamlit</div>
        <div class="about-tech"><span>▥</span>Plotly</div>
        <div class="about-tech"><span>💾</span>Joblib</div>
      </div>

      <div class="about-section-head">
        <div><div class="about-section-kicker">04 / The process</div><div class="about-section-title">From customer details to insight</div></div>
        <div class="about-section-desc">A simple four-step workflow</div>
      </div>
      <div class="about-workflow">
        <div class="about-step"><div class="about-step-num">STEP 01</div><div class="about-step-title">Enter customer details</div><div class="about-step-copy">Provide customer profile, subscribed services, contract and billing information.</div></div>
        <div class="about-step"><div class="about-step-num">STEP 02</div><div class="about-step-title">Prepare the input</div><div class="about-step-copy">The application's saved preprocessing pipeline prepares the information for the model.</div></div>
        <div class="about-step"><div class="about-step-num">STEP 03</div><div class="about-step-title">Estimate churn risk</div><div class="about-step-copy">The trained model produces a churn probability from the supplied customer details.</div></div>
        <div class="about-step"><div class="about-step-num">STEP 04</div><div class="about-step-title">Review the outcome</div><div class="about-step-copy">View the predicted result, probability breakdown and available prediction history.</div></div>
      </div>

      <div class="about-principle">
        <div class="about-principle-icon">✧</div>
        <div><div class="about-principle-title">Built to support better understanding</div><div class="about-principle-copy">ChurnIQ is an analytical and educational decision-support application. Its predictions are estimates based on the model and information provided; they are not guarantees of future customer behaviour or a substitute for business judgement.</div></div>
      </div>
      <div class="about-footer"><span>CHURNIQ · CUSTOMER ANALYTICS</span><span>Explore data. Understand risk. Make informed decisions.</span></div>
    </div>
    """, unsafe_allow_html=True)
