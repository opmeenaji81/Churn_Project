"""Streamlit front-end for the customer churn model.

The app does not train anything. It loads the artifacts exported by
`Churn_Model.ipynb`:

    churn_pipeline.pkl      fitted preprocessing + model pipeline
    model_metadata.json     selected model, decision threshold, metrics
    model_comparison.csv    leaderboard of all evaluated algorithms
    feature_importance.csv  permutation importance of the raw features

Run with:  streamlit run app.py
"""

import json
from pathlib import Path

import joblib
import pandas as pd
import sklearn
import streamlit as st

# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="🏦",
    layout="centered",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "churn_pipeline.pkl"
METADATA_PATH = BASE_DIR / "model_metadata.json"
COMPARISON_PATH = BASE_DIR / "model_comparison.csv"
IMPORTANCE_PATH = BASE_DIR / "feature_importance.csv"


# =========================================================
# ARTIFACT LOADING (cached, so it runs once per session)
# =========================================================

@st.cache_resource(show_spinner="Loading model...")
def load_artifacts():
    """Load the fitted pipeline and its metadata."""
    pipeline = joblib.load(MODEL_PATH)
    metadata = json.loads(METADATA_PATH.read_text())
    return pipeline, metadata


@st.cache_data
def load_table(path: Path):
    """Load an optional CSV report; return None if it does not exist."""
    return pd.read_csv(path) if path.exists() else None


# =========================================================
# BUSINESS LOGIC
# =========================================================

def risk_tier(probability: float, threshold: float) -> str:
    """Map a churn probability to a risk tier relative to the tuned decision threshold."""
    if probability >= threshold:
        return "High"
    if probability >= threshold / 2:
        return "Medium"
    return "Low"


def build_customer_frame(inputs: dict, features: list) -> pd.DataFrame:
    """Create the single-row DataFrame in the column layout the pipeline was trained on."""
    return pd.DataFrame([inputs])[features]


# =========================================================
# LOAD MODEL (fail gracefully if artifacts are missing)
# =========================================================

try:
    model, meta = load_artifacts()
except FileNotFoundError:
    st.error(
        "Model files not found. Run `Churn_Model.ipynb` to generate "
        "`churn_pipeline.pkl` and `model_metadata.json`, then restart the app."
    )
    st.stop()
except Exception as exc:  # e.g. pickle created with an incompatible scikit-learn version
    st.error(
        f"The saved model could not be loaded ({type(exc).__name__}). "
        "Re-run `Churn_Model.ipynb` in this environment to regenerate it."
    )
    st.stop()

THRESHOLD = float(meta["decision_threshold"])
FEATURES = meta["features"]
CATEGORIES = meta["categories"]
METRICS = meta["test_metrics_at_threshold"]


# =========================================================
# HEADER
# =========================================================

st.title("🏦 Customer Churn Prediction")
st.write(
    "Estimate the likelihood that a bank customer will leave, based on their profile "
    "and account activity."
)

if meta.get("sklearn_version") != sklearn.__version__:
    st.warning(
        f"The model was trained with scikit-learn {meta['sklearn_version']}, but "
        f"{sklearn.__version__} is installed. Predictions may be unreliable; "
        "re-run `Churn_Model.ipynb` to regenerate the model."
    )


# =========================================================
# SIDEBAR: MODEL CARD
# =========================================================

with st.sidebar:
    st.header("Model")
    st.write(f"**{meta['model_name']}**")
    st.caption(f"Trained {meta['trained_at']} on {meta['training_rows']:,} customers")
    st.metric("ROC-AUC (test)", f"{METRICS['ROC-AUC']:.3f}")
    left, right = st.columns(2)
    left.metric("Recall", f"{METRICS['Recall']:.2f}")
    right.metric("Precision", f"{METRICS['Precision']:.2f}")
    st.caption(
        f"Customers with a churn probability of {THRESHOLD:.0%} or higher are flagged as "
        "likely to leave. The cut-off was tuned to balance recall and precision."
    )


# =========================================================
# TABS
# =========================================================

tab_predict, tab_insights = st.tabs(["🔮 Prediction", "📊 Model Insights"])


# ---------------------------------------------------------
# TAB 1: PREDICTION
# ---------------------------------------------------------

with tab_predict:
    st.subheader("👤 Customer Information")

    # A form groups the inputs so the page only reruns when the button is pressed.
    with st.form("customer_form"):
        col1, col2 = st.columns(2)

        with col1:
            credit_score = st.number_input("Credit Score", min_value=300, max_value=900, value=650, step=1)
            geography = st.selectbox("Geography", CATEGORIES["Geography"])
            gender = st.selectbox("Gender", CATEGORIES["Gender"])
            age = st.number_input("Age", min_value=18, max_value=100, value=40, step=1)
            tenure = st.number_input("Tenure (years)", min_value=0, max_value=10, value=5, step=1)

        with col2:
            balance = st.number_input("Balance", min_value=0.0, value=50000.0, step=1000.0)
            num_products = st.number_input("Number of Products", min_value=1, max_value=4, value=1, step=1)
            has_card = st.selectbox("Has Credit Card", ["Yes", "No"])
            is_active = st.selectbox("Active Member", ["Yes", "No"])
            salary = st.number_input("Estimated Salary", min_value=0.0, value=100000.0, step=1000.0)

        submitted = st.form_submit_button("🔮 Predict Churn", use_container_width=True)

    if submitted:
        customer = build_customer_frame(
            {
                "CreditScore": credit_score,
                "Geography": geography,
                "Gender": gender,
                "Age": age,
                "Tenure": tenure,
                "Balance": balance,
                "NumOfProducts": num_products,
                "HasCrCard": int(has_card == "Yes"),
                "IsActiveMember": int(is_active == "Yes"),
                "EstimatedSalary": salary,
            },
            FEATURES,
        )

        churn_probability = float(model.predict_proba(customer)[0, 1])
        will_churn = churn_probability >= THRESHOLD
        tier = risk_tier(churn_probability, THRESHOLD)

        st.divider()
        st.subheader("📊 Prediction Result")

        if will_churn:
            st.error("⚠️ Likely to churn. Retention action recommended.")
        else:
            st.success("✅ Likely to stay.")

        metric_left, metric_mid, metric_right = st.columns(3)
        metric_left.metric("Churn probability", f"{churn_probability:.1%}")
        metric_mid.metric("Stay probability", f"{1 - churn_probability:.1%}")
        metric_right.metric("Risk level", tier)

        st.progress(min(max(churn_probability, 0.0), 1.0))
        st.caption(
            f"Decision threshold: {THRESHOLD:.0%}. Risk tiers: High at or above the threshold, "
            "Medium at or above half of it, Low below."
        )


# ---------------------------------------------------------
# TAB 2: MODEL INSIGHTS
# ---------------------------------------------------------

with tab_insights:
    leaderboard = load_table(COMPARISON_PATH)
    importance = load_table(IMPORTANCE_PATH)

    st.subheader("Algorithm comparison")
    if leaderboard is None:
        st.info("`model_comparison.csv` not found. Run `Churn_Model.ipynb` to generate it.")
    else:
        st.write(
            "All algorithms were evaluated with 5-fold stratified cross-validation and a held-out "
            f"test set. **{meta['model_name']}** was selected on cross-validated ROC-AUC."
        )
        st.bar_chart(
            leaderboard.set_index("Model")[["CV ROC-AUC", "Test ROC-AUC"]],
            horizontal=True,
        )
        st.dataframe(leaderboard.round(4), hide_index=True, use_container_width=True)

    st.subheader("What drives churn")
    if importance is None:
        st.info("`feature_importance.csv` not found. Run `Churn_Model.ipynb` to generate it.")
    else:
        st.write("Permutation importance: the drop in test ROC-AUC when a feature is shuffled.")
        st.bar_chart(importance.set_index("Feature")["Importance"], horizontal=True)
