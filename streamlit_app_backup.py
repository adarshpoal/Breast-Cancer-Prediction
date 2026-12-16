
import streamlit as st
import pandas as pd
from sklearn.datasets import load_breast_cancer
from pathlib import Path
import bc_system as bc

st.set_page_config(
    page_title="Breast Cancer Prediction System",
    page_icon="🎗️",
    layout="wide"
)

st.title("🎗️ Breast Cancer Prediction System")
st.caption("Machine Learning Based Diagnosis and Staging")

st.warning(
    "Educational research prototype only. "
    "Not a medical diagnostic tool."
)

# Train models if they do not exist
if not (bc.MODEL_DIR / "diagnosis.joblib").exists():
    with st.spinner("Training diagnosis model..."):
        bc.train_diagnosis()

if not (bc.MODEL_DIR / "staging.joblib").exists():
    with st.spinner("Training staging model..."):
        bc.train_staging()

# Load sample dataset
data = load_breast_cancer(as_frame=True)
features = list(data.data.columns)

malignant_sample = (
    data.data[data.target == 0].iloc[0].to_dict()
)

st.header("1. Clinical Information")

c1, c2, c3 = st.columns(3)

with c1:
    tumor_size = st.number_input(
        "Tumour size (mm)", 0.0, 200.0, 34.0
    )
    positive_nodes = st.number_input(
        "Positive lymph nodes", 0, 100, 2
    )
    age = st.number_input("Age", 18, 120, 52)

with c2:
    grade = st.selectbox("Grade", [1, 2, 3], index=1)
    ki67 = st.number_input("Ki-67 (%)", 0.0, 100.0, 22.0)
    chest = st.selectbox("Chest wall / skin involved", [0, 1])

with c3:
    mets = st.selectbox("Distant metastasis", [0, 1])
    er = st.selectbox("ER positive", [0, 1], index=1)
    pr = st.selectbox("PR positive", [0, 1], index=1)
    her2 = st.selectbox("HER2 positive", [0, 1])

clinical = {
    "tumor_size_mm": tumor_size,
    "positive_nodes": positive_nodes,
    "age": age,
    "grade": grade,
    "ki67_pct": ki67,
    "chest_wall_or_skin": chest,
    "distant_mets": mets,
    "er_positive": er,
    "pr_positive": pr,
    "her2_positive": her2
}

st.header("2. Cell Nucleus Measurements")

st.info(
    "For demonstration, the malignant sample is loaded "
    "by default. These are dataset measurements, not "
    "patient measurements."
)

if st.button("Load malignant example"):
    st.session_state["sample_loaded"] = True

if "sample_loaded" not in st.session_state:
    st.session_state["sample_loaded"] = True

if st.session_state["sample_loaded"]:
    defaults = malignant_sample
else:
    defaults = {f: 0.0 for f in features}

wdbc = {}

with st.expander("Enter all 30 measurements", expanded=True):
    cols = st.columns(3)

    for i, feature in enumerate(features):
        with cols[i % 3]:
            wdbc[feature] = st.number_input(
                feature,
                value=float(defaults[feature]),
                format="%.4f",
                key="feature_" + feature
            )

st.divider()

if st.button("🔍 Run Full Prediction", type="primary"):
    try:
        with st.spinner("Running prediction..."):
            result = bc.full_pipeline(wdbc, clinical)

        diagnosis = result["diagnosis"]

        st.header("3. Diagnosis Result")

        if diagnosis["label"] == "Malignant":
            st.error("Prediction: Malignant")
        else:
            st.success("Prediction: Benign")

        st.metric(
            "Malignancy probability",
            f'{diagnosis["p_malignant"] * 100:.2f}%'
        )

        st.metric(
            "Benign probability",
            f'{diagnosis["p_benign"] * 100:.2f}%'
        )

        st.header("4. Staging Result")

        if isinstance(result["staging"], dict):
            stage = result["staging"]

            st.subheader(
                f'Rule-based stage: {stage["rule_based_stage"]}'
            )
            st.write("TNM classification:", stage["TNM"])

            if "ml_stage" in stage:
                st.write("ML predicted stage:", stage["ml_stage"])
                st.write("Top three predictions:", stage["ml_top3"])
        else:
            st.info(result["staging"])

    except Exception as e:
        st.error(f"Prediction error: {e}")

st.divider()
st.caption(
    "Research and educational use only. "
    "Not validated for clinical diagnosis or treatment."
)
