
import streamlit as st
import pandas as pd
from sklearn.datasets import load_breast_cancer
import bc_system as bc
from datetime import datetime

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Breast Cancer Check",
    page_icon="🎀",
    layout="centered"
)

# ---------------- CUSTOM DESIGN ----------------
st.markdown("""
<style>

.stApp {
    background: linear-gradient(135deg, #fff7fb 0%, #f4edff 100%);
    color: #29243a;
}

.block-container {
    max-width: 1050px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

.hero {
    background: linear-gradient(120deg, #c02672, #7138b5);
    padding: 42px 24px;
    border-radius: 24px;
    box-shadow: 0 12px 35px rgba(113, 56, 181, .2);
}

.result {
    padding: 24px;
    border-radius: 18px;
    text-align: center;
    color: white;
    font-size: 22px;
    font-weight: 700;
    margin: 12px 0 20px;
}

div[data-testid="stVerticalBlockBorderWrapper"] {
    background: rgba(255,255,255,.9);
    border: 1px solid #eee4f3;
    border-radius: 18px;
}

.stButton > button {
    background: linear-gradient(120deg, #c02672, #7138b5);
    color: white;
    border: 0;
    border-radius: 14px;
    min-height: 52px;
    font-weight: 700;
}

.small-note {
    text-align: center;
    color: #766879;
    font-size: 12px;
}
.stApp {
    background: #fdf3f7;
}
.hero {
    background: linear-gradient(135deg,#d81b72,#7b2cbf);
    padding: 35px 20px;
    border-radius: 18px;
    text-align: center;
    color: white;
    margin-bottom: 22px;
}
.hero h1 {
    color: white;
    font-size: 32px;
}
.hero p {
    color: white;
    font-size: 15px;
}
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: white;
    border-radius: 16px;
    padding: 15px;
}
.stButton > button {
    background: linear-gradient(135deg,#d81b72,#7b2cbf);
    color: white;
    border-radius: 12px;
    border: none;
    min-height: 45px;
    font-weight: bold;
}
.stButton > button:hover {
    color: white;
    border: 1px solid #d81b72;
}
h2, h3 {
    color: #9c2267;
}
.result {
    padding: 20px;
    border-radius: 15px;
    text-align: center;
    color: white;
    font-size: 23px;
    font-weight: bold;
}
.small-note {
    text-align: center;
    color: #766879;
    font-size: 12px;
}
</style>
""", unsafe_allow_html=True)

# ---------------- MODEL INITIALIZATION ----------------
if not (bc.MODEL_DIR / "diagnosis.joblib").exists():
    with st.spinner("Preparing diagnosis model..."):
        bc.train_diagnosis()

if not (bc.MODEL_DIR / "staging.joblib").exists():
    with st.spinner("Preparing staging model..."):
        bc.train_staging()

data = load_breast_cancer(as_frame=True)
features = list(data.data.columns)

malignant = data.data[data.target == 0].iloc[0].to_dict()
benign = data.data[data.target == 1].iloc[0].to_dict()

# ---------------- HEADER ----------------
st.markdown("""
<div class="hero">
    <h1>🎀 Breast Cancer Check</h1>
    <p>Simple 2-step tool: is it cancer, and if yes, which stage?</p>
</div>
""", unsafe_allow_html=True)

st.warning(
    "Educational research prototype only. "
    "Not a medical device or a clinical diagnosis."
)

# ---------------- QUICK EXAMPLES ----------------
st.header("1. Patient Details")

presets = {
    "Choose an example...": {},
    "Early, small tumour": {
        "tumor_size_mm": 15, "positive_nodes": 0
    },
    "Medium tumour, 2 nodes": {
        "tumor_size_mm": 34, "positive_nodes": 2
    },
    "Large tumour, no nodes": {
        "tumor_size_mm": 60, "positive_nodes": 0
    },
    "Skin involved": {
        "tumor_size_mm": 30, "positive_nodes": 2,
        "chest_wall_or_skin": 1
    },
    "Many nodes (12)": {
        "tumor_size_mm": 25, "positive_nodes": 12
    },
    "Spread to other organs": {
        "tumor_size_mm": 10, "positive_nodes": 0,
        "distant_mets": 1
    }
}

preset = st.selectbox(
    "Quick fill: try an example",
    list(presets.keys())
)

p = presets[preset]

c1, c2 = st.columns(2)

with c1:
    tumor = st.number_input(
        "Tumour size (mm)", 0.0, 200.0,
        float(p.get("tumor_size_mm", 34))
    )
    nodes = st.number_input(
        "Lymph nodes with cancer", 0, 100,
        int(p.get("positive_nodes", 2))
    )
    age = st.number_input("Age", 18, 120, 55)
    ki67 = st.number_input("Ki-67 (%)", 0.0, 100.0, 20.0)

with c2:
    grade = st.selectbox("Grade", [1, 2, 3], index=1)
    chest = st.selectbox(
        "Skin / chest wall involved?",
        [0, 1],
        index=int(p.get("chest_wall_or_skin", 0)),
        format_func=lambda x: "No" if x == 0 else "Yes"
    )
    mets = st.selectbox(
        "Spread to other organs?",
        [0, 1],
        index=int(p.get("distant_mets", 0)),
        format_func=lambda x: "No" if x == 0 else "Yes"
    )
    er = st.selectbox("ER positive?", [0, 1], index=1)
    pr = st.selectbox("PR positive?", [0, 1], index=1)
    her2 = st.selectbox("HER2 positive?", [0, 1], index=0)

clinical = {
    "tumor_size_mm": tumor,
    "positive_nodes": nodes,
    "age": age,
    "ki67_pct": ki67,
    "grade": grade,
    "chest_wall_or_skin": chest,
    "distant_mets": mets,
    "er_positive": er,
    "pr_positive": pr,
    "her2_positive": her2
}

# ---------------- CELL SAMPLE ----------------
st.divider()
st.header("2. Cell Test Result")

# Set the initial sample
if "cell_sample" not in st.session_state:
    st.session_state["cell_sample"] = "Sample A - Malignant example"

# Initialize all 30 measurements
for feature in features:
    key = "measurement_" + feature
    if key not in st.session_state:
        st.session_state[key] = float(malignant[feature])


# Reset measurements whenever the selected sample changes
def update_cell_measurements():
    selected = st.session_state["cell_sample"]

    if selected.startswith("Sample A"):
        selected_data = malignant
    else:
        selected_data = benign

    for feature in features:
        key = "measurement_" + feature
        st.session_state[key] = float(selected_data[feature])


sample_name = st.radio(
    "Choose a sample cell test",
    ["Sample A - Malignant example", "Sample B - Benign example"],
    horizontal=False,
    key="cell_sample",
    on_change=update_cell_measurements
)

if sample_name.startswith("Sample A"):
    sample_label = "Malignant example"
else:
    sample_label = "Benign example"

st.success("Selected sample: " + sample_label)

st.caption(
    "These are sample measurements from the Wisconsin dataset, "
    "not measurements from an actual patient."
)

with st.expander("See and edit the 30 measurements"):
    columns = st.columns(2)

    for i, feature in enumerate(features):
        with columns[i % 2]:
            st.number_input(
                feature,
                format="%.4f",
                key="measurement_" + feature
            )

# Collect the current measurement values
edited = {
    feature: float(st.session_state["measurement_" + feature])
    for feature in features
}

# ---------------- PREDICTION ----------------
st.divider()
st.header("3. Get Your Result")
st.caption(
    "Run the screening once. If the model predicts a malignant pattern, "
    "the app will also show the demonstration stage estimate."
)

if "screening_result" not in st.session_state:
    st.session_state.screening_result = None
if "screening_error" not in st.session_state:
    st.session_state.screening_error = None

if st.button("🔍 Run Breast Cancer Screening", use_container_width=True):
    st.session_state.screening_error = None

    try:
        with st.spinner("Analyzing the sample..."):
            st.session_state.screening_result = bc.full_pipeline(
                edited, clinical
            )
    except Exception as e:
        st.session_state.screening_result = None
        st.session_state.screening_error = str(e)

if st.session_state.screening_error:
    st.error("The screening could not be completed.")
    st.caption(st.session_state.screening_error)

result = st.session_state.screening_result

if result:
    diagnosis = result["diagnosis"]
    is_malignant = diagnosis["label"] == "Malignant"

    st.subheader("Screening result")

    if is_malignant:
        st.markdown(
            '<div class="result" style="background:#c93655">'
            'Model predicts a malignant pattern</div>',
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            '<div class="result" style="background:#16845b">'
            'Model predicts a benign pattern</div>',
            unsafe_allow_html=True
        )

    left, right = st.columns(2)
    left.metric(
        "Malignant probability",
        f'{diagnosis["p_malignant"] * 100:.2f}%'
    )
    right.metric(
        "Benign probability",
        f'{diagnosis["p_benign"] * 100:.2f}%'
    )

    stage = result.get("staging")

    if is_malignant and isinstance(stage, dict):
        st.subheader("Demonstration stage estimate")
        st.markdown(f"## Stage {stage['rule_based_stage']}")
        st.write("**TNM classification:**", stage["TNM"])

        if "ml_stage" in stage:
            st.write("**Staging model estimate:**", stage["ml_stage"])

        st.info(
            "The staging model uses synthetic demonstration data. "
            "Its results are not clinically validated."
        )
    else:
        st.info(
            "No stage is shown because this model predicted a benign pattern."
        )

    report = [
        "BREAST CANCER CHECK - EDUCATIONAL REPORT",
        "Date: " + datetime.now().strftime("%Y-%m-%d %H:%M"),
        "",
        "Clinical input:",
        str(clinical),
        "",
        "Cell sample: " + sample_label,
        "",
        "Results:",
        str(result),
        "",
        "EDUCATIONAL USE ONLY. NOT A MEDICAL DIAGNOSIS."
    ]

    st.download_button(
        "⬇️ Download Result Report",
        data="\n".join(report),
        file_name="breast_cancer_report.txt",
        mime="text/plain"
    )
    # ---------------- FOOTER ----------------
st.divider()

st.markdown(
    '<p class="small-note">'
    'For educational and research purposes only. '
    'Not a medical device. Always consult a qualified doctor.'
    '</p>',
    unsafe_allow_html=True
)
