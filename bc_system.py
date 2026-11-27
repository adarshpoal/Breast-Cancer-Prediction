"""
Breast Cancer Prediction System  (Diagnosis + Stage)
=====================================================
Stage 1  DIAGNOSIS  : benign vs malignant from FNA cell-nucleus features
                      (Wisconsin Diagnostic Breast Cancer, built into scikit-learn).
Stage 2  STAGING    : AJCC 8th-ed. anatomic stage (0, IA, IB, IIA, IIB, IIIA, IIIB, IIIC, IV)
                      a) deterministic TNM -> stage rules (ground-truth logic)
                      b) ML classifier on clinical features (tumour size, nodes, mets,
                         age, grade, ER/PR/HER2, Ki-67). Train on real registry data
                         (SEER / METABRIC / TCGA-BRCA CSV) with --stage-csv, otherwise a
                         SYNTHETIC demo dataset is generated (for testing the pipeline only).

IMPORTANT: educational / research prototype. Not a medical device.

Usage
-----
python bc_system.py train                      # trains both models, prints metrics
python bc_system.py train --stage-csv my.csv   # staging model on your real data
python bc_system.py demo                       # end-to-end example prediction
"""
import argparse
import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import (GradientBoostingClassifier, RandomForestClassifier,
                              VotingClassifier)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")
MODEL_DIR = Path(__file__).parent / "models"
MODEL_DIR.mkdir(exist_ok=True)
SEED = 42

# --------------------------------------------------------------------------
# STAGE 1 : DIAGNOSIS (benign / malignant)
# --------------------------------------------------------------------------
def train_diagnosis():
    data = load_breast_cancer(as_frame=True)
    X, y = data.data, data.target          # sklearn: 0 = malignant, 1 = benign
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y,
                                              random_state=SEED)
    ensemble = VotingClassifier(
        estimators=[
            ("lr", LogisticRegression(max_iter=5000, C=1.0)),
            ("svm", SVC(kernel="rbf", C=5, probability=True, random_state=SEED)),
            ("rf", RandomForestClassifier(n_estimators=400, random_state=SEED)),
            ("gb", GradientBoostingClassifier(random_state=SEED)),
        ],
        voting="soft",
    )
    model = Pipeline([("scale", StandardScaler()), ("clf", ensemble)])

    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    cv_auc = cross_val_score(model, X_tr, y_tr, cv=cv, scoring="roc_auc")
    model.fit(X_tr, y_tr)

    pred, proba = model.predict(X_te), model.predict_proba(X_te)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y_te, pred).ravel()
    metrics = {
        "cv_auc_mean": round(cv_auc.mean(), 4),
        "test_accuracy": round(accuracy_score(y_te, pred), 4),
        "test_f1": round(f1_score(y_te, pred), 4),
        "test_auc": round(roc_auc_score(y_te, proba), 4),
        "malignant_recall(sensitivity)": round(tn / (tn + fp), 4),
        "false_negatives(benign predicted for malignant)": int(fp),
    }
    # explainability: which features matter
    imp = permutation_importance(model, X_te, y_te, n_repeats=10, random_state=SEED,
                                 scoring="roc_auc")
    top = (pd.Series(imp.importances_mean, index=X.columns)
           .sort_values(ascending=False).head(8).round(4).to_dict())
    metrics["top_features"] = top
    joblib.dump({"model": model, "features": list(X.columns),
                 "classes": {0: "Malignant", 1: "Benign"}},
                MODEL_DIR / "diagnosis.joblib")
    print("\n=== DIAGNOSIS MODEL (WDBC) ===")
    print(json.dumps(metrics, indent=2))
    print(classification_report(y_te, pred, target_names=["Malignant", "Benign"]))
    return metrics


def predict_diagnosis(features: dict):
    """features: dict of the 30 WDBC feature names -> values."""
    bundle = joblib.load(MODEL_DIR / "diagnosis.joblib")
    row = pd.DataFrame([features])[bundle["features"]]
    p_benign = float(bundle["model"].predict_proba(row)[0, 1])
    return {"label": "Benign" if p_benign >= 0.5 else "Malignant",
            "p_malignant": round(1 - p_benign, 4), "p_benign": round(p_benign, 4)}


# --------------------------------------------------------------------------
# STAGE 2 : STAGING
# --------------------------------------------------------------------------
STAGE_ORDER = ["0", "IA", "IB", "IIA", "IIB", "IIIA", "IIIB", "IIIC", "IV"]


def t_category(size_mm: float, chest_wall_or_skin: bool = False) -> str:
    """AJCC 8th pathological T category from invasive tumour size."""
    if chest_wall_or_skin:
        return "T4"
    if size_mm <= 0:
        return "Tis"
    if size_mm <= 20:
        return "T1"
    if size_mm <= 50:
        return "T2"
    return "T3"


def n_category(positive_nodes: int, micromet_only: bool = False) -> str:
    if positive_nodes == 0:
        return "N0"
    if micromet_only:
        return "N1mi"
    if positive_nodes <= 3:
        return "N1"
    if positive_nodes <= 9:
        return "N2"
    return "N3"


def anatomic_stage(T: str, N: str, M: str) -> str:
    """AJCC 8th edition ANATOMIC stage group (rule-based)."""
    if M == "M1":
        return "IV"
    if N == "N3":
        return "IIIC"
    if T == "T4":
        return "IIIB"
    if T == "Tis":
        return "0"
    if T == "T3" and N in ("N1", "N2"):
        return "IIIA"
    if T in ("T0", "T1", "T2") and N == "N2":
        return "IIIA"
    if T == "T3" and N == "N0":
        return "IIB"
    if T == "T2" and N == "N1":
        return "IIB"
    if (T == "T2" and N == "N0") or (T in ("T0", "T1") and N == "N1"):
        return "IIA"
    if T in ("T0", "T1") and N == "N1mi":
        return "IB"
    if T == "T1" and N == "N0":
        return "IA"
    return "IIA"  # T2 N1mi etc. -> closest conservative group


def synthetic_stage_data(n=6000, seed=SEED) -> pd.DataFrame:
    """DEMO ONLY: synthetic clinical records. Replace with SEER/METABRIC/TCGA."""
    rng = np.random.default_rng(seed)
    size = np.clip(rng.lognormal(3.1, 0.7, n), 0, 120)
    size[rng.random(n) < 0.05] = 0                       # in-situ
    nodes = np.where(rng.random(n) < 0.55, 0,
                     np.clip(rng.poisson(1.5 + size / 25), 0, 25))
    chest = rng.random(n) < 0.03
    mets = rng.random(n) < (0.02 + 0.05 * (nodes > 3) + 0.04 * (size > 50))
    df = pd.DataFrame({
        "tumor_size_mm": size.round(1),
        "positive_nodes": nodes,
        "chest_wall_or_skin": chest.astype(int),
        "distant_mets": mets.astype(int),
        "age": rng.integers(25, 85, n),
        "grade": rng.choice([1, 2, 3], n, p=[.2, .5, .3]),
        "er_positive": rng.random(n) < 0.72,
        "pr_positive": rng.random(n) < 0.6,
        "her2_positive": rng.random(n) < 0.2,
        "ki67_pct": np.clip(rng.normal(25, 15, n), 1, 90).round(0),
    })
    df[["er_positive", "pr_positive", "her2_positive"]] = \
        df[["er_positive", "pr_positive", "her2_positive"]].astype(int)
    df["stage"] = [
        anatomic_stage(t_category(s, bool(c)), n_category(int(k)), "M1" if m else "M0")
        for s, k, c, m in zip(df.tumor_size_mm, df.positive_nodes,
                              df.chest_wall_or_skin, df.distant_mets)
    ]
    return df


STAGE_FEATURES = ["tumor_size_mm", "positive_nodes", "chest_wall_or_skin", "distant_mets",
                  "age", "grade", "er_positive", "pr_positive", "her2_positive", "ki67_pct"]


def train_staging(csv_path: str | None = None):
    if csv_path:
        df = pd.read_csv(csv_path)
        missing = set(STAGE_FEATURES + ["stage"]) - set(df.columns)
        assert not missing, f"CSV is missing columns: {missing}"
        source = f"real data: {csv_path}"
    else:
        df = synthetic_stage_data()
        source = "SYNTHETIC demo data (labels derived from AJCC rules)"
    X = df[STAGE_FEATURES]
    # plain Python/numpy strings (avoids pandas string-dtype issues with class_weight)
    y = pd.Series(np.asarray(["Stage " + str(s) for s in df["stage"]], dtype=object),
                  index=df.index)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y,
                                              random_state=SEED)
    model = RandomForestClassifier(n_estimators=500, class_weight="balanced",
                                   random_state=SEED, n_jobs=-1)
    model.fit(X_tr, y_tr)
    pred = model.predict(X_te)
    print(f"\n=== STAGING MODEL ({source}) ===")
    print("accuracy:", round(accuracy_score(y_te, pred), 4),
          "| macro-F1:", round(f1_score(y_te, pred, average="macro"), 4))
    labels = [f"Stage {s}" for s in STAGE_ORDER if f"Stage {s}" in set(y)]
    print(pd.DataFrame(confusion_matrix(y_te, pred, labels=labels),
                       index=[f"true {l}" for l in labels],
                       columns=[f"pred {l}" for l in labels]))
    print(pd.Series(model.feature_importances_, index=STAGE_FEATURES)
          .sort_values(ascending=False).round(3).to_string())
    joblib.dump({"model": model, "features": STAGE_FEATURES}, MODEL_DIR / "staging.joblib")


def predict_stage(rec: dict):
    """rec: dict with STAGE_FEATURES keys. Returns rule-based + ML stage."""
    T = t_category(rec["tumor_size_mm"], bool(rec["chest_wall_or_skin"]))
    N = n_category(int(rec["positive_nodes"]))
    M = "M1" if rec["distant_mets"] else "M0"
    out = {"TNM": f"{T} {N} {M}", "rule_based_stage": anatomic_stage(T, N, M)}
    path = MODEL_DIR / "staging.joblib"
    if path.exists():
        b = joblib.load(path)
        row = pd.DataFrame([rec])[b["features"]]
        proba = b["model"].predict_proba(row)[0]
        order = np.argsort(proba)[::-1][:3]
        out["ml_stage"] = b["model"].classes_[order[0]]
        out["ml_top3"] = {b["model"].classes_[i]: round(float(proba[i]), 3) for i in order}
    return out


# --------------------------------------------------------------------------
# END-TO-END PIPELINE
# --------------------------------------------------------------------------
def full_pipeline(wdbc_features: dict, clinical: dict):
    diag = predict_diagnosis(wdbc_features)
    result = {"diagnosis": diag}
    if diag["label"] == "Malignant":
        result["staging"] = predict_stage(clinical)
    else:
        result["staging"] = "Not applicable (predicted benign)"
    result["disclaimer"] = "Research prototype; confirm with biopsy & oncologist."
    return result


def demo():
    data = load_breast_cancer(as_frame=True)
    malignant_row = data.data[data.target == 0].iloc[0].to_dict()
    clinical = dict(tumor_size_mm=34, positive_nodes=2, chest_wall_or_skin=0,
                    distant_mets=0, age=52, grade=2, er_positive=1, pr_positive=1,
                    her2_positive=0, ki67_pct=22)
    print(json.dumps(full_pipeline(malignant_row, clinical), indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "demo"])
    ap.add_argument("--stage-csv", default=None)
    a = ap.parse_args()
    if a.cmd == "train":
        train_diagnosis()
        train_staging(a.stage_csv)
    else:
        demo()
