"""
Compare Logistic Regression, KNN, SVM, Random Forest and the Voting Ensemble on WDBC.
Run:  python compare_models.py
Outputs: metrics table (console + model_comparison.csv), confusion_matrices.png,
         models/best_model.joblib (best model by malignant F1, ties broken by recall)
Malignant is treated as the POSITIVE class, so recall = how many cancers are caught.
"""
import warnings
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")
SEED = 42
data = load_breast_cancer(as_frame=True)
X, target = data.data, data.target                    # sklearn: 0 = malignant, 1 = benign
# SAME split as bc_system.py (split on the original labels), then flip so malignant = 1
X_tr, X_te, t_tr, t_te = train_test_split(X, target, test_size=0.2, stratify=target,
                                          random_state=SEED)
y_tr, y_te = (t_tr == 0).astype(int), (t_te == 0).astype(int)   # 1 = malignant

lr  = LogisticRegression(max_iter=5000)
svm = SVC(kernel="rbf", C=5, probability=True, random_state=SEED)
rf  = RandomForestClassifier(n_estimators=400, random_state=SEED)
models = {
    "Logistic Regression": lr,
    "KNN (k=5)": KNeighborsClassifier(n_neighbors=5),
    "SVM (RBF)": svm,
    "Random Forest": rf,
    "Voting Ensemble": VotingClassifier(
        [("lr", lr), ("svm", svm), ("rf", rf),
         ("gb", GradientBoostingClassifier(random_state=SEED))], voting="soft"),
}

cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
rows, fitted, cms = [], {}, {}
for name, clf in models.items():
    pipe = Pipeline([("scale", StandardScaler()), ("clf", clf)])   # scaler fitted on train only
    cv_acc = cross_val_score(pipe, X_tr, y_tr, cv=cv, scoring="accuracy").mean()
    pipe.fit(X_tr, y_tr)
    pred, proba = pipe.predict(X_te), pipe.predict_proba(X_te)[:, 1]
    cms[name], fitted[name] = confusion_matrix(y_te, pred), pipe
    rows.append({"Model": name,
                 "CV Accuracy": cv_acc,
                 "Accuracy": accuracy_score(y_te, pred),
                 "Precision": precision_score(y_te, pred),
                 "Recall": recall_score(y_te, pred),
                 "F1-score": f1_score(y_te, pred),
                 "ROC-AUC": roc_auc_score(y_te, proba)})

table = pd.DataFrame(rows).set_index("Model").round(4)
print("\nMODEL COMPARISON (test set = %d samples, malignant = positive class)\n" % len(y_te))
print(table.to_string())
table.to_csv("model_comparison.csv")

print("\nCONFUSION MATRICES  (rows = actual, columns = predicted)")
for name, cm in cms.items():
    tn, fp, fn, tp = cm.ravel()
    print(f"\n{name}\n            Pred Benign  Pred Malignant\n"
          f"Actual Benign     {tn:5d}        {fp:5d}\nActual Malignant  {fn:5d}        {tp:5d}"
          f"   <- {fn} cancer(s) missed")

best = table.sort_values(["F1-score", "Recall"], ascending=False).index[0]
print(f"\nBEST MODEL: {best}  (highest F1, ties broken by recall)")
joblib.dump(fitted[best], "models/best_model.joblib") if __import__("os").path.isdir("models") \
    else (__import__("os").makedirs("models"), joblib.dump(fitted[best], "models/best_model.joblib"))

fig, axes = plt.subplots(1, 5, figsize=(20, 4))
for ax, (name, cm) in zip(axes, cms.items()):
    ConfusionMatrixDisplay(cm, display_labels=["Benign", "Malignant"]).plot(
        ax=ax, cmap="RdPu", colorbar=False)
    ax.set_title(name, fontsize=10)
plt.tight_layout()
plt.savefig("confusion_matrices.png", dpi=150)
print("Saved: model_comparison.csv, confusion_matrices.png, models/best_model.joblib")
