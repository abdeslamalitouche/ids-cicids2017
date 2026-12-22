import sys
import time
from pathlib import Path

sys.path.insert(0, "E:/py_packages")

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectFromModel
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from xgboost import XGBClassifier


def map_family(label: str) -> str:
    s = str(label)
    if s == "BENIGN":
        return "BENIGN"
    if s == "DDoS":
        return "DDoS"
    if s.startswith("DoS "):
        return "DoS"
    if s == "PortScan":
        return "PortScan"
    if s in ("FTP-Patator", "SSH-Patator"):
        return "BruteForce"
    if "Web Attack" in s or "Web" in s:
        return "WebAttack"
    return "OtherAttack"


reports_dir = Path("reports")
reports_dir.mkdir(parents=True, exist_ok=True)

sample_path = Path("data/sample/sample_cicids.csv")
df = pd.read_csv(sample_path, low_memory=False)
df.columns = df.columns.str.strip()
df = df.replace([np.inf, -np.inf], np.nan).dropna().drop_duplicates()
df["Family"] = df["Label"].apply(map_family)

drop_cols = {"Label", "Family"}
feature_cols = [c for c in df.columns if c not in drop_cols and pd.api.types.is_numeric_dtype(df[c])]
X = df[feature_cols].copy()
nunique = X.nunique()
X = X[nunique[nunique > 1].index]

le = LabelEncoder()
y = le.fit_transform(df["Family"])
class_names = le.classes_

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

selector_rf = RandomForestClassifier(
    n_estimators=80, max_depth=14, n_jobs=-1, random_state=42, class_weight="balanced_subsample"
)
selector = SelectFromModel(selector_rf, max_features=25, threshold=-np.inf)
selector.fit(X_train_scaled, y_train)

X_train_sel = selector.transform(X_train_scaled)
X_test_sel = selector.transform(X_test_scaled)
selected_cols = X.columns[selector.get_support()]

# Sauvegarder l'importance des variables sélectionnées
selector.estimator_.fit(X_train_sel, y_train)
imp_df = pd.DataFrame({
    "feature": selected_cols,
    "importance": selector.estimator_.feature_importances_,
}).sort_values("importance", ascending=False)
imp_df.to_csv(reports_dir / "top_features.csv", index=False)

models = {
    "LogisticRegression": LogisticRegression(max_iter=500, class_weight="balanced", random_state=42),
    "RandomForest": RandomForestClassifier(
        n_estimators=120, max_depth=18, n_jobs=-1, class_weight="balanced_subsample", random_state=42
    ),
    "XGBoost": XGBClassifier(
        n_estimators=150,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="mlogloss",
        n_jobs=-1,
        random_state=42,
    ),
}

cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
benign_idx = list(class_names).index("BENIGN") if "BENIGN" in class_names else 0

rows = []
cm_lines = [f"Classes ({len(class_names)}): {list(class_names)}\n"]

for name, model in models.items():
    cv_scores = cross_val_score(model, X_train_sel, y_train, cv=cv, scoring="f1_macro", n_jobs=-1)

    t0 = time.perf_counter()
    model.fit(X_train_sel, y_train)
    train_time = time.perf_counter() - t0

    t1 = time.perf_counter()
    y_pred = model.predict(X_test_sel)
    inf_time = time.perf_counter() - t1

    prec_macro = precision_score(y_test, y_pred, average="macro", zero_division=0)
    rec_macro = recall_score(y_test, y_pred, average="macro", zero_division=0)
    f1_macro = f1_score(y_test, y_pred, average="macro", zero_division=0)
    f1_weighted = f1_score(y_test, y_pred, average="weighted", zero_division=0)

    cm = confusion_matrix(y_test, y_pred, labels=np.arange(len(class_names)))
    benign_total = cm[benign_idx].sum()
    benign_fp = benign_total - cm[benign_idx, benign_idx]
    fpr_benign = (benign_fp / benign_total * 100) if benign_total > 0 else 0.0

    rows.append({
        "model": name,
        "cv_f1_macro_mean": round(float(cv_scores.mean()), 4),
        "cv_f1_macro_std": round(float(cv_scores.std()), 4),
        "train_time_s": round(train_time, 2),
        "infer_time_ms_6036": round(inf_time * 1000, 1),
        "precision_macro": round(float(prec_macro), 4),
        "recall_macro": round(float(rec_macro), 4),
        "f1_macro": round(float(f1_macro), 4),
        "f1_weighted": round(float(f1_weighted), 4),
        "fpr_benign_pct": round(float(fpr_benign), 2),
    })

    cm_lines.append(f"=== {name} ===")
    cm_lines.append(pd.DataFrame(cm, index=class_names, columns=class_names).to_string())
    cm_lines.append("\n" + classification_report(y_test, y_pred, target_names=class_names, digits=4, zero_division=0))
    cm_lines.append("-" * 60 + "\n")

pd.DataFrame(rows).to_csv(reports_dir / "metrics_summary.csv", index=False)
(reports_dir / "confusion_matrices.txt").write_text("\n".join(cm_lines), encoding="utf-8")
print("Export terminé dans le dossier reports/ !")
