"""Évaluation : PR-AUC, CV sans fuite (Pipeline), test sans Destination Port.
Lancer depuis la racine du projet : python src/05_evaluation.py"""
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectFromModel
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler, label_binarize
from xgboost import XGBClassifier


def map_family(label):
    s = str(label)
    if s in ("BENIGN", "DDoS", "PortScan"):
        return s
    if s.startswith("DoS "):
        return "DoS"
    if s in ("FTP-Patator", "SSH-Patator"):
        return "BruteForce"
    if "Web" in s:
        return "WebAttack"
    return "OtherAttack"


def make_models():
    return {
        "LogisticRegression": LogisticRegression(max_iter=500, class_weight="balanced", random_state=42),
        "RandomForest": RandomForestClassifier(n_estimators=120, max_depth=18, n_jobs=-1,
                                               class_weight="balanced_subsample", random_state=42),
        "XGBoost": XGBClassifier(n_estimators=150, max_depth=6, learning_rate=0.1, subsample=0.8,
                                 colsample_bytree=0.8, eval_metric="mlogloss", n_jobs=-1, random_state=42),
    }


def make_pipeline(model):
    selector = SelectFromModel(
        RandomForestClassifier(n_estimators=80, max_depth=14, n_jobs=-1, random_state=42,
                               class_weight="balanced_subsample"),
        max_features=25, threshold=-np.inf)
    return Pipeline([("scaler", StandardScaler()), ("select", selector), ("model", model)])


Path("reports").mkdir(exist_ok=True)
store = {}

df = pd.read_csv("data/sample/sample_cicids.csv", low_memory=False)
df.columns = df.columns.str.strip()
df = df.replace([np.inf, -np.inf], np.nan).dropna().drop_duplicates()
df["Family"] = df["Label"].apply(map_family)

X = df.drop(columns=["Label", "Family"]).select_dtypes(include=[np.number])
X = X.loc[:, X.nunique() > 1]
le = LabelEncoder()
y = le.fit_transform(df["Family"])
names = list(le.classes_)
classes = np.arange(len(names))
benign = names.index("BENIGN")
cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

variants = {"avec_port": X, "sans_port": X.drop(columns=["Destination Port"], errors="ignore")}
rows, per_class = [], []

for variant, data in variants.items():
    X_train, X_test, y_train, y_test = train_test_split(data, y, test_size=0.2, random_state=42, stratify=y)
    y_bin = label_binarize(y_test, classes=classes)
    for name, model in make_models().items():
        print(f"{variant} / {name} ...", flush=True)
        pipe = make_pipeline(model)
        scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1_macro")
        pipe.fit(X_train, y_train)
        t0 = time.perf_counter()
        y_pred = pipe.predict(X_test)
        infer_ms = (time.perf_counter() - t0) * 1000
        proba = pipe.predict_proba(X_test)
        ap = [average_precision_score(y_bin[:, i], proba[:, i]) for i in classes]
        cm = confusion_matrix(y_test, y_pred, labels=classes)
        fpr = (cm[benign].sum() - cm[benign, benign]) / cm[benign].sum() * 100

        rows.append({
            "variante": variant, "modele": name,
            "cv_f1_macro": round(scores.mean(), 4), "cv_std": round(scores.std(), 4),
            "precision_macro": round(precision_score(y_test, y_pred, average="macro", zero_division=0), 4),
            "rappel_macro": round(recall_score(y_test, y_pred, average="macro", zero_division=0), 4),
            "f1_macro": round(f1_score(y_test, y_pred, average="macro", zero_division=0), 4),
            "pr_auc_macro": round(float(np.mean(ap)), 4),
            "fpr_benign_pct": round(float(fpr), 2),
            "inference_ms": round(infer_ms, 1),
        })
        per_class += [{"variante": variant, "modele": name, "classe": c, "pr_auc": round(float(a), 4)}
                      for c, a in zip(names, ap)]

        store[f"{variant}|{name}"] = np.column_stack([y_test, y_pred, proba])

results = pd.DataFrame(rows)
results.to_csv("reports/complements.csv", index=False)
pd.DataFrame(per_class).to_csv("reports/pr_auc_par_classe.csv", index=False)
np.savez("reports/predictions.npz", names=np.array(names), y=y, **store)
print(results.to_string(index=False))
