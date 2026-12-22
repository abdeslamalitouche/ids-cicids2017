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


sample_path = Path("data/sample/sample_cicids.csv")
if not sample_path.exists():
    raise FileNotFoundError("Lancez d'abord src/02_sample.py pour créer data/sample/sample_cicids.csv")

df = pd.read_csv(sample_path, low_memory=False)
df.columns = df.columns.str.strip()
df = df.replace([np.inf, -np.inf], np.nan).dropna().drop_duplicates()

df["Family"] = df["Label"].apply(map_family)
print("=== RÉPARTITION PAR FAMILLE ===")
print(df["Family"].value_counts(), "\n")

# Garder uniquement les colonnes numériques comme features
drop_cols = {"Label", "Family"}
feature_cols = [c for c in df.columns if c not in drop_cols and pd.api.types.is_numeric_dtype(df[c])]

X = df[feature_cols].copy()
# Supprimer colonnes constantes
nunique = X.nunique()
X = X[nunique[nunique > 1].index]

le = LabelEncoder()
y = le.fit_transform(df["Family"])
class_names = le.classes_

# 1. Split Train / Test AVANT tout fit (pas de fuite de données)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 2. Normalisation uniquement fit sur X_train
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 3. Sélection de variables fit sur X_train_scaled uniquement
selector_rf = RandomForestClassifier(
    n_estimators=80, max_depth=14, n_jobs=-1, random_state=42, class_weight="balanced_subsample"
)
selector = SelectFromModel(selector_rf, max_features=25, threshold=-np.inf)
selector.fit(X_train_scaled, y_train)

X_train_sel = selector.transform(X_train_scaled)
X_test_sel = selector.transform(X_test_scaled)
selected_features = X.columns[selector.get_support()].tolist()
print(f"Variables sélectionnées ({len(selected_features)}) : {selected_features[:8]} ...\n")

# 4. Définition des 3 modèles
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

    # Taux de faux positifs (FPR) global : trafic BENIGN prédit comme attaque
    cm = confusion_matrix(y_test, y_pred, labels=np.arange(len(class_names)))
    benign_total = cm[benign_idx].sum()
    benign_fp = benign_total - cm[benign_idx, benign_idx]
    fpr_benign = (benign_fp / benign_total * 100) if benign_total > 0 else 0.0

    print(f"=== {name} ===")
    print(f"CV F1-macro (3-fold) : {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
    print(f"Temps entraînement   : {train_time:.2f}s | Temps inférence (test {len(y_test)} flux) : {inf_time*1000:.1f} ms")
    print(f"Précision (macro)    : {prec_macro:.4f} | Rappel (macro) : {rec_macro:.4f}")
    print(f"F1 (macro)           : {f1_macro:.4f} | F1 (weighted)  : {f1_weighted:.4f}")
    print(f"FPR sur BENIGN       : {fpr_benign:.2f}%\n")

    if name == "RandomForest":
        print("--- Rapport détaillé par classe (RandomForest) ---")
        print(classification_report(y_test, y_pred, target_names=class_names, digits=4, zero_division=0))
