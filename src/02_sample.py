import sys
from pathlib import Path


import numpy as np
import pandas as pd

csv_files = sorted(Path("data/raw").glob("*.csv"))
if not csv_files:
    raise FileNotFoundError("Aucun fichier .csv dans data/raw/")

dfs = []
for f in csv_files:
    print(f"Chargement : {f.name}")
    temp = pd.read_csv(f, low_memory=False)
    temp.columns = temp.columns.str.strip()
    dfs.append(temp)

df = pd.concat(dfs, ignore_index=True)
df.columns = df.columns.str.strip()
print(f"\nTotal brut : {len(df)} lignes, {df.shape[1]} colonnes")

# Nettoyage inf / NaN / doublons
df.replace([np.inf, -np.inf], np.nan, inplace=True)
before_na = len(df)
df.dropna(inplace=True)
print(f"Lignes supprimées (NaN/inf) : {before_na - len(df)}")

before_dup = len(df)
df.drop_duplicates(inplace=True)
print(f"Doublons supprimés : {before_dup - len(df)}")

print("\n=== DISTRIBUTION DES CLASSES APRÈS NETTOYAGE ===")
vc = df["Label"].value_counts()
pct = df["Label"].value_counts(normalize=True) * 100
print(pd.DataFrame({"count": vc, "pourcentage (%)": pct.round(3)}))

# Échantillon stratifié (30 000 lignes max, en garantissant au moins 50 exemples par classe si disponible)
target_n = min(30000, len(df))
parts = []
for label, grp in df.groupby("Label"):
    n_take = max(min(len(grp), 50), int(round(target_n * len(grp) / len(df))))
    n_take = min(n_take, len(grp))
    parts.append(grp.sample(n=n_take, random_state=42))

sample_df = pd.concat(parts, ignore_index=True).sample(frac=1.0, random_state=42)
out_path = Path("data/sample/sample_cicids.csv")
out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.parent.mkdir(parents=True, exist_ok=True)
sample_df.to_csv(out_path, index=False)

print(f"\nÉchantillon sauvegardé dans {out_path} : {len(sample_df)} lignes")
print(sample_df["Label"].value_counts())
