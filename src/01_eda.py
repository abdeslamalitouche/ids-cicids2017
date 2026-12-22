import sys
from pathlib import Path

sys.path.insert(0, "E:/py_packages")

import numpy as np
import pandas as pd

csv_files = list(Path("data/raw").glob("*.csv"))
if not csv_files:
    raise FileNotFoundError("Aucun fichier .csv trouvé dans data/raw/. Placez-le dans E:\\ids-cicids2017\\data\\raw\\")

csv_path = csv_files[0]
print(f"Fichier analysé : {csv_path.name}\n")

df = pd.read_csv(csv_path, low_memory=False)
df.columns = df.columns.str.strip()

print("=== DIMENSIONS ===")
print(f"Lignes : {df.shape[0]} | Colonnes : {df.shape[1]}\n")

print("=== VALEURS MANQUANTES (NaN) ===")
nan_counts = df.isna().sum()
nan_counts = nan_counts[nan_counts > 0]
print(nan_counts if not nan_counts.empty else "Aucune valeur NaN.")
print()

print("=== VALEURS INFINIES (inf / -inf) ===")
num_cols = df.select_dtypes(include=[np.number]).columns
inf_counts = np.isinf(df[num_cols]).sum()
inf_counts = inf_counts[inf_counts > 0]
print(inf_counts if not inf_counts.empty else "Aucune valeur infinie.")
print()

print("=== DOUBLONS ===")
print(f"Nombre de lignes dupliquées exactes : {df.duplicated().sum()}\n")

print("=== DISTRIBUTION DES CLASSES (Label) ===")
if "Label" in df.columns:
    vc = df["Label"].value_counts()
    pct = df["Label"].value_counts(normalize=True) * 100
    print(pd.DataFrame({"count": vc, "pourcentage (%)": pct.round(2)}))
else:
    print("Colonne 'Label' introuvable. Colonnes :", df.columns[-5:].tolist())
