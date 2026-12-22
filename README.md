# IDS Multi-Classes sur CIC-IDS2017

Projet académique de détection d'intrusions réseau (IDS) multi-classes basé sur le jeu de données **CIC-IDS2017**.

## Structure du projet
- data/raw/ : 8 fichiers CSV bruts de CIC-IDS2017 (ignorés par Git via .gitignore).
- data/sample/sample_cicids.csv : échantillon stratifié nettoyé de 30 179 flux (random_state=42).
- src/01_eda.py : exploration initiale (dimensions, NaN, inf, doublons, distribution des classes).
- src/02_sample.py : nettoyage global, affichage des classes et création de l'échantillon stratifié.
- src/03_train_eval.py : regroupement en 7 familles, séparation Train/Test (80/20) avant prétraitement, sélection de variables, validation croisée stratifiée et évaluation de LogisticRegression, RandomForest et XGBoost.
- src/04_export_results.py : export des métriques, matrices de confusion et variables importantes dans reports/.
- reports/ : tableaux de métriques, matrices de confusion et rapport.
- slides/ : support de soutenance.

## Exécution (Windows / PowerShell)
Les paquets Python sont installés dans E:\py_packages :
1. cd "E:\ids-cicids2017"
2. python src\01_eda.py
3. python src\02_sample.py
4. python src\03_train_eval.py
5. python src\04_export_results.py

## Points méthodologiques clés
- Prévention de la fuite de données : la séparation Train/Test (stratify=y) est effectuée avant StandardScaler et SelectFromModel.
- Évaluation adaptée au déséquilibre : suivi du F1-macro, du rappel, de la précision, du taux de faux positifs sur BENIGN (FPR) et du temps d'inférence.
