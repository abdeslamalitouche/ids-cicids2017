# IDS multi-classes sur CIC-IDS2017

Module ML pour la sécurité des réseaux, Université de Béjaïa.
Binôme : TADJINE Said, ALITOUCHE Abdeslam.

## Données
Télécharger les 8 CSV « MachineLearningCVE » de CIC-IDS2017 dans `data/raw/`.
Source : https://www.unb.ca/cic/datasets/ids-2017.html

## Exécution
    pip install -r requirements.txt
    python src/01_eda.py
    python src/02_sample.py
    python src/03_train_eval.py
    python src/04_export_results.py
    python src/05_evaluation.py

## Scripts
- 01 : exploration
- 02 : nettoyage et échantillon
- 03, 04 : première évaluation et export
- 05 : résultats du rapport (PR-AUC, validation sans fuite, test sans port)

## Sources
- Sharafaldin et al., ICISSP 2018 (CIC-IDS2017)
- scikit-learn, XGBoost, pandas, NumPy
