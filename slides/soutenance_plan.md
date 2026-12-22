# Plan de soutenance - IDS Multi-Classes sur CIC-IDS2017

## Informations generales
- Module : Machine Learning pour la securite des reseaux
- Niveau : Master 1 ASR
- Auteurs : Abdeslam Alitouche et Said Tadjine
- Encadrant : Dr. Cherifi
- Annee : 2026

## Plan des 9 diapositives
1. Cadrage et problematique : IDS multi-classes sur CIC-IDS2017 et limites de l'accuracy en contexte desequilibre.
2. Exploration et nettoyage : 8 CSV (2 830 743 flux), suppression de 2 867 lignes (NaN/inf) et 307 078 doublons (~10,8 %), BENIGN a 83,11 % apres nettoyage.
3. Echantillon stratifie en 7 familles : 30 179 flux (random_state=42) repartis entre BENIGN, DoS, DDoS, PortScan, BruteForce, WebAttack et OtherAttack.
4. Pipeline anti-fuite de donnees : split 80/20 stratifie avant StandardScaler et SelectFromModel (25 variables), validation croisee stratifiee.
5. Comparaison des modeles (6 036 flux test) : LogisticRegression (F1-macro 0,4879, FPR 34,11 %), RandomForest (F1-macro 0,9534, FPR 0,30 %), XGBoost (F1-macro 0,9634, FPR 0,24 %).
6. Faux positifs sur BENIGN : 0,24 % (12/4 987) pour XGBoost contre 34,11 % (1 701/4 987) pour LogisticRegression.
7. Matrices de confusion et cas WebAttack : tres forte separation sur DDoS, PortScan et DoS ; vigilance sur WebAttack (support 24).
8. Limites en conditions reelles (SOC) : charge SOC / fatigue des alertes, concept drift post-2017 et latence.
9. Conclusion et perspectives : XGBoost retenu (0,9634 F1-macro) ; validation 5 plis, seuils WebAttack et test sur trafic recent.
