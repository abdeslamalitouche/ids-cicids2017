# Rapport de Projet : IDS Multi-Classes sur CIC-IDS2017

## 1. Contexte et problematique
- Objectif : concevoir et evaluer un systeme de detection d'intrusions reseau (IDS) multi-classes distinguant le trafic normal (BENIGN) de plusieurs familles d'attaques.
- Limite de l'accuracy globale en contexte desequilibre : un modele peut obtenir un score eleve en favorisant la classe majoritaire tout en ignorant des attaques rares ou critiques. Utilisation du F1-macro, de la precision, du rappel, du taux de faux positifs sur BENIGN (FPR) et du temps d'inference.

## 2. Jeu de donnees CIC-IDS2017 et exploration
- Source : 8 fichiers CSV journaliers CIC-IDS2017 dans data/raw/ (exclus de Git via .gitignore), soit 2 830 743 lignes et 79 colonnes.
- Nettoyage : traitement des valeurs infinies (inf/-inf) et manquantes (NaN) (2 867 lignes retirees) puis suppression des doublons exacts (307 078 lignes retirees).
- Regroupement en 7 familles : BENIGN, DoS, DDoS, PortScan, BruteForce, WebAttack, OtherAttack.
- Echantillon stratifie reproductible : 30 179 lignes dans data/sample/sample_cicids.csv (random_state=42), dont 6 036 lignes en test (80/20).

## 3. Methodologie et prevention de la fuite de donnees
- Separation Train / Test (80% / 20%, stratifiee) effectuee AVANT tout ajustement de StandardScaler et de SelectFromModel.
- Selection de 25 variables pertinentes via SelectFromModel (RandomForest) uniquement sur les donnees d'entrainement.
- Validation croisee stratifiee (StratifiedKFold) sur l'ensemble d'entrainement.

## 4. Resultats experimentaux et matrices de confusion
- LogisticRegression : CV F1-macro = 0,4782 (+/- 0,0049), F1-macro test = 0,4879, F1-weighted = 0,7831, FPR BENIGN = 34,11 %, inference 1,2 ms (6 036 flux).
- RandomForest : CV F1-macro = 0,9374 (+/- 0,0026), F1-macro test = 0,9534, F1-weighted = 0,9957, FPR BENIGN = 0,30 %, inference 41,5 ms (6 036 flux).
- XGBoost : CV F1-macro = 0,9524 (+/- 0,0039), F1-macro test = 0,9634, F1-weighted = 0,9964, FPR BENIGN = 0,24 %, inference 37,0 ms (6 036 flux).
- Analyse fine : tres forte separation sur DDoS, PortScan et DoS ; ambiguite plus marquee sur WebAttack (precision 0,6765 pour RandomForest et 0,7500 pour XGBoost) en raison de la proximite statistique de flux web avec le trafic BENIGN et du faible support (24 flux en test).

## 5. Analyse critique et limites en conditions reelles
### 5.1 Compromis entre detection, faux positifs et charge operationnelle (SOC)
- Sur 6 036 flux de test (4 987 BENIGN), LogisticRegression atteint un rappel macro de 0,8474 mais produit 1 701 faux positifs sur BENIGN (FPR = 34,11 %), ce qui provoquerait une fatigue des alertes inexploitable dans un SOC.
- XGBoost (FPR = 0,24 %, 12 faux positifs) et RandomForest (FPR = 0,30 %, 15 faux positifs) limitent nettement les fausses alarmes, mais meme un faible pourcentage reste a surveiller a grande echelle sur un reseau a fort debit.

### 5.2 Cas particulier de la famille WebAttack et des classes minoritaires
- Sur WebAttack (support de 24 flux), le rappel est eleve (0,9583 en RandomForest, 0,8750 en XGBoost), mais la precision est plus faible (0,6765 et 0,7500) en raison de flux BENIGN classes en WebAttack (11 en RandomForest, 7 en XGBoost).
- Les statistiques de flux seules distinguent moins bien certaines attaques applicatives web du trafic normal, d'autant que certaines sous-attaques restent peu representees.

### 5.3 Biais du jeu de donnees, concept drift et latence globale
- CIC-IDS2017 repose sur des scenarios de laboratoire de 2017 et contenait des valeurs manquantes/infinies (2 867 lignes) ainsi que de nombreux doublons (307 078 lignes).
- L'evolution des protocoles, du chiffrement et des techniques d'attaque (concept drift) impose une surveillance continue et un re-entrainement regulier.
- Si l'inference pure est rapide (1,2 ms a 41,5 ms sur 6 036 flux), la latence reelle inclut l'extraction des flux reseau et le calcul des variables en amont.

## 6. Conclusion et perspectives
- XGBoost offre le meilleur compromis global (F1-macro = 0,9634, FPR = 0,24 %) sur l'echantillon etudie.
- Perspectives : passer a une validation croisee a 5 plis, etudier l'ajustement des seuils de decision sur WebAttack et tester sur un trafic reseau plus recent.

### 5.4 Proposition d'architecture de deploiement dans un reseau reel
- Capture passive (port SPAN / TAP) sur les points cles du reseau afin de ne pas impacter le trafic nominal ni creer de point de defaillance unique.
- Extraction des statistiques de flux bidirectionnels et conservation des 25 variables selectionnees par SelectFromModel.
- Pipeline d'inference fige : application du StandardScaler ajuste sur l'entrainement puis scoring multi-classes par le modele XGBoost retenu (37,0 ms pour 6 036 flux de test).
- Integration vers un SIEM / SOC avec metadonnees de flux et filtrage/correlation des alertes (notamment sur WebAttack) pour eviter la surcharge des analystes.
- Boucle de maintenance : suivi du FPR et du concept drift, collecte des retours analystes et re-entrainement periodique valide hors ligne.
