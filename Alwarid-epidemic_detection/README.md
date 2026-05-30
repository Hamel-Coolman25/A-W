# Alwarid — Module Détection d'Épidémies

Système de détection automatique de signaux épidémiques hospitaliers.
Le modèle observe les flux de patients et lève une alerte quand un comportement anormal émerge.
**Il ne décide jamais — il dit "vérifiez ça" et explique pourquoi.**

---

## Structure du projet

```
epidemic_detection/
├── detector.py
├── forecasting.py
├── lstm_autoencoder.py         ← archivé
├── data/
│   ├── data_generator.py
│   └── passages_patients.csv
├── models/
│   ├── isolation_forest.pkl
│   └── scaler.pkl
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_training.ipynb
│   ├── 03_evaluation.ipynb
│   └── 04_forecasting.ipynb
└── report.pdf
```

---

## Fichiers

### `data/data_generator.py`
Génère le dataset simulé `passages_patients.csv`.

Produit 3 000 passages normaux + 3 clusters épidémiques injectés (grippe, gastro-entérite, infection respiratoire). Chaque passage inclut un temps d'incubation réaliste et une apparition progressive des symptômes.

Calibré sur 3 sources réelles :
- **MIMIC-IV** — distribution horaire réelle (pic 14h–20h), services, codes ICD-10
- **Synthea Canadian** — distributions symptômes et progressions cliniques réalistes
- **WHO FluNet** — saisonnalité grippale région EMRO (Maroc)

```bash
python data/data_generator.py
```

---

### `detector.py`
Moteur principal de détection d'anomalies.

Encode les symptômes avec CamemBERT, construit 22 features par passage (temporelles, densité salle, similarité sémantique, spatiales), puis applique un Isolation Forest Extended. Un filtre post-traitement confirme uniquement les alertes ayant au moins 2 voisins IF+ dans la même salle sur 48h.

Métriques finales : **F1 = 0.54 — AUC = 0.95 — Spécificité = 96%**

---

### `forecasting.py`
Module de prévision ARIMA court terme.

Agrège les passages par semaine et par groupe symptomatique (grippe/IRA, gastro, respiratoire, total), ajuste un modèle ARIMA sur l'historique, et prédit S+1 et S+2 avec intervalles de confiance à 90%. Ne prédit jamais au-delà de 2 semaines.

```bash
python forecasting.py
```

---

### `lstm_autoencoder.py`
Archivé — non utilisé en production.

Première approche testée : LSTM autoencoder entraîné sur séquences normales. Abandonné — AUC de 0.60 (presque aléatoire) sur ce volume de données. Conservé pour référence.

---

### `data/passages_patients.csv`
Dataset simulé généré par `data/data_generator.py`.

3 145 passages — 3 000 normaux (95.4%) — 145 anomalies (4.6%) réparties sur 3 clusters. Période : 28 jours.

---

### `models/isolation_forest.pkl`
Modèle Isolation Forest entraîné, sauvegardé avec joblib.

300 arbres — contamination 0.046 — max_features 0.8 — bootstrap activé.

---

### `models/scaler.pkl`
Scaler StandardScaler ajusté sur les données d'entraînement. À appliquer sur les features avant tout appel au modèle.

---

### `notebooks/01_data_exploration.ipynb`
Exploration du dataset généré : distributions horaires, répartition par service, analyse des clusters injectés, visualisation des symptômes.

---

### `notebooks/02_training.ipynb`
Entraînement de l'Isolation Forest. Encode les symptômes, construit la matrice de features, ajuste et sauvegarde le modèle et le scaler.

---

### `notebooks/03_evaluation.ipynb`
Évaluation complète avec 5 améliorations successives :
1. Seuil optimal
2. Contamination calibrée
3. Features spatiales/temporelles
4. Extended IF (300 arbres, bootstrap)
5. Post-processing métier (filtre cluster 48h)

Produit les courbes ROC, PR, matrices de confusion et graphe de progression F1/AUC.

---

### `notebooks/04_forecasting.ipynb`
Démonstration du module ARIMA : agrégation hebdomadaire, ajustement des modèles, visualisation des prévisions S+1/S+2 avec intervalles de confiance.

```bash
pip install statsmodels  # requis
```

---

### `report.pdf`
Rapport technique complet avec journal de développement. Couvre la dataset, la pipeline IA, toutes les étapes de développement, les modèles testés et abandonnés, et la progression des métriques.

---

## Installation

```bash
pip install pandas numpy scikit-learn torch transformers \
            joblib statsmodels matplotlib seaborn jupyter
```

## Lancement rapide

```bash
# 1. Générer le dataset
python data/data_generator.py

# 2. Entraîner le modèle
jupyter notebook notebooks/02_training.ipynb

# 3. Évaluer
jupyter notebook notebooks/03_evaluation.ipynb

# 4. Prévisions ARIMA
jupyter notebook notebooks/04_forecasting.ipynb
```

---

## Règles absolues

- Le modèle ne mentionne **jamais** une maladie ou un diagnostic
- Il dit : *"Comportement anormal détecté dans Salle X — vérifiez"*
- L'explication est toujours fournie (pourquoi l'alerte a été déclenchée)
- Le médecin décide du niveau d'action
- Données patients anonymisées dans tous les logs
