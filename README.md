# A-W — Contributions IA · Équipe Audacity

> Composants IA développés dans le cadre du **Hackathon RamadanIA 2026**  
> Région : Fès-Meknès · EIDIA — Université Euromed de Fès  
> Projet global : **Alwarid + WassIA (Wassiya)** — Plateforme d'IA pour la Santé

---

## Structure du repo

```
A-W/
├── Alwarid-epidemic_detection/   # Détection d'épidémies — composant Alwarid
└── Wassia-ANCHOR/        # Scoring cognitif Alzheimer — composant WassIA
```


## Modules

### 🔴 epidemic-detection · `Alwarid`

Système de détection d'anomalies épidémiologiques intégré à la plateforme hospitalière Alwarid.  
Détecte les signaux faibles d'épidémies à partir des données de consultations et d'admissions hospitalières.

→ Voir [`epidemic-detection/README.md`](./epidemic-detection/README.md)

---

### 🧠 anchor-cogtab · `WassIA`

Pipeline de scoring du risque Alzheimer à partir de 32 variables cliniques et comportementales.  
Retourne une probabilité de risque (0–1), un niveau d'alerte lisible, et les facteurs contributifs expliqués via SHAP.

| Métrique | Valeur |
|---|---|
| Accuracy | 94.65% |
| Recall (classe diagnostiquée) | 90% |
| AUC-ROC | **0.947** |
| Modèle | XGBoost (sklearn Pipeline) |
| Dataset | 2 149 patients (Kaggle) |

→ Voir [`anchor-cogtab/README.md`](./anchor-cogtab/README.md)

---

## Contexte projet

**Alwarid** (Al-Warid — « la veine ») est un copilote médical pour hôpitaux publics marocains.  
**WassIA** (Wassiya + IA) est un gardien de mémoire IA pour le suivi cognitif des patients à risque d'Alzheimer.

Les deux plateformes partagent une philosophie commune :
- IA **explicable** — le médecin comprend *pourquoi*, pas juste *quoi*
- **Aide à la décision**, jamais de diagnostic autonome
- Support multilingue : français, arabe, darija
- Souveraineté des données — stratégie de migration vers hébergement 100% marocain

*Hackathon RamadanIA 2026 · Mai 2026*
