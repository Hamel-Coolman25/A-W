# Anchor-CogTab

Cognitive risk scoring model for Alzheimer's early detection — built as part of the **WassIA** project.

Anchor-CogTab takes 32 clinical and behavioral variables for a patient and returns a risk probability, a risk level, and the top contributing factors. It powers the clinician portal inside WassIA.

> This is a proof of concept trained on a public Kaggle dataset. It is not a medical diagnostic tool.

---

## Files

| File | Description |
|---|---|
| `anchor_cogtab_model_documented.ipynb` | Same notebook with detailed markdown documentation for each section |
| `Anchor_CogTab_Technical_Report.md` | Standalone technical report — dataset, pipeline architecture, metrics, SHAP results, risk score format, and limitations |
| `models/anchor_cogtab_model.joblib` | Serialized sklearn Pipeline (preprocessor + XGBoost classifier) ready for inference |
| `models/anchor_cogtab_metadata.json` | Model metadata — training date, sklearn version, feature list, and final metrics |

---

## Quick Start

**Requirements**
```bash
pip install scikit-learn==1.6.1 xgboost joblib pandas numpy
```

**Run inference**
```python
import joblib
import json
from pathlib import Path

model = joblib.load("models/anchor_cogtab_model.joblib")
metadata = json.loads(Path("models/anchor_cogtab_metadata.json").read_text())

result = predict_anchor_cogtab(patient_dict)
# Returns: risk_probability, risk_level, top_factors, disclaimer
```

> `predict_anchor_cogtab()` is defined in the notebook. For standalone use, copy its definition from Section 9 of the notebook or use the FastAPI endpoint in Section 12.

---

## Model Performance

| Metric | Value |
|---|---|
| Accuracy | 94.65% |
| Recall (diagnosed) | 90% |
| AUC-ROC | 0.947 |

Trained on 2,149 patients · tested on 430 · XGBoost classifier.

---

## Notes

- The `.joblib` file was serialized with **sklearn 1.6.1**. Using a different version will raise a version warning. Pin your environment with `pip install scikit-learn==1.6.1` to avoid this.
- Dataset source: [Kaggle — rabieelkharoua/alzheimers-disease-dataset](https://www.kaggle.com/datasets/rabieelkharoua/alzheimers-disease-dataset/data)
