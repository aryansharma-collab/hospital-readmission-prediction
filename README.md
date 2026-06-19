# 🏥 Hospital Readmission Prediction
### Predicting 30-day diabetes patient readmissions using Machine Learning

[![Python](https://img.shields.io/badge/Python-3.10-blue?logo=python)](https://python.org)
[![XGBoost](https://img.shields.io/badge/XGBoost-1.7-orange)](https://xgboost.readthedocs.io)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

---

## 📌 Problem Statement
Hospital readmissions within 30 days cost the US healthcare system
**~$26 billion annually**. This project builds a machine learning pipeline
to predict which diabetes patients are at high risk of readmission at the
point of discharge — enabling targeted interventions before they leave.

## 📊 Dataset
- **Source:** [UCI Diabetes 130-US Hospitals (1999–2008)](https://archive.ics.uci.edu/ml/datasets/Diabetes+130-US+hospitals+for+years+1999-2008)
- **Size:** 101,766 patient encounters · 50 features
- **Target:** Binary — readmitted within 30 days (11.2% positive class)

## 🔬 Project Pipeline

```
Data Loading → EDA → Feature Engineering → Model Building
     → Evaluation & Tuning → SHAP Explainability
```

| Phase | Notebook | Description |
|---|---|---|
| 1 | `01_data_loading.ipynb` | Load, inspect, first look |
| 2 | `02_eda.ipynb` | Distributions, correlations, missing data |
| 3 | `03_feature_engineering.ipynb` | Encode, clean, create features |
| 4 | `04_model_building.ipynb` | Train 3 models, compare |
| 5 | `05_evaluation_tuning.ipynb` | GridSearch, threshold optimization |
| 6 | `06_explainability.ipynb` | SHAP values, feature importance |

## 📈 Results

| Model | AUC-ROC |
|---|---|
| Logistic Regression | 0.66 |
| Random Forest | 0.69 |
| **XGBoost (tuned)** | **0.73** |

> AUC of 0.73 on a naturally imbalanced healthcare dataset
> (11.2% positive class) with no additional data collection.

## 🔍 Key Findings (SHAP)

- **`number_inpatient`** is the strongest predictor — patients with 2+
  prior hospitalizations are nearly 3× more likely to be readmitted
- **`number_emergency`** — frequent ER visits signal uncontrolled disease
- **Medication changes** during the visit carry a *protective* effect —
  active treatment adjustment reduces readmission risk
- The model is fully **explainable to clinicians** via SHAP waterfall plots

## 📊 Key Visualizations

**SHAP Feature Importance — What drives readmission risk**
![SHAP Summary](outputs/figures/13_shap_summary.png)

**ROC Curve — All three models compared**
![ROC Curves](outputs/figures/07_roc_comparison.png)

**Risk Score Distribution by Patient Tier**
![Risk Distribution](outputs/figures/15_risk_distribution.png)

## 🛠️ Tech Stack
`Python` · `Pandas` · `Scikit-learn` · `XGBoost` · `SHAP` ·
`Matplotlib` · `Seaborn` · `Jupyter`

## 🚀 How to Run

```bash
# Clone the repo
git clone https://github.com/yourusername/hospital-readmission-prediction.git
cd hospital-readmission-prediction

# Install dependencies
pip install -r requirements.txt

# Download dataset from UCI (link above) → place in data/

# Run notebooks in order (01 → 06)
jupyter notebook
```

## 📁 Project Structure
```
hospital-readmission-prediction/
├── data/                    # Dataset (not tracked — download from UCI)
├── notebooks/               # Jupyter notebooks (run in order)
├── outputs/
│   ├── figures/             # All generated charts
│   └── models/              # Saved model files (not tracked)
├── src/                     # Reusable utility functions
├── requirements.txt
└── README.md
```

## 🧠 Skills Demonstrated
- End-to-end ML pipeline on real healthcare data
- Class imbalance handling (`scale_pos_weight`, threshold tuning)
- Hyperparameter optimization (GridSearchCV, 5-fold CV)
- Model explainability (SHAP TreeExplainer)
- Clinical domain reasoning in feature engineering

---
*Dataset: UCI ML Repository. For educational purposes.*
