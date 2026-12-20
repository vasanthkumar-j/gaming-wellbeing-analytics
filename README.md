# Longitudinal Analysis and Predictive Modelling of Gaming Behaviour and Mental Wellbeing
[![Live Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://gaming-wellbeing-analytics-ujidcssjiw8tmgglnmd8hq.streamlit.app/)

A leakage-free longitudinal machine learning pipeline and 14-module interactive Streamlit web platform analysing objective Steam gameplay telemetry alongside biweekly PROMIS Depression Short Form 8a T-scores from the Open Play digital wellbeing dataset.

**Authors:** Dr. Krishnamoorthy N (Guide), Vasanth Kumar J, Srinath R — School of Computer Science and Engineering, Vellore Institute of Technology (VIT), Vellore, India.

---

## Key Highlights
- **Objective Longitudinal Alignment:** Pairs six consecutive biweekly survey waves (`survey_biweekly.csv.gz`, 6,642 rows) with 837,041 objective Steam session logs (`steam.csv.gz`).
- **Overlap-Free Session Merging:** Clips Steam sessions to exact consecutive survey boundaries `[t_prev, t_curr]` and merges overlapping play windows to yield **3,822 clean intervals across 1,048 unique participants** (zero missing values).
- **Temporal Behavioural Pattern Features:** Extracts `late_night_minutes` (23:00–05:00 UTC), `late_night_ratio`, `binge_sessions` (≥ 3 hours), and `weekend_ratio`, expanding the dataset to 26 features (`RESULT_GRAPHS/IEEE_Extended_Dataset.csv`).
- **Leakage-Free Validation:** Uses participant-level `GroupShuffleSplit` (80/20: 838 train / 210 unseen test users, verified zero overlap) and training-only 5-fold `GroupKFold` CV, alongside a Random KFold vs. GroupKFold data leakage ablation study.
- **Multi-Model Benchmark:** Evaluates Linear Regression, Ridge Regression, Random Forest, Gradient Boosting, and a Multilayer Perceptron (MLP) across five feature sets.
- **Interactive Analytics App (`app.py`):** 14 Streamlit modules covering EDA, longitudinal participant tracking, What-If simulation, separate Gradient Boosting SHAP explainability, `IEEE Benchmark & Patterns`, and automated Research & Participant PDF/CSV reports.

---

## Summary of Held-Out Test Results (210 Unseen Participants)

| Feature Configuration | Best Model | Holdout MAE | Holdout RMSE | Holdout R² |
| :--- | :--- | :---: | :---: | :---: |
| Previous PROMIS Only | Linear Regression | **4.1957** | 5.6127 | 0.6744 |
| Previous PROMIS Only | Neural Network (MLP) | 4.2234 | **5.5421** | **0.6825** |
| Previous PROMIS + Extended Gaming | Linear Regression | 4.2085 | 5.6170 | 0.6739 |
| Basic Gaming Only | Neural Network (MLP) | 7.9413 | 9.8684 | -0.0065 |
| Extended Gaming Only | Ridge Regression | 7.9424 | 9.8943 | -0.0118 |

> **Key Empirical Finding:** Under strict participant-level evaluation, prior PROMIS score strongly dominates prediction; neither basic gaming metrics nor extended temporal patterns improve predictive accuracy beyond the prior-wellbeing baseline.

---

## Project Structure
```text
Gaming_Mental_Wellbeing_Project/
├── app.py                                      # 14-module Streamlit analytics application
├── ieee_experiments.py                         # Behavioural patterns, leakage ablation & 5-model benchmark
├── Gaming_Mental_Wellbeing_Research_Enhanced.ipynb  # Core data preparation & exploratory notebook
├── Selected_Final_Model.pkl                    # Serialised final baseline model
├── requirements.txt                            # Python dependencies
├── README.md                                   # Project documentation
├── .gitignore                                  # Excludes raw archives, .venv, and backups
├── RESULT_GRAPHS/                              # Validated datasets, CSV metrics & 300-DPI IEEE charts
└── EXTRACTED_DATA/                             # Local Open Play raw .csv.gz archives (not pushed to Git)
