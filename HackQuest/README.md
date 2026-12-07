# RetainPulse AI: Customer Churn Prediction & Retention Decision System
### DataNova 2026 — Problem Statement: DN-BU-01
**Multi-Page Enterprise Streamlit Application with Role-Based Authentication, Survival Analysis, SHAP Explainability, and ROI Simulation.**

---

## 🔐 Authentication & Sample Accounts

RetainPulse AI uses SQLite-backed session authentication (`src/auth.py` -> `data/retainpulse.db`) with PBKDF2-HMAC-SHA256 salted password hashing and Role-Based Access Control (RBAC):

| Role | Email | Password | Permissions |
| :--- | :--- | :--- | :--- |
| **Admin / Data Scientist** | `admin@retainpulse.ai` | `demo123` | Full platform access including PSI Drift Monitoring, Quarterly Retraining Simulation, and User Activity Audit Logs |
| **Business User** | `business@retainpulse.ai` | `demo123` | Executive Dashboard, EDA, Model Performance, Survival Analysis, SHAP, Real-Time Predictor, Retention Playbook & CSV Export, ROI Simulator, A/B Test Calculator |

> **Demo Login:** Both roles have 1-click **Demo Login** buttons on the Login page so judges and recruiters can explore immediately without creating an account.

---

## 🏗️ Folder Structure

```
HackQuest/
├── app.py                         # Multi-page st.navigation entrypoint & auth gate
├── requirements.txt               # Python dependencies
├── README.md                      # Documentation & setup guide
├── artifacts/
│   └── metrics.json               # Single source of truth for all computed metrics
├── data/
│   ├── telco_churn.csv            # IBM Telco Customer Churn dataset (7,043 rows)
│   └── retainpulse.db             # Auto-initialized SQLite DB (users, logs, predictions, campaigns)
├── models/
│   └── best_churn_model.joblib    # Serialized ensemble & preprocessor bundle
├── src/
│   ├── auth.py                    # SQLite auth, PBKDF2 hashing, RBAC, activity logs, persistence
│   ├── utils.py                   # Dark-sidebar CSS theme, cached loaders, auth guards, footer
│   ├── data_loader.py             # Data cleaning & SQLite in-memory cohort query engine
│   ├── preprocessor.py            # Domain feature engineering & leakage-free ColumnTransformer
│   ├── models.py                  # LogReg, RF, XGBoost, Soft Voting Ensemble, Lift/Gains
│   ├── calibration.py             # CalibratedClassifierCV & Bayes cost matrix profit optimizer
│   ├── survival.py                # Lifelines Kaplan-Meier & Cox PH 90-day churn forecasting
│   ├── explainability.py          # TreeSHAP force plots, waterfalls & permutation importance
│   ├── retention_engine.py        # 2x2 Risk-Value matrix, personalized actions, ROI calculator
│   ├── drift.py                   # Population Stability Index (PSI) & target drift monitoring
│   ├── retrain.py                 # Quarterly retraining simulation with injected drift
│   └── compute_metrics.py         # Single source of truth generator for artifacts/metrics.json
└── views/
    ├── login.py                   # Login / Home & 1-click Demo Login
    ├── dashboard.py               # Executive Overview, KPIs, Saved Predictions & Campaigns
    ├── eda.py                     # Exploratory Data Analysis & SQLite Cohort Engine
    ├── model_performance.py       # Threshold Studio, Lift/Gains, Bootstrap CIs, Calibration
    ├── survival_analysis.py       # Kaplan-Meier curves & median survival times
    ├── explainability.py          # Global TreeSHAP vs Permutation Importance
    ├── predictor.py               # Real-Time Predictor, 1-Click Personas, Save Prediction
    ├── retention_playbook.py      # 2x2 Matrix, Uplift Teaser, Campaign CSV Export
    ├── roi_simulator.py           # Business Impact & ROI Simulator with clear Assumptions
    ├── ab_calculator.py           # Statsmodels A/B Test Sample Size & Duration Calculator
    └── admin_monitoring.py        # Admin-only PSI Drift, Retraining Sim & Activity Audit Logs
```

---

## 🚀 How to Run the App

### 1. Install Dependencies
```bash
cd HackQuest
pip install -r requirements.txt
```

### 2. (Optional) Regenerate Single Source of Truth Metrics
```bash
python src/compute_metrics.py
```

### 3. Launch the Multi-Page Streamlit App
```bash
streamlit run app.py
```
Open `http://localhost:8501` in your browser and use **Demo: Business User** or **Demo: Admin / Data Scientist** (or sign in with `admin@retainpulse.ai` / `demo123`).
