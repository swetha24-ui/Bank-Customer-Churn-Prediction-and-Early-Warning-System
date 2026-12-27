# ChurnGuard Banking AI
### Bank Customer Churn Prediction and Early Warning System

Enterprise-grade machine learning and Flask web platform for retail bank customer churn prediction, configurable probability-based risk classification, personalized retention recommendations, batch CSV scoring, and SQLite prediction audit history.

## Actual Model Results (80:20 Stratified Hold-Out Split)

Dataset: `dataset/Churn_Modelling.csv` (**10,000 rows × 14 columns**, 0 missing values, 0 duplicates, **20.37% churn rate**).

| Model | Selected | Accuracy | Precision | Recall | F1-Score | ROC-AUC | 5-Fold CV Accuracy | 5-Fold CV ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Random Forest | No | 82.10% | 54.63% | 71.01% | 61.75% | 0.8567 | 82.00% ± 0.31% | 0.8567 ± 0.0110 |
| **XGBoost** | **Yes** | **85.20%** | **63.98%** | **62.41%** | **63.18%** | **0.8544** | **84.91% ± 0.92%** | **0.8572 ± 0.0132** |

- **Accuracy >= 85%**: Met by XGBoost (`85.20%`).
- **ROC-AUC >= 0.85**: Met by both XGBoost (`0.8544`) and Random Forest (`0.8567`).
- Selection uses a balanced composite score across Recall, Precision, F1-score, and ROC-AUC (`0.6875` vs. `0.6826`).

## Features & Routes

- **`/` (`/dashboard`)** — Executive Overview Dashboard (6 KPIs including ROC-AUC, Tenure trend toggle, Risk distribution, Churn vs. Retained, Geography churn, Age analysis, Priority high-risk table, Recent SQLite activity)
- **`/analytics`** — Customer Analytics & searchable 10k Customer Risk Registry with slide-over detail drawer, sortable columns, and all 10 EDA charts
- **`/predict`** — Individual Prediction form with calibrated SVG semi-circular risk gauge, model badge, disclaimer, driver explanation, retention playbook, Print Report, and Copy JSON
- **`/batch`** — Drag-and-drop CSV upload with client & server validation, 4-step processing stepper, live-count risk filter tabs, search, probability bars, and CSV export
- **`/models`** — Random Forest vs. XGBoost comparison, ROC curves, confusion matrices, interactive Feature Importance toggle, and evaluation gallery
- **`/history`** — Privacy-safe SQLite audit history (`instance/churn_history.db`) with filters, search, and CSV export (`/history/export`)
- **`/settings`** — Live API health check with latency, configurable High/Medium risk thresholds persisted in SQLite, encoding specs, keyboard shortcuts, and REST API reference

## JSON APIs

- `POST /api/predict` — Validate & score a single customer record; log anonymized event to SQLite
- `GET /api/dashboard-data` — Metrics, EDA summary, active thresholds, and portfolio analytics
- `GET /api/customers` — Paginated, searchable, sortable Customer Risk Registry
- `GET /api/history` — Paginated SQLite prediction history
- `GET/POST /api/settings/thresholds` — Read or update configurable risk thresholds
- `GET /health` — Service health probe (does not expose filesystem paths or secrets)

## Project Structure

```text
Bank_Customer_Churn/
├── app.py                     # Modular Flask routes & hardened JSON APIs
├── config.py                  # Environment-driven config (no hardcoded secrets)
├── requirements.txt
├── README.md
├── dataset/
│   └── Churn_Modelling.csv
├── models/
│   ├── best_model.pkl
│   ├── preprocessor.pkl
│   └── model_metadata.json    # Versioned model metadata & real metrics
├── src/
│   ├── __init__.py
│   ├── preprocessing.py
│   ├── eda.py                 # All 10 real EDA charts
│   ├── evaluation.py
│   ├── train.py
│   ├── prediction.py          # Single & batch inference service
│   ├── risk_engine.py         # Configurable risk tiers & retention advisor
│   └── analytics.py           # Cached portfolio aggregations
├── database/
│   ├── __init__.py
│   └── db.py                  # Anonymized SQLite audit history & settings
├── instance/
│   └── churn_history.db
├── outputs/
│   ├── charts/                # 10 EDA + 6 evaluation PNG figures
│   └── results/               # metrics.json, eda_summary.json, scored CSV
├── templates/
│   ├── base.html
│   ├── components/            # sidebar.html, macros.html
│   ├── index.html
│   ├── dashboard.html
│   ├── prediction.html
│   ├── batch_prediction.html
│   ├── models.html
│   ├── history.html
│   └── settings.html
├── static/
│   ├── css/style.css
│   └── js/
│       ├── script.js
│       └── dashboard.js
└── tests/
    ├── test_preprocessing.py
    ├── test_prediction.py
    └── test_routes.py
```

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run automated test suite
python -m unittest discover -s tests -v

# Launch web server (production debug=False)
python app.py
```

Open `http://127.0.0.1:5000`.
