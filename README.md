# AI-Driven Customer Experience Insights — Starter

This repo is a beginner-friendly scaffold to analyze customer data, extract insights, and build ML models for segmentation and churn prediction.

## ✅ What’s included
- Synthetic dataset: `data/raw/customers.csv` (2,000 customers)
- Quickstart notebook: `notebooks/01_quickstart.ipynb`
- Project structure for EDA, features, modeling, and an optional app

## 📦 Setup
```bash
# 1) Create & activate a venv (Windows)
python -m venv .venv
.venv\Scripts\activate

# (macOS/Linux)
python3 -m venv .venv
source .venv/bin/activate

# 2) Install dependencies
pip install -r requirements.txt

# 3) Launch Jupyter
jupyter notebook
```

## 🗂 Project Structure
```
ai_customer_insights/
  data/
    raw/
      customers.csv
    processed/
  notebooks/
    01_quickstart.ipynb
  reports/
    figures/
  src/
    data_prep.py
    modeling.py
    metrics.py
  app/
    streamlit_app.py
  requirements.txt
  README.md
```

## 🚀 Milestones
1. **EDA & KPIs** — Understand customers (age, income, orders, recency, categories).
2. **Segmentation** — K-Means clustering on RFM-like and engagement features.
3. **Churn Prediction** — Train/test split; baseline Logistic Regression; try RandomForest.
4. **Insights** — Actionable recommendations per segment & churn drivers.
5. **(Optional) App** — Streamlit dashboard showing segments and churn risk.

## 🧪 Quick Start (Notebook)
Open `notebooks/01_quickstart.ipynb` and run cells top to bottom.
