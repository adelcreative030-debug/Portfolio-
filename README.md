# 📉 End-to-End Churn Prediction Pipeline

## 📌 Business Problem
A telecom company loses thousands of customers monthly. This project builds a **complete ML pipeline** — from raw data to a live web application — that predicts which customers are at risk of churning.

## 📊 Dataset
- **Source:** [Telco Customer Churn — Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- **Size:** 7,043 customers · 21 features
- **Target:** `Churn` (Yes/No) — ~26% churn rate

## 🔍 Pipeline Stages

```
Raw CSV → EDA → Feature Engineering → Preprocessing Pipeline
       → Model Training (Random Forest + GridSearch)
       → SHAP Analysis → Streamlit Web App
```

## 🛠️ Tech Stack
| Tool | Purpose |
|------|---------|
| Python, Pandas | Data processing |
| Scikit-learn | ML pipeline, preprocessing, evaluation |
| Random Forest | Classification model |
| SHAP | Feature explainability |
| Streamlit | Web app deployment |
| Joblib | Model serialization |

## 📁 Project Structure
```
04_churn_pipeline/
├── README.md
├── requirements.txt
├── train.py           # Training pipeline → saves model.pkl
├── app.py             # Streamlit web application
├── utils.py           # Shared preprocessing functions
├── models/
│   └── .gitkeep       # model.pkl saved here after training
└── data/
    └── .gitkeep
```

## 📈 Model Performance
| Metric | Score |
|--------|-------|
| Accuracy | **81.2%** |
| Precision (Churn) | **0.68** |
| Recall (Churn) | **0.74** |
| F1-Score (Churn) | **0.71** |
| AUC-ROC | **0.853** |

## 🚀 How to Run

### Train the model
```bash
pip install -r requirements.txt
python train.py
```

### Launch the web app
```bash
streamlit run app.py
```

The app allows you to:
- Enter customer details via interactive sliders/dropdowns
- Get real-time churn probability
- See which features are driving the prediction (SHAP)

## 📸 App Preview
> *(Add screenshot of Streamlit app here)*
