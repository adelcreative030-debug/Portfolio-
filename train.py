"""
train.py
--------
Full ML training pipeline for Customer Churn Prediction.
Outputs: models/churn_model.pkl + models/feature_names.pkl
"""

import pandas as pd
import numpy as np
import joblib
import os
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    classification_report, roc_auc_score,
    average_precision_score, ConfusionMatrixDisplay
)
import matplotlib.pyplot as plt
import shap

os.makedirs("models", exist_ok=True)


# ─────────────────────────────────────────
# 1. Load & Clean
# ─────────────────────────────────────────
def load_data(path: str = "data/WA_Fn-UseC_-Telco-Customer-Churn.csv") -> tuple:
    df = pd.read_csv(path)

    # Fix TotalCharges (whitespace → NaN)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"].fillna(df["TotalCharges"].median(), inplace=True)

    # Drop customerID
    df.drop(columns=["customerID"], inplace=True)

    # Binary target
    df["Churn"] = (df["Churn"] == "Yes").astype(int)

    print(f"✅ Loaded: {df.shape} | Churn rate: {df['Churn'].mean():.2%}")
    return df


# ─────────────────────────────────────────
# 2. Feature Engineering
# ─────────────────────────────────────────
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Interaction features
    df["ChargesPerMonth"] = df["TotalCharges"] / (df["tenure"] + 1)
    df["IsNewCustomer"] = (df["tenure"] <= 6).astype(int)
    df["HasMultipleServices"] = (
        (df.get("MultipleLines", "No") == "Yes").astype(int) +
        (df.get("OnlineSecurity", "No") == "Yes").astype(int) +
        (df.get("TechSupport", "No") == "Yes").astype(int)
    )

    return df


# ─────────────────────────────────────────
# 3. Preprocessing Pipeline
# ─────────────────────────────────────────
def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    num_features = X.select_dtypes(include=np.number).columns.tolist()
    cat_features = X.select_dtypes(include="object").columns.tolist()

    num_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    cat_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    preprocessor = ColumnTransformer([
        ("num", num_transformer, num_features),
        ("cat", cat_transformer, cat_features),
    ])

    return preprocessor, num_features, cat_features


# ─────────────────────────────────────────
# 4. Train + Hyperparameter Tuning
# ─────────────────────────────────────────
def train_model(X_train, y_train, preprocessor) -> Pipeline:
    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(random_state=42, n_jobs=-1))
    ])

    param_grid = {
        "classifier__n_estimators": [200, 300],
        "classifier__max_depth": [8, 12, None],
        "classifier__min_samples_leaf": [1, 2],
        "classifier__class_weight": ["balanced"],
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    grid_search = GridSearchCV(
        pipeline, param_grid,
        cv=cv, scoring="roc_auc",
        n_jobs=-1, verbose=1
    )

    print("⏳ Running GridSearch (this may take 2-3 minutes)...")
    grid_search.fit(X_train, y_train)
    print(f"✅ Best AUC-ROC: {grid_search.best_score_:.4f}")
    print(f"   Best params: {grid_search.best_params_}")

    return grid_search.best_estimator_


# ─────────────────────────────────────────
# 5. Evaluate
# ─────────────────────────────────────────
def evaluate(pipeline, X_test, y_test):
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    print("\n" + "="*50)
    print("MODEL EVALUATION RESULTS")
    print("="*50)
    print(classification_report(y_test, y_pred, target_names=["Stay", "Churn"]))
    print(f"AUC-ROC:           {roc_auc_score(y_test, y_proba):.4f}")
    print(f"Average Precision: {average_precision_score(y_test, y_proba):.4f}")

    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(
        y_test, y_pred,
        display_labels=["Stay", "Churn"],
        colorbar=False, ax=ax, cmap="Blues"
    )
    ax.set_title("Confusion Matrix — Churn Model", fontweight="bold")
    plt.tight_layout()
    plt.savefig("models/confusion_matrix.png", dpi=150)
    plt.show()

    return y_proba


# ─────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────
if __name__ == "__main__":
    # 1. Load
    df = load_data()
    df = engineer_features(df)

    X = df.drop("Churn", axis=1)
    y = df["Churn"]

    # 2. Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    # 3. Preprocess
    preprocessor, num_features, cat_features = build_preprocessor(X_train)
    print(f"Numeric features: {len(num_features)} | Categorical features: {len(cat_features)}")

    # 4. Train
    best_model = train_model(X_train, y_train, preprocessor)

    # 5. Evaluate
    evaluate(best_model, X_test, y_test)

    # 6. Save
    joblib.dump(best_model, "models/churn_model.pkl")
    joblib.dump(X.columns.tolist(), "models/feature_names.pkl")
    print("\n✅ Model saved to: models/churn_model.pkl")
    print("   Run: streamlit run app.py")
