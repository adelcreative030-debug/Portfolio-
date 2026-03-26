"""
fraud_detection.py
------------------
End-to-end fraud detection pipeline:
  1. Load & explore data
  2. Handle class imbalance with SMOTE
  3. Train XGBoost classifier
  4. Evaluate with Precision-Recall metrics
  5. Explain predictions with SHAP
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import shap
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, average_precision_score,
    precision_recall_curve, RocCurveDisplay
)
from sklearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from xgboost import XGBClassifier

# ─────────────────────────────────────────
# 1. Load Data
# ─────────────────────────────────────────
def load_data(path: str = "data/creditcard.csv") -> tuple:
    df = pd.read_csv(path)
    print(f"Dataset shape: {df.shape}")
    print(f"Fraud rate: {df['Class'].mean():.4%}")

    X = df.drop("Class", axis=1)
    y = df["Class"]
    return X, y, df


# ─────────────────────────────────────────
# 2. EDA
# ─────────────────────────────────────────
def plot_class_distribution(y: pd.Series):
    fig, ax = plt.subplots(figsize=(6, 4))
    counts = y.value_counts()
    bars = ax.bar(
        ["Legitimate", "Fraud"],
        counts.values,
        color=["#2ecc71", "#e74c3c"],
        edgecolor="white", linewidth=1.5
    )
    for bar, count in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 100,
                f"{count:,}\n({count/len(y):.2%})",
                ha="center", fontsize=11)
    ax.set_title("Class Distribution — Extreme Imbalance", fontsize=14, fontweight="bold")
    ax.set_ylabel("Transaction Count")
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig("class_distribution.png", dpi=150)
    plt.show()
    print("✅ Saved: class_distribution.png")


def plot_fraud_amount(df: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, label, title in zip(
        axes,
        [0, 1],
        ["Legitimate Transactions", "Fraudulent Transactions"]
    ):
        subset = df[df["Class"] == label]["Amount"]
        ax.hist(subset, bins=50, color="#3498db" if label == 0 else "#e74c3c", alpha=0.8, edgecolor="white")
        ax.set_title(f"{title}\nMean: ${subset.mean():,.2f}", fontsize=12)
        ax.set_xlabel("Transaction Amount ($)")
        ax.set_ylabel("Count")
        ax.spines[["top", "right"]].set_visible(False)
    plt.suptitle("Transaction Amount Distribution by Class", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig("amount_distribution.png", dpi=150)
    plt.show()


# ─────────────────────────────────────────
# 3. Build Pipeline (SMOTE + XGBoost)
# ─────────────────────────────────────────
def build_pipeline() -> ImbPipeline:
    return ImbPipeline([
        ("scaler", StandardScaler()),
        ("smote", SMOTE(random_state=42, sampling_strategy=0.3)),
        ("model", XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=1,
            eval_metric="aucpr",
            random_state=42,
            use_label_encoder=False,
        ))
    ])


# ─────────────────────────────────────────
# 4. Evaluate
# ─────────────────────────────────────────
def evaluate_model(pipeline, X_test, y_test):
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    print("\n" + "="*50)
    print("CLASSIFICATION REPORT")
    print("="*50)
    print(classification_report(y_test, y_pred, target_names=["Legitimate", "Fraud"]))
    print(f"AUC-ROC:               {roc_auc_score(y_test, y_proba):.4f}")
    print(f"Average Precision:     {average_precision_score(y_test, y_proba):.4f}")

    # Confusion Matrix
    fig, ax = plt.subplots(figsize=(5, 4))
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Legitimate", "Fraud"],
                yticklabels=["Legitimate", "Fraud"], ax=ax)
    ax.set_title("Confusion Matrix", fontsize=13, fontweight="bold")
    ax.set_ylabel("Actual")
    ax.set_xlabel("Predicted")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=150)
    plt.show()

    # Precision-Recall Curve
    precision, recall, thresholds = precision_recall_curve(y_test, y_proba)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(recall, precision, color="#e74c3c", lw=2, label=f"AP = {average_precision_score(y_test, y_proba):.3f}")
    ax.fill_between(recall, precision, alpha=0.15, color="#e74c3c")
    ax.set_xlabel("Recall", fontsize=12)
    ax.set_ylabel("Precision", fontsize=12)
    ax.set_title("Precision-Recall Curve", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig("precision_recall_curve.png", dpi=150)
    plt.show()


# ─────────────────────────────────────────
# 5. SHAP Explainability
# ─────────────────────────────────────────
def explain_with_shap(pipeline, X_test: pd.DataFrame, n_samples: int = 500):
    """Generate SHAP summary and waterfall plots."""
    print("\n⏳ Computing SHAP values (this may take a moment)...")

    # Extract model and scaled data
    scaler = pipeline.named_steps["scaler"]
    model = pipeline.named_steps["model"]
    X_scaled = scaler.transform(X_test.head(n_samples))
    X_sample = pd.DataFrame(X_scaled, columns=X_test.columns)

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)

    # Global Summary Plot
    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, X_sample, plot_type="bar", show=False, max_display=15)
    plt.title("SHAP Feature Importance — Top 15 Features", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig("shap_summary_bar.png", dpi=150, bbox_inches="tight")
    plt.show()

    # Beeswarm Plot
    plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_values, X_sample, show=False, max_display=15)
    plt.title("SHAP Beeswarm — Feature Impact on Fraud Probability", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig("shap_beeswarm.png", dpi=150, bbox_inches="tight")
    plt.show()

    # Waterfall for single fraud transaction
    fraud_indices = X_test.index[X_test.index < n_samples]
    if len(fraud_indices) > 0:
        idx = fraud_indices[0]
        shap.plots._waterfall.waterfall_legacy(
            explainer.expected_value,
            shap_values[idx],
            feature_names=X_test.columns.tolist(),
            max_display=10,
            show=False
        )
        plt.title(f"SHAP Waterfall — Transaction #{idx}", fontsize=12, fontweight="bold")
        plt.tight_layout()
        plt.savefig("shap_waterfall.png", dpi=150, bbox_inches="tight")
        plt.show()

    print("✅ SHAP plots saved.")


# ─────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────
if __name__ == "__main__":
    # 1. Load
    X, y, df = load_data("data/creditcard.csv")

    # 2. EDA
    plot_class_distribution(y)
    plot_fraud_amount(df)

    # 3. Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    print(f"\nTrain size: {X_train.shape} | Test size: {X_test.shape}")

    # 4. Train
    print("\n⏳ Training XGBoost pipeline with SMOTE...")
    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)
    print("✅ Training complete.")

    # 5. Evaluate
    evaluate_model(pipeline, X_test, y_test)

    # 6. SHAP
    explain_with_shap(pipeline, X_test)
