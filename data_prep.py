"""
data_prep.py
------------
Clean and prepare IBM HR Analytics dataset for Power BI dashboard.
Outputs: data/hr_clean.csv
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import chi2_contingency


# ─────────────────────────────────────────
# 1. Load & Basic Clean
# ─────────────────────────────────────────
def load_and_clean(path: str = "data/WA_Fn-UseC_-HR-Employee-Attrition.csv") -> pd.DataFrame:
    df = pd.read_csv(path)
    print(f"Shape: {df.shape}")

    # Drop constant columns (useless for analysis)
    constant_cols = [c for c in df.columns if df[c].nunique() == 1]
    df.drop(columns=constant_cols, inplace=True)
    print(f"Dropped constant columns: {constant_cols}")

    # Binary encode target
    df["Attrition_Flag"] = (df["Attrition"] == "Yes").astype(int)

    return df


# ─────────────────────────────────────────
# 2. Feature Engineering
# ─────────────────────────────────────────
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    # Age groups
    df["AgeGroup"] = pd.cut(
        df["Age"],
        bins=[18, 25, 35, 45, 60],
        labels=["18-25", "26-35", "36-45", "46+"]
    )

    # Salary bands
    df["SalaryBand"] = pd.cut(
        df["MonthlyIncome"],
        bins=[0, 3000, 6000, 10000, 20000],
        labels=["<3K", "3K-6K", "6K-10K", "10K+"]
    )

    # Distance category
    df["DistanceCategory"] = pd.cut(
        df["DistanceFromHome"],
        bins=[0, 5, 15, 30],
        labels=["Near (<5km)", "Mid (5-15km)", "Far (>15km)"]
    )

    # Tenure category
    df["TenureGroup"] = pd.cut(
        df["YearsAtCompany"],
        bins=[-1, 1, 3, 7, 15, 100],
        labels=["<1 yr", "1-3 yrs", "3-7 yrs", "7-15 yrs", "15+ yrs"]
    )

    # Risk score (simple weighted composite)
    df["AttritionRiskScore"] = (
        (df["Attrition_Flag"]) * 0 +  # target not used
        (df["OverTime"] == "Yes").astype(int) * 3 +
        (df["JobSatisfaction"] <= 2).astype(int) * 2 +
        (df["WorkLifeBalance"] <= 2).astype(int) * 2 +
        (df["YearsSinceLastPromotion"] > 4).astype(int) * 1 +
        (df["DistanceFromHome"] > 20).astype(int) * 1
    )

    return df


# ─────────────────────────────────────────
# 3. Statistical Analysis
# ─────────────────────────────────────────
def analyze_attrition_drivers(df: pd.DataFrame):
    """Chi-square test for categorical variables vs Attrition."""
    categorical_cols = [
        "Department", "JobRole", "OverTime", "MaritalStatus",
        "BusinessTravel", "EducationField", "Gender",
        "AgeGroup", "SalaryBand", "TenureGroup"
    ]

    results = []
    for col in categorical_cols:
        ct = pd.crosstab(df[col], df["Attrition"])
        chi2, p, dof, _ = chi2_contingency(ct)
        results.append({"Feature": col, "Chi2": chi2, "p-value": p, "Significant": p < 0.05})

    results_df = pd.DataFrame(results).sort_values("Chi2", ascending=False)
    print("\n📊 Chi-Square Test Results (Attrition Drivers):")
    print(results_df.to_string(index=False))
    return results_df


def plot_attrition_by_feature(df: pd.DataFrame, feature: str):
    """Bar chart of attrition rate by categorical feature."""
    attrition_rate = df.groupby(feature)["Attrition_Flag"].mean().sort_values(ascending=False) * 100

    fig, ax = plt.subplots(figsize=(9, 4))
    bars = ax.bar(attrition_rate.index.astype(str), attrition_rate.values,
                  color=plt.cm.RdYlGn_r(np.linspace(0.2, 0.9, len(attrition_rate))),
                  edgecolor="white", linewidth=1.2)

    ax.axhline(df["Attrition_Flag"].mean() * 100, color="#2c3e50",
               linestyle="--", linewidth=1.5, label=f"Avg: {df['Attrition_Flag'].mean()*100:.1f}%")

    for bar, val in zip(bars, attrition_rate.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                f"{val:.1f}%", ha="center", va="bottom", fontsize=9)

    ax.set_title(f"Attrition Rate by {feature}", fontsize=13, fontweight="bold")
    ax.set_ylabel("Attrition Rate (%)")
    ax.set_xlabel(feature)
    ax.legend()
    ax.spines[["top", "right"]].set_visible(False)
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(f"attrition_by_{feature.lower()}.png", dpi=150)
    plt.show()


def plot_correlation_heatmap(df: pd.DataFrame):
    """Correlation heatmap for numeric features vs Attrition."""
    num_cols = df.select_dtypes(include=np.number).columns.tolist()
    corr = df[num_cols].corr()["Attrition_Flag"].drop("Attrition_Flag").sort_values()

    fig, ax = plt.subplots(figsize=(7, 8))
    colors = ["#e74c3c" if v > 0 else "#2ecc71" for v in corr.values]
    ax.barh(corr.index, corr.values, color=colors, edgecolor="white")
    ax.axvline(0, color="#2c3e50", linewidth=1.2)
    ax.set_title("Feature Correlation with Attrition", fontsize=13, fontweight="bold")
    ax.set_xlabel("Pearson Correlation")
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig("correlation_heatmap.png", dpi=150)
    plt.show()


# ─────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────
if __name__ == "__main__":
    df = load_and_clean()
    df = engineer_features(df)

    print(f"\nAttrition Rate: {df['Attrition_Flag'].mean():.2%}")
    print(f"Total Employees: {len(df):,}")

    # Analysis
    analyze_attrition_drivers(df)
    plot_correlation_heatmap(df)
    plot_attrition_by_feature(df, "Department")
    plot_attrition_by_feature(df, "OverTime")
    plot_attrition_by_feature(df, "SalaryBand")

    # Export clean CSV for Power BI
    df.to_csv("data/hr_clean.csv", index=False)
    print("\n✅ Exported: data/hr_clean.csv")
    print("   → Import this file in Power BI Desktop")
