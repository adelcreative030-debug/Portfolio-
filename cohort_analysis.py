"""
cohort_analysis.py
------------------
Monthly cohort retention analysis for e-commerce customers.
"""

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.figure_factory as ff


def build_cohort_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build a cohort retention matrix.

    Parameters
    ----------
    df : DataFrame with [customer_unique_id, order_purchase_timestamp]

    Returns
    -------
    retention : Pivot table with cohort months as rows and periods as columns.
    """
    df = df.copy()
    df["order_month"] = df["order_purchase_timestamp"].dt.to_period("M")

    # First purchase month per customer
    df["cohort_month"] = df.groupby("customer_unique_id")["order_month"].transform("min")

    # Period index (months since first purchase)
    df["period_index"] = (df["order_month"] - df["cohort_month"]).apply(lambda x: x.n)

    cohort_data = (
        df.groupby(["cohort_month", "period_index"])["customer_unique_id"]
        .nunique()
        .reset_index()
        .rename(columns={"customer_unique_id": "customers"})
    )

    cohort_pivot = cohort_data.pivot(index="cohort_month", columns="period_index", values="customers")

    # Retention rate
    cohort_sizes = cohort_pivot.iloc[:, 0]
    retention = cohort_pivot.divide(cohort_sizes, axis=0) * 100

    return retention.round(2)


def plot_cohort_heatmap(retention: pd.DataFrame) -> px.imshow:
    """Plot retention matrix as an annotated heatmap."""
    fig = px.imshow(
        retention,
        text_auto=".1f",
        color_continuous_scale="Blues",
        title="📅 Monthly Cohort Retention (%)",
        labels={"x": "Months Since First Purchase", "y": "Cohort Month", "color": "Retention %"},
        aspect="auto",
    )
    fig.update_xaxes(title="Months Since First Purchase")
    fig.update_yaxes(title="Cohort (First Purchase Month)")
    fig.update_layout(coloraxis_colorbar=dict(title="Retention %"))
    return fig
