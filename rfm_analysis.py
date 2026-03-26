"""
rfm_analysis.py
---------------
Customer segmentation using Recency, Frequency, Monetary (RFM) analysis.
"""

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go


def compute_rfm(df: pd.DataFrame, snapshot_date: pd.Timestamp = None) -> pd.DataFrame:
    """
    Compute RFM scores for each customer.

    Parameters
    ----------
    df : DataFrame with columns [customer_unique_id, order_purchase_timestamp, payment_value]
    snapshot_date : Reference date (defaults to max date + 1 day)
    """
    if snapshot_date is None:
        snapshot_date = df["order_purchase_timestamp"].max() + pd.Timedelta(days=1)

    rfm = (
        df.groupby("customer_unique_id")
        .agg(
            recency=("order_purchase_timestamp", lambda x: (snapshot_date - x.max()).days),
            frequency=("order_id", "nunique"),
            monetary=("payment_value", "sum"),
        )
        .reset_index()
    )

    # Score each dimension 1–5
    rfm["R_score"] = pd.qcut(rfm["recency"], q=5, labels=[5, 4, 3, 2, 1]).astype(int)
    rfm["F_score"] = pd.qcut(rfm["frequency"].rank(method="first"), q=5, labels=[1, 2, 3, 4, 5]).astype(int)
    rfm["M_score"] = pd.qcut(rfm["monetary"], q=5, labels=[1, 2, 3, 4, 5]).astype(int)
    rfm["RFM_score"] = rfm["R_score"].astype(str) + rfm["F_score"].astype(str) + rfm["M_score"].astype(str)

    return rfm


def assign_segments(rfm: pd.DataFrame) -> pd.DataFrame:
    """Map RFM scores to human-readable customer segments."""
    def segment(row):
        r, f, m = row["R_score"], row["F_score"], row["M_score"]
        if r >= 4 and f >= 4 and m >= 4:
            return "Champions"
        elif r >= 3 and f >= 3:
            return "Loyal Customers"
        elif r >= 4 and f <= 2:
            return "Recent Customers"
        elif r >= 3 and f >= 2 and m >= 3:
            return "Potential Loyalists"
        elif r <= 2 and f >= 3:
            return "At Risk"
        elif r <= 2 and f <= 2 and m >= 3:
            return "Can't Lose Them"
        elif r == 1 and f == 1:
            return "Lost"
        else:
            return "Others"

    rfm["segment"] = rfm.apply(segment, axis=1)
    return rfm


def plot_rfm_treemap(rfm: pd.DataFrame) -> go.Figure:
    """Plot customer segments as a treemap."""
    seg_summary = (
        rfm.groupby("segment")
        .agg(count=("customer_unique_id", "count"), revenue=("monetary", "sum"))
        .reset_index()
    )
    fig = px.treemap(
        seg_summary,
        path=["segment"],
        values="count",
        color="revenue",
        color_continuous_scale="Blues",
        title="Customer Segments — RFM Analysis",
        hover_data={"revenue": ":,.0f"},
    )
    fig.update_layout(margin=dict(t=50, l=10, r=10, b=10))
    return fig


def plot_rfm_scatter(rfm: pd.DataFrame) -> go.Figure:
    """3D scatter: Recency vs Frequency vs Monetary, colored by segment."""
    fig = px.scatter_3d(
        rfm.sample(min(3000, len(rfm))),
        x="recency", y="frequency", z="monetary",
        color="segment",
        opacity=0.6,
        title="RFM 3D Customer Space",
        labels={"recency": "Recency (days)", "frequency": "Frequency", "monetary": "Revenue ($)"},
    )
    return fig
