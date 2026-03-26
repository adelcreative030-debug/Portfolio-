"""
eda.py
------
Exploratory Data Analysis functions for Olist E-Commerce dataset.
Produces publication-quality charts for the GitHub portfolio.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ─────────────────────────────────────────
# Style Config
# ─────────────────────────────────────────
PALETTE = ["#2C3E50", "#3498DB", "#E74C3C", "#2ECC71", "#F39C12", "#9B59B6"]
sns.set_theme(style="whitegrid", palette=PALETTE)
plt.rcParams.update({"figure.dpi": 150, "font.family": "sans-serif"})


# ─────────────────────────────────────────
# 1. Sales Overview
# ─────────────────────────────────────────
def plot_monthly_revenue(df: pd.DataFrame) -> go.Figure:
    """Line chart of monthly GMV with YoY annotations."""
    monthly = (
        df.groupby(df["order_purchase_timestamp"].dt.to_period("M"))
        ["payment_value"].sum()
        .reset_index()
    )
    monthly["order_purchase_timestamp"] = monthly["order_purchase_timestamp"].astype(str)

    fig = px.line(
        monthly,
        x="order_purchase_timestamp",
        y="payment_value",
        title="📈 Monthly Revenue (GMV) — 2016 to 2018",
        labels={"order_purchase_timestamp": "Month", "payment_value": "Revenue (BRL)"},
        markers=True,
        line_shape="spline",
        color_discrete_sequence=["#3498DB"],
    )
    fig.update_traces(line_width=2.5, marker_size=5)
    fig.update_layout(
        plot_bgcolor="white",
        xaxis=dict(showgrid=False, tickangle=-45),
        yaxis=dict(tickformat=",.0f", gridcolor="#ecf0f1"),
        hovermode="x unified",
    )
    return fig


def plot_revenue_by_state(df: pd.DataFrame) -> go.Figure:
    """Horizontal bar chart — Top 10 states by revenue."""
    state_rev = (
        df.groupby("customer_state")["payment_value"]
        .sum()
        .sort_values(ascending=True)
        .tail(10)
    )
    fig = px.bar(
        state_rev.reset_index(),
        x="payment_value",
        y="customer_state",
        orientation="h",
        title="🗺️ Revenue by State — Top 10",
        labels={"payment_value": "Total Revenue (BRL)", "customer_state": "State"},
        color="payment_value",
        color_continuous_scale="Blues",
        text="payment_value",
    )
    fig.update_traces(texttemplate="R$ %{text:,.0f}", textposition="outside")
    fig.update_layout(coloraxis_showscale=False, plot_bgcolor="white")
    return fig


# ─────────────────────────────────────────
# 2. Order Patterns
# ─────────────────────────────────────────
def plot_orders_heatmap(df: pd.DataFrame) -> go.Figure:
    """Heatmap: Orders by day of week × hour of day."""
    df["hour"] = df["order_purchase_timestamp"].dt.hour
    df["dayofweek"] = df["order_purchase_timestamp"].dt.day_name()

    day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

    heatmap_data = (
        df.groupby(["dayofweek", "hour"])
        .size()
        .reset_index(name="orders")
    )
    pivot = heatmap_data.pivot(index="dayofweek", columns="hour", values="orders").reindex(day_order)

    fig = px.imshow(
        pivot,
        color_continuous_scale="Blues",
        title="🕐 Order Volume by Day & Hour",
        labels={"x": "Hour of Day", "y": "Day of Week", "color": "Orders"},
        aspect="auto",
        text_auto=True,
    )
    fig.update_layout(coloraxis_colorbar=dict(title="Orders"))
    return fig


# ─────────────────────────────────────────
# 3. Product Analysis
# ─────────────────────────────────────────
def plot_top_categories(df: pd.DataFrame, top_n: int = 15) -> go.Figure:
    """Bar chart — Top N product categories by revenue."""
    cat_rev = (
        df.groupby("product_category_name_english")["payment_value"]
        .sum()
        .sort_values(ascending=False)
        .head(top_n)
        .reset_index()
    )
    fig = px.bar(
        cat_rev,
        x="product_category_name_english",
        y="payment_value",
        title=f"🏷️ Top {top_n} Categories by Revenue",
        labels={
            "product_category_name_english": "Category",
            "payment_value": "Revenue (BRL)"
        },
        color="payment_value",
        color_continuous_scale="Blues",
    )
    fig.update_layout(
        xaxis_tickangle=-45,
        coloraxis_showscale=False,
        plot_bgcolor="white",
    )
    return fig


# ─────────────────────────────────────────
# 4. Delivery Performance
# ─────────────────────────────────────────
def plot_delivery_performance(df: pd.DataFrame) -> go.Figure:
    """Two-panel: delivery days distribution + late % by state."""
    # Filter outliers
    delivery = df[df["delivery_days"].between(1, 60)].copy()

    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=("Distribution of Delivery Days", "Late Delivery Rate by State (Top 10)")
    )

    # Panel 1: Histogram
    fig.add_trace(
        go.Histogram(
            x=delivery["delivery_days"],
            nbinsx=40,
            marker_color="#3498DB",
            opacity=0.8,
            name="Delivery Days",
        ),
        row=1, col=1
    )

    # Panel 2: Late % by state
    late_by_state = (
        delivery.groupby("customer_state")
        .agg(late_rate=("is_late", "mean"), orders=("order_id", "count"))
        .query("orders >= 50")
        .sort_values("late_rate", ascending=False)
        .head(10)
        .reset_index()
    )
    late_by_state["late_rate_pct"] = late_by_state["late_rate"] * 100

    fig.add_trace(
        go.Bar(
            x=late_by_state["late_rate_pct"],
            y=late_by_state["customer_state"],
            orientation="h",
            marker_color="#E74C3C",
            name="Late Rate %",
        ),
        row=1, col=2
    )

    fig.update_layout(
        title="📦 Delivery Performance Analysis",
        showlegend=False,
        plot_bgcolor="white",
        height=450,
    )
    fig.update_xaxes(title_text="Days", row=1, col=1)
    fig.update_xaxes(title_text="Late Delivery Rate (%)", row=1, col=2)

    return fig


# ─────────────────────────────────────────
# 5. Review Score Analysis
# ─────────────────────────────────────────
def plot_reviews(df: pd.DataFrame) -> go.Figure:
    """Review score distribution + avg score by category."""
    score_counts = df["review_score"].value_counts().sort_index()

    fig = px.bar(
        x=score_counts.index,
        y=score_counts.values,
        labels={"x": "Review Score (1-5)", "y": "Number of Orders"},
        title="⭐ Review Score Distribution",
        color=score_counts.values,
        color_continuous_scale=["#E74C3C", "#F39C12", "#F1C40F", "#2ECC71", "#27AE60"],
        text=score_counts.values,
    )
    fig.update_traces(texttemplate="%{text:,}", textposition="outside")
    fig.update_layout(coloraxis_showscale=False, plot_bgcolor="white")
    return fig


# ─────────────────────────────────────────
# 6. SQL Query Examples
# ─────────────────────────────────────────
SQL_QUERIES = {
    "top_revenue_states": """
        SELECT
            c.customer_state,
            COUNT(DISTINCT o.order_id)    AS total_orders,
            SUM(p.payment_value)          AS total_revenue,
            AVG(p.payment_value)          AS avg_order_value
        FROM orders o
        JOIN customers c   ON o.customer_id = c.customer_id
        JOIN payments p    ON o.order_id = p.order_id
        WHERE o.order_status = 'delivered'
        GROUP BY 1
        ORDER BY total_revenue DESC
        LIMIT 10;
    """,

    "late_delivery_analysis": """
        SELECT
            c.customer_state,
            COUNT(*)                                                AS total_orders,
            SUM(CASE WHEN o.order_delivered_customer_date
                          > o.order_estimated_delivery_date
                     THEN 1 ELSE 0 END)                            AS late_orders,
            ROUND(
                100.0 * SUM(CASE WHEN o.order_delivered_customer_date
                                      > o.order_estimated_delivery_date
                                 THEN 1 ELSE 0 END) / COUNT(*), 2) AS late_pct,
            AVG(JULIANDAY(o.order_delivered_customer_date)
              - JULIANDAY(o.order_purchase_timestamp))              AS avg_delivery_days
        FROM orders o
        JOIN customers c ON o.customer_id = c.customer_id
        WHERE o.order_delivered_customer_date IS NOT NULL
        GROUP BY 1
        HAVING total_orders >= 50
        ORDER BY late_pct DESC;
    """,

    "category_performance": """
        SELECT
            t.product_category_name_english  AS category,
            COUNT(DISTINCT oi.order_id)       AS orders,
            SUM(oi.price)                     AS revenue,
            AVG(r.review_score)               AS avg_review,
            AVG(oi.price)                     AS avg_price
        FROM order_items oi
        JOIN products pr      ON oi.product_id = pr.product_id
        JOIN category_translation t
                              ON pr.product_category_name = t.product_category_name
        LEFT JOIN reviews r   ON oi.order_id = r.order_id
        GROUP BY 1
        ORDER BY revenue DESC
        LIMIT 20;
    """,
}


def run_sql_queries(conn, queries: dict = SQL_QUERIES) -> dict:
    """Run all SQL queries and return results as DataFrames."""
    import sqlite3
    results = {}
    for name, query in queries.items():
        try:
            df = pd.read_sql_query(query, conn)
            results[name] = df
            print(f"✅ Query '{name}': {df.shape}")
        except Exception as e:
            print(f"❌ Query '{name}' failed: {e}")
    return results
