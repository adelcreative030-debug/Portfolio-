"""
ecommerce_analysis.py
---------------------
Main entry point for the Olist E-Commerce analysis.
Runs the full pipeline: Load → EDA → RFM → Cohort → Export
"""

import os
import warnings
warnings.filterwarnings("ignore")

from src.data_loader import load_raw_data, build_master_df, load_to_sqlite
from src.eda import (
    plot_monthly_revenue, plot_revenue_by_state,
    plot_orders_heatmap, plot_top_categories,
    plot_delivery_performance, plot_reviews, run_sql_queries
)
from src.rfm_analysis import compute_rfm, assign_segments, plot_rfm_treemap, plot_rfm_scatter
from src.cohort_analysis import build_cohort_matrix, plot_cohort_heatmap

DATA_DIR = "data"
OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def main():
    print("=" * 60)
    print("  🛒 Olist E-Commerce Analysis Pipeline")
    print("=" * 60)

    # ── 1. Load ──────────────────────────────────────
    print("\n[1/5] Loading data...")
    dfs = load_raw_data(DATA_DIR)
    df = build_master_df(dfs)
    conn = load_to_sqlite(dfs)

    # ── 2. EDA ───────────────────────────────────────
    print("\n[2/5] Running EDA...")
    figs = {
        "monthly_revenue": plot_monthly_revenue(df),
        "revenue_by_state": plot_revenue_by_state(df),
        "orders_heatmap": plot_orders_heatmap(df),
        "top_categories": plot_top_categories(df),
        "delivery_performance": plot_delivery_performance(df),
        "reviews": plot_reviews(df),
    }
    for name, fig in figs.items():
        path = os.path.join(OUTPUT_DIR, f"{name}.html")
        fig.write_html(path)
        print(f"  💾 Saved: {path}")

    # ── 3. SQL Queries ───────────────────────────────
    print("\n[3/5] Running SQL analysis...")
    sql_results = run_sql_queries(conn)
    for name, result_df in sql_results.items():
        path = os.path.join(OUTPUT_DIR, f"sql_{name}.csv")
        result_df.to_csv(path, index=False)
        print(f"  💾 Saved: {path}")

    # ── 4. RFM Segmentation ──────────────────────────
    print("\n[4/5] Computing RFM segmentation...")
    rfm = compute_rfm(df)
    rfm = assign_segments(rfm)

    print("\n  📊 Segment Distribution:")
    print(rfm["segment"].value_counts().to_string())

    plot_rfm_treemap(rfm).write_html(os.path.join(OUTPUT_DIR, "rfm_treemap.html"))
    plot_rfm_scatter(rfm).write_html(os.path.join(OUTPUT_DIR, "rfm_scatter.html"))
    rfm.to_csv(os.path.join(OUTPUT_DIR, "rfm_segments.csv"), index=False)

    # ── 5. Cohort Analysis ───────────────────────────
    print("\n[5/5] Building cohort retention matrix...")
    cohort_df = df[["customer_unique_id", "order_purchase_timestamp", "order_id"]].dropna()
    retention = build_cohort_matrix(cohort_df)
    plot_cohort_heatmap(retention).write_html(os.path.join(OUTPUT_DIR, "cohort_heatmap.html"))
    retention.to_csv(os.path.join(OUTPUT_DIR, "cohort_matrix.csv"))

    # ── Summary ──────────────────────────────────────
    print("\n" + "=" * 60)
    print("  ✅ Analysis Complete!")
    print(f"  📁 All outputs saved to: {OUTPUT_DIR}/")
    print(f"  📊 Total orders analyzed: {df['order_id'].nunique():,}")
    print(f"  💰 Total GMV: R$ {df['payment_value'].sum():,.0f}")
    print(f"  👥 Unique customers: {df['customer_unique_id'].nunique():,}")
    print(f"  📦 Late delivery rate: {df['is_late'].mean():.1%}")
    print(f"  ⭐ Avg review score: {df['review_score'].mean():.2f}/5")
    print("=" * 60)


if __name__ == "__main__":
    main()
