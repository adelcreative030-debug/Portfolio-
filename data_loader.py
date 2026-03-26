"""
data_loader.py
--------------
Load and merge Olist relational tables into a single analytical dataframe.
"""

import pandas as pd
import sqlite3
import os


def load_raw_data(data_dir: str) -> dict:
    """Load all Olist CSV files into a dictionary of DataFrames."""
    files = {
        "orders": "olist_orders_dataset.csv",
        "order_items": "olist_order_items_dataset.csv",
        "products": "olist_products_dataset.csv",
        "customers": "olist_customers_dataset.csv",
        "payments": "olist_order_payments_dataset.csv",
        "reviews": "olist_order_reviews_dataset.csv",
        "sellers": "olist_sellers_dataset.csv",
        "geolocation": "olist_geolocation_dataset.csv",
        "category_translation": "product_category_name_translation.csv",
    }
    dfs = {}
    for key, filename in files.items():
        path = os.path.join(data_dir, filename)
        if os.path.exists(path):
            dfs[key] = pd.read_csv(path)
            print(f"✅ Loaded {key}: {dfs[key].shape}")
        else:
            print(f"⚠️  File not found: {filename}")
    return dfs


def build_master_df(dfs: dict) -> pd.DataFrame:
    """Merge all tables into a single master analytical DataFrame."""
    df = (
        dfs["orders"]
        .merge(dfs["order_items"], on="order_id", how="left")
        .merge(dfs["products"], on="product_id", how="left")
        .merge(dfs["customers"], on="customer_id", how="left")
        .merge(dfs["payments"].groupby("order_id")["payment_value"].sum().reset_index(),
               on="order_id", how="left")
        .merge(dfs["reviews"][["order_id", "review_score"]], on="order_id", how="left")
        .merge(dfs["category_translation"], on="product_category_name", how="left")
    )

    # Parse datetime columns
    date_cols = [
        "order_purchase_timestamp", "order_approved_at",
        "order_delivered_carrier_date", "order_delivered_customer_date",
        "order_estimated_delivery_date"
    ]
    for col in date_cols:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col])

    # Feature engineering
    df["delivery_days"] = (
        df["order_delivered_customer_date"] - df["order_purchase_timestamp"]
    ).dt.days
    df["delay_days"] = (
        df["order_delivered_customer_date"] - df["order_estimated_delivery_date"]
    ).dt.days
    df["is_late"] = df["delay_days"] > 0
    df["order_month"] = df["order_purchase_timestamp"].dt.to_period("M")
    df["order_hour"] = df["order_purchase_timestamp"].dt.hour
    df["order_dayofweek"] = df["order_purchase_timestamp"].dt.day_name()

    print(f"\n✅ Master DataFrame shape: {df.shape}")
    return df


def load_to_sqlite(dfs: dict, db_path: str = "olist.db") -> sqlite3.Connection:
    """Load all tables into SQLite for SQL-based queries."""
    conn = sqlite3.connect(db_path)
    for table_name, df in dfs.items():
        df.to_sql(table_name, conn, if_exists="replace", index=False)
        print(f"✅ Loaded table: {table_name}")
    print(f"\n📦 Database saved to: {db_path}")
    return conn
