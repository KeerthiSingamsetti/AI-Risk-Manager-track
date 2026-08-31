"""
build_dataset.py
Builds the return-risk training table from raw Olist CSVs.

LABEL NOTE (be upfront about this in your write-up):
Olist doesn't have an explicit "returned" flag. We build a RISK PROXY label using:
  - order_status == 'canceled'  -> counts as risk (order failed to complete)
  - review_score <= 2           -> counts as risk (strong dissatisfaction signal
                                    correlated with return/refund requests)
This is a reasonable, explainable proxy - not a perfect ground truth. Say so
explicitly in your README/video. That honesty is a feature, not a bug, for
the "Problem taste" judging criterion.

DECISION-POINT NOTE:
This model scores risk at ORDER TIME - the moment you could still act
(hold shipment, flag for review, request verification). Any feature that is
only knowable after delivery (e.g. how late the delivery ended up being) is
deliberately excluded from the main feature set to avoid leakage.

SELLER RISK HISTORY NOTE:
seller_prior_risk_rate is computed as an EXPANDING window - each order only
sees that seller's risk rate from orders placed strictly BEFORE it, sorted by
purchase timestamp. This mirrors how the model would actually work in
production (you never know a seller's future track record in advance).
Cold-start sellers (0 prior orders) get the global training risk rate as a
neutral prior - this is a real limitation, worth a line in the README.
"""

import pandas as pd
import numpy as np
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
OUT_PATH = DATA_DIR / "processed_orders.csv"


def load_raw():
    orders = pd.read_csv(DATA_DIR / "olist_orders_dataset.csv")
    items = pd.read_csv(DATA_DIR / "olist_order_items_dataset.csv")
    reviews = pd.read_csv(DATA_DIR / "olist_order_reviews_dataset.csv")
    customers = pd.read_csv(DATA_DIR / "olist_customers_dataset.csv")
    products = pd.read_csv(DATA_DIR / "olist_products_dataset.csv")
    payments = pd.read_csv(DATA_DIR / "olist_order_payments_dataset.csv")
    return orders, items, reviews, customers, products, payments


def build_label(orders, reviews):
    """Return-risk proxy label: 1 if canceled OR low review score."""
    review_agg = reviews.groupby("order_id")["review_score"].min().reset_index()
    df = orders.merge(review_agg, on="order_id", how="left")

    df["risk_label"] = 0
    df.loc[df["order_status"] == "canceled", "risk_label"] = 1
    df.loc[df["review_score"] <= 2, "risk_label"] = 1
    return df


def build_features(orders_labeled, items, customers, products, payments):
    # order-level aggregates from items
    item_agg = items.groupby("order_id").agg(
        order_value=("price", "sum"),
        freight_value=("freight_value", "sum"),
        n_items=("order_item_id", "count"),
        avg_item_price=("price", "mean"),
    ).reset_index()

    # dominant product category per order
    items_products = items.merge(products[["product_id", "product_category_name"]], on="product_id", how="left")
    top_cat = (
        items_products.groupby("order_id")["product_category_name"]
        .agg(lambda x: x.mode().iloc[0] if not x.mode().empty else "unknown")
        .reset_index()
        .rename(columns={"product_category_name": "main_category"})
    )

    # dominant seller per order (an order can technically have items from
    # multiple sellers - we take the most frequent one as the "primary" seller)
    primary_seller = (
        items.groupby("order_id")["seller_id"]
        .agg(lambda x: x.mode().iloc[0] if not x.mode().empty else "unknown")
        .reset_index()
        .rename(columns={"seller_id": "primary_seller_id"})
    )

    # payment aggregates
    pay_agg = payments.groupby("order_id").agg(
        n_payment_installments=("payment_installments", "max"),
        payment_value=("payment_value", "sum"),
    ).reset_index()

    df = orders_labeled.merge(item_agg, on="order_id", how="left")
    df = df.merge(top_cat, on="order_id", how="left")
    df = df.merge(primary_seller, on="order_id", how="left")
    df = df.merge(pay_agg, on="order_id", how="left")
    # NOTE: in Olist, customer_id is unique PER ORDER, not per person - a repeat
    # buyer gets a different customer_id each time. customer_unique_id is the
    # real person-level identifier, so we pull that in specifically for the
    # repeat-customer feature below.
    df = df.merge(
        customers[["customer_id", "customer_state", "customer_unique_id"]],
        on="customer_id", how="left"
    )
    df["customer_unique_id"] = df["customer_unique_id"].fillna(df["customer_id"])

    # --- timestamps: parse + sort BEFORE deriving anything time-based ---
    df["order_purchase_timestamp"] = pd.to_datetime(df["order_purchase_timestamp"], errors="coerce")
    df = df.sort_values("order_purchase_timestamp").reset_index(drop=True)

    # customer_order_count: only counts PRIOR orders (no future leakage).
    # Grouped by customer_unique_id (the real person), NOT customer_id (which
    # is unique per order and would make this always 0 - caught via a feature
    # importance of exactly zero during model evaluation).
    df["customer_order_count"] = df.groupby("customer_unique_id").cumcount()  # 0 = first order

    # --- seller_prior_risk_rate: expanding window, prior orders only ---
    df["primary_seller_id"] = df["primary_seller_id"].fillna("unknown")
    df["seller_prior_order_count"] = df.groupby("primary_seller_id").cumcount()
    seller_cum_risk = df.groupby("primary_seller_id")["risk_label"].cumsum() - df["risk_label"]
    df["seller_prior_risk_rate"] = seller_cum_risk / df["seller_prior_order_count"].replace(0, np.nan)

    # cold-start sellers (0 prior orders) get the global risk rate as a neutral prior
    global_risk_rate = df["risk_label"].mean()
    df["seller_prior_risk_rate"] = df["seller_prior_risk_rate"].fillna(global_risk_rate)

    # delivery_delay_days: only knowable AFTER delivery -> leakage for an
    # order-time model. Kept as a separate, clearly-marked column, NOT used
    # as a model input.
    df["order_estimated_delivery_date"] = pd.to_datetime(df["order_estimated_delivery_date"], errors="coerce")
    df["order_delivered_customer_date"] = pd.to_datetime(df["order_delivered_customer_date"], errors="coerce")
    df["delivery_delay_days_POST_HOC_ONLY"] = (
        df["order_delivered_customer_date"] - df["order_estimated_delivery_date"]
    ).dt.days

    # has_item_data flag: created BEFORE the column slice below, since some
    # canceled orders never got item records attached (order_value would be
    # NaN for exactly the positive class we care about most).
    df["has_item_data"] = df["order_value"].notna().astype(int)

    keep_cols = [
        "order_id", "order_purchase_timestamp", "risk_label",
        "order_value", "freight_value", "n_items", "avg_item_price",
        "main_category", "n_payment_installments", "payment_value",
        "customer_state", "customer_order_count", "has_item_data",
        "seller_prior_risk_rate", "seller_prior_order_count",
    ]
    final = df[keep_cols].copy()

    # diagnostics: how many positive-label rows would've been lost to a naive dropna?
    n_canceled = (orders_labeled["order_status"] == "canceled").sum()
    missing_value_positives = final[(final["risk_label"] == 1) & (final["order_value"].isna())]
    print(f"Canceled orders in raw data: {n_canceled}")
    print(f"Risk-label=1 rows with missing order_value (would be dropped): {len(missing_value_positives)}")

    # impute instead of dropping - missing item data often means "canceled
    # before items were attached", i.e. exactly the positive class
    final["order_value"] = final["order_value"].fillna(0)
    final["freight_value"] = final["freight_value"].fillna(0)
    final["n_items"] = final["n_items"].fillna(0)
    final["avg_item_price"] = final["avg_item_price"].fillna(0)
    final["n_payment_installments"] = final["n_payment_installments"].fillna(0)
    final["payment_value"] = final["payment_value"].fillna(0)
    final["main_category"] = final["main_category"].fillna("unknown")
    final["customer_state"] = final["customer_state"].fillna("unknown")

    # only drop rows genuinely missing the label itself
    final = final.dropna(subset=["risk_label"])

    return final


def main():
    orders, items, reviews, customers, products, payments = load_raw()
    labeled = build_label(orders, reviews)
    final = build_features(labeled, items, customers, products, payments)

    print(f"Final dataset shape: {final.shape}")
    print(f"Risk label distribution:\n{final['risk_label'].value_counts(normalize=True)}")
    print(f"Rows with imputed (missing) item data: {(final['has_item_data'] == 0).sum()}")
    print(f"Cold-start sellers (0 prior orders): {(final['seller_prior_order_count'] == 0).sum()}")

    final.to_csv(OUT_PATH, index=False)
    print(f"Saved to {OUT_PATH}")


if __name__ == "__main__":
    main()