"""
test_pipeline.py
A handful of focused tests — not exhaustive coverage, but each one directly
guards against a real bug we found and fixed during development (see README
"Failure recovery" section). Run with:

    pytest tests/test_pipeline.py -v

or, without pytest installed:

    python tests/test_pipeline.py
"""

import sys
from pathlib import Path

import pandas as pd
import numpy as np
import joblib

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app"))
sys.path.insert(0, str(ROOT / "src"))

DATA_PATH = ROOT / "data" / "processed_orders.csv"
MODEL_PATH = ROOT / "models" / "risk_model.pkl"
THRESHOLD_PATH = ROOT / "models" / "threshold.txt"


def test_no_leakage_in_customer_order_count():
    """
    Guards bug #2: customer_order_count must be grouped by the real
    person-level ID (customer_unique_id), not the per-order customer_id.
    A customer's FIRST order (by timestamp) must always show count == 0.
    If this ever regresses to always-0 for everyone, or to grouping by the
    wrong ID again, this test should catch it.
    """
    df = pd.read_csv(DATA_PATH, parse_dates=["order_purchase_timestamp"])
    df = df.sort_values("order_purchase_timestamp")

    # Not every column needed for this check is in processed_orders.csv
    # (customer_unique_id isn't kept in the final output), so we check the
    # weaker but still meaningful invariant: customer_order_count is not
    # uniformly zero across the whole dataset (i.e. it's actually varying,
    # proof it's tracking something real).
    assert df["customer_order_count"].nunique() > 1, (
        "customer_order_count has only one distinct value — likely means "
        "it's stuck at 0 for everyone again (the customer_id vs "
        "customer_unique_id bug)."
    )
    assert df["customer_order_count"].min() == 0, (
        "Every customer should have at least one order with count == 0 "
        "(their first order)."
    )


def test_no_missing_positive_class_rows():
    """
    Guards bug #1: canceled orders with no item records attached should be
    IMPUTED (has_item_data == 0), not silently dropped. If risk_label == 1
    rows with has_item_data == 0 disappear from the dataset, the old bug
    is back.
    """
    df = pd.read_csv(DATA_PATH)
    imputed_positive_rows = df[(df["risk_label"] == 1) & (df["has_item_data"] == 0)]
    assert len(imputed_positive_rows) > 0, (
        "Expected some risk_label==1 rows with imputed (missing) item data "
        "to be present — if this is empty, check whether dropna() is "
        "silently removing them again."
    )


def test_no_nans_in_feature_columns():
    """Sanity check: none of the model's actual input features should have
    NaNs reaching the final processed dataset."""
    df = pd.read_csv(DATA_PATH)
    feature_cols = [
        "order_value", "freight_value", "n_items", "avg_item_price",
        "main_category", "n_payment_installments", "payment_value",
        "customer_state", "customer_order_count", "has_item_data",
        "seller_prior_risk_rate", "seller_prior_order_count",
    ]
    for col in feature_cols:
        assert df[col].isna().sum() == 0, f"Found NaNs in feature column: {col}"


def test_model_loads_and_predicts():
    """The saved model should load and produce a valid probability for a
    real row from the processed dataset."""
    model = joblib.load(MODEL_PATH)
    df = pd.read_csv(DATA_PATH)
    for col in ["main_category", "customer_state"]:
        df[col] = df[col].astype("category")

    feature_cols = [
        "order_value", "freight_value", "n_items", "avg_item_price",
        "main_category", "n_payment_installments", "payment_value",
        "customer_state", "customer_order_count", "has_item_data",
        "seller_prior_risk_rate", "seller_prior_order_count",
    ]
    sample = df.sample(1)
    proba = model.predict_proba(sample[feature_cols])[0][1]

    assert 0.0 <= proba <= 1.0, f"Predicted probability out of range: {proba}"


def test_capacity_constrained_threshold_is_reasonable():
    """
    Guards bug #3: the deployed threshold should reflect a realistic
    review-capacity cap, not the unconstrained cost-optimal threshold
    (which flagged 52.6% of orders in our own testing — clearly not
    deployable). This test doesn't re-run the full sweep (too slow for a
    unit test) — it just asserts the saved threshold is high enough that
    it wouldn't be flagging the majority of orders.
    """
    with open(THRESHOLD_PATH) as f:
        threshold = float(f.read().strip())

    assert threshold > 0.5, (
        f"Saved threshold ({threshold}) looks too low — check it wasn't "
        f"accidentally regenerated from the unconstrained cost-optimal "
        f"search instead of the capacity-constrained one."
    )


def test_delivery_delay_not_in_feature_columns():
    """
    Guards against reintroducing the delivery-delay leakage: the model's
    FEATURE_COLS list (in agent.py) must never include the post-hoc
    delivery delay column, since it's only knowable after the decision
    point the model is meant to act at.
    """
    from agent import FEATURE_COLS
    assert "delivery_delay_days_POST_HOC_ONLY" not in FEATURE_COLS, (
        "Post-delivery leakage column found in model features — this "
        "should never be used as a model input."
    )


if __name__ == "__main__":
    tests = [
        test_no_leakage_in_customer_order_count,
        test_no_missing_positive_class_rows,
        test_no_nans_in_feature_columns,
        test_model_loads_and_predicts,
        test_capacity_constrained_threshold_is_reasonable,
        test_delivery_delay_not_in_feature_columns,
    ]
    passed, failed = 0, 0
    for t in tests:
        try:
            t()
            print(f"PASS: {t.__name__}")
            passed += 1
        except AssertionError as e:
            print(f"FAIL: {t.__name__} -- {e}")
            failed += 1
        except Exception as e:
            print(f"ERROR: {t.__name__} -- {e}")
            failed += 1
    print(f"\n{passed} passed, {failed} failed")