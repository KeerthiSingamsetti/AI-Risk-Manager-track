"""
score_cli.py
Command-line version of the risk scorer - same pipeline as the Streamlit app,
useful for quick checks, scripting, or a terminal-based demo moment.

USAGE:
  python src/score_cli.py                        -> scores one random order
  python src/score_cli.py --risky                -> scores a random risky-labeled order
  python src/score_cli.py --safe                 -> scores a random safe-labeled order
  python src/score_cli.py --order-id <id>         -> scores a specific order by ID
  python src/score_cli.py --no-llm                -> forces the template explanation (no API call)
"""

import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="shap")

import argparse
import sys
from pathlib import Path

import pandas as pd

# allow `import agent` when run from repo root as `python src/score_cli.py`
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))
from agent import score_and_explain, ACTIONS  # noqa: E402

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def load_data():
    df = pd.read_csv(DATA_DIR / "processed_orders.csv")
    for col in ["main_category", "customer_state"]:
        df[col] = df[col].astype("category")
    return df


def main():
    parser = argparse.ArgumentParser(description="Score an order from the command line.")
    parser.add_argument("--order-id", type=str, default=None, help="Specific order_id to score")
    parser.add_argument("--risky", action="store_true", help="Pick a random order with risk_label == 1")
    parser.add_argument("--safe", action="store_true", help="Pick a random order with risk_label == 0")
    parser.add_argument("--no-llm", action="store_true", help="Skip the LLM call, use the template explanation")
    args = parser.parse_args()

    df = load_data()

    if args.order_id:
        order_row = df[df["order_id"] == args.order_id].head(1)
        if order_row.empty:
            print(f"Order ID '{args.order_id}' not found in processed_orders.csv")
            return
    elif args.risky:
        order_row = df[df["risk_label"] == 1].sample(1)
    elif args.safe:
        order_row = df[df["risk_label"] == 0].sample(1)
    else:
        order_row = df.sample(1)

    order_id = order_row.iloc[0]["order_id"]
    true_label = order_row.iloc[0]["risk_label"]

    result = score_and_explain(order_row, order_id=order_id, use_llm=not args.no_llm)

    print("=" * 60)
    print(f"ORDER:        {result['order_id']}")
    print(f"Ground truth: {'RISK (proxy label)' if true_label == 1 else 'no risk (proxy label)'} — not used by the model")
    print(f"Threshold: {result['threshold']:.2f} | Score: {result['risk_score']:.2f} -> {ACTIONS[result['action']]}")
    print("-" * 60)
    print("Why:")
    print(result["explanation"])
    print("=" * 60)


if __name__ == "__main__":
    main()