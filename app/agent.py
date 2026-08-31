"""
agent.py
The "agent" layer that sits on top of the risk_model.pkl score.

WHAT THIS IS (be explicit about this in your README/pitch — it's your
"AI judgment: right tool in right place" answer):
  - The RISK SCORE itself comes from the LightGBM model — never the LLM.
    An LLM is never asked to predict risk, only to explain a score that
    was already computed by the classifier.
  - The ACTION is chosen by a fixed, auditable rule (score vs. threshold),
    not by the LLM. The LLM never decides what happens to an order.
  - The LLM's ONLY job is to turn SHAP feature attributions (real numbers,
    already computed) into a short, readable sentence for an ops reviewer.
    It is never given free rein to invent facts about the order.
  - DEFENSE-ONLY: the action menu below contains no action that can cancel
    an order, penalize a seller, move money, or block an account. Every
    action is either "do nothing" or "ask a human / the customer for more
    signal." This is a deliberate, track-required constraint.

FAILURE MODE: if the Claude API call fails, times out, or the API key isn't
set, this falls back to a deterministic template — the pipeline never
breaks or blocks on the LLM step. This fallback is itself part of the
demo story, not just a safety net: "right tool in the right place, and
where you chose not to rely on one" applies here too.

SETUP:
  pip install shap anthropic
  set ANTHROPIC_API_KEY as an environment variable (never commit it —
  add a .env line to .gitignore if you use one to load it).
"""

import os
import warnings
import joblib
import shap
import pandas as pd
from pathlib import Path

# Suppress the LightGBM/TreeExplainer output-format UserWarning - it's a
# harmless version-compatibility notice, not a real error, and it leaks into
# both the CLI and the Streamlit terminal log looking like something's wrong.
warnings.filterwarnings("ignore", category=UserWarning, module="shap")

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
FEATURE_COLS = [
    "order_value", "freight_value", "n_items", "avg_item_price",
    "main_category", "n_payment_installments", "payment_value",
    "customer_state", "customer_order_count", "has_item_data",
    "seller_prior_risk_rate", "seller_prior_order_count",
]

# Human-readable labels for feature names, used in both the LLM prompt and
# the fallback template so ops reviewers don't have to read raw column names.
FEATURE_LABELS = {
    "order_value": "order value",
    "freight_value": "freight/shipping cost",
    "n_items": "number of items",
    "avg_item_price": "average item price",
    "main_category": "product category",
    "n_payment_installments": "number of payment installments",
    "payment_value": "total payment value",
    "customer_state": "customer's state",
    "customer_order_count": "customer's prior order count",
    "has_item_data": "item data availability",
    "seller_prior_risk_rate": "seller's historical risk rate",
    "seller_prior_order_count": "seller's prior order count",
}

# --- FIXED, DEFENSE-ONLY ACTION MENU ---
# The agent may only ever pick ONE of these three. None of them move money,
# cancel an order, or penalize a seller unilaterally — every action either
# does nothing or asks a human/customer for more signal.
ACTIONS = {
    "no_action": "No action — proceed normally.",
    "request_confirmation": "Request delivery confirmation photo/signature from courier before releasing payout.",
    "flag_for_review": "Flag for manual review by ops team before shipment.",
}


def load_model_and_threshold():
    model = joblib.load(MODELS_DIR / "risk_model.pkl")
    with open(MODELS_DIR / "threshold.txt") as f:
        threshold = float(f.read().strip())
    return model, threshold


def decide_action(risk_score, threshold):
    """
    Fixed, auditable rule — NOT decided by the LLM. Two bands above the
    model's cost-optimal threshold: a lower band asks for lightweight
    extra confirmation, a higher band escalates to full manual review.
    Tune the escalation band as you see fit; document the numbers.
    """
    if risk_score >= threshold + 0.15:
        return "flag_for_review"
    elif risk_score >= threshold:
        return "request_confirmation"
    else:
        return "no_action"


def get_shap_top_features(model, order_row, top_n=3):
    """Returns the top_n features driving this specific order's risk score,
    by absolute SHAP value, as a list of (label, raw_value, shap_value)."""
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(order_row[FEATURE_COLS])

    # LightGBM binary classifier: shap_values may be a list [class0, class1]
    # or a single array depending on version — handle both.
    if isinstance(shap_values, list):
        sv = shap_values[1][0]
    else:
        sv = shap_values[0]

    contributions = list(zip(FEATURE_COLS, sv))
    contributions.sort(key=lambda x: abs(x[1]), reverse=True)

    top = []
    for feat, shap_val in contributions[:top_n]:
        raw_val = order_row.iloc[0][feat]
        top.append((FEATURE_LABELS.get(feat, feat), raw_val, shap_val))
    return top


def render_template_explanation(top_features):
    """Deterministic fallback — no LLM required. Used if the API call fails
    or ANTHROPIC_API_KEY isn't set. Returns ONLY the reasoning (the score,
    order ID, and action are already shown separately by the caller — no
    need to repeat them here)."""
    lines = []
    for label, raw_val, shap_val in top_features:
        direction = "increased" if shap_val > 0 else "decreased"
        display_val = round(raw_val, 2) if isinstance(raw_val, float) else raw_val
        lines.append(f"- {label} = {display_val} ({direction} risk)")
    return "\n".join(lines)


def render_llm_explanation(order_id, risk_score, top_features, action):
    """
    Calls Claude to turn the (already-computed) SHAP contributions into a
    short natural-language note for an ops reviewer. The LLM is given ONLY
    the numbers below — it is explicitly instructed not to add outside
    facts, and it never chooses the action (that's fixed by decide_action).
    Falls back to the template on any failure. Returns ONLY the reasoning —
    order ID, score, and action are displayed separately by the caller.
    """
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        return render_template_explanation(top_features)

    try:
        import anthropic
        client = anthropic.Anthropic(api_key=api_key)

        feature_lines = "\n".join(
            f"- {label}: {round(raw_val, 2) if isinstance(raw_val, float) else raw_val} "
            f"(contribution: {'+' if shap_val > 0 else ''}{shap_val:.2f})"
            for label, raw_val, shap_val in top_features
        )

        prompt = f"""You are writing a one or two sentence note for an e-commerce ops
reviewer explaining why an order was flagged by a risk model. Use ONLY the
data below. Do not invent any fact not listed here. Do not mention or
suggest an action, and do not restate the order ID or risk score - those
are already shown separately to the reviewer.

Order ID: {order_id}
Risk score: {risk_score:.2f}
Top contributing factors:
{feature_lines}

Write the note now, in plain language a non-technical ops reviewer can act on quickly."""

        response = client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=150,
            messages=[{"role": "user", "content": prompt}],
        )
        return response.content[0].text.strip()

    except Exception as e:
        # Never let a demo break on an API hiccup — fall back silently to
        # the deterministic template and keep going.
        print(f"[agent] LLM explanation failed ({e}), using template fallback.")
        return render_template_explanation(top_features)


def score_and_explain(order_row, order_id="unknown", use_llm=True):
    """
    Full pipeline for one order:
      1. model.predict_proba -> risk_score      (ML, not LLM)
      2. decide_action(risk_score)               (fixed rule, not LLM)
      3. SHAP -> top contributing features        (explainability tool, not LLM)
      4. LLM (or template) turns (3) into a readable note for humans
    """
    model, threshold = load_model_and_threshold()

    risk_score = model.predict_proba(order_row[FEATURE_COLS])[0][1]
    action = decide_action(risk_score, threshold)
    top_features = get_shap_top_features(model, order_row)

    if use_llm:
        explanation = render_llm_explanation(order_id, risk_score, top_features, action)
    else:
        explanation = render_template_explanation(top_features)

    return {
        "order_id": order_id,
        "risk_score": float(risk_score),
        "threshold": float(threshold),
        "action": action,
        "explanation": explanation,
    }


if __name__ == "__main__":
    # Quick manual test using one row from the processed dataset.
    DATA_DIR = Path(__file__).resolve().parent.parent / "data"
    df = pd.read_csv(DATA_DIR / "processed_orders.csv")

    for col in ["main_category", "customer_state"]:
        df[col] = df[col].astype("category")

    sample = df[df["risk_label"] == 1].sample(1, random_state=1)
    result = score_and_explain(sample, order_id=sample.iloc[0]["order_id"], use_llm=True)

    print(f"\nOrder: {result['order_id']}")
    print(f"Risk score: {result['risk_score']:.3f}")
    print(f"Action: {result['action']}")
    print(f"\n{result['explanation']}")