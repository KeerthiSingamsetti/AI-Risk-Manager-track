"""
app.py
Streamlit demo for the return-risk scorer.

Two tabs:
  1. "Score an order"     - pick/search a real order, see score -> action ->
                             SHAP-grounded explanation end to end.
  2. "Model performance"  - the honest metrics story: PR-AUC, cost vs.
                             baselines, and the flag-rate/capacity curve.

Run with:
    streamlit run app/app.py
"""

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# allow `import agent` when run via `streamlit run app/app.py`
sys.path.insert(0, str(Path(__file__).resolve().parent))
from agent import (
    score_and_explain, FEATURE_COLS, FEATURE_LABELS, ACTIONS,
    load_model_and_threshold, get_shap_top_features,
)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

st.set_page_config(page_title="Return-Risk Scorer", page_icon="🛡️", layout="wide")

# ---------------------------------------------------------------------------
# Global styling — one place for spacing/card look, so every section matches
# ---------------------------------------------------------------------------
st.markdown("""
<style>
    .block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1100px; }
    div[data-testid="stMetric"] {
        background-color: #F4F6F9;
        border: 1px solid #E5E9F0;
        border-radius: 10px;
        padding: 14px 18px;
    }
    .action-badge {
        display: inline-block;
        padding: 10px 18px;
        border-radius: 8px;
        font-size: 1.05rem;
        font-weight: 600;
        margin: 8px 0 4px 0;
    }
    .badge-green  { background-color: #E7F6EC; color: #1E7A3C; border: 1px solid #B7E4C7; }
    .badge-yellow { background-color: #FFF6E0; color: #8A6300; border: 1px solid #F5D98A; }
    .badge-red    { background-color: #FDECEC; color: #B3261E; border: 1px solid #F3B8B5; }
    .section-label {
        text-transform: uppercase;
        letter-spacing: 0.06em;
        font-size: 0.75rem;
        color: #6B7280;
        font-weight: 600;
        margin-bottom: 4px;
    }
    .threshold-line {
        font-size: 0.9rem;
        color: #4B5563;
        margin-top: -6px;
    }
    hr { margin: 1.2rem 0; }
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_data():
    df = pd.read_csv(DATA_DIR / "processed_orders.csv")
    for col in ["main_category", "customer_state"]:
        df[col] = df[col].astype("category")
    return df


@st.cache_resource
def load_model():
    return load_model_and_threshold()


ACTION_BADGE_CLASS = {
    "no_action": "badge-green",
    "request_confirmation": "badge-yellow",
    "flag_for_review": "badge-red",
}
ACTION_EMOJI = {
    "no_action": "🟢",
    "request_confirmation": "🟡",
    "flag_for_review": "🔴",
}

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
header_l, header_r = st.columns([3, 1])
with header_l:
    st.title("🛡️ Return-Risk Scorer")
    st.caption("Razorpay AI Buildthon · AI Risk Manager track · built on the Olist Brazilian E-Commerce dataset")
with header_r:
    st.markdown(
        "<div style='text-align:right; padding-top: 18px; color:#6B7280; font-size:0.85rem;'>"
        "Defense-only · No auto-cancel or auto-charge actions</div>",
        unsafe_allow_html=True,
    )

st.divider()

tab1, tab2 = st.tabs(["📦  Score an order", "📊  Model performance"])

# ---------------------------------------------------------------------------
# TAB 1: Score an order
# ---------------------------------------------------------------------------
with tab1:
    df = load_data()
    model, threshold = load_model()

    with st.container(border=True):
        st.markdown("<div class='section-label'>Pick an order</div>", unsafe_allow_html=True)
        col_a, col_b, col_c = st.columns([3, 1, 1])

        with col_a:
            order_id = st.selectbox(
                "Search by order ID",
                options=df["order_id"].tolist(),
                index=0,
                label_visibility="collapsed",
            )
        with col_b:
            if st.button("🎲 Random risky", use_container_width=True):
                st.session_state["forced_order_id"] = df[df["risk_label"] == 1].sample(1).iloc[0]["order_id"]
        with col_c:
            if st.button("🎲 Random safe", use_container_width=True):
                st.session_state["forced_order_id"] = df[df["risk_label"] == 0].sample(1).iloc[0]["order_id"]

    if "forced_order_id" in st.session_state:
        order_id = st.session_state["forced_order_id"]

    order_row = df[df["order_id"] == order_id].head(1)

    if order_row.empty:
        st.warning("Order not found.")
    else:
        st.write("")
        left, right = st.columns([1, 1], gap="large")

        with left:
            with st.container(border=True):
                st.markdown("<div class='section-label'>Order features</div>", unsafe_allow_html=True)
                display_df = order_row[FEATURE_COLS].T.reset_index()
                display_df.columns = ["Feature", "Value"]
                display_df["Feature"] = display_df["Feature"].map(lambda f: FEATURE_LABELS.get(f, f))
                display_df["Value"] = display_df["Value"].apply(
                    lambda v: round(v, 2) if isinstance(v, float) else v
                )
                st.dataframe(display_df, hide_index=True, use_container_width=True, height=380)

        with right:
            with st.container(border=True):
                st.markdown("<div class='section-label'>Risk assessment</div>", unsafe_allow_html=True)
                use_llm = st.toggle("Use LLM for explanation", value=True,
                                     help="Falls back to a deterministic template automatically if unavailable")

                with st.spinner("Scoring order..."):
                    result = score_and_explain(order_row, order_id=order_id, use_llm=use_llm)

                score = result["risk_score"]
                action = result["action"]

                m1, m2 = st.columns(2)
                m1.metric("Risk score", f"{score:.2f}")
                m2.metric("Threshold", f"{threshold:.2f}")
                st.progress(min(score, 1.0))

                badge_class = ACTION_BADGE_CLASS[action]
                st.markdown(
                    f"<div class='action-badge {badge_class}'>{ACTION_EMOJI[action]} {ACTIONS[action]}</div>",
                    unsafe_allow_html=True,
                )
                st.markdown(
                    f"<div class='threshold-line'>Score {score:.2f} vs. threshold {threshold:.2f}</div>",
                    unsafe_allow_html=True,
                )

        st.write("")
        chart_col, note_col = st.columns([1, 1], gap="large")

        with chart_col:
            with st.container(border=True):
                st.markdown("<div class='section-label'>Why this score — top SHAP contributions</div>", unsafe_allow_html=True)
                top_features = get_shap_top_features(model, order_row)
                shap_df = pd.DataFrame(
                    [(FEATURE_LABELS.get(f, f) if isinstance(f, str) else f, round(v, 3)) for f, raw, v in top_features],
                    columns=["Feature", "SHAP contribution"],
                )
                st.bar_chart(shap_df.set_index("Feature"), color="#2563EB")

        with note_col:
            with st.container(border=True):
                st.markdown("<div class='section-label'>Explanation for ops</div>", unsafe_allow_html=True)
                st.info(result["explanation"])
                true_label = order_row.iloc[0]["risk_label"]
                st.caption(
                    f"Ground-truth proxy label: **{'risk' if true_label == 1 else 'no risk'}** "
                    "— shown for demo transparency only, never used by the model."
                )

# ---------------------------------------------------------------------------
# TAB 2: Model performance
# ---------------------------------------------------------------------------
with tab2:
    st.markdown("<div class='section-label'>Honest metrics, including false-positive cost</div>", unsafe_allow_html=True)
    st.caption(
        "Time-based split — train on the earliest 80% of orders, test on the most recent 20% — "
        "so these numbers reflect genuinely unseen, future orders, not a random shuffle."
    )

    with st.container(border=True):
        c1, c2, c3 = st.columns(3)
        c1.metric("Flag nothing (baseline)", "R$ 356,058", "money lost", delta_color="inverse")
        c2.metric("Flag everything (baseline)", "R$ 298,335", "review cost", delta_color="inverse")
        c3.metric("Model @ 10% capacity (deployed)", "R$ 265,636", "-25% vs flag-nothing")

    st.write("")

    with st.container(border=True):
        st.markdown("<div class='section-label'>Precision / recall on held-out test set</div>", unsafe_allow_html=True)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("PR-AUC", "0.239")
        m2.metric("Precision @ 10% cap", "25.9%")
        m3.metric("Recall @ 10% cap", "23.2%")
        m4.metric("Base rate (random)", "14.8%")
        st.caption(
            "At the deployed threshold: of flagged orders, 25.9% are truly at-risk — "
            "roughly 1.75x the 14.8% you'd get flagging randomly. Of all truly at-risk "
            "orders, 23.2% are caught within that same review budget."
        )

    st.write("")

    with st.container(border=True):
        st.markdown("<div class='section-label'>Cost vs. review capacity</div>", unsafe_allow_html=True)
        st.caption("What the model achieves at different assumed ops-team review capacities:")

        capacity_data = pd.DataFrame({
            "Flag rate cap": ["5%", "10%", "15%", "20%", "30%"],
            "Actual flag rate": ["4.7%", "9.9%", "14.6%", "18.8%", "29.3%"],
            "Recall": ["14.0%", "23.2%", "29.2%", "34.8%", "46.0%"],
            "Expected cost (R$)": [300364.68, 265636.50, 253111.63, 243781.41, 231981.33],
        })
        cc1, cc2 = st.columns([1, 1])
        with cc1:
            st.dataframe(capacity_data, hide_index=True, use_container_width=True)
        with cc2:
            st.bar_chart(capacity_data.set_index("Flag rate cap")["Expected cost (R$)"], color="#2563EB")

        st.caption(
            "We deploy at the **10% cap**: catches 23.2% of at-risk orders at a review load "
            "one ops team can realistically sustain. We rejected the *unconstrained* "
            "cost-optimal threshold (R$222,228) because it flags 52.6% of all orders — "
            "cheaper on paper, not deployable in practice. Gains also flatten noticeably past 20%."
        )

    st.write("")

    with st.container(border=True):
        st.markdown("<div class='section-label'>Feature importance</div>", unsafe_allow_html=True)
        st.caption(
            "`seller_prior_order_count` and `seller_prior_risk_rate` — both leakage-safe, "
            "computed only from orders strictly prior to the one being scored — are among "
            "the top drivers, confirming seller history matters more than raw order size."
        )