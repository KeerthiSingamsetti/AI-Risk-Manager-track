# Return-Risk Scorer

**Razorpay AI Buildthon — AI Risk Manager track**

A working return/cancellation-risk scorer for e-commerce orders, built on the
Olist Brazilian E-Commerce Public Dataset. Given an order at the moment it's
placed, the system produces a risk score, a fixed defense-only recommended
action, and a plain-language explanation grounded in the model's actual
feature attributions.

---

## The problem

Returns, cancellations, and chargebacks quietly eat merchant margin. Most
teams either (a) do nothing until the loss has already happened, or (b) flag
everything and drown their ops team in manual reviews. The goal here is a
model that ranks orders by risk *before* shipment, so a merchant can act
selectively — request extra confirmation on borderline orders, escalate the
clearly risky ones, and leave the rest alone.

## The label — and why it's a proxy, not ground truth

Olist has no explicit "this order was returned" flag. We built a **risk
proxy label**:

```
risk_label = 1 if order_status == 'canceled' OR review_score <= 2
risk_label = 0 otherwise
```

This is a reasonable, explainable stand-in — cancellations are direct
losses, and a 1-2 star review strongly correlates with a return/refund
request even when Olist doesn't record the return itself. But it's not
perfect: a bad review can also mean a defective product or poor
communication that had nothing to do with order-time risk factors. We say
this openly rather than hide it, because it directly affects how to read
the model's precision/recall — the model is being asked to predict a noisy
proxy, not a clean ground truth, and its numbers should be read with that in
mind.

## Decision point: order time, not delivery time

The model scores risk **at the moment the order is placed** — the point
where a merchant could still act (hold shipment, request confirmation,
flag for review). Any feature only knowable *after* delivery (e.g. how late
the delivery ended up being) is deliberately excluded from the model, even
though it's mildly predictive, because using it would mean training a model
that only "predicts" things that have already happened by the time you'd
want to act on them.

## Architecture

```
Raw Olist CSVs
      |
      v
build_dataset.py  ->  processed_orders.csv   (labeling + leakage-safe features)
      |
      v
train_model.py    ->  risk_model.pkl          (LightGBM, time-based split,
                       threshold.txt           cost-optimal thresholding)
      |
      v
agent.py          ->  score_and_explain()      (SHAP explainability +
                                                 fixed-rule action +
                                                 LLM-narrated explanation,
                                                 with template fallback)
      |
      +--> app.py         (Streamlit demo UI)
      +--> score_cli.py   (terminal interface)
```

**Why this split, not "just use an LLM for everything":**
- The **risk score** comes only from LightGBM — a classifier gives a
  calibrated, measurable probability with real precision/recall on a
  held-out set. An LLM guessing risk from a prompt would be unmeasurable
  and non-reproducible.
- The **action** (no action / request confirmation / flag for review) is
  chosen by a fixed, auditable threshold rule — a **policy gateway**, not
  the LLM. This keeps the system deterministic and auditable, and is part
  of what keeps it strictly defense-only (see below).
- The **LLM's only job** is to turn already-computed SHAP feature
  attributions into a short, readable note for an ops reviewer. It's given
  only real numbers and explicitly told not to invent facts, and it never
  touches the score or the action.
- If the LLM call fails, times out, or no API key is set, the pipeline
  **falls back to a deterministic template automatically** — the system
  never breaks or blocks on the LLM step.

## Defense-only, by design

The agent's action menu is fixed to exactly three options, none of which
can move money, cancel an order, or penalize a seller unilaterally:

| Action | What it does |
|---|---|
| No action | Proceed normally |
| Request confirmation | Ask for delivery confirmation photo/signature before releasing payout |
| Flag for review | Route to a human for manual review before shipment |

## Audit trail

Every scoring decision — from the CLI or the app — is appended to
`logs/audit_log.csv` with a timestamp, order ID, risk score, threshold,
action, and the top contributing factors. This is the accountability
record: anyone can later answer "why did the system do X for order Y" by
reading a log line, without re-running anything. The log file itself is
gitignored (it's generated output, not source), but the `logs/` folder is
created automatically on first run.

## Honest metrics (time-based split, held-out test set)

Test set = most recent 20% of orders by purchase date — never seen during
training, so these numbers reflect genuinely unseen future orders, not a
random shuffle that could leak seller/customer patterns across the split.

| Metric | Value |
|---|---|
| PR-AUC (average precision) | 0.239 |
| Base rate (random baseline) | 14.8% |
| Precision @ 10% review capacity | 25.9% |
| Recall @ 10% review capacity | 23.2% |

**Cost comparison** (false-negative cost = order value, false-positive cost
= flat R$15 manual-review cost — both are stated assumptions, tune them to
your real ops cost):

| Policy | Expected cost |
|---|---|
| Flag nothing | R$ 356,058.55 |
| Flag everything | R$ 298,335.00 |
| Model, unconstrained threshold (flags 52.6% of orders) | R$ 222,228.34 |
| **Model, capacity-constrained (flags ~10% of orders) — deployed** | **R$ 265,636.50** |

We deploy the capacity-constrained threshold, not the unconstrained one,
because the unconstrained optimum flags over half of all orders for manual
review — mathematically cheaper, but not something any real ops team could
act on. See "Failure recovery" below for how we caught this.

**Cost vs. review-capacity curve** (what the model achieves at different
assumed team sizes):

| Flag rate cap | Actual flag rate | Recall | Expected cost |
|---|---|---|---|
| 5% | 4.7% | 14.0% | R$ 300,364.68 |
| **10% (deployed)** | **9.9%** | **23.2%** | **R$ 265,636.50** |
| 15% | 14.6% | 29.2% | R$ 253,111.63 |
| 20% | 18.8% | 34.8% | R$ 243,781.41 |
| 30% | 29.3% | 46.0% | R$ 231,981.33 |

Gains flatten noticeably past 20% capacity — a useful data point if
justifying a larger review team.

## Feature importance

`seller_prior_order_count` and `seller_prior_risk_rate` rank among the top
drivers of the model's predictions — both computed as **expanding windows**
(each order only sees that seller's history from strictly prior orders,
sorted by timestamp), so a seller's future track record never leaks
backward into past predictions. Cold-start sellers (no prior orders — about
3,086 of them) get the global training risk rate as a neutral prior.

## Failure recovery — three real bugs, caught and fixed

**1. Silently dropped positive-class rows.** The original feature-build
used `dropna()` on `order_value`, which is `NaN` for orders that were
canceled before any item record was ever attached — exactly the risk class
we care about most. This silently discarded **669 of ~14,700 positive-label
rows (4.6%)**. Fixed by imputing (`order_value = 0`, with a `has_item_data`
flag) instead of dropping, and printing a diagnostic count on every build
so this never regresses silently again.

**2. A zero-importance feature revealed a dataset-schema mistake.**
`customer_order_count` showed exactly zero feature importance after
training — not low, zero. Investigating why led to a known Olist quirk:
`customer_id` is unique *per order*, not per person; the real
person-level identifier is `customer_unique_id`. The feature was
grouping by the wrong ID and was therefore always computing `0` for every
row. Fixed by regrouping on `customer_unique_id`; the feature now shows
real (if modest) importance.

**3. Cost-optimal threshold wasn't operationally viable.** Minimizing
expected cost with no other constraint picked a threshold that flagged
**52.6% of all orders** for manual review — mathematically optimal, but no
real ops team could act on it. Added a capacity constraint (`MAX_FLAG_RATE`)
so the threshold search only considers policies that flag a realistic
share of order volume (deployed at 10%), and report both numbers side by
side rather than picking one and hiding the other.

## Known limitations

- The risk label is a proxy (see above) — not verified ground truth for
  returns.
- PR-AUC of 0.239 is a real but modest lift over the 0.148 base rate
  (~1.6x) — the model ranks meaningfully better than chance, not perfectly.
- `REVIEW_COST` (R$15) and `MAX_FLAG_RATE` (10%) are stated assumptions
  about ops cost and team capacity — tune to a real merchant's numbers.
- Cold-start sellers/customers fall back to a global average risk rate.

## Setup

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Drop the 6 Olist CSVs into data/

# 3. Build the dataset
python src/build_dataset.py

# 4. Train the model
python src/train_model.py

# 5a. Run the Streamlit app
streamlit run app/app.py

# 5b. Or use the CLI
python src/score_cli.py --risky
python src/score_cli.py --order-id <some_order_id>
```

Optional: set `ANTHROPIC_API_KEY` as an environment variable to enable
LLM-narrated explanations. Without it, the system automatically falls back
to a deterministic template — no functionality is lost, only the polish of
the wording.

## Project structure

```
return-risk-scorer/
|-- data/                    (Olist CSVs + processed_orders.csv, gitignored)
|-- src/
|   |-- build_dataset.py     (labeling, leakage-safe feature engineering)
|   |-- train_model.py       (LightGBM training, cost-optimal thresholding)
|   +-- score_cli.py         (terminal interface)
|-- app/
|   |-- agent.py             (SHAP explainer + policy gateway + LLM narration)
|   +-- app.py               (Streamlit demo UI)
|-- models/                  (risk_model.pkl, threshold.txt - generated)
|-- logs/                    (audit_log.csv - generated, gitignored)
|-- .streamlit/
|   +-- config.toml          (app theme)
|-- notebooks/
|-- tests/
|   +-- test_pipeline.py     (6 tests, each guarding a documented bug fix)
|-- requirements.txt
+-- README.md
```
