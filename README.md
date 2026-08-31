# Return-Risk Scorer

Predicts the probability that an e-commerce order will be returned/canceled, so a merchant
can flag high-risk orders before fulfillment.

## Problem
Returns and cancellations quietly eat into merchant margins. This tool scores each order
for return-risk using order, payment, and customer-history features, so merchants can
intervene (extra verification, packaging care, proactive support) on the riskiest orders only.

## Label note (read this first)
The dataset used (Olist Brazilian E-Commerce) has no direct "returned" flag. We use a
transparent **proxy label**: an order is marked risky if it was `canceled` OR received a
review score of 2 or lower. This is not ground truth — it's a reasonable, explainable
stand-in, and it's treated as such throughout this project (see `src/build_dataset.py`
for the exact logic).

## Project structure
```
data/         raw + processed CSVs (not committed — see .gitignore)
src/          feature engineering, training, scoring logic
notebooks/    EDA and experimentation
app/          Streamlit demo app
models/       saved trained model artifacts
tests/        validation scripts
```

## Setup
```bash
pip install -r requirements.txt
```

## Pipeline
1. Download the Olist dataset from Kaggle and place these CSVs in `data/`:
   - olist_orders_dataset.csv
   - olist_order_items_dataset.csv
   - olist_order_reviews_dataset.csv
   - olist_customers_dataset.csv
   - olist_products_dataset.csv
   - olist_order_payments_dataset.csv
2. Build the feature table:
   ```bash
   python src/build_dataset.py
   ```
3. (next) Train the model:
   ```bash
   python src/train_model.py
   ```
4. (next) Run the demo app:
   ```bash
   streamlit run app/app.py
   ```

## AI judgment
- **Where ML is used:** the core return-risk scoring model (trained on real order/customer/
  payment features).
- **Where ML is deliberately NOT used:** hard business-rule overrides (e.g. always flag
  orders above a fixed value threshold) are kept as explicit, auditable rules rather than
  learned behavior — compliance-sensitive decisions should be inspectable, not probabilistic.

## Known limitations & failure handling
(to be filled in as we build — document real failures and how they were handled)
