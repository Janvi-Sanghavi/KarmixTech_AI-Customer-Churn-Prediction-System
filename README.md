# Customer Churn Prediction System

Predicts which customers are about to stop using the service, then turns those
predictions into a ranked retention list.

## Run it

```bash
pip install -r requirements.txt
```

Two equivalent versions — same logic, same numbers:

```bash
python churn_prediction.py
```

```bash
jupyter notebook Customer_Churn_Prediction.ipynb
```

The script writes charts to `charts/` and never blocks; the notebook draws them
inline and narrates each step. `_build_nb.py` regenerates the notebook.

Everything is self-contained — the script generates its own 7,000-customer
telecom-style dataset, so there is nothing to download.

## What it does

1. **Dataset** — 14 features (contract, tenure, charges, support calls, late
   payments, satisfaction, usage, demographics) with churn driven by a latent
   log-odds model plus noise, so the ceiling is realistic rather than perfect.
   Missing values are injected on purpose.
2. **EDA** — churn rate by contract, internet service and payment method, plus
   how churn decays with tenure.
3. **Preprocessing** — a `ColumnTransformer` inside the `Pipeline`: median/mode
   imputation, scaling, one-hot encoding. Fitting happens inside each CV fold,
   so nothing leaks from test into train. `customer_id` is dropped.
4. **Models** — Logistic Regression, Random Forest and Gradient Boosting, all
   class-weighted, compared by 5-fold CV ROC-AUC and held-out ROC-AUC/PR-AUC.
5. **Threshold** — 0.5 is the wrong cut when a missed churner costs $320 and a
   wasted retention offer costs $80. The script sweeps thresholds and picks the
   one minimising expected cost (~0.36), which trades precision for recall.
6. **Explanation** — permutation importance on the test set (drop in ROC-AUC
   when a column is shuffled), which works across all three model types.
7. **Scoring** — every customer gets a churn probability, a Low/Medium/High
   risk band, and monthly revenue at risk (probability × monthly charges) so
   the retention team ranks by money, not just by odds.

## Results

| Model | CV ROC-AUC | Test ROC-AUC | Test PR-AUC |
|---|---|---|---|
| Logistic Regression | 0.830 | **0.836** | **0.712** |
| Gradient Boosting | 0.817 | 0.830 | 0.691 |
| Random Forest | 0.815 | 0.829 | 0.689 |

At the cost-optimal threshold the best model catches **89% of churners** at 49%
precision, cutting expected retention cost from $53.7k to $46.8k on the test set.

Risk bands separate cleanly — High band churns at 61%, Low band at 6%.
Top drivers: contract type, tenure, monthly charges, support calls.

## Outputs

| File | Contents |
|---|---|
| `customers.csv` | The generated dataset |
| `churn_scores.csv` | Every customer with probability, risk band, revenue at risk |
| `churn_model.joblib` | Fitted pipeline + tuned threshold + model name |
| `Customer_Churn_Prediction.ipynb` | Narrated notebook version (20 code + 20 markdown cells) |
| `charts/*.png` | Six figures: churn overview, drivers, ROC/PR curves, confusion matrix, threshold sweep, feature importance |

## Using the model

```python
import joblib, pandas as pd

bundle = joblib.load("churn_model.joblib")
proba = bundle["pipeline"].predict_proba(new_customers_df)[:, 1]
flag = proba >= bundle["threshold"]
```

`new_customers_df` needs the same 14 feature columns; the pipeline handles
imputation, scaling and encoding itself.

## Notes and limits

- The data is synthetic. Swap in a real export with the same column names and
  the rest of the pipeline runs unchanged.
- Class weighting improves ranking but leaves probabilities uncalibrated —
  they are reliable for *ordering* customers, not as literal churn odds. Wrap
  the pipeline in `CalibratedClassifierCV` if you need true probabilities.
- The split is random, not time-based. On real data, train on an earlier period
  and test on a later one so the evaluation matches how it will be deployed.
