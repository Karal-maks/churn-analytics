# Customer Churn Analytics

Churn prediction on a UK online retailer's transaction history, built end to end: Postgres/SQL feature engineering, a time-split evaluation with customer-level bootstrap intervals, a cost-based decision analysis, SHAP explanations, a clearly labelled A/B-test simulation, and a Streamlit app, with Docker and CI.

> **What this is not:** the data is observational and contains no experiment, so nothing here shows that a retention offer works. The A/B section is a simulation with assumed effects.

## The question

Among customers who bought in the last 180 days, who will not buy again in the next 90 days?

- Data: [UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii) (UK online retailer, 2009-12-01 to 2011-12-09). 1,044,848 rows loaded, 5,942 customers; 235,287 rows have no customer ID and are excluded. Cancellations, non-positive quantities or prices, and non-product lines (postage, fees, adjustments) are removed in SQL. The two Excel sheets overlap in December 2010, and the loader removes the overlap.
- Setup: 16 monthly snapshot dates (2010-06-01 to 2011-09-01). Features use only invoices **before** the snapshot, and the label looks at the **next 90 days**. This gives 47,933 customer-snapshot rows (5,212 customers) with an overall churn rate of 0.509; per-snapshot churn ranges from 0.38 to 0.62.
- Features (15): recency, tenure, order counts (total, 90d, 30d), spend (total, 90d, previous 90d), average order value, average and spread of the gap between orders, recency relative to the customer's usual gap, number of distinct products, returns, UK flag. Calendar month is deliberately excluded because two years of data would let the model memorize seasonality.

## Architecture

```mermaid
flowchart LR
    X["UCI Excel"] --> C["CSV"] --> P[("PostgreSQL: raw_transactions")]
    P --> S["SQL: purchases, invoices, snapshot labels and features"]
    S --> M["Models: recency rule, logistic regression, LightGBM"]
    M --> R["results/: metrics, SHAP, A/B simulation"]
    M --> D["demo/: model and held-out snapshots"]
    D --> A["Streamlit app (Docker)"]
```

## Evaluation design

| Set | Snapshots | Rows | Churn rate |
|---|---|---|---|
| Train | 8 (through 2011-01-01) | 23,987 | 0.502 |
| Validation | 2011-04, 2011-05 | 6,346 | 0.542 |
| Test | 2011-08, 2011-09 | 5,534 | 0.418 |

Four snapshots (Feb, Mar, Jun, Jul 2011) are deliberately unused, so no 90-day label window overlaps across sets (checked by an assertion and a test). Hyperparameters were tuned on validation only, from a small fixed grid, and the test set was scored once. Customers appear in many snapshots, so all intervals are 95% bootstrap intervals resampled by **customer** (1,000 resamples).

## Results

| Model | Validation AUROC | Test AUROC [95% CI] | Test PR-AUC | Test Brier |
|---|---|---|---|---|
| Recency rule | 0.692 | 0.663 [0.645, 0.680] | 0.577 | n/a |
| Logistic regression | 0.770 | 0.769 [0.753, 0.784] | 0.673 | 0.193 |
| LightGBM, original features | 0.767 | 0.757 [0.740, 0.772] | 0.658 | 0.199 |
| **LightGBM, engineered features (primary)** | 0.773 | **0.769 [0.752, 0.784]** | 0.672 | 0.197 |

The test base rate is 0.418. Paired AUROC differences for the primary model: **+0.106** over the recency rule [+0.088, +0.124]; **+0.012** over LightGBM on the original features [+0.007, +0.018]; and **−0.001** against logistic regression [−0.005, +0.004], a tie. The simpler model matches the primary model, which was declared in advance and kept as primary. Test AUROC is stable across the two snapshots (0.774 in August, 0.765 in September).

### Calibration

![Reliability](results/reliability.png)

The model ranks well but over-predicts churn on the test period: mean predicted 0.474 against 0.418 observed (the lowest-risk decile is predicted at 0.105 and observed at 0.049). Sigmoid recalibration fitted on validation made it **worse** (Brier 0.2014 against 0.1966 raw), because the validation period had a much higher churn rate (0.542). Raw scores are reported, and they should be read as rankings and not as probabilities. Calibration would need recent labelled data, which arrives 90 days late in this problem.

### Decision analysis

Offering a customer an incentive pays off when the customer would have churned. With r = offer cost / (save probability x value of keeping a churner), flagging a customer has net benefit (churned - r), in units of save probability x value. Thresholds were chosen on validation and applied once to test.

| r | Model | Best simple policy | Difference [95% CI] |
|---|---|---|---|
| 0.2 | 0.240 | 0.218 (offer all) | +0.022 [+0.018, +0.026] |
| 0.3 | 0.164 | 0.118 (offer all) | +0.045 [+0.040, +0.051] |
| 0.4 | 0.103 | 0.018 (offer all) | +0.085 [+0.077, +0.093] |
| 0.5 | 0.043 | 0 (offer nobody) | +0.043 [+0.029, +0.056] |
| 0.6 | 0.016 | 0 (offer nobody) | +0.016 [+0.005, +0.025] |
| 0.7 | -0.005 | 0 (offer nobody) | -0.005 [-0.013, +0.003] |

The model's advantage is clear for r up to 0.6 and gone at 0.7, partly because the thresholds were chosen on a higher-churn validation period. The comparison against the best simple policy was added after the first results, because the original table compared only against offering everyone, which is the wrong yardstick at high r.

![Decision curve](results/decision_curve.png)

### What the model relies on

![SHAP importance](results/shap_importance.png)

Mean |SHAP| on the test set shows the model relies mostly on purchase rhythm and order count: gap variability and total orders account for about 44% of attributed magnitude, and about 55% with the average gap between orders added. The variability feature is undefined for customers with fewer than three orders (28% of test rows, churn rate 0.645 against 0.329 for the rest). Those rows get a consistent push toward churn and supply 17.5% of the feature's total |SHAP|; the other 82.5% comes from customers with at least three orders, where a more irregular rhythm is associated with higher risk. Because the rhythm, frequency and spending features are correlated, the attribution between them is not unique. Recency matters less once these features are included, and `frequency_30d` was never used by the model. These are associations, not causes, so they should not be read as levers. A logistic regression cross-check agrees on the broad pattern but its coefficients disagree on individual features (rank agreement 0.49), as expected with correlated inputs.

## A/B test simulation

This section is **semi-synthetic**: control outcomes are the observed churn of customers the model flags (1,758 customers in the 2011-09 snapshot, churn rate 0.540 against 0.393 for all active customers), and treatment effects are assumed.

| True churn reduction to detect | Customers per arm (80% power, alpha 0.05) |
|---|---|
| 2 points | 9,774 |
| 3 points | 4,348 |
| 5 points | 1,567 |
| 8 points | 612 |
| 10 points | 391 |

With the whole flagged pool, only reductions above about 6.7 points (12% relative) are reliably detectable. Simulated power at an assumed 5% / 10% / 20% save rate is 0.21 / 0.60 / 0.995, and the false-positive rate with no effect is 0.060 over 2,000 simulated experiments. Checking results five times and stopping at the first p < 0.05 raised the false-positive rate from 0.048 to **0.152**; a Bonferroni-corrected plan held it at 0.033. The conclusion is that one month of flagged customers is too small for subtle effects, and the analysis plan should fix a single look or use a corrected threshold.

![A/B simulation](results/ab_simulation.png)

## App

An interactive explorer of the two held-out test snapshots: pick a customer, see the score and the SHAP explanation, reveal the actual outcome, and enter your own cost assumptions to see whether the model's offer rule beats simple policies. It shows the calibration caveat on screen.

```powershell
docker compose up --build app     # http://localhost:8501
```

## Reproduce

Requirements: Python 3.12, Docker Desktop.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

.\scripts\download_data.ps1
docker compose up -d postgres
python -m src.load_raw
python -m src.run_sql sql/02_clean.sql sql/03_snapshots.sql sql/04_features_v2.sql
python -m src.summary
python -m src.train_model
python -m src.decision_check
python -m src.explain
python -m src.ab_simulation
python -m src.export_demo
python -m pytest -q
python -m streamlit run app/streamlit_app.py
```

CI runs the tests that need no database; the database-backed tests skip there.

## Limitations

- **Observational data, no experiment:** the model predicts who stops buying, not who an offer would persuade. Uplift modelling needs randomized data.
- **One retailer**, with a large wholesale-like customer base; results may not transfer. 22% of rows have no customer ID and are excluded.
- **Calibration shifts over time:** the test period churn rate (0.418) is below validation (0.542), and recalibrating on validation made things worse.
- **The validation set was used three ways:** early stopping, threshold choice and recalibration, so validation-based numbers are slightly optimistic.
- **Small hyperparameter grids**, and window lengths (180/90/30 days) were fixed a priori and not tuned.
- **Importance is not causation,** and correlated features share credit.
- **The A/B section is a simulation** with assumed effects and an assumed constant save rate.
- **Decision costs are illustrative:** save chance and customer value are assumptions entered by the user.
- **Not production code:** no monitoring or retraining.

## Repository layout

| Path | Purpose |
|---|---|
| `sql/` | cleaning, snapshot labels, features |
| `src/load_raw.py`, `src/run_sql.py` | load and SQL runner |
| `src/modeling.py`, `src/train_model.py`, `src/evaluation.py` | split, models, metrics, bootstrap |
| `src/decision_check.py`, `src/explain.py`, `src/ab_*.py` | decision comparison, SHAP, simulation |
| `src/export_demo.py`, `src/app_logic.py`, `app/` | demo data and Streamlit app |
| `demo/`, `results/` | committed model, demo data and result files |
| `tests/` | unit and integration tests |

Data: UCI Online Retail II, see the dataset page for its licence and citation.