import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.app_logic import (best_trivial_net_benefit, decision_ratio, nearest_decision_row,
                           percentile_rank, profit_per_1000, top_contributions,
                           within_evaluated_range)

DEMO, RESULTS = ROOT / "demo", ROOT / "results"
st.set_page_config(page_title="Churn risk explorer", layout="wide")


@st.cache_resource
def load_model():
    return lgb.Booster(model_file=str(DEMO / "model.txt"))


@st.cache_data
def load_data():
    df = pd.read_csv(DEMO / "test_features.csv", parse_dates=["cutoff"])
    meta = json.loads((DEMO / "meta.json").read_text())
    metrics = json.loads((DEMO / "metrics.json").read_text())
    return df, meta, metrics


df, meta, metrics = load_data()
booster = load_model()
features = meta["features"]

st.title("Customer churn risk explorer")
st.caption("A replay of two held-out historical snapshots from the UCI Online Retail II data, "
           "not live scoring. Churn means no purchase in the 90 days after the snapshot date, "
           "among customers who bought in the 180 days before it.")

snapshots = sorted(df["cutoff"].dt.date.unique())
snap = st.sidebar.selectbox("Snapshot date", snapshots)
sub = (df[df["cutoff"].dt.date == snap]
       .sort_values("score", ascending=False).reset_index(drop=True))
score_by_id = dict(zip(sub["customer_id"], sub["score"]))
cid = st.sidebar.selectbox("Customer (highest risk first)", sub["customer_id"].tolist(),
                           format_func=lambda c: f"{c}  |  score {score_by_id[c]:.2f}")
reveal = st.sidebar.checkbox("Reveal what actually happened", value=False)

mean_score, observed = float(sub["score"].mean()), float(sub["churned"].mean())
st.warning(f"Scores are not calibrated probabilities: in this snapshot the average score is "
           f"{mean_score:.2f} while the observed churn rate was {observed:.2f}. "
           f"Use scores to rank customers, not as exact probabilities.")

row = sub[sub["customer_id"] == cid].iloc[0]
score = float(row["score"])
x = row[features].astype(float).to_numpy().reshape(1, -1)
contrib = booster.predict(x, pred_contrib=True)[0]
shap = contrib[:-1]

tab_customer, tab_decision, tab_perf = st.tabs(["Customer", "Decision", "Model performance"])

with tab_customer:
    c1, c2, c3 = st.columns(3)
    c1.metric("Model score", f"{score:.2f}")
    rank = int((sub["score"] > score).sum()) + 1
    c2.metric("Risk rank in this snapshot", f"#{rank} of {len(sub)}")
    if reveal:
        c3.metric("What happened", "churned" if int(row["churned"]) == 1 else "bought again")
    else:
        c3.metric("What happened", "hidden")

    left, right = st.columns([3, 2])
    with left:
        st.subheader("What drives this score")
        top = top_contributions(shap, features, 8)
        names, vals = [n for n, _ in top][::-1], [v for _, v in top][::-1]
        fig, ax = plt.subplots(figsize=(6, 3.8))
        ax.barh(names, vals, color=["#c0392b" if v > 0 else "#2e86c1" for v in vals])
        ax.axvline(0, color="gray", lw=1)
        ax.set_xlabel("contribution to churn log-odds (right = toward churn)")
        fig.tight_layout()
        st.pyplot(fig)
        st.caption("These contributions describe what the model uses, not what causes churn. "
                   "Correlated features share credit, so treat single bars with care.")
    with right:
        st.subheader("Feature values")
        raw = row[features].astype(float).to_numpy()
        table = pd.DataFrame({"feature": features,
                              "value": ["missing (too few orders)" if np.isnan(v) else f"{v:,.2f}" for v in raw],
                              "contribution": shap})
        st.dataframe(table.iloc[np.argsort(-np.abs(shap))])

with tab_decision:
    st.subheader("Is an offer worth it?")
    st.write("Enter your own assumptions. This data contains no experiment, so the save "
             "chance below is an assumption and is not estimated from the data.")
    a, b, c = st.columns(3)
    cost = a.number_input("Offer cost per customer (£)", min_value=0.0, value=10.0, step=1.0)
    save = b.slider("Assumed chance an offer saves a churner", 0.05, 0.50, 0.20, 0.05)
    value = c.number_input("Value of keeping a churner (£)", min_value=1.0, value=100.0, step=10.0)
    r = decision_ratio(cost, save, value)
    st.write(f"Break-even ratio **r = {r:.2f}** (offer cost divided by save chance x value).")

    rows = metrics["decision"]
    if not within_evaluated_range(r, rows):
        lo, hi = min(d["r"] for d in rows), max(d["r"] for d in rows)
        st.warning(f"The model was only evaluated for r between {lo} and {hi}, "
                   f"so no result is shown for r = {r:.2f}.")
    else:
        near = nearest_decision_row(rows, r)
        thr = float(near["model_threshold"])
        nb_model, nb_triv = float(near["nb_model"]), best_trivial_net_benefit(near)
        trivial_name = "offer everyone" if float(near["nb_offer_all"]) > 0 else "offer nobody"
        st.write(f"Nearest evaluated setting: r = {near['r']}. The rule is to offer to customers "
                 f"with score at least **{thr:.2f}** (threshold chosen on validation data).")
        m1, m2, m3 = st.columns(3)
        m1.metric("Model rule, per 1,000 customers",
                  f"£{profit_per_1000(nb_model, save, value):,.0f}")
        m2.metric(f"Best simple policy ({trivial_name})",
                  f"£{profit_per_1000(nb_triv, save, value):,.0f}")
        m3.metric("Share of this snapshot offered", f"{(sub['score'] >= thr).mean():.0%}")
        offered = score >= thr
        st.info(f"Customer {cid} (score {score:.2f}) would "
                f"{'be offered' if offered else 'not be offered'} under this rule.")
        st.caption("Test-set results with the thresholds fixed on validation. Intervals are in "
                   "the README: the model's advantage is clear for r from 0.2 to 0.6, and "
                   "gone at 0.7. Currency figures assume every flagged churner is equally savable.")

with tab_perf:
    st.subheader("Test-set discrimination")
    st.dataframe(pd.DataFrame(metrics["discrimination"]))
    st.caption("recency = rule using days since last order; lr_v2 = logistic regression; "
               "lgbm_v2 = the primary model. All models were trained on earlier snapshots "
               "than the ones scored here.")
    images = [("reliability.png", "Calibration: predicted against observed churn"),
              ("decision_curve.png", "Net benefit against r"),
              ("shap_importance.png", "What the model relies on"),
              ("ab_simulation.png", "A/B simulation: power and the cost of peeking")]
    cols = st.columns(2)
    for i, (fname, caption) in enumerate(images):
        path = RESULTS / fname
        if path.exists():
            cols[i % 2].image(str(path), caption=caption)