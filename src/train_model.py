import json
from pathlib import Path

import lightgbm as lgb
import matplotlib

import warnings
warnings.filterwarnings("ignore", message=".*eval_set.*deprecated.*")

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src.evaluation import best_threshold, customer_bootstrap, fit_platt, net_benefit
from src.modeling import FEATURES_V1, FEATURES_V2, TEST_CUTOFFS, load, split

SEED = 42
B = 1000
R_GRID = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
LR_GRID = [0.01, 0.1, 1.0, 10.0]
LGBM_GRID = [dict(num_leaves=nl, min_child_samples=m) for nl in (7, 15, 31) for m in (20, 50, 100)]


def make_lr(C):
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                         FunctionTransformer(np.log1p), StandardScaler(),
                         LogisticRegression(C=C, max_iter=2000))


def fit_lgbm(Xtr, ytr, Xva, yva, params):
    m = lgb.LGBMClassifier(n_estimators=600, learning_rate=0.03, subsample=0.8,
                           subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                           metric="auc", random_state=SEED, n_jobs=1, verbose=-1, **params)
    m.fit(Xtr, ytr, eval_set=[(Xva, yva)], callbacks=[lgb.early_stopping(40, verbose=False)])
    return m


def ci(a):
    lo, hi = np.percentile(a, [2.5, 97.5])
    return lo, hi


def reliability(p, y, bins=10):
    q = pd.qcut(p, bins, duplicates="drop")
    return (pd.DataFrame({"p": p, "y": y}).groupby(q, observed=True)
            .agg(mean_pred=("p", "mean"), observed=("y", "mean"), n=("y", "size")).reset_index(drop=True))


def main():
    Path("results").mkdir(exist_ok=True)
    Path("artifacts").mkdir(exist_ok=True)
    df = load()
    train, val, test = split(df)
    for name, d in (("train", train), ("val", val), ("test", test)):
        print(f"{name:5} rows {len(d):6d} | snapshots {d.cutoff.nunique():2d} | churn rate {d.churned.mean():.3f}")
    ytr, yva, yte = train.churned.values, val.churned.values, test.churned.values

    sv, st, chosen = {}, {}, {}
    sv["recency"] = val.recency_days.values.astype(float)
    st["recency"] = test.recency_days.values.astype(float)

    # logistic regression (engineered features)
    def lr_val_auc(C):
        m = make_lr(C).fit(train[FEATURES_V2], ytr)
        return roc_auc_score(yva, m.predict_proba(val[FEATURES_V2])[:, 1])
    C_best = max(LR_GRID, key=lr_val_auc)
    lr = make_lr(C_best).fit(train[FEATURES_V2], ytr)
    sv["lr_v2"] = lr.predict_proba(val[FEATURES_V2])[:, 1]
    st["lr_v2"] = lr.predict_proba(test[FEATURES_V2])[:, 1]
    chosen["lr_v2"] = {"C": C_best}

    # LightGBM on original (v1) and engineered (v2) features
    boosters = {}
    for name, feats in (("lgbm_v1", FEATURES_V1), ("lgbm_v2", FEATURES_V2)):
        best = None
        for params in LGBM_GRID:
            m = fit_lgbm(train[feats].values, ytr, val[feats].values, yva, params)
            auc = roc_auc_score(yva, m.predict_proba(val[feats].values)[:, 1])
            if best is None or auc > best[0]:
                best = (auc, m, params)
        _, m, params = best
        boosters[name] = m
        sv[name] = m.predict_proba(val[feats].values)[:, 1]
        st[name] = m.predict_proba(test[feats].values)[:, 1]
        chosen[name] = {**params, "best_iteration": int(m.best_iteration_)}

    print("\nchosen hyperparameters (validation only):", json.dumps(chosen))

    # ---- discrimination ----
    rows = []
    for n in sv:
        row = {"model": n,
               "val_auroc": roc_auc_score(yva, sv[n]),
               "test_auroc": roc_auc_score(yte, st[n]),
               "test_pr_auc": average_precision_score(yte, st[n])}
        for c in TEST_CUTOFFS:
            mk = (test.cutoff == c).values
            row[f"auroc_{c.date()}"] = roc_auc_score(yte[mk], st[n][mk])
        row["test_brier"] = brier_score_loss(yte, st[n]) if n != "recency" else np.nan
        rows.append(row)
    table = pd.DataFrame(rows)
    print("\n== discrimination (test set used once) ==")
    print(table.round(3).to_string(index=False))

    def auc_fn(idx):
        y = yte[idx]
        if y.min() == y.max():
            return None
        return {n: roc_auc_score(y, st[n][idx]) for n in st}
    boot = customer_bootstrap(test.customer_id, auc_fn, B=B, seed=SEED)
    print(f"\n== test AUROC, 95% bootstrap CI by customer ({B} resamples) ==")
    for n in st:
        lo, hi = ci(boot[n])
        print(f"{n:9} {roc_auc_score(yte, st[n]):.3f} [{lo:.3f}, {hi:.3f}]")
    print("paired AUROC differences (primary model minus comparison):")
    for other in ("recency", "lr_v2", "lgbm_v1"):
        d = boot["lgbm_v2"] - boot[other]
        lo, hi = ci(d)
        print(f"  lgbm_v2 - {other:8} {np.mean(d):+.3f} [{lo:+.3f}, {hi:+.3f}]")

    # ---- calibration ----
    cal = fit_platt(sv["lgbm_v2"], yva)
    p_raw, p_cal = st["lgbm_v2"], cal(st["lgbm_v2"])
    print("\n== calibration of lgbm_v2 on test ==")
    print(f"mean predicted {p_raw.mean():.3f} | after Platt {p_cal.mean():.3f} | observed churn rate {yte.mean():.3f}")
    print(f"Brier raw {brier_score_loss(yte, p_raw):.4f} | Brier after Platt {brier_score_loss(yte, p_cal):.4f}")
    rel_raw, rel_cal = reliability(p_raw, yte), reliability(p_cal, yte)
    print("reliability (deciles of predicted risk), raw:")
    print(rel_raw.round(3).to_string(index=False))

    # ---- decisions: net benefit ----
    pv, pt = sv["lgbm_v2"], st["lgbm_v2"]
    rv, rt = sv["recency"], st["recency"]
    p_grid = np.linspace(0.02, 0.98, 49)
    rec_grid = np.unique(np.percentile(rv, np.arange(0, 101, 2)))
    flags, rows = {}, []
    for r in R_GRID:
        t_m, t_r = best_threshold(yva, pv, r, p_grid), best_threshold(yva, rv, r, rec_grid)
        fm, fr = (pt >= t_m).astype(float), (rt >= t_r).astype(float)
        flags[r] = (fm, fr)
        rows.append({"r": r, "model_threshold": round(float(t_m), 2), "model_flag_rate": fm.mean(),
                     "nb_model": net_benefit(yte, fm, r), "nb_recency_rule": net_benefit(yte, fr, r),
                     "nb_offer_all": float(np.mean(yte - r)), "nb_offer_none": 0.0})
    decision = pd.DataFrame(rows)

    def nb_fn(idx):
        y, out = yte[idx], {}
        for r, (fm, fr) in flags.items():
            na = np.mean(y - r)
            out[f"all@{r}"] = np.mean(fm[idx] * (y - r)) - na
            out[f"rec@{r}"] = np.mean(fm[idx] * (y - r)) - np.mean(fr[idx] * (y - r))
        return out
    nb_boot = customer_bootstrap(test.customer_id, nb_fn, B=B, seed=SEED + 1)
    for tag, col in (("all", "diff_vs_all"), ("rec", "diff_vs_recency")):
        decision[col] = [f"{np.mean(nb_boot[f'{tag}@{r}']):+.3f} [{ci(nb_boot[f'{tag}@{r}'])[0]:+.3f}, "
                         f"{ci(nb_boot[f'{tag}@{r}'])[1]:+.3f}]" for r in R_GRID]
    print("\n== decision analysis on test (thresholds chosen on validation) ==")
    print("net benefit = mean of flag*(churned - r), in units of (save probability x value of keeping a churner)")
    print(decision.round(3).to_string(index=False))

    # ---- artifacts ----
    boosters["lgbm_v2"].booster_.save_model("artifacts/churn_lgbm_v2.txt")
    out = test[["cutoff", "customer_id", "churned"]].copy()
    out["score_lgbm_v2"], out["score_lgbm_v2_platt"] = p_raw, p_cal
    out.to_csv("results/test_predictions.csv", index=False)
    Path("results/metrics.json").write_text(json.dumps({
        "chosen": chosen, "discrimination": table.round(4).to_dict("records"),
        "decision": decision.round(4).to_dict("records")}, indent=2, default=float))

    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect")
    ax.plot(rel_raw.mean_pred, rel_raw.observed, "o-", label="raw")
    ax.plot(rel_cal.mean_pred, rel_cal.observed, "s-", label="Platt on validation")
    ax.set(xlabel="mean predicted churn", ylabel="observed churn", title="Reliability (test)")
    ax.legend()
    fig.tight_layout()
    fig.savefig("results/reliability.png", dpi=150)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(decision.r, decision.nb_model, "o-", label="lgbm_v2")
    ax.plot(decision.r, decision.nb_recency_rule, "s-", label="recency rule")
    ax.plot(decision.r, decision.nb_offer_all, "--", label="offer everyone")
    ax.axhline(0, color="gray", lw=1, label="offer nobody")
    ax.set(xlabel="r = offer cost / (save prob x value)", ylabel="net benefit per customer",
           title="Decision curve (test)")
    ax.legend()
    fig.tight_layout()
    fig.savefig("results/decision_curve.png", dpi=150)
    print("\nsaved results/ and artifacts/")


if __name__ == "__main__":
    main()