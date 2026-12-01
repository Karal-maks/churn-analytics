import json

import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.modeling import FEATURES_V2, load, split
from src.train_model import make_lr



def main():
    df = load()
    train, _, test = split(df)
    X = test[FEATURES_V2].values

    booster = lgb.Booster(model_file="artifacts/churn_lgbm_v2.txt")
    saved = pd.read_csv("results/test_predictions.csv", parse_dates=["cutoff"])
    p = booster.predict(X)

    # integrity checks: same rows, same scores as the evaluation run
    assert (saved["customer_id"].values == test["customer_id"].values).all()
    assert (saved["cutoff"].values == test["cutoff"].values).all()
    assert np.allclose(p, saved["score_lgbm_v2"].values, atol=1e-6)

    contrib = booster.predict(X, pred_contrib=True)  # native SHAP values, last column = bias
    shap_vals, base = contrib[:, :-1], contrib[:, -1]
    assert np.allclose(shap_vals.sum(axis=1) + base, np.log(p / (1 - p)), atol=1e-4)

    rows = []
    for j, f in enumerate(FEATURES_V2):
        rho = spearmanr(test[f].values, shap_vals[:, j], nan_policy="omit")[0]
        rows.append({"feature": f, "mean_abs_shap": float(np.abs(shap_vals[:, j]).mean()),
                     "direction_rho": float(rho)})
    imp = pd.DataFrame(rows).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)

    C = json.load(open("results/metrics.json"))["chosen"]["lr_v2"]["C"]
    lr = make_lr(C).fit(train[FEATURES_V2], train["churned"].values)
    coef = lr[-1].coef_[0][:len(FEATURES_V2)]  # standardized, after log1p
    imp["lr_std_coef"] = imp["feature"].map(dict(zip(FEATURES_V2, coef)))

    rho_rank = spearmanr(imp["mean_abs_shap"], imp["lr_std_coef"].abs())[0]
    imp.to_csv("results/feature_importance.csv", index=False)
    print("== global importance on the test set (log-odds units) ==")
    print("direction_rho > 0: higher feature value -> higher churn risk")
    print(imp.round(3).to_string(index=False))
    print(f"\nrank agreement, mean|SHAP| vs |logistic coefficient| (Spearman): {rho_rank:.2f}")

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.barh(imp["feature"][::-1], imp["mean_abs_shap"][::-1])
    ax.set(xlabel="mean |SHAP| (log-odds)", title="What the churn model relies on (test)")
    fig.tight_layout()
    fig.savefig("results/shap_importance.png", dpi=150)

    top = imp["feature"].head(4).tolist()
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.5))
    for ax, f in zip(axes.ravel(), top):
        x = test[f].values
        ax.scatter(x, shap_vals[:, FEATURES_V2.index(f)], s=4, alpha=0.3)
        if np.nanmin(x) > 0:
            ax.set_xscale("log")
        ax.axhline(0, color="gray", lw=1)
        ax.set(xlabel=f, ylabel="SHAP (log-odds)")
    fig.tight_layout()
    fig.savefig("results/shap_dependence.png", dpi=150)
    print("saved results/feature_importance.csv and two figures")


if __name__ == "__main__":
    main()