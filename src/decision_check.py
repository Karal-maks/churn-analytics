import json

import numpy as np
import pandas as pd

from src.evaluation import customer_bootstrap

pred = pd.read_csv("results/test_predictions.csv")
dec = pd.DataFrame(json.load(open("results/metrics.json"))["decision"])
y = pred["churned"].values
s = pred["score_lgbm_v2"].values
ids = pred["customer_id"].values

rows = []
for _, row in dec.iterrows():
    r, thr = float(row["r"]), float(row["model_threshold"])
    flag = (s >= thr).astype(float)
    nb_model = float(np.mean(flag * (y - r)))
    nb_all = float(np.mean(y - r))
    trivial = max(nb_all, 0.0)

    def fn(idx, r=r, flag=flag):
        yy = y[idx]
        return {"d": np.mean(flag[idx] * (yy - r)) - max(np.mean(yy - r), 0.0)}

    d = customer_bootstrap(ids, fn, B=1000, seed=7)["d"]
    lo, hi = np.percentile(d, [2.5, 97.5])
    rows.append({"r": r, "best_trivial": "offer all" if nb_all > 0 else "offer nobody",
                 "nb_model": round(nb_model, 3), "nb_trivial": round(trivial, 3),
                 "diff": round(nb_model - trivial, 3), "ci": f"[{lo:+.3f}, {hi:+.3f}]",
                 "matches_earlier_run": abs(nb_model - float(row["nb_model"])) < 1e-3})
print(pd.DataFrame(rows).to_string(index=False))