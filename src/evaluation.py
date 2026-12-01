import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def fit_platt(p_val, y_val):
    """Sigmoid (Platt) calibration fitted on validation scores."""
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(logit(p_val).reshape(-1, 1), y_val)
    return lambda p: lr.predict_proba(logit(p).reshape(-1, 1))[:, 1]


def net_benefit(y, flag, r):
    """Mean over all customers of flag * (churned - r).

    r = offer cost / (save probability * value of keeping a churner), so the result
    is in units of that value per customer. Flagging a customer pays off only if
    P(churn) > r.
    """
    return float(np.mean(flag * (y - r)))


def best_threshold(y_val, score_val, r, grid):
    values = [net_benefit(y_val, (score_val >= t).astype(float), r) for t in grid]
    return grid[int(np.argmax(values))]


def customer_bootstrap(customer_ids, fn, B=1000, seed=0):
    """Resample whole customers (all their rows together). fn(idx) -> dict of floats or None."""
    by_customer = pd.DataFrame({"c": np.asarray(customer_ids)}).groupby("c").indices
    arrays = list(by_customer.values())
    rng = np.random.default_rng(seed)
    out = {}
    for _ in range(B):
        pick = rng.integers(0, len(arrays), len(arrays))
        idx = np.concatenate([arrays[i] for i in pick])
        res = fn(idx)
        if res is None:
            continue
        for k, v in res.items():
            out.setdefault(k, []).append(v)
    return {k: np.array(v) for k, v in out.items()}