import numpy as np
import pandas as pd

from src import modeling
from src.evaluation import best_threshold, customer_bootstrap, net_benefit


def synthetic():
    rows = [{"cutoff": c, "customer_id": i, "churned": i % 2}
            for c in pd.date_range("2010-06-01", "2011-09-01", freq="MS") for i in range(5)]
    return pd.DataFrame(rows)


def test_split_leaves_gaps_and_label_windows_do_not_overlap():
    tr, va, te = modeling.split(synthetic())
    used = set(tr.cutoff) | set(va.cutoff) | set(te.cutoff)
    for gap in ("2011-02-01", "2011-03-01", "2011-06-01", "2011-07-01"):
        assert pd.Timestamp(gap) not in used
    assert tr.cutoff.nunique() == 8 and va.cutoff.nunique() == 2 and te.cutoff.nunique() == 2


def test_net_benefit_of_offering_everyone():
    y = np.array([1, 0, 1, 1])
    assert abs(net_benefit(y, np.ones(4), 0.4) - (y.mean() - 0.4)) < 1e-12


def test_best_threshold_is_high_when_offers_are_costly():
    y = np.array([0] * 50 + [1] * 50)
    score = np.concatenate([np.linspace(0, 0.4, 50), np.linspace(0.6, 1, 50)])
    grid = np.linspace(0.02, 0.98, 49)
    assert best_threshold(y, score, 0.5, grid) >= 0.4


def test_bootstrap_is_deterministic_and_keeps_customers_together():
    ids = np.array([1, 1, 2, 2, 3, 3])
    seen = []
    def fn(idx):
        seen.append(sorted(idx.tolist()))
        return {"n": float(len(idx))}
    a = customer_bootstrap(ids, fn, B=20, seed=1)
    b = customer_bootstrap(ids, fn, B=20, seed=1)
    assert np.array_equal(a["n"], b["n"])
    assert all(len(s) % 2 == 0 for s in seen)