import numpy as np


def decision_ratio(offer_cost, save_prob, value):
    """r = offer cost / (save probability x value of keeping a churner)."""
    denom = save_prob * value
    if denom <= 0:
        raise ValueError("save_prob * value must be positive")
    return float(offer_cost) / denom


def nearest_decision_row(rows, r):
    return min(rows, key=lambda d: abs(float(d["r"]) - r))


def within_evaluated_range(r, rows, margin=0.05):
    rs = [float(d["r"]) for d in rows]
    return min(rs) - margin <= r <= max(rs) + margin


def best_trivial_net_benefit(row):
    """Better of 'offer everyone' and 'offer nobody' (net benefit 0)."""
    return max(float(row["nb_offer_all"]), 0.0)


def profit_per_1000(net_benefit, save_prob, value):
    """Net benefit is in units of (save probability x value), so this converts it to currency."""
    return 1000.0 * save_prob * value * net_benefit


def percentile_rank(score, scores):
    scores = np.asarray(scores, dtype=float)
    return float(100.0 * np.mean(scores < score))


def top_contributions(contrib, names, k=8):
    contrib = np.asarray(contrib, dtype=float)
    order = np.argsort(-np.abs(contrib))[:k]
    return [(names[i], float(contrib[i])) for i in order]