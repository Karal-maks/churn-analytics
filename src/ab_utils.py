import numpy as np
from scipy.stats import norm
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import proportion_effectsize


def z_pvalue(c1, n1, c2, n2):
    """Two-sided pooled two-proportion z-test p-value (vectorised)."""
    c1, n1, c2, n2 = (np.asarray(v, dtype=float) for v in (c1, n1, c2, n2))
    pool = (c1 + c2) / (n1 + n2)
    se = np.sqrt(pool * (1 - pool) * (1 / n1 + 1 / n2))
    z = np.where(se > 0, (c1 / n1 - c2 / n2) / np.where(se > 0, se, 1.0), 0.0)
    return 2 * norm.sf(np.abs(z))


def n_per_arm(p0, delta, alpha=0.05, power=0.8):
    h = proportion_effectsize(p0, p0 - delta)
    return int(np.ceil(NormalIndPower().solve_power(effect_size=h, alpha=alpha, power=power, ratio=1.0)))


def mde_absolute(p0, n_per_arm_, alpha=0.05, power=0.8):
    """Smallest absolute churn reduction detectable with the given arm size."""
    h = NormalIndPower().solve_power(effect_size=None, nobs1=n_per_arm_, alpha=alpha,
                                     power=power, ratio=1.0)
    p2 = np.sin(np.arcsin(np.sqrt(p0)) - h / 2) ** 2
    return float(p0 - p2)


def simulate(y, save_rate, reps, looks, rng):
    """Semi-synthetic randomized experiment.

    y: observed 0/1 churn of the eligible customers, used as the control-arm outcome.
    A treated churner is saved with probability `save_rate` (an assumption).
    Customers arrive in random order; p-values are computed at `looks` equally spaced
    interim analyses on the cumulative data. Returns an array (reps, looks).
    """
    y = np.asarray(y)
    n = len(y)
    idx = np.array([int(round(n * (k + 1) / looks)) for k in range(looks)]) - 1
    out = np.empty((reps, looks))
    for r in range(reps):
        yo = y[rng.permutation(n)]
        t = rng.random(n) < 0.5
        yo = np.where(t & (yo == 1) & (rng.random(n) < save_rate), 0, yo)
        c_t, n_t = np.cumsum(yo * t)[idx], np.cumsum(t)[idx]
        c_c, n_c = np.cumsum(yo * ~t)[idx], np.cumsum(~t)[idx]
        out[r] = z_pvalue(c_t, n_t, c_c, n_c)
    return out