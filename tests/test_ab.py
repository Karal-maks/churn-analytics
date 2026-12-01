import numpy as np

from src.ab_utils import mde_absolute, n_per_arm, simulate, z_pvalue


def make_y(n=1500, p=0.5, seed=0):
    return (np.random.default_rng(seed).random(n) < p).astype(int)


def test_z_pvalue_known_value():
    assert abs(float(z_pvalue(60, 100, 40, 100)) - 0.00468) < 1e-4


def test_type_one_error_is_close_to_alpha():
    p = simulate(make_y(), 0.0, reps=3000, looks=1, rng=np.random.default_rng(1))
    assert 0.035 < np.mean(p[:, -1] < 0.05) < 0.065


def test_peeking_inflates_false_positives():
    p = simulate(make_y(), 0.0, reps=3000, looks=5, rng=np.random.default_rng(2))
    final, any_look = np.mean(p[:, -1] < 0.05), np.mean((p < 0.05).any(axis=1))
    assert any_look > final + 0.04


def test_simulated_power_matches_planning_formula():
    n = n_per_arm(0.5, 0.05)
    y = make_y(n=2 * n, p=0.5, seed=3)
    p = simulate(y, 0.10, reps=3000, looks=1, rng=np.random.default_rng(4))  # 0.10 * 0.5 = 0.05
    assert 0.72 < np.mean(p[:, -1] < 0.05) < 0.88


def test_mde_inverts_sample_size():
    assert abs(n_per_arm(0.5, mde_absolute(0.5, 800)) - 800) <= 2