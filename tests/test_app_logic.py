import pytest

from src.app_logic import (best_trivial_net_benefit, decision_ratio, nearest_decision_row,
                           percentile_rank, profit_per_1000, top_contributions,
                           within_evaluated_range)

ROWS = [{"r": 0.2, "nb_offer_all": 0.218}, {"r": 0.5, "nb_offer_all": -0.082},
        {"r": 0.7, "nb_offer_all": -0.282}]


def test_decision_ratio():
    assert abs(decision_ratio(10, 0.2, 100) - 0.5) < 1e-12


def test_decision_ratio_rejects_zero():
    with pytest.raises(ValueError):
        decision_ratio(10, 0, 100)


def test_nearest_row():
    assert nearest_decision_row(ROWS, 0.46)["r"] == 0.5


def test_evaluated_range():
    assert within_evaluated_range(0.5, ROWS)
    assert within_evaluated_range(0.72, ROWS)
    assert not within_evaluated_range(0.1, ROWS)


def test_best_trivial_is_offer_all_or_nobody():
    assert best_trivial_net_benefit(ROWS[0]) == 0.218
    assert best_trivial_net_benefit(ROWS[1]) == 0.0


def test_profit_per_1000():
    assert abs(profit_per_1000(0.043, 0.2, 100) - 860.0) < 1e-9


def test_percentile_rank():
    assert percentile_rank(0.5, [0.1, 0.2, 0.9, 0.5]) == 50.0


def test_top_contributions_orders_by_magnitude():
    assert top_contributions([0.1, -0.5, 0.3], ["a", "b", "c"], k=2) == [("b", -0.5), ("c", 0.3)]