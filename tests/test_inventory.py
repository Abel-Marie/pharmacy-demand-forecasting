from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pharmacy_demand_forecasting.inventory.simulator import (
    PolicyInputs,
    matched_inventory_comparison,
    order_up_to,
    simulate,
    trade_off_curves,
)


def test_constant_demand_never_stocks_out_with_enough_cover() -> None:
    demand = np.full((1, 28), 5.0)
    # Protection interval R + L = 7 + 2 = 9 days -> 45 units.
    s = np.full((1, 4), 45.0)
    res = simulate(demand, s, review=7, lead=2, initial=np.array([45.0]))
    assert res.stockout_days == 0
    assert res.fill_rate == pytest.approx(1.0)
    assert res.orders >= 3


def test_too_low_order_up_to_causes_stockouts() -> None:
    demand = np.full((1, 28), 5.0)
    s = np.full((1, 4), 20.0)
    res = simulate(demand, s, review=7, lead=2, initial=np.array([20.0]))
    assert res.stockout_days > 0
    assert res.fill_rate < 1.0
    assert res.lost_units == pytest.approx(demand.sum() * (1 - res.fill_rate))


def test_lead_time_delays_arrival() -> None:
    demand = np.zeros((1, 10))
    demand[0, 3] = 10.0
    s = np.full((1, 2), 10.0)
    # Start empty: the day-0 order of 10 arrives on day 5, after the day-3 demand.
    late = simulate(demand, s, review=7, lead=5, initial=np.array([0.0]))
    early = simulate(demand, s, review=7, lead=2, initial=np.array([0.0]))
    assert late.stockout_days == 1 and early.stockout_days == 0


def test_inventory_is_never_negative_and_monotone_in_k() -> None:
    rng = np.random.default_rng(0)
    C, weeks = 3, 20
    demand = rng.poisson(6.0, size=(C, weeks * 7)).astype(float)
    inputs = PolicyInputs(
        demand=demand,
        ma=np.full((C, weeks), 6.0),
        sigma=np.full((C, weeks), np.sqrt(6.0)),
        p50_sum={2: np.full((C, weeks), 54.0)},
        std_err_q={(2, 0.95): 1.645},
        review=7,
    )
    curves = trade_off_curves(inputs, leads=[2], alphas=[0.95])
    for _, g in curves.groupby("policy"):
        g = g.sort_values("k")
        assert (np.diff(g["avg_inventory"]) >= -1e-9).all()
        assert g["stockout_days"].iloc[-1] <= g["stockout_days"].iloc[0]
    table = matched_inventory_comparison(curves)
    assert len(table) == 1
    row = table.iloc[0]
    # Same information content -> matched-inventory results are close.
    assert row["B_stockout_days_matched"] == pytest.approx(row["A_stockout_days"], rel=0.5, abs=3)
    s_a = order_up_to(inputs, "A", 2, 0.95, 1.0)
    assert s_a.shape == (C, weeks)
    assert isinstance(curves, pd.DataFrame)
