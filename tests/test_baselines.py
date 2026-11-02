from __future__ import annotations

import numpy as np
import pytest

from pharmacy_demand_forecasting.backtest.engine import BacktestSpec, pooled_table, run_backtest
from pharmacy_demand_forecasting.models.baselines import (
    ets_point,
    make_baseline,
    moving_average_point,
    seasonal_naive_point,
)
from tests.test_backtest import toy_panel


def test_seasonal_naive_repeats_last_week_and_skips_closed_days() -> None:
    y = np.arange(28, dtype=float)[None, :]
    y[0, 27] = np.nan  # last day closed -> fall back one season
    fc = seasonal_naive_point(y, 14)
    assert fc[0, 0] == 21.0  # same weekday one week earlier
    assert fc[0, 6] == 20.0  # (27 + 7) - 14 -> index 20 since 27 is closed
    assert fc[0, 7] == 21.0


def test_moving_average_ignores_nan() -> None:
    y = np.array([[np.nan, 2.0, 4.0]])
    assert moving_average_point(y, 3, window=3).tolist() == [[3.0, 3.0, 3.0]]


def test_ets_recovers_pure_weekly_pattern() -> None:
    pattern = np.array([10, 12, 14, 16, 18, 20, 5], dtype=float)
    y = np.tile(pattern, 60)[None, :]
    fc = ets_point(y, 14)
    np.testing.assert_allclose(fc[0], np.tile(pattern, 2), atol=1e-6)


@pytest.mark.parametrize("name", ["seasonal_naive", "ets", "moving_average"])
def test_baselines_run_in_backtest(name: str) -> None:
    res = run_backtest(
        toy_panel(), {name: make_baseline(name)}, BacktestSpec(horizon=28, n_cutoffs=2, step=28)
    )
    row = pooled_table(res).iloc[0]
    assert 0 <= row["wape"] < 0.5
    assert 0.4 < row["coverage_80"] <= 1.0


def test_ets_beats_moving_average_on_seasonal_data() -> None:
    spec = BacktestSpec(horizon=28, n_cutoffs=2, step=28)
    res = run_backtest(
        toy_panel(),
        {"ets": make_baseline("ets"), "ma": make_baseline("moving_average")},
        spec,
    )
    t = pooled_table(res).set_index("model")
    assert t.loc["ets", "wape"] < t.loc["ma", "wape"]
