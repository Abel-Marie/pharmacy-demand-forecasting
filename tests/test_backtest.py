from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pharmacy_demand_forecasting.backtest import metrics as M
from pharmacy_demand_forecasting.backtest.engine import (
    BacktestSpec,
    Forecast,
    make_cutoffs,
    pooled_table,
    run_backtest,
)
from pharmacy_demand_forecasting.features.panel import Panel


def toy_panel(n_series: int = 3, n_days: int = 900, seed: int = 0) -> Panel:
    rng = np.random.default_rng(seed)
    t = np.arange(n_days)
    weekly = 1 + 0.3 * np.sin(2 * np.pi * t / 7)
    y = 50 * weekly[None, :] * rng.uniform(0.5, 2, (n_series, 1)) + rng.normal(
        0, 2, (n_series, n_days)
    )
    avail = np.ones_like(y, dtype=bool)
    avail[:, 6::7] = False  # closed every 7th day
    y = np.where(avail, y, np.nan)
    return Panel(
        name="toy",
        series_ids=np.arange(n_series),
        dates=pd.date_range("2015-01-01", periods=n_days, freq="D"),
        y=y,
        available=avail,
        static=pd.DataFrame({"code": np.arange(n_series)}),
    )


def test_metric_values() -> None:
    y = np.array([[10.0, 20.0, np.nan]])
    yhat = np.array([[12.0, 18.0, 5.0]])
    assert M.wape(y, yhat) == pytest.approx(4 / 30)
    assert M.bias(y, yhat) == pytest.approx(0.0)
    assert M.coverage(y, yhat - 3, yhat + 1) == pytest.approx(0.5)
    assert M.pinball(np.array([10.0]), np.array([8.0]), 0.9)[0] == pytest.approx(1.8)
    assert M.pinball(np.array([10.0]), np.array([12.0]), 0.9)[0] == pytest.approx(0.2)


def test_cutoffs_do_not_overlap() -> None:
    spec = BacktestSpec(horizon=28, n_cutoffs=4, step=28)
    cuts = make_cutoffs(900, spec)
    assert len(cuts) == 4
    assert np.all(np.diff(cuts) >= spec.horizon)
    assert cuts[-1] + spec.horizon == 899


def test_oracle_scores_perfectly_and_closed_days_excluded() -> None:
    panel = toy_panel()

    def oracle(p: Panel, cutoff: int, horizon: int) -> Forecast:
        y = p.y[:, cutoff + 1 : cutoff + 1 + horizon]
        pt = np.nan_to_num(y, nan=1e9)  # garbage on closed days must be zeroed by the engine
        return Forecast(point=pt, quantiles={0.1: pt - 1, 0.5: pt, 0.9: pt + 1})

    res = run_backtest(panel, {"oracle": oracle}, BacktestSpec(horizon=28, n_cutoffs=4, step=28))
    pooled = pooled_table(res).iloc[0]
    assert pooled["wape"] == pytest.approx(0.0)
    assert pooled["coverage_80"] == pytest.approx(1.0)
    closed = res.forecasts[~res.forecasts["available"]]
    assert (closed["yhat"] == 0).all()
    assert len(res.metrics) == 5  # 4 cutoffs + pooled


def test_seasonal_naive_scale_ignores_nan() -> None:
    y = np.array([[1.0, 2.0, np.nan, 4.0, 3.0, 4.0]])
    scale = M.seasonal_naive_scale(y, m=2)
    assert scale[0] == pytest.approx((2 + 0) / 2)  # valid pairs: (4 - 2) and (4 - 4)
