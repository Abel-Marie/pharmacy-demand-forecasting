from __future__ import annotations

import numpy as np
import pytest

from pharmacy_demand_forecasting.backtest.engine import BacktestSpec, pooled_table, run_backtest
from pharmacy_demand_forecasting.features.panel import Panel
from pharmacy_demand_forecasting.models.baselines import make_baseline
from pharmacy_demand_forecasting.models.lgbm import (
    LGBMConfig,
    LGBMForecasterFactory,
    feature_importance,
)
from tests.conftest import FAST


def test_lgbm_quantiles_ordered_and_beat_seasonal_naive(
    atc: Panel, factory: LGBMForecasterFactory
) -> None:
    spec = BacktestSpec(horizon=28, n_cutoffs=2, step=28)
    res = run_backtest(
        atc,
        {"snaive": make_baseline("seasonal_naive"), "lgbm": factory.quantile_forecaster()},
        spec,
    )
    t = pooled_table(res).set_index("model")
    assert t.loc["lgbm", "wape"] < t.loc["snaive", "wape"]
    assert 0.6 < t.loc["lgbm", "coverage_80"] < 0.95
    fc = res.forecasts[res.forecasts["model"] == "lgbm"]
    assert (fc["q10"] <= fc["q50"] + 1e-9).all() and (fc["q50"] <= fc["q90"] + 1e-9).all()
    fitted = next(iter(factory.fitted.values()))
    imp = feature_importance(fitted)
    assert imp["share"].sum() == pytest.approx(1.0)
    assert "h" in set(imp["feature"])


def test_lgbm_is_deterministic(atc: Panel) -> None:
    a = LGBMForecasterFactory(LGBMConfig(params=FAST, train_origins=20)).point_forecaster()
    b = LGBMForecasterFactory(LGBMConfig(params=FAST, train_origins=20)).point_forecaster()
    cutoff = atc.n_dates - 60
    np.testing.assert_array_equal(a(atc, cutoff, 28).point, b(atc, cutoff, 28).point)
