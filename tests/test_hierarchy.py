from __future__ import annotations

import numpy as np
import pytest

from pharmacy_demand_forecasting.backtest.engine import BacktestSpec
from pharmacy_demand_forecasting.features.panel import Panel
from pharmacy_demand_forecasting.models.hierarchy import (
    METHODS,
    Hierarchy,
    atc_hierarchy,
    evaluate_hierarchy,
    projection,
    reconcile,
    shrink_covariance,
)
from pharmacy_demand_forecasting.models.lgbm import LGBMForecasterFactory


def toy_hierarchy() -> Hierarchy:
    return Hierarchy(
        levels=[
            ("total", {"total": np.arange(4)}),
            ("segment", {"A": np.array([0, 1]), "B": np.array([2, 3])}),
        ],
        n_bottom=4,
    )


@pytest.mark.parametrize("method", ["bottom_up", "ols", "wls_struct", "wls_var", "mint_shrink"])
def test_projection_is_unbiased_and_coherent(method: str) -> None:
    rng = np.random.default_rng(0)
    h = toy_hierarchy()
    S = h.summing_matrix()
    res = rng.normal(size=(50, S.shape[0]))
    P = projection(S, method, res)
    np.testing.assert_allclose(S @ P @ S, S, atol=1e-8)  # coherent inputs are unchanged
    base = rng.uniform(10, 20, size=(S.shape[0], 5))
    rec = reconcile(base, S, method, res)
    np.testing.assert_allclose(S[:3] @ rec[3:], rec[:3], atol=1e-8)


def test_bottom_up_keeps_bottom_forecasts() -> None:
    S = toy_hierarchy().summing_matrix()
    base = np.arange(7 * 3, dtype=float).reshape(7, 3)
    rec = reconcile(base, S, "bottom_up")
    np.testing.assert_allclose(rec[3:], base[3:])


def test_shrink_covariance_is_psd() -> None:
    x = np.random.default_rng(1).normal(size=(10, 30))  # fewer samples than series
    w = shrink_covariance(x)
    assert np.linalg.eigvalsh(w).min() > 0


def test_evaluate_atc_hierarchy(atc: Panel, factory: LGBMForecasterFactory) -> None:
    h = atc_hierarchy(atc, ["N05B", "N05C", "R03"])
    out = evaluate_hierarchy(atc, h, factory, BacktestSpec(28, 2, 28), weekly=False)
    assert list(out["method"]) == list(METHODS)
    assert out.loc[out["method"] != "base", "coherent"].all()
    assert (out[["total", "segment", "bottom"]] > 0).all().all()
