"""Anti-leakage tests (ADR 0004).

Poison every target value after origin ``t`` with 999999 and assert that all features for
origin ``t`` are unchanged. Then show the converse (a change at or before ``t`` does move
features) so the test cannot pass vacuously.
"""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import pytest

from pharmacy_demand_forecasting.config import Settings
from pharmacy_demand_forecasting.features.gold import FeatureBuilder, feature_columns
from pharmacy_demand_forecasting.features.panel import Panel, atc_panel, store_panel
from pharmacy_demand_forecasting.validation.silver import build_silver

POISON = 999_999.0


@pytest.fixture(scope="module")
def panels(small_settings: Settings) -> dict[str, Panel]:
    build_silver(small_settings)
    return {"stores": store_panel(small_settings), "atc": atc_panel(small_settings)}


def _features(panel: Panel, origin: int, horizon: int) -> pd.DataFrame:
    df = FeatureBuilder(panel).build([origin], horizon)
    return df[feature_columns(df)].reset_index(drop=True)


def _poison_after(panel: Panel, origin: int) -> Panel:
    poisoned = copy.deepcopy(panel)
    poisoned.y[:, origin + 1 :] = np.where(np.isnan(poisoned.y[:, origin + 1 :]), np.nan, POISON)
    for arr in poisoned.lagged_exog.values():
        arr[:, origin + 1 :] = POISON
    return poisoned


@pytest.mark.parametrize("name", ["stores", "atc"])
@pytest.mark.parametrize("offset", [400, 600])
@pytest.mark.parametrize("horizon", [1, 28, 42])
def test_future_poisoning_does_not_change_features(
    panels: dict[str, Panel], name: str, offset: int, horizon: int
) -> None:
    panel = panels[name]
    origin = offset
    clean = _features(panel, origin, horizon)
    dirty = _features(_poison_after(panel, origin), origin, horizon)
    assert len(clean) > 0
    pd.testing.assert_frame_equal(clean, dirty, check_exact=True)
    assert not (dirty.select_dtypes("number").abs() > POISON / 10).any().any()


@pytest.mark.parametrize("name", ["stores", "atc"])
def test_past_change_does_change_features(panels: dict[str, Panel], name: str) -> None:
    panel = panels[name]
    origin = 500
    changed = copy.deepcopy(panel)
    obs_cols = np.flatnonzero(panel.observed[0, : origin + 1])
    changed.y[0, obs_cols[-1]] *= 3.0  # most recent observed value at or before the origin
    a, b = _features(panel, origin, 7), _features(changed, origin, 7)
    assert not a.equals(b)


def test_horizon_above_a_year_rejected(panels: dict[str, Panel]) -> None:
    with pytest.raises(ValueError, match="leak"):
        FeatureBuilder(panels["atc"]).build([500], 365)


def test_training_rows_only_use_observed_targets(panels: dict[str, Panel]) -> None:
    df = FeatureBuilder(panels["stores"]).build([500, 507], 42, require_observed=True)
    assert df["target"].notna().all()
    # Sunday-closed stores never appear as training targets on closed days.
    assert (df["y_raw"] > 0).all()
