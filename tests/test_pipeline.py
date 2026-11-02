"""End-to-end smoke test of every pipeline stage on the small synthetic chain."""

from __future__ import annotations

import json

import pandas as pd

from pharmacy_demand_forecasting.config import Settings
from pharmacy_demand_forecasting.pipeline import (
    dataset_runs,
    stage_backtest,
    stage_data,
    stage_eda,
    stage_gold,
    stage_inventory,
    stage_report,
)


def test_pipeline_end_to_end(small_settings: Settings) -> None:
    stage_data(small_settings)
    stage_eda(small_settings)
    runs = dataset_runs(small_settings, fast=True)
    stage_gold(small_settings, runs)
    summary = stage_backtest(small_settings, runs)
    art = small_settings.artifacts_dir

    assert set(summary) == {"stores", "atc"}
    for name in ("stores", "atc"):
        metrics = pd.read_csv(art / "backtest" / f"{name}_metrics.csv").set_index("model")
        assert {"seasonal_naive", "ets", "moving_average", "lgbm_quantile"} <= set(metrics.index)
        assert metrics.loc["lgbm_quantile", "wape"] < metrics.loc["seasonal_naive", "wape"]
        assert (small_settings.gold_dir / f"{name}_features.parquet").exists()
    registry = json.loads((art / "registry.json").read_text(encoding="utf-8"))
    assert {"stores-global-lgbm", "atc-global-lgbm"} <= set(registry)

    table = stage_inventory(small_settings, fast=True)
    assert len(table) == 9  # 3 lead times × 3 service levels
    assert (table["A_fill_rate"] > 0.8).all()
    report = stage_report(small_settings).read_text(encoding="utf-8")
    assert "Inventory policy simulation" in report
    assert "Hierarchical reconciliation" in report
