from __future__ import annotations

from pathlib import Path

from pharmacy_demand_forecasting.config import Settings
from pharmacy_demand_forecasting.eda.analysis import eda_report, run_eda
from pharmacy_demand_forecasting.validation.silver import build_silver


def test_eda_findings(small_settings: Settings, tmp_path: Path) -> None:
    build_silver(small_settings)
    res = run_eda(small_settings)
    wd = res["weekday_profile"].set_index("day_of_week")
    assert wd.loc[0, "mean_sales"] > wd.loc[5, "mean_sales"]  # Monday > Saturday
    assert wd.loc[6, "share_open"] < 0.2  # Sundays mostly closed
    assert (res["promo_uplift"]["uplift"] > 0.1).all()
    months = res["monthly_seasonality"].set_index("month")["mean_sales"]
    assert months.idxmax() == 12  # pre-Christmas peak
    corr = res["atc_flu_correlation"].set_index("atc_class")["corr_with_flu"]
    assert corr["R03"] > 0.5
    out = eda_report(res, tmp_path / "eda.md")
    assert "promo uplift" in out.read_text(encoding="utf-8")
