from __future__ import annotations

import pandas as pd
import pytest

from pharmacy_demand_forecasting.config import Settings
from pharmacy_demand_forecasting.io.bronze import load_bronze
from pharmacy_demand_forecasting.validation.schemas import (
    CalendarIncompleteError,
    assert_calendar_complete,
)
from pharmacy_demand_forecasting.validation.silver import (
    build_silver,
    clean_atc_sales,
    clean_store_sales,
    load_silver,
)


@pytest.fixture(scope="module")
def silver(small_settings: Settings) -> Settings:
    build_silver(small_settings)
    return small_settings


def test_closed_days_are_null_not_zero(silver: Settings) -> None:
    df = load_silver(silver, "store_sales")
    closed = df[~df["is_open"]]
    assert len(closed) > 0
    assert closed["sales"].isna().all()
    assert (df.loc[df["is_open"] & ~df["is_gap"], "sales"] > 0).mean() > 0.99


def test_calendar_completed_and_gap_flagged(silver: Settings) -> None:
    df = load_silver(silver, "store_sales")
    n_dates = df["date"].nunique()
    assert (df.groupby("store_id").size() == n_dates).all()
    gap = df[df["is_gap"]]
    assert gap["date"].min() >= pd.Timestamp("2014-07-01")
    assert gap["date"].max() <= pd.Timestamp("2014-12-31")
    # Promotion calendar is chain-wide, so gap rows inherit it.
    weekday_gap = gap[gap["day_of_week"] < 5]
    assert weekday_gap["promo"].any()


def test_atc_segments(silver: Settings) -> None:
    df = load_silver(silver, "atc_sales")
    seg = df.groupby("atc_class")["segment"].first()
    assert seg["R03"] == "Rx" and seg["N05B"] == "Rx" and seg["N05C"] == "Rx"
    assert seg["R06"] == "OTC" and seg["N02BE"] == "OTC"
    assert not df.loc[df["segment"] == "Rx", "otc_promo"].any()


def test_missing_atc_day_is_completed(small_settings: Settings) -> None:
    bronze = load_bronze(small_settings, "pharma_sales_daily")
    dropped = bronze.drop(index=[10, 11])
    df = clean_atc_sales(dropped)
    assert_calendar_complete(df, "atc_class")
    assert df["units"].isna().sum() == 2 * 8


def test_calendar_check_rejects_holes(small_settings: Settings) -> None:
    df = clean_store_sales(load_bronze(small_settings, "rossmann_sales"))
    with pytest.raises(CalendarIncompleteError):
        assert_calendar_complete(df.drop(index=[5]), "store_id")


def test_schema_rejects_zero_sales_on_closed_day(silver: Settings) -> None:
    from pharmacy_demand_forecasting.validation.schemas import STORE_SALES_SCHEMA

    df = load_silver(silver, "store_sales")
    idx = df.index[~df["is_open"]][0]
    df.loc[idx, "sales"] = 0.0
    with pytest.raises(Exception, match="closed/gap"):
        STORE_SALES_SCHEMA.validate(df, lazy=True)
