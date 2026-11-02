from __future__ import annotations

import pandas as pd

from pharmacy_demand_forecasting.config import Settings
from pharmacy_demand_forecasting.io.bronze import BRONZE_TABLES, load_bronze
from pharmacy_demand_forecasting.io.synthetic_data import (
    ATC_CLASSES,
    generate_pharma,
    generate_rossmann,
)
from tests.conftest import N_TEST_STORES

ROSSMANN_TRAIN_COLS = [
    "Store",
    "DayOfWeek",
    "Date",
    "Sales",
    "Customers",
    "Open",
    "Promo",
    "StateHoliday",
    "SchoolHoliday",
]


def test_generators_are_deterministic() -> None:
    a, sa = generate_rossmann(n_stores=10, seed=3)
    b, sb = generate_rossmann(n_stores=10, seed=3)
    pd.testing.assert_frame_equal(a, b)
    pd.testing.assert_frame_equal(sa, sb)
    pd.testing.assert_frame_equal(generate_pharma(seed=3), generate_pharma(seed=3))


def test_rossmann_schema_and_structure() -> None:
    train, store = generate_rossmann(n_stores=60, seed=1)
    assert list(train.columns) == ROSSMANN_TRAIN_COLS
    assert store["Store"].is_unique and len(store) == 60
    # Closed days have zero sales; most Sundays are closed.
    assert (train.loc[train["Open"] == 0, "Sales"] == 0).all()
    sundays = train[train["DayOfWeek"] == 7]
    assert sundays["Open"].mean() < 0.1
    # The H2-2014 gap removes rows for a subset of stores.
    in_gap = train[(train["Date"] >= "2014-07-01") & (train["Date"] <= "2014-12-31")]
    assert in_gap["Store"].nunique() < 60
    # Promotions lift sales on open days.
    open_days = train[train["Open"] == 1]
    lift = open_days.groupby("Promo")["Sales"].mean()
    assert lift[1] > lift[0] * 1.1


def test_pharma_seasonality() -> None:
    df = generate_pharma(seed=5)
    assert set(ATC_CLASSES) <= set(df.columns)
    month = pd.to_datetime(df["datum"], format="%m/%d/%Y").dt.month
    # Antihistamines peak in spring, respiratory drugs in winter.
    assert (
        df.loc[month.isin([4, 5, 6]), "R06"].mean()
        > 1.5 * df.loc[month.isin([10, 11]), "R06"].mean()
    )
    assert df.loc[month.isin([1, 2]), "R03"].mean() > 1.3 * df.loc[month.isin([7, 8]), "R03"].mean()


def test_bronze_tables_written(small_settings: Settings) -> None:
    for name in BRONZE_TABLES:
        df = load_bronze(small_settings, name)
        assert len(df) > 0
        assert {"_source_file", "_source_sha256", "_ingested_at", "_is_synthetic"} <= set(
            df.columns
        )
    sales = load_bronze(small_settings, "rossmann_sales")
    assert sales["Store"].nunique() == N_TEST_STORES
    assert bool(sales["_is_synthetic"].iloc[0])
