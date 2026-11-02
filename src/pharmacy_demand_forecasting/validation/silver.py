"""Silver layer: typed, validated, calendar-complete tables.

Key rules
  * Closed store-days (``Open == 0``) are *flagged*, and their target is set to null rather than
    zero, so models never learn that a closed day means zero demand.
  * The store × date calendar is completed. Missing rows (e.g. the H2-2014 gap affecting 180
    stores) are added with ``is_gap = True`` and a null target; chain-wide calendar fields
    (promotion, holidays) are filled from the other stores on the same date.
  * ATC classes are reshaped to long format and labelled Rx-dominant or OTC-dominant.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from pharmacy_demand_forecasting.config import Settings, load_conf
from pharmacy_demand_forecasting.io.bronze import load_bronze
from pharmacy_demand_forecasting.validation.schemas import (
    ATC_SALES_SCHEMA,
    FLU_SCHEMA,
    STORE_ATTR_SCHEMA,
    STORE_SALES_SCHEMA,
    assert_calendar_complete,
)

log = logging.getLogger(__name__)

SILVER_TABLES = ("store_sales", "store_attributes", "atc_sales", "flu_weekly")
LINEAGE = ["_source_file", "_source_sha256", "_ingested_at", "_is_synthetic"]


def clean_store_sales(bronze: pd.DataFrame) -> pd.DataFrame:
    df = bronze.drop(columns=[c for c in LINEAGE if c in bronze.columns]).rename(
        columns={
            "Store": "store_id",
            "Date": "date",
            "Sales": "sales",
            "Customers": "customers",
            "Open": "is_open",
            "Promo": "promo",
            "StateHoliday": "state_holiday",
            "SchoolHoliday": "school_holiday",
        }
    )
    df["date"] = pd.to_datetime(df["date"])
    df["store_id"] = df["store_id"].astype("int32")
    df["state_holiday"] = df["state_holiday"].astype(str).replace({"0.0": "0", "nan": "0"})
    df = df.drop(columns=["DayOfWeek"]).drop_duplicates(["store_id", "date"], keep="last")

    # Complete the calendar: every store has every date in the global range.
    dates = pd.date_range(df["date"].min(), df["date"].max(), freq="D")
    stores = np.sort(df["store_id"].unique())
    full = pd.MultiIndex.from_product([stores, dates], names=["store_id", "date"])
    df = df.set_index(["store_id", "date"]).reindex(full).reset_index()
    df["is_gap"] = df["is_open"].isna()

    # Chain-wide calendar fields for gap rows come from the modal value across stores that day.
    day_mode = (
        df.loc[~df["is_gap"]]
        .groupby("date")
        .agg(
            promo_mode=("promo", lambda s: s.mode().iloc[0]),
            hol_mode=("state_holiday", lambda s: s.mode().iloc[0]),
            school_mode=("school_holiday", "mean"),
        )
    )
    df = df.join(day_mode, on="date")
    df["promo"] = df["promo"].fillna(df["promo_mode"]).astype(bool)
    df["state_holiday"] = df["state_holiday"].fillna(df["hol_mode"]).astype(str)
    df["school_holiday"] = (
        df["school_holiday"].fillna((df["school_mode"] >= 0.5).astype(float)).astype(bool)
    )
    df = df.drop(columns=["promo_mode", "hol_mode", "school_mode"])

    df["is_open"] = df["is_open"].fillna(0).astype(bool)
    # Closed and gap days carry no demand observation.
    df["sales"] = df["sales"].astype("float64").where(df["is_open"] & ~df["is_gap"])
    df["customers"] = df["customers"].astype("float64").where(df["is_open"] & ~df["is_gap"])
    df["day_of_week"] = df["date"].dt.dayofweek.astype("int8")
    return df.sort_values(["store_id", "date"]).reset_index(drop=True)


def clean_store_attributes(bronze: pd.DataFrame) -> pd.DataFrame:
    df = bronze.drop(columns=[c for c in LINEAGE if c in bronze.columns]).rename(
        columns={
            "Store": "store_id",
            "StoreType": "store_type",
            "Assortment": "assortment",
            "CompetitionDistance": "competition_distance",
            "Promo2": "promo2",
            "PromoInterval": "promo_interval",
        }
    )
    df["store_id"] = df["store_id"].astype("int32")
    df["competition_distance_missing"] = df["competition_distance"].isna()
    # No known competitor: treat as very far away rather than imputing the median.
    df["competition_distance"] = df["competition_distance"].fillna(100_000.0).astype(float)
    year = df["CompetitionOpenSinceYear"]
    month = df["CompetitionOpenSinceMonth"]
    df["competition_open_since"] = pd.to_datetime(
        {"year": year, "month": month, "day": 1}, errors="coerce"
    )
    df["promo2"] = df["promo2"].astype(bool)
    df["promo_interval"] = df["promo_interval"].fillna("").astype(str)
    return df[
        [
            "store_id",
            "store_type",
            "assortment",
            "competition_distance",
            "competition_distance_missing",
            "competition_open_since",
            "promo2",
            "promo_interval",
        ]
    ].sort_values("store_id", ignore_index=True)


def clean_atc_sales(bronze: pd.DataFrame) -> pd.DataFrame:
    conf = load_conf()
    classes: list[str] = conf["atc_classes"]
    rx = set(conf["rx_dominant"])
    df = bronze.copy()
    df["date"] = pd.to_datetime(df["datum"], format="%m/%d/%Y")
    df = df.drop_duplicates("date", keep="last")
    long = df.melt(id_vars=["date", "OTCPromo"], value_vars=classes, var_name="atc_class")
    long = long.rename(columns={"value": "units", "OTCPromo": "otc_promo"})
    long["segment"] = np.where(long["atc_class"].isin(rx), "Rx", "OTC")
    long["otc_promo"] = long["otc_promo"].astype(bool) & (long["segment"] == "OTC")
    # Complete the calendar per class; missing days stay null.
    dates = pd.date_range(long["date"].min(), long["date"].max(), freq="D")
    full = pd.MultiIndex.from_product([classes, dates], names=["atc_class", "date"])
    long = long.set_index(["atc_class", "date"]).reindex(full).reset_index()
    long["segment"] = np.where(long["atc_class"].isin(rx), "Rx", "OTC")
    long["otc_promo"] = long["otc_promo"].astype("boolean").fillna(False).astype(bool)
    long["units"] = long["units"].astype(float).clip(lower=0)
    return long.sort_values(["atc_class", "date"]).reset_index(drop=True)


def clean_flu(bronze: pd.DataFrame) -> pd.DataFrame:
    df = bronze.drop(columns=[c for c in LINEAGE if c in bronze.columns]).copy()
    df["week_start"] = pd.to_datetime(df["week_start"])
    df = df[["week_start", "ili_rate"]].drop_duplicates("week_start")
    return df.sort_values("week_start", ignore_index=True)


def build_silver(settings: Settings) -> dict[str, Path]:
    tables = {
        "store_sales": clean_store_sales(load_bronze(settings, "rossmann_sales")),
        "store_attributes": clean_store_attributes(load_bronze(settings, "rossmann_store")),
        "atc_sales": clean_atc_sales(load_bronze(settings, "pharma_sales_daily")),
        "flu_weekly": clean_flu(load_bronze(settings, "flu_weekly")),
    }
    STORE_SALES_SCHEMA.validate(tables["store_sales"], lazy=True)
    assert_calendar_complete(tables["store_sales"], "store_id")
    STORE_ATTR_SCHEMA.validate(tables["store_attributes"], lazy=True)
    ATC_SALES_SCHEMA.validate(tables["atc_sales"], lazy=True)
    assert_calendar_complete(tables["atc_sales"], "atc_class")
    FLU_SCHEMA.validate(tables["flu_weekly"], lazy=True)

    settings.silver_dir.mkdir(parents=True, exist_ok=True)
    out = {}
    for name, df in tables.items():
        path = settings.silver_dir / f"{name}.parquet"
        df.to_parquet(path, index=False)
        out[name] = path
        log.info("silver.%s: %d rows", name, len(df))
    return out


def load_silver(settings: Settings, name: str) -> pd.DataFrame:
    return pd.read_parquet(settings.silver_dir / f"{name}.parquet")
