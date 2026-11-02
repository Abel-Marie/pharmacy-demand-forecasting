"""Dense (series × date) panels built from silver tables.

Forecasting code works on numpy arrays of shape ``(n_series, n_dates)`` so baselines, feature
construction and simulations are vectorised across series.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import holidays
import numpy as np
import pandas as pd

from pharmacy_demand_forecasting.config import Settings, load_conf
from pharmacy_demand_forecasting.validation.silver import load_silver


@dataclass
class Panel:
    name: str
    series_ids: np.ndarray
    dates: pd.DatetimeIndex
    y: np.ndarray  # target, NaN where unobserved
    available: np.ndarray  # series is trading that day (closed -> forecast is 0 by definition)
    exog: dict[str, np.ndarray] = field(default_factory=dict)  # known in advance, (S, T)
    lagged_exog: dict[str, np.ndarray] = field(default_factory=dict)  # known only up to origin
    static: pd.DataFrame = field(default_factory=pd.DataFrame)  # one row per series, numeric
    categorical: tuple[str, ...] = ()

    @property
    def observed(self) -> np.ndarray:
        """A target value that counts as a demand observation (trains and scores)."""
        return self.available & ~np.isnan(self.y)

    @property
    def n_series(self) -> int:
        return len(self.series_ids)

    @property
    def n_dates(self) -> int:
        return len(self.dates)

    def subset(self, idx: np.ndarray) -> Panel:
        return Panel(
            name=self.name,
            series_ids=self.series_ids[idx],
            dates=self.dates,
            y=self.y[idx],
            available=self.available[idx],
            exog={k: v[idx] for k, v in self.exog.items()},
            lagged_exog={k: v[idx] for k, v in self.lagged_exog.items()},
            static=self.static.iloc[idx].reset_index(drop=True),
            categorical=self.categorical,
        )


def _pivot(df: pd.DataFrame, key: str, col: str) -> np.ndarray:
    return df.pivot(index=key, columns="date", values=col).to_numpy()


def store_panel(settings: Settings) -> Panel:
    sales = load_silver(settings, "store_sales")
    attrs = load_silver(settings, "store_attributes").set_index("store_id")
    ids = np.sort(sales["store_id"].unique())
    dates = pd.DatetimeIndex(np.sort(sales["date"].unique()))
    y = _pivot(sales, "store_id", "sales").astype(float)
    available = _pivot(sales, "store_id", "is_open").astype(bool) & ~_pivot(
        sales, "store_id", "is_gap"
    ).astype(bool)
    sales["is_holiday"] = sales["state_holiday"] != "0"
    attrs = attrs.reindex(ids)
    comp_since = attrs["competition_open_since"].to_numpy(dtype="datetime64[ns]")
    comp_active = (dates.to_numpy()[None, :] >= comp_since[:, None]) | np.isnat(comp_since)[:, None]
    static = pd.DataFrame(
        {
            "store_type": attrs["store_type"].map({"a": 0, "b": 1, "c": 2, "d": 3}).to_numpy(),
            "assortment": attrs["assortment"].map({"a": 0, "b": 1, "c": 2}).to_numpy(),
            "log_competition_distance": np.log1p(attrs["competition_distance"].to_numpy()),
            "promo2": attrs["promo2"].astype(int).to_numpy(),
        }
    )
    return Panel(
        name="stores",
        series_ids=ids,
        dates=dates,
        y=y,
        available=available,
        exog={
            "promo": _pivot(sales, "store_id", "promo").astype(float),
            "school_holiday": _pivot(sales, "store_id", "school_holiday").astype(float),
            "is_holiday": _pivot(sales, "store_id", "is_holiday").astype(float),
            "competition_active": comp_active.astype(float),
        },
        static=static,
        categorical=("store_type", "assortment"),
    )


def holiday_flags(dates: pd.DatetimeIndex) -> np.ndarray:
    cal = holidays.country_holidays("DE", years=sorted(set(dates.year)))
    return np.array([d.date() in cal for d in dates], dtype=float)


def flu_daily(settings: Settings, dates: pd.DatetimeIndex) -> np.ndarray:
    flu = load_silver(settings, "flu_weekly").set_index("week_start")["ili_rate"]
    return flu.reindex(dates, method="ffill").bfill().to_numpy()


def atc_panel(settings: Settings) -> Panel:
    conf = load_conf()
    df = load_silver(settings, "atc_sales")
    classes = np.array(conf["atc_classes"])
    dates = pd.DatetimeIndex(np.sort(df["date"].unique()))
    y = df.pivot(index="atc_class", columns="date", values="units").reindex(classes).to_numpy()
    promo = (
        df.pivot(index="atc_class", columns="date", values="otc_promo")
        .reindex(classes)
        .to_numpy()
        .astype(float)
    )
    hol = np.broadcast_to(holiday_flags(dates), y.shape).copy()
    flu = np.broadcast_to(flu_daily(settings, dates), y.shape).copy()
    rx = set(conf["rx_dominant"])
    static = pd.DataFrame(
        {
            "atc_code": np.arange(len(classes)),
            "is_rx": np.array([c in rx for c in classes], dtype=int),
        }
    )
    return Panel(
        name="atc",
        series_ids=classes,
        dates=dates,
        y=y.astype(float),
        available=np.ones_like(y, dtype=bool),
        exog={"promo": promo, "is_holiday": hol},
        lagged_exog={"flu": flu},
        static=static,
        categorical=("atc_code",),
    )


def aggregate_panel(panel: Panel, groups: dict[str, np.ndarray], name: str) -> Panel:
    """Sum member series into aggregate series (closed members contribute zero)."""
    keys = list(groups)
    y = np.zeros((len(keys), panel.n_dates))
    avail = np.zeros((len(keys), panel.n_dates), dtype=bool)
    exog = {k: np.zeros((len(keys), panel.n_dates)) for k in panel.exog}
    lagged = {k: np.zeros((len(keys), panel.n_dates)) for k in panel.lagged_exog}
    for i, key in enumerate(keys):
        members = groups[key]
        vals = np.where(panel.available[members], panel.y[members], 0.0)
        any_missing = (panel.available[members] & np.isnan(panel.y[members])).any(axis=0)
        y[i] = np.where(any_missing, np.nan, np.nansum(vals, axis=0))
        avail[i] = panel.available[members].any(axis=0)
        for k in exog:
            exog[k][i] = panel.exog[k][members].mean(axis=0)
        for k in lagged:
            lagged[k][i] = panel.lagged_exog[k][members].mean(axis=0)
    return Panel(
        name=name,
        series_ids=np.array(keys),
        dates=panel.dates,
        y=y,
        available=avail,
        exog=exog,
        lagged_exog=lagged,
        static=pd.DataFrame({"agg_code": np.arange(len(keys))}),
        categorical=("agg_code",),
    )
