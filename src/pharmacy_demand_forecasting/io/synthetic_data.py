"""Seeded generators that reproduce the Kaggle Rossmann and Pharma Sales schemas.

Used whenever the real Kaggle CSVs are not present in ``data/raw/`` so that the pipeline,
tests and CI run offline. The generators write files with exactly the Kaggle column names and
formats, so downstream bronze ingestion is identical for real and synthetic data.

Structure injected into the stores data:
  * weekly pattern (Monday peak, Sunday closed for most stores), pre-Christmas surge,
    start-of-month uplift, slow store-level trend, AR(1) multiplicative noise
  * alternating-week promotions (Mon–Fri) with store-specific uplift
  * public holidays (closed), pre/post-closure catch-up demand, school holidays by state
  * competitor openings that permanently lower a store's level
  * refurbishment closures and the 180-store gap from 2014-07-01 to 2014-12-31

Structure injected into the pharmacy (ATC class) data:
  * class-specific base rates and weekday patterns
  * winter respiratory spikes driven by a flu signal (R03, N02BE, R06 partially)
  * spring antihistamine peak (R06), OTC promotion uplift, negative-binomial count noise
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import holidays
import numpy as np
import pandas as pd

ROSSMANN_START = "2013-01-01"
ROSSMANN_END = "2015-07-31"
PHARMA_START = "2014-01-02"
PHARMA_END = "2019-10-08"
GAP_START = "2014-07-01"
GAP_END = "2014-12-31"
N_GAP_STORES_FULL = 180
N_STORES_FULL = 1115
N_STATES = 12

ATC_CLASSES = ["M01AB", "M01AE", "N02BA", "N02BE", "N05B", "N05C", "R03", "R06"]
# Mean daily units, roughly matching the public pharma sales dataset.
ATC_BASE = {
    "M01AB": 5.0,
    "M01AE": 3.7,
    "N02BA": 3.9,
    "N02BE": 30.0,
    "N05B": 9.0,
    "N05C": 1.2,
    "R03": 5.5,
    "R06": 3.0,
}
OTC_CLASSES = {"M01AB", "M01AE", "N02BA", "N02BE", "R06"}


@dataclass(frozen=True)
class RawPaths:
    rossmann_train: Path
    rossmann_store: Path
    pharma_daily: Path
    flu_weekly: Path

    @classmethod
    def under(cls, raw_dir: Path) -> RawPaths:
        return cls(
            rossmann_train=raw_dir / "rossmann" / "train.csv",
            rossmann_store=raw_dir / "rossmann" / "store.csv",
            pharma_daily=raw_dir / "pharma" / "salesdaily.csv",
            flu_weekly=raw_dir / "flu" / "flunet_weekly.csv",
        )


# --------------------------------------------------------------------------------------
# Calendar helpers
# --------------------------------------------------------------------------------------


def german_state_holidays(dates: pd.DatetimeIndex) -> pd.Series:
    """Rossmann-style StateHoliday codes: 'a' public, 'b' Easter, 'c' Christmas, '0' none."""
    years = sorted(set(dates.year))
    cal = holidays.country_holidays("DE", years=years, language="en_US")
    by_day: dict[pd.Timestamp, str] = {}
    for day, name in cal.items():
        lname = name.lower()
        if "easter" in lname or "good friday" in lname:
            by_day[pd.Timestamp(day)] = "b"
        elif "christmas" in lname:
            by_day[pd.Timestamp(day)] = "c"
        else:
            by_day[pd.Timestamp(day)] = "a"
    return pd.Series([by_day.get(d, "0") for d in dates], index=dates)


def school_holiday_matrix(dates: pd.DatetimeIndex, rng: np.random.Generator) -> np.ndarray:
    """Boolean (N_STATES, n_days) matrix of school holidays per state, staggered summers."""
    n = len(dates)
    out = np.zeros((N_STATES, n), dtype=bool)
    doy = dates.dayofyear.to_numpy()
    years = dates.year.to_numpy()
    for s in range(N_STATES):
        summer_start = 180 + (s * 4) % 40  # staggered between late June and early August
        autumn_start = 280 + rng.integers(0, 14)
        for y in np.unique(years):
            m = years == y
            jitter = int(rng.integers(-5, 6))
            out[s, m & (doy >= summer_start + jitter) & (doy < summer_start + jitter + 42)] = True
            out[s, m & (doy >= autumn_start) & (doy < autumn_start + 10)] = True
            out[s, m & ((doy <= 6) | (doy >= 356))] = True  # Christmas break
            easter_start = 80 + int(rng.integers(0, 20))
            out[s, m & (doy >= easter_start) & (doy < easter_start + 14)] = True
    return out


def flu_signal(start: str, end: str, rng: np.random.Generator) -> pd.DataFrame:
    """Weekly influenza-like-illness rate per 100k (FluNet-style), one peak per winter."""
    weeks = pd.date_range(pd.Timestamp(start) - pd.Timedelta(days=400), end, freq="W-MON")
    t = np.arange(len(weeks))
    rate = np.full(len(weeks), 8.0)
    for season_year in sorted(set(weeks.year)):
        peak = pd.Timestamp(f"{season_year}-02-01") + pd.Timedelta(days=int(rng.integers(-28, 28)))
        height = float(rng.uniform(60, 220))
        width = float(rng.uniform(2.5, 4.5))  # weeks
        dist = (weeks - peak).days.to_numpy() / 7.0
        rate += height * np.exp(-0.5 * (dist / width) ** 2)
    rate *= np.exp(rng.normal(0, 0.08, len(t)))
    iso = weeks.isocalendar()
    return pd.DataFrame(
        {
            "iso_year": iso["year"].to_numpy(),
            "iso_week": iso["week"].to_numpy(),
            "week_start": weeks.strftime("%Y-%m-%d"),
            "ili_rate": np.round(rate, 2),
        }
    )


def _flu_daily(flu: pd.DataFrame, dates: pd.DatetimeIndex) -> np.ndarray:
    weekly = pd.Series(flu["ili_rate"].to_numpy(), index=pd.to_datetime(flu["week_start"]))
    return weekly.reindex(dates, method="ffill").fillna(weekly.iloc[0]).to_numpy()


# --------------------------------------------------------------------------------------
# Rossmann
# --------------------------------------------------------------------------------------


def generate_rossmann(
    n_stores: int = N_STORES_FULL, seed: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (train, store) DataFrames in the Kaggle Rossmann schema."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(ROSSMANN_START, ROSSMANN_END, freq="D")
    n_days = len(dates)
    dow = dates.dayofweek.to_numpy()  # 0 = Monday
    dom = dates.day.to_numpy()

    # ---- store attributes -------------------------------------------------------------
    store_ids = np.arange(1, n_stores + 1)
    store_type = rng.choice(["a", "b", "c", "d"], size=n_stores, p=[0.54, 0.015, 0.13, 0.315])
    assortment = np.where(
        store_type == "b",
        rng.choice(["a", "b", "c"], size=n_stores, p=[0.4, 0.5, 0.1]),
        rng.choice(["a", "c"], size=n_stores, p=[0.53, 0.47]),
    )
    comp_dist = np.round(np.exp(rng.normal(7.8, 1.3, n_stores)) / 10) * 10
    comp_dist[rng.random(n_stores) < 0.003] = np.nan
    comp_open_idx = np.where(
        rng.random(n_stores) < 0.25, rng.integers(60, n_days - 60, n_stores), -1
    )
    comp_month = np.full(n_stores, np.nan)
    comp_year = np.full(n_stores, np.nan)
    has_comp_date = rng.random(n_stores) < 0.68
    for i in range(n_stores):
        if comp_open_idx[i] >= 0:
            comp_month[i] = dates[comp_open_idx[i]].month
            comp_year[i] = dates[comp_open_idx[i]].year
        elif has_comp_date[i]:
            comp_month[i] = rng.integers(1, 13)
            comp_year[i] = rng.integers(2000, 2013)
    promo2 = rng.random(n_stores) < 0.49
    promo2_week = np.where(promo2, rng.integers(1, 50, n_stores), np.nan)
    promo2_year = np.where(promo2, rng.integers(2009, 2016, n_stores), np.nan)
    intervals = np.array(["Jan,Apr,Jul,Oct", "Feb,May,Aug,Nov", "Mar,Jun,Sept,Dec"])
    promo_interval = np.where(promo2, rng.choice(intervals, n_stores), "")
    state = rng.integers(0, N_STATES, n_stores)

    store = pd.DataFrame(
        {
            "Store": store_ids,
            "StoreType": store_type,
            "Assortment": assortment,
            "CompetitionDistance": comp_dist,
            "CompetitionOpenSinceMonth": comp_month,
            "CompetitionOpenSinceYear": comp_year,
            "Promo2": promo2.astype(int),
            "Promo2SinceWeek": promo2_week,
            "Promo2SinceYear": promo2_year,
            "PromoInterval": promo_interval,
        }
    )

    # ---- calendar drivers -------------------------------------------------------------
    state_hol = german_state_holidays(dates).to_numpy()
    is_public_hol = state_hol != "0"
    school = school_holiday_matrix(dates, rng)[state]  # (n_stores, n_days)
    # Promotions run Mon-Fri on alternating weeks (as in the competition data).
    week_idx = ((dates - dates[0]).days.to_numpy() + dates[0].dayofweek) // 7
    promo = ((week_idx % 2 == 0) & (dow < 5)).astype(int)
    promo = np.broadcast_to(promo, (n_stores, n_days)).copy()

    # ---- open/closed --------------------------------------------------------------------
    open_ = np.ones((n_stores, n_days), dtype=int)
    sunday_open = store_type == "b"
    open_[np.ix_(~sunday_open, dow == 6)] = 0
    hol_open = rng.random(n_stores) < 0.03
    open_[np.ix_(~hol_open, is_public_hol)] = 0
    # Refurbishment closures (~8% of stores, 1-6 week blocks).
    for j in np.flatnonzero(rng.random(n_stores) < 0.08):
        start = int(rng.integers(30, n_days - 60))
        open_[j, start : start + int(rng.integers(7, 43))] = 0

    # ---- demand level -------------------------------------------------------------------
    type_mult = {"a": 1.0, "b": 1.75, "c": 1.0, "d": 1.02}
    base = np.exp(rng.normal(np.log(5600), 0.33, n_stores)) * np.vectorize(type_mult.get)(
        store_type
    )
    base *= np.where(assortment == "c", 1.08, 1.0)
    base *= 1 - 0.05 * np.tanh(np.nan_to_num(-np.log(comp_dist / 5000), nan=-1.0))

    weekly = np.array([1.22, 1.03, 0.98, 0.96, 1.01, 0.86, 0.65])
    store_weekly = weekly[None, :] * np.exp(rng.normal(0, 0.03, (n_stores, 7)))
    level = base[:, None] * store_weekly[:, dow]

    doy = dates.dayofyear.to_numpy()
    xmas = np.where((dates.month == 12) & (dom <= 24), 1 + 0.45 * (dom / 24) ** 2, 1.0)
    annual = 1 + 0.04 * np.sin(2 * np.pi * (doy - 100) / 365.25)
    start_month = np.where(dom <= 3, 1.07, np.where(dom >= 28, 0.97, 1.0))
    level *= (xmas * annual * start_month)[None, :]

    trend = rng.normal(0, 0.08, n_stores)[:, None] * np.linspace(0, 1, n_days)[None, :]
    level *= np.exp(trend)

    promo_uplift = rng.uniform(0.18, 0.42, n_stores)
    level *= 1 + promo_uplift[:, None] * promo
    level *= 1 + 0.04 * school
    for j in np.flatnonzero(comp_open_idx >= 0):
        level[j, comp_open_idx[j] :] *= rng.uniform(0.80, 0.93)

    # Catch-up demand around closures.
    closed = open_ == 0
    before_closed = np.zeros_like(closed)
    before_closed[:, :-1] = closed[:, 1:] & ~closed[:, :-1]
    after_closed = np.zeros_like(closed)
    after_closed[:, 1:] = closed[:, :-1] & ~closed[:, 1:]
    level *= 1 + 0.12 * before_closed + 0.08 * after_closed

    # AR(1) multiplicative noise.
    eps = rng.normal(0, 0.06, (n_stores, n_days))
    ar = np.zeros_like(eps)
    for t in range(1, n_days):
        ar[:, t] = 0.6 * ar[:, t - 1] + eps[:, t]
    sales = level * np.exp(ar + rng.normal(0, 0.05, (n_stores, n_days)))
    sales = np.where(open_ == 1, np.round(sales), 0).astype(int)
    basket = rng.normal(9.5, 1.2, n_stores).clip(6, 14)
    customers = np.where(
        open_ == 1, np.round(sales / basket[:, None] * np.exp(rng.normal(0, 0.04, sales.shape))), 0
    ).astype(int)

    train = pd.DataFrame(
        {
            "Store": np.repeat(store_ids, n_days),
            "DayOfWeek": np.tile(dow + 1, n_stores),
            "Date": np.tile(dates.strftime("%Y-%m-%d"), n_stores),
            "Sales": sales.ravel(),
            "Customers": customers.ravel(),
            "Open": open_.ravel(),
            "Promo": np.where(open_ == 1, promo, 0).ravel(),
            "StateHoliday": np.tile(state_hol, n_stores),
            "SchoolHoliday": school.astype(int).ravel(),
        }
    )

    # The 2014 H2 gap: those store-days are absent from train.csv.
    n_gap = round(N_GAP_STORES_FULL * n_stores / N_STORES_FULL)
    gap_stores = rng.choice(store_ids, size=n_gap, replace=False)
    in_gap = (
        train["Store"].isin(gap_stores) & (train["Date"] >= GAP_START) & (train["Date"] <= GAP_END)
    )
    train = train.loc[~in_gap]
    # Kaggle file is sorted by date descending, then store.
    train = train.sort_values(["Date", "Store"], ascending=[False, True]).reset_index(drop=True)
    return train, store


# --------------------------------------------------------------------------------------
# Pharmacy ATC classes
# --------------------------------------------------------------------------------------


def generate_pharma(seed: int = 42, flu: pd.DataFrame | None = None) -> pd.DataFrame:
    """Return daily ATC-class unit sales in the Kaggle ``salesdaily.csv`` schema."""
    rng = np.random.default_rng(seed + 1)
    if flu is None:
        flu = flu_signal(PHARMA_START, PHARMA_END, np.random.default_rng(seed + 2))
    dates = pd.date_range(PHARMA_START, PHARMA_END, freq="D")
    n = len(dates)
    dow = dates.dayofweek.to_numpy()
    doy = dates.dayofyear.to_numpy()
    flu_d = _flu_daily(flu, dates)
    flu_z = flu_d / np.mean(flu_d)

    # OTC promotion weeks: roughly one week in six, Thursday to Wednesday.
    week = (np.arange(n) + 3) // 7
    promo_weeks = rng.random(week.max() + 1) < 0.17
    otc_promo = promo_weeks[week]

    weekday_otc = np.array([1.05, 1.0, 0.98, 1.0, 1.08, 1.12, 0.72])
    weekday_rx = np.array([1.18, 1.08, 1.04, 1.06, 1.12, 0.78, 0.55])
    t = np.linspace(0, 1, n)

    out: dict[str, np.ndarray | pd.Index] = {}
    for cls in ATC_CLASSES:
        lam = np.full(n, ATC_BASE[cls])
        lam *= (weekday_otc if cls in OTC_CLASSES else weekday_rx)[dow]
        lam *= np.exp(rng.normal(0.0, 0.12) * t)  # slow drift
        if cls == "R03":
            lam *= 0.55 + 0.45 * flu_z
        elif cls == "N02BE":
            lam *= 0.75 + 0.25 * flu_z
        elif cls == "R06":
            spring = np.exp(-0.5 * ((doy - 135) / 28) ** 2)
            lam *= 0.6 + 1.6 * spring + 0.08 * flu_z
        elif cls in {"M01AB", "M01AE"}:
            lam *= 1 + 0.06 * np.cos(2 * np.pi * (doy - 15) / 365.25)
        if cls in OTC_CLASSES:
            lam *= np.where(otc_promo, rng.uniform(1.2, 1.45), 1.0)
        # Negative-binomial counts (gamma-Poisson mixture) with dispersion k.
        k = 8.0
        units = rng.poisson(rng.gamma(k, lam / k))
        out[cls] = units.astype(float)

    df = pd.DataFrame({"datum": dates.strftime("%m/%d/%Y"), **out})
    df["Year"] = dates.year
    df["Month"] = dates.month
    df["Hour"] = 248
    df["Weekday Name"] = dates.day_name()
    df["OTCPromo"] = otc_promo.astype(int)
    return df


def write_synthetic_raw(raw_dir: Path, n_stores: int = N_STORES_FULL, seed: int = 42) -> RawPaths:
    """Generate all synthetic raw files under ``raw_dir`` in Kaggle layout."""
    paths = RawPaths.under(raw_dir)
    for p in (paths.rossmann_train, paths.pharma_daily, paths.flu_weekly):
        p.parent.mkdir(parents=True, exist_ok=True)
    flu = flu_signal(ROSSMANN_START, PHARMA_END, np.random.default_rng(seed + 2))
    train, store = generate_rossmann(n_stores=n_stores, seed=seed)
    train.to_csv(paths.rossmann_train, index=False)
    store.to_csv(paths.rossmann_store, index=False)
    generate_pharma(seed=seed, flu=flu).to_csv(paths.pharma_daily, index=False)
    flu.to_csv(paths.flu_weekly, index=False)
    (raw_dir / "SYNTHETIC").write_text(
        f"Generated by io/synthetic_data.py with seed={seed}, n_stores={n_stores}\n",
        encoding="utf-8",
    )
    return paths
