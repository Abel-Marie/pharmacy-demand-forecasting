"""Gold layer: origin-anchored feature rows for direct multi-horizon forecasting.

A row describes (series ``s``, forecast origin ``t``, horizon ``h``) with target date
``d = t + h``. Leakage contract (ADR 0004): every feature derived from the target or from an
exogenous series that is not known in advance uses only values at dates ``<= t``. Calendar,
promotion and holiday features describe ``d`` and are known in advance.

Target-derived features
  * ``lag_7``, ``lag_14``, ``lag_28``: y at ``t + 1 - k`` (the true lag for the 1-step target,
    anchored at the origin for longer horizons)
  * ``lag_364``: y at ``d - 364`` (same weekday one year earlier; requires ``h <= 364``)
  * ``same_dow_last`` / ``same_dow_mean_4w``: most recent same-weekday values at or before t
  * ``roll_mean_{7,14,28}`` and ``roll_std_{7,14,28}`` over the window ending at t
All target-derived features and the target itself are divided by a per-(series, origin)
``scale`` (mean of the last 56 observed days) so one global model can serve series of very
different sizes.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from pharmacy_demand_forecasting.features.panel import Panel

LAGS = (7, 14, 28)
WINDOWS = (7, 14, 28)
SCALE_WINDOW = 56
FOURIER_K = 3
PROXIMITY_CAP = 30


class _Prefix:
    """NaN-aware prefix sums so any window (a, b] statistic is O(1) and uses no data > b."""

    def __init__(self, y: np.ndarray) -> None:
        obs = ~np.isnan(y)
        v = np.where(obs, y, 0.0)
        zeros = np.zeros((y.shape[0], 1))
        self.s1 = np.concatenate([zeros, np.cumsum(v, axis=1)], axis=1)
        self.s2 = np.concatenate([zeros, np.cumsum(v * v, axis=1)], axis=1)
        self.n = np.concatenate([zeros, np.cumsum(obs, axis=1)], axis=1)

    def window(self, s: np.ndarray, t: np.ndarray, w: int) -> tuple[np.ndarray, np.ndarray]:
        """Mean and std of y[s, t-w+1 .. t] ignoring NaN."""
        lo = np.maximum(t + 1 - w, 0)
        n = self.n[s, t + 1] - self.n[s, lo]
        s1 = self.s1[s, t + 1] - self.s1[s, lo]
        s2 = self.s2[s, t + 1] - self.s2[s, lo]
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = np.where(n > 0, s1 / n, np.nan)
            var = np.where(n > 1, (s2 - s1 * s1 / n) / (n - 1), np.nan)
        return mean, np.sqrt(np.clip(var, 0, None))

    def expanding_mean(self, s: np.ndarray, t: np.ndarray) -> np.ndarray:
        n = self.n[s, t + 1]
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(n > 0, self.s1[s, t + 1] / n, np.nan)


def _take(y: np.ndarray, s: np.ndarray, idx: np.ndarray) -> np.ndarray:
    ok = idx >= 0
    out = np.full(s.shape, np.nan)
    out[ok] = y[s[ok], idx[ok]]
    return out


def _days_to_next(flag: np.ndarray) -> np.ndarray:
    """For each (s, t): days until the next flagged date (0 if flagged), capped."""
    S, T = flag.shape
    out = np.full((S, T), PROXIMITY_CAP, dtype=float)
    nxt = np.full(S, np.inf)
    for t in range(T - 1, -1, -1):
        nxt = np.where(flag[:, t] > 0, t, nxt)
        out[:, t] = np.minimum(nxt - t, PROXIMITY_CAP)
    return out


def _days_since_prev(flag: np.ndarray) -> np.ndarray:
    S, T = flag.shape
    out = np.full((S, T), PROXIMITY_CAP, dtype=float)
    prev = np.full(S, -np.inf)
    for t in range(T):
        prev = np.where(flag[:, t] > 0, t, prev)
        out[:, t] = np.minimum(t - prev, PROXIMITY_CAP)
    return out


class FeatureBuilder:
    """Precomputes calendar arrays once per panel; ``build`` gathers rows for any origins."""

    def __init__(self, panel: Panel) -> None:
        self.panel = panel
        self.prefix = _Prefix(np.where(panel.observed, panel.y, np.nan))
        self.y_obs = np.where(panel.observed, panel.y, np.nan)
        dates = panel.dates
        doy = dates.dayofyear.to_numpy()
        cal = {
            "dow": dates.dayofweek.to_numpy(),
            "dom": dates.day.to_numpy(),
            "month": dates.month.to_numpy(),
            "week_of_year": dates.isocalendar().week.to_numpy().astype(int),
        }
        for k in range(1, FOURIER_K + 1):
            cal[f"sin_{k}"] = np.sin(2 * np.pi * k * doy / 365.25)
            cal[f"cos_{k}"] = np.cos(2 * np.pi * k * doy / 365.25)
        self.calendar = cal
        self.holiday_next = self.holiday_prev = None
        if "is_holiday" in panel.exog:
            self.holiday_next = _days_to_next(panel.exog["is_holiday"])
            self.holiday_prev = _days_since_prev(panel.exog["is_holiday"])
        # Promotion flags for the day before / after the target date (known in advance).
        self.promo_prev = self.promo_next = None
        if "promo" in panel.exog:
            p = panel.exog["promo"]
            self.promo_prev = np.concatenate([np.zeros((p.shape[0], 1)), p[:, :-1]], axis=1)
            self.promo_next = np.concatenate([p[:, 1:], np.zeros((p.shape[0], 1))], axis=1)

    def build(
        self,
        origins: np.ndarray | list[int],
        horizon: int,
        series: np.ndarray | None = None,
        require_observed: bool = False,
    ) -> pd.DataFrame:
        """Feature rows for every series × origin × h in 1..horizon with target inside panel.

        ``require_observed`` keeps only rows whose target is an observed demand value (training);
        otherwise rows whose target day is a trading day are kept (prediction).
        """
        if horizon > 364:
            raise ValueError("lag_364 would leak for horizons above 364 days")
        p = self.panel
        series = np.arange(p.n_series) if series is None else np.asarray(series)
        origins = np.asarray(origins, dtype=int)
        s, t, h = np.meshgrid(series, origins, np.arange(1, horizon + 1), indexing="ij")
        s, t, h = s.ravel(), t.ravel(), h.ravel()
        d = t + h
        keep = d < p.n_dates
        s, t, h, d = s[keep], t[keep], h[keep], d[keep]
        mask = p.observed[s, d] if require_observed else p.available[s, d]
        s, t, h, d = s[mask], t[mask], h[mask], d[mask]

        scale, _ = self.prefix.window(s, t, SCALE_WINDOW)
        fallback = self.prefix.expanding_mean(s, t)
        scale = np.where(np.isfinite(scale) & (scale > 0), scale, fallback)
        scale = np.where(np.isfinite(scale) & (scale > 0), scale, 1.0)

        f: dict[str, np.ndarray] = {
            "series_idx": s,
            "origin_idx": t,
            "target_idx": d,
            "h": h,
            "scale": scale,
            "log_scale": np.log1p(scale),
        }
        for k in LAGS:
            f[f"lag_{k}"] = _take(self.y_obs, s, t + 1 - k) / scale
        f["lag_364"] = _take(self.y_obs, s, d - 364) / scale
        weeks_back = np.ceil(h / 7).astype(int)
        last_same = d - 7 * weeks_back
        f["same_dow_last"] = _take(self.y_obs, s, last_same) / scale
        stack = np.stack([_take(self.y_obs, s, last_same - 7 * j) for j in range(4)])
        n_ok = (~np.isnan(stack)).sum(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            f["same_dow_mean_4w"] = np.where(n_ok > 0, np.nansum(stack, axis=0) / n_ok, np.nan)
        f["same_dow_mean_4w"] = f["same_dow_mean_4w"] / scale
        for w in WINDOWS:
            mean, std = self.prefix.window(s, t, w)
            f[f"roll_mean_{w}"] = mean / scale
            f[f"roll_std_{w}"] = std / scale

        for name, arr in self.calendar.items():
            f[name] = arr[d]
        for name, arr in p.exog.items():
            f[name] = arr[s, d]
        if self.holiday_next is not None and self.holiday_prev is not None:
            f["days_to_holiday"] = self.holiday_next[s, d]
            f["days_since_holiday"] = self.holiday_prev[s, d]
        if self.promo_prev is not None and self.promo_next is not None:
            f["promo_prev_day"] = self.promo_prev[s, d]
            f["promo_next_day"] = self.promo_next[s, d]
        # Exogenous series observed with a reporting delay: last value known at the origin
        # is the one for the week before the origin.
        for name, arr in p.lagged_exog.items():
            f[f"{name}_at_origin"] = _take(arr, s, t - 7)
            f[f"{name}_change"] = f[f"{name}_at_origin"] - _take(arr, s, t - 14)
        for col in p.static.columns:
            f[col] = p.static[col].to_numpy()[s]

        df = pd.DataFrame(f)
        y_raw = p.y[s, d]
        df["y_raw"] = np.where(p.observed[s, d], y_raw, np.nan)
        df["target"] = df["y_raw"] / scale
        return df


ID_COLUMNS = ("series_idx", "origin_idx", "target_idx", "scale", "y_raw", "target")


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in ID_COLUMNS]


def training_origins(cutoff: int, horizon: int, n_origins: int, step: int = 7) -> np.ndarray:
    """Weekly origins whose full horizon ends at or before ``cutoff`` (no peeking)."""
    last = cutoff - horizon
    origins = last - step * np.arange(n_origins)
    return np.sort(origins[origins > 364])


def write_gold(builder: FeatureBuilder, origins: np.ndarray, horizon: int, path: str) -> None:
    df = builder.build(origins, horizon, require_observed=True)
    df.to_parquet(path, index=False)
