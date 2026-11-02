"""Statistical baselines, vectorised across series.

* Seasonal naive (m = 7): the most recent observed value on the same weekday.
* Seasonal exponential smoothing, ETS(A,N,A) with m = 7: per-series smoothing parameters chosen
  from a small grid by in-sample one-step squared error. Missing (closed) days skip the update.
* Moving average: flat forecast equal to the mean of the last 28 observed days.

Prediction intervals come from the empirical distribution of each baseline's own errors at
earlier origins inside the training window (horizon-matched, per series), so every model is
scored with the same pinball/coverage metrics.
"""

from __future__ import annotations

import warnings

import numpy as np

from pharmacy_demand_forecasting.backtest.engine import Forecast
from pharmacy_demand_forecasting.features.panel import Panel

QUANTILES = (0.1, 0.5, 0.9)
N_INTERVAL_ORIGINS = 8


def _history(panel: Panel, cutoff: int) -> np.ndarray:
    return np.where(panel.observed[:, : cutoff + 1], panel.y[:, : cutoff + 1], np.nan)


def seasonal_naive_point(y_hist: np.ndarray, horizon: int, m: int = 7) -> np.ndarray:
    S, T = y_hist.shape
    out = np.full((S, horizon), np.nan)
    for h in range(1, horizon + 1):
        idx = T - 1 + h - m * int(np.ceil(h / m))
        vals = np.full(S, np.nan)
        # Walk back whole seasons until an observed value is found (handles closed days).
        while idx >= 0 and np.isnan(vals).any():
            vals = np.where(np.isnan(vals), y_hist[:, idx], vals)
            idx -= m
        out[:, h - 1] = vals
    tail = y_hist[:, -28:]
    n = (~np.isnan(tail)).sum(axis=1, keepdims=True)
    fallback = np.nansum(tail, axis=1, keepdims=True) / np.maximum(n, 1)
    return np.where(np.isnan(out), fallback, out)


def moving_average_point(y_hist: np.ndarray, horizon: int, window: int = 28) -> np.ndarray:
    tail = y_hist[:, -window:]
    n = (~np.isnan(tail)).sum(axis=1, keepdims=True)
    mean = np.where(n > 0, np.nansum(tail, axis=1, keepdims=True) / np.maximum(n, 1), 0.0)
    return np.repeat(mean, horizon, axis=1)


ALPHAS = (0.05, 0.1, 0.2, 0.35)
GAMMAS = (0.05, 0.15, 0.3)


def _ets_run(
    y: np.ndarray, alpha: float, gamma: float, m: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Additive-seasonal ETS without trend. Returns (level, seasonal state, one-step SSE)."""
    S, T = y.shape
    init = y[:, : 4 * m]
    level = np.nan_to_num(np.nanmean(init, axis=1), nan=0.0)
    season = np.zeros((S, m))
    for j in range(m):
        col = init[:, j::m]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # all-closed weekday -> 0
            season[:, j] = np.nan_to_num(np.nanmean(col, axis=1) - level)
    sse = np.zeros(S)
    count = np.zeros(S)
    start_err = max(T - 365, 4 * m)
    for t in range(T):
        j = t % m
        pred = level + season[:, j]
        obs = ~np.isnan(y[:, t])
        err = np.where(obs, y[:, t] - pred, 0.0)
        if t >= start_err:
            sse += err * err
            count += obs
        new_level = level + alpha * err
        season[:, j] = np.where(
            obs, season[:, j] + gamma * (y[:, t] - new_level - season[:, j]), season[:, j]
        )
        level = np.where(obs, new_level, level)
    return level, season, sse / np.maximum(count, 1)


def ets_point(y_hist: np.ndarray, horizon: int, m: int = 7) -> np.ndarray:
    S, T = y_hist.shape
    best_mse = np.full(S, np.inf)
    best = np.zeros((S, horizon))
    for a in ALPHAS:
        for g in GAMMAS:
            level, season, mse = _ets_run(y_hist, a, g, m)
            phase = (T + np.arange(horizon)) % m
            fc = level[:, None] + season[:, phase]
            better = mse < best_mse
            best[better] = fc[better]
            best_mse = np.where(better, mse, best_mse)
    return best


POINT_FNS = {
    "seasonal_naive": seasonal_naive_point,
    "ets": ets_point,
    "moving_average": moving_average_point,
}


def empirical_quantiles(
    panel: Panel,
    cutoff: int,
    horizon: int,
    point_fn,
    point: np.ndarray,
    quantiles: tuple[float, ...] = QUANTILES,
    n_origins: int = N_INTERVAL_ORIGINS,
) -> dict[float, np.ndarray]:
    """Quantiles = point forecast + per-series empirical error quantiles at earlier origins."""
    errs = []
    for k in range(1, n_origins + 1):
        origin = cutoff - k * horizon
        if origin < 4 * 7 + 28:
            break
        hist = _history(panel, origin)
        fc = point_fn(hist, horizon)
        sl = slice(origin + 1, origin + 1 + horizon)
        actual = np.where(panel.observed[:, sl], panel.y[:, sl], np.nan)
        errs.append(actual - fc)
    e = np.concatenate(errs, axis=1)
    out = {}
    for q in quantiles:
        with np.errstate(invalid="ignore"):
            eq = np.nanquantile(e, q, axis=1)
        out[q] = point + np.nan_to_num(eq)[:, None]
    return out


def make_baseline(name: str):
    point_fn = POINT_FNS[name]

    def forecaster(panel: Panel, cutoff: int, horizon: int) -> Forecast:
        hist = _history(panel, cutoff)
        point = point_fn(hist, horizon)
        return Forecast(
            point=point, quantiles=empirical_quantiles(panel, cutoff, horizon, point_fn, point)
        )

    forecaster.__name__ = name
    return forecaster
