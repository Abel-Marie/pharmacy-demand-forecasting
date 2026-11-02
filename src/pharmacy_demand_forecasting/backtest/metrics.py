"""Forecast accuracy metrics. All functions ignore NaN actuals."""

from __future__ import annotations

import numpy as np


def _mask(y: np.ndarray, *arrs: np.ndarray) -> np.ndarray:
    m = ~np.isnan(y)
    for a in arrs:
        m &= ~np.isnan(a)
    return m


def wape(y: np.ndarray, yhat: np.ndarray) -> float:
    """Weighted absolute percentage error: sum|y - yhat| / sum|y|."""
    m = _mask(y, yhat)
    denom = np.abs(y[m]).sum()
    return float(np.abs(y[m] - yhat[m]).sum() / denom) if denom > 0 else float("nan")


def bias(y: np.ndarray, yhat: np.ndarray) -> float:
    """Signed relative bias: sum(yhat - y) / sum(y). Positive = over-forecast."""
    m = _mask(y, yhat)
    denom = y[m].sum()
    return float((yhat[m] - y[m]).sum() / denom) if denom != 0 else float("nan")


def seasonal_naive_scale(y_train: np.ndarray, m: int = 7, squared: bool = False) -> np.ndarray:
    """Per-series in-sample mean (absolute or squared) error of the lag-``m`` naive forecast."""
    diff = y_train[:, m:] - y_train[:, :-m]
    err = diff**2 if squared else np.abs(diff)
    with np.errstate(invalid="ignore"):
        scale = np.nanmean(err, axis=1)
    return np.where(np.isfinite(scale) & (scale > 0), scale, np.nan)


def mase(y: np.ndarray, yhat: np.ndarray, scale: np.ndarray) -> float:
    """Mean absolute scaled error, averaged across series. ``y``/``yhat`` are (S, H)."""
    with np.errstate(invalid="ignore"):
        per_series = np.nanmean(np.abs(y - yhat), axis=1) / scale
    return float(np.nanmean(per_series))


def rmsse(y: np.ndarray, yhat: np.ndarray, scale_sq: np.ndarray) -> float:
    """Root mean squared scaled error, averaged across series."""
    with np.errstate(invalid="ignore"):
        per_series = np.sqrt(np.nanmean((y - yhat) ** 2, axis=1) / scale_sq)
    return float(np.nanmean(per_series))


def pinball(y: np.ndarray, q_pred: np.ndarray, q: float) -> np.ndarray:
    diff = y - q_pred
    return np.maximum(q * diff, (q - 1) * diff)


def scaled_pinball(y: np.ndarray, quantiles: dict[float, np.ndarray]) -> float:
    """Mean pinball loss across quantiles, divided by mean |y| (scale-free)."""
    losses = []
    for q, pred in quantiles.items():
        m = _mask(y, pred)
        losses.append(pinball(y[m], pred[m], q).mean())
    m = ~np.isnan(y)
    return float(np.mean(losses) / np.abs(y[m]).mean())


def coverage(y: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> float:
    m = _mask(y, lo, hi)
    return float(((y[m] >= lo[m]) & (y[m] <= hi[m])).mean())
