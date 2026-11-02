"""Rolling-origin backtest engine (ADR 0003).

A *forecaster* is any callable ``(panel, cutoff, horizon) -> Forecast`` that only reads data at
or before ``cutoff``. The engine runs every forecaster at every cutoff, sets forecasts for
non-trading days to zero, scores only observed demand days, and returns tidy results.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from pharmacy_demand_forecasting.backtest import metrics as M
from pharmacy_demand_forecasting.features.panel import Panel

log = logging.getLogger(__name__)


@dataclass
class Forecast:
    point: np.ndarray  # (S, H)
    quantiles: dict[float, np.ndarray] = field(default_factory=dict)  # q -> (S, H)
    extras: dict[str, object] = field(default_factory=dict)


Forecaster = Callable[[Panel, int, int], Forecast]


@dataclass(frozen=True)
class BacktestSpec:
    horizon: int
    n_cutoffs: int
    step: int
    season_length: int = 7
    scale_window: int = 365


def make_cutoffs(n_dates: int, spec: BacktestSpec) -> list[int]:
    """Cutoff indices (inclusive last training day). Test windows do not overlap."""
    last = n_dates - 1 - spec.horizon
    cutoffs = [last - spec.step * i for i in range(spec.n_cutoffs)]
    if min(cutoffs) < 2 * 365:
        raise ValueError("not enough history for the requested cutoffs")
    return sorted(cutoffs)


def _window(panel: Panel, cutoff: int, horizon: int) -> tuple[np.ndarray, np.ndarray]:
    sl = slice(cutoff + 1, cutoff + 1 + horizon)
    y = np.where(panel.observed[:, sl], panel.y[:, sl], np.nan)
    return y, panel.available[:, sl]


def score(
    y: np.ndarray,
    fc: Forecast,
    scale: np.ndarray,
    scale_sq: np.ndarray,
    lo_q: float = 0.1,
    hi_q: float = 0.9,
) -> dict[str, float]:
    out = {
        "wape": M.wape(y, fc.point),
        "bias": M.bias(y, fc.point),
        "mase": M.mase(y, fc.point, scale),
        "rmsse": M.rmsse(y, fc.point, scale_sq),
    }
    if fc.quantiles:
        out["pinball"] = M.scaled_pinball(y, fc.quantiles)
        if lo_q in fc.quantiles and hi_q in fc.quantiles:
            out["coverage_80"] = M.coverage(y, fc.quantiles[lo_q], fc.quantiles[hi_q])
    return out


@dataclass
class BacktestResult:
    metrics: pd.DataFrame  # one row per (model, cutoff) plus pooled rows with cutoff == -1
    forecasts: pd.DataFrame  # tidy long table of every forecast


def run_backtest(
    panel: Panel, forecasters: dict[str, Forecaster], spec: BacktestSpec
) -> BacktestResult:
    cutoffs = make_cutoffs(panel.n_dates, spec)
    rows: list[dict[str, Any]] = []
    frames: list[pd.DataFrame] = []
    pooled: dict[str, dict[str, list[np.ndarray]]] = {}
    for cutoff in cutoffs:
        y, avail = _window(panel, cutoff, spec.horizon)
        train = np.where(panel.observed[:, : cutoff + 1], panel.y[:, : cutoff + 1], np.nan)
        train = train[:, -spec.scale_window :]
        scale = M.seasonal_naive_scale(train, spec.season_length)
        scale_sq = M.seasonal_naive_scale(train, spec.season_length, squared=True)
        for name, fn in forecasters.items():
            t0 = time.perf_counter()
            fc = fn(panel, cutoff, spec.horizon)
            fc.point = np.where(avail, np.clip(fc.point, 0, None), 0.0)
            fc.quantiles = {
                q: np.where(avail, np.clip(v, 0, None), 0.0) for q, v in fc.quantiles.items()
            }
            elapsed = time.perf_counter() - t0
            m = score(y, fc, scale, scale_sq)
            rows.append(
                {"model": name, "cutoff": str(panel.dates[cutoff].date()), **m, "seconds": elapsed}
            )
            log.info(
                "%s %s cutoff=%s wape=%.4f", panel.name, name, panel.dates[cutoff].date(), m["wape"]
            )
            p = pooled.setdefault(name, {"y": [], "point": [], "scale": [], "scale_sq": []})
            p["y"].append(y)
            p["point"].append(fc.point)
            p["scale"].append(scale)
            p["scale_sq"].append(scale_sq)
            for q, v in fc.quantiles.items():
                p.setdefault(f"q{q}", []).append(v)
            frames.append(_tidy(panel, cutoff, spec.horizon, name, y, avail, fc))

    for name, p in pooled.items():
        y = np.concatenate(p["y"])
        fc = Forecast(
            point=np.concatenate(p["point"]),
            quantiles={float(k[1:]): np.concatenate(v) for k, v in p.items() if k.startswith("q")},
        )
        m = score(y, fc, np.concatenate(p["scale"]), np.concatenate(p["scale_sq"]))
        secs = sum(float(r["seconds"]) for r in rows if r["model"] == name)
        rows.append({"model": name, "cutoff": "pooled", **m, "seconds": secs})
    return BacktestResult(pd.DataFrame(rows), pd.concat(frames, ignore_index=True))


def _tidy(
    panel: Panel,
    cutoff: int,
    horizon: int,
    model: str,
    y: np.ndarray,
    avail: np.ndarray,
    fc: Forecast,
) -> pd.DataFrame:
    s, h = np.meshgrid(np.arange(panel.n_series), np.arange(horizon), indexing="ij")
    df = pd.DataFrame(
        {
            "model": model,
            "cutoff": panel.dates[cutoff],
            "series_id": panel.series_ids[s.ravel()],
            "h": h.ravel() + 1,
            "date": panel.dates[cutoff + 1 + h.ravel()],
            "y": y.ravel(),
            "available": avail.ravel(),
            "yhat": fc.point.ravel(),
        }
    )
    for q, v in sorted(fc.quantiles.items()):
        df[f"q{round(q * 100):02d}"] = v.ravel()
    return df


def pooled_table(result: BacktestResult) -> pd.DataFrame:
    cols = ["model", "wape", "mase", "rmsse", "bias", "pinball", "coverage_80", "seconds"]
    t = result.metrics[result.metrics["cutoff"] == "pooled"]
    return t.reindex(columns=[c for c in cols if c in t.columns]).reset_index(drop=True)
