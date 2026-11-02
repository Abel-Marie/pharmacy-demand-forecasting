"""Global LightGBM forecasters: one model across all series and horizons.

* Point model: L2 objective on the scaled target.
* Quantile models: ``alpha in {0.1, 0.5, 0.9}`` on the scaled target.
* Conformal calibration (CQR): a calibration copy of the P10/P90 models is trained on origins
  whose targets end before a held-out calibration window (the last ``calib_weeks`` weekly
  origins). The conformity score ``max(q_lo - y, y - q_hi)`` on that window gives an additive
  widening (or narrowing) applied to the final P10/P90, which are retrained on all origins.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from pharmacy_demand_forecasting.backtest.engine import Forecast, Forecaster
from pharmacy_demand_forecasting.features.gold import (
    FeatureBuilder,
    feature_columns,
    training_origins,
)
from pharmacy_demand_forecasting.features.panel import Panel

log = logging.getLogger(__name__)

DEFAULT_PARAMS: dict[str, Any] = {
    "n_estimators": 400,
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_child_samples": 50,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "verbose": -1,
}


@dataclass
class LGBMConfig:
    params: dict[str, Any] = field(default_factory=lambda: dict(DEFAULT_PARAMS))
    quantiles: tuple[float, ...] = (0.1, 0.5, 0.9)
    train_origins: int = 16
    calib_weeks: int = 4
    residual_origins: int = 12  # recent training origins kept for MinT covariance estimates
    conformal: bool = True
    seed: int = 42


def _train(
    df: pd.DataFrame,
    features: list[str],
    cat: list[str],
    objective: str,
    cfg: LGBMConfig,
    alpha: float | None = None,
) -> lgb.Booster:
    params = {k: v for k, v in cfg.params.items() if k != "n_estimators"}
    params.update(
        objective=objective,
        seed=cfg.seed,
        deterministic=True,
        force_col_wise=True,
        num_threads=0,
    )
    if alpha is not None:
        params["alpha"] = alpha
    ds = lgb.Dataset(df[features], label=df["target"], categorical_feature=cat, free_raw_data=True)
    return lgb.train(params, ds, num_boost_round=int(cfg.params.get("n_estimators", 400)))


@dataclass
class FittedLGBM:
    features: list[str]
    point: lgb.Booster
    quantile_models: dict[float, lgb.Booster]
    conformal_offset: float  # in scaled-target units
    residual_frame: pd.DataFrame  # columns s, origin, h, r: in-sample P50 residuals
    oos_residual_frame: pd.DataFrame | None = None  # same, out-of-sample on the calib window

    def predict_frame(self, rows: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=rows.index)
        x = rows[self.features]
        out["point"] = self.point.predict(x) * rows["scale"]
        qs = {q: m.predict(x) for q, m in self.quantile_models.items()}
        ordered = np.sort(np.stack([qs[q] for q in sorted(qs)]), axis=0)  # no crossing
        for i, q in enumerate(sorted(qs)):
            val = ordered[i]
            if q < 0.5:
                val = val - self.conformal_offset
            elif q > 0.5:
                val = val + self.conformal_offset
            out[q] = val * rows["scale"]
        return out


def fit_global_lgbm(
    builder: FeatureBuilder, cutoff: int, horizon: int, cfg: LGBMConfig
) -> FittedLGBM:
    panel = builder.panel
    origins = training_origins(cutoff, horizon, cfg.train_origins)
    train = builder.build(origins, horizon, require_observed=True)
    features = feature_columns(train)
    cat = [c for c in panel.categorical if c in features]
    point = _train(train, features, cat, "regression", cfg)
    qmodels = {q: _train(train, features, cat, "quantile", cfg, alpha=q) for q in cfg.quantiles}

    offset = 0.0
    oos_residuals = None
    lo, hi = min(cfg.quantiles), max(cfg.quantiles)
    if cfg.conformal and lo < 0.5 < hi:
        cal_origins = origins[-cfg.calib_weeks :]
        first_cal_target = cal_origins.min() + 1
        fit_origins = origins[origins + horizon < first_cal_target]
        if len(fit_origins) >= 2:
            fit_df = train[train["origin_idx"].isin(fit_origins)]
            cal_df = train[train["origin_idx"].isin(cal_origins)]
            m_lo = _train(fit_df, features, cat, "quantile", cfg, alpha=lo)
            m_hi = _train(fit_df, features, cat, "quantile", cfg, alpha=hi)
            p_lo = m_lo.predict(cal_df[features])
            p_hi = m_hi.predict(cal_df[features])
            y = cal_df["target"].to_numpy()
            scores = np.maximum(p_lo - y, y - p_hi)
            n = len(scores)
            level = min(1.0, (hi - lo) * (1 + 1 / n))
            offset = float(np.quantile(scores, level))
            # Out-of-sample P50 residuals on the calibration window (for MinT covariances).
            m_mid = _train(fit_df, features, cat, "quantile", cfg, alpha=0.5)
            oos_residuals = _residuals(cal_df, m_mid.predict(cal_df[features]))

    # In-sample residuals on the most recent origins (used for MinT covariance estimates).
    recent = train[train["origin_idx"].isin(origins[-cfg.residual_origins :])]
    residuals = _residuals(recent, qmodels.get(0.5, point).predict(recent[features]))
    return FittedLGBM(features, point, qmodels, offset, residuals, oos_residuals)


def _residuals(rows: pd.DataFrame, scaled_pred: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "s": rows["series_idx"].to_numpy(),
            "origin": rows["origin_idx"].to_numpy(),
            "h": rows["h"].to_numpy(),
            "r": rows["y_raw"].to_numpy() - scaled_pred * rows["scale"].to_numpy(),
        }
    )


def forecast_matrix(
    fitted: FittedLGBM, builder: FeatureBuilder, origin: int, horizon: int
) -> Forecast:
    """Predict h = 1..horizon from ``origin``; non-trading days are left at 0."""
    panel = builder.panel
    rows = builder.build([origin], horizon)
    pred = fitted.predict_frame(rows)
    s = rows["series_idx"].to_numpy()
    h = rows["h"].to_numpy() - 1
    point = np.zeros((panel.n_series, horizon))
    point[s, h] = pred["point"].clip(lower=0).to_numpy()
    quants = {}
    for q in fitted.quantile_models:
        arr = np.zeros((panel.n_series, horizon))
        arr[s, h] = pred[q].clip(lower=0).to_numpy()
        quants[q] = arr
    return Forecast(point=point, quantiles=quants, extras={"fitted": fitted})


class LGBMForecasterFactory:
    """Caches one FeatureBuilder and one fitted model per (panel, cutoff)."""

    def __init__(self, cfg: LGBMConfig) -> None:
        self.cfg = cfg
        self._builders: dict[int, FeatureBuilder] = {}
        self.fitted: dict[tuple[str, int], FittedLGBM] = {}

    def builder(self, panel: Panel) -> FeatureBuilder:
        key = id(panel)
        if key not in self._builders:
            self._builders[key] = FeatureBuilder(panel)
        return self._builders[key]

    def fit(self, panel: Panel, cutoff: int, horizon: int) -> FittedLGBM:
        key = (panel.name, cutoff)
        if key not in self.fitted:
            log.info(
                "training global LightGBM on %s up to %s", panel.name, panel.dates[cutoff].date()
            )
            self.fitted[key] = fit_global_lgbm(self.builder(panel), cutoff, horizon, self.cfg)
        return self.fitted[key]

    def point_forecaster(self) -> Forecaster:
        def forecaster(panel: Panel, cutoff: int, horizon: int) -> Forecast:
            fitted = self.fit(panel, cutoff, horizon)
            fc = forecast_matrix(fitted, self.builder(panel), cutoff, horizon)
            return Forecast(point=fc.point, extras=fc.extras)

        return forecaster

    def quantile_forecaster(self) -> Forecaster:
        def forecaster(panel: Panel, cutoff: int, horizon: int) -> Forecast:
            fitted = self.fit(panel, cutoff, horizon)
            fc = forecast_matrix(fitted, self.builder(panel), cutoff, horizon)
            return Forecast(point=fc.quantiles[0.5], quantiles=fc.quantiles, extras=fc.extras)

        return forecaster


def feature_importance(fitted: FittedLGBM) -> pd.DataFrame:
    gain = fitted.point.feature_importance(importance_type="gain")
    df = pd.DataFrame({"feature": fitted.features, "gain": gain})
    df["share"] = df["gain"] / df["gain"].sum()
    return df.sort_values("gain", ascending=False, ignore_index=True)
