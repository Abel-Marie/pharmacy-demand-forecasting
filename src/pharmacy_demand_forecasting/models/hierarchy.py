"""Hierarchical reconciliation by exact linear projection (bottom-up, OLS, WLS, MinTrace).

Hierarchies
  * ATC: 8 drug classes → Rx / OTC segment → total pharmacy volume (daily).
  * Stores: 1,115 stores → 4 store types → chain total (weekly buckets, because closed days
    make daily store-level coherence trivially dominated by zeros).

Given base forecasts ``ŷ`` for every node (rows ordered aggregates first, then bottom series),
the reconciled forecasts are ``S P ŷ`` with ``P = (Sᵀ W⁻¹ S)⁻¹ Sᵀ W⁻¹``. MinTrace(shrink) uses
the Schäfer–Strimmer shrinkage estimate of the base-forecast error covariance ``W``
(Wickramasuriya, Athanasopoulos & Hyndman, 2019).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from pharmacy_demand_forecasting.backtest import metrics as M
from pharmacy_demand_forecasting.backtest.engine import BacktestSpec, make_cutoffs
from pharmacy_demand_forecasting.features.panel import Panel, aggregate_panel
from pharmacy_demand_forecasting.models.lgbm import LGBMForecasterFactory, forecast_matrix

METHODS = ("base", "bottom_up", "ols", "wls_struct", "mint_shrink", "mint_shrink_oos")
# MinT variants differ only in which residuals estimate W: in-sample residuals of the final
# models on recent training origins, or out-of-sample residuals of the calibration models.


@dataclass
class Hierarchy:
    levels: list[tuple[str, dict[str, np.ndarray]]]  # aggregate levels, top first
    n_bottom: int

    @property
    def groups(self) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for _, g in self.levels:
            out.update(g)
        return out

    @property
    def level_of_row(self) -> list[str]:
        rows = [name for name, g in self.levels for _ in g]
        return rows + ["bottom"] * self.n_bottom

    def summing_matrix(self) -> np.ndarray:
        agg = np.zeros((len(self.groups), self.n_bottom))
        for i, members in enumerate(self.groups.values()):
            agg[i, members] = 1.0
        return np.vstack([agg, np.eye(self.n_bottom)])


def shrink_covariance(residuals: np.ndarray) -> np.ndarray:
    """Schäfer–Strimmer shrinkage of the (uncentred) covariance towards its diagonal.

    ``residuals`` has shape (n_samples, n_series).
    """
    x = np.nan_to_num(residuals)
    n, _ = x.shape
    cov = x.T @ x / n
    target = np.diag(np.diag(cov))
    sd = np.sqrt(np.clip(np.diag(cov), 1e-12, None))
    xs = x / sd
    corr = xs.T @ xs / n
    v = (1 / (n * (n - 1))) * ((xs**2).T @ (xs**2) - (xs.T @ xs) ** 2 / n)
    np.fill_diagonal(v, 0.0)
    d = (corr - np.eye(len(corr))) ** 2
    lam = float(np.clip(v.sum() / max(d.sum(), 1e-12), 0.0, 1.0))
    return lam * target + (1 - lam) * cov


def projection(S: np.ndarray, method: str, residuals: np.ndarray | None = None) -> np.ndarray:
    """Return P (n_bottom × n_all) for the chosen method."""
    n_all, n_bottom = S.shape
    if method == "bottom_up":
        return np.hstack([np.zeros((n_bottom, n_all - n_bottom)), np.eye(n_bottom)])
    if method == "ols":
        w_inv = np.eye(n_all)
    elif method == "wls_struct":
        w_inv = np.diag(1.0 / S.sum(axis=1))
    elif method in {"wls_var", "mint_shrink"}:
        if residuals is None:
            raise ValueError(f"{method} needs residuals")
        if method == "wls_var":
            var = np.nanmean(np.nan_to_num(residuals) ** 2, axis=0)
            w_inv = np.diag(1.0 / np.clip(var, 1e-9, None))
        else:
            w = shrink_covariance(residuals)
            w_inv = np.linalg.pinv(w)
    else:
        raise ValueError(method)
    st_w = S.T @ w_inv
    return np.linalg.solve(st_w @ S, st_w)


def reconcile(
    base: np.ndarray, S: np.ndarray, method: str, residuals: np.ndarray | None = None
) -> np.ndarray:
    if method == "base":
        return base
    return S @ projection(S, method, residuals) @ base


def _weekly(arr: np.ndarray) -> np.ndarray:
    n, h = arr.shape
    return arr[:, : h - h % 7].reshape(n, h // 7, 7).sum(axis=2)


def _residual_matrix(fitted_res: pd.DataFrame, n_series: int, weekly: bool) -> pd.DataFrame:
    df = fitted_res.copy()
    if weekly:
        df["h"] = (df["h"] - 1) // 7
        df = df.groupby(["s", "origin", "h"], as_index=False).agg(r=("r", "sum"))
    df["key"] = df["origin"] * 1000 + df["h"]
    wide = df.pivot_table(index="key", columns="s", values="r")
    return wide.reindex(columns=range(n_series))


def _stack_residuals(
    agg_res: pd.DataFrame, bottom_res: pd.DataFrame, agg: Panel, bottom: Panel, weekly: bool
) -> np.ndarray:
    """(n_samples, n_agg + n_bottom) residual matrix aligned on (origin, horizon) keys."""
    return pd.concat(
        [
            _residual_matrix(agg_res, agg.n_series, weekly),
            _residual_matrix(bottom_res, bottom.n_series, weekly).rename(
                columns=lambda c: c + agg.n_series
            ),
        ],
        axis=1,
    ).to_numpy()


def evaluate_hierarchy(
    bottom: Panel,
    hierarchy: Hierarchy,
    factory: LGBMForecasterFactory,
    spec: BacktestSpec,
    weekly: bool,
) -> pd.DataFrame:
    """WAPE per hierarchy level for every reconciliation method, pooled over cutoffs."""
    agg = aggregate_panel(bottom, hierarchy.groups, name=f"{bottom.name}_agg")
    agg_factory = LGBMForecasterFactory(factory.cfg)
    S = hierarchy.summing_matrix()
    levels = np.array(hierarchy.level_of_row)
    collected: dict[str, list[np.ndarray]] = {m: [] for m in METHODS}
    actuals: list[np.ndarray] = []

    for cutoff in make_cutoffs(bottom.n_dates, spec):
        H = spec.horizon
        fb = factory.fit(bottom, cutoff, H)
        fa = agg_factory.fit(agg, cutoff, H)
        base_b = forecast_matrix(fb, factory.builder(bottom), cutoff, H).quantiles[0.5]
        base_a = forecast_matrix(fa, agg_factory.builder(agg), cutoff, H).quantiles[0.5]
        sl = slice(cutoff + 1, cutoff + 1 + H)
        y_b = np.where(bottom.available[:, sl], bottom.y[:, sl], 0.0)
        y_a = S[: len(hierarchy.groups)] @ np.nan_to_num(y_b)
        y_all = np.vstack([y_a, y_b])
        base = np.vstack([base_a, base_b])
        res = _stack_residuals(fa.residual_frame, fb.residual_frame, agg, bottom, weekly)
        oos = res
        if fa.oos_residual_frame is not None and fb.oos_residual_frame is not None:
            oos = _stack_residuals(
                fa.oos_residual_frame, fb.oos_residual_frame, agg, bottom, weekly
            )
        if weekly:
            base, y_all = _weekly(base), _weekly(y_all)
        actuals.append(y_all)
        for m in METHODS:
            if m == "mint_shrink_oos":
                collected[m].append(reconcile(base, S, "mint_shrink", residuals=oos))
            else:
                collected[m].append(reconcile(base, S, m, residuals=res))

    y = np.concatenate(actuals, axis=1)
    rows = []
    for m in METHODS:
        pred = np.concatenate(collected[m], axis=1)
        row: dict[str, object] = {"method": m}
        for lvl in [name for name, _ in hierarchy.levels] + ["bottom"]:
            sel = levels == lvl
            row[lvl] = M.wape(y[sel], pred[sel])
        coherent = np.allclose(
            S[: len(hierarchy.groups)] @ pred[len(hierarchy.groups) :],
            pred[: len(hierarchy.groups)],
            rtol=1e-6,
            atol=1e-6,
        )
        row["coherent"] = coherent
        rows.append(row)
    return pd.DataFrame(rows)


def atc_hierarchy(panel: Panel, rx_classes: list[str]) -> Hierarchy:
    ids = list(panel.series_ids)
    rx = np.array([i for i, c in enumerate(ids) if c in rx_classes])
    otc = np.array([i for i, c in enumerate(ids) if c not in rx_classes])
    return Hierarchy(
        levels=[("total", {"total": np.arange(len(ids))}), ("segment", {"Rx": rx, "OTC": otc})],
        n_bottom=len(ids),
    )


def store_hierarchy(panel: Panel) -> Hierarchy:
    types = panel.static["store_type"].to_numpy()
    names = {0: "type_a", 1: "type_b", 2: "type_c", 3: "type_d"}
    by_type = {names[t]: np.flatnonzero(types == t) for t in sorted(set(types))}
    return Hierarchy(
        levels=[("total", {"total": np.arange(panel.n_series)}), ("store_type", by_type)],
        n_bottom=panel.n_series,
    )
