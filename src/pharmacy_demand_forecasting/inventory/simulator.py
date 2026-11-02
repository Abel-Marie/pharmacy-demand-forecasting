"""Periodic-review (R, S) inventory simulation on the ATC drug-class unit series.

Mechanics (per class, daily, lost sales):
  * Every ``R`` days, at the start of the day, the inventory position (on hand + on order) is
    raised to the order-up-to level ``S`` by placing an order that arrives ``L`` days later.
  * Demand that cannot be served from stock is lost. A *stockout day* is a class-day with
    unmet demand.

Policies (order-up-to level for the protection interval ``P = R + L`` days):
  * A, classic: ``S = MA28 · P + k · z_α · σ28 · √P`` (moving average and std of the last 28
    days of demand).
  * B, forecast quantile: ``S = Σ_{h=1..P} P50_h + k · q_α · √(Σ P50_h)``, where ``q_α`` is the
    α-quantile of standardised protection-interval forecast errors measured out-of-sample on a
    calibration year that precedes the simulation (variance ∝ mean, pooled over classes).

``k = 1`` is the nominal policy. Sweeping ``k`` traces each policy's inventory/service
trade-off curve, which lets the two policies be compared **at matched average inventory**.
"""

from __future__ import annotations

from dataclasses import dataclass
from statistics import NormalDist

import numpy as np
import pandas as pd

from pharmacy_demand_forecasting.features.panel import Panel
from pharmacy_demand_forecasting.models.lgbm import (
    LGBMConfig,
    LGBMForecasterFactory,
    forecast_matrix,
)

K_GRID = np.round(np.linspace(0.0, 3.0, 61), 3)


@dataclass(frozen=True)
class SimResult:
    stockout_days: int
    fill_rate: float
    avg_inventory: float
    lost_units: float
    orders: int


def simulate(
    demand: np.ndarray, order_up_to: np.ndarray, review: int, lead: int, initial: np.ndarray
) -> SimResult:
    """Simulate classes in parallel.

    ``demand`` is (C, D); ``order_up_to`` is (C, n_reviews) with one level per review day
    ``0, R, 2R, ...``; ``initial`` is the starting on-hand stock (C,).
    """
    C, D = demand.shape
    on_hand = initial.astype(float).copy()
    pipeline = np.zeros((C, D + lead + 1))
    on_order = np.zeros(C)
    end_inv = np.zeros((C, D))
    lost = np.zeros((C, D))
    orders = 0
    for d in range(D):
        on_hand += pipeline[:, d]
        on_order -= pipeline[:, d]
        if d % review == 0:
            r = d // review
            q = np.maximum(0.0, np.ceil(order_up_to[:, r] - (on_hand + on_order)))
            orders += int((q > 0).sum())
            if lead == 0:
                on_hand += q
            else:
                pipeline[:, d + lead] += q
                on_order += q
        sales = np.minimum(on_hand, demand[:, d])
        lost[:, d] = demand[:, d] - sales
        on_hand -= sales
        end_inv[:, d] = on_hand
    total = demand.sum()
    return SimResult(
        stockout_days=int((lost > 1e-9).sum()),
        fill_rate=float(1 - lost.sum() / total) if total > 0 else 1.0,
        avg_inventory=float(end_inv.mean(axis=1).sum()),
        lost_units=float(lost.sum()),
        orders=orders,
    )


@dataclass
class PolicyInputs:
    """Everything a policy needs at each review day of the simulation window."""

    demand: np.ndarray  # (C, D) actual daily demand over the simulation window
    ma: np.ndarray  # (C, n_reviews) 28-day moving average at each review origin
    sigma: np.ndarray  # (C, n_reviews) 28-day std at each review origin
    p50_sum: dict[int, np.ndarray]  # lead -> (C, n_reviews) Σ P50 over R + L days
    std_err_q: dict[tuple[int, float], float]  # (lead, α) -> calibrated quantile of z-errors
    review: int


def order_up_to(inputs: PolicyInputs, policy: str, lead: int, alpha: float, k: float) -> np.ndarray:
    p = inputs.review + lead
    if policy == "A":
        z = NormalDist().inv_cdf(alpha)
        return inputs.ma * p + k * z * inputs.sigma * np.sqrt(p)
    base = inputs.p50_sum[lead]
    return base + k * inputs.std_err_q[(lead, alpha)] * np.sqrt(np.clip(base, 1e-9, None))


def _rolling_stats(panel: Panel, origins: np.ndarray, window: int) -> tuple[np.ndarray, ...]:
    y = np.nan_to_num(panel.y)
    ma = np.stack([y[:, o - window + 1 : o + 1].mean(axis=1) for o in origins], axis=1)
    sd = np.stack([y[:, o - window + 1 : o + 1].std(axis=1, ddof=1) for o in origins], axis=1)
    return ma, sd


def _p50_sums(
    factory: LGBMForecasterFactory,
    panel: Panel,
    cutoff: int,
    origins: np.ndarray,
    periods: list[int],
) -> dict[int, np.ndarray]:
    fitted = factory.fit(panel, cutoff, max(periods))
    builder = factory.builder(panel)
    sums: dict[int, list[np.ndarray]] = {p: [] for p in periods}
    for o in origins:
        q50 = forecast_matrix(fitted, builder, int(o), max(periods)).quantiles[0.5]
        for p in periods:
            sums[p].append(q50[:, :p].sum(axis=1))
    return {p: np.stack(v, axis=1) for p, v in sums.items()}


def prepare_inputs(
    panel: Panel,
    cfg: LGBMConfig,
    review: int,
    leads: list[int],
    alphas: list[float],
    sim_weeks: int,
    ma_window: int = 28,
) -> tuple[PolicyInputs, pd.DatetimeIndex]:
    """Train forecasters strictly before the calibration and simulation windows."""
    periods = [review + lead for lead in leads]
    p_max = max(periods)
    sim_days = sim_weeks * review
    sim_start = panel.n_dates - p_max - sim_days  # leave room for the last protection interval
    cal_start = sim_start - sim_days
    # Origins are the evening before each review day.
    sim_origins = sim_start - 1 + review * np.arange(sim_weeks)
    cal_origins = cal_start - 1 + review * np.arange(sim_weeks)

    sim_factory = LGBMForecasterFactory(cfg)
    cal_factory = LGBMForecasterFactory(cfg)
    sim_sums = _p50_sums(sim_factory, panel, sim_start - 1, sim_origins, periods)
    cal_sums = _p50_sums(cal_factory, panel, cal_start - 1, cal_origins, periods)

    y = np.nan_to_num(panel.y)
    std_err_q: dict[tuple[int, float], float] = {}
    for lead, p in zip(leads, periods, strict=True):
        actual = np.stack([y[:, o + 1 : o + 1 + p].sum(axis=1) for o in cal_origins], axis=1)
        pred = cal_sums[p]
        z = (actual - pred) / np.sqrt(np.clip(pred, 1.0, None))
        for a in alphas:
            std_err_q[(lead, a)] = float(np.quantile(z, a))

    ma, sd = _rolling_stats(panel, sim_origins, ma_window)
    demand = y[:, sim_start : sim_start + sim_days]
    inputs = PolicyInputs(
        demand=demand,
        ma=ma,
        sigma=sd,
        p50_sum={lead: sim_sums[review + lead] for lead in leads},
        std_err_q=std_err_q,
        review=review,
    )
    return inputs, panel.dates[sim_start : sim_start + sim_days]


def trade_off_curves(inputs: PolicyInputs, leads: list[int], alphas: list[float]) -> pd.DataFrame:
    rows = []
    for lead in leads:
        for a in alphas:
            for policy in ("A", "B"):
                for k in K_GRID:
                    s = order_up_to(inputs, policy, lead, a, float(k))
                    res = simulate(inputs.demand, s, inputs.review, lead, initial=s[:, 0])
                    rows.append(
                        {
                            "lead_time": lead,
                            "service_level": a,
                            "policy": policy,
                            "k": float(k),
                            **res.__dict__,
                        }
                    )
    return pd.DataFrame(rows)


def _interp(curve: pd.DataFrame, x: float, col: str) -> float:
    c = curve.sort_values("avg_inventory")
    return float(np.interp(x, c["avg_inventory"], c[col]))


def matched_inventory_comparison(curves: pd.DataFrame) -> pd.DataFrame:
    """Policy B evaluated at the average inventory of nominal Policy A (k = 1)."""
    rows = []
    for (lead, a), g in curves.groupby(["lead_time", "service_level"]):
        a_nom = g[(g["policy"] == "A") & (g["k"] == 1.0)].iloc[0]
        b_nom = g[(g["policy"] == "B") & (g["k"] == 1.0)].iloc[0]
        b_curve = g[g["policy"] == "B"]
        inv = a_nom["avg_inventory"]
        b_so = _interp(b_curve, inv, "stockout_days")
        b_fill = _interp(b_curve, inv, "fill_rate")
        rows.append(
            {
                "lead_time": lead,
                "service_level": a,
                "A_avg_inventory": a_nom["avg_inventory"],
                "A_stockout_days": a_nom["stockout_days"],
                "A_fill_rate": a_nom["fill_rate"],
                "B_stockout_days_matched": b_so,
                "B_fill_rate_matched": b_fill,
                "stockout_day_reduction": 1 - b_so / a_nom["stockout_days"]
                if a_nom["stockout_days"] > 0
                else 0.0,
                "B_nominal_avg_inventory": b_nom["avg_inventory"],
                "B_nominal_stockout_days": b_nom["stockout_days"],
                "B_nominal_fill_rate": b_nom["fill_rate"],
            }
        )
    return pd.DataFrame(rows)
