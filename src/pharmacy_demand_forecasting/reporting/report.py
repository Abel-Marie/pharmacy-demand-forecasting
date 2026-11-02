"""Static Markdown report built from pipeline artifacts (``data/artifacts``)."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from pharmacy_demand_forecasting.config import Settings

MODEL_LABELS = {
    "seasonal_naive": "Seasonal naive (m=7)",
    "ets": "Seasonal exp. smoothing",
    "moving_average": "Moving average (28d)",
    "lgbm_point": "Global LightGBM (L2 point)",
    "lgbm_quantile": "Global LightGBM (P50 + conformal P10/P90)",
}


def _fmt(df: pd.DataFrame, pct: tuple[str, ...] = (), digits: int = 3) -> str:
    out = df.copy()
    for col in out.columns:
        if col in pct:
            out[col] = out[col].map(lambda v: "—" if pd.isna(v) else f"{v:.1%}")
        elif pd.api.types.is_float_dtype(out[col]):
            out[col] = out[col].map(lambda v: "—" if pd.isna(v) else f"{v:.{digits}f}")
    return out.to_markdown(index=False)


def backtest_table(settings: Settings, name: str) -> pd.DataFrame:
    df = pd.read_csv(settings.artifacts_dir / "backtest" / f"{name}_metrics.csv")
    df["model"] = df["model"].map(MODEL_LABELS).fillna(df["model"])
    return df.drop(columns=["seconds"])


def hierarchy_table(settings: Settings, name: str) -> pd.DataFrame:
    return pd.read_csv(settings.artifacts_dir / "backtest" / f"{name}_hierarchy.csv")


def inventory_table(settings: Settings) -> pd.DataFrame | None:
    path = settings.artifacts_dir / "inventory" / "matched_inventory.csv"
    return pd.read_csv(path) if path.exists() else None


def build_report(settings: Settings) -> Path:
    summary_path = settings.artifacts_dir / "backtest" / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    lines = [
        "# Pharmacy demand forecasting — pipeline report",
        "",
        f"Generated {datetime.now(UTC):%Y-%m-%d %H:%M} UTC from `data/artifacts`. "
        "All numbers are measured by the rolling-origin backtest on the seeded synthetic data.",
        "",
    ]
    for name, title in (
        ("stores", "Store-level daily sales (42-day horizon)"),
        ("atc", "ATC drug-class daily units (28-day horizon)"),
    ):
        imp = summary[name]["wape_improvement_vs_seasonal_naive"]
        lines += [
            f"## {title}",
            "",
            _fmt(backtest_table(settings, name), pct=("wape", "bias", "coverage_80")),
            "",
            f"Global LightGBM WAPE improvement over seasonal naive: **{imp:.1%}**.",
            "",
            "### Hierarchical reconciliation (WAPE by level)",
            "",
            _fmt(hierarchy_table(settings, name), pct=("total", "segment", "store_type", "bottom")),
            "",
        ]
    inv = inventory_table(settings)
    if inv is not None:
        lines += [
            "## Inventory policy simulation (ATC classes, R = 7 days, lost sales)",
            "",
            "Policy A: `MA28·(R+L) + z·σ·√(R+L)`. Policy B: Σ P50 over R+L + calibrated "
            "quantile of standardised forecast error. B is evaluated at A's average inventory.",
            "",
            _fmt(
                inv,
                pct=(
                    "A_fill_rate",
                    "B_fill_rate_matched",
                    "stockout_day_reduction",
                    "B_nominal_fill_rate",
                ),
                digits=1,
            ),
            "",
        ]
    path = settings.artifacts_dir / "report.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
