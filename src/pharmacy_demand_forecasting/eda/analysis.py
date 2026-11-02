"""Exploratory analysis over silver Parquet tables using DuckDB SQL.

Each function returns a small tidy DataFrame; ``eda_report`` renders them to Markdown.
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

from pharmacy_demand_forecasting.config import Settings


def _con(settings: Settings) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    for name in ("store_sales", "store_attributes", "atc_sales", "flu_weekly"):
        path = (settings.silver_dir / f"{name}.parquet").as_posix()
        con.execute(f"CREATE VIEW {name} AS SELECT * FROM read_parquet('{path}')")
    return con


def weekday_profile(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    return con.execute(
        """
        SELECT day_of_week,
               avg(sales) AS mean_sales,
               avg(is_open::INT) AS share_open
        FROM store_sales WHERE NOT is_gap
        GROUP BY 1 ORDER BY 1
        """
    ).df()


def monthly_seasonality(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    return con.execute(
        """
        SELECT month(date) AS month, avg(sales) AS mean_sales
        FROM store_sales WHERE is_open AND NOT is_gap
        GROUP BY 1 ORDER BY 1
        """
    ).df()


def promo_uplift(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Uplift by store type, comparing promo vs non-promo weekdays (Mon–Fri only)."""
    return con.execute(
        """
        SELECT a.store_type,
               avg(CASE WHEN s.promo THEN s.sales END) AS promo_sales,
               avg(CASE WHEN NOT s.promo THEN s.sales END) AS base_sales,
               promo_sales / base_sales - 1 AS uplift
        FROM store_sales s JOIN store_attributes a USING (store_id)
        WHERE s.is_open AND NOT s.is_gap AND s.day_of_week < 5
        GROUP BY 1 ORDER BY 1
        """
    ).df()


def holiday_effects(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Sales on the open day immediately before / after a public-holiday closure vs normal."""
    return con.execute(
        """
        WITH s AS (
          SELECT *,
            lead(state_holiday) OVER w AS next_hol,
            lag(state_holiday) OVER w AS prev_hol
          FROM store_sales
          WINDOW w AS (PARTITION BY store_id ORDER BY date)
        )
        SELECT CASE WHEN next_hol <> '0' THEN 'day_before_holiday'
                    WHEN prev_hol <> '0' THEN 'day_after_holiday'
                    ELSE 'normal' END AS context,
               avg(sales) AS mean_sales, count(*) AS n
        FROM s WHERE is_open AND NOT is_gap AND state_holiday = '0'
        GROUP BY 1 ORDER BY 1
        """
    ).df()


def atc_monthly(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    wide = con.execute(
        """
        SELECT month(date) AS month, atc_class, avg(units) AS mean_units
        FROM atc_sales GROUP BY 1, 2
        """
    ).df()
    return wide.pivot(index="month", columns="atc_class", values="mean_units").round(2)


def atc_flu_correlation(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    return con.execute(
        """
        WITH weekly AS (
          SELECT date_trunc('week', date) AS week_start, atc_class, sum(units) AS units
          FROM atc_sales GROUP BY 1, 2
        )
        SELECT w.atc_class, corr(w.units, f.ili_rate) AS corr_with_flu
        FROM weekly w JOIN flu_weekly f USING (week_start)
        GROUP BY 1 ORDER BY 2 DESC
        """
    ).df()


def run_eda(settings: Settings) -> dict[str, pd.DataFrame]:
    con = _con(settings)
    try:
        return {
            "weekday_profile": weekday_profile(con),
            "monthly_seasonality": monthly_seasonality(con),
            "promo_uplift": promo_uplift(con),
            "holiday_effects": holiday_effects(con),
            "atc_monthly": atc_monthly(con),
            "atc_flu_correlation": atc_flu_correlation(con),
        }
    finally:
        con.close()


def eda_report(results: dict[str, pd.DataFrame], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# Exploratory data analysis (silver layer)", ""]
    for name, df in results.items():
        lines += [f"## {name.replace('_', ' ')}", "", df.round(3).to_markdown(), ""]
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
