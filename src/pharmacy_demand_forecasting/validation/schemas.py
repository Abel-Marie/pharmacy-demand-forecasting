"""pandera contracts for silver tables (types, ranges, uniqueness, calendar completeness)."""

from __future__ import annotations

import pandas as pd

try:  # pandera >= 0.24 namespaces the pandas backend
    import pandera.pandas as pa
except ImportError:  # pragma: no cover
    import pandera as pa  # type: ignore[no-redef]

STORE_SALES_SCHEMA = pa.DataFrameSchema(
    {
        "store_id": pa.Column("int32", pa.Check.gt(0)),
        "date": pa.Column("datetime64[ns]"),
        "sales": pa.Column(float, pa.Check.ge(0), nullable=True),
        "customers": pa.Column(float, pa.Check.ge(0), nullable=True),
        "is_open": pa.Column(bool),
        "promo": pa.Column(bool),
        "state_holiday": pa.Column(str, pa.Check.isin(["0", "a", "b", "c"])),
        "school_holiday": pa.Column(bool),
        "is_gap": pa.Column(bool),
        "day_of_week": pa.Column("int8", pa.Check.in_range(0, 6)),
    },
    checks=[
        # Closed or gap days must not carry a demand observation.
        pa.Check(
            lambda df: df.loc[~df["is_open"] | df["is_gap"], "sales"].isna().all(),
            error="closed/gap days must have null sales",
        ),
    ],
    unique=["store_id", "date"],
    strict=True,
    coerce=False,
)

STORE_ATTR_SCHEMA = pa.DataFrameSchema(
    {
        "store_id": pa.Column("int32", pa.Check.gt(0), unique=True),
        "store_type": pa.Column(str, pa.Check.isin(["a", "b", "c", "d"])),
        "assortment": pa.Column(str, pa.Check.isin(["a", "b", "c"])),
        "competition_distance": pa.Column(float, pa.Check.ge(0)),
        "competition_distance_missing": pa.Column(bool),
        "competition_open_since": pa.Column("datetime64[ns]", nullable=True),
        "promo2": pa.Column(bool),
        "promo_interval": pa.Column(str),
    },
    strict=True,
)

ATC_SALES_SCHEMA = pa.DataFrameSchema(
    {
        "atc_class": pa.Column(
            str, pa.Check.isin(["M01AB", "M01AE", "N02BA", "N02BE", "N05B", "N05C", "R03", "R06"])
        ),
        "date": pa.Column("datetime64[ns]"),
        "otc_promo": pa.Column(bool),
        "units": pa.Column(float, pa.Check.in_range(0, 10_000), nullable=True),
        "segment": pa.Column(str, pa.Check.isin(["Rx", "OTC"])),
    },
    unique=["atc_class", "date"],
    strict=True,
)

FLU_SCHEMA = pa.DataFrameSchema(
    {
        "week_start": pa.Column("datetime64[ns]", unique=True),
        "ili_rate": pa.Column(float, pa.Check.ge(0)),
    },
    strict=True,
)


class CalendarIncompleteError(ValueError):
    pass


def assert_calendar_complete(df: pd.DataFrame, key: str, date_col: str = "date") -> None:
    """Every series must cover every date in the global range exactly once."""
    dates = pd.date_range(df[date_col].min(), df[date_col].max(), freq="D")
    counts = df.groupby(key)[date_col].nunique()
    bad = counts[counts != len(dates)]
    if len(bad):
        raise CalendarIncompleteError(
            f"{len(bad)} series are calendar-incomplete, e.g. {bad.index[:5].tolist()}"
        )
