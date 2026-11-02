"""Bronze layer: land raw CSVs as Parquet with lineage columns, no business logic.

If the Kaggle CSVs are missing from ``data/raw`` the seeded generator writes synthetic files in
the same layout first (see ``synthetic_data.py``).
"""

from __future__ import annotations

import hashlib
import logging
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from pharmacy_demand_forecasting.config import Settings
from pharmacy_demand_forecasting.io.synthetic_data import (
    PHARMA_END,
    ROSSMANN_START,
    RawPaths,
    flu_signal,
    write_synthetic_raw,
)

log = logging.getLogger(__name__)

BRONZE_TABLES = ("rossmann_sales", "rossmann_store", "pharma_sales_daily", "flu_weekly")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _marker_matches(raw_dir: Path, n_stores: int, seed: int) -> bool:
    marker = raw_dir / "SYNTHETIC"
    if not marker.exists():
        return True  # real data (or user-provided files): never overwrite
    return f"seed={seed}, n_stores={n_stores}" in marker.read_text(encoding="utf-8")


def ensure_raw(settings: Settings, force_synthetic: bool = False) -> tuple[RawPaths, bool]:
    """Return raw file paths, generating synthetic data if needed. Second value: is_synthetic."""
    paths = RawPaths.under(settings.raw_dir)
    required = (paths.rossmann_train, paths.rossmann_store, paths.pharma_daily)
    have_all = all(p.exists() for p in required)
    if (
        force_synthetic
        or not have_all
        or not _marker_matches(settings.raw_dir, settings.n_stores, settings.seed)
    ):
        log.info("Raw Kaggle files not found; generating seeded synthetic data")
        write_synthetic_raw(settings.raw_dir, n_stores=settings.n_stores, seed=settings.seed)
    if not paths.flu_weekly.exists():
        paths.flu_weekly.parent.mkdir(parents=True, exist_ok=True)
        flu_signal(ROSSMANN_START, PHARMA_END, np.random.default_rng(settings.seed + 2)).to_csv(
            paths.flu_weekly, index=False
        )
    return paths, (settings.raw_dir / "SYNTHETIC").exists()


def _with_lineage(df: pd.DataFrame, source: Path, is_synthetic: bool) -> pd.DataFrame:
    df = df.copy()
    df["_source_file"] = source.as_posix().split("/data/")[-1]
    df["_source_sha256"] = sha256_file(source)
    df["_ingested_at"] = datetime.now(UTC).isoformat(timespec="seconds")
    df["_is_synthetic"] = is_synthetic
    return df


def read_raw(paths: RawPaths) -> dict[str, pd.DataFrame]:
    """Read raw CSVs with minimal, schema-preserving parsing."""
    sales = pd.read_csv(paths.rossmann_train, dtype={"StateHoliday": str}, low_memory=False)
    store = pd.read_csv(paths.rossmann_store)
    pharma = pd.read_csv(paths.pharma_daily)
    if "OTCPromo" not in pharma.columns:  # real Kaggle file has no promo calendar
        pharma["OTCPromo"] = 0
    flu = pd.read_csv(paths.flu_weekly)
    return {
        "rossmann_sales": sales,
        "rossmann_store": store,
        "pharma_sales_daily": pharma,
        "flu_weekly": flu,
    }


def ingest_bronze(settings: Settings, force_synthetic: bool = False) -> dict[str, Path]:
    """Land all raw sources into ``data/bronze/<table>.parquet``."""
    paths, is_synthetic = ensure_raw(settings, force_synthetic=force_synthetic)
    sources = {
        "rossmann_sales": paths.rossmann_train,
        "rossmann_store": paths.rossmann_store,
        "pharma_sales_daily": paths.pharma_daily,
        "flu_weekly": paths.flu_weekly,
    }
    settings.bronze_dir.mkdir(parents=True, exist_ok=True)
    out: dict[str, Path] = {}
    for name, df in read_raw(paths).items():
        target = settings.bronze_dir / f"{name}.parquet"
        _with_lineage(df, sources[name], is_synthetic).to_parquet(target, index=False)
        out[name] = target
        log.info("bronze.%s: %d rows", name, len(df))
    return out


def load_bronze(settings: Settings, name: str) -> pd.DataFrame:
    return pd.read_parquet(settings.bronze_dir / f"{name}.parquet")
