from __future__ import annotations

from pathlib import Path

import pytest

from pharmacy_demand_forecasting.config import Settings
from pharmacy_demand_forecasting.io.bronze import ingest_bronze

N_TEST_STORES = 24


@pytest.fixture(scope="session")
def small_settings(tmp_path_factory: pytest.TempPathFactory) -> Settings:
    data_dir: Path = tmp_path_factory.mktemp("data")
    settings = Settings(data_dir=data_dir, n_stores=N_TEST_STORES, seed=7)
    ingest_bronze(settings)
    return settings
