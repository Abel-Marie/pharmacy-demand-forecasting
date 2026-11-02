from __future__ import annotations

from pathlib import Path

import pytest

from pharmacy_demand_forecasting.config import Settings
from pharmacy_demand_forecasting.features.panel import Panel, atc_panel
from pharmacy_demand_forecasting.io.bronze import ingest_bronze
from pharmacy_demand_forecasting.models.lgbm import (
    DEFAULT_PARAMS,
    LGBMConfig,
    LGBMForecasterFactory,
)
from pharmacy_demand_forecasting.validation.silver import build_silver

N_TEST_STORES = 24


@pytest.fixture(scope="session")
def small_settings(tmp_path_factory: pytest.TempPathFactory) -> Settings:
    data_dir: Path = tmp_path_factory.mktemp("data")
    settings = Settings(data_dir=data_dir, n_stores=N_TEST_STORES, seed=7)
    ingest_bronze(settings)
    return settings


FAST = {**DEFAULT_PARAMS, "n_estimators": 60, "num_leaves": 15}


@pytest.fixture(scope="session")
def atc(small_settings: Settings) -> Panel:
    build_silver(small_settings)
    return atc_panel(small_settings)


@pytest.fixture(scope="session")
def factory() -> LGBMForecasterFactory:
    return LGBMForecasterFactory(LGBMConfig(params=FAST, train_origins=40))
