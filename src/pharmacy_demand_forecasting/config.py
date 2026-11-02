"""Runtime settings (env-driven) and static experiment configuration (conf/*.yaml)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="PDF_", env_file=".env", extra="ignore")

    data_dir: Path = REPO_ROOT / "data"
    seed: int = 42
    n_stores: int = 1115
    mlflow_tracking_uri: str = ""

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def bronze_dir(self) -> Path:
        return self.data_dir / "bronze"

    @property
    def silver_dir(self) -> Path:
        return self.data_dir / "silver"

    @property
    def gold_dir(self) -> Path:
        return self.data_dir / "gold"

    @property
    def artifacts_dir(self) -> Path:
        return self.data_dir / "artifacts"


def get_settings() -> Settings:
    return Settings()


@lru_cache
def load_conf(name: str = "experiment") -> dict[str, Any]:
    with (REPO_ROOT / "conf" / f"{name}.yaml").open(encoding="utf-8") as fh:
        return yaml.safe_load(fh)
