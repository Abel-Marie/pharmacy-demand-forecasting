"""Experiment tracking and model registry.

Uses MLflow when the ``tracking`` extra is installed and ``PDF_MLFLOW_TRACKING_URI`` is set
(on Databricks the workspace tracking server is picked up automatically). Otherwise every run
is appended to ``data/artifacts/runs.jsonl`` and registered models are recorded in
``data/artifacts/registry.json`` with the same fields, so the pipeline never depends on a
tracking server being reachable.
"""

from __future__ import annotations

import json
import logging
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from pharmacy_demand_forecasting.config import Settings

log = logging.getLogger(__name__)


def _mlflow(settings: Settings) -> Any | None:
    if not settings.mlflow_tracking_uri:
        return None
    try:
        import mlflow
    except ImportError:
        log.warning("PDF_MLFLOW_TRACKING_URI set but mlflow is not installed; using local log")
        return None
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    return mlflow


@dataclass
class Run:
    run_id: str
    experiment: str
    name: str
    params: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, float] = field(default_factory=dict)
    artifacts: list[str] = field(default_factory=list)
    started_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat(timespec="seconds"))

    def log_params(self, params: dict[str, Any]) -> None:
        self.params.update({k: v for k, v in params.items()})

    def log_metrics(self, metrics: dict[str, float], prefix: str = "") -> None:
        self.metrics.update(
            {f"{prefix}{k}": float(v) for k, v in metrics.items() if v is not None and pd.notna(v)}
        )

    def log_artifact(self, path: Path) -> None:
        self.artifacts.append(str(path))


class Tracker:
    def __init__(self, settings: Settings, experiment: str = "pharmacy-demand-forecasting"):
        self.settings = settings
        self.experiment = experiment
        self.mlflow = _mlflow(settings)
        self.dir = settings.artifacts_dir
        self.dir.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def run(self, name: str) -> Iterator[Run]:
        run = Run(run_id=uuid.uuid4().hex[:12], experiment=self.experiment, name=name)
        yield run
        self._flush(run)

    def _flush(self, run: Run) -> None:
        with (self.dir / "runs.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(run.__dict__, default=str) + "\n")
        if self.mlflow is None:
            return
        mlflow = self.mlflow
        mlflow.set_experiment(self.experiment)
        with mlflow.start_run(run_name=run.name):
            mlflow.log_params({k: str(v)[:250] for k, v in run.params.items()})
            mlflow.log_metrics(run.metrics)
            for a in run.artifacts:
                mlflow.log_artifact(a)

    def register_model(
        self, name: str, model_path: Path, metrics: dict[str, float], stage: str = "Staging"
    ) -> dict[str, Any]:
        """Record a model version. Local registry mirrors MLflow's name/version/stage fields."""
        reg_path = self.dir / "registry.json"
        registry = json.loads(reg_path.read_text(encoding="utf-8")) if reg_path.exists() else {}
        versions = registry.setdefault(name, [])
        entry = {
            "name": name,
            "version": len(versions) + 1,
            "stage": stage,
            "path": str(model_path),
            "metrics": {k: float(v) for k, v in metrics.items() if pd.notna(v)},
            "registered_at": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        versions.append(entry)
        reg_path.write_text(json.dumps(registry, indent=2), encoding="utf-8")
        if self.mlflow is not None:
            try:
                self.mlflow.set_experiment(self.experiment)
                with self.mlflow.start_run(run_name=f"register-{name}"):
                    self.mlflow.log_artifact(str(model_path))
                    self.mlflow.log_metrics(entry["metrics"])
            except Exception as exc:  # registry is best-effort; local record is authoritative
                log.warning("MLflow registration failed: %s", exc)
        return entry
