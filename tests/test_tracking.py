from __future__ import annotations

import json
from pathlib import Path

from pharmacy_demand_forecasting.config import Settings
from pharmacy_demand_forecasting.models.tracking import Tracker


def test_local_tracking_and_registry(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path, mlflow_tracking_uri="")
    tracker = Tracker(settings)
    with tracker.run("unit") as run:
        run.log_params({"horizon": 28})
        run.log_metrics({"wape": 0.25, "coverage": float("nan")}, prefix="atc_")
    lines = (settings.artifacts_dir / "runs.jsonl").read_text(encoding="utf-8").splitlines()
    rec = json.loads(lines[-1])
    assert rec["params"]["horizon"] == 28
    assert rec["metrics"] == {"atc_wape": 0.25}

    model = tmp_path / "m.txt"
    model.write_text("tree", encoding="utf-8")
    v1 = tracker.register_model("atc-lgbm", model, {"wape": 0.3})
    v2 = tracker.register_model("atc-lgbm", model, {"wape": 0.2}, stage="Production")
    assert (v1["version"], v2["version"]) == (1, 2)
    reg = json.loads((settings.artifacts_dir / "registry.json").read_text(encoding="utf-8"))
    assert reg["atc-lgbm"][-1]["stage"] == "Production"
