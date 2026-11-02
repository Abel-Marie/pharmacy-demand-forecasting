"""End-to-end pipeline entry point (``python -m pharmacy_demand_forecasting.pipeline``).

Stages map one-to-one onto the Databricks notebooks / bundle tasks:
  data      → 01 bronze ingest, 02 silver clean + validate
  eda       → 03 exploratory analysis
  gold      → 04 gold feature tables
  backtest  → 05 baselines, 06 global LightGBM, 07 backtest evaluation + hierarchy
  eval      → backtest (+ later stages as they are added)
  all       → every stage in order
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from pharmacy_demand_forecasting.backtest.engine import (
    BacktestResult,
    BacktestSpec,
    make_cutoffs,
    pooled_table,
    run_backtest,
)
from pharmacy_demand_forecasting.config import Settings, get_settings, load_conf
from pharmacy_demand_forecasting.eda.analysis import eda_report, run_eda
from pharmacy_demand_forecasting.features.gold import FeatureBuilder, training_origins
from pharmacy_demand_forecasting.features.panel import Panel, atc_panel, store_panel
from pharmacy_demand_forecasting.io.bronze import ingest_bronze
from pharmacy_demand_forecasting.models.baselines import make_baseline
from pharmacy_demand_forecasting.models.hierarchy import (
    atc_hierarchy,
    evaluate_hierarchy,
    store_hierarchy,
)
from pharmacy_demand_forecasting.models.lgbm import (
    DEFAULT_PARAMS,
    LGBMConfig,
    LGBMForecasterFactory,
    feature_importance,
)
from pharmacy_demand_forecasting.models.tracking import Tracker
from pharmacy_demand_forecasting.validation.silver import build_silver

log = logging.getLogger("pharmacy_demand_forecasting")

BASELINES = ("seasonal_naive", "ets", "moving_average")


@dataclass
class DatasetRun:
    panel: Panel
    spec: BacktestSpec
    factory: LGBMForecasterFactory
    result: BacktestResult | None = None
    hierarchy: pd.DataFrame | None = None


def _lgbm_config(section: dict[str, Any], fast: bool) -> LGBMConfig:
    params = {**DEFAULT_PARAMS, **load_conf()["lgbm"]}
    origins = int(section["train_origins"])
    if fast:
        params.update(n_estimators=80, num_leaves=31)
        origins = max(8, origins // 4)
    return LGBMConfig(params=params, quantiles=tuple(section["quantiles"]), train_origins=origins)


def dataset_runs(settings: Settings, fast: bool = False) -> dict[str, DatasetRun]:
    conf = load_conf()
    out = {}
    for name, loader in (("stores", store_panel), ("atc", atc_panel)):
        sec = conf[name]
        spec = BacktestSpec(
            horizon=sec["horizon_days"],
            n_cutoffs=sec["n_cutoffs"],
            step=sec["cutoff_step_days"],
            season_length=sec["season_length"],
        )
        out[name] = DatasetRun(
            loader(settings), spec, LGBMForecasterFactory(_lgbm_config(sec, fast))
        )
    return out


def stage_data(settings: Settings) -> None:
    ingest_bronze(settings)
    build_silver(settings)


def stage_eda(settings: Settings) -> None:
    path = eda_report(run_eda(settings), settings.artifacts_dir / "eda.md")
    log.info("EDA report written to %s", path)


def stage_gold(settings: Settings, runs: dict[str, DatasetRun]) -> None:
    """Persist the training feature table for the latest cutoff of each dataset."""
    settings.gold_dir.mkdir(parents=True, exist_ok=True)
    for name, run in runs.items():
        cutoff = make_cutoffs(run.panel.n_dates, run.spec)[-1]
        origins = training_origins(cutoff, run.spec.horizon, run.factory.cfg.train_origins)
        df = FeatureBuilder(run.panel).build(origins, run.spec.horizon, require_observed=True)
        df.to_parquet(settings.gold_dir / f"{name}_features.parquet", index=False)
        log.info("gold.%s_features: %d rows × %d cols", name, *df.shape)


def stage_backtest(settings: Settings, runs: dict[str, DatasetRun]) -> dict[str, Any]:
    conf = load_conf()
    out_dir = settings.artifacts_dir / "backtest"
    out_dir.mkdir(parents=True, exist_ok=True)
    tracker = Tracker(settings)
    summary: dict[str, Any] = {}
    for name, run in runs.items():
        forecasters = {b: make_baseline(b) for b in BASELINES}
        forecasters["lgbm_point"] = run.factory.point_forecaster()
        forecasters["lgbm_quantile"] = run.factory.quantile_forecaster()
        t0 = time.perf_counter()
        run.result = run_backtest(run.panel, forecasters, run.spec)
        table = pooled_table(run.result)
        run.result.metrics.to_csv(out_dir / f"{name}_metrics_by_cutoff.csv", index=False)
        table.to_csv(out_dir / f"{name}_metrics.csv", index=False)
        run.result.forecasts.to_parquet(out_dir / f"{name}_forecasts.parquet", index=False)

        if name == "atc":
            hier = atc_hierarchy(run.panel, conf["rx_dominant"])
            run.hierarchy = evaluate_hierarchy(run.panel, hier, run.factory, run.spec, weekly=False)
        else:
            hier = store_hierarchy(run.panel)
            run.hierarchy = evaluate_hierarchy(run.panel, hier, run.factory, run.spec, weekly=True)
        run.hierarchy.to_csv(out_dir / f"{name}_hierarchy.csv", index=False)

        last_key = max(run.factory.fitted, key=lambda k: k[1])
        fitted = run.factory.fitted[last_key]
        imp = feature_importance(fitted)
        imp.to_csv(out_dir / f"{name}_feature_importance.csv", index=False)
        model_dir = settings.artifacts_dir / "models"
        model_dir.mkdir(parents=True, exist_ok=True)
        model_path = model_dir / f"{name}_lgbm_p50.txt"
        fitted.quantile_models[0.5].save_model(str(model_path))

        metrics = table.set_index("model")
        lgbm = metrics.loc["lgbm_quantile"]
        snaive = metrics.loc["seasonal_naive"]
        with tracker.run(f"backtest-{name}") as tr:
            tr.log_params(
                {
                    "dataset": name,
                    "horizon": run.spec.horizon,
                    "n_cutoffs": run.spec.n_cutoffs,
                    "n_series": run.panel.n_series,
                    **run.factory.cfg.params,
                    "train_origins": run.factory.cfg.train_origins,
                }
            )
            for model, row in metrics.iterrows():
                tr.log_metrics(row.drop("seconds").to_dict(), prefix=f"{model}.")
            tr.log_artifact(out_dir / f"{name}_metrics.csv")
            tr.log_artifact(model_path)
        stage = "Production" if lgbm["wape"] < snaive["wape"] else "Staging"
        tracker.register_model(
            f"{name}-global-lgbm", model_path, lgbm.drop("seconds").to_dict(), stage=stage
        )
        summary[name] = {
            "pooled": table.round(4).to_dict(orient="records"),
            "hierarchy": run.hierarchy.round(4).to_dict(orient="records"),
            "wape_improvement_vs_seasonal_naive": float(1 - lgbm["wape"] / snaive["wape"]),
            "seconds": round(time.perf_counter() - t0, 1),
        }
        log.info("%s backtest:\n%s", name, table.round(4).to_string(index=False))
        log.info("%s hierarchy:\n%s", name, run.hierarchy.round(4).to_string(index=False))
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


STAGES = ("data", "eda", "gold", "backtest", "eval", "all")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stage", choices=STAGES, default="all")
    parser.add_argument("--fast", action="store_true", help="small model settings for CI smoke")
    parser.add_argument("--data-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    settings = get_settings()
    if args.data_dir is not None:
        settings = settings.model_copy(update={"data_dir": args.data_dir})
    stage = args.stage
    if stage in {"data", "all"}:
        stage_data(settings)
    if stage in {"eda", "all"}:
        stage_eda(settings)
    if stage in {"gold", "backtest", "eval", "all"}:
        runs = dataset_runs(settings, fast=args.fast)
        if stage in {"gold", "all"}:
            stage_gold(settings, runs)
        if stage in {"backtest", "eval", "all"}:
            stage_backtest(settings, runs)


if __name__ == "__main__":
    main()
