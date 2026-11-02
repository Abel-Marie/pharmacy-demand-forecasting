# Databricks notebook source
# MAGIC %md
# MAGIC # 05 · Statistical baselines
# MAGIC Seasonal naive, seasonal exponential smoothing and moving average under the rolling-origin backtest.

# COMMAND ----------

from pharmacy_demand_forecasting.backtest.engine import pooled_table, run_backtest
from pharmacy_demand_forecasting.config import get_settings
from pharmacy_demand_forecasting.models.baselines import make_baseline
from pharmacy_demand_forecasting.pipeline import BASELINES, dataset_runs

settings = get_settings()
for name, run in dataset_runs(settings).items():
    res = run_backtest(run.panel, {b: make_baseline(b) for b in BASELINES}, run.spec)
    print(name)
    print(pooled_table(res).round(4).to_string(index=False))
