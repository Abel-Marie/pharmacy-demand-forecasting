# Databricks notebook source
# MAGIC %md
# MAGIC # 07 · Backtest evaluation
# MAGIC Full rolling-origin backtest (baselines + LightGBM), MinTrace reconciliation, MLflow logging and registration.

# COMMAND ----------

from pharmacy_demand_forecasting.config import get_settings
from pharmacy_demand_forecasting.pipeline import dataset_runs, stage_backtest

settings = get_settings()
summary = stage_backtest(settings, dataset_runs(settings))
summary
